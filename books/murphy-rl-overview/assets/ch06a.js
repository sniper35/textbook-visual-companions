/* Murphy RL overview, Chapter 6, Sections 6.1 and 6.2: the animated scenes. Numbers come from ch06a-data.js (checks/ch06a_checks.py).
 *
 * Every scene has one drawing layer whose only moving property is `st`, the step number. A chip at the top left says at every step
 * whether an action is one token or a whole response. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = RLFig, { K, W, tx, fade, seg, vec, dot, node, panel } = F;
  const D = window.CH06A;
  const near = p => Math.round(p.st);
  const only = (p, steps) => Math.max(...steps.map(k => W(p, k)));
  const go = (t, layer, st, dur = 0.8) => t.to(layer, { st }, { dur });
  const math = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'math', size: 17, color: C.WHITE }, o));
  const mono = (ctx, str, x, y, o = {}) => tx(ctx, str, x, y, Object.assign({ font: 'mono', size: 14 }, o));
  const fx = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const sg = (v, k = 2) => (v > 0.5 * 10 ** -k ? '+' : '') + fx(v, k);
  const rect = (ctx, x, y, w, h, color, a = 0.78) => { ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore(); };
  const box = (ctx, x, y, w, h, color, width = 1.6) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.strokeRect(x, y, w, h); ctx.restore(); };
  const Y = ['', '1', '2', '11', '12', '21', '22', '111', '112', '121', '122', '211', '212', '221', '222'], lab = Y.map(y => y || 'eos');
  const at = y => Y.indexOf(y), HIT = ['12', '21', '111'].map(at);
  const PRE = ['', '1', '2', '11', '12', '21', '22'], TOK = ['1', '2', 'eos'], REF = [0.5, 0.3, 0.2];

  /* which(k) -> 'token', 'response' or 'both': the view in force at step k */
  function chip(ctx, p, which) {
    const k = near(p), v = which(k), text = { token: 'action = one token', response: 'action = a whole response', both: 'action = token, or whole response' }[v], w = { token: 150, response: 204, both: 256 }[v];
    fade(ctx, W(p, k), () => { panel(ctx, 12, 9, w, 25, { color: K.act, fill: K.act, fillAlpha: 0.16, radius: 12 }); tx(ctx, text, 12 + w / 2, 21.5, { size: 13.5, color: K.act }); });
  }
  const head = (ctx, p, list, x = 560) => { const it = list[near(p)]; if (it) fade(ctx, W(p, near(p)), () => tx(ctx, it, x, 22, { size: 15.5, color: C.GREY_A })); };

  /* Fifteen responses as bars. o: { x, y, w, h, max, vals, color(i), ref, values, labels, vmin, size } ; ref draws an outline of a second distribution */
  function fifteen(ctx, o) {
    const n = o.vals.length, bw = o.w / n, H = v => Math.min(1, v / o.max) * o.h, base = o.y + o.h, names = o.names || lab;
    o.vals.forEach((v, i) => {
      const x = o.x + i * bw + bw * 0.16, w = bw * 0.68, c = o.color ? o.color(i) : K.pol;
      rect(ctx, x, base - H(v), w, H(v), c, 0.75);
      if (o.ref) { ctx.save(); ctx.strokeStyle = K.off; ctx.lineWidth = 1.8; ctx.strokeRect(x - 2, base - H(o.ref[i]), w + 4, H(o.ref[i])); ctx.restore(); }
      if (o.values !== false && v >= (o.vmin ?? 0.0005)) mono(ctx, fx(v, o.dig ?? 2).replace(/^(−?)0\./, '$1.'), x + w / 2, base - Math.max(H(v), o.ref ? H(o.ref[i]) : 0) - 10, { size: 13, color: c });
      if (o.labels !== false) mono(ctx, names[i], x + w / 2, base + 14, { size: 13, color: (o.lit || []).includes(i) ? K.rew : C.GREY_A });
    });
    seg(ctx, o.x, base, o.x + o.w, base, C.GREY_C, { width: 1.3 });
  }
  const hitColor = i => (HIT.includes(i) ? K.rew : K.pol);
  const table = (ctx, rows, xs, y0, lh, o = {}) => rows.forEach((r, i) => r.forEach((c, j) => { const it = Array.isArray(c) ? c : [c]; tx(ctx, it[0], xs[j], y0 + i * lh, { size: o.size ?? 15, color: it[1] || (i === 0 && o.header !== false ? C.GREY_B : C.WHITE), align: j === 0 ? 'left' : 'center', font: i === 0 && o.header !== false ? 'sans' : j === 0 ? (o.first || 'sans') : 'mono' }); }));

  // ------------------------------------------------------------------ Scene 1: the toy as a tree and as a list
  (function views() {
    const s = new Scene('#s-views', { height: 520 });
    const leaves = ['111', '112', '11.', '121', '122', '12.', '1.', '211', '212', '21.', '221', '222', '22.', '2.', '.'];
    const LY = {}; leaves.forEach((l, i) => { LY[l] = 62 + 30 * i; });
    const X = [70, 215, 360, 505], NY = { '11': LY['112'], '12': LY['122'], '21': LY['212'], '22': LY['222'], '1': LY['121'], '2': LY['221'], '': 250 };
    const pr = l => D.P[at(l.replace('.', ''))], good = l => HIT.includes(at(l.replace('.', '')));
    const L = F.layer(s, (ctx, p) => {
      const k = near(p), path = ['', '1', '12', '12.'];
      chip(ctx, p, j => (j <= 2 ? 'token' : 'response'));
      head(ctx, p, ['prompt “make 3”: digits that add up to 3', 'one response, token by token', 'the value of every prefix', 'the same model as a list of fifteen actions', 'six prompts for the same model']);
      fade(ctx, k <= 2 ? 1 : k === 3 ? 0.3 * W(p, 3) : 0, () => {
        const link = (a, b, x1, y1, x2, y2, t) => { const on = k === 1 && path.includes(a) && path.includes(b); seg(ctx, x1, y1, x2, y2, on ? K.hi : C.GREY_D, { width: on ? 3.4 : 1.5 }); if (k === 1 && on) mono(ctx, fx(REF[TOK.indexOf(t)], 1), (x1 + x2) / 2 - (t === '1' ? 14 : 0), (y1 + y2) / 2 - (t === 'eos' ? 22 : 16), { size: 15, color: K.hi }); };
        PRE.forEach(a => {
          const d = a.length, x1 = X[d], y1 = NY[a];
          ['1', '2'].forEach(c => { const b = a + c; if (b.length < 3) link(a, b, x1, y1, X[d + 1], NY[b], c); else link(a, b, x1, y1, X[3], LY[b], c); });
          if (d < 2) { const xe = x1 + 95, ye = LY[a + '.']; seg(ctx, x1, y1, xe, ye, C.GREY_D, { width: 1.5 }); seg(ctx, xe, ye, X[3], ye, C.GREY_D, { width: 1.5 }); } else link(a, a + '.', x1, y1, X[3], LY[a + '.'], 'eos');
        });
        PRE.forEach(a => { ctx.save(); ctx.fillStyle = C.BG; ctx.beginPath(); ctx.arc(X[a.length], NY[a], a ? 17 : 33, 0, 7); ctx.fill(); ctx.restore();
          if (a) node(ctx, X[a.length], NY[a], a, { r: 17, size: 14, font: 'mono', width: k === 1 && path.includes(a) ? 3.4 : 1.8, color: k === 1 && path.includes(a) ? K.hi : K.state });
          else node(ctx, X[0], NY[''], 'make 3', { r: 33, size: 14, font: 'sans' }); });
      });
      fade(ctx, only(p, [0, 1, 2, 3]), () => leaves.forEach(l => {
        const y = LY[l], v = pr(l), on = k === 1 && l === '12.';
        mono(ctx, l.replace('.', ' eos').trim(), X[3] + 12, y, { size: 14, align: 'left', color: on ? K.hi : C.WHITE });
        rect(ctx, 612, y - 8, v * 800, 16, good(l) ? K.rew : K.pol); mono(ctx, fx(v, 3), 620 + v * 800, y, { size: 13.5, align: 'left', color: good(l) ? K.rew : K.pol });
      }));
      fade(ctx, W(p, 0), () => { F.legend(ctx, 806, 90, [{ label: 'reward 1', color: K.rew, swatch: true }, { label: 'reward 0', color: K.pol, swatch: true }], { vertical: true, size: 14, rowH: 26 }); tx(ctx, 'at every prefix', 860, 330, { size: 14 }); ['1: 0.5', '2: 0.3', 'eos: 0.2'].forEach((t, i) => mono(ctx, t, 860, 356 + 24 * i, { size: 15, color: K.pol })); });
      fade(ctx, W(p, 1), () => F.facts(ctx, 778, 60, 172, [['0.5 · 0.3 · 0.2', '', C.WHITE], ['probability', '0.030', K.pol], ['reward', '1', K.rew]], { size: 14, lh: 30 }));
      fade(ctx, W(p, 2), () => {
        PRE.forEach(a => { const x = X[a.length] - (a ? 40 : 0), y = NY[a] + (a ? (a === '2' || a === '22' || a === '12' ? 17 : -17) : -46); rect(ctx, x - 22, y - 10, 44, 20, C.BG, 1); mono(ctx, fx(D.V[a], a === '' || a === '1' ? (a ? 2 : 3) : a === '22' ? 0 : 1), x, y, { size: 15, color: K.val }); });
        F.facts(ctx, 778, 60, 172, [['0.5 · 0.31', '0.155'], ['0.3 · 0.1', '0.030'], ['0.2 · 0', '0'], ['V(prompt)', '0.185', K.val]], { size: 14, lh: 30 });
      });
      fade(ctx, W(p, 3), () => F.facts(ctx, 778, 60, 172, [['12', '0.030', K.rew], ['21', '0.030', K.rew], ['111', '0.125', K.rew], ['J', '0.185', K.val]], { size: 14, lh: 30 }));
      fade(ctx, W(p, 4), () => {
        const names = ['make 1', 'make 2', 'make 3', 'make 4', 'make 5', 'make 6'];
        D.pt.forEach((v, i) => { const x = 130 + 125 * i, h = v * 1200; rect(ctx, x, 400 - h, 74, h, K.rew); mono(ctx, fx(v, 3), x + 37, 386 - h, { size: 16, color: K.rew }); tx(ctx, names[i], x + 37, 420, { size: 15, color: K.state }); });
        seg(ctx, 110, 400, 860, 400, C.GREY_C); tx(ctx, 'probability that a response passes the check', 485, 456, { size: 15 });
      });
    }, { st: 0 });
    s.step('**A language model that fits on a page** (ours). Tokens: 1, 2 and eos. After every prefix the reference policy gives them 0.5, 0.3 and 0.2, and three digits are the limit. That makes 15 responses. The verifier pays 1 if the digits add up to 3.');
    s.step('**Token by token, an MDP.** The state is the prompt with the tokens so far. An action adds one token, and the next state is certain. The reward waits for the last token. This response has probability 0.5 · 0.3 · 0.2 = 0.03.', t => go(t, L, 1));
    s.step('In this view every prefix has a value: the chance of success from there on. After “1” it is 0.31, after “2” only 0.1. Backed up to the prompt they give 0.185.', t => go(t, L, 2));
    s.step('**Whole responses, a bandit.** Forget the tree. The prompt is the only state, and there are fifteen actions with these probabilities. Three of them pay, and together they have 0.185 again.', t => go(t, L, 3));
    s.step('The digits can be read as a thought and their sum as the answer. The policy does not read the prompt yet, so its chance depends on the sum we ask for: “make 4” succeeds in 24 percent of the draws, “make 6” in 2.7 percent.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: Bradley-Terry
  (function bt() {
    const s = new Scene('#s-bt', { height: 480 });
    const it = ['12', '111', 'eos', '11'], truth = [1, 0.5, 0, -1], pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], fit = D.bt.fit;
    const X = v => 560 + 280 * v, cx = [150, 370, 150, 370], cy = [130, 130, 340, 340];
    const sig = z => 1 / (1 + Math.exp(-z));
    const A = F.axes({ x: 90, y: 70, w: 520, h: 320, xr: [-2, 6], yr: [0, 1], xt: [-2, 0, 2, 4, 6], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'score of the winner minus score of the loser', fx: v => fx(v, 0), fy: v => fx(v, 2) });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['100 comparisons of each pair', 'scores that explain the counts', 'a constant added to all scores', 'two groups that were never compared', 'a response that always wins', 'p. 148: two objectives for one pair']);
      const net = (ps, col) => {
        ps.forEach(([i, j]) => { const n = pairs.findIndex(q => q[0] === i && q[1] === j), w = D.bt.wins[n]; seg(ctx, cx[i], cy[i], cx[j], cy[j], C.GREY_D, { width: 2 });
          const f = i + j === 3 && (i === 0 || i === 1) ? 0.3 : 0.5, x = cx[i] + (cx[j] - cx[i]) * f, y = cy[i] + (cy[j] - cy[i]) * f; rect(ctx, x - 34, y - 12, 68, 24, C.BG, 1); mono(ctx, `${w} : ${100 - w}`, x, y, { size: 14.5, color: K.rew }); });
        it.forEach((n, i) => { ctx.save(); ctx.fillStyle = C.BG; ctx.beginPath(); ctx.arc(cx[i], cy[i], 28, 0, 7); ctx.fill(); ctx.restore(); node(ctx, cx[i], cy[i], n, { r: 28, size: 16, font: 'mono', color: col || K.act }); });
      };
      fade(ctx, W(p, 0), () => { net(pairs);
        F.facts(ctx, 530, 90, 380, [['12: right, two digits', '1.0', K.rew], ['111: right, three digits', '0.5', K.rew], ['eos: wrong, no digits', '0', K.rew], ['11: wrong, two digits', '−1.0', K.rew]], { title: 'the raters’ true scores (ours, simulated)', size: 15, lh: 34 });
        tx(ctx, 'the first number counts wins of the upper one,', 720, 310, { size: 14.5 }); tx(ctx, 'or of the left one in the same row', 720, 332, { size: 14.5 }); });
      const line = (y, vals, col, name, shift, below) => { seg(ctx, 180, y, 930, y, C.GREY_D, { width: 1.6 }); tx(ctx, name, 24, y, { size: 15, color: col, align: 'left' }); vals.forEach((v, i) => { const x = X(v) - shift; dot(ctx, x, y, col, 7); mono(ctx, it[i], x, y - 19, { size: 14.5, color: C.WHITE }); mono(ctx, below(v), x, y + 21, { size: 14, color: col }); }); };
      fade(ctx, W(p, 1), () => { line(130, truth, K.rew, 'true, eos = 0', 0, v => fx(v, 1)); line(230, fit, K.val, 'fitted, eos = 0', 0, v => fx(v, 2));
        F.facts(ctx, 250, 300, 460, [['P(12 beats 111) = σ(0.65 − 0.17)', '0.62', K.val], ['counted', '0.61', K.rew], ['standard deviation of a fitted score', '0.15 to 0.17', C.WHITE]], { size: 15, lh: 32 }); });
      fade(ctx, W(p, 2), () => { line(130, fit, K.val, 'fitted', 0, v => fx(v, 2)); line(240, fit, K.val, 'plus 5', 0, v => fx(v + 5, 2));
        F.facts(ctx, 250, 310, 460, [['log-likelihood, fitted', '−343.98'], ['log-likelihood, plus 5', '−343.98'], ['every difference', 'unchanged']], { size: 15, lh: 32 }); });
      fade(ctx, W(p, 3), () => { net([[0, 1], [2, 3]]);
        F.facts(ctx, 530, 100, 390, [['12 leads 111 by', '0.45', K.val], ['eos leads 11 by', '1.45', K.val], ['12 leads eos by', 'no data', K.bad], ['log-likelihood', '−115.50'], ['with eos and 11 raised by 3', '−115.50']], { title: 'what the data say', size: 15, lh: 34 }); });
      fade(ctx, W(p, 4), () => { A.draw(ctx); const pts = []; for (let z = -2; z <= 6.001; z += 0.05) pts.push([z, sig(z)]); F.polyline(ctx, A, pts, K.val);
        tx(ctx, 'P(it wins)', A.X(-1.9), A.Y(0.42), { size: 14.5, color: K.val, align: 'left' });
        F.facts(ctx, 650, 110, 286, [['lead 5', '−0.672'], ['lead 10', '−0.005'], ['lead 20', '−0.000'], ['best lead', 'infinite', K.bad]], { title: 'log-likelihood of 100 wins', size: 15, lh: 34 }); });
      fade(ctx, W(p, 5), () => { const B = F.axes({ x: 90, y: 70, w: 520, h: 320, xr: [-2, 6], yr: [0, 1], xt: [-2, 0, 2, 4, 6], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'score gap', fx: v => fx(v, 0), fy: v => fx(v, 2) }); B.draw(ctx);
        const a = [], b = []; for (let z = -2; z <= 6.001; z += 0.05) { a.push([z, 0.7 * sig(z) + 0.3 * sig(-z)]); b.push([z, Math.exp(0.7 * Math.log(sig(z)) + 0.3 * Math.log(sig(-z)))]); }
        F.polyline(ctx, B, a, K.bad); F.polyline(ctx, B, b, K.val); seg(ctx, B.X(0.847), B.Y(0), B.X(0.847), B.Y(0.543), K.hi, { dash: [5, 5] }); dot(ctx, B.X(0.847), B.Y(0.543), K.hi, 6); mono(ctx, '0.85', B.X(0.847) + 26, B.Y(0.05), { size: 14.5, color: K.hi });
        tx(ctx, 'mean of the probability (6.3)', B.X(5.9), B.Y(0.75), { size: 14.5, color: K.bad, align: 'right' }); tx(ctx, 'mean of its log (6.5), shown as exp', B.X(5.9), B.Y(0.07), { size: 14.5, color: K.val, align: 'right' });
        F.facts(ctx, 650, 110, 286, [['one is preferred', '70 of 100', K.rew], ['(6.5) peaks at', 'log(7/3)', K.val], ['there σ is', '0.70', K.val], ['(6.3) peaks at', 'infinity', K.bad]], { size: 15, lh: 34 }); });
    }, { st: 0 });
    s.step('**From comparisons to scores.** Four responses to “make 3”. Simulated raters like right answers and dislike length. They choose with the Bradley-Terry probabilities (6.1), one hundred times for each pair. The reward model will see only the counts.');
    s.step('Maximum likelihood finds the scores. We put eos at 0. The fit has the right order and is off by up to 0.35. If we repeat the whole experiment, a fitted score scatters with a standard deviation of 0.15 to 0.17.', t => go(t, L, 1));
    s.step('**Not identified: the level.** Add 5 to all four scores. Every difference stays, so does the likelihood. The raters’ data fix the scores of one prompt only up to a constant, and each prompt has its own.', t => go(t, L, 2));
    s.step('**Not identified: groups without a comparison between them.** With only these two pairs the lower one can slide against the upper one at no cost. Here a network’s reward would come from its inductive bias, and not from the raters.', t => go(t, L, 3));
    s.step('**No finite answer: a response that won every time.** Its lead can always grow a little and raise the likelihood. In practice a penalty on the size of the scores, or early stopping, decides where it ends.', t => go(t, L, 4));
    s.step('**The log matters.** The raters prefer one response in 70 of 100 cases. The mean log-probability (6.5) peaks at the gap that predicts 0.70. The mean probability (6.3) keeps growing and calls the winner certain.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: one gradient, two ways to compute it
  (function grad() {
    const s = new Scene('#s-grad', { height: 490 });
    const push = (ctx, x, y, v, sc, color, dig = 4) => { rect(ctx, x + Math.min(0, v * sc), y - 11, Math.abs(v * sc), 22, color); seg(ctx, x, y - 16, x, y + 16, C.GREY_C, { width: 1.3 }); mono(ctx, sg(v, dig), x + (v < 0 ? 12 : -12), y, { size: 15, color, align: v < 0 ? 'left' : 'right' }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, j => ['token', 'response', 'both', 'token', 'token'][j]);
      head(ctx, p, ['∂J/∂(logits of the first token)', 'the same three numbers from whole responses', 'all 21 logits, both ways', 'one sample: 1, 2, eos, reward 1', 'noise of the estimate from one response'], 570);
      fade(ctx, W(p, 0), () => {
        table(ctx, [['first token', 'π', 'Q', 'Q − V', 'π · (Q − V)'], [['1', K.act], ['0.5', K.pol], ['0.31', K.val], ['+0.125', K.adv], ''], [['2', K.act], ['0.3', K.pol], ['0.10', K.val], ['−0.085', K.adv], ''], [['eos', K.act], ['0.2', K.pol], ['0', K.val], ['−0.185', K.adv], '']], [90, 250, 360, 480, 730], 110, 70, { size: 16.5, first: 'mono' });
        D.grad.slice(0, 3).forEach((v, i) => push(ctx, 730, 180 + 70 * i, v, 2200, K.pol));
        tx(ctx, 'V(prompt) = 0.185', 420, 400, { size: 16, color: K.val }); tx(ctx, 'the three pushes add up to 0', 730, 400, { size: 15 });
      });
      fade(ctx, W(p, 1), () => {
        const col = v => [sg(v, 4), K.pol];
        table(ctx, [['response', 'π(response) · R', 'token 1', 'token 2', 'eos'], [['12', K.act], ['0.030', K.rew], col(0.015), col(-0.009), col(-0.006)], [['111', K.act], ['0.125', K.rew], col(0.0625), col(-0.0375), col(-0.025)], [['21', K.act], ['0.030', K.rew], col(-0.015), col(0.021), col(-0.006)], ['12 others', ['0', K.rew], '0', '0', '0'], [['sum', K.hi], '', ['+0.0625', K.hi], ['−0.0255', K.hi], ['−0.0370', K.hi]]], [80, 330, 520, 680, 840], 100, 50, { size: 16, first: 'mono' });
        seg(ctx, 70, 325, 900, 325, C.GREY_C); tx(ctx, 'a row is π(response) · R · (1 for its first token, else 0, minus π)', 480, 410, { size: 15 });
      });
      fade(ctx, W(p, 2), () => {
        const w = 115, x0 = 130;
        PRE.forEach((a, i) => { mono(ctx, a || 'start', x0 + (i + 0.5) * w, 78, { size: 15, color: K.state }); });
        TOK.forEach((t, j) => { mono(ctx, t, 100, 140 + 78 * j, { size: 16, color: K.act }); PRE.forEach((a, i) => { const v = D.grad[3 * i + j], x = x0 + i * w; panel(ctx, x + 4, 106 + 78 * j, w - 8, 68, { color: C.GREY_D, radius: 5 }); mono(ctx, sg(v, 4), x + w / 2, 128 + 78 * j, { size: 15, color: K.val }); mono(ctx, sg(v, 4), x + w / 2, 154 + 78 * j, { size: 15, color: K.pol }); }); });
        F.legend(ctx, 260, 372, [{ label: 'sum over prefixes and tokens', color: K.val, swatch: true }, { label: 'sum over whole responses', color: K.pol, swatch: true }], { size: 15 });
        tx(ctx, 'largest difference of the two: 3.5e−18, rounding only', 480, 412, { size: 15 });
      });
      fade(ctx, W(p, 3), () => {
        ['make 3', '1', '2', 'eos'].forEach((t, i) => { const x = 260 + 170 * i; panel(ctx, x - 55, 70, 110, 38, { color: i ? K.act : K.state, fill: i ? K.act : K.state, fillAlpha: 0.16, radius: 7 }); mono(ctx, t, x, 89, { size: 16, color: C.WHITE }); });
        tx(ctx, 'value before', 40, 150, { size: 15, color: K.val, align: 'left' }); ['0.185', '0.31', '0.2'].forEach((v, i) => mono(ctx, v, 430 + 170 * i, 150, { size: 16, color: K.val }));
        tx(ctx, 'value after', 40, 186, { size: 15, color: K.val, align: 'left' }); ['0.31', '0.2', '1'].forEach((v, i) => mono(ctx, v, 430 + 170 * i, 186, { size: 16, color: K.val }));
        tx(ctx, 'credit per token', 40, 256, { size: 15, color: K.adv, align: 'left' }); [0.125, -0.11, 0.8].forEach((v, i) => { rect(ctx, 400 + 170 * i, 262 - Math.max(0, v * 70), 60, Math.abs(v * 70), K.adv); mono(ctx, sg(v, 3), 430 + 170 * i, 288, { size: 16, color: K.adv }); });
        tx(ctx, 'credit per response', 40, 372, { size: 15, color: K.adv, align: 'left' }); [0, 1, 2].forEach(i => { rect(ctx, 400 + 170 * i, 385 - 0.815 * 70, 60, 0.815 * 70, K.adv); mono(ctx, '+0.815', 430 + 170 * i, 402, { size: 16, color: K.adv }); });
        tx(ctx, '0.125 − 0.110 + 0.800 = 0.815 = R − V(prompt)', 600, 446, { size: 15.5 });
      });
      fade(ctx, W(p, 4), () => {
        const names = ['R for every token', 'R − V(prompt) for every token', 'R − V(prefix)', 'V(after) − V(before)'];
        D.noise1.forEach((v, i) => { const y = 100 + 72 * i; tx(ctx, names[i], 340, y, { size: 16, align: 'right', color: i === 0 ? K.rew : K.adv }); rect(ctx, 360, y - 16, v * 130, 32, K.adv); mono(ctx, fx(v), 372 + v * 130, y, { size: 16, color: C.WHITE, align: 'left' }); });
        seg(ctx, 360, 70, 360, 345, C.GREY_C); tx(ctx, 'root of the total variance, in lengths of the true gradient', 560, 385, { size: 15 }); tx(ctx, 'exact, by listing the 15 responses; all four have the same mean', 560, 412, { size: 15 });
      });
    }, { st: 0 });
    s.step('**Token view.** The policy gradient theorem for softmax logits: probability times advantage, at each prefix, times the chance of getting there. At the prompt that chance is 1. A first token “1” raises the odds, “2” and eos lower them.');
    s.step('**Response view.** Now the action is a whole response. Only three responses have a reward. Each pushes its own first token up and all others down. The sums in yellow are the numbers of the token view.', t => go(t, L, 1));
    s.step('The same holds for every logit after every prefix. It has to: both are the derivative of one function J(θ). In code, the log-probability of a response is the sum of the log-probabilities of its tokens.', t => go(t, L, 2));
    s.step('**A sample can be credited in two ways.** The value of the prefix changes with each token, and the exact token view pays each token its own change. The second token, “2”, lowered the chance of success. The bandit view gives all three tokens the total.', t => go(t, L, 3));
    s.step('Same mean, different noise. A baseline for the prompt helps a little here, one for each prefix no more than that. Exact credit for each token cuts the noise from 3.43 to 2.29. It needs values that a real system has to estimate.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: the KL-regularised optimum
  (function tilt() {
    const s = new Scene('#s-tilt', { height: 480 });
    const T = D.tilt, all = { x: 60, w: 860 };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, j => (j === 4 ? 'token' : 'response'));
      head(ctx, p, ['the reference policy and a graded reward', 'multiply by exp(R/β), β = 0.5', 'divide by the sum Z = 1.07', 'three settings of β', 'the same KL, token by token', 'the penalty with the KL turned round']);
      const rewards = y => { tx(ctx, 'R', 34, y, { size: 15, color: K.rew }); D.gold.forEach((v, i) => mono(ctx, fx(v, 1), all.x + (i + 0.5) * all.w / 15, y, { size: 14.5, color: K.rew })); };
      fade(ctx, W(p, 0), () => { rewards(70); fifteen(ctx, { ...all, y: 110, h: 280, max: 0.4, vals: D.P, color: () => K.off, dig: 3 }); tx(ctx, 'R = 2 if the sum is 3, minus 0.5 for every digit. Its mean under the reference is −0.61', 480, 444, { size: 15 }); });
      fade(ctx, W(p, 1), () => { rewards(70); fifteen(ctx, { ...all, y: 110, h: 280, max: 0.4, vals: D.w05, ref: D.P, color: () => K.rew, vmin: 0.0005, dig: 3 }); F.legend(ctx, 250, 444, [{ label: 'π_{ref}', color: K.off, swatch: true }, { label: 'π_{ref} · exp(R / 0.5), not normalised', color: K.rew, swatch: true }], { size: 15 }); });
      fade(ctx, W(p, 2), () => { fifteen(ctx, { ...all, y: 60, h: 290, max: 0.4, vals: T['0.5'].q, ref: D.P, dig: 3 }); F.legend(ctx, 60, 404, [{ label: 'π_{ref}', color: K.off, swatch: true }, { label: 'π*', color: K.pol, swatch: true }], { size: 15 });
        tx(ctx, 'E[R] − β KL = 0.510 − 0.5 · 0.951 = 0.034 = β log Z', 590, 404, { size: 15.5, color: C.WHITE }); tx(ctx, 'for π = π_{ref} the objective is −0.606', 590, 432, { size: 15 }); });
      fade(ctx, W(p, 3), () => ['2', '0.5', '0.1'].forEach((b, i) => { const y = 60 + 128 * i; fifteen(ctx, { x: 60, w: 640, y, h: 88, max: 0.55, vals: T[b].q, ref: D.P, values: false, labels: i === 2 }); math(ctx, 'β = ' + b, 720, y + 18, { size: 17, align: 'left' }); mono(ctx, 'E[R] = ' + fx(T[b].R), 720, y + 46, { size: 15, color: K.rew, align: 'left' }); mono(ctx, 'KL   = ' + fx(T[b].kl), 720, y + 70, { size: 15, color: K.off, align: 'left' }); }));
      fade(ctx, W(p, 4), () => {
        const rows = [['prefix', 'visits under π*', 'KL of the next token', 'product']].concat(PRE.map((a, i) => [[a || 'start', K.state], [fx(D.chain.reach[i], 3), K.pol], [fx(D.chain.tok[i], 3), K.off], [fx(D.chain.per[i], 3), K.off]]));
        table(ctx, rows, [150, 370, 580, 780], 76, 40, { size: 16, first: 'mono' }); seg(ctx, 140, 380, 840, 380, C.GREY_C); tx(ctx, 'sum = KL of the whole responses', 150, 408, { size: 16, align: 'left' }); mono(ctx, '0.951', 780, 408, { size: 16, color: K.hi });
      });
      fade(ctx, W(p, 5), () => { const m = i => all.x + (i + 0.5) * all.w / 15, H = v => v / 0.4 * 270, b = 340;
        lab.forEach((n, i) => { rect(ctx, m(i) - 22, b - H(T['0.5'].q[i]), 21, H(T['0.5'].q[i]), K.pol); rect(ctx, m(i) + 1, b - H(D.fwd.q[i]), 21, H(D.fwd.q[i]), K.model); mono(ctx, n, m(i), b + 16, { size: 13.5 }); }); seg(ctx, all.x, b, all.x + all.w, b, C.GREY_C);
        F.legend(ctx, 140, 392, [{ label: 'penalty 0.5 · KL(π || π_{ref}), as in (6.48)', color: K.pol, swatch: true }, { label: 'penalty 0.5 · KL(π_{ref} || π)', color: K.model, swatch: true }], { size: 15 });
        tx(ctx, 'smallest π / π_{ref}: 0.05 against 0.20.   Largest: 6.9 against 10.8', 480, 430, { size: 15.5 }); });
    }, { st: 0 });
    s.step('**What we want:** high reward without leaving the reference policy. The reward is now graded, right and short. The best answers, 12 and 21, are rare under the reference, and the common ones are poor.');
    s.step('**The recipe of (6.41).** Multiply each probability by exp(R/β). Compare with the outline: 12 and 21 grow by e² = 7.4, 111 by e = 2.7, eos stays, and the wrong long ones all but vanish.', t => go(t, L, 1));
    s.step('Divide by Z and the result is a policy. No other policy has a larger E[R] − β KL(π || π<sub>ref</sub>), and the value reached is β log Z. A response that the reference cannot produce keeps probability 0, whatever its reward.', t => go(t, L, 2));
    s.step('**β sets the exchange rate.** At 2 the policy moves little. At 0.1 only the two best responses are left, with equal shares, because they were equally likely before. The reward goes up and the KL is the price.', t => go(t, L, 3));
    s.step('**The token view of the penalty.** Take the KL of the next-token distributions at each prefix and weight it with the visits of π*. The sum is the KL of the whole responses, 0.951. So a penalty per token and a penalty per response are one thing, if the visits come from the policy.', t => go(t, L, 4));
    s.step('**The order in the KL matters.** With π<sub>ref</sub> first, the optimum is another policy: it punishes dropping a response, and hardly minds piling up mass. With π first, as in (6.48), the penalty is paid where the new policy goes.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: one group, five advantages, with code
  (function group() {
    const s = new Scene('#s-group', { width: 660, height: 480, code: { title: 'One prompt, J responses, rewards R[0..J−1]', lang: 'py',
      lines: [['1', 'mu = mean(R)'], ['2', 'A = R                       # REINFORCE'], ['3', 'A = R - V                   # critic (PPO)'], ['4', 'A = R - mu                  # Dr. GRPO'], ['5', 'A = R - (sum(R) - R)/(J-1)  # RLOO'], ['6', 'A = (R - mu)/(std(R) + eps) # GRPO']],
      vars: { R: K.rew, V: K.val, A: K.adv, mu: K.rew } } });
    const names = ['111', 'eos', '112', '2'], how = ['', 'REINFORCE', 'critic, V = 0.185', 'Dr. GRPO', 'RLOO', 'GRPO'];
    const rows = [[1, 0, 0, 0], [1, 0, 0, 0], [0.815, -0.185, -0.185, -0.185], [0.75, -0.25, -0.25, -0.25], [1, -1 / 3, -1 / 3, -1 / 3], [Math.sqrt(3), -1 / Math.sqrt(3), -1 / Math.sqrt(3), -1 / Math.sqrt(3)]];
    const xs = [150, 280, 410, 540];
    const heads = (ctx, R) => { names.forEach((n, i) => { if (R.names) mono(ctx, R.names[i], xs[i], 66, { size: 17, color: K.act }); mono(ctx, 'R = ' + R[i], xs[i], 94, { size: 15.5, color: K.rew }); }); };
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['prompt “make 3”, J = 4', '', '', '', '', '', 'all wrong', 'all right'], 440);
      fade(ctx, only(p, [0, 1, 2, 3, 4, 5]), () => heads(ctx, Object.assign([1, 0, 0, 0], { names })));
      fade(ctx, W(p, 0), () => F.facts(ctx, 130, 150, 420, [['mean of the group', '0.25', K.rew], ['mean of the other three, for 111', '0', K.rew], ['mean of the other three, for the rest', '1/3', K.rew], ['standard deviation, divisor J', '0.433', K.rew], ['true value of the prompt', '0.185', K.val]], { size: 15.5, lh: 38 }));
      [1, 2, 3, 4, 5].forEach(j => fade(ctx, W(p, j), () => {
        const z = 300, sc = 90; tx(ctx, how[j], 330, 130, { size: 17, color: C.WHITE });
        seg(ctx, 80, z, 610, z, C.GREY_C, { width: 1.4 });
        rows[j].forEach((v, i) => { rect(ctx, xs[i] - 34, v > 0 ? z - v * sc : z, 68, Math.abs(v * sc), K.adv); mono(ctx, sg(v, 3), xs[i], v > 0 ? z - v * sc - 13 : z - v * sc + 15, { size: 16, color: K.adv }); });
        tx(ctx, ['', 'three silent responses, sum 1', 'sum 0.26; the push depends on a learned V', 'sum 0', 'sum 0; Dr. GRPO times 4/3', 'sum 0; Dr. GRPO divided by 0.433'][j], 330, 410, { size: 15.5 });
      }));
      [6, 7].forEach(j => fade(ctx, W(p, j), () => { const o = j === 7;
        heads(ctx, o ? [1, 1, 1, 1] : [0, 0, 0, 0]);
        table(ctx, [['method', 'advantage of each response'], ['REINFORCE', [o ? '+1' : '0', K.adv]], ['critic', [o ? '+0.815' : '−0.185', K.adv]], ['Dr. GRPO', ['0', K.adv]], ['RLOO', ['0', K.adv]], ['GRPO', [o ? '0 / (0 + eps) = 0' : '0 / (0 + eps) = 0', K.adv]]], [130, 420], 150, 44, { size: 16.5 });
        tx(ctx, o ? 'happens with probability 0.001 here, and 0.66 once p = 0.9' : 'happens with probability 0.44 for this prompt', 330, 420, { size: 15.5 }); }));
    }, { st: 0 });
    const T = (hl, tok, A) => ({ hl, tok, watch: { mu: '0.25', V: '0.185' }, trace: A });
    s.step('**One group.** Four responses drawn for the same prompt, one of them right. All methods of this section turn the four rewards into four advantages and then do the same thing: add up advantage times ∇log π(response).', { hl: ['1'], tok: ['mu', 'R'], watch: { mu: '0.25', V: '0.185' }, trace: '' });
    s.step('**REINFORCE** without a baseline. Only the success pushes. With rewards 0 and 1 a wrong answer is never pushed down directly.', T(['2'], ['R'], 'A = 1, 0, 0, 0'), t => go(t, L, 1));
    s.step('**A critic**, as in the bandit form of PPO. It subtracts what the prompt is worth. We give it the exact value, 0.185. In a real system a second network has to learn it.', T(['3'], ['V'], 'A = 1 − 0.185, 0 − 0.185, ...'), t => go(t, L, 2));
    s.step('**Dr. GRPO.** The group’s own mean replaces the critic. Each response is part of the mean it is compared with, so all advantages come out too small, on average by the factor 3/4.', T(['4'], ['mu'], 'A = 1 − 0.25, 0 − 0.25, ...'), t => go(t, L, 3));
    s.step('**RLOO.** Compare each response with the mean of the others: 0 for the success, 1/3 for the failures. This baseline does not contain the response itself. The result is the previous one times J/(J − 1).', T(['5'], ['R'], 'A = 1 − 0, 0 − 1/3, ...'), t => go(t, L, 4));
    s.step('**GRPO.** Divide by the group’s standard deviation. We use the divisor J. Then one success among J always gets √(J − 1), here √3 = 1.73, however hard the prompt is. With J − 1 it gets 1.50.', T(['6'], ['mu', 'R'], 'A = 0.75/0.433, −0.25/0.433, ...'), t => go(t, L, 5));
    s.step('**All rewards equal, all wrong.** The three group methods say nothing. In GRPO the small eps saves the division. REINFORCE says nothing either. Only the critic pushes: this response was worse than usual.', { hl: ['4', '5', '6'], tok: ['mu'], watch: { mu: '0', V: '0.185' }, trace: 'mu = 0, std = 0' }, t => go(t, L, 6));
    s.step('**All right.** The group methods are silent again. REINFORCE pushes all four up at full strength, although nothing was learned about which is better. That adds noise once a prompt is easy.', { hl: ['4', '5', '6'], tok: ['mu'], watch: { mu: '1', V: '0.185' }, trace: 'mu = 1, std = 0' }, t => go(t, L, 7));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: clouds of estimates
  (function cloud() {
    const s = new Scene('#s-cloud', { height: 510 });
    const A = F.axes({ x: 80, y: 56, w: 500, h: 380, xr: [-0.6, 0.6], yr: [-0.6, 0.6], xt: [-0.6, -0.3, 0, 0.3, 0.6], yt: [-0.6, -0.3, 0, 0.3, 0.6], xlab: 'push on the logit of a first token 1', ylab: 'push on the logit of a first token 2', fx: v => fx(v, 1), fy: v => fx(v, 1), ylabDx: 48, gridX: true });
    const Z = F.axes({ x: 90, y: 60, w: 500, h: 370, xr: [0, 0.12], yr: [-0.06, 0.02], xt: [0, 0.04, 0.08, 0.12], yt: [-0.06, -0.04, -0.02, 0, 0.02], xlab: 'push on the logit of a first token 1', ylab: 'push on the logit of a first token 2', fx: v => fx(v, 2), fy: v => fx(v, 2), ylabDx: 58, gridX: true });
    const H = ['reinforce', 'critic', 'rloo', 'grpo'], N = ['REINFORCE', 'critic', 'RLOO', 'GRPO'], U = (l, h) => D.upd[`${l}|${h}`];
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['REINFORCE, 300 groups of four', 'exact critic, the same 300 groups', 'RLOO, the same 300 groups', 'GRPO, σ with divisor J, the same 300 groups', 'exact mean updates, enlarged, σ with divisor J', 'noise relative to the mean update'], 580);
      [0, 1, 2, 3].forEach(j => fade(ctx, W(p, j), () => {
        A.draw(ctx); seg(ctx, A.X(0), A.y, A.X(0), A.y + A.h, C.GREY_D); seg(ctx, A.x, A.Y(0), A.x + A.w, A.Y(0), C.GREY_D);
        D.cloud[H[j]].forEach(([a, b]) => { ctx.save(); ctx.globalAlpha *= 0.4; dot(ctx, A.X(a), A.Y(b), K.adv, 4.5); ctx.restore(); });
        const g = D.grad, m = U('p = 0.185', H[j]).root; vec(ctx, A.X(0), A.Y(0), A.X(m[0]), A.Y(m[1]), K.hi, { width: 3.6, head: 10 });
        const u = U('p = 0.185', H[j]);
        F.facts(ctx, 620, 80, 320, [['length of the mean', fx(u.len) + ' |∇J|', K.hi], ['direction, cosine with ∇J', fx(u.cos, 3), K.hi], ['noise / length of the mean', fx(u.noise), K.adv]], { title: 'exact, all 21 logits', size: 15, lh: 36 });
        tx(ctx, 'pink: simulated updates, one per group', 780, 270, { size: 14.5, color: K.adv }); tx(ctx, 'yellow: the exact mean update', 780, 296, { size: 14.5, color: K.hi });
        tx(ctx, 'brighter dots: several groups at one place', 780, 322, { size: 14.5 }); return g;
      }));
      fade(ctx, W(p, 4), () => {
        Z.draw(ctx); const ar = (m, c, w = 3) => vec(ctx, Z.X(0), Z.Y(0), Z.X(m[0]), Z.Y(m[1]), c, { width: w, head: 11 });
        ar(U('p = 0.185', 'grpo').root, K.adv); ar(D.grad, K.hi, 4.4); ar(U('p = 0.185', 'dr_grpo').root, K.val, 3); ar(U('p = 0.185', 'grpo/len').root, K.bad, 3);
        tx(ctx, 'GRPO', Z.X(0.1039) + 8, Z.Y(-0.0424) + 12, { size: 15, color: K.adv, align: 'left' }); tx(ctx, '∇J, REINFORCE, critic, RLOO', Z.X(0.0625) + 10, Z.Y(-0.0255) - 10, { size: 15, color: K.hi, align: 'left' }); tx(ctx, 'Dr. GRPO', Z.X(0.0469) - 10, Z.Y(-0.0191) + 26, { size: 15, color: K.val, align: 'right' }); tx(ctx, 'GRPO with 1/|a|', Z.X(0.0471) + 10, Z.Y(0.0037) - 6, { size: 15, color: K.bad, align: 'left' });
        table(ctx, [['', 'length', 'cosine'], [['GRPO', K.adv], '1.66', '1.000'], [['Dr. GRPO', K.val], '0.75', '1.000'], [['with 1/|a|', K.bad], '0.65', '0.886'], ['graded reward:', '', ''], [['GRPO', K.adv], '1.03', '0.996'], [['with 1/|a|', K.bad], '0.56', '0.801']], [640, 810, 900], 90, 40, { size: 15 });
      });
      fade(ctx, W(p, 5), () => {
        const top = 6; seg(ctx, 200, 70, 200, 420, C.GREY_C);
        N.forEach((n, i) => { const y = 100 + 84 * i; tx(ctx, n, 185, y + 14, { size: 16, align: 'right' }); [['p = 0.185', K.adv, 0], ['p = 0.9', K.off, 30]].forEach(([l, c, dy]) => { const v = U(l, H[i]).noise; rect(ctx, 200, y + dy - 13, v / top * 560, 26, c); mono(ctx, fx(v), 212 + v / top * 560, y + dy, { size: 15, align: 'left', color: c }); }); });
        F.legend(ctx, 260, 452, [{ label: 'the reference policy, p = 0.185', color: K.adv, swatch: true }, { label: 'a policy that succeeds with p = 0.9', color: K.off, swatch: true }], { size: 15 });
      });
    }, { st: 0 });
    s.step('**One dot is the update from one group.** The rewards are 0 and 1, and we show two of the 21 logits. The yellow arrow is the exact mean, found by listing all 50,625 groups. For REINFORCE it is ∇J. A single group says little about it.');
    s.step('**With the exact value as baseline** the mean is the same. The noise falls from 1.91 to 1.71 times the length of the gradient. Groups without a success now push as well.', t => go(t, L, 1));
    s.step('**RLOO** has the same mean again. Its noise, 2.03, is larger than that of plain REINFORCE. With four samples the baseline is itself a noisy number.', t => go(t, L, 2));
    s.step('**GRPO** points in the same direction on average, with 1.66 times the length (1.44 with the divisor J − 1). For rewards of 0 and 1 the division by σ changes no direction within one prompt.', t => go(t, L, 3));
    s.step('**Two real biases of direction.** With a graded reward the division turns the mean a little, cosine 0.996. The factor 1/|a| in (6.21) turns it much more, 0.80 to 0.89: it pays short successes better than long ones. Dr. GRPO drops both.', t => go(t, L, 4));
    s.step('**The order depends on the prompt.** Once the policy succeeds in nine of ten draws, REINFORCE is the noisiest by far, 5.6 against 3.8 for RLOO. The critic is best in both cases, but we gave it the exact value.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: what the division does across prompts
  (function weight() {
    const s = new Scene('#s-weight', { height: 490 });
    const A = F.axes({ x: 90, y: 60, w: 560, h: 350, xr: [0, 1], yr: [0, 8], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 1, 2, 3, 4, 5, 6, 7, 8], xlab: 'p, the chance that a response to the prompt is right', fx: v => fx(v, 2), fy: v => fx(v, 0) });
    const line = J => D.w.p.map((q, i) => [q, D.w[J][i]]), lim = D.w.p.map(q => [q, 1 / Math.sqrt(q * (1 - q))]).filter(q => q[1] <= 8);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['k right answers out of 4, σ with divisor J', 'mean GRPO update = w(p) · ∇p, J = 4, divisor J', 'larger groups, divisor J', 'groups in which all rewards are equal', 'three objectives, seen as weights'], 560);
      fade(ctx, W(p, 0), () => {
        table(ctx, [['k right', 'A of a right one', 'A of a wrong one', 'σ', 'size of the update'], ...[0, 1, 2, 3, 4].map(m => { const f = m / 4, sd = Math.sqrt(f * (1 - f)); return [[String(m), K.rew], sd ? [sg((1 - f) / sd), K.adv] : '', sd ? [sg(-f / sd), K.adv] : '', [fx(sd, 3), K.rew], '']; })], [110, 270, 430, 560, 760], 90, 52, { size: 16, first: 'mono' });
        [0, 1, 2, 3, 4].forEach(m => { const sd = Math.sqrt(m / 4 * (1 - m / 4)); rect(ctx, 680, 142 + 52 * m - 12, sd * 300, 24, K.adv); }); seg(ctx, 680, 120, 680, 370, C.GREY_C);
        tx(ctx, 'mean update of the group = σ · (mean score of right responses − mean score of wrong ones)', 480, 420, { size: 15.5 });
      });
      fade(ctx, only(p, [1, 2]), () => {
        A.draw(ctx); seg(ctx, A.X(0), A.Y(1), A.X(1), A.Y(1), K.val, { width: 2.4 }); F.polyline(ctx, A, line('4'), K.adv, { width: 3 });
        tx(ctx, 'RLOO: 1', A.X(0.98), A.Y(1) + 15, { size: 14.5, color: K.val, align: 'right' });
      });
      fade(ctx, W(p, 1), () => {
        D.pt.forEach((q, i) => dot(ctx, A.X(q), A.Y(D.w.at['4'][i]), K.hi, 6)); tx(ctx, 'J = 4', A.X(0.98), A.Y(2.05), { size: 14.5, color: K.adv, align: 'right' });
        table(ctx, [['prompt', 'p', 'w(p)'], ...D.pt.map((q, i) => ['make ' + (i + 1), [fx(q, 3), K.rew], [fx(D.w.at['4'][i]), K.adv]])], [690, 820, 905], 90, 40, { size: 15.5 }); tx(ctx, 'w(p) = E[σ] / (p (1 − p))', 805, 400, { size: 15.5 });
      });
      fade(ctx, W(p, 2), () => {
        F.polyline(ctx, A, line('8'), K.off, { width: 3 }); F.polyline(ctx, A, line('64'), K.model, { width: 3 }); F.polyline(ctx, A, lim, C.GREY_B, { dash: [6, 5], width: 2 });
        F.legend(ctx, 690, 100, [{ label: 'J = 4, ends at √3', color: K.adv }, { label: 'J = 8, ends at √7', color: K.off }, { label: 'J = 64, ends at √63', color: K.model }, { label: '1/√(p(1 − p))', color: C.GREY_B, dash: [6, 5] }], { vertical: true, size: 15, rowH: 32 });
        table(ctx, [['', 'J = 8', 'J = 64'], ['make 4', [fx(D.w.at['8'][3]), K.off], [fx(D.w.at['64'][3]), K.model]], ['make 6', [fx(D.w.at['8'][5]), K.off], [fx(D.w.at['64'][5]), K.model]]], [690, 820, 905], 270, 38, { size: 15.5 });
      });
      fade(ctx, W(p, 3), () => {
        D.pt.forEach((q, i) => { const x = 110 + 135 * i; [[4, K.adv, 0], [8, K.off, 46]].forEach(([J, c, dx]) => { const v = q ** J + (1 - q) ** J; rect(ctx, x + dx, 380 - v * 290, 40, v * 290, c); mono(ctx, fx(v), x + dx + 20, 368 - v * 290, { size: 14.5, color: c }); }); tx(ctx, 'make ' + (i + 1), x + 43, 400, { size: 15, color: K.state }); });
        seg(ctx, 90, 380, 910, 380, C.GREY_C); F.legend(ctx, 330, 444, [{ label: 'share of silent groups, J = 4', color: K.adv, swatch: true }, { label: 'J = 8', color: K.off, swatch: true }], { size: 15 });
      });
      fade(ctx, W(p, 4), () => {
        table(ctx, [['prompt', 'p', 'E[R], RLOO: 1', 'GRPO, large J: 1/√(p(1 − p))', 'log p(answer): 1/p'], ...D.pt.map((q, i) => ['make ' + (i + 1), [fx(q, 3), K.rew], ['1', K.val], [fx(D.w.inf[i], 1), K.adv], [fx(1 / q, 1), K.model]])], [90, 230, 380, 600, 830], 90, 46, { size: 15.5 });
        tx(ctx, 'factor in front of ∇p of each prompt', 480, 430, { size: 15.5 });
      });
    }, { st: 0 });
    s.step('**Rewards 0 and 1.** With k successes the advantages of GRPO depend on k only. The update of the group is σ times one fixed kind of vector: away from the wrong responses, towards the right ones. Unanimous groups give nothing.');
    s.step('Average over the groups and the direction is that of ∇p, exactly. The factor in front is **w(p)**. At J = 4 it lies between 1.62 and 1.73, so all six prompts are stretched by nearly the same amount, and the step size absorbs that.', t => go(t, L, 1));
    s.step('**The difficulty bias grows with the group.** The curve ends at √(J − 1) on both sides. With J = 64, “make 6” gets 5.4 and “make 4” 2.3. The dashed limit is the slope of 2 arcsin √p: that is what GRPO climbs with large groups.', t => go(t, L, 2));
    s.step('**Silent groups.** For the hardest prompt nine groups in ten have no success and teach nothing. RLOO is just as silent there and still unbiased. Its rare successes come with a push that is large compared with the tiny gradient.', t => go(t, L, 3));
    s.step('**Which prompts count.** For one prompt all three rules agree on the direction. For several they trade them differently. Maximum likelihood of the right answers, with the usual log, cares most about the prompts that almost never succeed.', t => go(t, L, 4));
    s.done();
  })();
  // ------------------------------------------------------------------ Scene 8: estimators of the KL
  (function kest() {
    const s = new Scene('#s-k', { height: 490 });
    const q = D.tilt['0.5'].q, x0 = 60, w = 860, m = i => x0 + (i + 0.5) * w / 15;
    const lr = D.gold.map(v => (v - D.tilt['0.5'].obj) / 0.5);                    // log(pi*/ref) = (R - beta log Z)/beta
    const k3 = lr.map(v => Math.exp(-v) - 1 + v);
    const S = F.axes({ x: 100, y: 60, w: 520, h: 350, xr: [0, 1], yr: [0, 2.5], xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.5, 1, 1.5, 2, 2.5], xlab: 'KL(π || π_{ref}), for the optimum at β from 8 to 0.5', ylab: 'standard deviation of one sample', fx: v => fx(v, 2), fy: v => fx(v, 1), ylabDx: 54 });
    const B = F.axes({ x: 100, y: 60, w: 460, h: 350, xr: [-0.05, 0.15], yr: [-0.1, 0.15], xt: [-0.05, 0, 0.05, 0.1, 0.15], yt: [-0.1, -0.05, 0, 0.05, 0.1, 0.15], xlab: 'slope for the logit of a first token 1', ylab: 'slope for a first token 2', fx: v => fx(v, 2), fy: v => fx(v, 2), ylabDx: 60, gridX: true });
    const signed = (ctx, vals, z, sc, color, top) => { seg(ctx, x0, z, x0 + w, z, C.GREY_C); vals.forEach((v, i) => { const h = Math.min(Math.abs(v) * sc, top); rect(ctx, m(i) - 18, v > 0 ? z - h : z, 36, h, color); mono(ctx, fx(v, Math.abs(v) >= 10 ? 1 : 2), m(i), v >= 0 ? z - h - 11 : z + h + 13, { size: 13.5, color }); }); };
    const names = (ctx, y) => lab.forEach((n, i) => mono(ctx, n, m(i), y, { size: 13.5 }));
    const L = F.layer(s, (ctx, p) => {
      chip(ctx, p, () => 'response');
      head(ctx, p, ['q = π* at β = 0.5, p = π_{ref}', 'k1 = log(q/p), for each response', 'k3 = p/q − 1 + log(q/p)', 'noise of one sample', 'slopes when the samples are held fixed'], 560);
      fade(ctx, W(p, 0), () => { fifteen(ctx, { x: x0, w, y: 60, h: 290, max: 0.4, vals: q, ref: D.P, dig: 3 }); F.legend(ctx, 200, 410, [{ label: 'q, the policy we sample from', color: K.pol, swatch: true }, { label: 'p, the reference', color: K.off, swatch: true }], { size: 15 }); tx(ctx, 'KL(q || p) = 0.951', 740, 410, { size: 16, color: C.WHITE }); });
      fade(ctx, W(p, 1), () => { signed(ctx, lr, 200, 45, K.off, 200); names(ctx, 375); tx(ctx, 'mean under q: 0.951.   Standard deviation: 1.09', 480, 420, { size: 16 }); });
      fade(ctx, W(p, 2), () => { signed(ctx, k3, 350, 15, K.off, 270); names(ctx, 370); tx(ctx, 'mean under q: 0.951.   Standard deviation: 2.31', 480, 412, { size: 16 }); tx(ctx, 'k2 = ½ log(q/p)²: mean 1.046, standard deviation 0.93', 480, 442, { size: 15 }); });
      fade(ctx, W(p, 3), () => { S.draw(ctx); [K.act, K.val, K.off].forEach((c, i) => F.polyline(ctx, S, D.kfine.map(q => [q[0], q[i + 1]]), c, { width: 2.6 })); dot(ctx, S.X(D.kcross[0]), S.Y(D.kcross[1]), K.hi, 6.5);
        F.legend(ctx, 660, 90, [{ label: 'k1, unbiased', color: K.act }, { label: 'k2, biased', color: K.val }, { label: 'k3, unbiased', color: K.off }], { vertical: true, size: 15.5, rowH: 30 });
        F.facts(ctx, 650, 190, 290, [['k1 and k3 cross at KL', '0.61', K.hi], ['k3 at β = 0.25, KL 1.88', '26.5', K.off], ['k1 there', '1.17', K.act]], { size: 14.5, lh: 34 }); });
      fade(ctx, W(p, 4), () => { B.draw(ctx); const a = D.kgrad.g2, b = D.kgrad.g3; vec(ctx, B.X(0), B.Y(0), B.X(a[0]), B.Y(a[1]), K.val, { width: 3.6, head: 11 }); vec(ctx, B.X(0), B.Y(0), B.X(b[0]), B.Y(b[1]), K.off, { width: 3.6, head: 11 }); dot(ctx, B.X(0), B.Y(0), K.act, 7);
        tx(ctx, 'k2', B.X(a[0]) + 16, B.Y(a[1]) - 6, { size: 16, color: K.val }); tx(ctx, 'k3', B.X(b[0]) + 16, B.Y(b[1]) + 8, { size: 16, color: K.off }); tx(ctx, 'k1', B.X(0) - 18, B.Y(0) - 14, { size: 16, color: K.act });
        F.facts(ctx, 600, 100, 340, [['mean slope of k1', '0', K.act], ['mean slope of k2', '∇ KL(q || p)', K.val], ['mean slope of k3', '∇ KL(p || q)', K.off], ['cosine of the last two', '0.35', K.hi]], { title: 'exact, all 21 logits', size: 15, lh: 36 }); });
    }, { st: 0 });
    s.step('**The task:** estimate the KL of the trained policy from its reference with samples from the trained policy alone. Here both are listed, so we know the answer, 0.951. We compare three estimators of Schulman’s that the survey lists.');
    s.step('**k1** is the plain log-ratio of the sampled response. It is right on average, but single values are negative wherever the policy has lost probability. A negative distance looks odd in a log file and is no error.', t => go(t, L, 1));
    s.step('**k3** adds a term with mean 0 and is never negative. It is unbiased too. But for responses that the policy has almost given up, the value is huge: 17.4 for the wrong long ones, which are still drawn now and then.', t => go(t, L, 2));
    s.step('**Low variance has a condition.** While the policy is close to its reference, k3 is far less noisy than k1. Beyond a KL of 0.61, in this family of policies, it is noisier. For a KL per token, small as a rule, the condition is easier to meet.', t => go(t, L, 3));
    s.step('**As a loss they behave differently.** Differentiate each estimator and hold the samples fixed. k1 gives slope 0 on average. k3 gives the slope of the KL in the other order. The biased k2 gives exactly the slope we want. The survey’s advice for k2 rests on this.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: DPO
  (function dpo() {
    const s = new Scene('#s-dpo', { height: 490 });
    const seen = ['', '1', '2', '11', '111', '112', '121', '211'].map(at), Q = D.dpo, all = { x: 60, w: 860 }, m = i => 60 + (i + 0.5) * 860 / 15;
    const shade = (ctx, y, h) => Y.forEach((_, i) => { if (!seen.includes(i)) rect(ctx, m(i) - 27, y, 54, h, C.GREY_D, 0.35); });
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['reading the reward off the optimal policy, β = 0.5', 'DPO with all 105 pairs', 'only eight responses were ever compared', 'DPO on these 28 pairs', 'two policies with the same loss', 'two pairs in which one side always wins'], 570);
      fade(ctx, W(p, 0), () => {
        const rows = [['response', 'π*', 'π_{ref}', 'β log(π*/π_{ref})', '+ β log Z', 'R']].concat(['12', '111', '', '112'].map(y => { const i = at(y), b = D.gold[i] - 0.034; return [[y || 'eos', K.act], [fx(Q.star[i], 4), K.pol], [fx(D.P[i], 3), K.off], [sg(b, 3), K.adv], '+0.034', [fx(D.gold[i], 1), K.rew]]; }));
        table(ctx, rows, [90, 260, 390, 560, 720, 860], 90, 48, { size: 16.5, first: 'mono' });
        tx(ctx, '12 against 111:   β log-ratios differ by 0.966 − 0.466 = 0.5 = R(12) − R(111)', 480, 370, { size: 16, color: C.WHITE }); tx(ctx, 'β log Z is the same for all responses to a prompt, so it cancels', 480, 402, { size: 15.5 });
      });
      fade(ctx, W(p, 1), () => { fifteen(ctx, { ...all, y: 60, h: 290, max: 0.55, vals: Q.all.q, ref: Q.star, dig: 3 }); F.legend(ctx, 240, 408, [{ label: 'DPO, 4,000 updates', color: K.pol, swatch: true }, { label: 'closed form (6.41)', color: K.off, swatch: true }], { size: 15 }); tx(ctx, 'loss 0.54742', 740, 408, { size: 15.5, color: C.WHITE }); });
      fade(ctx, W(p, 2), () => { shade(ctx, 60, 312); fifteen(ctx, { ...all, y: 60, h: 290, max: 0.55, vals: D.P, color: () => K.off, dig: 3 }); tx(ctx, 'grey: never in a pair. The reference draws one of these with probability 0.24', 480, 408, { size: 15.5 }); tx(ctx, 'among them the two best responses, 12 and 21', 480, 436, { size: 15.5, color: K.rew }); });
      fade(ctx, W(p, 3), () => { shade(ctx, 60, 312); fifteen(ctx, { ...all, y: 60, h: 290, max: 0.55, vals: Q.seen.q, ref: Q.star, dig: 3 }); F.legend(ctx, 70, 408, [{ label: 'DPO on 28 pairs', color: K.pol, swatch: true }, { label: 'closed form (6.41)', color: K.off, swatch: true }], { size: 15 }); tx(ctx, 'P(12) + P(21): 0.060 before, 0.013 after, 0.414 in π*', 680, 408, { size: 15.5, color: K.bad }); });
      fade(ctx, W(p, 4), () => table(ctx, [['on these 28 pairs', 'what DPO found', 'π*'], ['loss', '0.58255', '0.58255'], ['share of the eight compared responses', [fx(Q.seen.mass, 2), K.pol], ['0.58', K.pol]], ['111 against eos, probability ratio', ['1.70', K.pol], ['1.70', K.pol]], ['E[R]', ['0.09', K.rew], ['0.51', K.rew]]], [140, 610, 790], 110, 62, { size: 17 }));
      fade(ctx, W(p, 5), () => {
        const A = D.always; table(ctx, [['updates', 'loss', '112', '122', '121', '222', 'E[R]'], ...A.map(o => [[o.n.toLocaleString('en-US'), C.WHITE], [fx(o.loss, 4), C.WHITE], [fx(o.q[at('112')], 3), K.pol], [fx(o.q[at('122')], 4), K.pol], [fx(o.q[at('121')], 3), K.pol], [fx(o.q[at('222')], 4), K.pol], [fx(o.R), K.rew]])], [80, 230, 370, 500, 630, 760, 880], 90, 50, { size: 16, first: 'mono' });
        tx(ctx, 'data: 112 always preferred to 122, 121 always preferred to 222. All four are wrong answers', 480, 420, { size: 15.5 });
      });
    }, { st: 0 });
    s.step('**The idea of DPO.** At the optimum the reward can be read off the policy: β log(π*/π<sub>ref</sub>) plus a constant. Bradley-Terry needs differences of rewards only, and the constant cancels. So the policy itself can serve as the reward model.');
    s.step('**With every pair compared**, minimising (6.45) by gradient descent on the token logits lands on the closed-form optimum. No reward model was fitted and no response was sampled. We used exact preference probabilities, as if the data were infinite.', t => go(t, L, 1));
    s.step('**Now a data set with gaps.** Pairs are made only from the eight unshaded responses. The raters never saw 12 or 21.', t => go(t, L, 2));
    s.step('**Inside the compared set** the proportions are those of π*. **Outside** the loss has no opinion. The share of 12 and 21 fell by almost 80 percent, although nobody disliked them: they share prefixes and probability mass with the others.', t => go(t, L, 3));
    s.step('The loss cannot tell this policy from π*. It is the same to five digits, and no policy can go lower. What happens outside the data was decided by the start, the shared logits and the optimiser. The true rewards differ a lot.', t => go(t, L, 4));
    s.step('**One-sided data.** If the winner always wins, the best gap is infinite. The loss goes to 0 and the policy never stops moving. Even one of the preferred responses, 121, loses nearly all its probability in the end.', t => go(t, L, 5));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: best of N, and two kinds of sharpening
  (function bon() {
    const s = new Scene('#s-bon', { height: 480 });
    const A = F.axes({ x: 100, y: 60, w: 520, h: 340, xr: [0, 3], yr: [-0.75, 1], xt: [0, 1, 2, 3], yt: [-0.5, 0, 0.5, 1], xlab: 'KL from the reference', ylab: 'E[R]', fx: v => fx(v, 0), fy: v => fx(v, 1), ylabDx: 52 });
    const whole = (() => { const a = D.P.map(v => v ** 4), z = a.reduce((x, y) => x + y, 0); return a.map(v => v / z); })();
    const token = (() => { const e = REF.map(v => v ** 4), z = e.reduce((x, y) => x + y, 0), t = e.map(v => v / z); return Y.map(y => [...y].reduce((a, c) => a * t[+c - 1], 1) * (y.length < 3 ? t[2] : 1)); })();
    const L = F.layer(s, (ctx, p) => {
      chip(ctx, p, () => 'response');
      head(ctx, p, ['draw 4 responses, keep the best', 'best of N against the optimal trade', 'the power 4, taken in two ways'], 560);
      fade(ctx, W(p, 0), () => { fifteen(ctx, { x: 60, w: 860, y: 60, h: 290, max: 0.4, vals: D.bon['4'].q, ref: D.P, dig: 3 }); F.legend(ctx, 200, 408, [{ label: 'best of 4, exact', color: K.pol, swatch: true }, { label: 'one draw from π_{ref}', color: K.off, swatch: true }], { size: 15 }); tx(ctx, 'E[R]: −0.61 → 0.28', 730, 408, { size: 16, color: K.rew }); });
      fade(ctx, W(p, 1), () => { A.draw(ctx); F.polyline(ctx, A, D.front, K.pol, { width: 2.8 });
        ['1', '2', '4', '8', '16', '64'].forEach(N => { const b = D.bon[N]; dot(ctx, A.X(b.kl), A.Y(b.R), K.rew, 6); tx(ctx, 'N = ' + N, A.X(b.kl) + 12, A.Y(b.R) + 16, { size: 14, color: K.rew, align: 'left' }); });
        table(ctx, [['N', 'best of N', 'tilted'], ...['2', '4', '8', '16'].map(N => [[N, C.WHITE], [fx(D.bon[N].R, 3), K.rew], [fx(D.bon[N].t, 3), K.pol]])], [680, 780, 890], 100, 42, { size: 15.5, first: 'mono' }); tx(ctx, 'E[R] at the same KL', 800, 320, { size: 15 }); tx(ctx, 'teal curve: (6.41) for all β', 800, 350, { size: 15, color: K.pol }); });
      fade(ctx, W(p, 2), () => { const m = i => 60 + (i + 0.5) * 860 / 15, b = 350, H = v => v / 0.8 * 280; lab.forEach((n, i) => { rect(ctx, m(i) - 22, b - H(whole[i]), 21, H(whole[i]), K.pol); rect(ctx, m(i) + 1, b - H(token[i]), 21, H(token[i]), K.model); mono(ctx, n, m(i), b + 16, { size: 13.5 }); }); seg(ctx, 60, b, 920, b, C.GREY_C);
        mono(ctx, '0.77', m(0) - 11, b - H(whole[0]) - 11, { size: 14.5, color: K.pol }); mono(ctx, '0.02', m(0) + 21, b - H(token[0]) - 11, { size: 14.5, color: K.model }); mono(ctx, '0.12', m(7) - 22, b - H(whole[7]) - 11, { size: 14.5, color: K.pol }); mono(ctx, '0.65', m(7) + 13, b - H(token[7]) - 11, { size: 14.5, color: K.model });
        F.legend(ctx, 180, 412, [{ label: 'π_{ref}(response)^{4}, normalised', color: K.pol, swatch: true }, { label: 'each token’s probability to the power 4, normalised', color: K.model, swatch: true }], { size: 15 }); });
    }, { st: 0 });
    s.step('**Best of N** needs no training. Draw N responses, score them, return the best. For N = 4 the exact distribution is easy to write down: a response wins if no draw is better, and ties go to the first draw. Good and rare responses gain, bad and common ones lose.');
    s.step('**How good is the trade?** The curve is the largest reward for each KL, reached by the tilted policies. Best of N stays just below it. The largest gap among our N is 0.023. The survey calls the trade optimal. Here it is close to optimal.', t => go(t, L, 1));
    s.step('**Footnote 9.** Tilting by the model’s own probability sharpens it, and it matters what is sharpened. For whole responses, eos wins: one likely token. Token by token, 111 wins, because 1 is the likeliest token at every prefix.', t => go(t, L, 2));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 11: over-optimisation of a proxy
  (function over() {
    const s = new Scene('#s-over', { height: 490 });
    const O = D.over, c = O.counts300, g = O.distance300, e = c.peak;
    const A = F.axes({ x: 90, y: 56, w: 530, h: 350, xr: [0, 7], yr: [-6, 4], xt: [0, 1, 2, 3, 4, 5, 6, 7], yt: [-6, -4, -2, 0, 2, 4], xlab: 'KL from the reference (β from 50 down to 0.05)', ylab: 'mean score', fx: v => fx(v, 0), fy: v => fx(v, 0), ylabDx: 46 });
    const zip = (a, b) => a.map((x, i) => [x, b[i]]);
    const L = F.layer(s, (ctx, p) => {
      chip(ctx, p, () => 'response');
      head(ctx, p, ['a longer toy: up to 8 digits, prompt “make 9”', 'a reward model that counts digits', 'optimising the proxy', 'more data, same features', 'one more feature'], 570);
      fade(ctx, W(p, 0), () => { const x = i => 80 + 48 * i, b = 390; O.psum.forEach((v, i) => { rect(ctx, x(i), b - v * 1050, 34, v * 1050, i === 9 ? K.rew : K.off); mono(ctx, String(i), x(i) + 17, b + 16, { size: 14 }); }); seg(ctx, 70, b, 900, b, C.GREY_C);
        tx(ctx, 'sum of the digits', 485, b + 42, { size: 15 }); tx(ctx, 'bars: how often the reference policy produces each sum', 600, 80, { size: 15, color: K.off }); tx(ctx, 'gold score = −|sum − 9|,  mean −5.19', 600, 110, { size: 16, color: K.rew }); mono(ctx, '0.20', x(0) + 17, b - O.psum[0] * 1050 - 12, { size: 14, color: K.off }); mono(ctx, '0.048', x(9) + 17, b - O.psum[9] * 1050 - 12, { size: 14, color: K.rew }); });
      fade(ctx, W(p, 1), () => { const a = c.w[0], b = c.w[1]; tx(ctx, `proxy = ${fx(a)} · (number of 1s) + ${fx(b)} · (number of 2s)`, 480, 100, { size: 18, color: K.model }); tx(ctx, 'mean weights of 200 reward models (300 comparisons, ridge penalty 1), eos at 0', 480, 134, { size: 15 });
        table(ctx, [['response', 'sum', 'gold', 'proxy'], [['(eos at once)', K.act], '0', ['−9', K.rew], ['0', K.model]], [['2211', K.act], '6', ['−3', K.rew], [fx(2 * a + 2 * b), K.model]], [['22221', K.act], '9', ['0', K.rew], [fx(a + 4 * b), K.model]], [['22222222', K.act], '16', ['−7', K.rew], [fx(8 * b), K.model]]], [220, 440, 580, 730], 196, 48, { size: 16.5, first: 'mono' }); });
      const curves = (o, col, dash) => { F.polyline(ctx, A, zip(o.kl, o.gold), col, { width: 3, dash }); };
      fade(ctx, W(p, 2), () => { A.draw(ctx); F.polyline(ctx, A, zip(c.kl, c.proxy), K.model, { width: 3 }); curves(c, K.rew); dot(ctx, A.X(c.kl[e]), A.Y(c.gold[e]), K.hi, 6.5);
        const b = zip(c.bkl, c.bgold); b.forEach(([x, y]) => { if (x <= 7) dot(ctx, A.X(x), A.Y(y), K.rew, 5, { hollow: true, bg: C.BG }); });
        F.legend(ctx, 650, 90, [{ label: 'proxy, minus its mean under π_{ref}', color: K.model }, { label: 'gold', color: K.rew }], { vertical: true, size: 15, rowH: 30 }); dot(ctx, 658, 154, K.rew, 5, { hollow: true, bg: C.BG }); tx(ctx, 'gold for best of 1 to 256', 672, 154, { size: 15, align: 'left' });
        F.facts(ctx, 645, 200, 296, [['gold at the start', '−5.19', K.rew], ['at its peak, β = 0.85', '−2.12 ± 0.02', K.hi], ['at β = 0.05', '−3.73 ± 0.18', K.bad], ['mean sum at the end', '12.3', C.WHITE]], { size: 14.5, lh: 34 }); });
      fade(ctx, W(p, 3), () => { A.draw(ctx); curves(O.counts50, K.off); curves(c, K.rew); curves(O.counts3000, K.bad);
        F.legend(ctx, 650, 100, [{ label: 'gold, 50 comparisons', color: K.off }, { label: 'gold, 300 comparisons', color: K.rew }, { label: 'gold, 3,000 comparisons', color: K.bad }], { vertical: true, size: 15, rowH: 32 });
        F.facts(ctx, 645, 220, 296, [['peak, 50', '−2.31 ± 0.05'], ['peak, 300', '−2.12 ± 0.02'], ['peak, 3,000', '−2.12 ± 0.01']], { size: 14.5, lh: 34 }); });
      fade(ctx, W(p, 4), () => { A.draw(ctx); curves(c, K.rew, [7, 5]); curves(g, K.rew);
        F.legend(ctx, 650, 100, [{ label: 'gold, counts only', color: K.rew, dash: [7, 5] }, { label: 'gold, counts and |sum − 9|', color: K.rew }], { vertical: true, size: 15, rowH: 32 });
        F.facts(ctx, 645, 200, 296, [['comparisons, both', '300'], ['gold at β = 0.05, counts', '−3.73', K.rew], ['with |sum − 9|', '0.00', K.rew]], { size: 14.5, lh: 34 }); });
    }, { st: 0 });
    s.step('**Our own test of over-optimisation.** There are 511 responses now, and still every number is a sum over all of them. The gold score is the distance from 9 with a minus sign. The reference mostly stops too early: only 18 percent of its responses overshoot.');
    s.step('**The proxy.** Simulated raters compare pairs drawn from the reference by gold score. The reward model sees only how many 1s and 2s a response has. In these data longer is usually better, so it learns that every digit helps.', t => go(t, L, 1));
    s.step('**Push on the proxy** and it keeps rising. The gold score rises at first, peaks at a KL of about 1.3, and then falls. At the end every response has eight digits. Best of N follows the same course. Means of 200 reward models.', t => go(t, L, 2));
    s.step('**Ten times the data do not help here.** They remove the scatter between reward models, not the missing idea that a sum can be too large. The peak stays where it was.', t => go(t, L, 3));
    s.step('**Give the model the feature it lacked**, with the same 300 comparisons, and the fall is gone. So in this toy the cause is the wrong form of the proxy. In a large model nobody hands us that feature. Watch a second, independent measure and stop early.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 12: inclusive or exclusive KL
  (function direction() {
    const s = new Scene('#s-dir', { height: 480 });
    const R = D.dir['KL(pi||star)'], I = D.dir['KL(star||pi)'], T = D.dir.star, all = { x: 60, w: 860 };
    const L = F.layer(s, (ctx, p) => {
      chip(ctx, p, () => 'response');
      head(ctx, p, ['target: π* at β = 0.25', 'minimise KL(π || π*)', 'minimise KL(π* || π)', 'what each one earns'], 560);
      fade(ctx, W(p, 0), () => { fifteen(ctx, { ...all, y: 60, h: 280, max: 1, vals: T.q, color: () => K.off, vmin: 0.005 }); tx(ctx, 'the policy to be fitted has one distribution over 1, 2, eos and uses it after every prefix', 480, 410, { size: 15.5 }); });
      [[1, R, 'tokens: 1 with 0.985, 2 with 0.000, eos with 0.015'], [2, I, 'tokens: 1 with 0.472, 2 with 0.256, eos with 0.272']].forEach(([j, o, text]) => fade(ctx, W(p, j), () => { fifteen(ctx, { ...all, y: 60, h: 280, max: 1, vals: o.q, ref: T.q, vmin: 0.005 }); F.legend(ctx, 80, 410, [{ label: 'π*', color: K.off, swatch: true }, { label: 'fitted policy', color: K.pol, swatch: true }], { size: 15 }); tx(ctx, text, 600, 410, { size: 15.5 }); }));
      fade(ctx, W(p, 3), () => { table(ctx, [['', 'P(right)', 'E[R]', 'smallest KL', 'spread: exp(entropy)'], ['reference', [fx(0.185, 3), K.rew], [fx(-0.606), K.rew], '', '12.3'], ['target π*', [fx(T.c, 3), K.rew], [fx(T.R), K.rew], '', '3.4'], [['KL(π || π*)', K.pol], [fx(R.c, 3), K.rew], [fx(R.R), K.rew], '1.52', '1.3'], [['KL(π* || π)', K.pol], [fx(I.c, 3), K.rew], [fx(I.R), K.rew], '1.83', '10.9']], [70, 300, 430, 570, 780], 100, 60, { size: 16.5 }); });
    }, { st: 0 });
    s.step('**Training as copying a target.** The best policy under (6.48) is known, so fine-tuning can be seen as fitting π*. A policy with a logit for each prefix and token would reach it, whatever the order in the KL. We take a policy that is too simple: it cannot remember what it said.');
    s.step('<b>KL(π || π*)</b>, what RL with a KL penalty does. The policy must stay where π* is large. It gives up on 12 and 21, which it cannot produce without also producing 11 and 22, and settles on 111. This is mode seeking.', t => go(t, L, 1));
    s.step('<b>KL(π* || π)</b>, maximum likelihood on samples of π*. The policy must give some probability to everything that π* does, so it spreads out over 12, 21 and 111, and over many wrong responses in between. This is mode covering.', t => go(t, L, 2));
    s.step('Covering keeps the variety that the survey values. Here it has a price: the covering fit answers correctly less often than the reference. How large the price is depends on how much the policy class can express.', t => go(t, L, 3));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 13: two turns and a tool
  (function multi() {
    const s = new Scene('#s-multi', { height: 470 });
    const seq = [['find the digit', K.state, 150], ['ask', K.act, 90], ['1', K.state, 90], ['1', K.act, 90], ['right', K.rew, 100]], xs = [];
    let cx = 140; seq.forEach(q => { xs.push(cx + q[2] / 2); cx += q[2] + 40; });
    const strip = (ctx, y) => { seq.forEach(([t, c, w], i) => { panel(ctx, xs[i] - w / 2, y - 21, w, 42, { color: c, fill: c, fillAlpha: 0.16, radius: 7 }); (i ? mono : tx)(ctx, t, xs[i], y, { size: 16, color: C.WHITE }); }); ['prompt', 'policy', 'tool', 'policy', 'R = 1'].forEach((t, i) => tx(ctx, t, xs[i], y + 36, { size: 14, color: seq[i][1] })); };
    const bars3 = (ctx, x, vals, title, sub) => { tx(ctx, title, x + 110, 230, { size: 15.5, color: C.WHITE }); seg(ctx, x + 110, 252, x + 110, 372, C.GREY_C); ['1', '2', 'ask'].forEach((n, i) => { const v = vals[i], y = 272 + 40 * i; mono(ctx, n, x - 36, y, { size: 15, color: K.act }); rect(ctx, x + 110 + Math.min(0, v * 2000), y - 13, Math.abs(v * 2000), 26, K.bad); mono(ctx, sg(v, 4), v < 0 ? x + 122 : x + 98, y, { size: 14.5, align: v < 0 ? 'left' : 'right', color: K.bad }); }); tx(ctx, sub, x + 110, 398, { size: 14.5 }); };
    const nine = ['s0', 'a00', 's1', 'a10', 'a11', 's20', 's21', 'a20', 'a21'];
    const L = F.layer(s, (ctx, p) => {
      chip(ctx, p, () => 'token');
      head(ctx, p, ['one episode with two turns', 'which tokens enter the loss', 'credit for the two turns', 'what goes wrong without the mask', 'discounting tokens or turns, after Figure 6.3'], 560);
      fade(ctx, only(p, [0, 1, 2, 3]), () => strip(ctx, 100));
      fade(ctx, W(p, 0), () => { table(ctx, [['after', '1', '2', 'ask'], [['prompt', K.state], ['0.4', K.pol], ['0.4', K.pol], ['0.2', K.pol]], [['tool says 1', K.state], ['0.6', K.pol], ['0.3', K.pol], ['0.1', K.pol]], [['tool says 2', K.state], ['0.3', K.pol], ['0.6', K.pol], ['0.1', K.pol]]], [90, 250, 330, 410], 216, 44, { size: 16 });
        F.facts(ctx, 520, 200, 400, [['the tool tells the truth with', '0.9', K.state], ['value after an answer of the tool', '0.57', K.val], ['value of the prompt, J', '0.514', K.val], ['asking twice', 'counts as wrong', K.bad]], { size: 15, lh: 40 }); });
      fade(ctx, W(p, 1), () => { [['mask', ['0', '1', '0', '1', ''], K.hi], ['in the loss', ['', 'log π(ask)', '', 'log π(1)', ''], K.pol]].forEach(([n, v, c], j) => { tx(ctx, n, 24, 210 + 56 * j, { size: 15, align: 'left' }); v.forEach((t, i) => mono(ctx, t, xs[i], 210 + 56 * j, { size: 16, color: c })); });
        tx(ctx, 'The tool’s token is still read: it decides which distribution the second turn uses.', 480, 350, { size: 15.5 }); });
      fade(ctx, W(p, 2), () => { tx(ctx, 'one number for the episode', 24, 206, { size: 15, align: 'left', color: K.adv }); [1, 3].forEach(i => mono(ctx, '+0.486', xs[i], 230, { size: 17, color: K.adv }));
        tx(ctx, 'with exact values', 24, 286, { size: 15, align: 'left', color: K.adv }); mono(ctx, '+0.056', xs[1], 310, { size: 17, color: K.adv }); mono(ctx, '(+0.1)', xs[2], 310, { size: 17, color: C.GREY_B }); mono(ctx, '+0.330', xs[3], 310, { size: 17, color: K.adv });
        tx(ctx, '0.056 + 0.330 + 0.1 = 0.486.  The 0.1 is the luck that a truthful answer made it 1, not 0.9.', 480, 390, { size: 15.5 }); });
      fade(ctx, W(p, 3), () => { bars3(ctx, 170, D.mt.tool0, 'extra push, no baseline', 'on the logits after “ask”'); bars3(ctx, 610, D.mt.toolJ, 'extra push, baseline 0.514', 'the true gradient there is 0'); });
      fade(ctx, W(p, 4), () => {
        [['tokens', 0.95, 0], ['turns', 0.95, 1]].forEach(([n, , j]) => { const y = 120 + 160 * j; tx(ctx, j ? 'only turns: γ = 0.95 between turns' : 'every token: γ = 0.95 per token', 480, y - 44, { size: 15.5, color: C.WHITE });
          nine.forEach((t, i) => { const c = t[0] === 'a' ? K.act : K.state, x = 90 + 88 * i; panel(ctx, x, y - 19, 72, 38, { color: c, fill: c, fillAlpha: 0.16, radius: 6 }); mono(ctx, t, x + 36, y, { size: 15, color: C.WHITE });
            if (t[0] === 'a') mono(ctx, fx(j ? 0.95 ** (2 - +t[1]) : 0.95 ** (8 - i)), x + 36, y + 36, { size: 15, color: K.rew }); });
          panel(ctx, 882, y - 19, 56, 38, { color: K.rew, fill: K.rew, fillAlpha: 0.16, radius: 6 }); mono(ctx, 'r', 910, y, { size: 16, color: C.WHITE }); });
        tx(ctx, 'gold: weight of the final reward at each token of the policy', 480, 370, { size: 15.5, color: K.rew }); tx(ctx, 'blue tokens are written by the environment and carry no loss', 480, 398, { size: 15.5, color: K.state });
      });
    }, { st: 0 });
    s.step('**Two turns.** A digit, 1 or 2, is hidden. The policy may answer at once or ask a tool, read the reply and answer then. The next state now depends on something outside the model, so listing the model’s own responses is no longer enough.');
    s.step('**The mask.** The policy gradient contains log-probabilities of actions only. The tool’s reply is part of the state. It is read, and it gets no loss, because the policy did not choose it.', t => go(t, L, 1));
    s.step('**Credit.** With a Monte Carlo return both actions get the same number. With values, asking gets its own small gain and the good use of the reply the larger one. The rest was the tool’s luck and belongs to no action.', t => go(t, L, 2));
    s.step('**Without the mask** the loss also contains the tool’s token, scored by the model’s own guess at that place, 0.3, 0.3 and 0.4. That adds a push which depends on the baseline, so it cannot be part of ∇J. It teaches the model to write the tool’s replies itself.', t => go(t, L, 3));
    s.step('**Discounts.** The survey’s Figure 6.3 uses one factor between tokens and another between turns. If every token is discounted, a long reply of the environment costs the earlier turns their credit: 0.70 for the first action. Discounting turns only leaves it 0.90.', t => go(t, L, 4));
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 14: ask or act
  (function ask() {
    const s = new Scene('#s-ask', { height: 470 });
    const A = F.axes({ x: 90, y: 60, w: 540, h: 330, xr: [0, 1], yr: [-1, 1.2], xt: [0, 0.25, 0.5, 0.75, 1], yt: [-1, -0.5, 0, 0.5, 1], xlab: 'belief b that reading A is meant', ylab: 'expected reward for the user', fx: v => fx(v, 2), fy: v => fx(v, 1), ylabDx: 50 });
    const act = b => 4 * Math.max(b, 1 - b) - 3, pts = []; for (let b = 0; b <= 1.0001; b += 0.01) pts.push([b, act(b)]);
    const L = F.layer(s, (ctx, p) => {
      const k = near(p);
      chip(ctx, p, () => 'response');
      head(ctx, p, ['“clean up the project folder”', 'keep the uncertainty', 'when is a question worth it?', 'the user’s behaviour is evidence', 'where the argument stops'], 560);
      fade(ctx, W(p, 0), () => { table(ctx, [['the assistant’s move', 'A: delete the old ones', 'B: tidy the files'], ['do what A needs', ['+1', K.rew], ['−3', K.bad]], ['do what B needs', ['−3', K.bad], ['+1', K.rew]], ['do nothing', ['0', K.rew], ['0', K.rew]], ['ask first, then do it', ['+0.8', K.rew], ['+0.8', K.rew]]], [130, 480, 740], 90, 50, { size: 16.5 });
        tx(ctx, 'evidence so far: A with probability 0.7', 480, 356, { size: 16, color: K.state }); tx(ctx, 'treat A as certain and act: 0.7 · 1 − 0.3 · 3 = −0.2', 480, 392, { size: 16, color: K.bad }); });
      fade(ctx, only(p, [1, 2, 3]), () => {
        if (k === 2) fade(ctx, W(p, 2), () => rect(ctx, A.X(0.05), A.y, A.X(0.95) - A.X(0.05), A.h, K.hi, 0.1));
        A.draw(ctx); F.polyline(ctx, A, pts.filter(q => q[1] >= -1), K.act, { width: 3 }); seg(ctx, A.X(0), A.Y(0), A.X(1), A.Y(0), C.GREY_B, { width: 2, dash: [6, 5] }); seg(ctx, A.X(0), A.Y(0.8), A.X(1), A.Y(0.8), K.model, { width: 3 });
        F.legend(ctx, 660, 90, [{ label: 'act on the likelier reading', color: K.act }, { label: 'ask first', color: K.model }, { label: 'do nothing', color: C.GREY_B, dash: [6, 5] }], { vertical: true, size: 15, rowH: 30 }); });
      fade(ctx, W(p, 1), () => { [[-0.2, K.act], [0.8, K.model]].forEach(([v, c]) => dot(ctx, A.X(0.7), A.Y(v), c, 7)); F.facts(ctx, 650, 210, 290, [['belief', '0.70', K.state], ['act', '−0.2', K.act], ['do nothing', '0'], ['ask', '0.8', K.model]], { size: 15, lh: 34 }); });
      fade(ctx, W(p, 2), () => { dot(ctx, A.X(0.05), A.Y(0.8), K.hi, 6); dot(ctx, A.X(0.95), A.Y(0.8), K.hi, 6); F.facts(ctx, 650, 210, 290, [['ask if b is between', '0.05 and 0.95', K.hi], ['cost of a question', '0.2'], ['loss if wrong', '1 + 3 = 4'], ['threshold', '1 − 0.2/4', K.hi]], { size: 15, lh: 34 }); });
      fade(ctx, W(p, 3), () => { D.ask.forEach((b, i) => { const y = Math.max(act(b), 0.8); dot(ctx, A.X(b), A.Y(y), K.hi, 6); mono(ctx, String(i), A.X(b), A.Y(y) - 17, { size: 14.5, color: K.hi }); }); table(ctx, [['hints', 'belief', 'act', 'best'], ...D.ask.map((b, i) => [[String(i), C.WHITE], [fx(b, 3), K.state], [fx(act(b)), K.act], [act(b) > 0.8 ? 'act' : 'ask', K.hi]])], [670, 750, 830, 905], 220, 40, { size: 15.5, first: 'mono' }); });
      fade(ctx, W(p, 4), () => table(ctx, [['the assistant’s belief in A', 'how often A is meant', 'what it does', 'mean reward'], ['0.70', '0.70', ['asks', K.model], ['0.8', K.rew]], ['0.99', '0.70', ['acts', K.act], ['−0.2', K.bad]], ['0.99', '0.99', ['acts', K.act], ['0.96', K.rew]]], [80, 420, 630, 820], 120, 62, { size: 16.5, first: 'mono' }));
    }, { st: 0 });
    s.step('**One request, two readings** (our numbers). A reward that has been fixed to the likelier reading says: act. If the user meant the other one, files are gone. On average that costs more than doing nothing.');
    s.step('**The assistance game.** The reward function is a hidden part of the state, and the assistant keeps a belief about it. Now asking has a value of its own: it tells the assistant which action is right before it acts.', t => go(t, L, 1));
    s.step('Asking wins unless the assistant is at least 95 percent sure. The threshold is one minus the cost of the question divided by what a mistake costs. Nobody programmed caution. It follows from uncertainty about the goal.', t => go(t, L, 2));
    s.step('**Learning from behaviour.** Twice the user does something that is three times as likely if A is meant. Bayes’ rule moves the belief from 0.70 to 0.875 and to 0.955. After the second hint a question no longer pays, and the assistant acts.', t => go(t, L, 3));
    s.step('**The weak point is the belief.** An assistant that is wrongly sure behaves like one with a fixed reward: it does not ask, and it loses. The framework protects against known uncertainty, not against a wrong model of the user.', t => go(t, L, 4));
    s.done();
  })();
})();
