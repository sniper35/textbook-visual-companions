/* Lambert, RLHF, Chapter 6 part 2 (6.3-6.5, implementation) — scenes. Interactive and measured figures are in ch06b-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, axes, drawRich, arrowTo } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const sgn = v => (v < -0.00005 ? '−' : '');
  const f2 = v => sgn(v) + Math.abs(v).toFixed(2);
  const f3 = v => sgn(v) + Math.abs(v).toFixed(3);
  const f4 = v => sgn(v) + Math.abs(v).toFixed(4);
  const sum = xs => xs.reduce((p, v) => p + v, 0);

  // The book's colour key: one colour per quantity in every chapter.
  const COL = {
    pol: C.BLUE, frozen: C.TEAL, r: C.GOLD, A: C.ORANGE, V: C.MAROON_A, kl: C.PURPLE_A, good: C.GREEN, bad: C.RED,
    samp: C.PINK, now: C.YELLOW, mask: C.GREY_C, ink: C.GREY_A,
  };
  const T = (s, p) => s.text(hidden(Object.assign({ size: 16, font: 'sans', color: COL.ink }, p)));
  // A row of token cells.
  function row(s, o) {
    return o.vals.map((v, i) => s.cell(hidden({
      x: o.x + i * (o.cw + (o.gap ?? 4)), y: o.y, w: o.cw, h: o.h || 34, radius: 5, text: o.fmt ? o.fmt(v, i) : String(v),
      font: o.font || 'sans', textSize: o.size || 15, stroke: typeof o.color === 'function' ? o.color(v, i) : (o.color || C.GREY_B),
      textColor: typeof o.tcolor === 'function' ? o.tcolor(v, i) : (o.tcolor || (typeof o.color === 'function' ? o.color(v, i) : o.color) || C.GREY_A),
      fill: typeof o.fill === 'function' ? o.fill(v, i) : (o.fill || '#000000'), fillOpacity: o.fillOpacity ?? 0,
    })));
  }
  const dot = (s, p) => s.custom((ctx, q) => { ctx.fillStyle = q.color; ctx.beginPath(); ctx.arc(q.x, q.y, q.r, 0, 2 * Math.PI); ctx.fill(); },
    Object.assign({ x: 0, y: 0, r: 6, opacity: 0, color: COL.now }, p));
  const arrow = (s, p) => s.custom((ctx, q) => { if (q.u > 0.01) arrowTo(ctx, q.x1, q.y1, q.x1 + (q.x2 - q.x1) * q.u, q.y1 + (q.y2 - q.y1) * q.u, q.color, q.w || 2.5); },
    Object.assign({ u: 1, opacity: 0, color: COL.ink }, p));

  // ------------------------------------------------------------------ scene 1: EOS and the length cap (6.3)
  function sceneEos() {
    const s = new Scene('#s-eos', { height: 460 });
    const prompt = ['List', 'the', 'primes', 'below', '10', '.'];
    const ans1 = ['2', ',', '3', ',', '5', 'and', '7', '.', '⟨eos⟩'];
    const ans2 = ['Let', 'me', 'try', ':', '1', 'no', ',', '2', 'yes', ',', '3', 'ye'];
    const x0 = 40, Lmax = 12;
    const pr = (y) => row(s, { x: x0, y, vals: prompt, cw: 46, gap: 3, color: COL.mask, size: 13 });
    const P1 = pr(90), P2 = pr(270);
    const x1 = x0 + 6 * 49 + 14;
    const A1 = row(s, { x: x1, y: 90, vals: ans1, cw: 44, gap: 3, color: (v) => (v === '⟨eos⟩' ? COL.good : COL.pol), size: 14 });
    const A2 = row(s, { x: x1, y: 270, vals: ans2, cw: 44, gap: 3, color: COL.pol, size: 14 });
    const head1 = T(s, { x: x0, y: 60, text: 'completion 1 ends with the end-of-sequence token', size: 17 });
    const head2 = T(s, { x: x0, y: 240, text: `completion 2 reaches the cap of L_{max} = ${Lmax} tokens first`, size: 17 });
    const capX = x1 + Lmax * 47 - 1;
    const cap = s.line(hidden({ x1: capX, x2: capX, y1: 228, y2: 318, color: COL.kl, width: 3, dash: [6, 5] }));
    const capLab = T(s, { x: capX, y: 216, text: 'length cap', size: 14, color: COL.kl, align: 'center' });
    const rm1 = s.cell(hidden({ x: 780, y: 160, w: 150, h: 46, radius: 8, stroke: COL.frozen, text: 'reward model', font: 'sans', textSize: 15, textColor: COL.frozen }));
    const rm2 = s.cell(hidden({ x: 780, y: 360, w: 150, h: 46, radius: 8, stroke: COL.frozen, text: 'reward model', font: 'sans', textSize: 15, textColor: COL.frozen }));
    const eosX = x1 + 8 * 47 + 22;
    const ar1 = arrow(s, { x1: eosX, y1: 128, x2: 820, y2: 157, color: COL.good, u: 0 });
    const ar2 = arrow(s, { x1: x1 + 11 * 47 + 22, y1: 308, x2: 860, y2: 357, color: COL.mask, u: 0 });
    const r1 = T(s, { x: 766, y: 183, text: 'r = 0.82', size: 18, color: COL.r, align: 'right' });
    const r2 = T(s, { x: 855, y: 426, text: 'r = ?', size: 18, color: COL.bad, align: 'center' });
    const note = T(s, { x: 40, y: 430, text: '', size: 16 });

    s.step('A prompt (grey) and a sampled completion (blue). The policy stopped by itself: its last token is the <span class="c-n">end-of-sequence token</span>, and the <span class="c-t">reward model</span> reads its score at that token.', t => {
      t.fadeIn([P1, head1]).fadeIn(A1, { lag: 0.05 }).then(0.2).fadeIn(rm1).to(ar1, { u: 1 }, { dur: 0.5 }).fadeIn(ar1, { dur: 0.1 }).then().fadeIn(r1);
    });
    s.step(`Trainers cap the number of generated tokens so that a batch finishes in bounded time. A second completion is still thinking when it hits the cap of ${Lmax} tokens, and is cut off mid-sentence.`, t => {
      t.fadeIn([P2, head2]).fadeIn(A2, { lag: 0.05 }).then(0.1).fadeIn([cap, capLab]).indicate(A2[11]);
    });
    s.step('Scoring it anyway asks the reward model about text unlike anything it was trained on: an answer that stops in the middle. Its score is out of distribution and can be anything, and a model that is often truncated gets trained on those scores.', t => {
      t.fadeIn(rm2).to(ar2, { u: 1 }, { dur: 0.5 }).fadeIn(ar2, { dur: 0.1 }).then().fadeIn(r2).indicate(r2, { color: COL.bad });
    });
    s.step('The book’s fix: run the reward model <b>only</b> on completions that end in the end-of-sequence token, and give a completion that ran out of room a fixed penalty instead. Overlong answers then cost reward in a predictable way.', t => {
      t.to(ar2, { opacity: 0.25 }, { dur: 0.3 }).to(r2, { opacity: 0 }, { dur: 0.3 }).then().set(r2, { text: 'penalty: r = −1' }).fadeIn(r2);
      t.set(note, { text: 'no end-of-sequence token → no reward-model call → fixed penalty' }).fadeIn(note);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: pg_loss = -advantages * ratio (6.3.1)
  function sceneCases() {
    const VAR = { pg_loss: COL.now, advantages: COL.A, ratio: COL.pol, new_logp: COL.pol, old_logp: COL.frozen };
    const s = new Scene('#s-cases', { code: { title: 'Policy gradient with a ratio (p. 80)', lang: 'py', vars: VAR, lines: [
      ['1', 'ratio = exp(new_logp - old_logp)'],
      ['2', 'pg_loss = -advantages * ratio'],
      ['3', 'pg_loss.backward(); optimizer.step()'],
    ] } });
    const cases = [{ A: 1.5, name: 'Case 1: advantage > 0', col: COL.good }, { A: -1.5, name: 'Case 2: advantage < 0', col: COL.bad }, { A: 0, name: 'Case 3: advantage = 0', col: C.GREY_B }];
    const W = 250, gap = 50, x0 = 75;
    const plots = cases.map((c, i) => {
      const A = axes(s, { x: x0 + i * (W + gap), y: 110, w: W, h: 250, xr: [0.5, 1.5], yr: [-2.5, 2.5], xticks: [0.5, 1, 1.5], yticks: [-2, -1, 0, 1, 2],
        xlabel: 'ratio π_{θ} / π_{θold}', ylabel: i === 0 ? 'pg_loss' : '', size: 13, ylabelGap: 40 });
      const line = A.curve(x => -c.A * x, { color: c.col, width: 3 });
      const d = A.dot({ vx: 1, vy: -c.A, color: COL.now, r: 8 });
      const title = T(s, { x: x0 + i * (W + gap) + W / 2, y: 80, text: c.name, size: 16, color: c.col, align: 'center' });
      const verdict = T(s, { x: x0 + i * (W + gap) + W / 2, y: 430, text: '', size: 15, align: 'center' });
      const verdict2 = T(s, { x: x0 + i * (W + gap) + W / 2, y: 454, text: '', size: 15, align: 'center' });
      const v1 = A.vline(1, { color: C.GREY_C, dash: [4, 4], label: 'start', labelY: 120 });
      return { A, line, d, title, verdict, verdict2, v1, c };
    });
    const head = T(s, { x: 480, y: 34, text: 'the loss as a function of the ratio, for one token; gradient descent moves the dot downhill', size: 16, align: 'center' });
    s.step('Three tokens, one per panel, with a positive, a negative and a zero advantage; each line is that token’s loss against its ratio. The <span class="c-q">ratio</span> compares the probability the current policy gives the token with the probability under the weights that sampled it. Before any update the two are equal, so the ratio starts at 1.', { hl: ['1'], tok: ['ratio', 'new_logp', 'old_logp'], watch: { ratio: '1.00' } }, t => {
      t.fadeIn(head).fadeIn(plots.map(p => [p.A.frame, p.title, p.v1]), { lag: 0.1 }); plots.forEach(p => t.set(p.line, { opacity: 1 }).to(p.line, { u: 1 }, { dur: 0.8 })); t.then(); t.fadeIn(plots.map(p => p.d), { dur: 0.3 });
    });
    plots.forEach((p, i) => {
      const A = p.c.A;
      const cap = A > 0
        ? 'The loss is −<i>A</i> × ratio, a line falling to the right. Lowering it means raising the ratio: the update makes this token <b>more</b> likely. The log-ratio becomes positive.'
        : A < 0 ? 'With a negative advantage the line rises to the right. Lowering the loss means pushing the ratio below 1: the token becomes <b>less</b> likely. If the policy had made it more likely, the loss would be positive.'
          : 'With zero advantage the loss is 0 whatever the ratio, so its gradient is 0 and this token does not move the policy at all.';
      s.step(`<b>${p.c.name}.</b> ${cap}`, { hl: ['2', '3'], tok: ['pg_loss', 'advantages', 'ratio'], watch: { advantages: f2(A), ratio: '1.00' }, trace: '' }, t => {
        t.indicate(p.title, { scale: 1.08 }).then(0.2);
        const to = A > 0 ? 1.4 : A < 0 ? 0.6 : 1;
        t.trace(`${s.v('pg_loss')} = −(${s.v('advantages', f2(A))}) × ${s.v('ratio', '1.00')} = ${s.v('pg_loss', f2(-A))}<br>d ${s.v('pg_loss')} / d ${s.v('ratio')} = ${f2(-A)}`);
        if (A !== 0) t.to(p.d, { vx: to, vy: -A * to }, { dur: 1.2 }).watch({ advantages: f2(A), ratio: f2(to) });
        else t.indicate(p.d);
        t.set(p.verdict, { text: A > 0 ? 'ratio ↑ : token more likely' : A < 0 ? 'ratio ↓ : token less likely' : 'no gradient, no change', color: p.c.col }).fadeIn(p.verdict);
        t.set(p.verdict2, { text: A > 0 ? 'log-ratio > 0' : A < 0 ? 'log-ratio < 0' : 'log-ratio stays 0', color: C.GREY_B }).fadeIn(p.verdict2);
      });
    });
    s.step('Nothing stops the first two dots: the line has no bottom. A single batch could push a ratio as far as the step size allows. PPO and GRPO (Sections 6.3.6 and 6.3.7) add the clip that flattens these lines beyond 1 ± ε.', { hl: ['2'], tok: ['ratio'], trace: '' }, t => {
      t.indicate([plots[0].verdict, plots[1].verdict], { scale: 1.06 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: loss aggregation (6.3.2, the p. 82-83 script)
  function sceneAgg() {
    const VAR = { ratio: COL.pol, advs: COL.A, masks: COL.mask, max_gen_len: COL.kl, grad: COL.now };
    const s = new Scene('#s-agg', { code: { title: 'The book’s script, pp. 82–83 (shortened)', lang: 'py', vars: VAR, lines: [
      ['1', 'ratio = ones(2, 7, requires_grad=True)'],
      ['2', 'advs  = full((2, 7), 2.0)'],
      ['3', 'masks = [[1,1,1,1,0,0,0], [1,1,1,1,1,1,1]]'],
      ['4', 'max_gen_len = 7'],
      ['5', '# Strategy 1: per sequence'],
      ['6', 'masked_mean(ratio * advs, masks, axis=1).mean()'],
      ['7', '# Strategy 3: fixed length'],
      ['8', 'masked_sum(ratio * advs, masks, axis=1,'],
      ['', '           constant_normalizer=max_gen_len).mean()'],
      ['9', '# Strategy 2: per token'],
      ['10', 'masked_mean(ratio * advs, masks).mean()'],
      ['11', '.backward(); grad = ratio.grad'],
    ] } });
    const lens = [4, 7], L = 7, cw = 74, x0 = 150, yRow = [110, 290], H = 120;
    const toks = lens.map((n, i) => row(s, { x: x0, y: yRow[i], vals: range(L), cw, h: 38, fmt: (v) => (v < n ? '2' : 'pad'),
      color: (v) => (v < n ? COL.A : COL.mask), size: 15 }));
    const lab = lens.map((n, i) => T(s, { x: x0 - 14, y: yRow[i] + 19, text: `${n} tokens`, size: 15, align: 'right' }));
    const head = T(s, { x: x0, y: 70, text: 'each cell: ratio × advantage = 1 × 2; grey cells are padding (mask 0)', size: 15, color: C.GREY_B });
    // gradient bars below each row
    const bars = lens.map((n, i) => range(L).map(j => s.custom((ctx, q) => {
      const h = q.v * 300, x = x0 + j * (cw + 4) + 12, y = yRow[i] + 150;
      if (q.v <= 0) return;
      ctx.fillStyle = COL.now; ctx.globalAlpha *= 0.85; ctx.fillRect(x, y - h, cw - 24, h); ctx.globalAlpha /= 0.85;
      drawRich(ctx, q.v.toFixed(4), x + (cw - 24) / 2, y - h - 11, { size: 13, font: 'sans', color: COL.now, align: 'center' });
    }, { v: 0, opacity: 0 })));
    const tot = lens.map((n, i) => T(s, { x: x0 + L * (cw + 4) + 16, y: yRow[i] + 130, text: "", size: 15, color: COL.now }));
    const strat = T(s, { x: 480, y: 500, text: '', size: 17, align: 'center' });
    const setBars = (t, w) => lens.forEach((n, i) => range(L).forEach(j => t.to(bars[i][j], { v: j < n ? w[i] : 0 }, { dur: 0.7 })));
    const totals = (t, w) => lens.forEach((n, i) => t.set(tot[i], { text: `sum ${(n * w[i]).toFixed(3)}` }));

    s.step('The book’s example batch: two completions of 4 and 7 tokens, padded to 7. Every real token has ratio 1 and advantage 2, so every term is 2. Which tokens count, and how much, depends only on how the per-token terms are averaged.', { hl: ['1', '2', '3', '4'], tok: ['ratio', 'advs', 'masks', 'max_gen_len'] }, t => {
      t.fadeIn([head, lab]).fadeIn(toks.flat(), { lag: 0.02 });
    });
    const S = [
      { name: 'Strategy 1, per sequence (69): average each row over its own tokens, then average the rows', hl: ['5', '6', '11'], w: [2 / (2 * 4), 2 / (2 * 7)], val: '[2, 2] → 2.0',
        cap: 'Each row is averaged over its own length, then the two rows are averaged. A token of the short completion carries 2 / (2 × 4) = <b>0.25</b> of the gradient, a token of the long one 2 / (2 × 7) = <b>0.1429</b>: the book’s printed values. Each completion’s tokens add up to 1.0, so the completions count equally and the short one’s tokens count more.' },
      { name: 'Strategy 3, fixed length (71): divide every row by L_max = 7', hl: ['7', '8', '9', '11'], w: [2 / (2 * 7), 2 / (2 * 7)], val: '[1.1429, 2.0] → 1.5714',
        cap: 'Dividing every row by the same constant <i>L</i><sub>max</sub> = 7 gives each token 2 / (2 × 7) = <b>0.1429</b> in both rows. The row results are 8/7 = 1.1429 and 2.0, as printed on p. 83. A longer completion now counts for more in total, because it has more tokens.' },
      { name: 'Strategy 2, per token (70): one average over all 11 real tokens', hl: ['10', '9', '11'], w: [2 / 11, 2 / 11], val: '22 / 11 → 2.0',
        cap: 'One average over all 11 real tokens: every token gets 2 / 11 = <b>0.1818</b>, whichever completion it is in. Same per-token weight as strategy 3, but the constant is the batch’s token count, which changes from batch to batch.' },
    ];
    S.forEach(st => {
      s.step(st.cap, { hl: st.hl, tok: ['ratio', 'advs', 'masks', 'grad'].concat(st.hl.includes('8') ? ['max_gen_len'] : []), watch: { loss: st.val }, trace: '' }, t => {
        t.to(strat, { opacity: 0 }, { dur: 0.2 }).then().set(strat, { text: st.name }).fadeIn(strat, { dur: 0.3 });
        bars.flat().forEach(b => t.set(b, { opacity: 1 }));
        setBars(t, st.w); t.then(0.2); totals(t, st.w); t.fadeIn(tot, { dur: 0.3 });
        t.trace(`${s.v('grad', 'grad')} short = ${s.v('grad', st.w[0].toFixed(4))}   long = ${s.v('grad', st.w[1].toFixed(4))}   padding = 0`);
      });
    });
    s.step('Side by side, the total gradient each completion receives: per sequence 1.0 and 1.0; fixed length 0.571 and 1.0; per token 0.727 and 1.273. Padding gets nothing in every case, because the mask multiplies it out before any average.', { hl: ['11'], tok: ['grad'], trace: '' }, t => {
      t.to(strat, { opacity: 0 }, { dur: 0.2 }).then().set(strat, { text: 'per completion: (1.0, 1.0) · (0.571, 1.0) · (0.727, 1.273)' }).fadeIn(strat);
      t.indicate(tot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: bandit vs MDP advantages (6.3.2.2)
  function sceneBandit() {
    const VAR = { reward: COL.r, baseline: COL.V, advantages: COL.A, values: COL.V, delta: COL.now };
    const s = new Scene('#s-bandit', { code: { title: 'Two framings, p. 84 (λ = 0.95, γ = 1)', lang: 'py', vars: VAR, lines: [
      ['1', 'reward = tensor([3.0, 1.0])            # (B,)'],
      ['2', 'baseline = reward.mean()'],
      ['3', 'advantages = (reward - baseline)[:, None]'],
      ['', '             .expand(-1, seq_len)     # (B, L)'],
      ['4', '# token level: a value V(s_t) per prefix'],
      ['5', 'delta = r_t + V(s_t+1) - V(s_t)'],
      ['6', 'advantages = gae(rewards, values, done)'],
    ] } });
    const R = [3, 1], V = [[2.0, 2.4, 2.7, 2.9], [2.0, 1.6, 1.3, 1.1]], lam = 0.95;
    const delta = V.map((v, i) => v.map((x, t) => (t < 3 ? v[t + 1] : R[i]) - x));
    const gae = delta.map(d => { const a = [0, 0, 0, 0]; let run = 0; for (let t = 3; t >= 0; t--) { run = d[t] + lam * run; a[t] = run; } return a; });
    const cw = 92, x0 = 230, y = [96, 300];
    const toks = [0, 1].map(i => row(s, { x: x0, y: y[i], vals: ['token 1', 'token 2', 'token 3', 'token 4'], cw, color: COL.pol, size: 14 }));
    const rw = [0, 1].map(i => T(s, { x: x0 + 4 * (cw + 4) + 14, y: y[i] + 17, text: `r = ${R[i].toFixed(1)}`, size: 18, color: COL.r }));
    const nm = [0, 1].map(i => T(s, { x: x0 - 16, y: y[i] + 17, text: `completion ${i + 1}`, size: 15, align: 'right' }));
    const lbl = (yy, txt, col) => T(s, { x: x0 - 16, y: yy + 17, text: txt, size: 14, color: col, align: 'right' });
    const bandit = [0, 1].map(i => row(s, { x: x0, y: y[i] + 44, vals: [0, 1, 2, 3], cw, color: COL.A, fmt: () => f2(R[i] - 2), size: 15 }));
    const banditL = [0, 1].map(i => lbl(y[i] + 44, 'bandit A', COL.A));
    const vals = [0, 1].map(i => row(s, { x: x0, y: y[i] + 88, vals: V[i], cw, color: COL.V, fmt: v => 'V ' + v.toFixed(1), size: 14 }));
    const valsL = [0, 1].map(i => lbl(y[i] + 88, 'value', COL.V));
    const del = [0, 1].map(i => row(s, { x: x0, y: y[i] + 132, vals: delta[i], cw, color: COL.now, fmt: v => 'δ ' + f2(v), size: 14 }));
    const delL = [0, 1].map(i => lbl(y[i] + 132, 'TD error', COL.now));
    const mdpA = [0, 1].map(i => row(s, { x: x0, y: y[i] + 44, vals: gae[i], cw, color: COL.A, fmt: v => f3(v), size: 15 }));
    const head = T(s, { x: 480, y: 40, text: '', size: 17, align: 'center' });

    s.step('Two completions of the same prompt, four tokens each, scored 3.0 and 1.0 by the reward model. The score belongs to the whole completion; no token has its own.', { hl: ['1'], tok: ['reward'] }, t => {
      t.fadeIn([nm, toks.flat()], { lag: 0.02 }).fadeIn(rw);
    });
    s.step('<b>Bandit view.</b> The whole completion is one action. Subtract a baseline, here the mean 2.0, and copy the result to every token: +1 on each token of the first completion, −1 on each token of the second. This is how RLOO and GRPO-style advantages are used.', { hl: ['2', '3'], tok: ['baseline', 'advantages', 'reward'], watch: { baseline: '2.0' } }, t => {
      t.set(head, { text: 'bandit (sequence-level): one advantage, broadcast' }).fadeIn(head);
      t.fadeIn([banditL, bandit.flat()], { lag: 0.04 });
    });
    s.step('<b>MDP view.</b> Each token is an action and the prefix before it is the state. A learned <span class="c-pi">value function</span> predicts the final reward from each prefix. Here it starts at 2.0 for both and drifts toward the eventual score as the completion is written.', { hl: ['4'], tok: ['values'], watch: {} }, t => {
      t.fadeOut([bandit.flat(), banditL], { dur: 0.3 }).to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'MDP (token-level): an advantage per token, from a value function' }).fadeIn(head);
      t.fadeIn([valsL, vals.flat()], { lag: 0.04 });
    });
    s.step(`A token’s TD error δ is how much it moved the prediction: the next value (or the reward, at the last token) minus the current one. In completion 1 the four tokens move it by ${delta[0].map(f2).join(', ')}. Those add up to 3.0 − 2.0 = 1.0, the bandit advantage.`, { hl: ['5'], tok: ['delta', 'values'], watch: { 'Σδ': '1.00 and −1.00' } }, t => {
      t.fadeIn([delL, del.flat()], { lag: 0.05 });
    });
    s.step(`GAE adds up each token’s TD error and the discounted ones after it (λ = 0.95, worked in Section 6.4.1). Completion 1 now gets ${gae[0].map(f3).join(', ')}: the same sign as before, but the early tokens, which moved the prediction most, get the most credit.`, { hl: ['6'], tok: ['advantages', 'delta'], watch: {} }, t => {
      t.fadeIn(mdpA.flat(), { lag: 0.04 }).fadeIn([0, 1].map(i => lbl(y[i] + 44, 'MDP A', COL.A)));
    });
    s.step('Both views are in use. A learned value network (PPO) gives per-token advantages; group baselines (RLOO, GRPO) give one number per completion. The book notes that many GRPO implementations still add a per-token KL term on top, while PPO and RLOO usually fold the KL into the reward before the advantages are computed.', { hl: [], tok: [] }, t => {
      t.indicate(mdpA[0].concat(mdpA[1]), { scale: 1.05 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: asynchronous RL (6.3.3, fig. 26 and 27)
  function sceneAsync() {
    const s = new Scene('#s-async');
    const D = (window.CH06B || {}).numbers || {};
    const idle = D.async ? D.async.idle_by_sigma['1.0'] : 0.62;
    const X = 170, U = 64;                     // time origin, pixels per unit
    const g = 2, u = 1;
    const lanes = [{ y: 92, t: 'merged, synchronous' }, { y: 222, t: 'separate, synchronous' }, { y: 352, t: 'separate, asynchronous' }];
    const block = (x, y, w, kind, lab) => s.cell(hidden({ x, y, w: w - 3, h: 26, radius: 4, fill: kind === 'g' ? COL.samp : COL.pol, fillOpacity: 0.55,
      stroke: kind === 'g' ? COL.samp : COL.pol, text: lab || '', font: 'math', textSize: 14, textColor: C.WHITE }));
    const gpuLab = lanes.map(l => [T(s, { x: X - 12, y: l.y + 13, text: 'GPU 1', size: 14, align: 'right' }), T(s, { x: X - 12, y: l.y + 47, text: 'GPU 2', size: 14, align: 'right' })]);
    const laneLab = lanes.map(l => T(s, { x: X, y: l.y - 20, text: l.t, size: 16, color: C.WHITE }));
    // merged: both GPUs generate (g) then train (u), repeated
    const merged = [], sep = [], asy = [];
    for (let k = 0; k < 3; k++) {
      const t0 = k * (g + u);
      for (const row2 of [0, 34]) { merged.push(block(X + t0 * U, lanes[0].y + row2, g * U, 'g', row2 ? '' : `θ_{${k}}(x) → y_{${k}}`)); merged.push(block(X + (t0 + g) * U, lanes[0].y + row2, u * U, 'u')); }
      sep.push(block(X + t0 * U, lanes[1].y, g * U, 'g', `θ_{${k}}(x) → y_{${k}}`));
      sep.push(block(X + (t0 + g) * U, lanes[1].y + 34, u * U, 'u', `∇_{θ${k}}`));
    }
    for (let k = 0; k < 4; k++) {
      asy.push(block(X + k * g * U, lanes[2].y, g * U, 'g', `θ_{${k}}(x) → y_{${k}}`));
      if (k < 3) asy.push(block(X + (k + 1) * g * U, lanes[2].y + 34, u * U, 'u', `on y_{${k}}`));
    }
    const idleSep = range(3).map(k => s.cell(hidden({ x: X + k * (g + u) * U, y: lanes[1].y + 34, w: g * U - 3, h: 26, radius: 4, stroke: C.GREY_D, dash: [4, 4], text: 'idle', font: 'sans', textSize: 13, textColor: C.GREY_C })))
      .concat(range(3).map(k => s.cell(hidden({ x: X + (k * (g + u) + g) * U, y: lanes[1].y, w: u * U - 3, h: 26, radius: 4, stroke: C.GREY_D, dash: [4, 4], text: 'idle', font: 'sans', textSize: 13, textColor: C.GREY_C }))));
    const tl = (x, y, txt, col) => T(s, { x, y, text: txt, size: 15, color: col || C.GREY_B });
    const stepLab = [tl(X + 9 * U + 10, lanes[0].y + 30, '3 batches in 9 units'), tl(X + 9 * U + 10, lanes[1].y + 30, '3 batches in 9 units'), tl(X + 8 * U + 10, lanes[2].y + 30, '3 updates by 7 units')];
    const legend = [s.cell(hidden({ x: 170, y: 470, w: 26, h: 18, radius: 3, fill: COL.samp, fillOpacity: 0.55, stroke: COL.samp })), tl(204, 479, 'generation (actors)'),
      s.cell(hidden({ x: 400, y: 470, w: 26, h: 18, radius: 3, fill: COL.pol, fillOpacity: 0.55, stroke: COL.pol })), tl(434, 479, 'gradient update (learner)')];
    const stale = tl(X, 510, '', COL.now);
    // long tail: answer lengths in one batch
    const lens = [0.35, 0.5, 0.42, 1.0, 0.3, 0.55, 0.38, 0.6];
    const tailBars = lens.map((v, i) => s.cell(hidden({ x: 200, y: 90 + i * 34, w: v * 560, h: 24, radius: 3, fill: COL.samp, fillOpacity: 0.55, stroke: COL.samp })));
    const tailIdle = lens.map((v, i) => s.cell(hidden({ x: 200 + v * 560, y: 90 + i * 34, w: (1 - v) * 560, h: 24, radius: 3, stroke: C.GREY_D, dash: [4, 4] })));
    const tailLab = tl(200, 60, 'one batch of 8 answers: each row is one sequence being decoded', C.WHITE);
    const tailNote = tl(200, 380, '', COL.now);

    s.step('Fig. 26, top. The simplest system: every GPU generates a batch of completions with the current weights θ<sub><i>t</i></sub>, then every GPU takes the gradient step on them. Exactly on-policy, and the generation engine and the trainer share the GPUs, each waiting while the other works.', t => {
      t.fadeIn([laneLab[0], gpuLab[0], legend]).fadeIn(merged, { lag: 0.04 }).fadeIn(stepLab[0]);
    });
    s.step('Middle. Put generation and training on separate GPUs, each with software built for its job (an inference engine such as vLLM on one, the trainer on the other). Kept on-policy, they must take turns, so each half of the machine is idle half the time in this picture.', t => {
      t.fadeIn([laneLab[1], gpuLab[1]]).fadeIn(sep, { lag: 0.05 }).fadeIn(idleSep, { lag: 0.03 }).fadeIn(stepLab[1]);
    });
    s.step('Bottom. Let the actors start the next batch with the weights they have while the learner trains on the last one. Both halves stay busy. The price: the update made at θ<sub>1</sub> uses completions sampled by θ<sub>0</sub>. The data is one step off-policy.', t => {
      t.fadeIn([laneLab[2], gpuLab[2]]).fadeIn(asy, { lag: 0.05 }).fadeIn(stepLab[2]);
      t.set(stale, { text: 'asynchronous: ∇ at θ_{t+1} is computed on y_{t}, sampled by θ_{t}: one step stale' }).fadeIn(stale);
    });
    s.step(`Reasoning models make generation the bottleneck, and uneven. A batch is done only when its longest answer is done, and answer lengths have a long tail. With lengths spread like a log-normal (σ = 1), the measured share of decoding slots that sit idle waiting for the longest answer is ${Math.round(100 * idle)}%.`, t => {
      t.fadeOut([merged, sep, asy, idleSep, stepLab, laneLab, gpuLab.flat(), stale, legend], { dur: 0.4 }).then();
      t.fadeIn(tailLab).fadeIn(tailBars, { lag: 0.05 }).then(0.2).fadeIn(tailIdle, { lag: 0.03 });
      t.set(tailNote, { text: `idle share in a 64-answer batch, σ = 1: ${Math.round(100 * idle)}%  (checks/ch06b_numbers.py)` }).fadeIn(tailNote);
    });
    // fig. 27: learner, queues, actors
    const learner = s.cell(hidden({ x: 70, y: 120, w: 200, h: 150, radius: 12, stroke: COL.pol, fill: COL.pol, fillOpacity: 0.15, text: 'learner', font: 'sans', textSize: 20, textColor: COL.pol }));
    const qP = s.cell(hidden({ x: 360, y: 80, w: 200, h: 50, radius: 10, stroke: C.GREY_B, text: 'prompts queue', font: 'sans', textSize: 16, textColor: C.GREY_A }));
    const qR = s.cell(hidden({ x: 360, y: 330, w: 200, h: 50, radius: 10, stroke: C.GREY_B, text: 'results queue', font: 'sans', textSize: 16, textColor: C.GREY_A }));
    const actors = range(6).map(i => s.cell(hidden({ x: 650 + (i % 3) * 90, y: 150 + Math.floor(i / 3) * 70, w: 80, h: 52, radius: 8, stroke: COL.samp, fill: COL.samp, fillOpacity: 0.2, text: 'actor', font: 'sans', textSize: 14, textColor: COL.samp })));
    const ar = [arrow(s, { x1: 270, y1: 140, x2: 358, y2: 105, color: C.GREY_B }), arrow(s, { x1: 560, y1: 105, x2: 700, y2: 146, color: C.GREY_B }),
      arrow(s, { x1: 740, y1: 296, x2: 562, y2: 355, color: C.GREY_B }), arrow(s, { x1: 358, y1: 355, x2: 220, y2: 272, color: C.GREY_B }),
      arrow(s, { x1: 270, y1: 230, x2: 645, y2: 230, color: COL.pol, w: 2 })];
    const wl = tl(330, 252, 'weights, every few steps', COL.pol);
    s.step('Fig. 27. In practice the two sides are separate programs joined by queues, coordinated by a library such as Ray. The learner (blue) pushes prompts; many actors (pink) take them, generate and score; finished results come back through a second queue. The learner sends new weights to the actors from time to time.', t => {
      t.fadeOut([tailLab, tailBars, tailIdle, tailNote], { dur: 0.3 }).then();
      t.fadeIn([learner, qP, qR]).fadeIn(actors, { lag: 0.05 }).fadeIn(ar, { lag: 0.1 }).fadeIn(wl);
    });
    s.step('The longer the time between weight syncs, the more off-policy the results in the queue become, and the more the trainer must correct for it. That correction is the next two sections: truncated importance sampling and score centering.', t => {
      t.indicate(ar[4]).indicate(wl, { color: COL.now });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: truncated importance sampling (6.3.4)
  function sceneTis() {
    const VAR = { learner_logprobs: COL.pol, sampler_logprobs: COL.samp, logratio: COL.now, tis_weight: COL.kl, C: COL.kl, per_token_pg_loss: COL.A };
    const s = new Scene('#s-tis', { code: { title: 'Truncated importance sampling (p. 88)', lang: 'py', vars: VAR, lines: [
      ['1', '# Shape: (B*G, L)'],
      ['2', 'C = 2.0  # TIS cap'],
      ['3', 'logratio = learner_logprobs - sampler_logprobs'],
      ['4', 'logratio = logratio.clamp(-10.0, 10.0)'],
      ['5', 'tis_weight = torch.exp(logratio).clamp(max=C)'],
      ['6', 'per_token_pg_loss = per_token_pg_loss'],
      ['', '                    * tis_weight.detach()'],
    ] } });
    const ps = [0.62, 0.91, 0.05, 0.40, 0.33, 0.12, 0.80, 0.22];
    const pl = [0.64, 0.88, 0.16, 0.36, 0.33, 0.03, 0.85, 0.50];
    const n = ps.length, x0 = 120, cw = 96;
    const lr = pl.map((p, i) => Math.log(p) - Math.log(ps[i])), rho = lr.map(Math.exp), w = rho.map(r => Math.min(r, 2));
    const tok = row(s, { x: x0, y: 60, vals: ['The', 'answer', 'is', 'probably', '4', '2', ',', 'since'], cw: cw - 6, gap: 6, color: COL.pol, size: 14 });
    const rs = row(s, { x: x0, y: 110, vals: ps, cw: cw - 6, gap: 6, color: COL.samp, fmt: v => v.toFixed(2), size: 14 });
    const rl = row(s, { x: x0, y: 150, vals: pl, cw: cw - 6, gap: 6, color: COL.pol, fmt: v => v.toFixed(2), size: 14 });
    const lab = [T(s, { x: x0 - 12, y: 127, text: 'sampler p', size: 14, color: COL.samp, align: 'right' }), T(s, { x: x0 - 12, y: 167, text: 'learner p', size: 14, color: COL.pol, align: 'right' })];
    const A = axes(s, { x: x0, y: 220, w: n * cw - 6, h: 220, xr: [0, n], yr: [0, 3.5], yticks: [0, 1, 2, 3], ylabel: 'ratio', size: 13 });
    const bars = rho.map((r, i) => s.custom((ctx, q) => {
      const x = A.X(i) + 14, wdt = cw - 34, top = A.Y(Math.min(q.v, 3.45));
      ctx.fillStyle = q.color; ctx.globalAlpha *= 0.6; ctx.fillRect(x, top, wdt, A.Y(0) - top); ctx.globalAlpha /= 0.6;
      ctx.strokeStyle = q.color; ctx.lineWidth = 1.5; ctx.strokeRect(x, top, wdt, A.Y(0) - top);
      drawRich(ctx, q.v.toFixed(2), x + wdt / 2, top - 11, { size: 14, font: 'sans', color: q.color, align: 'center' });
    }, { v: 0, opacity: 0, color: COL.now }));
    const one = A.hline(1, { color: C.GREY_C, dash: [4, 4] });
    const capL = A.hline(2, { color: COL.kl, width: 2.5, label: 'C = 2', labelX: A.X(0) + 4 });
    const foot = T(s, { x: 480, y: 500, text: '', size: 16, align: 'center' });

    s.step('The same weights, run twice. The inference engine that <span class="c-e">sampled</span> these tokens and the trainer that will <span class="c-q">learn</span> from them use different kernels and precision, so they give the same token slightly different probabilities.', { hl: ['1'], tok: [] }, t => {
      t.fadeIn(tok, { lag: 0.03 }).fadeIn([rs, lab[0]], { lag: 0.03 }).fadeIn([rl, lab[1]], { lag: 0.03 });
    });
    s.step('Per token, the ratio learner / sampler, computed from the difference of log-probabilities. Most sit near 1. Token 3 is three times likelier under the learner than under the sampler; token 6 is a quarter as likely.', { hl: ['3', '4', '5'], tok: ['logratio', 'learner_logprobs', 'sampler_logprobs'], watch: {} }, t => {
      t.fadeIn([A.frame, one]);
      bars.forEach((b, i) => t.set(b, { opacity: 1 }).to(b, { v: rho[i] }, { dur: 0.7, delay: i * 0.05 }));
      t.then().trace(`${s.v('logratio', 'logratio')}[3] = log ${pl[2].toFixed(2)} − log ${ps[2].toFixed(2)} = ${f2(lr[2])}  →  ratio ${rho[2].toFixed(2)}`);
    });
    s.step('Plain importance sampling would weight each token by its ratio. A ratio of 3.2 lets one token count three times over, and ratios from a long tail of rare tokens can be far larger: that is where the variance comes from.', { hl: ['5'], tok: ['logratio'] }, t => {
      t.pulse(bars[2], { color: COL.bad }, { dur: 0.8 });
    });
    s.step(`Truncation caps the weight at <span class="c-u"><i>C</i> = 2</span>, the value Open Instruct uses. Tokens 3 and 8 (ratios ${rho[2].toFixed(2)} and ${rho[7].toFixed(2)}) are cut to 2. Only the top is cut: token 6 keeps its small weight of ${rho[5].toFixed(2)}. PPO’s clip acts on both sides of 1; TIS caps one side only.`, { hl: ['2', '5'], tok: ['tis_weight', 'C'], watch: { C: '2.0' } }, t => {
      t.fadeIn(capL).then(0.2);
      bars.forEach((b, i) => { if (rho[i] > 2) t.to(b, { v: 2, color: COL.kl }, { dur: 0.7 }); });
      t.then().trace(`${s.v('tis_weight')} = [${w.slice(0, 4).map(v => v.toFixed(2)).join(', ')},<br>              ${w.slice(4).map(v => v.toFixed(2)).join(', ')}]`);
    });
    s.step('The capped ratio multiplies each token’s policy-gradient loss as a constant: <code>detach()</code> stops any gradient flowing through the weight itself. The bias this introduces is the weight cut from tokens 3 and 8; the variance it removes is everything in the long tail above <i>C</i>.', { hl: ['6'], tok: ['per_token_pg_loss', 'tis_weight'] }, t => {
      t.set(foot, { text: 'loss_t ← loss_t × min(ratio_t, C), with the weight treated as a constant' }).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 7: score centering (6.3.5)
  function sceneCenter() {
    const s = new Scene('#s-center');
    const pl = [0.45, 0.25, 0.15, 0.08, 0.04, 0.03];
    const ps = [0.30, 0.30, 0.20, 0.08, 0.07, 0.05];
    const A = [0.2, 1.4, 0.9, 0.4, 0.1, 0.0];                 // an advantage for each token, if sampled (mean > 0)
    const V = pl.length, x0 = 140, cw = 120;
    const EA = sum(ps.map((p, i) => p * A[i]));
    const drift = ps.map((p, i) => EA * (p - pl[i]));
    const total = range(V).map(j => sum(ps.map((p, v) => p * A[v] * ((v === j ? 1 : 0) - pl[j]))));
    const cov = total.map((x, j) => x - drift[j]);
    const yP = 190, uP = 330;
    const barPair = range(V).map(i => [
      s.custom((ctx, q) => { const h = q.v * uP; ctx.fillStyle = COL.pol; ctx.globalAlpha *= 0.55; ctx.fillRect(x0 + i * cw + 18, yP - h, 34, h); ctx.globalAlpha /= 0.55; ctx.strokeStyle = COL.pol; ctx.strokeRect(x0 + i * cw + 18, yP - h, 34, h); drawRich(ctx, q.v.toFixed(2), x0 + i * cw + 35, yP - h - 10, { size: 13, font: 'sans', color: COL.pol, align: 'center' }); }, { v: pl[i], opacity: 0 }),
      s.custom((ctx, q) => { const h = q.v * uP; ctx.fillStyle = COL.samp; ctx.globalAlpha *= 0.55; ctx.fillRect(x0 + i * cw + 58, yP - h, 34, h); ctx.globalAlpha /= 0.55; ctx.strokeStyle = COL.samp; ctx.strokeRect(x0 + i * cw + 58, yP - h, 34, h); drawRich(ctx, q.v.toFixed(2), x0 + i * cw + 75, yP - h - 10, { size: 13, font: 'sans', color: COL.samp, align: 'center' }); }, { v: ps[i], opacity: 0 }),
    ]);
    const base = s.line(hidden({ x1: x0, x2: x0 + V * cw, y1: yP, y2: yP, color: C.GREY_C, width: 1.5 }));
    const tokL = range(V).map(i => T(s, { x: x0 + i * cw + 55, y: yP + 18, text: `token ${i + 1}`, size: 14, align: 'center' }));
    const keyL = [T(s, { x: 720, y: 40, text: 'π_{learner}', size: 18, color: COL.pol, font: 'math' }), T(s, { x: 830, y: 40, text: 'π_{sampler}', size: 18, color: COL.samp, font: 'math' })];
    // a signed vector over the six logits, drawn as bars around a midline
    const yV = 380, uV = 150;
    const vec = (col, off) => range(V).map(i => s.custom((ctx, q) => {
      const h = q.v * uV, x = x0 + i * cw + off, wd = 44, top = Math.min(yV, yV - h);
      ctx.fillStyle = q.color; ctx.globalAlpha *= 0.6; ctx.fillRect(x, top, wd, Math.abs(h)); ctx.globalAlpha /= 0.6;
      drawRich(ctx, f3(q.v), x + wd / 2, h >= 0 ? top - 10 : top + Math.abs(h) + 11, { size: 13, font: 'sans', color: q.color, align: 'center' });
    }, { v: 0, opacity: 0, color: col }));
    const vXi = vec(COL.A, 10), vBar = vec(COL.samp, 58);
    const mid = s.line(hidden({ x1: x0, x2: x0 + V * cw, y1: yV, y2: yV, color: C.GREY_C, width: 1.5 }));
    const vLab = T(s, { x: x0 - 12, y: yV, text: '', size: 15, align: 'right' });
    const head = T(s, { x: 480, y: 490, text: '', size: 16, align: 'center' });
    const head2 = T(s, { x: 480, y: 518, text: '', size: 15, align: 'center', color: C.GREY_B });
    const a = 1;                                                // the sampled token (token 2)
    const xiA = range(V).map(j => (j === a ? 1 : 0) - pl[j]);
    const setVec = (t, objs, vals, d = 0.7) => objs.forEach((o, i) => t.to(o, { v: vals[i] }, { dur: d }));

    s.step('One position in a sequence, a six-token vocabulary. The <span class="c-q">learner</span> and the <span class="c-e">sampler</span> are the same policy on two systems (or the sampler is a few updates stale), so their next-token probabilities differ a little.', t => {
      t.fadeIn([base, tokL, keyL]).fadeIn(barPair.flat(), { lag: 0.04 });
    });
    s.step('Make the picture exact by letting the six logits be the parameters. Then the score of a token, ξ<sub><i>v</i></sub> = ∇ log π<sub>learner</sub>(<i>v</i>), is “1 on its own logit, minus the learner’s probabilities”. For token 2 that is the orange vector below.', t => {
      t.fadeIn([mid, vLab]).set(vLab, { text: 'ξ_{2}' }).set(vXi, { opacity: 1 }); setVec(t, vXi, xiA);
      t.set(head, { text: 'ξ_v = e_v − π_learner        (with the logits as the parameters)' }).fadeIn(head);
    });
    s.step('Average the score over tokens drawn from the learner itself and it vanishes: Σ<sub><i>v</i></sub> π<sub>learner</sub>(<i>v</i>) (<i>e<sub>v</sub></i> − π<sub>learner</sub>) = π<sub>learner</sub> − π<sub>learner</sub> = 0. That is eq. (79), and it is why an on-policy gradient has no term that ignores the advantage.', t => {
      setVec(t, vXi, range(V).map(() => 0), 0.9);
      t.to(vLab, { opacity: 0 }, { dur: 0.2 }).then().set(vLab, { text: 'E_{learner}[ξ]' }).fadeIn(vLab);
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'E_learner[ξ] = π_learner − π_learner = 0        (79)' }).fadeIn(head);
    });
    const xb = ps.map((p, i) => p - pl[i]);
    s.step(`Draw the tokens from the sampler instead and the average is ξ̄ = π<sub>sampler</sub> − π<sub>learner</sub> (eq. 80), not 0. Here it is [${xb.map(f2).join(', ')}]: it points from the learner’s distribution toward the sampler’s.`, t => {
      t.fadeOut(vXi, { dur: 0.3 }).set(vBar, { opacity: 1 }); setVec(t, vBar, xb);
      t.to(vLab, { opacity: 0 }, { dur: 0.2 }).then().set(vLab, { text: 'ξ̄', color: COL.samp }).fadeIn(vLab);
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'ξ̄ = E_sampler[ξ] = π_sampler − π_learner        (80)' }).fadeIn(head);
    });
    s.step(`The expected update splits in two (eq. 81): E[<i>A</i>] ξ̄ + Cov(<i>A</i>, ξ). The second term is the learning signal. The first, the <b>drift</b>, depends on the advantages only through their mean, here E[<i>A</i>] = ${f2(EA)}, and pushes the learner toward the sampler whatever token was good.`, t => {
      setVec(t, vBar, drift); t.to(vBar, { color: COL.bad }, { dur: 0.5 });
      t.set(vXi, { color: COL.A, opacity: 1 }); setVec(t, vXi, cov);
      t.to(vLab, { opacity: 0 }, { dur: 0.2 }).then().set(vLab, { text: '' });
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'red: drift E[A]·ξ̄        orange: learning signal Cov(A, ξ)' }).fadeIn(head);
      t.set(head2, { text: `drift = ${f2(EA)} × (π_sampler − π_learner)` }).fadeIn(head2);
    });
    s.step('Score centering subtracts ξ̄ from each token’s score before multiplying by the advantage (eq. 82–85). With logits as parameters the centred score is <i>e<sub>v</sub></i> − π<sub>sampler</sub>. The drift is gone; the covariance, measured under the sampler, is untouched.', t => {
      setVec(t, vBar, range(V).map(() => 0), 0.9); t.fadeOut(vBar, { dur: 0.3 });
      t.to(head, { opacity: 0 }, { dur: 0.2 }).to(head2, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'centred: E_sampler[A (ξ − ξ̄)] = Cov_sampler(A, ξ)        (83)' }).fadeIn(head);
    });
    const k = 3, Sh = ps[0] + ps[1] + ps[2], Lh = pl[0] + pl[1] + pl[2], kap = (1 - Sh) / (1 - Lh);
    s.step(`Computing ξ̄ needs the sampler’s whole next-token distribution at every position, which is too much to store. Inference engines log the top <i>k</i> (here <i>k</i> = ${k}, mass ${Sh.toFixed(2)}). The tail is filled in with the learner’s own tail, rescaled by κ = (1 − ${Sh.toFixed(2)}) / (1 − ${Lh.toFixed(2)}) = ${kap.toFixed(3)} (eq. 86). Because the learner’s scores average to 0, only the head tokens enter the sum (eq. 87).`, t => {
      [3, 4, 5].forEach(i => t.to(barPair[i][1], { v: kap * pl[i] }, { dur: 0.8 }));
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: `tail of the sampler ≈ κ × tail of the learner, κ = ${kap.toFixed(3)}` }).fadeIn(head);
      t.indicate(tokL.slice(3), { color: COL.samp });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 8: PPO, the core of the p. 93 listing (6.3.6)
  function scenePpo() {
    const VAR = { rewards: COL.r, returns: COL.r, values: COL.V, advantages: COL.A, ratio: COL.pol, eps: COL.kl, pg_losses1: COL.A, pg_losses2: COL.kl, pg_loss_max: COL.now, clip_frac: COL.kl, completion_mask: COL.mask };
    const s = new Scene('#s-ppo', { code: { title: 'PPO loss, pp. 92–93 (core lines)', lang: 'py', vars: VAR, lines: [
      ['1', 'rewards = rewards - beta * per_token_kl'],
      ['2', 'for t in reversed(range(L)):'],
      ['3', '  running = (rewards[:, t] + gamma * running)'],
      ['', '            * completion_mask[:, t]'],
      ['4', '  returns[:, t] = running'],
      ['5', 'advantages = returns - values.detach()'],
      ['6', 'ratio = exp(new_per_token_logps - per_token_logps)'],
      ['7', 'pg_losses1 = -advantages * ratio'],
      ['8', 'pg_losses2 = -advantages * clamp(ratio, 1 - eps, 1 + eps)'],
      ['9', 'pg_loss_max = max(pg_losses1, pg_losses2)'],
      ['10', 'clip_frac = ((pg_losses2 > pg_losses1) * mask).sum()'],
      ['', '            / mask.sum()'],
    ] } });
    const L = 4, mask = [[1, 1, 1, 1], [1, 1, 1, 0]], beta = 0.1;
    const kl = [[0.2, 0.1, 0.3, 0.2], [0.1, 0.4, 0.2, 0]];
    const rm = [1, 0];
    const rew = [0, 1].map(i => range(L).map(t => ((mask[i][t] && (t === L - 1 || !mask[i][t + 1])) ? rm[i] : 0) - beta * kl[i][t] * mask[i][t]));
    const ret = rew.map((r, i) => { const o = [0, 0, 0, 0]; let run = 0; for (let t = L - 1; t >= 0; t--) { run = (r[t] + run) * mask[i][t]; o[t] = run; } return o; });
    const val = [[0.5, 0.6, 0.7, 0.8], [0.5, 0.3, 0.2, 0.4]];
    const adv = ret.map((r, i) => r.map((x, t) => (mask[i][t] ? x - val[i][t] : 0)));
    const ratio = [[1.30, 1.05, 0.90, 1.25], [0.70, 1.10, 0.95, 1]];
    const eps = 0.2, clamp = x => Math.min(1 + eps, Math.max(1 - eps, x));
    const l1 = adv.map((a, i) => a.map((x, t) => -x * ratio[i][t])), l2 = adv.map((a, i) => a.map((x, t) => -x * clamp(ratio[i][t])));
    const mx = l1.map((r, i) => r.map((x, t) => Math.max(x, l2[i][t])));
    const clipped = l1.map((r, i) => r.map((x, t) => mask[i][t] && l2[i][t] > x));
    const nClip = sum(clipped.flat().map(Number)), nTok = sum(mask.flat());
    const rowsDef = [['reward − β·KL', rew, COL.r, f2], ['returns', ret, COL.r, f2], ['values', val, COL.V, f2], ['advantages', adv, COL.A, f2], ['ratio', ratio, COL.pol, f2], ['pg_losses1', l1, COL.A, f3], ['pg_losses2', l2, COL.kl, f3], ['pg_loss_max', mx, COL.now, f3]];
    const x0 = 210, cw = 82, gx = 4 * (cw + 3) + 26, y0 = 64, rh = 52;
    const G = rowsDef.map(([name, data, col, fmt], r) => {
      const cells = [0, 1].map(i => range(L).map(t => s.cell(hidden({ x: x0 + i * gx + t * (cw + 3), y: y0 + r * rh, w: cw, h: 36, radius: 4,
        stroke: mask[i][t] ? col : C.GREY_D, text: mask[i][t] ? fmt(data[i][t]) : 'pad', font: 'sans', textSize: 14, textColor: mask[i][t] ? col : C.GREY_D }))));
      const lab = T(s, { x: x0 - 14, y: y0 + r * rh + 18, text: name, size: 14, color: col, align: 'right', font: 'mono' });
      return { cells, lab };
    });
    const hd = [0, 1].map(i => T(s, { x: x0 + i * gx + 2 * (cw + 3) - 2, y: y0 - 20, text: `completion ${i + 1}: reward-model score ${rm[i]}`, size: 14, align: 'center', color: COL.r }));
    const foot = T(s, { x: 480, y: 500, text: '', size: 16, align: 'center' });
    const show = (t, r, lag = 0.03) => t.fadeIn([G[r].lab, G[r].cells.flat()], { lag });

    s.step(`Two completions of four tokens; the second ended after three, so its last slot is padding. The reward-model score sits on the last real token, and every token pays β = ${beta} times its KL estimate (the KL is folded into the reward, PPO’s convention).`, { hl: ['1'], tok: ['rewards'], watch: { beta } }, t => {
      t.fadeIn(G.slice(1).map(g => g.lab), { to: 0.4 }).fadeIn(hd); show(t, 0);
    });
    s.step('Returns run backward over the tokens: each is its own reward plus the return after it (γ = 1). The mask zeroes the running sum on padding, so nothing leaks from padding into real tokens.', { hl: ['2', '3', '4'], tok: ['returns', 'rewards', 'completion_mask'], watch: {} }, t => {
      show(t, 1, 0.12);
      t.trace(`${s.v('returns', 'returns')}[0, 0] = ${rew[0].map(f2).join(' + ')} = ${s.v('returns', f2(ret[0][0]))}`);
    });
    s.step('The value head predicted the return from each prefix. Advantage = return − value, with the value detached so this loss does not train the value head. (The listing then whitens the advantages over the batch; this scene skips that so the numbers stay checkable. See the note below on padding.)', { hl: ['5'], tok: ['advantages', 'returns', 'values'], trace: '' }, t => {
      show(t, 2); t.then(0.2); show(t, 3);
    });
    s.step(`After a few gradient steps on this batch, the current policy’s probability of each token has moved: the ratio. Two tokens (ratios 1.30 and 1.25) have left [1 − ε, 1 + ε] = [0.8, 1.2] upward, and one (0.70) downward.`, { hl: ['6'], tok: ['ratio'], watch: { eps } }, t => {
      show(t, 4);
      [[0, 0], [0, 3], [1, 0]].forEach(([i, k]) => t.indicate(G[4].cells[i][k], { color: COL.now }));
    });
    s.step('Two candidate losses per token: the plain one, and one with the ratio clamped to [0.8, 1.2].', { hl: ['7', '8'], tok: ['pg_losses1', 'pg_losses2', 'advantages', 'ratio', 'eps'] }, t => {
      show(t, 5); t.then(0.2); show(t, 6);
    });
    s.step(`Keep the larger, the pessimistic one. Where the advantage is positive and the ratio is already above 1.2, the clamped loss wins and is flat in the ratio, so that token gets no gradient. Counting one more token explained next, ${nClip} of the ${nTok} real tokens are clipped: clip_frac = ${nClip}/${nTok} = ${(nClip / nTok).toFixed(3)}.`, { hl: ['9', '10'], tok: ['pg_loss_max', 'clip_frac', 'pg_losses1', 'pg_losses2'], watch: { clip_frac: (nClip / nTok).toFixed(3) } }, t => {
      show(t, 7);
      [0, 1].forEach(i => range(L).forEach(k => { if (clipped[i][k]) t.to(G[7].cells[i][k], { fill: COL.kl, fillOpacity: 0.3 }, { dur: 0.4 }); }));
      t.set(foot, { text: 'shaded: the clamped branch won; ratio beyond the trust region, no gradient from this token' }).fadeIn(foot);
    });
    s.step('Token 1 of completion 2 has a negative advantage and ratio 0.70, already pushed down past 0.8. There the clamped loss is the larger one too, so it also stops. Tokens whose ratio moved the helpful way past the edge stop; tokens that moved the wrong way keep their full gradient.', { hl: ['9'], tok: ['pg_loss_max'] }, t => {
      t.indicate(G[7].cells[1][0], { color: COL.now });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 9: GRPO and RLOO advantages (6.3.7)
  function sceneGrpo() {
    const VAR = { rewards: COL.r, mean_grouped_rewards: COL.V, std_grouped_rewards: COL.kl, advantages: COL.A, num_generations: COL.samp, baseline: COL.V };
    const s = new Scene('#s-grpo', { code: { title: 'GRPO advantages (p. 95), RLOO (p. 96)', lang: 'py', vars: VAR, lines: [
      ['1', 'mean_grouped_rewards = rewards.view('], ['', '    -1, num_generations).mean(dim=1)'],
      ['2', 'std_grouped_rewards = rewards.view('], ['', '    -1, num_generations).std(dim=1)'],
      ['3', '# repeat_interleave back to (B*G,)'],
      ['4', 'advantages = (rewards - mean_grouped_rewards)'],
      ['', '             / (std_grouped_rewards + 1e-4)'],
      ['5', 'advantages = advantages.unsqueeze(1)   # (B*G, 1)'],
      ['6', '# RLOO: leave-one-out baseline'],
      ['7', 'baseline = (rlhf_reward.sum(0) - rlhf_reward) / (k - 1)'],
      ['8', 'advantages = rlhf_reward - baseline'],
    ] } });
    const groups = [[1, 0, 0, 1], [1, 1, 1, 1]], G = 4;
    const mean = groups.map(g => sum(g) / G), std = groups.map((g, i) => Math.sqrt(sum(g.map(x => (x - mean[i]) ** 2)) / (G - 1)));
    const adv = groups.map((g, i) => g.map(x => (x - mean[i]) / (std[i] + 1e-4)));
    const loo = groups.map(g => g.map(x => (sum(g) - x) / (G - 1)));
    const rl = groups.map((g, i) => g.map((x, j) => x - loo[i][j]));
    const x0 = 210, y0 = [70, 300], cw = 150, rh = 44;
    const comp = groups.map((g, i) => g.map((r, j) => s.cell(hidden({ x: x0 + j * (cw + 8), y: y0[i], w: cw, h: 36, radius: 6, stroke: r ? COL.good : COL.bad,
      text: `answer ${j + 1}: r = ${r}`, font: 'sans', textSize: 14, textColor: r ? COL.good : COL.bad }))));
    const pl = [0, 1].map(i => T(s, { x: x0 - 14, y: y0[i] + 18, text: `prompt ${i + 1}`, size: 15, align: 'right', color: COL.samp }));
    const stat = [0, 1].map(i => T(s, { x: x0, y: y0[i] + 58, text: '', size: 15, color: COL.V }));
    const aRow = groups.map((g, i) => g.map((r, j) => s.cell(hidden({ x: x0 + j * (cw + 8), y: y0[i] + 80, w: cw, h: 34, radius: 5, stroke: COL.A, text: '', font: 'sans', textSize: 15, textColor: COL.A }))));
    const aLab = [0, 1].map(i => T(s, { x: x0 - 14, y: y0[i] + 97, text: 'GRPO A', size: 14, align: 'right', color: COL.A }));
    const rRow = groups.map((g, i) => g.map((r, j) => s.cell(hidden({ x: x0 + j * (cw + 8), y: y0[i] + 158, w: cw, h: 34, radius: 5, stroke: COL.A, text: '', font: 'sans', textSize: 15, textColor: COL.A }))));
    const rLab = [0, 1].map(i => T(s, { x: x0 - 14, y: y0[i] + 175, text: 'RLOO A', size: 14, align: 'right', color: COL.A }));
    const toks = range(4).flatMap(j => range(6).map(k => s.cell(hidden({ x: x0 + j * (cw + 8) + 9 + k * 22, y: y0[0] + 122, w: 18, h: 18, radius: 3, stroke: COL.A, fill: COL.A, fillOpacity: adv[0][j] > 0 ? 0.6 : 0.15 }))));
    const foot = T(s, { x: 480, y: 506, text: '', size: 16, align: 'center' });

    s.step('GRPO samples a group of <i>G</i> = 4 answers per prompt (<code>num_generations</code>) and a verifier scores each 1 or 0. Prompt 1’s group has two right and two wrong; prompt 2’s group is all right.', { hl: [], tok: ['rewards', 'num_generations'], watch: { num_generations: 4 } }, t => {
      t.fadeIn(pl).fadeIn(comp.flat(), { lag: 0.05 });
    });
    s.step(`Each group’s mean and standard deviation (unbiased, as <code>torch.std</code> computes it): ${f2(mean[0])} and ${f3(std[0])} for prompt 1, and 1.00 and 0.000 for prompt 2.`, { hl: ['1', '2', '3'], tok: ['mean_grouped_rewards', 'std_grouped_rewards', 'rewards'] }, t => {
      t.set(stat[0], { text: `mean ${f2(mean[0])}   std ${f3(std[0])}` }).set(stat[1], { text: `mean ${f2(mean[1])}   std ${f3(std[1])}` }).fadeIn(stat, { lag: 0.2 });
    });
    s.step(`Advantage = (reward − group mean) / (group std + 10<sup>−4</sup>). The right answers of prompt 1 get +${f3(adv[0][0])}, the wrong ones −${f3(-adv[0][1])}. No value network anywhere: the group is the baseline.`, { hl: ['4'], tok: ['advantages', 'rewards', 'mean_grouped_rewards', 'std_grouped_rewards'], trace: '' }, t => {
      groups[0].forEach((r, j) => t.set(aRow[0][j], { text: f3(adv[0][j]) }));
      t.fadeIn([aLab[0], aRow[0]], { lag: 0.06 });
      t.trace(`(${s.v('rewards', '1')} − ${s.v('mean_grouped_rewards', '0.5')}) / (${s.v('std_grouped_rewards', f3(std[0]))} + 1e-4) = ${s.v('advantages', f3(adv[0][0]))}`);
    });
    s.step('Prompt 2’s answers all scored 1, so every advantage is 0: the whole group, four full generations, contributes no gradient. A group with no contrast is wasted compute. That is the first diagnostic of the suggested experiments.', { hl: ['4'], tok: ['advantages'], trace: '' }, t => {
      groups[1].forEach((r, j) => t.set(aRow[1][j], { text: f3(adv[1][j]) }));
      t.fadeIn([aLab[1], aRow[1]], { lag: 0.06 }).then(0.2).indicate(aRow[1]);
      t.set(foot, { text: 'all right or all wrong → std 0 → every advantage 0 → no learning from this prompt' }).fadeIn(foot);
    });
    s.step('<code>unsqueeze(1)</code> makes the advantage shape (<i>B·G</i>, 1), so it broadcasts over every token of the answer: the bandit view of Scene 4. The KL term then goes into the loss per token, not into the reward.', { hl: ['5'], tok: ['advantages'] }, t => {
      t.fadeOut(foot, { dur: 0.2 }).fadeIn(toks, { lag: 0.02 });
    });
    s.step(`RLOO’s baseline for each answer is the mean of the <i>other</i> three. For prompt 1 the advantages come out ±${f3(rl[0][0])}: exactly <i>G</i>/(<i>G</i> − 1) = 4/3 times (reward − group mean), with no division by the standard deviation. Prompt 2 again gets zeros.`, { hl: ['6', '7', '8'], tok: ['baseline', 'advantages'] }, t => {
      [0, 1].forEach(i => groups[i].forEach((r, j) => t.set(rRow[i][j], { text: f3(rl[i][j]) })));
      t.fadeIn([rLab, rRow.flat()], { lag: 0.05 });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 10: the GAE loop (6.4.1)
  function sceneGae() {
    const VAR = { rewards: COL.r, values: COL.V, not_done: COL.mask, next_v: COL.V, delta: COL.now, gae: COL.A, advantages: COL.A, gamma: COL.kl, lam: COL.kl, targets: COL.r };
    const s = new Scene('#s-gae', { code: { title: 'GAE, token level (p. 97)', lang: 'py', vars: VAR, lines: [
      ['1', 'next_v = zeros(B); gae = zeros(B)'],
      ['2', 'for t in reversed(range(L)):'],
      ['3', '    not_done = 1.0 - done_mask[:, t]'],
      ['4', '    delta = rewards[:, t] + gamma * not_done * next_v'],
      ['', '            - values[:, t]'],
      ['5', '    gae = delta + gamma * lam * not_done * gae'],
      ['6', '    advantages[:, t] = gae'],
      ['7', '    next_v = values[:, t]'],
      ['8', 'targets = advantages + values'],
    ] } });
    const L = 5, lam = 0.95, gamma = 1;
    const r = [0, 0, 0, 0, 1], v = [0.40, 0.45, 0.30, 0.55, 0.70], done = [0, 0, 0, 0, 1];
    const d = [], a = [];
    let nv = 0, g = 0;
    for (let t = L - 1; t >= 0; t--) { const nd = 1 - done[t]; d[t] = r[t] + gamma * nd * nv - v[t]; g = d[t] + gamma * lam * nd * g; a[t] = g; nv = v[t]; }
    const x0 = 250, cw = 110, y0 = 80, rh = 62;
    const mk = (vals, col, fmt, r2) => row(s, { x: x0, y: y0 + r2 * rh, vals, cw, h: 40, color: col, fmt, size: 15 });
    const tokR = mk(range(L).map(i => `token ${i + 1}`), COL.pol, v2 => v2, 0);
    const rR = mk(r, COL.r, v2 => f2(v2), 1), vR = mk(v, COL.V, v2 => f2(v2), 2), dR = mk(d, COL.now, v2 => f3(v2), 3), aR = mk(a, COL.A, v2 => f3(v2), 4);
    const lab = [['rewards', COL.r], ['values', COL.V], ['delta', COL.now], ['advantages', COL.A]].map(([n2, c], i) => T(s, { x: x0 - 14, y: y0 + (i + 1) * rh + 20, text: n2, size: 15, color: c, align: 'right', font: 'mono' }));
    [dR, aR].forEach(rr => rr.forEach(c => { c.p0.text = c.cur.text = ''; }));
    const cmp = T(s, { x: x0, y: y0 + 5 * rh + 30, text: '', size: 15, color: C.GREY_B });
    const cmp2 = T(s, { x: x0, y: y0 + 5 * rh + 58, text: '', size: 15, color: C.GREY_B });
    const lam0 = d, lam1 = range(L).map(t => sum(d.slice(t)));

    s.step('One completion of five tokens. The only reward is 1 on the last token, which is the terminal one (<code>done_mask</code> = 1). The value head’s predictions rise and fall as the answer is written.', { hl: ['1'], tok: ['rewards', 'values'], watch: { gamma: 1, lam: lam } }, t => {
      t.fadeIn(tokR, { lag: 0.03 }).fadeIn([lab[0], rR, lab[1], vR], { lag: 0.03 }).fadeIn([lab[2], lab[3], dR, aR]);
    });
    for (let t2 = L - 1; t2 >= 0; t2--) {
      const nd = 1 - done[t2], nvv = t2 === L - 1 ? 0 : v[t2 + 1], gNext = t2 === L - 1 ? 0 : a[t2 + 1];
      const cap = t2 === L - 1
        ? `The loop runs backward. At the last token <code>not_done</code> = 0, so nothing after it is bootstrapped: δ = ${f2(r[t2])} − ${f2(v[t2])} = ${f3(d[t2])}, and the accumulator restarts from it.`
        : `Token ${t2 + 1}: δ = 0 + ${f2(nvv)} − ${f2(v[t2])} = ${f3(d[t2])}, how much this token moved the prediction. Then gae = δ + 0.95 × ${f3(gNext)} = ${f3(a[t2])}.`;
      s.step(cap, { hl: ['3', '4'], tok: ['delta', 'rewards', 'next_v', 'values', 'not_done'], watch: { t: t2, not_done: nd, next_v: f2(t2 === L - 1 ? 0 : nvv), gamma: 1, lam }, trace: '' }, t => {
        t.indicate(tokR[t2], { dur: 0.5 }).set(dR[t2], { text: f3(d[t2]) }).fadeIn(dR[t2], { dur: 0.01 }).indicate(dR[t2], { color: COL.now, dur: 0.5 });
        t.trace(`${s.v('delta')} = ${s.v('rewards', f2(r[t2]))} + ${nd} × ${s.v('next_v', f2(t2 === L - 1 ? 0 : nvv))} − ${s.v('values', f2(v[t2]))} = ${s.v('delta', f3(d[t2]))}`).mark();
        t.hl(['5', '6', '7']).tok(['gae', 'delta', 'lam', 'gamma', 'advantages', 'next_v']).watch({ t: t2, delta: f3(d[t2]), gae: f3(a[t2]), gamma: 1, lam });
        t.set(aR[t2], { text: f3(a[t2]) }).indicate(aR[t2], { color: COL.A, dur: 0.5 });
        t.trace(`${s.v('gae')} = ${s.v('delta', f3(d[t2]))} + 1 × ${lam} × ${nd} × ${s.v('gae', f3(t2 === L - 1 ? 0 : gNext))} = ${s.v('gae', f3(a[t2]))}`);
      });
    }
    s.step(`The two ends of the dial. λ = 0 keeps only each token’s own δ (low variance, and as biased as the value head): [${lam0.map(f2).join(', ')}]. λ = 1 adds every later δ, which telescopes to return − value (unbiased, noisy): [${lam1.map(f2).join(', ')}]. λ = 0.95 sits between.`, { hl: ['8'], tok: ['targets', 'advantages', 'values'], watch: { lam }, trace: '' }, t => {
      t.set(cmp, { text: `λ = 0 :  ${lam0.map(f2).join('   ')}` }).set(cmp2, { text: `λ = 1 :  ${lam1.map(f2).join('   ')}` }).fadeIn([cmp, cmp2], { lag: 0.3 });
      t.trace(`${s.v('targets')} = ${s.v('advantages')} + ${s.v('values')}<br>        = [${a.map((x, i) => f2(x + v[i])).join(', ')}]`);
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch06b]', fn.name, e); } };
  [sceneEos, sceneCases, sceneAgg, sceneBandit, sceneAsync, sceneTis, sceneCenter, scenePpo, sceneGrpo, sceneGae].forEach(run);
})();
