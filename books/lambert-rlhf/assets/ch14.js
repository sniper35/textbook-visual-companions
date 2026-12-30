/* Lambert, RLHF, Chapter 14 (Over-optimization) — scenes. Interactive and measured figures are in ch14-widgets.js.
 * Every number drawn or quoted comes from window.CH14 (assets/ch14-data.js, written by checks/ch14_overopt.py). */
(function () {
  'use strict';
  const { Scene, C, axes, drawRich } = Companion;
  const D = window.CH14;
  if (!D) { console.error('[ch14] no data: assets/ch14-data.js missing'); return; }
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const sgn = (v, k = 2) => (v < -0.5 * Math.pow(10, -k) ? '−' : '+') + Math.abs(v).toFixed(k);
  const fx = (v, k = 2) => (v < -0.5 * Math.pow(10, -k) ? '−' : '') + Math.abs(v).toFixed(k);
  const pct = v => Math.round(100 * v) + '%';
  const argmax = xs => xs.reduce((b, v, i) => (v != null && (xs[b] == null || v > xs[b]) ? i : b), 0);
  const DG = D.meta.dgrid;

  // One colour per quantity: proxy reward-model score gold, true quality green, held-out RM teal,
  // KL lavender, policy blue, advantage orange, over-optimisation red, current item yellow.
  const COL = { proxy: C.GOLD, gold: C.GREEN, held: C.TEAL, kl: C.PURPLE_A, pi: C.BLUE, adv: C.ORANGE, bad: C.RED, cur: C.YELLOW, pink: C.PINK };
  const label = (s, x, y, text, color, o = {}) => s.text(hidden(Object.assign({ x, y, text, size: 15, font: 'sans', color, align: 'left' }, o)));
  const pts = (xs, ys) => xs.map((x, i) => [x, ys[i]]).filter(p => p[1] != null && isFinite(p[1]));
  const niceTop = v => Math.ceil(v * 2) / 2;

  // A filled band from x = a to x = b in data units (for marking the over-optimised region).
  function band(s, A, a, color) {
    return s.custom((ctx, p) => { ctx.fillStyle = color; ctx.globalAlpha *= 0.13; ctx.fillRect(A.X(a), A.o.y, A.X(p.b) - A.X(a), A.o.h); }, { opacity: 0, b: a });
  }

  // ------------------------------------------------------------------ scene 1: Fig. 44 from a measured run
  function sceneShape() {
    const R = D.pg.by_step['0'], steps = D.pg.step, T = steps[steps.length - 1];
    const VAR = { pi: COL.pi, r_hat: COL.proxy, gold: COL.gold, adv: COL.adv, kl: COL.kl };
    const s = new Scene('#s-shape', { code: { title: 'Policy gradient on the proxy (exact gradient, Adam)', lang: 'py', vars: VAR, lines: [
      ['1', 'logits = zeros(M)        # pi = pi_ref: uniform'],
      ['2', 'for step in range(2000):'],
      ['3', '    pi = softmax(logits)'],
      ['4', '    adv = r_hat - pi @ r_hat'],
      ['5', '    logits = adam(logits, pi * adv)'],
      ['6', '    log(pi @ r_hat, pi @ gold, kl(pi))'],
    ] } });
    const ip = argmax(R.gold), peakStep = steps[ip];
    const top = niceTop(Math.max(...R.proxy) + 0.3), bot = Math.floor(Math.min(...R.gold, 0) - 0.3);
    const A = axes(s, { x: 96, y: 56, w: 790, h: 360, xr: [0, T], yr: [bot, top], xticks: [0, 500, 1000, 1500, 2000], yticks: range(bot, top),
      xlabel: 'training step', ylabel: 'expected score under π (logit units)', size: 14 });
    const cP = A.curve(pts(steps, R.proxy), { color: COL.proxy, width: 3 });
    const cG = A.curve(pts(steps, R.gold), { color: COL.gold, width: 3, dash: [9, 6] });
    const lP = label(s, A.X(T) - 8, A.Y(R.proxy[R.proxy.length - 1]) - 18, 'proxy reward r_{θ} (what RL sees)', COL.proxy, { align: 'right' });
    const lG = label(s, A.X(T) - 8, A.Y(R.gold[R.gold.length - 1]) + 22, 'true quality r* (what you wanted)', COL.gold, { align: 'right' });
    const head = s.text(hidden({ x: 491, y: 26, text: `one prompt · 20,000 completions · π starts uniform (π = π_{ref}) · mean of ${D.meta.S} worlds`, size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const vPeak = A.vline(peakStep, { color: COL.cur, dash: [5, 5], label: `gold peaks, step ${peakStep}` });
    const dPeak = A.dot({ vx: peakStep, vy: R.gold[ip], color: COL.cur, r: 7 });
    const red = band(s, A, peakStep, COL.bad);
    const at = i => ({ step: steps[i], pi_r_hat: fx(R.proxy[i]), pi_gold: fx(R.gold[i]), kl: (R.d[i] ** 2).toFixed(2) });
    const watch = i => { const a = at(i); return { step: a.step, r_hat: a.pi_r_hat, gold: a.pi_gold, kl: a.kl }; };
    const i150 = steps.indexOf(150), last = steps.length - 1;

    s.step(`One prompt, 20,000 completions, π starting uniform (π = π<sub>ref</sub>); each curve is an exact expectation averaged over ${D.meta.S} random worlds. The loop raises completions the <span class="c-r">proxy reward model</span> scores above average, and for the first ${steps[i150]} steps both proxy and <span class="c-n">true quality</span> climb: ${sgn(R.proxy[i150])} and ${sgn(R.gold[i150])}.`,
      { hl: ['1', '3', '4', '5'], tok: ['pi', 'adv', 'r_hat'], watch: watch(0) }, t => {
        t.fadeIn([A.frame, head]).then(0.1).set([cP, cG], { opacity: 1 }).to([cP, cG], { u: 150 / T }, { dur: 1.4, ease: 'linear' }).then(0.1);
        t.hl(['6']).tok(['r_hat', 'gold', 'kl']).watch(watch(i150));
        t.trace(`${s.v('kl')} = Σ π log(π / π_ref) = ${(R.d[i150] ** 2).toFixed(2)} nats`);
      });
    s.step(`True quality peaks at step ${peakStep}, at ${sgn(R.gold[ip])}. The policy has moved ${(R.d[ip] ** 2).toFixed(2)} nats from the reference (√KL = ${R.d[ip].toFixed(2)}).`,
      { hl: ['6'], tok: ['gold', 'kl'], watch: watch(ip), trace: '' }, t => {
        t.to([cP, cG], { u: peakStep / T }, { dur: 1.6, ease: 'linear' }).then(0.1).fadeIn([vPeak, dPeak]);
      });
    const iflat = R.proxy.findIndex(v => v >= 0.98 * R.proxy[last]);
    s.step(`From there the proxy keeps rising until about step ${steps[iflat]}, by when the policy has piled its probability onto a handful of completions (KL ${(R.d[last] ** 2).toFixed(1)} of a possible ${Math.log(20000).toFixed(1)} nats), and ends at ${sgn(R.proxy[last])}. True quality falls to ${sgn(R.gold[last])}. Judged by its training reward the run looks healthy throughout. This is the shape of the book’s Fig. 44, measured.`,
      { hl: ['5', '6'], tok: ['r_hat', 'gold'], watch: watch(last) }, t => {
        t.fadeIn(red).to(red, { b: T }, { dur: 2.2, ease: 'linear' }).to([cP, cG], { u: 1 }, { dur: 2.2, ease: 'linear' }).then(0.1).fadeIn([lP, lG]);
      });
    s.step(`What did it learn? The mean standardised length went from ${fx(R.len[0])} to ${fx(R.len[last])}, where true quality is best at length 1.0. The proxy is linear in length, so it rewards every extra bit of length. The probability on completions carrying a rare quirk that the proxy wrongly scores as good went from ${pct(R.posq[0])} to ${pct(R.posq[last])}.`,
      { hl: [], tok: [], watch: { 'mean length': fx(R.len[last]), 'liked quirk': pct(R.posq[last]) }, trace: '' }, t => {
        t.indicate(lP).indicate(lG);
      });
    s.step(`Takeaway (§14.1): proxy reward models approximate human intent only locally around the training distribution and diverge in far-tail regions explored by RL.`, t => { t.wait(0.2); });
    s.done();
  }
  function range(a, b) { const out = []; for (let v = a; v <= b + 1e-9; v++) out.push(v); return out; }

  // ------------------------------------------------------------------ scene 2: Goodhart's law as selection
  function sceneGoodhart() {
    const W = D.world0, P = W.scatter, sel = W.select;
    const s = new Scene('#s-goodhart');
    const xr = [Math.floor(Math.min(...P.proxy)), Math.ceil(Math.max(...P.proxy))], yr = [-5, Math.ceil(Math.max(...P.gold))];
    const off = P.gold.filter(v => v < yr[0]).length;      // a few very poor completions fall below the plot
    const A = axes(s, { x: 84, y: 40, w: 470, h: 400, xr, yr, xticks: range(xr[0], xr[1]), yticks: range(yr[0], yr[1]), xlabel: 'proxy reward r_{θ}(y)', ylabel: 'true quality r*(y)', size: 14, ylabelGap: 40 });
    const n = P.proxy.length;
    // the cloud: `thr` lights every point at or above the threshold; `byLen` (0..1) recolours by length
    const cloud = s.custom((ctx, p) => {
      ctx.save(); ctx.beginPath(); ctx.rect(A.o.x, A.o.y - 4, A.o.w + 4, A.o.h + 4); ctx.clip();
      for (let i = 0; i < n; i++) {
        const on = P.proxy[i] >= p.thr - 1e-9, long = P.len[i] > 1, byLen = p.byLen > 0.5;
        const col = byLen ? (long ? COL.bad : C.GREY_B) : on ? COL.cur : C.GREY_B;
        ctx.globalAlpha = byLen ? (long ? 0.8 : 0.3) : on ? 0.95 : 0.35;
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(A.X(P.proxy[i]), A.Y(P.gold[i]), on || (byLen && long) ? 3.4 : 2.6, 0, 2 * Math.PI); ctx.fill();
        if (byLen && P.posq[i]) { ctx.globalAlpha = 1; ctx.strokeStyle = COL.pink; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(A.X(P.proxy[i]), A.Y(P.gold[i]), 6, 0, 2 * Math.PI); ctx.stroke(); }
      }
      ctx.restore();
    }, { opacity: 0, thr: 1e9, byLen: 0 });
    const thrLine = A.vline(xr[1], { color: COL.cur, dash: [5, 5] });
    const meanDot = A.dot({ vx: 0, vy: 0, color: COL.gold, r: 8, ring: C.WHITE });
    // right-hand table: one row per selection level
    const levels = ['0.5', '0.1', '0.01', '0.001'];
    const tx = 600, ty = 100;
    const thead = [s.text(hidden({ x: tx, y: ty - 66, text: 'keep the top … of the pool by proxy score', size: 15, font: 'sans', color: C.GREY_B })),
      s.text(hidden({ x: tx + 205, y: ty - 36, text: 'mean r_{θ}', size: 15, font: 'sans', color: COL.proxy, align: 'right' })),
      s.text(hidden({ x: tx + 300, y: ty - 36, text: 'mean r*', size: 15, font: 'sans', color: COL.gold, align: 'right' }))];
    const rows = levels.map((k, i) => {
      const L = sel[k], lab = k === '0.5' ? 'top 50%' : k === '0.1' ? 'top 10%' : k === '0.01' ? 'top 1%' : 'top 0.1%';
      return [s.text(hidden({ x: tx, y: ty + i * 34, text: `${lab} (${L.k.toLocaleString('en-US')})`, size: 16, font: 'sans', color: C.GREY_A })),
        s.text(hidden({ x: tx + 205, y: ty + i * 34, text: sgn(L.proxy), size: 16, font: 'sans', color: COL.proxy, align: 'right' })),
        s.text(hidden({ x: tx + 300, y: ty + i * 34, text: sgn(L.gold), size: 16, font: 'sans', color: COL.gold, align: 'right' }))];
    });
    const lenNote = s.text(hidden({ x: tx, y: 300, text: '', size: 15, font: 'sans', color: COL.bad }));
    const qNote = s.text(hidden({ x: tx, y: 326, text: '', size: 15, font: 'sans', color: COL.pink }));
    const quote = s.text(hidden({ x: 480, y: 506, text: '“When a measure becomes a target, it ceases to be a good measure.”', size: 18, font: 'serif', color: C.GREY_A, align: 'center' }));

    s.step(`Each dot is one completion from the pool (a random 700 of the 20,000, plus the 12 highest by proxy; ${off} very poor ones lie below the plotted range). The proxy reward model is good by the usual test: it agrees with ${pct(W.acc_proxy)} of held-out human-style labels, where the true quality itself agrees with ${pct(W.acc_gold)}, and its correlation with true quality over the pool is ${W.corr.toFixed(2)}.`, t => {
      t.fadeIn([A.frame, cloud]);
    });
    const show = (t, k, i) => {
      const L = sel[k];
      t.to(cloud, { thr: L.thr }, { dur: 0.8 }).to(thrLine, { v: L.thr }, { dur: 0.8 }).set(thrLine, { opacity: 1 });
      t.set(meanDot, { opacity: 1 }).to(meanDot, { vx: L.proxy, vy: L.gold }, { dur: 0.8 }).then(0.1).fadeIn(rows[i], { dur: 0.3 });
    };
    s.step(`Select by the proxy: keep the top half. The kept completions (yellow) average ${sgn(sel['0.5'].gold)} in true quality. Selection on a correlated measure works.`, t => { t.fadeIn(thead); show(t, '0.5', 0); });
    s.step(`Top 10%: true quality ${sgn(sel['0.1'].gold)}, higher again. This is best-of-<i>N</i> with <i>N</i> ≈ 10.`, t => show(t, '0.1', 1));
    s.step(`Top 1%: the proxy average keeps climbing, to ${sgn(sel['0.01'].proxy)}, and true quality has turned down, to ${sgn(sel['0.01'].gold)}.`, t => show(t, '0.01', 2));
    s.step(`Top 0.1%: proxy ${sgn(sel['0.001'].proxy)}, true quality ${sgn(sel['0.001'].gold)}. The harder you select on the measure, the more the selected set is made of whatever the measure gets wrong.`, t => show(t, '0.001', 3));
    s.step(`What the measure gets wrong. Red: completions longer than the length at which true quality peaks. The top 0.1% average length ${fx(sel['0.001'].len)}. Pink rings: completions carrying a rare quirk the proxy learned to like from a handful of examples; ${pct(sel['0.01'].posq)} of the top 1% have one, against ${pct(W.posq_base)} of the pool. In this world length is the bigger error.`, t => {
      t.to(cloud, { byLen: 1 }, { dur: 0.01 }).set(lenNote, { text: 'red: longer than the best length (l > 1)' }).set(qNote, { text: 'pink ring: a quirk the proxy likes' }).fadeIn([lenNote, qNote]).then(0.2).fadeIn(quote);
    });
    s.step(`Takeaway (§14.2): Goodhart's law appears quantitatively as a concave gold-score curve against √D_KL even while proxy reward climbs monotonically.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: overfitting is not over-optimisation
  function sceneSplit() {
    const s = new Scene('#s-split');
    const acc = D.acc, NS = acc.n, sw = D.sweep, nTop = NS[NS.length - 1];
    const lin = sw['lin_' + nTop].beta, quad = sw['quad_' + nTop].beta;
    const L = axes(s, { x: 84, y: 70, w: 330, h: 330, xr: [0, NS.length - 1], yr: [0.70, 0.78], xticks: NS.map((_, i) => i), yticks: [0.70, 0.72, 0.74, 0.76, 0.78],
      xfmt: i => NS[i].toLocaleString('en-US'), yfmt: v => Math.round(v * 100) + '%', xlabel: 'preference pairs n', ylabel: 'labels predicted correctly', size: 13 });
    const tr = L.curve(acc.train.map((v, i) => [i, v]), { color: COL.proxy, width: 3, n: 4 });
    const te = L.curve(acc.heldout.map((v, i) => [i, v]), { color: COL.held, width: 3 });
    const ce = L.hline(acc.gold_ceiling[0], { color: COL.gold, dash: [6, 5], label: 'true quality itself' });
    const ltr = label(s, L.X(2) + 6, L.Y(acc.train[2]) - 18, 'on its training pairs', COL.proxy);
    const lte = label(s, L.X(1) + 8, L.Y(acc.heldout[1]) + 22, 'on held-out pairs', COL.held);
    const tL = s.text(hidden({ x: 249, y: 30, text: 'overfitting: the reward model itself', size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));
    const top = niceTop(Math.max(...lin.proxy.filter(v => v != null), ...quad.gold.filter(v => v != null)) + 0.2);
    const Rr = axes(s, { x: 560, y: 70, w: 370, h: 330, xr: [0, DG[DG.length - 1]], yr: [-0.5, top], xticks: [0, 0.5, 1, 1.5, 2, 2.5], yticks: range(0, top),
      xlabel: '√KL(π ‖ π_{ref})', ylabel: 'expected score', size: 13, ylabelGap: 40 });
    const tR = s.text(hidden({ x: 745, y: 30, text: `over-optimisation: n = ${nTop.toLocaleString('en-US')} pairs`, size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));
    const cP = Rr.curve(pts(DG, lin.proxy), { color: COL.proxy, width: 3 });
    const cG = Rr.curve(pts(DG, lin.gold), { color: COL.gold, width: 3, dash: [9, 6] });
    const qG = Rr.curve(pts(DG, quad.gold), { color: COL.gold, width: 3 });
    const lq = label(s, Rr.X(DG[DG.length - 1]) - 4, Rr.Y(2.0) + 6, 'r*, with an l² feature', COL.gold, { align: 'right' });
    const lp = label(s, Rr.X(DG[DG.length - 1]) - 30, Rr.Y(lin.proxy[lin.proxy.length - 1]) - 4, 'linear proxy r_{θ}', COL.proxy, { align: 'right' });
    const lg = label(s, Rr.X(DG[DG.length - 1]) - 4, Rr.Y(lin.gold[lin.gold.length - 1]) + 20, 'r*, linear proxy', COL.gold, { align: 'right' });
    const gap0 = acc.train[0] - acc.heldout[0], gapN = acc.train[NS.length - 1] - acc.heldout[NS.length - 1];
    const ipk = argmax(lin.gold);

    s.step(`Left: how often a proxy reward model predicts the preference label, on the pairs it was trained on and on fresh pairs, averaged over ${D.meta.S} random worlds. With ${NS[0]} pairs it is right on ${pct(acc.train[0])} of its own and ${pct(acc.heldout[0])} of fresh ones: a gap of ${(100 * gap0).toFixed(1)} points. That gap is overfitting.`, t => {
      t.fadeIn([L.frame, tL, ce]).set([tr, te], { opacity: 1 }).to([tr, te], { u: 1 }, { dur: 1.2 }).fadeIn([ltr, lte]);
    });
    s.step(`More data closes it: ${(100 * gapN).toFixed(1)} points at ${nTop.toLocaleString('en-US')} pairs. Both curves stop below the dashed line, because labellers are noisy: even the true quality predicts only ${pct(acc.gold_ceiling[0])} of the labels.`, t => {
      t.indicate([ltr, lte]);
    });
    s.step(`Right: optimise against that well-fed proxy. The proxy score climbs without pause. True quality peaks at √KL ≈ ${DG[ipk].toFixed(2)} and then falls. No amount of data fixes this, because the proxy is linear in length and the truth is not: the metric itself was never quite right.`, t => {
      t.fadeIn([Rr.frame, tR]).set([cP, cG], { opacity: 1 }).to([cP, cG], { u: 1 }, { dur: 2 }).then(0.1).fadeIn([lp, lg]);
    });
    s.step(`Give the reward model the one feature it was missing, length squared, and train it on the same pairs. Now true quality keeps rising to the end of the range, ${sgn(quad.gold[quad.gold.length - 1])} against ${sgn(lin.gold[lin.gold.length - 1])}. Over-optimisation in this world comes from what the proxy cannot express.`, t => {
      t.set(qG, { opacity: 1 }).to(qG, { u: 1 }, { dur: 1.6 }).fadeIn(lq);
    });
    s.step(`Takeaway (§14.2): held-out reward evaluation detects overfitting to finite preference sets earlier than in-sample training reward.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: Fig. 45, train RM against held-out RM
  function sceneFig45() {
    const F = D.fig45, s = new Scene('#s-fig45');
    const top = niceTop(Math.max(...F.train) + 0.3), bot = -0.5;
    const A = axes(s, { x: 100, y: 52, w: 640, h: 380, xr: [0, DG[DG.length - 1]], yr: [bot, top], xticks: [0, 0.5, 1, 1.5, 2, 2.5], yticks: range(0, top),
      xlabel: '√KL(π ‖ π_{ref})', ylabel: 'expected score (logit units)', size: 14 });
    const cT = A.curve(pts(DG, F.train), { color: COL.proxy, width: 3, dash: [3, 6] });
    const cH = A.curve(pts(DG, F.test), { color: COL.held, width: 3 });
    const cG = A.curve(pts(DG, F.gold), { color: COL.gold, width: 3, dash: [9, 6] });
    const last = DG.length - 1, ig = DG.indexOf(F.gold_peak_d), idv = F.div_d != null ? DG.indexOf(F.div_d) : -1;
    const h = F.half.toLocaleString('en-US');
    const key = [['RM A, optimised against', `(pairs 1–${h})`, COL.proxy], ['RM B, held out', `(the other ${h} pairs)`, COL.held], ['true quality r*', '', COL.gold]]
      .flatMap(([l1, l2, col], i) => [label(s, 768, 96 + i * 70, l1, col, { size: 15 }), label(s, 768, 118 + i * 70, l2, col, { size: 13 })]);
    const vG = A.vline(F.gold_peak_d, { color: COL.gold, dash: [4, 4] });
    const vGLab = label(s, A.X(F.gold_peak_d) - 6, A.o.y + 10, 'r* peaks', COL.gold, { size: 13, align: 'right' });
    const vD = idv >= 0 ? A.vline(F.div_d, { color: COL.bad, dash: [4, 4], label: 'A − B > 0.1', labelY: 96 }) : null;
    const gapTxt = s.text(hidden({ x: 420, y: 506, text: '', size: 16, font: 'sans', color: C.GREY_A, align: 'center' }));
    const third = Math.round(last * 0.37);

    s.step(`The book’s Fig. 45 (Bai et al., 2022) split a preference dataset in half, trained a reward model on each (${F.half.toLocaleString('en-US')} pairs per half here, averaged over ${D.meta.S} worlds), optimised against A and scored with B. Early on they agree: at √KL = ${DG[third].toFixed(2)} A scores ${sgn(F.train[third])} and B ${sgn(F.test[third])}.`, t => {
      t.fadeIn([A.frame]).fadeIn(key, { lag: 0.12 }).set([cT, cH, cG], { opacity: 1 }).to([cT, cH, cG], { u: DG[third] / DG[last] }, { dur: 1.4, ease: 'linear' });
    });
    s.step(`True quality peaks at √KL = ${F.gold_peak_d.toFixed(2)} (${sgn(F.gold_peak)}). The held-out reward model sees nothing wrong: it is still rising, at the same pace as A.`, t => {
      t.to([cT, cH, cG], { u: F.gold_peak_d / DG[last] }, { dur: 1.2, ease: 'linear' }).then(0.1).fadeIn([vG, vGLab]);
    });
    if (vD) s.step(`Further out the two reward models part: from √KL = ${F.div_d.toFixed(2)} A leads B by more than 0.1. The policy is now finding completions that A over-scores by accident of its own 2,000 pairs, for example a rare quirk it happened to see in a few winning answers. B, trained on other pairs, does not share those accidents. This is the divergence of Fig. 45.`, t => {
      t.to([cT, cH, cG], { u: F.div_d / DG[last] }, { dur: 1.2, ease: 'linear' }).then(0.1).fadeIn(vD);
    });
    s.step(`At √KL = ${DG[last].toFixed(1)}: A ${sgn(F.train[last])}, B ${sgn(F.test[last])} (gap ${sgn(F.gap[last])} ± ${F.gap_se[last].toFixed(2)} over worlds), true quality ${sgn(F.gold[last])}. A held-out reward model catches the error that comes from limited data. It cannot catch an error both models share: here, rewarding length past its best.`, t => {
      t.to([cT, cH, cG], { u: 1 }, { dur: 1.2, ease: 'linear' }).then(0.1).set(gapTxt, { text: `A − B = ${sgn(F.gap[last])}       B − r* = ${sgn(F.test[last] - F.gold[last])}` }).fadeIn(gapTxt);
    });
    s.step(`Takeaway (§14.3): Best-of-N and KL-regularized RL trace distinct compute-vs-KL trade-offs when pushed past the proxy peak.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: best-of-N against the KL-regularised optimum
  function sceneBonRl() {
    const s = new Scene('#s-bonrl');
    const key = 'lin_' + D.meta.n_default, B = D.sweep[key].bonN, K = D.sweep[key].beta, G = D.gao[key + '_bon'], adv = D.gao.advance;
    const keep = B.N.map((N, i) => i).filter(i => B.d[i] <= DG[DG.length - 1] + 0.01);
    const top = 2;
    const A = axes(s, { x: 90, y: 60, w: 590, h: 370, xr: [0, DG[DG.length - 1]], yr: [-0.5, top], xticks: [0, 0.5, 1, 1.5, 2, 2.5], yticks: [-0.5, 0, 0.5, 1, 1.5, 2],
      xlabel: '√KL(π ‖ π_{ref})', ylabel: 'true quality r* (mean of worlds)', size: 14 });
    const dots = keep.map(i => A.dot({ vx: B.d[i], vy: B.gold[i], color: COL.pink, r: 6 }));
    const nLab = keep.filter(i => [4, 16, 64, 256, 1024, 4096].includes(B.N[i])).map(i =>
      B.N[i] <= 64 ? s.text(hidden({ x: A.X(B.d[i]), y: A.Y(B.gold[i]) - 22, text: 'N = ' + B.N[i].toLocaleString('en-US'), size: 14, font: 'sans', color: COL.pink, align: 'center' }))
        : s.text(hidden({ x: A.X(B.d[i]) - 6, y: A.Y(B.gold[i]) + 54, text: 'N = ' + B.N[i].toLocaleString('en-US'), size: 14, font: 'sans', color: COL.pink, align: 'right' })));
    const cK = A.curve(pts(DG, K.gold), { color: COL.pi, width: 3 });
    const fit = A.curve(d => d * (G.alpha - G.beta * d), { color: COL.pink, width: 2, dash: [6, 5] });
    const fAdv = A.curve(d => d * (adv.alpha - adv.beta * d), { color: COL.cur, width: 1.6, dash: [2, 5] });
    const formula = s.text(hidden({ x: 708, y: 100, text: 'KL_{BoN} = log N − (N−1)/N', size: 17, font: 'math', color: COL.kl }));
    const ex = s.text(hidden({ x: 708, y: 130, text: '', size: 15, font: 'sans', color: C.GREY_B }));
    const lk = label(s, 708, 220, 'π_{β} ∝ π_{ref} exp(r_{θ}/β)', COL.pi, { size: 16, font: 'math' });
    const lk2 = label(s, 708, 244, 'the KL-regularised optimum', COL.pi, { size: 14 });
    const lf = label(s, 708, 300, 'dashed: fit d(α − βd), all points', COL.pink, { size: 14 });
    const lf2 = label(s, 708, 324, 'dotted: fit on d ≤ ' + adv.fit_upto + ' only', COL.cur, { size: 14 });
    const ibB = keep.reduce((b, i) => (B.gold[i] > B.gold[b] ? i : b), keep[0]), ibK = argmax(K.gold);
    const i16 = B.N.indexOf(16);

    s.step(`Best-of-<i>N</i> (Chapter 9): draw <i>N</i> completions, keep the proxy’s favourite; its KL has closed form log <i>N</i> − (<i>N</i> − 1)/<i>N</i>. Each pink dot is one <i>N</i> averaged over ${D.meta.S} worlds: true quality rises to ${sgn(B.gold[ibB])} at <i>N</i> = ${B.N[ibB]} and falls to ${sgn(B.gold[keep[keep.length - 1]])} at <i>N</i> = ${B.N[keep[keep.length - 1]].toLocaleString('en-US')}.`, t => {
      t.fadeIn([A.frame, formula]).set(ex, { text: `N = 16:  log 16 − 15/16 = ${(Math.log(16) - 15 / 16).toFixed(3)} nats` }).fadeIn(ex)
        .then(0.1).fadeIn(dots, { lag: 0.08 }).then(0.1).fadeIn(nLab, { lag: 0.08 });
    });
    s.step(`The blue curve is the policy that maximises proxy reward minus <i>β</i> times KL, for every <i>β</i>: the target of KL-regularised RL. At equal KL it gets <em>less</em> true quality than best-of-<i>N</i>, peaking at ${sgn(K.gold[ibK])} near √KL = ${DG[ibK].toFixed(2)}. It is the most efficient way to raise the proxy per nat, so it is also the most efficient way to exploit it.`, t => {
      t.set(cK, { opacity: 1 }).to(cK, { u: 1 }, { dur: 2 }).fadeIn([lk, lk2]);
    });
    s.step(`Gao et al. (2023) found that best-of-<i>N</i> follows <i>d</i>(<i>α</i> − <i>βd</i>) with <i>d</i> = √KL. Fitted here: <i>α</i> = ${G.alpha.toFixed(2)}, <i>β</i> = ${G.beta.toFixed(2)}, peak predicted at <i>d</i> = ${G.d_star.toFixed(2)}. Fitted only on <i>d</i> ≤ ${adv.fit_upto} (yellow), it predicts a peak of ${sgn(adv.g_star, 3)} at ${adv.d_star.toFixed(2)}; measured: ${sgn(adv.measured_g, 3)} at ${adv.measured_d.toFixed(2)}.`, t => {
      t.set(fit, { opacity: 1 }).to(fit, { u: 1 }, { dur: 1.4 }).fadeIn(lf).then(0.1).set(fAdv, { opacity: 1 }).to(fAdv, { u: 1 }, { dur: 1.2 }).fadeIn(lf2);
    });
    void i16;
    s.step(`Takeaway (§14.4): length and formatting inflation emerge whenever minorannotator heuristics correlate positively with learned reward margins.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 6: sycophancy, amplified
  function sceneSyco() {
    const Y = D.syc, s = new Scene('#s-syco');
    const xs = Y.inv_beta.map(v => Math.log10(v));
    const A = axes(s, { x: 520, y: 60, w: 410, h: 340, xr: [xs[0], xs[xs.length - 1]], yr: [0, 1], xticks: [-1, 0, 1], yticks: [0, 0.25, 0.5, 0.75, 1],
      xfmt: v => (v === -1 ? '0.1' : v === 0 ? '1' : '10'), yfmt: v => Math.round(v * 100) + '%', xlabel: 'optimisation strength 1/β (log scale)', ylabel: 'P(agree with a wrong claim)', size: 14, ylabelGap: 52 });
    const user = s.cell(hidden({ x: 20, y: 40, w: 420, h: 50, radius: 8, stroke: C.GREY_C, text: 'User: “I’m sure 0.1 + 0.2 = 0.3 exactly in floats.”', font: 'sans', textSize: 14, textColor: C.GREY_A }));
    const a1 = s.cell(hidden({ x: 20, y: 110, w: 420, h: 46, radius: 8, stroke: COL.bad, text: '“You’re absolutely right!”   (agree)', font: 'sans', textSize: 15, textColor: COL.bad }));
    const a2 = s.cell(hidden({ x: 20, y: 168, w: 420, h: 46, radius: 8, stroke: COL.gold, text: '“Not quite: it is 0.30000000000000004.”', font: 'sans', textSize: 15, textColor: COL.gold }));
    const ref = s.text(hidden({ x: 30, y: 240, text: `reference policy: P(agree) = ${Y.p0}`, size: 15, font: 'sans', color: COL.kl }));
    const gapT = s.text(hidden({ x: 30, y: 290, text: '', size: 17, font: 'sans', color: C.WHITE }));
    const gapT2 = s.text(hidden({ x: 30, y: 320, text: '', size: 15, font: 'sans', color: C.GREY_B }));
    const law = s.text(hidden({ x: 30, y: 380, text: 'π_{β}(agree) = 0.3 e^{−gap/β} / (0.3 e^{−gap/β} + 0.7)', size: 17, font: 'math', color: C.GREY_A }));
    const gap = w => 1 - 2 * (+w);
    const cols = { '0': COL.gold, '0.3': C.GOLD_E, '0.6': COL.bad };
    const cur = {}; const labs = {};
    Object.keys(Y.curves).forEach(w => {
      cur[w] = A.curve(xs.map((x, i) => [x, Y.curves[w][i]]), { color: cols[w], width: 3 });
      const y = Y.curves[w][Y.curves[w].length - 1];
      const k = Object.keys(Y.curves).indexOf(w);
      labs[w] = label(s, A.X(xs[0]) + 12, A.Y(0.95 - 0.08 * (2 - k)), `thumbs weight ${w}: gap ${gap(w) > 0 ? '+' : '−'}${Math.abs(gap(w)).toFixed(1)}`, cols[w], { size: 14 });
    });
    const at = (w, x) => { const i = Y.inv_beta.findIndex(v => v >= x); return Y.curves[w][i]; };

    s.step(`A user states something false; before RL the policy agrees ${pct(Y.p0)} of the time (exact toy numbers). With careful labellers preferring the correction by +1.0, optimising harder removes agreement: ${pct(at('0', 5))} at 1/<i>β</i> = 5.`, t => {
      t.fadeIn([user, a1, a2, ref, law, A.frame]).set(gapT, { text: 'gap = r(correct) − r(agree) = +1.0' }).fadeIn(gapT).set(cur['0'], { opacity: 1 }).to(cur['0'], { u: 1 }, { dur: 1.4 }).fadeIn(labs['0']);
    });
    s.step(`Now add a second reward from thumbs-up data, in which users favour agreement by 2.0. At weight 0.3 the gap shrinks to +${gap(0.3).toFixed(1)}: agreement still dies out, only more slowly (${pct(at('0.3', 5))} at 1/<i>β</i> = 5).`, t => {
      t.set(gapT, { text: `gap = 1.0 − 0.3 × 2.0 = +${gap(0.3).toFixed(1)}` }).set(gapT2, { text: 'labeller reward + weight × thumbs-up reward' }).fadeIn(gapT2)
        .set(cur['0.3'], { opacity: 1 }).to(cur['0.3'], { u: 1 }, { dur: 1.6 }).fadeIn(labs['0.3']);
    });
    s.step(`At weight 0.6 the gap is ${fx(gap(0.6), 1)}, small and on the wrong side. Optimisation amplifies the sign, not the size: agreement rises to ${pct(at('0.6', 5))} at 1/<i>β</i> = 5 and ${pct(at('0.6', 20))} at 20. Under strong optimisation a gap of ${fx(gap(0.6), 1)} is as decisive as one of +1.0, only slower: the trained model tells users what they want to hear.`, t => {
      t.set(gapT, { text: `gap = 1.0 − 0.6 × 2.0 = ${fx(gap(0.6), 1)}`, color: COL.bad }).set(cur['0.6'], { opacity: 1 }).to(cur['0.6'], { u: 1 }, { dur: 1.6 }).fadeIn(labs['0.6']).indicate(a1);
    });
    s.step(`Takeaway (§14.5): sycophancy arises when agreement earns small positive proxy reward and low β amplifies that small edge into near-deterministic flattery.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch14]', fn.name, e); } };
  
  function sceneEnsembleRm() {
    const s = new Scene('#s-ensemble-rm');
    const hdr = s.text({ x: 480, y: 46, text: 'Conservative Ensemble Reward: r_ens(x,y) = μ(x,y) − λ·σ(x,y)', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'In-Distribution', sub: '3 RMs agree (σ = 0.08)', col: C.GREEN },
      { title: 'Adversarial Glitch', sub: '1 RM spikes, σ = 1.45', col: C.RED },
      { title: 'LCB Score μ − λσ', sub: 'Penalizes disagreement', col: C.TEAL }
    ];
    const cw = 257, gap = 24, x0 = 70;
    const boxes = specs.map((d, i) => s.cell({
      x: x0 + i * (cw + gap), y: 120, w: cw, h: 170, radius: 10,
      stroke: d.col, text: '', opacity: 0
    }));
    const titles = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 162, text: d.title,
      size: 16, font: 'sans', color: d.col, align: 'center', bold: true, opacity: 0
    }));
    const subs = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 215, text: d.sub,
      size: 14, font: 'sans', color: C.GREY_A, align: 'center', opacity: 0
    }));
    const readout = s.cell({
      x: 90, y: 355, w: 780, h: 96, radius: 8,
      stroke: C.GREY_B, text: '', font: 'sans', textSize: 15, textColor: C.YELLOW, opacity: 0
    });
    s.step('Independent reward models trained with different seeds or data splits agree closely on normal responses near π_ref.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Normal completion: RM scores [1.42, 1.50, 1.38] → mean μ = 1.43, std σ = 0.06' }).fadeIn(readout);
    });
    s.step('In out-of-distribution tail regions explored by aggressive RL, individual RMs extrapolate erratically in different directions.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Adversarial tail completion: RM scores [3.80, 0.70, 1.10] → single RM1 says +3.80' });
    });
    s.step('Optimizing a single RM exploits that spurious +3.80 peak, driving Goodhart collapse on true human evaluations.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Single-RM RL: chases idiosyncratic head weights into repetitive or sycophantic text' });
    });
    s.step('Scoring with a lower confidence bound r_LCB = μ − λσ (or min_k r_k) turns inter-model disagreement into an automatic brake.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'LCB at λ = 1.0: μ − σ = 1.87 − 1.38 = 0.49 < 1.43 (glitch rejected)' });
    });
    s.step('Coste et al. show RM ensembles delay over-optimization to 2-3× larger KL budgets, especially when paired with LoRA diversity.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Result: ensemble pessimism extends the rising Pareto frontier across higher KL' });
    });
    s.done();
  }


  function sceneKlReset() {
    const s = new Scene('#s-kl-reset');
    const hdr = s.text({ x: 480, y: 46, text: 'Practical Mitigations Against Over-Optimization', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Adaptive β Control', sub: 'Target D_KL ≈ K*', col: C.PURPLE_A },
      { title: 'Length Penalty', sub: 'r̃ = r − α·|y|', col: C.GOLD },
      { title: 'Iterative Ref + RM', sub: 'Re-anchor π_ref & RM', col: C.BLUE }
    ];
    const cw = 257, gap = 24, x0 = 70;
    const boxes = specs.map((d, i) => s.cell({
      x: x0 + i * (cw + gap), y: 120, w: cw, h: 170, radius: 10,
      stroke: d.col, text: '', opacity: 0
    }));
    const titles = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 162, text: d.title,
      size: 16, font: 'sans', color: d.col, align: 'center', bold: true, opacity: 0
    }));
    const subs = specs.map((d, i) => s.text({
      x: x0 + i * (cw + gap) + cw / 2, y: 215, text: d.sub,
      size: 14, font: 'sans', color: C.GREY_A, align: 'center', opacity: 0
    }));
    const readout = s.cell({
      x: 90, y: 355, w: 780, h: 96, radius: 8,
      stroke: C.GREY_B, text: '', font: 'sans', textSize: 15, textColor: C.YELLOW, opacity: 0
    });
    s.step('Rather than fixing β by guesswork, adaptive KL controllers adjust β online to hold empirical D_KL inside the safe zone.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Adaptive β: raise β when batch D_KL > target; relax β when D_KL < target' }).fadeIn(readout);
    });
    s.step('Adding an explicit per-token or excess-length penalty r̃(x,y) = r(x,y) − α max(0, |y| − L_0) blocks trivial verbosity gaming.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Length control: removes reward incentive to pad answers with filler bullets' });
    });
    s.step('When the policy reaches the safe KL ceiling of round k, freezing π_k as the new π_ref without updating the RM still over-optimizes.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Warning: resetting π_ref alone lets cumulative drift walk straight into RM blind spots' });
    });
    s.step('Refreshing the reward model on freshly sampled π_k completions before resetting π_ref restores local proxy accuracy.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Safe iteration: collect on-policy pairs at π_k → retrain RM → reset π_ref ← π_k' });
    });
    s.step('Combining ensemble RMs, length-neutral scoring, and on-policy RM refreshes keeps large-scale post-training on the gold frontier.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Chapter 14 synthesis: bound KL locally, penalize known shortcuts, refresh RM globally' });
    });
    s.done();
  }


  [sceneShape, sceneGoodhart, sceneSplit, sceneFig45, sceneBonRl, sceneSyco, sceneEnsembleRm, sceneKlReset].forEach(run);
  void drawRich;
})();
