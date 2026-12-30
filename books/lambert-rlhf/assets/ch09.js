/* Lambert, RLHF, Chapter 9 (Rejection sampling) — scenes. Interactive and measured figures are in ch09-widgets.js. */
(function () {
  'use strict';
  const { Scene, C, axes, rng, drawRich } = Companion;
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const f1 = v => v.toFixed(1), f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);

  // The colour key of this companion: policy blue, frozen models teal, reward gold, kept green,
  // dropped red, sampling pink, the thing being worked on yellow, prompts and masked tokens grey.
  const COL = { pol: C.BLUE, rm: C.TEAL, r: C.GOLD, keep: C.GREEN, drop: C.RED, samp: C.PINK, now: C.YELLOW, x: C.GREY_A, idx: C.PURPLE_A };
  const BOOK_R = [[0.7, 0.3, 0.5, 0.2], [0.4, 0.8, 0.6, 0.5], [0.9, 0.3, 0.4, 0.7], [0.2, 0.5, 0.8, 0.6], [0.5, 0.4, 0.3, 0.6]];
  const argmax = xs => xs.reduce((b, v, i) => (v > xs[b] ? i : b), 0);
  const normal = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

  // ------------------------------------------------------------------ scene 1: rejection sampling in statistics
  function sceneClassic() {
    const s = new Scene('#s-classic');
    const p = x => 0.55 * normal(x, -1.1, 0.55) + 0.45 * normal(x, 1.3, 0.7);   // the target: awkward to sample
    const q = x => normal(x, 0, 1.6);                                             // the proposal: easy to sample
    let M = 0; for (let x = -4; x <= 4; x += 0.01) M = Math.max(M, p(x) / q(x));
    M *= 1.03;
    const A = axes(s, { x: 90, y: 56, w: 790, h: 330, xr: [-4, 4], yr: [0, M * q(0) * 1.12], xticks: [], yticks: [], xlabel: 'y: every possible sample, laid out on one axis', grid: false });
    const target = A.curve(p, { color: COL.r, width: 3 });
    const env = s.custom((ctx, P) => {                                            // q(y) drawn at height P.m * q(y)
      ctx.strokeStyle = COL.pol; ctx.lineWidth = 2.5; ctx.setLineDash(P.m > 1.01 ? [8, 6] : []); ctx.beginPath();
      for (let i = 0; i <= 200; i++) { const x = -4 + 8 * i / 200, X = A.X(x), Y = A.Y(P.m * q(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.setLineDash([]);
    }, { m: 1, opacity: 0 });
    const pLab = s.text(hidden({ x: A.X(-3.95), y: A.Y(0.43), text: 'p(y): the target', size: 17, font: 'sans', color: COL.r, align: 'left' }));
    const qLab = s.text(hidden({ x: A.X(2.55), y: A.Y(q(2.55)) - 26, text: 'q(y): one we can sample', size: 17, font: 'sans', color: COL.pol, align: 'left' }));
    const mLab = s.text(hidden({ x: A.X(2.25), y: A.Y(M * q(2.25)) - 26, text: `M·q(y), M = ${M.toFixed(2)}`, size: 17, font: 'sans', color: COL.pol, align: 'left' }));

    // Draws: y ~ q, then a height u ~ Uniform(0, M q(y)). Keep the draw when u < p(y). Search seeds for a first
    // draw that is kept and a second that is dropped, both away from the edges, so the first two steps can show one of each.
    let D = null;
    for (let seed = 1; seed < 500 && !D; seed++) {
      const g = rng(seed * 97), d = range(400).map(() => { const y = 1.6 * g.n(), u = g.u() * M * q(y); return { y, u, keep: u < p(y) }; });
      if (d[0].keep && !d[1].keep && Math.abs(d[0].y) < 2 && Math.abs(d[1].y) < 2.2 && d[1].u > p(d[1].y) + 0.03 && d[0].u < p(d[0].y) - 0.03) D = d;
    }
    const kept = D.filter(d => d.keep).length;
    const cloud = s.custom((ctx, P) => {
      for (let i = 2; i < Math.round(P.n); i++) {
        const d = D[i]; if ((P.keptOnly > 0.5 && !d.keep) || Math.abs(d.y) > 4) continue;
        ctx.globalAlpha = (d.keep ? 0.85 : 0.55 * (1 - P.keptOnly)) * P.opacity;
        ctx.fillStyle = d.keep ? COL.keep : COL.drop; ctx.beginPath(); ctx.arc(A.X(d.y), A.Y(d.u), 3.2, 0, 2 * Math.PI); ctx.fill();
      }
    }, { n: 2, keptOnly: 0, opacity: 0 });
    const bins = range(20).map(b => -4 + 0.4 * b), counts = bins.map(b => D.filter(d => d.keep && d.y >= b && d.y < b + 0.4).length);
    const hist = s.custom(ctx => {
      ctx.strokeStyle = COL.keep; ctx.fillStyle = COL.keep; ctx.lineWidth = 1.5;
      bins.forEach((b, i) => { const h = counts[i] / (kept * 0.4); if (!h) return; const x0 = A.X(b), x1 = A.X(b + 0.4), y = A.Y(h);
        ctx.globalAlpha = 0.25; ctx.fillRect(x0 + 1, y, x1 - x0 - 2, A.Y(0) - y); ctx.globalAlpha = 1; ctx.strokeRect(x0 + 1, y, x1 - x0 - 2, A.Y(0) - y); });
    }, { opacity: 0 });
    const one = (d, col) => {
      const tick = s.line(hidden({ x1: A.X(d.y), x2: A.X(d.y), y1: A.Y(0), y2: A.Y(M * q(d.y)), color: COL.samp, width: 2, dash: [4, 4] }));
      const dot = s.custom((ctx, P) => { ctx.fillStyle = P.color; ctx.beginPath(); ctx.arc(A.X(d.y), A.Y(d.u), 7, 0, 2 * Math.PI); ctx.fill(); }, { opacity: 0, color: C.WHITE });
      const lab = s.text(hidden({ x: A.X(d.y) + 14, y: A.Y(d.u), text: '', size: 16, font: 'sans', color: col }));
      return { tick, dot, lab };
    };
    const d0 = one(D[0], COL.keep), d1 = one(D[1], COL.drop);
    const foot = s.text(hidden({ x: 480, y: 470, text: '', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const foot2 = s.text(hidden({ x: 480, y: 502, text: '', size: 16, font: 'sans', color: C.GREY_B, align: 'center' }));
    const rows = [['in statistics', 'in RLHF'], ['q: a simple distribution you can draw from', 'π_{θ}: the current model, N completions a prompt'],
      ['test: keep y with probability p(y) / M q(y)', 'a reward model r_{θ} scores all N'], ['the kept draws follow p exactly', 'keep the best; fine-tune on them']];
    const table = rows.flatMap((r, i) => [s.text(hidden({ x: 50, y: 110 + i * 70, text: r[0], size: i ? 18 : 17, font: 'sans', color: i ? C.GREY_A : C.GREY_C })),
      s.text(hidden({ x: 490, y: 110 + i * 70, text: r[1], size: i ? 18 : 17, font: 'sans', color: i ? [C.GREY_C, COL.pol, COL.rm, COL.keep][i] : C.GREY_C }))]);
    const rule = s.line(hidden({ x1: 40, x2: 920, y1: 135, y2: 135, color: C.GREY_D, width: 1 }));

    s.step('We want samples from the <span class="c-r">gold distribution <i>p</i></span>, but have no direct way to draw them. We can draw from the <span class="c-q">blue <i>q</i></span>, a plain bell curve. Rejection sampling turns draws from <i>q</i> into draws from <i>p</i>.', t => {
      t.fadeIn(A.frame).to(target, { u: 1, opacity: 1 }, { dur: 1 }).fadeIn(pLab).to(env, { opacity: 1 }, { dur: 0.6 }).fadeIn(qLab);
    });
    s.step(`Stretch <i>q</i> by a constant <i>M</i> = ${M.toFixed(2)}, the smallest that puts <i>M</i>·<i>q</i> above <i>p</i> everywhere. Every point under the gold curve is now also under the dashed blue one.`, t => {
      t.fadeOut(qLab, { dur: 0.3 }).to(env, { m: M }, { dur: 1.1 }).then().fadeIn(mLab);
    });
    s.step(`One draw. Pick <i>y</i> = ${f2(D[0].y)} from <i>q</i>, then a height uniformly between 0 and <i>M</i>·<i>q</i>(<i>y</i>): it lands at ${D[0].u.toFixed(3)}, under the gold curve (<i>p</i>(<i>y</i>) = ${p(D[0].y).toFixed(3)}). <span class="c-n">Keep it.</span>`, t => {
      t.draw(d0.tick, { dur: 0.5 }).fadeIn(d0.tick, { dur: 0.2 }).then().fadeIn(d0.dot, { dur: 0.3 }).then(0.3);
      t.to(d0.dot, { color: COL.keep }, { dur: 0.3 }).set(d0.lab, { text: 'under p: keep' }).fadeIn(d0.lab);
    });
    s.step(`Another. <i>y</i> = ${f2(D[1].y)}, height ${D[1].u.toFixed(3)}, above <i>p</i>(<i>y</i>) = ${p(D[1].y).toFixed(3)}. <span class="c-bad">Reject it.</span> The chance of keeping a draw at <i>y</i> is <i>p</i>(<i>y</i>) / <i>M q</i>(<i>y</i>): high where <i>p</i> has mass that <i>q</i> undersupplies, low where <i>q</i> oversupplies.`, t => {
      t.fadeOut([d0.tick, d0.lab], { dur: 0.3 });
      t.draw(d1.tick, { dur: 0.5 }).fadeIn(d1.tick, { dur: 0.2 }).then().fadeIn(d1.dot, { dur: 0.3 }).then(0.3);
      t.to(d1.dot, { color: COL.drop }, { dur: 0.3 }).set(d1.lab, { text: 'above p: reject' }).fadeIn(d1.lab);
    });
    s.step(`Four hundred draws. ${kept} land under <i>p</i> and are kept: ${(100 * kept / 400).toFixed(1)}%, close to 1/<i>M</i> = ${(100 / M).toFixed(1)}%, the expected rate. The kept points fill the area under the gold curve evenly.`, t => {
      t.fadeOut([d1.tick, d1.lab], { dur: 0.3 }).to([d0.dot, d1.dot], { opacity: 0.85 }, { dur: 0.3 });
      t.fadeIn(cloud, { dur: 0.2 }).to(cloud, { n: 400 }, { dur: 2.4, ease: 'linear' });
      t.set(foot, { text: `kept ${kept} of 400 · acceptance ${(100 * kept / 400).toFixed(1)}% · 1/M = ${(100 / M).toFixed(1)}%` }).fadeIn(foot, { delay: 2.4 });
    });
    s.step('Drop the rejected points and histogram the kept ones by <i>y</i>. The histogram follows <i>p</i>: the kept draws are samples from the distribution we could not sample directly.', t => {
      t.to(cloud, { keptOnly: 1 }, { dur: 0.6 }).fadeOut(d1.dot, { dur: 0.4 }).then().fadeIn(hist, { dur: 0.8 });
      t.set(foot2, { text: 'green bars: kept draws, scaled to a density · gold line: p' }).fadeIn(foot2);
    });
    s.step('Language models borrow the name and change the test. The proposal is the current model, the test is a reward model, and instead of keeping each draw with a probability, the method keeps the best-scoring completions. The kept set is no longer an exact sample from anything; it is simply better than average.', t => {
      t.fadeOut([A.frame, target, env, pLab, mLab, cloud, hist, d0.dot, foot, foot2], { dur: 0.5 }).then();
      t.fadeIn(table, { lag: 0.12 }).fadeIn(rule);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: the four stages (fig. 31)
  function scenePipeline() {
    const VAR = { X: COL.x, Y: COL.samp, R: COL.r, S: COL.keep, pairs: COL.keep, policy: COL.pol, reward_model: COL.rm, N: COL.samp, M: COL.x };
    const s = new Scene('#s-pipeline', { code: { title: 'One round of rejection sampling', lang: 'py', vars: VAR, lines: [
      ['1', 'X = prompts[:M]                     # (M,)'],
      ['2', 'Y = policy.generate(X, n=N)         # (M, N)'],
      ['3', 'R = reward_model(X, Y)              # (M, N)'],
      ['4', 'S = R.argmax(axis=1)                # (M,)'],
      ['5', 'pairs = [(X[i], Y[i, S[i]])'],
      ['', '         for i in range(M)]'],
      ['6', 'policy = sft(policy, pairs)'],
    ] } });
    const M = 5, N = 4, rowY = i => 108 + i * 54, gx = j => 350 + j * 82;
    const head = s.text(hidden({ x: 480, y: 30, text: '', size: 19, font: 'sans', color: C.GREY_A, align: 'center' }));
    const X = range(M).map(i => s.cell(hidden({ x: 30, y: rowY(i), w: 92, h: 40, radius: 6, stroke: C.GREY_B, text: `x_{${i + 1}}`, textSize: 19, textColor: COL.x })));
    const xLab = s.text(hidden({ x: 76, y: 82, text: 'M = 5 prompts', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const pol = s.cell(hidden({ x: 160, y: 196, w: 140, h: 92, radius: 12, stroke: COL.pol, lineWidth: 2.5, fill: COL.pol, fillOpacity: 0.12, text: 'π_{θ}', textSize: 32, textColor: COL.pol }));
    const polLab = s.text(hidden({ x: 230, y: 180, text: 'policy', size: 16, font: 'sans', color: COL.pol, align: 'center' }));
    const Y = range(M).map(i => range(N).map(j => s.cell(hidden({ x: gx(j), y: rowY(i), w: 74, h: 40, radius: 5, stroke: C.GREY_D, text: '', textSize: 17, textColor: COL.samp, fill: COL.keep, fillOpacity: 0 }))));
    const yLab = s.text(hidden({ x: gx(0) + 160, y: 82, text: 'N = 4 completions per prompt', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const rm = s.cell(hidden({ x: 730, y: 196, w: 150, h: 92, radius: 12, stroke: COL.rm, lineWidth: 2.5, fill: COL.rm, fillOpacity: 0.1, text: 'r_{θ}', textSize: 32, textColor: COL.rm }));
    const rmLab = s.text(hidden({ x: 805, y: 180, text: 'reward model (frozen)', size: 16, font: 'sans', color: COL.rm, align: 'center' }));
    const arr = [s.arrow(hidden({ x1: 126, y1: 242, x2: 156, y2: 242, color: C.GREY_B, width: 2 })), s.arrow(hidden({ x1: 304, y1: 242, x2: 344, y2: 242, color: COL.samp, width: 2 }))];
    const toRm = s.arrow(hidden({ x1: 680, y1: 222, x2: 726, y2: 222, color: COL.samp, width: 2 })), fromRm = s.arrow(hidden({ x1: 726, y1: 262, x2: 680, y2: 262, color: COL.r, width: 2 }));
    const keptLab = s.text(hidden({ x: 515, y: 396, text: '', size: 17, font: 'sans', color: COL.keep, align: 'center' }));
    const back = s.custom((ctx, P) => {                                          // the SFT arrow: from the kept pairs back to the policy
      const pts = [[280, 396], [230, 396], [230, 296]], n = P.u * 2;
      ctx.strokeStyle = COL.keep; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(...pts[0]);
      if (n <= 1) ctx.lineTo(pts[0][0] + (pts[1][0] - pts[0][0]) * n, 396); else { ctx.lineTo(...pts[1]); ctx.lineTo(230, 396 - (396 - 296) * (n - 1)); }
      ctx.stroke();
      if (P.u > 0.98) Companion.arrowTo(ctx, 230, 330, 230, 292, COL.keep, 3);
    }, { u: 0, opacity: 0 });
    const sftLab = s.text(hidden({ x: 248, y: 440, text: 'SFT: the instruction-tuning loss on the kept pairs', size: 16, font: 'sans', color: COL.keep }));
    const again = s.text(hidden({ x: 480, y: 500, text: '', size: 17, font: 'sans', color: C.GREY_B, align: 'center' }));
    const S = BOOK_R.map(argmax);

    s.step('<b>Stage 0.</b> Choose the prompts to train on (often the SFT prompts again) and have a trained reward model ready. Five prompts here; real runs use thousands.', { hl: ['1'], tok: ['X', 'M'], watch: { M: 5, N: 4 } }, t => {
      t.set(head, { text: 'stage 0 · prompts and a reward model' }).fadeIn([head, X, xLab, pol, polLab, yLab, rm, rmLab, arr[0]], { lag: 0.04 });
      t.fadeIn(Y.flat(), { lag: 0.01 });
    });
    s.step('<b>Stage 1.</b> The model being improved samples <i>N</i> = 4 completions for every prompt, with temperature above zero so they differ. Row <i>i</i> of the grid is prompt <i>x<sub>i</sub></i>, column <i>j</i> its <i>j</i>-th sample: the matrix <i>Y</i> of eq. (125).', { hl: ['2'], tok: ['Y', 'X', 'N', 'policy'] }, t => {
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'stage 1 · generate N completions per prompt' }).fadeIn(head, { dur: 0.2 }).fadeIn(arr[1]);
      range(M).forEach(i => { t.indicate(X[i], { dur: 0.35 }); range(N).forEach(j => t.set(Y[i][j], { text: `y_{${i + 1},${j + 1}}`, stroke: COL.samp })); t.then(0.12); });
    });
    s.step('<b>Stage 2a.</b> Every (prompt, completion) pair goes through the reward model, <i>r<sub>ij</sub></i> = <i>r<sub>θ</sub></i>(<i>y<sub>ij</sub></i> | <i>x<sub>i</sub></i>). The grid of completions becomes the reward matrix <i>R</i> of eq. (126). These are the book’s numbers from eq. (132).', { hl: ['3'], tok: ['R', 'reward_model', 'X', 'Y'] }, t => {
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'stage 2 · score every pair, then select' }).fadeIn(head, { dur: 0.2 });
      t.fadeIn(toRm).then().indicate(rm, { color: COL.rm, dur: 0.5 }).fadeIn(fromRm).then();
      range(M).forEach(i => { range(N).forEach(j => t.to(Y[i][j], { text: f1(BOOK_R[i][j]), textColor: COL.r, stroke: C.GREY_C }, { dur: 0.3 })); t.then(0.08); });
    });
    s.step('<b>Stage 2b.</b> Select. The simplest rule keeps the highest-scoring completion of each prompt; Scene 3 compares it with the other rule in the chapter. The rest are thrown away.', { hl: ['4', '5'], tok: ['S', 'R', 'pairs', 'X', 'Y'], watch: { M: 5, N: 4, S: '[1, 2, 1, 3, 4]' } }, t => {
      range(M).forEach(i => range(N).forEach(j => {
        if (j === S[i]) t.to(Y[i][j], { stroke: COL.keep, fillOpacity: 0.28, textColor: C.WHITE, lineWidth: 2.5 }, { dur: 0.4 });
        else t.to(Y[i][j], { textColor: '#7a3a35', stroke: '#3a2a2a' }, { dur: 0.4 });
      }));
      t.then().set(keptLab, { text: 'kept: (x_{1}, y_{1,1}) (x_{2}, y_{2,2}) (x_{3}, y_{3,1}) (x_{4}, y_{4,3}) (x_{5}, y_{5,4})' }).fadeIn(keptLab);
    });
    s.step('<b>Stage 3.</b> Fine-tune the starting checkpoint on the kept pairs with the ordinary instruction-tuning loss (Chapter 4). Nothing about the loss is new; all the work is in which data it sees.', { hl: ['6'], tok: ['policy', 'pairs'] }, t => {
      t.to(head, { opacity: 0 }, { dur: 0.2 }).then().set(head, { text: 'stage 3 · supervised fine-tuning on the kept completions' }).fadeIn(head, { dur: 0.2 });
      t.fadeIn(back, { dur: 0.1 }).to(back, { u: 1 }, { dur: 0.9 }).then().fadeIn(sftLab).indicate(pol, { color: COL.pol, dur: 0.7 });
    });
    s.step('The fine-tuned model can then be the sampler of a new round. Llama 2 Chat ran several such rounds, each with a newer model and reward model (Touvron et al., 2023). Best-of-N (Section 9.3) is stages 1 and 2 alone, done at answer time, with no stage 3.', { hl: [], tok: [] }, t => {
      t.set(again, { text: 'repeat: new samples from the improved policy → score → keep → fine-tune' }).fadeIn(again);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the two selection rules on the book's matrix
  function sceneSelect() {
    const VAR = { R: COL.r, S: COL.keep, R_flat: COL.r, k: COL.idx, i: COL.x, j: COL.x, K: COL.idx, N: COL.samp };
    const s = new Scene('#s-select', { code: { title: 'Selection (code/ch09_examples.py)', lang: 'py', vars: VAR, lines: [
      ['1', 'S = R.argmax(axis=1)              # (M,)'],
      ['2', 'R_flat = R.reshape(M * N)         # (M*N,)'],
      ['3', 'k = np.argsort(-R_flat, kind="stable")[:K]'],
      ['4', 'i, j = k // N, k % N              # (K,), (K,)'],
    ] } });
    const M = 5, N = 4, R = BOOK_R, cw = 74, ch = 46, x0 = 112, y0 = 76, cx = j => x0 + j * (cw + 4), cy = i => y0 + i * (ch + 4);
    const cells = R.map((row, i) => row.map((v, j) => s.cell(hidden({ x: cx(j), y: cy(i), w: cw, h: ch, radius: 4, stroke: C.GREY_D, text: f1(v), textSize: 21, font: 'serif', textColor: COL.r, fill: COL.keep, fillOpacity: 0 }))));
    const rlab = range(M).map(i => s.text(hidden({ x: x0 - 12, y: cy(i) + ch / 2, text: `prompt ${i + 1}`, size: 15, font: 'sans', color: C.GREY_B, align: 'right' })));
    const clab = range(N).map(j => s.text(hidden({ x: cx(j) + cw / 2, y: y0 - 16, text: String(j + 1), size: 15, font: 'sans', color: C.GREY_B, align: 'center' })));
    const chead = s.text(hidden({ x: cx(0) + 2 * (cw + 4) - 2, y: y0 - 42, text: 'completion j', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const note = range(M).map(i => s.text(hidden({ x: cx(N) + 14, y: cy(i) + ch / 2, text: '', size: 17, font: 'sans', color: COL.keep })));
    const sum = s.text(hidden({ x: 750, y: 150, text: '', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const sum2 = s.text(hidden({ x: 750, y: 180, text: '', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const rowBox = s.cell(hidden({ x: x0 - 4, y: y0 - 4, w: 4 * (cw + 4) + 4, h: ch + 8, radius: 6, stroke: COL.now, lineWidth: 2.5 }));
    // the flattened row
    const fw = 42, fx = k => 40 + k * (fw + 2), fy = 410;
    const flat = range(M * N).map(k => s.cell(hidden({ x: fx(k), y: fy, w: fw, h: 40, radius: 3, stroke: C.GREY_D, text: '', textSize: 17, font: 'serif', textColor: COL.r, fill: COL.keep, fillOpacity: 0 })));
    const fidx = range(M * N).map(k => s.text(hidden({ x: fx(k) + fw / 2, y: fy + 56, text: String(k), size: 14, font: 'sans', color: COL.idx, align: 'center' })));
    const fhead = s.text(hidden({ x: 480, y: fy - 22, text: 'R_flat: the rows of R laid end to end (eq. 130), with zero-based index k', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const rank = range(M * N).map(k => s.text(hidden({ x: fx(k) + fw / 2, y: fy + 82, text: '', size: 15, font: 'sans', color: COL.now, align: 'center' })));
    const S = R.map(argmax);
    const flatR = R.flat(), order = range(M * N).sort((a, b) => flatR[b] - flatR[a] || a - b), top = order.slice(0, 5);

    s.step('The reward matrix of eq. (132): five prompts, four completions each, one score per pair. Two ways to choose what to train on.', { hl: [], tok: [], watch: { M: 5, N: 4 } }, t => {
      t.fadeIn([cells.flat(), rlab, clab, chead], { lag: 0.01 });
    });
    s.step('<b>Top per prompt</b>, eq. (128): in each row, the column of the largest reward.', { hl: ['1'], tok: ['S', 'R'], trace: '' }, t => {
      t.fadeIn(rowBox, { dur: 0.3 });
      range(M).forEach(i => {
        t.to(rowBox, { y: cy(i) - 4 }, { dur: 0.35 }).then();
        t.to(cells[i][S[i]], { stroke: COL.keep, fillOpacity: 0.3, lineWidth: 2.5, textColor: C.WHITE }, { dur: 0.35 });
        t.set(note[i], { text: `j = ${S[i] + 1} · ${f1(R[i][S[i]])}` }).fadeIn(note[i], { dur: 0.3 });
        t.watch({ M: 5, N: 4, S: '[' + S.slice(0, i + 1).map(v => v + 1).join(', ') + ']' });
        t.trace(`row ${i + 1}: max of [${R[i].map(f1).join(', ')}] is ${s.v('R', f1(R[i][S[i]]))} at j = ${s.v('S', S[i] + 1)}`);
        if (i < M - 1) t.mark(0.2);
      });
      t.then().fadeOut(rowBox, { dur: 0.3 });
    });
    s.step('<b>S</b>(<b>R</b>) = [1, 2, 1, 3, 4], as in eq. (135). Every prompt contributes exactly one completion, and the five kept rewards average 0.76. Prompt 5 is kept with 0.6, although prompt 3 had a 0.7 left over.', { hl: ['1'], tok: ['S'], watch: { M: 5, N: 4, S: '[1, 2, 1, 3, 4] (1-based)' }, trace: '' }, t => {
      t.set(sum, { text: 'top per prompt: 5 pairs, 5 prompts' }).set(sum2, { text: 'mean kept reward 0.76' }).fadeIn([sum, sum2]);
      t.indicate([cells[4][3], cells[2][3]], { dur: 0.8 });
    });
    s.step('<b>Top overall</b>, eqs. (130)–(131): forget the rows. Lay the rows of <i>R</i> end to end into one vector of <i>M</i> × <i>N</i> = 20 rewards.', { hl: ['2'], tok: ['R_flat', 'R'], watch: { M: 5, N: 4 } }, t => {
      t.fadeOut([sum, sum2, note], { dur: 0.3 });
      range(M).forEach(i => range(N).forEach(j => t.to(cells[i][j], { stroke: C.GREY_D, fillOpacity: 0, lineWidth: 1.5, textColor: COL.r }, { dur: 0.3 })));
      t.then().fadeIn([fhead, flat], { dur: 0.3 }).fly(cells.flat(), flat, { dur: 0.7, lag: 0.04 }).then().fadeIn(fidx, { lag: 0.01 });
    });
    s.step('Sort it and take the five largest: indices 8, 5, 14, 0, 11, as eq. (138) lists them. Two pairs of ties (0.8 and 0.7) are broken by position here; the book does the same.', { hl: ['3'], tok: ['k', 'R_flat', 'K'], watch: { K: 5 }, trace: '' }, t => {
      top.forEach((k, r) => {
        t.to(flat[k], { stroke: COL.keep, fillOpacity: 0.3, lineWidth: 2.5, textColor: C.WHITE }, { dur: 0.3 }).set(rank[k], { text: ['1st', '2nd', '3rd', '4th', '5th'][r] }).fadeIn(rank[k], { dur: 0.25 });
        t.watch({ K: 5, k: '[' + top.slice(0, r + 1).join(', ') + ']' }).then(0.15);
      });
    });
    s.step('Map each flat index back to a cell: prompt <i>i</i> = ⌊<i>k</i>/<i>N</i>⌋ and completion <i>j</i> = <i>k</i> mod <i>N</i>, zero-based (the book adds 1 to each).', { hl: ['4'], tok: ['i', 'j', 'k', 'N'] }, t => {
      const kept = {};
      top.forEach((k, r) => {
        const i = Math.floor(k / N), j = k % N; (kept[i] = kept[i] || []).push(j);
        t.trace(`${s.v('k', k)} → (${k} // 4, ${k} % 4) = (${i}, ${j})<br>→ prompt ${i + 1}, completion ${j + 1}, reward ${s.v('R', f1(R[i][j]))}`);
        t.indicate(flat[k], { dur: 0.4 }).to(cells[i][j], { stroke: COL.keep, fillOpacity: 0.3, lineWidth: 2.5, textColor: C.WHITE }, { dur: 0.4 });
        t.set(note[i], { text: kept[i].map(jj => `j = ${jj + 1} · ${f1(R[i][jj])}`).join('   ') }).to(note[i], { opacity: 1 }, { dur: 0.3 });
        t.watch({ K: 5, k: '[8, 5, 14, 0, 11]', i: String(i), j: String(j) });
        if (r < 4) t.mark(0.2);
      });
      t.then(0.8);
    });
    s.step('Prompt 3 is kept twice and prompt 5 not at all. The five kept rewards average 0.78, a little more than 0.76, bought by giving up one prompt. With real data the rule concentrates the training set on prompts the reward model scores highly, which are often the easy ones.', { hl: [], tok: [], watch: { K: 5, k: '[8, 5, 14, 0, 11]' }, trace: '' }, t => {
      t.set(note[4], { text: 'nothing kept', color: COL.drop }).fadeIn(note[4]);
      t.set(sum, { text: 'top 5 overall: 5 pairs, 4 prompts' }).set(sum2, { text: 'mean kept reward 0.78' }).fadeIn([sum, sum2]).indicate(note[4], { color: COL.drop });
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the argsort listing of p. 129
  function sceneArgsort() {
    const VAR = { x: COL.r, x_sorted: COL.r, sorted_indices: COL.idx, i_rev: C.GREY_A };
    const s = new Scene('#s-argsort', { code: { title: 'The book’s listing, p. 129 (seeded)', lang: 'py', vars: VAR, lines: [
      ['1', 'x = rng.integers(10, size=10)'],
      ['2', 'sorted_indices = np.argsort(x)'],
      ['3', 'x_sorted = x[sorted_indices]'],
      ['4', 'i_rev = np.zeros(10, dtype=int)'],
      ['5', 'i_rev[sorted_indices] = np.arange(10)'],
      ['6', 'np.allclose(x, x_sorted[i_rev])'],
      ['7', 'np.allclose(x, x_sorted[np.argsort(sorted_indices)])'],
    ] } });
    // Same numbers as code/ch09_examples.py prints (rng = np.random.default_rng(9)); the argsort is stable for ties.
    const x = [4, 8, 9, 2, 1, 6, 6, 7, 6, 7];
    const si = range(10).sort((a, b) => x[a] - x[b] || a - b), xs = si.map(k => x[k]), irev = Array(10);
    si.forEach((p, r) => { irev[p] = r; });
    const X0 = 196, cw = 58, cx = k => X0 + k * (cw + 6), rows = { x: 92, si: 206, xs: 320, ir: 434 };
    const mk = (y, col, txt) => range(10).map(k => s.cell(hidden({ x: cx(k), y, w: cw, h: 44, radius: 4, stroke: C.GREY_D, text: txt ? txt(k) : '', textSize: 21, font: 'serif', textColor: col })));
    const cX = mk(rows.x, COL.r, k => String(x[k])), cSI = mk(rows.si, COL.idx), cXS = mk(rows.xs, COL.r), cIR = mk(rows.ir, C.GREY_A);
    const pos = range(10).map(k => s.text(hidden({ x: cx(k) + cw / 2, y: rows.x - 16, text: String(k), size: 14, font: 'sans', color: C.GREY_C, align: 'center' })));
    const posR = range(10).map(k => s.text(hidden({ x: cx(k) + cw / 2, y: rows.xs - 16, text: String(k), size: 14, font: 'sans', color: C.GREY_C, align: 'center' })));
    const posI = range(10).map(k => s.text(hidden({ x: cx(k) + cw / 2, y: rows.ir - 16, text: String(k), size: 14, font: 'sans', color: C.GREY_C, align: 'center' })));
    const lab = (y, t, col) => s.text(hidden({ x: X0 - 14, y: y + 22, text: t, size: 16, font: 'mono', color: col, align: 'right' }));
    const L = [lab(rows.x, 'x', COL.r), lab(rows.si, 'sorted_indices', COL.idx), lab(rows.xs, 'x_sorted', COL.r), lab(rows.ir, 'i_rev', C.GREY_A)];
    const posLab = s.text(hidden({ x: X0 - 14, y: rows.x - 16, text: 'position', size: 14, font: 'sans', color: C.GREY_C, align: 'right' }));
    const rankLab = s.text(hidden({ x: X0 - 14, y: rows.xs - 16, text: 'rank', size: 14, font: 'sans', color: C.GREY_C, align: 'right' }));
    const posLab2 = s.text(hidden({ x: X0 - 14, y: rows.ir - 16, text: 'position', size: 14, font: 'sans', color: C.GREY_C, align: 'right' }));
    const ok = range(10).map(k => s.text(hidden({ x: cx(k) + cw / 2, y: rows.x + 62, text: '✓', size: 18, font: 'sans', color: COL.keep, align: 'center' })));
    const foot = s.text(hidden({ x: 520, y: 512, text: '', size: 17, font: 'sans', color: C.GREY_A, align: 'center' }));

    s.step('Ten numbers <span class="c-r"><i>x</i></span>, say ten rewards, at positions 0 to 9. The book’s listing fills the three empty rows: it sorts the numbers, then recovers the original order two ways. Scoring in sorted order (Section 9.2) needs exactly this.', { hl: ['1'], tok: ['x'], watch: { x: '[' + x.join(', ') + ']' } }, t => {
      t.fadeIn([cX, pos, L[0], posLab], { lag: 0.01 }).fadeIn([L.slice(1), cSI, cXS, cIR, rankLab, posLab2, posR, posI], { to: 0.45 });
    });
    s.step('<code>argsort</code> does not move the values. It returns, for rank 0, 1, 2, …, the <span class="c-u">position</span> where that rank’s value sits: the smallest value, 1, is at position 4; the next, 2, at position 3.', { hl: ['2'], tok: ['sorted_indices', 'x'] }, t => {
      t.fadeIn([L[1], cSI.map(c => c)], { dur: 0.3 });
      si.forEach((p, r) => {
        t.indicate(cX[p], { dur: r < 3 ? 0.5 : 0.25 }).set(cSI[r], { text: String(p), stroke: COL.idx });
        t.watch({ x: '[' + x.join(', ') + ']', sorted_indices: '[' + si.slice(0, r + 1).join(', ') + (r < 9 ? ', …' : '') + ']' });
        if (r < 2) t.mark(0.2); else t.then(0.08);
      });
    });
    s.step('Indexing with it gathers the values in rank order: <code>x_sorted = x[sorted_indices]</code> is ascending. The three 6s and the two 7s come out in their original order here; numpy’s default sort does not promise that, and <code>kind="stable"</code> does.', { hl: ['3'], tok: ['x_sorted', 'x', 'sorted_indices'] }, t => {
      t.fadeIn([L[2], rankLab, posR], { dur: 0.3 }).fadeIn(cXS, { dur: 0.3 });
      t.fly(si.map(p => cX[p]), cXS, { dur: 0.7, lag: 0.08 });
      t.watch({ sorted_indices: '[' + si.join(', ') + ']', x_sorted: '[' + xs.join(', ') + ']' });
    });
    s.step('To undo the sort, scatter each rank back to where it came from: <code>i_rev[sorted_indices] = arange(10)</code>. Now <code>i_rev[p]</code> is the rank of the value at position <i>p</i>.', { hl: ['4', '5'], tok: ['i_rev', 'sorted_indices'] }, t => {
      t.fadeIn([L[3], cIR, posI, posLab2], { dur: 0.3 });
      si.forEach((p, r) => { t.indicate(cSI[r], { dur: 0.3 }).set(cIR[p], { text: String(r) }); t.then(0.06); });
      t.watch({ i_rev: '[' + irev.join(', ') + ']' });
    });
    s.step(`Check position 0: <code>i_rev[0]</code> = ${irev[0]}, and <code>x_sorted[${irev[0]}]</code> = ${xs[irev[0]]} = <code>x[0]</code>. The same holds at every position, so <code>x_sorted[i_rev]</code> is <i>x</i> again.`, { hl: ['6'], tok: ['x', 'x_sorted', 'i_rev'], trace: '' }, t => {
      t.indicate(cIR[0], { dur: 0.6 }).then().indicate(cXS[irev[0]], { dur: 0.6 }).then().indicate(cX[0], { dur: 0.6 }).then();
      t.trace(`${s.v('x_sorted', 'x_sorted')}[${s.v('i_rev', 'i_rev')}] = [${irev.map(r => xs[r]).join(', ')}] = ${s.v('x', 'x')}`);
      t.fadeIn(ok, { lag: 0.05 });
    });
    s.step('The second way: the inverse of a permutation is its own argsort, so <code>np.argsort(sorted_indices)</code> equals <code>i_rev</code> entry for entry. In a scoring loop you sort sequences by length, score them, and use this inverse to put each score back beside its own prompt and completion.', { hl: ['7'], tok: ['sorted_indices', 'i_rev'] }, t => {
      t.indicate(cIR, { dur: 0.7, lag: 0.03 });
      t.set(foot, { text: `argsort(sorted_indices) = [${irev.join(', ')}] = i_rev` }).fadeIn(foot);
    });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: sort by length before batched scoring (9.2)
  function scenePadding() {
    const s = new Scene('#s-padding');
    const P = [6, 8, 5, 7, 6, 8, 5, 7], Lc = [34, 9, 27, 14, 31, 6, 21, 12];       // prompt and completion tokens
    const tot = P.map((p, i) => p + Lc[i]), n = 8, B = 4, u = 13.5, x0 = 112, rowY = r => 74 + r * 48 + (r >= 4 ? 18 : 0);
    const sorted = range(n).sort((a, b) => tot[a] - tot[b] || a - b), slot = range(n);  // slot[r] = which sequence sits in row r
    const padFor = ord => { const pad = Array(n).fill(0); for (let b = 0; b < n; b += B) { const rowsB = ord.slice(b, b + B), m = Math.max(...rowsB.map(k => tot[k])); rowsB.forEach(k => { pad[k] = m - tot[k]; }); } return pad; };
    const pad0 = padFor(slot), pad1 = padFor(sorted), sum = a => a.reduce((p, v) => p + v, 0);
    const rows = range(n).map(k => s.custom((ctx, Q) => {
      const y = Q.y, w = tot[k] * u;
      ctx.fillStyle = C.GREY_D; ctx.fillRect(x0 + Q.pad * u, y, P[k] * u - 1, 32);                 // left padding, then the prompt
      ctx.fillStyle = COL.samp; ctx.globalAlpha *= 0.75; ctx.fillRect(x0 + (Q.pad + P[k]) * u, y, Lc[k] * u - 1, 32); ctx.globalAlpha /= 0.75;
      if (Q.pad > 0.05) { ctx.strokeStyle = '#555'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y + 0.5, Q.pad * u - 2, 31); ctx.setLineDash([]); }
      drawRich(ctx, `y_{${k + 1}}`, x0 - 14, y + 16, { size: 17, color: C.GREY_A, align: 'right' });
      drawRich(ctx, String(tot[k]), x0 + (Q.pad * u) + w + 10, y + 16, { size: 14, font: 'sans', color: C.GREY_C });
      if (Q.sc > 0.01) { ctx.globalAlpha *= Q.sc; ctx.fillStyle = COL.r; ctx.beginPath(); ctx.arc(x0 + (Q.pad * u) + w + 46, y + 16, 7, 0, 2 * Math.PI); ctx.fill(); }
    }, { y: rowY(k), pad: pad0[k], sc: 0, opacity: 0 }));
    const sep = s.line(hidden({ x1: 40, x2: 900, y1: rowY(4) - 17, y2: rowY(4) - 17, color: C.GREY_C, width: 1, dash: [6, 5] }));
    const bl = [s.text(hidden({ x: 900, y: rowY(0) + 16, text: 'batch 1', size: 15, font: 'sans', color: C.GREY_B, align: 'right' })), s.text(hidden({ x: 900, y: rowY(4) + 16, text: 'batch 2', size: 15, font: 'sans', color: C.GREY_B, align: 'right' }))];
    const total = n * 0 + sum(tot);
    const cnt = s.text(hidden({ x: 480, y: 488, text: '', size: 18, font: 'sans', color: C.GREY_A, align: 'center' }));
    const key = s.text(hidden({ x: 480, y: 30, text: 'grey: prompt tokens · pink: sampled completion · dashed: padding (left-padded, as for a reward model)', size: 15, font: 'sans', color: C.GREY_B, align: 'center' }));
    const pct = pad => `${sum(pad)} padding tokens for ${total} real ones (${Math.round(100 * sum(pad) / (sum(pad) + total))}% of the compute wasted)`;

    s.step('Eight completions to score, in the order they were generated, four to a batch. Every sequence in a batch is padded to the batch’s longest, and the reward model computes on the padding too.', t => {
      t.fadeIn([key, sep, bl], { dur: 0.3 }).fadeIn(rows, { lag: 0.05 });
      t.set(cnt, { text: pct(pad0) }).fadeIn(cnt);
    });
    s.step('Sort the sequences by length first. Short ones now share a batch with short ones, long with long, and most of the padding disappears.', t => {
      sorted.forEach((k, r) => t.to(rows[k], { y: rowY(r), pad: pad1[k] }, { dur: 1.2 }));
      t.to(cnt, { opacity: 0 }, { dur: 0.3 }).then().set(cnt, { text: pct(pad1) }).fadeIn(cnt);
    });
    s.step('The <span class="c-r">scores</span> come out in sorted order. The inverse permutation of Scene 4 puts each one back with its own prompt and completion, and the selection rules of Scene 3 then apply unchanged.', t => {
      t.to(rows, { sc: 1 }, { dur: 0.4, lag: 0.05 }).then(0.3);
      t.fadeOut([sep, bl, cnt], { dur: 0.3 });
      range(n).forEach(k => t.to(rows[k], { y: rowY(k), pad: 0 }, { dur: 1.2 }));
    });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[ch09]', fn.name, e); } };
  
  function sceneBonKl() {
    const s = new Scene('#s-bon-kl');
    const hdr = s.text({ x: 480, y: 46, text: 'Best-of-N Exact KL Formula: D_KL(π_BoN ‖ π_base) = log N − (N − 1)/N', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'N = 4 Samples', sub: 'KL = 0.64 nats', col: C.TEAL },
      { title: 'N = 16 Samples', sub: 'KL = 1.83 nats', col: C.BLUE },
      { title: 'N = 128 Samples', sub: 'KL = 3.86 nats', col: C.RED }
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
    s.step('Selecting the top-scoring completion out of N i.i.d. draws induces an implicit policy π_BoN with an exact distribution-free KL.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Continuous score order statistics: D_KL = log N − (N − 1)/N nats' }).fadeIn(readout);
    });
    s.step('At N = 4, Best-of-N pays only 0.64 nats of KL divergence while capturing the steepest part of the reward-gain curve.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'N = 4: D_KL = 0.636 nats · expected Gaussian max ≈ +1.03 σ' });
    });
    s.step('At N = 16, KL rises to 1.83 nats and expected Gaussian max reaches +1.77 σ, a common sweet spot for synthetic data curation.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'N = 16: D_KL = 1.835 nats · 4× compute for +0.74 σ extra reward' });
    });
    s.step('Pushing to N = 128 costs 32× more inference than N = 4 for sub-logarithmic √(2 log N) gains and higher RM over-optimization risk.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'N = 128: D_KL = 3.860 nats · diminishing returns + Goodhart tail exposure' });
    });
    s.done();
  }


  function scenePerprompt() {
    const s = new Scene('#s-perprompt');
    const hdr = s.text({ x: 480, y: 46, text: 'Selection Granularity: Per-Prompt Argmax vs Global Reward Threshold', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Global Top-K', sub: 'Drops hard prompts', col: C.RED },
      { title: 'Per-Prompt Top-1', sub: 'Preserves prompt coverage', col: C.GREEN },
      { title: 'Margin Filter', sub: 'Requires r_max − r_med > τ', col: C.GOLD }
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
    s.step('Suppose we sample N = 8 completions on 1,000 prompts (8,000 total) and keep 1,000 examples for fine-tuning.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Pool setup: 1,000 prompts × 8 rollouts = 8,000 scored completions' }).fadeIn(readout);
    });
    s.step('Ranking all 8,000 globally by raw reward r(x,y) selects multiple completions from easy prompts and drops hard prompts entirely.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Global top-1000: prompt baseline bias starves hard math/coding prompts of supervision' });
    });
    s.step('Taking the per-prompt winner argmax_j r(x_i, y_{i,j}) guarantees uniform prompt coverage regardless of uncalibrated prompt offsets.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Per-prompt top-1: 100% prompt retention, immune to additive prompt offset b(x)' });
    });
    s.step('Adding a within-prompt spread filter (drop prompts where all N rollouts fail or tie) combines prompt diversity with clean signal.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Filtered per-prompt BoN: keeps diverse prompts where the policy generated at least one strong trace' });
    });
    s.done();
  }


  function sceneRsDistill() {
    const s = new Scene('#s-rs-distill');
    const hdr = s.text({ x: 480, y: 46, text: 'Iterative Rejection Sampling Loop (ReST / Llama-2 RS)', size: 18, font: 'sans', color: C.WHITE, align: 'center', opacity: 0 });
    const specs = [
      { title: 'Grow Step (Sample)', sub: 'Draw N from π_t', col: C.PINK },
      { title: 'Score & Filter', sub: 'RM selects winners', col: C.GOLD },
      { title: 'Improve Step (SFT)', sub: 'Distill into π_{t+1}', col: C.BLUE }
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
    s.step('Best-of-N at inference multiplies serving cost by N; rejection-sampling fine-tuning amortizes that gain into 1-sample weights.', t => {
      t.fadeIn([hdr, boxes, titles, subs], { lag: 0.05 });
      t.set(readout, { text: 'Goal: match π_BoN quality at Pass@1 serving cost via supervised distillation' }).fadeIn(readout);
    });
    s.step('In the Grow step, the current checkpoint π_t generates N candidate completions per prompt across the training prompt set.', t => {
      t.indicate(boxes[0], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Grow step: high-throughput batched vLLM sampling from current policy π_t' });
    });
    s.step('In the Filter step, the reward model (or verifier) keeps top completions while enforcing length and deduplication guards.', t => {
      t.indicate(boxes[1], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Filter step: select top-1 per prompt + penalize length drift' });
    });
    s.step('In the Improve step, cross-entropy SFT updates π_{t+1} on those winners; repeating 3-4 rounds steadily shifts the reward frontier.', t => {
      t.indicate(boxes[2], { color: C.YELLOW, scale: 1.04 });
      t.set(readout, { text: 'Multi-round ReST: 3 rounds of N=16 approach PPO quality with pure SFT stability' });
    });
    s.done();
  }


  [sceneClassic, scenePipeline, sceneSelect, sceneArgsort, scenePadding, sceneBonKl, scenePerprompt, sceneRsDistill].forEach(run);
})();
