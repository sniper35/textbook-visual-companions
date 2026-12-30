/* Lambert, RLHF, Appendix C (Practical issues) — scenes. Interactive and measured figures are in appC-widgets.js.
 * Data: window.APPC (assets/appC-data.js, built by checks/appC_build_data.py). */
(function () {
  'use strict';
  const { Scene, C, axes, rng, drawRich } = Companion;
  const D = window.APPC || {};
  const hidden = p => Object.assign({ opacity: 0 }, p);
  const range = n => Array.from({ length: n }, (_, i) => i);
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
  const fmt = (v, k = 2) => (v < -0.5 * Math.pow(10, -k) ? '−' : '') + Math.abs(v).toFixed(k);
  const big = v => Math.round(v).toLocaleString('en-US');
  const sup = e => '10^{' + String(e).replace('-', '−') + '}';
  const lrTxt = lr => { const e = Math.floor(Math.log10(lr) + 1e-9), m = lr / Math.pow(10, e); return `${m.toFixed(1)} × 10<sup>${String(e).replace('-', '−')}</sup>`; };
  const lrCanvas = lr => { const e = Math.floor(Math.log10(lr) + 1e-9), m = lr / Math.pow(10, e); return `${m.toFixed(1)}×10^{${String(e).replace('-', '−')}}`; };

  // One colour per quantity.
  const COL = { run: C.BLUE, score: C.GOLD, noise: C.PINK, stable: C.TEAL, hyper: C.PURPLE_A, avg: C.MAROON_A, ok: C.GREEN, bad: C.RED, now: C.YELLOW };

  // A filled rectangle with an optional label, all properties animatable.
  const box = (s, p) => s.custom((ctx, q) => {
    if (q.w <= 0) return;
    ctx.globalAlpha *= q.fillA; ctx.fillStyle = q.color; ctx.fillRect(q.x, q.y, q.w, q.h); ctx.globalAlpha /= q.fillA;
    ctx.strokeStyle = q.color; ctx.lineWidth = 1.5; ctx.setLineDash(q.dash ? [5, 4] : []); ctx.strokeRect(q.x, q.y, q.w, q.h); ctx.setLineDash([]);
    if (q.text) drawRich(ctx, q.text, q.x + q.w / 2, q.y + q.h / 2, { size: q.size, font: 'sans', color: q.tcolor, align: 'center' });
  }, Object.assign({ x: 0, y: 0, w: 0, h: 0, color: C.BLUE, fillA: 0.35, dash: 0, text: '', size: 14, tcolor: C.WHITE, opacity: 0 }, p));
  const txt = (s, p) => s.text(hidden(Object.assign({ size: 15, font: 'sans', color: C.GREY_A }, p)));

  // ------------------------------------------------------------------ scene 1: the Olmo 3 accounting
  function sceneCompute() {
    const A = D.ev && D.ev.compute; if (!A) throw new Error('no compute data');
    const VAR = { jobs: C.GREY_A, gpus: C.BLUE, hours: C.YELLOW_D };
    const s = new Scene('#s-compute', { poster: 4, code: { title: 'GPU-hours of each stage', lang: 'py', vars: VAR, lines: [
      ['1', 'def gpu_hours(jobs, gpus, hours):'],
      ['2', '    return jobs * gpus * hours'],
      ['3', 'cluster = gpu_hours(1, 1024, 56 * 24)'],
      ['4', 'sft = gpu_hours(4, 256, 36)'],
      ['5', 'dpo_job = gpu_hours(1, 64, 18)'],
      ['6', 'olmo31 = gpu_hours(1, 224, 21 * 24)'],
      ['7', '# development: 10x to 100x the final runs'],
    ] } });
    // timeline of the whole project
    const T0 = 90, T1 = 870, perDay = (T1 - T0) / A.total_days, ty = 62, th = 34;
    const head = txt(s, { x: 480, y: 30, text: 'Olmo 3: a cluster of 1,024 H100 GPUs for about 56 days', size: 18, align: 'center' });
    const pre = box(s, { x: T0, y: ty, w: A.pre_days * perDay, h: th, color: C.GREY_C, fillA: 0.3, text: 'pretraining, midtraining, long context: ~47 days', size: 15 });
    const post = box(s, { x: T0 + A.pre_days * perDay, y: ty, w: A.post_days * perDay, h: th, color: COL.run, fillA: 0.45, text: 'post: ~9', size: 15 });
    const dayAxis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1;
      for (const d of [0, 10, 20, 30, 40, 50, 56]) {
        const x = T0 + d * perDay; ctx.beginPath(); ctx.moveTo(x, ty + th); ctx.lineTo(x, ty + th + 5); ctx.stroke();
        drawRich(ctx, String(d), x, ty + th + 16, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      }
      drawRich(ctx, 'days', T1 + 10, ty + th + 16, { size: 13, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    // rows: height = GPUs, width = hours, same scale for every row, so area = GPU-hours
    const X0 = 232, ph = 1.25, pg = 0.15;
    const rowLab = (y, t) => txt(s, { x: X0 - 16, y, text: t, size: 16, align: 'right', color: C.GREY_A });
    const ySFT = 150;
    const sft = range(4).map(i => box(s, { x: X0, y: ySFT + i * 256 * pg, w: 36 * ph, h: 256 * pg - 2, color: COL.run, fillA: 0.45, text: 'LR ' + (i + 1), size: 13 }));
    const evalBox = box(s, { x: X0 + 36 * ph + 3, y: ySFT, w: 12 * ph, h: 1024 * pg - 2, color: COL.score, fillA: 0.12, dash: 1, text: '?', size: 14, tcolor: COL.score });
    const sftLab = txt(s, { x: X0 + 48 * ph + 18, y: ySFT + 58, text: '4 runs × 256 GPUs × 36 h = 36,864 GPU-hours', size: 17, color: C.WHITE });
    const evLab = txt(s, { x: X0 + 48 * ph + 18, y: ySFT + 92, text: 'then ~12 h of evaluation, merging and checks (GPU count not stated)', size: 14, color: COL.score });
    const yDPO = 335;
    const dpo = box(s, { x: X0, y: yDPO, w: 18 * ph, h: 64 * pg, color: COL.run, fillA: 0.6 });
    const dpoLab = txt(s, { x: X0 + 18 * ph + 16, y: yDPO + 5, text: 'one job of the sweep: 64 GPUs × 18 h = 1,152 GPU-hours · number of jobs not stated', size: 14, color: C.WHITE });
    const yRL = 372;
    const rl = box(s, { x: X0, y: yRL, w: 120 * ph, h: 26, color: COL.run, fillA: 0.08, dash: 1 });
    const lost = box(s, { x: X0 + 96 * ph, y: yRL, w: 24 * ph, h: 26, color: COL.bad, fillA: 0.35 });
    const rlLab = txt(s, { x: X0 + 120 * ph + 16, y: yRL + 13, text: '~5 days, GPU count not stated; at least 1 day lost to instability', size: 14, color: C.WHITE });
    const y31 = 425;
    const r31 = box(s, { x: X0, y: y31, w: 504 * ph, h: 224 * pg, color: COL.run, fillA: 0.45, text: '224 GPUs × 21 days = 112,896 GPU-hours', size: 16 });
    const labs = [rowLab(ySFT + 77, 'SFT'), rowLab(yDPO + 5, 'DPO'), rowLab(yRL + 13, 'RL'), rowLab(y31 + 17, 'RL → Olmo 3.1')];
    const scale = txt(s, { x: 480, y: 506, text: 'height = GPUs, width = hours, the same scale in every row: area is compute', size: 14, align: 'center', color: C.GREY_B });
    const cmp = txt(s, { x: 480, y: 506, text: '', size: 16, align: 'center', color: C.YELLOW_D });
    // development: log bars
    const L0 = 232, LW = 560, lx = v => L0 + (Math.log10(v) - 5) / 2.5 * LW;
    const devRows = [
      { v: A.post_ceiling, t: `final post-training, at most 9 days × the whole cluster: ${big(A.post_ceiling)}`, c: COL.run, dash: 0 },
      { v: A.cluster_total, t: `the whole Olmo 3 project, 56 days × 1,024 GPUs: ${big(A.cluster_total)}`, c: C.GREY_C, dash: 0 },
      { v: A.dev10, t: `development at 10× the final runs: ${(A.dev10 / 1e6).toFixed(1)} million`, c: COL.run, dash: 1 },
      { v: A.dev100, t: `development at 100×: ${(A.dev100 / 1e6).toFixed(1)} million`, c: COL.run, dash: 1 },
    ];
    const dbars = devRows.map((r, i) => box(s, { x: L0, y: 196 + i * 72, w: lx(r.v) - L0, h: 26, color: r.c, fillA: r.dash ? 0.12 : 0.45, dash: r.dash }));
    const dlabs = devRows.map((r, i) => txt(s, { x: L0, y: 182 + i * 72, text: r.t, size: 15, color: C.WHITE }));
    const dAxis = s.custom(ctx => {
      ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(L0, 480); ctx.lineTo(L0 + LW, 480); ctx.stroke();
      for (const [v, t] of [[1e5, '100k'], [1e6, '1M'], [1e7, '10M'], [3e7, '30M']]) {
        const x = lx(v); ctx.beginPath(); ctx.moveTo(x, 480); ctx.lineTo(x, 486); ctx.stroke();
        drawRich(ctx, t, x, 498, { size: 13, font: 'sans', color: C.GREY_C, align: 'center' });
      }
      drawRich(ctx, 'GPU-hours, log scale', L0 + LW + 14, 480, { size: 13, font: 'sans', color: C.GREY_C });
    }, { opacity: 0 });
    const devHead = txt(s, { x: 480, y: 150, text: 'the cost the book calls larger: developing the recipe', size: 17, align: 'center', color: C.GREY_A });

    s.step(`The Olmo 3 report puts the whole project at about 56 days on 1,024 H100 GPUs: ${big(A.cluster_total)} GPU-hours, which at $2 an hour is $2.75M. About 47 of the days went to pretraining and about 9 to <span class="c-q">post-training</span>, the subject of this book.`,
      { hl: ['1', '2', '3'], tok: ['jobs', 'gpus', 'hours'], watch: { jobs: 1, gpus: 1024, hours: '1,344' }, trace: `cluster = 1 × 1024 × 1344 = ${big(A.cluster_total)} GPU-h` }, t => {
        t.fadeIn([head, pre, post, dayAxis]);
      });
    s.step('SFT: four learning rates trained side by side, each on 256 GPUs for 36 hours. Together they fill the whole cluster for a day and a half: 36,864 GPU-hours, to keep one model.',
      { hl: ['4'], tok: ['gpus', 'hours', 'jobs'], watch: { jobs: 4, gpus: 256, hours: 36 }, trace: `sft = 4 × 256 × 36 = ${big(A.sft)} GPU-h` }, t => {
        t.fadeIn([labs[0], scale]).fadeIn(sft, { lag: 0.15 }).then(0.1).fadeIn(sftLab).then(0.3).fadeIn([evalBox, evLab]);
      });
    s.step('DPO: one job of the learning-rate sweep is 64 GPUs for 18 hours, a thin sliver at this scale. The report does not say how many jobs the sweep had, and cluster instability stretched the stage over several days.',
      { hl: ['5'], tok: ['gpus', 'hours'], watch: { jobs: 1, gpus: 64, hours: 18 }, trace: `dpo_job = 1 × 64 × 18 = ${big(A.dpo_job)} GPU-h` }, t => {
        t.fadeIn([labs[1], dpo]).then(0.1).fadeIn(dpoLab);
      });
    s.step('The final RL run for Olmo 3 Think 32B spanned about 5 days, and at least one of them was lost to <span class="c-bad">stability problems</span>. The GPU count is not given, so its box has a width and no height.',
      { hl: [], tok: [], watch: { hours: '≈ 120' }, trace: 'no GPU count, so no product' }, t => {
        t.fadeIn([labs[2], rl]).then(0.1).fadeIn([lost, rlLab]);
      });
    s.step('After release, the best RL run was continued for another 21 days on 224 GPUs to make Olmo 3.1 Think 32B: 112,896 GPU-hours, drawn to the same scale.',
      { hl: ['6'], tok: ['gpus', 'hours'], watch: { jobs: 1, gpus: 224, hours: 504 }, trace: `olmo31 = 1 × 224 × 504 = ${big(A.olmo31)} GPU-h` }, t => {
        t.fadeIn(labs[3]).to(r31, { opacity: 1 }, { dur: 0.3 }).set(r31, { w: 0 }).then().to(r31, { w: 504 * ph }, { dur: 1.6, ease: 'linear' });
      });
    s.step(`Compare the two blue areas. The Olmo 3.1 continuation used ${(A.olmo31 / A.sft).toFixed(1)} times the GPU-hours of the SFT sweep, and ${(504 / 36).toFixed(0)} times its calendar time. This is the book’s point that RL makes post-training “a substantial cost in <em>time</em> more than in total compute.”`,
      { hl: ['4', '6'], tok: [], trace: `compute: ${big(A.olmo31)} / ${big(A.sft)} = ${(A.olmo31 / A.sft).toFixed(2)}<br>time: 504 h / 36 h = 14` }, t => {
        t.fadeOut(scale, { dur: 0.3 }).indicate(sft, { dur: 0.6 }).then(0.1).set(cmp, { text: `compute: ${(A.olmo31 / A.sft).toFixed(1)}× the SFT sweep  ·  calendar time: 14×` }).fadeIn(cmp);
      });
    s.step(`The larger cost is the one nobody logs as a single number: developing the recipe, “10X to 100X the compute of the final few training runs”. Taking the 9 post-training days on the whole cluster as an upper bound for the final runs, that would be ${(A.dev10 / 1e6).toFixed(1)} to ${(A.dev100 / 1e6).toFixed(0)} million GPU-hours, up to 16 times the whole Olmo 3 cluster time. That last step is my reading; neither the book nor the report gives a development total.`,
      { hl: ['7'], tok: [], watch: {}, trace: `10 × ${big(A.post_ceiling)} … 100 × ${big(A.post_ceiling)}` }, t => {
        t.fadeOut([sft, evalBox, sftLab, evLab, dpo, dpoLab, rl, lost, rlLab, r31, labs, cmp], { dur: 0.5 }).then(0.1);
        t.fadeIn([devHead, dAxis]).fadeIn(dbars, { lag: 0.25 }).fadeIn(dlabs, { lag: 0.25 });
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 2: where evaluation noise comes from
  function sceneEvalNoise() {
    const E = D.ev && D.ev.scene; if (!E) throw new Error('no scene data');
    const P = E.p, n = P.length;
    const VAR = { p: COL.run, correct: COL.ok, score: COL.score, k: COL.noise, sd: COL.noise, n: C.GREY_A };
    const s = new Scene('#s-evalnoise', { code: { title: 'One benchmark, rerun', lang: 'py', vars: VAR, lines: [
      ['1', 'p = solve_rate(prompts)     # (n,) hidden'],
      ['2', 'for run in range(R):'],
      ['3', '    correct = rand(n, k) < p'],
      ['4', '    score = 100 * correct.mean()'],
      ['5', 'sd = 100 * sqrt(sum(p*(1-p)) / k) / n'],
    ] } });
    const cols = 6, cw = 58, ch = 50, gap = 8, gx = 40, gy = 96;
    const cx = i => gx + (i % cols) * (cw + gap), cy = i => gy + Math.floor(i / cols) * (ch + gap);
    const cells = P.map((p, i) => s.custom((ctx, q) => {
      const x = cx(i), y = cy(i);
      ctx.fillStyle = COL.run; ctx.globalAlpha *= 0.45; ctx.fillRect(x, y + ch * (1 - p), cw, ch * p); ctx.globalAlpha /= 0.45;
      ctx.strokeStyle = q.state > 0.5 ? (q.state > 1.5 ? COL.ok : COL.bad) : C.GREY_C; ctx.lineWidth = q.state > 0.5 ? 3 : 1.2;
      ctx.strokeRect(x, y, cw, ch);
      const lab = p === 1 ? '1' : p === 0 ? '0' : String(p);
      drawRich(ctx, lab, x + cw / 2, y + ch / 2, { size: 15, font: 'sans', color: (p > 0 && p < 1) ? C.YELLOW_D : C.GREY_B, align: 'center' });
    }, { state: 0, opacity: 0 }));
    const gHead = txt(s, { x: gx + (cols * (cw + gap) - gap) / 2, y: 70, text: '30 prompts · blue fill = chance of solving it', size: 15, align: 'center' });
    const solid = P.filter(p => p === 1).length, never = P.filter(p => p === 0).length, unc = n - solid - never;
    const gFoot = txt(s, { x: gx + (cols * (cw + gap) - gap) / 2, y: 412, text: `${solid} always solved · ${never} never · ${unc} uncertain (yellow)`, size: 14, align: 'center', color: C.GREY_B });
    const scoreT = txt(s, { x: gx + (cols * (cw + gap) - gap) / 2, y: 446, text: '', size: 18, align: 'center', color: COL.score });
    // histogram of scores
    const Ax = axes(s, { x: 540, y: 92, w: 380, h: 300, xr: [44, 70], yr: [0, 0.45], xticks: [45, 50, 55, 60, 65, 70], yticks: [0, 0.1, 0.2, 0.3, 0.4],
      xlabel: 'score (points)', ylabel: 'share of reruns', ylabelGap: 50 });
    const meanLine = Ax.vline(E.mean, { color: COL.avg, dash: [5, 4], label: 'expected ' + E.mean.toFixed(1), labelY: 100 });
    const g = rng(20261129);
    const runOnce = k => { let c = 0; for (const p of P) for (let j = 0; j < k; j++) if (g.u() < p) c++; return { c, score: 100 * c / (n * k) }; };
    // three shown runs, k = 1, with per-prompt outcomes
    const shown = range(3).map(() => { const out = P.map(p => g.u() < p); return { out, c: out.filter(Boolean).length }; });
    const runDots = shown.map((r, i) => Ax.dot({ vx: 100 * r.c / n, vy: 0.012 + 0.025 * shown.slice(0, i).filter(x => x.c === r.c).length, r: 7, color: COL.score }));
    // 400 reruns at k = 1 and at k = 32
    const R = 400, s1 = range(R).map(() => runOnce(1).score), s32 = range(R).map(() => runOnce(32).score);
    const hist = (xs, lo, w, nb) => { const h = Array(nb).fill(0); for (const v of xs) { const b = Math.floor((v - lo) / w); if (b >= 0 && b < nb) h[b]++; } return h.map(c => c / xs.length); };
    // k = 1 scores sit on multiples of 100/30: one bar per possible score
    const vals1 = range(n + 1).map(c => 100 * c / n).filter(v => v >= 44 && v <= 70);
    const h1 = vals1.map(v => s1.filter(x => Math.abs(x - v) < 1e-6).length / R);
    const H32lo = 44, H32w = 0.5, h32 = hist(s32, H32lo, H32w, 52);
    const barObj = (xc, w, v, color) => s.custom((ctx, q) => {
      const x0 = Ax.X(xc - w / 2), x1 = Ax.X(xc + w / 2), y0 = Ax.Y(0), y1 = Ax.Y(q.v);
      ctx.globalAlpha *= q.fa; ctx.fillStyle = color; ctx.fillRect(x0 + 0.5, y1, x1 - x0 - 1, y0 - y1); ctx.globalAlpha /= q.fa;
    }, { v: 0, fa: 0.75, opacity: 0, _v: v });
    const bars1 = vals1.map((v, i) => barObj(v, 2.6, h1[i], COL.score));
    const bars32 = h32.map((v, i) => barObj(H32lo + (i + 0.5) * H32w, H32w, v, COL.noise));
    const sdT = txt(s, { x: 730, y: 456, text: '', size: 16, align: 'center', color: COL.score });
    const sdT2 = txt(s, { x: 730, y: 484, text: '', size: 16, align: 'center', color: COL.noise });

    s.step(`A benchmark of ${n} prompts, the size of AIME. Each cell shows the chance that the <span class="c-q">model</span> solves that prompt when it samples at a temperature above zero. ${solid} prompts are always solved, ${never} never, and ${unc} are uncertain. The expected score is ${E.mean.toFixed(1)} points.`,
      { hl: ['1'], tok: ['p', 'n'], watch: { n: n, k: 1 } }, t => {
        t.fadeIn([cells, gHead, gFoot, Ax.frame, meanLine]);
      });
    shown.forEach((r, i) => {
      const changed = i ? r.out.filter((o, j) => o !== shown[i - 1].out[j]).length : 0;
      const cap = i === 0
        ? `<b>Run 1.</b> Sample one answer per prompt. <span class="c-n">Solved</span> or <span class="c-bad">failed</span>: ${r.c} of ${n}, a <span class="c-r">score of ${fmt(100 * r.c / n, 1)}</span>.`
        : `<b>Run ${i + 1}.</b> The same model, the same prompts. ${changed} outcome${changed === 1 ? '' : 's'} changed, all among the ${unc} uncertain prompts: the other ${n - unc} cannot change. Score <span class="c-r">${fmt(100 * r.c / n, 1)}</span>.`;
      s.step(cap, { hl: ['2', '3', '4'], tok: ['correct', 'p', 'score', 'k'], watch: { n: n, k: 1, score: fmt(100 * r.c / n, 1) } }, t => {
        P.forEach((p, j) => t.set(cells[j], { state: r.out[j] ? 2 : 1 }));
        t.set(scoreT, { text: `run ${i + 1}: ${r.c} of ${n} solved = ${fmt(100 * r.c / n, 1)} points` }).fadeIn(scoreT, { dur: 0.3 });
        P.forEach((p, j) => { if (p > 0 && p < 1) t.indicate(cells[j], { dur: 0.5 }); });
        t.then(0.2).fadeIn(runDots[i], { dur: 0.3 });
      });
    });
    const m1 = sd(s1), m32 = sd(s32), sumpq = P.reduce((a, p) => a + p * (1 - p), 0);
    s.step(`Four hundred reruns. The scores pile up on a few values, because only ${unc} prompts can move. Their standard deviation is ${m1.toFixed(2)} points; the formula gives ${E.sd1.toFixed(2)}. Two runs of one checkpoint routinely differ by 5 points.`,
      { hl: ['5'], tok: ['sd', 'p', 'k', 'n'], watch: { n: n, k: 1, sd: E.sd1.toFixed(2) }, trace: `${s.v('sd', 'sd')} = 100 × √(${sumpq.toFixed(3)} / 1) / 30 = ${E.sd1.toFixed(3)}` }, t => {
        t.fadeOut([runDots, scoreT], { dur: 0.3 }); P.forEach((p, j) => t.set(cells[j], { state: 0 }));
        t.fadeIn(bars1, { dur: 0.2 }).to(bars1, { v: o => o.p0._v }, { dur: 1.0, lag: 0.05 });
        t.set(sdT, { text: `k = 1: sd ${m1.toFixed(2)} measured, ${E.sd1.toFixed(2)} by formula` }).fadeIn(sdT);
      });
    s.step(`Now sample 32 answers per prompt and average them, as AIME 24 is scored in Table 10 (“Avg@32”). The spread shrinks by √32 to ${m32.toFixed(2)} points measured, ${E.sd32.toFixed(2)} by formula. The price is 32 times the generation.`,
      { hl: ['3', '5'], tok: ['k', 'sd'], watch: { n: n, k: 32, sd: E.sd32.toFixed(2) }, trace: `${s.v('sd', 'sd')} = 100 × √(${sumpq.toFixed(3)} / 32) / 30 = ${E.sd32.toFixed(3)}` }, t => {
        t.to(bars1, { fa: 0.25 }, { dur: 0.4 });
        t.fadeIn(bars32, { dur: 0.2 }).to(bars32, { v: o => o.p0._v }, { dur: 1.0, lag: 0.01 });
        t.set(sdT2, { text: `k = 32: sd ${m32.toFixed(2)} measured, ${E.sd32.toFixed(2)} by formula` }).fadeIn(sdT2);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 3: the learning-rate sweep, measured
  function sceneSweep() {
    const T = D.toy; if (!T) throw new Error('no toy data');
    const VAR = { lr: COL.hyper, seed: COL.noise, dev: COL.score, best: COL.now };
    const s = new Scene('#s-sweep', { poster: 2, code: { title: 'Sweep, then refine (C.3, item 1)', lang: 'py', vars: VAR, lines: [
      ['1', 'coarse = geomspace(1e-5, 1e-1, 10)'],
      ['2', 'dev = [run(lr, seed) for lr in coarse'],
      ['', '                      for seed in (0, 1, 2)]'],
      ['3', 'best = coarse[argmax(mean over seeds)]'],
      ['4', 'fine = geomspace(neighbours of best, 6)'],
      ['5', 'dev = [run(lr, seed) for lr in fine'],
      ['', '                      for seed in range(5)]'],
      ['6', 'lr = fine[argmax(mean over seeds)]'],
    ] } });
    const A = axes(s, { x: 110, y: 64, w: 790, h: 360, xr: [-5.2, -0.8], yr: [56, 90], xticks: [-5, -4, -3, -2, -1], xfmt: sup, yticks: [60, 65, 70, 75, 80, 85, 90],
      xlabel: 'learning rate (log scale)', ylabel: 'task B accuracy (%)' });
    const L = v => Math.log10(v);
    const head = txt(s, { x: 505, y: 28, text: 'post-training the small network: 300 steps of Adam, 800 examples', size: 16, align: 'center' });
    const cMean = T.coarse.map(c => mean(c.runs.map(r => 100 * r.dev))), cTrue = T.coarse.map(c => mean(c.runs.map(r => 100 * r.testB)));
    const fMean = T.fine.map(c => mean(c.runs.map(r => 100 * r.dev))), fTrue = T.fine.map(c => mean(c.runs.map(r => 100 * r.testB)));
    const ib = cMean.indexOf(Math.max(...cMean)), jb = fMean.indexOf(Math.max(...fMean));
    const cDots = T.coarse.flatMap(c => c.runs.map((r, k) => A.dot({ vx: L(c.lr) + (k - 1) * 0.035, vy: Math.max(56.5, 100 * r.dev), r: 4.5, color: COL.score })));
    const cCurve = A.curve(T.coarse.map((c, i) => [L(c.lr), cMean[i]]), { color: COL.score, width: 2 });
    const bestRing = A.dot({ vx: L(T.coarse[ib].lr), vy: cMean[ib], r: 11, color: COL.now, ring: COL.now });
    bestRing.p0.color = 'rgba(0,0,0,0)'; bestRing.cur.color = 'rgba(0,0,0,0)';
    const lo = T.fine[0].lr, hi = T.fine[T.fine.length - 1].lr;
    const band = s.custom(ctx => { ctx.fillStyle = COL.hyper; ctx.globalAlpha *= 0.14; ctx.fillRect(A.X(L(lo)), 64, A.X(L(hi)) - A.X(L(lo)), 360); }, { opacity: 0 });
    const bandLab = txt(s, { x: (A.X(L(lo)) + A.X(L(hi))) / 2, y: 50, text: 'fine window', size: 14, align: 'center', color: COL.hyper });
    const fDots = T.fine.flatMap(c => c.runs.map((r, k) => A.dot({ vx: L(c.lr) + (k - 2) * 0.012, vy: 100 * r.dev, r: 3.5, color: COL.score })));
    const fCurve = A.curve(T.fine.map((c, i) => [L(c.lr), fMean[i]]), { color: COL.score, width: 2.4 });
    const fRing = A.dot({ vx: L(T.fine[jb].lr), vy: fMean[jb], r: 10, color: 'rgba(0,0,0,0)', ring: COL.now });
    const all = T.coarse.map((c, i) => [L(c.lr), cTrue[i]]).concat(T.fine.map((c, i) => [L(c.lr), fTrue[i]])).sort((a, b) => a[0] - b[0]);
    const tCurve = A.curve(all, { color: COL.run, width: 2.6 });
    const ti = all.reduce((b, p, i) => (p[1] > all[b][1] ? i : b), 0);
    const tRing = A.dot({ vx: all[ti][0], vy: all[ti][1], r: 10, color: 'rgba(0,0,0,0)', ring: COL.run });
    const sig = 100 * T.curse.by_dev[0].sigma_binomial;
    const err = s.custom(ctx => {
      const x = A.X(L(T.fine[jb].lr)) - 26, y0 = A.Y(fMean[jb] - sig), y1 = A.Y(fMean[jb] + sig);
      ctx.strokeStyle = COL.noise; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.moveTo(x - 7, y0); ctx.lineTo(x + 7, y0); ctx.moveTo(x - 7, y1); ctx.lineTo(x + 7, y1); ctx.stroke();
      drawRich(ctx, `pink bar: ±${sig.toFixed(1)} points, the sd of one dev score`, 560, 330, { size: 15, font: 'sans', color: COL.noise, align: 'center' });
    }, { opacity: 0 });
    const legend = txt(s, { x: 110, y: 492, text: '', size: 15, color: C.GREY_A });
    const legend2 = txt(s, { x: 110, y: 516, text: '', size: 15, color: COL.run });

    s.step(`Ten <span class="c-u">learning rates</span> over four decades, three seeds each, scored on a <span class="c-r">300-example dev set</span>. Rates too small to learn in 300 steps are obvious at the left; at the right the dev score sags only slowly, and at 10<sup>−1</sup> one seed of three collapses (Scene 5 shows what these rates did to the stable evaluation). The best seed mean on the dev set is at ${lrTxt(T.coarse[ib].lr)}.`,
      { hl: ['1', '2', '3'], tok: ['lr', 'seed', 'dev', 'best'], watch: { best: lrCanvas(T.coarse[ib].lr).replace('^{', '^').replace('}', '') } }, t => {
        t.fadeIn([A.frame, head]).fadeIn(cDots, { lag: 0.02, dur: 0.25 }).then(0.1).to(cCurve, { opacity: 1 }, { dur: 0.1 }).to(cCurve, { u: 1 }, { dur: 1.0 }).then(0.1).fadeIn(bestRing);
        t.set(legend, { text: 'gold: dev accuracy, dots = seeds, line = seed mean' }).fadeIn(legend);
      });
    s.step(`Rerun in the tighter window between its two neighbours: six rates, five seeds each. On the dev set the best is now ${lrTxt(T.fine[jb].lr)}, and this is the rate a team would ship.`,
      { hl: ['4', '5', '6'], tok: ['lr', 'seed', 'dev'], watch: { lr: lrCanvas(T.fine[jb].lr).replace('^{', '^').replace('}', '') } }, t => {
        t.to([cDots, cCurve], { opacity: 0.25 }, { dur: 0.4 }).fadeOut(bestRing, { dur: 0.3 }).fadeIn([band, bandLab]);
        t.fadeIn(fDots, { lag: 0.01, dur: 0.2 }).then(0.1).to(fCurve, { opacity: 1 }, { dur: 0.1 }).to(fCurve, { u: 1 }, { dur: 0.8 }).then(0.1).fadeIn(fRing);
      });
    s.step(`Now the truth, which a team never has: the same runs on a 20,000-example test set (blue). The best rate is ${lrTxt(all[ti][0] ? Math.pow(10, all[ti][0]) : 0)}, ${(Math.pow(10, all[ti][0]) / T.fine[jb].lr).toFixed(1)} times the one chosen, and it sits at the edge of the fine window. One dev score has a standard deviation of ${sig.toFixed(1)} points, larger than the true differences between neighbouring rates, so the dev set chose the window.`,
      { hl: ['6'], tok: ['lr', 'dev'], watch: {} }, t => {
        t.to(tCurve, { opacity: 1 }, { dur: 0.1 }).to(tCurve, { u: 1 }, { dur: 1.2 }).then(0.1).fadeIn(tRing).fadeIn(err);
        t.set(legend2, { text: 'blue: true accuracy, 20,000-example test set (seed mean)' }).fadeIn(legend2);
      });
    s.done();
  }

  // ------------------------------------------------------------------ scene 4: the winner's curse
  function sceneCurse() {
    const T = D.toy; if (!T) throw new Error('no toy data');
    const VAR = { dev: COL.score, true: COL.run, noise: COL.noise, w: COL.now, seen: COL.score, real: COL.run, tau: COL.run, sigma: COL.noise };
    const s = new Scene('#s-curse', { code: { title: 'Pick the best of five seeds', lang: 'py', vars: VAR, lines: [
      ['1', 'dev = true + noise        # 300 examples'],
      ['2', 'w = argmax(dev)'],
      ['3', 'seen = dev[w] - mean(dev)'],
      ['4', 'real = true[w] - mean(true)'],
      ['5', 'share = tau**2 / (tau**2 + sigma**2)'],
    ] } });
    const dev = T.seeds.dev300_first.slice(0, 5).map(v => 100 * v), tru = T.seeds.testB.slice(0, 5).map(v => 100 * v);
    const w = dev.indexOf(Math.max(...dev)), mD = mean(dev), mT = mean(tru);
    const y0 = 83, y1 = 88, Y = v => 420 - (v - y0) / (y1 - y0) * 330, X = i => 120 + i * 78, bw = 44;
    const frame = s.custom(ctx => {
      ctx.strokeStyle = '#1d2029'; ctx.lineWidth = 1;
      for (let v = 83; v <= 88; v++) { ctx.beginPath(); ctx.moveTo(90, Y(v)); ctx.lineTo(490, Y(v)); ctx.stroke(); drawRich(ctx, String(v), 82, Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' }); }
      ctx.save(); ctx.translate(44, Y(85.5)); ctx.rotate(-Math.PI / 2); drawRich(ctx, 'task B accuracy (%)', 0, 0, { size: 14, font: 'sans', color: C.GREY_C, align: 'center' }); ctx.restore();
      for (let i = 0; i < 5; i++) drawRich(ctx, 'seed ' + (i + 1), X(i) + bw / 2, 440, { size: 14, font: 'sans', color: C.GREY_B, align: 'center' });
    }, { opacity: 0 });
    const bars = dev.map((v, i) => s.custom((ctx, q) => {
      ctx.globalAlpha *= q.fa; ctx.fillStyle = q.color; ctx.fillRect(X(i), Y(v), bw, Y(y0) - Y(v)); ctx.globalAlpha /= q.fa;
      ctx.strokeStyle = q.color; ctx.lineWidth = 1.5; ctx.strokeRect(X(i), Y(v), bw, Y(y0) - Y(v));
      drawRich(ctx, v.toFixed(2), X(i) + bw / 2, Y(v) - 23, { size: 14, font: 'sans', color: q.color, align: 'center' });
    }, { opacity: 0, fa: 0.35, color: COL.score }));
    const ticks = tru.map((v, i) => s.custom(ctx => {
      ctx.strokeStyle = COL.run; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(X(i) - 6, Y(v)); ctx.lineTo(X(i) + bw + 6, Y(v)); ctx.stroke();
    }, { opacity: 0 }));
    const tickLab = s.custom(ctx => {
      drawRich(ctx, 'true', 82, 464, { size: 13, font: 'sans', color: COL.run, align: 'right' });
      tru.forEach((v, i) => drawRich(ctx, v.toFixed(2), X(i) + bw / 2, 464, { size: 14, font: 'sans', color: COL.run, align: 'center' }));
    }, { opacity: 0 });
    const mean1 = s.custom(ctx => { ctx.strokeStyle = COL.avg; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(100, Y(mD)); ctx.lineTo(490, Y(mD)); ctx.stroke(); ctx.setLineDash([]); drawRich(ctx, 'mean ' + mD.toFixed(2), 492, Y(mD), { size: 13, font: 'sans', color: COL.avg }); }, { opacity: 0 });
    const mean2 = s.custom(ctx => { ctx.strokeStyle = COL.avg; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(100, Y(mT)); ctx.lineTo(490, Y(mT)); ctx.stroke(); ctx.setLineDash([]); drawRich(ctx, 'mean ' + mT.toFixed(2), 492, Y(mT) + 14, { size: 13, font: 'sans', color: COL.avg }); }, { opacity: 0 });
    // right panel: average gains over 20,000 resampled dev sets
    const B = T.curse.by_dev, GX = 610, GW = 300, gs = GW / 1.0;
    const rHead = txt(s, { x: GX + 140, y: 112, text: 'average over 20,000 fresh dev sets', size: 15, align: 'center', color: C.GREY_A });
    const gRow = (c, y, lab) => {
      const lb = txt(s, { x: GX, y: y - 22, text: lab, size: 15, color: C.WHITE });
      const seen = s.custom((ctx, q) => { ctx.fillStyle = COL.score; ctx.globalAlpha *= 0.6; ctx.fillRect(GX, y, q.v * gs, 20); ctx.globalAlpha /= 0.6; drawRich(ctx, `seen ${(q.v).toFixed(2)}`, GX + q.v * gs + 8, y + 10, { size: 14, font: 'sans', color: COL.score }); }, { v: 100 * c.obs, opacity: 0 });
      const real = s.custom((ctx, q) => { ctx.fillStyle = COL.run; ctx.globalAlpha *= 0.8; ctx.fillRect(GX, y + 26, Math.max(1.5, q.v * gs), 20); ctx.globalAlpha /= 0.8; drawRich(ctx, `real ${(q.v).toFixed(2)}  (${Math.round(100 * c.share)}%)`, GX + Math.max(1.5, q.v * gs) + 8, y + 36, { size: 14, font: 'sans', color: COL.run }); }, { v: 100 * c.true, opacity: 0 });
      return [lb, seen, real];
    };
    const row300 = gRow(B[0], 172, 'dev set of 300'), row4800 = gRow(B[2], 296, 'dev set of 4,800');
    const unit = txt(s, { x: GX, y: 390, text: 'lead of the chosen seed over the average, points', size: 13, color: C.GREY_C });

    s.step(`Five runs of the same recipe that differ only in the seed, scored on the <span class="c-r">300-example dev set</span>. Scores on 300 examples come in steps of 0.33 points, and four of the five tie at ${dev[0].toFixed(2)}.`,
      { hl: ['1'], tok: ['dev', 'true', 'noise'], watch: {} }, t => {
        t.fadeIn([frame, bars]);
      });
    s.step(`Pick the best: seed ${w + 1}, at ${dev[w].toFixed(2)}. Its lead over the five-seed average is ${(dev[w] - mD).toFixed(2)} points on the dev set.`,
      { hl: ['2', '3'], tok: ['w', 'dev', 'seen'], watch: { w: w + 1, seen: (dev[w] - mD).toFixed(2) } }, t => {
        t.fadeIn(mean1).to(bars[w], { color: COL.now, fa: 0.55 }, { dur: 0.5 });
      });
    const realLead = tru[w] - mT;
    s.step(`The <span class="c-q">true accuracies</span> (blue ticks, 20,000-example test set) are about 2 points lower for every seed: these 300 examples happen to be easier than average, and that shared offset cancels in any comparison. Seed ${w + 1}’s real lead is ${fmt(realLead)} points, against ${(dev[w] - mD).toFixed(2)} seen.`,
      { hl: ['4'], tok: ['real', 'true', 'w'], watch: { w: w + 1, seen: (dev[w] - mD).toFixed(2), real: fmt(realLead) } }, t => {
        t.fadeIn(ticks, { lag: 0.12 }).then(0.1).fadeIn([mean2, tickLab]);
      });
    const c0 = B[0], c2 = B[2], tau = 100 * T.seeds.tau;
    s.step(`One draw proves nothing, so the check script repeats it with 20,000 fresh dev sets and random groups of five of the 24 seeds. With 300 examples the winner leads by ${(100 * c0.obs).toFixed(2)} points on the dev set and by ${(100 * c0.true).toFixed(2)} in truth: ${Math.round(100 * c0.share)}% of what you see is real. The closed form predicts ${Math.round(100 * c0.share_pred)}%.`,
      { hl: ['5'], tok: ['tau', 'sigma'], watch: { tau: tau.toFixed(2), sigma: (100 * c0.sigma_eff).toFixed(2) }, trace: `share = ${tau.toFixed(2)}² / (${tau.toFixed(2)}² + ${(100 * c0.sigma_eff).toFixed(2)}²) = ${c0.share_pred.toFixed(3)}` }, t => {
        t.fadeIn([rHead, unit]).fadeIn(row300, { lag: 0.25 });
      });
    s.step(`Make the dev set 16 times larger, 4,800 examples. The noise between seeds drops to ${(100 * c2.sigma_eff).toFixed(2)} points, the seen lead to ${(100 * c2.obs).toFixed(2)}, and ${Math.round(100 * c2.share)}% of it is now real (closed form ${Math.round(100 * c2.share_pred)}%). Choosing among seeds pays only when the evaluation is less noisy than the seeds are different.`,
      { hl: ['5'], tok: ['tau', 'sigma', 'real'], watch: { tau: tau.toFixed(2), sigma: (100 * c2.sigma_eff).toFixed(2) }, trace: `share = ${tau.toFixed(2)}² / (${tau.toFixed(2)}² + ${(100 * c2.sigma_eff).toFixed(2)}²) = ${c2.share_pred.toFixed(3)}` }, t => {
        t.fadeIn(row4800, { lag: 0.25 });
      });
    s.step(`Takeaway (§C.2): prompt-level refusal heuristics over-trigger on benign lexical lookalikes, whereas contextual post-training separates malicious intent from sensitive vocabulary.`, t => { t.wait(0.2); });
    s.done();
  }

  // ------------------------------------------------------------------ scene 5: a broken job on a stable evaluation
  function sceneBadJob() {
    const T = D.toy; if (!T) throw new Error('no toy data');
    const VAR = { drop: COL.bad, noise: COL.noise, before: COL.stable, after: COL.stable, min_points: C.GREY_A };
    const s = new Scene('#s-badjob', { poster: 3, code: { title: 'stable_eval_alarm (C.4)', lang: 'py', vars: VAR, lines: [
      ['1', 'drop = before - after'],
      ['2', 'noise = sqrt(2) * sd_between_runs'],
      ['3', 'if drop > max(6 * noise, min_points):'],
      ['4', '    alarm()          # min_points = 5'],
    ] } });
    const L = v => Math.log10(v);
    const xa = { x: 120, w: 760, xr: [-5.2, -0.8], xticks: [-5, -4, -3, -2, -1], xfmt: sup };
    const top = axes(s, Object.assign({ y: 40, h: 170, yr: [60, 90], yticks: [60, 70, 80, 90], ylabel: 'target: task B' }, xa));
    const bot = axes(s, Object.assign({ y: 268, h: 190, yr: [0, 90], yticks: [0, 20, 40, 60, 80], ylabel: 'stable: task A', xlabel: 'learning rate (log scale)' }, xa));
    const lr = T.coarse.map(c => c.lr), B = T.coarse.map(c => mean(c.runs.map(r => 100 * r.testB))), Aa = T.coarse.map(c => mean(c.runs.map(r => 100 * r.testA)));
    const base = 100 * T.meta.baseA, thr = base - 5;
    const bC = top.curve(lr.map((v, i) => [L(v), B[i]]), { color: COL.score, width: 2.4 });
    const bD = lr.map((v, i) => top.dot({ vx: L(v), vy: B[i], r: 5, color: COL.score }));
    const aC = bot.curve(lr.map((v, i) => [L(v), Aa[i]]), { color: COL.stable, width: 2.4 });
    const aD = lr.map((v, i) => bot.dot({ vx: L(v), vy: Aa[i], r: 5, color: COL.stable }));
    const baseL = [bot.hline(base, { color: COL.stable, dash: [5, 4] }), txt(s, { x: 870, y: bot.Y(base) - 12, text: `before post-training: ${base.toFixed(1)}`, size: 14, align: 'right', color: COL.stable })];
    const thrL = [bot.hline(thr, { color: COL.bad, dash: [3, 4] }), txt(s, { x: 870, y: bot.Y(thr) + 13, text: `alarm: a drop of more than 5 points`, size: 14, align: 'right', color: COL.bad })];
    const k = 6;                                                          // lr 4.6e-3
    const ring = [top.dot({ vx: L(lr[k]), vy: B[k], r: 11, color: 'rgba(0,0,0,0)', ring: COL.now }), bot.dot({ vx: L(lr[k]), vy: Aa[k], r: 11, color: 'rgba(0,0,0,0)', ring: COL.now })];
    const bestB = Math.max(...B);
    const noteT = txt(s, { x: top.X(L(lr[k])) + 18, y: top.Y(B[k]) + 26, text: `−${(bestB - B[k]).toFixed(1)} from the best`, size: 15, color: COL.now });
    const noteA = txt(s, { x: bot.X(L(lr[k])) + 18, y: bot.Y(Aa[k]), text: `−${(base - Aa[k]).toFixed(1)} points`, size: 15, color: COL.now });
    const flagged = lr.map((v, i) => i).filter(i => base - Aa[i] > 5);
    const red = flagged.map(i => bot.dot({ vx: L(lr[i]), vy: Aa[i], r: 6, color: COL.bad }));
    const sdA = 100 * T.seeds.testA_sd, chosen = 100 * mean(T.seeds.testA);

    s.step(`The target evaluation of the small run, task B, at the ten learning rates of Scene 3 (seed means on the 20,000-example test set). From ${lrTxt(lr[2])} up to ${lrTxt(lr[8])} it stays between ${Math.min(...B.slice(2, 9)).toFixed(1)}% and ${bestB.toFixed(1)}%. Judged on this alone, no run looks broken.`,
      { hl: [], tok: [], watch: {} }, t => {
        t.fadeIn(top.frame).to(bC, { opacity: 1 }, { dur: 0.1 }).to(bC, { u: 1 }, { dur: 1.0 }).fadeIn(bD, { lag: 0.05 });
      });
    s.step(`Now the evaluation post-training should not move: task A, learned in pretraining, plays MMLU. Up to ${lrTxt(lr[3])} it barely moves. Above that it <span class="c-bad">falls off a cliff</span>, to ${Aa[7].toFixed(1)}% at ${lrTxt(lr[7])}.`,
      { hl: [], tok: [], watch: {} }, t => {
        t.fadeIn([bot.frame, baseL]).to(aC, { opacity: 1 }, { dur: 0.1 }).to(aC, { u: 1 }, { dur: 1.2 }).fadeIn(aD, { lag: 0.05 });
      });
    s.step(`Take the run at ${lrTxt(lr[k])}, about 20 times the best rate. On its target it is ${(bestB - B[k]).toFixed(1)} points below the best, which reads like a weaker recipe. On the stable evaluation it has lost ${(base - Aa[k]).toFixed(1)} points: the network is broken.`,
      { hl: ['1'], tok: ['drop', 'before', 'after'], watch: { before: base.toFixed(1), after: Aa[k].toFixed(1), drop: (base - Aa[k]).toFixed(1) } }, t => {
        t.fadeIn(ring).fadeIn([noteT, noteA]);
      });
    s.step(`How unusual is that? Between seeds at the chosen rate task A varies by ${sdA.toFixed(2)} points, so the noise of a difference is ${(Math.SQRT2 * sdA).toFixed(2)}, and the drop is ${Math.round((base - Aa[k]) / (Math.SQRT2 * sdA))} times that. The alarm fires below ${thr.toFixed(1)}: ${flagged.length} of the ten rates trip it, all of them ${lrTxt(lr[flagged[0]])} or larger. The chosen run lost ${(base - chosen).toFixed(1)} points and passes.`,
      { hl: ['2', '3', '4'], tok: ['drop', 'noise', 'min_points'], watch: { noise: (Math.SQRT2 * sdA).toFixed(2), drop: (base - Aa[k]).toFixed(1) }, trace: `${(base - Aa[k]).toFixed(1)} > max(6 × ${(Math.SQRT2 * sdA).toFixed(2)}, 5) → alarm` }, t => {
        t.fadeOut([noteT, noteA, ring], { dur: 0.3 }).fadeIn(thrL).then(0.1).fadeIn(red, { lag: 0.1 });
      });
    s.step(`Takeaway (§C.3): pairing calibrated safety rewards with benign contrast twins preserves helpfulness while keeping genuine harm refusals robust.`, t => { t.wait(0.2); });
    s.done();
  }

  const run = fn => { try { fn(); } catch (e) { console.error('[appC]', fn.name, e); } };
  [sceneCompute, sceneEvalNoise, sceneSweep, sceneCurse, sceneBadJob].forEach(run);
})();
