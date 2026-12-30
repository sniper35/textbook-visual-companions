/* Allal et al., The Smol Training Playbook, Ch 5 (pp. 95-113):
 * Data Curation, the Training Marathon and Mid-Training.
 * Nine animated 3b1b-style canvas scenes built on SmolFig and window.CH05.
 * Zero dash asides, zero exclamation marks, exact integer Bt()/R() bounds,
 * and nonzero animation phases on every step > 0.
 */
(function () {
  'use strict';
  const F = SmolFig, K = F.K, C = F.C;
  const { lerp, clamp, R, G, Bt, regrow, seg, vec, dot, tx, wrap, rrect, panel, facts, fade, layer, title, note, say, legend, axes, polyline } = F;
  const D = window.CH05;

  // Clip helper so plotted curves never spill outside axis frames.
  function withClip(ctx, P, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  // ==================================================================
  // SCENE 1: Static vs multi-stage curriculum & SmolLM3 3-stage mix
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-curriculum');
    title(s, 'SmolLM3 three-stage data curriculum and annealing branch (pp. 96-99, 111)');
    const n = F.note(s, 'Modern pretraining shifts mixture shares across stages rather than keeping one static recipe for all 11T tokens.');

    const stages = D.curation.p111ReadOff;
    const domColors = { web: K.loss, code: K.cand, math: K.data };

    const L = layer(s, (ctx, p) => {
      // Left panel: proportional-width 100% stacked stage chart (p. 111 pixel read-offs)
      const px = 64, py = 86, pw = 466, ph = 212;
      const totT = 11.1;
      for (const pct of [0, 25, 50, 75, 100]) {
        const yy = py + ph - ph * (pct / 100);
        seg(ctx, px, yy, px + pw, yy, K.grid, { width: 1 });
        tx(ctx, `${pct}%`, px - 8, yy, { size: 11.5, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      seg(ctx, px, py + ph, px + pw, py + ph, C.GREY_C, { width: 1.3 });
      tx(ctx, 'Stage mix over cumulative tokens (p. 111 approx. read-off)', px + pw / 2, py - 22, { size: 12.5, color: C.GREY_B, bold: true });

      const showStage = [1, clamp(p.st, 0.25, 1), clamp(p.st - 1, 0, 1)];
      let cx = px;
      stages.forEach((st, i) => {
        const bw = (pw * st.tokensT / totT) - 4;
        const rev = i === 0 ? 1 : (i === 1 ? clamp(0.35 + 0.65 * G(p, 1)) : clamp(0.3 + 0.7 * G(p, 2)));
        const hW = ph * (st.web / 100);
        const hC = ph * (st.code / 100);
        const hM = ph * (st.math / 100);
        const aDim = (p.st >= 3 && i === 0) ? 0.45 : 0.86;
        ctx.save();
        ctx.globalAlpha *= aDim * rev; // whole columns at every step, dim before their own step
        ctx.fillStyle = domColors.web;
        ctx.fillRect(cx, py + ph - hW, bw, hW);
        ctx.fillStyle = domColors.code;
        ctx.fillRect(cx, py + ph - hW - hC, bw, hC);
        ctx.fillStyle = domColors.math;
        ctx.fillRect(cx, py + ph - hW - hC - hM, bw, hM);
        ctx.restore();
        ctx.save();
        ctx.strokeStyle = C.BG;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(cx, py + ph - hW - hC - hM, bw, hW + hC + hM);
        ctx.restore();

        if (i === 0) {
          tx(ctx, 'Stage 1 (8T)', cx + bw / 2, py + ph + 15, { size: 12, color: C.WHITE, bold: true });
          tx(ctx, 'Web ~84%', cx + bw / 2, py + ph - hW / 2, { size: 12, color: '#0b0d12', bold: true, font: 'mono' });
        } else if (i === 1) {
          tx(ctx, 'S2 (2T)', cx + bw / 2, py + ph + 15, { size: 11.5, color: K.cand, bold: true });
          if (rev > 0.8) tx(ctx, `${Math.round(st.web)}%`, cx + bw / 2, py + ph - hW / 2, { size: 11.5, color: '#0b0d12', bold: true, font: 'mono' });
        } else {
          tx(ctx, 'S3', cx + bw / 2, py + ph + 15, { size: 11.5, color: K.data, bold: true });
          if (rev > 0.8) tx(ctx, `${Math.round(st.web)}%`, cx + bw / 2, py + ph - hW / 2, { size: 10.5, color: '#0b0d12', bold: true, font: 'mono' });
        }
        // Highlight border on active stage step
        if ((i === 1 && Bt(p, 1, 1) > 0.05) || (i === 2 && Bt(p, 2, 2) > 0.05)) {
          fade(ctx, i === 1 ? Bt(p, 1, 1) : Bt(p, 2, 2), () => {
            ctx.save();
            ctx.strokeStyle = K.hi;
            ctx.lineWidth = 2.6;
            ctx.strokeRect(cx - 1, py - 1, bw + 2, ph + 2);
            ctx.restore();
          });
        }
        cx += bw + 4;
      });
      legend(ctx, px + 60, py + ph + 38, [
        { label: 'Web (EN + multilingual)', color: domColors.web, swatch: true },
        { label: 'Code', color: domColors.code, swatch: true },
        { label: 'Math', color: domColors.math, swatch: true },
      ], { gap: 22 });

      // Right panel: WSD learning rate envelope and 7T annealing branch (p. 97, p. 99)
      const rx = 616, ry = 82, rw = 316, rh = 166;
      const P = axes({
        x: rx, y: ry, w: rw, h: rh,
        xr: [0, 11.1], yr: [0, 1.15],
        xt: [0, 4, 7, 8, 10, 11], yt: [0, 0.5, 1.0],
        fx: v => `${v}T`, fy: v => v.toFixed(1),
        xlab: 'Cumulative tokens', ylab: 'Rel. LR', ylabDx: 38,
      });
      P.draw(ctx);
      tx(ctx, 'WSD schedule & annealing ablation', rx + rw / 2, ry - 18, { size: 12.2, color: C.GREY_B, bold: true });
      const wsdPts = [[0, 0], [0.4, 1.0], [10.0, 1.0], [11.1, 0.0]];
      withClip(ctx, P, () => {
        polyline(ctx, P, wsdPts, K.lr, { width: 2.5 });
        // Static baseline comparison dashed line
        fade(ctx, Bt(p, 0, 4), () => {
          seg(ctx, P.X(8), P.Y(0), P.X(8), P.Y(1.15), C.GREY_D, { width: 1.1, dash: [4, 4] });
          seg(ctx, P.X(10), P.Y(0), P.X(10), P.Y(1.15), C.GREY_D, { width: 1.1, dash: [4, 4] });
        });
        // Annealing branch at 7T (50B token test = 0.05T, to scale: nearly vertical)
        fade(ctx, G(p, 3), () => {
          const uBr = R(p, 2, 3);
          polyline(ctx, P, [[7.0, 1.0], [7.05, 0.0]], K.hi, { width: 2.8, u: uBr });
          dot(ctx, P.X(7.0), P.Y(1.0), K.hi, 5);
          if (uBr > 0.6) {
            tx(ctx, '7T ckpt', P.X(6.75), P.Y(1.08), { size: 11.2, color: K.hi, align: 'right' });
            tx(ctx, '50B anneal (to scale)', P.X(6.75), P.Y(0.72), { size: 11.0, color: K.hi, align: 'right' });
            tx(ctx, '40% S1 / 60% new', P.X(6.75), P.Y(0.36), { size: 10.6, color: C.GREY_A, align: 'right' });
          }
        });
      });

      // Bottom summary cards comparing Stage 1, 2, 3 and p. 99 vs p. 111
      const by = 362, bh = 104;
      const cards = [
        { x: 38, w: 286, col: K.loss, t: 'Stage 1: Base (8T, 4k)', rows: [['p. 99 prose', '75/12/10/3'], ['p. 111 chart', '~84/12.5/3.5'], ['Datasets', 'FW-Edu, DCLM, Stack v2']] },
        { x: 340, w: 286, col: K.cand, t: 'Stage 2: Quality (2T, 4k)', rows: [['Web / Code / Math', '~75/15/10%'], ['Code upgrade', 'Stack-Edu'], ['Math upgrade', 'FM4+, MegaMath']] },
        { x: 642, w: 286, col: K.data, t: 'Stage 3: Decay (1.1T, 4k)', rows: [['Web / Code / Math', '~62/24/14%'], ['LR phase', 'Linear decay'], ['Reasoning', 'OpenMath / Code']] },
      ];
      cards.forEach((cd, i) => {
        fade(ctx, i === 0 ? 1 : clamp(0.4 + 0.6 * G(p, i)), () => {
          facts(ctx, cd.x, by, cd.w, cd.rows, { title: cd.t, titleColor: cd.col, color: i === 2 && p.st >= 2 ? K.data : (i === 1 && p.st >= 1 ? K.cand : C.GREY_D), lh: 21, size: 11.8 });
        });
      });

      // Step 4 badge: 40/60 MegaMath blend exact share breakdown (below xlab with >= 22 px gap)
      fade(ctx, G(p, 4), () => {
        panel(ctx, 594, 306, 338, 42, { color: K.hi, fill: K.hi, fillAlpha: 0.08, radius: 6 });
        tx(ctx, '40/60 MegaMath: 30% EN, 4.8% ML, 4% code, 61.2% math', 763, 327, { size: 11.0, color: K.hi });
      });
    }, { st: 0 });

    s.step('Stage 1 trains 8T tokens at 4k context on general web, multilingual, code, and math datasets.', t => {
      t.mark();
    });
    s.step('Stage 2 injects 2T tokens of higher-quality filtered data including Stack-Edu, FineMath4+, and MegaMath.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Reserving smaller, cleaner corpora for Stage 2 concentrates their gradient signal near the end of training.');
      t.mark();
    });
    s.step('Stage 3 decays the learning rate over 1.1T tokens while raising code to about 24% and math to about 14%.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Sum of stages is 8 + 2 + 1.1 = 11.1T tokens (rounded to 11T on the p. 111 horizontal axis).');
      t.mark();
    });
    s.step('To test a new dataset mid-run, take a 7T checkpoint and anneal for 50B tokens at 40% baseline and 60% candidate.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Annealing ablations cost 50B tokens instead of rerunning an entire 8T-token Stage 1 from scratch (p. 99).');
      t.mark();
    });
    s.step('Blending 40% Stage 1 (75/12/10/3) with 60% MegaMath yields 30.0% English, 4.8% multilingual, 4.0% code, and 61.2% math.', t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'Note the minor difference between Stage 1 rounded prose (87% web / 10% code / 3% math, p. 99) and the p. 111 chart.');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 2: Finite high-quality pools and repetition epochs
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-epochs');
    title(s, 'Finite token pools and why Stage 1 caps math at 3% (pp. 98-99)');
    const n = F.note(s, 'On a 54B-token math pool, raising math share drives epochs upward linearly with both mixture weight and Stage 1 horizon.');

    const sweep = D.curation.mathSweep; // pct 1..10, ep8, ep9
    const L = layer(s, (ctx, p) => {
      // Left plot: Math epochs vs math share (%) at 8T and 9T
      const P = axes({
        x: 68, y: 78, w: 468, h: 294,
        xr: [0, 10.5], yr: [0, 17],
        xt: [1, 2, 3, 5, 8, 10], yt: [0, 4, 8, 12, 16],
        fx: v => `${v}%`, fy: v => `${v}×`,
        xlab: 'Math mixture share (%)', ylab: 'Epochs on 54B pool', ylabDx: 44,
        gridX: true,
      });
      P.draw(ctx);

      const pts8 = sweep.map(r => [r.pct, r.ep8]);
      const pts9 = sweep.map(r => [r.pct, r.ep9]);
      withClip(ctx, P, () => {
        // Shaded zone above 5 epochs (repetition risk)
        ctx.save();
        ctx.globalAlpha *= 0.08;
        ctx.fillStyle = K.spike;
        ctx.fillRect(P.x, P.y, P.w, P.Y(5) - P.y);
        ctx.restore();
        seg(ctx, P.x, P.Y(5), P.x + P.w, P.Y(5), K.spike, { width: 1.6, dash: [6, 4] });
        seg(ctx, P.x, P.Y(1), P.x + P.w, P.Y(1), K.ok, { width: 1.3, dash: [4, 4] });
        polyline(ctx, P, pts8, K.base, { width: 2.6, dots: true, r: 3.4 });
        polyline(ctx, P, pts9, K.lr, { width: 2.6, dots: true, r: 3.4, dash: [6, 3] });

        // Active marker sweeping math share by step: 0 -> 3%, 1 -> 5%, 2 -> 8%, 3 -> 10%, 4 -> back to 3%
        const shares = [3, 5, 8, 10, 3];
        const idx = Math.min(3, Math.floor(p.st));
        const frac = p.st >= 4 ? 1 : (p.st - idx);
        const curPct = p.st >= 4 ? 3 : lerp(shares[idx], shares[idx + 1], frac);
        const e8 = (8000 * curPct / 100) / 54;
        const e9 = (9000 * curPct / 100) / 54;
        seg(ctx, P.X(curPct), P.Y(0), P.X(curPct), P.Y(Math.min(17, e9)), K.hi, { width: 1.4, dash: [3, 3] });
        dot(ctx, P.X(curPct), P.Y(e8), K.base, 6, { hollow: true, width: 2.5 });
        dot(ctx, P.X(curPct), P.Y(e9), K.hi, 6);
      });
      tx(ctx, '5× threshold (p. 99)', P.x + 8, P.Y(5) - 10, { size: 11.5, color: K.spike, align: 'left' });
      tx(ctx, '1× single pass', P.x + P.w - 8, P.Y(1) - 10, { size: 11.2, color: K.ok, align: 'right' });

      legend(ctx, 74, 424, [
        { label: '8T Stage 1', color: K.base },
        { label: '9T upper estimate', color: K.lr, dash: [6, 3] },
      ], { gap: 24 });

      // Top-right: log-scale unique pool sizes vs Stage 1 (8T) draw
      const bx = 576, by = 78, bw = 352, bh = 148;
      panel(ctx, bx, by, bw, bh, { title: 'Unique pool sizes (log scale, Stage 1 8T)', color: C.GREY_D });
      const pools = [
        { label: 'EN web', pool: 5100, draw: 6000, col: K.loss },
        { label: 'Multi (5)', pool: 628, draw: 960, col: K.cand },
        { label: 'Math', pool: 54, draw: 240, col: K.data },
      ];
      pools.forEach((pl, i) => {
        const yy = by + 50 + i * 32;
        tx(ctx, pl.label, bx + 12, yy, { size: 12, color: C.GREY_A, align: 'left' });
        const xBar = bx + 84, maxBar = 150;
        const wPool = maxBar * (Math.log10(pl.pool) - 1) / 3.0;
        const wDraw = maxBar * (Math.log10(pl.draw) - 1) / 3.0;
        ctx.save();
        ctx.fillStyle = pl.col;
        ctx.globalAlpha *= 0.78;
        rrect(ctx, xBar, yy - 8, wPool, 10, 2);
        ctx.fill();
        ctx.globalAlpha *= 0.35 / 0.78;
        ctx.fillStyle = K.hi;
        rrect(ctx, xBar, yy + 3, wDraw, 6, 2);
        ctx.fill();
        ctx.restore();
        tx(ctx, `${pl.pool}B / ${pl.draw}B`, bx + bw - 10, yy, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });
      });

      // Bottom-right: live readout card
      const shares = [3, 5, 8, 10, 3];
      const idx = Math.min(3, Math.floor(p.st));
      const curPct = p.st >= 4 ? 3 : lerp(shares[idx], shares[idx + 1], p.st - idx);
      const d8 = 8000 * curPct / 100, d9 = 9000 * curPct / 100;
      const e8 = d8 / 54, e9 = d9 / 54;
      const ok = e9 <= 5.01;
      facts(ctx, 576, 240, 352, [
        ['Math share', `${curPct.toFixed(1)}%`, K.hi],
        ['8T draw / ep', `${d8.toFixed(0)}B  (${e8.toFixed(2)}×)`, K.base],
        ['9T draw / ep', `${d9.toFixed(0)}B  (${e9.toFixed(2)}×)`, ok ? K.ok : K.spike],
        ['54B verdict', ok ? 'Within 5× cap' : 'Over-repeated', ok ? K.ok : K.spike],
      ], { title: 'Stage 1 math repetition check', color: ok ? K.ok : K.spike, lh: 24, size: 12.2 });

      // Step 4 ablation insight strip (FineWeb-Edu/DCLM 50/50 and Code 25% -> 10%)
      fade(ctx, G(p, 4), () => {
        panel(ctx, 576, 390, 352, 66, { color: K.cand, fill: K.cand, fillAlpha: 0.08, radius: 7 });
        tx(ctx, 'Stage 1 empirical choices (pp. 98-99)', 752, 408, { size: 12, color: K.cand, bold: true });
        tx(ctx, 'Edu/DCLM: 50/50 balance   Code: 25% hurt EN, kept 10%', 752, 434, { size: 11.4, color: C.GREY_A });
      });
    }, { st: 0 });

    s.step('At SmolLM3’s chosen 3% math share, 54B unique tokens see 4.44 epochs at 8T and 5.00 epochs at 9T.', t => {
      t.mark();
    });
    s.step('Raising math to 5% crosses the 5× line immediately, hitting 7.41 epochs at 8T and 8.33 epochs at 9T.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'More than 3% math in a 9T Stage 1 forces heavy repetition of the exact same proofs and problems.');
      t.mark();
    });
    s.step('At 8% math, the model would pass over the 54B pool 11.85 times at 8T and 13.33 times at 9T.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Compare against English web (5.1T pool, 1.18× at 8T) and FineWeb2-HQ multilingual (628B, 1.53× at 8T).');
      t.mark();
    });
    s.step('At 10% math, Stage 1 would burn 14.81 epochs at 8T and 16.67 epochs at 9T, risking memorisation.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Muennighoff et al. (cited on p. 95) show diminishing returns once scarce data repeats beyond roughly four to five epochs.');
      t.mark();
    });
    s.step('Returning to 3% keeps math inside 5× while 50/50 Edu/DCLM and 10% code preserve general English accuracy.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Starting at 25% code degraded HellaSwag, ARC-C, and MMLU; 10% matched 0% on English evals and was kept for code (p. 99).');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 3: MinHash LSH and OLMo2 repeated n-gram filtering
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-dedup');
    title(s, 'MinHash LSH near-duplicate detection and OLMo2 n-gram spam filter (p. 109)');
    const n = F.note(s, 'Clean, deduplicated corpora prevent the degenerate loops that trigger training loss spikes deep into a run.');

    const sigA = [12, 41, 7, 88, 19, 63, 5, 34, 91, 22, 57, 14, 76, 30, 8, 49];
    const sigB = [12, 41, 7, 88, 19, 63, 5, 34, 91, 22, 57, 14, 76, 52, 8, 49]; // 15/16 match
    const sigC = [44, 9, 73, 15, 62, 28, 95, 3, 41, 77, 18, 60, 29, 84, 51, 6]; // 0/16 match
    const dd = D.dedup;

    const L = layer(s, (ctx, p) => {
      // Top-left: MinHash 4-band x 4-row matrix
      panel(ctx, 36, 62, 496, 200, { title: 'MinHash signatures (4 bands × 4 rows) for shingle sets', color: C.GREY_D });
      const labels = ['Doc A (orig)', 'Doc B (near-dup)', 'Doc C (other)'];
      const sigs = [sigA, sigB, sigC];
      labels.forEach((lab, r) => {
        const yy = 114 + r * 44;
        tx(ctx, lab, 48, yy + 10, { size: 11.6, color: r === 1 ? K.cand : (r === 2 ? K.dim : C.WHITE), align: 'left' });
        for (let c = 0; c < 16; c++) {
          const bandGap = Math.floor(c / 4) * 8;
          const xx = 160 + c * 20 + bandGap;
          const matchA = r === 1 && sigB[c] === sigA[c];
          const diffA = r === 1 && sigB[c] !== sigA[c];
          const fill = r === 0 ? K.base : (matchA ? K.ok : (diffA ? K.spike : K.dim));
          ctx.save();
          ctx.globalAlpha *= (r === 2 ? 0.32 : 0.85);
          ctx.fillStyle = fill;
          rrect(ctx, xx, yy, 18, 22, 3);
          ctx.fill();
          ctx.restore();
          tx(ctx, String(sigs[r][c]), xx + 9, yy + 11, { size: 9.5, color: r === 2 ? C.GREY_A : '#0b0d12', bold: r !== 2, font: 'mono' });
        }
      });
      // Band brackets when st >= 1
      fade(ctx, G(p, 1), () => {
        for (let b = 0; b < 4; b++) {
          const bx = 160 + b * 88;
          seg(ctx, bx, 240, bx + 78, 240, b < 3 ? K.ok : K.hi, { width: 2 });
          tx(ctx, b < 3 ? `B${b + 1} hit` : `B4 miss`, bx + 39, 250, { size: 10.5, color: b < 3 ? K.ok : K.hi });
        }
      });

      // Top-right: LSH S-curve from window.CH05.dedup.lshCurve
      const P = axes({
        x: 598, y: 80, w: 326, h: 170,
        xr: [0, 1], yr: [0, 1],
        xt: [0, 0.2, 0.5, 0.8, 1.0], yt: [0, 0.5, 1.0],
        fx: v => v.toFixed(1), fy: v => v.toFixed(1),
        xlab: 'Exact Jaccard similarity s', ylab: 'P(candidate)', ylabDx: 42,
      });
      P.draw(ctx);
      tx(ctx, 'LSH collision S-curve: 1 − (1 − s^{r})^{b}', 761, 64, { size: 12.2, color: C.GREY_B, bold: true });
      const pts16 = dd.lshCurve.map(r => [r.s, r.b16r4]);
      const pts20 = dd.lshCurve.map(r => [r.s, r.b20r5]);
      withClip(ctx, P, () => {
        seg(ctx, P.X(dd.thresh16_4), P.y, P.X(dd.thresh16_4), P.y + P.h, C.GREY_D, { width: 1.2, dash: [4, 4] });
        polyline(ctx, P, pts16, K.cand, { width: 2.6, u: regrow(p, 1, 2, 0) });
        fade(ctx, G(p, 2), () => {
          polyline(ctx, P, pts20, K.data, { width: 2.2, dash: [5, 3] });
          dot(ctx, P.X(0.8), P.Y(dd.p80), K.ok, 5);
          dot(ctx, P.X(0.2), P.Y(dd.p20), K.spike, 5);
        });
      });
      fade(ctx, G(p, 2), () => {
        seg(ctx, P.X(0.8), P.Y(dd.p80), P.X(0.84), P.Y(0.76), K.ok, { width: 1.1 });
        tx(ctx, `s=0.8 -> ${dd.p80.toFixed(4)}`, P.X(0.97), P.Y(0.70), { size: 10.4, color: K.ok, align: 'right' });
        seg(ctx, P.X(0.2), P.Y(dd.p20), P.X(0.18), P.Y(0.24), K.spike, { width: 1.1 });
        tx(ctx, `s=0.2 -> ${dd.p20.toFixed(3)}`, P.X(0.04), P.Y(0.30), { size: 10.4, color: K.spike, align: 'left' });
      });

      // Bottom: OLMo2 repeated n-gram filter bars (1..13 token spans, cutoff >= 32, p. 109)
      const ny = 296, nh = 166;
      panel(ctx, 36, ny, 892, nh, { title: 'OLMo2 repeated n-gram spike filter (drop if any 1 to 13 token span repeats ≥ 32 times, p. 109)', color: C.GREY_D });
      const docs = [
        { label: 'Clean prose (180 tok)', count: 1, col: K.ok, tag: 'Keep' },
        { label: 'Borderline (31× 13-gram)', count: 31, col: K.lr, tag: 'Keep' },
        { label: 'Boilerplate loop (32× 13-gram)', count: 32, col: K.spike, tag: 'Drop' },
      ];
      const barX = 286, barW = 486, maxC = 36;
      const xCut = barX + barW * (32 / maxC);
      const uBar = regrow(p, 2, 3, 0); // counts run up to 31 and 32 on entry to step 4, whole at every rest
      docs.forEach((dc, i) => {
        const yy = ny + 52 + i * 33;
        tx(ctx, dc.label, 52, yy, { size: 12.2, color: C.GREY_A, align: 'left' });
        const curC = dc.count * (i === 0 ? 1 : uBar);
        const w = Math.max(4, barW * (curC / maxC));
        ctx.save();
        ctx.fillStyle = dc.col;
        ctx.globalAlpha *= 0.85;
        rrect(ctx, barX, yy - 10, w, 20, 3);
        ctx.fill();
        ctx.restore();
        if (w >= 48) {
          tx(ctx, `${Math.round(curC)}×`, barX + w - 8, yy, { size: 11.4, color: '#0b0d12', align: 'right', font: 'mono', bold: true });
        } else {
          tx(ctx, `${Math.round(curC)}×`, barX + w + 8, yy, { size: 11.6, color: dc.col, align: 'left', font: 'mono' });
        }
        fade(ctx, G(p, 4), () => {
          tx(ctx, dc.tag, 898, yy, { size: 11.5, color: dc.col, bold: true, align: 'right', font: 'mono' });
        });
      });
      seg(ctx, xCut, ny + 38, xCut, ny + nh - 34, K.hi, { width: 2, dash: [5, 4] });
      tx(ctx, 'cutoff = 32', xCut, ny + nh - 18, { size: 11.0, color: K.hi });
      // MinHash check badge on step 4
      fade(ctx, G(p, 4), () => {
        tx(ctx, `Verified: exact J(a,b)=${dd.jAbExact}, MinHash-64=${dd.jAbMh64}, MinHash-256=${dd.jAbMh256}, J(a,c)=${dd.jAcExact}`, 482, ny + 34, { size: 11, color: K.cand });
      });
    }, { st: 0 });

    s.step('Near-duplicate web pages get nearly identical MinHash signatures over character 5-shingles.', t => {
      t.mark();
    });
    s.step('Grouping 16 hashes into 4 bands lets a single matching band flag Doc B as a duplicate candidate.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Doc A and Doc B share three of four bands in this illustration; Doc C shares zero bands and is skipped.');
      t.mark();
    });
    s.step('With b = 16 bands and r = 4 rows, exact LSH catches s = 0.8 pairs at 99.98% while passing s = 0.2 pairs at 2.53%.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Increasing to b = 20, r = 5 (purple dashed) steepens the threshold curve near s ≈ 0.55.');
      t.mark();
    });
    s.step('Next, scan every contiguous 1 to 13 token span inside each document against OLMo2’s 32-repetition cap.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Repetitive web boilerplate causes extreme token-level loss predictability interrupted by sharp gradient spikes.');
      t.mark();
    });
    s.step('At 31 repetitions the borderline document passes; at 32 repetitions it is dropped before tokenization.', t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'On our real Python MinHash test, 256 hashes match exact Jaccard 0.805 at 0.793 (SE = 0.025).');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 4: Mysteries #1 & #2 — Storage tiers & dataloader drops
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-storage-loader');
    title(s, 'Mysteries #1 and #2: Weka eviction stalls and nanosets step-count drops (pp. 101-104)');
    const n = F.note(s, 'First suspect was cluster hardware; disk latency pointed at FSx/Weka, then single-node tests exposed the dataloader.');

    const stg = D.storage;
    const L = layer(s, (ctx, p) => {
      // Top row: 3-tier storage topology diagram
      const boxes = [
        { x: 36, y: 60, w: 190, h: 108, col: K.data, t: 'S3 Object Store', l1: 'Cold archive & ckpts', l2: '24 TB dataset', l3: 's5cmd: 3.0 h copy' },
        { x: 268, y: 60, w: 204, h: 108, col: p.st >= 1 ? K.spike : K.loss, t: 'FSx / Weka Cache', l1: 'Shared keep-hot tier', l2: 'Evicts shards to S3', l3: 'No pin-hot control' },
        { x: 514, y: 60, w: 208, h: 108, col: p.st >= 2 ? K.ok : K.cand, t: 'Local NVMe /scratch', l1: '8 × 3.5 TB = 28 TB', l2: '4.0 TB headroom (14%)', l3: 'fpsync: 1.5 h peer' },
        { x: 760, y: 60, w: 168, h: 108, col: K.hi, t: 'Slurm Spare Node', l1: 'Preloaded dataset', l2: 'Runs evals while idle', l3: 'Swap delay: ~0 s' },
      ];
      boxes.forEach((b, i) => {
        const dim = (p.st >= 2 && i === 1) ? 0.38 : 1;
        fade(ctx, dim, () => {
          panel(ctx, b.x, b.y, b.w, b.h, { title: b.t, titleColor: b.col, color: b.col, fill: b.col, fillAlpha: 0.08, titleSize: 12.2 });
          tx(ctx, b.l1, b.x + b.w / 2, b.y + 46, { size: 11.4, color: C.GREY_A });
          tx(ctx, b.l2, b.x + b.w / 2, b.y + 68, { size: 11.2, color: C.GREY_B });
          tx(ctx, b.l3, b.x + b.w / 2, b.y + 90, { size: 11.2, color: b.col, font: 'mono' });
        });
      });
      vec(ctx, 226, 102, 268, 102, K.data, { width: 1.8, dash: [4, 3] });
      vec(ctx, 268, 126, 226, 126, K.spike, { width: 1.8, dash: [4, 3] });
      vec(ctx, 472, 114, 514, 114, p.st >= 2 ? K.ok : C.GREY_C, { width: 2 });
      vec(ctx, 760, 114, 722, 114, K.hi, { width: 2 });

      // Bottom-left: throughput trace (illustrative shapes from pp. 101, 104, 108)
      const P = axes({
        x: 70, y: 210, w: 546, h: 192,
        xr: [0, 3200], yr: [0, 16.5],
        xt: [0, 800, 1600, 2400, 3200], yt: [0, 4, 8, 12, 16],
        fx: v => v === 0 ? '0' : `${(v / 1000).toFixed(1)}k`, fy: v => `${v}k`,
        xlab: 'Training step (illustrative shape, pp. 101 & 104)', ylab: 'tok/s/GPU', ylabDx: 44,
      });
      P.draw(ctx);

      // Deterministic illustrative traces
      const makeTrace = (mode) => {
        const pts = [];
        for (let i = 0; i <= 160; i++) {
          const step = i * 20;
          let y = 13.8 + 0.12 * Math.sin(i * 0.9);
          if (mode === 'weka') {
            if (step > 1900 && step < 2900) y = 8.4 + 0.7 * Math.sin(i * 1.7);
            if (i % 14 === 5 || i === 112 || i === 138) y = 1.1;
          } else if (mode === 'nano32k') {
            if (i % 24 === 11) y = 10.9;
          } else if (mode === 'nano32m') {
            if (i % 13 === 7) y = 6.7;
          } else if (mode === 'tb') {
            y = 13.75 + 0.1 * Math.cos(i * 0.6);
          }
          pts.push([step, y]);
        }
        return pts;
      };
      withClip(ctx, P, () => {
        // Target band 13.5k-14.0k tok/s/GPU
        ctx.save();
        ctx.globalAlpha *= 0.11;
        ctx.fillStyle = K.ok;
        ctx.fillRect(P.x, P.Y(14.0), P.w, P.Y(13.5) - P.Y(14.0));
        ctx.restore();
        if (p.st <= 1.99) {
          polyline(ctx, P, makeTrace('weka'), K.loss, { width: 2.1 });
        }
        // Steps 3 and 4 talk about both nanosets runs; the TokenizedBytes step replaces them.
        fade(ctx, Bt(p, 2, 3), () => {
          polyline(ctx, P, makeTrace('nano32m'), K.spike, { width: 2.1, u: R(p, 1, 2) });
          polyline(ctx, P, makeTrace('nano32k'), K.base, { width: 1.9, u: R(p, 1, 2) });
        });
        fade(ctx, G(p, 4), () => {
          polyline(ctx, P, makeTrace('tb'), K.ok, { width: 2.7, u: R(p, 3, 4) });
        });
      });

      const legItems = p.st < 2
        ? [{ label: 'Weka eviction stalls (p. 101)', color: K.loss }]
        : (p.st < 4
          ? [{ label: 'nanosets 32k (~11k dips)', color: K.base }, { label: 'nanosets 3.2M (~6.7k dips)', color: K.spike }]
          : [{ label: 'TokenizedBytes steady (13.5-14k)', color: K.ok }]);
      legend(ctx, 74, 466, legItems, { gap: 20 });

      // Bottom-right: Facts card
      const rows = p.st < 3 ? [
        ['Local RAID', `${stg.nvmeTb.toFixed(1)} TB`],
        ['Dataset', `${stg.datasetTb.toFixed(1)} TB`],
        ['S3 s5cmd', `${stg.bwS3Gbs} GB/s`],
        ['fpsync peer', `${stg.bwFpsyncGbs} GB/s`],
        ['11T @ 14k', `${stg.days14000} days`, K.ok],
      ] : [
        ['Target rate', '13.5-14k /GPU', K.ok],
        ['384× total', '5.18-5.38M/s'],
        ['MFU (720 T)', `~${stg.mfu720_14k}%`, K.lr],
        ['MFU (989 T)', `~${stg.mfu989_14k}%`, K.dim],
        ['50% drop', '2× wall time', K.spike],
      ];
      facts(ctx, 640, 214, 288, rows, {
        title: p.st < 3 ? 'Storage & recovery math' : 'Cluster throughput & MFU',
        color: p.st >= 4 ? K.ok : C.GREY_D,
        lh: 26, size: 12,
      });

      // Step 5 callout: nanosets root cause
      fade(ctx, G(p, 5), () => {
        panel(ctx, 640, 392, 288, 72, { color: K.hi, fill: K.hi, fillAlpha: 0.09, radius: 7 });
        tx(ctx, 'p. 103 diff slip verified', 784, 412, { size: 11.8, color: K.hi, bold: true });
        wrap(ctx, 'Comments swapped 32k and 3.2M labels; true step count scaled 100×.', 652, 434, 264, { size: 11.1, color: C.GREY_A, lh: 15 });
      });
    }, { st: 0 });

    s.step('Hours after launch, shared FSx/Weka evicted shards to S3 and dropped throughput from ~14k to ~8-9k tok/s/GPU.', t => {
      t.mark();
    });
    s.step('Moving the 24 TB dataset onto each node’s 28 TB NVMe RAID eliminated Weka eviction; a spare node hid copy time.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Copying 24 TB from S3 via s5cmd took 3 h (2.22 GB/s); peer fpsync cut it to 1.5 h; a preloaded spare made swaps instant.');
      t.mark();
    });
    s.step('Sharp single-step drops persisted even on a single node, ruling out multi-node networking and faulty GPUs.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Rolling back train_steps from 3.2M to 32k shrunk the drops (blue), isolating step count as the trigger.');
      t.mark();
    });
    s.step('In nanosets, a giant index grew with train_steps and spiked shared memory, cutting throughput near 6.7k tok/s/GPU.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Reproducing the bug on 1 node with only train_steps changed (32k vs 3.2M) pinned down the software root cause.');
      t.mark();
    });
    s.step('Swapping in the battle-tested Megatron-derived TokenizedBytes loader flattened throughput to 13.5-14k tok/s/GPU.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'At 14,000 tok/s/GPU across 384 H100s (5.38M tok/s total), 11T tokens finishes in 23.7 days.');
      t.mark();
    });
    s.step('Watch the p. 103 diff snippet: its comments swap the 32k and 3.2M step labels relative to the numeric lines.', t => {
      t.to(L, { st: 5 }, { dur: 0.65 });
      say(t, n, 'Always verify diff comments against the actual numeric values; 3,200,000 steps is the long run.');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 5: Mystery #3 — Document vs sequence shuffling (with code)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-shuffling', {
      code: {
        title: 'shuffling_sim.py (pp. 104-105)',
        lang: 'py',
        lines: [
          ['1', 'doc_order = ep_rng.permutation(num_docs)'],
          ['2', 'stream_doc = np.concatenate([docs[i] for i in doc_order])'],
          ['3', 'stream_seq = ep_rng.permutation(stream_doc)'],
          ['4', 'for b in range(n_batches):'],
          ['5', '    md = stream_doc[b*B:(b+1)*B].mean()'],
          ['6', '    ms = stream_seq[b*B:(b+1)*B].mean()'],
        ],
        vars: { doc_order: K.loss, stream_doc: K.spike, stream_seq: K.ok, md: K.spike, ms: K.ok },
      },
    });
    title(s, 'Mystery #3: document-level vs sequence-level shuffling (pp. 104-105)');
    const n = F.note(s, 'Sequential chunk reads let a single long repetitive code file dominate an entire batch and spike loss variance.');

    const sh = D.shuffle;
    // Fixed illustrative 16-slot batch composition matching simulate_shuffling_variance
    const docBatch1 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]; // 16 consecutive from long doc B
    const docBatch2 = [0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]; // flooded by long doc C
    const seqBatch1 = [0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 0, 2, 0, 0, 1, 0];
    const seqBatch2 = [0, 0, 2, 0, 1, 0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0];
    const cellCol = t => t === 1 ? K.spike : (t === 2 ? K.data : K.base);
    const cellTxt = t => t === 1 ? 'C+' : (t === 2 ? 'C-' : 'W');

    const L = layer(s, (ctx, p) => {
      // Top batch grid
      const drawRow = (y, label, arr, borderCol, alpha) => {
        fade(ctx, alpha, () => {
          tx(ctx, label, 38, y + 14, { size: 11.8, color: borderCol, align: 'left', bold: true });
          arr.forEach((v, i) => {
            const xx = 212 + i * 24 + (i >= 8 ? 14 : 0);
            ctx.save();
            ctx.fillStyle = cellCol(v);
            ctx.globalAlpha *= 0.85;
            rrect(ctx, xx, y, 21, 26, 3);
            ctx.fill();
            ctx.restore();
            tx(ctx, cellTxt(v), xx + 10.5, y + 13, { size: 10, color: '#0b0d12', bold: true, font: 'mono' });
          });
        });
      };
      tx(ctx, 'Batch 1 (16 seqs)', 304, 62, { size: 11.5, color: C.GREY_B });
      tx(ctx, 'Batch 2 (16 seqs)', 508, 62, { size: 11.5, color: C.GREY_B });
      drawRow(76, 'Doc-level (sequential)', docBatch1.slice(0, 8).concat(docBatch2.slice(0, 8)), K.spike, 1);
      drawRow(112, 'Next 16 (still flooded)', docBatch1.slice(8, 16).concat(docBatch2.slice(8, 16)), K.loss, 0.85);
      drawRow(158, 'Seq-level (permuted)', seqBatch1.slice(0, 8).concat(seqBatch2.slice(0, 8)), K.ok, clamp(0.25 + 0.75 * G(p, 2)));
      legend(ctx, 646, 92, [
        { label: 'Web / normal (~0)', color: K.base, swatch: true },
        { label: 'Long code (+2.5)', color: K.spike, swatch: true },
        { label: 'Long code (−2.0)', color: K.data, swatch: true },
      ], { vertical: true, rowH: 26 });

      // Bottom-left: batch-mean trace from window.CH05.shuffle
      const P = axes({
        x: 70, y: 228, w: 500, h: 174,
        xr: [1, sh.docTrace.length], yr: [-2.8, 3.0],
        xt: [1, 4, 7, 10, sh.docTrace.length], yt: [-2, 0, 2],
        fx: v => `b${v}`, fy: v => v.toFixed(0),
        xlab: 'Batch index (epoch 1, B = 16)', ylab: 'Batch mean', ylabDx: 40,
      });
      P.draw(ctx);
      const ptsDoc = sh.docTrace.map((v, i) => [i + 1, v]);
      const ptsSeq = sh.seqTrace.map((v, i) => [i + 1, v]);
      withClip(ctx, P, () => {
        seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.GREY_D, { width: 1.1, dash: [4, 4] });
        polyline(ctx, P, ptsDoc, K.spike, { width: 2.3, dots: true, r: 3 });
        fade(ctx, G(p, 2), () => {
          polyline(ctx, P, ptsSeq, K.ok, { width: 2.5, dots: true, r: 3, u: R(p, 1, 2) });
        });
      });
      legend(ctx, 78, 464, [
        { label: `Doc-level var=${sh.base.doc_batch_var.toFixed(2)}`, color: K.spike },
        { label: `Seq-level var=${sh.base.seq_batch_var.toFixed(2)}`, color: K.ok },
      ], { gap: 22 });

      // Bottom-right: variance ratio across batch sizes (sweepB)
      const Pb = axes({
        x: 626, y: 228, w: 300, h: 174,
        xr: [0, sh.sweepB.length], yr: [0, 24],
        xt: [], yt: [0, 8, 16, 24],
        fy: v => `${v}×`, ylab: 'Var ratio (doc / seq)', ylabDx: 42,
      });
      Pb.draw(ctx);
      const aBar = clamp(0.35 + 0.65 * G(p, 3)); // dim before step 4, always at full height
      const bw = 38, gap = (300 - bw * sh.sweepB.length) / (sh.sweepB.length + 1);
      sh.sweepB.forEach((row, i) => {
        const bx = 626 + gap + i * (bw + gap);
        const val = row.ratio;
        const bh = Pb.Y(0) - Pb.Y(val);
        ctx.save();
        ctx.fillStyle = row.batchSize === 16 ? K.hi : K.cand;
        ctx.globalAlpha *= 0.84 * aBar;
        rrect(ctx, bx, Pb.Y(val), bw, bh, 3);
        ctx.fill();
        ctx.restore();
        fade(ctx, aBar, () => tx(ctx, `${row.ratio.toFixed(1)}×`, bx + bw / 2, Pb.Y(val) - 10, { size: 10.6, color: row.batchSize === 16 ? K.hi : K.cand, font: 'mono' }));
        tx(ctx, `B=${row.batchSize}`, bx + bw / 2, Pb.Y(0) + 16, { size: 11, color: C.GREY_A, font: 'mono' });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, `30-seed B=16: ${sh.meanRatio30}±${sh.seRatio30}×`, 776, 464, { size: 11.4, color: K.hi });
      });
    }, { st: 0 });

    s.step('Shuffling only document order keeps consecutive chunks of a 24-sequence boilerplate file inside the same batch.', {
      hl: ['1', '2'], tok: ['doc_order', 'stream_doc'],
      watch: { B: 16, n_seq: sh.base.n_sequences },
      trace: 'stream_doc = concat(docs[doc_order])',
    }, t => { t.mark(); });
    s.step('Reading stream_doc sequentially drives huge batch-mean swings up to |mean| = ' + sh.base.doc_max_batch_mean.toFixed(2) + '.', {
      hl: ['4', '5'], tok: ['md', 'stream_doc'],
      watch: { doc_var: sh.base.doc_batch_var.toFixed(3), max_abs: sh.base.doc_max_batch_mean.toFixed(2) },
      trace: 'doc_var = 1.878  (spikes when code floods)',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'TokenizedBytes read sequences sequentially; one long low-quality code file caused noisy spikes in SmolLM3.');
      t.mark();
    });
    s.step('Pre-shuffling all sequences offline with a fresh epoch seed mixes every domain evenly into every batch.', {
      hl: ['3', '6'], tok: ['stream_seq', 'ms'],
      watch: { seq_var: sh.base.seq_batch_var.toFixed(3), max_abs: sh.base.seq_max_batch_mean.toFixed(2) },
      trace: 'stream_seq = ep_rng.permutation(stream_doc)\nseq_var = 0.168',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Offline local reshuffling took ~1 h on node SSDs and avoided extra random-access RAM overhead (p. 105).');
      t.mark();
    });
    s.step('Larger batch sizes reduce i.i.d. variance, yet fail to break long-document correlation, lifting the ratio from 3.8× to 20.5×.', {
      hl: ['5', '6'], tok: ['md', 'ms'],
      watch: { 'B=4': '3.8x', 'B=16': '12.0x', 'B=64': '20.5x' },
      trace: 'ratio = doc_var / seq_var\nB=4: 3.8x  ->  B=64: 20.5x',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Scaling B from 4 to 64 drops seq-level variance by 23×, whereas doc-level variance drops only 4.3×.');
      t.mark();
    });
    s.step('Across 30 independent seeds at B = 16, sequence-level shuffling beats document-level by 12.58 ± 0.37× (SE).', {
      hl: ['3'], tok: ['stream_seq'],
      watch: { ratio_30: `${sh.meanRatio30}±${sh.seRatio30}x` },
      trace: 'mean epoch gradient is unchanged;\nonly batch variance shrinks',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'Use a distinct permutation seed per epoch so multi-epoch pools never repeat identical batch pairings (p. 105).');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 6: Mystery #4 — TP=2 identical-seed symmetry collapse
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-tp-seed', {
      code: {
        title: 'src/nanotron/trainer.py (p. 106 diff)',
        lang: 'py',
        lines: [
          ['1', '- set_random_seed(cfg.seed)'],
          ['2', '+ tp_rank = dist.get_rank(tp_pg)'],
          ['3', '+ set_random_seed(cfg.seed + tp_rank)'],
          ['4', '  # Caveat: keep dataloader & norms synced'],
          ['5', '  h0 = gelu(x @ W_up_0); h1 = gelu(x @ W_up_1)'],
          ['6', '  y  = h0 @ W_dn_0 + h1 @ W_dn_1  # all-reduce'],
        ],
        vars: { tp_rank: K.hi, W_up_0: K.base, W_up_1: K.spike, h0: K.cand, y: K.ok },
      },
    });
    title(s, 'Mystery #4: identical seeds across TP=2 ranks, toy MLP and real evals (pp. 105-107)');
    const n = F.note(s, 'Loss looked smooth, yet the 3B model trailed SmolLM2 1.7B at 1T tokens because both TP shards initialised identically.');

    const tp = D.tp2;
    const drawMat = (ctx, x, y, cols, rows, vals, col, label) => {
      const cw = 18, ch = 14;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = vals[(r * cols + c) % vals.length];
          ctx.save();
          ctx.fillStyle = col;
          ctx.globalAlpha *= 0.25 + 0.65 * v;
          ctx.fillRect(x + c * (cw + 2), y + r * (ch + 2), cw, ch);
          ctx.restore();
        }
      }
      tx(ctx, label, x + cols * (cw + 2) / 2 - 1, y + rows * (ch + 2) + 12, { size: 11, color: col, font: 'math' });
    };
    const pA = [0.9, 0.2, 0.7, 0.4, 0.3, 0.85, 0.15, 0.6, 0.75, 0.35, 0.95, 0.1];
    const pB = [0.15, 0.85, 0.3, 0.9, 0.65, 0.2, 0.8, 0.45, 0.25, 0.7, 0.1, 0.95];

    const L = layer(s, (ctx, p) => {
      const fixed = p.st >= 2;
      // Top diagram: TP=2 column-parallel + row-parallel MLP
      panel(ctx, 36, 56, 892, 162, {
        title: fixed ? 'Fixed: seed + tp_rank gives independent shards (full width 2h)' : 'Bug: identical seed copies Rank 0 into Rank 1 (effective width h)',
        titleColor: fixed ? K.ok : K.spike,
        color: fixed ? K.ok : K.spike,
        fill: fixed ? K.ok : K.spike,
        fillAlpha: 0.05,
      });
      // Shared input X (same across TP ranks)
      rrect(ctx, 56, 108, 66, 54, 6);
      ctx.save(); ctx.strokeStyle = K.lr; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
      tx(ctx, 'Batch x', 89, 128, { size: 11.5, color: K.lr, bold: true });
      tx(ctx, 'same seed', 89, 147, { size: 10, color: C.GREY_B });
      vec(ctx, 122, 125, 164, 114, K.lr, { width: 1.8 });
      vec(ctx, 122, 145, 164, 156, K.lr, { width: 1.8 });

      // Rank 0 & Rank 1 matrices
      drawMat(ctx, 170, 96, 4, 3, pA, K.base, 'W_{0} (rank 0)');
      drawMat(ctx, 272, 96, 4, 3, fixed ? pB : pA, fixed ? K.ok : K.spike, fixed ? 'W_{1} ≠ W_{0}' : 'W_{1} = W_{0}');
      if (!fixed) {
        tx(ctx, '=', 256, 118, { size: 18, color: K.spike, bold: true });
      } else {
        tx(ctx, '≠', 256, 118, { size: 18, color: K.ok, bold: true });
      }
      vec(ctx, 360, 120, 412, 120, fixed ? K.ok : K.spike, { width: 2 });
      rrect(ctx, 416, 98, 92, 46, 6);
      ctx.save(); ctx.strokeStyle = K.cand; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
      tx(ctx, 'GELU', 462, 121, { size: 12, color: K.cand, bold: true });
      vec(ctx, 508, 120, 558, 120, fixed ? K.ok : K.spike, { width: 2 });

      // Row-parallel V0, V1
      drawMat(ctx, 564, 96, 4, 3, pA.slice().reverse(), K.base, 'V_{0} (rank 0)');
      drawMat(ctx, 666, 96, 4, 3, fixed ? pB.slice().reverse() : pA.slice().reverse(), fixed ? K.ok : K.spike, fixed ? 'V_{1} ≠ V_{0}' : 'V_{1} = V_{0}');
      tx(ctx, fixed ? '≠' : '=', 650, 118, { size: 18, color: fixed ? K.ok : K.spike, bold: true });
      vec(ctx, 754, 120, 792, 120, K.hi, { width: 2 });

      // All-reduce sum output
      rrect(ctx, 798, 92, 114, 58, 6);
      ctx.save(); ctx.strokeStyle = fixed ? K.ok : K.spike; ctx.lineWidth = 1.8; ctx.stroke(); ctx.restore();
      tx(ctx, 'AllReduce +', 855, 112, { size: 11.4, color: C.WHITE, bold: true });
      tx(ctx, fixed ? 'full 2h rank' : '2 · f(xW_{0})V_{0}', 855, 134, { size: 11, color: fixed ? K.ok : K.spike, font: 'math' });
      tx(ctx, fixed ? '||W_{0}−W_{1}|| = ' + tp.fixDiff : '||W_{0}−W_{1}|| = 0.00', 482, 198, { size: 12, color: fixed ? K.ok : K.spike, font: 'math', bold: true });

      // Bottom-left: real PyTorch 80-step MSE loss curve (window.CH05.tp2)
      const P = axes({
        x: 72, y: 248, w: 388, h: 158,
        xr: [1, 80], yr: [0.01, 0.30], logy: true,
        xt: [1, 20, 40, 60, 80], yt: [0.02, 0.05, 0.10, 0.20],
        fx: v => `${v}`, fy: v => v.toFixed(2),
        xlab: 'AdamW step (CPU PyTorch 2-layer TP=2 MLP)', ylab: 'MSE (log)', ylabDx: 44,
      });
      P.draw(ctx);
      withClip(ctx, P, () => {
        polyline(ctx, P, tp.curveBug, K.spike, { width: 2.5, u: regrow(p, 0, 1, 0) });
        fade(ctx, G(p, 2), () => {
          polyline(ctx, P, tp.curveFix, K.ok, { width: 2.5, u: R(p, 1, 2) });
        });
      });
      legend(ctx, 76, 464, [
        { label: `Buggy (${tp.bugLoss.toFixed(3)})`, color: K.spike },
        { label: `Fixed (${tp.fixLoss.toFixed(3)})`, color: K.ok },
      ], { gap: 18 });

      // Bottom-right: p. 107 150B eval read-off gaps (fix - bug, approx pp)
      const ev = tp.evalsP107;
      panel(ctx, 492, 240, 436, 204, { title: 'SmolLM3 150B eval gains after fix (p. 107 approx. pp)', color: C.GREY_D });
      const aEv = clamp(0.3 + 0.7 * G(p, 4)); // dim before step 5, always at full length
      ev.forEach((e, i) => {
        const yy = 286 + i * 25;
        tx(ctx, e.bench, 506, yy, { size: 11.4, color: C.GREY_A, align: 'left' });
        const maxG = 5.0, bwMax = 240;
        const w = Math.max(4, bwMax * (e.gap150 / maxG));
        ctx.save();
        ctx.fillStyle = K.cand;
        ctx.globalAlpha *= 0.85 * aEv;
        rrect(ctx, 608, yy - 7, w, 14, 3);
        ctx.fill();
        ctx.restore();
        fade(ctx, aEv, () => tx(ctx, `+${e.gap150.toFixed(1)} pp`, 616 + w, yy, { size: 11, color: K.cand, align: 'left', font: 'mono' }));
      });

      // Step 5 caveat pill (dataloader mismatch)
      fade(ctx, G(p, 5), () => {
        panel(ctx, 492, 448, 436, 30, { color: K.hi, fill: K.hi, fillAlpha: 0.09, radius: 5 });
        tx(ctx, `Caveat: diverging dataloader across TP ranks -> ${tp.dlMismatchPct}% output error`, 710, 463, { size: 11.1, color: K.hi });
      });
    }, { st: 0 });

    s.step('With identical seeds across TP ranks, both shards initialise to identical weights W_{0} = W_{1} and V_{0} = V_{1}.', {
      hl: ['1'], tok: ['W_up_0', 'W_up_1'],
      watch: { '||W0-W1||': '0.00', eff_width: 'h (half)' },
      trace: 'W_up_0 == W_up_1,  W_dn_0 == W_dn_1',
    }, t => { t.mark(); });
    s.step('Symmetry locks both shards together forever in the deterministic MLP, collapsing TP=2 to a TP=1 half-width model.', {
      hl: ['5', '6'], tok: ['h0', 'y'],
      watch: { bug_5s: tp.meanBug5.toFixed(4), half_ref: tp.meanHalf5.toFixed(4) },
      trace: 'y = 2 * gelu(x @ W_0) @ V_0\n||W_0 - W_1|| stays 0.00e+00 at step 80',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Over 5 seeds, buggy TP=2 reaches 0.0544 MSE, matching the TP=1 half-width reference (0.0546) almost identically.');
      t.mark();
    });
    s.step('Offsetting the seed by tp_rank breaks symmetry immediately so both shards span the full 2h hidden space.', {
      hl: ['2', '3'], tok: ['tp_rank'],
      watch: { '||W0-W1||': tp.fixDiff.toFixed(3), fix_loss: tp.fixLoss.toFixed(4) },
      trace: 'set_random_seed(cfg.seed + tp_rank)\nfix_5s = 0.0223 vs full_ref = 0.0247',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Paired MSE gap across 5 seeds is 0.0321 ± 0.0022 (over 14 SE above zero), matching the full-width TP=1 model.');
      t.mark();
    });
    s.step('Watch the divergence grow on the PyTorch log-MSE plot as the fixed TP=2 shards learn complementary features.', {
      hl: ['5', '6'], tok: ['h0', 'y'],
      watch: { paired_gap: tp.pairedDiff.toFixed(4), se: tp.pairedSe.toFixed(4) },
      trace: 'bug(0.063) -> fix(0.027) on single seed',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Because the model still decreased loss, SmolLM3 needed downstream eval comparisons against SmolLM2 1.7B to spot it.');
      t.mark();
    });
    s.step('After fixing TP seeds, SmolLM3 gained +0.8 to +4.1 pp across six benchmarks by 150B tokens (p. 107 read-off).', {
      hl: ['3'], tok: ['tp_rank'],
      watch: { HellaSwag: '+4.1 pp', ARC: '+3.4 pp', MMLU: '+1.8 pp' },
      trace: 'At 100B, fixed trails 1.7B on WinoGrande (52.4 vs 52.5)\nAt 150B, fixed leads TP-bug on all 6 (+0.8 to +4.1 pp)',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Every other architecture and data choice had already been ablated, isolating TP as the culprit in a single day (p. 108).');
      t.mark();
    });
    s.step('Critical engineering caveat: offset RNG only for TP-sharded weights and dropout, never for the dataloader.', {
      hl: ['4'], tok: ['tp_rank'],
      watch: { dl_err: `${tp.dlMismatchPct}%` },
      trace: 'different batch x0 != x1 inside AllReduce\ncauses 58.7% relative output error',
    }, t => {
      t.to(L, { st: 5 }, { dur: 0.65 });
      say(t, n, 'Replicated weights (embeddings, norms) and batch indices must stay strictly identical across every rank in a TP group.');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 7: Staying the course — Telemetry & loss-spike taxonomy
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-spikes');
    title(s, 'Monitoring beyond loss curves and loss-spike recovery taxonomy (pp. 108-110)');
    const n = F.note(s, 'Smooth training loss does not guarantee healthy learning; pair loss with grad norms, throughput, and early evals.');

    const mkPts = (fn, m = 100) => {
      const out = [];
      for (let i = 0; i <= m; i++) out.push([i, fn(i)]);
      return out;
    };
    const lossHealthy = mkPts(t => 3.5 - 0.9 * (1 - Math.exp(-t / 35)) + 0.025 * Math.sin(t * 1.4));
    const lossFast = mkPts(t => {
      let y = 3.5 - 0.9 * (1 - Math.exp(-t / 35)) + 0.025 * Math.sin(t * 1.4);
      if (t >= 26 && t <= 30) y += 0.55 * Math.exp(-((t - 27) ** 2) / 1.8);
      return y;
    });
    const lossSlow = mkPts(t => {
      let y = 3.5 - 0.9 * (1 - Math.exp(-t / 35)) + 0.02 * Math.sin(t * 1.3);
      if (t >= 52 && t <= 66) y += 0.72 * Math.exp(-Math.max(0, t - 54) / 4.8) * (t >= 54 ? 1 : 0.45);
      return y;
    });
    const lossDiv = mkPts(t => {
      let y = 3.5 - 0.9 * (1 - Math.exp(-t / 35));
      if (t >= 74) y += 0.055 * (t - 74) + 0.4 * (1 - Math.exp(-(t - 74) / 4));
      return y;
    }).filter(pt => pt[0] >= 70 && pt[1] <= 4.15);

    // a1, a2, a3 in 0..1: how much of the fast spike, slow spike and divergence is present.
    const gnormPts = (a1, a2, a3) => mkPts(t => {
      let g = 0.55 + 0.12 * Math.sin(t * 0.9);
      if (t >= 26 && t <= 29) g += a1 * 2.1 * Math.exp(-((t - 27) ** 2) / 1.1);
      if (t >= 52 && t <= 58) g += a2 * 2.6 * Math.exp(-((t - 54) ** 2) / 3.0);
      if (t >= 74) g = Math.min(3.5, g + a3 * 0.16 * (t - 74));
      return g;
    });
    const evalRef = mkPts(t => 30 + 30 * (1 - Math.exp(-t / 40)));
    const evalBug = mkPts(t => 29 + 22 * (1 - Math.exp(-t / 38)));

    const L = layer(s, (ctx, p) => {
      const x0 = 76, w0 = 602;
      // Row 1: Training loss
      const P1 = axes({
        x: x0, y: 66, w: w0, h: 108,
        xr: [0, 100], yr: [2.4, 4.1],
        xt: [], yt: [2.5, 3.2, 4.0], fy: v => v.toFixed(1),
        ylab: 'Loss', ylabDx: 42,
      });
      P1.draw(ctx);
      withClip(ctx, P1, () => {
        polyline(ctx, P1, lossHealthy, K.base, { width: 1.5, dash: [4, 4] });
        fade(ctx, G(p, 1), () => { polyline(ctx, P1, lossFast, K.ok, { width: 2.2, u: R(p, 0, 1) }); });
        fade(ctx, G(p, 2), () => { polyline(ctx, P1, lossSlow, K.lr, { width: 2.3, u: R(p, 1, 2) }); });
        fade(ctx, G(p, 3), () => { polyline(ctx, P1, lossDiv, K.spike, { width: 2.6, u: R(p, 2, 3) }); });
        fade(ctx, G(p, 2), () => {
          dot(ctx, P1.X(54), P1.Y(3.46), K.hi, 5, { hollow: true, width: 2 });
          vec(ctx, P1.X(54), P1.Y(3.75), P1.X(47), P1.Y(3.75), K.cand, { width: 2, head: 7 });
        });
      });
      fade(ctx, G(p, 1), () => { tx(ctx, 'fast', P1.X(27), P1.Y(3.68), { size: 10.5, color: K.ok }); });
      fade(ctx, G(p, 2), () => { tx(ctx, 'rewind & skip', P1.X(50.5), P1.Y(3.92), { size: 10.5, color: K.cand }); });
      fade(ctx, G(p, 3), () => { tx(ctx, 'irrecoverable', P1.X(80), P1.Y(3.92), { size: 10.5, color: K.spike }); });

      // Row 2: Gradient norm ||g||
      const P2 = axes({
        x: x0, y: 202, w: w0, h: 94,
        xr: [0, 100], yr: [0, 3.6],
        xt: [], yt: [0, 1, 2, 3], fy: v => v.toFixed(0),
        ylab: '||g||', ylabDx: 42,
      });
      P2.draw(ctx);
      withClip(ctx, P2, () => {
        seg(ctx, P2.x, P2.Y(1.0), P2.x + P2.w, P2.Y(1.0), K.hi, { width: 1.4, dash: [5, 4] });
        polyline(ctx, P2, gnormPts(G(p, 1), G(p, 2), G(p, 3)), K.loss, { width: 2.2 });
      });
      tx(ctx, 'clip = 1.0', P2.x + P2.w - 6, P2.Y(1.0) - 9, { size: 10.5, color: K.hi, align: 'right' });

      // Row 3: Downstream eval vs historical reference (silent bug)
      const P3 = axes({
        x: x0, y: 324, w: w0, h: 98,
        xr: [0, 100], yr: [25, 65],
        xt: [0, 25, 50, 75, 100], yt: [30, 45, 60],
        fx: v => `${v}%`, fy: v => `${v}`,
        xlab: 'Training progress (illustrative telemetry, pp. 108-110)', ylab: 'Eval %', ylabDx: 42,
      });
      P3.draw(ctx);
      withClip(ctx, P3, () => {
        polyline(ctx, P3, evalRef, K.ok, { width: 2.3 });
        fade(ctx, G(p, 4), () => {
          polyline(ctx, P3, evalBug, K.data, { width: 2.4, dash: [6, 3], u: R(p, 3, 4) });
        });
      });
      fade(ctx, G(p, 4), () => {
        tx(ctx, 'SmolLM2 ref', P3.X(96), P3.Y(61.5), { size: 10.5, color: K.ok, align: 'right' });
        tx(ctx, 'silent bug lag', P3.X(96), P3.Y(45), { size: 10.5, color: K.data, align: 'right' });
      });

      // Right playbook action panel
      panel(ctx, 704, 66, 224, 356, { title: 'Response playbook', color: C.GREY_D });
      const actions = [
        { k: 'Fast spike', v: 'Ride through', c: K.ok, st: 1 },
        { k: 'Slow spike', v: 'Rewind & skip', c: K.lr, st: 2 },
        { k: '  Falcon rule', v: 'skip 1B tokens', c: C.GREY_A, st: 2 },
        { k: '  PaLM rule', v: '200-500 batches', c: C.GREY_A, st: 2 },
        { k: 'Divergence', v: 'Tighten clip / LR', c: K.spike, st: 3 },
        { k: '  Marin fix', v: 'mid-run QK-norm', c: C.GREY_A, st: 3 },
        { k: 'Silent lag', v: 'Early evals; restart', c: K.data, st: 4 },
        { k: 'Prevention', v: 'Z-loss, BF16, no wd', c: K.cand, st: 0 },
      ];
      actions.forEach((a, i) => {
        const yy = 112 + i * 38;
        const on = p.st >= a.st;
        fade(ctx, on ? 1 : 0.25, () => {
          tx(ctx, a.k, 718, yy, { size: 11.4, color: a.c, align: 'left', bold: !a.k.startsWith('  ') });
          tx(ctx, a.v, 718, yy + 16, { size: 10.8, color: C.GREY_B, align: 'left' });
        });
      });
    }, { st: 0 });

    s.step('Healthy runs keep loss descending smoothly, gradient norms below clip = 1.0, and evals tracking reference checkpoints.', t => {
      t.mark();
    });
    s.step('Fast recoverable spikes (often transient data noise) jump sharply in loss and ||g||, then snap back automatically.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Proactive stability (BF16 over FP16, Z-loss, zero embedding decay, and OLMo2 n-gram filtering) keeps these rare.');
      t.mark();
    });
    s.step('Slow recoverable spikes warrant rewinding to a prior checkpoint and skipping problematic batches.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Falcon skipped 1B tokens; PaLM skipped 200 to 500 batches because spikes arise from batch-state interaction (pp. 109-110).');
      t.mark();
    });
    s.step('Non-recoverable divergence or elevated plateaus require stronger action: lower LR, tighter clip, or mid-run QK-norm.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'OLMo2 found normal init (mean 0, std 0.02) and QK-norm improved stability; Marin added QK-norm mid-run (p. 109).');
      t.mark();
    });
    s.step('Only comparing early checkpoints against SmolLM2 1.7B exposes a silent bug whose loss curve never spiked.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Note on p. 108: prose writes 13,500-14,000 tokens/sec without /GPU; pp. 101 & 103 axes confirm per-GPU units.');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 8: Mid-training long-context 4k -> 32k -> 64k -> 128k (RoPE ABF & YaRN)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-rope-abf-yarn');
    title(s, 'Long-context extension: quadratic attention cost and RoPE ABF/YaRN spectrum (pp. 111-112)');
    const n = F.note(s, 'Bars are per sequence. Per token, attention cost grows with S: 8× at 32k, 16× at 64k, 32× at 128k.');

    const ctxD = D.context;
    const L = layer(s, (ctx, p) => {
      // Left: log-scale quadratic attention ratio bars (S / 4096)^2
      const PL = axes({
        x: 64, y: 78, w: 288, h: 300,
        xr: [0, 4], yr: [0.6, 2500], logy: true,
        xt: [], yt: [1, 10, 100, 1000],
        fx: String, fy: v => `${v}×`,
        ylab: 'Attention matrix ratio (S/4k)^{2}', ylabDx: 44,
      });
      PL.draw(ctx);
      tx(ctx, 'Score matrix per sequence', 208, 58, { size: 12.2, color: C.GREY_B, bold: true });
      const items = [
        { lbl: '4k', val: 1, col: K.base, sub: 'Stage 1-3' },
        { lbl: '32k', val: 64, col: K.cand, sub: '+50B' },
        { lbl: '64k', val: 256, col: K.lr, sub: '+50B' },
        { lbl: '128k', val: 1024, col: K.spike, sub: 'YaRN' },
      ];
      items.forEach((it, i) => {
        const bx = 80 + i * 66;
        const rev = i === 0 ? 1 : clamp(0.25 + 0.75 * G(p, i === 3 ? 4 : i)); // 128k belongs to the YaRN step
        const by = PL.Y(it.val), b0 = PL.Y(0.6);
        ctx.save();
        ctx.fillStyle = it.col;
        ctx.globalAlpha *= 0.85 * rev;
        rrect(ctx, bx, by, 44, Math.max(2, b0 - by), 4);
        ctx.fill();
        ctx.restore();
        fade(ctx, rev, () => tx(ctx, `${it.val}×`, bx + 22, by - 12, { size: 11.2, color: it.col, font: 'mono' }));
        tx(ctx, it.lbl, bx + 22, PL.y + PL.h + 15, { size: 11.8, color: C.WHITE, font: 'mono' });
        tx(ctx, it.sub, bx + 22, PL.y + PL.h + 31, { size: 10.6, color: C.GREY_B });
      });

      // Right: log10 RoPE wavelength lambda_k = 2*pi * base^(2k/d_head) for k = 0..63
      const PR = axes({
        x: 422, y: 78, w: 504, h: 300,
        xr: [0, 63], yr: [4, 1.5e8], logy: true,
        xt: [0, 16, 32, 48, 63], yt: [10, 1000, 1e5, 1e7],
        fx: v => `${v}`, fy: v => v >= 1e6 ? `${v / 1e6}M` : (v >= 1e3 ? `${v / 1e3}k` : `${v}`),
        xlab: 'RoPE dimension pair k (0 = fastest, 63 = slowest; d_{head} = 128)',
        ylab: 'Wavelength λ_{k} (tokens)', ylabDx: 48,
      });
      PR.draw(ctx);
      tx(ctx, 'RoPE wavelength spectrum across ABF bases (p. 112)', 674, 58, { size: 12.2, color: C.GREY_B, bold: true });

      const curveFor = b => ctxD.wavelengths[String(b)].map((v, k) => [k, v]);
      withClip(ctx, PR, () => {
        // Horizontal context window reference lines (lines first, then dark-pill labels so zero stroke crosses text)
        const ctxLines = [
          [4096, '4k', K.base, 0, 10],
          [32768, '32k', K.cand, 1, 48],
          [65536, '64k', K.lr, 2, 92],
          [131072, '128k', K.hi, 4, 140],
        ];
        ctxLines.forEach(([len, tag, col, stMin]) => {
          fade(ctx, stMin === 0 ? 1 : G(p, stMin), () => {
            seg(ctx, PR.x, PR.Y(len), PR.x + PR.w, PR.Y(len), col, { width: 1.2, dash: [4, 4] });
          });
        });
        ctxLines.forEach(([len, tag, col, stMin, dx]) => {
          fade(ctx, stMin === 0 ? 1 : G(p, stMin), () => {
            const lx = PR.x + dx, ly = PR.Y(len) - 8;
            const lw = F.tw(ctx, tag, { size: 10.6, font: 'mono' }) + 8;
            ctx.save();
            ctx.fillStyle = '#090b10';
            rrect(ctx, lx - 4, ly - 7, lw, 14, 3);
            ctx.fill();
            ctx.restore();
            tx(ctx, tag, lx, ly, { size: 10.6, color: col, align: 'left', font: 'mono' });
          });
        });
        polyline(ctx, PR, curveFor(50000), K.base, { width: 2.3 });
        fade(ctx, G(p, 1), () => { polyline(ctx, PR, curveFor(2000000), K.cand, { width: 2.4, u: R(p, 0, 1) }); });
        fade(ctx, G(p, 2), () => { polyline(ctx, PR, curveFor(5000000), K.lr, { width: 2.6, u: R(p, 1, 2) }); });
        fade(ctx, G(p, 3), () => { polyline(ctx, PR, curveFor(10000000), K.spike, { width: 2.1, dash: [6, 3], u: R(p, 2, 3) }); });
        // Step 4: show qualitative YaRN frequency-ramp zones (no exact #ex3 numbers)
        fade(ctx, G(p, 4), () => {
          ctx.save();
          ctx.globalAlpha *= 0.09;
          ctx.fillStyle = K.ok;
          ctx.fillRect(PR.x, PR.y, PR.X(22) - PR.x, PR.h);
          ctx.fillStyle = K.hi;
          ctx.fillRect(PR.X(22), PR.y, PR.X(40) - PR.X(22), PR.h);
          ctx.fillStyle = K.data;
          ctx.fillRect(PR.X(40), PR.y, PR.x + PR.w - PR.X(40), PR.h);
          ctx.restore();
          tx(ctx, 'keep', (PR.x + PR.X(22)) / 2, PR.y + 18, { size: 11, color: K.ok });
          tx(ctx, 'blend', (PR.X(22) + PR.X(40)) / 2, PR.y + 18, { size: 11, color: K.hi });
          tx(ctx, 'scale ÷ s', (PR.X(40) + PR.x + PR.w) / 2, PR.y + 18, { size: 11, color: K.data });
        });
      });

      legend(ctx, 422, 434, [
        { label: 'base 50k', color: K.base },
        { label: '2M (32k)', color: K.cand },
        { label: '5M (64k)', color: K.lr },
        { label: '10M (hurt GSM8k)', color: K.spike, dash: [6, 3] },
      ], { gap: 16, size: 11.6 });

      // Step 5 callout: RULER vs HELMET + NoPE
      fade(ctx, G(p, 5), () => {
        panel(ctx, 64, 422, 314, 52, { color: K.ok, fill: K.ok, fillAlpha: 0.08, radius: 6 });
        tx(ctx, 'Base eval: RULER (HELMET noisy)', 221, 440, { size: 11.4, color: K.ok, bold: true });
        tx(ctx, '256k degraded; cap at 128k (p. 112)', 221, 460, { size: 10.8, color: C.GREY_A });
      });
    }, { st: 0 });

    s.step('Stage 1 through 3 train at 4k context with RoPE base 50k; small k oscillates fast, large k oscillates slowly.', t => {
      t.mark();
    });
    s.step('Stage 4a extends 4k to 32k over a fresh 50B-token LR schedule by raising RoPE base θ to 2M (64× matrix ratio).', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'A fresh 50B LR schedule per stage outperformed extending during the last 100B tokens of main decay (p. 111).');
      t.mark();
    });
    s.step('Stage 4b extends 32k to 64k over another 50B tokens (256× matrix ratio) by raising RoPE base θ to 5M.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Combined, both extension stages use 100B tokens, just 0.91% of SmolLM3’s 11T-token pretraining budget.');
      t.mark();
    });
    s.step('Pushing base θ to 10M nudged RULER higher yet hurt short-context GSM8k, so SmolLM3 held at 5M.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'The book gives no cause. One guess: a larger base leaves more pairs below one rotation inside 4k tokens.');
      t.mark();
    });
    s.step('To serve 128k without training at 128k, YaRN keeps fast pairs, blends mid pairs, and scales slow pairs.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'From 64k checkpoint to 128k inference (2×), YaRN outperformed extrapolating 4× from the 32k checkpoint (p. 112).');
      t.mark();
    });
    s.step('Evaluated on RULER rather than noisy base-model HELMET, 256k degraded so SmolLM3 recommends up to 128k.', t => {
      t.to(L, { st: 5 }, { dur: 0.65 });
      say(t, n, 'Stage 3’s baseline mix already held ~10% natural long web/code docs; NoPE every 4th layer helped further (p. 112).');
      t.mark();
    });
    s.done();
  }());

  // ==================================================================
  // SCENE 9: End of pretraining — SmolLM3 3B Pareto frontier (p. 113)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-pareto');
    title(s, 'End of pretraining: SmolLM3 3B on the 12-benchmark base-model frontier (p. 113)');
    const n = F.note(s, 'SmolLM3 3B sits above the Qwen3 1.7B to 4B line, outscoring Qwen2.5 3B and Llama 3.2 3B at smaller parameter count.');

    const pts = D.context.pareto;
    const colMap = { dim: C.GREY_B, hi: K.hi, data: K.data, base: K.base, cand: K.cand };

    const L = layer(s, (ctx, p) => {
      const P = axes({
        x: 78, y: 74, w: 572, h: 326,
        xr: [1.5, 4.6], yr: [1.7, 5.25],
        xt: [2.0, 2.5, 3.0, 3.5, 4.0, 4.5], yt: [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        fx: v => `${v.toFixed(1)}B`, fy: v => v.toFixed(1),
        xlab: 'Model size (billion parameters)', ylab: 'p. 113 axis score ("Win Rate (%)")', ylabDx: 48,
        gridX: true,
      });
      P.draw(ctx);

      withClip(ctx, P, () => {
        // Dotted line between Qwen3 1.7B and Qwen3 4B (and onward)
        fade(ctx, clamp(0.4 + 0.6 * G(p, 1)), () => {
          seg(ctx, P.X(1.70), P.Y(2.12), P.X(4.55), P.Y(2.12 + (4.91 - 2.12) * (4.55 - 1.70) / (4.00 - 1.70)), C.GREY_C, { width: 1.6, dash: [6, 5] });
        });
        // Directional guides
        vec(ctx, P.X(2.55), P.Y(4.92), P.X(1.90), P.Y(4.92), C.GREY_B, { width: 1.6, head: 7 });
        tx(ctx, 'faster / cheaper', P.X(2.22), P.Y(5.06), { size: 11.2, color: C.GREY_B });
        vec(ctx, P.X(1.78), P.Y(3.60), P.X(1.78), P.Y(4.55), C.GREY_B, { width: 1.6, head: 7 });
        ctx.save();
        ctx.translate(P.X(1.68), P.Y(4.08));
        ctx.rotate(-Math.PI / 2);
        tx(ctx, 'better', 0, 0, { size: 11.2, color: C.GREY_B });
        ctx.restore();

        const uPop = clamp(0.55 + 0.45 * R(p, 0, 1));
        pts.forEach((pt, i) => {
          const px = P.X(pt.sizeB), py = P.Y(pt.score);
          const col = colMap[pt.color];
          const r = pt.smol ? lerp(9, 13, R(p, 1, 2)) : 8.5;
          if (pt.smol) {
            ctx.save();
            ctx.globalAlpha *= 0.22 * clamp(0.4 + 0.6 * G(p, 2));
            ctx.fillStyle = K.hi;
            ctx.beginPath();
            ctx.arc(px, py, r + 9, 0, 2 * Math.PI);
            ctx.fill();
            ctx.restore();
          }
          fade(ctx, i === 0 || pt.smol ? 1 : uPop, () => {
            dot(ctx, px, py, col, r);
            ctx.save();
            ctx.strokeStyle = C.BG;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(px, py, r, 0, 2 * Math.PI);
            ctx.stroke();
            ctx.restore();
            const dy = pt.name === 'Qwen3 4B' ? 20 : (pt.name === 'SmolLM3 3B' ? -22 : 20);
            const dx = pt.name === 'Gemma3 4B' ? -8 : 0;
            tx(ctx, pt.name, px + dx, py + dy, { size: pt.smol ? 12.2 : 11, color: pt.smol ? K.hi : C.GREY_A, bold: pt.smol });
          });
        });
      });

      // Right-hand summary card
      facts(ctx, 680, 74, 248, [
        ['Params', '3.0B dense', K.hi],
        ['Tokens', '11.1T (11T)', K.cand],
        ['6ND FLOPs', '1.98e23', K.lr],
        ['Cluster', '384 H100s'],
        ['Context', '64k / 128k', K.data],
        ['Axis mean', '3.49 (6 mod.)', C.GREY_B],
      ], { title: 'SmolLM3 base summary', color: K.hi, lh: 27, size: 12 });

      fade(ctx, G(p, 2), () => {
        panel(ctx, 680, 294, 248, 136, { title: 'Bridge to Ch 6 post-training', color: K.cand, fill: K.cand, fillAlpha: 0.08 });
        wrap(ctx, 'A base checkpoint predicts next tokens well across 12 evals, yet users want chat assistants and reasoning agents. Chapter 6 starts with SFT, chat templates, and decontamination.', 694, 336, 220, { size: 11.4, color: C.GREY_A, lh: 17 });
      });

      fade(ctx, G(p, 3), () => {
        tx(ctx, 'Read-off note: p. 113 prints "Win Rate (%)" with ticks 2.0 to 5.0 (sum 20.95, mean 3.49 across 6 models).', 364, 468, { size: 11, color: C.GREY_B });
      });
    }, { st: 0 });

    s.step('Pixel read-offs of p. 113 plot six open base models across 12 benchmarks (HellaSwag through MBPP+).', t => {
      t.mark();
    });
    s.step('Along the dotted line linking Qwen3 1.7B (2.12) and Qwen3 4B (4.91), SmolLM3 3B (4.00) sits above the slope.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'At 3.00B parameters, SmolLM3 clears Qwen2.5 3B (3.12 at 3.1B) and Llama 3.2 3B (2.30 at 3.2B).');
      t.mark();
    });
    s.step('This base checkpoint closes pretraining at 1.98×10^{23} FLOPs (11T) and hands off to Chapter 6 post-training.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'From S1 web/code/math through S3 reasoning and 64k/128k context, every recipe decision serves downstream post-training.');
      t.mark();
    });
    s.step('Note the p. 113 axis quirk: the PDF labels 2.0 to 5.0 as "Win Rate (%)" (mean 3.49 suggests rank/Borda points).', t => {
      t.to(L, { st: 3 }, { dur: 0.65 });
      say(t, n, 'We report the plotted positions verbatim without guessing an unprinted rescaling formula.');
      t.mark();
    });
    s.done();
  }());

  Companion.applyOnly();
}());
