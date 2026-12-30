/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 5 animated scenes.
 * Eight real-figure animated scenes (44 steps total) covering tiles 28 to 34:
 *   1. #s-pp-interconnect : Inter-node bandwidth cliff, 8B PP=8 memory bars, P2P vs TP volume
 *   2. #s-naive-afab      : Naive PP (75% bubble) to AFAB (27.3% bubble) + Stage-0 activation ramp
 *   3. #s-1f1b-trace      : Side-by-side 1F1B worker loop code trace + Gantt + Stage-0 cap (p vs m)
 *   4. #s-1f1b-scaling    : Playbook 1F1B H100 cluster scaling (m=p-1 vs m=32) + bubble overlay
 *   5. #s-interleaved     : Interleaved 1F1B (v=2 virtual stages), loop-around topology & PP=8 spectrum
 *   6. #s-llama3-df-bf    : Llama 3.1 tunable depth-first (N=1) vs Megatron (N=4) vs breadth-first (N=8)
 *   7. #s-zero-bubble     : Zero-Bubble B/W split computation graph + 1F1B -> ZB-H1 -> ZB-H2 grids
 *   8. #s-dualpipe        : DeepSeek-V3 DualPipe bidirectional streams, F+B overlap & 2x weights
 * Requires engine/scene.js, assets/fig.js, and assets/ch05-data.js (window.CH05).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig;
  const K = F.K;
  const D = window.CH05;
  if (!D) return;

  // Convert packed ops [gpu, t0, t1, kind, mb, vstage, stream] into UspFig.pipelineGrid cells.
  function toCells(sched, opts) {
    const o = opts || {};
    return sched.ops.map(op => {
      const [gpu, t0, t1, kind, mb, vs, stream] = op;
      const chunk = Math.floor(vs / sched.p);
      let col = kind === 'F' ? K.fwd : (kind === 'B' ? K.bwd : K.wgrad);
      if (o.chunkColors && sched.v > 1) {
        if (kind === 'F') col = chunk === 0 ? K.fwd : K.act;
        if (kind === 'B') col = chunk === 0 ? K.bwd : K.tp;
      }
      if (o.dualColors) {
        if (kind === 'F') col = stream === 0 ? K.fwd : K.act;
        if (kind === 'B') col = stream === 0 ? K.bwd : K.tp;
        if (kind === 'W') col = K.wgrad;
      }
      const lbl = o.shortLabel ? `${kind}${mb}` : (o.vLabel ? `${kind}${mb}` : `${kind}${mb}`);
      return { stage: gpu, t: t0, dur: t1 - t0, kind, mb, label: lbl, color: col, fillAlpha: o.fillAlpha ?? 0.34 };
    });
  }

  // Compute piecewise-constant Stage-0 live activation trace (F -> B active graphs, in mb equivalents).
  function stage0ActTrace(sched) {
    const evs = [];
    for (const op of sched.ops) {
      const [gpu, t0, t1, kind] = op;
      if (gpu !== 0) continue;
      if (kind === 'F') evs.push([t0, +1 / sched.v]);
      if (kind === 'B') evs.push([t1, -1 / sched.v]);
    }
    evs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const pts = [[0, 0]];
    let cur = 0;
    for (const [t, d] of evs) {
      pts.push([t, cur]);
      cur = Math.max(0, Math.round((cur + d) * 1000) / 1000);
      pts.push([t, cur]);
    }
    pts.push([sched.makespan, cur]);
    return pts;
  }

  // Exact sub-slot pipeline grid renderer (local to ch05.js; never edits shared assets/fig.js).
  // Accurately shades 0.5-unit (or 1/subDiv) interleaved bubbles without integer-slot rounding.
  function drawFracPipelineGrid(ctx, o) {
    const x = o.x ?? 92, y = o.y ?? 88, w = o.w ?? 830;
    const stages = o.stages ?? 4, slots = o.slots ?? 33, subDiv = o.subDiv ?? 2;
    const rowH = o.rowH ?? 39, gap = o.gap ?? 8, tCur = o.tCur ?? slots;
    const nSub = Math.round(slots * subDiv);
    const subW = w / nSub, cellW = w / slots;
    const occ = Array.from({ length: stages }, () => new Uint8Array(nSub));
    let activeUnits = 0;
    for (const c of o.cells || []) {
      const i0 = Math.max(0, Math.round(c.t * subDiv));
      const i1 = Math.min(nSub, Math.round((c.t + c.dur) * subDiv));
      for (let k = i0; k < i1; k++) {
        if (c.stage >= 0 && c.stage < stages) occ[c.stage][k] = 1;
      }
      activeUnits += c.dur;
    }

    for (let st = 0; st < stages; st++) {
      const ry = y + st * (rowH + gap);
      const sLbl = o.stageLabels ? o.stageLabels[st] : `GPU ${st}`;
      F.tx(ctx, sLbl, x - 12, ry + rowH / 2, { size: 13, color: K.GPU[st % K.GPU.length], align: 'right', bold: true });
      ctx.save();
      ctx.fillStyle = '#0d1017'; ctx.fillRect(x, ry, w, rowH);
      ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x, ry, w, rowH);
      ctx.restore();

      const maxSub = Math.min(nSub, Math.ceil(tCur * subDiv));
      for (let k = 0; k < maxSub; k++) {
        if (!occ[st][k]) {
          const bx = x + k * subW;
          const bw = Math.min(subW, (tCur * subDiv - k) * subW);
          if (bw <= 0.8) continue;
          ctx.save();
          ctx.globalAlpha *= 0.16; ctx.fillStyle = K.bubble; ctx.fillRect(bx + 0.5, ry + 2, bw - 1, rowH - 4);
          ctx.globalAlpha = 0.4; ctx.strokeStyle = K.bubble; ctx.lineWidth = 0.9;
          ctx.beginPath(); ctx.moveTo(bx + 2, ry + rowH - 4); ctx.lineTo(bx + bw - 2, ry + 4); ctx.stroke();
          ctx.restore();
        }
      }
    }

    for (const c of o.cells || []) {
      if (c.t >= tCur) continue;
      const dur = Math.min(c.dur, tCur - c.t);
      const bx = x + c.t * cellW, bw = dur * cellW, ry = y + c.stage * (rowH + gap);
      const col = c.color || K.fwd;
      ctx.save();
      F.rrect(ctx, bx + 1, ry + 3, Math.max(1.5, bw - 2), rowH - 6, 3.5);
      ctx.globalAlpha *= c.fillAlpha ?? 0.34; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.restore();
      if (bw >= 14) {
        F.tx(ctx, c.label, bx + bw / 2, ry + rowH / 2 + 1, { size: bw < 20 ? 8.5 : (bw < 28 ? 10 : 11.5), color: C.WHITE, font: 'mono', bold: true });
      }
    }

    const footY = y + stages * (rowH + gap) + 10;
    const stepTick = slots > 24 ? 4 : 2;
    for (let t = 0; t <= Math.floor(slots); t += stepTick) {
      F.tx(ctx, String(t), x + t * cellW, footY, { size: 11, color: C.GREY_C, font: 'mono' });
    }
    const sy = footY + 22;
    const items = [
      ['Chunk 0 F', K.fwd], ['Chunk 1 F', K.act],
      ['Chunk 0 B', K.bwd], ['Chunk 1 B', K.tp], ['Bubble', K.bubble],
    ];
    let lx = x;
    items.forEach(([name, col]) => {
      ctx.save(); ctx.fillStyle = col; ctx.fillRect(lx, sy - 6, 11, 11); ctx.restore();
      const wid = F.tx(ctx, name, lx + 15, sy + 1, { size: 11.5, color: C.GREY_A, align: 'left' });
      lx += wid + 26;
    });
    const makespan = o.makespan ?? Math.max(...(o.cells || []).map(c => c.t + c.dur), slots);
    const bubbleFrac = Math.max(0, 1 - activeUnits / (stages * makespan));
    const badgeColor = o.badgeColor || (bubbleFrac > 0.25 ? K.bubble : K.ok);
    F.tx(ctx, o.badge || `bubble = ${(bubbleFrac * 100).toFixed(1)}%`, x + w, sy + 1, {
      size: 12.5, color: badgeColor, align: 'right', font: 'mono', bold: true,
    });
  }

  // Draw a compact Stage-0 live activation strip plot inside (x, y, w, h).
  function drawActStrip(ctx, x, y, w, h, traces, maxY, maxT, tCur, labelRight) {
    F.panel(ctx, x, y, w, h, { color: C.GREY_D, fill: '#0b0e14', fillAlpha: 0.7, radius: 6 });
    const px = x + 46, py = y + 18, pw = w - 64, ph = h - 32;
    const X = t => px + F.clamp(t / maxT, 0, 1) * pw;
    const Y = v => py + ph - F.clamp(v / maxY, 0, 1) * ph;

    // Grid lines
    for (const v of [0, maxY / 2, maxY]) {
      F.seg(ctx, px, Y(v), px + pw, Y(v), '#1d2230', { width: 1 });
      F.tx(ctx, v % 1 === 0 ? String(v) : v.toFixed(1), px - 6, Y(v), { size: 10.5, color: C.GREY_C, align: 'right', font: 'mono' });
    }
    F.seg(ctx, px, py + ph, px + pw, py + ph, C.GREY_C, { width: 1.1 });
    F.seg(ctx, px, py, px, py + ph, C.GREY_C, { width: 1.1 });
    F.tx(ctx, 'Stage-0 live acts (mb eq.)', px + 4, y + 10, { size: 11, color: K.act, align: 'left', bold: true });
    if (labelRight) F.tx(ctx, labelRight, px + pw, y + 10, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });

    ctx.save();
    ctx.beginPath(); ctx.rect(px, py - 2, pw, ph + 4); ctx.clip();
    for (const tr of traces) {
      ctx.save();
      ctx.strokeStyle = tr.color; ctx.lineWidth = tr.width ?? 2.2;
      ctx.setLineDash(tr.dash || []);
      ctx.beginPath();
      let started = false;
      for (const [t, v] of tr.pts) {
        if (t > tCur) {
          if (started) ctx.lineTo(X(tCur), Y(v));
          break;
        }
        if (!started) { ctx.moveTo(X(t), Y(v)); started = true; }
        else ctx.lineTo(X(t), Y(v));
      }
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();
  }

  /* ================================================================
   * Scene 1 (#s-pp-interconnect): Inter-Node Cliff, 8B PP=8 Memory, P2P
   * ================================================================ */
  (function () {
    const s = new Scene('#s-pp-interconnect');
    F.title(s, 'Why Pipeline Parallelism crosses nodes: bandwidth cliff, layer sharding, and P2P');
    const n = F.note(s, 'Collective bandwidth drops 92.5% from 1 node (436 GB/s NVLink) to 64 nodes (32.9 GB/s inter-node EFA).');

    const bw = D.playbook.internode_bw;
    const L = F.layer(s, (ctx, p) => {
      // Left panel: Inter-node collective bandwidth cliff (log2 x axis: 1..64 nodes).
      const A = F.axes({
        x: 72, y: 82, w: 360, h: 256,
        xr: [0, 6], yr: [0, 480],
        xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 100, 200, 300, 400],
        fx: v => String(1 << v), fy: v => String(v),
        xlab: 'Nodes (8 H100 GPUs / node)', ylab: 'Bus BW (GB/s)', ylabDx: 44,
      });
      F.tx(ctx, 'Inter-node collective BW (256 MB, tiles 28–29)', 252, 64, { size: 12.5, color: C.GREY_A, bold: true });
      A.draw(ctx);

      const uLine = F.clamp(0.45 + 0.55 * F.G(p, 0));
      const arPts = bw.map((r, i) => [i, r.allreduce]);
      const agPts = bw.map((r, i) => [i, r.allgather]);
      ctx.save();
      ctx.beginPath(); ctx.rect(A.x, A.y, A.w, A.h); ctx.clip();
      F.polyline(ctx, A, arPts, K.fwd, { u: uLine, width: 2.5, dots: true, r: 4 });
      F.polyline(ctx, A, agPts, K.tp, { u: uLine, width: 2.0, dash: [5, 3], dots: true, r: 3.5 });
      ctx.restore();

      // Callout labels with >= 16 px clearance.
      F.tx(ctx, '436.0', A.X(0) + 22, A.Y(436) - 13, { size: 11.5, color: K.fwd, font: 'mono', bold: true });
      F.tx(ctx, '160.1', A.X(2) + 22, A.Y(160.1) - 12, { size: 11, color: K.fwd, font: 'mono' });
      F.tx(ctx, '32.9', A.X(6) - 8, A.Y(32.9) - 14, { size: 11.5, color: K.oom, font: 'mono', bold: true });
      F.tx(ctx, 'AllReduce', A.X(4.2), A.Y(380), { size: 11.5, color: K.fwd, align: 'left', bold: true });
      F.tx(ctx, 'AllGather, read', A.X(4.2), A.Y(345), { size: 11.5, color: K.tp, align: 'left' });
      F.tx(ctx, 'off the chart', A.X(4.2), A.Y(315), { size: 11.5, color: K.tp, align: 'left' });

      // Step 1+: Highlight NVLink vs Inter-node boundary.
      F.fade(ctx, F.G(p, 1), () => {
        F.seg(ctx, A.X(0.5), A.y + 20, A.X(0.5), A.y + A.h, K.oom, { width: 1.5, dash: [4, 4] });
        F.tx(ctx, 'Node boundary', A.X(0.5) + 8, A.y + A.h - 15, { size: 11, color: K.oom, align: 'left', bold: true });
      });

      // Right panel: Step 0..2 shows 8B memory (No PP vs PP=8); Step 3..4 adds P2P vs TP schematic.
      const showBars = F.Bt(p, 0, 2);
      F.fade(ctx, showBars, () => {
        const m4k = D.playbook.mem_8b[1];  // seq = 4096
        const m16k = D.playbook.mem_8b[2]; // seq = 16384
        F.tx(ctx, '8B model memory per GPU (seq = 4K vs 16K)', 695, 64, { size: 12.5, color: C.GREY_A, bold: true });
        F.memBars(ctx, [
          { label: 'No PP', sub: '4K', param: 16, grad: 16, opt: 96, act: m4k.act_sel_gb },
          { label: 'No PP', sub: '16K', param: 16, grad: 16, opt: 96, act: m16k.act_sel_gb },
          { label: 'PP=8', sub: '4K', param: 2, grad: 2, opt: 12, act: m4k.act_sel_gb },
          { label: 'PP=8', sub: '16K', param: 2, grad: 2, opt: 12, act: m16k.act_sel_gb },
        ], {
          x: 506, y: 84, w: 320, h: 252, maxGB: 250, hbmCap: 80,
          hbmLabel: '80 GB HBM', yt: [0, 40, 80, 120, 160, 200],
          legendX: 840, legendY: 96, maxBarW: 54, gap: 16,
          highlightIdx: p.st >= 2 ? 3 : -1,
        });
      });

      // Step 3..4: Layer-split P2P boundary vs TP AllReduce schematic on right.
      F.fade(ctx, F.G(p, 3), () => {
        F.panel(ctx, 476, 76, 464, 304, { color: C.GREY_D, title: 'Layer splitting: P2P activation vs TP AllReduce', titleColor: K.pp });
        const gpuX = [496, 610, 724, 838];
        const stageLbls = ['Layers 1–4', 'Layers 5–8', 'Layers 9–12', 'Layers 13–16'];
        for (let g = 0; g < 4; g++) {
          F.box(ctx, gpuX[g], 120, 86, 64, `GPU ${g}`, K.GPU[g], {
            fillAlpha: 0.2, size: 12.5, bold: true, sub: stageLbls[g], subSize: 10.5,
          });
          if (g < 3) {
            F.vec(ctx, gpuX[g] + 88, 144, gpuX[g + 1] - 2, 144, K.comm, { width: 2.3, head: 7.5 });
            F.vec(ctx, gpuX[g + 1] - 2, 164, gpuX[g] + 88, 164, K.bwd, { width: 2.0, head: 7, dash: [4, 2] });
          }
        }
        F.tx(ctx, 'Fwd P2P: 2·b·s·h bytes once per stage', 708, 108, { size: 11.5, color: K.comm, font: 'math' });
        F.tx(ctx, 'Bwd P2P: 2·b·s·h grad once per stage', 708, 198, { size: 11.5, color: K.bwd, font: 'math' });

        F.fade(ctx, F.G(p, 4), () => {
          F.facts(ctx, 496, 218, 424, [
            ['PP=16 fwd P2P (5 layers)', '128 MiB / hop', K.ok],
            ['TP=16 fwd AR (5 layers)', '2,400 MiB (18.8x)', K.oom],
            ['PP=16 ratio t_comm / t_comp', '0.0163 (overlapped)', K.ok],
            ['TP=16 ratio at the same 45 GB/s', '4.883 (300x PP)', K.oom],
            ['TP=16 ratio at measured 361.7 GB/s', '0.607 (37x PP)', K.oom],
          ], { title: '70B across 2 nodes: model (45 GB/s P2P, b=2, s=4K)', size: 11.5, lh: 24 });
        });
      });

      // Bottom summary facts for Steps 0..2.
      F.fade(ctx, F.Bt(p, 0, 2), () => {
        F.facts(ctx, 72, 386, 868, [
          ['Static memory (8B, 16·Ψ)', 'No PP: 128 GB  ->  PP=8: 16 GB (exact 1/p sharding)', K.param],
          ['Stage-0 1F1B activations', 'p in-flight mb × (L/p layers) = 1.0x single-GPU activations', K.act],
        ], { size: 11.5, lh: 24 });
      });
    }, { st: 0 });

    s.step('Inter-node collective bandwidth falls 92.5% across 1 to 64 nodes, blocking inter-node Tensor Parallelism.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Crossing the 8-GPU node boundary cuts collective throughput sharply while 8B static memory exceeds 80 GB on one GPU.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Splitting layers across PP=8 cuts static parameters, gradients, and optimizer states by 8x (128 GB down to 16 GB).');
    });
    s.step('Under PP=8, static memory shrinks by 1/p while Stage-0 activation bars stay 1.0x because p microbatches stay in flight.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'At seq=16K, PP=8 keeps Stage-0 activations at full single-GPU height: p microbatches times L/p layers equals L layers.');
    });
    s.step('Pipeline Parallelism sends one activation tensor (2·b·s·h bytes in BF16) between adjacent stages rather than AllReducing inside every layer.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'P2P sends happen only at stage boundaries: forward activations move right, backward activation gradients move left.');
    });
    s.step('Across two nodes on 70B, PP=16 moves 18.8x fewer bytes than TP=16. Its overlap ratio is 300x better at equal bandwidth and 37x better if TP gets the measured 361.7 GB/s.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Low boundary volume makes PP the workhorse across nodes, shifting the core engineering problem to pipeline bubbles.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 2 (#s-naive-afab): Naive PP (75% Bubble) -> AFAB (27.3%)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-naive-afab');
    F.title(s, 'From naive layer-by-layer PP to All-Forward-All-Backward (AFAB / GPipe)');
    const n = F.note(s, 'Naive PP (m = 1, p = 4): one GPU works while three sit idle. Bubble ratio r = p - 1 = 3.00 (75.0% idle).');

    const naive = D.schedules.naive_p4;
    const afab = D.schedules.afab_p4_m8;
    const afabTrace = stage0ActTrace(afab);
    const naiveTrace = stage0ActTrace(naive);

    const L = F.layer(s, (ctx, p) => {
      const isNaive = p.st < 1.5;
      const curSched = isNaive ? naive : afab;
      const cells = toCells(curSched);
      const tSweep = isNaive
        ? 12
        : (p.st <= 2 ? F.lerp(4, 11, F.R(p, 1, 2))
          : (p.st <= 3 ? F.lerp(11, 21, F.R(p, 2, 3))
            : F.lerp(21, 33, F.R(p, 3, 4))));

      const badge = isNaive
        ? 'r = (p-1)/1 = 3.00 | f_bub = 75.0%'
        : 'r = (p-1)/m = 0.375 | f_bub = 27.3%';

      F.pipelineGrid(ctx, {
        x: 92, y: 62, w: 830, h: 190,
        stages: 4, slots: curSched.makespan, cells,
        tCur: tSweep, rowH: 38, gap: 7,
        stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
        badge,
      });

      // Stage-0 live activation occupancy chart underneath (h = 148 to match 5-row facts panel).
      drawActStrip(ctx, 92, 308, 526, 148, [
        { pts: isNaive ? naiveTrace : afabTrace, color: p.st >= 4.5 ? K.oom : K.act, width: 2.4 },
      ], 8, curSched.makespan, tSweep, isNaive ? 'peak = 1 mb' : 'peak = m = 8 mb');

      // Right facts panel contrasting both bubble conventions and peak memory (32 + 5*21 + 8 = 145 <= 148).
      const factRows = isNaive ? [
        ['Config (p, m)', 'p = 4, m = 1', K.hi],
        ['Ideal time t_id', '3.0 (t_f + t_b)', K.fwd],
        ['Bubble time t_pb', '9.0 = 3·(t_f+t_b)', K.bubble],
        ['Playbook r = t_pb/t_id', '3.00', K.bubble],
        ['Wall-clock f_bub', '75.0% idle', K.bubble],
      ] : [
        ['Config (p, m)', 'p = 4, m = 8', K.hi],
        ['Ideal / Makespan', '24.0 / 33.0', K.fwd],
        ['Playbook r = (p-1)/m', '3/8 = 0.375', K.ok],
        ['Wall-clock f_bub', '3/11 = 27.3%', K.ok],
        ['Stage-0 peak acts', '8 mb (O(m))', p.st >= 4.5 ? K.oom : K.act],
      ];
      F.facts(ctx, 634, 308, 288, factRows, {
        title: isNaive ? 'Naive PP (m = 1)' : 'AFAB / GPipe (m = 8)',
        size: 11.5, lh: 21, h: 148,
      });

      // Step 5 callout pointing to peak=8 explosion.
      F.fade(ctx, F.G(p, 5), () => {
        F.box(ctx, 250, 372, 174, 24, 'All 8 activations live', K.oom, { size: 11, bold: true, fillAlpha: 0.25, radius: 4 });
      });
    }, { st: 0 });

    s.step('Naive PP (m = 1, p = 4) executes one stage at a time, wasting 75.0% of cluster time in red idle bubbles.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Playbook bubble ratio r = t_pb / t_id = p - 1 = 3.00 measures idle overhead relative to ideal time, while wall-clock idle is (p - 1)/p = 75.0%.', t => {
      t.to(L, { st: 1 }, { dur: 0.6 });
      F.say(t, n, 'Keep both conventions distinct: r_bubble = (p - 1)/m can exceed 1.0, whereas wall-clock bubble (p - 1)/(m + p - 1) stays in [0, 1).');
    });
    s.step('Splitting the batch into m = 8 microbatches lets GPU 0 start F1 while GPU 1 runs F0, filling the forward pipeline.', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'AFAB runs all m = 8 forward microbatches first. Stage 0 ramps up live saved activations linearly from 1 toward 8.');
    });
    s.step('All m = 8 forwards complete before any backward starts, so every stage retains all 8 activation graphs simultaneously.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Notice the activation plateau on Stage 0: all 8 microbatches sit in HBM before B0 even reaches GPU 3.');
    });
    s.step('Backward sweeps back across GPUs 3 to 0, cutting total bubble from 75.0% down to 27.3% (r = 3/8 = 0.375).', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'AFAB shrinks bubble by m = 8x (r = 0.375, f_bubble = 27.3%) while preserving simple sequential forward-then-backward code.');
    });
    s.step('The catch: AFAB peak activation memory scales as O(m), triggering OOM whenever m is increased to suppress the bubble.', t => {
      t.to(L, { st: 5 }, { dur: 0.7 });
      F.say(t, n, 'Increasing m shrinks the bubble but explodes HBM linearly in m. To break this coupling, we must start backward early.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 3 (#s-1f1b-trace): 1F1B Code-Traced Schedule & Stage-0 Cap
   * ================================================================ */
  (function () {
    const code = {
      title: '1F1B worker loop (rank r)',
      lang: 'py',
      lines: [
        ['1', 'warmup = min(m, p - r)'],
        ['2', 'for i in range(warmup):'],
        ['3', '    live.append(fwd(mb_f)); mb_f += 1'],
        ['4', 'for _ in range(m - warmup):'],
        ['5', '    bwd(live.popleft()); mb_b += 1'],
        ['6', '    live.append(fwd(mb_f)); mb_f += 1'],
        ['7', 'while live:'],
        ['8', '    bwd(live.popleft()); mb_b += 1'],
      ],
      vars: {
        warmup: K.hi,
        live: K.act,
        mb_f: K.fwd,
        mb_b: K.bwd,
      },
    };
    const s = new Scene('#s-1f1b-trace', { code });
    F.title(s, 'One-Forward-One-Backward (1F1B): decoupling peak memory from m');
    const n = F.note(s, 'Stage 0 runs warmup = p - 0 = 4 forwards, filling its buffer to exactly p = 4 microbatches (half of AFAB).');

    const afab = D.schedules.afab_p4_m8;
    const f1b1 = D.schedules.f1b1_p4_m8;
    const afabTr = stage0ActTrace(afab);
    const f1b1Tr = stage0ActTrace(f1b1);

    const L = F.layer(s, (ctx, p) => {
      const sweepMap = [4, 10, 13, 24, 33, 33];
      const idx = Math.min(5, Math.floor(p.st));
      const frac = p.st - idx;
      const tCur = idx < 5 ? F.lerp(sweepMap[idx], sweepMap[idx + 1], frac) : 33;

      F.pipelineGrid(ctx, {
        x: 92, y: 60, w: 830, h: 190,
        stages: 4, slots: 33, cells: toCells(f1b1),
        tCur, rowH: 38, gap: 7,
        stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
        badge: '1F1B: r = 0.375 | f_bub = 27.3% | peak = p = 4',
      });

      // Stage-0 activation curve comparing AFAB (dashed red) vs 1F1B (solid teal), h = 148.
      drawActStrip(ctx, 92, 308, 536, 148, [
        { pts: afabTr, color: K.oom, width: 1.8, dash: [5, 4] },
        { pts: f1b1Tr, color: K.act, width: 2.6 },
      ], 8, 33, tCur, 'AFAB peak=8 vs 1F1B peak=4');

      // Legend for activation comparison inside facts box (32 + 5*21 + 8 = 145 <= 148).
      F.facts(ctx, 644, 308, 278, [
        ['Warmup on rank r', 'p - r (4,3,2,1)', K.hi],
        ['1F1B peak (Stage 0)', '4 mb (= p)', K.ok],
        ['AFAB peak (Stage 0)', '8 mb (= m)', K.oom],
        ['BF16 hooks ratio', '2.00x savings', K.ok],
        ['Bubble vs AFAB', 'Identical 27.3%', K.bwd],
      ], { title: 'Stage-0 memory & bubble', size: 11.5, lh: 21, h: 148 });

      // Highlight cap line y=4 on the strip chart.
      F.fade(ctx, F.G(p, 2), () => {
        const yCap = 308 + 18 + (148 - 32) * (1 - 4 / 8);
        F.seg(ctx, 138, yCap, 610, yCap, K.ok, { width: 1.3, dash: [4, 3] });
        F.tx(ctx, '1F1B cap = p = 4', 606, yCap - 9, { size: 10.5, color: K.ok, align: 'right', bold: true });
      });
    }, { st: 0 });

    s.step('Warmup phase on GPU 0 runs exactly p = 4 forwards (F0 to F3), reaching the p-microbatch activation cap.', {
      hl: ['1', '2', '3'], tok: ['warmup', 'live', 'mb_f'],
      watch: { rank: 0, warmup: 4, live: 4, mb_f: 4, mb_b: 0 },
      trace: 'GPU 0 warmup: <b>F0, F1, F2, F3</b> queued (<code>len(live) = 4 = p</code>).',
    }, t => {
      t.set(L, { st: 0 });
    });
    s.step('GPU 3 immediately launches B0 at t = 4 while GPU 0 pauses at its activation cap until B0 arrives at t = 10.', {
      hl: ['4', '5'], tok: ['live', 'mb_b'],
      watch: { rank: 0, warmup: 4, live: 4, mb_f: 4, mb_b: 0 },
      trace: 'GPU 3 runs <b>B0</b> at t=4 -> GPU 2 at t=6 -> GPU 1 at t=8 -> arrives at GPU 0 at t=10.',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'GPU 3 needs only 1 warmup forward before B0, releasing activations earliest; GPU 0 waits at cap = 4 until B0 returns.');
    });
    s.step('Steady state opens on GPU 0: B0 frees one activation slot (live drops 4 -> 3), immediately allowing F4 (live returns 3 -> 4).', {
      hl: ['4', '5', '6'], tok: ['live', 'mb_b', 'mb_f'],
      watch: { rank: 0, warmup: 4, live: 4, mb_f: 5, mb_b: 1 },
      trace: '1F1B steady step: <b>bwd(mb 0)</b> frees slot, <b>fwd(mb 4)</b> refills to <code>live = 4</code>.',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Every backward frees one activation graph right before the next forward allocates one, locking Stage 0 flat at p = 4.');
    });
    s.step('Steady 1F1B repeats through F7 and B3: every GPU alternates one backward and one forward with zero interior bubbles.', {
      hl: ['4', '5', '6'], tok: ['live', 'mb_b', 'mb_f'],
      watch: { rank: 0, warmup: 4, live: 4, mb_f: 8, mb_b: 4 },
      trace: 'Completed <b>F4..F7</b> interleaved with <b>B0..B3</b>; Stage-0 live activations never exceed 4.',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Compare the teal 1F1B curve against dashed red AFAB: identical throughput, half the peak Stage-0 activation memory.');
    });
    s.step('Cooldown drains remaining B4 to B7 across all GPUs, finishing at makespan 33.0, identical to AFAB.', {
      hl: ['7', '8'], tok: ['live', 'mb_b'],
      watch: { rank: 0, warmup: 4, live: 0, mb_f: 8, mb_b: 8 },
      trace: 'Cooldown drains <b>B4, B5, B6, B7</b>; <code>live = 0</code>, makespan = 33.0 (f_bub = 27.3%).',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, '1F1B finishes at the exact same makespan (33.0) as AFAB; the bubble fraction (p - 1)/(m + p - 1) is unchanged.');
    });
    s.step('Verified on Apple M3 Max PyTorch hooks: BF16 Stage-0 saved bytes drop exactly 2.00x (655 KB to 328 KB), unlocking larger m.', {
      hl: ['1', '5', '6'], tok: ['warmup', 'live'],
      watch: { rank: 0, warmup: 4, live: 0, mb_f: 8, mb_b: 8 },
      trace: 'PyTorch BF16 hooks: <b>AFAB 655,360 B</b> vs <b>1F1B 327,680 B</b> (exact 2.00x), grad parity 6.78e-7.',
    }, t => {
      t.to(L, { st: 5 }, { dur: 0.6 });
      F.say(t, n, 'Because memory no longer grows with m, 1F1B lets you raise m safely, indirectly shrinking (p - 1)/m.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 4 (#s-1f1b-scaling): Playbook 1F1B H100 Cluster Scaling
   * ================================================================ */
  (function () {
    const s = new Scene('#s-1f1b-scaling');
    F.title(s, 'Playbook 1F1B H100 cluster scaling: m = p - 1 versus m = 32 (tile 31)');
    const n = F.note(s, 'When m = p - 1, bubble ratio r = 1.00 (50% idle) holds p = 2 to 8 near 7,700 tok/s/GPU; crossing 1->2 nodes drops 14.9%.');

    const mp1 = D.playbook.h100_mp1;
    const m32 = D.playbook.h100_m32;

    const L = F.layer(s, (ctx, p) => {
      // Left plot: m = p - 1 (5 bars: PP=2,4,8,16,32).
      const AL = F.axes({
        x: 84, y: 84, w: 368, h: 254,
        xr: [0, 5], yr: [0, 17000],
        xt: [], yt: [0, 4000, 8000, 12000, 16000],
        fy: v => `${v / 1000}k`, ylab: 'Tokens / s / GPU', ylabDx: 44,
      });
      F.tx(ctx, 'm = p - 1 (fixed 50% theoretical bubble)', 268, 66, { size: 12.5, color: C.GREY_A, bold: true });
      AL.draw(ctx);

      const bw = 42;
      mp1.forEach((row, i) => {
        const cx = AL.x + (i + 0.5) * (AL.w / 5);
        const hBar = AL.y + AL.h - AL.Y(row.tok_s);
        const isCross = row.p >= 16;
        const col = isCross && p.st >= 1 ? K.comm : K.fwd;
        ctx.save();
        ctx.globalAlpha = 0.78; ctx.fillStyle = col;
        ctx.fillRect(cx - bw / 2, AL.Y(row.tok_s), bw, hBar);
        ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.4;
        ctx.strokeRect(cx - bw / 2, AL.Y(row.tok_s), bw, hBar);
        ctx.restore();
        F.tx(ctx, `p=${row.p}`, cx, AL.y + AL.h + 15, { size: 11.5, color: C.GREY_B, font: 'mono' });
        if (row.p === 16 && p.st >= 1) {
          F.tx(ctx, '-14.9%', cx, AL.Y(row.tok_s) - 12, { size: 11, color: K.ok, font: 'mono', bold: true });
        }
        if (row.p === 32 && p.st >= 1) {
          F.tx(ctx, '-44.3%', cx, AL.Y(row.tok_s) - 12, { size: 11, color: K.oom, font: 'mono', bold: true });
        }
      });

      // Right plot: m = 32 (5 bars + theoretical utilization curve).
      const AR = F.axes({
        x: 526, y: 84, w: 386, h: 254,
        xr: [0, 5], yr: [0, 17000],
        xt: [], yt: [0, 4000, 8000, 12000, 16000],
        fy: v => `${v / 1000}k`, ylab: 'Tokens / s / GPU', ylabDx: 44,
      });
      F.tx(ctx, 'm = 32 (fixed microbatch budget)', 719, 66, { size: 12.5, color: C.GREY_A, bold: true });
      AR.draw(ctx);

      const uR = F.G(p, 2);
      F.fade(ctx, Math.max(0.25, uR), () => {
        m32.forEach((row, i) => {
          const cx = AR.x + (i + 0.5) * (AR.w / 5);
          const hBar = AR.y + AR.h - AR.Y(row.tok_s);
          const col = row.p >= 16 ? K.bwd : K.act;
          ctx.save(); const a0 = ctx.globalAlpha;
          ctx.globalAlpha *= 0.78; ctx.fillStyle = col;
          ctx.fillRect(cx - bw / 2, AR.Y(row.tok_s), bw, hBar);
          ctx.globalAlpha = a0; ctx.strokeStyle = col; ctx.lineWidth = 1.4;
          ctx.strokeRect(cx - bw / 2, AR.Y(row.tok_s), bw, hBar);
          ctx.restore();
          F.tx(ctx, `p=${row.p}`, cx, AR.y + AR.h + 15, { size: 11.5, color: C.GREY_B, font: 'mono' });
          if (i > 0 && p.st >= 2) {
            F.tx(ctx, `${row.measured_drop_pct}%`, cx, AR.Y(row.tok_s) + 13, { size: 10.5, color: C.WHITE, font: 'mono', bold: true }); // inside the bar, clear of the theory curve
          }
        });
      });

      // Step 3+: Overlay theoretical bubble-limited curve scaled to p=2 anchor (15,300 / (32/33)).
      F.fade(ctx, F.G(p, 3), () => {
        const peakAnchor = 15300 / (32 / 33);
        const pts = m32.map((row, i) => [i + 0.5, peakAnchor * (row.util_theory_pct / 100)]);
        ctx.save();
        ctx.beginPath(); ctx.rect(AR.x, AR.y, AR.w, AR.h); ctx.clip();
        F.polyline(ctx, AR, pts, K.hi, { u: F.G(p, 3), width: 2.5, dots: true, r: 4.5 });
        ctx.restore();
        F.tx(ctx, 'Theory (1 - f_bub)', AR.x + AR.w - 6, AR.y + 16, { size: 11, color: K.hi, align: 'right', bold: true });
      });

      // Bottom comparison facts bar.
      F.facts(ctx, 84, 376, 828, [
        ['1 node -> 2 nodes (p=8 to p=16)', 'PP (m=p-1): -14.9% drop   vs   TP (Ch 3): ~-43% cliff', K.ok],
        ['Bubble wall at fixed m = 32', 'f_bubble grows: 3.0% (p=2) -> 17.9% (p=8) -> 49.2% (p=32)', K.bubble],
      ], { size: 11.5, lh: 24 });
    }, { st: 0 });

    s.step('Left: at m = p - 1, f_bubble = 50% holds throughput between 7,300 and 8,000 tok/s/GPU across p = 2, 4, and 8.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Crossing from 1 node (p = 8) to 2 nodes (p = 16) drops PP throughput by just 14.9%, versus 43% for cross-node TP.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At p = 8 to p = 16, PP loses 14.9% crossing nodes at a constant 50% bubble; TP lost about 43% in the same step.');
    });
    s.step('Right: raising microbatches to m = 32 doubles low-PP throughput to 15,300 tok/s/GPU at p = 2.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'With m = 32 >> p - 1, p = 2 reaches 97.0% theoretical utilization (only 3.0% bubble), doubling throughput.');
    });
    s.step('The bubble explains only part of the m = 32 collapse: at p = 32 the yellow curve predicts about 8,000 tok/s/GPU and the cluster gave about 3,700.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Global batch size caps m, so the bubble reaches 49.2% at p = 32. Something else costs as much again.');
    });
    s.step('To cut the bubble without blowing up global batch size, we must assign multiple virtual stages per GPU.', t => {
      t.to(L, { st: 4 }, { dur: 0.6 });
      F.say(t, n, 'Since m is bounded by global batch size, the lever left in (p - 1)/(v·m) is virtual stages v > 1.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 5 (#s-interleaved): Interleaved 1F1B (v=2) & PP=8 Spectrum
   * ================================================================ */
  (function () {
    const s = new Scene('#s-interleaved');
    F.title(s, 'Interleaved 1F1B: v virtual stages cut bubble by 1/v at v× P2P hops');
    const n = F.note(s, 'Assigning v = 2 non-contiguous model chunks per GPU turns the pipeline into a looping ring across 8 virtual stages.');

    const f1b1 = D.schedules.f1b1_p4_m8;
    const ilMg = D.schedules.il_mg_p4_m8_v2; // Genuine Megatron-LM Interleaved 1F1B (ms=28.5, peak=5.5)
    const spec = D.playbook.pp8_bubble_spectrum;

    const L = F.layer(s, (ctx, p) => {
      const showSpectrum = p.st >= 4.5;

      // Top schematic (Steps 0..4): Looping pipeline virtual-stage mapping.
      F.fade(ctx, showSpectrum ? 0 : 1, () => {
        const gX = [110, 310, 510, 710];
        for (let g = 0; g < 4; g++) {
          F.panel(ctx, gX[g], 68, 150, 68, { color: K.GPU[g], title: `GPU ${g}`, titleColor: K.GPU[g], titleSize: 12 });
          F.box(ctx, gX[g] + 8, 94, 62, 32, `Chunk ${g}`, K.fwd, { size: 11, fillAlpha: 0.28 });
          F.box(ctx, gX[g] + 80, 94, 62, 32, `Chunk ${g + 4}`, K.act, { size: 11, fillAlpha: 0.28 });
          if (g < 3) {
            F.vec(ctx, gX[g] + 152, 108, gX[g + 1] - 2, 108, K.comm, { width: 1.9, head: 6.5 });
          }
        }
        // Bow at y=68 with bend=16 arches UPWARD (x2 < x1) with apex at y=60, clear below label at y=44 (16 px gap).
        F.bow(ctx, gX[3] + 75, 68, gX[0] + 111, 68, K.hi, { bend: 16, width: 2.0, head: 7.5, dash: [5, 3] });
        F.tx(ctx, 'Loop-around P2P (Chunk 3 -> Chunk 4)', 480, 44, { size: 11, color: K.hi, bold: true });
      });

      // Main Gantt (Steps 0..4): Switch from v=1 (Step 1) to genuine Megatron Interleaved 1F1B (Steps 2..4).
      F.fade(ctx, showSpectrum ? 0 : 1, () => {
        const useV2 = p.st >= 1.5;
        const cur = useV2 ? ilMg : f1b1;
        const cells = toCells(cur, { chunkColors: true });
        const tCur = useV2 ? F.lerp(8, cur.makespan, F.R(p, 1.5, 2)) : 33;
        drawFracPipelineGrid(ctx, {
          x: 92, y: 156, w: 830,
          stages: 4, slots: 33, makespan: cur.makespan, subDiv: 2, cells,
          tCur, rowH: 38, gap: 7,
          stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
          badge: useV2 ? 'Megatron v=2: ms=28.5 | f_bub=15.8% | peak=5.5' : '1F1B v=1: ms=33.0 | f_bub=27.3% | peak=4.0',
        });

        // Bottom trade-off facts bar.
        F.facts(ctx, 92, 404, 830, [
          ['Bubble ratio (m ≥ p): (p-1)/(v·m)', useV2 ? 'v=1: 0.375 (27.3%)  ->  v=2: 0.1875 (15.8%)' : 'v=1 baseline: 0.375 (27.3% wall-clock bubble)', useV2 ? K.ok : K.bwd],
          ['P2P hops & Stage-0 peak acts', useV2 ? '14 hops (vs 6) | peak = 5.5 mb (O(p), not O(m))' : '2·(p - 1) = 6 boundary hops | peak = 4.0 mb', useV2 ? K.comm : K.hi],
        ], { size: 11.5, lh: 23 });
      });

      // Step 5: Playbook PP=8 bubble-size spectrum (tile 32) across (m, v) with valid m >= p iso-bubble pair.
      F.fade(ctx, showSpectrum ? 1 : 0, () => {
        const subset = [
          spec.find(x => x.m === 1 && x.v === 1),
          spec.find(x => x.m === 4 && x.v === 1),
          spec.find(x => x.m === 8 && x.v === 1),
          spec.find(x => x.m === 16 && x.v === 1),
          spec.find(x => x.m === 8 && x.v === 2),
          spec.find(x => x.m === 16 && x.v === 2),
          spec.find(x => x.m === 16 && x.v === 4),
          spec.find(x => x.m === 32 && x.v === 4),
          spec.find(x => x.m === 32 && x.v === 8),
        ];
        F.tx(ctx, 'Playbook PP = 8 bubble ratio r = (p - 1)/(v · m) spectrum (tile 32, exact for m ≥ p)', 480, 62, { size: 12.5, color: C.GREY_A, bold: true });
        const x0 = 210, wBar = 560, y0 = 86, rowH = 34;
        subset.forEach((item, i) => {
          const yy = y0 + i * rowH;
          const bw = Math.max(4, (item.r_bubble / 7.0) * wBar);
          const col = item.r_bubble > 1.0 ? K.oom : (item.r_bubble > 0.3 ? K.bwd : K.ok);
          F.tx(ctx, `m=${item.m}, v=${item.v}`, x0 - 14, yy + 12, { size: 12, color: C.GREY_A, align: 'right', font: 'mono' });
          ctx.save();
          ctx.fillStyle = '#121621'; ctx.fillRect(x0, yy + 2, wBar, 20);
          ctx.globalAlpha = 0.8; ctx.fillStyle = col; ctx.fillRect(x0, yy + 2, bw, 20);
          ctx.restore();
          const stat = `r = ${item.r_bubble.toFixed(2)}  (${item.f_bubble_pct.toFixed(1)}% idle)`;
          F.tx(ctx, stat, x0 + bw + 10, yy + 12, { size: 11.5, color: col, align: 'left', font: 'mono', bold: item.m === 32 && item.v === 8 });
        });
        F.tx(ctx, 'Valid m ≥ p iso-bubble pair: (m=16, v=1) and (m=8, v=2) both yield r = 7/16 = 0.44 (30.4% idle).', 480, 424, { size: 12, color: K.hi });
      });
    }, { st: 0 });

    s.step('Instead of contiguous slices, interleaved PP gives each GPU v = 2 non-contiguous model chunks connected by a loop-around.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Baseline v = 1 (1F1B) finishes at makespan 33.0 with 27.3% wall-clock bubble and 6 P2P boundary hops per microbatch.', t => {
      t.to(L, { st: 1 }, { dur: 0.6 });
      F.say(t, n, 'Baseline v = 1 takes 33.0 time units on p = 4, m = 8 because each stage runs full-height t_f and t_b blocks.');
    });
    s.step('Megatron-LM Interleaved 1F1B runs warmup chunks then genuinely alternates B and F in steady state at half-width 0.5 and 1.0.', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'Dark blue/orange mark chunk 0; teal/pink mark chunk 1. GPU 3 starts B0 at t = 4.0 while later forwards are still running.');
    });
    s.step('Megatron v = 2 finishes at exact makespan 28.5 (r = 3/16 = 0.1875, 15.8% idle) while keeping Stage-0 peak memory capped at 5.5 mb.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Exact half-slot bubble drops from 9.0 to 4.5 units (15.8% idle), with Stage-0 peak memory decoupled from m at 5.5 mb.');
    });
    s.step('The trade-off: each microbatch crosses 2·(v·p - 1) = 14 stage boundaries instead of 6, scaling P2P traffic linearly with v.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Increasing v cuts bubble by 1/v (when m ≥ p) while raising P2P communication by ~v times, creating an optimal v* on slow links.');
    });
    s.step('On PP = 8 (tile 32), valid m ≥ p pairs like (m=16, v=1) and (m=8, v=2) match at r = 0.44, down to 0.03 at m=32, v=8.', t => {
      t.to(L, { st: 5 }, { dur: 0.8 });
      F.say(t, n, 'For m ≥ p, doubling v cuts bubble identically to doubling m without growing global batch size, trading P2P hops for memory.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 6 (#s-llama3-df-bf): Llama 3.1 Depth-First vs Breadth-First
   * ================================================================ */
  (function () {
    const s = new Scene('#s-llama3-df-bf');
    F.title(s, 'Llama 3.1 tunable interleaved scheduling: depth-first (N=1) vs breadth-first (N=m)');
    const n = F.note(s, 'When multiple virtual stages are ready on a GPU, wave width N tunes between tight HBM caps and wide pipeline fill.');

    const df = D.schedules.il_df_p4_m8_v2; // N=1 (ms=38.0, 36.8%, peak=4.0)
    const mg = D.schedules.il_mg_p4_m8_v2; // N=4 (ms=28.5, 15.8%, peak=5.5)
    const bf = D.schedules.il_bf_p4_m8_v2; // N=8 (ms=28.5, 15.8%, peak=8.0)
    const trDf = stage0ActTrace(df);
    const trMg = stage0ActTrace(mg);
    const trBf = stage0ActTrace(bf);

    const L = F.layer(s, (ctx, p) => {
      const modeIdx = p.st < 1.5 ? 0 : (p.st < 2.5 ? 1 : (p.st < 3.5 ? 2 : 3));
      const cur = modeIdx === 0 ? df : (modeIdx === 1 ? mg : bf);
      const titles = [
        'Depth-first (N = 1): strict p = 4.0 mb memory cap, 36.8% bubble',
        'Megatron 1F1B (N = p = 4): exact 15.8% bubble at 5.5 mb peak',
        'Breadth-first (N = m = 8): 15.8% bubble, fewer switches, 8.0 mb peak',
        'Llama 3.1 memory-vs-bubble frontier across wave width N (p=4, m=8, v=2)',
      ];

      if (modeIdx < 3) {
        F.tx(ctx, titles[modeIdx], 480, 56, { size: 12.5, color: K.hi, bold: true });
        drawFracPipelineGrid(ctx, {
          x: 92, y: 74, w: 830,
          stages: 4, slots: 38, makespan: cur.makespan, subDiv: 2, cells: toCells(cur, { chunkColors: true }),
          rowH: 38, gap: 7,
          stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
          badge: `N=${cur.chunk_n}: ms=${cur.makespan.toFixed(1)} | f_bub=${(cur.f_bubble * 100).toFixed(1)}% | peak=${cur.peak_s0.toFixed(1)}`,
        });

        const traces = [
          { pts: trBf, color: K.oom, width: modeIdx === 2 ? 2.6 : 1.5, dash: modeIdx === 2 ? [] : [4, 3] },
          { pts: trMg, color: K.hi, width: modeIdx === 1 ? 2.6 : 1.5, dash: modeIdx === 1 ? [] : [4, 3] },
          { pts: trDf, color: K.ok, width: modeIdx === 0 ? 2.6 : 1.5, dash: modeIdx === 0 ? [] : [4, 3] },
        ];
        drawActStrip(ctx, 92, 318, 536, 134, traces, 8, 38, 38, 'Green N=1 | Gold N=4 | Red N=8');

        F.facts(ctx, 644, 318, 278, [
          ['Wave width N', `N = ${cur.chunk_n} of m = 8`, K.hi],
          ['Makespan', `${cur.makespan.toFixed(1)} (ideal 24.0)`, K.fwd],
          ['Wall-clock bubble', `${(cur.f_bubble * 100).toFixed(1)}%`, cur.f_bubble < 0.2 ? K.ok : K.bwd],
          ['Stage-0 peak acts', `${cur.peak_s0.toFixed(1)} mb eq.`, cur.peak_s0 <= 5.5 ? K.ok : K.oom],
        ], { title: 'Active N trade-off', size: 11.5, lh: 22, h: 134 });
      } else {
        // Step 4: Clean Pareto trade-off scatter plot (Peak Stage-0 Memory vs Wall-Clock Bubble %).
        const A = F.axes({
          x: 104, y: 86, w: 446, h: 300,
          xr: [3.0, 9.0], yr: [10, 42],
          xt: [4, 5, 6, 7, 8], yt: [15, 20, 25, 30, 35, 40],
          fy: v => `${v}%`, xlab: 'Stage-0 peak activations (microbatch equivalents)', ylab: 'Wall-clock bubble (%)', ylabDx: 48,
        });
        F.tx(ctx, titles[3], 480, 62, { size: 13, color: C.GREY_A, bold: true });
        A.draw(ctx);

        const pts = [
          { x: df.peak_s0, y: df.f_bubble * 100, lbl: 'Depth-first (N=1)', col: K.ok, dx: 10, dy: -10 },
          { x: mg.peak_s0, y: mg.f_bubble * 100, lbl: 'Megatron (N=p=4)', col: K.hi, dx: 10, dy: -16 },
          { x: bf.peak_s0, y: bf.f_bubble * 100, lbl: 'Breadth-first (N=m=8)', col: K.oom, dx: -12, dy: 18 },
        ];
        F.polyline(ctx, A, pts.map(q => [q.x, q.y]), C.GREY_B, { width: 2, dash: [5, 3] });
        pts.forEach(q => {
          F.dot(ctx, A.X(q.x), A.Y(q.y), q.col, 7);
          F.tx(ctx, q.lbl, A.X(q.x) + q.dx, A.Y(q.y) + q.dy, { size: 12, color: q.col, align: q.dx < 0 ? 'right' : 'left', bold: true });
        });
        // Annotate 1F1B v=1 reference point (peak=4, bubble=27.3%) cleanly to the left of the dot, clear of the polyline.
        F.dot(ctx, A.X(4.0), A.Y(27.27), K.fwd, 5.5, { hollow: true, width: 2.2 });
        F.tx(ctx, '1F1B (v=1)', A.X(4.0) - 10, A.Y(27.27) + 3, { size: 11, color: K.fwd, align: 'right' });

        F.facts(ctx, 588, 106, 336, [
          ['Depth-first (N = 1)', '4.0 mb | 36.8% bub', K.ok],
          ['Megatron (N = 4)', '5.5 mb | 15.8% bub', K.hi],
          ['Breadth-first (N = 8)', '8.0 mb | 15.8% bub', K.oom],
          ['1F1B ref (v = 1)', '4.0 mb | 27.3% bub', K.fwd],
          ['Llama 3.1 insight', 'Tune N to HBM slack', K.act],
        ], { title: 'Measured p=4, m=8, v=2 frontier', size: 11.5, lh: 26 });
      }
    }, { st: 0 });

    s.step('Depth-first (N = 1) pushes earlier microbatches through deeper chunks first, holding Stage-0 memory strictly at p = 4.0 mb.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Strict N = 1 protects tight HBM budgets, but capping chunk admissions opens wave gaps (makespan 38.0, 36.8% idle).', t => {
      t.to(L, { st: 1 }, { dur: 0.6 });
      F.say(t, n, 'Closing each microbatch before admitting the next keeps live activations minimal at the cost of wave stalls.');
    });
    s.step('Megatron 1F1B (N = p = 4) hits the exact 15.8% theoretical bubble bound (makespan 28.5) at O(p) peak memory 5.5 mb.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'At N = p = 4, peak Stage-0 memory stays flat at 5.5 mb even if m grows to 16, matching Narayanan et al. exactly.');
    });
    s.step('Breadth-first (N = m = 8) fills every GPU with all m forwards per chunk, cutting chunk switches for FSDP overlap at 8.0 mb.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Breadth-first matches the 15.8% bubble bound with fewer virtual-stage switches (better DP/FSDP overlap) at O(m) memory.');
    });
    s.step('Llama 3.1 exposes N as a continuous dial between strict memory caps (N < p) and wide FSDP-friendly waves (N ≥ p).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'The Pareto frontier makes Llama 3.1 tuning concrete: raise N from 1 toward p and m as HBM headroom permits.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 7 (#s-zero-bubble): B/W Split Computation Graph & ZB-H1/H2
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero-bubble');
    F.title(s, 'Zero Bubble (Qi et al. 2024): splitting backward into B and W fills the tail');
    const n = F.note(s, 'Backward through a linear layer decomposes into two independent GEMMs: input gradient B and weight gradient W.');

    const f1b1 = D.schedules.f1b1_p4_m8;
    const z1 = D.schedules.zb_h1_p4_m8;
    const z2 = D.schedules.zb_h2_p4_m8;

    const L = F.layer(s, (ctx, p) => {
      const showDag = p.st < 1.5;

      // Steps 0..1: Computation graph DAG (Figure 1, tile 33).
      F.fade(ctx, showDag ? 1 : 0, () => {
        F.panel(ctx, 72, 66, 250, 310, { color: K.fwd, title: 'Forward pass (F)', titleColor: K.fwd });
        F.box(ctx, 134, 114, 126, 44, 'z = W · x', K.fwd, { font: 'math', size: 13.5, sub: 'save x for W' });
        F.vec(ctx, 197, 160, 197, 206, K.fwd, { width: 2.2 });
        F.box(ctx, 134, 210, 126, 44, 'y = σ(z)', K.fwd, { font: 'math', size: 13.5, sub: 'save z for B' });
        F.vec(ctx, 197, 256, 197, 304, K.comm, { width: 2.2 });
        F.tx(ctx, 'Send y to stage r + 1', 197, 326, { size: 12, color: K.comm, bold: true });

        F.panel(ctx, 354, 66, 252, 310, { color: K.bwd, title: 'Backward input (B) · critical', titleColor: K.bwd });
        F.tx(ctx, 'Recv ∇_{y}L from stage r + 1', 480, 108, { size: 12, color: K.bwd, font: 'math' });
        F.vec(ctx, 480, 122, 480, 152, K.bwd, { width: 2.2 });
        F.box(ctx, 392, 156, 176, 44, '∇_{z}L = σ\'(z) ⊙ ∇_{y}L', K.bwd, { font: 'math', size: 12.5 });
        F.vec(ctx, 480, 202, 480, 240, K.bwd, { width: 2.2 });
        F.box(ctx, 392, 244, 176, 44, '∇_{x}L = W^{T} ∇_{z}L', K.bwd, { font: 'math', size: 13, sub: 'send to r - 1 first' });
        F.vec(ctx, 480, 290, 480, 326, K.oom, { width: 2.4 });
        F.tx(ctx, 'Unblocks stage r - 1', 480, 344, { size: 12, color: K.oom, bold: true });

        F.panel(ctx, 638, 66, 252, 310, { color: K.wgrad, title: 'Backward weight (W) · flexible', titleColor: K.wgrad });
        F.vec(ctx, 570, 178, 676, 178, K.wgrad, { width: 2.2, dash: [5, 3] });
        F.tx(ctx, 'from the queue (x, ∇_{z}L)', 765, 140, { size: 11, color: K.wgrad, font: 'math' });
        F.box(ctx, 678, 156, 174, 48, '∇_{W}L = ∇_{z}L · x^{T}', K.wgrad, { font: 'math', size: 13, sub: 'off critical path' });
        F.fade(ctx, F.G(p, 1), () => {
          F.box(ctx, 668, 242, 194, 62, 'Schedule anywhere', K.ok, {
            size: 12.5, bold: true, fillAlpha: 0.22, sub: 'before optimizer step',
          });
          F.vec(ctx, 765, 206, 765, 240, K.ok, { width: 2.2 });
        });

        F.facts(ctx, 72, 394, 818, [
          ['Critical path latency per stage', 'Coarse 1F1B: t_B + t_W = 2.0  ->  Split B only: t_B = 1.0 (2x faster)', K.ok],
          ['PyTorch parity (ch05_examples.py)', 'Matches autograd: 4.16e-7 (FP32), 1.09e-15 (FP64)', K.wgrad],
        ], { size: 11.5, lh: 23 });
      });

      // Steps 2..5: Pipeline grid progression 1F1B -> ZB-H1 -> ZB-H2.
      F.fade(ctx, showDag ? 0 : 1, () => {
        const cur = p.st < 2.5 ? f1b1 : (p.st < 4.0 ? z1 : z2);
        const tag = p.st < 2.5
          ? '1F1B baseline: coarse B+W (ms = 33.0, f_bub = 27.3%, peak = 4)'
          : (p.st < 4.0
            ? 'ZB-H1: W fills tail at same peak = 4 (ms = 27.0, f_bub = 11.1%)'
            : 'ZB-H2: zero steady-state bubble (GPU 0 ends at t = 24.0 = ideal, peak = 7)');
        F.tx(ctx, tag, 480, 56, { size: 12.5, color: K.hi, bold: true });
        const resG = F.pipelineGrid(ctx, {
          x: 92, y: 74, w: 830, h: 204,
          stages: 4, slots: 33, cells: toCells(cur),
          rowH: 42, gap: 8,
          stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
          showSummary: false,
        });
        // Custom compact legend & right-aligned green/red badge with >= 140 px clearance.
        const sy = resG.footY + 24;
        const legItems = [
          ['Forward (F)', K.fwd], ['Backward (B)', K.bwd],
          ...(p.st >= 2.5 ? [['Weight grad (W)', K.wgrad]] : []),
          ['Bubble', K.bubble],
        ];
        let lx = 92;
        legItems.forEach(([name, col]) => {
          ctx.save(); ctx.fillStyle = col; ctx.fillRect(lx, sy - 6, 11, 11); ctx.restore();
          const wid = F.tx(ctx, name, lx + 15, sy + 1, { size: 11.5, color: C.GREY_A, align: 'left' });
          lx += wid + 24;
        });
        const badgeText = p.st < 2.5
          ? 'ms = 33 | f_bub = 27.3%'
          : (p.st < 4.0
            ? 'ms = 27 | f_bub = 11.1%'
            : 'period = 24 (0.0% steady) | span = 27');
        const badgeCol = p.st < 2.5 ? K.bubble : K.ok;
        F.tx(ctx, badgeText, 92 + 830, sy + 1, { size: 12, color: badgeCol, align: 'right', font: 'mono', bold: true });

        // Comparison summary bar at bottom.
        F.facts(ctx, 92, 344, 830, [
          ['1F1B (coarse B+W)', 'makespan = 33 | bubble = 9.0 (27.3%) | Stage-0 peak = 4', K.bwd],
          ['ZB-H1 (strict 1F1B F->B cap)', 'makespan = 27 | bubble = 3.0 (11.1%) | Stage-0 peak = 4', p.st >= 2.5 && p.st < 4.5 ? K.ok : C.GREY_B],
          ['ZB-H2 (extra warmup forwards)', 'period = 24 (0.0% steady, span 27) | Stage-0 peak = 7', p.st >= 4.0 ? K.ok : C.GREY_B],
        ], { title: 'Zero-Bubble progression on p = 4, m = 8 (t_F = t_B = t_W = 1, t_ideal = 24)', size: 11.5, lh: 24 });
      });
    }, { st: 0 });

    s.step('Backward through y = σ(Wx) splits into two separate matrix multiplications: B (input gradient) and W (weight gradient).', t => {
      t.set(L, { st: 0 });
    });
    s.step('Only B lies on the inter-stage critical path; W can be deferred into any later idle slot before the optimizer step.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Splitting B from W cuts backward handoff latency in half (t_B = 1 instead of 2) and creates purple W blocks to pack bubbles.');
    });
    s.step('Reference 1F1B keeps B and W fused (dur = 2), leaving 9.0 units of red bubble (27.3%) across warmup and cooldown.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'In standard 1F1B, B0 cannot reach GPU 0 until t = 10, and GPUs 1 to 3 sit idle during the long cooldown tail.');
    });
    s.step('ZB-H1 keeps Stage-0 pending-B activations at p = 4 while packing W into the tail, cutting makespan from 33 to 27 (11.1% idle).', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'ZB-H1 cuts bubble time by two-thirds (9.0 down to 3.0, 11.1% idle) while keeping F-to-B peak activations at p = 4.');
    });
    s.step('ZB-H2 injects extra warmup forwards so GPU 0 finishes at t = 24.0 (0.0% steady-state staggered bubble across iterations).', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'Every GPU runs 24 contiguous ticks with zero interior gaps; staggering the optimizer step achieves 0.0% steady-state bubble.');
    });
    s.step('At DeepSeek-V3 scale (p = 8, m = 20), ZB-H1 drops bubble from 25.9% to 10.4% (7/67) and ZB-H2 reaches 0.0% steady-state.', t => {
      t.to(L, { st: 5 }, { dur: 0.6 });
      F.say(t, n, 'Even ZB-H2 still pays the single-iteration warmup triangle from one end. DualPipe attacks both ends simultaneously.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 8 (#s-dualpipe): DeepSeek-V3 DualPipe Bidirectional Overlap
   * ================================================================ */
  (function () {
    const s = new Scene('#s-dualpipe');
    F.title(s, 'DeepSeek-V3 DualPipe: bidirectional streams, F+B overlap, and 2× weights');
    const n = F.note(s, 'DualPipe feeds microbatches simultaneously from GPU 0 -> 3 (Stream 0) and GPU 3 -> 0 (Stream 1), halving pipeline warmup depth.');

    const dp = D.schedules.dualpipe_p4_m8;
    const v3 = D.exhaustive.v3_scale_p8_m20;

    const L = F.layer(s, (ctx, p) => {
      // Top bidirectional cluster topology strip (y = 48..114, clear above pill at y = 120).
      const gX = [108, 308, 508, 708];
      for (let g = 0; g < 4; g++) {
        F.panel(ctx, gX[g], 48, 154, 66, { color: K.GPU[g], title: `GPU ${g}`, titleColor: K.GPU[g], titleSize: 12 });
        F.box(ctx, gX[g] + 8, 74, 66, 32, `S0: L${g}`, K.fwd, { size: 11, fillAlpha: 0.28 });
        F.box(ctx, gX[g] + 80, 74, 66, 32, `S1: L${3 - g}`, K.act, { size: 11, fillAlpha: 0.28 });
        if (g < 3) {
          F.vec(ctx, gX[g] + 156, 84, gX[g + 1] - 2, 84, K.fwd, { width: 2.0, head: 6.5 });
          F.vec(ctx, gX[g + 1] - 2, 98, gX[g] + 156, 98, K.act, { width: 2.0, head: 6.5 });
        }
      }
      F.tx(ctx, 'Stream 0 ->', 52, 84, { size: 11, color: K.fwd, bold: true });
      F.tx(ctx, '<- Stream 1', 908, 98, { size: 11, color: K.act, bold: true });

      // Middle: DualPipe Gantt chart (y = 148..322, rowH = 36, gap = 6).
      const tCur = p.st < 1 ? 8 : (p.st < 2 ? 17 : 25);
      const cells = toCells(dp, { dualColors: true });
      F.pipelineGrid(ctx, {
        x: 92, y: 148, w: 830, h: 174,
        stages: 4, slots: 25, cells,
        tCur, rowH: 36, gap: 6,
        stageLabels: ['GPU 0', 'GPU 1', 'GPU 2', 'GPU 3'],
        badge: 'DualPipe: ms = 25 | f_bub = 4.0% | peak = 4',
      });

      F.fade(ctx, F.G(p, 2), () => {
        // Steady-state green dashed border (y = 144..314) cleanly BELOW the pill at y = 120..138!
        const sx = 92 + (8 / 25) * 830;
        const sw = (10 / 25) * 830;
        ctx.save();
        ctx.strokeStyle = K.ok; ctx.lineWidth = 2.0; ctx.setLineDash([6, 4]);
        ctx.strokeRect(sx, 144, sw, 172);
        ctx.restore();
        F.box(ctx, sx + sw / 2 - 98, 120, 196, 18, 'F&B + All-to-All overlap', K.ok, {
          size: 11, bold: true, fillAlpha: 0.3, radius: 4,
        });
      });

      // Bottom comparison facts (y = 366, h = 106 -> 32 + 3*21 + 8 = 103 <= 106, clear above note at 504).
      F.facts(ctx, 92, 366, 420, [
        ['1F1B (p=8, m=20)', `ms=${v3['1f1b'].makespan} | ${(v3['1f1b'].f_bubble * 100).toFixed(1)}% bubble`, K.bwd],
        ['ZB-H1 / ZB-H2', `${(v3.zb_h1.f_bubble * 100).toFixed(1)}% / 0.0% steady`, K.wgrad],
        ['DualPipe (p=8, m=20)', `ms=${v3.dualpipe.makespan} | ${(v3.dualpipe.f_bubble * 100).toFixed(1)}% (peak=8)`, K.ok],
      ], { title: 'Our schedules at p = 8, m = 20', size: 11.5, lh: 21, h: 106 });

      F.facts(ctx, 528, 366, 394, [
        ['Weight memory cost', '2× stage weights (S0 + S1)', p.st >= 3 ? K.oom : K.param],
        ['Stage-0 peak acts', 'O(p) bounded (≤ p + 1)', K.act],
        ['Mitigating 2× weights', 'Large EP size or ZeRO-1', K.hi],
      ], { title: 'DualPipe engineering trade-off', size: 11.5, lh: 21, h: 106 });
    }, { st: 0 });

    s.step('DualPipe mirrors model stages across the cluster: GPU r holds stage r for Stream 0 and stage p - 1 - r for Stream 1.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Both ends warm up simultaneously, so forward streams cross in the middle and immediately feed backward into steady state.', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Blue/orange show Stream 0 (F/B), teal/pink show Stream 1 (F/B), and purple W blocks fill every remaining idle slot.');
    });
    s.step('In the green steady zone, every GPU alternates forward and backward chunks of opposite streams. DeepSeek-V3 runs such pairs together to hide PP P2P and MoE All-to-All communication.', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'DeepSeek-V3 schedules opposite-stream F and B chunks together so attention/MLP compute hides cross-node All-to-All.');
    });
    s.step('Our greedy two-stream schedule reaches makespan 25.0 at p = 4, m = 8 (4.0% bubble) and 4.8% at p = 8, m = 20. DeepSeek’s own formula gives 7.7% and 9.1%.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'The price is 2x parameter storage per GPU (holding both Stream 0 and Stream 1 stages) unless sharded across DP/ZeRO-1.');
    });
    s.step('With Zero Bubble and DualPipe, pipeline parallelism scales across multi-node clusters at near-zero idle overhead.', t => {
      t.to(L, { st: 4 }, { dur: 0.6 });
      F.say(t, n, 'Next chapter: combining Pipeline Parallelism with Expert Parallelism, TP, CP, and ZeRO into full 5D training.');
    });
    s.done();
  })();
})();
