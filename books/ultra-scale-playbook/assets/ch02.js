/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 2 animated scenes.
 * 9 scenes, 42 steps covering Data Parallelism (naive DP, backward AllReduce overlap,
 * gradient bucketing, no_sync + gradient accumulation, GBS & H100 scaling wall) and
 * ZeRO Stages 1, 2, and 3 / FSDP (memory sharding, ReduceScatter + AllGather, prefetching,
 * and the unsharded activation wall).
 * Requires engine/scene.js, assets/fig.js (UspFig), and assets/ch02-data.js (window.CH02).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig, K = F.K;
  const { clamp, lerp, G, W, Bt } = F;

  /* Helper: draw ring collective arrows cleanly below a shardGrid (never overlapping GPU boxes) */
  function drawCommStrip(ctx, x, w, nGpus, colGap, cy, type, color, label) {
    const colW = (w - colGap * (nGpus - 1)) / nGpus;
    const centers = Array.from({ length: nGpus }, (_, g) => x + g * (colW + colGap) + colW / 2);
    if (type === 'allgather' || type === 'allreduce') {
      for (let g = 0; g < nGpus - 1; g++) {
        F.bow(ctx, centers[g], cy, centers[g + 1], cy, color, { bend: 12, width: 2, head: 7 });
        F.bow(ctx, centers[g + 1], cy, centers[g], cy, color, { bend: 12, width: 2, head: 7 });
      }
    } else if (type === 'reducescatter') {
      for (let g = 0; g < nGpus - 1; g++) {
        F.bow(ctx, centers[g], cy, centers[g + 1], cy, color, { bend: 12, width: 2, head: 7 });
      }
      F.bow(ctx, centers[nGpus - 1], cy, centers[0], cy, color, { bend: -24, width: 2, head: 7 });
    }
    if (label) F.tx(ctx, label, x + w / 2, cy + 28, { size: 12, color, bold: true });
  }

  /* ================================================================
   * Scene 1 (#s-naive-dp): Replicated Data Parallelism & naive blocking sync
   * ================================================================ */
  (function () {
    const s = new Scene('#s-naive-dp');
    F.title(s, 'Data Parallelism: replicated weights, distinct micro-batches, blocking AllReduce');
    const n = F.note(s, 'Each GPU holds a full model copy, computes distinct gradients, and stalls during blocking AllReduce.');
    const L = F.layer(s, (ctx, p) => {
      const gpus = ['GPU 0', 'GPU 1', 'GPU 2'];
      const mbLabels = ['MB_{0}', 'MB_{1}', 'MB_{2}'];
      const gradLabels = ['g^{(0)}', 'g^{(1)}', 'g^{(2)}'];
      const x0 = 56, colW = 260, gap = 34, yTop = 54, hTop = 188;

      // Top panel: 3 GPU replicas
      for (let g = 0; g < 3; g++) {
        const gx = x0 + g * (colW + gap);
        const gCol = K.GPU[g];
        F.panel(ctx, gx, yTop, colW, hTop, {
          color: gCol, fill: gCol, fillAlpha: 0.05,
          title: `${gpus[g]}  (replica ${g})`, titleColor: gCol, titleSize: 13,
        });
        // Micro-batch input pill
        const mbHi = W(p, 0) * 0.4 + W(p, 1);
        F.box(ctx, gx + 14, yTop + 34, 70, 34, mbLabels[g], K.act, {
          font: 'math', size: 13, fillAlpha: 0.16 + 0.18 * mbHi,
        });
        F.vec(ctx, gx + 88, yTop + 51, gx + 112, yTop + 51, K.fwd, { width: 2, head: 7 });
        // 3 replicated layers inside each GPU
        for (let l = 0; l < 3; l++) {
          const lx = gx + 116 + l * 44;
          const synced = G(p, 4);
          F.box(ctx, lx, yTop + 34, 38, 34, `L_{${l}}`, synced > 0.5 ? K.ok : K.param, {
            font: 'math', size: 12, fillAlpha: 0.24,
          });
        }
        // Forward / Backward directional arrows
        F.vec(ctx, gx + 116, yTop + 82, gx + 240, yTop + 82, K.fwd, { width: 1.8, head: 6.5 });
        F.tx(ctx, 'Fwd', gx + 178, yTop + 75, { size: 10.5, color: K.fwd });
        F.vec(ctx, gx + 240, yTop + 102, gx + 116, yTop + 102, K.bwd, { width: 1.8, head: 6.5 });
        F.tx(ctx, 'Bwd', gx + 178, yTop + 113, { size: 10.5, color: K.bwd });

        // Local gradient vs averaged gradient box
        const avgDone = G(p, 3);
        const gTxt = avgDone > 0.5 ? 'ḡ = (g^{(0)}+g^{(1)}+g^{(2)})/3' : `local ${gradLabels[g]}`;
        const gBoxCol = avgDone > 0.5 ? K.ok : K.grad;
        F.box(ctx, gx + 14, yTop + 128, colW - 28, 42, gTxt, gBoxCol, {
          font: 'math', size: avgDone > 0.5 ? 11.5 : 13, fillAlpha: 0.22,
          sub: avgDone > 0.5 ? 'identical across all ranks' : 'differs across micro-batches',
          subSize: 10.5,
        });
      }

      // AllReduce ring arrows between GPUs (visible at poster and steps 2-3)
      const commVis = Math.max(W(p, 0) * 0.85, Bt(p, 2, 3));
      F.fade(ctx, commVis, () => {
        const cy = yTop + 198;
        F.bow(ctx, x0 + colW / 2, cy, x0 + colW + gap + colW / 2, cy, K.comm, { bend: 14, width: 2.1, head: 7 });
        F.bow(ctx, x0 + colW + gap + colW / 2, cy, x0 + 2 * (colW + gap) + colW / 2, cy, K.comm, { bend: 14, width: 2.1, head: 7 });
        F.bow(ctx, x0 + 2 * (colW + gap) + colW / 2, cy, x0 + colW / 2, cy, K.comm, { bend: -36, width: 2.1, head: 7 });
        F.tx(ctx, 'Blocking AllReduce (2Ψ elements across ring)', 480, cy + 31, { size: 12.5, color: K.comm, bold: true });
      });

      // Bottom panel: Naive DP timeline matching p-11.png
      const tCur = p.st < 0.5 ? 10.5 : p.st < 1.5 ? 6.0 : p.st < 2.5 ? 8.8 : 10.5;
      const lanes = [
        {
          name: 'GPU Compute', color: K.fwd,
          blocks: [
            { t0: 0.0, t1: 0.9, label: 'F0', kind: 'fwd' },
            { t0: 0.9, t1: 1.8, label: 'F1', kind: 'fwd' },
            { t0: 1.8, t1: 2.7, label: 'F2', kind: 'fwd' },
            { t0: 2.7, t1: 3.8, label: 'B2', kind: 'bwd' },
            { t0: 3.8, t1: 4.9, label: 'B1', kind: 'bwd' },
            { t0: 4.9, t1: 6.0, label: 'B0', kind: 'bwd' },
            { t0: 8.8, t1: 9.5, label: 'Opt', kind: 'opt' },
            { t0: 9.5, t1: 10.4, label: 'F0', kind: 'fwd' },
          ],
        },
        {
          name: 'GPU Comm', color: K.comm,
          blocks: [
            { t0: 6.0, t1: 8.8, label: 'AllReduce (full model)', kind: 'comm' },
          ],
        },
      ];
      const stalls = (p.st < 0.5 || p.st >= 2.0)
        ? [{ lane: 0, t0: 6.0, t1: 8.8, label: 'Exposed idle stall' }]
        : [];
      F.overlapTimeline(ctx, {
        x: 56, y: 296, w: 848, labelW: 112, laneH: 44, gap: 18,
        t0: 0, t1: 10.5, tCur, lanes, stalls,
        deps: [{ fromLane: 0, fromT: 6.0, toLane: 1, toT: 6.0, color: K.comm }],
        tLabel: 'wall-clock step time',
      });

      // Summary metric callout when stall is highlighted
      F.fade(ctx, G(p, 3), () => {
        F.box(ctx, 636, 443, 268, 28, 'Zero overlap: T_{step} = T_{fwd} + T_{bwd} + T_{AR} + T_{opt}', K.oom, {
          size: 11, fillAlpha: 0.16, radius: 5,
        });
      });
    }, { st: 0 });

    s.step('Poster view of naive Data Parallelism: three GPUs hold full replicas of layers L0 to L2, process distinct micro-batches, and pause compute for a blocking AllReduce.', t => { t.mark(); });
    s.step('Step 1: each replica runs forward and backward on its own micro-batch (MB0, MB1, MB2), producing distinct local gradients g(0), g(1), and g(2).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Distinct micro-batches produce distinct local gradients; without synchronization, the replicas would diverge.');
      t.mark();
    });
    s.step('Step 2: naive DP waits until backward layer B0 completes before launching a single AllReduce across all ranks.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Waiting for the full backward pass leaves the network link idle during compute and the SMs idle during sync.');
      t.mark();
    });
    s.step('Step 3: the compute stream stalls for the entire AllReduce duration while averaging gradients into the shared mean ḡ.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Every GPU receives the exact average gradient ḡ, but pays a full unoverlapped communication stall.');
      t.mark();
    });
    s.step('Step 4: each rank applies an identical optimizer update, keeping all model replicas bit-aligned entering the next forward pass.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Replicas stay synchronized, yet sequential compute-then-comm wastes expensive GPU cycles.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 2 (#s-overlap): Backward hooks + gradient bucketing (with code)
   * ================================================================ */
  (function () {
    const D = window.CH02.c3_bucketing;
    const s = new Scene('#s-overlap', {
      code: {
        title: 'Bucketed backward hook (PyTorch)',
        lang: 'py',
        lines: [
          ['1', 'for b_idx, bucket in enumerate(buckets):'],
          ['2', '  for p in bucket:'],
          ['3', '    p.register_post_accumulate_grad_hook(hook)'],
          ['4', 'def hook(param):'],
          ['5', '  buf[b_idx][off:off+sz].copy_(param.grad)'],
          ['6', '  pending[b_idx] -= 1'],
          ['7', '  if pending[b_idx] == 0:'],
          ['8', '    dist.all_reduce(buf[b_idx], async_op=True)'],
        ],
        vars: {
          bucket: K.param,
          param: K.grad,
          buf: K.comm,
          pending: K.hi,
        },
      },
    });
    F.title(s, 'Optimizations 1 and 2: backward AllReduce overlap and gradient bucketing');
    const n = F.note(s, 'Launching bucketed AllReduces during backward hides most communication while amortizing launch latency.');
    const L = F.layer(s, (ctx, p) => {
      // Compare 3 schedules stacked cleanly: (A) Per-param hooks vs (B) Bucketed DP + (C) Alpha-beta bucket curve
      const mode = p.st < 1.5 ? 'both' : p.st < 2.5 ? 'hooks' : 'bucket';

      // Top timeline: Per-parameter async hooks (p-12.png top diagram)
      const hookAlpha = p.st < 0.5 ? 1 : p.st < 2.5 ? 1 : 0.35;
      F.fade(ctx, hookAlpha, () => {
        F.tx(ctx, 'Optimization 1: per-parameter async hooks (many tiny AllReduces pay launch latency α each)', 480, 52, {
          size: 12.5, color: K.grad, bold: true,
        });
        const tinyBlocks = [];
        for (let l = 2; l >= 0; l--) {
          // One queue on the communication stream: it runs on after B0 and ends with the latency tail at 7.95.
          for (let k = 0; k < 4; k++) {
            const t0 = 3.05 + ((2 - l) * 4 + k) * 0.41;
            tinyBlocks.push({
              t0, t1: t0 + 0.38,
              label: String(l), kind: 'comm', size: 10,
            });
          }
        }
        F.overlapTimeline(ctx, {
          x: 34, y: 64, w: 892, labelW: 104, laneH: 30, gap: 8,
          t0: 0, t1: 10.5,
          lanes: [
            {
              name: 'Compute', color: K.fwd,
              blocks: [
                { t0: 0.0, t1: 0.85, label: 'F0', kind: 'fwd' },
                { t0: 0.85, t1: 1.7, label: 'F1', kind: 'fwd' },
                { t0: 1.7, t1: 2.55, label: 'F2', kind: 'fwd' },
                { t0: 2.55, t1: 3.9, label: 'B2', kind: 'bwd' },
                { t0: 3.9, t1: 5.25, label: 'B1', kind: 'bwd' },
                { t0: 5.25, t1: 6.6, label: 'B0', kind: 'bwd' },
                { t0: 7.95, t1: 8.65, label: 'Opt', kind: 'opt' },
              ],
            },
            { name: 'Per-param', color: K.comm, blocks: tinyBlocks },
          ],
          stalls: [{ lane: 0, t0: 6.6, t1: 7.95, label: 'α latency tail' }],
          tLabel: 'time (320 tiny collectives in 8B)',
        });
      });

      // Middle timeline: Bucketed DP (p-12.png bottom diagram)
      const buckAlpha = p.st < 0.5 ? 1 : p.st >= 2.5 ? 1 : 0.4;
      F.fade(ctx, buckAlpha, () => {
        F.tx(ctx, 'Optimization 2: contiguous gradient buckets (fewer, bandwidth-saturated AllReduces)', 480, 192, {
          size: 12.5, color: K.ok, bold: true,
        });
        F.overlapTimeline(ctx, {
          x: 34, y: 204, w: 892, labelW: 104, laneH: 30, gap: 8,
          t0: 0, t1: 10.5,
          lanes: [
            {
              name: 'Compute', color: K.fwd,
              blocks: [
                { t0: 0.0, t1: 0.85, label: 'F0', kind: 'fwd' },
                { t0: 0.85, t1: 1.7, label: 'F1', kind: 'fwd' },
                { t0: 1.7, t1: 2.55, label: 'F2', kind: 'fwd' },
                { t0: 2.55, t1: 3.9, label: 'B2', kind: 'bwd' },
                { t0: 3.9, t1: 5.25, label: 'B1', kind: 'bwd' },
                { t0: 5.25, t1: 6.6, label: 'B0', kind: 'bwd' },
                { t0: 7.35, t1: 8.05, label: 'Opt', kind: 'opt' },
              ],
            },
            {
              name: 'Buckets', color: K.ok,
              blocks: [
                { t0: 3.9, t1: 5.0, label: 'Bucket 2', kind: 'ok' },
                { t0: 5.25, t1: 6.35, label: 'Bucket 1', kind: 'ok' },
                { t0: 6.6, t1: 7.35, label: 'Bucket 0', kind: 'comm', size: 9.5 },
              ],
            },
          ],
          deps: [
            { fromLane: 0, fromT: 3.9, toLane: 1, toT: 3.9, color: K.ok },
            { fromLane: 0, fromT: 5.25, toLane: 1, toT: 5.25, color: K.ok },
            { fromLane: 0, fromT: 6.6, toLane: 1, toT: 6.6, color: K.comm },
          ],
          stalls: [{ lane: 0, t0: 6.6, t1: 7.35, label: 'stall' }],
          tLabel: 'time (only final bucket sticks out)',
        });
      });

      // Bottom quantitative panel: interior optimum from ch02_checks.py Check 3
      const sweep = D.sweep;
      const P = F.axes({
        x: 92, y: 344, w: 460, h: 86,
        xr: [1, 320], yr: [0, 300], logx: true,
        xt: [1, 4, 16, 64, 320], yt: [0, 150, 300],
        fx: v => String(v), fy: v => `${v}`,
        xlab: 'Number of buckets B (log scale, 8B, N_{d} = 64)', ylab: 'Stall (ms)', ylabDx: 44,
      });
      P.draw(ctx);
      const pts = sweep.map(r => [r.n_buckets, r.exposed_stall_ms]);
      F.polyline(ctx, P, pts, K.comm, { width: 2.4, dots: true, r: 3.5 });
      const bx = P.X(D.best_n_buckets), by = P.Y(D.best_stall_ms);
      F.dot(ctx, bx, by, K.ok, 6);
      F.tx(ctx, `Optimum: B=${D.best_n_buckets} (${D.best_bucket_mb} MB, ${D.best_stall_ms} ms)`, bx - 12, by - 16, {
        size: 11.5, color: K.ok, bold: true, align: 'center',
      });

      F.facts(ctx, 588, 338, 336, [
        ['1 bucket (naive)', `${sweep[0].exposed_stall_ms.toFixed(1)} ms stall`, K.oom],
        ['320 hooks (per-param)', `${sweep[sweep.length - 1].exposed_stall_ms.toFixed(1)} ms stall`, K.grad],
        [`${D.best_n_buckets} buckets (${D.best_bucket_mb} MB)`, `${D.best_stall_ms.toFixed(1)} ms stall`, K.ok],
      ], { title: '8B alpha-beta sweep (BW=120 GB/s)', size: 11.5, lh: 21 });
    }, { st: 0 });

    s.step('Poster comparison: per-parameter async hooks overlap backward compute but suffer launch latency, while contiguous gradient buckets find an interior optimum at 64 buckets (4.6 ms stall vs 263 ms naive).', {
      hl: ['1', '2', '3'], tok: ['bucket'], watch: { bucket: '250 MB', pending: 5 }, trace: 'register_post_accumulate_grad_hook on reverse layer order',
    }, t => { t.mark(); });
    s.step('Attach one post-accumulate hook per trainable parameter; because backpropagation finishes the last layer first, buckets are ordered in reverse.', {
      hl: ['3', '4'], tok: ['param'], watch: { bucket: 'B2 (last)', pending: 5 }, trace: 'B2 ready while B1 and B0 still compute',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Reverse-order hooks let communication start the instant the last layer finishes its backward pass.');
      t.mark();
    });
    s.step('With per-parameter hooks alone, 320 tiny collectives each pay base latency α = 0.5 ms, inflating communication overhead to 95.8 ms of exposed stall.', {
      hl: ['4', '5'], tok: ['param', 'buf'], watch: { collectives: 320, stall: '95.8 ms' }, trace: '320 × 0.5 ms = 160 ms fixed latency overhead',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Shipping 320 small boxes one by one wastes network bandwidth on fixed launch and ring latency.');
      t.mark();
    });
    s.step('Packing parameter gradients into contiguous buckets copies each completed gradient into a flat buffer and decrements its pending counter.', {
      hl: ['5', '6', '7'], tok: ['buf', 'pending'], watch: { b_idx: 0, pending: 0 }, trace: 'pending[b_idx] reaches 0 -> bucket buffer ready',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Contiguous bucket buffers avoid redundant memory copies and saturate collective bandwidth.');
      t.mark();
    });
    s.step('When pending hits zero, one async AllReduce fires for the entire bucket: 64 buckets of 250 MB cut exposed stall to 4.6 ms, hiding 98.4% of communication.', {
      hl: ['7', '8'], tok: ['buf'], watch: { buckets: 64, stall: '4.6 ms' }, trace: 'dist.all_reduce(buf[b_idx], async_op=True)',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Too few buckets leave a huge final tail; too many pay launch latency; the sweet spot balances both.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 3 (#s-nosync-gbs): no_sync() with grad_acc and Global Batch Size
   * ================================================================ */
  (function () {
    const s = new Scene('#s-nosync-gbs');
    F.title(s, 'Optimization 3: model.no_sync() across gradient accumulation and GBS scaling');
    const n = F.note(s, 'Suppressing AllReduce on intermediate micro-steps cuts DP traffic by grad_acc while keeping exact weight parity.');
    const L = F.layer(s, (ctx, p) => {
      // Top half: 4-micro-step gradient accumulation timelines (naive vs no_sync)
      const naiveAlpha = p.st < 0.5 ? 1 : p.st < 1.5 ? 1 : 0.45;
      F.fade(ctx, naiveAlpha, () => {
        F.tx(ctx, 'Without no_sync(): 4 AllReduces per macro-step (3 redundant syncs)', 340, 56, {
          size: 12.5, color: K.oom, bold: true,
        });
        const blks = [], comms = [];
        for (let m = 0; m < 4; m++) {
          const t0 = m * 2.3;
          blks.push({ t0, t1: t0 + 0.85, label: `F${m}`, kind: 'fwd' });
          blks.push({ t0: t0 + 0.85, t1: t0 + 1.85, label: `B${m}`, kind: 'bwd' });
          comms.push({ t0: t0 + 1.15, t1: t0 + 2.25, label: `AR ${m}`, kind: 'bubble' });
        }
        blks.push({ t0: 9.25, t1: 9.85, label: 'Opt', kind: 'opt' });
        F.overlapTimeline(ctx, {
          x: 34, y: 68, w: 620, labelW: 88, laneH: 30, gap: 8,
          t0: 0, t1: 10.0,
          lanes: [
            { name: 'Compute', color: K.fwd, blocks: blks },
            { name: 'AllReduce', color: K.oom, blocks: comms },
          ],
          tLabel: '4 × AllReduce traffic',
        });
      });

      const nsAlpha = p.st < 0.5 ? 1 : p.st >= 1.5 ? 1 : 0.45;
      F.fade(ctx, nsAlpha, () => {
        F.tx(ctx, 'With model.no_sync() on micro-steps 0..2: 1 AllReduce on final step', 340, 198, {
          size: 12.5, color: K.ok, bold: true,
        });
        const blks = [];
        for (let m = 0; m < 4; m++) {
          const t0 = m * 2.05;
          blks.push({ t0, t1: t0 + 0.8, label: `F${m}`, kind: 'fwd' });
          blks.push({ t0: t0 + 0.8, t1: t0 + 1.85, label: `B${m}`, kind: 'bwd' });
        }
        blks.push({ t0: 8.6, t1: 9.2, label: 'Opt', kind: 'opt' });
        F.overlapTimeline(ctx, {
          x: 34, y: 210, w: 620, labelW: 88, laneH: 30, gap: 8,
          t0: 0, t1: 10.0,
          lanes: [
            { name: 'Compute', color: K.fwd, blocks: blks },
            {
              name: 'AllReduce', color: K.ok,
              blocks: [{ t0: 7.25, t1: 8.55, label: 'AR 3', kind: 'ok' }],
            },
          ],
          deps: [{ fromLane: 0, fromT: 7.25, toLane: 1, toT: 7.25, color: K.ok }],
          tLabel: '1 × AllReduce traffic (4.0× saving)',
        });
      });

      // Right side: PyTorch CPU verification box
      F.facts(ctx, 676, 68, 250, [
        ['N_{d}, grad_acc, mbs', '4, 4, 2', C.WHITE],
        ['Global batch (gbs)', '32 samples', K.act],
        ['Max param diff', '8.20e-8', K.ok],
        ['Comm traffic saved', '4.0× (75%)', K.ok],
      ], { title: 'PyTorch verification', size: 11.5, lh: 23, color: K.ok });

      // Bottom visual: GBS = mbs * grad_acc * dp trade-off (p-13.png 4M token example)
      const gbsAlpha = Math.max(W(p, 0), G(p, 2));
      F.fade(ctx, gbsAlpha, () => {
        F.panel(ctx, 34, 326, 892, 144, {
          color: K.param, fill: K.param, fillAlpha: 0.04,
          title: 'Global batch size trade-off:  gbs = mbs × grad_acc × dp  (4M tokens, seq = 4096 → gbs = 1024 samples)',
          titleColor: C.WHITE, titleSize: 13,
        });
        const hi512 = G(p, 3);
        // Case A: dp = 128, grad_acc = 4
        F.box(ctx, 56, 366, 396, 86, '', hi512 < 0.5 ? K.comm : C.GREY_C, { fillAlpha: 0.12 });
        F.tx(ctx, '128 GPUs:  mbs = 2,  dp = 128,  grad_acc = 4', 254, 384, { size: 12.5, color: K.comm, bold: true });
        for (let k = 0; k < 4; k++) {
          F.box(ctx, 74 + k * 92, 400, 84, 36, `step ${k + 1}`, K.act, { size: 11.5, sub: '256 samp', subSize: 10 });
        }
        F.vec(ctx, 464, 409, 496, 409, K.hi, { width: 2.2, head: 7.5 });
        // Case B: dp = 512, grad_acc = 1
        F.box(ctx, 508, 366, 396, 86, '', hi512 >= 0.5 ? K.ok : C.GREY_C, { fillAlpha: 0.14 });
        F.tx(ctx, '512 GPUs:  mbs = 2,  dp = 512,  grad_acc = 1', 706, 384, { size: 12.5, color: K.ok, bold: true });
        F.box(ctx, 526, 400, 360, 36, '1 parallel pass across 512 GPUs (1024 samples)', K.ok, {
          size: 12, fillAlpha: 0.25,
        });
      });
    }, { st: 0 });

    s.step('Poster view: no_sync() skips redundant AllReduces on intermediate gradient-accumulation micro-steps, and trading grad_acc for dp preserves the exact global batch size.', t => { t.mark(); });
    s.step('Without no_sync(), each backward pass triggers an AllReduce; with grad_acc = 4, three of those four synchronizations are mathematically redundant.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Summation is linear: averaging once after four local backward passes equals averaging after every pass.');
      t.mark();
    });
    s.step('Wrapping micro-steps 0, 1, and 2 inside with model.no_sync(): runs one AllReduce on step 3, cutting traffic 4.0× while matching full-batch AdamW to 8.20e-8.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'In PyTorch, model.no_sync() is a context manager (not a decorator) that defers bucket hooks until the final micro-step.');
      t.mark();
    });
    s.step('For a fixed 4M-token batch (1024 samples at seq = 4096) and mbs = 2, scaling from 128 GPUs (grad_acc = 4) to 512 GPUs (grad_acc = 1) runs identically in one parallel pass.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Beyond ~512 GPUs, ring latency grows with N_d and breaks overlap, forcing new parallelism axes.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 4 (#s-dp-wall): Two walls of vanilla DP (p-14.png benchmarks + OOM)
   * ================================================================ */
  (function () {
    const D = window.CH02.c2_dp_scaling;
    const s = new Scene('#s-dp-wall');
    F.title(s, 'Two limits of vanilla DP: falling per-GPU throughput and constant per-GPU memory');
    const n = F.note(s, 'Playbook H100 benchmarks show per-GPU throughput dropping 61% by DP=256 while per-GPU memory stays flat.');
    const L = F.layer(s, (ctx, p) => {
      // Left plot: Playbook p-14 H100 DP throughput bars + flat memory annotation
      const x = 66, y = 78, w = 420, h = 250;
      const maxT = 44000;
      const Y = v => y + h - (v / maxT) * h;
      for (const v of [0, 10000, 20000, 30000, 40000]) {
        F.seg(ctx, x, Y(v), x + w, Y(v), '#1d2029', { width: 1 });
        F.tx(ctx, `${v / 1000}k`, x - 8, Y(v), { size: 11.5, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, x, y + h, x + w, y + h, C.GREY_C, { width: 1.3 });
      F.seg(ctx, x, y, x, y + h, C.GREY_C, { width: 1.3 });
      F.tx(ctx, 'Playbook H100 throughput (tok/s/GPU)', x + w / 2, y - 16, { size: 13, color: C.WHITE, bold: true });
      F.tx(ctx, 'Data Parallelism degree (DP)', x + w / 2, y + h + 32, { size: 12, color: C.GREY_B });

      const bw = 44, gap = 22, x0 = x + 22;
      const reveal = p.st < 0.5 ? 6 : p.st < 1.5 ? 4 : 6;
      D.dps.forEach((dp, i) => {
        if (i >= reveal) return;
        const bx = x0 + i * (bw + gap);
        const val = D.tps_per_gpu[i];
        const col = i >= 4 ? K.oom : i >= 2 ? K.comm : K.act;
        const bh = (val / maxT) * h;
        ctx.save();
        ctx.globalAlpha = 0.82; ctx.fillStyle = col; ctx.fillRect(bx, Y(val), bw, bh);
        ctx.globalAlpha = 1; ctx.strokeStyle = '#090b10'; ctx.lineWidth = 1; ctx.strokeRect(bx, Y(val), bw, bh);
        ctx.restore();
        F.tx(ctx, String(dp), bx + bw / 2, y + h + 15, { size: 12, color: C.GREY_A, font: 'mono' });
        if (i > 0) {
          F.tx(ctx, `${D.drops_pct[i]}%`, bx + bw / 2, Y(val) - 10, {
            size: 11, color: i === 5 ? K.oom : K.hi, font: 'mono', bold: i === 5,
          });
        } else {
          F.tx(ctx, '40k', bx + bw / 2, Y(val) - 10, { size: 11, color: K.act, font: 'mono' });
        }
      });

      // Flat memory badge below left plot
      F.facts(ctx, 66, 376, 420, [
        ['DP=8 → DP=256 memory/GPU', '36.65 GB (flat)', K.hi],
        ['DP=256 per-GPU efficiency', '39.1% of DP=8', K.oom],
        ['Aggregate cluster speedup', '12.5× on 32× GPUs', K.comm],
      ], { size: 11.5, lh: 22, color: C.GREY_D });

      // Right plot: Model static memory vs 80 GB HBM (1B, 8B, 70B clamped cleanly at y with zero overlap)
      const rightAlpha = Math.max(W(p, 0), G(p, 2));
      F.fade(ctx, rightAlpha, () => {
        const mx = 544, my = 122, mw = 276, mh = 206, maxGB = 180;
        const YM = v => my + mh - Math.min(v / maxGB, 1.0) * mh;
        F.tx(ctx, 'Vanilla DP memory (16Ψ + acts, GB)', mx + mw / 2, 54, { size: 13, color: C.WHITE, bold: true });

        for (const v of [0, 40, 80, 120, 160]) {
          const yy = YM(v);
          F.seg(ctx, mx, yy, mx + mw, yy, '#1d2029', { width: 1 });
          F.tx(ctx, String(v), mx - 8, yy, { size: 11.5, color: C.GREY_C, align: 'right', font: 'mono' });
        }
        F.seg(ctx, mx, my + mh, mx + mw, my + mh, C.GREY_C, { width: 1.3 });
        F.seg(ctx, mx, my, mx, my + mh, C.GREY_C, { width: 1.3 });

        const segs = [
          { key: 'param', name: 'Params', color: K.param },
          { key: 'grad', name: 'Grads', color: K.grad },
          { key: 'opt', name: 'Opt states', color: K.opt },
          { key: 'act', name: 'Activations', color: K.act },
        ];
        const bars = [
          { label: '1B', sub: 'fits 1 GPU', param: 2, grad: 2, opt: 12, act: 6, totStr: '22.0 GB' },
          { label: '8B', sub: '128 static', param: 16, grad: 16, opt: 96, act: 18, totStr: '146 GB' },
          { label: '70B', sub: '14× HBM', param: 140, grad: 140, opt: 840, act: 0, totStr: '1,120 GB', clipped: true },
        ];
        const mbw = 54, mgap = 30, mx0 = mx + (mw - (3 * mbw + 2 * mgap)) / 2;
        bars.forEach((b, i) => {
          const bx = mx0 + i * (mbw + mgap);
          let acc = 0;
          segs.forEach(sg => {
            const val = b[sg.key] || 0;
            if (val <= 0 || acc >= maxGB) return;
            const yTop = YM(acc + val), yBot = YM(acc), sh = Math.max(0, yBot - yTop);
            if (sh > 0.5) {
              ctx.save();
              ctx.globalAlpha *= 0.8; ctx.fillStyle = sg.color; ctx.fillRect(bx, yTop, mbw, sh);
              ctx.globalAlpha = 1; ctx.strokeStyle = '#090b10'; ctx.lineWidth = 1; ctx.strokeRect(bx, yTop, mbw, sh);
              ctx.restore();
            }
            acc += val;
          });
          if (b.clipped) {
            // Crisp diagonal scale-break ticks near top of clipped 70B bar
            F.seg(ctx, bx + 4, my + 8, bx + mbw - 4, my + 3, '#090b10', { width: 3.2 });
            F.seg(ctx, bx + 4, my + 14, bx + mbw - 4, my + 9, '#090b10', { width: 3.2 });
          }
          const topBarY = YM(acc);
          const lblY = topBarY - 14;
          const oom = acc > 80;
          F.tx(ctx, b.totStr, bx + mbw / 2, lblY, { size: 12, color: oom ? K.oom : C.WHITE, font: 'mono', bold: oom });
          if (oom) {
            F.box(ctx, bx + mbw / 2 - 22, lblY - 34, 44, 16, 'OOM', K.oom, {
              size: 10.5, bold: true, fillAlpha: 0.28, radius: 4,
            });
          }
          F.tx(ctx, b.label, bx + mbw / 2, my + mh + 15, { size: 12.5, color: C.GREY_A });
          F.tx(ctx, b.sub, bx + mbw / 2, my + mh + 30, { size: 11, color: C.GREY_C });
        });

        const y80 = YM(80);
        F.seg(ctx, mx, y80, mx + mw, y80, K.oom, { width: 2, dash: [7, 5] });
        F.tx(ctx, '80 GB HBM', mx + 6, y80 - 10, { size: 11.5, color: K.oom, align: 'left', bold: true });

        segs.forEach((sg, idx) => {
          const ly = 126 + idx * 24;
          ctx.save(); ctx.fillStyle = sg.color; ctx.fillRect(834, ly - 6, 13, 13); ctx.restore();
          F.tx(ctx, sg.name, 853, ly + 1, { size: 12, color: C.GREY_A, align: 'left' });
        });

        // Explicit clipping callout for 70B bar
        F.box(ctx, 542, 376, 378, 80, '', K.oom, { fillAlpha: 0.08 });
        F.tx(ctx, '70B BF16 weights alone = 140 GB (130.4 GiB)', 731, 396, { size: 12.5, color: K.oom, bold: true });
        F.tx(ctx, 'Full mixed-precision Adam states = 1,120 GB (14× HBM)', 731, 417, { size: 12, color: C.GREY_A });
        F.tx(ctx, 'Adding more vanilla DP ranks saves 0 GB per GPU.', 731, 438, { size: 12, color: K.hi });
      });
    }, { st: 0 });

    s.step('Poster view: playbook H100 benchmarks show per-GPU throughput falling to 39.1% at DP=256 while per-GPU memory stays constant, leaving 8B and 70B models OOM on 80 GB GPUs.', t => { t.mark(); });
    s.step('Up to DP=64, backward AllReduce overlap keeps per-GPU efficiency above 77% as aggregate throughput climbs 6.2× over DP=8.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Small and medium DP scales cleanly when ring traffic stays hidden behind backward compute.');
      t.mark();
    });
    s.step('At DP=128 and DP=256 throughput falls by another 15% and then 40.6%, which the playbook blames on growing communication overhead, while memory stays at 36.65 GB/GPU.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Every added DP replica still stores 100% of parameters, gradients, and optimizer states.');
      t.mark();
    });
    s.step('An 8B model needs 128 GB static memory (k=12) and a 70B model needs 140 GB for BF16 weights alone, motivating ZeRO state sharding across DP ranks.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'To fit 8B+ models without changing DP semantics, we must eliminate redundant copies via ZeRO.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 5 (#s-zero-mem): ZeRO Stages 1, 2, 3 memory sharding overview (p-15.png)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero-mem');
    F.title(s, 'ZeRO Stages 1 to 3: progressively sharding 16Ψ static bytes across N_d GPUs');
    const n = F.note(s, 'Each ZeRO stage shards one more static state across DP ranks while leaving micro-batch activations local.');
    const L = F.layer(s, (ctx, p) => {
      const stIdx = Math.round(clamp(p.st, 0, 4));
      const stageForGrid = stIdx === 0 ? 3 : stIdx - 1; // 0=DP, 1=Z1, 2=Z2, 3=Z3

      // Left: 8B static memory bars across DP, ZeRO-1, ZeRO-2, ZeRO-3 at N_d = 8
      F.tx(ctx, '8B static memory per GPU at N_{d} = 8 (GB, k = 12)', 242, 58, { size: 13, color: C.WHITE, bold: true });
      F.memBars(ctx, [
        { label: 'DP', sub: '16Ψ', param: 16, grad: 16, opt: 96, act: 0 },
        { label: 'ZeRO-1', sub: '4Ψ+12Ψ/8', param: 16, grad: 16, opt: 12, act: 0 },
        { label: 'ZeRO-2', sub: '2Ψ+14Ψ/8', param: 16, grad: 2, opt: 12, act: 0 },
        { label: 'ZeRO-3', sub: '16Ψ/8', param: 2, grad: 2, opt: 12, act: 0 },
      ], {
        x: 64, y: 78, w: 354, h: 256, maxGB: 162, hbmCap: 80,
        hbmLabel: '80 GB HBM', yt: [0, 40, 80, 120],
        legend: false, maxBarW: 52, highlightIdx: stIdx === 0 ? -1 : stIdx - 1,
        segments: [
          { key: 'param', name: 'Params (2Ψ)', color: K.param },
          { key: 'grad', name: 'Grads (2Ψ)', color: K.grad },
          { key: 'opt', name: 'Opt (12Ψ)', color: K.opt },
        ],
      });

      // Right: 4-GPU shardGrid illustrating the active stage
      const titles = [
        'Baseline DP: 2Ψ + 2Ψ + 12Ψ = 16Ψ',
        'ZeRO-1: 2Ψ + 2Ψ + 12Ψ / N_{d}  (≤ 4×)',
        'ZeRO-2: 2Ψ + 14Ψ / N_{d}  (≤ 8×)',
        'ZeRO-3 / FSDP: 16Ψ / N_{d}  (N_{d}×)',
      ];
      const activeTitle = titles[stageForGrid];
      F.tx(ctx, activeTitle, 728, 58, { size: 13, color: K.hi, bold: true });

      const rows = [
        {
          name: 'Params', color: K.param,
          mode: stageForGrid >= 3 ? 'sharded' : 'replicated',
          labels: g => stageForGrid >= 3 ? `P_{${g}}` : '2Ψ',
        },
        {
          name: 'Grads', color: K.grad,
          mode: stageForGrid >= 2 ? 'sharded' : 'replicated',
          labels: g => stageForGrid >= 2 ? `G_{${g}}` : '2Ψ',
        },
        {
          name: 'Opt (k=12)', color: K.opt,
          mode: stageForGrid >= 1 ? 'sharded' : 'replicated',
          labels: g => stageForGrid >= 1 ? `O_{${g}}` : '12Ψ',
        },
        {
          name: 'Acts', color: K.act,
          mode: 'split',
          labels: g => `A(MB_{${g}})`,
        },
      ];
      F.shardGrid(ctx, {
        x: 538, y: 76, w: 384, nGpus: 4, colGap: 10, rowH: 48, rowGap: 10, rows,
      });

      // Bottom summary facts matching exact PyTorch measured bytes (Psi = 16384, N_d = 8)
      const stageRows = [
        ['DP (replicated)', '128.0 GB (8B) | 262 KB (demo)', K.oom],
        ['ZeRO-1 (opt sharded)', '44.0 GB (8B) | 90 KB (demo)', K.opt],
        ['ZeRO-2 (+grads sharded)', '30.0 GB (8B) | 61 KB (demo)', K.grad],
        ['ZeRO-3 (+params sharded)', '16.0 GB (8B) | 33 KB (demo)', K.ok],
      ];
      F.facts(ctx, 64, 376, 856, [
        stageRows[stageForGrid],
        ['Activations (unique micro-batches)', 'Never sharded by ZeRO (requires TP or CP)', K.act],
      ], { size: 12, lh: 24, color: C.GREY_D });
    }, { st: 0 });

    s.step('Poster view: for an 8B model at N_d = 8, static memory drops from 128 GB (DP) to 44 GB (ZeRO-1), 30 GB (ZeRO-2), and 16 GB (ZeRO-3), while activations stay local per GPU.', t => { t.mark(); });
    s.step('Baseline DP replicates 2Ψ BF16 weights, 2Ψ BF16 gradients, and 12Ψ FP32 master weights plus Adam moments on every rank, totaling 16Ψ bytes (128 GB for 8B).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Optimizer states (4Ψ FP32 master + 4Ψ momentum + 4Ψ variance) account for 75% of static memory.');
      t.mark();
    });
    s.step('ZeRO-1 shards the 12Ψ optimizer states across N_d ranks: memory falls to 4Ψ + 12Ψ/N_d (44 GB for 8B at N_d=8), approaching a 4× ceiling as N_d grows.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Sharding optimizer states immediately cuts 8B static memory below the 80 GB HBM line.');
      t.mark();
    });
    s.step('ZeRO-2 also shards the 2Ψ gradients: memory falls to 2Ψ + 14Ψ/N_d (30 GB for 8B at N_d=8), approaching an 8× ceiling because 2Ψ parameters remain replicated.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'With FP32 gradient accumulation (+4Ψ), ZeRO-2 also shards the 4Ψ FP32 gradient buffer.');
      t.mark();
    });
    s.step('ZeRO-3 (FSDP) shards parameters too: persistent memory reaches 16Ψ/N_d (16 GB for 8B at N_d=8), scaling linearly down with N_d until activations dominate.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Activations differ across micro-batches on every DP rank, so ZeRO cannot shard them.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 6 (#s-zero1): ZeRO-1 step cycle (ReduceScatter + Opt + AllGather)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero1');
    F.title(s, 'ZeRO-1 step cycle: ReduceScatter grads + 1/N_d AdamW + AllGather BF16 params');
    const n = F.note(s, 'Replacing AllReduce (2Ψ) with ReduceScatter (Ψ) plus AllGather (Ψ) keeps communication volume identical.');
    const L = F.layer(s, (ctx, p) => {
      const phase = Math.round(clamp(p.st, 0, 4));
      const commSpec = phase === 2
        ? { type: 'reducescatter', label: 'ReduceScatter BF16 gradients: Ψ · (N_{d}−1)/N_{d} elements', color: K.comm }
        : phase === 4
          ? { type: 'allgather', label: 'AllGather updated BF16 parameter shards: Ψ · (N_{d}−1)/N_{d} elements', color: K.ok }
          : (phase === 0 ? { type: 'reducescatter', label: 'ReduceScatter (Ψ) + AllGather (Ψ) = 2Ψ total volume (same as DP AllReduce)', color: K.comm } : null);

      F.shardGrid(ctx, {
        x: 138, y: 50, w: 604, nGpus: 4, colGap: 14, rowH: 42, rowGap: 8,
        rows: [
          {
            name: 'BF16 Params', color: phase === 4 ? K.ok : K.param,
            mode: 'replicated', labels: () => phase === 4 ? 'Updated 2Ψ' : 'Full 2Ψ',
            formula: '2Ψ',
          },
          {
            name: 'BF16 Grads', color: K.grad,
            mode: 'replicated', labels: g => phase >= 2 ? `Full + reduced G_{${g}}` : `Local g^{(${g})}`,
            formula: '2Ψ',
          },
          {
            name: 'Opt (k=12)', color: phase === 3 ? K.hi : K.opt,
            mode: 'sharded', labels: g => `O_{${g}}`,
            formula: '12Ψ / N_{d}',
          },
        ],
      });
      if (commSpec) {
        drawCommStrip(ctx, 138, 604, 4, 14, 252, commSpec.type, commSpec.color, commSpec.label);
      }

      // Bottom ZeRO-1 timeline matching p-16.png
      const tCur = phase === 0 ? 11.2 : phase === 1 ? 6.3 : phase === 2 ? 6.8 : phase === 3 ? 7.5 : 11.2;
      F.overlapTimeline(ctx, {
        x: 46, y: 320, w: 868, labelW: 108, laneH: 36, gap: 12,
        t0: 0, t1: 11.2, tCur,
        lanes: [
          {
            name: 'Compute', color: K.fwd,
            blocks: [
              { t0: 0.0, t1: 0.9, label: 'F0', kind: 'fwd' },
              { t0: 0.9, t1: 1.8, label: 'F1', kind: 'fwd' },
              { t0: 1.8, t1: 2.7, label: 'F2', kind: 'fwd' },
              { t0: 2.7, t1: 3.9, label: 'B2', kind: 'bwd' },
              { t0: 3.9, t1: 5.1, label: 'B1', kind: 'bwd' },
              { t0: 5.1, t1: 6.3, label: 'B0', kind: 'bwd' },
              { t0: 6.8, t1: 7.5, label: 'Opt/N', kind: 'opt' },
              { t0: 9.8, t1: 10.7, label: 'F0', kind: 'fwd' },
            ],
          },
          {
            name: 'Comm', color: K.comm,
            // Step 2 is about compute only; the ReduceScatters enter with step 3.
            blocks: phase === 1 ? [] : [
              { t0: 3.9, t1: 4.8, label: 'RS 2', kind: 'comm' },
              { t0: 5.1, t1: 6.0, label: 'RS 1', kind: 'comm' },
              { t0: 6.3, t1: 6.8, label: 'RS 0', kind: 'comm' },
              { t0: 7.5, t1: 9.8, label: 'AllGather BF16 Params', kind: 'ok' },
            ],
          },
        ],
        deps: phase === 1 ? [] : [
          { fromLane: 0, fromT: 3.9, toLane: 1, toT: 3.9, color: K.comm },
          { fromLane: 0, fromT: 5.1, toLane: 1, toT: 5.1, color: K.comm },
          { fromLane: 0, fromT: 6.3, toLane: 1, toT: 6.3, color: K.comm },
          ...(tCur > 7.5 ? [{ fromLane: 0, fromT: 7.5, toLane: 1, toT: 7.5, color: K.ok }] : []),
        ],
        tLabel: 'Ring AllReduce = ReduceScatter (Ψ) + AllGather (Ψ)',
      });
    }, { st: 0 });

    s.step('Poster view of ZeRO-1: optimizer states are sharded 1/N_d across GPUs; gradient ReduceScatter plus post-optimizer parameter AllGather equals the exact 2Ψ volume of vanilla DP.', t => { t.mark(); });
    s.step('Forward and backward run on full replicated BF16 parameters with different micro-batches on each rank, identical to vanilla DP.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Backward produces local gradients layer by layer, B2 first; the next step ships them.');
      t.mark();
    });
    s.step('Instead of AllReduce (2Ψ), ranks run ReduceScatter (Ψ) overlapped with backward: each rank receives the reduced 1/N_d gradient shard matching its optimizer shard.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'ReduceScatter moves half the bytes of AllReduce (2× faster on a ring).');
      t.mark();
    });
    s.step('Each rank runs AdamW only on its owned 1/N_d FP32 master weights and moments, eliminating duplicated optimizer compute and casting its updated shard to BF16.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Optimizer memory drops by N_d× and optimizer compute drops by N_d× with exact numerical parity.');
      t.mark();
    });
    s.step('An AllGather over BF16 parameter shards (Ψ) broadcasts every rank’s updated slice so all replicas enter the next forward pass with full updated weights.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Total volume: Ψ (ReduceScatter) + Ψ (AllGather) = 2Ψ, matching vanilla DP byte for byte.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 7 (#s-zero2): ZeRO-2 gradient partitioning & on-the-fly release (p-17.png)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero2');
    F.title(s, 'ZeRO-2: release non-owned gradients after ReduceScatter (≤ 8× savings, 0 extra comm)');
    const n = F.note(s, 'ZeRO-2 keeps only the 1/N_d reduced gradient shard per rank, cutting static memory to 2Ψ + 14Ψ/N_d at identical 2Ψ volume.');
    const L = F.layer(s, (ctx, p) => {
      const phase = Math.round(clamp(p.st, 0, 3));

      // Side-by-side shardGrid comparison: ZeRO-1 (left) vs ZeRO-2 (right)
      F.tx(ctx, 'ZeRO-1 holds redundant non-owned grads', 258, 56, { size: 12.5, color: K.muted, bold: true });
      F.shardGrid(ctx, {
        x: 92, y: 72, w: 332, nGpus: 4, colGap: 8, rowH: 44, rowGap: 8,
        rows: [
          { name: 'Params', color: K.param, mode: 'replicated', labels: () => '2Ψ' },
          { name: 'Grads', color: K.oom, mode: 'replicated', labels: () => '2Ψ full' },
          { name: 'Opt', color: K.opt, mode: 'sharded', labels: g => `O_{${g}}` },
        ],
      });

      F.tx(ctx, 'ZeRO-2 releases non-owned grads on the fly', 710, 56, { size: 12.5, color: K.ok, bold: true });
      F.shardGrid(ctx, {
        x: 544, y: 72, w: 332, nGpus: 4, colGap: 8, rowH: 44, rowGap: 8,
        rows: [
          { name: 'Params', color: K.param, mode: 'replicated', labels: () => '2Ψ' },
          {
            name: 'Grads', color: K.grad,
            mode: phase === 1 ? 'ephemeral' : 'sharded',
            gatherU: phase === 1 ? 0.55 : 0,
            labels: g => `G_{${g}}`,
          },
          { name: 'Opt', color: K.opt, mode: 'sharded', labels: g => `O_{${g}}` },
        ],
      });
      if (phase >= 1) {
        drawCommStrip(ctx, 544, 332, 4, 8, 280, 'reducescatter', K.comm, 'ReduceScatter + free non-owned shards');
      }

      // Bottom quantitative comparison: 8B memory (with and without FP32 grad acc) + comm equivalence
      const baseX = 72, baseY = 334;
      F.facts(ctx, baseX, baseY, 404, [
        ['ZeRO-1 (no FP32 grad acc)', '44.0 GB (8B, DP=8)', K.muted],
        ['ZeRO-2 (no FP32 grad acc)', '30.0 GB (8B, DP=8)', K.ok],
        ['ZeRO-1 (+4Ψ FP32 grad acc)', '76.0 GB (8B, DP=8)', K.oom],
        ['ZeRO-2 (+4Ψ FP32 grad acc)', '34.0 GB (8B, DP=8)', K.ok],
      ], { title: '8B static memory at DP = 8 (k = 12)', size: 11.5, lh: 22, color: K.ok });

      F.facts(ctx, 502, baseY, 396, [
        ['DP AllReduce volume', '2Ψ · (N_{d}−1)/N_{d} elems', K.param],
        ['ZeRO-1 RS + AG volume', '2Ψ · (N_{d}−1)/N_{d} elems', K.opt],
        ['ZeRO-2 RS + AG volume', '2Ψ · (N_{d}−1)/N_{d} elems', K.ok],
        ['PyTorch demo diff (DP=8)', '0.00e+00 (61,440 B)', K.hi],
      ], { title: 'Communication parity (zero extra cost)', size: 11.5, lh: 22, color: K.comm, valueFont: 'sans' });
    }, { st: 0 });

    s.step('Poster view: ZeRO-2 releases non-owned gradients right after each bucket’s ReduceScatter, cutting static memory to 2Ψ + 14Ψ/N_d with identical 2Ψ communication volume to ZeRO-1 and DP.', t => { t.mark(); });
    s.step('During backward, each bucket produces temporary BF16 gradients, immediately ReduceScatters them across DP ranks, and frees the (N_d − 1)/N_d non-owned slices.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Each rank only retains the 1/N_d gradient shard required by its local optimizer shard.');
      t.mark();
    });
    s.step('When FP32 gradient accumulation (+4Ψ) is enabled, ZeRO-2 shards that 4Ψ buffer too: 8B memory at N_d = 8 drops from 76.0 GB under ZeRO-1 to 34.0 GB under ZeRO-2.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Sharding both BF16 grads and FP32 grad accumulation buffers makes ZeRO-2 strictly dominate ZeRO-1.');
      t.mark();
    });
    s.step('Because ZeRO-2 uses the exact same ReduceScatter plus AllGather collectives as ZeRO-1 (2Ψ elements total), practitioners prefer ZeRO-2 whenever parameters fit on one GPU.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'As N_d grows, ZeRO-2 approaches 8× static savings, leaving only the replicated 2Ψ BF16 weights.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 8 (#s-zero3): ZeRO-3 / FSDP on-demand AllGather, flush & prefetch (with code)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero3', {
      code: {
        title: 'ZeRO-3 / FSDP layer prefetch loop',
        lang: 'py',
        lines: [
          ['1', 'all_gather_async(L[0])'],
          ['2', 'for l in range(n_layers):'],
          ['3', '  if l + 1 < n_layers: all_gather_async(L[l+1])'],
          ['4', '  y = forward_layer(L[l], x)'],
          ['5', '  if l < n_layers - 1: flush_params(L[l])'],
          ['6', 'for l in reversed(range(n_layers)):'],
          ['7', '  if l > 0: all_gather_async(L[l-1])'],
          ['8', '  dx, dw = backward_layer(L[l], dy)'],
          ['9', '  flush_params(L[l]); reduce_scatter_async(dw)'],
          ['10', 'adamw_step(local_shard_1_over_Nd)'],
        ],
        vars: {
          L: K.param,
          dw: K.grad,
          local_shard_1_over_Nd: K.opt,
        },
      },
    });
    F.title(s, 'ZeRO-3 (FSDP): layer-wise AllGather, immediate flush, prefetching, and 3Ψ volume');
    const n = F.note(s, 'ZeRO-3 shards parameters too (16Ψ/N_d), gathering each layer on demand and hiding the 1.5× volume via prefetching.');
    const L = F.layer(s, (ctx, p) => {
      const ph = Math.round(clamp(p.st, 0, 5));
      const gatherOn = ph === 0 || ph === 1 || ph === 3 || ph === 4;
      const rsOn = ph === 4 || ph === 5;

      // Top: 4-GPU shardGrid showing persistent 1/N_d shards + ephemeral active layer AllGather
      F.shardGrid(ctx, {
        x: 132, y: 46, w: 616, nGpus: 4, colGap: 14, rowH: 38, rowGap: 8,
        rows: [
          {
            name: ph === 2 ? 'L_{0}, L_{1} W' : ph === 3 ? 'L_{2} W' : 'Layer n W', color: K.param,
            mode: gatherOn ? 'ephemeral' : 'sharded', gatherU: gatherOn ? 0.85 : 0,
            labels: g => `P_{${g}}`, formula: '2Ψ / N_{d} (+1L)',
          },
          {
            name: 'Layer n dW', color: K.grad,
            mode: rsOn ? 'sharded' : 'sharded',
            labels: g => `G_{${g}}`, formula: '2Ψ / N_{d}',
          },
          {
            name: 'Opt (k=12)', color: K.opt,
            mode: 'sharded', labels: g => `O_{${g}}`, formula: '12Ψ / N_{d}',
          },
        ],
      });
      const z3Comm = ph === 1
        ? { type: 'allgather', color: K.ok, label: 'Prefetch AllGather(L_{n+1}) while computing Forward(L_{n})' }
        : ph === 4
          ? { type: 'reducescatter', color: K.comm, label: 'Backward(L_{n}) overlaps AllGather(L_{n−1}) + ReduceScatter(L_{n+1})' }
          : (ph === 0 ? { type: 'allgather', color: K.comm, label: 'Ephemeral 1-layer AllGather → compute → immediate flush' } : null);
      if (z3Comm) {
        drawCommStrip(ctx, 132, 616, 4, 14, 236, z3Comm.type, z3Comm.color, z3Comm.label);
      }

      // Bottom: ZeRO-3 3-layer prefetch overlap timeline matching p-18.png
      const tCur = ph === 0 ? 11.4 : ph === 1 ? 2.3 : ph === 2 ? 3.6 : ph === 3 ? 6.4 : ph === 4 ? 10.2 : 11.4;
      F.overlapTimeline(ctx, {
        x: 34, y: 300, w: 892, labelW: 96, laneH: 34, gap: 10,
        t0: 0, t1: 11.4, tCur,
        lanes: [
          {
            name: 'Compute', color: K.fwd,
            blocks: [
              { t0: 1.0, t1: 2.3, label: 'F0', kind: 'fwd' },
              { t0: 2.3, t1: 3.6, label: 'F1', kind: 'fwd' },
              { t0: 3.6, t1: 4.9, label: 'F2', kind: 'fwd' },
              { t0: 4.9, t1: 6.4, label: 'B2', kind: 'bwd' },
              { t0: 6.4, t1: 7.9, label: 'B1', kind: 'bwd' },
              { t0: 7.9, t1: 9.4, label: 'B0', kind: 'bwd' },
              { t0: 10.2, t1: 11.1, label: 'Opt/N', kind: 'opt' },
            ],
          },
          {
            name: 'AllGather', color: K.ok,
            blocks: [
              { t0: 0.0, t1: 1.0, label: 'AG 0', kind: 'comm' },
              { t0: 1.0, t1: 2.1, label: 'AG 1', kind: 'ok' },
              { t0: 2.3, t1: 3.4, label: 'AG 2', kind: 'ok' },
              { t0: 4.9, t1: 6.1, label: 'AG 1', kind: 'ok' },
              { t0: 6.4, t1: 7.6, label: 'AG 0', kind: 'ok' },
            ],
          },
          {
            name: 'RedScat', color: K.comm,
            blocks: [
              { t0: 6.4, t1: 7.5, label: 'RS 2', kind: 'rs' },
              { t0: 7.9, t1: 9.0, label: 'RS 1', kind: 'rs' },
              { t0: 9.4, t1: 10.2, label: 'RS 0', kind: 'comm' },
            ],
          },
        ],
        stalls: [
          { lane: 0, t0: 0.0, t1: 1.0, label: 'AG0' },
          { lane: 0, t0: 9.4, t1: 10.2, label: 'RS0' },
        ],
        tLabel: '5 AllGathers (2L−1) + 3 ReduceScatters (L) → (3 − 1/3)Ψ = 2.67Ψ with L_{2} retained',
      });
    }, { st: 0 });

    s.step('Poster view of ZeRO-3 (FSDP): persistent static memory drops to 16Ψ/N_d; each layer is AllGathered on demand, immediately flushed after use, and overlapped via prefetching.', {
      hl: ['1', '2'], tok: ['L'], watch: { stage: 'ZeRO-3', mem: '16Ψ/Nd' }, trace: 'Persistent weights, grads, and opt states all sharded 1/N<sub>d</sub>',
    }, t => { t.mark(); });
    s.step('Before Forward(L0), ranks run AllGather(L0); while Forward(L0) computes, the communication stream prefetches AllGather(L1) so L1 arrives before F1 begins.', {
      hl: ['1', '3', '4'], tok: ['L'], watch: { compute: 'Fwd(L0)', prefetch: 'AG(L1)' }, trace: 'Overlap AG(L<sub>n+1</sub>) behind Forward(L<sub>n</sub>)',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Prefetching hides the forward AllGather cost as long as per-layer communication fits inside layer compute.');
      t.mark();
    });
    s.step('As soon as Forward(L0) and Forward(L1) finish, their non-owned weights are flushed immediately; peak ephemeral weight memory stays bounded at 1 to 2 layers.', {
      hl: ['4', '5'], tok: ['L'], watch: { flushed: 'L0, L1', peak_extra: '2 layers' }, trace: 'flush_params(L[l]) frees (N<sub>d</sub>−1)/N<sub>d</sub> weights immediately',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'On an 8B 32-layer model, double-buffered prefetch adds only 1.0 GB of ephemeral weight memory.');
      t.mark();
    });
    s.step('At the forward-to-backward turnaround, keeping the last layer L2 resident avoids one redundant AllGather, yielding 2L − 1 AllGathers per step (5 for L=3, 7 for L=4).', {
      hl: ['5', '6'], tok: ['L'], watch: { AllGathers: '2L - 1', retained: 'L_last' }, trace: 'Backward(L2) starts immediately without re-gathering L2',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'PyTorch verification on L=4 confirms 7 AllGathers (2.75Ψ elements) and 0.00e+00 parameter diff.');
      t.mark();
    });
    s.step('During backward, each layer re-gathers weights (another Ψ), computes dX and dW, flushes weights, and launches ReduceScatter(dW) (a third Ψ), totaling 3Ψ volume.', {
      hl: ['7', '8', '9'], tok: ['L', 'dw'], watch: { comm_vol: '3Ψ (1.5×)', overlap: 'AG + RS' }, trace: 'Ψ (fwd AG) + Ψ (bwd AG) + Ψ (bwd RS) = 3Ψ',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Total volume rises 1.5× over DP/ZeRO-2, and 2L − 1 collectives add base launch latency per layer.');
      t.mark();
    });
    s.step('After RS(L0) completes, each rank updates its 1/N_d FP32 master shard locally and casts to its local 1/N_d BF16 shard with no post-optimizer AllGather needed.', {
      hl: ['10'], tok: ['local_shard_1_over_Nd'], watch: { post_opt_AG: '0 B', parity: '0.00e+00' }, trace: 'Next forward pass gathers L0 on demand',
    }, t => {
      t.to(L, { st: 5 }, { dur: 0.7 });
      F.say(t, n, 'Prefetch overlap holds up to roughly DP ≤ 512 on fast networks; beyond that, ring latency dominates.');
      t.mark();
    });
    s.done();
  })();

  /* ================================================================
   * Scene 9 (#s-act-wall): The unsharded activation wall at long context (p-18.png)
   * ================================================================ */
  (function () {
    const A = window.CH02.c5_slips.acts_8b;
    const s = new Scene('#s-act-wall');
    F.title(s, 'The limit of DP + ZeRO: unsharded activations blow past 80 GB at long context');
    const n = F.note(s, 'Even with ZeRO-3 shrinking 8B static memory to 16 GB at DP=8, FlashAttention activations hit 73 GB at seq = 16,384.');
    const L = F.layer(s, (ctx, p) => {
      const ph = Math.round(clamp(p.st, 0, 3));
      const seqKey = ph === 1 ? '1024' : ph === 2 ? '4096' : '16384';
      const actGB = A[seqKey].flash_gb;

      // Left: 8B at DP = 8 across DP, ZeRO-1, ZeRO-2, ZeRO-3 at current sequence length
      F.tx(ctx, `8B model at DP = 8, mbs = 1, seq = ${seqKey} (FlashAttention, no ckpt)`, 310, 58, {
        size: 13, color: C.WHITE, bold: true,
      });
      F.memBars(ctx, [
        { label: 'DP=8', sub: '128 static', param: 16, grad: 16, opt: 96, act: actGB },
        { label: 'ZeRO-1', sub: '44 static', param: 16, grad: 16, opt: 12, act: actGB },
        { label: 'ZeRO-2', sub: '30 static', param: 16, grad: 2, opt: 12, act: actGB },
        { label: 'ZeRO-3', sub: '16 static', param: 2, grad: 2, opt: 12, act: actGB },
      ], {
        x: 68, y: 80, w: 460, h: 274, maxGB: 250, hbmCap: 80,
        hbmLabel: '80 GB H100 HBM', yt: [0, 40, 80, 120, 160, 200],
        legend: false, maxBarW: 62, highlightIdx: 3,
      });

      // Right: Sequence length growth curve for ZeRO-3 (16 GB static + activations)
      F.tx(ctx, 'DP=8 ZeRO-3 total vs sequence length', 748, 58, { size: 13, color: K.act, bold: true });
      F.memBars(ctx, [
        { label: '1k', sub: '20.6 GB', param: 2, grad: 2, opt: 12, act: A['1024'].flash_gb },
        { label: '4k', sub: '34.3 GB', param: 2, grad: 2, opt: 12, act: A['4096'].flash_gb },
        { label: '16k', sub: '89.0 GB', param: 2, grad: 2, opt: 12, act: A['16384'].flash_gb },
      ], {
        x: 598, y: 80, w: 300, h: 274, maxGB: 115, hbmCap: 80,
        hbmLabel: '80 GB HBM', yt: [0, 20, 40, 60, 80, 100],
        legend: false, maxBarW: 54, highlightIdx: ph === 1 ? 0 : ph === 2 ? 1 : 2,
      });

      // Bottom bridge panel to Chapter 3 (Tensor Parallelism)
      F.facts(ctx, 68, 396, 830, [
        ['ZeRO-3 static floor (8B, DP=8)', '16.0 GB (params 2 + grads 2 + opt 12)', K.param],
        [`FlashAttn activations (seq=${seqKey})`, `${actGB.toFixed(2)} GB (34·L·seq·mbs·h, unsharded)`, K.act],
        ['Next orthogonal axis (Ch 3)', 'Tensor Parallelism shards weights, grads, opt, and activations', K.tp],
      ], { size: 12, lh: 23, color: ph === 3 || ph === 0 ? K.oom : C.GREY_D });
    }, { st: 0 });

    s.step('Poster view: at seq = 16,384, ZeRO-3 cuts 8B static memory to 16 GB at DP=8, yet unsharded FlashAttention activations reach 73.0 GB and push total HBM to 89.0 GB (OOM on 80 GB).', t => { t.mark(); });
    s.step('At seq = 1,024, FlashAttention activations are only 4.56 GB, so ZeRO-1 (48.6 GB), ZeRO-2 (34.6 GB), and ZeRO-3 (20.6 GB) all fit comfortably inside 80 GB HBM.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At short context lengths, static model states dominate and ZeRO alone solves the memory wall.');
      t.mark();
    });
    s.step('At seq = 4,096, activations quadruple to 18.25 GB; ZeRO-2 (48.3 GB) and ZeRO-3 (34.3 GB) still fit easily without activation recomputation.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Activations scale linearly with sequence length under FlashAttention (and quadratically without it).');
      t.mark();
    });
    s.step('At seq = 16,384, activations jump to 73.01 GB (68.0 GiB), overflowing 80 GB even under ZeRO-3; sharding activations requires Tensor Parallelism (Ch 3) or Context Parallelism (Ch 4).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'ZeRO eliminates parameter redundancy across DP ranks, setting the stage for orthogonal Tensor Parallelism.');
      t.mark();
    });
    s.done();
  })();

  Companion.applyOnly();
})();
