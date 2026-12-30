/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Appendix A animated scenes.
 * Nine scenes (46 steps) covering Appendices A0-A3 (tiles 57-67):
 *   Scene 1 (#s-collectives-map)  : Taxonomy of 8 distributed collectives across 3 ranks (5 steps)
 *   Scene 2 (#s-ring-allreduce)   : Step-by-step Ring AllReduce = RS + AG with synced code (6 steps)
 *   Scene 3 (#s-ring-vs-tree)     : Ring vs Tree latency crossover, Barrier stragglers, NCCL/Gloo (5 steps)
 *   Scene 4 (#s-async-timing)     : Async CUDA launch trap & torch.cuda.Event with synced code (5 steps)
 *   Scene 5 (#s-profiler-ncu)     : PyTorch Profiler, H100 Nsight Compute roofline, C++ ext (5 steps)
 *   Scene 6 (#s-llm-scales)       : Appendix A2 GLU/non-GLU anatomy & 6 N D GPU-hours scales (5 steps)
 *   Scene 7 (#s-overlap-dp-zero3) : Appendix A3 DP vs ZeRO-3 / FSDP overlap timelines & curves (5 steps)
 *   Scene 8 (#s-overlap-tp)       : Appendix A3 Tensor Parallelism overlap & critical TP_max (5 steps)
 *   Scene 9 (#s-overlap-pp)       : Appendix A3 Pipeline Parallelism P2P overlap & 4-axis map (5 steps)
 *
 * Requires engine/scene.js, assets/fig.js (window.UspFig), and assets/appA-data.js (window.APPA).
 */
(function () {
  'use strict';
  const { Scene } = Companion;
  const F = UspFig, K = F.K, C = F.C;
  const { lerp, clamp, W, G, R, Bt, vec, seg, dot, bow, tx, rrect, panel, box, fade, layer, title, note, say, facts, axes, polyline, overlapTimeline } = F;
  const D = window.APPA || {};

  function clipFrame(ctx, P, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  /* ============================================================================
   * Scene 1 (#s-collectives-map): Distributed collectives across 3 ranks (5 steps)
   * ============================================================================ */
  function buildScene1() {
    const s = new Scene('#s-collectives-map');
    title(s, 'Appendix A0: Eight Distributed Collectives Across Three Ranks');

    function drawMiniCollective(ctx, ox, oy, w, h, cfg, alpha, hi) {
      fade(ctx, alpha, () => {
        panel(ctx, ox, oy, w, h, {
          color: hi ? K.hi : (cfg.accent || C.GREY_D),
          width: hi ? 2.2 : 1.3,
          fill: hi ? K.hi : cfg.accent,
          fillAlpha: hi ? 0.08 : 0.04,
          title: cfg.title,
          titleColor: hi ? K.hi : (cfg.accent || C.WHITE),
          titleSize: 13,
        });
        const lx = ox + 42, rx = ox + w - 118, bw = 82, bh = 25;
        const ys = [oy + 38, oy + 74, oy + 110];
        for (let r = 0; r < 3; r++) {
          tx(ctx, `R${r}`, ox + 20, ys[r] + bh / 2 + 1, { size: 11.5, color: K.GPU[r], font: 'mono', bold: true });
          const inLbl = cfg.inLabels[r];
          const outLbl = cfg.outLabels[r];
          box(ctx, lx, ys[r], bw, bh, inLbl, inLbl ? K.GPU[r] : C.GREY_D, {
            size: 11, font: 'mono', fillAlpha: inLbl ? 0.22 : 0.04, radius: 4,
            textColor: inLbl ? C.WHITE : C.GREY_C,
          });
          box(ctx, rx, ys[r], bw + 22, bh, outLbl, outLbl ? (cfg.outColors ? cfg.outColors[r] : cfg.accent) : C.GREY_D, {
            size: 11, font: 'mono', fillAlpha: outLbl ? 0.25 : 0.04, radius: 4,
            textColor: outLbl ? C.WHITE : C.GREY_C,
          });
        }
        // Arrows from left boxes to right boxes
        for (const [srcR, dstR, dashed] of cfg.arrows) {
          const x1 = lx + bw + 4, y1 = ys[srcR] + bh / 2;
          const x2 = rx - 4, y2 = ys[dstR] + bh / 2;
          vec(ctx, x1, y1, x2, y2, dashed ? C.GREY_B : (cfg.accent || K.comm), {
            width: dashed ? 1.3 : 1.9, head: 6.5, dash: dashed ? [4, 3] : [],
          });
        }
        if (cfg.opBadge) {
          const mx = (lx + bw + rx) / 2, my = ys[1] + bh / 2;
          box(ctx, mx - 18, my - 11, 36, 22, cfg.opBadge, K.hi, { size: 11, font: 'mono', fillAlpha: 0.3, radius: 4 });
        }
        tx(ctx, cfg.vol, ox + w / 2, oy + h - 14, { size: 11.5, color: C.GREY_B, font: 'mono' });
      });
    }

    const cardsA = [
      {
        title: 'Broadcast (src=0)', accent: K.fwd,
        inLabels: ['[1..5]', '', ''], outLabels: ['[1..5]', '[1..5]', '[1..5]'],
        arrows: [[0, 0, true], [0, 1, false], [0, 2, false]],
        vol: 'root sends (N-1)M; each peer recv M',
      },
      {
        title: 'Reduce (dst=0, SUM)', accent: K.grad,
        inLabels: ['[1..1]', '[2..2]', '[3..3]'], outLabels: ['[6..6]', '[2..2]', '[3..3]'],
        outColors: [K.grad, K.GPU[1], K.GPU[2]],
        arrows: [[0, 0, true], [1, 0, false], [2, 0, false]], opBadge: 'SUM',
        vol: 'only dst=0 updated; others unchanged',
      },
      {
        title: 'AllReduce (SUM)', accent: K.comm,
        inLabels: ['[1..1]', '[2..2]', '[3..3]'], outLabels: ['[6..6]', '[6..6]', '[6..6]'],
        arrows: [[0, 1, false], [1, 1, false], [2, 1, false], [1, 0, false], [1, 2, false]], opBadge: 'SUM',
        vol: 'ring vol = 2((N-1)/N)M per rank',
      },
      {
        title: 'Gather (dst=0)', accent: K.act,
        inLabels: ['A', 'B', 'C'], outLabels: ['[A, B, C]', '', ''],
        arrows: [[0, 0, true], [1, 0, false], [2, 0, false]],
        vol: 'dst=0 gathers (N-1) chunks',
      },
    ];

    const cardsB = [
      {
        title: 'AllGather', accent: K.act,
        inLabels: ['A', 'B', 'C'], outLabels: ['[A,B,C]', '[A,B,C]', '[A,B,C]'],
        arrows: [[0, 0, true], [0, 1, false], [0, 2, false], [1, 0, false], [1, 1, true], [1, 2, false], [2, 0, false], [2, 1, false], [2, 2, true]],
        vol: 'ring vol = ((N-1)/N)M per rank',
      },
      {
        title: 'Scatter (src=0)', accent: K.tp,
        inLabels: ['[A,B,C]', '', ''], outLabels: ['A', 'B', 'C'],
        outColors: [K.GPU[0], K.GPU[1], K.GPU[2]],
        arrows: [[0, 0, true], [0, 1, false], [0, 2, false]],
        vol: 'logical inverse of Gather',
      },
      {
        title: 'ReduceScatter (SUM)', accent: K.comm,
        inLabels: ['1,1,1', '2,4,8', '3,9,27'], outLabels: ['[6, 12]', '[14, 56]', '[36, 288]'],
        outColors: [K.GPU[0], K.GPU[1], K.GPU[2]],
        arrows: [[0, 1, false], [1, 1, false], [2, 1, false], [1, 0, false], [1, 2, false]], opBadge: 'SUM',
        vol: 'ring vol = ((N-1)/N)M; tile 60 ex',
      },
      {
        title: 'All-to-All (MoE / CP)', accent: K.ep,
        inLabels: ['a0,a1,a2', 'b0,b1,b2', 'c0,c1,c2'], outLabels: ['a0,b0,c0', 'a1,b1,c1', 'a2,b2,c2'],
        arrows: [[0, 0, true], [0, 1, false], [0, 2, false], [1, 0, false], [1, 1, true], [1, 2, false], [2, 0, false], [2, 1, false], [2, 2, true]],
        vol: 'personalized ((N-1)/N)M per rank',
      },
    ];

    const L = layer(s, (ctx, p) => {
      const pos = [[34, 56], [492, 56], [34, 246], [492, 246]];
      const cw = 434, ch = 176;
      const showB = R(p, 1, 2);

      // Group A fades out between st=1 and st=2
      if (1 - showB > 0.01) {
        cardsA.forEach((c, i) => {
          const hi = (p.st >= 0.5 && p.st <= 1.5 && (i === 1 || i === 2));
          drawMiniCollective(ctx, pos[i][0], pos[i][1], cw, ch, c, 1 - showB, hi);
        });
      }
      // Group B fades in at st=2
      if (showB > 0.01) {
        cardsB.forEach((c, i) => {
          const hi = (p.st >= 2.5 && p.st <= 3.5 && i === 2) || (p.st >= 3.5 && i === 3);
          drawMiniCollective(ctx, pos[i][0], pos[i][1], cw, ch, c, showB, hi);
        });
      }

      // Bottom summary badge at st=4
      fade(ctx, G(p, 4), () => {
        box(ctx, 130, 434, 700, 34, 'AllReduce = ReduceScatter + AllGather  |  Exact per-rank bytes: RS = AG = A2A = (N-1)/N · M', K.ok, {
          size: 12, font: 'mono', fillAlpha: 0.14, radius: 6,
        });
      });
    }, { st: 0 });

    const n = note(s, 'Collectives move or combine tensors across ranks between compute steps; dashed lines mark local data that stays on its rank.');
    s.step('Broadcast, Reduce, AllReduce, and Gather define the first four collective patterns on three ranks (tiles 57–59).', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('Reduce writes the global sum `[6..6]` only onto `dst=0`, whereas AllReduce replicates the sum onto every rank.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'In PyTorch dist.reduce, non-destination ranks keep their original tensors; dist.all_reduce updates all ranks identically.');
    });
    s.step('Tiles 59–61 cover AllGather, Scatter, and ReduceScatter; All-to-All is added here to complete the eight primitives linking Chapters 4 and 6.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'AllGather replicates each rank chunk everywhere; Scatter slices one root tensor across ranks without reduction.');
    });
    s.step('ReduceScatter sums across all ranks and partitions the result: the playbook 3-rank input produces `[6, 12]`, `[14, 56]`, `[36, 288]`.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Verified in checks/appA_checks.py (Check 1): rank 0 gets sum of slice 0, rank 1 slice 1, rank 2 slice 2.');
    });
    s.step('All-to-All exchanges distinct chunks between every pair of ranks, transferring `((N-1)/N) · M` off-rank bytes just like ReduceScatter and AllGather.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'All-to-All powers MoE token dispatch in Ch 6; Ring AllReduce pairs ReduceScatter and AllGather for 2((N-1)/N)M total traffic.');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 2 (#s-ring-allreduce): Step-by-step Ring AllReduce with synced code (6 steps)
   * ============================================================================ */
  function buildScene2() {
    const s = new Scene('#s-ring-allreduce', {
      code: {
        title: 'ring_all_reduce(chunks, N=4)',
        lang: 'py',
        lines: [
          ['1', 'chunks = split(tensor, N)     # K/N each'],
          ['2', 'for step in range(N - 1):     # ReduceScatter'],
          ['3', '  send = (r - step) % N; send_cw(send)'],
          ['4', '  chunks[r][recv] += recv_ccw()'],
          ['5', 'for step in range(N - 1):     # AllGather'],
          ['6', '  send = (r + 1 - step) % N; send_cw(send)'],
          ['7', '  chunks[r][recv] = recv_ccw()'],
          ['8', 'return cat(chunks)            # 2(N-1)/N * K'],
        ],
        vars: {
          N: K.hw, K: K.fwd, step: K.hi, send: K.comm, recv: K.ok, chunks: K.param,
        },
      },
    });
    title(s, 'Ring AllReduce on 4 GPUs: ReduceScatter (N-1 hops) + AllGather (N-1 hops)');

    // Compute exact per-GPU chunk states at each discrete stage 0..5.
    // Stage 0: initial (each rank has 1 partial term in each of 4 slots).
    // Stage 1: after RS hop 0 (2 terms in slot (r-1)%4).
    // Stage 2: after RS hop 1 (3 terms in slot (r-2)%4).
    // Stage 3: after RS hop 2 = N-1 (4 terms = FULL SUM in slot (r+1)%4).
    // Stage 4: after AG hops 0..1 (3 full-sum slots per rank).
    // Stage 5: after AG hop 2 = N-1 (all 4 slots = FULL SUM on every rank).
    function slotCount(stage, rank, slot) {
      if (stage === 0) return 1;
      if (stage <= 3) {
        // After k RS steps (k = stage), slot (rank - s - 1) % 4 got accumulated for s=0..k-1
        // Actually in our ring_reduce_scatter: step s sends idx=(r-s)%4 from r to r+1, so rank r receives (r-1-s)%4.
        // The chain that reaches full sum at rank r is slot (r + 1) % 4 after 3 steps.
        // Trace how many partial values sit in (rank, slot):
        let cnt = 1;
        // Simulate exact counts up to k = stage
        const arr = Array.from({ length: 4 }, () => [1, 1, 1, 1]);
        for (let st = 0; st < stage; st++) {
          const msgs = [];
          for (let r = 0; r < 4; r++) {
            const sIdx = (r - st + 4) % 4;
            msgs[(r + 1) % 4] = [sIdx, arr[r][sIdx]];
          }
          for (let r = 0; r < 4; r++) {
            const [rIdx, val] = msgs[r];
            arr[r][rIdx] += val;
          }
        }
        return arr[rank][slot];
      }
      // AllGather phase: start from RS final state where rank r owns full sum (val=4) at (r+1)%4
      const agSteps = stage === 4 ? 2 : 3;
      const done = Array.from({ length: 4 }, (_, r) => {
        const row = [1, 1, 1, 1];
        row[(r + 1) % 4] = 4;
        return row;
      });
      for (let st = 0; st < agSteps; st++) {
        const msgs = [];
        for (let r = 0; r < 4; r++) {
          const sIdx = (r + 1 - st + 4) % 4;
          msgs[(r + 1) % 4] = [sIdx, done[r][sIdx]];
        }
        for (let r = 0; r < 4; r++) {
          const [rIdx, val] = msgs[r];
          done[r][rIdx] = val;
        }
      }
      return done[rank][slot];
    }

    const slotNames = ['a', 'b', 'c', 'd'];
    const L = layer(s, (ctx, p) => {
      const stage = Math.min(5, Math.round(p.st));
      const frac = p.st - Math.floor(p.st);
      const phaseName = stage === 0 ? 'Initial shards' : (stage <= 3 ? `Phase 1: ReduceScatter (hop ${stage}/3)` : `Phase 2: AllGather (hop ${stage === 4 ? '2' : '3'}/3)`);
      const phaseCol = stage === 0 ? C.GREY_B : (stage <= 3 ? K.grad : K.ok);

      tx(ctx, phaseName, 330, 62, { size: 14, color: phaseCol, bold: true });

      // Draw 4 GPU rows horizontally with ring wrap-around arrows on left/right
      const gx = 92, gy0 = 92, rowGap = 76, cardW = 472, cardH = 58;
      const cellW = 88, cellH = 38, cellGap = 10;

      for (let r = 0; r < 4; r++) {
        const y = gy0 + r * rowGap;
        panel(ctx, gx, y, cardW, cardH, {
          color: K.GPU[r], fill: K.GPU[r], fillAlpha: 0.05, radius: 7,
        });
        tx(ctx, `GPU ${r}`, gx - 34, y + cardH / 2 + 1, { size: 12.5, color: K.GPU[r], font: 'mono', bold: true });

        for (let sl = 0; sl < 4; sl++) {
          const cx = gx + 18 + sl * (cellW + cellGap);
          const cy = y + 10;
          const cnt = slotCount(stage, r, sl);
          const isFull = cnt === 4;
          const isPartial = cnt > 1 && cnt < 4;
          const col = isFull ? K.ok : (isPartial ? K.grad : K.param);
          const lbl = isFull ? `Σ${slotNames[sl]}` : (cnt === 1 ? `${slotNames[sl]}_{${r}}` : `${cnt}·${slotNames[sl]}`);
          box(ctx, cx, cy, cellW, cellH, lbl, col, {
            size: 12.5, font: 'math', fillAlpha: isFull ? 0.32 : (isPartial ? 0.24 : 0.14), radius: 5,
            bold: isFull,
          });
        }

        // Clockwise arrow to next GPU (r -> r+1)
        const yMid = y + cardH / 2;
        if (r < 3) {
          const ynMid = gy0 + (r + 1) * rowGap + cardH / 2;
          vec(ctx, gx + cardW + 12, yMid + 10, gx + cardW + 12, ynMid - 10, K.comm, { width: 2.2, head: 7.5 });
        } else {
          // Wrap-around from GPU 3 back to GPU 0 along right rail
          const rx = gx + cardW + 40;
          seg(ctx, gx + cardW + 6, yMid, rx, yMid, K.comm, { width: 2.2 });
          seg(ctx, rx, yMid, rx, gy0 + cardH / 2, K.comm, { width: 2.2 });
          vec(ctx, rx, gy0 + cardH / 2, gx + cardW + 8, gy0 + cardH / 2, K.comm, { width: 2.2, head: 7.5 });
          tx(ctx, 'ring', rx + 20, (yMid + gy0 + cardH / 2) / 2, { size: 11.5, color: K.comm, font: 'mono' });
        }
      }

      // Live volume meter panel on right
      const hopsDone = stage <= 3 ? stage : (stage === 4 ? 5 : 6);
      const volFrac = hopsDone / 4; // in units of K
      const px = 656, py = 86, pw = 278;
      facts(ctx, px, py, pw, [
        ['Ranks N', '4', C.WHITE],
        ['Hops done', `${hopsDone} / 6`, K.hi],
        ['Chunk size', 'K / 4', K.param],
        ['RS volume', `${Math.min(hopsDone, 3)}/4 · K`, K.grad],
        ['AG volume', `${Math.max(0, hopsDone - 3)}/4 · K`, K.ok],
        ['Total / rank', `${volFrac.toFixed(2)} · K`, K.comm],
      ], { title: 'Per-rank ring traffic', size: 11.5, lh: 24, color: K.comm });

      // Progress bar for 2(N-1)/N * K = 1.5 K (18 px clear below facts() bottom at y=270)
      const bx = px, by = py + 214, bw = pw, bh = 24;
      tx(ctx, 'Cumulative bytes sent per rank (target 1.50 K)', bx + bw / 2, by - 12, { size: 11.5, color: C.GREY_B });
      ctx.save();
      ctx.fillStyle = '#121621'; ctx.fillRect(bx, by, bw, bh);
      const rsW = (Math.min(hopsDone, 3) / 6) * bw;
      const agW = (Math.max(0, hopsDone - 3) / 6) * bw;
      ctx.fillStyle = K.grad; ctx.globalAlpha = 0.72; ctx.fillRect(bx, by, rsW, bh);
      ctx.fillStyle = K.ok; ctx.globalAlpha = 0.78; ctx.fillRect(bx + rsW, by, agW, bh);
      ctx.globalAlpha = 1; ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.strokeRect(bx, by, bw, bh);
      ctx.restore();
      tx(ctx, `${hopsDone}/4 K`, bx + bw / 2, by + bh / 2 + 1, { size: 11.5, color: C.WHITE, font: 'mono', bold: true });

      // Exact formula box
      box(ctx, px, by + 40, bw, 56, 'V = 2 · (N - 1) / N · K', K.hi, {
        size: 13.5, font: 'math', fillAlpha: 0.1, radius: 6,
        sub: 'approaches 2K as N grows', subColor: C.GREY_B, subSize: 11.5,
      });

      // Suppress unused frac lint
      void frac;
    }, { st: 0 });

    const n = note(s, 'Each GPU splits its length-K tensor into N=4 equal chunks; all 4 GPUs transmit clockwise simultaneously.');
    s.step('Each GPU starts with four local chunks (`a, b, c, d`), ready to send one chunk per hop around the ring (tile 61).', {
      hl: ['1'], tok: ['chunks', 'N', 'K'],
      watch: { phase: 'init', hops: '0 / 6', vol: '0.00 K' },
      trace: 'chunks = split(tensor, 4) → 4 chunks of K/4 elements per GPU',
    }, t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('ReduceScatter hop 1: every GPU sends one chunk clockwise and sums the incoming chunk into its matching slot.', {
      hl: ['2', '3', '4'], tok: ['step', 'send', 'recv'],
      watch: { phase: 'RS hop 1', hops: '1 / 6', vol: '0.25 K' },
      trace: 'GPU r sends chunk r → GPU (r+1)%4 adds into slot r (2 terms summed)',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'On every hop each GPU sends K/4 elements to its right neighbor while it receives K/4 from its left one.');
    });
    s.step('ReduceScatter hop 2: each partial sum advances one more link and accumulates a third rank contribution.', {
      hl: ['2', '3', '4'], tok: ['step', 'send', 'recv'],
      watch: { phase: 'RS hop 2', hops: '2 / 6', vol: '0.50 K' },
      trace: 'Partial sums grow from 2 terms to 3 terms; cumulative traffic = 0.50 K',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'No central bottleneck node exists: all four GPUs perform identical send, receive, and add work.');
    });
    s.step('ReduceScatter finishes at hop `N - 1 = 3`: each GPU owns one completely reduced chunk after `(N-1)/N · K = 0.75 K` traffic.', {
      hl: ['2', '3', '4'], tok: ['chunks', 'recv'],
      watch: { phase: 'RS done', hops: '3 / 6', vol: '0.75 K' },
      trace: 'GPU 0 holds Σb, GPU 1 holds Σc, GPU 2 holds Σd, GPU 3 holds Σa',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Phase 1 alone is the standalone ReduceScatter collective used by ZeRO-2 and ZeRO-3 for gradient sharding.');
    });
    s.step('AllGather hops 1–2 circulate the completed sums clockwise, overwriting local slots without further additions.', {
      hl: ['5', '6', '7'], tok: ['step', 'send', 'recv'],
      watch: { phase: 'AG hops 1-2', hops: '5 / 6', vol: '1.25 K' },
      trace: 'Each rank forwards its latest full sum clockwise; 3 of 4 slots complete',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Phase 2 copies completed chunks around the ring using the exact same (N-1)/N · K transfer volume.');
    });
    const maxCheck1Err = Math.max(...((D.c1_collectives && D.c1_collectives.by_n) || [{ ar_max_err: 5.33e-15 }]).map(r => r.ar_max_err));
    s.step('AllGather finishes at hop `2(N-1) = 6`: all four GPUs hold `[Σa, Σb, Σc, Σd]` with exact `2(N-1)/N · K = 1.50 K` traffic per rank.', {
      hl: ['8'], tok: ['chunks', 'K'],
      watch: { phase: 'complete', hops: '6 / 6', vol: '1.50 K' },
      trace: 'V<sub>ring</sub> = 2 · (N − 1)/N · K → 2K bytes per rank at large N',
    }, t => {
      t.to(L, { st: 5 }, { dur: 0.7 });
      say(t, n, `Verified in checks/appA_checks.py (Check 1, K=128): exact 2(N-1)/N · M bytes and <= ${maxCheck1Err.toExponential(2)} FP64 error for N = 1, 2, 4, 8.`);
    });
    s.done();
  }

  /* ============================================================================
   * Scene 3 (#s-ring-vs-tree): Ring vs Tree crossover, Barrier, NCCL/Gloo (5 steps)
   * ============================================================================ */
  function buildScene3() {
    const s = new Scene('#s-ring-vs-tree');
    title(s, 'Ring vs Tree AllReduce Crossover, Barrier Stragglers, and Backends');

    const curve = (D.c2_ring_vs_tree && D.c2_ring_vs_tree.curve_ib64) || [];
    const ringPts = curve.map(pt => [pt.msg_bytes, pt.t_ring_ms]);
    const treePts = curve.map(pt => [pt.msg_bytes, pt.t_tree_ms]);
    const mStar = 5.6822e6; // verified in Check 2
    const tStar = 1.484;    // ms at crossover

    const P = axes({
      x: 78, y: 74, w: 468, h: 274,
      logx: true, logy: true,
      xr: [1024, 1073741824], yr: [0.05, 500],
      xt: [1024, 65536, 1048576, 16777216, 268435456],
      yt: [0.1, 1, 10, 100],
      fx: v => v >= 1048576 ? `${Math.round(v / 1048576)}M` : `${Math.round(v / 1024)}K`,
      fy: v => `${v}`,
      xlab: 'Message size M (bytes, N = 64 IB 50 GB/s, α = 10 µs)',
      ylab: 'AllReduce latency (ms)',
      ylabDx: 44,
    });

    const L = layer(s, (ctx, p) => {
      // Shaded Tree-wins vs Ring-wins regions on left plot
      const xCross = P.X(mStar);
      ctx.save();
      ctx.fillStyle = K.act; ctx.globalAlpha = 0.06 + 0.08 * W(p, 1);
      ctx.fillRect(P.x, P.y, xCross - P.x, P.h);
      ctx.fillStyle = K.comm; ctx.globalAlpha = 0.06 + 0.08 * W(p, 2);
      ctx.fillRect(xCross, P.y, P.x + P.w - xCross, P.h);
      ctx.restore();

      P.draw(ctx);
      clipFrame(ctx, P, () => {
        polyline(ctx, P, ringPts, K.comm, { width: 2.5 });
        polyline(ctx, P, treePts, K.act, { width: 2.5 });
      });

      // Crossover vertical dashed line & dot
      seg(ctx, xCross, P.y + 18, xCross, P.y + P.h, K.hi, { width: 1.5, dash: [5, 4] });
      dot(ctx, xCross, P.Y(tStar), K.hi, 5.5);
      tx(ctx, 'M* = 5.68 MB', xCross, P.y + 10, { size: 12, color: K.hi, bold: true });

      // Curve labels well clear of curves and borders
      tx(ctx, 'Tree (2 log_{2} N hops)', P.X(24000), P.Y(0.08), { size: 11.5, color: K.act, font: 'math', bold: true });
      tx(ctx, 'Ring (2(N-1) hops)', P.X(28000), P.Y(2.2), { size: 11.5, color: K.comm, font: 'math', bold: true });
      tx(ctx, 'Tree wins', P.X(18000), P.Y(260), { size: 11.5, color: K.act });
      tx(ctx, 'Ring wins', P.X(120e6), P.Y(260), { size: 11.5, color: K.comm });

      // Right top panel: Barrier straggler diagram (tile 62)
      const bx = 582, by = 68, bw = 346, bh = 186;
      const hiBar = W(p, 3);
      panel(ctx, bx, by, bw, bh, {
        title: 'Barrier Straggler Stall (tile 62)', color: hiBar > 0.3 ? K.bubble : C.GREY_D,
        titleColor: hiBar > 0.3 ? K.bubble : C.GREY_A, fill: K.bubble, fillAlpha: 0.04 + 0.05 * hiBar,
      });
      const sleepSec = [0, 1.0, 2.0];
      const barX = bx + 56, barMaxW = 216, barWall = barX + barMaxW;
      for (let r = 0; r < 3; r++) {
        const ry = by + 44 + r * 38;
        tx(ctx, `R${r}`, bx + 28, ry + 13, { size: 11.5, color: K.GPU[r], font: 'mono', bold: true });
        const workW = (sleepSec[r] / 2.0) * barMaxW;
        if (r > 0) box(ctx, barX, ry, workW, 24, `${r}s`, K.GPU[r], { size: 11, font: 'mono', fillAlpha: 0.32, radius: 4 });
        if (workW < barMaxW - 2) {
          box(ctx, barX + workW + 2, ry, barMaxW - workW - 2, 24, r === 0 ? '0s, idle wait 2 s' : 'idle wait 1 s', K.bubble, {
            size: 10.5, font: 'sans', fillAlpha: 0.16, dash: [3, 3], radius: 4, textColor: K.bubble,
          });
        }
        box(ctx, barWall + 8, ry, 52, 24, '2.00s', K.ok, { size: 10.5, font: 'mono', fillAlpha: 0.2, radius: 4 });
      }
      seg(ctx, barWall + 3, by + 36, barWall + 3, by + 158, K.bubble, { width: 2, dash: [5, 3] });
      tx(ctx, 'dist.barrier()', barWall + 3, by + 172, { size: 11, color: K.bubble, font: 'mono', bold: true });

      // Right bottom panel: Backend decision matrix (tile 62)
      const mx = 582, my = 272, mw = 346;
      const hiBack = W(p, 4);
      facts(ctx, mx, my, mw, [
        ['GPU-GPU (NVLink/IB)', 'NCCL (Ring+Tree)', K.ok],
        ['CPU-CPU / CPU-GPU', 'Gloo', K.fwd],
        ['HPC clusters', 'MPI (optional)', C.GREY_B],
        ['N=64 Ring vs Tree', '126 vs 12 hops', K.hi],
      ], { title: 'PyTorch Distributed Backends', size: 11.5, lh: 24, color: hiBack > 0.3 ? K.ok : C.GREY_D });

      // Bottom left callout for current focus
      const callText = p.st < 1.5
        ? 'Small M (< 5.68 MB): Ring pays 1.26 ms hop latency vs Tree 0.12 ms (10.5x faster)'
        : (p.st < 2.5 ? 'Large M (64 MiB): Ring finishes in 3.90 ms vs unpipelined Tree 16.23 ms'
          : 'Avoid unnecessary dist.barrier() calls; NCCL auto-switches Tree (small) to Ring (large)');
      tx(ctx, callText, 312, 424, { size: 12, color: C.WHITE });
    }, { st: 0 });

    const n = note(s, 'Ring AllReduce minimizes bandwidth cost 2((N-1)/N)M/BW, while Tree AllReduce minimizes hop latency 2 log2(N) α.');
    s.step('At `N = 64` on 50 GB/s IB (`α = 10 µs`), Ring and Binary Tree cross at `M* = 5.68 MB`; Barrier stalls fast ranks on tile 62.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('Below `5.68 MB`, latency dominates: Ring executes `2(N-1) = 126` hops (`1.26 ms`) while a tree needs only `2 log2(N) = 12` hops (`0.12 ms`, `10.5x` lower).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Small messages cannot fill a 64-GPU ring pipeline; NCCL uses Double Binary Trees to get log2(N) latency with full bandwidth.');
    });
    s.step('Above `5.68 MB`, bandwidth dominates: at `64 MiB`, Ring finishes in `3.90 ms` versus `16.23 ms` for an unpipelined binary tree.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Gradient buckets in DP (25-250 MB) sit far to the right of M*, where Ring AllReduce saturates link bandwidth.');
    });
    s.step('On tile 62, `dist.barrier()` forces rank 0 (0 s sleep) and rank 1 (1 s) to wait until rank 2 (2 s) arrives at `2.00 s`.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Unneeded barriers amplify straggler jitter across every step instead of letting faster ranks overlap the next iteration.');
    });
    s.step('PyTorch selects `NCCL` for GPU-GPU collectives (auto-switching Ring and Double Binary Tree) and `Gloo` for CPU collectives (tile 62).', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'All crossover points M* are verified analytically and numerically in checks/appA_checks.py (Check 2).');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 4 (#s-async-timing): Async CUDA launch trap & Event timing (5 steps, code)
   * ============================================================================ */
  function buildScene4() {
    const s = new Scene('#s-async-timing', {
      code: {
        title: 'profile_pytorch(func, x)  [tile 63]',
        lang: 'py',
        lines: [
          ['1', 'start = torch.cuda.Event(enable_timing=True)'],
          ['2', 'end   = torch.cuda.Event(enable_timing=True)'],
          ['3', 'for _ in range(10): func(x)   # warmup'],
          ['4', 'start.record()                # GPU stream'],
          ['5', 'func(x)                       # async launch'],
          ['6', 'end.record()                  # GPU stream'],
          ['7', 'torch.cuda.synchronize()      # wait GPU'],
          ['8', 'return start.elapsed_time(end)'],
        ],
        vars: {
          start: K.ok, end: K.ok, func: K.fwd, x: K.act,
        },
      },
    });
    title(s, 'Appendix A1: Why time.time() Lies Under Asynchronous CUDA Launches');

    const cpuData = (D.c3_profiling && D.c3_profiling.local_cpu) || {
      unsynced_median_ms: 0.0228, synced_median_ms: 1.414, underreport_factor: 62.0,
    };

    const L = layer(s, (ctx, p) => {
      const tCur = lerp(10, 10, 1);
      // Timeline spans 0..520 us (matching H100 tile 63-64 LayerNorm trace)
      const lanes = [
        {
          name: 'CPU Host', color: K.fwd,
          blocks: [
            { t0: 0, t1: 56, label: 'layer_norm', kind: 'fwd' },
            ...(p.st >= 2.5 ? [{ t0: 56, t1: 482, label: 'cuda.synchronize() wait', kind: 'bubble', fillAlpha: 0.16 }] : []),
          ],
        },
        {
          name: 'GPU Stream 7', color: K.act,
          blocks: [
            { t0: 45, t1: 482, label: 'vectorized_layer_norm_kernel (436.6 us)', kind: 'ok' },
          ],
        },
      ];
      const deps = [{ fromLane: 0, fromT: 45, toLane: 1, toT: 45, color: K.comm }];
      const tl = overlapTimeline(ctx, {
        x: 34, y: 74, w: 892, labelW: 120, laneH: 48, gap: 26,
        t0: 0, t1: 520, tCur: 520, lanes, deps, tLabel: p.st < 2.5 ? 'time (us), launch offset illustrative' : ' ',
      });
      void tCur;

      // Naive time.time() bracket (st=0,1)
      fade(ctx, Bt(p, 0, 1), () => {
        const x0 = tl.X(0), x1 = tl.X(56);
        const by = 58;
        seg(ctx, x0, by, x1, by, K.bubble, { width: 2.2 });
        seg(ctx, x0, by - 5, x0, by + 5, K.bubble, { width: 2 });
        seg(ctx, x1, by - 5, x1, by + 5, K.bubble, { width: 2 });
        tx(ctx, 'time.time(): 56 us (host side only)', (x0 + x1) / 2 + 86, by - 12, { size: 11.5, color: K.bubble, bold: true });
      });

      // GPU Event markers (st >= 3)
      fade(ctx, G(p, 3), () => {
        const xs = tl.X(45), xe = tl.X(482), ey = 216;
        dot(ctx, xs, ey - 18, K.ok, 5);
        dot(ctx, xe, ey - 18, K.ok, 5);
        seg(ctx, xs, ey, xe, ey, K.ok, { width: 2.3 });
        tx(ctx, 'start.record()', xs, ey + 16, { size: 11, color: K.ok, font: 'mono' });
        tx(ctx, 'end.record()', xe, ey + 16, { size: 11, color: K.ok, font: 'mono' });
        tx(ctx, 'start.elapsed_time(end) = 436.6 us (true GPU kernel)', (xs + xe) / 2, ey + 16, { size: 12, color: K.ok, bold: true });
      });

      // Bottom comparison cards: H100 tile 64 trace vs Apple M3 Max local async-queue measurement
      const cy = 266;
      facts(ctx, 36, cy, 428, [
        ['Host layer_norm call', '55.9 us', K.comm],
        ['GPU kernel, same table', '433.0 us', K.ok],
        ['Naive time.time() bias', 'about 7.7x too low', K.bubble],
        ['Warmup before record', '10 iterations', K.hi],
      ], { title: 'Playbook H100 Trace (tiles 63-64)', size: 11.5, lh: 24, color: p.st < 3.5 ? K.fwd : C.GREY_D });

      facts(ctx, 488, cy, 438, [
        ['Workload (20 trials)', '4x LN 2048x2048', C.GREY_B],
        ['Unsynced enqueue med.', `${cpuData.unsynced_median_ms.toFixed(4)} ms`, K.bubble],
        ['Synced complete med.', `${cpuData.synced_median_ms.toFixed(3)} ms`, K.ok],
        ['Measured under-report', `${cpuData.underreport_factor.toFixed(1)}x too low`, K.hi],
      ], { title: 'Local Apple M3 Max Async-Queue Check', size: 11.5, lh: 24, color: p.st >= 3.5 ? K.hi : C.GREY_D });

      // Warmup badge at st=2
      fade(ctx, W(p, 2), () => {
        box(ctx, 210, 412, 540, 36, 'Warmup (10 iters) stabilizes CUDA allocator & clocks before timing', K.hi, {
          size: 12.5, fillAlpha: 0.14, radius: 6,
        });
      });
    }, { st: 0 });

    const n = note(s, 'CPU threads enqueue CUDA kernels asynchronously onto a GPU stream and return immediately while the GPU executes later.');
    s.step('On H100 (tiles 63–64), one `layer_norm` call keeps the CPU busy for `55.9 us` (`12.2 us` of it in `cudaLaunchKernel`), while GPU stream 7 runs the kernel for `436.6 us`.', {
      hl: ['5'], tok: ['func', 'x'],
      watch: { cpu: 'launch only', gpu: '436.6 us', sync: 'missing' },
      trace: 'CPU enqueues vectorized_layer_norm_kernel onto stream 7 and returns immediately',
    }, t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('Wrapping `func(x)` in plain `time.time()` stops right after kernel launch, missing almost the entire GPU execution.', {
      hl: ['5'], tok: ['func'],
      watch: { timer: 'time.time()', reads: 'host enqueue', bias: 'severe' },
      trace: 'Unsynchronized wall clock captures Python + cudaLaunchKernel overhead, not kernel runtime',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Because the CPU never waits for stream 7, time.time() reports launch overhead instead of GPU execution time.');
    });
    s.step('Running 10 warmup iterations before recording removes first-call CUDA context setup, kernel loading, and caching-allocator noise.', {
      hl: ['1', '2', '3'], tok: ['start', 'end', 'func'],
      watch: { warmup: '10 iters', events: 'allocated', sync: 'pending' },
      trace: 'for _ in range(10): func(x) stabilizes GPU clocks and memory pool',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Always warm up GPU kernels and allocate CUDA Event handles before the timed region begins.');
    });
    s.step('`start.record()` and `end.record()` place hardware timestamps on stream 7; `torch.cuda.synchronize()` waits for completion before reading elapsed time.', {
      hl: ['4', '6', '7', '8'], tok: ['start', 'end'],
      watch: { sync: 'complete', gpu: '436.6 us', method: 'CUDA Event' },
      trace: 'start.elapsed_time(end) → 0.4366 ms measured directly on GPU hardware clock',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'CUDA Events measure device-side execution cleanly without including Python dispatch latency between start and end.');
    });
    s.step(`Reproduced locally on Apple M3 Max CPU with an async worker stream (20 trials): unsynced timing under-reports true latency by \`${cpuData.underreport_factor.toFixed(1)}x\`.`, {
      hl: ['7', '8'], tok: ['start', 'end'],
      watch: {
        unsynced: `${cpuData.unsynced_median_ms.toFixed(4)} ms`,
        synced: `${cpuData.synced_median_ms.toFixed(3)} ms`,
        ratio: `${cpuData.underreport_factor.toFixed(1)}x`,
      },
      trace: `Verified in checks/appA_checks.py (Check 3): ${cpuData.unsynced_median_ms.toFixed(4)} ms enqueue vs ${cpuData.synced_median_ms.toFixed(3)} ms completion`,
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'The factor here depends on how much work we queue per trial; the H100 table on tile 63 gives about 7.7x.');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 5 (#s-profiler-ncu): PyTorch Profiler, H100 ncu roofline, C++ ext (5 steps)
   * ============================================================================ */
  function buildScene5() {
    const s = new Scene('#s-profiler-ncu');
    title(s, 'Appendix A1: PyTorch Profiler, H100 Nsight Compute Roofline, and C++ Extensions');

    const ncu = (D.c3_profiling && D.c3_profiling.h100_ncu) || {
      sm_pct: 24.06, dram_pct: 78.13, l2_pct: 74.86, l1_pct: 18.29,
      arith_intensity_flop_per_b: 0.625, achieved_fp32_tflops: 1.145,
      eff_dram_gbps: 1832.3, h100_fp32_peak_tflops: 66.9, h100_hbm_bw_gbps: 3350.0,
      h100_fp32_ridge: 19.97, h100_bf16_peak_tflops: 989.0, h100_bf16_ridge: 295.2,
    };

    // yr upper bound = 4000 >= 4.04x highest roof (989 TFLOP/s BF16) for generous headroom!
    const P = axes({
      x: 78, y: 74, w: 468, h: 280,
      logx: true, logy: true,
      xr: [0.2, 1000], yr: [0.2, 4000],
      xt: [0.25, 1, 4, 16, 64, 256, 1000],
      yt: [1, 10, 100, 1000],
      fx: v => v < 1 ? `${v}` : `${v}`,
      fy: v => `${v}`,
      xlab: 'Arithmetic intensity (FLOP / byte)',
      ylab: 'Throughput (TFLOP/s)',
      ylabDx: 44,
    });

    // Build H100 HBM3 3.35 TB/s slope + FP32 66.9 roof + BF16 989 roof
    const bwT = ncu.h100_hbm_bw_gbps / 1000.0; // 3.35 TFLOP/s per (FLOP/B)
    const fp32Roof = [[0.2, 0.2 * bwT], [ncu.h100_fp32_ridge, ncu.h100_fp32_peak_tflops], [1000, ncu.h100_fp32_peak_tflops]];
    const bf16Roof = [[ncu.h100_fp32_ridge, ncu.h100_fp32_peak_tflops], [ncu.h100_bf16_ridge, ncu.h100_bf16_peak_tflops], [1000, ncu.h100_bf16_peak_tflops]];

    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      clipFrame(ctx, P, () => {
        polyline(ctx, P, fp32Roof, K.fwd, { width: 2.4 });
        polyline(ctx, P, bf16Roof, K.opt, { width: 2.2, dash: [6, 4] });
      });
      // Roof annotations with >= 18 px clearance from lines & frame
      tx(ctx, 'H100 BF16 roof: 989 TFLOP/s', P.X(220), P.Y(1550), { size: 11.5, color: K.opt, bold: true });
      tx(ctx, 'H100 FP32 roof: 66.9 TFLOP/s', P.X(220), P.Y(40), { size: 11.5, color: K.fwd, bold: true });
      tx(ctx, 'HBM3 3.35 TB/s', P.X(0.9), P.Y(17), { size: 11.5, color: K.act });

      // LayerNorm operating point from tile 64 ncu screenshot
      const lx = P.X(ncu.arith_intensity_flop_per_b), ly = P.Y(ncu.achieved_fp32_tflops);
      dot(ctx, lx, ly, K.bubble, 6.5);
      tx(ctx, 'LayerNorm by hand (0.625, 1.15)', lx + 14, ly + 6, { size: 11.5, color: K.bubble, align: 'left', bold: true });
      const mx = P.X(1.53), my = P.Y(4.01);
      dot(ctx, mx, my, K.hi, 5.5);
      tx(ctx, 'from ncu counters (1.5, 4.0)', mx + 12, my + 8, { size: 11.5, color: K.hi, align: 'left', bold: true });

      // Fusion shift arrow at st >= 3
      fade(ctx, G(p, 3), () => {
        const fx = P.X(6.0), fy = P.Y(16.0);
        // Straight and parallel to the bandwidth slope: a kernel cannot pass above the roof
        vec(ctx, mx + 7, my - 5, fx - 7, fy + 5, K.ok, { width: 2.2, head: 8 });
        dot(ctx, fx, fy, K.ok, 5.5);
        tx(ctx, 'Fused kernel (illustrative)', fx + 12, fy + 6, { size: 11.5, color: K.ok, align: 'left', bold: true });
      });

      // Right top: Nsight Compute throughput gauges (tile 64)
      const gx = 582, gy = 68, gw = 346, gh = 178;
      panel(ctx, gx, gy, gw, gh, {
        title: 'H100 Nsight Compute (tile 64 ncu)', color: p.st >= 1.5 && p.st <= 2.5 ? K.bubble : C.GREY_D,
        titleColor: C.WHITE, fill: K.act, fillAlpha: 0.04,
      });
      const metrics = [
        ['DRAM Throughput', ncu.dram_pct, K.bubble],
        ['L2 Cache', ncu.l2_pct, K.comm],
        ['Compute (SM)', ncu.sm_pct, K.fwd],
        ['L1 / TEX Cache', ncu.l1_pct, K.act],
      ];
      metrics.forEach(([lbl, val, col], i) => {
        const ry = gy + 40 + i * 32;
        tx(ctx, lbl, gx + 12, ry + 10, { size: 11.5, color: C.GREY_B, align: 'left' });
        const bx = gx + 132, bw = 152;
        ctx.save();
        ctx.fillStyle = '#141822'; ctx.fillRect(bx, ry + 2, bw, 15);
        ctx.fillStyle = col; ctx.globalAlpha = 0.78; ctx.fillRect(bx, ry + 2, (val / 100) * bw, 15);
        ctx.restore();
        tx(ctx, `${val.toFixed(1)}%`, bx + bw + 8, ry + 10, { size: 11.5, color: col, align: 'left', font: 'mono', bold: true });
      });

      // Right bottom: Profiler schedule (st=1) OR C++ extension pipeline (st=4)
      const px = 582, py = 264, pw = 346, ph = 158;
      if (p.st < 3.5) {
        panel(ctx, px, py, pw, ph, {
          title: 'PyTorch Profiler Schedule (tile 63)', color: W(p, 1) > 0.3 ? K.hi : C.GREY_D,
          titleColor: W(p, 1) > 0.3 ? K.hi : C.GREY_A,
        });
        const segs = [
          ['wait=1', 1, C.GREY_C], ['warmup=3', 3, K.comm], ['active=2', 2, K.ok],
        ];
        let sx = px + 18;
        const unitW = 51;
        segs.forEach(([lbl, cnt, col]) => {
          box(ctx, sx, py + 42, cnt * unitW - 4, 34, lbl, col, { size: 11, font: 'mono', fillAlpha: 0.25, radius: 5 });
          sx += cnt * unitW;
        });
        tx(ctx, '2 calls ran, about 433 us of GPU time each', px + pw / 2, py + 102, { size: 11.5, color: C.WHITE, font: 'mono' });
        tx(ctx, 'Export trace -> chrome://tracing', px + pw / 2, py + 128, { size: 11.5, color: K.act, font: 'mono' });
      } else {
        panel(ctx, px, py, pw, ph, {
          title: 'PyTorch C++ / CUDA Extension (tile 65)', color: K.hi, titleColor: K.hi, fill: K.hi, fillAlpha: 0.05,
        });
        const steps = ['add_kernel.cu', 'cpp_ext.load()', 'PYBIND11', 'ncu profile'];
        steps.forEach((stLbl, i) => {
          // Two rows: right, down, left
          const bx = px + (i === 0 || i === 3 ? 18 : 188), byy = py + (i < 2 ? 38 : 88);
          box(ctx, bx, byy, 140, 32, stLbl, i === 0 ? K.fwd : (i === 3 ? K.ok : K.comm), {
            size: 11.5, font: 'mono', fillAlpha: 0.22, radius: 5,
          });
        });
        vec(ctx, px + 160, py + 54, px + 186, py + 54, C.GREY_A, { width: 1.5, head: 6 });
        vec(ctx, px + 258, py + 72, px + 258, py + 86, C.GREY_A, { width: 1.5, head: 6 });
        vec(ctx, px + 186, py + 104, px + 160, py + 104, C.GREY_A, { width: 1.5, head: 6 });
        tx(ctx, 'JIT compiles custom CUDA/C++ for profiler & ncu', px + pw / 2, py + 140, { size: 11.5, color: C.GREY_B });
      }

      tx(ctx, 'H100 LayerNorm (10000x10000 FP32): at least 800 MB in 436.6 us = 1,832 GB/s', 312, 424, { size: 11.5, color: C.GREY_A });
    }, { st: 0 });

    const n = note(s, 'PyTorch Profiler locates expensive kernels and host gaps; Nsight Compute diagnoses whether a kernel is compute or memory bound.');
    s.step('The playbook H100 `ncu` profile (tile 64) places `vectorized_layer_norm_kernel` deep in the HBM3 bandwidth-bound zone.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('`torch.profiler.schedule(wait=1, warmup=3, active=2)` skips startup noise and records two calls at `433 us` each. The printed `66.7%` share comes from counting the same kernel time more than once.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Setting profile_memory=True adds allocation timelines, while chrome://tracing exposes host launch stalls and straggler ranks.');
    });
    s.step('By hand, `10000 x 10000` FP32 needs at least `800 MB` and `0.625 FLOP/B`. The counters show more traffic (`78.1%` of DRAM peak, about `1.14 GB`) and about `1.5 FLOP/B`.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Both points lie far left of the 19.97 FLOP/B ridge (32x and 13x), so the FP32 units wait on HBM.');
    });
    s.step('Fusing adjacent elementwise ops (residual add, LayerNorm, dropout) in on-chip SRAM cuts HBM round-trips and shifts kernels rightward.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Kernel fusion increases arithmetic intensity without changing the model math, moving memory-bound ops toward the roofline.');
    });
    s.step('When a kernel is not built into PyTorch, `torch.utils.cpp_extension.load` JIT-compiles `.cu` code via `PYBIND11_MODULE` for `ncu` profiling.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Playbook H100 ncu numbers come from tile 64; local Apple M3 Max verification runs CPU torch.profiler in checks/appA_checks.py.');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 6 (#s-llm-scales): Appendix A2 parameter anatomy & 6 N D scales (5 steps)
   * ============================================================================ */
  function buildScene6() {
    const s = new Scene('#s-llm-scales');
    title(s, 'Appendix A2: Transformer Parameter Anatomy and 6 N D Training Scales');

    const models = (D.c4_llm_scales && D.c4_llm_scales.models) || [];

    const L = layer(s, (ctx, p) => {
      // Left panel: One Transformer block parameter breakdown (16 h^2 GLU vs 12 h^2 non-GLU)
      const lx = 34, ly = 62, lw = 384, lh = 370;
      panel(ctx, lx, ly, lw, lh, {
        title: 'One Transformer Block (tile 65)', color: p.st <= 2.5 ? K.param : C.GREY_D,
        titleColor: C.WHITE, fill: K.param, fillAlpha: 0.04,
      });

      const segs = [
        ['QKV proj', 3, K.fwd],
        ['Out proj', 1, K.act],
        ['GLU Gate+Up (2 x h·4h)', 8, K.tp],
        ['MLP Down (4h·h)', 4, K.opt],
      ];
      let curY = ly + 38;
      const barX = lx + 20, barW = 192, unitH = 9.0;
      segs.forEach(([lbl, coeff, col]) => {
        const sh = Math.max(18, coeff * unitH);
        box(ctx, barX, curY, barW, sh, `${coeff} h^{2}`, col, { size: 11.5, font: 'math', fillAlpha: 0.28, radius: 4 });
        tx(ctx, lbl, barX + barW + 10, curY + sh / 2 + 1, { size: 11.5, color: C.GREY_A, align: 'left' });
        curY += sh + 5;
      });
      tx(ctx, 'Total: 16 h^{2} / layer (GLU) vs 12 h^{2} (standard)', lx + lw / 2, curY + 13, { size: 11.5, color: K.hi, font: 'math', bold: true });

      // Adam mixed-precision state breakdown box (ends at y=403, 29 px inside outer panel y=432)
      const ay = curY + 28;
      const hiAdam = W(p, 2);
      panel(ctx, lx + 14, ay, lw - 28, 102, {
        title: 'Mixed-Precision Adam per h^{2} Matrix', color: hiAdam > 0.3 ? K.hi : K.opt,
        titleColor: hiAdam > 0.3 ? K.hi : K.opt, fill: K.opt, fillAlpha: 0.06,
      });
      tx(ctx, 'BF16 W (2h^{2} B) + BF16 dW (2h^{2} B)', lx + lw / 2, ay + 38, { size: 11.5, color: K.fwd, font: 'math' });
      tx(ctx, 'FP32 master + m + v = 3h^{2} FP32 = 12h^{2} B', lx + lw / 2, ay + 61, { size: 11.5, color: K.opt, font: 'math', bold: true });
      tx(ctx, 'Tile 65 prints 6h^{2} (= 12h^{2} B in 2-byte units)', lx + lw / 2, ay + 84, { size: 11, color: K.hi, font: 'math' });

      // Right panel: H100 GPU-hours (steps 1-4) or 14N Adam checkpoint size & write time (step 5)
      const rx = 446, ry = 62, rw = 482, rh = 370;
      const showCkpt = p.st >= 3.5;
      panel(ctx, rx, ry, rw, rh, {
        title: showCkpt ? '14N Adam Checkpoint & Write Time (100 GB/s)' : 'H100 GPU-Hours at 45% MFU (C = 6 N D)',
        color: p.st >= 2.5 ? (showCkpt ? K.opt : K.ok) : C.GREY_D,
        titleColor: C.WHITE, fill: showCkpt ? K.opt : K.ok, fillAlpha: 0.03,
      });
      const maxLog = Math.log10(40), minLog = Math.log10(0.003); // million GPU-hours, log scale
      const ckMax = Math.max(...models.map(m => m.ckpt_14n_gb)); // GB, linear from zero
      const bx0 = rx + 104, bwMax = 242;

      models.forEach((m, i) => {
        const y = ry + 48 + i * 56;
        tx(ctx, m.name, bx0 - 10, y + 10, { size: 12, color: C.WHITE, align: 'right', bold: true });
        tx(ctx, showCkpt ? `${m.n_total_b}B total` : `${m.n_active_b}B act`, bx0 - 10, y + 25, { size: 10.5, color: C.GREY_C, align: 'right', font: 'mono' });

        if (!showCkpt) {
          const vBf = Math.max(0.004, m.gpu_hrs_bf16_45_m);
          const vFp = Math.max(0.004, m.gpu_hrs_fp8_45_m);
          const wBf = clamp((Math.log10(vBf) - minLog) / (maxLog - minLog)) * bwMax;
          const wFp = clamp((Math.log10(vFp) - minLog) / (maxLog - minLog)) * bwMax;
          ctx.save();
          ctx.fillStyle = K.fwd; ctx.globalAlpha = 0.78; ctx.fillRect(bx0, y, wBf, 15);
          ctx.fillStyle = K.ok; ctx.globalAlpha = 0.85; ctx.fillRect(bx0, y + 18, wFp, 15);
          ctx.restore();
          tx(ctx, `${vBf < 0.1 ? vBf.toFixed(3) : vBf.toFixed(2)}M BF16`, bx0 + wBf + 6, y + 8, { size: 10.5, color: K.fwd, align: 'left', font: 'mono' });
          tx(ctx, `${vFp < 0.1 ? vFp.toFixed(3) : vFp.toFixed(2)}M FP8`, bx0 + wFp + 6, y + 26, { size: 10.5, color: K.ok, align: 'left', font: 'mono' });
        } else {
          const ck = m.ckpt_14n_gb;
          const wCk = Math.max(1, (ck / ckMax) * bwMax);
          ctx.save();
          ctx.fillStyle = K.opt; ctx.globalAlpha = 0.82; ctx.fillRect(bx0, y + 5, wCk, 22);
          ctx.restore();
          const ws = m.ckpt_write_s_100gbps.toFixed(1);
          const ckStr = ck >= 1000 ? `${(ck / 1000).toFixed(2)} TB (${ws}s)` : `${ck.toFixed(0)} GB (${ws}s)`;
          tx(ctx, ckStr, bx0 + wCk + 6, y + 17, { size: 10.5, color: K.opt, align: 'left', font: 'mono' });
        }
      });

      const footLbl = showCkpt
        ? 'Linear scale: 14N bytes (BF16 W + FP32 opt), write time at 100 GB/s'
        : 'Log scale: BF16 989 TFLOP/s (blue) vs FP8 1,979 TFLOP/s (green)';
      tx(ctx, footLbl, rx + rw / 2, ry + rh - 20, { size: 11.5, color: C.GREY_B });
    }, { st: 0 });

    const n = note(s, 'Appendix A2 estimates Transformer memory and FLOPs directly from L, h, tokens D, and hardware peak throughput.');
    s.step('A GLU Transformer block holds `16 h^2` parameters (`4 h^2` attention + `12 h^2` MLP), while `C = 6 N D` governs cluster GPU-hours.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('Standard non-GLU MLPs use `12 h^2` per block; GQA + SwiGLU models with intermediate dim `3.5 h` sit between `12 h^2` and `16 h^2`, while `8/3 h` lands at or below `12 h^2`.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Always verify whether a back-of-the-envelope calculation uses the 16 h^2 GLU convention (A2/A3) or 12 h^2 (Ch 1).');
    });
    s.step('Mixed-precision Adam stores `3 h^2` FP32 tensors (`12 h^2` bytes) per `h^2` weight matrix; tile 65 prints `6 h^2` in 2-byte BF16-element units.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Including 2 h^2 BF16 weights and 2 h^2 BF16 gradients brings total live static memory to 16 bytes per parameter.');
    });
    s.step('At 45% MFU on H100 BF16 (`989 TFLOP/s`), GPU-hours reach `0.45M` (8B, 15.0T), `3.93M` (70B, 15.0T), `23.66M` (405B, 15.6T), and `2.05M` for DeepSeek-V3 (37B active, 14.8T).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'FP8 Tensor Cores (1,979 TFLOP/s) halve GPU-hours at matched MFU, while MoE decouples active FLOPs from total parameter count.');
    });
    s.step('Checkpoints (`14 N` bytes without gradients) scale with total parameters: `980 GB` (70B), `5.67 TB` (405B), and `9.39 TB` (DeepSeek-V3 671B).', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Flushing a 9.39 TB checkpoint synchronously at 100 GB/s stalls the entire cluster for 94 s unless written asynchronously.');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 7 (#s-overlap-dp-zero3): Appendix A3 DP vs ZeRO-3 / FSDP overlap (5 steps)
   * ============================================================================ */
  function buildScene7() {
    const s = new Scene('#s-overlap-dp-zero3');
    title(s, 'Appendix A3: Compute/Communication Overlap for DP and ZeRO-3 / FSDP');

    const P = axes({
      x: 82, y: 232, w: 516, h: 192,
      logx: true, logy: true,
      xr: [1024, 131072], yr: [0.05, 40],
      xt: [1024, 4096, 16384, 65536],
      yt: [0.1, 1, 10],
      fx: v => `${Math.round(v / 1024)}k`,
      fy: v => `${v}x`,
      xlab: 'Tokens per GPU in one micro-batch (seq·mbs)',
      ylab: 't_{comm} / t_{comp}',
      ylabDx: 44,
    });

    // Exact curves: ratio(T) = (b / (2 T)) * ((DP-1)/DP) * (F_peak / BW), DP=64, F_peak=989 TF/s
    const dpRing = 63 / 64, fPeak = 989e12;
    const tokGrid = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
    const ptsIbB2 = tokGrid.map(T => [T, (2 / (2 * T)) * dpRing * (fPeak / 50e9)]);
    const ptsIbB1 = tokGrid.map(T => [T, (1 / (2 * T)) * dpRing * (fPeak / 50e9)]);
    const ptsNvB2 = tokGrid.map(T => [T, (2 / (2 * T)) * dpRing * (fPeak / 450e9)]);

    const L = layer(s, (ctx, p) => {
      // Top half: compact overlap timelines for DP (hidden) and ZeRO-3 (IB stalled vs NVLink hidden)
      // ZeRO-3 to scale: one layer's forward pass is 0.8 units, its AllGather 4.754x that on IB, 0.528x on NVLink
      const isZ3 = p.st >= 1.5, isNv = p.st >= 2.5 && p.st < 3.5;
      const fw = 0.8, ag = fw * (isNv ? 0.5282 : 4.7536);
      const hop = Math.max(fw, ag); // layer i + 1 starts when its weights and layer i are both done
      const lanes = isZ3 ? [
        {
          name: 'ZeRO-3 Fwd', color: K.fwd,
          blocks: [0, 1, 2].map(i => ({ t0: ag + i * hop, t1: ag + i * hop + fw, label: `Fwd L${i}`, kind: 'fwd' })),
        },
        {
          name: 'AllGather', color: K.comm,
          blocks: [0, 1, 2].map(i => {
            const a = i === 0 ? 0 : ag + (i - 1) * hop;
            return { t0: a, t1: a + ag, label: isNv ? `L${i}` : (i === 1 ? 'AllGather L1 (4.75x Fwd L0)' : `AllGather L${i}`), kind: 'comm' };
          }),
        },
      ] : [
        {
          name: 'DP compute', color: K.bwd,
          blocks: [
            { t0: 0, t1: 3.3, label: 'gas - 1 with no_sync()', kind: 'fwd' },
            { t0: 3.3, t1: 4.5, label: 'last bwd', kind: 'bwd' },
          ],
        },
        {
          name: 'AllReduce', color: K.comm,
          blocks: [
            { t0: 3.3, t1: 9.0, label: 'all gradient buckets (4.75x the last bwd)', kind: 'comm' },
          ],
        },
      ];
      const stalls = isNv ? [{ lane: 0, t0: 0, t1: ag }] : isZ3 ? [
        { lane: 0, t0: 0, t1: ag, label: 'first gather' },
        { lane: 0, t0: ag + fw, t1: ag + hop, label: 'stall' },
        { lane: 0, t0: ag + hop + fw, t1: ag + 2 * hop, label: 'stall' },
      ] : [
        { lane: 0, t0: 4.5, t1: 9.0, label: 'stall, once per step' },
      ];
      overlapTimeline(ctx, {
        x: 34, y: 64, w: 892, labelW: 118, laneH: 36, gap: 12,
        t0: 0, t1: isZ3 ? 12.6 : 10.5, tCur: isZ3 ? 12.6 : 10.5, lanes, stalls,
        tLabel: isNv ? 'NVLink 450 GB/s, same time scale: only the first gather waits' : isZ3 ? 'IB 50 GB/s, to scale' : 'one DP step, first block not to scale',
      });

      // Bottom left: Overlap ratio curves vs tokens
      const yOne = P.Y(1.0);
      ctx.save();
      ctx.fillStyle = K.ok; ctx.globalAlpha = 0.08;
      ctx.fillRect(P.x, yOne, P.w, P.y + P.h - yOne);
      ctx.fillStyle = K.bubble; ctx.globalAlpha = 0.06;
      ctx.fillRect(P.x, P.y, P.w, yOne - P.y);
      ctx.restore();

      P.draw(ctx);
      seg(ctx, P.x, yOne, P.x + P.w, yOne, K.ok, { width: 1.8, dash: [6, 4] });
      tx(ctx, 'ratio = 1', P.x + P.w - 6, yOne + 14, { size: 10.5, color: K.ok, align: 'right', bold: true });

      clipFrame(ctx, P, () => {
        polyline(ctx, P, ptsIbB2, K.bubble, { width: 2.5 });
        polyline(ctx, P, ptsNvB2, K.act, { width: 2.4 });
        if (p.st >= 3.5) polyline(ctx, P, ptsIbB1, K.comm, { width: 2.0, dash: [5, 4] });
      });

      // Compact upper-right legend cleanly clear of all curves
      const lgX = 464, lgY = 238, lgW = 128, lgH = p.st >= 3.5 ? 56 : 40;
      panel(ctx, lgX, lgY, lgW, lgH, { color: C.GREY_D, fill: '#090b10', fillAlpha: 0.88, radius: 5 });
      seg(ctx, lgX + 8, lgY + 13, lgX + 24, lgY + 13, K.bubble, { width: 2.4 });
      tx(ctx, 'IB 50 GB/s (b=2)', lgX + 30, lgY + 13, { size: 10.5, color: K.bubble, align: 'left' });
      seg(ctx, lgX + 8, lgY + 29, lgX + 24, lgY + 29, K.act, { width: 2.4 });
      tx(ctx, 'NVLink (b=2)', lgX + 30, lgY + 29, { size: 10.5, color: K.act, align: 'left' });
      if (p.st >= 3.5) {
        seg(ctx, lgX + 8, lgY + 45, lgX + 24, lgY + 45, K.comm, { width: 2.0, dash: [4, 3] });
        tx(ctx, 'IB b=1 (elem)', lgX + 30, lgY + 45, { size: 10.5, color: K.comm, align: 'left' });
      }

      // Operating points with clean leader lines into empty quadrants (>= 20 px from every curve)
      const z3x = P.X(4096), z3y = P.Y(4.7536);
      dot(ctx, z3x, z3y, K.bubble, 5.5);
      seg(ctx, z3x + 4, z3y - 4, 268, 258, K.bubble, { width: 1.2, dash: [3, 2] });
      tx(ctx, 'IB, mbs=1 (4.75x)', 272, 256, { size: 11, color: K.bubble, align: 'left', bold: true });

      const dpx = P.X(20480), dpy = P.Y(0.9507);
      dot(ctx, dpx, dpy, K.ok, 5.5);
      seg(ctx, dpx + 2, dpy - 5, 456, 319, K.ok, { width: 1.2, dash: [3, 2] });
      tx(ctx, 'IB, mbs=5 (0.95x)', 458, 315, { size: 11, color: K.ok, align: 'left', bold: true });

      const nvx = P.X(4096), nvy = P.Y(0.5282);
      dot(ctx, nvx, nvy, K.act, 5.5);
      seg(ctx, nvx - 5, nvy + 4, 192, 396, K.act, { width: 1.2, dash: [3, 2] });
      tx(ctx, 'NVLink (0.53x)', 100, 398, { size: 11, color: K.act, align: 'left', bold: true });

      // Bottom right: Exact formulas & critical token thresholds
      facts(ctx, 622, 228, 306, [
        ['IB, mbs=1', '4.754x (stall)', K.bubble],
        ['DP stall, gas=1', '250% of compute', K.bubble],
        ['DP stall, gas=8', '31% of compute', K.comm],
        ['NVLink, mbs=1', '0.528x (hidden)', K.act],
        ['IB min seq·mbs', '19,471 tokens', K.hi],
        ['NVLink min seq·mbs', '2,163 tokens', C.WHITE],
      ], { title: 'DP and ZeRO-3 (DP=64, b=2)', size: 11.5, lh: 24, color: K.hi });
    }, { st: 0 });

    const n = note(s, 'Both DP and ZeRO-3 cancel parameter count N (and h^2): overlap depends on the tokens of one micro-batch and hardware F/BW.');
    s.step('At `seq = 4096, mbs = 1, DP = 64` over 50 GB/s IB (`989 TFLOP/s`), DP’s AllReduce takes `4.75x` the backward pass it can hide behind, and ZeRO-3’s AllGather takes `4.75x` one layer’s forward pass.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('With `no_sync()` only the last backward pass overlaps the AllReduce, so `gas` does not change the ratio. It spreads one stall over more work: `250%` of compute at `gas = 1`, `31%` at `gas = 8`.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'num_params is in both the gradient volume and the 4 N T backward FLOPs and cancels (tile 66 leaves it in by mistake).');
    });
    s.step('In ZeRO-3, `16 h^2` cancels between layer AllGather and `32 h^2 seq mbs` forward FLOPs; backward doubles both comm and compute so its ratio matches.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'ZeRO-3 gathers weights in every micro-batch, so its stall repeats gas times; DP pays once per step.');
    });
    s.step('Moving ZeRO-3 onto 450 GB/s NVLink cuts the minimum token floor `9x` from `19,471` down to `2,163`, hiding `seq = 4096, mbs = 1` at `0.53x`.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'This is one reason to run ZeRO-3 inside NVLink nodes and DP across IB nodes (hybrid sharding).');
    });
    s.step('Keeping byte width `b` explicit (`b = 2` BF16 bytes vs `b = 1` playbook element form) shifts the overlap curve vertically by exactly `2x`.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Verified in checks/appA_checks.py (Check 5): every DP and ZeRO-3 ratio matches first-principles FLOP and byte derivations.');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 8 (#s-overlap-tp): Appendix A3 Tensor Parallelism & critical TP_max (5 steps)
   * ============================================================================ */
  function buildScene8() {
    const s = new Scene('#s-overlap-tp');
    title(s, 'Appendix A3: Tensor Parallelism Overlap and Critical TP_{max}');

    const P = axes({
      x: 78, y: 76, w: 468, h: 280,
      xr: [1, 16], yr: [0, 8],
      xt: [1, 2, 4, 8, 12, 16],
      yt: [0, 1, 2, 4, 6, 8],
      fy: v => `${v}x`,
      xlab: 'Tensor Parallelism degree (TP) on 450 GB/s NVLink',
      ylab: 't_{comm} / t_{comp} (BF16 b=2)',
      ylabDx: 44,
    });

    const fPeak = 989e12, bwNv = 450e9;
    const tpGrid = [1, 2, 4, 6, 8, 10, 12, 16];
    const tpCurve = h => tpGrid.map(tp => [tp, (2 * (tp - 1) / (2 * h)) * (fPeak / bwNv)]);
    const c8 = tpCurve(4096), c70 = tpCurve(8192), c405 = tpCurve(16384);

    const L = layer(s, (ctx, p) => {
      // Shaded overlap-OK zone <= 1.0
      const y1 = P.Y(1.0);
      ctx.save();
      ctx.fillStyle = K.ok; ctx.globalAlpha = 0.11;
      ctx.fillRect(P.x, y1, P.w, P.y + P.h - y1);
      ctx.restore();

      P.draw(ctx);
      seg(ctx, P.x, y1, P.x + P.w, y1, K.ok, { width: 1.9, dash: [6, 4] });
      tx(ctx, 't_{comm} = t_{comp} (1.0x)', P.x + P.w - 6, y1 + 14, { size: 11, color: K.ok, align: 'right', font: 'math', bold: true });

      // Vertical node boundary at TP = 8
      const x8 = P.X(8);
      seg(ctx, x8, P.y, x8, P.y + P.h, K.hi, { width: 1.4, dash: [4, 4] });
      tx(ctx, '8-GPU node', x8 - 8, P.y + 12, { size: 11, color: K.hi, align: 'right', bold: true });

      clipFrame(ctx, P, () => {
        polyline(ctx, P, c8, K.bubble, { width: 2.5 });
        polyline(ctx, P, c70, K.comm, { width: 2.5 });
        polyline(ctx, P, c405, K.ok, { width: 2.5 });
      });

      // Dots at TP = 8
      dot(ctx, x8, P.Y(3.756), K.bubble, 5.5);
      dot(ctx, x8, P.Y(1.878), K.comm, 5.5);
      dot(ctx, x8, P.Y(0.939), K.ok, 5.5);

      tx(ctx, '8B (h=4096)', P.X(10.8), P.Y(6.5), { size: 11.5, color: K.bubble, align: 'right', bold: true });
      tx(ctx, '70B (h=8192)', P.X(12.9), P.Y(4.05), { size: 11.5, color: K.comm, align: 'right', bold: true });
      tx(ctx, '405B (h=16384)', P.X(15.9), P.Y(1.33), { size: 11.5, color: K.ok, align: 'right', bold: true });

      // Right top: TP=8 NVLink vs IB bar comparison (linear from zero, so 9x reads as 9x)
      const bx = 582, by = 74, bw = 346, bh = 166;
      const hiIb = W(p, 3);
      panel(ctx, bx, by, bw, bh, {
        title: 'TP=8: NVLink vs one rank per IB link', color: hiIb > 0.3 ? K.bubble : C.GREY_D,
        titleColor: hiIb > 0.3 ? K.bubble : C.WHITE, fill: K.bubble, fillAlpha: 0.03 + 0.05 * hiIb,
      });
      const rows = [
        ['8B', 3.76, 33.80, K.bubble],
        ['70B', 1.88, 16.90, K.comm],
        ['405B', 0.94, 8.45, K.ok],
      ];
      rows.forEach(([nm, nv, ib, col], i) => {
        const ry = by + 40 + i * 40;
        tx(ctx, nm, bx + 42, ry + 14, { size: 11.5, color: C.WHITE, align: 'right', bold: true });
        const bar0 = bx + 52, maxW = 210;
        const wNv = (nv / rows[0][2]) * maxW;
        const wIb = (ib / rows[0][2]) * maxW;
        ctx.save();
        ctx.fillStyle = col; ctx.globalAlpha = 0.8; ctx.fillRect(bar0, ry, wNv, 12);
        ctx.fillStyle = K.bubble; ctx.globalAlpha = 0.72; ctx.fillRect(bar0, ry + 15, wIb, 12);
        ctx.restore();
        tx(ctx, `${nv.toFixed(2)}x NV`, bar0 + wNv + 6, ry + 7, { size: 10.5, color: col, align: 'left', font: 'mono' });
        tx(ctx, `${ib.toFixed(2)}x IB`, bar0 + wIb + 6, ry + 22, { size: 10.5, color: K.bubble, align: 'left', font: 'mono' });
      });

      // Right bottom: Exact formula and TP_max facts
      facts(ctx, 582, 256, 346, [
        ['Formula (b=2)', '(TP-1)/h · (F/BW)', K.hi],
        ['Batch / seq', 'cancels out', K.tp],
        ['8B TP_{max} (b=2/1)', '2 / 4 (NVLink)', K.bubble],
        ['70B TP_{max} (b=2/1)', '4 / 8 (NVLink)', K.comm],
        ['405B TP_{max} (b=2/1)', '8 / 15 (NVLink)', K.ok],
      ], { title: 'Critical TP_{max} (h^{2} linear, 989 TF/s)', size: 11.5, lh: 23, color: p.st >= 3.5 ? K.ok : C.GREY_D });

      // Bottom highlight callout
      const msg = p.st < 1.5
        ? 'seq·mbs cancels from both AllGather and GEMM: increasing batch size cannot hide TP communication'
        : (p.st < 2.5 ? 'Larger hidden size h raises GEMM FLOPs as h^2 while activation transfer grows only as h'
          : (p.st < 3.5 ? 'One rank per 50 GB/s link: ratio 9x higher, TP_max = 1. Measured AllReduce: 436 GB/s on 1 node, 361.7 on 2, 160.1 on 4'
            : '4h^2 MLP projections or 50% achieved FLOPs provide 2x-4x more overlap margin than peak h^2'));
      tx(ctx, msg, 480, 434, { size: 12, color: C.WHITE });
    }, { st: 0 });

    const n = note(s, 'TP overlap depends only on TP, hidden dimension h, and hardware F/BW, never on batch size or sequence length (tile 67).');
    s.step('On 450 GB/s NVLink (`989 TFLOP/s` BF16, `b = 2`), `t_comm / t_compute` grows linearly with `TP - 1` and drops as `1 / h`.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('Both `seq` and `mbs` cancel from AllGather (`seq·mbs·h`) and linear compute (`2·seq·mbs·h^2/TP`), so larger batches never rescue TP.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Unlike DP and ZeRO-3, you cannot buy TP overlap by raising the micro-batch size.');
    });
    s.step('Doubling `h` halves the TP ratio: at `TP = 8` on NVLink (`b = 2`), 8B sits at `3.76x`, 70B at `1.88x`, and 405B drops below unity to `0.94x`.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Wider models carry higher GEMM arithmetic intensity (O(h^2) FLOPs per O(h) activation vector), making TP scale cleanly at 70B-405B.');
    });
    s.step('With every TP rank behind its own `50 GB/s` link the ratio is `9x` higher, and `TP_max = 1` even for 405B (`8.45x` at `TP = 8`).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'That is the worst case. Groups that fill whole nodes lose less: the playbook measured only 17% less AllReduce bandwidth on two nodes.');
    });
    s.step('Under the playbook element form (`b = 1`) or `50%` achieved compute, `TP_max` about doubles (`4` for 8B, `8` for 70B, `15` for 405B), and `4 h^2` MLP layers give `4x` headroom.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Verified in checks/appA_checks.py (Check 5): TP ratio invariance to seq and mbs holds to machine precision (< 1e-15).');
    });
    s.done();
  }

  /* ============================================================================
   * Scene 9 (#s-overlap-pp): Appendix A3 PP overlap & 4-axis cluster hierarchy (5 steps)
   * ============================================================================ */
  function buildScene9() {
    const s = new Scene('#s-overlap-pp');
    title(s, 'Appendix A3: Pipeline Parallelism Overlap and the 4-Axis Cluster Hierarchy');

    const P = axes({
      x: 78, y: 76, w: 454, h: 274,
      logy: true,
      xr: [1, 16], yr: [0.002, 4.0],
      xt: [1, 2, 4, 8, 12, 16],
      yt: [0.01, 0.1, 1],
      fy: v => `${v}x`,
      xlab: 'Layers in next PP stage (L / PP) on 50 GB/s IB',
      ylab: 't_{comm} / t_{comp} (BF16 b=2)',
      ylabDx: 44,
    });

    const fPeak = 989e12, bwIb = 50e9;
    const lGrid = [1, 2, 3, 4, 6, 8, 10, 12, 16];
    const ppCurve = h => lGrid.map(L => [L, (2 * fPeak) / (32 * h * L * bwIb)]);
    const p8 = ppCurve(4096), p70 = ppCurve(8192), p405 = ppCurve(16384);

    const L = layer(s, (ctx, p) => {
      // Shaded overlap-OK zone <= 1.0
      const y1 = P.Y(1.0);
      ctx.save();
      ctx.fillStyle = K.ok; ctx.globalAlpha = 0.09;
      ctx.fillRect(P.x, y1, P.w, P.y + P.h - y1);
      ctx.restore();

      P.draw(ctx);
      seg(ctx, P.x, y1, P.x + P.w, y1, K.ok, { width: 1.9, dash: [6, 4] });
      tx(ctx, 'overlap limit (1.0x)', P.x + P.w - 6, y1 - 10, { size: 11, color: K.ok, align: 'right', bold: true });

      clipFrame(ctx, P, () => {
        polyline(ctx, P, p8, K.comm, { width: 2.5 });
        polyline(ctx, P, p70, K.act, { width: 2.5 });
        polyline(ctx, P, p405, K.ok, { width: 2.5 });
      });

      // Highlight PP = 8 operating points with clean non-crossing leader lines (>= 20 px from all curves)
      const x8p = P.X(4), y8p = P.Y(0.07545);
      dot(ctx, x8p, y8p, K.comm, 5.5);
      seg(ctx, x8p + 3, y8p - 5, 186, 166, K.comm, { width: 1.2, dash: [3, 2] });
      tx(ctx, '8B PP=8 (0.075x)', 190, 162, { size: 11, color: K.comm, align: 'left', bold: true });

      const x70p = P.X(10), y70p = P.Y(0.01509);
      dot(ctx, x70p, y70p, K.act, 5.5);
      seg(ctx, x70p, y70p - 6, 360, 204, K.act, { width: 1.2, dash: [3, 2] });
      tx(ctx, '70B PP=8 (0.015x)', 362, 198, { size: 11, color: K.act, align: 'left', bold: true });

      const x405p = P.X(15.75), y405p = P.Y(0.00479);
      dot(ctx, x405p, y405p, K.ok, 5.5);
      seg(ctx, x405p - 5, y405p + 2, 434, 333, K.ok, { width: 1.2, dash: [3, 2] });
      tx(ctx, '405B PP=8 (0.005x)', 370, 334, { size: 11, color: K.ok, align: 'center', bold: true });

      // Right panel: Unified 4-axis hardware-topology placement matrix
      const rx = 560, ry = 70, rw = 368, rh = 344;
      panel(ctx, rx, ry, rw, rh, {
        title: 'Unified Appendix A3 Placement Rules', color: p.st >= 2.5 ? K.hi : C.GREY_D,
        titleColor: C.WHITE, fill: K.ok, fillAlpha: 0.03,
      });

      const cards = [
        { name: 'TP (intra-node)', fabric: 'NVLink 450 GB/s', key: 'Needs large h & high BW', col: K.tp, hi: p.st >= 3.5 },
        { name: 'PP (inter-node)', fabric: 'IB/EFA 50 GB/s', key: 'Ratio < 0.08 at PP=8 (< 0.31 at 1 layer)', col: K.pp, hi: W(p, 1) > 0.3 || W(p, 2) > 0.3 },
        { name: 'DP (outer ring)', fabric: 'IB/EFA 50 GB/s', key: 'Large seq·mbs hides it; gas dilutes the stall', col: K.fwd, hi: p.st >= 2.5 },
        { name: 'ZeRO-3 / FSDP', fabric: 'NVLink or big mbs', key: 'Needs seq·mbs >= 19.5k on IB', col: K.opt, hi: p.st >= 2.5 },
      ];
      cards.forEach((c, i) => {
        const cy = ry + 38 + i * 74;
        box(ctx, rx + 14, cy, rw - 28, 60, '', c.col, {
          fillAlpha: c.hi ? 0.22 : 0.09, radius: 6, width: c.hi ? 2.0 : 1.3,
        });
        tx(ctx, c.name, rx + 26, cy + 20, { size: 12.5, color: c.col, align: 'left', bold: true });
        tx(ctx, c.fabric, rx + rw - 26, cy + 20, { size: 11.5, color: C.WHITE, align: 'right', font: 'mono' });
        tx(ctx, c.key, rx + 26, cy + 43, { size: 11.5, color: C.GREY_A, align: 'left' });
      });

      // Bottom formula bar
      tx(ctx, 'PP ratio = b·F_{peak} / (32·h·L_{stage}·BW)  |  Every curve stays > 3x below 1.0 even at L_{stage} = 1 on 50 GB/s IB', 480, 434, {
        size: 11.5, color: C.WHITE, font: 'math',
      });
    }, { st: 0 });

    const n = note(s, 'Pipeline Parallelism sends one boundary activation tensor per stage, hiding P2P communication easily even over 50 GB/s IB.');
    s.step('On 50 GB/s IB (`989 TFLOP/s` BF16, `b = 2`), PP stays far below `t_comm / t_compute = 1` across 8B, 70B, and 405B even with one layer per stage.', t => {
      t.to(L, { st: 0 }, { dur: 0.01 });
    });
    s.step('One P2P hop sends `seq · mbs · h` elements while the next stage computes `32 · seq · mbs · h^2 · L_stage` FLOPs, cancelling `seq · mbs`.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Over gas micro-batches, total P2P volume is 4 · gas · seq · mbs · h (send+recv forward and backward), still tiny beside stage FLOPs.');
    });
    s.step('At `PP = 8` on 50 GB/s IB, ratios are `0.075x` (8B, 4 layers/stage), `0.015x` (70B, 10 layers), and `0.005x` (405B, 15.75 layers).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Because PP communication is negligible on IB/EFA, pipeline bubbles (Ch 5) rather than link bandwidth limit PP scaling.');
    });
    s.step('Together, the four Appendix A3 ratios explain every axis knob: `seq · mbs` rescues DP and ZeRO-3 (`gas` only dilutes the DP stall), `h` and NVLink rescue TP, `L_stage` rescues PP.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Notice the sharp divide: DP and ZeRO-3 scale with token batch, whereas TP and PP are strictly invariant to batch and sequence length.');
    });
    s.step('The four inequalities dictate standard 4D/5D cluster placement: `TP <= 8` inside NVLink nodes, `PP` and `DP` across IB/EFA, `ZeRO-3` where batch or NVLink covers `AllGather`.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Explore all four overlap regimes interactively across custom hardware and models in Explore 2 below.');
    });
    s.done();
  }

  buildScene1();
  buildScene2();
  buildScene3();
  buildScene4();
  buildScene5();
  buildScene6();
  buildScene7();
  buildScene8();
  buildScene9();
})();
