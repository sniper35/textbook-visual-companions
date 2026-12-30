/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 1 animated scenes.
 * Single-GPU memory, activation recomputation, gradient accumulation, and profiler traces.
 * Load after engine/scene.js, engine/plot.js, assets/fig.js, and assets/ch01-data.js.
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig, K = F.K;
  const { lerp, clamp, W, G, R, Bt } = F;
  const DATA = window.CH01 || {};

  // =========================================================================
  // SCENE 1: High-level overview (3 constraints + 5D parallelism cheatsheet)
  // =========================================================================
  (function () {
    const s = new Scene('#s-overview');
    F.title(s, 'Three scaling constraints and the 5D parallelism map');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left: Trade-off triangle (Memory, Compute, Communication)
      const cx = 225, cy = 264;
      const vMem = [cx, 128];
      const vCmp = [94, 358];
      const vCom = [356, 358];

      F.panel(ctx, 26, 56, 398, 404, { color: C.GREY_D, title: 'The three-way scaling trade-off', titleColor: C.WHITE });

      // Triangle edges
      const eMemCmp = W(p, 1) > 0.2 || W(p, 2) > 0.2 ? 3 : 1.8;
      const eCmpCom = W(p, 2) > 0.2 || W(p, 3) > 0.2 ? 3 : 1.8;
      const eMemCom = W(p, 1) > 0.2 || W(p, 3) > 0.2 ? 3 : 1.8;
      F.seg(ctx, vMem[0], vMem[1], vCmp[0], vCmp[1], K.act, { width: eMemCmp });
      F.seg(ctx, vCmp[0], vCmp[1], vCom[0], vCom[1], K.ok, { width: eCmpCom });
      F.seg(ctx, vMem[0], vMem[1], vCom[0], vCom[1], K.comm, { width: eMemCom });

      // Edge trade-off labels
      F.tx(ctx, 'Recompute', 120, 232, { size: 11.5, color: K.act });
      F.tx(ctx, 'ZeRO / TP / PP', 330, 232, { size: 11.5, color: K.comm });
      F.tx(ctx, 'Overlap kernels', cx, 376, { size: 11.5, color: K.ok });

      // Center badge
      F.tx(ctx, 'Trade one for', cx, 266, { size: 12.5, color: C.GREY_B });
      F.tx(ctx, 'another', cx, 284, { size: 12.5, color: C.GREY_B });

      // Vertices (paint opaque dark mask before translucent box so triangle edges stop cleanly at borders)
      const drawNode = (pt, label, sub, col, hi) => {
        const bw = 136, bh = 54;
        ctx.save();
        F.rrect(ctx, pt[0] - bw / 2, pt[1] - bh / 2, bw, bh, 5);
        ctx.fillStyle = '#08090c';
        ctx.fill();
        ctx.restore();
        F.box(ctx, pt[0] - bw / 2, pt[1] - bh / 2, bw, bh, label, col, {
          fillAlpha: hi ? 0.34 : 0.16,
          width: hi ? 2.6 : 1.6,
          size: 13, bold: true,
          sub, subSize: 11, subColor: hi ? C.WHITE : C.GREY_B,
        });
      };
      drawNode(vMem, 'Memory limit', 'Hard HBM cap', K.oom, st >= 0.5 && st <= 1.5);
      drawNode(vCmp, 'Compute eff.', 'High MFU / tok/s', K.fwd, st >= 1.5 && st <= 2.5);
      drawNode(vCom, 'Comm. overhead', 'Overlap & links', K.comm, st >= 2.5 && st <= 3.5);

      // Step-by-step recipe bar at bottom of left panel
      const steps = [
        { k: '1', t: 'Fit memory', col: K.oom, on: st >= 0.5 && st <= 1.5 || st >= 3.5 },
        { k: '2', t: 'Hit target GBS', col: K.act, on: st >= 1.5 && st <= 2.5 || st >= 3.5 },
        { k: '3', t: 'Max throughput', col: K.ok, on: st >= 2.5 },
      ];
      steps.forEach((it, idx) => {
        const bx = 38 + idx * 126, by = 408;
        F.box(ctx, bx, by, 118, 38, `${it.k}. ${it.t}`, it.col, {
          fillAlpha: it.on ? 0.28 : 0.08,
          width: it.on ? 2.2 : 1.1,
          size: 11.5, bold: it.on,
        });
      });

      // Right: 5D Parallelism + Single-GPU cheatsheet table
      F.panel(ctx, 444, 56, 490, 404, { color: C.GREY_D, title: 'Playbook strategy cheatsheet (Ch 1 to Ch 6)', titleColor: C.WHITE });
      const cols = [458, 594, 718, 836];
      F.tx(ctx, 'Method', cols[0], 96, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
      F.tx(ctx, 'Memory cut', cols[1], 96, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
      F.tx(ctx, 'Primary cost', cols[2], 96, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
      F.tx(ctx, 'Where', cols[3], 96, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
      F.seg(ctx, 456, 106, 922, 106, C.GREY_D, { width: 1 });

      const rows = [
        { name: 'Recomp + GA', mem: 'Activations', cost: '+FLOPs / serial', ch: 'Ch 1', col: K.act, group: 1 },
        { name: 'DP + ZeRO-1/2', mem: 'Opt / Grads', cost: 'AllReduce / RS', ch: 'Ch 2', col: K.fwd, group: 2 },
        { name: 'ZeRO-3 / FSDP', mem: 'Weights / DP', cost: 'AllGather / RS', ch: 'Ch 2', col: K.opt, group: 3 },
        { name: 'TP + SP', mem: 'Weights + Act', cost: 'NVLink AR/AG', ch: 'Ch 3', col: K.tp, group: 3 },
        { name: 'Context (CP)', mem: 'Seq acts / CP', cost: 'Ring KV P2P', ch: 'Ch 4', col: K.cp, group: 3 },
        { name: 'Pipeline (PP)', mem: 'Layers / PP', cost: 'Stage bubbles', ch: 'Ch 5', col: K.pp, group: 3 },
        { name: 'Expert (EP)', mem: 'MoE experts', cost: 'All-to-All', ch: 'Ch 6', col: K.comm, group: 3 },
      ];

      rows.forEach((r, i) => {
        const ry = 122 + i * 44;
        const focus =
          (st < 0.5) ||
          (st >= 0.5 && st < 1.5 && r.group === 1) ||
          (st >= 1.5 && st < 2.5 && (r.group === 1 || r.group === 2)) ||
          (st >= 2.5 && st < 3.5 && r.group === 3) ||
          (st >= 3.5);
        const alpha = focus ? 1 : 0.34;
        F.fade(ctx, alpha, () => {
          F.box(ctx, 456, ry - 12, 466, 36, '', r.col, {
            fillAlpha: (st >= 0.5 && st < 3.5 && focus) ? 0.2 : 0.08,
            width: (st >= 0.5 && st < 3.5 && focus) ? 1.8 : 1.0,
            radius: 5,
          });
          F.tx(ctx, r.name, cols[0] + 6, ry + 6, { size: 12, color: r.col, align: 'left', bold: true });
          F.tx(ctx, r.mem, cols[1], ry + 6, { size: 12, color: C.WHITE, align: 'left' });
          F.tx(ctx, r.cost, cols[2], ry + 6, { size: 11.5, color: C.GREY_A, align: 'left' });
          F.tx(ctx, r.ch, cols[3] + 24, ry + 6, { size: 11.5, color: C.GREY_B, font: 'mono' });
        });
      });

      // Highlight banner for Step 4
      F.fade(ctx, Bt(p, 4, 4), () => {
        F.box(ctx, 456, 430, 466, 22, 'Start on 1 GPU: master memory, recomputation, and batching first', K.ok, {
          fillAlpha: 0.22, size: 11.5, bold: true, radius: 4,
        });
      });
    }, { st: 0 });

    const n = F.note(s, 'Every distributed LLM technique trades among memory capacity, compute utilization, and communication.');
    s.step('Overview of the three scaling constraints and the playbook cheatsheet across Chapters 1 through 6.', t => { t.mark(); });
    s.step('Memory is a hard wall: if parameters, optimizer states, and activations exceed 80 GB HBM, training crashes immediately.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Chapter 1 attacks the hard memory limit on one GPU using recomputation and gradient accumulation.');
      t.mark();
    });
    s.step('Compute efficiency demands keeping tensor cores busy with large enough global batch sizes (4M to 60M tokens).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Step 2 matches the target global batch size while keeping micro-batch activations inside HBM.');
      t.mark();
    });
    s.step('Scaling past one GPU introduces communication across NVLink and inter-node links that must overlap with compute.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'ZeRO-3, TP+SP, CP, PP, and EP shard tensors across GPUs, trading HBM pressure for collectives.');
      t.mark();
    });
    s.step('The 3-step recipe: fit memory, satisfy global batch size, then maximize throughput starting from single-GPU fundamentals.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Every 5D layout builds directly on the single-GPU forward, backward, and optimizer loop.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 2: Single-GPU training step (paired with PyTorch code pane)
  // =========================================================================
  (function () {
    const s = new Scene('#s-step', {
      code: {
        title: 'Single-GPU training step',
        lang: 'py',
        lines: [
          ['1', 'optimizer.zero_grad()'],
          ['2', 'h = x'],
          ['3', 'for layer in model.layers:'],
          ['4', '    h = layer(h)          # saves act'],
          ['5', 'loss = loss_fn(h, y)'],
          ['6', 'loss.backward()         # grads, free act'],
          ['7', 'optimizer.step()        # update W, m, v'],
        ],
        vars: {
          x: C.WHITE, h: K.act, layer: K.fwd, model: K.fwd,
          loss: K.hi, optimizer: K.opt,
        },
      },
    });
    F.title(s, 'Single-GPU step: forward, backward, and AdamW update');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const nL = 4;
      const x0 = 168, bw = 122, bh = 48, gap = 46;
      const yMod = 86, yAct = 170, yGrad = 280, yUpd = 360;

      // Row labels on left margin (x = 18..90, no overlap with input box)
      F.tx(ctx, 'Model W', 18, yMod + bh / 2, { size: 12, color: K.fwd, align: 'left', bold: true });
      F.tx(ctx, 'Activations', 18, yAct + 19, { size: 12, color: K.act, align: 'left', bold: true });
      F.tx(ctx, 'Gradients', 18, yGrad + 19, { size: 12, color: K.grad, align: 'left', bold: true });
      F.tx(ctx, 'Updated W', 18, yUpd + bh / 2, { size: 12, color: K.opt, align: 'left', bold: true });

      // Input token box clearly separated from row label
      F.box(ctx, 96, yMod + 6, 52, 36, 'x (bs)', C.GREY_A, { fillAlpha: 0.12, size: 11 });
      F.vec(ctx, 148, yMod + bh / 2, x0 - 4, yMod + bh / 2, C.GREY_A, { width: 1.8 });

      // Forward / Backward progress
      const fwdProg = 1;
      const actAlive = (i) => {
        if (st < 0.5) return 1;
        if (st < 1.5) return clamp(R(p, 0.5, 1.0) * nL - i);
        if (st < 2.5) return 1;
        if (st < 3.5) {
          const u = R(p, 2.2, 3);
          const rev = (nL - 1 - i) / nL;
          return clamp(1 - (u - rev) * nL);
        }
        return 0.12;
      };
      const gradAlive = (i) => {
        if (st < 0.5) return 1;
        if (st < 2.5) return 0;
        if (st < 3.5) {
          const u = R(p, 2.2, 3);
          const rev = (nL - 1 - i) / nL;
          return clamp((u - rev) * nL);
        }
        if (st < 4.5) return 1;
        return 0.12;
      };
      const updAlive = st < 0.5 ? 1 : (st >= 3.5 ? R(p, 3.5, 4.0) : 0.15);

      for (let i = 0; i < nL; i++) {
        const bx = x0 + i * (bw + gap);
        // Model layer box
        F.box(ctx, bx, yMod, bw, bh, `Layer ${i + 1}`, K.fwd, {
          fillAlpha: 0.22, size: 13, bold: true, sub: `W_{${i + 1}}`, subFont: 'math', subColor: C.WHITE,
        });
        if (i < nL - 1) {
          F.vec(ctx, bx + bw + 4, yMod + bh / 2, bx + bw + gap - 4, yMod + bh / 2, K.fwd, { width: 2.2, u: fwdProg });
        }

        // Activation tensor saved below layer (vertical arrow crosses no horizontal sweep line)
        const aa = actAlive(i);
        F.fade(ctx, Math.max(0.12, aa), () => {
          F.box(ctx, bx + 12, yAct, bw - 24, 38, `a_{${i + 1}}`, K.act, {
            fillAlpha: aa > 0.5 ? 0.28 : 0.05,
            dash: aa < 0.5 ? [4, 3] : [],
            size: 13, font: 'math',
            sub: aa < 0.5 ? 'freed' : 'saved', subSize: 10.5,
          });
          if (aa > 0.5) F.vec(ctx, bx + bw / 2, yMod + bh + 3, bx + bw / 2, yAct - 3, K.act, { width: 1.6, head: 6.5 });
        });

        // Gradient tensor computed during backward (vertical arrow starts cleanly below backward sweep bar at y=248)
        const ga = gradAlive(i);
        F.fade(ctx, Math.max(0.12, ga), () => {
          F.box(ctx, bx + 12, yGrad, bw - 24, 38, `g_{${i + 1}}`, K.grad, {
            fillAlpha: ga > 0.5 ? 0.28 : 0.05,
            dash: ga < 0.5 ? [4, 3] : [],
            size: 13, font: 'math',
            sub: st >= 4.5 ? 'zeroed' : (ga > 0.5 ? '∇W' : 'empty'), subSize: 10.5,
          });
          if (ga > 0.5) F.vec(ctx, bx + bw / 2, 248, bx + bw / 2, yGrad - 3, K.grad, { width: 1.6, head: 6.5 });
        });

        // Updated weight box
        F.fade(ctx, Math.max(0.16, updAlive), () => {
          F.box(ctx, bx, yUpd, bw, bh, `Layer ${i + 1}'`, K.opt, {
            fillAlpha: updAlive > 0.5 ? 0.24 : 0.06,
            size: 13, bold: true, sub: `W_{${i + 1}} - η·m/√v`, subFont: 'math', subSize: 10.5,
          });
          if (updAlive > 0.5) F.vec(ctx, bx + bw / 2, yGrad + 41, bx + bw / 2, yUpd - 3, K.opt, { width: 1.8, head: 7 });
        });
      }

      // Loss box on the right
      const lossX = x0 + nL * (bw + gap) - gap + 22;
      const lossOn = st < 0.5 || st >= 1.8;
      F.fade(ctx, lossOn ? 1 : 0.25, () => {
        F.vec(ctx, lossX - 22, yMod + bh / 2, lossX - 2, yMod + bh / 2, K.fwd, { width: 2 });
        F.box(ctx, lossX, yMod + 1, 74, 46, 'Loss', K.hi, {
          fillAlpha: W(p, 2) > 0.3 ? 0.35 : 0.2, width: W(p, 2) > 0.3 ? 2.4 : 1.6,
          size: 13, bold: true, sub: 'scalar', subSize: 10.5,
        });
      });

      // Forward sweep arrow placed cleanly above Model row; Backward sweep arrow sits cleanly above orange arrows
      F.vec(ctx, x0, 68, lossX + 36, 68, K.fwd, { width: 2.2 });
      F.tx(ctx, 'Forward pass (2N FLOPs / tok)', (x0 + lossX + 36) / 2, 55, { size: 11.5, color: K.fwd });

      const bwdShow = st < 0.5 || st >= 2.5;
      F.fade(ctx, bwdShow ? 1 : 0.2, () => {
        F.vec(ctx, lossX + 36, 238, x0, 238, K.grad, { width: 2.2 });
        F.tx(ctx, 'Backward pass (4N FLOPs / tok, frees activations)', (x0 + lossX + 36) / 2, 224, { size: 11.5, color: K.grad });
      });

      // Phase badge
      const phaseTxt = st < 0.5 ? 'Complete step overview'
        : st < 1.5 ? '1. Forward: build & store activations'
        : st < 2.5 ? '2. Loss: peak activation memory'
        : st < 3.5 ? '3. Backward: compute grads & free acts'
        : st < 4.5 ? '4. AdamW step: update W, m, v'
        : '5. zero_grad(): clear buffers for next batch';
      F.tx(ctx, phaseTxt, 480, 444, { size: 12.5, color: K.hi, bold: true });
    }, { st: 0 });

    const n = F.note(s, 'One training step flows forward through layers (saving activations), backward (building gradients), then updates weights.');
    s.step('A complete single-GPU training step: forward pass, backward pass, and optimizer update.', {
      hl: ['3', '4', '5', '6', '7'], tok: ['model', 'h', 'loss', 'optimizer'],
      watch: { phase: 'full step', acts: '4 layers', grads: '4 layers' },
      trace: 'Forward (2NT) -> Backward (4NT) -> AdamW step',
    }, t => { t.mark(); });

    s.step('Forward pass: each layer transforms hidden state h and saves intermediate activations in HBM for backward.', {
      hl: ['2', '3', '4'], tok: ['x', 'h', 'layer'],
      watch: { phase: 'forward', acts: 'growing (1->4)', grads: '0' },
      trace: 'h = layer(h)  # stores a_1, a_2, a_3, a_4 in HBM',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Activations accumulate across every layer because the chain rule needs them in reverse order.');
      t.mark();
    });

    s.step('Loss evaluation: activation memory reaches its peak right at the boundary between forward and backward.', {
      hl: ['5'], tok: ['loss', 'h'],
      watch: { phase: 'loss', acts: 'peak (4/4)', grads: '0' },
      trace: 'loss = loss_fn(h, y)  # peak activation footprint',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'All four layers of activations sit in HBM simultaneously when scalar loss finishes.');
      t.mark();
    });

    s.step('Backward pass: gradients flow from layer 4 back to layer 1 while each layer frees its saved activations.', {
      hl: ['6'], tok: ['loss'],
      watch: { phase: 'backward', acts: 'freeing (4->0)', grads: 'building (4->1)' },
      trace: 'loss.backward()  # computes g_4..g_1, frees a_4..a_1',
    }, t => {
      t.to(L, { st: 3 }, { dur: 1.0 });
      F.say(t, n, 'Without gradient accumulation, activations shrink as gradients build in reverse layer order.');
      t.mark();
    });

    s.step('AdamW optimizer step reads all parameter gradients and updates weights alongside FP32 momentum m and variance v.', {
      hl: ['7'], tok: ['optimizer'],
      watch: { phase: 'AdamW step', acts: 'freed', grads: '4/4 live' },
      trace: 'optimizer.step()  # W <- W - lr * m_hat / (sqrt(v_hat) + eps)',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Optimizer steps cost little FLOP time relative to backward, but AdamW states double static memory.');
      t.mark();
    });

    s.step('Clearing gradients with zero_grad() prepares the buffers for the next batch of tokens bst = bs * seq.', {
      hl: ['1'], tok: ['optimizer'],
      watch: { phase: 'zero_grad', acts: '0', grads: 'cleared' },
      trace: 'optimizer.zero_grad()  # ready for next step',
    }, t => {
      t.to(L, { st: 5 }, { dur: 0.7 });
      F.say(t, n, 'Small batches mean more optimizer steps per epoch; large batches raise activation memory.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 3: Dynamic memory trace & Step-2 OOM (lazy AdamW allocation)
  // =========================================================================
  (function () {
    const s = new Scene('#s-mem-trace');
    F.title(s, 'Dynamic GPU memory across Steps 1 and 2: the Step-2 OOM trap');

    // Time grid (0..10): Step 1 is [0..5], Step 2 is [5..10]
    // Based on our verified 4.5B BF16+AdamW model (CH01.selfChecks.sc1):
    //   weights+master = 6N (25.15 GiB) + CUDA ctx (1.5 GiB) = 26.65 GiB baseline
    //   grads = 2N (8.38 GiB) built during bwd -> 8N + ctx = 35.03 GiB
    //   activations = 14.0 GiB sawtooth -> Step-1 peak = 49.03 GiB
    //   AdamW opt states = 8N (33.53 GiB) lazily allocated at t=4.2 (first optimizer.step()).
    //   Step-2 peak = 67.06 + 14.0 + 1.5 = 82.56 GiB > 80 GiB H100 HBM (OOM).
    const T = [0, 0.4, 2.2, 3.8, 4.2, 4.8, 5.2, 7.0, 8.6, 9.2, 10.0];
    const baseW = [26.65, 26.65, 26.65, 26.65, 26.65, 26.65, 26.65, 26.65, 26.65, 26.65, 26.65];
    const optS  = [0,     0,     0,     0,     33.53, 33.53, 33.53, 33.53, 33.53, 33.53, 33.53];
    const gradS = [0,     0,     0,     8.38,  8.38,  8.38,  8.38,  8.38,  8.38,  8.38,  8.38];
    const actS  = [0,     0,     14.0,  0,     0,     0,     0,     14.0,  0,     0,     0];

    // Wait: during Step 1 forward (t=2.2), grads are not allocated yet in naive loop (peak 40.65), or with
    // persistent grad buffer (8.38 GiB) peak is 49.03 GiB. Let's make Step 1 peak accurately reflect
    // weights+master+ctx (26.65) + activations rising (14.0) + grads rising during bwd (8.38 at peak overlap -> 49.03).
    // Even cleaner: show grads rising on Step 1 backward and persisting into Step 2 (as PyTorch keeps .grad buffers
    // unless set_to_none=True), giving exact Step-1 peak 49.03 GiB (with grad buffer) and Step-2 peak 82.56 GiB.
    const gradBuf = [8.38, 8.38, 8.38, 8.38, 8.38, 8.38, 8.38, 8.38, 8.38, 8.38, 8.38];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const P = F.axes({
        x: 78, y: 74, w: 592, h: 326,
        xr: [0, 10], yr: [0, 96],
        xt: [0, 2.2, 3.8, 4.5, 5.2, 7.0, 8.6, 10],
        yt: [0, 20, 40, 60, 80, 96],
        fx: v => ({ 0: '0', 2.2: 'F1', 3.8: 'B1', 4.5: 'Opt1', 5.2: 'S2', 7.0: 'F2', 8.6: 'B2', 10: 'Opt2' }[v] || ''),
        fy: v => `${v}`,
        xlab: 'Training timeline (Step 1 followed by Step 2)',
        ylab: 'GPU memory (GiB)',
        ylabDx: 44,
      });
      P.draw(ctx);

      const tLim = st < 0.5 ? 10 : st < 1.5 ? 3.8 : st < 2.5 ? 5.0 : st < 3.5 ? 7.0 : 10.0;

      // Helper to draw stacked filled band up to tLim
      const fillBand = (loArr, hiArr, col, alpha) => {
        ctx.save();
        ctx.beginPath();
        const pts = [];
        for (let i = 0; i < T.length; i++) {
          if (T[i] <= tLim) {
            pts.push([T[i], loArr[i], hiArr[i]]);
          } else if (i > 0 && T[i - 1] < tLim) {
            const u = (tLim - T[i - 1]) / (T[i] - T[i - 1]);
            pts.push([tLim, lerp(loArr[i - 1], loArr[i], u), lerp(hiArr[i - 1], hiArr[i], u)]);
            break;
          }
        }
        if (pts.length >= 2) {
          ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][1]));
          for (let i = 1; i < pts.length; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][1]));
          for (let i = pts.length - 1; i >= 0; i--) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][2]));
          ctx.closePath();
          ctx.globalAlpha *= alpha;
          ctx.fillStyle = col;
          ctx.fill();
          ctx.globalAlpha = 0.9;
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][2]));
          for (let i = 1; i < pts.length; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][2]));
          ctx.stroke();
        }
        ctx.restore();
      };

      const z = T.map(() => 0);
      const y1 = baseW;
      const y2 = y1.map((v, i) => v + gradBuf[i]);
      const y3 = y2.map((v, i) => v + optS[i]);
      const y4 = y3.map((v, i) => v + actS[i]);

      fillBand(z, y1, K.param, 0.34);
      fillBand(y1, y2, K.grad, 0.34);
      fillBand(y2, y3, K.opt, 0.38);
      fillBand(y3, y4, K.act, 0.42);

      // 80 GiB H100 HBM limit line
      const yCap = P.Y(80);
      F.seg(ctx, P.X(0), yCap, P.X(10), yCap, K.oom, { width: 2.2, dash: [7, 5] });
      F.tx(ctx, '80 GiB H100 HBM limit', P.X(0.2), yCap - 10, { size: 12, color: K.oom, align: 'left', bold: true });

      // Peak markers
      if (tLim >= 2.2) {
        F.dot(ctx, P.X(2.2), P.Y(49.03), K.ok, 5);
        F.tx(ctx, 'Step 1 peak: 49.0 GiB', P.X(2.2), P.Y(49.03) - 14, { size: 11.5, color: K.ok, bold: true });
      }
      if (tLim >= 4.2) {
        F.vec(ctx, P.X(4.2), P.Y(35.03), P.X(4.2), P.Y(68.56), K.opt, { width: 2.2, head: 7 });
        F.tx(ctx, '+33.5 GiB AdamW m,v', P.X(3.7), P.Y(74), { size: 11.5, color: K.opt, bold: true });
      }
      if (tLim >= 7.0) {
        F.dot(ctx, P.X(7.0), P.Y(82.56), K.oom, 5.5);
        F.box(ctx, tLim < 9.9 ? P.X(7.0) - 142 : P.X(7.0) - 66, P.Y(82.56) - 32, 132, 22, 'Step 2 OOM: 82.6 GiB', K.oom, {
          fillAlpha: 0.32, size: 11.5, bold: true, radius: 4,
        });
      }

      // Vertical sweep cursor when animating mid-timeline
      if (tLim < 9.9) {
        F.seg(ctx, P.X(tLim), P.y, P.X(tLim), P.y + P.h, K.hi, { width: 1.6, dash: [4, 3] });
      }

      // Right-hand facts panel (check width: 256 px, inner 232 px)
      F.facts(ctx, 692, 74, 248, [
        ['Model size N', '4.5B BF16', K.param],
        ['Weights+master', '25.15 GiB', K.param],
        ['CUDA ctx', '1.50 GiB', C.GREY_B],
        ['Grad buffer', '8.38 GiB', K.grad],
        ['Activations', '14.00 GiB', K.act],
        ['AdamW (m, v)', '33.53 GiB', K.opt],
        ['Step 1 peak', '49.03 GiB', K.ok],
        ['Step 2 peak', '82.56 GiB', K.oom],
      ], { title: 'Memory budget (4.5B)', size: 11.5, lh: 26 });

      // Legend beneath facts panel
      const leg = [
        ['Weights + master (6N)', K.param],
        ['Gradients (2N)', K.grad],
        ['AdamW m, v (8N)', K.opt],
        ['Activations (sawtooth)', K.act],
      ];
      leg.forEach((it, i) => {
        const ly = 342 + i * 24;
        ctx.save(); ctx.fillStyle = it[1]; ctx.fillRect(700, ly - 6, 12, 12); ctx.restore();
        F.tx(ctx, it[0], 718, ly + 1, { size: 11.5, color: C.GREY_A, align: 'left' });
      });
    }, { st: 0 });

    const n = F.note(s, 'Memory is dynamic within each step and jumps upward after Step 1 once AdamW allocates momentum and variance.');
    s.step('Full two-step memory profile for a 4.5B mixed-precision model: Step 1 fits at 49.0 GiB, Step 2 overflows 80 GiB.', t => { t.mark(); });
    s.step('During Step 1 forward and backward, AdamW has not yet created its m and v buffers, so peak memory stays at 49.0 GiB.', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'PyTorch also warms up its caching allocator during Step 1, creating the flat plateau seen in the playbook trace.');
      t.mark();
    });
    s.step('The first optimizer.step() lazily allocates 8N bytes of FP32 momentum and variance (+33.5 GiB), raising the baseline permanently.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Verified in local PyTorch: AdamW state is 0 bytes before the first step() and jumps to 8N bytes immediately after.');
      t.mark();
    });
    s.step('Step 2 forward stacks 14.0 GiB of activations on top of the 68.6 GiB baseline, hitting 82.6 GiB and crashing with OOM.', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'This lazy allocation explains why a training run often finishes Step 1 cleanly and OOMs on Step 2.');
      t.mark();
    });
    s.step('From Step 2 onward the baseline stays flat at 16N static bytes (plus CUDA context), with activations oscillating on top.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Always verify memory fit over at least 2 to 3 optimizer steps, never a single forward pass.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 4: Static memory (16N vs 20N across 1B, 7B, 70B, 405B)
  // =========================================================================
  (function () {
    const s = new Scene('#s-static-mem');
    F.title(s, 'Static Transformer memory: 16N mixed precision versus 20N with FP32 grads');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const bars = [
        { label: '1B FP32', sub: '16N', param: 4, grad: 4, opt: 8, act: 0 },
        { label: '1B BF16', sub: '16N', param: 6, grad: 2, opt: 8, act: 0 },
        { label: '1B +FP32g', sub: '20N', param: 6, grad: 6, opt: 8, act: 0 },
        { label: '7B BF16', sub: '16N', param: 42, grad: 14, opt: 56, act: 0 },
        { label: '7B +FP32g', sub: '20N', param: 42, grad: 42, opt: 56, act: 0 },
      ];
      const hiIdx = st < 0.5 ? -1 : st < 1.5 ? 1 : st < 2.5 ? 2 : st < 3.5 ? 3 : 4;

      F.memBars(ctx, bars, {
        x: 78, y: 76, w: 540, h: 318,
        maxGB: 160, hbmCap: 80, hbmLabel: ' ',
        unit: 'GB',
        yt: [0, 40, 80, 120, 160],
        highlightIdx: hiIdx,
        segLabels: true,
        legend: false,
        segments: [
          { key: 'param', name: 'Weights (+FP32 master)', color: K.param },
          { key: 'grad', name: 'Gradients (+FP32 acc)', color: K.grad },
          { key: 'opt', name: 'AdamW m, v (8N)', color: K.opt },
        ],
      });
      // Custom left-aligned HBM limit label in open sky above the short 1B bars
      F.tx(ctx, '80 GB H100 limit (decimal)', 86, 224, { size: 12, color: K.oom, align: 'left', bold: true });

      // Right-hand byte-per-parameter breakdown + large-model scale table
      F.facts(ctx, 646, 74, 294, [
        ['FP32 weights', '4N', K.param],
        ['FP32 grads', '4N', K.grad],
        ['FP32 Adam m,v', '8N', K.opt],
        ['BF16 w + master', '2N + 4N', K.param],
        ['BF16 grads', '2N (+4N)', K.grad],
        ['Total static', '16N / 20N', K.hi],
      ], { title: 'Bytes per parameter N', size: 11.5, lh: 24 });

      const tblAlpha = st >= 3.5 || st < 0.5 ? 1 : 0.45;
      F.fade(ctx, tblAlpha, () => {
        F.facts(ctx, 646, 268, 294, [
          ['1B (16N / 20N)', '16 / 20 GB', K.ok],
          ['7B (16N / 20N)', '112 / 140 GB', K.oom],
          ['70B (16N / 20N)', '1.12 / 1.40 TB', K.oom],
          ['405B (16N / 20N)', '6.48 / 8.10 TB', K.oom],
          ['Note: GB vs GiB', '10⁹ vs 2³⁰ B', C.GREY_B],
        ], { title: 'Playbook static table (GB)', size: 11.5, lh: 24, color: st >= 3.5 ? K.oom : C.GREY_D });
      });
    }, { st: 0 });

    const n = F.note(s, 'Static memory alone reaches 112 GB (16N) to 140 GB (20N) at 7B parameters, exceeding an 80 GB H100.');
    s.step('Static training memory in decimal GB for 1B and 7B models compared against an 80 GB H100 GPU.', t => { t.mark(); });
    s.step('Mixed precision BF16 still totals 16N bytes: 2N weights + 2N grads + 4N FP32 master weights + 8N AdamW states.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Mixed precision does not shrink static memory; it speeds up matrix multiplies and halves activation bytes.');
      t.mark();
    });
    s.step('Accumulating gradients in FP32 (as Nanotron does for BF16 summation stability) adds +4N, bringing static memory to 20N.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'A 1B model rises from 16.0 GB (14.90 GiB) to 20.0 GB (18.63 GiB) with FP32 gradient accumulation.');
      t.mark();
    });
    s.step('At 7B parameters, static memory alone hits 112 GB (104.3 GiB), already overflowing an 80 GB GPU with zero activations.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Even a 7B model cannot train on a single 80 GB H100 with standard AdamW without sharding across GPUs.');
      t.mark();
    });
    s.step('At 70B and 405B, static states reach 1.12 to 8.10 TB, motivating ZeRO, tensor, and pipeline parallelism in Chapters 2 to 5.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Note the unit distinction: the playbook table prints decimal GB (10⁹ B), while its bar plots use binary GiB (2³⁰ B).');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 5: Quadratic activation explosion (Llama-3.1-8B across seq 1k..16k)
  // =========================================================================
  (function () {
    const s = new Scene('#s-act-quad');
    F.title(s, 'Activation explosion in Llama-3.1-8B: linear 34·s·b·h vs quadratic 5·a·s²·b');

    const l8 = (DATA.models && DATA.models.llama8b) ? DATA.models.llama8b : {
      static_16_gib: 119.66, s_star: 870.4,
      series: [
        { seq: 1024, lin_gib: 4.25, quad_gib: 5.0, none_gib: 9.25 },
        { seq: 2048, lin_gib: 8.5, quad_gib: 20.0, none_gib: 28.5 },
        { seq: 4096, lin_gib: 17.0, quad_gib: 80.0, none_gib: 97.0 },
        { seq: 8192, lin_gib: 34.0, quad_gib: 320.0, none_gib: 354.0 },
        { seq: 16384, lin_gib: 68.0, quad_gib: 1280.0, none_gib: 1348.0 },
      ],
    };

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const bars = l8.series.map(r => ({
        label: `${r.seq / 1024}k`,
        sub: `seq=${r.seq}`,
        stat: l8.static_16_gib,
        lin: r.lin_gib,
        quad: r.quad_gib,
      }));
      const hiIdx = st < 0.5 ? -1 : st < 1.5 ? 0 : st < 2.5 ? -1 : st < 3.5 ? 4 : -1;

      F.memBars(ctx, bars, {
        x: 78, y: 74, w: 500, h: 318,
        maxGB: 1550, hbmCap: 80, hbmLabel: ' ',
        unit: 'GiB',
        yt: [0, 300, 600, 900, 1200, 1500],
        highlightIdx: hiIdx,
        showOom: false,
        legend: false,
        segments: [
          { key: 'stat', name: 'Static 16N (119.7 GiB)', color: K.param },
          { key: 'lin', name: 'Linear act (34·s·b·h)', color: K.act },
          { key: 'quad', name: 'Quad attn (5·a·s²·b)', color: K.grad },
        ],
      });
      // Place 80 GiB H100 HBM callout cleanly in upper-left open sky with legend swatch
      F.box(ctx, 90, 90, 214, 24, '', K.oom, { fillAlpha: 0.12, width: 1.2, dash: [5, 3], radius: 4 });
      F.seg(ctx, 98, 102, 122, 102, K.oom, { width: 2, dash: [5, 3] });
      F.tx(ctx, '80 GiB H100 HBM limit', 128, 103, { size: 11.5, color: K.oom, align: 'left', bold: true });

      // Right top: Crossover curve inset (linear vs quadratic bytes/layer/token)
      F.panel(ctx, 604, 72, 334, 188, {
        color: st >= 1.5 && st < 2.5 ? K.hi : C.GREY_D,
        title: 'Per-layer term vs sequence length',
        titleColor: C.WHITE,
      });
      const P = F.axes({
        x: 656, y: 108, w: 262, h: 112,
        xr: [0, 4096], yr: [0, 180],
        xt: [0, 870, 2048, 4096],
        yt: [0, 34, 80, 160],
        fx: v => v === 870 ? 's*' : (v === 0 ? '0' : `${v / 1024}k`),
        fy: v => `${v}`,
        xlab: '', ylab: '',
      });
      P.draw(ctx);
      // Constant linear factor 34
      F.seg(ctx, P.X(0), P.Y(34), P.X(4096), P.Y(34), K.act, { width: 2.2 });
      F.tx(ctx, '34 (linear)', P.X(3980), P.Y(34) - 10, { size: 10.5, color: K.act, align: 'right' });
      // Quadratic factor 5*a*s/h = 5*s/128 (label right-aligned cleanly above curve with >30 px clearance)
      F.seg(ctx, P.X(0), P.Y(0), P.X(4096), P.Y(160), K.grad, { width: 2.2 });
      F.tx(ctx, '5·a·s / h', P.X(2850), P.Y(152), { size: 10.5, color: K.grad, align: 'right', bold: true });
      // Crossover dot at s* = 870.4
      F.dot(ctx, P.X(870.4), P.Y(34), K.hi, 4.5);
      F.seg(ctx, P.X(870.4), P.Y(0), P.X(870.4), P.Y(34), K.hi, { width: 1.3, dash: [3, 3] });
      F.tx(ctx, 's* = 870', P.X(1180), P.Y(16), { size: 10.5, color: K.hi, align: 'left', bold: true });

      // Right bottom: verified breakdown facts
      const rows = st >= 3.5
        ? [
            ['Llama-3.2-1B head dim', '64 -> s*=435', K.hi],
            ['Llama-3.1-8B head dim', '128 -> s*=870', K.act],
            ['Llama-3.1-70B head dim', '128 -> s*=870', K.act],
            ['8B quad at 16k', '1,280 GiB', K.grad],
            ['8B linear at 16k', '68 GiB', K.act],
            ['Quad / Lin at 16k', '18.8x', K.oom],
          ]
        : [
            ['Llama-3.1-8B (mbs=1)', 'L=32, h=4096', K.param],
            ['Static 16N', '119.7 GiB', K.param],
            ['seq=1k acts (lin+q)', '4.25 + 5.0', K.ok],
            ['seq=4k acts (lin+q)', '17.0 + 80.0', K.act],
            ['seq=8k acts (lin+q)', '34.0 + 320', K.grad],
            ['seq=16k acts (lin+q)', '68.0 + 1280', K.oom],
          ];
      F.facts(ctx, 604, 274, 334, rows, { title: 'Korthikanti BF16 breakdown (GiB)', size: 11.5, lh: 24 });
    }, { st: 0 });

    const n = F.note(s, 'Doubling sequence length quadruples the 5·a·s²·b attention activations, dwarfing static weights past 4k tokens.');
    s.step('Llama-3.1-8B memory (mbs=1) from 1k to 16k tokens: quadratic attention activations dominate at long contexts.', t => { t.mark(); });
    s.step('At seq = 1024, activations total just 9.25 GiB (4.25 linear + 5.0 quadratic), a small fraction of 119.7 GiB static state.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At short sequences, static parameters and optimizer states are the main memory consumer.');
      t.mark();
    });
    s.step('The crossover happens at s* = 34·h / (5·a) = 34·d_head / 5 = 870.4 tokens, where linear and quadratic terms match.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Past 870 tokens, every doubling of seq multiplies the memory of the saved attention maps by 4x.');
      t.mark();
    });
    s.step('By seq = 16,384, quadratic attention activations reach 1,280 GiB alone, 18.8x larger than the 68 GiB linear term.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Total memory hits 1,467.7 GiB (matching the playbook chart), with 92% coming from activations.');
      t.mark();
    });
    s.step('Smaller head dimensions (Llama-3.2-1B has d_head = 64, s* = 435) hit quadratic dominance even earlier.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'That O(s²) attention term is the exact target that selective activation recomputation eliminates next.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 6: Activation recomputation (None vs Selective vs Full)
  // =========================================================================
  (function () {
    const s = new Scene('#s-recompute');
    F.title(s, 'Activation recomputation: none, full, and selective checkpointing');

    const pyRec = (DATA.pytorchRecompute && DATA.pytorchRecompute.rows) ? DATA.pytorchRecompute.rows : [
      { seq: 64, none_mb: 5.399, sel_mb: 4.334, full_mb: 0.393 },
      { seq: 128, none_mb: 12.927, sel_mb: 8.667, full_mb: 0.786 },
      { seq: 256, none_mb: 34.374, sel_mb: 17.334, full_mb: 1.573 },
      { seq: 512, none_mb: 102.826, sel_mb: 34.669, full_mb: 3.146 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const mode = st < 1.5 ? 'none' : st < 2.5 ? 'full' : st < 3.5 ? 'selective' : st < 4.5 ? 'flash' : 'sweep';

      if (mode !== 'sweep') {
        // Top: 4 Transformer layers, each showing [Input ckpt] -> [Attn O(s^2)] -> [MLP 34sbh]
        const nL = 4, x0 = 42, lw = 204, gap = 18, yTop = 76;
        const modeTitle = mode === 'none' ? 'No recomputation: save every intermediate tensor'
          : mode === 'full' ? 'Full recomputation: checkpoint only layer inputs, re-run full layer in backward'
          : mode === 'selective' ? 'Selective recomputation: keep MLP/LN, drop O(s²) attention intermediates'
          : 'FlashAttention: fuses selective attention recomputation inside on-chip SRAM';
        const modeCol = mode === 'none' ? K.oom : mode === 'full' ? K.opt : K.ok;
        F.tx(ctx, modeTitle, 480, 56, { size: 13, color: modeCol, bold: true });

        for (let i = 0; i < nL; i++) {
          const lx = x0 + i * (lw + gap);
          F.panel(ctx, lx, yTop, lw, 166, {
            color: C.GREY_D, title: `Layer ${i + 1}`, titleColor: K.fwd, titleSize: 12,
          });
          // Layer input checkpoint dot
          const ckptSaved = true;
          F.box(ctx, lx + 8, yTop + 34, 42, 46, `x_{${i + 1}}`, K.act, {
            fillAlpha: 0.34, size: 11.5, font: 'math', sub: '2sbh', subSize: 9.5,
          });
          F.vec(ctx, lx + 50, yTop + 57, lx + 64, yTop + 57, K.fwd, { width: 1.5, head: 5.5 });

          // Attention sub-block (O(s^2))
          const saveAttn = mode === 'none';
          F.box(ctx, lx + 64, yTop + 34, 62, 46, 'Attn', saveAttn ? K.grad : K.comm, {
            fillAlpha: saveAttn ? 0.32 : 0.06,
            dash: saveAttn ? [] : [4, 3],
            size: 11.5, bold: true,
            sub: saveAttn ? 'saved' : 'recomp', subSize: 9.5,
            subColor: saveAttn ? C.WHITE : K.comm,
          });
          F.vec(ctx, lx + 126, yTop + 57, lx + 140, yTop + 57, K.fwd, { width: 1.5, head: 5.5 });

          // MLP sub-block (linear 34 sbh)
          const saveMlp = mode !== 'full';
          F.box(ctx, lx + 140, yTop + 34, 56, 46, 'MLP', saveMlp ? K.act : K.comm, {
            fillAlpha: saveMlp ? 0.30 : 0.06,
            dash: saveMlp ? [] : [4, 3],
            size: 11.5, bold: true,
            sub: saveMlp ? 'saved' : 'recomp', subSize: 9.5,
            subColor: saveMlp ? C.WHITE : K.comm,
          });

          // Backward recomputation arc underneath when discarding
          if (mode === 'full') {
            F.bow(ctx, lx + 30, yTop + 86, lx + 170, yTop + 86, K.comm, { bend: 24, width: 1.8, head: 7 });
            F.tx(ctx, 'Re-run full layer (+33% FLOPs)', lx + lw / 2, yTop + 136, { size: 10.5, color: K.comm });
          } else if (mode === 'selective' || mode === 'flash') {
            F.bow(ctx, lx + 68, yTop + 86, lx + 124, yTop + 86, K.ok, { bend: 20, width: 1.8, head: 7 });
            F.tx(ctx, mode === 'flash' ? 'Recompute QKᵀ in SRAM' : 'Re-run QKᵀ, softmax, ·V', lx + lw / 2, yTop + 136, { size: 10.5, color: K.ok });
          } else {
            F.tx(ctx, 'All tensors kept in HBM', lx + lw / 2, yTop + 136, { size: 10.5, color: K.oom });
          }

          if (i < nL - 1) {
            F.vec(ctx, lx + lw + 2, yTop + 57, lx + lw + gap - 2, yTop + 57, K.fwd, { width: 1.8, head: 6 });
          }
        }

        // Bottom left: Visual comparison bars for GPT-3 175B (seq=2048) & Llama-3.1-8B (seq=8192)
        F.panel(ctx, 42, 260, 524, 198, { color: C.GREY_D, title: 'Llama-3.1-8B (seq=8192, mbs=1) activation memory vs extra FLOPs', titleColor: C.WHITE });
        const modes = [
          { id: 'none', name: 'None', gb: 354.0, flops: '+0.0%', col: K.oom },
          { id: 'selective', name: 'Selective', gb: 34.0, flops: '+8.3%', col: K.ok },
          { id: 'full', name: 'Full ckpt', gb: 2.0, flops: '+33.3%', col: K.opt },
        ];
        modes.forEach((m, idx) => {
          const ry = 304 + idx * 46;
          const active = (mode === m.id) || (mode === 'flash' && m.id === 'selective');
          F.tx(ctx, m.name, 128, ry + 11, { size: 12.5, color: active ? C.WHITE : C.GREY_B, align: 'right', bold: active });
          ctx.save();
          ctx.fillStyle = '#141822'; ctx.fillRect(140, ry, 286, 22);
          const bw = Math.max(5, (m.gb / 354.0) * 286);
          ctx.globalAlpha = active ? 0.9 : 0.45;
          ctx.fillStyle = m.col; ctx.fillRect(140, ry, bw, 22);
          ctx.restore();
          if (active) {
            ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.8; ctx.strokeRect(138, ry - 2, 290, 26); ctx.restore();
          }
          F.tx(ctx, `${m.gb.toFixed(0)} GiB`, 436, ry + 11, { size: 12, color: m.col, align: 'left', font: 'mono', bold: active });
          F.tx(ctx, m.flops, 550, ry + 11, { size: 11.5, color: C.GREY_A, align: 'right', font: 'mono' });
        });

        // Bottom right: Measured PyTorch saved_tensors_hooks facts (seq=512, exact storage nbytes)
        F.facts(ctx, 588, 260, 330, [
          ['PyTorch (4L, seq=512)', 'saved storage', C.GREY_B],
          ['None (66 tensors)', '102.83 MB', K.oom],
          ['Selective (50 tensors)', '34.67 MB (-66.3%)', K.ok],
          ['Full (6 tensors)', '3.15 MB (-96.9%)', K.opt],
          ['Max grad diff', '0.00e+00 (exact)', K.hi],
          ['GPT-3 175B (2k sel)', '-70.2% / +2.7%', K.ok],
        ], { title: 'Verified measurements (M3 Max)', size: 11.5, lh: 25 });
      } else {
        // Step 5: Real PyTorch saved_tensors_hooks sweep plot (seq = 64..512)
        const P = F.axes({
          x: 92, y: 76, w: 516, h: 324,
          xr: [64, 512], yr: [0, 115],
          xt: [64, 128, 256, 512],
          yt: [0, 25, 50, 75, 100],
          fx: v => `${v}`, fy: v => `${v}`,
          xlab: 'Sequence length (tokens, 4-layer PyTorch Transformer, mbs=2)',
          ylab: 'Saved storage (MB)',
          ylabDx: 46,
        });
        P.draw(ctx);

        const ptsNone = pyRec.map(r => [r.seq, r.none_mb]);
        const ptsSel  = pyRec.map(r => [r.seq, r.sel_mb]);
        const ptsFull = pyRec.map(r => [r.seq, r.full_mb]);

        F.polyline(ctx, P, ptsNone, K.oom, { dots: true, r: 4.5, width: 2.5 });
        F.polyline(ctx, P, ptsSel, K.ok, { dots: true, r: 4.5, width: 2.5 });
        F.polyline(ctx, P, ptsFull, K.opt, { dots: true, r: 4.5, width: 2.5 });

        F.tx(ctx, 'None: 102.8 MB (O(s²))', P.X(498), P.Y(102.8) - 12, { size: 12, color: K.oom, align: 'right', bold: true });
        F.tx(ctx, 'Selective: 34.7 MB (O(s))', P.X(498), P.Y(34.7) - 12, { size: 12, color: K.ok, align: 'right', bold: true });
        F.tx(ctx, 'Full: 3.15 MB (O(s))', P.X(498), P.Y(3.15) - 12, { size: 12, color: K.opt, align: 'right', bold: true });

        F.facts(ctx, 636, 76, 300, [
          ['seq=64 sel drop', '-19.7%', K.ok],
          ['seq=128 sel drop', '-33.0%', K.ok],
          ['seq=256 sel drop', '-49.6%', K.ok],
          ['seq=512 sel drop', '-66.3%', K.ok],
          ['Dropped 512/256', '4.00x (exact)', K.hi],
          ['Full drop (512)', '-96.9%', K.opt],
          ['Max grad parity', '0.00e+00', K.ok],
        ], { title: 'Real PyTorch hooks sweep', size: 11.5, lh: 28 });
      }
    }, { st: 0 });

    const n = F.note(s, 'Activation recomputation discards forward tensors and recomputes them during backward, trading FLOPs for HBM.');
    s.step('No recomputation stores every layer activation: 354 GiB in Llama-3.1-8B (seq=8192) and 102.8 MB in our PyTorch test.', t => { t.mark(); });
    s.step('Highlighting the un-checkpointed baseline: both the O(s²) attention maps (softmax output, dropout mask, dropped-out weights) and the linear MLP intermediates stay in HBM.', t => {
      t.to(L, { st: 1 }, { dur: 0.6 });
      F.say(t, n, 'The saved attention maps are cheap in FLOPs to recompute, yet they dominate HBM.');
      t.mark();
    });
    s.step('Full recomputation stores only layer inputs (2·s·b·h), cutting 8B activations from 354 to 2 GiB at +33.3% extra FLOPs.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Re-running every layer forward adds 2NT FLOPs to the 6NT baseline, a 33.3% compute overhead.');
      t.mark();
    });
    s.step('Selective recomputation discards only O(s²) attention intermediates: -90.4% for +8.3% FLOPs on 8B at 8k; the paper gives -70.2% for +2.7% on GPT-3 at 2k.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Attention uses huge HBM relative to its FLOPs, so recomputing it gives almost all the memory win for tiny compute.');
      t.mark();
    });
    s.step('FlashAttention applies selective recomputation natively, recomputing attention blocks in fast SRAM during backward.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Because FlashAttention never writes the s × s attention matrix to HBM, it reduces both memory and wall-clock time.');
      t.mark();
    });
    s.step('Real PyTorch saved_tensors_hooks sweep (seq=64..512): selective turns quadratic growth linear with 0.0e+00 gradient error.', t => {
      t.to(L, { st: 5 }, { dur: 0.8 });
      F.say(t, n, 'Measured on Apple M3 Max CPU: doubling seq from 256 to 512 scales dropped attention bytes by an exact 4.00x.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 7: HFU vs MFU (The recomputation utilization paradox)
  // =========================================================================
  (function () {
    const s = new Scene('#s-hfu-mfu');
    F.title(s, 'HFU versus MFU: why higher hardware FLOPs can mean slower training');

    const scs = (DATA.hfuMfu && DATA.hfuMfu.scenarios) ? DATA.hfuMfu.scenarios : [
      { name: 'No recompute', r_pct: 0.0, step_ms: 1950, mfu_pct: 40.93, hfu_pct: 40.93 },
      { name: 'Selective (FlashAttn)', r_pct: 4.76, step_ms: 1580, mfu_pct: 50.52, hfu_pct: 52.92 },
      { name: 'Full recompute', r_pct: 33.33, step_ms: 2400, mfu_pct: 33.26, hfu_pct: 44.34 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Paired HFU vs MFU bar chart
      F.panel(ctx, 32, 62, 540, 396, { color: C.GREY_D, title: 'Hardware FLOPS Utilization (HFU) vs Model FLOPS Utilization (MFU)', titleColor: C.WHITE });
      const x0 = 90, y0 = 104, w = 454, h = 256;
      const maxPct = 65;
      const Y = v => y0 + h - (v / maxPct) * h;

      for (const v of [0, 15, 30, 45, 60]) {
        F.seg(ctx, x0, Y(v), x0 + w, Y(v), '#1d2029', { width: 1 });
        F.tx(ctx, `${v}%`, x0 - 8, Y(v), { size: 11.5, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, x0, y0 + h, x0 + w, y0 + h, C.GREY_C, { width: 1.3 });
      F.seg(ctx, x0, y0, x0, y0 + h, C.GREY_C, { width: 1.3 });

      const groupW = w / 3, bw = 46, gap = 10;
      scs.forEach((sc, i) => {
        const gx = x0 + i * groupW + (groupW - (2 * bw + gap)) / 2;
        const focus = st < 0.5 || (st >= 0.5 && st < 1.5) || (st >= 1.5 && st < 2.5 && i === 2) || (st >= 2.5 && st < 3.5 && i === 1) || st >= 3.5;
        const alpha = focus ? 0.92 : 0.3;

        // HFU bar (gold)
        const hfuY = Y(sc.hfu_pct);
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = K.comm; ctx.fillRect(gx, hfuY, bw, y0 + h - hfuY);
        ctx.strokeStyle = K.comm; ctx.lineWidth = 1.4; ctx.strokeRect(gx, hfuY, bw, y0 + h - hfuY);
        ctx.restore();
        F.tx(ctx, `${sc.hfu_pct.toFixed(1)}%`, gx + bw / 2, hfuY - 10, { size: 11, color: K.comm, font: 'mono', bold: focus });

        // MFU bar (green)
        const mfuX = gx + bw + gap, mfuY = Y(sc.mfu_pct);
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = K.ok; ctx.fillRect(mfuX, mfuY, bw, y0 + h - mfuY);
        ctx.strokeStyle = K.ok; ctx.lineWidth = 1.4; ctx.strokeRect(mfuX, mfuY, bw, y0 + h - mfuY);
        ctx.restore();
        F.tx(ctx, `${sc.mfu_pct.toFixed(1)}%`, mfuX + bw / 2, mfuY - 10, { size: 11, color: K.ok, font: 'mono', bold: focus });

        // X labels
        F.tx(ctx, sc.name, gx + bw + gap / 2, y0 + h + 16, { size: 11.5, color: focus ? C.WHITE : C.GREY_C, bold: focus });
        F.tx(ctx, `t = ${(sc.step_ms / 1000).toFixed(2)} s`, gx + bw + gap / 2, y0 + h + 32, { size: 11, color: C.GREY_B, font: 'mono' });
      });

      // Legend inside bottom of left panel
      ctx.save(); ctx.fillStyle = K.comm; ctx.fillRect(110, 424, 13, 13); ctx.restore();
      F.tx(ctx, 'HFU (counts recompute FLOPs)', 128, 431, { size: 11.5, color: C.GREY_A, align: 'left' });
      ctx.save(); ctx.fillStyle = K.ok; ctx.fillRect(336, 424, 13, 13); ctx.restore();
      F.tx(ctx, 'MFU (model 6NT FLOPs only)', 354, 431, { size: 11.5, color: C.GREY_A, align: 'left' });

      // Right top: Identity formulas & step-time breakdown
      F.panel(ctx, 594, 62, 336, 174, { color: C.GREY_D, title: 'Exact utilization identities', titleColor: C.WHITE });
      F.tx(ctx, 'MFU = 6·N·T / (t_{step} · F_{peak})', 762, 112, { size: 13.5, color: K.ok, font: 'math' });
      F.tx(ctx, 'HFU = (1 + r) · 6·N·T / (t_{step} · F_{peak})', 762, 146, { size: 13.5, color: K.comm, font: 'math' });
      F.tx(ctx, 'HFU = (1 + r) · MFU', 762, 184, { size: 15, color: K.hi, font: 'math', bold: true });
      F.tx(ctx, 'r = 0 (none)   |   0.048 (sel)   |   0.333 (full)', 762, 214, { size: 11, color: C.GREY_B, font: 'mono' });

      // Right bottom: Illustrative analytical step-time breakdown (Full recompute = exact +33.3% = 0.43 s)
      F.panel(ctx, 594, 250, 336, 208, { color: C.GREY_D, title: 'Invented step times (8B, 4 × 4096 tokens)', titleColor: C.WHITE });
      const tBars = [
        { name: 'None', base: 1.30, hbm: 0.65, rec: 0.0, tot: '1.95 s' },
        { name: 'Selective', base: 1.30, hbm: 0.24, rec: 0.04, tot: '1.58 s' },
        { name: 'Full', base: 1.30, hbm: 0.67, rec: 0.43, tot: '2.40 s' },
      ];
      const maxT = 2.6;
      tBars.forEach((tb, idx) => {
        const by = 296 + idx * 42;
        F.tx(ctx, tb.name, 654, by + 10, { size: 11.5, color: C.GREY_A, align: 'right' });
        let cx = 662;
        const scale = 200 / maxT;
        const drawSeg = (v, col) => {
          if (v <= 0) return;
          const sw = v * scale;
          ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = col; ctx.fillRect(cx, by, sw, 20); ctx.restore();
          cx += sw;
        };
        drawSeg(tb.base, K.fwd);
        drawSeg(tb.hbm, K.oom);
        drawSeg(tb.rec, K.comm);
        F.tx(ctx, tb.tot, cx + 6, by + 10, { size: 11, color: C.WHITE, align: 'left', font: 'mono' });
      });

      // Mini legend for step-time bars
      const tl = [['Model GEMMs', K.fwd], ['HBM stall', K.oom], ['Recompute', K.comm]];
      tl.forEach((it, idx) => {
        const lx = 610 + idx * 106;
        ctx.save(); ctx.fillStyle = it[1]; ctx.fillRect(lx, 428, 10, 10); ctx.restore();
        F.tx(ctx, it[0], lx + 14, 434, { size: 10.5, color: C.GREY_B, align: 'left' });
      });

      // Paradox callout badge on step 2
      F.fade(ctx, Bt(p, 2, 2), () => {
        F.box(ctx, 378, 108, 182, 34, 'HFU rises, MFU drops', K.oom, {
          fillAlpha: 0.3, size: 11.5, bold: true, radius: 5,
        });
      });
    }, { st: 0 });

    const n = F.note(s, 'MFU measures progress toward training the model (6NT FLOPs); HFU also credits redundant recomputation FLOPs.');
    s.step('Comparing HFU (gold) and MFU (green) across no recomputation, selective (FlashAttention), and full recomputation.', t => { t.mark(); });
    s.step('By definition HFU = (1 + r) * MFU, where r is the recomputation FLOP fraction (here 0%, 4.8%, or 33.3%; the selective share grows with seq/h).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Model FLOPs (6NT) stay fixed for a given batch; extra recomputation passes inflate only hardware FLOPs.');
      t.mark();
    });
    s.step('Full recomputation shows the trap in this invented example: HFU rises from 40.9% to 44.3%, while training speed (MFU) falls to 33.3%.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'A GPU doing extra forward passes looks busier on HFU yet takes 23% longer per step (2.40 s vs 1.95 s, both assumed).');
      t.mark();
    });
    s.step('Selective recomputation (FlashAttention) cuts HBM attention traffic for +4.8% FLOPs; with the assumed 1.58 s step, MFU is 50.5%.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Whether the step really gets shorter depends on the GPU: here the shorter stall is an assumption.');
      t.mark();
    });
    s.step('Always benchmark training setups and accelerators by MFU (and tokens/s), never HFU alone.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Hardware with enough HBM to avoid full recomputation should be rewarded by MFU, not penalized by lower HFU.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 8: Gradient accumulation (paired with PyTorch code pane)
  // =========================================================================
  (function () {
    const s = new Scene('#s-grad-acc', {
      code: {
        title: 'Gradient accumulation (K = 4)',
        lang: 'py',
        lines: [
          ['1', 'optimizer.zero_grad()'],
          ['2', 'for k in range(grad_acc):'],
          ['3', '    out = model(x[k])'],
          ['4', '    loss = loss_fn(out, y[k]) / grad_acc'],
          ['5', '    loss.backward()      # += grad'],
          ['6', 'optimizer.step()         # 1 update'],
        ],
        vars: {
          optimizer: K.opt, grad_acc: K.hi, k: K.hi,
          out: K.act, model: K.fwd, loss: K.grad,
        },
      },
    });
    F.title(s, 'Gradient accumulation: GBS = mbs × grad_acc with bounded activations');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const Ksteps = 4;

      // Top: Global batch split into K=4 micro-batches
      F.tx(ctx, 'Global batch (GBS = 8 samples) split into 4 micro-batches (mbs = 2)', 480, 60, { size: 12.5, color: C.GREY_A });
      const mbW = 112, mbGap = 16, mbX0 = 230;
      const activeK = st < 0.5 ? -1 : st < 1.5 ? 0 : st < 2.5 ? 2 : st < 3.5 ? 3 : -1;

      for (let i = 0; i < Ksteps; i++) {
        const mx = mbX0 + i * (mbW + mbGap);
        const done = st < 0.5 || (st >= 1 && i <= activeK) || st >= 3.5;
        const cur = i === activeK;
        F.box(ctx, mx, 76, mbW, 38, `MB ${i + 1}`, cur ? K.hi : (done ? K.fwd : C.GREY_C), {
          fillAlpha: cur ? 0.34 : (done ? 0.2 : 0.06),
          width: cur ? 2.4 : 1.4,
          size: 12, bold: cur, sub: 'mbs = 2', subSize: 10,
        });
      }

      // Middle: Sequential F+B lanes on 1 GPU + peak activation cap indicator
      F.panel(ctx, 36, 134, 594, 186, { color: C.GREY_D, title: 'Sequential micro-batch execution on 1 GPU', titleColor: C.WHITE });
      const laneW = 116, laneGap = 14, lx0 = 56;
      for (let i = 0; i < Ksteps; i++) {
        const lx = lx0 + i * (laneW + laneGap);
        const done = st < 0.5 || (st >= 1 && i <= (st < 1.5 ? 0 : st < 2.5 ? 2 : 3)) || st >= 3.5;
        F.fade(ctx, done ? 1 : 0.2, () => {
          F.box(ctx, lx, 174, 54, 42, `F${i + 1}`, K.fwd, { fillAlpha: 0.3, size: 12, bold: true });
          F.box(ctx, lx + 58, 174, 54, 42, `B${i + 1}`, K.grad, { fillAlpha: 0.3, size: 12, bold: true });
          // Teal activation pulse bar above each F+B showing constant height = 1x mbs
          F.box(ctx, lx + 20, 228, 72, 26, 'act: 1×mbs', K.act, { fillAlpha: 0.25, size: 10.5 });
          // Arrow down into persistent gradient accumulator
          F.vec(ctx, lx + 85, 256, lx + 85, 286, K.grad, { width: 1.8, head: 6.5 });
          F.tx(ctx, `+g_{${i + 1}}/4`, lx + 85, 302, { size: 11, color: K.grad, font: 'math' });
        });
      }
      // Single optimizer step at the end
      const optOn = st < 0.5 || st >= 3.0;
      F.fade(ctx, optOn ? 1 : 0.2, () => {
        F.box(ctx, 574, 174, 44, 118, 'Opt', K.opt, { fillAlpha: 0.32, size: 12, bold: true });
      });

      // Right: Persistent Gradient Buffer + Activation Peak comparison
      const accFrac = st < 0.5 ? 1 : st < 1.5 ? 0.25 : st < 2.5 ? 0.75 : 1.0;
      F.panel(ctx, 648, 134, 280, 186, { color: C.GREY_D, title: 'Persistent gradient buffer', titleColor: K.grad });
      ctx.save();
      ctx.fillStyle = '#131722'; ctx.fillRect(670, 178, 236, 36);
      ctx.globalAlpha = 0.8; ctx.fillStyle = K.grad; ctx.fillRect(670, 178, 236 * accFrac, 36);
      ctx.globalAlpha = 1; ctx.strokeStyle = K.grad; ctx.lineWidth = 1.6; ctx.strokeRect(670, 178, 236, 36);
      ctx.restore();
      const accLbl = accFrac < 0.3 ? 'g1 / 4' : accFrac < 0.8 ? '(g1 + g2 + g3) / 4' : 'mean(g1..g4) = g_full';
      F.tx(ctx, accLbl, 788, 197, { size: 12, color: C.WHITE, font: 'mono', bold: true });

      // Peak activation bar comparison (full batch vs accumulated)
      F.tx(ctx, 'Activation peak:', 670, 240, { size: 11.5, color: C.GREY_B, align: 'left' });
      ctx.save(); ctx.fillStyle = K.oom; ctx.globalAlpha = 0.35; ctx.fillRect(670, 252, 236, 18); ctx.restore();
      F.tx(ctx, 'No GA (mbs=8): 4× acts', 788, 261, { size: 10.5, color: K.oom });
      ctx.save(); ctx.fillStyle = K.act; ctx.globalAlpha = 0.85; ctx.fillRect(670, 278, 59, 18); ctx.restore();
      F.tx(ctx, 'GA (mbs=2): 1× acts', 736, 287, { size: 10.5, color: K.act, align: 'left', bold: true });

      // Bottom verified parity & trap strip
      const trapHi = st >= 3.5;
      F.panel(ctx, 36, 338, 892, 122, {
        color: trapHi ? K.oom : C.GREY_D,
        title: 'Verified PyTorch equivalence and pitfalls (GBS=16, K=4, Apple M3 Max)',
        titleColor: trapHi ? K.oom : C.WHITE,
      });
      F.box(ctx, 52, 374, 270, 72, 'Scaled (loss / K) + LayerNorm', K.ok, {
        fillAlpha: 0.2, size: 12, bold: true,
        sub: 'max grad diff = 2.24e-08 (exact)', subSize: 11, subColor: C.WHITE,
      });
      F.box(ctx, 344, 374, 270, 72, 'Bug: forget "/ grad_acc"', K.oom, {
        fillAlpha: trapHi ? 0.32 : 0.14, size: 12, bold: true,
        sub: 'grad norm = 4.000x too large', subSize: 11, subColor: C.WHITE,
      });
      F.box(ctx, 636, 374, 276, 72, 'Trap: BatchNorm layers', K.comm, {
        fillAlpha: trapHi ? 0.32 : 0.14, size: 12, bold: true,
        sub: '93.0% grad mismatch (use LN/RMSNorm)', subSize: 11, subColor: C.WHITE,
      });
    }, { st: 0 });

    const n = F.note(s, 'Gradient accumulation decouples global batch size from activation memory by running K sequential micro-batches.');
    s.step('Splitting GBS = 8 into K = 4 micro-batches of mbs = 2 caps activations at 1x mbs while matching full-batch gradients.', {
      hl: ['2', '3', '4', '5', '6'], tok: ['grad_acc', 'loss', 'optimizer'],
      watch: { GBS: 8, mbs: 2, grad_acc: 4, act_peak: '1x mbs' },
      trace: 'GBS = mbs * grad_acc = 2 * 4 = 8',
    }, t => { t.mark(); });

    s.step('Micro-batch 1 runs forward and backward with loss divided by 4, writing g_1/4 into the persistent gradient buffer.', {
      hl: ['3', '4', '5'], tok: ['k', 'out', 'loss', 'grad_acc'],
      watch: { k: 0, grad_buf: 'g_1 / 4', act_peak: '1x mbs' },
      trace: 'loss = loss_fn(model(x[0]), y[0]) / 4; loss.backward()',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Activations from micro-batch 1 are freed at the end of B1, before micro-batch 2 starts.');
      t.mark();
    });

    s.step('Micro-batches 2 and 3 accumulate into the same orange buffer; activation memory never exceeds one micro-batch.', {
      hl: ['2', '5'], tok: ['k', 'loss'],
      watch: { k: '1..2', grad_buf: '(g_1+g_2+g_3)/4', act_peak: '1x mbs' },
      trace: 'p.grad += grad(MB_k) / 4  # persistent gradient buffer',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Unlike single-batch training, the gradient buffer must persist across all K micro-batches.');
      t.mark();
    });

    s.step('After micro-batch 4 finishes, p.grad equals the exact full-batch mean gradient and optimizer.step() updates weights once.', {
      hl: ['6', '1'], tok: ['optimizer'],
      watch: { k: 3, grad_buf: 'exact mean', opt_steps: 1 },
      trace: 'optimizer.step()  # matches full GBS=8 within 2.24e-08',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'The single AdamW update matches a full-batch step to machine precision (2.24e-08 on Apple M3 Max CPU).');
      t.mark();
    });

    s.step('Watch out for two traps (omitting /K inflates gradients Kx; BatchNorm breaks equivalence) and the Kx serial wall-clock cost.', {
      hl: ['4'], tok: ['grad_acc', 'loss'],
      watch: { bug_ratio: '4.00x', BN_err: '93.0%', wall_clock: 'Kx serial' },
      trace: 'Independent micro-batches -> run in parallel across GPUs (Ch 2 DP)',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      F.say(t, n, 'Because micro-batches are independent, running them in parallel across GPUs is literally Data Parallelism.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 9: PyTorch Profiler Trace Anatomy (CPU launch, compute & comm streams)
  // =========================================================================
  (function () {
    const s = new Scene('#s-profiler');
    F.title(s, 'PyTorch profiler trace: CPU launch, GPU compute, and NCCL overlap');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const tCur = st < 0.5 ? 10 : st < 1.5 ? 3.8 : st < 2.5 ? 7.4 : 10.0;

      const lanes = [
        {
          name: 'CPU forward',
          color: K.fwd,
          blocks: [
            { t0: 0.2, t1: 1.5, label: 'aten::mm', kind: 'fwd' },
            { t0: 1.6, t1: 2.7, label: 'sdpa', kind: 'fwd' },
            { t0: 2.8, t1: 3.6, label: 'loss', kind: 'fwd' },
          ],
        },
        {
          name: 'CPU backward',
          color: K.grad,
          blocks: [
            { t0: 3.8, t1: 4.6, label: 'bwd_L4', kind: 'bwd' },
            { t0: 4.65, t1: 5.4, label: 'bwd_L3', kind: 'bwd' },
            { t0: 5.45, t1: 6.5, label: 'bwd_L1-2', kind: 'bwd' },
          ],
        },
        {
          name: 'GPU stream 7',
          color: K.ok,
          blocks: [
            { t0: 0.8, t1: 2.4, label: 'GEMM fwd', kind: 'fwd' },
            { t0: 2.4, t1: 3.8, label: 'Attn fwd', kind: 'fwd' },
            { t0: 4.1, t1: 5.7, label: 'Bwd L3-4', kind: 'bwd' },
            { t0: 5.7, t1: 7.4, label: 'Bwd L1-2', kind: 'bwd' },
            { t0: 8.8, t1: 9.8, label: 'AdamW', kind: 'opt' },
          ],
        },
        {
          name: 'NCCL stream 32',
          color: K.comm,
          blocks: [
            { t0: 5.5, t1: 7.2, label: 'AllReduce B1', kind: 'comm' },
            { t0: 7.4, t1: 8.8, label: 'AllReduce B2', kind: 'comm' },
          ],
        },
      ];

      const deps = [
        { fromLane: 0, fromT: 0.5, toLane: 2, toT: 0.9, color: K.fwd },
        { fromLane: 0, fromT: 2.0, toLane: 2, toT: 2.5, color: K.fwd },
        { fromLane: 1, fromT: 4.0, toLane: 2, toT: 4.2, color: K.grad },
        { fromLane: 1, fromT: 5.6, toLane: 2, toT: 5.8, color: K.grad },
        { fromLane: 2, fromT: 5.5, toLane: 3, toT: 5.6, color: K.comm },
      ];

      const stalls = st >= 2.5 || st < 0.5
        ? [{ lane: 2, t0: 7.4, t1: 8.8, label: 'GPU idle (stall)' }]
        : [];

      const tl = F.overlapTimeline(ctx, {
        x: 34, y: 74, w: 892,
        lanes, t0: 0, t1: 10, tCur,
        laneH: 46, gap: 16, labelW: 126,
        deps, stalls,
        tLabel: 'time (ms)',
      });

      // Green overlap bracket and red stall bracket placed cleanly below overlapTimeline axis (axisY = 322)
      if (st < 0.5 || st >= 1.5) {
        const ox1 = tl.X(5.5), ox2 = tl.X(7.2), oy = tl.axisY + 26;
        F.seg(ctx, ox1, oy, ox2, oy, K.ok, { width: 2.6 });
        F.tx(ctx, 'Overlapped compute + comm', (ox1 + ox2) / 2, oy + 14, { size: 11.5, color: K.ok, bold: true });
      }
      if (st < 0.5 || st >= 2.5) {
        const sx1 = tl.X(7.4), sx2 = tl.X(8.8), sy = tl.axisY + 26;
        F.seg(ctx, sx1, sy, sx2, sy, K.oom, { width: 2.6 });
        F.tx(ctx, 'Exposed stall', (sx1 + sx2) / 2, sy + 14, { size: 11.5, color: K.oom, bold: true });
      }

      // Bottom strip: schedule(wait=1, warmup=1, active=3) + verbatim local CPU profile summary
      const schedY = 400;
      F.panel(ctx, 34, schedY - 6, 892, 66, {
        color: st >= 3.5 ? K.hi : C.GREY_D,
        title: 'torch.profiler.schedule(wait=1, warmup=1, active=3)',
        titleColor: st >= 3.5 ? K.hi : C.GREY_A,
      });
      const schedBoxes = [
        { t: 'Step 0: wait', w: 112, col: C.GREY_C },
        { t: 'Step 1: warmup', w: 132, col: K.comm },
        { t: 'Steps 2–4: active (recorded)', w: 232, col: K.ok },
      ];
      let sx = 52;
      schedBoxes.forEach(b => {
        F.box(ctx, sx, schedY + 22, b.w, 28, b.t, b.col, { fillAlpha: 0.22, size: 11.5, bold: true });
        sx += b.w + 12;
      });
      F.tx(ctx, 'Local M3 Max CPU (active=2):', 596, schedY + 28, { size: 11, color: C.GREY_B, align: 'left' });
      F.tx(ctx, 'ProfilerStep* 643.9 µs · AdamW 246.9 µs', 596, schedY + 44, { size: 11, color: C.GREY_A, align: 'left', font: 'mono' });
    }, { st: 0 });

    const n = F.note(s, 'A profiler trace exposes asynchronous CPU launches, multi-stream overlap, and idle GPU gaps waiting on communication.');
    s.step('Complete PyTorch profiler trace anatomy across CPU threads, GPU compute stream 7, and NCCL stream 32.', t => { t.mark(); });
    s.step('The CPU thread launches kernels asynchronously ahead of GPU execution, keeping the GPU queue fed during forward.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'When CPU dispatch falls behind GPU execution, small gaps appear between kernels (CPU launch bound).');
      t.mark();
    });
    s.step('During backward, finished gradient buckets launch NCCL AllReduce on stream 32 in parallel with compute on stream 7.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      F.say(t, n, 'Overlapped communication (green window) is effectively free because compute keeps the SMs busy.');
      t.mark();
    });
    s.step('Once backward finishes, any remaining communication leaves GPU compute idle (red stall) before AdamW can start.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      F.say(t, n, 'Eliminating these exposed stalls through bucketing, ZeRO, and overlap math is the core theme of Chapters 2 to 6.');
      t.mark();
    });
    s.step('Always skip the noisy first step with schedule(wait=1, warmup=1, active=3) so traces capture steady-state execution.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'The playbook trace shows H100 CUDA/NCCL streams; our local smoke test verifies the same schedule API on Apple M3 Max CPU.');
      t.mark();
    });
    s.done();
  })();

  Companion.applyOnly();
})();
