/* Austin et al., How to Scale Your Model (Google DeepMind, 2025), Chapter 2: scenes.
 * Data: window.CH02 (assets/ch02-data.js, written by checks/ch02_checks.py).
 * Drawing helpers: assets/fig.js (window.ScaleFig).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = window.ScaleFig;
  const K = F.K;
  const D = window.CH02;
  if (!D) return;
  const {
    vec, seg, dot, tx, panel, box, fade, layer,
    facts, code, axes, polyline, roofline, torusMesh, ringCollective,
    lerp, clamp, W, G, R, Bt,
  } = F;

  const go = (t, L, k, dur = 0.85, extra) => t.to(L, Object.assign({ st: k }, extra || {}), { dur });
  const fx = (v, d = 1) => Number(v).toFixed(d);

  // ================================================================== Scene 1: TPU TensorCore Anatomy (Book Fig. 3)
  function sceneTpuAnatomy() {
    const s = new Scene('#s-tpu-anatomy');
    const v5e = D.hardware.tpu_v5e;
    const v5p = D.hardware.tpu_v5p;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Inside a TPU chip: Book Figure 3 TensorCore, megacore pairing, and host PCIe tray', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Steps 0..2: Book Fig. 3 single TensorCore + HBM anatomy
      fade(ctx, Bt(p, 0, 2), () => {
        // Outer TensorCore frame (left)
        panel(ctx, 48, 60, 408, 308, {
          color: C.GREY_B, title: 'TensorCore (compute engine + scratchpad)', titleColor: C.WHITE, fill: C.GREY_D, fillAlpha: 0.12,
        });
        // Scalar Unit + SMEM
        const hiCtrl = W(p, 0) + W(p, 1) * 0.4;
        box(ctx, 72, 98, 176, 62, 'Scalar Unit', K.axisZ, {
          sub: 'Dispatches VPU, MXU, DMA', size: 13.5, subSize: 11.5, bold: true, fillAlpha: 0.16 + 0.12 * hiCtrl,
        });
        box(ctx, 276, 98, 156, 62, 'SMEM', K.axisZ, {
          sub: 'Scalar scratchpad', size: 13.5, subSize: 11.5, bold: true, fillAlpha: 0.15,
        });
        vec(ctx, 248, 129, 274, 129, K.axisZ, { width: 1.8, head: 7 });

        // VPU + VMEM
        const hiVmem = W(p, 1) + W(p, 2) * 0.6;
        box(ctx, 72, 184, 176, 68, 'Vector Unit (VPU)', K.act, {
          sub: 'ReLU, add, reductions (fp32)', size: 13, subSize: 11, bold: true, fillAlpha: 0.22,
        });
        box(ctx, 276, 184, 156, 68, 'VMEM (128 MiB)', K.axisX, {
          sub: 'Scratchpad (~22× HBM)', size: 13, subSize: 10.5, bold: true, fillAlpha: 0.18 + 0.18 * hiVmem,
        });
        vec(ctx, 274, 218, 250, 218, K.axisX, { width: 2.2, head: 7 });
        vec(ctx, 160, 160, 160, 182, K.axisZ, { width: 1.6, head: 6 });

        // MXU
        const hiMxu = W(p, 1) + W(p, 2);
        box(ctx, 72, 276, 360, 72, 'Matrix Multiply Unit (MXU)', K.comp, {
          sub: '128×128 systolic array · 4 MXUs on v5e = 197 TFLOPs/s bf16',
          size: 14, subSize: 11.5, bold: true, fillAlpha: 0.18 + 0.16 * hiMxu,
        });
        vec(ctx, 160, 252, 160, 274, K.act, { width: 2, head: 7 });
        vec(ctx, 354, 252, 354, 274, K.axisX, { width: 2.2, head: 7 });

        // HBM block (right of TensorCore)
        box(ctx, 512, 60, 146, 308, 'HBM', K.weight, {
          sub: '16–96 GB/chip', size: 16, subSize: 11.5, bold: true, fillAlpha: 0.22,
        });
        tx(ctx, 'Weights, acts, opt', 585, 294, { size: 11, color: C.GREY_B });

        // Bidirectional HBM bandwidth link with animated packet pulse
        const uFlow = (p.st % 1);
        vec(ctx, 456, 206, 510, 206, K.comm, { width: 2.8, head: 8 });
        vec(ctx, 510, 232, 456, 232, K.act, { width: 2.8, head: 8 });
        tx(ctx, 'HBM', 483, 188, { size: 11.5, color: K.comm, bold: true });
        tx(ctx, '0.8–2.8', 483, 250, { size: 10.5, color: C.GREY_A, font: 'mono' });
        tx(ctx, 'TB/s', 483, 264, { size: 10.5, color: C.GREY_A, font: 'mono' });
        if (p.st >= 0.4) {
          const px = lerp(504, 462, clamp(uFlow));
          dot(ctx, px, 232, K.hi, 5);
        }

        // Right-hand facts panel (generous 254 px width)
        facts(ctx, 676, 60, 254, [
          ['bf16 / MXU', '49.2 TFLOPs/s', K.comp],
          ['v5e (4 MXUs)', '197 TFLOPs/s', K.comp],
          ['v5e int8 chip', '394 TOPs/s', K.axisY],
          ['v5e VMEM', '128 MiB', K.axisX],
          ['v5e HBM', '16 GB', K.weight],
          ['v5e HBM BW', '810 GB/s', K.comm],
        ], { title: 'TPU v5e key specs', h: 190, size: 11.5 });

        fade(ctx, G(p, 1), () => {
          panel(ctx, 676, 266, 254, 102, {
            color: K.comp, title: 'MXU cadence (p. 12)', titleColor: K.comp, fill: K.comp, fillAlpha: 0.08,
          });
          tx(ctx, 'bf16[8,128] @ bf16[128,128]', 803, 312, { size: 11, color: C.WHITE, font: 'mono' });
          tx(ctx, 'every 8 cycles = 32,768 FLOPs/cyc', 803, 334, { size: 11, color: K.comp, bold: true });
          tx(ctx, 'at 1.5 GHz per MXU', 803, 354, { size: 11, color: C.GREY_B });
        });
      });

      // Step 3: Megacore dual-TensorCore chip (TPU v4 / v5p) vs single-core (v5e / v6e)
      fade(ctx, Bt(p, 3, 3), () => {
        panel(ctx, 48, 62, 520, 308, {
          color: K.comp, title: 'Megacore chip: TPU v4p and v5p (2 TensorCores share HBM)', titleColor: K.comp,
        });
        [0, 1].forEach(cIdx => {
          const cx = 72 + cIdx * 246;
          panel(ctx, cx, 102, 224, 168, {
            color: C.GREY_B, title: `TensorCore ${cIdx}`, titleColor: C.WHITE, fill: C.GREY_D, fillAlpha: 0.12,
          });
          box(ctx, cx + 14, 134, 90, 38, 'Scalar', K.axisZ, { size: 12, bold: true });
          box(ctx, cx + 114, 134, 96, 38, 'SMEM', K.axisZ, { size: 12 });
          box(ctx, cx + 14, 180, 90, 38, 'VPU', K.act, { size: 12, bold: true });
          box(ctx, cx + 114, 180, 96, 38, 'VMEM', K.axisX, { size: 12, bold: true });
          box(ctx, cx + 14, 224, 196, 36, '4 MXUs (128×128)', K.comp, { size: 12, bold: true });
          vec(ctx, cx + 112, 270, cx + 112, 298, K.comm, { width: 2.6, head: 7 });
          vec(ctx, cx + 128, 298, cx + 128, 270, K.act, { width: 2.6, head: 7 });
        });
        box(ctx, 72, 302, 470, 52, 'Shared HBM (96 GB, 2.8 TB/s on TPU v5p)', K.weight, {
          sub: 'Presented to software as one logical megacore with 459 TFLOPs/s bf16', size: 13.5, subSize: 11.5, bold: true,
        });

        panel(ctx, 592, 62, 326, 308, {
          color: K.axisY, title: 'Core count by TPU generation', titleColor: K.axisY,
        });
        facts(ctx, 604, 106, 302, [
          ['TPU v3', '2 separate cores', C.GREY_A],
          ['TPU v4p', '2 cores (1 megacore)', K.comp],
          ['TPU v5p', '2 cores (1 megacore)', K.comp],
          ['TPU v5e', '1 core (inference)', K.axisX],
          ['TPU v6e', '1 core (256 MXU)', K.axisY],
        ], { h: 144, size: 11.5 });
        tx(ctx, 'Megacore hides inter-core splits', 755, 286, { size: 12.5, color: C.WHITE, bold: true });
        tx(ctx, 'behind shared HBM for training.', 755, 308, { size: 12.5, color: C.GREY_A });
        tx(ctx, 'Inference chips use 1 core/chip.', 755, 336, { size: 12, color: K.axisX });
      });

      // Step 4: 4-chip Tray + CPU Host over PCIe (book pp. 15-16)
      fade(ctx, G(p, 4), () => {
        panel(ctx, 48, 62, 540, 308, {
          color: K.axisZ, title: 'Host CPU connected to a 4-chip TPU tray over PCIe (book p. 16)', titleColor: K.axisZ,
        });
        box(ctx, 76, 158, 144, 116, 'Host CPU', K.axisZ, {
          sub: 'Data + Python/JAX', size: 14, subSize: 11, bold: true, fillAlpha: 0.25,
        });
        tx(ctx, '+ Host DRAM', 148, 256, { size: 11, color: C.GREY_B });
        vec(ctx, 220, 206, 318, 206, K.axisZ, { width: 3, head: 8 });
        vec(ctx, 318, 226, 220, 226, K.axisZ, { width: 3, head: 8 });
        tx(ctx, 'PCIe link', 269, 188, { size: 13, color: K.axisZ, bold: true });
        tx(ctx, '15–16 GB/s', 269, 246, { size: 11.5, color: K.comm, font: 'mono' });

        panel(ctx, 324, 106, 240, 222, {
          color: K.ici, title: 'TPU Tray (2×2 = 4 chips)', titleColor: K.ici, fill: K.ici, fillAlpha: 0.06,
        });
        [[0, 0], [1, 0], [0, 1], [1, 1]].forEach(([ix, iy], idx) => {
          box(ctx, 346 + ix * 104, 146 + iy * 84, 90, 68, `Chip ${idx}`, K.comp, {
            sub: '2 cores (v5p)', size: 12.5, subSize: 10.5, bold: true,
          });
        });

        facts(ctx, 608, 62, 310, [
          ['v4p / v5p host', '1 tray (4 chips)', K.comp],
          ['v5e / v6e host', '2 trays (8 chips)', K.axisX],
          ['v4/v5 PCIe BW', '15–16 GB/s', K.axisZ],
          ['v5p HBM / PCIe', `${fx(v5p.hbm_bw_bps / 1.5e10, 0)}× slower`, K.comm],
          ['v5e HBM / PCIe', `${fx(v5e.hbm_bw_bps / 1.5e10, 0)}× slower`, K.comm],
          ['v6e PCIe (fn. 9)', '32 GB/s (2.13× v5)', K.axisY],
        ], { title: 'Host PCIe bottleneck', h: 196, size: 11.5 });

        panel(ctx, 608, 274, 310, 96, {
          color: K.comm, title: 'Why offload is expensive', titleColor: K.comm, fill: K.comm, fillAlpha: 0.08,
        });
        tx(ctx, 'Host DRAM can store cold weights,', 763, 318, { size: 12.5, color: C.WHITE });
        tx(ctx, 'but PCIe is ~54× to 187× slower', 763, 340, { size: 12.5, color: K.comm, bold: true });
        tx(ctx, 'than chip HBM bandwidth.', 763, 358, { size: 12, color: C.GREY_B });
      });

      // Bottom summary banner across all steps
      panel(ctx, 48, 392, 864, 92, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'Mental model (Section 2.1, book pp. 12–16)', titleColor: K.hi,
      });
      const summaryText = p.st < 1
        ? 'A TPU is a matrix-multiply engine (TensorCore: MXU + VPU + VMEM + Scalar) wired to high-bandwidth memory (HBM).'
        : p.st < 2
        ? 'Data streams from HBM into programmer-managed VMEM scratchpad, then into the MXU (128×128 systolic array) or VPU.'
        : p.st < 3
        ? 'All four TPU v5e MXUs deliver 197 TFLOPs/s bf16 (394 TOPs/s int8); HBM transfers must keep the MXUs fed.'
        : p.st < 4
        ? 'TPU v4p and v5p pair two TensorCores sharing one HBM pool into a logical megacore; v5e and v6e use one core per chip.'
        : 'Trays of 4 chips attach to a host CPU over PCIe (~15–16 GB/s), roughly 50× to 190× slower than local HBM.';
      tx(ctx, summaryText, 480, 446, { size: 13.5, color: C.WHITE });
    }, { st: 0 });

    s.step('Book Figure 3 (p. 12) strips a TPU chip to two blocks: a <span class="c-n">TensorCore</span> (Scalar unit, VPU, VMEM, MXU) connected across the <span class="c-bad">HBM bandwidth bus</span> to tens of gigabytes of <span class="c-u">HBM</span>.', t => { t.mark(); });
    s.step('Every tensor must move from <span class="c-u">HBM</span> into on-chip <span class="c-t">VMEM</span> (128 MiB on TPU v5e) before the <span class="c-q">VPU</span> or <span class="c-n">MXU</span> can operate on it.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('At 1.5 GHz, one 128×128 <span class="c-n">MXU</span> executes bf16[8,128] @ bf16[128,128] every 8 cycles (49.2 TFLOPs/s); four MXUs give TPU v5e 197 TFLOPs/s bf16 and 394 TOPs/s int8.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Training chips (TPU v4p, v5p) pair two <span class="c-n">TensorCores</span> sharing one HBM pool into a single logical <b>megacore</b>; inference chips (v5e, v6e) place one TensorCore per chip.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Four chips sit on a tray linked to a <span class="c-e">host CPU over PCIe</span> (15–16 GB/s per chip on v4/v5), roughly two orders of magnitude slower than HBM.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: Pipelined HBM -> VMEM -> VREG -> VPU/MXU
  function scenePipelineStream() {
    const s = new Scene('#s-pipeline-stream');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Streaming and overlapping memory transfers with compute (book p. 14)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left hardware datapath diagram (4 tiers: HBM -> VMEM -> VREGs -> VPU/MXU)
      panel(ctx, 48, 62, 430, 412, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'On-chip data pipeline (book p. 14)', titleColor: C.WHITE,
      });
      const isMatmul = p.st >= 2.5, isVec = p.st >= 1.5 && !isMatmul;

      // Top compute units
      box(ctx, 76, 102, 168, 52, 'MXU (Systolic)', K.comp, {
        sub: isMatmul ? 'Active: X · W matmul' : isVec ? 'Idle during vec mul' : 'Waiting for tiles',
        size: 13, subSize: 11, bold: true, fillAlpha: isMatmul ? 0.34 : 0.09,
      });
      box(ctx, 276, 102, 174, 52, 'VPU (Vector)', K.act, {
        sub: isMatmul ? 'Idle or epilogue' : isVec ? 'Active: A * B elemwise' : 'Waiting for tiles',
        size: 13, subSize: 11, bold: true, fillAlpha: isVec ? 0.34 : 0.10,
      });

      // VREGs (top text, lower tile bay)
      panel(ctx, 118, 178, 288, 58, {
        color: K.hi, title: 'VREGs (32 × 8×128 vector registers)', titleColor: K.hi, titleSize: 11.5, fill: K.hi, fillAlpha: 0.10,
      });
      vec(ctx, 200, 178, 160, 154, isMatmul ? K.comp : C.GREY_C, { width: isMatmul ? 2.6 : 1.5, head: 7 });
      vec(ctx, 322, 178, 360, 154, isVec ? K.act : C.GREY_C, { width: isVec ? 2.6 : 1.5, head: 7 });

      // VMEM (top title, lower tile bay)
      panel(ctx, 88, 266, 348, 76, {
        color: K.axisX, title: 'VMEM Scratchpad (double-buffered tiles)', titleColor: K.axisX, titleSize: 12, fill: K.axisX, fillAlpha: 0.10,
      });
      vec(ctx, 232, 266, 232, 238, K.axisX, { width: 2.6, head: 7 });
      vec(ctx, 292, 238, 292, 266, K.axisY, { width: 2.2, head: 7 });

      // HBM (top title, lower tile bay)
      panel(ctx, 72, 372, 380, 84, {
        color: K.weight, title: 'HBM (Main Tensor Memory)', titleColor: K.weight, titleSize: 12.5, fill: K.weight, fillAlpha: 0.10,
      });
      tx(ctx, isMatmul ? 'Weights W reused across B tokens; activations X stream' : 'Input tensors A, B stream in; output C streams back', 262, 444, {
        size: 10.5, color: C.GREY_B,
      });
      vec(ctx, 232, 372, 232, 344, K.comm, { width: 2.8, head: 8 });
      vec(ctx, 292, 344, 292, 372, K.act, { width: 2.4, head: 8 });

      // Animated tiles: elementwise (st < 2.5), then overlapped matmul.
      if (!isMatmul) {
        const aY = p.st < 1 ? lerp(404, 306, R(p, 0.1, 1.0)) : lerp(306, 206, R(p, 1.1, 1.5));
        box(ctx, 134, aY, 36, 22, 'A0', K.comm, { size: 11, font: 'mono', bold: true, fillAlpha: 0.55 });
        box(ctx, 178, aY, 36, 22, 'B0', K.comp, { size: 11, font: 'mono', bold: true, fillAlpha: 0.55 });
        if (isVec) {
          const outY = lerp(206, 404, R(p, 1.55, 2.0)); // C0 rests back in HBM, the end of the caption's path
          box(ctx, 336, outY, 38, 22, 'C0', K.act, { size: 11, font: 'mono', bold: true, fillAlpha: 0.55 });
        }
      } else {
        // Double-buffered matmul: W_{k} & X_{k+1} sit cleanly in VMEM bay; X_{k} sits in VREG bay
        box(ctx, 118, 306, 52, 22, 'W_{k}', K.weight, { size: 11, bold: true, fillAlpha: 0.55 });
        box(ctx, 182, 306, 56, 22, 'X_{k+1}', K.act, { size: 11, bold: true, fillAlpha: 0.55 });
        box(ctx, 236, 206, 52, 22, 'X_{k}', K.hi, { size: 11, bold: true, fillAlpha: 0.65 });
        box(ctx, 336, 404, 56, 22, 'W_{k+2}', K.weight, { size: 10.5, bold: true, fillAlpha: 0.35 });
      }

      // Right side: Execution Gantt timelines comparing Elementwise (BW-bound) vs Pipelined Matmul (Compute-bound)
      panel(ctx, 504, 62, 412, 194, {
        color: K.comm, title: 'Elementwise VPU op: HBM bandwidth-bound', titleColor: K.comm,
      });
      tx(ctx, 'HBM DMA', 518, 118, { size: 11.5, color: K.comm, align: 'left', bold: true });
      tx(ctx, 'VPU math', 518, 166, { size: 11.5, color: K.act, align: 'left', bold: true });
      const nSlots = 4;
      const bwW = 74, vpuW = 14;
      for (let k = 0; k < nSlots; k++) {
        const vis = clamp(p.st * 2 - k); // two tiles after step 2, all four after step 3
        fade(ctx, vis, () => {
          const bx = 584 + k * (bwW + 4);
          box(ctx, bx, 102, bwW, 30, `DMA ${k}`, K.comm, { size: 11.5, font: 'mono', bold: true, fillAlpha: 0.35 });
          box(ctx, bx + bwW - vpuW, 150, vpuW, 30, '', K.act, { fillAlpha: 0.5 });
        });
      }
      tx(ctx, 'VPU sits idle > 80% waiting on HBM tiles (I < 1 FLOP/byte)', 710, 216, { size: 12, color: K.comm, bold: true });
      tx(ctx, 'DMA stream dictates total runtime', 710, 238, { size: 11.5, color: C.GREY_B });

      fade(ctx, G(p, 3), () => {
        panel(ctx, 504, 276, 412, 198, {
          color: K.comp, title: 'Pipelined MXU matmul: compute-bound overlap', titleColor: K.comp,
        });
        tx(ctx, 'HBM DMA', 518, 332, { size: 11.5, color: K.axisX, align: 'left', bold: true });
        tx(ctx, 'MXU math', 518, 380, { size: 11.5, color: K.comp, align: 'left', bold: true });
        const mxuW = 64, dmaW = 40; // Load k+1 ends as MXU k ends; no product starts before its load is done
        for (let k = 0; k < 4; k++) {
          const vis = clamp((p.st - 2) * 2 - k);
          fade(ctx, vis, () => {
            const dx = 584 + k * (mxuW + 4);
            box(ctx, dx, 316, dmaW, 30, `Load ${k}`, K.axisX, { size: 9.5, font: 'mono', bold: true, fillAlpha: 0.32 });
            box(ctx, dx + dmaW + 4, 364, mxuW, 30, `MXU ${k}`, K.comp, { size: 11.5, font: 'mono', bold: true, fillAlpha: 0.38 });
          });
        }
        tx(ctx, 'Each weight tile W_{k} is reused across B tokens', 710, 428, { size: 12, color: K.comp, bold: true });
        tx(ctx, 'Next HBM load hides completely behind active MXU work', 710, 450, { size: 11.5, color: C.GREY_B });
      });

    }, { st: 0 });

    s.step('Every TPU operation begins with tensors in <span class="c-u">HBM</span> (bottom). Neither the <span class="c-q">VPU</span> nor the <span class="c-n">MXU</span> can read HBM directly.', t => { t.mark(); });
    s.step('DMA engines stream contiguous chunks from <span class="c-u">HBM</span> into <span class="c-t">VMEM</span> while the VPU or MXU prepares the next cycle (book p. 14).', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('For an elementwise product, tiles move <span class="c-t">VMEM</span> → <span class="c-a">VREGs</span> → <span class="c-q">VPU</span> → <span class="c-t">VMEM</span> → <span class="c-u">HBM</span>. Low arithmetic intensity leaves the VPU starved behind HBM DMA.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('For matrix multiplication, the compiler double-buffers <span class="c-t">VMEM</span>: while the <span class="c-n">MXU</span> reuses tile <i>W</i><sub>k</sub> across many activation rows, DMA prefetches tile <i>k</i>+1.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Once per-tile MXU work exceeds HBM DMA time, memory transfers hide completely behind compute and throughput locks onto the <span class="c-n">MXU ceiling</span>.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: VMEM vs HBM vs PCIe Roofline (Book p. 15)
  function sceneVmemRoofline() {
    const s = new Scene('#s-vmem-roofline');
    const v5e = D.hardware.tpu_v5e;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'TPU v5e memory rooflines: VMEM (22× HBM), HBM, and host PCIe (book pp. 15–16)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const curves = [
        {
          bw: v5e.hbm_bw_bps, peak: v5e.bf16_flops, color: K.act,
          ridgeLabel: `HBM ridge ${fx(v5e.bf16_hbm_ridge, 0)}`, ridgeColor: K.act, ridgeDy: 14, ridgeDx: 8, ridgeAlign: 'left',
          u: 1,
        },
        {
          bw: v5e.vmem_bw_est_bps, peak: v5e.bf16_flops, color: K.axisX,
          ridgeLabel: `VMEM ridge ${fx(v5e.bf16_vmem_ridge, 1)}`, ridgeColor: K.axisX, ridgeDy: 14, ridgeDx: -8, ridgeAlign: 'right',
          u: R(p, 0.2, 1.0),
        },
        {
          bw: v5e.pcie_bps, peak: v5e.bf16_flops, color: K.axisZ, dash: [6, 4],
          ridgeLabel: 'PCIe ridge 13.1k', ridgeColor: K.axisZ, ridgeDy: 14, ridgeDx: -8, ridgeAlign: 'right',
          u: R(p, 1.2, 2.0),
        },
      ];

      // Operating point: small batch B = 32 matmul (I = 32 FLOPs/byte)
      // Under HBM it achieves 32 * 8.1e11 = 2.59e13 FLOPs/s (13.2% peak);
      // staged in VMEM it hits full 1.97e14 FLOPs/s (100% peak).
      const pts = [
        {
          I: 32, y: 32 * v5e.hbm_bw_bps, color: K.comm,
          label: 'B=32, HBM 13%', dx: 8, dy: 16, align: 'left', u: 1,
        },
        {
          I: 32, y: v5e.bf16_flops, color: K.comp,
          label: 'B=32 in VMEM (100% MXU)', dx: 6, dy: -36, align: 'center', u: R(p, 0.5, 1.0),
        },
        {
          I: 32, y: 32 * v5e.pcie_bps, color: K.axisZ,
          label: 'B=32, PCIe 0.24%', dx: 6, dy: 12, align: 'left', u: R(p, 1.5, 2.0),
        },
      ];

      const rf = roofline(ctx, {
        x: 90, y: 66, w: 600, h: 356,
        xr: [1, 3e4], yr: [1e11, 1.5e15], // > 7.5x v5e peak (1.97e14) for clean vertical spacing
        xt: [1, 10, 100, 1000, 1e4],
        yt: [1e11, 1e12, 1e13, 1e14, 1e15],
        curves, points: pts, regionLabels: false, shade: true,
      });

      // Custom offset curve labels well clear of diagonal roofs and dots
      tx(ctx, 'HBM (810 GB/s)', rf.P.X(1.6), rf.P.Y(1.3e12) + 18, { size: 11.5, color: K.act, align: 'left', bold: true });
      fade(ctx, R(p, 0.5, 1.0), () => {
        tx(ctx, 'VMEM (~17.8 TB/s)', rf.P.X(1.6), rf.P.Y(2.59e13) + 14, { size: 11.5, color: K.axisX, align: 'left', bold: true });
      });
      fade(ctx, R(p, 1.5, 2.0), () => {
        tx(ctx, 'PCIe (15 GB/s)', rf.P.X(1100), rf.P.Y(1.65e13) + 20, { size: 11.5, color: K.axisZ, align: 'left', bold: true });
      });

      // Right-hand facts card (widened to 226 px so every key/value pair has >= 40 px gap)
      facts(ctx, 706, 66, 226, [
        ['Peak bf16', '197 TFLOPs/s', K.comp],
        ['VMEM cap', '128 MiB', K.axisX],
        ['VMEM BW', '~17.8 TB/s', K.axisX],
        ['VMEM ridge', `${fx(v5e.bf16_vmem_ridge, 1)} FLOP/B`, K.axisX],
        ['HBM cap', '16 GB', K.act],
        ['HBM BW', '810 GB/s', K.act],
        ['HBM ridge', `${fx(v5e.bf16_hbm_ridge, 1)} FLOP/B`, K.act],
        ['PCIe BW', '15 GB/s', K.axisZ],
        ['PCIe ridge', '13,133 FLOP/B', K.axisZ],
      ], { title: 'TPU v5e tier limits', h: 246, size: 11.5 });

      fade(ctx, G(p, 3), () => {
        panel(ctx, 706, 326, 226, 96, {
          color: K.axisX, title: 'VMEM prefetching (fn. 3)', titleColor: K.axisX, fill: K.axisX, fillAlpha: 0.08,
        });
        tx(ctx, 'If one layer fits in 128 MiB,', 819, 372, { size: 11.5, color: C.WHITE });
        tx(ctx, 'prefetch MLP weights during', 819, 390, { size: 11.5, color: C.GREY_A });
        tx(ctx, 'attention to hide HBM cost.', 819, 408, { size: 11.5, color: K.axisX, bold: true });
      });

      tx(ctx, 'All three curves share the same 197 TFLOPs/s MXU ceiling; faster memory shifts the knee leftward.', 480, 488, {
        size: 13, color: C.YELLOW_D,
      });
    }, { st: 0 });

    s.step('Loading a small-batch <i>B</i> = 32 bfloat16 matmul from <span class="c-q">TPU v5e HBM</span> (810 GB/s, ridge 243.2) traps the MXU at 13.2% utilization.', t => { t.mark(); });
    s.step('Staging the weights inside on-chip <span class="c-t">VMEM</span> (~22× HBM bandwidth, ~17.8 TB/s) drops the ridge from 243.2 down to 11.1 FLOPs/byte, saturating 100% of MXU compute at <i>B</i> = 32.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Streaming weights from host DRAM over <span class="c-e">PCIe</span> (15 GB/s) pushes the TPU v5e ridge all the way out to 13,133 FLOPs/byte, starving the chip at 0.24% peak.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('VMEM is small (128 MiB on v5e), so compilers use <b>VMEM prefetching</b> (p. 15 fn. 3) to load upcoming layer weights asynchronously while earlier ops run.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: 2D Mesh, 2D Torus, 3D OCS Torus, Twisted Torus
  function sceneTorusTopology() {
    const s = new Scene('#s-torus-topology');
    const t4m = D.topology['4x4_mesh'];
    const t4t = D.topology['4x4_torus'];
    const t4w = D.topology['4x4_twisted'];
    const t3m = D.topology['4x4x4_mesh'];
    const t3t = D.topology['4x4x4_torus'];
    const t3w = D.topology['4x4x4_twisted'];

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'TPU Inter-Chip Interconnect (ICI): 2D mesh, 2D torus, twisted torus, and 3D OCS cubes', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Steps 0..2: 4x4 2D mesh -> 2D torus -> 2D twisted torus
      fade(ctx, Bt(p, 0, 2), () => {
        const hasWrap = p.st >= 0.8;
        const isTwist = p.st >= 1.8;
        const activeLinks = !hasWrap
          ? [
              { a: [0, 0], b: [1, 0], color: K.hi, width: 3 },
              { a: [1, 0], b: [2, 0], color: K.hi, width: 3 },
              { a: [2, 0], b: [3, 0], color: K.hi, width: 3 },
              { a: [3, 0], b: [3, 1], color: K.hi, width: 3 },
              { a: [3, 1], b: [3, 2], color: K.hi, width: 3 },
              { a: [3, 2], b: [3, 3], color: K.hi, width: 3 },
            ]
          : !isTwist
          ? [
              { a: [0, 0], b: [3, 0], color: K.comp, width: 3, wrap: true, bend: -32 },
              { a: [3, 0], b: [3, 3], color: K.comp, width: 3, wrap: true, bend: -32 },
            ]
          : [
              // Twisted torus: (0,0) wraps along X directly to (3,2) then 1 hop to (3,3) = 2 hops; max diam drops to 3.
              ...[0, 1, 2, 3].map(iy => ({ a: [0, iy], b: [3, (iy + 2) % 4], color: K.axisY, width: 1.8, dash: [4, 4], wrap: true, bend: iy < 2 ? -36 : 36 })),
              { a: [0, 0], b: [3, 2], color: K.axisY, width: 3, wrap: true, bend: -36 },
              { a: [3, 2], b: [3, 3], color: K.axisY, width: 3 },
            ];

        torusMesh(ctx, {
          x: 162, y: 120, nx: 4, ny: 4, nz: 1, dx: 82, dy: 68, chipW: 48, chipH: 34,
          wrapX: hasWrap && !isTwist, wrapY: hasWrap,
          wrapColor: K.axisX,
          chipLabel: (ix, iy) => `${ix},${iy}`,
          chipColor: (ix, iy) => {
            if (ix === 0 && iy === 0) return K.hi;
            if (ix === 3 && iy === 3) return K.comp;
            return K.act;
          },
          activeLinks,
          axisLabels: ['X', 'Y'],
        });

        const curM = !hasWrap ? t4m : (!isTwist ? t4t : t4w);
        const modeTitle = !hasWrap
          ? '4×4 Open Mesh (no wraparound)'
          : (!isTwist ? '4×4 2D Torus (wraparound active)' : '4×4 Twisted Torus (Mobius shift)');
        facts(ctx, 514, 78, 396, [
          ['Topology', modeTitle, !hasWrap ? K.comm : (isTwist ? K.axisY : K.comp)],
          ['Corner degree (ports)', `${curM.degree_min} to ${curM.degree_max} ICI links`, !hasWrap ? K.comm : K.comp],
          ['Max hops (diameter)', `${curM.diameter} hops`, !hasWrap ? K.comm : K.comp],
          ['Avg shortest distance', `${fx(curM.avg_hops, 3)} hops (BFS exact)`, K.hi],
          ['Bisection X links', `${curM.bisection_links_x} links`, hasWrap ? K.comp : K.comm],
        ], { title: 'Exact graph metrics (checks/ch02_checks.py)', h: 170, size: 12.5 });

        panel(ctx, 514, 266, 396, 152, {
          color: C.GREY_D, titleColor: C.GREY_A, title: '4×4 comparison across topologies', titleColor: C.WHITE,
        });
        const rows3 = [
          ['Open mesh (v5e 4×4 slice)', `diam ${t4m.diameter}, avg ${fx(t4m.avg_hops, 3)}`, K.comm],
          ['Standard 2D torus', `diam ${t4t.diameter}, avg ${fx(t4t.avg_hops, 3)}`, K.comp],
          ['Twisted 2D torus (shift 2)', `diam ${t4w.diameter}, avg ${fx(t4w.avg_hops, 3)}`, K.axisY],
        ];
        rows3.forEach((r, idx) => {
          const yy = 314 + idx * 32;
          tx(ctx, r[0], 532, yy, { size: 12.5, color: C.GREY_A, align: 'left' });
          tx(ctx, r[1], 894, yy, { size: 12.5, color: r[2], font: 'mono', align: 'right', bold: true });
        });
      });

      // Steps 3..4: 3D 4x4x4 cube + Optical Circuit Switch (OCS) reconfigurable superpod
      fade(ctx, G(p, 3), () => {
        const showWrap3d = true; // without the wrap links only the 8 inner chips have 6 neighbours
        torusMesh(ctx, {
          x: 102, y: 196, nx: 4, ny: 4, nz: 4, dx: 58, dy: 48, dzx: 30, dzy: -22,
          chipW: 30, chipH: 22,
          wrapX: showWrap3d, wrapY: showWrap3d, wrapZ: showWrap3d,
          wrapColor: K.axisZ,
          chipLabel: () => '',
          chipColor: (ix, iy, iz) => (iz === 0 ? K.comp : (iz === 1 ? K.axisX : (iz === 2 ? K.act : K.axisZ))),
          axisLabels: ['X', 'Y', 'Z'],
        });

        facts(ctx, 518, 72, 394, [
          ['Building block rack', '4×4×4 = 64 chips', K.comp],
          ['Neighbors per chip', '6 ICI links (3D)', K.ici],
          ['4×4×4 mesh diam/avg', `${t3m.diameter} hops / ${fx(t3m.avg_hops, 3)}`, K.comm],
          ['4×4×4 torus diam/avg', `${t3t.diameter} hops / ${fx(t3t.avg_hops, 3)}`, K.comp],
          ['4×4×4 twisted diam/avg', `${t3w.diameter} hops / ${fx(t3w.avg_hops, 3)}`, K.axisY],
          ['TPU v4p max pod', '16×16×16 = 4,096 chips', K.act],
          ['TPU v5p max pod', '16×20×28 = 8,960 chips', K.hi],
        ], { title: '3D OCS Torus Pods (v4p, v5p)', h: 212, size: 12 });

        fade(ctx, G(p, 4), () => {
          panel(ctx, 518, 300, 394, 138, {
            color: K.axisZ, title: 'Wraparound eligibility rules (p. 17 fn. 6)', titleColor: K.axisZ, fill: K.axisZ, fillAlpha: 0.08,
          });
          tx(ctx, '3D OCS pods (v4p, v5p): wraparound active only on', 715, 344, { size: 12, color: C.WHITE, bold: true });
          tx(ctx, 'multiples of 4×4×4 cubes (e.g. 4×4×4, 4×4×8).', 715, 366, { size: 12, color: K.comp });
          tx(ctx, 'Smaller slices (2×2×4) lose optical wrap -> 2× slower.', 715, 390, { size: 11.5, color: K.comm });
          tx(ctx, '2D v5e/v6e: axis wraps only when dim = 16 (e.g. 8×16).', 715, 414, { size: 11.5, color: K.axisX });
        });
      });

      tx(ctx, 'Direct nearest-neighbor ICI links bypass host CPUs and scale to 8,960 chips with constant per-chip wiring.', 480, 492, {
        size: 13, color: C.YELLOW_D,
      });
    }, { st: 0 });

    s.step('On a 4×4 <span class="c-bad">open mesh</span> (such as a small TPU v5e slice with dims &lt; 16), corner chips have only 2 ICI ports and corner-to-corner traffic takes 6 hops (average distance 2.667 hops).', t => { t.mark(); });
    s.step('Closing the boundary into a <span class="c-n">2D torus</span> gives every chip 4 ICI ports, doubles bisection bandwidth, cuts maximum distance from 6 to 4 hops, and drops average distance to 2.133 hops.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('A <span class="c-r">twisted torus</span> (book p. 16) offsets the wraparound like a Mobius strip, cutting 4×4 diameter further to 3 hops and average distance to 2.000 hops (16×16 drops from 16 to 12 max hops).', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Training superpods (TPU v4p, v5p) add a third axis. Once <span class="c-e">Optical Circuit Switches (OCS)</span> close the outer faces of a 4×4×4 (64-chip) rack (dashed arcs), every chip links to 6 neighbors.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Wraparound requires full 4×4×4 cube multiples on v4p/v5p, or a full length-16 axis on v5e/v6e (p. 17 fn. 6); sub-cube slices lose wraparound and roughly double collective time.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Bandwidth Hierarchy & Multi-Slice DCN
  function sceneBwHierarchy() {
    const s = new Scene('#s-bw-hierarchy');
    const v5p = D.hardware.tpu_v5p;
    const v5e = D.hardware.tpu_v5e;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'TPU communication hierarchy: four orders of magnitude from VMEM to DCN (book pp. 18–19)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left log-scale horizontal bar chart (TPU v5p rates per chip, GB/s)
      const bars = [
        { name: 'VMEM (~22× HBM)', val: v5p.vmem_bw_est_bps / 1e9, col: K.axisX, show: 0 },
        { name: 'HBM (per chip)', val: v5p.hbm_bw_bps / 1e9, col: K.act, show: 0 },
        { name: 'ICI bidi (1 axis)', val: v5p.ici_bidi_bps / 1e9, col: K.ici, show: 1 },
        { name: 'ICI 1-way (1 link)', val: v5p.ici_1way_bps / 1e9, col: K.axisY, show: 1 },
        { name: 'PCIe (host <-> chip)', val: 15.0, col: K.axisZ, show: 2 },
        { name: 'DCN (25 GB/s / 4 chips)', val: v5p.dcn_per_chip_bps / 1e9, col: K.comm, show: 3 },
      ];

      panel(ctx, 46, 62, 514, 344, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'TPU v5p bandwidth per chip (log10 GB/s)', titleColor: C.WHITE,
      });
      const x0 = 216, maxW = 310;
      const logMin = Math.log10(1), logMax = Math.log10(1e5);
      const bx = v => x0 + ((Math.log10(v) - logMin) / (logMax - logMin)) * maxW;

      [1, 10, 100, 1000, 1e4, 1e5].forEach(tick => {
        const txp = bx(tick);
        seg(ctx, txp, 102, txp, 370, '#1c202b', { width: 1 });
        const lbl = tick >= 1000 ? `${tick / 1000}T` : `${tick}G`;
        tx(ctx, lbl, txp, 386, { size: 11, color: C.GREY_C, font: 'mono' });
      });

      bars.forEach((b, idx) => {
        const u = clamp(p.st - b.show + 1);
        const yy = 114 + idx * 44;
        fade(ctx, u, () => {
          tx(ctx, b.name, x0 - 10, yy + 13, { size: 12, color: C.GREY_A, align: 'right', bold: true });
          const w = Math.max(4, (bx(b.val) - x0) * u);
          box(ctx, x0, yy, w, 26, '', b.col, { fillAlpha: 0.35, radius: 4 });
          const valLbl = b.val >= 1000 ? `${fx(b.val / 1000, 1)} TB/s` : `${fx(b.val, 1)} GB/s`;
          tx(ctx, valLbl, x0 + w > 475 ? x0 + w - 8 : x0 + w + 8, yy + 13, {
            size: 11.5, color: b.col, font: 'mono', align: x0 + w > 475 ? 'right' : 'left', bold: true,
          });
        });
      });

      // Right side: Multi-slice physical schematic (Slice 0 --DCN--> Slice 1)
      panel(ctx, 578, 56, 340, 204, {
        color: K.comm, title: 'Multi-slice training: ICI inside, DCN across', titleColor: K.comm,
      });
      // Slice 0
      panel(ctx, 594, 92, 126, 108, { color: K.ici, title: 'Slice 0 (ICI)', titleColor: K.ici, fill: K.ici, fillAlpha: 0.08 });
      [[0, 0], [1, 0], [0, 1], [1, 1]].forEach(([ix, iy]) => {
        box(ctx, 610 + ix * 50, 122 + iy * 36, 40, 26, 'TPU', K.comp, { size: 10.5, font: 'mono' });
      });
      box(ctx, 612, 210, 90, 32, 'Host 0', K.axisZ, { size: 11.5, bold: true });
      vec(ctx, 657, 210, 657, 202, K.axisZ, { width: 2, head: 5 });

      // Slice 1
      panel(ctx, 776, 92, 126, 108, { color: K.ici, title: 'Slice 1 (ICI)', titleColor: K.ici, fill: K.ici, fillAlpha: 0.08 });
      [[0, 0], [1, 0], [0, 1], [1, 1]].forEach(([ix, iy]) => {
        box(ctx, 792 + ix * 50, 122 + iy * 36, 40, 26, 'TPU', K.act, { size: 10.5, font: 'mono' });
      });
      box(ctx, 794, 210, 90, 32, 'Host 1', K.axisZ, { size: 11.5, bold: true });
      vec(ctx, 839, 210, 839, 202, K.axisZ, { width: 2, head: 5 });

      // DCN link between hosts
      fade(ctx, G(p, 3), () => {
        vec(ctx, 702, 226, 792, 226, K.comm, { width: 2.8, head: 7, dash: [5, 3] });
        tx(ctx, 'DCN', 748, 213, { size: 11.5, color: K.comm, bold: true });
        tx(ctx, '25 GB/s/host', 748, 242, { size: 10.5, color: K.comm, font: 'mono' });
      });

      // Bottleneck ratios card (bottom right, 18 px clear above y=422 bottom banner)
      facts(ctx, 578, 272, 340, [
        ['v5p HBM / ICI 1-way', `${fx(v5p.hbm_to_ici_1way_ratio, 1)}× (p. 18 ~25×)`, K.ici],
        ['v5e HBM / ICI 1-way', `${fx(v5e.hbm_to_ici_1way_ratio, 1)}×`, K.ici],
        ['v5p ICI bidi / DCN/chip', `${fx(v5p.ici_bidi_bps / v5p.dcn_per_chip_bps, 1)}×`, K.comm],
        ['v5e DCN per chip', '3.125 GB/s/chip', K.comm],
      ], { title: 'Key bandwidth ratios', h: 132, size: 11.5 });

      fade(ctx, G(p, 4), () => {
        panel(ctx, 46, 422, 872, 62, {
          color: K.axisY, fill: K.axisY, fillAlpha: 0.08,
        });
        tx(ctx, 'Core takeaway (Section 2.3): traffic across each channel must shrink in proportion to its bandwidth.', 480, 446, {
          size: 13.5, color: C.WHITE, bold: true,
        });
        tx(ctx, 'Tensor parallelism stays inside ICI; data parallelism (one gradient sync per step) crosses DCN.', 480, 468, {
          size: 12.5, color: K.axisY,
        });
      });
    }, { st: 0 });

    s.step('Inside a TPU v5p chip, <span class="c-t">VMEM</span> (~61.6 TB/s estimated at 22× HBM) and <span class="c-q">HBM</span> (2.8 TB/s) feed the TensorCore at terabytes per second.', t => { t.mark(); });
    s.step('Crossing between chips over <span class="c-h">ICI</span> drops bandwidth by 31.1× on v5p (2.8 TB/s vs 90 GB/s 1-way, 180 GB/s bidirectional per axis; book p. 18 rounds 2.5 TB/s to ~25×).', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Leaving the TPU tray to host DRAM over <span class="c-e">PCIe</span> drops another order of magnitude to ~15 GB/s per chip (32 GB/s on TPU v6e).', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Connecting separate ICI slices across pods uses <span class="c-bad">DCN</span> at 25 GB/s per host (6.25 GB/s per v5p chip, 3.125 GB/s per v5e chip), nearly 29× slower than v5p bidirectional ICI.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Section 2.3 design rule: match every communication volume to its channel speed, placing frequent activation sharding on <span class="c-h">ICI</span> and coarse synchronization on <span class="c-bad">DCN</span>.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: Five TPU Generations Compared (Book p. 19)
  function sceneTpuGenerations() {
    const s = new Scene('#s-tpu-generations');
    const keys = ['tpu_v3', 'tpu_v4p', 'tpu_v5e', 'tpu_v5p', 'tpu_v6e'];
    const cols = [C.GREY_B, K.act, K.axisX, K.comp, K.axisY];

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Five TPU generations compared: single-chip rooflines and full-pod capacity (book p. 19)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left: Roofline comparing all 5 TPU generations (steps 0..1) or Pod Scale bars (steps 2..3)
      fade(ctx, Bt(p, 0, 1), () => {
        const showInt8 = p.st >= 0.7;
        const curves = keys.map((k, idx) => {
          const hw = D.hardware[k];
          const peak = showInt8 ? hw.int8_ops : hw.bf16_flops;
          return {
            bw: hw.hbm_bw_bps, peak, color: cols[idx],
            width: k === 'tpu_v6e' || k === 'tpu_v5p' ? 2.8 : 2.1,
            u: 1,
          };
        });
        roofline(ctx, {
          x: 84, y: 70, w: 540, h: 344,
          xr: [5, 3000], yr: [5e12, 8e15], // > 4x v6e int8 (1.84e15)
          xt: [10, 50, 200, 575, 2000],
          yt: [1e13, 1e14, 1e15],
          ylab: showInt8 ? 'Achievable int8 OPs/s' : 'Achievable bf16 FLOPs/s',
          curves, regionLabels: false, shade: false,
        });
        // Clean right-side legend labels aligned beside each ceiling without overlap
        const lblPos = [
          { k: 'tpu_v6e', y: 120 },
          { k: 'tpu_v5p', y: 156 },
          { k: 'tpu_v4p', y: 192 },
          { k: 'tpu_v5e', y: 228 },
          { k: 'tpu_v3', y: 264 },
        ];
        lblPos.forEach((lp) => {
          const idx = keys.indexOf(lp.k);
          const hw = D.hardware[lp.k];
          const pk = showInt8 ? hw.int8_ops : hw.bf16_flops;
          const rg = showInt8 ? hw.int8_hbm_ridge : hw.bf16_hbm_ridge;
          box(ctx, 642, lp.y - 14, 286, 30, '', cols[idx], { fillAlpha: 0.14, radius: 5 });
          tx(ctx, hw.name, 654, lp.y + 1, { size: 12.5, color: cols[idx], align: 'left', bold: true });
          tx(ctx, `${fx(pk / 1e12, 0)} T · ridge ${fx(rg, 0)}`, 918, lp.y + 1, {
            size: 11.5, color: C.WHITE, font: 'mono', align: 'right',
          });
        });
        panel(ctx, 642, 302, 286, 112, {
          color: K.axisY, title: showInt8 ? 'int8 doubles v5/v6e peak' : 'bf16 ridge varies 3.7×', titleColor: K.axisY,
        });
        tx(ctx, showInt8 ? 'v5e, v5p, v6e double int8 OPs/s' : 'v5p HBM (2.8 TB/s) gives lowest', 785, 348, { size: 12, color: C.WHITE });
        tx(ctx, showInt8 ? 'over bf16 (v3, v4p stay 1×).' : 'modern ridge (164); v6e reaches 575', 785, 370, { size: 12, color: C.GREY_A });
        tx(ctx, showInt8 ? 'VPU ops still run in fp32 (p. 18).' : 'due to its 256×256 MXU.', 785, 392, { size: 12, color: K.axisY, bold: true });
      });

      // Steps 2..3: Per-chip HBM capacity and ICI bandwidth across the five TPU generations (book p. 19)
      fade(ctx, G(p, 2), () => {
        panel(ctx, 48, 66, 424, 354, {
          color: K.weight, title: 'Per-chip HBM capacity & bandwidth (book p. 19)', titleColor: K.weight,
        });
        keys.forEach((k, idx) => {
          const hw = D.hardware[k];
          const yy = 114 + idx * 58;
          // Left: HBM capacity bar (max 96 GB)
          const hFrac = clamp(hw.hbm_gb / 100.0);
          tx(ctx, hw.name, 62, yy + 14, { size: 12, color: cols[idx], align: 'left', bold: true });
          box(ctx, 146, yy, Math.max(18, hFrac * 186 * R(p, 1.4, 2.0)), 28, '', cols[idx], { fillAlpha: 0.36, radius: 4 });
          tx(ctx, `${fx(hw.hbm_gb, 0)} GB · ${fx(hw.hbm_bw_bps / 1e12, 2)} TB/s`, 458, yy + 14, {
            size: 11.5, color: C.WHITE, font: 'mono', align: 'right', bold: true,
          });
        });
        // Step 3: ICI per axis, beside the HBM panel
        fade(ctx, G(p, 3), () => {
          panel(ctx, 492, 66, 424, 354, {
            color: K.ici, title: 'Per-axis ICI bidirectional bandwidth & ridge', titleColor: K.ici,
          });
          keys.forEach((k, idx) => {
            const hw = D.hardware[k];
            const yy = 114 + idx * 58;
            // Right: ICI bidirectional BW bar (max 200 GB/s)
            const iFrac = clamp((hw.ici_bidi_bps / 1e9) / 210.0);
            tx(ctx, hw.pod_shape.join('×'), 506, yy + 14, { size: 11.5, color: cols[idx], font: 'mono', align: 'left', bold: true });
            box(ctx, 588, yy, Math.max(18, iFrac * 164 * R(p, 2.2, 3.0)), 28, '', cols[idx], { fillAlpha: 0.36, radius: 4 });
            tx(ctx, `${fx(hw.ici_bidi_bps / 1e9, 0)} GB/s · r=${fx(hw.bf16_ici_bidi_ridge, 0)}`, 904, yy + 14, {
              size: 11.5, color: C.WHITE, font: 'mono', align: 'right', bold: true,
            });
          });
          tx(ctx, 'ICI bidi ridge C / W_{bidi} grows from 700 (v3) to 5,111 (v6e), demanding heavier compute per ICI byte.', 480, 444, {
            size: 12.5, color: K.ici, bold: true,
          });
        });
      });

      tx(ctx, 'Training pods (v4p, v5p) scale to 3D superpods; inference pods (v5e, v6e) stay compact 16×16 2D toruses.', 480, 492, {
        size: 13, color: C.YELLOW_D,
      });
    }, { st: 0 });

    s.step('Single-chip bfloat16 rooflines across all five TPU generations (book p. 19): peak throughput rises 6.6× from TPU v3 (140 TFLOPs/s) to <span class="c-r">TPU v6e</span> (920 TFLOPs/s).', t => { t.mark(); });
    s.step('Switching to <code>int8</code> doubles MXU throughput on v5e, v5p, and v6e (reaching 1.84 PetaOPs/s on v6e), while v3 and v4p stay at 1× and VPU ops remain fp32.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Per-chip <span class="c-u">HBM</span> capacity peaks at 96 GB and 2.80 TB/s on TPU v5p (3× v4p and 6× v5e capacity), while inference chips trade HBM size for compact 16×16 2D pods.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Per-axis bidirectional <span class="c-h">ICI</span> reaches 180 GB/s on v5p and v6e, yet rising MXU compute pushes the ICI bidirectional ridge from 700 (v3) to 5,111 FLOPs/byte (v6e).', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: Ring Collectives (Wraparound vs Open Mesh)
  function sceneRingCollectives() {
    const s = new Scene('#s-ring-collectives');
    const ag = D.collectives.all_gather;
    const ar = D.collectives.all_reduce;
    const a2a = D.collectives.all_to_all;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'ICI ring collectives: unidirectional open mesh versus bidirectional wraparound torus', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Step k rests at st = k with its collective finished; q runs 0..1 on the way there, hop by hop.
      const mode = Math.min(4, Math.max(0, Math.ceil(p.st - 0.02)));
      const q = mode === 0 ? 0 : p.st - (mode - 1);
      const isOpen = mode === 0, isAG = mode === 1, isRS = mode === 2, isAR = mode === 3;
      const ring4 = [0, 1, 2, 3];
      const hopAt = nh => { // which hop is in flight, and how far
        const v = clamp((q - 0.1) / 0.85) * nh, h = Math.min(nh, Math.floor(v));
        return { h, u: h < nh ? v - h : 0, done: h >= nh };
      };
      const both = (u, text) => ring4.flatMap(i => [
        { from: i, to: (i + 1) % 4, dir: 1, u, color: K.CHIP[text(i, 1).c], text: text(i, 1).t },
        { from: i, to: (i + 3) % 4, dir: -1, u, color: K.CHIP[text(i, 3).c], text: text(i, 3).t },
      ]);
      const chipsOf = (txt, has, badge) => ring4.map(i => ({
        label: `TPU ${i}`, unreduced: badge,
        shards: ring4.map(k => ({ text: txt(k, i), empty: !has(k, i) })),
      }));
      const near = (k, i) => (k - i + 4) % 4 !== 2;

      // AllGather: own shard both ways, then the neighbour's shard one chip further.
      const gather = (h, sym) => ({
        chips: chipsOf(k => `${sym}${k}`, (k, i) => k === i || h.h >= 2 || (h.h === 1 && near(k, i))),
        transfers: h.done ? [] : both(h.u, (i, d) => { const c = h.h === 0 ? i : (i + 4 - d) % 4; return { c, t: `${sym}${c}` }; }),
      });
      // ReduceScatter: the same route backwards. Partials for the opposite chip first, then for the neighbours.
      const scatter = h => ({
        chips: h.done ? chipsOf(k => `Σ${k}`, (k, i) => k === i) : chipsOf(k => `p${k}`, (k, i) => h.h === 0 || near(k, i), 'Σ'),
        transfers: h.done ? [] : both(h.u, (i, d) => { const c = h.h === 0 ? (i + 2) % 4 : (i + d) % 4; return { c, t: `p${c}` }; }),
      });
      let view;
      if (isOpen) {
        view = {
          chips: chipsOf(k => `s${k}`, (k, i) => k === i),
          transfers: [0, 1, 2].map(i => ({ from: i, to: i + 1, dir: 1, u: 0.5, color: K.CHIP[i], text: `s${i}` })),
        };
      } else if (isAG) {
        view = gather(hopAt(2), 's');
      } else if (isRS) {
        view = scatter(hopAt(2));
      } else if (isAR) {
        const h = hopAt(4);
        view = h.h < 2 ? scatter({ h: h.h, u: h.u, done: false }) : gather({ h: h.h - 2, u: h.u, done: h.done }, 'Σ');
      } else {
        // AllToAll: block ij goes from chip i to chip j by the shorter arc (the opposite one is split between both).
        const h = hopAt(2);
        view = {
          chips: h.done ? chipsOf((k, i) => `${k}${i}`, () => true) : chipsOf((k, i) => `${i}${k}`, (k, i) => h.h === 0 || k === i),
          transfers: h.done ? [] : both(h.u, (i, d) => {
            const src = h.h === 0 ? i : (i + 4 - d) % 4;
            return { c: src, t: `${src}${(i + d) % 4}` };
          }),
        };
      }

      const centerT = isOpen ? 'Open Mesh (no wrap)'
        : isAG ? 'AllGather (bidi ring)'
        : isRS ? 'ReduceScatter'
        : isAR ? 'AllReduce = RS + AG'
        : 'AllToAll (ring)';
      const centerS = isOpen ? '3 hops · 1-way BW'
        : isAG ? '2 hops · bidi = 2× 1-way'
        : isRS ? '2 hops · same as AG'
        : isAR ? '4 hops · 2× AG cost'
        : '2 hops · 1/3 of AG time';

      ringCollective(ctx, {
        cx: 284, cy: 256, rx: 164, ry: 122, n: 4,
        wrap: !isOpen, bidirectional: !isOpen,
        chips: view.chips, transfers: view.transfers,
        centerTitle: centerT, centerSub: centerS,
      });

      // Right side: exact max(T_lat, T_BW) table for 64 MiB on 4-chip TPU v5p ring
      facts(ctx, 524, 74, 394, [
        ['Ring (4× v5p)', '90 GB/s 1-way · 180 bidi', K.ici],
        ['AllGather (wrap)', `${ag.v_64mib_wrap_us} us (lat ${ag.wrap_lat_us} us)`, K.comp],
        ['AllGather (open)', `${ag.v_64mib_open_us} us (2.0× slower)`, K.comm],
        ['ReduceScatter', `${ag.v_64mib_wrap_us} us (matches AG)`, K.axisX],
        ['AllReduce (wrap)', `${ar.v_64mib_wrap_us} us (2.0× AG)`, K.axisY],
        ['AllToAll (wrap/open)', `${a2a.v_64mib_wrap_us} / ${a2a.v_64mib_open_us} us (2.0×)`, K.hi],
      ], { title: '64 MiB on 4× v5p: max(T_{lat}, T_{BW})', h: 196, size: 11.5 });

      panel(ctx, 524, 290, 394, 148, {
        color: K.axisY, title: 'Latency floor vs bandwidth ceiling', titleColor: K.axisY,
      });
      tx(ctx, 'T_{AG} = max(T_{hop} · N/2,  V(N-1) / (N · W_{bidi}))', 721, 336, {
        size: 12.5, color: C.WHITE, font: 'math', bold: true,
      });
      tx(ctx, `Crossover on 4× v5p: V = ${ag.bw_crossover_kib} KiB (AG/AR)`, 721, 366, {
        size: 11.5, color: K.comp, font: 'mono',
      });
      tx(ctx, `AllToAll crossover: V = ${a2a.bw_crossover_kib} KiB`, 721, 390, {
        size: 11.5, color: K.hi, font: 'mono',
      });
      tx(ctx, 'Below crossover: hop latency dominates; above: W_{bidi} dominates.', 721, 418, {
        size: 11.5, color: C.GREY_B,
      });

    }, { st: 0 });

    s.step('Without wraparound (an open 4-chip slice), traffic hits dead ends and can only use <span class="c-bad">unidirectional links</span> (<i>W</i><sub>1way</sub>), requiring <i>N</i>&minus;1 = 3 hops and max(<i>T</i><sub>lat</sub>, <i>T</i><sub>BW</sub>) = 559.2 &mu;s for 64 MiB on TPU v5p.', t => { t.mark(); });
    s.step('With wraparound active, <span class="c-n">AllGather</span> splits every shard clockwise and counter-clockwise simultaneously, harnessing <i>W</i><sub>bidi</sub> = 2<i>W</i><sub>1way</sub> in <i>N</i>/2 = 2 hops (279.6 &mu;s, 2.0× faster).', t => { go(t, L, 1, 1.8); t.then(); t.mark(); });
    s.step('<span class="c-t">ReduceScatter</span> is the exact dual of AllGather: partial sums travel around both directions and accumulate onto each chip\'s target shard with identical time (279.6 &mu;s).', t => { go(t, L, 2, 1.8); t.then(); t.mark(); });
    s.step('<span class="c-r">AllReduce</span> composes ReduceScatter followed by AllGather, doubling both hop count (4 hops) and byte volume (559.2 &mu;s on 64 MiB).', t => { go(t, L, 3, 2.8); t.then(); t.mark(); });
    s.step('<span class="c-a">AllToAll</span> transposes sharding between axes; each block goes only to its own chip, by the shorter arc. On these 4 chips that costs 1/3 of an AllGather (93.2 against 279.6 &mu;s wrapped; 186.4 &mu;s open), and on a long ring it tends to 1/4.', t => { go(t, L, 4, 1.8); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: GPU NVSwitch Clique vs TPU Torus (Appendix A)
  function sceneGpuVsTpu() {
    const s = new Scene('#s-gpu-vs-tpu');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Appendix A: NVIDIA GPU switched cliques versus TPU nearest-neighbor toruses (book pp. 20–21)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left panel: TPU Torus (constant degree 4 or 6, scales to 8,960 chips)
      panel(ctx, 48, 62, 420, 310, {
        color: K.comp, title: 'TPU: 1–2 TensorCores + nearest-neighbor ICI torus', titleColor: K.comp,
      });
      torusMesh(ctx, {
        x: 138, y: 124, nx: 4, ny: 3, nz: 1, dx: 76, dy: 64, chipW: 44, chipH: 30,
        wrapX: true, wrapY: true, wrapColor: K.comp,
        chipLabel: (ix, iy) => `T${iy * 4 + ix}`,
        chipColor: () => K.comp,
        axisLabels: ['', ''],
      });
      tx(ctx, 'No external switches · constant 4 or 6 links/chip', 258, 316, { size: 12, color: K.comp, bold: true });
      tx(ctx, 'Scales continuously to 4,096 (v4p) or 8,960 (v5p) chips', 258, 338, { size: 11.5, color: C.GREY_A });
      tx(ctx, 'PaLM trained on 2 pods of 3,072 TPU v4 chips each (p. 21)', 258, 358, { size: 11.5, color: C.GREY_B });

      // Right panel: GPU NVSwitch Clique (all-to-all inside 8-256 GPUs, slow inter-clique IB)
      panel(ctx, 492, 62, 420, 310, {
        color: K.act, title: 'GPU: many SMs + NVLink / NVSwitch clique', titleColor: K.act,
      });
      // Draw 8 GPUs connected to central NVSwitch bar
      const gXs = [536, 594, 652, 710, 768, 826];
      gXs.forEach((gx, i) => {
        box(ctx, gx - 22, 108, 44, 34, `G${i}`, K.act, { size: 11.5, font: 'mono', bold: true });
        seg(ctx, gx, 142, gx, 188, p.st >= 1 ? K.hi : K.act, { width: p.st >= 1 ? 2.4 : 1.6 });
      });
      box(ctx, 514, 188, 376, 38, 'NVSwitch Fabric (1-hop all-to-all, 8–256 GPUs)', K.axisY, {
        size: 12, bold: true, fillAlpha: 0.25,
      });
      fade(ctx, G(p, 2), () => {
        // Second clique separated by slower InfiniBand (arrow on left, label clear on right)
        vec(ctx, 580, 226, 580, 268, K.comm, { width: 3, head: 8, dash: [4, 3] });
        tx(ctx, 'Inter-clique IB / Ethernet (sharp BW drop)', 596, 248, { size: 11.5, color: K.comm, align: 'left', bold: true });
        box(ctx, 560, 274, 284, 34, 'Next 8–256 GPU Clique (requires PP)', K.comm, { size: 12, bold: true, fillAlpha: 0.16 });
      });
      tx(ctx, '1-hop point-to-point helps MoE routing within a clique', 702, 330, { size: 11.5, color: C.GREY_A });
      tx(ctx, 'Switch hardware costs roughly as much as the GPU (p. 21)', 702, 354, { size: 11.5, color: K.axisY });

      // Bottom comparison strip (step 3 illuminates programming model + TP/PP tradeoff)
      panel(ctx, 48, 388, 864, 96, {
        color: p.st >= 3 ? K.axisY : C.GREY_D, titleColor: C.GREY_A, title: 'Architectural tradeoffs (Appendix A, book pp. 20–21)', titleColor: K.hi,
      });
      const col1 = [
        ['Compute unit', 'TPU: 1–2 large TensorCores (VMEM)', 'GPU: many SMs (L1/shared mem + L2)'],
        ['Network', 'TPU: 2D/3D torus (hops grow as N^{1/d})', 'GPU: 1-hop NVSwitch clique (<=256), then IB'],
        ['Parallelism', 'TPU: huge ICI domain delays PP', 'GPU: earlier TP-to-PP transition at clique edge'],
      ];
      col1.forEach((r, idx) => {
        const yy = 424 + idx * 20;
        tx(ctx, r[0], 66, yy, { size: 11.5, color: K.hi, align: 'left', bold: true });
        tx(ctx, r[1], 188, yy, { size: 11.5, color: K.comp, align: 'left' });
        tx(ctx, r[2], 534, yy, { size: 11.5, color: K.act, align: 'left' });
      });
    }, { st: 0 });

    s.step('Both TPUs and GPUs are host-attached matrix accelerators, but TPUs concentrate compute into 1–2 large <span class="c-n">TensorCores</span> wired in a nearest-neighbor torus, while GPUs distribute compute across many <span class="c-q">Streaming Multiprocessors (SMs)</span>.', t => { t.mark(); });
    s.step('Inside an <span class="c-r">NVSwitch clique</span> (8 to 256 GPUs), any GPU reaches any other in one hop. For dense AllReduce, all-to-all switches do not beat rings asymptotically, yet 1-hop routing benefits sparse MoE expert dispatch.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Beyond 256 GPUs, bandwidth drops sharply at the <span class="c-bad">inter-clique boundary</span>, pushing GPU clusters toward pipeline parallelism earlier than 4,096–8,960 chip TPU pods (e.g., PaLM on two 3,072-chip TPU v4 pods).', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Each GPU NVSwitch adds cost comparable to the GPU itself (p. 21), whereas on-chip TPU ICI uses constant wiring per chip and shifts the Tensor-vs-Pipeline Parallelism crossover dramatically.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: Systolic Array Wave & Padding (Appendix B)
  function sceneSystolicWave() {
    const s = new Scene('#s-systolic-wave');
    const eff128 = D.mxu_efficiency['128x128_v5'];
    const eff130 = D.mxu_efficiency['130x130_v5'];
    const eff256 = D.mxu_efficiency['128x128_v6e'];

    const codeLines = [
      ['1', 'W_pe[r, c] = W[r, c]          # latch RHS weights'],
      ['2', 'for t in range(M + 2*S - 2):  # skewed wave cycles'],
      ['3', '  i = t - r - c               # active row at PE(r,c)'],
      ['4', '  acc = psum_above + X[i,r]*W_pe[r,c]'],
      ['5', '  if r == S - 1: Y[i, c] = acc # drain output'],
    ];

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Appendix B: weight-stationary systolic array dataflow, pipelining, and padding wall', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Steps 0..3: Cycle-by-cycle 2x2 systolic array trace (X=[[1,2],[3,4]], W=[[5,6],[7,8]] -> Y=[[19,22],[43,50]])
      fade(ctx, Bt(p, 0, 3), () => {
        const cyc = Math.min(3, Math.floor(p.st + 0.01));
        panel(ctx, 48, 56, 444, 362, {
          color: C.GREY_D, titleColor: C.GREY_A, title: '2×2 Weight-Stationary Systolic Array (Y = X @ W)', titleColor: C.WHITE,
        });

        const peX = [236, 352], peY = [164, 248], peW = 92, peH = 60;
        const wVals = [[5, 6], [7, 8]];
        const wLbls = [['W_{00}=5', 'W_{01}=6'], ['W_{10}=7', 'W_{11}=8']];

        // Waiting LHS activations strictly inside panel [x >= 60] and clear of PE col 0 [x <= 220]
        // Row 0: X_{00} enters at t=0, X_{10} enters at t=1.
        // Row 1: X_{01} enters at t=1, X_{11} enters at t=2.
        const waitQueue = [
          [
            // t=0: X_{00} inside PE(0,0); X_{10} waiting on row 0; X_{01}, X_{11} waiting on row 1
            [{ x: 162, lbl: 'X_{10}=3' }],
            [{ x: 162, lbl: 'X_{01}=2' }, { x: 96, lbl: 'X_{11}=4' }],
          ],
          [
            // t=1: X_{10} in PE(0,0), X_{01} in PE(1,0); X_{11} waiting on row 1
            [],
            [{ x: 162, lbl: 'X_{11}=4' }],
          ],
          [[], []],
          [[], []],
        ][cyc];
        waitQueue.forEach((rowItems, r) => {
          rowItems.forEach(it => {
            box(ctx, it.x, peY[r] + 11, 56, 36, it.lbl, K.act, { size: 11, bold: true, fillAlpha: 0.30 });
          });
        });

        // Draw 2x2 PEs with latched weights and active MAC expressions at cycle t = cyc
        const peState = [
          [['1×5 = 5', ''], ['', '']],
          [['3×5 = 15', '1×6 = 6'], ['5 + 2×7 = 19', '']],
          [['done', '3×6 = 18'], ['15 + 4×7 = 43', '6 + 2×8 = 22']],
          [['done', 'done'], ['done', '18 + 4×8 = 50']],
        ][cyc];

        for (let r = 0; r < 2; r++) {
          for (let c = 0; c < 2; c++) {
            const expr = peState[r][c];
            const active = expr !== '' && expr !== 'done';
            const col = active ? K.comp : K.weight;
            box(ctx, peX[c], peY[r], peW, peH, wLbls[r][c], col, {
              sub: expr || 'idle', size: 12, subSize: 10.5, bold: true,
              fillAlpha: active ? 0.32 : 0.14, subColor: active ? K.hi : C.GREY_C,
            });
            if (c === 0) vec(ctx, peX[0] + peW, peY[r] + peH / 2, peX[1] - 2, peY[r] + peH / 2, K.act, { width: 1.8, head: 6 });
            if (r === 0) vec(ctx, peX[c] + peW / 2, peY[0] + peH, peX[c] + peW / 2, peY[1] - 2, K.comp, { width: 1.8, head: 6 });
          }
        }

        // Drained outputs on TWO distinct non-overlapping rows (row 0 at y=334, row 1 at y=372)
        if (cyc >= 1) box(ctx, peX[0], 334, 92, 30, 'Y_{00} = 19', K.hi, { size: 11.5, bold: true, fillAlpha: 0.28 });
        if (cyc >= 2) {
          box(ctx, peX[0], 372, 92, 30, 'Y_{10} = 43', K.hi, { size: 11.5, bold: true, fillAlpha: 0.28 });
          box(ctx, peX[1], 334, 92, 30, 'Y_{01} = 22', K.hi, { size: 11.5, bold: true, fillAlpha: 0.28 });
        }
        if (cyc >= 3) {
          box(ctx, peX[1], 372, 92, 30, 'Y_{11} = 50', K.hi, { size: 11.5, bold: true, fillAlpha: 0.34 });
        }

        tx(ctx, `Wave cycle t = ${cyc} of 3 · X=[[1,2],[3,4]] @ W=[[5,6],[7,8]]`, 270, 114, {
          size: 11.5, color: K.hi, font: 'mono', bold: true,
        });
        tx(ctx, 'LHS activations shift right ->  |  Partial sums accumulate down', 270, 138, {
          size: 11, color: C.GREY_B,
        });

        // Right side: Code panel + exact watch variables
        const hlLine = cyc === 0 ? ['1', '3', '4'] : (cyc === 3 ? ['4', '5'] : ['2', '3', '4', '5']);
        code(ctx, 510, 56, 404, codeLines, hlLine, { title: 'code/ch02_examples.py#systolic_sim', size: 11.5 });
        facts(ctx, 510, 232, 404, [
          ['Cycle t', `${cyc} (skew i = t - r - c)`, K.hi],
          ['Active MAC PEs', `${cyc === 0 || cyc === 3 ? 1 : 3} of 4 PEs`, K.comp],
          ['Drained outputs', cyc === 0 ? 'none yet (fill)' : (cyc === 1 ? 'Y00=19' : (cyc === 2 ? 'Y00=19, Y10=43, Y01=22' : 'All 4 exact (err 0)')), K.axisY],
          ['128×128 MXU ALUs', '16,384 PEs (65,536 v6e)', K.axisX],
        ], { title: 'Live systolic trace', h: 172, size: 11.5 });
        void wVals;
      });

      // Step 4: Pipelined parallelogram wave across LHS0..2 and RHS0..2 (book p. 23)
      fade(ctx, Bt(p, 4, 4), () => {
        panel(ctx, 48, 62, 864, 340, {
          color: K.comp, title: 'Back-to-back pipelining across tiles (book p. 23): initial bubble, then 100% steady flow', titleColor: K.comp,
        });
        // Draw skewed LHS0, LHS1, LHS2 parallelograms entering MXU(in) from left
        const drawPara = (x, y, w, h, skew, col, lbl) => {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(x + skew, y); ctx.lineTo(x + w + skew, y);
          ctx.lineTo(x + w, y + h); ctx.lineTo(x, y + h); ctx.closePath();
          ctx.fillStyle = col; ctx.globalAlpha = 0.28; ctx.fill();
          ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
          ctx.restore();
          tx(ctx, lbl, x + w / 2 + skew / 2, y + h / 2, { size: 12, color: C.WHITE, font: 'mono', bold: true });
        };
        drawPara(72, 260, 82, 66, 26, K.act, 'LHS2');
        drawPara(162, 260, 82, 66, 26, K.act, 'LHS1');
        drawPara(252, 260, 82, 66, 26, K.act, 'LHS0');
        // MXU square
        box(ctx, 386, 260, 90, 66, 'MXU (in)', K.comp, { size: 12.5, bold: true, fillAlpha: 0.25 });
        // RHS tiles stacked above MXU
        drawPara(386, 182, 90, 62, 16, K.weight, 'RHS1');
        drawPara(386, 108, 90, 62, 16, K.weight, 'RHS2');
        vec(ctx, 358, 293, 384, 293, K.act, { width: 2.4, head: 7 });
        vec(ctx, 439, 244, 439, 258, K.weight, { width: 2.4, head: 7 });

        // Output stream on right
        box(ctx, 532, 260, 90, 66, 'MXU (out)', K.hi, { size: 12.5, bold: true, fillAlpha: 0.22 });
        drawPara(532, 182, 90, 62, 16, K.hi, 'Out0');
        drawPara(532, 108, 90, 62, 16, K.hi, 'Out1');
        vec(ctx, 476, 293, 530, 293, K.comp, { width: 2.4, head: 7 });

        facts(ctx, 646, 108, 254, [
          ['Initial fill', '128 or 256 cyc', K.comm],
          ['Steady state', '0 extra bubbles', K.comp],
          ['M=128 temporal', `${eff128.temporal_pct}% (S=128)`, K.axisY],
          ['M=1024 temporal', `${D.mxu_efficiency['1024x1024_v5_4mxu'].temporal_pct}% (S=128)`, K.comp],
        ], { title: 'Pipeline fill/drain', h: 162, size: 11.5 });
        tx(ctx, 'Once filled, back-to-back LHS and RHS tiles stream continuously without bubbles.', 480, 368, {
          size: 13, color: C.WHITE, bold: true,
        });
      });

      // Step 5: Padding efficiency cliff (128x128 vs 130x130 vs 256x256 Trillium)
      fade(ctx, G(p, 5), () => {
        panel(ctx, 48, 62, 864, 340, {
          color: K.comm, title: 'The MXU padding cliff: 128×128 (v4/v5) versus 256×256 (v6e Trillium)', titleColor: K.comm,
        });
        const tiles = [
          { x: 86, title: '128×128 on v5 (128)', frac: 1.0, pad: '1 tile (128×128)', pct: `${eff128.spatial_pct}%`, col: K.comp },
          { x: 374, title: '130×130 on v5 (128)', frac: 130 / 256, pad: '4 tiles (256×256)', pct: `${eff130.spatial_pct}%`, col: K.comm },
          { x: 662, title: '128×128 on v6e (256)', frac: 0.5, pad: '1 tile (256×256)', pct: `${eff256.spatial_pct}%`, col: K.axisY },
        ];
        tiles.forEach(tl => {
          tx(ctx, tl.title, tl.x + 88, 114, { size: 13, color: C.WHITE, bold: true });
          // Outer padded tile
          box(ctx, tl.x, 134, 176, 176, '', C.GREY_C, { fill: K.comm, fillAlpha: 0.12, dash: [4, 3] });
          // Active useful sub-region
          const aw = 176 * tl.frac;
          box(ctx, tl.x, 134, aw, aw, tl.pct, tl.col, { size: 15, font: 'mono', bold: true, fillAlpha: 0.42 });
          tx(ctx, tl.pad, tl.x + 88, 330, { size: 11.5, color: C.GREY_A, font: 'mono' });
          tx(ctx, tl.frac < 1 ? 'Wasted zero-padded PEs' : 'Zero waste', tl.x + 88, 352, {
            size: 11.5, color: tl.col, bold: true,
          });
        });
      });

      tx(ctx, 'Keep tensor dimensions as multiples of 128 (or 128 × n_{MXU}; 256 on TPU v6e) to avoid paying for empty systolic lanes.', 480, 456, {
        size: 13, color: C.YELLOW_D,
      });
    }, { st: 0 });

    s.step('In a weight-stationary systolic array (book pp. 21–22), weights <i>W</i> latch into the PEs first, then skewed activations <i>X</i> enter from the left; at cycle <i>t</i> = 0, PE(0,0) computes 1 × 5 = 5.', t => { t.mark(); });
    s.step('At cycle <i>t</i> = 1, <i>X</i><sub>00</sub> shifts right to PE(0,1), <i>X</i><sub>10</sub> enters PE(0,0), and the partial sum 5 shifts down to PE(1,0) where 5 + 2 × 7 = 19 finishes <i>Y</i><sub>00</sub>.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('At cycle <i>t</i> = 2, 3 of 4 PEs are active, the most this 2×2 example reaches (cycle 1 had 3 as well), and the bottom row drains <i>Y</i><sub>10</sub> = 43 and <i>Y</i><sub>01</sub> = 22.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('At cycle <i>t</i> = 3, PE(1,1) finishes 18 + 4 × 8 = 50, completing <i>Y</i> = <i>X</i> · <i>W</i> with exact floating-point agreement against dense matrix multiplication.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('On large matrices (book p. 23), back-to-back <span class="c-q">LHS</span> and <span class="c-u">RHS</span> parallelograms pipeline seamlessly: only the first tile pays the <i>S</i>-cycle fill bubble.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.step('Padding penalty (book p. 24): growing a 128×128 matrix by just 2 elements to 130×130 pads it to 256×256, slashing spatial MXU utilization from 100% down to <span class="c-bad">25.8%</span>; TPU v6e\'s 256×256 MXU needs 2× larger dimensions.', t => { go(t, L, 5); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: TPU Internals — Scalar Core & (8, 128) VPU (Appendix C)
  function sceneTpuInternals() {
    const s = new Scene('#s-tpu-internals');
    const vpu = D.vpu_internals;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Appendix C: Scalar Core control fanout and the (8, 128) SIMD Vector Processing Unit (book p. 24)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left: Scalar Core extreme fanout diagram
      panel(ctx, 48, 64, 344, 348, {
        color: K.axisZ, title: 'Control vs compute fanout (1 Scalar Core)', titleColor: K.axisZ,
      });
      box(ctx, 74, 108, 292, 58, '1 Scalar Core', K.axisZ, {
        sub: '1 DMA req / cycle · fetches instructions', size: 13.5, subSize: 11, bold: true, fillAlpha: 0.28,
      });

      const units = [
        { y: 204, lbl: `VPU: ${vpu.alus_v4.toLocaleString()} ALUs`, sub: '8 sublanes × 128 lanes × 2 ALUs (v4)', col: K.act },
        { y: 266, lbl: '4 MXUs (65,536 MACs)', sub: '4 × (128 × 128) systolic PEs', col: K.comp },
        { y: 328, lbl: '2 XLUs + DMA Engines', sub: 'Cross-lane permute / transpose + HBM DMA', col: K.ici },
      ];
      units.forEach((u, idx) => {
        const active = true;
        fade(ctx, active ? 1 : 0.4, () => {
          vec(ctx, 220, idx ? units[idx - 1].y + 50 : 166, 220, u.y - 1, K.axisZ, { width: 1.6, head: 6 });
          box(ctx, 74, u.y, 292, 50, u.lbl, u.col, { sub: u.sub, size: 12.5, subSize: 11, bold: true, fillAlpha: 0.24 });
        });
      });

      // Right: (8, 128) 2D SIMD VPU grid + 32 VREGs + dual-issue VLIW bundle
      panel(ctx, 412, 64, 500, 348, {
        color: K.act, title: 'VPU 2D SIMD array: 8 sublanes × 128 lanes (32 VREGs)', titleColor: K.act,
      });

      // Draw representative 8 rows (sublanes) x 16 visible columns (standing for 128 lanes)
      const gx = 448, gy = 112, cw = 26, ch = 17;
      tx(ctx, '128 lanes (SIMD lockstep ->)', gx + 8 * cw, gy - 12, { size: 11.5, color: K.act, bold: true });
      tx(ctx, '8', gx - 16, gy + 4 * ch - 6, { size: 12, color: K.axisX, font: 'mono', bold: true });
      tx(ctx, 'sub', gx - 16, gy + 4 * ch + 10, { size: 10.5, color: K.axisX });

      const hiBand = p.st >= 2 ? 1 : 0;
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 16; c++) {
          const isOp2 = hiBand && c % 2 === 1;
          const col = p.st >= 1 ? (isOp2 ? K.axisY : K.act) : K.axisX;
          box(ctx, gx + c * cw, gy + r * ch, cw - 2, ch - 2, '', col, {
            fillAlpha: p.st >= 1 ? 0.38 : 0.22, radius: 2, width: 1,
          });
        }
      }

      // VREG bank + VLIW instruction box below grid (generous width & 20 px bottom margin)
      fade(ctx, G(p, 1), () => {
        facts(ctx, 426, 256, 236, [
          ['VREG shape', '(8, 128) f32', K.hi],
          ['VREG count', '32 VREGs (v4)', K.hi],
          ['VREG file', `${vpu.vreg_file_kib_fp32} KiB fp32`, K.axisX],
          ['ALU latency', '2 cyc (1/cyc)', K.comp],
        ], { title: 'Register file', h: 144, size: 11.5 });
      });

      fade(ctx, G(p, 2), () => {
        panel(ctx, 672, 256, 228, 144, {
          color: K.axisY, title: 'Dual-ALU VLIW bundle', titleColor: K.axisY, fill: K.axisY, fillAlpha: 0.08,
        });
        tx(ctx, '{ v2 = vadd.8x128.f32 v0, v1;', 786, 298, { size: 10.5, color: K.act, font: 'mono', bold: true });
        tx(ctx, '  v5 = vsub.8x128.f32 v3, v4 }', 786, 318, { size: 10.5, color: K.axisY, font: 'mono', bold: true });
        tx(ctx, 'All 1,024 lane-sublane pairs run', 786, 344, { size: 11, color: C.GREY_A });
        tx(ctx, 'pure SIMD; ALU 0 & ALU 1 run', 786, 362, { size: 11, color: C.GREY_B });
        tx(ctx, 'independent ops in 1 cycle.', 786, 380, { size: 11, color: K.comp, bold: true });
      });

      tx(ctx, p.st >= 3
        ? 'Minimal control silicon yields top efficiency on dense math, but restricts data-dependent branching.'
        : 'Every VPU vector instruction transforms a full (8, 128) register tile in lockstep across all 1,024 pairs.',
      480, 456, { size: 13, color: C.YELLOW_D });
    }, { st: 0 });

    s.step('A single <span class="c-e">Scalar Core</span> issues at most one DMA request per cycle yet drives 2,048 VPU ALUs, 4 MXUs, 2 XLUs, and multiple DMA engines (book p. 24).', t => { t.mark(); });
    s.step('The <span class="c-q">VPU</span> is a 2D SIMD array of 8 sublanes by 128 lanes (1,024 pairs) fed by 32 vector registers (VREGs) of shape (8, 128), totaling 128 KiB of fp32 register storage.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('On TPU v4, each (lane, sublane) pair holds 2 ALUs (2,048 total) with 2-cycle latency and 1-cycle throughput, letting one VLIW bundle execute both <code>vadd</code> and <code>vsub</code> on full (8, 128) VREGs simultaneously.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('This extreme compute-to-control ratio gives TPUs their efficiency on dense Transformer ops while limiting irregular, data-dependent vectorization.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  sceneTpuAnatomy();
  scenePipelineStream();
  sceneVmemRoofline();
  sceneTorusTopology();
  sceneBwHierarchy();
  sceneTpuGenerations();
  sceneRingCollectives();
  sceneGpuVsTpu();
  sceneSystolicWave();
  sceneTpuInternals();
})();
