/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 7 animated scenes.
 * 9 real-figure scenes, 44 animation steps covering tiles 41 to 50:
 *   1. #s-gpu-hier       (5 steps): H100 SXM5 compute and memory hierarchy + ridge point
 *   2. #s-warp-sched     (5 steps): SIMT 32-thread warp scheduling and HBM latency hiding
 *   3. #s-coalescing     (5 steps): Memory coalescing in CUDA matmul (code + 128B cache lines)
 *   4. #s-tiling-coarsen (5 steps): Shared-memory tiling, arithmetic intensity, and thread coarsening
 *   5. #s-divergence     (4 steps): Warp control divergence serialization vs branchless predication
 *   6. #s-fusion         (5 steps): Unfused vs fused kernel HBM round-trips (Horace He diagram)
 *   7. #s-fa1-online     (5 steps): FlashAttention-1 outer K,V tiled online softmax (code + trace)
 *   8. #s-fa2-swap       (5 steps): FlashAttention-2 outer Q loop swap and split-Q warp layout
 *   9. #s-fa3-hopper     (5 steps): FlashAttention-3 Hopper TMA/WGMMA pipeline and FP8 Hadamard
 */
(function () {
  'use strict';
  const { Scene } = Companion;
  const F = UspFig;
  const { K, C, lerp, clamp, G, R, Bt, vec, seg, dot, tx, rrect, panel, box, fade, layer, title, note, say, facts, axes, polyline } = F;
  const D = window.CH07 || {};

  function clipPlot(ctx, P, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  /* ============================================================================
   * SCENE 1: H100 SXM5 Compute & Memory Hierarchy (5 steps, st = 0..4)
   * ========================================================================== */
  function sceneGpuHier() {
    const s = new Scene('#s-gpu-hier');
    title(s, 'NVIDIA H100 SXM5: Compute Hierarchy and 4-Tier Memory Pyramid');
    const L = layer(s, (ctx, p) => {
      panel(ctx, 24, 52, 466, 408, { color: C.GREY_D, title: 'Compute Hierarchy: 132 SMs on H100 SXM5', fill: K.fwd, fillAlpha: 0.03 });

      const gx = 42, gy = 98, cw = 11, ch = 10, gap = 2.5;
      tx(ctx, 'GPU Die: 132 SMs (16,896 CUDA cores, 528 Tensor Cores)', 257, 87, { size: 11.5, color: C.GREY_B });
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 22; c++) {
          const sx = gx + c * (cw + gap), sy = gy + r * (ch + gap);
          const isZoom = r === 2 && c === 5;
          ctx.save();
          ctx.fillStyle = isZoom ? K.hi : K.fwd;
          ctx.globalAlpha *= isZoom ? 0.92 : 0.32;
          ctx.fillRect(sx, sy, cw, ch);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = isZoom ? K.hi : '#2a3d4d';
          ctx.lineWidth = isZoom ? 1.6 : 0.7;
          ctx.strokeRect(sx, sy, cw, ch);
          ctx.restore();
        }
      }

      const zx = 42, zy = 186, zw = 430, zh = 258;
      panel(ctx, zx, zy, zw, zh, { color: K.hi, title: 'Inside One Streaming Multiprocessor (SM)', titleColor: K.hi, fill: K.hi, fillAlpha: 0.04 });
      seg(ctx, gx + 5 * (cw + gap) + cw / 2, gy + 2 * (ch + gap) + ch, zx + 40, zy, K.hi, { width: 1.2, dash: [4, 3] });
      seg(ctx, gx + 5 * (cw + gap) + cw / 2, gy + 2 * (ch + gap) + ch, zx + zw - 40, zy, K.hi, { width: 1.2, dash: [4, 3] });

      const spW = 94, spGap = 10, spX0 = zx + 14, spY = zy + 36;
      const hiSub = Bt(p, 1, 2);
      for (let k = 0; k < 4; k++) {
        const px = spX0 + k * (spW + spGap);
        panel(ctx, px, spY, spW, 132, {
          color: hiSub > 0.3 ? K.fwd : C.GREY_D,
          title: `Sub-part ${k}`, titleSize: 11, titleColor: K.fwd,
          fill: K.fwd, fillAlpha: 0.06,
        });
        box(ctx, px + 6, spY + 28, spW - 12, 24, 'Warp Sched', K.comm, { size: 10.5, fillAlpha: 0.22 });
        box(ctx, px + 6, spY + 58, spW - 12, 26, '32 CUDA', K.fwd, { size: 10.5, fillAlpha: 0.22 });
        box(ctx, px + 6, spY + 90, spW - 12, 32, '1 Tensor', K.ok, { size: 11, bold: true, fillAlpha: 0.28, sub: 'BF16/FP8', subSize: 9.5 });
      }

      const memHi = Bt(p, 2, 3);
      box(ctx, zx + 14, zy + 178, 200, 32, 'Register File: 256 KB / SM', K.opt, {
        size: 11.5, fillAlpha: memHi > 0.3 ? 0.34 : 0.2, width: memHi > 0.3 ? 2.2 : 1.5,
      });
      box(ctx, zx + 222, zy + 178, 194, 32, 'Shared / L1 SRAM: 228 KB', K.sram, {
        size: 11.5, fillAlpha: memHi > 0.3 ? 0.34 : 0.2, width: memHi > 0.3 ? 2.2 : 1.5,
      });
      box(ctx, zx + 14, zy + 216, 402, 28, 'Block threads (32-thread warps) share this SM SRAM', C.GREY_B, {
        size: 11, fillAlpha: 0.08, textColor: C.GREY_A,
      });

      // Right panel: 4-tier Memory Bandwidth vs Capacity Pyramid
      panel(ctx, 506, 52, 430, 408, { color: C.GREY_D, title: 'Memory Hierarchy: Capacity vs Bandwidth', fill: K.sram, fillAlpha: 0.03 });
      const tiers = [
        { name: 'Registers (per thread)', cap: '33.0 MiB (34.6 MB)', bw: '~536 TB/s', w: 188, col: K.opt, y: 88 },
        { name: 'Shared / L1 SRAM (per SM)', cap: '228 KiB/SM (29.4 MiB)', bw: '~33 TB/s', w: 256, col: K.sram, y: 137 },
        { name: 'L2 Cache (chip-wide)', cap: '50 MB shared', bw: '~12 TB/s', w: 320, col: K.comm, y: 186 },
        { name: 'HBM3 Global Memory', cap: '80 GB off-chip', bw: '3.35 TB/s', w: 386, col: K.oom, y: 235 },
      ];
      const cxR = 721;
      tiers.forEach((tr, idx) => {
        const hi = (p.st >= 2 && idx <= 1) || (p.st >= 3 && idx >= 2);
        const bx = cxR - tr.w / 2;
        box(ctx, bx, tr.y, tr.w, 39, tr.name, tr.col, {
          size: 12, bold: hi, fillAlpha: hi ? 0.3 : 0.16,
          sub: `${tr.cap}   |   ${tr.bw}`, subSize: 10.5, subColor: C.WHITE,
        });
      });

      vec(ctx, 526, 274, 526, 98, K.ok, { width: 2, head: 7 });
      tx(ctx, 'Faster', 526, 85, { size: 10.5, color: K.ok, bold: true });
      vec(ctx, 916, 98, 916, 274, K.oom, { width: 2, head: 7 });
      tx(ctx, 'Larger', 916, 289, { size: 10.5, color: K.oom, bold: true });

      fade(ctx, G(p, 3), () => {
        facts(ctx, 524, 308, 394, [
          ['H100 BF16 Tensor peak', '989 TFLOP/s', K.ok],
          ['H100 HBM3 bandwidth', '3.35 TB/s', K.oom],
          ['BF16 ridge (peak / BW)', '295.2 FLOP/B', K.hi],
          ['SRAM / HBM BW ratio', '~9.9x (A100: 12.7x)', K.sram],
        ], { title: 'The Hardware Gap Driving Kernel Design', size: 11.5, lh: 19, color: K.hi, titleColor: K.hi });
      });

      fade(ctx, G(p, 4), () => {
        box(ctx, 524, 434, 394, 22, 'BF16 Tensor Core work below 295.2 FLOP/B is HBM3-bound', K.oom, {
          size: 11.5, bold: true, fillAlpha: 0.25, radius: 4,
        });
      });
    }, { st: 0 });

    const n = note(s, 'An H100 SXM5 packs 132 Streaming Multiprocessors (16,896 CUDA cores and 528 Tensor Cores) behind an 80 GB HBM3 pool.');
    s.step('H100 SXM5 compute die (132 SMs) and its 4-tier memory hierarchy from per-thread registers down to 80 GB HBM3.', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('Each SM splits into 4 sub-partitions, each carrying a warp scheduler, 32 FP32 CUDA cores, and one 4th-generation Tensor Core.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Work executes as a grid of thread blocks assigned to SMs; inside each SM, hardware schedules 32-thread warps across 4 sub-partitions.');
    });
    s.step('Fast on-chip memory lives inside every SM: 256 KB of private per-thread registers and 228 KB of block-shared L1/SRAM (~33 TB/s aggregate).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'On-chip SRAM delivers ~10x the bandwidth of off-chip HBM3 (~33 TB/s vs 3.35 TB/s on H100; 19 vs 1.5 TB/s on A100 40 GB), yet holds only 228 KB/SM.');
    });
    s.step('Off-chip HBM3 holds 80 GB at 3.35 TB/s, creating a steep BF16 ridge point of 989 TFLOP/s / 3.35 TB/s = 295.2 FLOP/byte.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'To saturate H100 BF16 Tensor Cores, a kernel must perform 295.2 floating-point operations for every byte fetched from HBM3.');
    });
    s.step('Every optimization in this chapter (coalescing, tiling, fusion, FlashAttention) exists to keep data in SRAM and cross that 295.2 FLOP/B cliff.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Compute grew far faster than HBM bandwidth: a BF16 kernel at 29.5 FLOP/B can use at most 10% of the Tensor Core peak.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 2: SIMT Warp Scheduling & Latency Hiding (5 steps, st = 0..4)
   * ========================================================================== */
  function sceneWarpSched() {
    const s = new Scene('#s-warp-sched');
    title(s, 'Latency Hiding on One SM Sub-Partition: Warp Scheduling vs Occupancy');
    const L = layer(s, (ctx, p) => {
      panel(ctx, 26, 54, 908, 200, { color: K.ok, title: 'High Occupancy (4 Resident Warps): Zero-Overhead Context Switch Hides HBM Latency', titleColor: K.ok, fill: K.ok, fillAlpha: 0.03 });

      const x0 = 128, wPlot = 786, slots = 16, slotW = wPlot / slots;
      const tReveal = lerp(6, 16, R(p, 0, 1));
      const warps = [
        { name: 'Warp 0', col: K.fwd, blocks: [{ t0: 0, t1: 2, lbl: 'LD HBM', k: 'comm' }, { t0: 2, t1: 8, lbl: 'waiting on HBM', k: 'wait' }, { t0: 8, t1: 12, lbl: 'FMA', k: 'fwd' }, { t0: 12, t1: 16, lbl: 'FMA', k: 'fwd' }] },
        { name: 'Warp 1', col: K.bwd, blocks: [{ t0: 0, t1: 2, lbl: 'ready', k: 'idle' }, { t0: 2, t1: 4, lbl: 'FMA', k: 'ok' }, { t0: 4, t1: 6, lbl: 'LD HBM', k: 'comm' }, { t0: 6, t1: 12, lbl: 'waiting on HBM', k: 'wait' }, { t0: 12, t1: 16, lbl: 'FMA', k: 'ok' }] },
        { name: 'Warp 2', col: K.sram, blocks: [{ t0: 0, t1: 4, lbl: 'ready', k: 'idle' }, { t0: 4, t1: 8, lbl: 'FMA', k: 'ok' }, { t0: 8, t1: 10, lbl: 'LD HBM', k: 'comm' }, { t0: 10, t1: 16, lbl: 'waiting on HBM', k: 'wait' }] },
        { name: 'Warp 3', col: K.opt, blocks: [{ t0: 0, t1: 6, lbl: 'ready', k: 'idle' }, { t0: 6, t1: 8, lbl: 'FMA', k: 'ok' }, { t0: 8, t1: 12, lbl: 'ready', k: 'idle' }, { t0: 12, t1: 14, lbl: 'FMA', k: 'ok' }] },
      ];
      warps.forEach((wp, i) => {
        const ry = 88 + i * 36;
        tx(ctx, wp.name, x0 - 12, ry + 14, { size: 12, color: wp.col, align: 'right', bold: true });
        ctx.save();
        ctx.fillStyle = '#0f1219'; ctx.fillRect(x0, ry, wPlot, 28);
        ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1; ctx.strokeRect(x0, ry, wPlot, 28);
        ctx.restore();
        for (const b of wp.blocks) {
          if (b.t0 >= tReveal) continue;
          const bt1 = Math.min(b.t1, tReveal);
          const bx = x0 + b.t0 * slotW, bw = (bt1 - b.t0) * slotW;
          const col = b.k === 'comm' ? K.comm : b.k === 'wait' ? C.GREY_C : b.k === 'idle' ? '#3a3f4e' : (b.k === 'fwd' ? K.fwd : K.ok);
          ctx.save();
          rrect(ctx, bx + 1, ry + 3, Math.max(1, bw - 2), 22, 3);
          ctx.globalAlpha *= b.k === 'wait' ? 0.16 : b.k === 'idle' ? 0.12 : 0.34;
          ctx.fillStyle = col; ctx.fill();
          ctx.globalAlpha = b.k === 'wait' ? 0.7 : 1;
          ctx.strokeStyle = col; ctx.lineWidth = 1.4;
          if (b.k === 'wait') ctx.setLineDash([3, 3]);
          ctx.stroke(); ctx.setLineDash([]);
          ctx.restore();
          if (bw >= 44) tx(ctx, b.lbl, bx + bw / 2, ry + 15, { size: 10.5, color: b.k === 'idle' ? C.GREY_C : C.WHITE, font: 'mono' });
        }
      });
      tx(ctx, 'Issue unit:', x0 - 12, 240, { size: 11.5, color: K.ok, align: 'right', bold: true });
      const issW = Math.min(wPlot, tReveal * slotW);
      box(ctx, x0, 230, Math.max(40, issW), 18, issW > 420 ? 'SM Execution Unit Busy 100% (all HBM latency hidden by other warps)' : 'busy', K.ok, { size: 10.5, bold: true, fillAlpha: 0.25, radius: 3 });

      fade(ctx, G(p, 3), () => {
        panel(ctx, 26, 270, 908, 190, { color: K.oom, title: 'Low Occupancy (1 Resident Warp Due to Excessive Registers/SRAM): Exposed HBM Stalls', titleColor: K.oom, fill: K.oom, fillAlpha: 0.03 });
        const tLow = lerp(6, 16, R(p, 2.2, 3));
        const ry = 308;
        tx(ctx, 'Warp 0', x0 - 12, ry + 16, { size: 12, color: K.fwd, align: 'right', bold: true });
        ctx.save();
        ctx.fillStyle = '#0f1219'; ctx.fillRect(x0, ry, wPlot, 32);
        ctx.strokeStyle = C.GREY_D; ctx.strokeRect(x0, ry, wPlot, 32);
        ctx.restore();
        const lowBlocks = [
          { t0: 0, t1: 2, lbl: 'LD HBM', col: K.comm, fa: 0.32 },
          { t0: 2, t1: 8, lbl: 'Exposed stall (~400 cycles)', col: K.oom, fa: 0.30, dash: [4, 3] },
          { t0: 8, t1: 10, lbl: 'FMA', col: K.fwd, fa: 0.34 },
          { t0: 10, t1: 12, lbl: 'LD HBM', col: K.comm, fa: 0.32 },
          { t0: 12, t1: 16, lbl: 'Exposed stall', col: K.oom, fa: 0.30, dash: [4, 3] },
        ];
        for (const b of lowBlocks) {
          if (b.t0 >= tLow) continue;
          const bt1 = Math.min(b.t1, tLow);
          const bx = x0 + b.t0 * slotW, bw = (bt1 - b.t0) * slotW;
          ctx.save();
          rrect(ctx, bx + 1, ry + 3, Math.max(1, bw - 2), 26, 4);
          ctx.globalAlpha *= b.fa; ctx.fillStyle = b.col; ctx.fill();
          ctx.globalAlpha = 1; ctx.strokeStyle = b.col; ctx.lineWidth = 1.6;
          if (b.dash) ctx.setLineDash(b.dash);
          ctx.stroke(); ctx.setLineDash([]);
          ctx.restore();
          if (bw >= 38) tx(ctx, b.lbl, bx + bw / 2, ry + 17, { size: 10.5, color: C.WHITE, font: 'mono', bold: b.col === K.oom });
        }

        facts(ctx, 42, 356, 420, [
          ['H100 max warps / SM', '64 warps (2,048 threads)', K.fwd],
          ['Registers per SM', '65,536 x 32-bit (256 KB)', K.opt],
          ['Shared mem / SM', 'up to 228 KB', K.sram],
        ], { title: 'SM Occupancy Resource Limits', size: 11.5, lh: 21 });

        facts(ctx, 480, 356, 434, [
          ['Too many regs / thread', 'fewer warps -> stalls', K.oom],
          ['Zero-cost warp switch', 'each warp keeps own regs', K.ok],
          ['Block size rule', 'multiple of 32 (128-256)', K.hi],
        ], { title: 'Why Resource Sizing Matters (tile 43)', size: 11.5, lh: 21 });
      });
    }, { st: 0 });

    const n = note(s, 'Unlike CPUs that rely on giant caches and out-of-order buffers, GPUs hide ~400-cycle HBM latency by keeping many warps resident on every SM.');
    s.step('Warp 0 issues a long-latency HBM load; because every resident warp holds its own register slice, the scheduler switches to Warp 1 in one cycle.', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('Warps 1, 2, and 3 execute math instructions while Warp 0 waits on HBM, keeping the SM compute pipelines busy every cycle.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      say(t, n, 'By the time Warp 0 receives its HBM data, Warps 1 through 3 have filled every execution slot without a single idle cycle.');
    });
    s.step('At full latency hiding, SM execution utilization stays near 100% as long as enough warps remain eligible to issue.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Now watch what happens if a kernel allocates too many registers or too much shared memory per block, collapsing occupancy.');
    });
    s.step('With only one resident warp per sub-partition, every HBM load exposes its full ~400-cycle latency as dead stall cycles.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      say(t, n, 'When no backup warp is ready, the execution units sit idle waiting on off-chip DRAM (Stall Long Scoreboard).');
    });
    s.step('Kernel authors balance occupancy against per-thread reuse: enough warps to hide latency, enough registers and SRAM per block to reuse data.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Sizing blocks as multiples of 32 threads and respecting the 256 KB register and 228 KB SRAM caps per SM sets achievable throughput.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 3: Memory Coalescing in CUDA Matmul (5 steps, st = 0..4, with code)
   * ========================================================================== */
  function sceneCoalescing() {
    const s = new Scene('#s-coalescing', {
      code: {
        title: 'CUDA Matmul: Naive vs Coalesced (tiles 45–46)',
        lang: 'c',
        lines: [
          ['1', '// Naive 2D block: warp varies x (rows of A)'],
          ['2', 'int x = blockIdx.x * blockDim.x + threadIdx.x;'],
          ['3', 'int y = blockIdx.y * blockDim.y + threadIdx.y;'],
          ['4', '// Coalesced 1D block: warp varies y (cols of B)'],
          ['5', 'int x = blockIdx.x * B + threadIdx.x / B;'],
          ['6', 'int y = blockIdx.y * B + threadIdx.x % B;'],
          ['7', 'for (int i = 0; i < K; ++i)'],
          ['8', '  tmp += A[x * K + i] * B[i * N + y];'],
          ['9', 'C[x * N + y] = tmp;'],
        ],
        vars: { x: K.oom, y: K.ok, A: K.fwd, B: K.bwd, C: K.sram },
      },
    });
    title(s, 'Memory Coalescing: 32-Byte Sectors in Row-Major Matmul');

    const L = layer(s, (ctx, p) => {
      const coalesced = clamp(R(p, 1, 2));

      // Top left panel: 8 representative warp lanes pointing into DRAM cache lines
      panel(ctx, 24, 52, 572, 214, {
        color: coalesced > 0.5 ? K.ok : K.oom,
        title: coalesced > 0.5 ? 'Coalesced Warp Access (4 Sectors of 32 B = 1 Cache Line)' : 'Uncoalesced Warp Access (Stride K Across Rows of A)',
        titleColor: coalesced > 0.5 ? K.ok : K.oom,
        fill: coalesced > 0.5 ? K.ok : K.oom, fillAlpha: 0.03,
      });

      const tx0 = 42, ty = 84, tw = 56, tGap = 10;
      for (let t = 0; t < 8; t++) {
        const bx = tx0 + t * (tw + tGap);
        const lbl = coalesced > 0.5 ? `y=${t}` : `x=${t}`;
        box(ctx, bx, ty, tw, 32, `T${t}`, coalesced > 0.5 ? K.ok : K.oom, {
          size: 11.5, bold: true, sub: lbl, subSize: 10, fillAlpha: 0.22,
        });
      }

      const memY = 156;
      if (coalesced < 0.5) {
        for (let t = 0; t < 8; t++) {
          const lx = tx0 + t * (tw + tGap);
          ctx.save();
          ctx.fillStyle = '#141720'; ctx.fillRect(lx, memY, tw, 40);
          ctx.fillStyle = K.oom; ctx.globalAlpha *= 0.72; ctx.fillRect(lx + 2, memY + 3, 12, 34);
          ctx.globalAlpha = 1; ctx.strokeStyle = K.oom; ctx.lineWidth = 1.4; ctx.setLineDash([4, 2]);
          ctx.strokeRect(lx, memY, tw, 40); ctx.setLineDash([]);
          ctx.restore();
          tx(ctx, `A[${t},0]`, lx + tw / 2, memY + 52, { size: 10, color: K.oom, font: 'mono' });
          vec(ctx, lx + tw / 2, ty + 33, lx + 8, memY - 2, K.oom, { width: 1.7, head: 6 });
        }
        tx(ctx, 'Row-major Global Memory (each dashed box = one 32-byte sector)', 310, 230, { size: 10.5, color: C.GREY_B });
        tx(ctx, '32 lanes hit 32 separate sectors: 128 of 1,024 fetched bytes used (87.5% wasted)', 310, 250, { size: 11, color: K.oom, bold: true });
      } else {
        const lineX = 64, lineW = 492;
        ctx.save();
        rrect(ctx, lineX, memY, lineW, 40, 5);
        ctx.fillStyle = K.ok; ctx.globalAlpha *= 0.24; ctx.fill();
        ctx.globalAlpha = 1; ctx.strokeStyle = K.ok; ctx.lineWidth = 2; ctx.setLineDash([5, 3]); ctx.stroke(); ctx.setLineDash([]);
        ctx.restore();
        const segW = lineW / 8;
        for (let t = 0; t < 8; t++) {
          const sx = lineX + t * segW;
          if (t > 0) seg(ctx, sx, memY, sx, memY + 40, '#0b1812', { width: 1.2 });
          tx(ctx, `B[i,${t}]`, sx + segW / 2, memY + 21, { size: 10.5, color: C.WHITE, font: 'mono' });
          vec(ctx, tx0 + t * (tw + tGap) + tw / 2, ty + 33, sx + segW / 2, memY - 2, K.ok, { width: 1.7, head: 6 });
        }
        tx(ctx, 'Row-major Global Memory (dashed box = one 32-byte sector, 8 of the 32 lanes)', 310, 230, { size: 10.5, color: C.GREY_B });
        tx(ctx, 'All 32 lanes fill 4 sectors, one 128 B line (100% used; A[x,i] broadcasts)', 310, 250, { size: 11, color: K.ok, bold: true });
      }

      // Top right panel: 4x4 row-major matrix visual showing warp footprint on A vs B
      panel(ctx, 612, 52, 324, 214, { color: C.GREY_D, title: 'Row-Major Matrix Footprint (tile 46)', fill: K.fwd, fillAlpha: 0.03 });
      const mx = 684, my = 96, cell = 38;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const hit = coalesced < 0.5 ? (c === 0) : (r === 1);
          const col = coalesced < 0.5 ? K.oom : K.ok;
          ctx.save();
          ctx.fillStyle = hit ? col : '#121620';
          ctx.globalAlpha *= hit ? 0.42 : 1;
          ctx.fillRect(mx + c * cell, my + r * cell, cell - 2, cell - 2);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = hit ? col : C.GREY_D;
          ctx.lineWidth = hit ? 1.8 : 0.9;
          ctx.strokeRect(mx + c * cell, my + r * cell, cell - 2, cell - 2);
          ctx.restore();
          tx(ctx, `${r},${c}`, mx + c * cell + cell / 2 - 1, my + r * cell + cell / 2, { size: 10.5, color: hit ? C.WHITE : C.GREY_C, font: 'mono' });
        }
      }
      tx(ctx, coalesced < 0.5 ? 'Column walk down A: stride K' : 'Row walk across B: stride 1', 774, 254, {
        size: 11.5, color: coalesced < 0.5 ? K.oom : K.ok, bold: true,
      });

      // Bottom left: Playbook ncu Memory Throughput jump (24.85 -> 234.57 GB/s)
      panel(ctx, 24, 278, 572, 184, { color: C.GREY_D, title: 'Playbook ncu Profile (tiles 45–46) & Apple M3 Max Verification', fill: K.fwd, fillAlpha: 0.03 });
      const barReveal = clamp(R(p, 2, 3));
      const rows = [
        { lbl: 'Naive 2D (ncu)', val: 24.85, max: 260, col: K.oom, txt: '24.85 GB/s (84.85% excess)' },
        { lbl: 'Coalesced 1D', val: 234.57 * barReveal, max: 260, col: K.ok, txt: '234.57 GB/s (9.44x gain)', show: barReveal }, // bar and value come together, in step 4
      ];
      rows.forEach((r, idx) => {
        const by = 314 + idx * 42;
        tx(ctx, r.lbl, 142, by + 13, { size: 11.5, color: r.col, align: 'right', bold: true });
        ctx.save();
        ctx.fillStyle = '#121620'; ctx.fillRect(150, by, 236, 24);
        ctx.fillStyle = r.col; ctx.globalAlpha *= 0.72; ctx.fillRect(150, by, (r.val / r.max) * 236, 24);
        ctx.globalAlpha = 1; ctx.strokeStyle = r.col; ctx.strokeRect(150, by, 236, 24);
        ctx.restore();
        fade(ctx, r.show ?? 1, () => tx(ctx, r.txt, 394, by + 13, { size: 11, color: C.WHITE, align: 'left', font: 'mono' }));
      });

      fade(ctx, G(p, 3), () => {
        const cb = D.c_bench || { STRIDE1_MS: 3.79, STRIDE32_MS: 6.71, STRIDE1_GBPS: 70.8, STRIDE32_GBPS: 1.25 };
        box(ctx, 40, 404, 540, 44, `M3 Max CPU, same 268 MB buffer: all floats ${cb.STRIDE1_MS.toFixed(2)} ms, every 32nd ${cb.STRIDE32_MS.toFixed(2)} ms`, K.hi, {
          size: 11.5, fillAlpha: 0.14,
          sub: `Useful bandwidth ${cb.STRIDE1_GBPS.toFixed(1)} vs ${cb.STRIDE32_GBPS.toFixed(2)} GB/s: a CPU fetches whole 128 B lines, a CUDA warp 32 B sectors`, subSize: 10.5, subColor: C.GREY_A,
        });
      });

      // Bottom right: Stride efficiency table
      facts(ctx, 612, 278, 324, [
        ['Stride 1 (32 floats)', '4 sectors (100%)', K.ok],
        ['Stride 2', '8 sectors (50%)', K.fwd],
        ['Stride 8', '32 sectors (12.5%)', K.comm],
        ['Stride 32', '32 sectors (12.5%)', K.oom],
        ['Untiled FP32, no cache', '0.25 FLOP/B', K.hi],
      ], { title: 'Sectors Fetched per FP32 Warp', size: 11.5, lh: 26 });
    }, { st: 0 });

    const n = note(s, 'The GPU fetches memory in 32-byte sectors; coalescing packs a 32-thread warp into 4 of them instead of 32.');
    s.step('Naive 2D indexing binds threadIdx.x to row index x, so consecutive warp lanes read A[0,i], A[1,i], ..., A[31,i] stride K apart.', {
      hl: ['1', '2', '3', '8'], tok: ['x', 'A'],
      watch: { 'threadIdx.x': '0..31', 'x (row)': '0..31', 'sectors': '32 (87.5% wasted)' },
      trace: 'Lane <i>t</i> reads <i>A</i>[<i>t</i>·<i>K</i> + <i>i</i>]: stride <i>K</i> forces 32 fetches\n(32 B each; ncu counts 84.85% excess with <i>B</i> included).',
    }, t => { t.to(L, { st: 0 }, { dur: 0.1 }); });

    s.step('Because row-major rows lie K floats apart, naive matmul achieves only 24.85 GB/s in the playbook ncu profile.', {
      hl: ['2', '8', '9'], tok: ['x', 'A', 'C'],
      watch: { 'ncu BW': '24.85 GB/s', 'excess sectors': '84.85%', 'C store': 'strided N' },
      trace: 'Both reads of <i>A</i> and stores to <i>C</i> miss coalescing\nwhenever consecutive warp lanes hold different rows <i>x</i>.',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'In row-major layout, A[x, i] and A[x+1, i] sit K elements apart: one warp instruction triggers 32 sector fetches where 4 would do.');
    });

    s.step('Swapping to 1D block remapping (x = blockIdx.x*B + threadIdx.x/B, y = blockIdx.y*B + threadIdx.x%B) makes consecutive lanes vary column y.', {
      hl: ['4', '5', '6', '8'], tok: ['y', 'B', 'C'],
      watch: { 'threadIdx.x': '0..31', 'y (col)': '0..31', 'sectors': '4 (100% useful)' },
      trace: 'Warp shares one row <i>x</i> (broadcast <i>A</i>[<i>x</i>,<i>i</i>]) and reads\ncontiguous <i>B</i>[<i>i</i>, 0..31] in 4 adjacent 32 B sectors.',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Now all 32 threads in a warp access adjacent floats B[i, y..y+31] and write adjacent C[x, y..y+31] in 4 adjacent sectors.');
    });

    s.step('In the playbook ncu profile, that two-line index change jumps memory throughput 9.44x from 24.85 GB/s to 234.57 GB/s.', {
      hl: ['5', '6', '9'], tok: ['y', 'B', 'C'],
      watch: { 'ncu BW': '234.57 GB/s', 'speedup': '~10x', 'uncoalesced': '0 warnings' },
      trace: 'Coalesced throughput jumps 24.85 → 234.57 GB/s (9.44×),\ncutting matmul kernel runtime by roughly 10×.',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      const cb3 = D.c_bench || { STRIDE1_MS: 3.79, STRIDE32_MS: 6.71 };
      say(t, n, `On our M3 Max CPU, reading one float per 128-byte line takes ${cb3.STRIDE32_MS.toFixed(2)} ms, no less than the ${cb3.STRIDE1_MS.toFixed(2)} ms for all 32 of them.`);
    });

    s.step('Yet the coalesced kernel still issues global loads of A and B for every output element: next we tile A and B into fast SM shared memory.', {
      hl: ['7', '8'], tok: ['A', 'B'],
      watch: { 'AI (untiled)': '0.25 FLOP/B', 'H100 FP32 ridge': '20.0 FLOP/B', 'next step': 'SRAM tiling' },
      trace: 'Without caches each FMA costs 8 B (0.25 FLOP/B);\ntiling guarantees <i>B</i><sub>t</sub>-fold reuse.',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Without cache hits an untiled FP32 matmul sits at 0.25 FLOP/B; tiling in SRAM raises that bound by a factor of B.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 4: Shared-Memory Tiling & Thread Coarsening (5 steps, st = 0..4)
   * ========================================================================== */
  function sceneTilingCoarsen() {
    const s = new Scene('#s-tiling-coarsen');
    title(s, 'Shared-Memory Tiling (O(B) Reuse) and Thread Coarsening (Fewer SRAM Loads)');
    const L = layer(s, (ctx, p) => {
      panel(ctx, 24, 52, 456, 408, { color: C.GREY_D, title: 'Cooperative Tile Load Into SM Shared Memory', fill: K.sram, fillAlpha: 0.03 });

      const kStep = p.st < 0.5 ? 0 : p.st < 1.5 ? 1 : 2;
      const drawMat = (mx, my, sz, rows, cols, label, col, hiR, hiC) => {
        const cw = sz / cols, ch = sz / rows;
        tx(ctx, label, mx + sz / 2, my - 10, { size: 12.5, color: col, bold: true });
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const isHi = (hiR === r && (hiC === c || hiC === -1)) || (hiC === c && hiR === -1);
            const isActive = (hiR === r && hiC === c);
            ctx.save();
            ctx.fillStyle = isActive ? K.hi : isHi ? col : '#121620';
            ctx.globalAlpha *= isActive ? 0.55 : isHi ? 0.28 : 1;
            ctx.fillRect(mx + c * cw + 1, my + r * ch + 1, cw - 2, ch - 2);
            ctx.globalAlpha = 1;
            ctx.strokeStyle = isActive ? K.hi : C.GREY_D;
            ctx.lineWidth = isActive ? 1.8 : 0.9;
            ctx.strokeRect(mx + c * cw + 1, my + r * ch + 1, cw - 2, ch - 2);
            ctx.restore();
          }
        }
      };

      drawMat(48, 102, 104, 4, 4, 'A (M x K)', K.fwd, 1, kStep);
      drawMat(194, 102, 104, 4, 4, 'B (K x N)', K.bwd, kStep, 2);
      drawMat(342, 102, 104, 4, 4, 'C (M x N)', K.ok, 1, 2);
      tx(ctx, '×', 173, 154, { size: 18, color: C.GREY_A });
      tx(ctx, '=', 320, 154, { size: 18, color: C.GREY_A });

      panel(ctx, 44, 224, 416, 94, { color: K.sram, title: 'SM Shared Memory (__shared__ SRAM) + __syncthreads()', titleColor: K.sram, fill: K.sram, fillAlpha: 0.06 });
      box(ctx, 64, 260, 140, 44, 'sharedA [B x B]', K.fwd, { size: 12, sub: `Tile (1, ${kStep})`, subSize: 10.5 });
      box(ctx, 222, 260, 140, 44, 'sharedB [B x B]', K.bwd, { size: 12, sub: `Tile (${kStep}, 2)`, subSize: 10.5 });
      tx(ctx, '→ sum', 408, 282, { size: 13, color: K.ok, bold: true });
      vec(ctx, 48 + kStep * 26 + 13, 154, 134, 222, K.fwd, { width: 1.5, head: 6, dash: [3, 2] });
      vec(ctx, 194 + 2 * 26 + 13, 128 + kStep * 26, 292, 222, K.bwd, { width: 1.5, head: 6, dash: [3, 2] });

      const cAlpha = G(p, 3);
      if (cAlpha < 0.1) {
        facts(ctx, 44, 332, 416, [
          ['HBM loads per B x B tile', '2 B² elements', K.oom],
          ['FLOPs per B x B tile', '2 B³ operations', K.ok],
          ['Arithmetic intensity', 'B/4 (FP32) or B/2 (BF16)', K.hi],
          ['Playbook ncu tiled result', '410 GB/s, 6.6 TFLOP/s', K.sram],
        ], { title: 'Tiling Multiplies Reuse by Tile Side B', size: 11.5, lh: 22 });
      } else {
        fade(ctx, cAlpha, () => {
          panel(ctx, 44, 330, 416, 128, { color: K.opt, title: 'Thread Coarsening: 4 x 4 Register Tile per Thread', titleColor: K.opt, fill: K.opt, fillAlpha: 0.05 });
          const rx = 104, ry = 382, cs = 14;
          for (let i = 0; i < 4; i++) {
            box(ctx, rx - 22, ry + i * cs, 16, cs - 2, '', K.fwd, { fillAlpha: 0.45, radius: 2 });
            box(ctx, rx + i * cs, ry - 18, cs - 2, 14, '', K.bwd, { fillAlpha: 0.45, radius: 2 });
            for (let j = 0; j < 4; j++) {
              box(ctx, rx + j * cs, ry + i * cs, cs - 2, cs - 2, '', K.opt, { fillAlpha: 0.35, radius: 2 });
            }
          }
          tx(ctx, '4 A', rx - 14, ry + 63, { size: 10, color: K.fwd });
          tx(ctx, '4 B', rx + 69, ry - 10, { size: 10, color: K.bwd });
          facts(ctx, 192, 360, 256, [
            ['1x1 thread', '2.00 / FMA', K.oom],
            ['4x4 coarsened', '0.50 / FMA (4x)', K.ok],
            ['8x8 coarsened', '0.25 / FMA (8x)', K.hi],
          ], { size: 11, lh: 22, color: C.GREY_D });
        });
      }

      // Top right: Roofline AI scaling with B_t (yr up to 4000 >= 4x highest roof 989)
      panel(ctx, 496, 52, 440, 210, { color: C.GREY_D, title: 'H100 Roofline vs Tile Size B (BF16, no-cache model)', fill: K.fwd, fillAlpha: 0.02 });
      const P = axes({
        x: 552, y: 84, w: 364, h: 136,
        xr: [0.25, 1024], yr: [1, 4000], logx: true, logy: true,
        xt: [0.5, 4, 32, 256, 1024], yt: [1, 10, 100, 1000],
        fx: v => String(v), fy: v => String(v),
        xlab: 'Arithmetic Intensity (FLOP / B)', ylab: 'TFLOP/s', ylabDx: 38,
      });
      P.draw(ctx);
      clipPlot(ctx, P, () => {
        polyline(ctx, P, [[0.25, 0.25 * 3.35], [295.22, 989], [1024, 989]], K.ok, { width: 2.3 });
        polyline(ctx, P, [[0.25, 0.25 * 3.35], [20.0, 67], [1024, 67]], K.fwd, { width: 1.6, dash: [5, 3] });
        seg(ctx, P.X(295.22), P.y, P.X(295.22), P.y + P.h, K.hi, { width: 1.2, dash: [4, 3] });
        const pts = [[0.5, 1.675, 'B=1'], [8, 26.8, 'B=16'], [32, 107.2, 'B=64'], [128, 428.8, 'B=256']];
        const showK = Math.min(4, 1 + Math.floor(p.st));
        for (let i = 0; i < showK; i++) {
          const [ai, tf, lbl] = pts[i];
          dot(ctx, P.X(ai), P.Y(tf), K.hi, 4.5);
          tx(ctx, lbl, P.X(ai), P.Y(tf) - 12, { size: 10.5, color: K.hi, font: 'mono' });
        }
        tx(ctx, 'BF16 989', P.X(540), P.Y(1750), { size: 10.5, color: K.ok, bold: true });
        tx(ctx, 'FP32 67', P.X(540), P.Y(120), { size: 10, color: K.fwd });
      });

      panel(ctx, 496, 274, 440, 186, { color: C.GREY_D, title: 'Playbook ncu Warp Stall Reasons (0–10 cyc/warp, tile 47)', fill: K.oom, fillAlpha: 0.03 });
      const stalls = [
        { name: 'Stall MIO Throttle', cyc: 9.2, col: K.oom },
        { name: 'Stall Not Selected', cyc: 6.0, col: K.comm },
        { name: 'Stall Barrier', cyc: 4.2, col: K.bwd },
        { name: 'Stall Long Scoreboard', cyc: 3.6, col: K.fwd },
        { name: 'Stall Wait', cyc: 2.0, col: C.GREY_B },
      ];
      fade(ctx, G(p, 2), () => {
        stalls.forEach((st, idx) => {
          const by = 308 + idx * 28;
          const bw = (st.cyc / 10.0) * 218;
          tx(ctx, st.name, 648, by + 10, { size: 11, color: idx === 0 ? K.oom : C.GREY_A, align: 'right', bold: idx === 0 });
          ctx.save();
          ctx.fillStyle = '#121620'; ctx.fillRect(656, by + 1, 218, 17);
          ctx.fillStyle = st.col; ctx.globalAlpha *= 0.78; ctx.fillRect(656, by + 1, bw, 17);
          ctx.globalAlpha = 1; ctx.strokeStyle = st.col; ctx.strokeRect(656, by + 1, 218, 17);
          ctx.restore();
          tx(ctx, `${st.cyc.toFixed(1)}`, 882, by + 10, { size: 11, color: C.WHITE, align: 'left', font: 'mono' });
        });
        tx(ctx, 'MIO = instruction queue used by shared-memory loads', 716, 450, { size: 10.5, color: K.hi });
      });
    }, { st: 0 });

    const n = note(s, 'Tiling loads a B x B block of A and B into fast SM shared memory once, letting B threads reuse every loaded float before advancing.');
    s.step('Threads in a block cooperatively load tile (1, 0) of A and tile (0, 2) of B into __shared__ SRAM, raising the no-cache intensity from 0.5 to B/2 FLOP/B.', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('After __syncthreads(), every thread accumulates its partial dot product from SRAM, then slides to the next K-tile across the inner loop.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      say(t, n, 'Each step advances A right and B down by B columns/rows; in the playbook run tiling reaches 410 GB/s and cuts runtime 43%, moving about the same HBM bytes faster.');
    });
    s.step('Even after tiling, ncu warp-stall profiling (tile 47, 0 to 10 axis) reveals a new ceiling: Stall MIO Throttle dominates at ~9.2 cycles/warp.', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Every 1x1 thread issues two shared-memory loads per FMA; the playbook blames these for filling the MIO instruction queue.');
    });
    s.step('Thread coarsening assigns each thread a 4x4 (or 8x8) output register tile, cutting shared-memory loads per FMA from 2.0 down to 0.50 (or 0.25).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      say(t, n, 'Loading 4 values from A and 4 from B into registers feeds 16 FMAs, so the thread issues 4x fewer shared-memory loads per FMA.');
    });
    s.step("Combining SRAM tiles, L2 reuse, and register tiles on the Tensor Cores is how GEMMs get past H100's 295.2 FLOP/B BF16 ridge point.", t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Real production GEMMs (cuBLAS, CUTLASS, Triton) stack all three levels: coalesced HBM loads, SRAM tiles, and coarsened register accumulators.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 5: Warp Control Divergence vs Predication (4 steps, st = 0..3)
   * ========================================================================== */
  function sceneDivergence() {
    const s = new Scene('#s-divergence');
    title(s, 'SIMT Control Divergence: Serialized Warp Masks vs Branchless Predication');
    const L = layer(s, (ctx, p) => {
      const mode = Math.round(clamp(p.st, 0, 3));
      const titles = [
        'Uniform Warp (k = 1): All 32 Threads Execute Same Instruction (100% Efficiency)',
        '2-Way Divergent if/else (k = 2): Hardware Serializes Both Paths (50% Efficiency)',
        '4-Way Divergent Switch (k = 4): Four Serial Passes, 24 Lanes Masked Off (25%)',
        'Branchless Predication (tl.where / Warp-Aligned Layout): 100% Lane Utilization',
      ];
      const cols = [K.ok, K.comm, K.oom, K.ok];
      panel(ctx, 26, 54, 908, 280, { color: cols[mode], title: titles[mode], titleColor: cols[mode], fill: cols[mode], fillAlpha: 0.03 });

      const lx0 = 128, laneW = 23, laneGap = 1.5;
      tx(ctx, 'Warp lanes 0..31', lx0 + 16 * (laneW + laneGap) - laneGap / 2, 88, { size: 11.5, color: C.GREY_B });
      for (let t = 0; t < 32; t += 4) {
        tx(ctx, String(t), lx0 + t * (laneW + laneGap) + laneW / 2, 102, { size: 9.5, color: C.GREY_C, font: 'mono' });
      }

      const drawPass = (rowIdx, label, activeFn, col) => {
        const ry = 114 + rowIdx * 48;
        tx(ctx, label, lx0 - 12, ry + 16, { size: 11.5, color: col, align: 'right', bold: true });
        for (let t = 0; t < 32; t++) {
          const active = activeFn(t);
          const bx = lx0 + t * (laneW + laneGap);
          ctx.save();
          ctx.fillStyle = active ? col : '#12151e';
          ctx.globalAlpha *= active ? 0.65 : 1;
          ctx.fillRect(bx, ry, laneW - 1, 32);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = active ? col : '#262b38';
          ctx.lineWidth = 1;
          ctx.strokeRect(bx, ry, laneW - 1, 32);
          ctx.restore();
          tx(ctx, active ? '1' : '·', bx + laneW / 2 - 0.5, ry + 17, { size: 10.5, color: active ? '#000' : C.GREY_D, font: 'mono', bold: active });
        }
      };

      if (mode === 0) {
        drawPass(0, 'Cycle 1 (all)', () => true, K.ok);
        tx(ctx, 'Single program counter issues 1 instruction to all 32 SIMD lanes simultaneously', 480, 232, { size: 13, color: K.ok, bold: true });
      } else if (mode === 1) {
        drawPass(0, 'Pass 1 (if)', t => t % 2 === 0, K.fwd);
        drawPass(1, 'Pass 2 (else)', t => t % 2 === 1, K.bwd);
        tx(ctx, 'Inactive lanes sit masked off during each half: total latency doubles (throughput = 1/2 = 50%)', 480, 260, { size: 12.5, color: K.comm, bold: true });
      } else if (mode === 2) {
        drawPass(0, 'Pass 1 (c=0)', t => t % 4 === 0, K.fwd);
        drawPass(1, 'Pass 2 (c=1)', t => t % 4 === 1, K.bwd);
        drawPass(2, 'Pass 3 (c=2)', t => t % 4 === 2, K.opt);
        drawPass(3, 'Pass 4 (c=3)', t => t % 4 === 3, K.oom);
      } else {
        drawPass(0, 'Predicated', () => true, K.ok);
        box(ctx, 128, 182, 782, 44, 'output = tl.where(x < 0, exp(x) - 1, x)  |  Or align tiles so every warp shares one branch', K.ok, {
          size: 12, font: 'mono', fillAlpha: 0.16,
        });
        tx(ctx, 'No branch serialization: both sides compute cheaply or whole warps skip masked causal tiles together', 480, 260, { size: 12.5, color: K.ok, bold: true });
      }

      const effs = [
        ['Active lanes / cycle', mode === 0 || mode === 3 ? '32 / 32 (100%)' : mode === 1 ? '16 / 32 (50.0%)' : '8 / 32 (25.0%)', cols[mode]],
        ['Serialized passes k', mode === 0 || mode === 3 ? '1 pass' : mode === 1 ? '2 passes' : '4 passes', cols[mode]],
        ['Throughput scaling', '1 / k on divergent block', K.hi],
      ];
      facts(ctx, 26, 348, 444, effs, { title: 'Warp Efficiency Metric', size: 12, lh: 24, color: cols[mode], titleColor: cols[mode] });
      facts(ctx, 490, 348, 444, [
        ['Triton ELU (tile 44)', 'tl.where() avoids branch', K.ok],
        ['Causal FlashAttention', 'skip full upper tiles', K.sram],
        ['Boundary checks', 'only tail warp diverges', K.fwd],
      ], { title: 'Practical Divergence Fixes in LLM Kernels', size: 12, lh: 24 });
    }, { st: 0 });

    const n = note(s, 'A warp shares one instruction fetch unit (SIMT): all 32 lanes execute in lockstep, so diverging branches must serialize.');
    s.step('When every thread in a 32-thread warp takes the same path, all 32 lanes stay active in a single cycle (100% efficiency).', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('An alternating if/else splits the warp into two 16-lane masks; hardware runs Pass 1 then Pass 2 serially, halving throughput to 50%.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Even though only half the threads execute each branch, the warp cannot retire until both serialized passes finish.');
    });
    s.step('A 4-way divergent switch inside a warp serializes into 4 passes with 24 idle lanes per cycle, cutting throughput to 1/4 (25%).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'In general, k-way control divergence within a warp degrades throughput to 1/k on the divergent region.');
    });
    s.step('Replace short branches with branchless predication (tl.where) and align data (such as FlashAttention causal block skipping) to full warps.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'In Triton ELU (tile 44), tl.where evaluates the select without branching; in causal attention, whole blocks above the diagonal skip cleanly.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 6: Fused vs Unfused Kernels: Horace He Diagram (5 steps, st = 0..4)
   * ========================================================================== */
  function sceneFusion() {
    const s = new Scene('#s-fusion');
    title(s, 'Kernel Fusion: Eliminating Intermediate HBM Round-Trips (Horace He Model)');
    const L = layer(s, (ctx, p) => {
      panel(ctx, 24, 52, 444, 306, { color: K.oom, title: 'Unfused: 4 Separate Kernels (11N Elements = 22N BF16 B)', titleColor: K.oom, fill: K.oom, fillAlpha: 0.03 });
      box(ctx, 42, 86, 108, 236, 'HBM3', K.oom, { size: 13, bold: true, fillAlpha: 0.14, sub: '3.35 TB/s', subSize: 10.5 });
      box(ctx, 326, 86, 124, 236, 'SM Compute', K.fwd, { size: 13, bold: true, fillAlpha: 0.14, sub: '989 TFLOP/s', subSize: 10.5 });

      const uSteps = [
        { y: 104, lbl: '1. RMSNorm (rd 2x, wr x_n)', col: K.fwd },
        { y: 154, lbl: '2. SiLU (rd gate, wr silu)', col: K.bwd },
        { y: 204, lbl: '3. Mul (rd silu,up, wr swi)', col: K.opt },
        { y: 254, lbl: '4. Add (rd x_n,swi, wr out)', col: K.comm },
      ];
      const uVis = p.st < 0.5 ? 2 : 4;
      for (let i = 0; i < uVis; i++) {
        const st = uSteps[i];
        vec(ctx, 154, st.y, 320, st.y, st.col, { width: 2.2, head: 7 });
        vec(ctx, 320, st.y + 18, 154, st.y + 18, K.oom, { width: 2.2, head: 7, dash: [4, 2] });
        tx(ctx, st.lbl, 237, st.y - 10, { size: 10.5, color: C.WHITE });
      }
      tx(ctx, '4 kernel launches + 7N redundant intermediate HBM writes/reads', 246, 342, { size: 11, color: K.oom, bold: true });

      fade(ctx, G(p, 2), () => {
        panel(ctx, 492, 52, 444, 306, { color: K.ok, title: 'Fused Single Kernel (4N Elements = 8N BF16 B, 2.75x Less)', titleColor: K.ok, fill: K.ok, fillAlpha: 0.03 });
        box(ctx, 510, 86, 108, 236, 'HBM3', K.sram, { size: 13, bold: true, fillAlpha: 0.14, sub: '1 load + 1 store', subSize: 10 });
        box(ctx, 738, 86, 182, 236, '', K.ok, { fillAlpha: 0.12 });
        tx(ctx, 'SM Registers / SRAM', 829, 102, { size: 12, color: K.ok, bold: true });

        vec(ctx, 622, 122, 734, 122, K.fwd, { width: 2.6, head: 8 });
        tx(ctx, 'Load x, gate, up', 678, 110, { size: 10.5, color: K.fwd, bold: true });
        tx(ctx, '(3N elems)', 678, 136, { size: 10, color: C.GREY_B, font: 'mono' });

        const ops = ['1. RMSNorm(x)', '2. SiLU(gate)', '3. silu * up', '4. x_norm + swi'];
        ops.forEach((op, idx) => {
          const oy = 116 + idx * 44;
          box(ctx, 756, oy, 146, 28, op, K.sram, { size: 11, fillAlpha: 0.24 });
          if (idx < 3) vec(ctx, 829, oy + 29, 829, oy + 43, K.ok, { width: 1.8, head: 5.5 });
        });

        const stU = clamp(R(p, 1, 2));
        vec(ctx, 734, 294, 622, 294, K.ok, { width: 2.6, head: 8, u: stU });
        tx(ctx, 'Store out (1N)', 678, 282, { size: 10.5, color: K.ok, bold: true });
        tx(ctx, '1 kernel launch; intermediates never touch HBM3', 714, 342, { size: 11, color: K.ok, bold: true });
      });

      fade(ctx, G(p, 3), () => {
        const cb = D.c_bench || { UNFUSED_MS: 8.37, UNFUSED_IQR: 0.46, FUSED_MS: 6.51, FUSED_IQR: 0.11, FUSION_SPEEDUP: 1.28 };
        facts(ctx, 24, 368, 444, [
          ['Playbook H100 ELU eager', '~575 GB/s (unfused)', K.oom],
          ['@torch.compile / Triton ELU', '~2,930 GB/s (~5.1x)', K.ok],
          ['RMSNorm+SwiGLU traffic', '22N -> 8N B (2.75x)', K.hi],
        ], { title: 'H100 Memory-Bound Fusion Gains (tiles 43–44, 48)', size: 11.5, lh: 22 });

        facts(ctx, 492, 368, 444, [
          ['M3 Max C Unfused 4-pass', `${cb.UNFUSED_MS.toFixed(2)} ms (IQR ${cb.UNFUSED_IQR.toFixed(2)})`, K.oom],
          ['M3 Max C Fused 1-pass', `${cb.FUSED_MS.toFixed(2)} ms (IQR ${cb.FUSED_IQR.toFixed(2)})`, K.ok],
          ['Measured CPU speedup', `${cb.FUSION_SPEEDUP.toFixed(2)}x (diff 1.19e-7)`, K.hi],
        ], { title: 'Verified Local Apple M3 Max C Benchmark (33.5 MB)', size: 11.5, lh: 22 });
      });
    }, { st: 0 });

    const n = note(s, 'Elementwise chains like RMSNorm, ELU, and SwiGLU have tiny arithmetic intensity (< 2 FLOP/B) and spend almost all time moving bytes to HBM.');
    s.step('In eager PyTorch, each pointwise op launches its own kernel, bouncing every intermediate tensor back and forth to slow HBM3.', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('An unfused 4-pass RMSNorm + SwiGLU + Residual chain moves 11N elements (22N BF16 bytes) across HBM3 despite needing only 3N inputs and 1N output.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      say(t, n, 'Seven out of every eleven HBM transfers in the unfused chain are throwaway intermediate writes and reloads.');
    });
    s.step('A fused kernel loads x, gate, and up once into SM registers/SRAM, runs all four operations in place, and writes out once (4N elements, 2.75x less traffic).', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Keeping intermediates in registers cuts HBM traffic 2.75x and eliminates three kernel launch latencies at the same time.');
    });
    s.step('In the playbook H100 benchmark (tiles 43–44), fusing ELU with @torch.compile or Triton boosts bandwidth from ~575 GB/s to ~2,930 GB/s at N = 16,000.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, "Eager ELU moves 42 bytes per element through five kernels, the fused one 8: a 5.25x traffic cut next to the ~5.1x measured gain.");
    });
    const cb6 = D.c_bench || { FUSION_SPEEDUP: 1.29 };
    s.step(`On our local Apple M3 Max CPU (33.55 MB FP32 tensors exceeding L2), fusing 4 C passes into 1 cuts median latency ${cb6.FUSION_SPEEDUP.toFixed(2)}x with 1.19e-7 max error.`, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Fusion is the foundation for FlashAttention: fuse the entire QK^{T} -> Softmax -> PV pipeline so the N x N matrix never leaves SRAM.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 7: FlashAttention-1 Tiled Online Softmax (5 steps, st = 0..4, code)
   * ========================================================================== */
  function sceneFa1Online() {
    const s = new Scene('#s-fa1-online', {
      code: {
        title: 'FlashAttention-1 (Dao et al., 2022): Outer K,V',
        lang: 'py',
        lines: [
          ['1', 'for j in range(T_c):            # Outer loop: K_j, V_j'],
          ['2', '  load K_j, V_j from HBM -> SRAM'],
          ['3', '  for i in range(T_r):          # Inner loop: Q_i'],
          ['4', '    load Q_i, O_i, m_i, l_i from HBM'],
          ['5', '    S_ij = Q_i @ K_j.T / sqrt(d) # stays in SRAM'],
          ['6', '    m_new = max(m_i, rowmax(S_ij))'],
          ['7', '    P_ij = exp(S_ij - m_new)     # stays in SRAM'],
          ['8', '    l_new = exp(m_i-m_new)*l_i + rowsum(P_ij)'],
          ['9', '    O_i = rescale(O_i) + (P_ij @ V_j) / l_new'],
          ['10', '   write O_i, m_i, l_i back to HBM  # extra traffic'],
        ],
        vars: { Q_i: K.fwd, K_j: K.bwd, V_j: K.bwd, S_ij: K.sram, P_ij: K.sram, O_i: K.ok, m_i: K.hi, l_i: K.opt },
      },
    });
    title(s, 'FlashAttention-1: SRAM Tiling Eliminates O(N^{2}) HBM Materialization');

    const L = layer(s, (ctx, p) => {
      const st = Math.round(clamp(p.st, 0, 4));
      // Left 580px: HBM vs SRAM dataflow + verified trace
      panel(ctx, 24, 52, 578, 148, { color: K.oom, title: 'GPU HBM3 (80 GB, 3.35 TB/s): Never Stores N x N Matrix S or P', titleColor: K.oom, fill: K.oom, fillAlpha: 0.03 });
      box(ctx, 40, 90, 108, 48, 'Q (N x d)', K.fwd, { size: 12, sub: 'B_{r} tiles', subSize: 10 });
      box(ctx, 162, 90, 110, 48, 'K, V (N x d)', K.bwd, { size: 12, sub: st <= 1 ? 'j = 0 active' : 'j = 1 active', subSize: 10, width: 2.2 });
      box(ctx, 286, 90, 140, 48, 'O (N x d) + m, l', st === 4 ? K.oom : K.ok, { size: 11.5, sub: st === 4 ? 'R+W every j' : 'updated in HBM', subSize: 10 });
      box(ctx, 440, 90, 146, 48, 'S, P (N x N)', C.GREY_C, { size: 12, fillAlpha: 0.06, dash: [4, 3], sub: 'Skipped in HBM', subColor: K.oom, subSize: 10 });
      seg(ctx, 444, 94, 582, 134, K.oom, { width: 2 });
      seg(ctx, 582, 94, 444, 134, K.oom, { width: 2 });

      vec(ctx, 94, 140, 94, 222, K.fwd, { width: 2, head: 7 });
      vec(ctx, 217, 140, 217, 222, K.bwd, { width: 2, head: 7 });
      vec(ctx, 342, 140, 342, 222, K.ok, { width: 1.8, head: 6.5, dash: [3, 2] });
      vec(ctx, 370, 222, 370, 140, K.oom, { width: 2.2, head: 7 });
      tx(ctx, 'R+W O_{i} on every j', 462, 182, { size: 10.5, color: K.oom, bold: true });

      panel(ctx, 24, 224, 578, 116, { color: K.sram, title: 'On-Chip SM SRAM (228 KiB/SM, ~33 TB/s): Compute S_{ij} -> P_{ij} -> O_{i}', titleColor: K.sram, fill: K.sram, fillAlpha: 0.06 });
      box(ctx, 40, 262, 102, 60, 'Q_{i}, K_{j}', K.fwd, { size: 12, sub: 'loaded tile', subSize: 10 });
      vec(ctx, 144, 292, 166, 292, K.sram, { width: 2, head: 6 });
      box(ctx, 170, 262, 126, 60, 'S_{ij} = Q_{i}K_{j}^{T}/2', K.sram, {
        size: 11.5, bold: true,
        sub: st <= 1 ? '[1.0, 0.0]' : '[2.0, 1.0]', subFont: 'mono', subSize: 11, subColor: K.hi,
      });
      vec(ctx, 298, 292, 320, 292, K.sram, { width: 2, head: 6 });
      box(ctx, 324, 262, 124, 60, 'P_{ij} = exp(S−m)', K.opt, {
        size: 11.5,
        sub: '[1.00, 0.37]', subFont: 'mono', subSize: 11, subColor: C.WHITE,
      });
      vec(ctx, 450, 292, 472, 292, K.ok, { width: 2, head: 6 });
      box(ctx, 476, 262, 110, 60, 'O_{i} rescaled', K.ok, {
        size: 11.5, bold: true,
        sub: st <= 1 ? '[0.73, 0.54]' : '[2.00, 1.27]', subFont: 'mono', subSize: 10.5, subColor: K.hi,
      });

      const ht = D.hand_trace || { m0: 1, l0: 1.3679, m1: 2, alpha1: 0.3679, l1: 1.8711, o_final: [1.9966, 1.2689], err_fa2: 2.22e-16 };
      const errStr = (ht.err_fa2 != null ? ht.err_fa2 : 2.22e-16).toExponential(2);
      facts(ctx, 24, 352, 578, [
        ['Block j=0 (K_{0}, V_{0})', `S=[1, 0], m0=${ht.m0.toFixed(1)}, l0=${ht.l0.toFixed(4)}`, K.fwd],
        ['Block j=1 (K_{1}, V_{1})', `S=[2, 1], m1=${ht.m1.toFixed(1)}, alpha=${ht.alpha1.toFixed(4)}`, st >= 2 ? K.hi : C.GREY_C],
        ['Online merged result', `l1=${ht.l1.toFixed(4)}, O=[${ht.o_final[0].toFixed(4)}, ${ht.o_final[1].toFixed(4)}]`, st >= 3 ? K.ok : C.GREY_C],
      ], { title: `Verified Exact Online-Softmax Trace (${errStr} FP64 Error vs Dense)`, size: 11.5, lh: 24 });

      // Right 318px panel: FA-1 Outer-K,V Traversal Grid + Memory Reduction Card
      panel(ctx, 618, 52, 318, 224, { color: C.GREY_D, title: 'FA-1 Loop Order: Column-Major (Outer j)', fill: K.bwd, fillAlpha: 0.03 });
      const gx = 696, gy = 98, cs = 36;
      tx(ctx, 'K, V blocks j (outer)', gx + 72, gy - 12, { size: 11, color: K.bwd, bold: true });
      for (let i = 0; i < 4; i++) {
        tx(ctx, `Q${i}`, gx - 16, gy + i * cs + 18, { size: 10.5, color: K.fwd, font: 'mono' });
        for (let j = 0; j < 4; j++) {
          const activeCol = (st <= 1 && j === 0) || (st >= 2 && j === 1);
          ctx.save();
          ctx.fillStyle = activeCol ? K.bwd : '#121620';
          ctx.globalAlpha *= activeCol ? 0.36 : 1;
          ctx.fillRect(gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = activeCol ? K.bwd : C.GREY_D;
          ctx.strokeRect(gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2);
          ctx.restore();
          tx(ctx, `${j * 4 + i + 1}`, gx + j * cs + cs / 2, gy + i * cs + cs / 2 + 1, { size: 10, color: activeCol ? C.WHITE : C.GREY_C, font: 'mono' });
        }
      }
      const ax = gx + (st >= 2 ? 1 : 0) * cs + 8; // in the active column, left of its digits
      vec(ctx, ax, gy + 6, ax, gy + 138, K.hi, { width: 1.8, head: 6 });
      tx(ctx, 'Walks down Q_{i} -> rewrites O_{i} each j', 777, 260, { size: 11, color: st === 4 ? K.oom : C.GREY_A, bold: st === 4 });

      facts(ctx, 618, 288, 318, [
        ['Standard peak HBM', 'O(N²): 17.25 GB @64K', K.oom],
        ['FA-1 peak (m,l)', '67.6 MB (255x; FA-2: 67.4)', K.ok],
        ['FA-1 HBM traffic', '(2 + 3 T_{c}) Nd elems', K.comm],
        ['A100 Fig. 1 speedup', '7.6x on GPT-2 attn', K.hi],
      ], { title: 'FlashAttention-1 Complexity (tile 49)', size: 11.5, lh: 26, valueFont: 'sans' });
    }, { st: 0 });

    const n = note(s, 'FlashAttention-1 never writes S or P to HBM: it tiles Q, K, V into SM SRAM and maintains running (m_i, l_i) to keep softmax exact.');
    s.step('Outer step j=0 loads K_0, V_0 from HBM to SRAM and computes S_0 = [1.0, 0.0] completely on-chip with zero N x N HBM writes.', {
      hl: ['1', '2', '4', '5'], tok: ['K_j', 'V_j', 'Q_i', 'S_ij'],
      watch: { j: '0', 'S_0': '[1.0, 0.0]', 'm_0': '1.000', 'l_0': '1.368' },
      trace: 'Block 0: <i>m</i><sub>0</sub> = 1, <i>l</i><sub>0</sub> = 1 + <i>e</i><sup>−1</sup> = 1.3679,\n<i>O</i><sub>0</sub> = [0.7311, 0.5379].',
    }, t => { t.to(L, { st: 0 }, { dur: 0.1 }); });

    s.step('Because <i>S</i><sub>0</sub> and <i>P</i><sub>0</sub> stay in SRAM, peak attention memory drops from <i>O</i>(<i>N</i><sup>2</sup>) to <i>O</i>(<i>N</i>) while writing updated <i>O</i><sub>0</sub>, <i>m</i><sub>0</sub>, <i>l</i><sub>0</sub> back to HBM.', {
      hl: ['6', '7', '8', '9', '10'], tok: ['P_ij', 'O_i', 'm_i', 'l_i'],
      watch: { 'P_0': '[1.00, 0.368]', 'O_0': '[0.731, 0.538]', 'HBM S,P': '0 B' },
      trace: 'FA-1 writes normalized <i>O</i><sub>0</sub>, <i>m</i><sub>0</sub>, <i>l</i><sub>0</sub> back to HBM\nbefore advancing to <i>j</i> = 1.',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'After block j=0, HBM stores only the O(N) running output O_{i} and row statistics (m_{i}, l_{i}), never the quadratic score matrix.');
    });

    s.step('Outer step j=1 loads K_1, V_1 (scores [2.0, 1.0]); the new row max m_1 = 2.0 rescales prior history by alpha = exp(1 - 2) = 0.3679.', {
      hl: ['1', '2', '5', '6', '8'], tok: ['K_j', 'S_ij', 'm_i', 'l_i'],
      watch: { j: '1', 'S_1': '[2.0, 1.0]', 'm_new': '2.000', 'alpha': '0.3679' },
      trace: 'Rescale factor <i>α</i> = exp(<i>m</i><sub>0</sub> − <i>m</i><sub>1</sub>) = <i>e</i><sup>−1</sup> = 0.3679\naligns block 0 to baseline <i>m</i><sub>1</sub> = 2.',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Multiplying the previous sum l_{0} and output O_{0} by alpha = exp(m_{old} - m_{new}) restores exact global softmax weights on the fly.');
    });

    s.step('Merging block 1 gives l_1 = (1 + e^-1)^2 = 1.8711 and O = [1.9966, 1.2689], matching full dense softmax to machine precision (2.22e-16).', {
      hl: ['8', '9'], tok: ['l_i', 'O_i'],
      watch: { 'l_1': '1.8711', 'O_final': '[1.997, 1.269]', 'err': '2.22e-16' },
      trace: 'Exact match: <i>O</i><sub>final</sub> = [1.9966, 1.2689] equals\nglobal <code>softmax(QK<sup>T</sup>/2)V</code> within 2.22×10<sup>−16</sup>.',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Our PyTorch/NumPy checks verify exact parity (<= 1.1e-15 in FP64) across regular, non-dividing, causal, and N = 1 edge cases.');
    });

    s.step("FlashAttention-1's flaw: looping outer K,V forces reading <i>Q</i><sub><i>i</i></sub> and reading+writing <i>O</i><sub><i>i</i></sub> on every outer <i>j</i> step, moving (2 + 3<i>T</i><sub><i>c</i></sub>)<i>Nd</i> elements.", {
      hl: ['4', '10'], tok: ['Q_i', 'O_i', 'm_i', 'l_i'],
      watch: { 'FA-1 HBM': '(2 + 3·T_c)·Nd', 'Extra O R/W': '2·T_c·Nd', 'Next fix': 'FA-2 swap' },
      trace: 'Every outer <i>K</i><sub><i>j</i></sub>, <i>V</i><sub><i>j</i></sub> pass reads &amp; writes <i>O</i><sub><i>i</i></sub> in HBM;\nFlashAttention-2 eliminates this via outer-<i>Q</i> loop inversion.',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'When B_{c} is small (e.g. 64 for d=128), reading and writing O_{i} across all T_{c} blocks wastes huge HBM traffic. FlashAttention-2 fixes it by inverting the loops.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 8: FlashAttention-2 Loop Swap & Split-Q Warps (5 steps, st = 0..4, code)
   * ========================================================================== */
  function sceneFa2Swap() {
    const s = new Scene('#s-fa2-swap', {
      code: {
        title: 'FlashAttention-2 (Dao, 2023): Outer Q, Deferred Norm',
        lang: 'py',
        lines: [
          ['1', 'for i in range(T_r):            # Parallel over Q blocks'],
          ['2', '  load Q_i once; O_acc = 0, m = -inf, l = 0 (regs)'],
          ['3', '  for j in range(T_c):          # Inner loop: K_j, V_j'],
          ['4', '    if causal and c0 > r1 - 1: break'],
          ['5', '    load K_j, V_j from HBM -> SRAM'],
          ['6', '    S_ij = Q_i @ K_j.T / sqrt(d)'],
          ['7', '    m_new = max(m, rowmax(S_ij)); a = exp(m - m_new)'],
          ['8', '    O_acc = a * O_acc + exp(S_ij - m_new) @ V_j'],
          ['9', '    l = a * l + rowsum(exp(S_ij - m_new)); m = m_new'],
          ['10', '  O_i = O_acc / l; write O_i, L_i once to HBM'],
        ],
        vars: { Q_i: K.fwd, K_j: K.bwd, V_j: K.bwd, O_acc: K.ok, O_i: K.ok, m: K.hi, l: K.opt },
      },
    });
    title(s, 'FlashAttention-2: Outer-Q Loop Inversion and Split-Q Warp Partitioning');

    const L = layer(s, (ctx, p) => {
      // Top left: Exact HBM Traffic Bar Chart at N=8192, d=128, Br=128, Bc=64 (BF16)
      panel(ctx, 24, 52, 578, 198, { color: C.GREY_D, title: 'Exact BF16 HBM Traffic (N=8192, d=128, Br=128, Bc=64, 1 head)', fill: K.ok, fillAlpha: 0.02 });
      const u1 = clamp(R(p, 0, 1));
      const u2 = clamp(R(p, 1, 2));
      const bars = [
        { lbl: 'Standard Attn', mb: 545.26, col: K.oom, note: '545.3 MB (+276.8 MB peak)' },
        { lbl: 'FA-1 (outer K,V)', mb: 809.50, col: K.comm, note: '809.5 MB (3T_{c}Nd: Q+O R/W)' },
        { lbl: 'FA-2 (outer Q)', mb: 272.63 * u1, col: K.ok, note: '272.6 MB (2.97x < FA-1)', show: u1 }, // bar and value come together, in step 2
        { lbl: 'FA-2 Causal', mb: 140.51 * u2, col: K.sram, note: '140.5 MB (3.88x < Std)', show: u2 }, // in step 3
      ];
      bars.forEach((b, idx) => {
        const by = 88 + idx * 38;
        tx(ctx, b.lbl, 134, by + 12, { size: 11.5, color: b.col, align: 'right', bold: true });
        const bw = (b.mb / 860.0) * 232;
        ctx.save();
        ctx.fillStyle = '#121620'; ctx.fillRect(142, by, 232, 22);
        ctx.fillStyle = b.col; ctx.globalAlpha *= 0.76; ctx.fillRect(142, by, bw, 22);
        ctx.globalAlpha = 1; ctx.strokeStyle = b.col; ctx.strokeRect(142, by, 232, 22);
        ctx.restore();
        fade(ctx, b.show ?? 1, () => tx(ctx, b.note, 382, by + 12, { size: 10.5, color: C.WHITE, align: 'left', font: 'sans' }));
      });

      // Top right: FA-2 Row-Major Causal Traversal Grid (outer Q_i, early break on causal)
      panel(ctx, 618, 52, 318, 198, { color: K.ok, title: 'FA-2 Loop Order: Row-Major (Outer Q_{i})', titleColor: K.ok, fill: K.ok, fillAlpha: 0.03 });
      const gx = 700, gy = 98, cs = 29;
      const causalOn = p.st >= 1.5;
      // Route inner-j traversal arrow cleanly above the 4x4 grid so it never crosses cell digits
      vec(ctx, gx + 4, gy - 11, gx + (causalOn ? 3 : 4) * cs - 4, gy - 11, K.hi, { width: 1.8, head: 6 });
      tx(ctx, 'inner j', gx + 4 * cs + 26, gy - 11, { size: 10, color: K.hi, bold: true });
      for (let i = 0; i < 4; i++) {
        tx(ctx, `Q${i}`, gx - 16, gy + i * cs + cs / 2, { size: 10.5, color: K.fwd, font: 'mono' });
        for (let j = 0; j < 4; j++) {
          const skipped = causalOn && j > i;
          const active = i === 2 && !skipped;
          ctx.save();
          ctx.fillStyle = skipped ? '#0d1017' : active ? K.ok : '#18242c';
          ctx.globalAlpha *= active ? 0.5 : 1;
          ctx.fillRect(gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = skipped ? '#222633' : active ? K.ok : C.GREY_D;
          ctx.strokeRect(gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2);
          ctx.restore();
          tx(ctx, skipped ? '×' : `${j + 1}`, gx + j * cs + cs / 2, gy + i * cs + cs / 2 + 1, { size: 10, color: skipped ? K.oom : C.WHITE, font: 'mono' });
        }
      }
      tx(ctx, causalOn ? 'Causal break skips upper tiles (49.2% at 8K)' : 'Each Q_{i} block writes O_{i} once at end', 777, 236, { size: 10.5, color: K.hi, bold: true });

      // Bottom full-width panel: Split-K (FA-1) vs Split-Q (FA-2) Warp Partitioning
      panel(ctx, 24, 264, 912, 196, { color: C.GREY_D, title: 'Intra-Block Warp Partitioning: FA-1 Split-K vs FA-2 Split-Q', fill: K.fwd, fillAlpha: 0.02 });
      const showSplitQ = clamp(R(p, 3, 4));

      panel(ctx, 42, 294, 424, 152, { color: K.oom, title: 'FA-1: Split-K Across 4 Warps (Requires Shared-Mem Reduction)', titleSize: 11.5, titleColor: K.oom, fill: K.oom, fillAlpha: 0.04 });
      for (let w = 0; w < 4; w++) {
        box(ctx, 74 + w * 92, 326, 76, 34, `Warp ${w}`, K.bwd, { size: 11, sub: `K_{${w}}, V_{${w}}`, subFont: 'math', subSize: 10 });
        vec(ctx, 112 + w * 92, 362, 254, 394, K.oom, { width: 1.7, head: 6 });
      }
      box(ctx, 112, 396, 284, 38, 'Shared-Mem Cross-Warp Sum of O_{i}', K.oom, { size: 11.5, bold: true, sub: 'Extra SRAM write/read + __syncthreads()', subSize: 10 });

      fade(ctx, 0.35 + 0.65 * showSplitQ, () => {
        panel(ctx, 492, 294, 424, 152, { color: K.ok, title: 'FA-2: Split-Q Across 4 Warps (Zero Inter-Warp Communication)', titleSize: 11.5, titleColor: K.ok, fill: K.ok, fillAlpha: 0.05 });
        for (let w = 0; w < 4; w++) {
          box(ctx, 524 + w * 92, 326, 76, 34, `Warp ${w}`, K.fwd, { size: 11, sub: `Q_{${w}} rows`, subFont: 'math', subSize: 10 });
          vec(ctx, 562 + w * 92, 362, 562 + w * 92, 394, K.ok, { width: 1.9, head: 6.5 });
          box(ctx, 524 + w * 92, 396, 76, 38, `O_{${w}}`, K.ok, { size: 11.5, font: 'math', bold: true, sub: '0 sync', subSize: 10 });
        }
      });
    }, { st: 0 });

    const n = note(s, 'FlashAttention-2 swaps the loop order to outer Q / inner K,V so O_acc stays in fast registers across all inner steps and writes to HBM once.');
    s.step('Outer loop over T_r query blocks lets every thread block own one disjoint Q_i tile and keep unnormalized O_acc in registers.', {
      hl: ['1', '2'], tok: ['Q_i', 'O_acc', 'm', 'l'],
      watch: { 'outer loop': 'Q_i (T_r)', 'O_acc home': 'SM registers', 'Q reads': '1x total' },
      trace: 'Launching <i>B</i> × <i>H</i> × <i>T</i><sub><i>r</i></sub> thread blocks parallelizes\nacross sequence length so more of the 132 H100 SMs have work.',
    }, t => { t.to(L, { st: 0 }, { dur: 0.1 }); });

    s.step('Inner loop streams K_j, V_j blocks and rescales O_acc by a = exp(m - m_new) without dividing by l until the loop finishes.', {
      hl: ['3', '5', '7', '8', '9'], tok: ['K_j', 'V_j', 'O_acc', 'm', 'l'],
      watch: { 'inner loop': 'K_j, V_j', '1/l divide': 'deferred', 'O HBM R/W': '0 inside loop' },
      trace: 'Deferring 1/<i>l</i> cuts non-matmul scalar FLOPs; the FA-2\npaper reports 50 to 73% of peak FLOP/s on A100.',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      say(t, n, 'At N=8192, d=128, Br=128, Bc=64, FA-2 cuts HBM traffic from 809.5 MB (FA-1) down to 272.6 MB (2.97x drop), half of Standard Attention.');
    });

    s.step('Under causal masking, the inner loop breaks as soon as c0 > r1 - 1, skipping ~49.2% of blocks and cutting HBM traffic to 140.5 MB (3.88x below Standard).', {
      hl: ['4', '10'], tok: ['O_i', 'l'],
      watch: { 'active blocks': '4,160 / 8,192', 'FA-2 causal': '140.5 MB', 'vs Standard': '3.88x less' },
      trace: 'Single final division <i>O</i><sub><i>i</i></sub> = <i>O</i><sub>acc</sub> / <i>l</i> and single\nHBM write of <i>O</i><sub><i>i</i></sub> and logsumexp <i>L</i><sub><i>i</i></sub>.',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Causal early-exit skips every K,V tile past the query block end, cutting both FLOPs and HBM K,V reads nearly in half.');
    });

    s.step('Inside each thread block, FA-1 split K across 4 warps, forcing every warp to write partial O slices to shared memory and synchronize.', {
      hl: ['5', '6'], tok: ['K_j', 'V_j'],
      watch: { 'FA-1 warps': 'split-K', 'SRAM sync': 'required', 'MIO pressure': 'high' },
      trace: 'Split-K creates four partial sums of <i>O</i><sub><i>i</i></sub> rows that\nmust reduce through shared memory every tile.',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Reducing partial O across warps through SRAM wastes shared-memory bandwidth and adds barrier stalls.');
    });

    s.step('FA-2 switches to split-Q warp partitioning: each warp computes disjoint rows of <i>Q</i><sub><i>i</i></sub> against shared <i>K</i><sub><i>j</i></sub>, <i>V</i><sub><i>j</i></sub> with zero inter-warp communication.', {
      hl: ['1', '8', '10'], tok: ['Q_i', 'O_acc', 'O_i'],
      watch: { 'FA-2 warps': 'split-Q', 'SRAM sync': '0 inter-warp', 'peak HBM': '8.4 MB vs 276.8' },
      trace: 'Disjoint <i>Q</i><sub>0..3</sub> rows let each warp own its final\n<i>O</i><sub>0..3</sub> rows directly with zero cross-warp sync.',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'The FA-2 paper measures about 2x the speed of FlashAttention-1. Peak HBM stays O(N): 8.4 MB at N=8192 against 276.8 MB for Standard.');
    });
    s.done();
  }

  /* ============================================================================
   * SCENE 9: FlashAttention-3 Hopper Async Pipeline & FP8 (5 steps, st = 0..4)
   * ========================================================================== */
  function sceneFa3Hopper() {
    const s = new Scene('#s-fa3-hopper');
    title(s, 'FlashAttention-3 (Hopper H100): TMA + WGMMA Warp-Specialization & FP8');
    const L = layer(s, (ctx, p) => {
      const pipeU = clamp(R(p, 0, 1));
      panel(ctx, 24, 52, 912, 224, {
        color: pipeU > 0.5 ? K.ok : K.comm,
        title: pipeU > 0.5 ? 'FA-3 Warp-Specialized Pipeline: Producer TMA + Consumer WGMMA + SFU Softmax Overlapped (model)' : 'Unpipelined Step: Sequential Load (0.25) -> WGMMA (1.00) -> Softmax (0.35) = 1.60 Units',
        titleColor: pipeU > 0.5 ? K.ok : K.comm,
        fill: pipeU > 0.5 ? K.ok : K.comm, fillAlpha: 0.03,
      });

      const x0 = 192, wT = 720, tMax = 5.2;
      const X = t => x0 + (t / tMax) * wT;
      const lanes = [
        { name: 'Producer (TMA Async)', col: K.comm, y: 92 },
        { name: 'Consumer (WGMMA TC)', col: K.fwd, y: 146 },
        { name: 'Consumer (SFU exp2)', col: K.opt, y: 200 },
      ];
      lanes.forEach(ln => {
        tx(ctx, ln.name, x0 - 12, ln.y + 18, { size: 12, color: ln.col, align: 'right', bold: true });
        ctx.save();
        ctx.fillStyle = '#0e1118'; ctx.fillRect(x0, ln.y, wT, 36);
        ctx.strokeStyle = C.GREY_D; ctx.strokeRect(x0, ln.y, wT, 36);
        ctx.restore();
      });

      const stride = lerp(1.60, 1.00, pipeU);
      const nTiles = 3;
      const tileCols = [K.fwd, K.sram, K.ok];
      for (let j = 0; j < nTiles; j++) {
        const base = j * stride;
        const bx0 = X(base), bw0 = X(base + 0.25) - bx0;
        box(ctx, bx0, 96, Math.max(22, bw0), 28, `K${j},V${j}`, K.comm, { size: 10.5, font: 'mono', fillAlpha: 0.3 });
        const bx1 = X(base + 0.25), bw1 = X(base + 1.25) - bx1;
        box(ctx, bx1, 150, bw1, 28, `WGMMA tile ${j}`, tileCols[j], { size: 11, font: 'mono', bold: true, fillAlpha: 0.32 });
        const bx2 = X(base + 1.25), bw2 = X(base + 1.60) - bx2;
        box(ctx, bx2, 204, Math.max(28, bw2), 28, `exp2 ${j}`, K.opt, { size: 10.5, font: 'mono', fillAlpha: 0.3 });
      }
      const totalEnd = X((nTiles - 1) * stride + 1.60);
      seg(ctx, totalEnd, 84, totalEnd, 244, K.hi, { width: 2, dash: [4, 3] });
      tx(ctx, `3 tiles finish at t = ${((nTiles - 1) * stride + 1.60).toFixed(2)}`, Math.min(totalEnd, 836), 258, { size: 11.5, color: K.hi, bold: true });

      fade(ctx, G(p, 2), () => {
        const fp = D.fp8_incoherent || { rmse_naive: 0.0961, rmse_incoh: 0.0187, error_reduction: 5.14 };
        panel(ctx, 24, 290, 488, 172, { color: K.sram, title: 'FP8 Incoherent Processing: Hadamard Spreads Outliers (Check 6)', titleColor: K.sram, fill: K.sram, fillAlpha: 0.03 });
        tx(ctx, 'Rotate Q_{rot} = Q H^{T}, K_{rot} = K H^{T} (H H^{T} = I preserves exact Q K^{T})', 268, 322, { size: 11, color: C.GREY_A });

        const fpBars = [
          { lbl: 'Naive FP8 E4M3', val: fp.rmse_naive, col: K.oom, txt: `RMSE ${fp.rmse_naive.toFixed(4)} (outliers)` },
          { lbl: 'Hadamard FP8', val: fp.rmse_incoh, col: K.ok, txt: `RMSE ${fp.rmse_incoh.toFixed(4)} (${fp.error_reduction.toFixed(2)}x cut)` },
        ];
        fpBars.forEach((b, idx) => {
          const by = 344 + idx * 42;
          tx(ctx, b.lbl, 134, by + 13, { size: 11.5, color: b.col, align: 'right', bold: true });
          const bw = (b.val / 0.11) * 136;
          ctx.save();
          ctx.fillStyle = '#121620'; ctx.fillRect(142, by, 136, 24);
          ctx.fillStyle = b.col; ctx.globalAlpha *= 0.78; ctx.fillRect(142, by, bw, 24);
          ctx.globalAlpha = 1; ctx.strokeStyle = b.col; ctx.strokeRect(142, by, 136, 24);
          ctx.restore();
          tx(ctx, b.txt, 286, by + 13, { size: 10.5, color: C.WHITE, align: 'left', font: 'mono' });
        });
        tx(ctx, 'Per-tensor FP8 (Q, K) on 256 x 64 attn with 14x outliers (Check 6)', 268, 444, { size: 10.5, color: C.GREY_B });
      });

      fade(ctx, G(p, 3), () => {
        facts(ctx, 528, 290, 408, [
          ['FA-1 (2022, A100)', 'SRAM tiling + online softmax', K.fwd],
          ['FA-2 (2023, A100/H100)', 'Outer Q + split-Q warps', K.ok],
          ['FA-3 (2024, Hopper)', 'TMA + WGMMA + FP8 Hadamard', K.hi],
          ['H100 FP8 Tensor peak', '1,979 TFLOP/s (2x BF16)', K.sram],
          ['FlexAttention (PyTorch)', 'Compiled custom score mods', K.opt],
        ], { title: 'FlashAttention Evolution (tiles 49–50)', size: 11.5, lh: 24, color: K.hi, titleColor: K.hi });
      });
    }, { st: 0 });

    const n = note(s, 'Even FlashAttention-2 leaves Hopper Tensor Cores underutilized (~35%) partly because it uses no Hopper instructions and its loads, GEMMs, and softmax wait for each other.');
    s.step('Without Hopper async pipelining, each tile runs its load (0.25), Tensor Core math (1.00), and exp2 softmax (0.35) back to back: 1.60 units per tile in our toy model.', t => {
      t.to(L, { st: 0 }, { dur: 0.1 });
    });
    s.step('FA-3 dedicates producer warpgroups to asynchronous TMA copies and consumer warpgroups to WGMMA, overlapping softmax of tile j with GEMM of tile j+1.', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      say(t, n, 'Overlapping TMA loads and SFU softmax behind continuous WGMMA execution cuts the model from 1.60 to 1.00 units per tile. The FA-3 ablation measured 1.14x to 1.16x (582 and 570 to 661 TFLOP/s).');
    });
    s.step("To unlock H100's 1,979 TFLOP/s FP8 Tensor Cores without outlier blowup, FA-3 combines blockwise scaling with Hadamard incoherent processing.", t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, 'Multiplying Q and K by a random orthogonal Hadamard matrix preserves exact QK^{T} while spreading 14x channel outliers across all coordinates.');
    });
    s.step('In our Check 6 simulation (256 x 64 attention with 14x channel outliers), Hadamard incoherent processing cuts FP8 E4M3 output RMSE 5.14x.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'FP8 attention error drops from 0.0961 to 0.0187 RMSE while doubling peak Hopper Tensor Core compute from 989 to 1,979 TFLOP/s.');
    });
    s.step('Across FA-1 to FA-3 (and PyTorch FlexAttention for custom masks), co-designing algorithms with SM hardware raised utilization; the FA-3 paper reports up to 75% of H100 peak.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'The playbook credits this exact kernel with sidelining most linear and sub-quadratic attention approximations.');
    });
    s.done();
  }

  sceneGpuHier();
  sceneWarpSched();
  sceneCoalescing();
  sceneTilingCoarsen();
  sceneDivergence();
  sceneFusion();
  sceneFa1Online();
  sceneFa2Swap();
  sceneFa3Hopper();
})();
