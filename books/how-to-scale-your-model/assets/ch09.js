/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 9: Profiling.
 * Uses shared ScaleFig primitives from assets/fig.js on the 960 x 540 logical stage.
 * Reads verified measurements from window.CH09 (assets/ch09-data.js).
 */
(function () {
  'use strict';
  const { Scene } = Companion;
  const F = ScaleFig;
  const { K, C, lerp, clamp, W, G, R, Bt, vec, seg, dot, tx, tw, rrect, panel, box, bow,
    fade, layer, title, note, say, facts, axes, polyline, roofline } = F;
  const D = window.CH09 || {};
  const MUL = D.multiply_91 || {
    arg_bytes: 139264, out_bytes: 8192, temp_bytes: 16384,
    matmul_flops: 1048576, convert_ops: 4096, total_flops: 1052672, bytes_accessed: 180224,
  };
  const FUS = D.fusion_bench || {
    stablehlo_ops: 18, hlo_entry_ops: 1, temp_bytes: 0,
    eager_median_us: 450.0, eager_iqr_us: 64.2, jit_median_us: 218.6, jit_iqr_us: 41.9, paired_speedup: 2.19,
  };
  const PROF = D.example_profile || {
    ffw_up: { t_math_ms: 95.61, obs_ms: 96.995, mfu_pct: 98.57, intensity: 3276.8 },
    reduce_scatter: { t_comm_ms: 1.1185, obs_ms: 1.13, eff_pct: 98.98 },
    q_proj_32h: { t_math_ms: 23.902, intensity: 2048.0 },
    q_proj_shot_16h: { t_math_ms: 11.951, obs_ms: 13.883, mfu_pct: 86.09, intensity: 1365.33 },
  };
  const SH = D.sharded_remat || {
    no_remat_temp_bytes: 6291456, remat_temp_bytes: 524288, remat_factor: 12.0,
  };

  /* Helper: hatched rectangle for padding or idle bubbles; always re-strokes clean border. */
  function hatchRect(ctx, x, y, w, h, color, o = {}) {
    const r = o.radius ?? 4, step = o.step ?? 7;
    ctx.save();
    rrect(ctx, x, y, w, h, r);
    ctx.globalAlpha *= (o.fillAlpha ?? 0.14);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();

    ctx.save();
    rrect(ctx, x, y, w, h, r);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.globalAlpha *= (o.hatchAlpha ?? 0.45);
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let d = -h; d < w + h; d += step) {
      ctx.moveTo(x + d, y + h);
      ctx.lineTo(x + d + h, y);
    }
    ctx.stroke();
    ctx.restore();

    ctx.save();
    rrect(ctx, x, y, w, h, r);
    ctx.strokeStyle = color;
    ctx.lineWidth = o.width ?? 1.4;
    ctx.setLineDash(o.dash || []);
    ctx.stroke();
    ctx.restore();
  }

  /* ==================================================================
   * SCENE 1: The TPU Compilation Stack (JAX -> StableHLO -> HLO -> LLO -> IMEM)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-tpu-stack');
    title(s, 'The TPU Software Stack: From JAX Einsum to Hardware Execution');
    const n = note(s, 'Every jax.jit call traces Python into StableHLO, optimizes it into HLO, lowers to LLO DMAs, and emits IMEM machine code.');

    const stages = [
      { id: 'JAX', sub: 'jax.jit(multiply)', col: K.act, y: 60 },
      { id: 'StableHLO', sub: 'portable ML IR', col: K.axisX, y: 136 },
      { id: 'XLA HLO', sub: 'fusion, layout, sharding', col: K.weight, y: 212 },
      { id: 'LLO IR', sub: 'DMA, VMEM, MXU push/pull', col: K.ici, y: 288 },
      { id: 'TPU IMEM', sub: 'compiled machine code', col: K.comp, y: 364 },
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Left column: 5-stage compiler tower
      stages.forEach((sg, i) => {
        const active = W(p, i) > 0.35 || (st >= 4 && i === 3);
        const hi = st >= i ? 1 : 0.42;
        fade(ctx, hi, () => {
          box(ctx, 32, sg.y, 212, 54, sg.id, sg.col, {
            sub: sg.sub, size: 14, subSize: 11.5, bold: true,
            fillAlpha: active ? 0.30 : 0.14, width: active ? 2.6 : 1.5,
          });
        });
        if (i < stages.length - 1) {
          const au = clamp(st - i); // drawn once the next stage is reached
          vec(ctx, 138, sg.y + 56, 138, stages[i + 1].y - 3, st > i ? sg.col : C.GREY_C, {
            width: 2.0, head: 7, u: au,
          });
        }
      });

      // Right detail area: stage-specific artifact panel (exact integer Bt bounds)
      // Steps 0..1: JAX + StableHLO view
      fade(ctx, Bt(p, 0, 1), () => {
        panel(ctx, 272, 60, 656, 200, {
          color: K.act, fill: K.act, fillAlpha: 0.05, title: '1. JAX Tracing to Portable StableHLO (book p. 111)',
        });
        box(ctx, 290, 102, 292, 136, '', K.act, { fillAlpha: 0.10 });
        tx(ctx, 'JAX Python', 436, 118, { size: 12.5, color: K.act, bold: true });
        tx(ctx, 'def multiply(x, y):', 304, 146, { size: 12, font: 'mono', color: C.WHITE, align: 'left' });
        tx(ctx, "  return jnp.einsum('bf,fd->db',x,y)", 304, 168, { size: 11.2, font: 'mono', color: K.hi, align: 'left' });
        tx(ctx, 'x: f32[128, 256]', 304, 198, { size: 11.5, font: 'mono', color: K.act, align: 'left' });
        tx(ctx, 'y: bf16[256, 16]', 304, 218, { size: 11.5, font: 'mono', color: K.weight, align: 'left' });

        vec(ctx, 588, 170, 622, 170, K.axisX, { width: 2.2, head: 8 });
        tx(ctx, 'trace', 605, 154, { size: 11, color: K.axisX });

        box(ctx, 628, 102, 282, 136, '', K.axisX, { fillAlpha: 0.10 });
        tx(ctx, 'StableHLO IR (JAX 0.12.1)', 769, 118, { size: 12.5, color: K.axisX, bold: true });
        tx(ctx, '%0 = stablehlo.convert %arg1', 640, 148, { size: 11.2, font: 'mono', color: K.weight, align: 'left' });
        tx(ctx, '     bf16[256,16] -> f32[256,16]', 640, 166, { size: 10.8, font: 'mono', color: C.GREY_B, align: 'left' });
        tx(ctx, '%2 = stablehlo.dot_general %0, %1', 640, 194, { size: 11.2, font: 'mono', color: K.comp, align: 'left' });
        tx(ctx, '     contracting = [0] x [1]', 640, 214, { size: 10.8, font: 'mono', color: K.hi, align: 'left' });

        // Bottom verified cost & memory analysis card (always visible on poster frame)
        facts(ctx, 272, 278, 656, [
          ['Input arguments (x f32 + y bf16)', `${MUL.arg_bytes.toLocaleString()} B (131,072 + 8,192 B)`, K.act],
          ['Converted temp buffer (bf16 -> f32 y)', `${MUL.temp_bytes.toLocaleString()} B (256 x 16 x 4 B)`, K.ici],
          ['Output tensor (f32[16, 128])', `${MUL.out_bytes.toLocaleString()} B (no extra transpose)`, K.comp],
          ['Total FLOPs (matmul + convert)', `${MUL.total_flops.toLocaleString()} (1,048,576 + 4,096)`, K.axisY],
        ], { title: 'Verified JAX 0.12.1 memory_analysis() and cost_analysis() on Apple M3 Max', size: 11.5, lh: 24, color: C.GREY_D });
      });

      // Step 2: XLA HLO Optimization passes
      fade(ctx, Bt(p, 2, 2), () => {
        panel(ctx, 272, 60, 656, 360, {
          color: K.weight, fill: K.weight, fillAlpha: 0.05, title: '2. XLA Compiler HLO Passes (Observable in JAX Profiler)',
        });
        const passes = [
          { t: 'Operator Fusion', d: 'Merges pointwise VPU ops with up to 1 MXU dot', c: K.comp },
          { t: 'Layout & Tiling', d: 'Assigns minor-to-major order {1,0} and T(8,128)', c: K.act },
          { t: 'Memory Allocation', d: 'Places buffers in HBM S(0) or on-chip VMEM S(1)', c: K.axisX },
          { t: 'Collective Scheduling', d: 'Overlaps AllGather / ReduceScatter with compute', c: K.ici },
        ];
        passes.forEach((ps, idx) => {
          const px = 292 + (idx % 2) * 316, py = 104 + Math.floor(idx / 2) * 84;
          box(ctx, px, py, 298, 68, ps.t, ps.c, { sub: ps.d, size: 13, subSize: 11, fillAlpha: 0.16, bold: true });
        });
        box(ctx, 292, 282, 616, 118, '', K.weight, { fillAlpha: 0.12 });
        tx(ctx, 'Compiled HLO ENTRY (book p. 111)', 600, 299, { size: 12.5, color: K.weight, bold: true });
        tx(ctx, '%convert.3 = f32[256,16]{1,0} convert(bf16[256,16]{1,0} %Arg_1.2)', 308, 328, { size: 11.5, font: 'mono', color: K.ici, align: 'left' });
        tx(ctx, 'ROOT %dot.4 = f32[16,128]{1,0} dot(%convert.3, %Arg_0.1),', 308, 352, { size: 11.5, font: 'mono', color: K.comp, align: 'left' });
        tx(ctx, '    lhs_contracting_dims={0}, rhs_contracting_dims={1}', 308, 374, { size: 11.5, font: 'mono', color: K.hi, align: 'left' });
      });

      // Step 3: LLO IR hardware scheduling (HBM <-> VMEM <-> MXU)
      fade(ctx, Bt(p, 3, 3), () => {
        panel(ctx, 272, 60, 656, 360, {
          color: K.ici, fill: K.ici, fillAlpha: 0.05, title: '3. LLO (Low-Level Optimizer) Schedules TPU Hardware Directly',
        });
        box(ctx, 298, 118, 146, 120, 'HBM S(0)', K.act, { sub: 'Off-chip DRAM', size: 14, subSize: 11, bold: true });
        tx(ctx, 'Large capacity', 371, 222, { size: 11, color: C.GREY_B });
        box(ctx, 514, 118, 160, 120, 'VMEM S(1)', K.axisX, { sub: 'On-chip scratchpad', size: 14, subSize: 11, bold: true });
        tx(ctx, '8x128 tiled chunks', 594, 222, { size: 11, color: C.GREY_B });
        box(ctx, 744, 118, 160, 120, 'MXU + VPU', K.comp, { sub: '128x128 systolic', size: 14, subSize: 11, bold: true });
        tx(ctx, 'Pointwise fusion', 824, 222, { size: 11, color: C.GREY_B });

        vec(ctx, 448, 158, 510, 158, K.ici, { width: 2.6, head: 8 });
        tx(ctx, 'DMA in', 479, 142, { size: 11.5, color: K.ici, bold: true });
        vec(ctx, 510, 198, 448, 198, K.act, { width: 2.2, head: 7 });
        tx(ctx, 'DMA out', 479, 214, { size: 11.5, color: K.act });

        vec(ctx, 678, 158, 740, 158, K.comp, { width: 2.6, head: 8 });
        tx(ctx, 'push', 709, 142, { size: 11.5, color: K.comp, bold: true });
        vec(ctx, 740, 198, 678, 198, K.axisY, { width: 2.2, head: 7 });
        tx(ctx, 'pull', 709, 214, { size: 11.5, color: K.axisY });

        facts(ctx, 298, 268, 606, [
          ['DMA scheduling', 'Double-buffers HBM <-> VMEM behind MXU math', K.ici],
          ['Systolic push/pull', 'Streams tiled weights & activations across MXU', K.comp],
          ['Instruction stream', 'Lowered to binary ops loaded into TPU IMEM', K.axisY],
          ['Profiler visibility', 'XLA HLO is visible; LLO internals stay below HLO', C.GREY_B],
        ], { title: 'What LLO hides beneath the XLA HLO trace', size: 11.5, lh: 24, color: K.ici });
      });

      // Step 4: Pallas escape hatch & profiling workflow
      fade(ctx, Bt(p, 4, 4), () => {
        panel(ctx, 272, 60, 656, 360, {
          color: K.comp, fill: K.comp, fillAlpha: 0.05, title: '4. Optimization Loop & the Pallas Escape Hatch',
        });
        box(ctx, 300, 110, 178, 86, 'Profile in JAX', K.act, { sub: 'Trace / Graph / Memory', size: 13.5, subSize: 11, bold: true });
        box(ctx, 520, 110, 178, 86, 'Fix in JAX', K.comp, { sub: 'Sharding, layout, remat', size: 13.5, subSize: 11, bold: true });
        box(ctx, 738, 110, 166, 86, 'Custom Pallas', K.axisY, { sub: 'Manual VMEM & DMA', size: 13.5, subSize: 11, bold: true });

        vec(ctx, 482, 153, 516, 153, K.comp, { width: 2.4, head: 8 });
        vec(ctx, 702, 153, 734, 153, K.axisY, { width: 2.2, head: 7, dash: [4, 3] });
        tx(ctx, 'if XLA fails', 718, 98, { size: 10.5, color: K.axisY });
        bow(ctx, 608, 200, 388, 200, K.act, { bend: -34, width: 2.0 });
        tx(ctx, 're-profile after JAX change', 498, 236, { size: 11.5, color: K.act });

        facts(ctx, 300, 258, 604, [
          ['First lever', 'Edit JAX shapes, sharding, or jax.checkpoint', K.comp],
          ['Second lever', 'Inspect HLO fusions, retiling copies, collectives', K.weight],
          ['Escape hatch (Pallas)', 'Hand-write TPU Mosaic kernels (Flash Attention, MoE)', K.axisY],
          ['Synchronization rule', 'Always call .block_until_ready() inside trace()', K.comm],
        ], { title: 'Practitioner debugging order (book pp. 111-112)', size: 11.5, lh: 24, color: K.comp });
      });
    }, { st: 0 });

    s.step('JAX traces multiply(x, y) into portable StableHLO and inserts an f32 promotion on y before contracting along [0] x [1].', t => {
      t.mark();
    });
    s.step('Notice the StableHLO already has the operands swapped, so contracting dims [0] x [1] produces f32[16, 128] directly with zero trailing transpose.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Real JAX 0.12.1 memory_analysis() confirms 139,264 B inputs, 16,384 B convert temp, and 1,052,672 total FLOPs.');
      t.then(); t.mark();
    });
    s.step('The XLA compiler transforms StableHLO through fusion, layout tiling, memory-space assignment, and collective scheduling to emit HLO.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'HLO is the exact abstraction level shown inside the JAX Profiler Trace Viewer and Graph Viewer.');
      t.then(); t.mark();
    });
    s.step('Below HLO, the Low-Level Optimizer (LLO) schedules HBM-to-VMEM DMA transfers and MXU systolic pushes before emitting IMEM machine code.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'LLO double-buffers VMEM scratchpad tiles so MXU matrix math overlaps with HBM transfers.');
      t.then(); t.mark();
    });
    s.step('Most bottlenecks are fixed at the JAX level after inspecting HLO; Pallas provides the escape hatch when XLA/LLO schedules fall short.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Always wrap traced code with y.block_until_ready() so asynchronous dispatch finishes before the trace closes.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 2: Operator Fusion (18 StableHLO Ops -> 1 HLO Fusion, Real M3 Max Timing)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-xla-fusion');
    title(s, 'XLA Operator Fusion: Collapsing 18 StableHLO Ops Into One Memory Pass');
    const n = note(s, 'Without fusion, each elementwise op streams full [512, 1024] arrays out to memory and back. XLA merges all 18 StableHLO ops into 1 loop.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Top panel: Unfused eager pipeline (repeated HBM round trips)
      panel(ctx, 28, 56, 904, 164, {
        color: K.comm, fill: K.comm, fillAlpha: 0.05, title: 'Unfused Eager Execution: 18 StableHLO Ops, Repeated Memory Round Trips',
      });
      const ops = ['x * a', '+ b', 'silu(h1)', '* h1', '- 0.25x', 'tanh', '+ h2'];
      ops.forEach((op, i) => {
        const bx = 46 + i * 124;
        const active = st >= 1 ? 1 : 0.9;
        fade(ctx, active, () => {
          box(ctx, bx, 100, 96, 42, op, K.comm, { size: 12.5, font: 'mono', fillAlpha: 0.22 });
          if (i < ops.length - 1) {
            // Arrow dipping down to HBM temp buffer and back up
            vec(ctx, bx + 48, 144, bx + 62, 174, K.act, { width: 1.8, head: 6 });
            vec(ctx, bx + 62, 174, bx + 124 + 26, 144, K.act, { width: 1.8, head: 6 });
            box(ctx, bx + 38, 174, 48, 22, '2 MB', K.opt, { size: 10.5, font: 'mono', fillAlpha: 0.25 });
          }
        });
      });
      tx(ctx, 'Each intermediate [512, 1024] f32 tensor costs 2.0 MiB write + 2.0 MiB read of extra memory traffic', 480, 208, {
        size: 11.8, color: K.comm,
      });

      // Bottom left: Fused XLA kLoop op (visible from step 1+)
      const fAlpha = G(p, 1);
      if (fAlpha > 0.02) fade(ctx, fAlpha, () => {
        panel(ctx, 28, 236, 520, 224, {
          color: K.comp, fill: K.comp, fillAlpha: 0.06, title: 'Compiled XLA Fusion (ROOT %tanh_add_fusion, kind=kLoop)',
        });
        box(ctx, 46, 304, 88, 72, 'HBM\nInputs', K.act, { size: 12, sub: 'x, a, b', subSize: 10.5, bold: true });
        box(ctx, 174, 284, 228, 114, '', K.comp, { fillAlpha: 0.16, width: 2.2 });
        tx(ctx, 'Single Fused VPU Loop', 288, 303, { size: 12.5, color: K.comp, bold: true });
        tx(ctx, 'Load tile -> registers', 288, 326, { size: 11.5, color: C.WHITE });
        tx(ctx, 'mul -> add -> silu -> sub -> tanh', 288, 348, { size: 10.5, font: 'mono', color: K.hi });
        tx(ctx, 'temp_size_in_bytes = 0 B', 288, 374, { size: 12, font: 'mono', color: K.comp, bold: true });
        box(ctx, 442, 304, 88, 72, 'HBM\nOutput', K.comp, { size: 12, sub: '2.0 MiB', subSize: 10.5, bold: true });

        vec(ctx, 138, 340, 170, 340, K.act, { width: 2.4, head: 8 });
        vec(ctx, 406, 340, 438, 340, K.comp, { width: 2.4, head: 8 });
        tx(ctx, '18 StableHLO ops -> 1 HLO ENTRY op, zero intermediate RAM/HBM buffers', 288, 434, {
          size: 11.5, color: K.comp,
        });
      });

      // Bottom right: Real Apple M3 Max measured latency bars + IQR (step 2+)
      const bAlpha = G(p, 2);
      if (bAlpha > 0.02) fade(ctx, bAlpha, () => {
        panel(ctx, 566, 236, 366, 224, {
          color: K.axisY, fill: K.axisY, fillAlpha: 0.05, title: 'Measured on Apple M3 Max (JAX 0.12.1, n=25)',
        });
        const maxUs = Math.max(600, Math.ceil((FUS.eager_median_us + FUS.eager_iqr_us) / 100) * 100);
        const bx0 = 650, bwMax = 248;
        const wE = (FUS.eager_median_us / maxUs) * bwMax;
        const wJ = (FUS.jit_median_us / maxUs) * bwMax;

        // Eager bar
        tx(ctx, 'Eager', 638, 300, { size: 12.5, color: K.comm, align: 'right', bold: true });
        box(ctx, bx0, 282, Math.max(12, wE), 34, `${FUS.eager_median_us.toFixed(1)} us`, K.comm, {
          fillAlpha: 0.30, size: 12, font: 'mono', bold: true,
        });
        // IQR whisker
        const iqE = (FUS.eager_iqr_us / maxUs) * bwMax * 0.5;
        seg(ctx, bx0 + wE - iqE, 299, bx0 + wE + iqE, 299, C.WHITE, { width: 1.8 });
        seg(ctx, bx0 + wE - iqE, 292, bx0 + wE - iqE, 306, C.WHITE, { width: 1.6 });
        seg(ctx, bx0 + wE + iqE, 292, bx0 + wE + iqE, 306, C.WHITE, { width: 1.6 });

        // JIT fused bar and the ratio, from the step that names them
        if (st > 2.02) fade(ctx, G(p, 3), () => {
        tx(ctx, 'JIT Fused', 638, 360, { size: 12.5, color: K.comp, align: 'right', bold: true });
        box(ctx, bx0, 342, Math.max(12, wJ), 34, `${FUS.jit_median_us.toFixed(1)} us`, K.comp, {
          fillAlpha: 0.34, size: 12, font: 'mono', bold: true,
        });
        const iqJ = (FUS.jit_iqr_us / maxUs) * bwMax * 0.5;
        seg(ctx, bx0 + wJ - iqJ, 359, bx0 + wJ + iqJ, 359, C.WHITE, { width: 1.8 });
        seg(ctx, bx0 + wJ - iqJ, 352, bx0 + wJ - iqJ, 366, C.WHITE, { width: 1.6 });
        seg(ctx, bx0 + wJ + iqJ, 352, bx0 + wJ + iqJ, 366, C.WHITE, { width: 1.6 });

        tx(ctx, `Median paired speedup: ${FUS.paired_speedup.toFixed(2)}x (whiskers = IQR)`, 749, 408, {
          size: 12, color: K.axisY, bold: true,
        });
        tx(ctx, `Max |eager - jit| = ${FUS.max_abs_err ? FUS.max_abs_err.toExponential(1) : '9.5e-7'}`, 749, 434, {
          size: 11.2, font: 'mono', color: C.GREY_B,
        });
        });
      });
    }, { st: 0 });

    s.step('In eager execution, each pointwise op allocates a 2.0 MiB intermediate array and writes it back to memory before the next op reads it.', t => {
      t.mark();
    });
    s.step('XLA fuses all 18 StableHLO operations into a single kLoop kernel whose intermediates stay in registers with temp_size_in_bytes = 0.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'On TPUs, fusion is even more critical: each fusion holds at most one MXU matmul plus arbitrary VPU ops in one HBM pass.');
      t.then(); t.mark();
    });
    s.step('Timing the unfused eager chain over 25 paired runs on Apple M3 Max gives a median wall time of ' + FUS.eager_median_us.toFixed(1) + ' us (IQR ' + FUS.eager_iqr_us.toFixed(1) + ' us).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Each eager call incurs Python dispatch overhead plus repeated intermediate memory writes.');
      t.then(); t.mark();
    });
    s.step('The single compiled XLA fusion drops median latency to ' + FUS.jit_median_us.toFixed(1) + ' us (IQR ' + FUS.jit_iqr_us.toFixed(1) + ' us), a ' + FUS.paired_speedup.toFixed(2) + 'x paired speedup.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Numerical agreement between eager and fused paths stays within 1e-6 across all 524,288 float32 outputs.');
      t.then(); t.mark();
    });
    s.step('When a JAX profile shows dozens of tiny back-to-back pointwise ops, broken fusion is usually stealing HBM bandwidth.', t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'Keep ops inside a single jax.jit boundary so XLA can collapse them into a single HBM pass.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 3: Reading the JAX Trace Viewer Timeline (Book pp. 113-114)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-trace-viewer');
    title(s, 'The JAX Trace Viewer: Chronological TPU Tracks and Bottleneck Signatures');
    const n = note(s, 'The top XLA Ops row shows real TPU execution; lower Name Scope and Source rows are approximate Python labels.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const x0 = 158, w = 770;

      // Time ruler
      panel(ctx, 24, 54, 912, 270, { color: C.GREY_D, fill: '#0c0e14', fillAlpha: 0.9 });
      tx(ctx, 'TPU:0 (SPMD core 0)', x0 - 10, 72, { size: 11, color: K.act, align: 'right', bold: true });
      for (let i = 0; i <= 5; i++) {
        const txp = x0 + (i / 5) * w;
        seg(ctx, txp, 62, txp, 318, '#1d212d', { width: 1 });
      }
      tx(ctx, 'time ->  (bar widths not to scale)', x0 + w - 6, 72, { size: 10.5, color: C.GREY_B, align: 'right' });

      // Track labels
      const tracks = [
        { label: 'XLA Modules', y: 84, h: 24, col: K.axisZ },
        { label: 'XLA Ops (real)', y: 114, h: 42, col: K.hi },
        { label: 'Name Scope', y: 164, h: 28, col: K.act },
        { label: 'TF Ops / Einsum', y: 198, h: 26, col: K.axisX },
        { label: 'TPU:1 XLA Ops', y: 248, h: 36, col: C.GREY_B },
      ];
      tracks.forEach(tr => {
        tx(ctx, tr.label, x0 - 10, tr.y + tr.h / 2, { size: 11.5, color: tr.col, align: 'right', bold: tr.label.includes('real') });
        seg(ctx, x0, tr.y + tr.h + 3, x0 + w, tr.y + tr.h + 3, '#1a1d27', { width: 1 });
      });

      // XLA Module bar
      box(ctx, x0 + 4, 84, w - 8, 24, 'jit_forward(layer_0 ... layer_N)', K.axisZ, { size: 11, font: 'mono', fillAlpha: 0.22 });

      // XLA Ops row (shifts to show bubbles/stalls on steps 2-3)
      const showHostBubble = W(p, 2) > 0.45;
      const showCommStall = W(p, 3) > 0.45;
      const ops = [
        { x: 0.00, dw: 0.03, lbl: 'AG', col: K.ici, name: 'all-gather' },
        { x: 0.03, dw: 0.07, lbl: 'Q', col: K.weight, name: 'fusion.169' },
        { x: 0.10, dw: 0.07, lbl: 'K', col: K.comp, name: 'fusion.172' },
        { x: 0.17, dw: 0.03, lbl: 'SM', col: K.act, name: 'softmax' },
        { x: 0.20, dw: 0.07, lbl: 'V', col: K.axisX, name: 'fusion.166' },
        { x: 0.27, dw: 0.07, lbl: 'O', col: K.weight, name: 'fusion.98' },
        { x: 0.34, dw: 0.04, lbl: 'AG', col: K.ici, name: 'all-gather.10' },
        { x: 0.38, dw: 0.29, lbl: 'fusion.16 (FFW Up, 97 ms)', col: K.comp, name: 'fusion.16', sel: true },
        { x: 0.67, dw: 0.04, lbl: 'AG', col: K.ici, name: 'all-gather' },
        { x: 0.71, dw: 0.26, lbl: 'fusion.31 (FFW Down)', col: K.comp, name: 'fusion.31' },
        { x: 0.97, dw: 0.03, lbl: 'RS', col: K.ici, name: 'fusion.1' },
      ];

      // The bubble delays everything from x = 0.34 on, on every track
      const at = x => x0 + (showHostBubble && x >= 0.34 ? x * 0.84 + 0.16 : x) * w;
      const wd = dw => (showHostBubble ? 0.84 : 1) * dw * w;
      ops.forEach(op => {
        let ox = x0 + op.x * w;
        let ow = op.dw * w - 2;
        if (showHostBubble && op.x >= 0.34) {
          ox = x0 + (op.x * 0.84 + 0.16) * w;
          ow = op.dw * 0.84 * w - 2;
        }
        const hiSel = op.sel && st >= 1;
        box(ctx, ox, 114, Math.max(14, ow), 42, ow > 24 ? op.lbl : '', op.col, {
          fillAlpha: hiSel ? 0.45 : 0.28, size: ow > 90 ? 11.5 : 10.5, font: 'mono',
          width: hiSel ? 2.8 : 1.4, bold: hiSel,
        });
        // Mirror on TPU:1 (SPMD)
        box(ctx, ox, 248, Math.max(14, ow), 36, ow > 70 ? op.name : '', op.col, {
          fillAlpha: 0.18, size: 10, font: 'mono', width: 1.1,
        });
      });

      // Highlighted host bubble on step 2
      if (showHostBubble) {
        const gx = x0 + 0.34 * w, gw = 0.105 * w;
        hatchRect(ctx, gx, 114, gw, 42, K.comm, { fillAlpha: 0.18, width: 1.8 });
        tx(ctx, 'Host Bubble', gx + gw / 2, 135, { size: 11.5, color: K.comm, bold: true });
      }
      // Highlighted exposed collective stall on step 3
      if (showCommStall) {
        for (const [cx, cw] of [[0, 0.03], [0.34, 0.04], [0.67, 0.04], [0.97, 0.03]]) {
          box(ctx, x0 + cx * w - 2, 110, cw * w + 2, 50, '', K.hi, { fillAlpha: 0, width: 2.4, dash: [4, 2] });
        }
      }
      // Step 5: the two cores compared
      if (st >= 3.5) box(ctx, x0 - 2, 244, w + 4, 44, '', K.hi, { fillAlpha: 0, width: 2.2 });

      // Name Scope + TF Ops tracks
      box(ctx, x0 + 4, 164, 0.33 * w, 28, 'layer_0 / attn', K.act, { size: 11.5, fillAlpha: 0.22 });
      box(ctx, at(0.34) + 2, 164, wd(0.65), 28, 'layer_0 / ffw', K.axisX, { size: 11.5, fillAlpha: 0.22 });
      box(ctx, x0 + 4, 198, 0.20 * w, 26, 'btd,df->btf (Q,K,V)', K.axisX, { size: 10.5, font: 'mono', fillAlpha: 0.14 });
      box(ctx, at(0.38), 198, wd(0.29) - 2, 26, 'dot_general (btd,df->btf)', K.comp, { size: 10.5, font: 'mono', fillAlpha: 0.16 });
      box(ctx, at(0.71), 198, wd(0.26) - 2, 26, 'dot_general (btf,fd->btd)', K.comp, { size: 10.5, font: 'mono', fillAlpha: 0.16 });

      // Bottom inspector pane (contextual per step, integer Bt bounds)
      fade(ctx, Bt(p, 0, 1), () => {
        facts(ctx, 24, 336, 912, [
          ['Selected XLA Op', 'fusion.16 (hlo_category: convolution fusion)', K.comp],
          ['Wall Duration (TPU:0)', '96,994,547 ns (~97.0 ms) vs roofline 95.61 ms (98.6% MFU)', K.axisY],
          ['HLO Signature', '%fusion.16 = bf16[8,1024,16384]{2,1,0:T(8,128)(2,1)} fusion(%all-gather.11, %all-gather.10)', K.act],
          ['Navigation & Links', 'W/S zoom, A/D pan; click Graph Viewer link to inspect fused ops', C.GREY_B],
        ], { title: 'Trace Viewer Details Pane (book pp. 113-114 & 117)', size: 11.5, lh: 24, color: K.comp });
      });

      fade(ctx, Bt(p, 2, 2), () => {
        facts(ctx, 24, 336, 912, [
          ['Symptom: White Gap Between Ops', 'TPU core sits idle waiting for host Python dispatch or input pipeline', K.comm],
          ['Root Causes', 'Unjitted ops inside step loop, blocking host print/eval, slow data loader', C.WHITE],
          ['How to Confirm', 'Check Overview Page: Op Time Spent on Eager Execution > 0%', K.axisY],
          ['Fix', 'Move full step inside jax.jit, prefetch batches, avoid per-step host sync', K.comp],
        ], { title: 'Diagnosing Host-Device Dispatch Bubbles', size: 11.5, lh: 24, color: K.comm });
      });

      fade(ctx, Bt(p, 3, 4), () => {
        facts(ctx, 24, 336, 912, [
          ['Symptom: Wide Orange AG / RS Bars', 'Exposed ICI collectives sit on the critical path outside MXU compute', K.ici],
          ['FSDP AllGather (book p. 116)', 'Gathers weight shard before matmul; hidden when local batch > ridge', K.axisX],
          ['MP ReduceScatter (fusion.1)', '134.2 MB / 120 GB/s = 1.12 ms roofline vs 1.13 ms measured (99% ICI)', K.axisY],
          ['Fix When Unoverlapped', 'Increase per-shard tokens, mix FSDP+TP, or overlap via jax.shard_map', K.comp],
        ], { title: 'Diagnosing Exposed Collective Communication', size: 11.5, lh: 24, color: K.ici });
      });
    }, { st: 0 });

    s.step('The Trace Viewer plots every TPU core on a shared clock. Repeated layer blocks immediately separate attention (Q, K, V, O) from FFW.', t => {
      t.mark();
    });
    s.step('Clicking fusion.16 opens the inspector: Wall Duration (97.0 ms), exact HLO input/output shapes, source line, and a link to Graph Viewer.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Use W and S to zoom in/out and A and D to pan left/right across repeated Transformer layers.');
      t.then(); t.mark();
    });
    s.step('Empty white gaps in the XLA Ops row indicate host-device bubbles where the TPU stalls waiting on Python dispatch or input data.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Whenever the XLA Ops bar goes blank while host CPU is busy, eliminate eager Python ops or prefetch the data pipeline.');
      t.then(); t.mark();
    });
    s.step('Orange AllGather and ReduceScatter bars show ICI collectives; when they do not overlap MXU math, they add directly to step time.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'In a healthy compute-bound step, green MXU fusions dominate the timeline and collectives occupy a tiny fraction.');
      t.then(); t.mark();
    });
    s.step('Comparing TPU:0 with TPU:1 confirms SPMD lockstep: if one core lags, straggler collectives stall the entire slice.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Next we dissect the exact HLO syntax displayed in the Trace Viewer inspector pane.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 4: Dissecting an XLA HLO Instruction (Book p. 114)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-hlo-anatomy');
    title(s, 'How to Read an XLA Op: Syntax of a TPU HLO Instruction');
    const n = note(s, 'Every single token in an HLO signature encodes hardware facts: dtype, logical shape, memory layout, tiling, and memory space.');

    const tokens = [
      { x: 32, w: 122, txt: '%fusion.3 =', col: K.comp, lbl: 'Op Name', detail: 'At most 1 MXU matmul + arbitrary pointwise VPU ops' },
      { x: 162, w: 166, txt: 'bf16[32,32,4096]', col: K.act, lbl: 'Dtype & Shape', detail: '2 bytes/elem; logical 3D output shape [32, 32, 4096]' },
      { x: 336, w: 222, txt: '{2,1,0:T(8,128)(2,1)', col: K.axisY, lbl: 'Order & Tiling', detail: 'Row-major {2,1,0}; outer (8,128) tile; inner (2,1) 4B word pack' },
      { x: 566, w: 64, txt: 'S(1)}', col: K.axisX, lbl: 'Space', detail: 'S(1) = on-chip VMEM; S(0) = off-chip HBM; S(2)/S(3) = other' },
      { x: 638, w: 290, txt: 'fusion(bf16[32,32,8192]... %fusion.32)', col: K.weight, lbl: 'Input Arguments', detail: 'Consumes producer %fusion.32; calls=%all-reduce-scatter.3' },
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Top full HLO ribbon
      panel(ctx, 24, 58, 912, 108, { color: C.GREY_D, titleColor: C.GREY_A, fill: '#0d1018', fillAlpha: 0.95, title: 'Book p. 114 Example XLA Op' });
      tokens.forEach((tk, idx) => {
        const focus = (st < 0.5) || (st >= 0.5 && st < 1.5 && idx <= 1) || (st >= 1.5 && st < 2.5 && idx === 2) || (st >= 2.5 && idx >= 3);
        box(ctx, tk.x, 100, tk.w, 46, tk.txt, tk.col, {
          size: tk.w < 100 ? 12 : 11.2, font: 'mono', bold: focus,
          fillAlpha: focus ? 0.30 : 0.08, width: focus ? 2.4 : 1.2,
        });
        tx(ctx, tk.lbl, tk.x + tk.w / 2, 156, { size: 11, color: focus ? tk.col : C.GREY_C, bold: focus });
      });

      // Lower visual mapping: 3 hardware/semantic columns
      // Col 1: Fusion Rule (MXU + VPU)
      fade(ctx, st < 0.5 || (st >= 0.5 && st < 1.5) ? 1 : 0.6, () => {
        panel(ctx, 24, 186, 286, 272, { color: K.comp, fill: K.comp, fillAlpha: 0.05, title: '1. Fusion Rule & Shape' });
        box(ctx, 46, 232, 242, 54, 'At Most 1 MXU Dot', K.comp, { sub: 'convolution / dot core', size: 13, subSize: 11, bold: true });
        tx(ctx, '+', 167, 298, { size: 18, color: K.hi, bold: true });
        box(ctx, 46, 310, 242, 54, 'N Pointwise VPU Ops', K.axisX, { sub: 'add, mul, silu, broadcast', size: 13, subSize: 11, bold: true });
        tx(ctx, 'Output: bf16[32, 32, 4096]', 167, 392, { size: 12, font: 'mono', color: K.act, bold: true });
        tx(ctx, '32 x 32 x 4,096 x 2 B = 8.39 MB', 167, 416, { size: 11.5, font: 'mono', color: C.GREY_B });
        tx(ctx, 'Executed in 1 HBM load/store', 167, 440, { size: 11.5, color: K.comp });
      });

      // Col 2: Memory Layout & Two-Level Tiling
      fade(ctx, st < 0.5 || (st >= 1.5 && st < 2.5) ? 1 : 0.6, () => {
        panel(ctx, 328, 186, 304, 272, { color: K.axisY, fill: K.axisY, fillAlpha: 0.05, title: '2. Layout {2,1,0:T(8,128)(2,1)}' });
        tx(ctx, 'Minor-to-major order: 2 -> 1 -> 0', 480, 234, { size: 12, color: C.WHITE, bold: true });
        box(ctx, 348, 252, 82, 42, 'dim 2\n4096', K.axisY, { size: 11, font: 'mono', fillAlpha: 0.28 });
        box(ctx, 439, 252, 82, 42, 'dim 1\n32', K.act, { size: 11, font: 'mono', fillAlpha: 0.24 });
        box(ctx, 530, 252, 82, 42, 'dim 0\n32', K.weight, { size: 11, font: 'mono', fillAlpha: 0.18 });
        tx(ctx, 'fastest (lanes)', 389, 306, { size: 10.5, color: K.axisY });
        tx(ctx, 'sublanes', 480, 306, { size: 10.5, color: K.act });
        tx(ctx, 'outermost', 571, 306, { size: 10.5, color: K.weight });

        box(ctx, 348, 326, 264, 52, 'Outer Tile T(8, 128)', K.axisY, { sub: 'Matches TPU 8x128 VPU lanes', size: 12.5, subSize: 11, bold: true });
        box(ctx, 348, 390, 264, 52, 'Inner Tile (2, 1) for bf16', K.comm, { sub: 'Packs 2 x 2B = 4B word loads', size: 12.5, subSize: 11, bold: true });
      });

      // Col 3: Memory Space S(k) & Producer Input
      fade(ctx, st < 0.5 || st >= 2.5 ? 1 : 0.6, () => {
        panel(ctx, 650, 186, 286, 272, { color: K.axisX, fill: K.axisX, fillAlpha: 0.05, title: '3. Memory Space & Producer' });
        const spaces = [
          { tag: 'S(0)', desc: 'HBM (default if omitted)', col: K.act, hi: false },
          { tag: 'S(1)', desc: 'VMEM (on-chip scratchpad)', col: K.axisX, hi: true },
          { tag: 'S(2)/S(3)', desc: 'SMEM / auxiliary spaces', col: C.GREY_B, hi: false },
        ];
        spaces.forEach((sp, i) => {
          const sy = 228 + i * 44;
          box(ctx, 668, sy, 68, 34, sp.tag, sp.col, { size: 11.5, font: 'mono', bold: sp.hi, fillAlpha: sp.hi ? 0.34 : 0.14 });
          tx(ctx, sp.desc, 746, sy + 17, { size: 11.5, color: sp.hi ? C.WHITE : C.GREY_B, align: 'left', bold: sp.hi });
        });

        box(ctx, 668, 372, 108, 42, '%fusion.32', K.weight, { size: 11.5, font: 'mono', fillAlpha: 0.24 });
        vec(ctx, 780, 393, 814, 393, K.ici, { width: 2.2, head: 7 });
        box(ctx, 818, 372, 100, 42, '%fusion.3', K.comp, { size: 11.5, font: 'mono', fillAlpha: 0.28 });
        tx(ctx, 'calls=%all-reduce-scatter.3 (8192 -> 4096)', 793, 438, { size: 10.8, font: 'mono', color: K.ici });
      });
    }, { st: 0 });

    s.step('Each XLA op prints five structured fields: op name, dtype and shape, minor-to-major layout and tiling, memory space, and inputs.', t => {
      t.mark();
    });
    s.step('A fusion op combines at most one MXU matrix multiplication with pointwise VPU operations, producing bf16[32, 32, 4096] (8.39 MB).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Both 32 and 4,096 divide 8 and 128 cleanly, so this tensor incurs zero tiling padding overhead.');
      t.then(); t.mark();
    });
    s.step('Layout {2,1,0:T(8,128)(2,1)} lists dimensions from minor to major (row-major) and packs bf16 into 8x128 outer tiles and 2x1 4-byte pairs.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Because 8x128 matches the TPU VPU vector registers, aligned shapes stream into VMEM without wasted lanes.');
      t.then(); t.mark();
    });
    s.step('S(1) pins this buffer in on-chip VMEM rather than off-chip HBM S(0); %fusion.32 feeds in and calls=%all-reduce-scatter.3 halves 8192 to 4096.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Tracing producer names like %fusion.32 backward reconstructs data dependencies directly inside the profiler.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 5: Two-Level Tensor Tiling, Word Packing, & Padding Cliff (Book p. 115)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-tiling-padding');
    title(s, 'Tensor Tiling in Memory: Padding Waste and bf16 Word Packing');
    const n = note(s, 'Book p. 115: f32[3, 5]{1,0:T(2,2)} pads to [4, 6] (24 vs 15 elements, 1.60x memory) so every 2x2 tile sits contiguously.');

    const tileColors = [K.act, K.ici, K.comp, K.axisZ, K.axisY, K.weight];
    const grid4x8 = (D.tiling && D.tiling.word_4x8_grid) || [
      [0, 2, 4, 6, 8, 10, 12, 14],
      [1, 3, 5, 7, 9, 11, 13, 15],
      [16, 18, 20, 22, 24, 26, 28, 30],
      [17, 19, 21, 23, 25, 27, 29, 31],
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Steps 0..1: f32[3,5]{1,0:T(2,2)} 2D tiled matrix -> sequential memory ribbon
      fade(ctx, Bt(p, 0, 1), () => {
        panel(ctx, 24, 56, 408, 252, { color: K.act, fill: K.act, fillAlpha: 0.04, title: 'f32[3, 5]{1,0:T(2,2)} -> Padded [4, 6]' });
        const gx0 = 96, gy0 = 104, cw = 50, ch = 44;
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 6; c++) {
            const tx0 = gx0 + c * cw, ty0 = gy0 + r * ch;
            const tileIdx = Math.floor(r / 2) * 3 + Math.floor(c / 2);
            const col = tileColors[tileIdx];
            const isPad = r >= 3 || c >= 5;
            if (isPad) {
              hatchRect(ctx, tx0 + 2, ty0 + 2, cw - 4, ch - 4, K.comm, { radius: 4, fillAlpha: 0.14 });
              tx(ctx, 'pad', tx0 + cw / 2, ty0 + ch / 2, { size: 10.5, font: 'mono', color: K.comm });
            } else {
              box(ctx, tx0 + 2, ty0 + 2, cw - 4, ch - 4, `${r},${c}`, col, {
                size: 11.5, font: 'mono', fillAlpha: 0.28, radius: 4,
              });
            }
          }
        }
        // Bold 2x2 outer tile borders
        for (let tr = 0; tr < 2; tr++) {
          for (let tc = 0; tc < 3; tc++) {
            ctx.save();
            rrect(ctx, gx0 + tc * 2 * cw, gy0 + tr * 2 * ch, 2 * cw, 2 * ch, 5);
            ctx.strokeStyle = C.WHITE; ctx.lineWidth = 2.0; ctx.stroke();
            ctx.restore();
          }
        }
        ctx.save();
        ctx.translate(56, gy0 + 88);
        ctx.rotate(-Math.PI / 2);
        tx(ctx, 'rows: 3 -> 4', 0, 0, { size: 11.5, color: K.axisY, bold: true });
        ctx.restore();
        tx(ctx, 'cols = 5 -> 6 (15 live, 9 padded = 1.60x)', 246, 294, { size: 11.5, color: C.GREY_A });

        // Right: Sequential linear memory layout (2 rows of 12 slots = 24 slots)
        panel(ctx, 452, 56, 484, 252, { color: K.axisY, fill: K.axisY, fillAlpha: 0.04, title: 'Sequential Order in Linear HBM (24 Slots)' });
        const seq = [];
        for (let tr = 0; tr < 4; tr += 2) {
          for (let tc = 0; tc < 6; tc += 2) {
            const tileIdx = (tr / 2) * 3 + (tc / 2);
            for (let dr = 0; dr < 2; dr++) {
              for (let dc = 0; dc < 2; dc++) {
                const rr = tr + dr, cc = tc + dc;
                seq.push({ rr, cc, pad: rr >= 3 || cc >= 5, col: tileColors[tileIdx] });
              }
            }
          }
        }
        const visCount = 12 + Math.floor(12 * clamp(st) + 1e-6); // the second row is walked at step 2
        seq.forEach((slot, idx) => {
          const row = Math.floor(idx / 12), colIdx = idx % 12;
          const sx = 470 + colIdx * 37.5, sy = 114 + row * 82;
          if (idx >= visCount) return;
          fade(ctx, 1, () => {
            if (slot.pad) {
              hatchRect(ctx, sx, sy, 33, 38, K.comm, { radius: 3 });
              tx(ctx, 'X', sx + 16.5, sy + 19, { size: 10.5, font: 'mono', color: K.comm });
            } else {
              box(ctx, sx, sy, 33, 38, `${slot.rr},${slot.cc}`, slot.col, { size: 10, font: 'mono', fillAlpha: 0.30, radius: 3 });
            }
            tx(ctx, String(idx), sx + 16.5, sy + 50, { size: 9.5, font: 'mono', color: C.GREY_C });
          });
        });
        tx(ctx, 'Row 0-1 tiles (slots 0..11): 10 live + 2 pad', 694, 178, { size: 11, color: C.GREY_B });
        if (st >= 0.8) tx(ctx, 'Row 2-3 tiles (slots 12..23): 5 live + 7 pad', 694, 260, { size: 11, color: K.comm });

        facts(ctx, 24, 326, 912, [
          ['Logical elements (3 x 5)', '15 floats (60 B in f32)', K.act],
          ['Padded tiled shape (4 x 6)', '24 floats (96 B in f32 -> 1.60x expansion, 37.5% waste)', K.comm],
          ['Intra-tile order', 'Row-major: (0,0), (0,1), (1,0), (1,1), then next 2x2 tile', K.axisY],
        ], { title: 'Exact Verification of Book p. 115 T(2,2) Tiling', size: 11.5, lh: 24, color: K.act });
      });

      // Step 2: bf16[4,8]{1,0:T(2,4)(2,1)} two-level word packing (book p. 115)
      fade(ctx, Bt(p, 2, 2), () => {
        panel(ctx, 24, 56, 564, 396, {
          color: K.weight, fill: K.weight, fillAlpha: 0.04, title: 'bf16[4, 8]{1,0:T(2,4)(2,1)}: Outer (2,4) Tiles + Inner (2,1) Pairs',
        });
        const gx0 = 56, gy0 = 108, cw = 62, ch = 66;
        const qCols = [K.act, K.ici, K.comp, K.axisZ];
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 8; c++) {
            const qIdx = Math.floor(r / 2) * 2 + Math.floor(c / 4);
            const col = qCols[qIdx];
            const bx = gx0 + c * cw, by = gy0 + r * ch;
            box(ctx, bx + 2, by + 2, cw - 4, ch - 4, String(grid4x8[r][c]), col, {
              size: 16, font: 'mono', bold: true, fillAlpha: 0.24, radius: 4, width: 1.0,
            });
          }
        }
        // Red (2,1) vertical word-pair boxes (matching book p. 115)
        for (let br = 0; br < 4; br += 2) {
          for (let c = 0; c < 8; c++) {
            ctx.save();
            rrect(ctx, gx0 + c * cw + 3, gy0 + br * ch + 3, cw - 6, 2 * ch - 6, 5);
            ctx.strokeStyle = K.comm; ctx.lineWidth = 2.2; ctx.stroke();
            ctx.restore();
          }
        }
        // Outer (2,4) quadrant dividers
        seg(ctx, gx0 + 4 * cw, gy0 - 4, gx0 + 4 * cw, gy0 + 4 * ch + 4, C.WHITE, { width: 2.6 });
        seg(ctx, gx0 - 4, gy0 + 2 * ch, gx0 + 8 * cw + 4, gy0 + 2 * ch, C.WHITE, { width: 2.6 });
        tx(ctx, 'Numbers = linear memory index (0..31); red vertical boxes = 2x1 bf16 pairs (4 bytes)', 306, 404, {
          size: 11.5, color: K.hi,
        });
        tx(ctx, 'Outer (2,4) tiles walk left-to-right, top-to-bottom: [0..7], [8..15], [16..23], [24..31]', 306, 428, {
          size: 11.2, color: C.GREY_B,
        });

        facts(ctx, 608, 56, 328, [
          ['Outer T(2,4)', '4 blocks of 8 elems', K.act],
          ['Inner (2,1)', '2x bf16 = 4B word', K.comm],
          ['Linear order', '(0,0)=0, (1,0)=1 ...', K.axisY],
          ['TPU reason', '4-byte VPU word loads', K.comp],
          ['TPU tile', 'T(8,128)(2,1) = 1024', K.weight],
        ], { title: 'Why Two-Level Tiling Exists', size: 11.5, lh: 34, color: K.comm });
      });

      // Steps 3..4: Real TPU T(8,128)(2,1) padding cliff + Layout.AUTO retiling fix
      fade(ctx, Bt(p, 3, 4), () => {
        panel(ctx, 24, 56, 558, 396, {
          color: K.comm, fill: K.comm, fillAlpha: 0.04, title: 'TPU T(8, 128)(2, 1) Padding Expansion Across Tensor Shapes',
        });
        const items = [
          { lbl: 'Scalar-like [1, 1]', exp: 1024.0, w: 99.9, col: K.comm },
          { lbl: 'MoE router [3, 50]', exp: 6.83, w: 85.4, col: K.comm },
          { lbl: 'Tiny [4, 64]', exp: 4.00, w: 75.0, col: K.ici },
          { lbl: 'Unaligned [7, 130]', exp: 2.25, w: 55.6, col: K.axisY },
          { lbl: 'Vocab [32, 50257]', exp: 1.001, w: 0.1, col: K.axisX },
          { lbl: 'FFW [8, 1024, 8192]', exp: 1.000, w: 0.0, col: K.comp },
        ];
        items.forEach((it, idx) => {
          const yy = 114 + idx * 52;
          tx(ctx, it.lbl, 198, yy + 14, { size: 12, font: 'mono', color: C.WHITE, align: 'right' });
          const barW = Math.max(24, (Math.log10(it.exp) / Math.log10(1024)) * 221 + 24);
          const valLbl = `${it.exp >= 10 ? it.exp.toFixed(0) : it.exp.toFixed(2)}x`;
          const inside = barW >= 58;
          box(ctx, 210, yy, barW, 28, inside ? valLbl : '', it.col, {
            size: 11.5, font: 'mono', bold: true, fillAlpha: 0.30,
          });
          if (!inside) {
            tx(ctx, valLbl, 210 + barW + 8, yy + 14, { size: 11.5, font: 'mono', color: it.col, align: 'left', bold: true });
          }
          tx(ctx, `${it.w.toFixed(1)}% pad`, 566, yy + 14, { size: 11.5, font: 'mono', color: it.col, align: 'right' });
        });
        tx(ctx, 'Log scale of memory expansion = ceil(d0/8)*8 * ceil(d1/128)*128 / (d0*d1)', 303, 434, {
          size: 11.2, color: C.GREY_B,
        });

        // Right panel: Retiling copy overhead & Layout.AUTO (book p. 115 fn. 4)
        panel(ctx, 600, 56, 336, 396, {
          color: st >= 4 ? K.comp : K.axisY, fill: st >= 4 ? K.comp : K.axisY, fillAlpha: 0.05,
          title: st >= 4 ? 'Fix: Layout.AUTO Eliminates Copies' : 'Hidden Cost: Retiling copy Ops',
        });
        box(ctx, 624, 104, 288, 62, 'Input {1,0:T(8,128)}', K.act, { sub: 'Default host/mock layout', size: 12.5, subSize: 11 });
        if (st < 4) {
          vec(ctx, 768, 170, 768, 206, K.comm, { width: 2.4, head: 8 });
          box(ctx, 624, 210, 288, 68, '%copy.12 (Retile)', K.comm, { sub: 'Full HBM read + write (2x size)', size: 12.5, subSize: 11, bold: true });
          vec(ctx, 768, 282, 768, 318, K.comm, { width: 2.4, head: 8 });
          box(ctx, 624, 322, 288, 62, 'Kernel Preferred {0,1:T(8,128)}', K.weight, { sub: 'Wasted HBM bandwidth before dot', size: 12, subSize: 10.5 });
          tx(ctx, 'Watch for copy ops in Trace Viewer', 768, 420, { size: 12, color: K.comm, bold: true });
        } else {
          seg(ctx, 768, 170, 768, 196, K.comp, { width: 2.8 });
          vec(ctx, 768, 220, 768, 250, K.comp, { width: 2.8, head: 9 });
          tx(ctx, 'in_shardings = Format(Layout.AUTO)', 768, 208, { size: 11.5, font: 'mono', color: K.comp, bold: true });
          box(ctx, 624, 254, 288, 68, 'XLA Picks Preferred Layout', K.comp, { sub: 'Load tensor in target tiling', size: 12.5, subSize: 11, bold: true });
          tx(ctx, 'Zero internal retiling copy ops', 768, 344, { size: 11.5, color: K.comp, bold: true });
          tx(ctx, 'Book p. 115 fn. 4: pass AUTO layout', 768, 376, { size: 11.5, color: K.axisY });
          tx(ctx, 'Pad model dims to multiples of (8, 128)', 768, 408, { size: 11.5, color: C.GREY_A });
        }
      });
    }, { st: 0 });

    s.step('A 2D array f32[3, 5] under T(2, 2) pads to [4, 6], turning 15 logical floats into 24 stored slots (1.60x memory expansion).', t => {
      t.mark();
    });
    s.step('Walking tiles in row-major order lays out each 2x2 chunk contiguously in HBM, placing 9 wasted padding slots along the ragged edges.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Every tile boundary aligns cleanly to hardware vector widths, trading edge padding for contiguous VMEM loads.');
      t.then(); t.mark();
    });
    s.step('For bf16[4, 8]{1,0:T(2,4)(2,1)}, an inner (2, 1) tile pairs vertically adjacent 2-byte elements into 4-byte loads (indices 0, 1, 2, 3...).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'This exact 0..31 numbering matches book p. 115 and scales directly to TPU T(8, 128)(2, 1).');
      t.then(); t.mark();
    });
    s.step('Under TPU T(8, 128), tiny unaligned tensors explode in size (6.83x for [3, 50]), while multiples of (8, 128) pay 0% padding.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Even aligned tensors lose time if XLA inserts a copy op to retile between mismatched layouts.');
      t.then(); t.mark();
    });
    s.step('Passing Layout.AUTO lets jax.jit choose the kernel preferred layout so tensors load directly without extra HBM retiling copies.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Keep minor tensor dimensions divisible by 8 and 128, and audit Trace Viewer for stray copy ops.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 6: XLA Graph Viewer: Fusion Boundary & ReduceScatter Lowering
   * ================================================================== */
  (function () {
    const s = new Scene('#s-graph-viewer');
    title(s, 'The XLA Graph Viewer: Fused Subgraphs and Collective Lowering');
    const n = note(s, 'Book p. 116: Graph Viewer wraps an entire fusion in one red box executed in a single HBM pass around one blue MXU matmul.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Steps 0..1: fusion.143 red fusion subgraph (book p. 116)
      fade(ctx, Bt(p, 0, 1), () => {
        // External input producers above fusion boundary
        box(ctx, 250, 56, 170, 38, '%all-gather.14 (W)', K.ici, { size: 11.5, font: 'mono', fillAlpha: 0.24 });
        box(ctx, 540, 56, 170, 38, '%get-tuple-elem (X)', K.act, { size: 11.5, font: 'mono', fillAlpha: 0.24 });
        vec(ctx, 335, 96, 335, 122, K.ici, { width: 2.0, head: 7 });
        vec(ctx, 625, 96, 625, 122, K.act, { width: 2.0, head: 7 });

        // Red outer fusion box (book p. 116)
        panel(ctx, 130, 122, 700, 266, {
          color: K.comm, fill: K.comm, fillAlpha: 0.08, width: 2.2,
          title: 'fusion.143  (Executed in One HBM Load/Store Pass)',
        });

        // Parameter nodes (orange/gold)
        box(ctx, 258, 162, 154, 40, 'Parameter 0 (W)', K.axisY, { size: 11.5, font: 'mono', fillAlpha: 0.28 });
        box(ctx, 548, 162, 154, 40, 'Parameter 1 (X)', K.axisY, { size: 11.5, font: 'mono', fillAlpha: 0.28 });
        box(ctx, 718, 162, 92, 40, 'Param 2', K.axisY, { size: 11, font: 'mono', fillAlpha: 0.22 });

        // Pointwise VPU nodes (broadcast / multiply / convert)
        box(ctx, 154, 232, 152, 38, 'convert / scale', K.axisX, { size: 11.5, font: 'mono', fillAlpha: 0.20 });
        box(ctx, 548, 232, 154, 38, 'broadcast / mul', K.axisX, { size: 11.5, font: 'mono', fillAlpha: 0.20 });

        vec(ctx, 310, 204, 230, 230, C.GREY_B, { width: 1.6, head: 6 });
        vec(ctx, 625, 204, 625, 230, C.GREY_B, { width: 1.6, head: 6 });
        vec(ctx, 764, 204, 680, 230, C.GREY_B, { width: 1.6, head: 6 });

        // Single Blue MXU Matmul Core (highlighted strongly on step 1)
        const hlBlue = st >= 1;
        box(ctx, 344, 304, 272, 62, 'convolution / dot (MXU Core)', K.act, {
          sub: '1 big matmul inside fusion.143', size: 13, subSize: 11, bold: true,
          fillAlpha: hlBlue ? 0.42 : 0.24, width: hlBlue ? 2.8 : 1.8,
        });
        vec(ctx, 250, 272, 410, 302, K.comp, { width: 2.0, head: 7 });
        vec(ctx, 355, 204, 445, 302, K.comp, { width: 2.0, head: 7 });
        vec(ctx, 625, 272, 545, 302, K.comp, { width: 2.0, head: 7 });

        // Output leaving fusion
        vec(ctx, 480, 368, 480, 412, K.comp, { width: 2.4, head: 8 });
        box(ctx, 350, 414, 260, 36, 'Output written once to HBM', K.comp, { size: 12, bold: true, fillAlpha: 0.22 });
      });

      // Steps 2..3: fusion.1 ReduceScatter lowering (book p. 117 + real 8-device M3 Max mirror)
      fade(ctx, Bt(p, 2, 3), () => {
        panel(ctx, 28, 56, 560, 396, {
          color: K.comm, fill: K.comm, fillAlpha: 0.06, width: 2.0,
          title: 'Book p. 117 Graph Viewer: fusion.1 (kind=kCustom)',
        });
        box(ctx, 68, 102, 236, 46, 'Parameter 0', K.axisY, { sub: 'bf16[8, 1024, 8192] {U_MP}', size: 12, subSize: 10.5, bold: true });
        box(ctx, 378, 102, 184, 46, 'partition-id (u32)', K.axisX, { sub: 'selects shard slice', size: 12, subSize: 10.5 });

        vec(ctx, 186, 150, 186, 186, K.ici, { width: 2.2, head: 7 });
        box(ctx, 68, 190, 236, 66, 'all-reduce.17', K.ici, {
          sub: 'bf16[8, 1024, 8192] sum across MP=2', size: 13, subSize: 10.8, bold: true, fillAlpha: 0.30,
        });

        vec(ctx, 470, 150, 470, 224, K.axisX, { width: 1.8, head: 6 });
        box(ctx, 378, 228, 184, 44, 'multiply (id * 4096)', K.axisX, { size: 11.5, font: 'mono', fillAlpha: 0.20 });

        vec(ctx, 186, 258, 268, 304, K.ici, { width: 2.2, head: 7 });
        vec(ctx, 470, 274, 376, 304, K.axisX, { width: 2.0, head: 7 });
        box(ctx, 166, 306, 294, 58, 'dynamic-slice.147', K.comp, {
          sub: 'slices [8, 1024, 4096] -> ReduceScatter', size: 13, subSize: 11, bold: true, fillAlpha: 0.30,
        });
        vec(ctx, 313, 366, 313, 398, K.comp, { width: 2.2, head: 7 });
        box(ctx, 178, 400, 270, 38, 'Output: bf16[8, 1024, 4096]', K.comp, { size: 11.5, font: 'mono', bold: true });

        // Right panel: Real 8-device Apple M3 Max JAX 0.12.1 HLO mirror (step 3 emphasis)
        const rAlpha = G(p, 3);
        if (rAlpha > 0.02) fade(ctx, rAlpha, () => {
          panel(ctx, 608, 56, 328, 396, {
            color: K.comp, fill: K.comp, fillAlpha: 0.05, title: 'Verified Local JAX 0.12.1 HLO (8 CPUs)',
          });
          tx(ctx, '4x2 (dp, mp) Sharded FFW Output:', 772, 108, { size: 12, color: C.WHITE, bold: true });
          box(ctx, 628, 126, 288, 134, '', K.act, { fillAlpha: 0.10 });
          tx(ctx, '%all-reduce = f32[4,64,128]', 640, 150, { size: 11, font: 'mono', color: K.ici, align: 'left' });
          tx(ctx, '  replica_groups=[4,2]<=[8]', 640, 170, { size: 10.8, font: 'mono', color: C.GREY_B, align: 'left' });
          tx(ctx, 'ROOT %bitcast_dynamic-slice', 640, 202, { size: 11, font: 'mono', color: K.comp, align: 'left' });
          tx(ctx, '  = f32[4,64,64] (%all-reduce,', 640, 222, { size: 10.8, font: 'mono', color: C.GREY_B, align: 'left' });
          tx(ctx, '    %partition-id.1)', 640, 242, { size: 10.8, font: 'mono', color: K.axisX, align: 'left' });

          facts(ctx, 628, 278, 288, [
            ['all-reduce present', 'True', K.comp],
            ['dynamic-slice present', 'True', K.comp],
            ['Max |sharded - ref|', '5.36e-7', K.axisY],
            ['TPU compiler pass', 'Fuses to 1-hop RS', K.ici],
          ], { title: 'checks/ch09_checks.py Check 4', size: 11.5, lh: 26, color: K.comp });
        });
      });
    }, { st: 0 });

    s.step('Graph Viewer renders each HLO fusion as a red bounding box showing every parameter and pointwise op executed in one HBM pass.', t => {
      t.mark();
    });
    s.step('Inside fusion.143, orange parameter boxes and teal VPU ops funnel into one blue MXU matmul node; hovering reveals Python line numbers.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'When a fusion looks unexpectedly slow, check Graph Viewer for stray broadcasts, fp32 casts, or extra copies.');
      t.then(); t.mark();
    });
    s.step('Inspecting fusion.1 (book p. 117) reveals an all-reduce followed by dynamic-slice using partition-id, which TPU XLA compiles to ReduceScatter.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Halving [8, 1024, 8192] to [8, 1024, 4096] via ReduceScatter costs half the ICI traffic of a full AllReduce.');
      t.then(); t.mark();
    });
    s.step('Running an 8-device (DP=4, MP=2) FFW block locally in JAX 0.12.1 reproduces the exact all-reduce + dynamic-slice HLO pattern.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Verified numerically against the unsharded baseline to 5.36e-7 max absolute error on Apple M3 Max.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 7: Example Profile Roofline Audit on 8 TPUv2 Cores (Book pp. 116-118)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-example-profile');
    title(s, 'Section 9.2.4 Roofline Audit: FFW Up-Projection, ReduceScatter, and Q-Projection');
    const n = note(s, 'Every op in the 8-core TPUv2 example profile sits on a log-log roofline (peak 23 TFLOPs/s/core, HBM ridge ~77 FLOPs/B).');

    const C_CORE = 23e12;
    const W_HBM = 3.0e11;

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Left/Main Roofline plot (yr upper bound 1e14 = 4.35x peak 2.3e13)
      // All labels placed with >= 22 px clearance from curves, dots, and one another.
      const pts = [
        {
          I: PROF.ffw_up.intensity, y: C_CORE * (PROF.ffw_up.mfu_pct / 100),
          label: '', color: K.comp, u: 1,
        },
        {
          I: PROF.q_proj_32h.intensity, y: C_CORE,
          label: 'Q 32h roofline', color: K.axisY, dx: -10, dy: -18, align: 'right', u: st >= 2 ? 1 : 0,
        },
        {
          I: PROF.q_proj_shot_16h.intensity, y: C_CORE * (PROF.q_proj_shot_16h.mfu_pct / 100),
          label: '', color: K.act, u: st >= 3 ? 1 : 0,
        },
        {
          I: 1.0, y: W_HBM * 1.0,
          label: 'Decode B=1 (HBM)', color: K.comm, dx: 14, dy: 16, align: 'left', u: st >= 4 ? 1 : 0,
        },
      ];

      const rf = roofline(ctx, {
        x: 78, y: 66, w: 500, h: 356,
        xr: [0.5, 1e4], yr: [1e11, 1e14],
        xt: [1, 10, 77, 1000, 1e4],
        yt: [1e11, 1e12, 1e13, 1e14],
        xlab: 'Arithmetic Intensity I (FLOPs / byte)',
        ylab: 'Throughput per TPUv2 Core (FLOPs / s)',
        ylabDx: 52,
        regionLabels: false,
        curves: [{
          bw: W_HBM, peak: C_CORE, color: K.comp,
          label: '', ridgeLabel: ' ',
        }],
        points: pts,
      });

      // Custom non-colliding region, curve, ridge, and Shot fusion.169 labels (>= 20 px clearance)
      const rx = rf.P.X(76.7);
      tx(ctx, 'Bandwidth-bound', (78 + rx) / 2, 82, { size: 12.5, color: K.comm, bold: true });
      tx(ctx, 'Compute-bound', (rx + 578) / 2, 82, { size: 12.5, color: K.comp, bold: true });
      tx(ctx, 'TPUv2 Core (23 TFLOPs/s)', 570, 104, { size: 12, color: K.comp, align: 'right', bold: true });
      tx(ctx, 'I_{crit} = 77', rx, 122, { size: 12, font: 'math', color: K.axisY, bold: true });

      // Left of the three verticals at I = 1,365, 2,048 and 3,277
      const lx = rf.P.X(1365) - 12;
      tx(ctx, 'FFW Up (98.6% MFU)', lx, 172, { size: 12, color: K.comp, align: 'right', bold: true });
      seg(ctx, lx + 3, 170, rf.P.X(PROF.ffw_up.intensity) - 5, 150, K.comp, { width: 1.2, dash: [3, 2] });
      if (st >= 2.5) {
        const sx = rf.P.X(PROF.q_proj_shot_16h.intensity);
        const sy = rf.P.Y(C_CORE * (PROF.q_proj_shot_16h.mfu_pct / 100));
        seg(ctx, sx - 3, sy + 7, lx + 3, 206, K.act, { width: 1.3, dash: [3, 2] });
        tx(ctx, 'fusion.169 (86.1%)', lx, 212, { size: 12.5, color: K.act, align: 'right', bold: true });
      }

      // Right audit scorecard (changes per step, exact integer Bt bounds)
      fade(ctx, Bt(p, 0, 0), () => {
        facts(ctx, 602, 66, 336, [
          ['Hardware slice', '8 TPUv2 cores (4x2)', K.act],
          ['Sharding', '4-way DP x 2-way MP', K.axisX],
          ['Local In shape', 'bf16[8, 1024, 8192]', K.act],
          ['Local W1 shape', 'bf16[8192, 16384]', K.weight],
          ['Local Out shape', 'bf16[8, 1024, 16384]', K.comp],
          ['Per-core FLOPs', '2.199e12 FLOPs', K.axisY],
          ['Roofline T_math', '95.61 ms', K.comp],
          ['Observed trace', '96.995 ms (98.6% MFU)', K.hi],
        ], { title: 'FFW Up-Projection (fusion.16)', size: 11.5, lh: 26, color: K.comp });
      });

      fade(ctx, Bt(p, 1, 1), () => {
        facts(ctx, 602, 66, 336, [
          ['Op (book p. 117)', 'fusion.1 (ReduceScatter)', K.ici],
          ['Input tensor', 'bf16[8, 1024, 8192]', K.act],
          ['Output tensor', 'bf16[8, 1024, 4096]', K.comp],
          ['DP shard V', '134.22 MB (2*8*1024*8192)', K.axisY],
          ['1-way hop', '67.1 MB @ 60 GB/s', K.ici],
          ['Bidi formula', 'V / 120 GB/s = 1.12 ms', K.comp],
          ['Observed trace', '1.13 ms (99.0% ICI eff)', K.hi],
          ['Share of FFW step', '1.13 / 97 ms (~1.2%)', C.GREY_B],
        ], { title: 'MP ReduceScatter (fusion.1)', size: 11.5, lh: 26, color: K.ici });
      });

      fade(ctx, Bt(p, 2, 2), () => {
        facts(ctx, 602, 66, 336, [
          ['Book p. 118 prompt', 'W_Q [8192, 32, 256]', K.weight],
          ['Megatron MP=2', '16 local heads (4096 col)', K.axisY],
          ['Local In shape', 'bf16[8, 1024, 8192]', K.act],
          ['Per-core FLOPs', '5.498e11 FLOPs', K.axisY],
          ['Global FLOPs (8x)', '4.398e12 FLOPs', C.WHITE],
          ['Intensity I', '2,048 FLOPs/B (compute)', K.comp],
          ['Roofline T_math', '23.90 ms (1/4 of FFW)', K.hi],
          ['Why 1/4 of FFW?', '32*256 = 8192 = F / 4', C.GREY_B],
        ], { title: 'Inline Q-Projection (32 Heads)', size: 11.5, lh: 26, color: K.axisY });
      });

      fade(ctx, Bt(p, 3, 3), () => {
        facts(ctx, 602, 66, 336, [
          ['Screenshot op', 'fusion.169 (p. 118)', K.act],
          ['Local W in HLO', 'bf16[8192, 8, 256, 1]', K.weight],
          ['Local head width', '8 * 256 = 2,048 cols', K.axisY],
          ['Per-core FLOPs', '2.749e11 FLOPs', C.WHITE],
          ['Intensity I', '1,365 FLOPs/B (compute)', K.comp],
          ['Roofline T_math', '11.95 ms', K.comp],
          ['Observed trace', '13.883 ms (86.1% MFU)', K.hi],
          ['Reconcile', '8 local = 16 glob (MP=2)', K.comm],
        ], { title: 'Screenshot fusion.169 Audit', size: 11.5, lh: 26, color: K.act });
      });

      fade(ctx, Bt(p, 4, 4), () => {
        facts(ctx, 602, 66, 336, [
          ['FFW Up (fusion.16)', '95.61 vs 97.0 ms (98.6%)', K.comp],
          ['ReduceScatter', '1.12 vs 1.13 ms (99.0%)', K.ici],
          ['Shot fusion.169', '11.95 vs 13.88 ms (86.1%)', K.act],
          ['Prose Q 32-head', '23.90 ms predicted', K.axisY],
          ['Why all >= 86%?', '8,192 tok/shard >> I_crit', K.comp],
          ['Contrast: Decode', 'B=1, T=1 -> I = 1.0 FLOP/B', K.comm],
          ['Decode regime', 'HBM-bound (~77x slower)', K.comm],
        ], { title: 'Roofline Takeaway: Batch Size Rules', size: 11.5, lh: 28, color: K.hi });
      });
    }, { st: 0 });

    s.step('FFW up-projection (fusion.16) executes 2.20 TFLOPs/core at I = 3,277 FLOPs/B, taking 97.0 ms against a 95.61 ms roofline (98.6% MFU).', t => {
      t.mark();
    });
    s.step('The following MP ReduceScatter (fusion.1) exchanges 67.1 MB per direction on 120 GB/s bidi ICI: 1.12 ms roofline vs 1.13 ms measured.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'At 8,192 tokens per DP shard, the 1.13 ms collective is barely 1.2% of the 97 ms matmul.');
      t.then(); t.mark();
    });
    s.step('For book p. 118 inline Q-projection W_Q[8192, 32, 256] under 2-way MP (16 local heads), roofline time is 23.90 ms, exactly 1/4 of FFW.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Because 32 x 256 = 8,192 equals F / 4 = 32,768 / 4, the Q-projection FLOP count is exactly one quarter of FFW.');
      t.then(); t.mark();
    });
    s.step('The actual screenshot HLO (fusion.169) shows local W shape [8192, 8, 256, 1] (8 local heads): 11.95 ms roofline vs 13.88 ms observed (86.1% MFU).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Reading the HLO shape directly resolves the 2x difference between the 32-head prose prompt and the 16-global-head trace.');
      t.then(); t.mark();
    });
    s.step('Dropping from 8,192 tokens/shard to single-token decode (B=1, T=1) plunges intensity from 2,048 to 1.0 FLOP/B, deep in the red HBM wall.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Always verify each Trace Viewer op against its roofline: the closer to 100%, the less there is left to gain.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 8: Memory Profile Timeline, Fragmentation, and Rematerialization
   * ================================================================== */
  (function () {
    const s = new Scene('#s-memory-profile');
    title(s, 'The Memory Profile: Live Heap, Allocator Fragmentation, and Rematerialization');
    const n = note(s, 'Book p. 118 shows steady-state stack (~1.7 GiB) + static heap (~5.8 GiB) = 7.5 GiB allocated out of 16 GiB HBM.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;

      // Dual-axis Memory Timeline Graph matching book p. 118
      const P = axes({
        x: 84, y: 74, w: 540, h: 320,
        xr: [0, 10], yr: [0, 18],
        xt: [0, 2, 4, 6, 8, 10],
        yt: [0, 4, 8, 12, 16],
        fx: v => `${v} s`,
        fy: v => `${v} GiB`,
        xlab: 'Execution Timeline (forward -> backward -> optimizer)',
        ylab: 'HBM Usage (GiB)',
        ylabDx: 52,
      });

      // Shaded regions depending on step
      const ts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
      const stack = ts.map(() => 1.7);
      const stat = ts.map(() => 7.5);

      // Compute dynamic live curve based on step
      let dynLive, dynRes, fragPct;
      if (st < 1) {
        dynLive = ts.map(() => 7.5);
        dynRes = ts.map(() => 7.5);
        fragPct = 1.5;
      } else if (st < 2) {
        // Forward staircase up to peak 14.0 GiB live, zero frag
        const bump = [0, 1.3, 2.6, 3.9, 5.2, 6.5, 5.4, 3.9, 2.4, 1.0, 0];
        dynLive = ts.map((_, i) => 7.5 + bump[i]);
        dynRes = dynLive.slice();
        fragPct = 2.0;
      } else if (st < 3) {
        // High fragmentation (18%) pushes peak past 16 GiB OOM wall
        const bump = [0, 1.5, 3.0, 4.5, 6.0, 7.5, 6.2, 4.5, 2.8, 1.2, 0];
        dynLive = ts.map((_, i) => 7.5 + bump[i]);
        dynRes = ts.map((_, i) => 7.5 + bump[i] / 0.82); // 7.5 + 9.15 = 16.65 GiB > 16 GiB
        fragPct = 18.0;
      } else {
        // Rematerialization (jax.checkpoint) slashes dynamic activations
        const bump = [0, 0.5, 0.9, 1.3, 1.7, 2.25, 2.1, 1.6, 1.1, 0.5, 0];
        dynLive = ts.map((_, i) => 7.5 + bump[i]);
        dynRes = ts.map((_, i) => 7.5 + bump[i] / 0.88); // peak ~10.06 GiB
        fragPct = 12.0;
      }

      // Draw stacked filled areas (clipped to plot box)
      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();

      const fillBand = (yBot, yTop, col, alpha) => {
        ctx.beginPath();
        ctx.moveTo(P.X(ts[0]), P.Y(yBot[0]));
        for (let i = 0; i < ts.length; i++) ctx.lineTo(P.X(ts[i]), P.Y(yTop[i]));
        for (let i = ts.length - 1; i >= 0; i--) ctx.lineTo(P.X(ts[i]), P.Y(yBot[i]));
        ctx.closePath();
        ctx.fillStyle = col; ctx.globalAlpha = alpha; ctx.fill();
        ctx.globalAlpha = 1;
      };

      const zeros = ts.map(() => 0);
      const ceil16 = ts.map(() => 16.0);
      // Free green band (up to 16 GiB where reserved < 16)
      fillBand(dynRes.map(v => Math.min(16, v)), ceil16, K.comp, 0.16);
      // Fragmentation gap (orange/red hatched feel)
      if (st >= 2) fillBand(dynLive, dynRes.map(v => Math.min(17.8, v)), K.comm, 0.28);
      // Dynamic activations/grads (blue)
      if (st >= 1) fillBand(stat, dynLive, K.act, 0.30);
      // Static heap (gold/amber, matching book p. 118)
      fillBand(stack, stat, K.axisY, 0.28);
      // Stack (red/maroon, matching book p. 118)
      fillBand(zeros, stack, K.opt, 0.32);

      ctx.restore();
      P.draw(ctx);

      // 16 GiB HBM capacity wall
      seg(ctx, P.x, P.Y(16), P.x + P.w, P.Y(16), K.comm, { width: 2.2, dash: [6, 4] });
      tx(ctx, '16 GiB HBM Limit', P.x + P.w - 6, P.Y(16) - 10, { size: 11.5, color: K.comm, align: 'right', bold: true });

      // Top curve outlines
      polyline(ctx, P, ts.map((t, i) => [t, stack[i]]), K.opt, { width: 1.8 });
      polyline(ctx, P, ts.map((t, i) => [t, stat[i]]), K.axisY, { width: 1.8 });
      if (st >= 1) polyline(ctx, P, ts.map((t, i) => [t, dynLive[i]]), K.act, { width: 2.2 });
      if (st >= 2) polyline(ctx, P, ts.map((t, i) => [t, Math.min(17.6, dynRes[i])]), K.comm, { width: 2.2, dash: [4, 3] });

      // Peak marker
      const pkVal = Math.max(...dynRes);
      const pkCol = pkVal > 16.0 ? K.comm : K.comp;
      dot(ctx, P.X(5), P.Y(Math.min(17.5, pkVal)), pkCol, 5.5);
      tx(ctx, pkVal > 16.0 ? `OOM (${pkVal.toFixed(2)} GiB)` : `Peak ${pkVal.toFixed(2)} GiB`,
        P.X(5), P.Y(Math.min(17.5, pkVal)) - 14, { size: 12, color: pkCol, bold: true });

      // Right diagnostic panel (contextual per step)
      const noRematMb = (SH.no_remat_temp_bytes / (1024 * 1024)).toFixed(2);
      const rematMb = (SH.remat_temp_bytes / (1024 * 1024)).toFixed(2);
      const panelItems = st < 1 ? [
        ['Stack + runtime', '1.70 GiB', K.opt],
        ['Static params heap', '5.80 GiB', K.axisY],
        ['Total allocated', '7.50 GiB', C.WHITE],
        ['Free HBM headroom', '8.50 GiB (of 16 GiB)', K.comp],
        ['Fragmentation', '~1.5% (flat)', K.comp],
      ] : st < 2 ? [
        ['Static baseline', '7.50 GiB', K.axisY],
        ['Forward activations', '+6.00 GiB (staircase)', K.act],
        ['Backward workspace', '+0.50 GiB at peak', K.weight],
        ['Peak live HBM', '14.00 GiB (fits 16 GiB)', K.comp],
        ['Memory Viewer', 'ranks live buffers', C.GREY_B],
      ] : st < 3 ? [
        ['Live peak', '15.00 GiB (< 16 GiB)', K.act],
        ['Fragmentation', '18% unusable holes', K.comm],
        ['Reserved heap', '7.50 + 9.15 = 16.65 GiB', K.comm],
        ['Outcome', 'HBM OOM (+0.65 GiB)', K.comm],
        ['Hidden trap', 'Live < 16 GiB still OOM', K.hi],
      ] : [
        ['Fix', 'jax.checkpoint remat', K.comp],
        ['Peak HBM', '10.06 GiB (5.94 free)', K.comp],
        ['JAX 0.12.1', '12-layer MLP grad temp', K.axisY],
        ['No remat -> ckpt', `${noRematMb} -> ${rematMb} MiB`, K.comp],
        ['Temp drop', `${SH.remat_factor.toFixed(1)}x (0 grad err)`, K.hi],
      ];

      facts(ctx, 646, 74, 290, panelItems, {
        title: st < 1 ? 'Book p. 118 Steady Profile' : st < 2 ? 'Forward + Backward Peak' : st < 3 ? 'Fragmentation OOM Event' : 'Rematerialization Rescue',
        size: 11.5, lh: 34, color: st >= 2 && st < 3 ? K.comm : K.comp,
      });

      // Legend strip beneath plot
      const leg = [
        { c: K.opt, t: 'Stack' }, { c: K.axisY, t: 'Static Heap' },
        { c: K.act, t: 'Activations' }, { c: K.comm, t: 'Frag Reserve' }, { c: K.comp, t: 'Free HBM' },
      ];
      leg.forEach((lg, i) => {
        const lx = 84 + i * 112;
        box(ctx, lx, 444, 12, 12, '', lg.c, { fillAlpha: 0.45, radius: 2 });
        tx(ctx, lg.t, lx + 18, 450, { size: 11, color: C.GREY_A, align: 'left' });
      });
    }, { st: 0 });

    s.step('Book p. 118 Memory Profile plots stack (~1.7 GiB), static parameter heap (~5.8 GiB), and free HBM (~8.5 GiB of 16 GiB) over time.', t => {
      t.mark();
    });
    s.step('During training, forward activations climb step-by-step across layers and peak at the backward boundary alongside gradient workspaces.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Switch to Memory Viewer at the peak timestamp to inspect the exact HLO buffers holding the most bytes.');
      t.then(); t.mark();
    });
    s.step('Allocator fragmentation leaves non-contiguous holes between buffers, pushing reserved memory past 16 GiB even when live bytes fit.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Watch the dashed fragmentation line: reserved = live / (1 - frag) can trigger an OOM with 1 GiB of live headroom left.');
      t.then(); t.mark();
    });
    s.step('Enabling jax.checkpoint retains only layer boundaries and recomputes intermediates in backward, cutting peak HBM back inside 16 GiB.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Our local JAX 0.12.1 12-layer MLP check verifies an exact 12.0x temp_size_in_bytes drop (6.00 MiB to 0.50 MiB).');
      t.then(); t.mark();
    });
    s.step('Use Memory Profile to check peak headroom first: if 8 to 10 GiB sit free, increase microbatch size to raise MXU utilization.', t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'Memory headroom is an optimization budget: spend spare HBM on larger batches or fewer remat recomputations.');
      t.then(); t.mark();
    });
    s.done();
  })();

  /* ==================================================================
   * SCENE 9: Profiling Diagnostic Matrix (Zero Self-Check Spoilers)
   * ================================================================== */
  (function () {
    const s = new Scene('#s-selfchecks-visual');
    title(s, 'Profiling Triage Map: Matching Profiler Symptoms to Engineering Fixes');
    const n = note(s, 'Every profiler diagnosis follows four quadrants: host gaps, HBM/tiling stalls, exposed collectives, and peak memory pressure.');

    const quads = [
      {
        x: 34, y: 66, col: K.comm, tag: '1. Trace Gaps (Host / Input)',
        see: 'Blank white intervals between XLA Ops on TPU:0',
        check: 'Overview: Eager Time > 0% or input stall',
        fix: 'Fuse step in jax.jit; prefetch batches; remove host sync',
      },
      {
        x: 492, y: 66, col: K.axisY, tag: '2. Slow Ops / Retile Copies',
        see: 'Wall time >> T_math, tiny I, or frequent %copy ops',
        check: 'HLO shape & {T(8,128)} alignment; Graph Viewer',
        fix: 'Pad dims to multiples of (8, 128); use Layout.AUTO',
      },
      {
        x: 34, y: 268, col: K.ici, tag: '3. Exposed ICI Collectives',
        see: 'Wide all-gather / reduce-scatter bars outside MXU',
        check: 'Compare collective ms vs V / W_ICI_bidi roofline',
        fix: 'Raise batch/chip, balance FSDP+TP, overlap via shard_map',
      },
      {
        x: 492, y: 268, col: K.act, tag: '4. HBM OOM / Underused HBM',
        see: 'Peak reserved >= chip HBM, or huge green free band',
        check: 'Memory Profile peak + frag %; Memory Viewer top buffers',
        fix: 'OOM -> jax.checkpoint / FSDP; Free HBM -> raise batch',
      },
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      quads.forEach((q, i) => {
        const hi = st === i || st >= 4;
        fade(ctx, hi ? 1 : 0.45, () => {
          panel(ctx, q.x, q.y, 434, 182, {
            color: q.col, fill: q.col, fillAlpha: hi ? 0.09 : 0.03,
            width: hi ? 2.4 : 1.3, title: q.tag,
          });
          tx(ctx, 'What you see:', q.x + 16, q.y + 58, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
          tx(ctx, q.see, q.x + 16, q.y + 78, { size: 12, color: C.WHITE, align: 'left' });
          tx(ctx, 'Verify with:', q.x + 16, q.y + 108, { size: 11.5, color: C.GREY_B, align: 'left', bold: true });
          tx(ctx, q.check, q.x + 16, q.y + 128, { size: 11.8, color: q.col, align: 'left' });
          tx(ctx, 'Primary fix:', q.x + 16, q.y + 156, { size: 11.5, color: K.comp, align: 'left', bold: true });
          tx(ctx, q.fix, q.x + 92, q.y + 156, { size: 11.5, color: K.comp, align: 'left' });
        });
      });
    }, { st: 0 });

    s.step('Quadrant 1: Blank spaces in Trace Viewer signal host-dispatch bubbles or stalled data loaders before the TPU even starts computing.', t => {
      t.mark();
    });
    s.step('Quadrant 2: When an op runs far slower than its roofline, inspect HLO shapes for T(8, 128) padding waste, broken fusion, or retile copies.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Always check HLO shapes and layouts before rewriting kernels in Pallas.');
      t.then(); t.mark();
    });
    s.step('Quadrant 3: Wide AllGather or ReduceScatter bars indicate exposed communication; check V / W_ICI_bidi and hide collectives behind compute.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Chapter 10 implements manual collective-compute overlap directly with jax.shard_map.');
      t.then(); t.mark();
    });
    s.step('Quadrant 4: Read Memory Profile both ways: eliminate OOMs with rematerialization, or spend idle green headroom on larger batches.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Use this 4-quadrant checklist as you work the three companion self-checks below.');
      t.then(); t.mark();
    });
    s.done();
  })();

  Companion.applyOnly();
})();
