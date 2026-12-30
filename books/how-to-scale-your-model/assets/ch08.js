/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 8 (Serving LLaMA 3-70B on TPUs).
 * Nine real-figure scenes, 45 animation steps total. Draws on the 960 x 540 logical stage using
 * ScaleFig (assets/fig.js) and verified numbers from window.CH08 (assets/ch08-data.js).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = ScaleFig;
  const K = F.K;
  const D = window.CH08 || {};

  const { lerp, clamp, W, G, R } = F;

  function drawBar(ctx, x, y, w, h, col, alpha = 0.32) {
    ctx.save();
    F.rrect(ctx, x, y, Math.max(1, w), Math.max(1, h), 4);
    ctx.fillStyle = col;
    ctx.globalAlpha *= alpha;
    ctx.fill();
    ctx.globalAlpha /= alpha;
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();
  }

  // =========================================================================
  // SCENE 1: Hardware Cost Efficiency & KV Cache Explosion (Sec 8.1)
  // =========================================================================
  (function sceneCostKvScale() {
    const s = new Scene('#s-cost-kv-scale');
    F.title(s, 'Why TPU v5e Wins FLOPs per Dollar and Why KV Caches Dominate HBM');
    const n = F.note(s, 'TPU v5e delivers 1.64e14 bf16 FLOPs/s per USD/hr, beating H100 by 1.79x and TPU v5p by 1.50x.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: FLOPs/s per USD/hr comparison (Feb 2025 Cloud pricing, book p. 102)
      F.panel(ctx, 22, 54, 412, 408, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'Cloud Efficiency: bf16 FLOPs/s per USD/hr (p. 102)',
        titleSize: 12.5,
      });

      const chips = [
        { name: 'H100', tflops: '990 TF', price: '$10.80/hr', val: 0.917, col: K.comm, tag: '0.92e14' },
        { name: 'TPU v5p', tflops: '459 TF', price: '$4.20/hr', val: 1.093, col: K.act, tag: '1.09e14' },
        { name: 'TPU v5e', tflops: '197 TF', price: '$1.20/hr', val: 1.642, col: K.comp, tag: '1.64e14' },
      ];
      const maxVal = 1.85;
      chips.forEach((ch, idx) => {
        const y = 96 + idx * 72;
        const bw = (ch.val / maxVal) * 252;
        const hi = idx === 2 ? 0.44 : 0.24;
        F.tx(ctx, ch.name, 40, y + 12, { size: 13.5, color: ch.col, align: 'left', bold: true });
        F.tx(ctx, `${ch.tflops} / ${ch.price}`, 40, y + 32, { size: 11, color: C.GREY_B, align: 'left', font: 'mono' });
        drawBar(ctx, 166, y + 4, bw, 34, ch.col, hi);
        F.tx(ctx, ch.tag, 166 + bw - 8, y + 21, { size: 12, color: C.WHITE, align: 'right', font: 'mono', bold: true });
      });

      F.facts(ctx, 36, 322, 384, [
        ['v5e vs H100 FLOPs/$', '1.79x cheaper', K.comp],
        ['v5e vs v5p FLOPs/$', '1.50x cheaper', K.comp],
        ['v5e HBM per chip', '16 GB (810 GB/s)', K.act],
        ['LLaMA 3-70B int8 KV', '160 KiB/tok (163.8 kB)', K.axisX],
      ], { size: 11.5, lh: 26, color: C.GREY_D });

      // Right panel: Weights vs KV cache scaling (int8) across batch and context
      F.panel(ctx, 452, 54, 486, 408, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'LLaMA 3-70B HBM Footprint (int8): Weights vs KV Cache',
        titleSize: 12.5,
      });

      const scenarios = [
        { label: 'B=1, S=2K', wGb: 70.55, kvGb: 0.34, chips: '5 chips (4x2)', activeAt: 0 },
        { label: 'B=32, S=8K', wGb: 70.55, kvGb: 42.95, chips: '8 chips (4x2)', activeAt: 1 },
        { label: 'B=138, S=8K', wGb: 70.55, kvGb: 185.22, chips: '16 chips (4x4)', activeAt: 2 },
        { label: 'B=240, S=32K', wGb: 70.55, kvGb: 1288.49, chips: '85 chips (128)', activeAt: 3 },
      ];

      // One linear scale for all four bars, so the weights segment keeps its width
      const xBar = 576, maxBarW = 336, barW = gb => (gb / 1360) * maxBarW;

      scenarios.forEach((sc, idx) => {
        const y = 100 + idx * 72;
        const vis = clamp(st - sc.activeAt + 1);
        const totGb = sc.wGb + sc.kvGb;
        const totW = barW(totGb) * vis;
        const wPx = barW(sc.wGb) * vis;
        const kvPx = Math.max(0, totW - wPx);
        const isFocus = Math.abs(st - idx) < 0.6 || (idx === 3 && st >= 3.2);

        F.fade(ctx, vis, () => {
          F.tx(ctx, sc.label, 468, y + 14, { size: 12.5, color: isFocus ? K.hi : C.GREY_A, align: 'left', font: 'mono', bold: isFocus });
          F.tx(ctx, sc.chips, 468, y + 33, { size: 11, color: C.GREY_B, align: 'left' });
          drawBar(ctx, xBar, y + 4, wPx, 34, K.weight, isFocus ? 0.42 : 0.25);
          if (kvPx > 2) {
            drawBar(ctx, xBar + wPx + 1, y + 4, kvPx - 1, 34, K.axisX, isFocus ? 0.42 : 0.25);
          }
          const totStr = totGb >= 1000 ? `${(totGb / 1000).toFixed(2)} TB` : `${totGb.toFixed(1)} GB`;
          const kvPct = (100 * sc.kvGb / totGb).toFixed(0);
          F.tx(ctx, `${totStr} (${kvPct}% KV)`, totW > 220 ? xBar + totW - 10 : xBar + totW + 8, y + 21, {
            size: 11.5, color: isFocus ? C.WHITE : C.GREY_B, align: totW > 220 ? 'right' : 'left', font: 'mono',
          });
        });
      });

      // Legend and KV formula strip
      drawBar(ctx, 474, 396, 16, 12, K.weight, 0.45);
      F.tx(ctx, 'Weights (70.55 GB int8)', 496, 402, { size: 11.5, color: K.weight, align: 'left' });
      drawBar(ctx, 682, 396, 16, 12, K.axisX, 0.45);
      F.tx(ctx, 'KV Cache (2 L K H bytes)', 704, 402, { size: 11.5, color: K.axisX, align: 'left' });

      if (st > 3.2) {
        F.fade(ctx, R(p, 3.2, 4.0), () => {
          F.box(ctx, 470, 422, 450, 28, 'At B=240, S=32K: KV cache is 18.3x larger than all 70.55B model weights', K.comm, {
            fillAlpha: 0.24, size: 11.5, bold: true,
          });
        });
      }
    }, { st: 0 });

    s.step('TPU v5e wins cost-efficiency at 1.64e14 bf16 FLOPs/s per USD/hr, while each chip carries only 16 GB of HBM.', t => {
      t.set(L, { st: 0 });
    });
    s.step('At batch 32 and 8,192 context in int8, KV caches add 42.95 GB to the 70.55 GB weights (113.5 GB total), tightly filling a 4x2 slice.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Each token needs 2 x 80 x 8 x 128 = 163,840 B (160 KiB) in int8, or 42.95 GB across 32 x 8,192 tokens.');
    });
    s.step('Doubling to a 4x4 slice (256 GB HBM) opens 185.4 GB of KV room, raising the fitting batch size to 138 sequences.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Even at 8K context on 16 chips, KV caches already take 72% of total HBM capacity.');
    });
    s.step('At 32K context and batch 240 (one sequence = 5.37 GB), KV caches explode to 1.29 TB, requiring at least 85 TPU v5e chips just to fit.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Book p. 102 uses 162 kB/tok and 70B params to get 1.3 TB and 86 chips; exact binary gives 1.29 TB and 85 chips.');
    });
    s.step('Serving LLaMA 3-70B on TPU v5e is therefore a memory-capacity and KV-bandwidth story before it is a FLOPs story.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'At long contexts, KV caches dwarf parameters by more than 18x, making quantization and GQA essential.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 2: Decode Step Latency Waterfall on 4x2 vs 4x4 (Sec 8.1)
  // =========================================================================
  (function sceneDecodeStepAnatomy() {
    const s = new Scene('#s-decode-step-anatomy');
    F.title(s, 'Decode Step Anatomy: B = 32, S = 8,192 (int8) on TPU v5e 4x2 vs 4x4');
    const n = F.note(s, 'Below B_crit = 122, both attention KV loads and MLP weight loads sit in the HBM bandwidth-bound regime.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top formula banner
      F.panel(ctx, 24, 52, 912, 62, { color: C.GREY_D });
      F.tx(ctx, 'T_{step} = (B · KV_{seq}) / (Y · W_{HBM})  +  max( 2 B P / (Y · C) ,  Param_{bytes} / (Y · W_{HBM}) )', 480, 74, {
        size: 14, color: C.WHITE, font: 'math', bold: true,
      });
      F.tx(ctx, 'Attention KV Load (always HBM-bound)         +           MLP Block (FLOPs vs Weight HBM load)', 480, 99, {
        size: 11.5, color: C.GREY_B,
      });

      // Timeline comparison: 4x2 (Y=8) vs 4x4 (Y=16), scale 0..20 ms across 600 px
      const x0 = 152, wAxis = 620, maxMs = 20.0;
      const msX = ms => x0 + (ms / maxMs) * wAxis;

      // Grid lines
      for (let t = 0; t <= 20; t += 5) {
        const gx = msX(t);
        F.seg(ctx, gx, 134, gx, 344, '#1f232e', { width: 1 });
        F.tx(ctx, `${t} ms`, gx, 358, { size: 11.5, color: C.GREY_C, font: 'mono' });
      }

      // Row 1: 4x2 (8 chips) -> Param = 10.89 ms, KV = 6.63 ms, total = 17.52 ms; FLOPs = 2.86 ms
      const y1 = 152;
      F.tx(ctx, '4x2 (8 chips)', 136, y1 + 14, { size: 13, color: K.act, align: 'right', bold: true });
      F.tx(ctx, '14.2 / 16 GB', 136, y1 + 33, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });

      const wParam8 = (10.89 / maxMs) * wAxis;
      const wFlops8 = (2.86 / maxMs) * wAxis;
      const wKv8 = (6.63 / maxMs) * wAxis;

      // MLP Weight load bar
      drawBar(ctx, x0, y1, wParam8, 42, K.weight, st < 1.5 ? 0.38 : 0.28);
      F.tx(ctx, 'Weights: 10.89 ms', x0 + wParam8 / 2, y1 + 15, { size: 12, color: C.WHITE, bold: true });
      // Hidden FLOPs bar inside weight load
      if (st >= 0.4) {
        F.fade(ctx, R(p, 0.4, 1.0), () => {
          drawBar(ctx, x0 + 3, y1 + 25, wFlops8, 14, K.comp, 0.55);
          F.tx(ctx, 'FLOPs 2.86 ms (hidden)', x0 + wFlops8 + 8, y1 + 32, { size: 10.5, color: K.comp, align: 'left', font: 'mono' });
        });
      }
      // Attention KV bar
      drawBar(ctx, x0 + wParam8 + 2, y1, wKv8 - 2, 42, K.axisX, st >= 0.8 && st < 2.2 ? 0.44 : 0.28);
      F.tx(ctx, 'KV: 6.63 ms', x0 + wParam8 + wKv8 / 2, y1 + 21, { size: 12, color: C.WHITE, bold: true });
      // Total readout
      F.tx(ctx, '17.52 ms', x0 + wParam8 + wKv8 + 10, y1 + 14, { size: 13, color: K.hi, align: 'left', font: 'mono', bold: true });
      F.tx(ctx, '1,827 tok/s total', x0 + wParam8 + wKv8 + 10, y1 + 32, { size: 11, color: C.GREY_B, align: 'left', font: 'mono' });

      // Row 2: 4x4 (16 chips) -> Param = 5.44 ms, KV = 3.31 ms, total = 8.76 ms; FLOPs = 1.43 ms
      const y2 = 252;
      const u16 = G(p, 2);
      if (u16 > 0.02) F.fade(ctx, u16, () => {
        F.tx(ctx, '4x4 (16 chips)', 136, y2 + 14, { size: 13, color: K.comp, align: 'right', bold: true });
        F.tx(ctx, '7.1 / 16 GB', 136, y2 + 33, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });

        const wParam16 = (5.44 / maxMs) * wAxis;
        const wFlops16 = (1.43 / maxMs) * wAxis;
        const wKv16 = (3.31 / maxMs) * wAxis;

        drawBar(ctx, x0, y2, wParam16, 42, K.weight, 0.34);
        F.tx(ctx, 'W: 5.44 ms', x0 + wParam16 / 2, y2 + 15, { size: 11.5, color: C.WHITE, bold: true });
        drawBar(ctx, x0 + 3, y2 + 25, wFlops16, 14, K.comp, 0.55);

        drawBar(ctx, x0 + wParam16 + 2, y2, wKv16 - 2, 42, K.axisX, 0.34);
        F.tx(ctx, 'KV: 3.31', x0 + wParam16 + wKv16 / 2, y2 + 21, { size: 11, color: C.WHITE, bold: true });

        F.tx(ctx, '8.76 ms (2.0x faster)', x0 + wParam16 + wKv16 + 10, y2 + 14, { size: 12.5, color: K.comp, align: 'left', font: 'mono', bold: true });
        F.tx(ctx, '3,654 tok/s total', x0 + wParam16 + wKv16 + 10, y2 + 32, { size: 11, color: C.GREY_B, align: 'left', font: 'mono' });
      });

      // Bottom summary cards
      F.facts(ctx, 24, 378, 444, [
        ['4x2 throughput / chip', '228.4 tok/s/chip', K.act],
        ['4x4 throughput / chip', '228.4 tok/s/chip', K.comp],
        ['Book p. 103 rounded', '17 ms -> 235 tok/s/chip', K.hi],
      ], { size: 11.5, lh: 24, color: st >= 2.6 ? K.comp : C.GREY_D });

      F.facts(ctx, 492, 378, 444, [
        ['MLP compute knee', 'B > 121.6 (B=32 is 3.8x below)', K.weight],
        ['ICI limit (HBM-bound)', 'Y=8,16 < F/(18 B) = 50', K.ici],
        ['Fixed-B scaling', '2x Y -> 0.5x lat, 1x tok/s/chip', K.axisY],
      ], { size: 11.5, lh: 24, color: st >= 3.4 ? K.axisY : C.GREY_D });
    }, { st: 0 });

    s.step('On a 4x2 slice (8 chips), loading 70.55 GB of int8 weights takes 10.89 ms and loading 42.95 GB of KV cache takes 6.63 ms.', t => {
      t.set(L, { st: 0 });
    });
    s.step('At B = 32, bf16 MLP math takes only 2.86 ms, completely hidden behind the 10.89 ms weight load because B = 32 is far below B_crit = 122.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Adding the HBM weight load and KV load yields 17.52 ms/step exact (book p. 103 rounds 112 GB / 6.48 TB/s to 17 ms).');
    });
    s.step('Doubling the slice to 4x4 (16 chips) doubles aggregate HBM bandwidth, cutting latency in half from 17.52 ms to 8.76 ms.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'A 4x4 slice also drops HBM pressure from 14.2 GB/chip (tight) to 7.1 GB/chip (ample room for activations).');
    });
    s.step('Total throughput doubles from 1,827 to 3,654 tokens/s, so throughput per chip remains identical at 228.4 tokens/s/chip.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Pure tensor parallelism buys lower latency at constant cost per token until ICI communication becomes a bottleneck.');
    });
    s.step('ICI is not the limit here: at B = 32 with int8 weights, moving activations costs less than loading weights up to Y = F / (18 B) = 50 chips.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Notice one caveat for Y = 16: with K = 8 KV heads, batch-sharding attention avoids 2x KV head replication.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 3: Quantization Roofline (bf16 vs W8A16 vs W8A8) (Sec 8.1.1)
  // =========================================================================
  (function sceneQuantRoofline() {
    const s = new Scene('#s-quant-roofline');
    F.title(s, 'TPU v5e MLP Roofline: How Weight and Compute Precision Shift B_{crit}');
    const n = F.note(s, 'Quantizing weights to int8 while keeping bf16 FLOPs halves B_crit from 243 to 122 tokens.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const wHbm = 8.1e11;
      const cBf16 = 1.97e14;
      const cInt8 = 3.94e14;

      // Plot X-axis = Batch Size B (1..1000), Y-axis = Effective FLOPs/s (1e12..2e15)
      // Note: Effective FLOPs/s at batch B = min(C, (2*B / bytes_per_weight) * W_HBM)
      const curves = [
        { bw: wHbm, peak: cBf16, color: K.act, label: '', ridgeLabel: ' ', u: 1 },
        { bw: 2.0 * wHbm, peak: cBf16, color: K.comp, label: '', ridgeLabel: ' ', u: R(p, 0.3, 1.0) },
        { bw: 2.0 * wHbm, peak: cInt8, color: K.axisY, label: '', ridgeLabel: ' ', u: R(p, 1.3, 2.0) },
      ];

      // Moving operating point B across steps 3 and 4 (landing squarely at B=122 at st=3 and B=243 at st=4)
      const curB = st < 2.2 ? 32 : st < 3.2 ? lerp(32, 122, R(p, 2.2, 3.0)) : lerp(122, 243, R(p, 3.2, 4.0));
      const curY = st < 1.0 ? Math.min(cBf16, curB * wHbm)
        : st < 3.2 ? Math.min(cBf16, 2 * curB * wHbm)
        : Math.min(cInt8, 2 * curB * wHbm);

      const rf = F.roofline(ctx, {
        x: 92, y: 66, w: 560, h: 350,
        xr: [1, 1000], yr: [5e11, 2e15],
        xt: [1, 10, 32, 122, 243, 1000],
        yt: [1e12, 1e13, 1e14, 1e15],
        xlab: 'Decode Batch Size B (tokens)',
        ylab: 'Achievable MLP Throughput (OPs / s / chip)',
        shade: true, regionLabels: false,
        curves,
        points: [
          { I: curB, y: curY, color: K.hi, r: 6.5, label: `B=${Math.round(curB)}`, dx: -12, dy: -14, align: 'right', u: 1 },
        ],
      });

      const P = rf.P;
      // Tidy color-coded legend box in open top-left quadrant [104, 396] x [72, 138],
      // sitting completely above the Step-4 y=140.8 yellow horizontal dashed line and clear of all curves/labels.
      F.panel(ctx, P.x + 12, P.y + 4, 292, 58, { color: C.GREY_D, fill: C.BG, fillAlpha: 0.90, radius: 6 });
      F.seg(ctx, P.x + 22, P.y + 17, P.x + 42, P.y + 17, K.act, { width: 2.8 });
      F.tx(ctx, 'bf16 W + bf16 FLOPs (B_{crit}=243)', P.x + 50, P.y + 17, {
        size: 11.2, color: K.act, align: 'left', bold: true,
      });
      if (st >= 0.5) {
        F.fade(ctx, R(p, 0.5, 1.0), () => {
          F.seg(ctx, P.x + 22, P.y + 33, P.x + 42, P.y + 33, K.comp, { width: 2.8 });
          F.tx(ctx, 'int8 W + bf16 FLOPs (B_{crit}=122)', P.x + 50, P.y + 33, {
            size: 11.2, color: K.comp, align: 'left', bold: true,
          });
        });
      }
      if (st >= 1.5) {
        F.fade(ctx, R(p, 1.5, 2.0), () => {
          F.seg(ctx, P.x + 22, P.y + 49, P.x + 42, P.y + 49, K.axisY, { width: 2.8 });
          F.tx(ctx, 'int8 W + int8 OPs (B_{crit}=243, 2x)', P.x + 50, P.y + 49, {
            size: 11.2, color: K.axisY, align: 'left', bold: true,
          });
        });
      }

      // Right side facts panel
      F.facts(ctx, 670, 66, 268, [
        ['bf16 W + bf16 FLOPs', 'B > 243', K.act],
        ['int8 W + bf16 FLOPs', 'B > 122', K.comp],
        ['int8 W + int8 OPs', 'B > 243', K.axisY],
        ['int4 W + bf16 FLOPs', 'B > 61', K.weight],
      ], { title: 'Compute-Bound Threshold', size: 11.5, lh: 26, color: C.GREY_D });

      F.facts(ctx, 670, 224, 268, [
        ['v5e HBM BW', '810 GB/s', K.act],
        ['v5e bf16 peak', '197 TF/s', K.comp],
        ['v5e int8 peak', '394 TOP/s', K.axisY],
        ['Arithmetic I (W8)', '2 B FLOPs/B', K.hi],
      ], { title: 'TPU v5e Roofline Specs', size: 11.5, lh: 26, color: C.GREY_D });

      F.box(ctx, 670, 382, 268, 56, 'Rule: B_{crit} = (C / W_{HBM}) · (b_{W} / 2)', K.hi, {
        font: 'math', sub: 'Halving weight bytes halves B_crit', size: 12, subSize: 11, fillAlpha: 0.16,
      });
    }, { st: 0 });

    s.step('In bfloat16 (2 bytes/weight), TPU v5e hits its 197 TFLOPs/s roof at B_crit = 197e12 / 810e9 = 243 tokens (book rounds to 240).', t => {
      t.set(L, { st: 0 });
    });
    s.step('Switching weights to int8 (1 byte) while keeping bf16 FLOPs doubles arithmetic intensity to 2B FLOPs/byte, cutting B_crit in half to 122.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Weight-only int8 quantization (W8A16) is easy to keep lossless and reaches peak bf16 MXU throughput at half the batch.');
    });
    s.step('Using int8 for both weights and MXU math doubles peak throughput to 394 TOPs/s, moving the ridge point back to B_crit = 243 at 2x height.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'With int8 compute, you need B > 243 to saturate the MXU, but every saturated batch runs twice as fast.');
    });
    s.step('Under W8A16, sweeping batch size from B = 32 up to B = 122 climbs straight up the memory-bandwidth slope to full bf16 MXU utilization.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Below B = 122, extra sequences come almost for free on the MLP because weight loading dominates.');
    });
    s.step('Under W8A8, pushing further to B = 243 climbs to 394 TOPs/s, provided the slice has enough HBM to hold 243 KV caches.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'In practice, KV cache capacity at 8K+ context often caps batch size well before B = 243.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 4: Minimum Slice vs Doubled Slice HBM & QPS/chip (Sec 8.1.1)
  // =========================================================================
  (function sceneMinVsDoubleSlice() {
    const s = new Scene('#s-min-vs-double-slice');
    F.title(s, 'Why the Smallest Fitting Topology Is Not the Most Performant (8K Context)');
    const n = F.note(s, 'Doubling the minimum TPU v5e slice triples remaining KV HBM, raising QPS/chip by up to 1.63x.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Per-chip 16 GB HBM split (Weights vs KV) for Min Slice vs Doubled Slice
      F.panel(ctx, 22, 54, 462, 408, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'Per-Chip 16 GB HBM Split: Min Slice vs 2x Slice',
        titleSize: 12.5,
      });

      const pairs = [
        { name: 'bf16', minLbl: '4x4 (16)', dblLbl: '4x8 (32)', wMin: 8.82, kvMin: 7.18, wDbl: 4.41, kvDbl: 11.59, bMin: 42, bDbl: 138, qMin: 0.262, qDbl: 0.427, col: K.act },
        { name: 'int8', minLbl: '4x2 (8)', dblLbl: '4x4 (16)', wMin: 8.82, kvMin: 7.18, wDbl: 4.41, kvDbl: 11.59, bMin: 42, bDbl: 138, qMin: 0.523, qDbl: 0.823, col: K.comp },
        { name: 'int4', minLbl: '2x2 (4)', dblLbl: '2x4 (8)', wMin: 8.82, kvMin: 7.18, wDbl: 4.41, kvDbl: 11.59, bMin: 42, bDbl: 138, qMin: 1.047, qDbl: 1.264, col: K.weight },
      ];

      const bx = 132, bw = 274;
      pairs.forEach((pr, idx) => {
        const y0 = 92 + idx * 116;
        const focus = st < 1.5 || st >= 3.5 || (st < 2.5 ? idx < 2 : idx === 2);

        F.tx(ctx, pr.name, 40, y0 + 26, { size: 13.5, color: pr.col, align: 'left', bold: true });

        // Min slice bar
        F.tx(ctx, pr.minLbl, 124, y0 + 13, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });
        const wm = (pr.wMin / 16) * bw;
        const km = bw - wm;
        drawBar(ctx, bx, y0 + 2, wm, 24, K.weight, focus ? 0.36 : 0.22);
        drawBar(ctx, bx + wm + 1, y0 + 2, km - 1, 24, K.axisX, focus ? 0.36 : 0.22);
        F.tx(ctx, '8.8 GB W', bx + wm / 2, y0 + 14, { size: 10.5, color: C.WHITE });
        F.tx(ctx, '7.2 GB KV', bx + wm + km / 2, y0 + 14, { size: 10.5, color: C.WHITE });
        F.tx(ctx, `B=${pr.bMin}`, bx + bw + 8, y0 + 14, { size: 11.5, color: C.GREY_B, align: 'left', font: 'mono' });

        // Doubled slice bar
        const uDbl = G(p, 1);
        if (uDbl > 0.02) F.fade(ctx, uDbl, () => {
          F.tx(ctx, pr.dblLbl, 124, y0 + 49, { size: 11, color: K.hi, align: 'right', font: 'mono' });
          const wd = (pr.wDbl / 16) * bw;
          const kd = bw - wd;
          drawBar(ctx, bx, y0 + 38, wd, 24, K.weight, focus ? 0.32 : 0.2);
          drawBar(ctx, bx + wd + 1, y0 + 38, kd - 1, 24, K.axisX, focus ? 0.48 : 0.28);
          F.tx(ctx, '4.4 W', bx + wd / 2, y0 + 50, { size: 10.5, color: C.WHITE });
          F.tx(ctx, '11.6 GB KV (3.2x total)', bx + wd + kd / 2, y0 + 50, { size: 10.5, color: C.WHITE, bold: true });
          F.tx(ctx, `B=${pr.bDbl}`, bx + bw + 8, y0 + 50, { size: 11.5, color: K.hi, align: 'left', font: 'mono', bold: true });
        });
      });

      F.tx(ctx, '55.1% weights on min slice -> 27.6% weights on 2x slice', 253, 444, { size: 11.5, color: C.GREY_B });

      // Right panel: QPS / chip bar chart (512 median decode tokens, exact 70.55B + 160 KiB/tok)
      F.panel(ctx, 502, 54, 436, 408, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'Decode Throughput: QPS / Chip (512 decode tok)',
        titleSize: 12.5,
      });

      const gx = 562, gy = 316, gw = 344, gh = 200;
      const maxQ = 1.5;
      for (let q = 0; q <= 1.5; q += 0.5) {
        const yy = gy - (q / maxQ) * gh;
        F.seg(ctx, gx, yy, gx + gw, yy, '#1f232e', { width: 1 });
        F.tx(ctx, q.toFixed(1), gx - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, gx, gy, gx + gw, gy, C.GREY_C, { width: 1.4 });
      F.seg(ctx, gx, gy - gh, gx, gy, C.GREY_C, { width: 1.4 });

      pairs.forEach((pr, idx) => {
        const cx = gx + 58 + idx * 112;
        const h1 = (pr.qMin / maxQ) * gh;
        const h2 = (pr.qDbl / maxQ) * gh * G(p, 1);

        drawBar(ctx, cx - 34, gy - h1, 30, h1, pr.col, 0.28);
        F.tx(ctx, pr.qMin.toFixed(2), cx - 19, gy - h1 - 10, { size: 11, color: C.GREY_A, font: 'mono' });

        if (h2 > 2) {
          drawBar(ctx, cx + 2, gy - h2, 30, h2, pr.col, 0.55);
          F.tx(ctx, pr.qDbl.toFixed(2), cx + 17, gy - h2 - 10, { size: 11, color: K.hi, font: 'mono', bold: true });
        }
        F.tx(ctx, pr.name, cx, gy + 16, { size: 12.5, color: pr.col, bold: true });
        if (st >= 1.5) {
          const gain = (pr.qDbl / pr.qMin).toFixed(2);
          F.tx(ctx, `${gain}x`, cx, gy + 32, { size: 11, color: K.comp, font: 'mono', bold: true });
        }
      });

      // Bottom-right explanatory box
      F.facts(ctx, 518, 362, 404, [
        ['bf16 (4x4->4x8)', '19.6->19.7 ms (1.63x QPS)', K.act],
        ['int8 (4x2->4x4)', '19.6->20.5 ms (1.57x QPS)', K.comp],
        ['int4 (2x2->2x4)', '19.6->26.7 ms (B_crit=61)', K.weight],
      ], { size: 11.2, lh: 26, color: st >= 3.2 ? K.hi : C.GREY_D });
    }, { st: 0 });

    s.step('On the minimum slice for each precision (4x4 bf16, 4x2 int8, 2x2 int4), weights consume 55.1% of HBM, leaving room for only B = 42 sequences at 8K.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Doubling the slice cuts per-chip weight memory in half (to 4.41 GB), tripling aggregate KV room and jumping B from 42 to 138 (3.29x).', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'With 2x chips and 3.29x batch size, QPS per chip climbs steeply because fixed weights dilute across more chips.');
    });
    s.step('In bf16 (4x8) and int8 (4x4), step latency stays near 20 ms, lifting QPS per chip by 1.63x (bf16) and 1.57x (int8).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Exact 70.55B + 160 KiB/tok gives B = 42 -> 138 across all three precisions (book p. 104-105 has arithmetic slips noted below).');
    });
    s.step('In int4 weights with bf16 FLOPs, B = 138 crosses the compute knee B_crit = 61, pushing step latency to 26.7 ms and moderating the gain to 1.21x.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'With int8 compute (B_crit = 122), int4 on 2x4 recovers the full 1.57x QPS/chip jump.');
    });
    s.step('Key lesson from Section 8.1.1: when KV cache capacity limits batch size, the smallest slice that fits weights is rarely the cheapest per token.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Always check whether adding chips unlocks enough KV headroom to amortize weights before locking in a minimum slice.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 5: Model Parallelism ICI Limit & GQA KV Replication (Sec 8.1.1)
  // =========================================================================
  (function sceneTpIciKvRep() {
    const s = new Scene('#s-tp-ici-kv-rep');
    F.title(s, 'Tensor Parallelism Limits: ICI AllReduce Ceiling vs GQA KV Replication');
    const n = F.note(s, 'Pure TP hits a compute-bound ICI wall near Y = 14 on these open meshes and GQA K = 8 KV replication above Y = 8.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top-left: TPU v5e mesh (axes under 16 chips do not wrap) 4x2 at step 1, 4x8 with the 4x4 inside it
      // at steps 2 and 3 (the ICI limit), 4x4 at steps 4 and 5 (KV heads on 16 chips)
      const wide = st >= 0.5 && st < 2.5;
      const nx = wide ? 8 : 4;
      const ny = st < 0.5 ? 2 : 4;
      const chipKv = id => (st < 0.5 || st >= 3.5 ? id % 8 : Math.floor(id / 2)); // same map as the strip below
      const dx = nx === 8 ? 42 : 64;
      const cw = nx === 8 ? 28 : 40;
      F.panel(ctx, 22, 54, 424, 248, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: st >= 0.5 && st < 1.5 ? 'TPU v5e Mesh: 4x4 (orange) Inside 4x8 (No Wraparound)'
          : `TPU v5e Mesh: ${ny}x${nx} = ${nx * ny} Chips (No Wraparound)`,
        titleSize: 12.5,
      });

      F.torusMesh(ctx, {
        x: nx === 8 ? 116 : 142,
        y: ny === 2 ? 148 : 110,
        nx, ny, nz: 1,
        dx, dy: 42, chipW: cw, chipH: 24,
        wrapX: false, wrapY: false,
        axisLabels: ['Y_1', 'Y_2', ''],
        chipSize: 10.0,
        chipColor: (ix, iy, iz, id) => (!wide ? K.CHIP[chipKv(id) % K.CHIP.length]
          : st >= 1.5 ? K.comp : ix < 4 ? K.axisY : K.comm),
        chipLabel: (ix, iy, iz, id) => `C${id}`,
      });

      // Top-right: 4x8 B=64 single-matmul timing comparison (book p. 106)
      F.panel(ctx, 464, 54, 474, 248, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: '4x8 Slice (Y=32, B=64 bf16): Single MLP Matmul Times (p. 106)',
        titleSize: 12,
      });

      const bars = [
        { lbl: 'T_hbm (weights)', val: 18.12, max: 22, col: K.act, sub: '2 D F / (32 W_hbm)' },
        { lbl: 'T_ici (AllGather)', val: 11.65, max: 22, col: K.ici, sub: '2 B D / W_ici' },
        { lbl: 'T_math (bf16)', val: 4.77, max: 22, col: K.comp, sub: '2 B D F / (32 C)' },
      ];
      bars.forEach((b, idx) => {
        const yy = 104 + idx * 60;
        const bw = (b.val / b.max) * 260;
        F.tx(ctx, b.lbl, 480, yy + 10, { size: 12, color: b.col, align: 'left', bold: true });
        F.tx(ctx, b.sub, 480, yy + 27, { size: 10.5, color: C.GREY_B, align: 'left', font: 'mono' });
        drawBar(ctx, 646, yy + 2, bw, 28, b.col, 0.36);
        F.tx(ctx, `${b.val.toFixed(2)} us`, 646 + bw + 8, yy + 16, { size: 12, color: C.WHITE, align: 'left', font: 'mono', bold: true });
      });

      // Bottom panel: GQA K=8 KV-head sharding across Y = 8 vs Y = 16 (replicated vs batch-sharded)
      F.panel(ctx, 22, 316, 916, 150, {
        color: st >= 2.5 ? K.axisX : C.GREY_D, titleColor: C.GREY_A,
        title: 'GQA KV-Head Sharding Constraint (LLaMA 3-70B has K = 8 KV Heads)',
        titleSize: 12.5,
      });

      const showRep = st >= 2.5 && st < 3.5;
      const showBatch = st >= 3.5;
      const nSlots = st < 2.5 ? 8 : 16;
      const sw = (856 - (nSlots - 1) * 4) / nSlots;

      for (let i = 0; i < nSlots; i++) {
        const sx = 52 + i * (sw + 4);
        const kvIdx = showRep ? Math.floor(i / 2) : (i % 8);
        const col = K.CHIP[kvIdx % K.CHIP.length];
        const lbl = showBatch
          ? `KV${kvIdx}`
          : showRep
            ? `KV${kvIdx}*`
            : `KV${kvIdx}`;
        const sub = showBatch ? (i < 8 ? 'B_0' : 'B_1') : `C${i}`;
        F.box(ctx, sx, 356, sw, 52, lbl, col, {
          fillAlpha: showRep ? 0.35 : 0.24,
          size: nSlots === 16 ? 11 : 12.5,
          sub, subSize: 10, font: 'mono', bold: true,
        });
      }

      const botMsg = showBatch
        ? 'Solution for 4x4 (16 chips): TP = 8 on KV heads x DP = 2 on batch (0% KV duplication, 2x batch capacity)'
        : showRep
          ? 'Naive 16-way head TP replicates every KV head 2x (doubling KV HBM bytes and KV load time per step)'
          : 'At Y = 8 (4x2), each TPU owns exactly 1 KV head and 8 query heads (zero KV duplication)';
      F.tx(ctx, botMsg, 480, 440, {
        size: 12.5,
        color: showBatch ? K.comp : showRep ? K.comm : K.axisX,
        bold: true,
      });
    }, { st: 0 });

    s.step('On TPU v5e 4x2 (Y = 8), pure model parallelism stays inside both the ICI limit and LLaMA 3-70B\'s K = 8 KV heads.', t => {
      t.set(L, { st: 0 });
    });
    s.step('In the compute-bound regime the book puts the ICI limit at Y = 22 (26 with v5e numbers). Without wraparound links it is about 14, so 4x4 is marginal and 4x8 stalls.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At small batch B = 64 on 4x8, HBM weight loading (18.12 us) still exceeds ICI (11.65 us) and math (4.77 us).');
    });
    s.step('Thus at small batch sizes you can scale past that limit to lower latency, trading throughput for speed up to Y = F / (9 B) = 50.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Book p. 106 rounds W_hbm / W_ici = 9 to 8, writing Y = F / (8 B) = 56; exact ratio 9 gives Y = 50.');
    });
    s.step('Attention introduces a second constraint: with only K = 8 KV heads, naive 16-way head TP duplicates every KV head twice across chips.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Our 8-device JAX shard_map test verifies that Y > K matches unsharded decode to 1.22e-6 while doubling physical KV bytes.');
    });
    s.step('On a 4x4 slice, pairing 8-way TP on heads with 2-way batch sharding during attention eliminates KV duplication entirely.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Section 8.2 therefore pairs 8-way model parallelism with a 4x4 topology to keep KV caches un-replicated.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 6: Prefill Compute Roofline & Continuous-Batching KV Eviction (Sec 8.1.2)
  // =========================================================================
  (function scenePrefillVsDecode() {
    const s = new Scene('#s-prefill-vs-decode');
    F.title(s, 'Prefill TTFT (Compute-Bound) vs Decode Eviction Rate (Sec 8.1.2)');
    const n = F.note(s, 'An 8,192-token prefill on 16 TPU v5e chips at 40% MFU takes 0.92 s linear (0.99 s with causal attention).');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Prefill TTFT vs Prompt Length T (1K..128K) on 16 TPU v5e chips, 40% MFU
      F.panel(ctx, 22, 54, 466, 408, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'LLaMA 3-70B Prefill Time on 4x4 TPU v5e (40% MFU)',
        titleSize: 12.5,
      });

      const P = F.axes({
        x: 88, y: 98, w: 376, h: 248,
        xr: [1024, 131072], yr: [0.08, 60],
        xt: [1024, 4096, 8192, 32768, 131072],
        yt: [0.1, 1, 10, 50],
        fx: v => `${v / 1024}K`,
        fy: v => `${v}s`,
        xlab: 'Prompt Length T (tokens, log scale)',
        ylab: 'Prefill Latency TTFT (s)',
        ylabDx: 44,
        logx: true, logy: true, xgrid: true,
      });
      P.draw(ctx);

      const linPts = [[1024, 0.115], [2048, 0.229], [4096, 0.458], [8192, 0.917], [16384, 1.834], [32768, 3.667], [65536, 7.335], [131072, 14.669]];
      const totPts = [[1024, 0.116], [2048, 0.234], [4096, 0.476], [8192, 0.987], [16384, 2.113], [32768, 4.784], [65536, 11.80], [131072, 32.53]];

      F.polyline(ctx, P, linPts, K.comp, { width: 2.6, dots: true, r: 3.2 });
      if (st > 0.1) {
        F.polyline(ctx, P, totPts, K.comm, { width: 2.4, dash: [5, 3], dots: true, r: 3.2, u: R(p, 0.1, 1.0) });
        // Attention term alone (total minus linear), from where it enters the plot; equals linear at 107.7K
        F.polyline(ctx, P, [[8757, 0.08], [16384, 0.279], [32768, 1.117], [65536, 4.465], [131072, 17.86]], K.ici, { width: 1.8, u: R(p, 0.1, 1.0) });
      }
      if (st >= 0.8) {
        F.dot(ctx, P.X(107655), P.Y(12.05), K.ici, 5);
        F.tx(ctx, 'attention alone', P.x + P.w - 4, P.Y(1.0), { size: 11, color: K.ici, align: 'right', bold: true });
        F.tx(ctx, '= linear at 108K', P.x + P.w - 4, P.Y(1.0) + 16, { size: 11, color: K.ici, align: 'right', bold: true });
      }

      // Highlight T=8192 operating point
      const px8 = P.X(8192), py8 = P.Y(0.917);
      F.seg(ctx, px8, py8, px8, P.y + P.h, K.hi, { width: 1.4, dash: [3, 3] });
      F.dot(ctx, px8, py8, K.hi, 6);
      F.tx(ctx, '0.92 s', px8 + 8, py8 + 16, { size: 11.5, color: K.hi, align: 'left', bold: true });
      if (st >= 0.8) {
        F.tx(ctx, '+attn: 0.99 s (+7.6%)', px8 - 10, py8 - 14, { size: 11, color: K.comm, align: 'right' });
        F.tx(ctx, '128K: 32.5 s (+122%)', P.X(92000), P.Y(32.53), { size: 11, color: K.comm, align: 'right', bold: true });
      }

      // Legend inside bottom-left panel
      F.seg(ctx, 88, 408, 114, 408, K.comp, { width: 2.6 });
      F.tx(ctx, 'Linear 2 P T', 120, 408, { size: 11.5, color: K.comp, align: 'left' });
      F.seg(ctx, 224, 408, 250, 408, K.comm, { width: 2.4, dash: [5, 3] });
      F.tx(ctx, 'Linear + causal 2 L T^{2} D', 256, 408, { size: 11.5, color: K.comm, align: 'left' });
      F.tx(ctx, '8K prefill = 48x slower than one 19 ms decode step', 255, 440, { size: 11.5, color: C.GREY_B });

      // Right panel: Continuous-batching KV cache slots & eviction rate (B=32, P=8192, G=4096)
      F.panel(ctx, 506, 54, 432, 408, {
        color: st >= 1.5 ? K.axisX : C.GREY_D, titleColor: C.GREY_A,
        title: 'Continuous Batching KV Eviction (B=32, P=8K, G=4K)',
        titleSize: 12,
      });

      // Draw 8 representative active sequences in a decode batch (representing 32 slots)
      const prog = [0.18, 0.42, 0.65, 0.96, 0.31, 0.77, 0.52, 0.88];
      const shift = st >= 2.5 ? R(p, 2.5, 4.0) * 0.14 : 0;
      for (let i = 0; i < 8; i++) {
        const ry = 94 + i * 28;
        const frac = (prog[i] + shift) % 1.0;
        const evicting = frac > 0.92;
        F.tx(ctx, `S${i * 4}`, 532, ry + 10, { size: 10.5, color: C.GREY_C, font: 'mono' });
        // Prompt P (8192 tokens = 2/3 of 12288)
        const wP = 188;
        const wG = Math.max(4, frac * 94);
        drawBar(ctx, 556, ry, wP, 18, K.act, evicting ? 0.55 : 0.25);
        drawBar(ctx, 556 + wP + 1, ry, wG, 18, evicting ? K.comm : K.axisX, evicting ? 0.6 : 0.34);
        if (evicting) {
          F.tx(ctx, 'EVICT 12K', 848, ry + 9, { size: 10.5, color: K.comm, align: 'left', font: 'mono', bold: true });
        }
      }
      F.tx(ctx, 'Prompt P = 8,192 tok', 650, 326, { size: 11, color: K.act });
      F.tx(ctx, 'Decode G -> 4,096', 792, 326, { size: 11, color: K.axisX });

      F.facts(ctx, 522, 344, 400, [
        ['Finish rate / step', '32 / 4096 = 1/128 seq/step', K.axisY],
        ['Evicted / step', 'B(P+G)/G = 96 tok/step', K.comm],
        ['Added / step', '32 tok/step (+prefill)', K.comp],
        ['Steady-state rule', 'Prefill rate = Evict rate', K.hi],
      ], { size: 11.5, lh: 24, color: st >= 2.5 ? K.hi : C.GREY_D });
    }, { st: 0 });

    s.step('At 8,192 prompt tokens, prefill is solidly compute-bound (8,192 >> 243) and takes 0.92 s on 16 TPU v5e chips at 40% MFU (0.91 s with the parameter count rounded to 70B, as in the book).', t => {
      t.set(L, { st: 0 });
    });
    s.step('Adding causal dot-product attention (2 L T^2 D) adds only 7.6% at 8K (0.99 s), but overtakes linear projections past 108K tokens.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At 128K prompt length, causal attention adds 122%, lifting TTFT from 14.7 s linear to 32.5 s total.');
    });
    s.step('Meanwhile, a decode server holds B = 32 active sequences, each growing by 1 token per step until it reaches median decode length G = 4,096.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Every step, an average of B / G = 32 / 4,096 = 0.00781 sequences complete and vacate their entire KV block.');
    });
    s.step('Each finishing sequence frees P + G = 12,288 KV tokens, so the batch evicts B (P + G) / G = 96 KV tokens per decode step on average.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Notice the general identity: tokens evicted per step = B (P + G) / G, growing linearly with prompt-to-decode ratio P / G.');
    });
    s.step('Because prefill stalls decode for 0.92 s (48 decode steps) if colocated, production clusters split prefill and decode onto separate pools.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Balancing prefill production rate against decode completion rate directly determines the disaggregated server ratio.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 7: Disaggregated Prefill:Decode Cluster Sizing (Sec 8.1.2)
  // =========================================================================
  (function sceneDisaggPipeline() {
    const s = new Scene('#s-disagg-pipeline');
    F.title(s, 'Disaggregated Serving Pipeline: Balancing 3 Prefill Servers per Decode Server');
    const n = F.note(s, 'At P = 8,192 and G = 512 in bf16 (B = 32, 19 ms/step), steady state requires P_srv / G_srv = 3.0.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left column: 3 Prefill servers (each 4x4 = 16 TPU v5e chips)
      F.panel(ctx, 24, 58, 286, 306, {
        color: K.comp, fill: K.comp, fillAlpha: 0.05,
        title: 'Prefill Pool: P = 3 Servers (48 chips)',
        titleSize: 12.5,
      });

      for (let i = 0; i < 3; i++) {
        const y = 96 + i * 86;
        const active = st >= 0.4;
        F.box(ctx, 42, y, 250, 68, `Prefill Server ${i + 1} (4x4 bf16)`, K.comp, {
          sub: '0.91 s/seq  (1.10 seq/s)', size: 12.5, subSize: 11,
          fillAlpha: active ? 0.24 : 0.14,
        });
      }

      // Middle: KV transfer arrows (animated packets moving from Prefill -> Decode)
      const uPkt = (st * 0.65) % 1.0;
      for (let i = 0; i < 3; i++) {
        const sy = 130 + i * 86;
        const dy = 180 + i * 26;
        F.vec(ctx, 314, sy, 486, dy, K.ici, { width: 2.2, head: 8 });
        if (st >= 0.8) {
          const px = lerp(322, 476, (uPkt + i * 0.33) % 1.0);
          const py = lerp(sy, dy, (uPkt + i * 0.33) % 1.0);
          F.box(ctx, px - 22, py - 11, 44, 22, '', K.axisX, { fill: C.BG, fillAlpha: 1 });
          F.box(ctx, px - 22, py - 11, 44, 22, 'KV', K.axisX, {
            fill: K.axisX, fillAlpha: 0.45, size: 11, font: 'mono', bold: true,
          });
        }
      }
      F.tx(ctx, 'KV Transfer', 400, 96, { size: 12.5, color: K.ici, bold: true });
      F.tx(ctx, '2.68 GB / seq (bf16)', 400, 114, { size: 11, color: C.GREY_B, font: 'mono' });
      F.tx(ctx, '8.8 GB/s aggregate', 400, 320, { size: 11, color: K.axisX, font: 'mono' });

      // Right column: 1 Decode server (4x4 = 16 TPU v5e chips)
      F.panel(ctx, 492, 58, 446, 306, {
        color: K.axisX, fill: K.axisX, fillAlpha: 0.05,
        title: 'Decode Pool: G = 1 Server (16 chips)',
        titleSize: 12.5,
      });

      F.box(ctx, 512, 98, 406, 86, 'Decode Server 1 (4x4 bf16, B = 32)', K.axisX, {
        sub: '19 ms/step x 512 tokens = 9.73 s / seq', size: 13, subSize: 11.5, fillAlpha: 0.24,
      });

      F.facts(ctx, 512, 198, 406, [
        ['Prefill supply (3 srv)', '3 / 0.91 = 3.30 seq/s', K.comp],
        ['Decode drain (1 srv)', '32/(0.019*512) = 3.29 seq/s', K.axisX],
        ['Cluster size', '64 TPU v5e (75% prefill)', K.hi],
        ['If B = 42 (full HBM)', 'P : G rises to 3.8 : 1', K.axisY],
      ], { size: 11.5, lh: 26, color: C.GREY_D });

      // Bottom balance equation and sensitivity sweep
      F.panel(ctx, 24, 378, 914, 86, { color: st >= 2.5 ? K.hi : C.GREY_D });
      F.tx(ctx, 'P_{srv} / T_{prefill}  =  (B · G_{srv}) / (T_{step} · L_{decode})    ⇒    P_{srv} / G_{srv} = (32 · 0.91) / (0.019 · 512) = 2.99 ≈ 3 : 1', 480, 406, {
        size: 13.5, color: C.WHITE, font: 'math', bold: true,
      });
      const sens = st >= 3.2
        ? 'Feasible bf16 4x4 (+attn, G=512):  T=2K (B=32)->1.2:1  |  T=8K (B=32)->3.5:1  |  T=32K (max B=10)->4.9:1'
        : 'Every decode server runs uninterrupted at 19 ms/step while 3 prefill servers saturate MXU FLOPs on 8K prompts.';
      F.tx(ctx, sens, 480, 438, { size: 11.5, color: st >= 3.2 ? K.axisY : C.GREY_B, font: st >= 3.2 ? 'mono' : 'sans' });
    }, { st: 0 });

    s.step('In disaggregated serving, dedicated prefill servers absorb the 0.91 s prompt compute while decode servers stream tokens without TTFT stalls.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Each prefill server produces 1 / 0.91 = 1.10 completed KV caches per second (2.68 GB each in bf16) and ships them to the decode pool.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Three prefill servers deliver 3.30 sequences/s (8.8 GB/s of KV traffic), easily carried over datacenter links.');
    });
    s.step('One decode server running B = 32 at 19 ms/step for 512 output tokens drains 32 / (0.019 x 512) = 3.29 sequences/s.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Equating supply and drain gives P_srv / G_srv = 2.99, so 3 prefill servers keep 1 decode server fully saturated.');
    });
    s.step('Using exact B = 32 decode latency (17.52 ms) gives 3.27:1 linear (3.52:1 with causal attention), and filling HBM to B = 42 raises it to 3.8:1.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'In all cases at 8K prompt / 512 decode, prefill consumes roughly three-quarters of total cluster TPUs.');
    });
    s.step('Scaling prompt length from 2K to 32K (with causal attention and HBM-feasible batch capped at B = 10 at 32K) raises P:G from 1.2:1 to 4.9:1.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'At T >= 16K in bf16 on 4x4, B = 32 OOMs; use the Disaggregated Cluster Sizing Lab below to test feasible splits.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 8: Latency-Throughput Pareto Frontier (Sec 8.2, book p. 108)
  // =========================================================================
  (function sceneParetoFrontier() {
    const s = new Scene('#s-pareto-frontier');
    F.title(s, 'LLaMA 3-70B Pareto Frontier on TPU v5e 4x4 (int8 vs bf16, S = 2K to 32K)');
    const n = F.note(s, 'At 2K context, raising latency from 5.5 ms to 8.6 ms multiplies throughput by ~77x before plateauing at B = 122.');

    const pareto4 = (D.sec82_pareto && D.sec82_pareto.pareto_4x4_int8) || {};
    const toPts = (arr) => (arr || []).map(r => [r.lat_ms, r.tok_ms_chip]);

    const pts2k = toPts(pareto4['2048']);
    const pts8k = toPts(pareto4['8192']);
    const pts32k = toPts(pareto4['32768']);

    // Compute bf16 4x4 @ S=8192 curve inline for clean int8 vs bf16 comparison
    const ptsBf16_8k = [];
    for (const B of [1, 2, 4, 8, 12, 16, 24, 32, 42]) {
      const pMs = (70.5537e9 * 2) / (16 * 8.1e11) * 1e3;
      const kvMs = (B * 8192 * 327680) / (16 * 8.1e11) * 1e3;
      const flMs = (2 * 70.5537e9 * B) / (16 * 1.97e14) * 1e3;
      const lat = Math.max(pMs, flMs) + kvMs;
      ptsBf16_8k.push([lat, B / (lat * 16)]);
    }

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      const P = F.axes({
        x: 92, y: 66, w: 560, h: 354,
        xr: [4.5, 45], yr: [0.004, 2.0],
        xt: [5, 10, 15, 20, 30, 40],
        yt: [0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
        fx: v => `${v} ms`,
        fy: v => String(v),
        xlab: 'Per-Token Decode Latency (ms, log scale)',
        ylab: 'Throughput (tokens / ms / chip, log scale)',
        ylabDx: 52,
        logx: true, logy: true, xgrid: true,
      });
      P.draw(ctx);

      // Compute-bound plateau guide line (~0.885 tok/ms/chip at S=2K)
      const yPlat = P.Y(0.885);
      F.seg(ctx, P.x, yPlat, P.x + P.w, yPlat, '#2b3244', { width: 1.2, dash: [4, 4] });
      F.tx(ctx, '2K ceiling ~0.89 tok/ms/chip', P.x + P.w - 8, yPlat - 12, { size: 11, color: C.GREY_B, align: 'right' });

      // Curve 1: int8 S=2048 (always visible)
      if (pts2k.length > 1) {
        F.polyline(ctx, P, pts2k, K.comp, { width: 2.8, dots: true, r: 3.0 });
        const last2 = pts2k[pts2k.length - 1];
        F.dot(ctx, P.X(last2[0]), P.Y(last2[1]), K.comm, 5.5);
        F.tx(ctx, 'int8 S=2K (OOM B=552)', P.X(28), P.Y(0.885) + 16, { size: 11.5, color: K.comp, bold: true });
      }
      // Highlight B=1 cleanly below with leader line, clear of S=32K B=1 dot
      const b1x = P.X(5.47), b1y = P.Y(0.0114);
      F.dot(ctx, b1x, b1y, K.hi, 5.5);
      F.seg(ctx, b1x + 4, b1y + 5, b1x + 18, b1y + 20, K.hi, { width: 1.2 });
      F.tx(ctx, 'B=1 (5.5 ms)', b1x + 22, b1y + 24, { size: 11, color: K.hi, align: 'left', bold: true });

      if (st >= 0.6) {
        F.fade(ctx, R(p, 0.4, 1.0), () => {
          F.dot(ctx, P.X(8.62), P.Y(0.8845), K.axisY, 6.5);
          F.tx(ctx, 'Knee B=122 (8.6 ms, 77x tput)', P.X(8.62) + 8, P.Y(0.8845) - 18, { size: 11.5, color: K.axisY, align: 'left', bold: true });
        });
      }

      // Curve 2: int8 S=8192
      if (st >= 1.5 && pts8k.length > 1) {
        F.polyline(ctx, P, pts8k, K.act, { width: 2.6, dots: true, r: 3.0, u: R(p, 1.5, 2.0) });
        const last8 = pts8k[pts8k.length - 1];
        F.dot(ctx, P.X(last8[0]), P.Y(last8[1]), K.comm, 5.5);
        F.tx(ctx, 'int8 S=8K (OOM B=138)', P.X(last8[0]) + 8, P.Y(last8[1]) + 4, { size: 11, color: K.act, align: 'left', bold: true });
      }

      // Curve 3: int8 S=32768 (lower endpoint 0.1088 -> label cleanly below dot)
      if (st >= 2.4 && pts32k.length > 1) {
        F.polyline(ctx, P, pts32k, K.ici, { width: 2.6, dots: true, r: 3.0, u: R(p, 2.4, 3.0) });
        const last32 = pts32k[pts32k.length - 1];
        F.dot(ctx, P.X(last32[0]), P.Y(last32[1]), K.comm, 5.5);
        F.tx(ctx, 'int8 S=32K (OOM B=34)', P.X(last32[0]) + 8, P.Y(last32[1]) + 16, { size: 11, color: K.ici, align: 'left', bold: true });
      }

      // Curve 4: bf16 S=8192 (higher endpoint 0.1336 -> label cleanly above dot)
      if (st >= 3.3) {
        F.polyline(ctx, P, ptsBf16_8k, K.weight, { width: 2.4, dash: [5, 3], dots: true, r: 3.0, u: R(p, 3.3, 3.9) });
        const lastB = ptsBf16_8k[ptsBf16_8k.length - 1];
        F.dot(ctx, P.X(lastB[0]), P.Y(lastB[1]), K.comm, 5.5);
        F.tx(ctx, 'bf16 S=8K (B<=42)', P.X(lastB[0]) + 8, P.Y(lastB[1]) - 14, { size: 11, color: K.weight, align: 'left', bold: true });
      }

      // Right side telemetry card
      F.facts(ctx, 672, 66, 266, [
        ['2K B=1->122', '5.5->8.6 ms (77x)', K.comp],
        ['2K max B', 'B=552 (39.0 ms)', K.comp],
        ['8K max B', 'B=138 (20.5 ms)', K.act],
        ['32K max B', 'B=34 (19.5 ms)', K.ici],
        ['bf16 8K max', 'B=42 (19.6 ms)', K.weight],
      ], { title: '4x4 TPU v5e Frontier', size: 11.5, lh: 26, color: C.GREY_D });

      F.facts(ctx, 672, 244, 266, [
        ['int8 S=2K peak', '885 tok/s/chip', K.comp],
        ['int8 S=8K peak', '421 tok/s/chip', K.act],
        ['int8 S=32K peak', '109 tok/s/chip', K.ici],
        ['bf16 S=8K peak', '134 tok/s/chip', K.weight],
      ], { title: 'Peak Throughput / Chip', size: 11.5, lh: 26, color: C.GREY_D });

      F.box(ctx, 672, 396, 266, 46, 'Red dots mark the 256 GB HBM wall', K.comm, {
        sub: 'Long context truncates before saturation', size: 11.5, subSize: 10.5, fillAlpha: 0.16,
      });
    }, { st: 0 });

    s.step('On TPU v5e 4x4 in int8 at 2K context, latency starts at 5.47 ms at B = 1, where weights alone consume almost all step time.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Raising batch size from 1 to 122 adds only 3.15 ms (1.58x latency) while increasing throughput per chip by 77.4x to 885 tok/s/chip.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Past B = 122, MLP FLOPs scale linearly with B, flattening the Pareto curve into a horizontal plateau.');
    });
    s.step('At 8K context, KV cache loading lowers the entire curve and hits the 256 GB HBM wall at B = 138 (421 tok/s/chip).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Quadrupling context length from 2K to 8K cuts peak achievable throughput per chip by more than 2x.');
    });
    s.step('At 32K context, HBM fills at just B = 34 sequences (19.5 ms), never coming close to the B = 122 compute-bound knee (109 tok/s/chip).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Long-context serving stalls far below MXU saturation because KV capacity caps batch size.');
    });
    s.step('Comparing int8 against bf16 at 8K context shows a massive Pareto jump: int8 cuts min latency in half (10.9 -> 5.5 ms) and triples peak throughput (134 -> 421 tok/s/chip).', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Quantizing both weights and KV caches shifts the entire frontier simultaneously up and to the left.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 9: Latency Component Breakdown & KV Crossover (Sec 8.2, book p. 108)
  // =========================================================================
  (function sceneLatencyBreakdown() {
    const s = new Scene('#s-latency-breakdown');
    F.title(s, 'Latency Breakdown by Batch Size: Why KV Loading Overtakes FLOPs Past S = 3,541');
    const n = F.note(s, 'Params comms is flat vs B, while MLP FLOPs and KV loading both grow linearly with B; KV beats FLOPs above S = 3,541 tokens.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Context length interpolates cleanly across steps: 2048 -> 3541 -> 8192 -> 32768
      const seqLog = st < 1.2 ? Math.log2(2048)
        : st < 2.2 ? lerp(Math.log2(2048), Math.log2(3541), R(p, 1.2, 2.0))
        : st < 3.2 ? lerp(Math.log2(3541), Math.log2(8192), R(p, 2.2, 3.0))
        : lerp(Math.log2(8192), Math.log2(32768), R(p, 3.2, 3.9));
      const S = Math.round(Math.pow(2, seqLog));
      const bMax = Math.floor((16 * 16e9 - 70.5537e9) / (S * 163840));

      const P = F.axes({
        x: 92, y: 66, w: 560, h: 354,
        xr: [1, 512], yr: [0.02, 100],
        xt: [1, 4, 16, 64, 122, 256, 512],
        yt: [0.05, 0.2, 1, 5, 20, 80],
        fx: String,
        fy: v => `${v}`,
        xlab: 'Decode Batch Size B (log scale)',
        ylab: 'Step Time Component (ms, log scale)',
        ylabDx: 48,
        logx: true, logy: true, xgrid: true,
      });

      // Red shaded compute-bound MLP region (B >= 121.6), matching book p. 108.
      // Label sits in the empty lower portion of the shaded band, strictly inside [523, 652].
      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      const xKnee = P.X(121.6);
      ctx.fillStyle = K.comm; ctx.globalAlpha = 0.14;
      ctx.fillRect(xKnee, P.y, P.x + P.w - xKnee, P.h);
      ctx.globalAlpha = 0.92;
      const cxBand = xKnee + 49; // between the HBM walls of steps 3 (B = 319) and 4 (B = 138)
      F.tx(ctx, 'MLP is', cxBand, P.y + P.h - 58, { size: 11, color: K.comm, bold: true });
      F.tx(ctx, 'compute-', cxBand, P.y + P.h - 43, { size: 11, color: K.comm, bold: true });
      F.tx(ctx, 'bound past', cxBand, P.y + P.h - 28, { size: 11, color: K.comm, bold: true });
      F.tx(ctx, 'B = 122', cxBand, P.y + P.h - 13, { size: 11, color: K.comm, bold: true });
      ctx.restore();

      P.draw(ctx);

      // Compute exact curves over B in [1..512]
      const bs = [1, 2, 4, 8, 16, 32, 64, 96, 122, 160, 256, 384, 512];
      const pMs = 70.5537e9 / (16 * 8.1e11) * 1e3; // 5.444 ms flat
      const paramPts = bs.map(B => [B, pMs]);
      const flopsPts = bs.map(B => [B, (2 * 70.5537e9 * B) / (16 * 1.97e14) * 1e3]);
      const kvPts = bs.map(B => [B, (B * S * 163840) / (16 * 8.1e11) * 1e3]);
      const totPts = bs.map((B, i) => [B, Math.max(paramPts[i][1], flopsPts[i][1]) + kvPts[i][1]]);

      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      F.polyline(ctx, P, paramPts, K.weight, { width: 2.3 });
      F.polyline(ctx, P, flopsPts, K.comp, { width: 2.3 });
      F.polyline(ctx, P, kvPts, K.ici, { width: 2.6 });
      F.polyline(ctx, P, totPts, K.act, { width: 3.0 });

      // Mark HBM OOM boundary for current S
      if (bMax < 512) {
        const xo = P.X(Math.max(1, bMax));
        F.seg(ctx, xo, P.y, xo, P.y + P.h, K.hi, { width: 1.8, dash: [4, 4] });
        F.tx(ctx, `HBM wall B=${bMax}`, xo - 6, P.y + 38, { size: 11, color: K.hi, align: 'right', bold: true });
      }
      ctx.restore();

      // Right legend & live telemetry panel
      const kvToFlops = S / 3541.0;
      F.facts(ctx, 672, 66, 266, [
        ['Context S', `${S.toLocaleString()} tok`, K.hi],
        ['KV / FLOPs', `${kvToFlops.toFixed(2)}x`, kvToFlops >= 1 ? K.ici : K.comp],
        ['KV=FLOPs cross', '3,541 tok', K.axisY],
        ['HBM B_max', `${bMax} seqs`, bMax < 122 ? K.comm : K.act],
      ], { title: 'Live Breakdown (4x4 int8)', size: 11.5, lh: 26, color: C.GREY_D });

      // Color legend card
      F.panel(ctx, 672, 224, 266, 138, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Curve Key', titleSize: 12 });
      const leg = [
        ['Total latency (ms)', K.act],
        ['Params HBM (5.44 ms)', K.weight],
        ['MLP FLOPs (bf16)', K.comp],
        ['KV HBM (scales w/ S)', K.ici],
      ];
      leg.forEach(([txt, col], idx) => {
        const ly = 264 + idx * 24;
        F.seg(ctx, 688, ly, 712, ly, col, { width: 3 });
        F.tx(ctx, txt, 720, ly, { size: 11.5, color: col, align: 'left', bold: true });
      });

      const verdict = S < 3500
        ? 'At 2K: FLOPs > KV (0.58x)'
        : S < 3600
          ? 'Exact parity: KV == FLOPs'
          : 'KV loading dominates FLOPs';
      F.box(ctx, 672, 378, 266, 56, verdict, kvToFlops >= 1 ? K.ici : K.comp, {
        sub: 'S_crit = 2 P W_hbm / (kv_tok C)', size: 12, subSize: 10.5, fillAlpha: 0.18,
      });
    }, { st: 0 });

    s.step('At S = 2,048 tokens on 4x4 int8, flat parameter loading (5.44 ms) dominates small batches until MLP FLOPs cross it at B = 122.', t => {
      t.set(L, { st: 0 });
    });
    s.step('At S = 2,048, the orange KV-loading line still lies below the green MLP-FLOPs line (0.58x of FLOPs time at every batch size).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Both KV time and FLOPs time grow linearly with B, so their ratio depends solely on context length S.');
    });
    s.step('Setting KV time equal to FLOPs time gives S_crit = 2 P W_HBM / (kv_tok C) = 3,541 tokens (exact; 3,557 using book 8.2e11 BW).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'That explains book p. 108: on a power-of-2 slider (2K, 4K, 8K...), every stop above 2,048 exceeds 3,541.');
    });
    s.step('At S = 8,192 tokens, KV loading is 2.31x larger than MLP FLOPs, and the HBM wall stops batch size at B = 138 just inside the red zone.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Notice also the y-axis label slip on book p. 108: it prints Time (s) even though all curves are in milliseconds.');
    });
    s.step('At S = 32,768 tokens, KV loading towers 9.25x above FLOPs and HBM caps B at 34, proving why KV reduction is the primary serving lever.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Explore any TPU generation, precision, slice size, and SLA interactively in the Pareto Explorer widget below.');
    });
    s.done();
  })();
})();
