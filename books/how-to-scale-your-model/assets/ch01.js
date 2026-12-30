/* Austin et al., How to Scale Your Model (Google DeepMind, 2025), Chapter 1: scenes.
 * Data: window.CH01 (assets/ch01-data.js, written by checks/ch01_checks.py).
 * Drawing helpers: assets/fig.js (window.ScaleFig).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = window.ScaleFig;
  const K = F.K;
  const D = window.CH01;
  const {
    vec, seg, dot, tx, panel, box, bow, fade, layer,
    facts, axes, polyline,
    lerp, clamp, W, G, R, Bt,
  } = F;

  const go = (t, L, k, dur = 0.85, extra) => t.to(L, Object.assign({ st: k }, extra || {}), { dur });
  const fx = (v, d = 2) => Number(v).toFixed(d);

  // ================================================================== Scene 1: Strong scaling & Transformer map
  function sceneScaling() {
    const s = new Scene('#s-scaling');
    const P = axes({
      x: 78, y: 84, w: 365, h: 250,
      xr: [1, 64], yr: [1, 64],
      xt: [1, 8, 16, 32, 64], yt: [1, 16, 32, 48, 64],
      xlab: 'Number of chips N', ylab: 'Relative throughput (× 1 chip)',
      ylabDx: 44, xgrid: true,
    });
    const idealPts = [[1, 1], [8, 8], [16, 16], [32, 32], [64, 64]];
    // Communication-limited curve: 1 / (1/N + c_comm) with c_comm = 0.025 (saturates below 40x).
    const commPts = [1, 4, 8, 12, 16, 24, 32, 48, 64].map(n => [n, 1 / (1 / n + 0.025)]);

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Strong scaling, the three hardware walls, and the Transformer matmul map', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left panel: Strong scaling throughput plot (visible throughout).
      P.draw(ctx);
      tx(ctx, 'Throughput vs chips N (book p. 4)', 260, 62, { size: 13, color: C.GREY_A, bold: true });
      polyline(ctx, P, idealPts, K.comp, { width: 2.6 });
      tx(ctx, 'Strong scaling (linear N)', P.X(42), P.Y(50), { size: 12, color: K.comp, bold: true, align: 'right' });

      const nCur = lerp(8, 64, clamp(p.st / 2));
      const yIdeal = nCur;
      const yComm = 1 / (1 / nCur + 0.025);
      dot(ctx, P.X(nCur), P.Y(yIdeal), K.comp, 5.5);

      fade(ctx, G(p, 1), () => {
        polyline(ctx, P, commPts, K.comm, { width: 2.6, u: R(p, 0.2, 1.0) });
        dot(ctx, P.X(nCur), P.Y(yComm), K.comm, 5.5);
        seg(ctx, P.X(nCur), P.Y(yIdeal), P.X(nCur), P.Y(yComm), K.hi, { width: 1.8, dash: [4, 3] });
        if (nCur > 14) {
          tx(ctx, 'Comms-bound gap', P.X(nCur) - 8, (P.Y(yIdeal) + P.Y(yComm)) / 2, {
            size: 11.5, color: K.hi, align: 'right', bold: true,
          });
        }
        tx(ctx, 'Communication-limited (illustrative)', P.X(62), P.Y(22), { size: 12, color: K.comm, align: 'right', bold: true });
      });

      // Bottom-left readout card.
      facts(ctx, 56, 386, 392, [
        ['Chips shown', `${Math.round(nCur)} accelerators`, K.hi],
        ['Ideal strong scaling', `${fx(yIdeal, 1)}× single chip`, K.comp],
        ['With comms overhead', `${fx(yComm, 1)}× (${fx((yComm / yIdeal) * 100, 0)}% eff.)`, K.comm],
      ], { title: 'Scaling efficiency check', h: 112 });

      // Right panel (steps 0..2): Three hardware walls + co-design rule.
      fade(ctx, Bt(p, 0, 2), () => {
        panel(ctx, 480, 62, 444, 290, {
          color: C.GREY_D, titleColor: C.GREY_A, title: 'Three physical walls on every accelerator (book p. 7)', titleColor: C.WHITE,
        });
        const walls = [
          { y: 108, lbl: '1. Compute speed C', sub: 'Peak FLOPs/s on MXU or Tensor Cores', col: K.comp, active: p.st >= 0 },
          { y: 184, lbl: '2. Data bandwidth W', sub: 'HBM inside a chip; ICI, DCN, PCIe between chips', col: K.comm, active: p.st >= 1 },
          { y: 260, lbl: '3. Memory capacity M', sub: 'Total bytes of HBM for weights, KV, optimizer', col: K.opt, active: p.st >= 2 },
        ];
        walls.forEach(w => {
          box(ctx, 502, w.y, 400, 58, w.lbl, w.col, {
            sub: w.sub, size: 13.5, subSize: 12, bold: true, fillAlpha: w.active ? 0.22 : 0.08,
          });
        });

        fade(ctx, G(p, 2), () => {
          panel(ctx, 480, 386, 444, 112, {
            color: K.axisY, title: 'Efficiency rule (book p. 4)', titleColor: K.axisY, fill: K.axisY, fillAlpha: 0.07,
          });
          tx(ctx, 'A 20% benchmark gain is nullified if it costs', 702, 434, { size: 13, color: C.WHITE });
          tx(ctx, '20% of roofline efficiency at training or serving scale.', 702, 458, { size: 13, color: K.axisY, bold: true });
          tx(ctx, 'Notation: FLOPs = op count; FLOPs/s = op rate (p. 5 fn. 6).', 702, 482, { size: 11.5, color: C.GREY_B });
        });
      });

      // Right panel (steps 3..4): Book Fig. 1 Transformer matmul map + 4 parallelism axes.
      fade(ctx, G(p, 3), () => {
        panel(ctx, 476, 62, 452, 310, {
          color: K.weight, title: 'Book Fig. 1: Transformer layer matmuls (purple = weights)', titleColor: K.weight,
        });
        // Row 1: X -> QKV proj -> QK^T · V (matching book p. 6 Fig. 1 order).
        box(ctx, 492, 98, 82, 44, 'X [B,T,D]', K.act, { size: 11.5, bold: true });
        vec(ctx, 574, 120, 594, 120, K.act, { width: 1.8, head: 7 });
        box(ctx, 596, 96, 134, 48, 'QKV proj', K.weight, { sub: 'W_{Q}, W_{K}, W_{V}', size: 12.5, subSize: 11.5, bold: true });
        vec(ctx, 730, 120, 752, 120, K.act, { width: 1.8, head: 7 });
        box(ctx, 754, 96, 156, 48, 'QK^{T} · V', K.axisX, { sub: 'Attention core', size: 12.5, subSize: 11.5, bold: true });

        // Row 2: QK^T · V -> W_O output proj -> Norm + Res.
        vec(ctx, 832, 144, 832, 174, K.act, { width: 1.8, head: 7 });
        box(ctx, 754, 176, 156, 48, 'Output proj', K.weight, { sub: 'W_{O}: [NH, D]', size: 12.5, subSize: 11.5, bold: true });
        vec(ctx, 754, 200, 728, 200, K.act, { width: 1.8, head: 7 });
        box(ctx, 492, 176, 234, 48, 'Attn Out + Norm + Res', K.act, { sub: '[B, T, D] (VPU elementwise)', size: 12, subSize: 11, bold: true });

        // Row 3: Gated MLP up (W_in1, W_in2) -> MLP down (W_out) + Res.
        vec(ctx, 590, 224, 590, 252, K.act, { width: 1.8, head: 7 });
        box(ctx, 492, 254, 198, 48, 'Gated MLP (up)', K.weight, { sub: 'W_{in1}, W_{in2}: [D, F]', size: 12.5, subSize: 11.5, bold: true });
        vec(ctx, 690, 278, 714, 278, K.act, { width: 1.8, head: 7 });
        box(ctx, 716, 254, 194, 48, 'MLP down + Res', K.weight, { sub: 'W_{out}: [F, D] -> [B,T,D]', size: 12.5, subSize: 11.5, bold: true });

        tx(ctx, 'Symbols: B batch · L layers · T,S seq · V vocab · D d_{model} · F d_{ff} · H head · N,K', 702, 344, {
          size: 11, color: C.GREY_A,
        });

        fade(ctx, G(p, 4), () => {
          panel(ctx, 476, 386, 452, 112, {
            color: K.ici, title: 'Four parallelism axes built across Chapters 3 to 10 (book p. 6)', titleColor: K.ici,
          });
          const axes4 = [
            { x: 492, t: 'Data / FSDP', s: 'Shard batch + W', col: K.axisX },
            { x: 600, t: 'Tensor (TP)', s: 'Split D or F', col: K.axisY },
            { x: 708, t: 'Pipeline (PP)', s: 'Split L layers', col: K.axisZ },
            { x: 816, t: 'Expert (EP)', s: 'Shard MoE', col: K.ici },
          ];
          axes4.forEach(a => {
            box(ctx, a.x, 424, 98, 58, a.t, a.col, { sub: a.s, size: 11.5, subSize: 10.5, bold: true });
          });
        });
      });
    }, { st: 0 });

    s.step('The goal of model scaling (book p. 4) is <span class="c-n">strong scaling</span>: doubling the chip count N should double throughput linearly across all accelerators.', t => { t.mark(); });
    s.step('In practice, splitting work adds <span class="c-bad">communication between chips</span>. Once communication outpaces math, throughput bends away from linear strong scaling.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Every model hits three physical hardware limits (book p. 7): <span class="c-n">compute speed C</span>, <span class="c-bad">data bandwidth W</span>, and <span class="c-pi">memory capacity M</span>. Benchmark gains cannot pay for roofline losses.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Book Figure 1 (p. 6) maps a Transformer layer as a chain of matrix multiplications with <span class="c-u">purple weight matrices</span> and <span class="c-q">blue activations</span>, so matrix-multiply rooflines govern nearly all runtime.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Chapters 3 through 10 keep Transformers in the strong-scaling regime by combining four parallelism axes: <span class="c-t">data/FSDP</span>, <span class="c-r">tensor</span>, <span class="c-e">pipeline</span>, and <span class="c-h">expert</span> parallelism.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: T_math, T_comms & Factor-of-2 Bound
  function sceneBounds() {
    const s = new Scene('#s-bounds');
    const P = axes({
      x: 528, y: 92, w: 382, h: 244,
      xr: [0.05, 20], yr: [0.8, 2.25],
      xt: [0.1, 0.5, 1, 2, 10], yt: [1.0, 1.5, 2.0],
      fx: v => String(v), fy: v => `${v.toFixed(1)}×`,
      xlab: 'Ratio r = T_{math} / T_{comms} (log scale)',
      ylab: 'Bound ratio T_{upper} / T_{lower}',
      ylabDx: 48, logx: true, xgrid: true,
    });
    const ratioPts = [];
    for (let i = 0; i <= 80; i++) {
      const r = Math.pow(10, lerp(Math.log10(0.05), Math.log10(20), i / 80));
      ratioPts.push([r, (r + 1) / Math.max(r, 1)]);
    }

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Compute time T_{math}, communication time T_{comms}, and the factor-of-2 overlap sandwich', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left side: Dual-lane execution timeline (Compute vs Comms) + H100/v6e 1 TFLOP reference.
      const rLog = p.st < 1 ? 0 : (p.st < 2 ? lerp(0, Math.log10(0.25), R(p, 1.0, 2.0)) : lerp(Math.log10(0.25), Math.log10(4.0), R(p, 2.0, 3.0)));
      const rCur = Math.pow(10, rLog);
      // Scale math and comms bar lengths so max fits cleanly in 280 px.
      const baseMs = 1.0;
      const tMath = rCur >= 1 ? baseMs : baseMs * rCur;
      const tComm = rCur >= 1 ? baseMs / rCur : baseMs;
      const scalePx = 175;
      const wMath = tMath * scalePx;
      const wComm = tComm * scalePx;

      // Overlap fraction: 0 at step 0 (sequential T_upper), ramps to 1 at step 1 (overlapped T_lower), stays overlapped steps 2..4.
      const ov = clamp(R(p, 0.2, 1.0));
      const x0 = 112;

      panel(ctx, 44, 62, 434, 294, {
        color: C.GREY_D, titleColor: C.GREY_A, title: ov < 0.5 ? 'Sequential execution: T_{upper} = T_{math} + T_{comms}' : 'Overlapped execution: T_{lower} = max(T_{math}, T_{comms})',
        titleColor: ov < 0.5 ? K.axisY : K.comp,
      });

      // Lane 1: Compute (MXU) — compact label when bar is narrow so text never overflows.
      tx(ctx, 'MXU Math', 104, 126, { size: 12, color: K.comp, align: 'right', bold: true });
      tx(ctx, `${fx(tMath, 2)} ms`, 104, 143, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });
      box(ctx, x0, 114, wMath, 40, wMath >= 112 ? `T_{math} = ${fx(tMath, 2)} ms` : fx(tMath, 2), K.comp, { size: 12, bold: true });

      // Lane 2: Communication (HBM / ICI)
      const commX = lerp(x0 + wMath, x0, ov);
      tx(ctx, 'Comms', 104, 190, { size: 12, color: K.comm, align: 'right', bold: true });
      tx(ctx, `${fx(tComm, 2)} ms`, 104, 207, { size: 11, color: C.GREY_B, align: 'right', font: 'mono' });
      box(ctx, commX, 178, wComm, 40, wComm >= 112 ? `T_{comms} = ${fx(tComm, 2)} ms` : fx(tComm, 2), K.comm, { size: 12, bold: true });

      // Total elapsed bracket
      const totalW = lerp(wMath + wComm, Math.max(wMath, wComm), ov);
      const tShown = lerp(tMath + tComm, Math.max(tMath, tComm), ov);
      seg(ctx, x0, 240, x0 + totalW, 240, K.hi, { width: 2.6 });
      seg(ctx, x0, 233, x0, 247, K.hi, { width: 2 });
      seg(ctx, x0 + totalW, 233, x0 + totalW, 247, K.hi, { width: 2 });
      tx(ctx, `Elapsed = ${fx(tShown, 2)} ms (${ov < 0.5 ? 'upper bound' : 'lower bound'})`, 261, 266, {
        size: 12.5, color: K.hi, bold: true,
      });

      // Waste indicator when overlapped and unbalanced
      if (ov > 0.7 && Math.abs(wMath - wComm) > 20) {
        if (wComm > wMath) {
          box(ctx, x0 + wMath + 2, 114, wComm - wMath - 2, 40, 'MXU idle', K.comm, {
            fillAlpha: 0.08, dash: [4, 3], size: 11.5, textColor: K.comm,
          });
        } else {
          box(ctx, x0 + wComm + 2, 178, wMath - wComm - 2, 40, 'Comms hidden', K.comp, {
            fillAlpha: 0.08, dash: [4, 3], size: 11.5, textColor: K.comp,
          });
        }
      }

      // Formula banner inside left panel
      tx(ctx, 'max(T_{math}, T_{comms})  ≤  T_{actual}  ≤  T_{math} + T_{comms}  ≤  2 · max(T_{math}, T_{comms})', 261, 316, {
        size: 12, color: C.GREY_A, font: 'math',
      });

      // Bottom-left concrete 1e12 FLOPs benchmark box (book p. 7)
      const hiBox = G(p, 4);
      facts(ctx, 44, 378, 434, [
        ['H100 (9.89e14 FLOPs/s)', `${fx(D.one_tflop_ms.h100, 2)} ms for 1e12 FLOPs`, K.axisZ],
        ['TPU v6e p. 7 (9.1e14)', `${fx(D.one_tflop_ms.v6e_p7, 2)} ms for 1e12 FLOPs`, K.axisY],
        ['TPU v6e table (9.20e14)', `${fx(D.one_tflop_ms.v6e_table, 2)} ms for 1e12 FLOPs`, K.comp],
      ], {
        title: 'Book p. 7 math-time check (1 TFLOP = 1e12 FLOPs)',
        h: 116,
        color: hiBox > 0.3 ? K.hi : C.GREY_D,
        titleColor: hiBox > 0.3 ? K.hi : C.GREY_A,
        fill: hiBox > 0.3 ? K.hi : null,
      });

      // Right side: Tightness curve T_upper / T_lower vs r = T_math / T_comms.
      P.draw(ctx);
      tx(ctx, 'Worst-case gap between upper and lower bounds', 719, 68, { size: 13, color: C.GREY_A, bold: true });
      seg(ctx, P.x, P.Y(2.0), P.x + P.w, P.Y(2.0), K.comm, { width: 1.3, dash: [4, 4] });
      seg(ctx, P.X(1), P.y, P.X(1), P.y + P.h, K.axisY, { width: 1.3, dash: [4, 4] });
      polyline(ctx, P, ratioPts, K.axisY, { width: 2.8 });

      tx(ctx, 'Comms-bound', P.X(0.15), P.y + 14, { size: 11.5, color: K.comm, bold: true });
      tx(ctx, 'Compute-bound', P.X(7.0), P.y + 14, { size: 11.5, color: K.comp, bold: true });

      const curRatio = (rCur + 1) / Math.max(rCur, 1);
      const px = P.X(rCur), py = P.Y(curRatio);
      dot(ctx, px, py, K.hi, 6.5);
      dot(ctx, px, py, C.BG, 2.4);
      const nearPeak = rCur > 0.6 && rCur < 1.7;
      tx(ctx, `r = ${fx(rCur, 2)}, gap = ${fx(curRatio, 2)}×`, px + (nearPeak ? 0 : (rCur >= 1.7 ? -10 : 10)), py + (nearPeak ? 22 : -14), {
        size: 12, color: K.hi, align: nearPeak ? 'center' : (rCur >= 1.7 ? 'right' : 'left'), bold: true,
      });

      facts(ctx, 512, 378, 398, [
        ['Current regime', rCur < 0.95 ? 'Communication-bound' : (rCur > 1.05 ? 'Compute-bound' : 'Exact balance (r = 1)'), rCur < 0.95 ? K.comm : (rCur > 1.05 ? K.comp : K.axisY)],
        ['Lower bound T_{lower}', `${fx(Math.max(tMath, tComm), 2)} ms`, K.comp],
        ['Upper bound T_{upper}', `${fx(tMath + tComm, 2)} ms (${fx(curRatio, 2)}×)`, K.axisY],
      ], { title: 'Sandwich tightness at current r', h: 116 });
    }, { st: 0 });

    s.step('Without overlap, an operation takes the upper bound <span class="c-r">T<sub>upper</sub> = T<sub>math</sub> + T<sub>comms</sub></span>. At the ridge point (T<sub>math</sub> = T<sub>comms</sub> = 1.0 ms), sequential execution doubles elapsed time to 2.0 ms.', t => { t.mark(); });
    s.step('Because accelerators overlap compute and data movement, the lower bound is <span class="c-n">T<sub>lower</sub> = max(T<sub>math</sub>, T<sub>comms</sub>)</span>. At every ratio r = T<sub>math</sub> / T<sub>comms</sub>, the upper and lower bounds differ by at most a factor of 2.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('When <span class="c-bad">T<sub>comms</sub> &gt; T<sub>math</sub></span> (r = 0.25), the MXU sits idle waiting for bytes. The gap between upper and lower bounds narrows to 1.25× because communication dominates total time.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('When <span class="c-n">T<sub>math</sub> &gt; T<sub>comms</sub></span> (r = 4.0), communication hides completely behind math. Again the bound sandwich tightens to 1.25×, so optimizing against T<sub>lower</sub> tracks true runtime closely.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Book p. 7 concrete scale check: 10<sup>12</sup> FLOPs takes <span class="c-e">1.01 ms</span> on an H100 (9.89 × 10<sup>14</sup> FLOPs/s) and <span class="c-n">1.09 ms</span> on TPU v6e using the Ch 2 table rate 9.20 × 10<sup>14</sup> (1.10 ms with p. 7 rounded 9.1 × 10<sup>14</sup>).', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: Code-mapped Dot Product & Arithmetic Intensity
  function sceneDotIntensity() {
    const s = new Scene('#s-dot-intensity', {
      code: {
        title: 'bf16 dot product intensity (book p. 8)',
        lang: 'py',
        lines: [
          ['1', 'def dot_intensity(N):'],
          ['2', '    bytes_in = 2 * N + 2 * N'],
          ['3', '    bytes_out = 2'],
          ['4', '    flops = N + (N - 1)'],
          ['5', '    I = flops / (bytes_in + bytes_out)'],
          ['6', '    return I  # -> 0.5 FLOPs/byte'],
        ],
        vars: {
          N: K.hi, bytes_in: K.act, bytes_out: K.axisX, flops: K.comp, I: K.comm,
        },
      },
    });

    const P = axes({
      x: 84, y: 274, w: 460, h: 196,
      xr: [8, 1e5], yr: [0, 3.0],
      xt: [16, 128, 1024, 65536], yt: [0, 0.5, 1.5, 2.5],
      fx: v => (v >= 1024 ? `${v / 1024}K` : String(v)),
      fy: v => v.toFixed(1),
      xlab: 'Vector length N (log scale)', ylab: 'FLOPs / byte',
      ylabDx: 44, logx: true, xgrid: true,
    });
    const curvePts = [];
    for (let i = 0; i <= 60; i++) {
      const n = Math.pow(10, lerp(Math.log10(8), Math.log10(1e5), i / 60));
      curvePts.push([n, (2 * n - 1) / (4 * n + 2)]);
    }

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Arithmetic intensity of bf16 dot product x · y -> z (book p. 8)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Top schematic: HBM streaming x[N] and y[N] -> VPU multiply-add -> scalar z[1].
      panel(ctx, 48, 56, 864, 178, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Data movement vs arithmetic on chip', titleColor: C.GREY_A });
      box(ctx, 76, 98, 194, 46, 'x: bf16[N] (2N B)', K.act, { bold: true, size: 13 });
      box(ctx, 76, 158, 194, 46, 'y: bf16[N] (2N B)', K.act, { bold: true, size: 13 });
      vec(ctx, 274, 121, 390, 146, K.act, { width: 2.2, head: 8 });
      vec(ctx, 274, 181, 390, 158, K.act, { width: 2.2, head: 8 });
      tx(ctx, '4N bytes read', 330, 106, { size: 12, color: K.act, bold: true });

      box(ctx, 394, 114, 214, 74, 'VPU dot product', K.comp, {
        sub: 'N muls + (N - 1) adds = 2N - 1 FLOPs', size: 13.5, subSize: 11.5, bold: true,
      });
      vec(ctx, 612, 151, 706, 151, K.axisX, { width: 2.2, head: 8 });
      tx(ctx, '2 B write', 658, 136, { size: 12, color: K.axisX, bold: true });
      box(ctx, 710, 126, 174, 50, 'z: bf16[1] (2 B)', K.axisX, { bold: true, size: 13 });

      // Bottom-left plot: I(N) approaching 0.5 vs TPU v5p VPU ridge (2.50).
      P.draw(ctx);
      seg(ctx, P.x, P.Y(0.5), P.x + P.w, P.Y(0.5), K.comm, { width: 1.5, dash: [4, 4] });
      tx(ctx, 'Asymptote: 0.5 FLOPs/byte', P.x + 12, P.Y(1.15), { size: 11.5, color: K.comm, align: 'left', bold: true });
      seg(ctx, P.x + 86, P.Y(1.02), P.x + 86, P.Y(0.54), K.comm, { width: 1, dash: [2, 2] });

      fade(ctx, G(p, 3), () => {
        seg(ctx, P.x, P.Y(2.5), P.x + P.w, P.Y(2.5), K.axisY, { width: 1.8, dash: [6, 4] });
        tx(ctx, 'TPU v5p VPU ridge = 2.50 FLOPs/B (fn. 8)', P.X(90000), P.Y(2.5) + 16, {
          size: 11.5, color: K.axisY, align: 'right', bold: true,
        });
      });

      polyline(ctx, P, curvePts, K.comm, { width: 2.6, u: clamp(0.35 + p.st * 0.25) });

      const stepNs = [16, 128, 1024, 65536, 65536];
      const nShow = stepNs[Math.min(4, Math.round(p.st))];
      const iShow = (2 * nShow - 1) / (4 * nShow + 2);
      dot(ctx, P.X(nShow), P.Y(iShow), K.hi, 6);
      tx(ctx, `N=${nShow >= 1024 ? `${nShow / 1024}K` : nShow}: ${fx(iShow, 4)}`, P.X(nShow) + (nShow > 2000 ? -6 : 8), P.Y(iShow) - 16, {
        size: 12, color: K.hi, align: nShow > 2000 ? 'right' : 'left', bold: true,
      });

      // Bottom-right comparison facts card.
      const hiLimit = G(p, 4);
      facts(ctx, 578, 274, 334, [
        ['Vector length N', String(nShow), K.hi],
        ['Total FLOPs (2N - 1)', String(2 * nShow - 1), K.comp],
        ['Total Bytes (4N + 2)', String(4 * nShow + 2), K.act],
        ['Dot intensity I(N)', `${fx(iShow, 4)} FLOPs/B`, K.comm],
        ['TPU v5p VPU ridge', '2.50 FLOPs/B (5x higher)', K.axisY],
        ['TPU v5e MXU ridge', '243.2 FLOPs/B (486x)', K.axisY],
      ], {
        title: 'Why vector ops starve compute', h: 196,
        color: hiLimit > 0.3 ? K.comm : C.GREY_D,
        titleColor: hiLimit > 0.3 ? K.comm : C.GREY_A,
      });
    }, { st: 0 });

    s.step('Read two bf16 vectors of length N = 16 from HBM: each element is 2 bytes, so loading x and y moves <span class="c-q">4N = 64 bytes</span> into the chip.', {
      hl: ['1', '2'], tok: ['N', 'bytes_in'], watch: { N: 16, bytes_in: 64 }, trace: 'bytes_in = 2*16 + 2*16 = 64 B',
    }, t => { t.mark(); });
    s.step('Writing the single scalar output adds <span class="c-t">2 bytes</span> while computing N multiplies and N − 1 adds yields <span class="c-n">2N − 1 = 255 FLOPs</span> at N = 128.', {
      hl: ['3', '4'], tok: ['bytes_out', 'flops', 'N'], watch: { N: 128, bytes_in: 512, bytes_out: 2, flops: 255 }, trace: 'flops = 128 + 127 = 255, bytes = 514 B',
    }, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Dividing FLOPs by bytes gives <span class="c-bad">I(N) = (2N − 1) / (4N + 2)</span>. At N = 1,024, I reaches 0.4995 FLOPs/byte and can never exceed 0.5 because every element is touched only once.', {
      hl: ['5'], tok: ['I', 'flops', 'bytes_in', 'bytes_out'], watch: { N: 1024, flops: 2047, bytes: 4098, I: '0.4995' }, trace: 'I(1024) = 2047 / 4098 = 0.4995 FLOPs/B',
    }, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Even on the vector processing unit (TPU v5p VPU at 7 × 10<sup>12</sup> FLOPs/s and 2.8 × 10<sup>12</sup> B/s, book p. 8 fn. 8), the ridge is <span class="c-r">2.50 FLOPs/byte</span>, five times higher than the 0.5 dot-product ceiling.', {
      hl: ['5', '6'], tok: ['I'], watch: { N: 65536, I: '0.5000', VPU_ridge: '2.50' }, trace: '0.50 < 2.50 (VPU ridge): HBM-bound even on the VPU',
    }, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Growing N from 16 to 65,536 changes intensity from 0.4697 to 0.5000 FLOPs/byte. Without <span class="c-n">data reuse</span> across elements, vector ops remain permanently bandwidth-bound.', {
      hl: ['6'], tok: ['I'], watch: { N: 65536, I: '0.5000', limit: '0.5 FLOPs/B' }, trace: 'lim<sub>N → ∞</sub> (2N − 1) / (4N + 2) = 1/2',
    }, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: Book Fig. 2 Visualizing Rooflines
  function sceneRooflineFig2() {
    const s = new Scene('#s-roofline-fig2');
    const F2 = D.fig2_check;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Book Figure 2: Log-log roofline, bandwidth shift BW_{1} -> BW_{2}, and three operating regimes', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showBw2 = G(p, 1);
      const showMove = R(p, 1.2, 2.0);
      const showMid = G(p, 3);
      const showLevers = G(p, 4);

      const curves = [
        {
          bw: F2.bw1, peak: F2.peak, color: K.act, width: 2.8,
          ridgeLabel: `I_{crit,1} = ${Math.round(F2.ridge1)}`, ridgeColor: K.act, ridgeDx: 8, ridgeDy: 24, ridgeAlign: 'left',
        },
      ];
      if (showBw2 > 0.02) {
        curves.push({
          bw: F2.bw2, peak: F2.peak, color: K.axisZ, width: 2.8, u: showBw2,
          ridgeLabel: `I_{crit,2} = ${fx(F2.ridge2, 1)}`, ridgeColor: K.axisZ, ridgeDx: -10, ridgeDy: 24, ridgeAlign: 'right',
        });
      }

      // Operating points: Algo 1 (I=40), Algo M (I=120), Algo 2 (I=1200).
      // Disable horizontal drop-lines on Algo M & Algo 2 so no line strikes through sibling labels.
      const yA1 = lerp(F2.bw1 * 40, F2.bw2 * 40, showMove);
      const yAM = lerp(F2.bw1 * 120, F2.peak, R(p, 2.2, 3.0));
      const pts = [
        {
          I: 40, y: yA1, color: K.comm, drop: false,
          label: showMove > 0.5 ? 'Algo 1 (+3.46×)' : 'Algo 1 (I = 40)',
          dx: -14, dy: showLevers > 0.3 ? -16 : -6, align: 'right',
        },
        {
          I: 1200, y: F2.peak, color: K.comp, drop: false,
          label: 'Algo 2 (I = 1200, flat)',
          dx: 0, dy: 24, align: 'center',
        },
      ];
      if (showMid > 0.05) {
        pts.push({
          I: 120, y: yAM, color: K.axisY, u: showMid, drop: false,
        });
      }

      const rf = F.roofline(ctx, {
        x: 94, y: 66, w: 774, h: 356,
        xr: [1, 1e4], yr: [1e11, 3.0e15],
        xt: [1, 10, 70, 243, 1000, 1e4],
        yt: [1e11, 1e12, 1e13, 1e14, 1e15],
        fx: v => (v >= 1000 ? `${v / 1000}k` : String(v)),
        compareBand: showBw2 > 0.3,
        regionLabels: showBw2 <= 0.3,
        curves,
        points: pts,
      });

      // Clean vertical drop-lines to the x-axis (zero horizontal strikethroughs).
      seg(ctx, rf.P.X(40), rf.P.Y(yA1), rf.P.X(40), rf.P.y + rf.P.h, K.comm, { width: 1.3, dash: [3, 3] });
      seg(ctx, rf.P.X(1200), rf.P.Y(F2.peak), rf.P.X(1200), rf.P.y + rf.P.h, K.comp, { width: 1.3, dash: [3, 3] });
      if (showMid > 0.05) {
        fade(ctx, showMid, () => {
          const mx = rf.P.X(120), my = rf.P.Y(yAM);
          seg(ctx, mx, my, mx, rf.P.y + rf.P.h, K.axisY, { width: 1.3, dash: [3, 3] });
          // Place Algo M label in wide-open space well below BW_1 (Y(BW_1 at 120)=184).
          tx(ctx, 'Algo M (I = 120)', mx + 8, 272, { size: 12.5, color: K.axisY, align: 'left', bold: true });
        });
      }

      // Explicitly positioned BW_1 and BW_2 labels in open lower-left / mid-left space (>= 24 px clear).
      tx(ctx, 'BW_{1} = 8.1e11 B/s (v5e)', rf.P.X(3.0), rf.P.Y(F2.bw1 * 3.0) + 26, { size: 12, color: K.act, align: 'left', bold: true });
      if (showBw2 > 0.3) {
        fade(ctx, showBw2, () => {
          tx(ctx, 'BW_{2} = 2.8e12 B/s (3.46×)', rf.P.X(12), rf.P.Y(F2.bw2 * 12) - 18, { size: 12, color: K.axisZ, align: 'right', bold: true });
        });
      }

      // Region captions when 3-band mode is active (top whitespace well above 1.97e14 roof at y=160).
      if (showBw2 > 0.4) {
        fade(ctx, showBw2, () => {
          const xA = rf.P.X(F2.ridge2), xB = rf.P.X(F2.ridge1);
          tx(ctx, 'BW-bound at BW_{1} & BW_{2}', (rf.P.x + xA) / 2, rf.P.y + 20, { size: 12.5, color: K.comm, bold: true });
          tx(ctx, 'BW_{1} bound / BW_{2} comp', (xA + xB) / 2, rf.P.y + 20, { size: 11, color: K.axisY, bold: true });
          tx(ctx, 'Compute-bound at both', (xB + rf.P.x + rf.P.w) / 2, rf.P.y + 20, { size: 12.5, color: K.comp, bold: true });
        });
      }

      // Vertical gain arrow on Algo 1 in step 2+.
      if (showMove > 0.15) {
        const ax = rf.P.X(40);
        vec(ctx, ax, rf.P.Y(F2.bw1 * 40) - 7, ax, rf.P.Y(yA1) + 7, K.hi, { width: 2.2, head: 8 });
      }

      // Step 4: Two clean lever arrows near Algo 1 + full callout box in empty lower-right quadrant.
      if (showLevers > 0.05) {
        fade(ctx, showLevers, () => {
          const x1 = rf.P.X(40), y1 = rf.P.Y(F2.bw1 * 40);
          const x2 = rf.P.X(243);
          vec(ctx, x1 + 10, y1, x2 - 10, y1, K.hi, { width: 2.4, head: 8 });
          tx(ctx, '1: raise I', (x1 + x2) / 2, y1 + 16, { size: 11.5, color: K.hi, bold: true });
          tx(ctx, '2: raise W', x1 + 8, 190, { size: 11.5, color: K.axisZ, align: 'left', bold: true });

          panel(ctx, 594, 304, 262, 102, {
            color: K.hi, title: 'Two escape levers', titleColor: K.hi, fill: C.BG, fillAlpha: 0.88,
          });
          tx(ctx, '1. Move right: raise intensity I', 608, 344, { size: 12, color: K.hi, align: 'left', bold: true });
          tx(ctx, '(larger batching or kernel fusion)', 618, 362, { size: 11, color: C.GREY_B, align: 'left' });
          tx(ctx, '2. Lift slope: raise bandwidth W', 608, 384, { size: 12, color: K.axisZ, align: 'left', bold: true });
          tx(ctx, '(faster HBM or on-chip VMEM)', 618, 400, { size: 11, color: C.GREY_B, align: 'left' });
        });
      }

      // Bottom summary bar
      tx(ctx, `Peak C = 1.97e14 FLOPs/s · BW_{1} ridge = ${fx(F2.ridge1, 1)} · BW_{2} ridge = ${fx(F2.ridge2, 1)} · Algo 1 gain = ${fx(F2.algo1_gain, 2)}× · Algo 2 gain = 1.00×`, 480, 496, {
        size: 13, color: C.GREY_A,
      });
    }, { st: 0 });

    s.step('A roofline plots achievable throughput min(C, W · I) against arithmetic intensity I on log-log axes. Under <span class="c-q">BW<sub>1</sub> = 8.1 × 10<sup>11</sup> B/s</span>, Algo 1 (I = 40) sits on the sloped bandwidth wall while Algo 2 (I = 1200) sits on the flat compute ceiling.', t => { t.mark(); });
    s.step('Raising memory bandwidth 3.46× to <span class="c-e">BW<sub>2</sub> = 2.8 × 10<sup>12</sup> B/s</span> at fixed peak C shifts the ridge point left from 243.2 to 70.4 FLOPs/byte, creating the three shaded bands of book Figure 2 (p. 9).', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Watch both algorithms respond: <span class="c-bad">Algo 1</span> climbs by the full 3.46× bandwidth gain, while <span class="c-n">Algo 2</span> stays completely flat because it was already compute-bound.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Any operation inside the <span class="c-r">gold middle band</span> (such as Algo M at I = 120) flips regimes: bandwidth-bound at 49.3% utilization under BW<sub>1</sub>, then 100% compute-bound under BW<sub>2</sub>.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Every bandwidth-bound kernel has exactly two escape routes: <span class="c-a">move right</span> by raising arithmetic intensity (larger batches or kernel fusion), or <span class="c-e">lift the roof</span> by using higher-bandwidth memory such as VMEM.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Matrix Multiplication Reuse & B > 240
  function sceneMatmulAI() {
    const s = new Scene('#s-matmul-ai');
    const shapes = D.bf16_shapes;
    const ridgeTbl = D.hardware.tpu_v5e.ridge_bf16;

    const P = axes({
      x: 454, y: 84, w: 454, h: 274,
      xr: [1, 8192], yr: [1, 4000],
      xt: [1, 16, 64, 243, 1024, 8192], yt: [1, 10, 100, 243, 1000],
      fx: v => (v >= 1024 ? `${v / 1024}K` : String(v)),
      fy: v => String(v),
      xlab: 'Local batch size B in tokens (log scale)',
      ylab: 'Arithmetic intensity I (FLOPs / B)',
      ylabDx: 48, logx: true, logy: true, xgrid: true,
    });

    const mkCurve = (Dval, Fval) => {
      const pts = [];
      for (let i = 0; i <= 56; i++) {
        const b = Math.pow(10, lerp(0, Math.log10(8192), i / 56));
        const ai = (b * Dval * Fval) / (b * Dval + Dval * Fval + b * Fval);
        pts.push([b, ai]);
      }
      return pts;
    };
    const cAsymp = [[1, 1], [4000, 4000]];
    const c70b = mkCurve(8192, 28672);
    const c2048 = mkCurve(2048, 2048);
    const c512 = mkCurve(512, 512);
    const c256 = mkCurve(256, 256);

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Matrix multiply X[B, D] · Y[D, F] -> Z[B, F]: data reuse and finite-dimension limits', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left column: 3-matrix reuse diagram
      panel(ctx, 40, 62, 356, 268, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Why weights amortize over B tokens', titleColor: C.WHITE });
      const bVis = Math.round(lerp(16, 512, clamp(p.st / 2)));
      const hX = lerp(46, 74, clamp(p.st / 2));
      box(ctx, 58, 128, 80, hX, 'X [B, D]', K.act, { sub: '2BD bytes', size: 12, subSize: 10.5, bold: true });
      tx(ctx, '·', 148, 128 + hX / 2, { size: 22, color: C.WHITE, bold: true });
      box(ctx, 160, 108, 96, 108, 'Y [D, F]', K.weight, { sub: '2DF bytes', size: 12.5, subSize: 11, bold: true });
      vec(ctx, 260, 162, 286, 162, C.GREY_A, { width: 2, head: 7 });
      box(ctx, 290, 128, 86, hX, 'Z [B, F]', K.axisX, { sub: '2BF bytes', size: 12, subSize: 10.5, bold: true });

      tx(ctx, 'FLOPs = 2BDF  (exact: BF(2D - 1))', 218, 252, { size: 12.5, color: K.comp, bold: true });
      tx(ctx, 'I = BDF / (BD + DF + BF) = 1 / (1/B + 1/D + 1/F)', 218, 280, { size: 12.5, color: K.hi, font: 'math', bold: true });
      tx(ctx, 'When B << D, F:  I ≈ B   (reuse weights B times)', 218, 306, { size: 12, color: C.GREY_A });

      // Bottom-left finite-dimension B_crit table
      facts(ctx, 40, 340, 368, [
        ['Asymptotic (D, F -> ∞)', 'B > 243.2 (p.10: 240.2)', K.axisY],
        ['LLaMA 3-70B (8192, 28672)', `B > ${fx(shapes[0].b_crit_table, 1)}`, K.comp],
        ['Medium (2048, 2048)', `B > ${fx(shapes[2].b_crit_table, 1)}`, K.act],
        ['Small (512, 512)', `B > ${fx(shapes[4].b_crit_table, 0)}`, K.ici],
        ['Tiny (256, 256)', 'Impossible (cap 128)', K.comm],
      ], { title: 'Exact TPU v5e bf16 B_{crit} (8.1e11 B/s)', h: 148, lh: 22 });

      // Right plot: Exact intensity I(B) vs B against TPU v5e ridge.
      P.draw(ctx);
      tx(ctx, 'Exact intensity vs asymptotic line I = B', 681, 62, { size: 13, color: C.GREY_A, bold: true });

      // TPU v5e ridge horizontal band
      seg(ctx, P.x, P.Y(ridgeTbl), P.x + P.w, P.Y(ridgeTbl), K.axisY, { width: 1.8, dash: [6, 4] });
      tx(ctx, 'TPU v5e ridge = 243.2 FLOPs/B', P.X(1.3), P.Y(ridgeTbl) - 12, { size: 11.5, color: K.axisY, align: 'left', bold: true });

      // Asymptotic I = B line
      polyline(ctx, P, cAsymp, C.GREY_B, { width: 1.6, dash: [4, 4] });
      tx(ctx, 'I = B', P.X(1600), P.Y(2200), { size: 11.5, color: C.GREY_B });

      // LLaMA 3-70B curve (visible from step 0)
      polyline(ctx, P, c70b, K.comp, { width: 2.8 });
      const bLogDot = p.st < 1 ? lerp(Math.log10(64), Math.log10(252.86), R(p, 0.1, 1.0))
        : lerp(Math.log10(252.86), Math.log10(512), R(p, 1.0, 2.0));
      const bDot = Math.pow(10, bLogDot);
      const iDot = (bDot * 8192 * 28672) / (bDot * 8192 + 8192 * 28672 + bDot * 28672);
      dot(ctx, P.X(bDot), P.Y(iDot), K.hi, 6);
      tx(ctx, `70B MLP (B=${Math.round(bDot)}, I=${fx(iDot, 0)})`, P.X(bDot) + (bDot > 300 ? -10 : 10), P.Y(iDot) + (bDot > 300 ? -14 : 16), {
        size: 12, color: K.hi, align: bDot > 300 ? 'right' : 'left', bold: true,
      });

      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, c2048, K.act, { width: 2.2, u: R(p, 1.2, 2.0) });
        tx(ctx, '2048×2048', P.X(6800), P.Y(900), { size: 11.5, color: K.act, align: 'right', bold: true });
      });

      fade(ctx, G(p, 3), () => {
        polyline(ctx, P, c512, K.ici, { width: 2.2, u: R(p, 2.2, 3.0) });
        tx(ctx, '512×512 (B_{crit}=4868)', P.X(7200), P.Y(175), { size: 11.5, color: K.ici, align: 'right', bold: true });
      });

      fade(ctx, G(p, 4), () => {
        polyline(ctx, P, c256, K.comm, { width: 2.5, u: R(p, 3.2, 4.0) });
        tx(ctx, '256×256: ceiling 128 < 243', P.X(7200), P.Y(92), { size: 11.5, color: K.comm, align: 'right', bold: true });
      });

      tx(ctx, 'Finite-dimension requirement: DF / (D + F) > I_{crit} must hold, or no batch size B ever reaches peak FLOPs/s.', 480, 512, {
        size: 12, color: C.GREY_B,
      });
    }, { st: 0 });

    s.step('Multiplying <span class="c-q">X[B, D]</span> by <span class="c-u">Y[D, F]</span> performs 2BDF FLOPs while moving 2(BD + DF + BF) bytes. At B = 64 on a LLaMA 3-70B MLP (8192 × 28672), intensity is 63.4 FLOPs/byte, well below the TPU v5e ridge.', t => { t.mark(); });
    s.step('Writing intensity as the harmonic sum 1 / (1/B + 1/D + 1/F) exposes the book eq. (1) rule: when B &lt;&lt; D and B &lt;&lt; F, intensity grows linearly as <span class="c-n">I ≈ B</span> because every weight byte is reused B times. On 70B MLP, exact crossover hits at B = 252.9 tokens (vs asymptotic 243.2).', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('At B = 512, the 70B MLP reaches 473.9 FLOPs/byte (fully compute-bound). Shrinking the matrix to <span class="c-q">2048 × 2048</span> makes activation traffic non-negligible and pushes B<sub>crit</sub> up by 31% to 319.0 tokens.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('At <span class="c-h">512 × 512</span>, the asymptotic intensity ceiling DF / (D + F) = 256 barely clears the 243.2 ridge, exploding B<sub>crit</sub> to 4,868 tokens.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('At <span class="c-bad">256 × 256</span>, the ceiling DF / (D + F) = 128 lies strictly below 243.2. No batch size B can ever make this layer compute-bound on TPU v5e HBM.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: TPU Generation Roofline Atlas (Ch 2 p. 19 table)
  function sceneHwCompare() {
    const s = new Scene('#s-hw-compare');
    const HW = D.hardware;
    const chips = [
      { key: 'tpu_v3', col: C.GREY_B, name: 'TPU v3' },
      { key: 'tpu_v5e', col: K.act, name: 'TPU v5e' },
      { key: 'tpu_v4p', col: K.axisX, name: 'TPU v4p' },
      { key: 'tpu_v5p', col: K.comp, name: 'TPU v5p' },
      { key: 'tpu_v6e', col: K.axisZ, name: 'TPU v6e' },
    ];

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'TPU family bf16 HBM rooflines across five generations (Ch 2 table, book p. 19)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const curves = [];
      // Step 0 shows TPU v5e + TPU v3 baseline; step 1 adds v4p; step 2 adds v5p; step 3 adds v6e; step 4 probes I=250.
      const vis = [1, 1, G(p, 1), G(p, 2), G(p, 3)];
      chips.forEach((ch, idx) => {
        if (vis[idx] <= 0.02) return;
        const h = HW[ch.key];
        curves.push({
          bw: h.hbm_bw, peak: h.bf16_flops, color: ch.col, width: ch.key === 'tpu_v5e' || ch.key === 'tpu_v6e' ? 2.8 : 2.3,
          u: vis[idx],
          ridgeColor: ch.col,
        });
      });

      const showProbe = G(p, 4);
      const Iprobe = 250; // B=256 token matmul on large Transformer MLP
      const pts = [];
      if (showProbe > 0.05) {
        chips.forEach(ch => {
          const h = HW[ch.key];
          const ach = Math.min(h.bf16_flops, h.hbm_bw * Iprobe);
          pts.push({ I: Iprobe, y: ach, color: ch.col, u: showProbe, drop: false, r: 5 });
        });
      }

      const rf = F.roofline(ctx, {
        x: 92, y: 66, w: 530, h: 368,
        xr: [10, 5000], yr: [1e12, 4.5e15],
        xt: [10, 50, 164, 243, 575, 2000],
        yt: [1e12, 1e13, 1e14, 1e15],
        fx: v => String(v),
        shade: false,
        curves,
        points: pts,
      });

      // Clean color-coded mini-legend in open top-left quadrant (strictly above all sloped lines).
      const visChips = chips.filter((_, idx) => vis[idx] > 0.3).slice().reverse();
      panel(ctx, 106, 74, 178, 20 + visChips.length * 19, {
        color: C.GREY_D, fill: C.BG, fillAlpha: 0.88, radius: 6,
      });
      visChips.forEach((ch, i) => {
        const yy = 90 + i * 19;
        const h = HW[ch.key];
        seg(ctx, 116, yy, 134, yy, ch.col, { width: 2.8 });
        tx(ctx, `${ch.name} (${Math.round(h.ridge_bf16)})`, 142, yy, { size: 11.5, color: ch.col, align: 'left', bold: true });
      });

      // Label only the top and bottom flat ceilings directly at right edge (zero crowding).
      if (vis[4] > 0.5) {
        tx(ctx, 'v6e: 920T', 616, rf.P.Y(HW.tpu_v6e.bf16_flops) - 12, { size: 11.5, color: K.axisZ, align: 'right', bold: true });
      }
      tx(ctx, 'v3: 140T', 616, rf.P.Y(HW.tpu_v3.bf16_flops) + 15, { size: 11.5, color: C.GREY_B, align: 'right', bold: true });

      // Step 4 vertical probe marker at I=250 (utilization values live cleanly in right panel below).
      if (showProbe > 0.05) {
        fade(ctx, showProbe, () => {
          const px = rf.P.X(Iprobe);
          seg(ctx, px, rf.P.y + 24, px, rf.P.y + rf.P.h, K.hi, { width: 1.6, dash: [4, 3] });
          tx(ctx, 'Probe I = 250', px, rf.P.y + 14, { size: 12, color: K.hi, bold: true });
        });
      }

      // Right-hand live comparison tables (zero mono subscripts!).
      facts(ctx, 642, 66, 286, [
        ['TPU v3 (9.0e11 B/s)', `I = ${fx(HW.tpu_v3.ridge_bf16, 1)}`, C.GREY_B],
        ['TPU v5e (8.1e11 B/s)', `I = ${fx(HW.tpu_v5e.ridge_bf16, 1)}`, K.act],
        ['TPU v4p (1.2e12 B/s)', `I = ${fx(HW.tpu_v4p.ridge_bf16, 1)}`, K.axisX],
        ['TPU v5p (2.8e12 B/s)', `I = ${fx(HW.tpu_v5p.ridge_bf16, 1)}`, K.comp],
        ['TPU v6e (1.6e12 B/s)', `I = ${fx(HW.tpu_v6e.ridge_bf16, 1)}`, K.axisZ],
      ], { title: 'bf16 HBM ridge points (FLOPs/B)', h: 170, lh: 25 });

      if (showProbe < 0.5) {
        facts(ctx, 642, 256, 286, [
          ['v3 peak bf16', '140 TFLOPs/s', C.GREY_B],
          ['v5e peak bf16', '197 TFLOPs/s', K.act],
          ['v4p peak bf16', '275 TFLOPs/s', K.axisX],
          ['v5p peak bf16', '459 TFLOPs/s', K.comp],
          ['v6e peak bf16', '920 TFLOPs/s', K.axisZ],
        ], { title: 'Peak bf16 MXU throughput', h: 170, lh: 25 });
      } else {
        const u = k => {
          const h = HW[k];
          const ach = Math.min(h.bf16_flops, h.hbm_bw * Iprobe);
          return `${fx(ach / 1e12, 0)}T (${fx((ach / h.bf16_flops) * 100, 0)}%)`;
        };
        facts(ctx, 642, 256, 286, [
          ['TPU v3 at I = 250', u('tpu_v3'), C.GREY_B],
          ['TPU v5e at I = 250', u('tpu_v5e'), K.act],
          ['TPU v4p at I = 250', u('tpu_v4p'), K.axisX],
          ['TPU v5p at I = 250', u('tpu_v5p'), K.comp],
          ['TPU v6e at I = 250', u('tpu_v6e'), K.axisZ],
        ], {
          title: 'Probe I = 250 MXU utilization', h: 170, lh: 25,
          color: K.hi, titleColor: K.hi, fill: K.hi,
        });
      }

      tx(ctx, 'Higher peak compute without matching HBM bandwidth pushes the ridge right: TPU v6e needs B > 575.', 480, 496, {
        size: 13, color: K.hi,
      });
    }, { st: 0 });

    s.step('Plotting TPU generations from the Chapter 2 spec table (book p. 19) reveals how the ridge point evolves. <span class="c-q">TPU v5e</span> (197 TFLOPs/s, 8.1 × 10<sup>11</sup> B/s) sets the book rule at ridge 243.2 FLOPs/byte, up from 155.6 on TPU v3.', t => { t.mark(); });
    s.step('Adding <span class="c-t">TPU v4p</span> (275 TFLOPs/s, 1.2 × 10<sup>12</sup> B/s) raises both the compute ceiling and memory slope nearly in lockstep, keeping the ridge near 229.2 FLOPs/byte.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('<span class="c-n">TPU v5p</span> pairs 459 TFLOPs/s with 2.8 × 10<sup>12</sup> B/s of HBM bandwidth, pulling the ridge point left to 163.9 FLOPs/byte so smaller batches still saturate compute.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('<span class="c-e">TPU v6e (Trillium)</span> jumps to 920 TFLOPs/s with a 256 × 256 MXU while HBM bandwidth reaches 1.6 × 10<sup>12</sup> B/s, pushing the ridge sharply right to 575.0 FLOPs/byte.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('At a fixed batch probe of I = 250 FLOPs/byte (roughly B = 256 tokens on a large MLP), TPU v5p and v5e hit 100% MXU utilization while <span class="c-e">TPU v6e sits at only 43%</span> until the batch exceeds 575 tokens.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: 2-Chip ICI Network Communication Roofline
  function sceneNetRoofline() {
    const s = new Scene('#s-net-roofline');
    const ICI = D.ici_2chip;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Section 1.1.3: 2-chip contracting split over ICI shifts the threshold from B to D ≥ 8,756', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left half: 2-chip hardware split & bidirectional ICI exchange diagram.
      panel(ctx, 38, 60, 412, 288, { color: K.ici, title: 'Split contracting dim D across 2 TPU v5e chips', titleColor: K.ici });

      // TPU 0
      panel(ctx, 56, 96, 174, 148, { color: K.axisX, title: 'TPU 0', titleColor: K.axisX, fill: K.axisX, fillAlpha: 0.06 });
      box(ctx, 68, 128, 70, 38, 'X_{0}', K.act, { sub: '[B, D/2]', size: 12, subSize: 10.5, bold: true });
      box(ctx, 148, 128, 70, 38, 'Y_{0}', K.weight, { sub: '[D/2, F]', size: 12, subSize: 10.5, bold: true });
      box(ctx, 84, 188, 118, 42, 'Z_{0} = X_{0}Y_{0}', K.comp, { sub: 'BDF FLOPs', size: 12, subSize: 10.5, bold: true });

      // TPU 1
      panel(ctx, 258, 96, 174, 148, { color: K.axisY, title: 'TPU 1', titleColor: K.axisY, fill: K.axisY, fillAlpha: 0.06 });
      box(ctx, 270, 128, 70, 38, 'X_{1}', K.act, { sub: '[B, D/2]', size: 12, subSize: 10.5, bold: true });
      box(ctx, 350, 128, 70, 38, 'Y_{1}', K.weight, { sub: '[D/2, F]', size: 12, subSize: 10.5, bold: true });
      box(ctx, 286, 188, 118, 42, 'Z_{1} = X_{1}Y_{1}', K.comp, { sub: 'BDF FLOPs', size: 12, subSize: 10.5, bold: true });

      // Bidirectional ICI exchange arrows between Z0 and Z1
      bow(ctx, 204, 206, 284, 206, K.ici, { bend: -26, width: 2.4, u: 1 });
      bow(ctx, 284, 212, 204, 212, K.ici, { bend: -26, width: 2.4, u: 1 });
      tx(ctx, 'ICI: 2BF bytes each way @ 4.5e10 B/s', 244, 268, { size: 12, color: K.ici, bold: true });
      tx(ctx, 'Then add Z = Z_{0} + Z_{1}  (BF adds, not DF as in fn. 11)', 244, 294, { size: 11.5, color: C.GREY_A });
      tx(ctx, 'I_{net} = BDF / (2BF) = D / 2   (B and F cancel)', 244, 322, { size: 13, color: K.hi, font: 'math', bold: true });

      // Bottom-left facts card
      const dSteps = [2048, 4096, 8192, 8756, 16384];
      const dCur = dSteps[Math.min(4, Math.round(p.st))];
      const iCur = dCur / 2;
      const utilCur = Math.min(1, iCur / ICI.ici_ridge) * 100;
      facts(ctx, 38, 362, 412, [
        ['Contracting dim D', `${dCur} (D/2 = ${fx(iCur, 0)})`, K.hi],
        ['ICI ridge (C / W_{ICI})', `${fx(ICI.ici_ridge, 2)} FLOPs/B`, K.ici],
        ['Critical D_{crit} = 2 · ridge', `${fx(ICI.d_crit_exact, 2)} (int D ≥ 8756)`, K.axisY],
        ['Chip MXU utilization', `${fx(utilCur, 1)}% (${iCur > ICI.ici_ridge ? 'compute-bound' : 'ICI-bound'})`, iCur > ICI.ici_ridge ? K.comp : K.comm],
      ], { title: '2-chip TPU v5e ICI budget', h: 126, lh: 22 });

      // Right half: ICI Roofline plot — staggered labels with >= 24 px vertical separation.
      const pts = [
        { I: 1024, color: K.comm, label: 'D=2048', dx: -10, dy: -12, align: 'right', u: 1, drop: false },
        { I: 2048, color: K.comm, label: 'D=4096', dx: 12, dy: 14, align: 'left', u: G(p, 1), drop: false },
        { I: 4096, color: K.axisY, label: 'D=8192 (94%)', dx: -14, dy: -6, align: 'right', u: G(p, 2), drop: false },
        { I: 8192, color: K.comp, label: 'D=16384 (100%)', dx: 0, dy: 24, align: 'center', u: G(p, 3), drop: false },
      ];
      const rf = F.roofline(ctx, {
        x: 526, y: 66, w: 396, h: 356,
        xr: [300, 3e4], yr: [1e13, 1.6e15],
        xt: [500, 1024, 2048, 4378, 8192, 2e4],
        yt: [1e13, 5e13, 1e14, 2e14, 1e15],
        fx: v => (v >= 1000 ? `${(v / 1000).toFixed(v === 4378 ? 1 : 0)}k` : String(v)),
        fy: v => `${(v / 1e12).toFixed(0)}T`,
        xlab: 'Network arithmetic intensity I_{net} = D / 2 (FLOPs / B)',
        ylab: 'Per-chip throughput (FLOPs / s)',
        ylabDx: 52,
        leftLabel: 'ICI-bound',
        rightLabel: 'Compute-bound',
        curves: [
          {
            bw: ICI.ici_1way, peak: ICI.bf16_flops, color: K.ici, width: 2.8,
            ridgeLabel: 'I_{ICI} = 4378', ridgeColor: K.axisY, ridgeDx: 0, ridgeDy: 42,
          },
        ],
        points: pts,
      });

      // Vertical tick from ridge up to high ridge label + clean vertical drop-lines.
      seg(ctx, rf.P.X(ICI.ici_ridge), rf.P.Y(ICI.bf16_flops) - 6, rf.P.X(ICI.ici_ridge), rf.P.Y(ICI.bf16_flops) - 32, K.axisY, { width: 1.2, dash: [2, 2] });
      pts.forEach(pt => {
        if ((pt.u ?? 1) > 0.2) {
          const yy = Math.min(ICI.bf16_flops, ICI.ici_1way * pt.I);
          seg(ctx, rf.P.X(pt.I), rf.P.Y(yy), rf.P.X(pt.I), rf.P.y + rf.P.h, pt.color, { width: 1.1, dash: [3, 3] });
        }
      });

      // Active moving dot highlighting current step's D
      const curY = Math.min(ICI.bf16_flops, ICI.ici_1way * iCur);
      dot(ctx, rf.P.X(iCur), rf.P.Y(curY), K.hi, 7.5, { hollow: true, width: 2.4 });

      fade(ctx, G(p, 4), () => {
        tx(ctx, 'Changing B or F scales compute (BDF) and traffic (2BF) equally: the operating point stays pinned at D / 2.', 480, 514, {
          size: 12.5, color: K.hi, bold: true,
        });
      });
    }, { st: 0 });

    s.step('Split a bf16 matmul along the contracting dimension D across two TPU v5e chips: each chip executes half the work (<span class="c-n">BDF FLOPs</span>) and sends its [B, F] partial sum (<span class="c-h">2BF bytes</span>) over ICI at 4.5 × 10<sup>10</sup> B/s.', t => { t.mark(); });
    s.step('Dividing per-chip FLOPs by bytes sent cancels B and F identically, leaving <span class="c-a">I<sub>net</sub> = D / 2</span>. At D = 4,096, network intensity is 2,048 FLOPs/byte, reaching only 46.8% of the 4,378 FLOPs/byte ICI ridge.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('At D = 8,192 (the hidden size of LLaMA 3-70B), network intensity reaches 4,096 FLOPs/byte, delivering <span class="c-r">93.6%</span> of peak MXU throughput, just shy of the exact threshold D &gt; 8,755.6 (book truncates to 8,755).', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Once integer D reaches 8,756 or higher (for instance D = 16,384, giving I<sub>net</sub> = 8,192), the 2-chip contracting split crosses into the <span class="c-n">compute-bound</span> region at 100% MXU utilization.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Crucial contrast with HBM rooflines: changing batch size B cannot fix an ICI-bound contracting split because both compute and output transfer scale linearly with B. Note also book p. 10 fn. 11: summing two [B, F] partial sums requires BF additions, not DF.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: Precision (FP32 vs BF16) & Memory Tier (HBM vs VMEM) Shifts (Zero Exercise Spoilers!)
  function sceneQuantRoofline() {
    const s = new Scene('#s-quant-roofline');
    const v5e = D.hardware.tpu_v5e;
    const peak = v5e.bf16_flops;   // 1.97e14
    const bwHbm = v5e.hbm_bw;      // 8.1e11 (ridge 243.2)
    const bwVmem = bwHbm * 22.0;   // ~1.78e13 B/s (22x HBM per book Ch 12 p. 129, ridge ~11.1)

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Moving across a roofline: byte width (fp32 vs bf16), memory tier (VMEM), and batch reuse', 480, 26, {
        size: 15, color: C.WHITE, bold: true,
      });

      const showFp32 = G(p, 1);
      const showVmem = G(p, 2);
      const showBatch = G(p, 3);
      const showPrompt = G(p, 4);

      const curves = [
        {
          bw: bwHbm, peak, color: K.act, width: 2.8,
          ridgeLabel: 'HBM ridge (243)', ridgeColor: K.act, ridgeDx: 8, ridgeDy: 18, ridgeAlign: 'left',
        },
      ];
      if (showVmem > 0.05) {
        curves.push({
          bw: bwVmem, peak, color: K.axisX, width: 2.6, u: showVmem,
          ridgeLabel: 'VMEM (~11)', ridgeColor: K.axisX, ridgeDx: -8, ridgeDy: 18, ridgeAlign: 'right',
        });
      }

      // Concrete LLaMA 3-70B MLP points (8192 x 28672) on TPU v5e:
      // B=64 bf16 -> I=63.4 (26% util); B=64 fp32 -> I=31.7 (13% util); B=384 bf16 -> I=362 (100% util).
      const pts = [
        { I: 63.4, y: bwHbm * 63.4, color: K.act, drop: false, label: 'bf16 B=64', dx: 10, dy: 14, align: 'left' },
      ];
      if (showFp32 > 0.2) {
        pts.push({
          I: 31.7, y: bwHbm * 31.7, color: K.comm, u: showFp32, drop: false,
          label: 'fp32 B=64 (2× bytes)', dx: 10, dy: 14, align: 'left',
        });
      }
      if (showVmem > 0.2) {
        pts.push({
          I: 63.4, y: peak, color: K.axisX, u: showVmem, drop: false,
          label: 'VMEM B=64', dx: 0, dy: -16, align: 'center',
        });
      }
      if (showBatch > 0.2) {
        pts.push({
          I: 362, y: peak, color: K.comp, u: showBatch, drop: false,
          label: 'bf16 B=384', dx: 12, dy: 20, align: 'left',
        });
      }

      const rf = F.roofline(ctx, {
        x: 86, y: 66, w: 500, h: 356,
        xr: [3, 2000], yr: [1e12, 2.2e15],
        xt: [5, 11, 32, 64, 243, 1000],
        yt: [1e12, 1e13, 1e14, 1e15],
        fx: v => String(v),
        shade: false,
        curves,
        points: pts,
      });

      // Clean vertical arrow from bf16 HBM B=64 up to VMEM B=64.
      if (showVmem > 0.25) {
        fade(ctx, showVmem, () => {
          const x64 = rf.P.X(63.4);
          vec(ctx, x64, rf.P.Y(bwHbm * 63.4) - 8, x64, rf.P.Y(peak) + 8, K.axisX, { width: 2, head: 7 });
        });
      }
      // Clean arrow from bf16 B=64 right to fp32 B=64 (left shift) and right to B=384.
      if (showBatch > 0.25) {
        fade(ctx, showBatch, () => {
          vec(ctx, rf.P.X(63.4) + 8, rf.P.Y(bwHbm * 63.4), rf.P.X(362) - 8, rf.P.Y(peak) + 6, K.comp, { width: 1.8, dash: [4, 3], head: 7 });
        });
      }

      // Right-hand conceptual cards (strictly within x=612..930; ZERO Exercise 1.1-1.4 answers!).
      const cards = [
        {
          y: 66, col: K.act, vis: 1,
          title: 'Baseline: bf16 on HBM (2 B/elem)',
          l1: 'B = 64 gives I = 63.4 FLOPs/B',
          l2: '26% of 197 TFLOPs/s (HBM-bound)',
        },
        {
          y: 162, col: K.comm, vis: showFp32,
          title: '1. Wider storage: fp32 (4 B/elem)',
          l1: 'Doubling bytes halves I to 31.7',
          l2: 'Drops throughput 2× (to 13% util)',
        },
        {
          y: 258, col: K.axisX, vis: showVmem,
          title: '2. Faster tier: on-chip VMEM (fn. 7)',
          l1: '~22× HBM BW pulls ridge to ~11',
          l2: 'B = 64 jumps to 100% MXU peak',
        },
        {
          y: 354, col: K.comp, vis: showBatch,
          title: '3. Higher reuse: larger batch B',
          l1: 'B = 384 lifts I to 362 FLOPs/B',
          l2: 'Saturates HBM roof without VMEM',
        },
      ];
      cards.forEach(c => {
        fade(ctx, c.vis, () => {
          panel(ctx, 612, c.y, 318, 84, { color: c.col, title: c.title, titleSize: 12, titleColor: c.col, fill: c.col, fillAlpha: 0.06 });
          tx(ctx, c.l1, 626, c.y + 44, { size: 12, color: C.WHITE, align: 'left' });
          tx(ctx, c.l2, 626, c.y + 66, { size: 11.5, color: C.GREY_A, align: 'left' });
        });
      });

      fade(ctx, showPrompt, () => {
        tx(ctx, 'Now try Exercises 1.1 to 1.4: how do int8, mixed weight/activation precision, and unshared weights shift I and C?', 480, 510, {
          size: 12, color: K.hi, bold: true,
        });
      });
    }, { st: 0 });

    s.step('Start with a bfloat16 LLaMA 3-70B MLP at <span class="c-q">B = 64</span> on TPU v5e HBM (2 bytes/element): intensity sits at 63.4 FLOPs/byte, utilizing only 26.1% of the 197 TFLOPs/s MXU.', t => { t.mark(); });
    s.step('Storing matrices in <span class="c-bad">fp32 (4 bytes/element)</span> at the same MXU rate doubles every byte transferred, cutting intensity in half to 31.7 FLOPs/byte and dropping achieved throughput by 2×.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('As book p. 8 fn. 7 notes, staging small weights in <span class="c-t">on-chip VMEM</span> (~22× HBM bandwidth) lifts the sloped memory wall sharply left to ridge ~11 FLOPs/byte, letting B = 64 hit 100% compute peak.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('When weights cannot fit in VMEM, increasing <span class="c-n">batch reuse to B = 384</span> raises intensity to 362 FLOPs/byte and crosses the HBM ridge at 100% utilization.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Every precision or memory choice acts through just three terms: bytes per operation, link bandwidth W, and peak rate C. Exercises 1.1 through 1.4 test uniform int8, mixed precision, and unshared weights.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: Real Apple M3 Max Measured GEMM Roofline
  function sceneM3Measured() {
    const s = new Scene('#s-m3-measured');
    const M3 = D.m3_gemm;
    const rows = M3.rows;

    const P = axes({
      x: 88, y: 78, w: 500, h: 344,
      xr: [0.3, 900], yr: [10, 8000],
      xt: [0.5, 2, 8, 32, 128, 512], yt: [10, 100, 1000, 3000],
      fx: v => String(v),
      fy: v => (v >= 1000 ? `${v / 1000}T` : `${v}G`),
      xlab: 'fp32 arithmetic intensity I(B) (FLOPs / byte)',
      ylab: 'Measured throughput (GFLOPs / s)',
      ylabDx: 52, logx: true, logy: true, xgrid: true,
    });

    const bwSlope = M3.band_8_32_eff_bw_gbs; // GB/s = GFLOPs/s per (FLOP/byte)
    const peakG = M3.peak_measured_gflops;
    const ridgeM3 = M3.empirical_ridge_flops_per_byte;
    const roofPts = [];
    for (let i = 0; i <= 50; i++) {
      const iv = Math.pow(10, lerp(Math.log10(0.3), Math.log10(900), i / 50));
      roofPts.push([iv, Math.min(peakG, bwSlope * iv)]);
    }
    roofPts.push([ridgeM3, peakG]);
    roofPts.sort((a, b) => a[0] - b[0]);

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Empirical verification on Apple M3 Max (arm64): fp32 GEMM [B, 4096] · [4096, 4096]', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      P.draw(ctx);

      // Fit envelope line (B=8..32 slope + peak plateau) — right-aligned left of ridge to stay clear of B=2048.
      fade(ctx, G(p, 1), () => {
        polyline(ctx, P, roofPts, K.axisY, { width: 2.2, dash: [6, 4], u: R(p, 0.2, 1.0) });
        seg(ctx, P.X(ridgeM3), P.Y(peakG), P.X(ridgeM3), P.y + P.h, K.axisY, { width: 1.3, dash: [4, 4] });
        tx(ctx, `Empirical ridge ≈ ${fx(ridgeM3, 1)} FLOPs/B`, P.X(ridgeM3) - 10, P.Y(peakG) - 18, {
          size: 12, color: K.axisY, align: 'right', bold: true,
        });
        tx(ctx, `Peak ${fx(peakG, 0)} GFLOPs/s`, P.X(820), P.Y(peakG) + 20, {
          size: 11.5, color: K.comp, align: 'right', bold: true,
        });
      });

      // Reveal measured points progressively: step 0 shows B=1..32, step 1 adds envelope, step 2 reveals B=64..2048, step 3 highlights wall-time floor.
      const nVis = p.st < 1.2 ? 6 : Math.round(lerp(6, rows.length, clamp(R(p, 1.2, 2.0))));
      const measPts = rows.slice(0, nVis).map(r => [r.intensity, r.gflops_med]);
      polyline(ctx, P, measPts, K.act, { width: 2.4 });
      rows.slice(0, nVis).forEach(r => {
        const px = P.X(r.intensity), py = P.Y(r.gflops_med);
        const yLo = P.Y(Math.max(10, r.gflops_lo)), yHi = P.Y(Math.min(8000, r.gflops_hi));
        seg(ctx, px, yLo, px, yHi, C.GREY_A, { width: 1.5 });
        const col = r.B <= 32 ? K.comm : (r.B >= 256 ? K.comp : K.axisY);
        dot(ctx, px, py, col, 4.8);
      });

      // Annotate key batch sizes cleanly with >= 24 px separation.
      const r1 = rows[0], r8 = rows[3], r32 = rows[5], r2048 = rows[11];
      tx(ctx, 'B=1 (GEMV)', P.X(r1.intensity) + 10, P.Y(r1.gflops_med) - 12, { size: 11, color: K.comm, align: 'left' });
      tx(ctx, 'B=8..32 ramp', P.X(r8.intensity) - 6, P.Y(r32.gflops_med) - 16, { size: 11.5, color: K.comm, align: 'left', bold: true });
      if (nVis >= 12) {
        tx(ctx, 'B=2048', P.X(r2048.intensity), P.Y(r2048.gflops_med) - 18, { size: 11.5, color: K.comp, align: 'center', bold: true });
      }

      // Right-hand measured stats panel
      facts(ctx, 616, 78, 312, [
        ['Host (not TPU)', 'Apple M3 Max arm64', K.axisZ],
        ['Matrix shape', 'fp32 [B,4096]@[4096,4096]', C.GREY_A],
        ['Trials per B', '15 timed (median + IQR)', C.GREY_A],
        ['B=8 wall time', `${fx(rows[3].median_ms, 2)} ms (${fx(rows[3].gflops_med, 0)} GF/s)`, K.comm],
        ['B=16 wall time', `${fx(rows[4].median_ms, 2)} ms (${fx(rows[4].gflops_med, 0)} GF/s)`, K.comm],
        ['B=32 wall time', `${fx(rows[5].median_ms, 2)} ms (${fx(rows[5].gflops_med, 0)} GF/s)`, K.comm],
        ['B=2048 peak', `${fx(r2048.median_ms, 2)} ms (${fx(r2048.gflops_med, 0)} GF/s)`, K.comp],
        ['B=1 -> 2048 gain', `${fx(M3.speedup_b1_to_b2048, 1)}x throughput`, K.hi],
      ], { title: 'Measured M3 Max BLAS roofline', h: 244, lh: 24 });

      fade(ctx, G(p, 3), () => {
        panel(ctx, 616, 338, 312, 92, { color: K.hi, title: 'Why B=8, 16, 32 take equal time', titleColor: K.hi, fill: K.hi, fillAlpha: 0.06 });
        tx(ctx, 'Each pass over the 64 MiB of weights costs', 772, 378, { size: 12, color: C.WHITE });
        tx(ctx, '~1.5 ms (45 GB/s; B=1 reaches 74 GB/s):', 772, 398, { size: 12, color: C.WHITE });
        tx(ctx, '4× more FLOPs for almost zero extra time.', 772, 418, { size: 12, color: K.hi, bold: true });
      });

      tx(ctx, 'Local Apple M3 Max NumPy BLAS check (data/ch01-checks-2026-12-20.txt); TPU figures are analytical.', 480, 498, {
        size: 12, color: C.GREY_B,
      });
    }, { st: 0 });

    s.step('Measured on Apple M3 Max (arm64, NumPy Accelerate BLAS, 15 trials per B): from B = 8 to B = 32, multiplying a 64 MiB fp32 weight matrix climbs a <span class="c-bad">roofline-shaped ramp</span> from 178.8 to 698.6 GFLOPs/s.', t => { t.mark(); });
    s.step('Fitting the B = 8..32 slope (an effective <span class="c-r">44.8 GB/s</span>) and peak throughput (<span class="c-n">2,633.8 GFLOPs/s</span>) gives an empirical ridge near 58.8 FLOPs/byte for fp32 on this CPU.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Revealing B = 64 through B = 2048 completes the roofline knee: throughput transitions smoothly from the linear ramp into a <span class="c-n">compute-bound plateau</span> above 2,186 GFLOPs/s, a 71.0× jump over B = 1.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('B = 8, 16 and 32 finish in nearly the same time (1.50 to 1.54 ms), so each pass over the weights has a fixed cost. That cost is not the memory limit: B = 1 reads the same matrix at 74 GB/s.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  sceneScaling();
  sceneBounds();
  sceneDotIntensity();
  sceneRooflineFig2();
  sceneMatmulAI();
  sceneHwCompare();
  sceneNetRoofline();
  sceneQuantRoofline();
  sceneM3Measured();
  Companion.applyOnly();
})();
