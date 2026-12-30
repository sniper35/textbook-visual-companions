/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 8 animated scenes.
 * Nine real-figure animated scenes (47 steps total) covering tiles 50 to 54:
 *   1. #s-fp-bits          : Bit-field anatomy of FP32, FP16, BF16, FP8 E4M3FN, and FP8 E5M2
 *   2. #s-range-ulp        : Dynamic range log-axis spans and [1, 2] representable ULP resolution
 *   3. #s-swamping-master  : BF16 weight-update swamping vs FP32 master weights (with code)
 *   4. #s-loss-scaling     : FP16 gradient underflow, dynamic loss scaling S=1024, and BF16 immunity
 *   5. #s-fp8-divergence   : H100 2x FP8 throughput, stability gap, and DeepSeek-V3 Linear dataflow
 *   6. #s-fp8-tiling       : Delayed/per-tensor vs DeepSeek-V3 1x128 & 128x128 tile scaling (with code)
 *   7. #s-wgmma-drift      : Hopper WGMMA 13-bit mantissa drift vs N_C=128 FP32 promotion
 *   8. #s-fp8-memory       : Static bytes/param across all 6 playbook mixed-precision recipes
 *   9. #s-llama3-4d        : Llama-3 4D parallelism mesh [TP, CP, PP, DP] (16-GPU Fig 5 -> 16,384 H100s)
 * Requires engine/scene.js, assets/fig.js, and assets/ch08-data.js (window.CH08).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig;
  const K = F.K;
  const D = window.CH08;
  if (!D) return;

  function drawClipped(ctx, P, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  /* ================================================================
   * Scene 1 (#s-fp-bits): Floating-Point Bit Anatomy (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-fp-bits');
    F.title(s, 'Floating-point bit layouts: trading mantissa precision for exponent range');
    const n = F.note(s, 'Every IEEE-754 and OCP binary float packs a sign bit, a biased exponent, and a fractional mantissa.');

    const rows = [
      { key: 'FP32', label: 'FP32', bits: 32, e: 8, m: 23, bias: 127, maxStr: '3.40 × 10^{38}', epsStr: '2^{-23}', note: 'Default PyTorch precision' },
      { key: 'FP16', label: 'FP16', bits: 16, e: 5, m: 10, bias: 15, maxStr: '65,504', epsStr: '2^{-10}', note: 'Higher precision, narrow range' },
      { key: 'BF16', label: 'BF16', bits: 16, e: 8, m: 7, bias: 127, maxStr: '3.39 × 10^{38}', epsStr: '2^{-7}', note: 'FP32 range, truncated mantissa' },
      { key: 'E4M3', label: 'FP8 E4M3FN', bits: 8, e: 4, m: 3, bias: 7, maxStr: '448 (no Inf)', epsStr: '2^{-3}', note: 'Activations & weights (OCP FN)' },
      { key: 'E5M2', label: 'FP8 E5M2', bits: 8, e: 5, m: 2, bias: 15, maxStr: '57,344', epsStr: '2^{-2}', note: 'Gradients in hybrid recipes' },
    ];

    const L = F.layer(s, (ctx, p) => {
      const show16 = F.R(p, 0, 1);
      const showBf = F.R(p, 1, 2);
      const showFp8 = F.R(p, 2, 3);
      const showFn = F.R(p, 3, 4);

      const x0 = 148;
      const bitW = 16.5; // 32 * 16.5 = 528 px -> x = 148..676
      const rowH = 38;
      const rowGap = 20;
      const y0 = 76;

      // Legend header
      const lx = 148;
      F.box(ctx, lx, 44, 86, 20, 'Sign (1)', K.oom, { size: 11, fillAlpha: 0.28, radius: 4 });
      F.box(ctx, lx + 96, 44, 152, 20, 'Exponent (range)', K.fwd, { size: 11, fillAlpha: 0.28, radius: 4 });
      F.box(ctx, lx + 258, 44, 174, 20, 'Mantissa (precision)', K.act, { size: 11, fillAlpha: 0.28, radius: 4 });
      F.tx(ctx, 'Value = (-1)^{s} × (1 + m/2^{M}) × 2^{E - bias}', 790, 54, { size: 12, color: K.hi, font: 'math' });

      rows.forEach((r, idx) => {
        let alpha = 1;
        if (idx === 1) alpha = 0.25 + 0.75 * show16;
        if (idx === 2) alpha = 0.25 + 0.75 * showBf;
        if (idx >= 3) alpha = 0.22 + 0.78 * showFp8;

        const ry = y0 + idx * (rowH + rowGap);
        F.fade(ctx, alpha, () => {
          const isFocus = (idx === 0 && p.st < 0.5)
            || (idx === 1 && p.st >= 0.5 && p.st < 1.5)
            || (idx === 2 && p.st >= 1.5 && p.st < 2.5)
            || (idx >= 3 && p.st >= 2.5);

          F.tx(ctx, r.label, x0 - 14, ry + rowH / 2 - 4, {
            size: 13, color: isFocus ? K.hi : C.WHITE, align: 'right', bold: true,
          });
          F.tx(ctx, `${r.bits} bits`, x0 - 14, ry + rowH / 2 + 11, {
            size: 11, color: C.GREY_B, align: 'right', font: 'mono',
          });

          // Sign, Exponent, Mantissa proportional blocks with bit-cell dividers
          const wS = bitW;
          const wE = r.e * bitW;
          const wM = r.m * bitW;

          F.box(ctx, x0, ry, wS, rowH, 'S', K.oom, { size: 11.5, fillAlpha: 0.30, radius: 3 });
          F.box(ctx, x0 + wS + 2, ry, wE - 2, rowH, `${r.e} exp`, K.fwd, {
            size: 11.5, fillAlpha: 0.28, radius: 3, sub: `bias ${r.bias}`, subSize: 9.5,
          });
          F.box(ctx, x0 + wS + wE + 2, ry, Math.max(wM - 2, 28), rowH,
            r.m >= 7 ? `${r.m} mantissa` : `${r.m}m`, K.act, {
              size: r.m >= 7 ? 11.5 : 10.5, fillAlpha: 0.26, radius: 3,
              sub: r.m >= 7 ? `eps = ${r.epsStr}` : null, subFont: 'math', subSize: 9.5,
            });

          // Right summary column (clean alignment at x = 696..938)
          const rx = 696;
          F.tx(ctx, `max ${r.maxStr}`, rx, ry + 12, { size: 12, color: C.WHITE, align: 'left', font: 'math' });
          F.tx(ctx, `eps ${r.epsStr} · ${r.note}`, rx, ry + 28, { size: 11, color: C.GREY_B, align: 'left', font: 'math' });
        });
      });

      // Step 2: BF16 exact top-16-bit slice bracket under FP32
      if (showBf > 0.15 && showFp8 < 0.7) {
        F.fade(ctx, showBf * (1 - 0.7 * showFp8), () => {
          const xEnd = x0 + 16 * bitW;
          F.seg(ctx, xEnd, y0 + rowH + 2, xEnd, y0 + 2 * (rowH + rowGap) - 2, K.hi, { width: 1.8, dash: [4, 3] });
          F.box(ctx, xEnd + 10, y0 + rowH + rowGap + 56, 260, 26,
            'BF16 = upper 16 bits of FP32 (same 8 exp bits)', K.hi, { size: 11, fillAlpha: 0.20, radius: 4 });
        });
      }

      // Step 4: OCP E4M3FN special-encoding callout panel on right-bottom
      if (showFn > 0.05) {
        F.fade(ctx, showFn, () => {
          F.panel(ctx, 148, 370, 774, 92, {
            title: 'Why FP8 E4M3FN reaches 448 instead of 240: trading Infinity for an extra finite binade',
            titleColor: K.hi, color: K.hi, fill: K.hi, fillAlpha: 0.07,
          });
          F.box(ctx, 166, 404, 178, 42, '0 · 1111 · 110', K.ok, {
            size: 12, font: 'mono', fillAlpha: 0.25, sub: '(1 + 6/8) × 2^{8} = 448', subFont: 'math', subSize: 11,
          });
          F.box(ctx, 360, 404, 160, 42, '0 · 1111 · 111', K.oom, {
            size: 12, font: 'mono', fillAlpha: 0.25, sub: 'Only NaN (no Inf)', subSize: 10.5,
          });
          F.box(ctx, 538, 404, 178, 42, 'E5M2: 0 · 11110 · 11', K.fwd, {
            size: 11.5, font: 'mono', fillAlpha: 0.24, sub: '(1 + 3/4) × 2^{15} = 57,344', subFont: 'math', subSize: 11,
          });
          F.box(ctx, 732, 404, 174, 42, 'E5M2: 0 · 11111 · 00', K.comm, {
            size: 11.5, font: 'mono', fillAlpha: 0.22, sub: 'Standard IEEE +Inf', subSize: 10.5,
          });
        });
      }
    }, { st: 0 });

    s.step(
      'FP32 allocates 1 sign bit, 8 exponent bits (bias 127), and 23 mantissa bits, giving both wide dynamic range (3.40 × 10^38) and fine relative precision (eps = 2^-23).',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Halving storage to FP16 cuts the exponent to 5 bits (bias 15) and mantissa to 10 bits; maximum magnitude collapses to 65,504 while minimum positive normal rises to 6.10 × 10^-5.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'FP16 keeps 10 mantissa bits (eps = 2^-10) at the cost of a narrow 5-bit exponent that easily overflows or underflows.');
      }
    );
    s.step(
      'BF16 (Google Brain float) keeps all 8 exponent bits of FP32 and truncates the mantissa to 7 bits, matching FP32 range (3.39 × 10^38) with 8x coarser spacing than FP16.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'BF16 is literally the top 16 bits of FP32: casting is trivial and dynamic range stays 10^-38 to 10^38.');
      }
    );
    s.step(
      'At 8 bits there are two formats: E4M3FN (4 exp, 3 mantissa), usual for activations and weights, and E5M2 (5 exp, 2 mantissa), used for gradients in hybrid recipes. DeepSeek-V3 uses E4M3 for both.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'E4M3FN prioritizes precision (3 mantissa bits) for forward weights and activations; E5M2 matches FP16 range for gradients.');
      }
    );
    s.step(
      'OCP FP8 E4M3FN drops Infinity encodings so exponent E = 15 with mantissa 0..6 stays finite up to 448, leaving only S.1111.111 as NaN; E5M2 keeps standard IEEE Inf and reaches 57,344.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'Sacrificing Infinity in E4M3FN nearly doubles its ceiling from 240 to 448, expanding usable headroom for Tensor Core GEMMs.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 2 (#s-range-ulp): Dynamic Range & [1, 2] Resolution (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-range-ulp');
    F.title(s, 'Dynamic range spans (log_{10}) and representable values on [1, 2]');
    const n = F.note(s, 'Exponent bits set how many orders of magnitude a format spans; mantissa bits set how densely values pack inside each binade.');

    const fmts = [
      { key: 'FP32', label: 'FP32', col: K.fwd },
      { key: 'BF16', label: 'BF16', col: K.opt },
      { key: 'FP16', label: 'FP16', col: K.tp },
      { key: 'E5M2', label: 'E5M2', col: K.act },
      { key: 'E4M3', label: 'E4M3FN', col: K.grad },
    ];

    const L = F.layer(s, (ctx, p) => {
      const showSub = F.R(p, 0, 1);
      const showTicks = F.R(p, 1, 2);
      const showFp8Zoom = F.R(p, 2, 3);
      const showEps = F.R(p, 3, 4);

      // TOP PANEL: Log10 dynamic range chart (-46 to +40)
      const rx = 122, ry = 66, rw = 776, rh = 148;
      F.panel(ctx, rx - 14, ry - 14, rw + 28, rh + 42, { color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.65 });
      const Xlog = v => rx + ((v - (-46)) / (40 - (-46))) * rw;

      [-40, -30, -20, -10, 0, 10, 20, 30, 40].forEach(ev => {
        const xx = Xlog(ev);
        F.seg(ctx, xx, ry + 7, xx, ry + rh, ev === 0 ? C.GREY_B : '#1e2230', { width: ev === 0 ? 1.3 : 1 });
        F.tx(ctx, `10^{${ev}}`, xx, ry + rh + 14, { size: 11, color: C.GREY_C, font: 'math' });
      });

      fmts.forEach((f, idx) => {
        const meta = D.formats[f.key];
        const yy = ry + 14 + idx * 27;
        F.tx(ctx, f.label, rx - 22, yy + 6, { size: 12, color: f.col, align: 'right', bold: true });

        // Normal range bar
        const x1 = Xlog(meta.log10_min_normal);
        const x2 = Xlog(meta.log10_max);
        ctx.save();
        ctx.fillStyle = f.col;
        ctx.globalAlpha = 0.85;
        ctx.fillRect(x1, yy, Math.max(4, x2 - x1), 12);
        ctx.restore();

        // Subnormal tail extension
        if (showSub > 0.05) {
          const xs = Xlog(meta.log10_min_subnormal);
          F.fade(ctx, showSub, () => {
            ctx.save();
            ctx.fillStyle = f.col;
            ctx.globalAlpha = 0.32;
            ctx.fillRect(xs, yy + 2, Math.max(1, x1 - xs), 8);
            ctx.strokeStyle = f.col;
            ctx.lineWidth = 1;
            ctx.setLineDash([2, 2]);
            ctx.strokeRect(xs, yy + 2, Math.max(1, x1 - xs), 8);
            ctx.restore();
          });
        }
      });

      if (showSub > 0.3) {
        F.fade(ctx, showSub, () => {
          F.tx(ctx, 'Solid = normal numbers · Dashed tail = subnormals (gradual underflow)', rx + rw / 2, ry - 4, {
            size: 11, color: C.GREY_B,
          });
        });
      }

      // BOTTOM PANEL: Representable values on [1, 2] (linear axis 1.0 to 2.0)
      const bx = 122, by = 266, bw = 640, bh = 186;
      F.fade(ctx, 0.3 + 0.7 * showTicks, () => {
        F.panel(ctx, bx - 14, by - 22, bw + 178, bh + 38, {
          title: 'Representable values strictly inside [1, 2] (spacing = machine epsilon)',
          titleColor: C.GREY_A, titleSize: 12.5, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.65,
        });
        const Xlin = v => bx + (v - 1.0) * bw;

        [1.0, 1.25, 1.5, 1.75, 2.0].forEach(tv => {
          const xx = Xlin(tv);
          F.seg(ctx, xx, by + 6, xx, by + bh - 12, '#1e2230', { width: 1 });
          F.tx(ctx, tv.toFixed(2), xx, by + bh + 4, { size: 11.5, color: C.GREY_C, font: 'mono' });
        });

        fmts.forEach((f, idx) => {
          const meta = D.formats[f.key];
          const yy = by + 22 + idx * 31;
          const dimRow = showFp8Zoom > 0.3 && idx < 3 ? (1 - 0.55 * showFp8Zoom) : 1;
          F.fade(ctx, dimRow, () => {
            F.tx(ctx, f.label, bx - 22, yy + 7, { size: 12, color: f.col, align: 'right', bold: true });

            if (f.key === 'FP32') {
              // 8,388,608 values: continuous solid band
              ctx.save();
              ctx.fillStyle = f.col;
              ctx.globalAlpha *= 0.72;
              ctx.fillRect(bx, yy, bw, 14);
              ctx.restore();
              F.tx(ctx, '8,388,607 interior points (eps = 1.19 × 10^{-7})', bx + bw / 2, yy + 7, {
                size: 11, color: '#05080f', bold: true, font: 'math',
              });
            } else if (f.key === 'FP16') {
              // 1,023 interior points: all 1,024 intervals, 0.625 px each, 8 to one interval of BF16
              ctx.save();
              ctx.strokeStyle = f.col;
              ctx.lineWidth = 0.35;
              for (let i = 0; i <= 1024; i++) {
                const xx = Xlin(1.0 + i / 1024.0);
                ctx.beginPath(); ctx.moveTo(xx, yy); ctx.lineTo(xx, yy + 14); ctx.stroke();
              }
              ctx.restore();
            } else if (f.key === 'BF16') {
              // 127 interior points: exact 128 spacing ticks
              ctx.save();
              ctx.strokeStyle = f.col;
              ctx.lineWidth = 1.2;
              for (let i = 0; i <= 128; i++) {
                const xx = Xlin(1.0 + i / 128.0);
                ctx.beginPath(); ctx.moveTo(xx, yy); ctx.lineTo(xx, yy + 14); ctx.stroke();
              }
              ctx.restore();
            } else {
              // Exact FP8 ticks on [1, 2]
              const step = meta.eps;
              const nSteps = Math.round(1.0 / step);
              F.seg(ctx, bx, yy + 7, bx + bw, yy + 7, '#272c3a', { width: 1.5 });
              for (let i = 0; i <= nSteps; i++) {
                const val = 1.0 + i * step;
                const xx = Xlin(val);
                const interior = i > 0 && i < nSteps;
                F.seg(ctx, xx, yy - 1, xx, yy + 15, f.col, { width: interior ? 2.8 : 1.8 });
                if (showFp8Zoom > 0.3 && interior && f.key === 'E4M3') {
                  F.tx(ctx, val.toFixed(3).replace(/0+$/, ''), xx, yy - 7, { size: 9.5, color: f.col, font: 'mono' });
                }
                if (showFp8Zoom > 0.3 && interior && f.key === 'E5M2') {
                  F.tx(ctx, val.toFixed(2), xx, yy - 7, { size: 10, color: f.col, font: 'mono' });
                }
              }
            }

            // Right-edge count badge (cleanly inside x = 774..928)
            const badge = showEps > 0.3
              ? `eps = ${f.key === 'FP32' ? '1.19e-7' : meta.eps}`
              : `${meta.open_1_2_count.toLocaleString()} in (1, 2)`;
            F.tx(ctx, badge, bx + bw + 12, yy + 7, { size: 10.5, color: C.GREY_A, align: 'left', font: 'mono' });
          });
        });
      });
    }, { st: 0 });

    s.step(
      'On a log10 dynamic-range axis, FP32 and BF16 both span nearly 77 normal orders of magnitude (10^-38 to 10^38), while FP16 and E5M2 collapse to 9 orders and E4M3FN to 4.5 orders.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Subnormal numbers extend the lower floor gradually down to 1.40 × 10^-45 (FP32), 5.96 × 10^-8 (FP16), and 1.95 × 10^-3 (E4M3FN), sacrificing precision bit by bit before hitting zero.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'Subnormal tails soften underflow, yet every step below min_normal drops one bit of mantissa precision.');
      }
    );
    s.step(
      'Plotting exact representable values on [1, 2] exposes the cost of BF16 range: FP16 packs 1,023 interior numbers between 1 and 2, whereas BF16 packs only 127 (8x sparser).',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Range is never free: BF16 keeps FP32 exponent width by dropping 3 mantissa bits compared to FP16.');
      }
    );
    s.step(
      'In FP8, resolution becomes starkly discrete: E4M3FN holds just 7 interior values in (1, 2) spaced by 0.125, and E5M2 holds only 3 interior values (1.25, 1.50, 1.75) spaced by 0.25.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Between 1 and 2, E4M3FN has 7 interior rungs (step 0.125) and E5M2 has only 3 (step 0.25).');
      }
    );
    s.step(
      'Machine epsilon eps = 2^-m measures the gap from 1.0 to the next representable value: 1.19 × 10^-7 (FP32), 9.77 × 10^-4 (FP16), 7.81 × 10^-3 (BF16), 0.125 (E4M3), and 0.25 (E5M2).',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'Any weight update smaller than half a ULP leaves the weight unchanged, forcing mixed precision to keep FP32 master copies.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 3 (#s-swamping-master): Swamping & FP32 Master Weights (6 steps, with code)
   * ================================================================ */
  (function () {
    const code = {
      title: 'Mixed-Precision Step (PyTorch)',
      lang: 'py',
      lines: [
        ['1', 'w_bf16 = w_master.to(bfloat16)'],
        ['2', 'g_bf16 = backward(w_bf16)  # 0.75'],
        ['3', 'delta = lr * g_bf16        # 0.003'],
        ['4', '# Pure BF16: 1.25 - 0.003 -> 1.25'],
        ['5', 'w_master -= lr * g_bf16.float()'],
        ['6', 'w_bf16 = w_master.to(bfloat16)'],
      ],
      vars: { w_master: K.param, w_bf16: K.act, g_bf16: K.grad, delta: K.hi },
    };

    const s = new Scene('#s-swamping-master', { code });
    F.title(s, 'Why BF16 still needs FP32 master weights: half-ULP swamping');
    const n = F.note(s, 'At w = 1.25, adjacent BF16 values sit 0.0078125 apart; any update smaller than 0.00390625 rounds back to 1.25.');

    const qd = D.swamping.quadratic;

    const L = F.layer(s, (ctx, p) => {
      const showDelta = F.R(p, 0, 1);
      const showPureSnap = F.R(p, 1, 2);
      const showMasterAcc = F.R(p, 2, 3);
      const showCurve = F.R(p, 3, 4);
      const showEnd = F.R(p, 4, 5);

      // TOP: Zoomed BF16 ULP number line around w = 1.25 (full 960 canvas width)
      const rx = 68, ry = 82, rw = 824;
      F.panel(ctx, rx - 18, ry - 26, rw + 36, 128, {
        title: 'Zoomed BF16 ULP grid around w = 1.25 (ulp = 2^{-7} = 0.0078125)',
        titleColor: C.GREY_A, titleSize: 12.5, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.7,
      });

      const ulp = 1 / 128; // 0.0078125
      const wMin = 1.25 - 2.3 * ulp;
      const wMax = 1.25 + 0.7 * ulp;
      const Xw = v => rx + ((v - wMin) / (wMax - wMin)) * rw;

      const lineY = ry + 48;
      F.seg(ctx, rx, lineY, rx + rw, lineY, C.GREY_B, { width: 1.6 });

      // BF16 discrete rungs
      [1.25 - 2 * ulp, 1.25 - ulp, 1.25].forEach((val, i) => {
        const xx = Xw(val);
        F.seg(ctx, xx, lineY - 14, xx, lineY + 14, K.act, { width: 2.5 });
        F.tx(ctx, val.toFixed(6), xx, lineY + 28, { size: 10.5, color: K.act, font: 'mono' });
        if (i === 2) F.tx(ctx, 'w_{0} = 1.25', xx, lineY - 22, { size: 11, color: C.WHITE, font: 'math', bold: true });
      });

      // Half-ULP capture boundary (1.25 - 0.00390625)
      const xHalf = Xw(1.25 - 0.5 * ulp);
      F.seg(ctx, xHalf, lineY - 26, xHalf, lineY + 18, K.oom, { width: 1.6, dash: [4, 3] });
      F.tx(ctx, 'half-ULP cutoff', xHalf, lineY - 34, { size: 10.5, color: K.oom, bold: true });

      // Swamping zone shading
      ctx.save();
      ctx.fillStyle = K.oom;
      ctx.globalAlpha = 0.14;
      ctx.fillRect(xHalf, lineY - 12, Xw(1.25) - xHalf, 24);
      ctx.restore();

      // Step 1-2: Pure BF16 update arrow lands at 1.2470 (inside capture zone) and snaps back!
      const xStep1 = Xw(1.25 - 0.003);
      F.fade(ctx, showDelta, () => {
        F.dot(ctx, xStep1, lineY, K.grad, 4.5);
        F.bow(ctx, Xw(1.25), lineY - 8, xStep1, lineY - 8, K.grad, { bend: -16, u: showDelta, width: 2, head: 7 });
        F.tx(ctx, '-0.003', (Xw(1.25) + xStep1) / 2, lineY - 24, { size: 10.5, color: K.grad, font: 'mono' });
      });

      if (showPureSnap > 0.1) {
        F.fade(ctx, showPureSnap, () => {
          F.bow(ctx, xStep1, lineY + 8, Xw(1.25) - 2, lineY + 8, K.oom, {
            bend: 18, u: showPureSnap, width: 2, head: 7, dash: [3, 2],
          });
          F.tx(ctx, 'rounds back to 1.25', (Xw(1.25) + xStep1) / 2, lineY + 42, { size: 10.5, color: K.oom, bold: true });
        });
      }

      // Step 2-3: FP32 master accumulates two updates -> crosses half-ULP -> BF16 copy steps cleanly!
      if (showMasterAcc > 0.1) {
        F.fade(ctx, showMasterAcc, () => {
          const xStep2 = Xw(1.25 - 0.006);
          F.dot(ctx, xStep2, lineY, K.param, 5);
          F.bow(ctx, xStep1, lineY - 6, xStep2, lineY - 6, K.param, { bend: -16, u: showMasterAcc, width: 2.2, head: 7 });
          F.tx(ctx, 'step 2: 1.244 (FP32)', xStep2 + 12, lineY - 26, { size: 10.5, color: K.param, align: 'right', bold: true });
          const xNextRung = Xw(1.25 - ulp);
          F.bow(ctx, xStep2, lineY + 7, xNextRung + 2, lineY + 7, K.ok, { bend: 14, u: showMasterAcc, width: 2, head: 7 });
          F.tx(ctx, 'BF16 steps down', xNextRung + 28, lineY + 42, { size: 10.5, color: K.ok, bold: true });
        });
      }

      // BOTTOM-LEFT: Measured 250-step PyTorch loss trajectory from CH08.swamping.quadratic
      const P = F.axes({
        x: 92, y: 236, w: 510, h: 196,
        xr: [0, 250], yr: [0, 0.34],
        xt: [0, 50, 100, 150, 200, 250],
        yt: [0, 0.1, 0.2, 0.3],
        fy: v => v.toFixed(1),
        xlab: 'SGD step (w0 = 1.25, target = 0.50, lr = 0.004)',
        ylab: 'Quadratic loss L(w)',
        ylabDx: 44,
      });
      F.fade(ctx, 0.25 + 0.75 * showCurve, () => {
        P.draw(ctx);
        const ptsPure = qd.steps.map((st, i) => [st, qd.pure_bf16_loss[i]]);
        const ptsMaster = qd.steps.map((st, i) => [st, qd.master_fp32_loss[i]]);
        const ptsFp32 = qd.steps.map((st, i) => [st, qd.fp32_loss[i]]);
        const uLine = showCurve;

        drawClipped(ctx, P, () => {
          F.polyline(ctx, P, ptsPure, K.oom, { u: uLine, width: 2.6 });
          F.polyline(ctx, P, ptsFp32, C.GREY_B, { u: uLine, width: 1.8, dash: [5, 4] });
          F.polyline(ctx, P, ptsMaster, K.ok, { u: uLine, width: 2.6 });
        });

        if (uLine > 0.6) {
          F.tx(ctx, 'Pure BF16: frozen at 0.281', P.X(170), P.Y(0.26), { size: 11.5, color: K.oom, bold: true });
          F.tx(ctx, 'BF16 + FP32 master: 0.037', P.X(188), P.Y(0.125), { size: 11.5, color: K.ok, bold: true });
          F.tx(ctx, 'Full FP32 (dashed)', P.X(165), P.Y(0.036), { size: 10.5, color: C.GREY_B });
        }
      });

      // BOTTOM-RIGHT: Verified swamping & memory facts panel (x = 636..910)
      const fItems = [
        ['BF16 ulp(1.25)', '0.007813', K.act],
        ['Half-ULP cut', '0.003906', K.oom],
        ['Step lr · g', '0.003000', K.grad],
        ['Pure BF16 L', `${qd.final_pure_loss.toFixed(5)}`, K.oom],
        ['Master FP32 L', `${qd.final_master_loss.toFixed(5)}`, K.ok],
        ['Static bytes', showEnd > 0.3 ? '16 B / param' : '4 B master', K.opt],
      ];
      F.facts(ctx, 636, 236, 274, fItems, { title: 'Measured (PyTorch CPU)', size: 11.5, lh: 26 });
    }, { st: 0 });

    s.step(
      'Start with w_0 = 1.25 in BF16 (binade [1, 2), ULP = 2^-7 = 0.0078125). Casting w_master to BF16 gives an exact copy for fast forward/backward compute.',
      { hl: ['1'], tok: ['w_master', 'w_bf16'], watch: { w_master: '1.250000', w_bf16: '1.250000', step: '0' }, trace: 'ulp<sub>bf16</sub>(1.25) = 2<sup>−7</sup> = 0.0078125' },
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Compute gradient g = w - 0.5 = 0.75 at learning rate lr = 0.004; the step delta = 0.0030 is smaller than half a BF16 ULP (0.00390625).',
      { hl: ['2', '3'], tok: ['g_bf16', 'delta'], watch: { w_bf16: '1.250000', g_bf16: '0.750', delta: '0.0030' }, trace: 'delta = 0.004 × 0.75 = 0.0030 &lt; 0.003906' },
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'A step of 0.0030 lands closer to 1.250000 than to the next BF16 rung 1.242188.');
      }
    );
    s.step(
      'Without an FP32 master copy, pure BF16 addition rounds 1.25 - 0.003 = 1.247 straight back to 1.250000: the weight update is completely swamped.',
      { hl: ['4'], tok: ['w_bf16', 'delta'], watch: { w_bf16: '1.250000 (stuck)', delta: 'swamped' }, trace: 'bf16(1.25 − 0.003) = <b>1.250000</b> (0 movement)' },
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Pure BF16 training stalls permanently: every iteration repeats the exact same gradient and rounds back to 1.25.');
      }
    );
    s.step(
      'Applying the update to w_master in FP32 preserves the 0.0030 movement; after two steps w_master reaches 1.244, crosses the half-ULP boundary, and the BF16 copy cleanly steps down.',
      { hl: ['5', '6'], tok: ['w_master', 'w_bf16'], watch: { w_master: '1.244012', w_bf16: '1.242188', step: '2' }, trace: 'w<sub>master</sub> = 1.2440 &lt; 1.2461 → bf16 = <b>1.242188</b>' },
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'FP32 master weights accumulate tiny steps faithfully until they cross a BF16 rung and move the active compute weight.');
      }
    );
    s.step(
      'Across 250 real PyTorch SGD steps (CH08), pure BF16 loss remains flat at 0.28125 while BF16 compute with FP32 master weights tracks full FP32 down to 0.03738.',
      { hl: ['5', '6'], tok: ['w_master'], watch: { pure_loss: '0.28125', master_loss: '0.03738', fp32_loss: '0.03791' }, trace: '250 steps: pure BF16 frozen, FP32 master matches exact decay' },
      t => {
        t.to(L, { st: 4 }, { dur: 0.9 });
        F.say(t, n, 'Notice that BF16 actually suffers 8x worse swamping than FP16 because its mantissa is 7 bits instead of 10.');
      }
    );
    s.step(
      'Keeping weights and gradients in 16-bit while holding master weights and Adam moments in FP32 yields the classic 2 + 2 + 4 + 8 = 16 bytes/param mixed-precision footprint (20 bytes with FP32 grad accumulation).',
      { hl: ['1', '5'], tok: ['w_master', 'w_bf16'], watch: { static_bytes: '16 B/param', with_acc: '20 B/param' }, trace: '16Ψ = 2Ψ(W) + 2Ψ(G) + 4Ψ(master) + 8Ψ(Adam m, v)' },
      t => {
        t.to(L, { st: 5 }, { dur: 0.7 });
        F.say(t, n, 'Tensor Cores execute fast 16-bit GEMMs with FP32 internal accumulation while FP32 master states safeguard convergence.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 4 (#s-loss-scaling): FP16 Loss Scaling & BF16 Immunity (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-loss-scaling');
    F.title(s, 'FP16 gradient underflow, dynamic loss scaling (S = 1,024), and BF16 immunity');
    const n = F.note(s, 'Synthetic gradients centered at 10^-5.2: most of them sit below FP16’s 6.10 × 10^-5 minimum normal.');

    const ls = D.loss_scaling;

    const L = F.layer(s, (ctx, p) => {
      const shiftU = F.R(p, 0, 1);
      const showFlow = F.R(p, 1, 2);
      const showOvf = F.R(p, 2, 3);
      const showBf16 = F.R(p, 3, 4);

      const P = F.axes({
        x: 78, y: 76, w: 584, h: 254,
        xr: [-9, 5], yr: [0, 42],
        xt: [-9, -7, -5, -3, -1, 1, 3, 5],
        yt: [0, 10, 20, 30, 40],
        fx: v => `10^{${v}}`,
        fy: v => `${v}%`,
        xlab: 'Gradient magnitude |g| (log10 scale, 100,000 samples)',
        ylab: 'Share of gradients (%)',
        ylabDx: 44,
      });

      // Shaded FP16 underflow / subnormal / normal / overflow bands
      const xSub = P.X(Math.log10(ls.fp16_bounds.min_sub));   // -7.22
      const xNorm = P.X(Math.log10(ls.fp16_bounds.min_norm)); // -4.21
      const xMax = P.X(Math.log10(ls.fp16_bounds.max));       // +4.82

      if (showBf16 < 0.6) {
        F.fade(ctx, 1 - 0.75 * showBf16, () => {
          ctx.save();
          // Flush-to-zero zone
          ctx.fillStyle = K.oom; ctx.globalAlpha = 0.16;
          ctx.fillRect(P.x, P.y, xSub - P.x, P.h);
          // Subnormal precision-loss zone
          ctx.fillStyle = K.comm; ctx.globalAlpha = 0.12;
          ctx.fillRect(xSub, P.y, xNorm - xSub, P.h);
          // Safe FP16 normal zone
          ctx.fillStyle = K.ok; ctx.globalAlpha = 0.09;
          ctx.fillRect(xNorm, P.y, xMax - xNorm, P.h);
          // Overflow zone (> 65,504)
          ctx.fillStyle = K.oom; ctx.globalAlpha = 0.22;
          ctx.fillRect(xMax, P.y, P.x + P.w - xMax, P.h);
          ctx.restore();

          F.seg(ctx, xSub, P.y, xSub, P.y + P.h, K.oom, { width: 1.5, dash: [4, 3] });
          F.seg(ctx, xNorm, P.y, xNorm, P.y + P.h, K.comm, { width: 1.5, dash: [4, 3] });
          F.seg(ctx, xMax, P.y, xMax, P.y + P.h, K.oom, { width: 1.8, dash: [5, 3] });

          F.tx(ctx, 'Zero', (P.x + xSub) / 2, P.y + 25, { size: 10.5, color: K.oom, bold: true });
          F.tx(ctx, 'Subnormal', (xSub + xNorm) / 2, P.y + 25, { size: 10.5, color: K.comm, bold: true });
          F.tx(ctx, 'FP16 Normal Window [6.1e-5, 65,504]', (xNorm + xMax) / 2, P.y + 25, { size: 11, color: K.ok, bold: true });
        });
      } else {
        F.fade(ctx, showBf16, () => {
          ctx.save();
          ctx.fillStyle = K.opt; ctx.globalAlpha = 0.14;
          ctx.fillRect(P.x, P.y, P.w, P.h);
          ctx.restore();
          F.tx(ctx, 'BF16 Normal Window spans 10^{-38} to 3.39 × 10^{38} (entire chart)', P.x + P.w / 2, P.y + 26, {
            size: 11.5, color: K.opt, font: 'math', bold: true,
          });
        });
      }

      P.draw(ctx);

      // Draw interpolated histogram bars (S=1 raw -> S=1024 shifted by +3.01 decades, or back to S=1 for BF16)
      const histShift = showBf16 > 0.5 ? 0 : shiftU;
      const edges = ls.hist_edges;
      const bw = (P.X(edges[1]) - P.X(edges[0])) * 0.82;
      drawClipped(ctx, P, () => {
        for (let i = 0; i < ls.hist_raw_pct.length; i++) {
          const v0 = ls.hist_raw_pct[i];
          const v1 = ls.hist_s1024_pct[i];
          const val = F.lerp(v0, v1, histShift);
          if (val < 0.05) continue;
          const bx = P.X(edges[i]) + 3;
          const by = P.Y(val);
          const col = showBf16 > 0.5 ? K.opt : (histShift > 0.5 ? K.ok : K.grad);
          ctx.save();
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.74;
          ctx.fillRect(bx, by, bw, P.Y(0) - by);
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.1;
          ctx.strokeRect(bx, by, bw, P.Y(0) - by);
          ctx.restore();
        }
      });

      // Step 3: Spike overflow marker right past 65,504
      if (showOvf > 0.1 && showBf16 < 0.5) {
        F.fade(ctx, showOvf * (1 - showBf16), () => {
          F.vec(ctx, P.X(2.0), P.Y(25), P.X(4.92), P.Y(25), K.oom, { u: showOvf, width: 2.3, head: 8 });
          F.box(ctx, P.X(0.4), P.Y(36), 196, 34, 'Spike: 100 × 1024 = 102,400', K.oom, {
            size: 10.5, fillAlpha: 0.28, sub: '> 65,504 -> Inf (skip & S /= 2)', subSize: 9.5,
          });
        });
      }

      // Right-hand live facts panel (width 256, x = 684..940)
      const r1 = ls.scale_sweep.find(r => r.scale === 1);
      const r1024 = ls.scale_sweep.find(r => r.scale === 1024);
      const items = showBf16 > 0.5 ? [
        ['Format', 'BF16 (S = 1)', K.opt],
        ['Zeroed', '0.00%', K.ok],
        ['Overflow', '0.00%', K.ok],
        ['Rel err', `${ls.bf16_s1.rel_err_pct}%`, K.ok],
        ['Scaling?', 'Not needed', K.ok],
      ] : shiftU > 0.5 ? [
        ['Loss scale S', showOvf > 0.5 ? '1024 -> 512' : '1,024', K.hi],
        ['FP16 zeroed', `${r1024.zero_pct.toFixed(2)}%`, K.ok],
        ['FP16 normal', `${r1024.normal_pct.toFixed(1)}%`, K.ok],
        ['Overflow', showOvf > 0.5 ? 'Spike -> skip' : '0.000%', showOvf > 0.5 ? K.oom : K.ok],
        ['Unscaled err', `${r1024.rel_err_pct}%`, K.ok],
      ] : [
        ['Loss scale S', '1 (unscaled)', K.grad],
        ['FP16 zeroed', `${r1.zero_pct.toFixed(2)}%`, K.oom],
        ['Subnormal', `${r1.subnorm_pct.toFixed(1)}%`, K.comm],
        ['FP16 normal', `${r1.normal_pct.toFixed(1)}%`, K.grad],
        ['Signal lost', '80.5% sub/0', K.oom],
      ];
      F.facts(ctx, 684, 76, 256, items, { title: 'Synthetic (100k grads)', size: 11.5, lh: 26 });

      // Bottom pipeline strip showing dynamic loss scaling loop
      F.fade(ctx, 0.25 + 0.75 * showFlow, () => {
        const yB = 392;
        F.box(ctx, 52, yB, 142, 46, '1. Scale loss', K.hi, { size: 11.5, fillAlpha: 0.22, sub: 'L_{s} = S · L', subFont: 'math', subSize: 11 });
        F.vec(ctx, 198, yB + 23, 224, yB + 23, C.GREY_B, { width: 1.8 });
        F.box(ctx, 228, yB, 152, 46, '2. FP16 backward', K.grad, { size: 11.5, fillAlpha: 0.22, sub: 'g_{s} = S · g in normal', subFont: 'math', subSize: 10.5 });
        F.vec(ctx, 384, yB + 23, 410, yB + 23, C.GREY_B, { width: 1.8 });
        F.box(ctx, 414, yB, 166, 46, '3. Check Inf/NaN', showOvf > 0.5 ? K.oom : K.ok, {
          size: 11.5, fillAlpha: 0.24, sub: showOvf > 0.5 ? 'Inf -> skip & S /= 2' : 'Finite -> unscale / S', subSize: 10.5,
        });
        F.vec(ctx, 584, yB + 23, 610, yB + 23, C.GREY_B, { width: 1.8 });
        F.box(ctx, 614, yB, 158, 46, '4. Clip & Adam', K.opt, { size: 11.5, fillAlpha: 0.22, sub: 'Update FP32 master', subSize: 10.5 });
        F.vec(ctx, 776, yB + 23, 802, yB + 23, C.GREY_B, { width: 1.8 });
        F.box(ctx, 806, yB, 128, 46, '5. Grow S', K.ok, { size: 11.5, fillAlpha: 0.20, sub: 'Every N clean steps', subSize: 10 });
      });
    }, { st: 0 });

    s.step(
      'On 100,000 synthetic log-normal gradients centered at 10^-5.2, unscaled FP16 (S = 1) loses 2.20% completely to zero and degrades another 78.28% into low-precision subnormals, leaving only 19.52% normal.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Multiplying the loss by S = 1,024 shifts the entire gradient distribution right by +3.01 decades: 95.91% of gradients enter the FP16 normal window with 0.00% underflow and 0.020% error.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.9 });
        F.say(t, n, 'Scaling the loss lifts tiny gradients above 6.10 × 10^-5 during backward without altering the final update direction.');
      }
    );
    s.step(
      'After backward finishes, gradients are cast to FP32 and unscaled by 1/S before gradient clipping and the Adam optimizer step, preserving exact mathematical equivalence.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'Unscaling before clipping keeps gradient norms and Adam moments identical to unscaled FP32 training.');
      }
    );
    s.step(
      'Dynamic loss scaling handles sudden spikes automatically: if a gradient of 100 hits S = 1,024 (102,400 > 65,504), the scaler detects Inf, skips the step, and halves S to 512.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'GradScaler grows S periodically during quiet stretches and halves S immediately whenever any rank sees Inf or NaN.');
      }
    );
    s.step(
      'Switching to BF16 eliminates loss scaling completely: its 8 exponent bits cover down to 1.18 × 10^-38, keeping 100% of the same 100,000 gradients normal at S = 1 with zero tuning.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'BF16 removes GradScaler complexity completely, though FP32 master weights and FP32 GEMM accumulation remain mandatory.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 5 (#s-fp8-divergence): H100 FP8 Throughput & DeepSeek-V3 Dataflow (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-fp8-divergence');
    F.title(s, 'FP8 pretraining: 2× H100 GEMM speed, divergence risk, and DeepSeek-V3 Linear flow');
    const n = F.note(s, 'H100 FP8 Tensor Cores double theoretical GEMM FLOP/s over BF16, yet naive FP8 pretraining diverges rapidly.');

    const L = F.layer(s, (ctx, p) => {
      const showDiv = F.R(p, 0, 1);
      const showFprop = F.R(p, 1, 2);
      const showBwd = F.R(p, 2, 3);
      const showOpt = F.R(p, 3, 4);

      // TOP-LEFT: H100 SXM5 Dense Peak TFLOP/s bar chart
      F.panel(ctx, 40, 60, 310, 152, {
        title: 'H100 SXM5 Dense Tensor Core Peak', titleSize: 12, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.7,
      });
      const bars = [
        { name: 'TF32', val: 495, col: K.fwd },
        { name: 'BF16/FP16', val: 989, col: K.opt },
        { name: 'FP8', val: 1979, col: K.ok },
      ];
      bars.forEach((b, i) => {
        const by = 96 + i * 36;
        const bw = (b.val / 2100) * 160;
        F.tx(ctx, b.name, 114, by + 11, { size: 11.5, color: b.col, align: 'right', bold: true });
        ctx.save();
        ctx.fillStyle = b.col; ctx.globalAlpha = 0.78;
        ctx.fillRect(122, by, bw, 22);
        ctx.restore();
        F.tx(ctx, `${b.val} TF/s`, 122 + bw + 8, by + 11, { size: 11, color: C.WHITE, align: 'left', font: 'mono' });
      });
      F.tx(ctx, '2.00× BF16', 198, 179, { size: 11, color: '#04140a', bold: true });

      // TOP-RIGHT: Schematic reproduction of tile-52 divergent FP8 vs BF16 loss curves
      const P = F.axes({
        x: 422, y: 70, w: 492, h: 106,
        xr: [0, 12], yr: [1, 11],
        xt: [0, 2, 4, 6, 8, 10, 12],
        yt: [2, 6, 10],
        fx: v => v === 0 ? '0' : `${v}k`,
        xlab: 'Training steps (illustrative of tile 52 stability regimes)',
        ylab: 'Loss',
        ylabDx: 32,
      });
      F.fade(ctx, 0.25 + 0.75 * showDiv, () => {
        P.draw(ctx);
        const bf16Pts = [[0, 10.5], [0.5, 4.2], [1.5, 3.0], [3, 2.3], [6, 1.9], [9, 1.78], [12, 1.72]];
        const earlyPts = [[0, 10.5], [0.5, 4.3], [1.2, 3.2], [1.7, 3.8], [2.1, 4.3], [2.5, 4.5]];
        const naivePts = [[0, 10.5], [0.4, 4.9], [0.8, 4.5], [1.3, 5.9], [1.9, 7.6], [2.4, 10.4]];
        const u = showDiv;
        drawClipped(ctx, P, () => {
          F.polyline(ctx, P, bf16Pts, K.opt, { u, width: 2.4 });
          F.polyline(ctx, P, earlyPts, K.tp, { u, width: 2.2 });
          F.polyline(ctx, P, naivePts, K.oom, { u, width: 2.3 });
        });
        F.tx(ctx, 'Naive FP8 diverges', P.X(3.8), P.Y(8.3), { size: 11, color: K.oom, bold: true });
        F.tx(ctx, 'Early FP8 recipe', P.X(4.0), P.Y(4.5), { size: 11, color: K.tp });
        F.tx(ctx, 'BF16 baseline', P.X(9.2), P.Y(3.3), { size: 11, color: K.opt, bold: true });
      });

      // BOTTOM: DeepSeek-V3 Figure 6 Linear Operator FP8 Mixed-Precision Framework (p-52.png)
      F.panel(ctx, 40, 232, 880, 240, {
        title: 'DeepSeek-V3 Linear Operator Mixed-Precision Dataflow (Playbook Tile 52, Figure 6)',
        titleColor: C.WHITE, titleSize: 12.5, color: C.GREY_D, fill: '#0b0e16', fillAlpha: 0.78,
      });

      // Fprop path (top-left of diagram)
      F.fade(ctx, 0.25 + 0.75 * showFprop, () => {
        F.box(ctx, 62, 280, 86, 40, 'Input X', K.act, { size: 11.5, fillAlpha: 0.22, sub: 'BF16', subSize: 10 });
        F.vec(ctx, 150, 300, 206, 300, K.hi, { width: 1.9 });
        F.tx(ctx, 'To FP8', 178, 290, { size: 10, color: K.hi });

        // Fprop GEMM box
        F.box(ctx, 210, 274, 134, 52, 'Fprop GEMM', K.fwd, {
          size: 12, bold: true, fillAlpha: 0.26, sub: 'FP8 × FP8 -> Σ FP32', subSize: 10.5,
        });
        F.vec(ctx, 346, 300, 406, 300, K.act, { width: 1.9 });
        F.tx(ctx, 'To BF16', 376, 290, { size: 10, color: K.act });

        F.box(ctx, 410, 280, 92, 40, 'Output Y', K.act, { size: 11.5, fillAlpha: 0.22, sub: 'BF16', subSize: 10 });
      });

      // Weight box (shared by Fprop and Dgrad)
      F.fade(ctx, 0.25 + 0.75 * showFprop, () => {
        F.box(ctx, 224, 344, 106, 36, 'Weight W', K.param, { size: 11.5, fillAlpha: 0.24, sub: 'FP8 cast', subSize: 10 });
        F.vec(ctx, 277, 342, 277, 328, K.hi, { width: 1.8, head: 6.5 });
      });

      // Dgrad (bottom-left) & Wgrad (top-right)
      F.fade(ctx, 0.2 + 0.8 * showBwd, () => {
        // Dgrad path
        F.box(ctx, 410, 408, 106, 40, 'Output Grad', K.grad, { size: 11, fillAlpha: 0.22, sub: 'dY (BF16)', subSize: 10 });
        F.vec(ctx, 408, 428, 348, 428, K.hi, { width: 1.9 });
        F.tx(ctx, 'To FP8', 378, 418, { size: 10, color: K.hi });

        F.box(ctx, 210, 398, 134, 60, 'Dgrad GEMM', K.grad, {
          size: 12, bold: true, fillAlpha: 0.26, sub: 'FP8 × FP8 -> Σ FP32', subSize: 10.5,
        });
        F.vec(ctx, 277, 382, 277, 396, K.hi, { width: 1.8, head: 6.5 });
        F.vec(ctx, 208, 428, 152, 428, K.grad, { width: 1.9 });
        F.tx(ctx, 'To BF16', 180, 418, { size: 10, color: K.grad });
        F.box(ctx, 62, 408, 86, 40, 'Input Grad', K.grad, { size: 11, fillAlpha: 0.22, sub: 'dX (BF16)', subSize: 10 });

        // Wgrad path (top-right)
        F.box(ctx, 562, 274, 134, 52, 'Wgrad GEMM', K.wgrad, {
          size: 12, bold: true, fillAlpha: 0.26, sub: 'FP8 × FP8 -> Σ FP32', subSize: 10.5,
        });
        // Second factor of Wgrad: Input X, cast to FP8 (Figure 6 runs it over the top of the diagram)
        F.seg(ctx, 105, 279, 105, 264, K.hi, { width: 1.7, dash: [3, 2] });
        F.seg(ctx, 105, 264, 629, 264, K.hi, { width: 1.7, dash: [3, 2] });
        F.vec(ctx, 629, 264, 629, 273, K.hi, { width: 1.7, head: 6 });
        F.tx(ctx, 'X (FP8)', 532, 276, { size: 10, color: K.hi });
        F.bow(ctx, 518, 420, 620, 328, K.hi, { bend: 14, width: 1.7, head: 6.5, dash: [3, 2] });
        F.tx(ctx, 'dY (FP8)', 636, 372, { size: 10, color: K.hi });
        F.vec(ctx, 698, 300, 744, 300, K.wgrad, { width: 1.9 });
        F.box(ctx, 748, 278, 150, 44, 'Weight Grad dW', K.wgrad, { size: 11.5, fillAlpha: 0.24, sub: 'Accumulated FP32', subSize: 10 });
      });

      // Master weights & Optimizer states (bottom-right)
      F.fade(ctx, 0.2 + 0.8 * showOpt, () => {
        F.box(ctx, 576, 398, 130, 52, 'Master Weight', K.param, { size: 11.5, bold: true, fillAlpha: 0.28, sub: 'FP32 (4 B/param)', subSize: 10 });
        F.box(ctx, 756, 398, 142, 52, 'Adam States', K.opt, { size: 11.5, bold: true, fillAlpha: 0.26, sub: 'BF16 + BF16 (4 B)', subSize: 10 });
        F.vec(ctx, 822, 324, 822, 396, K.opt, { width: 1.8 });
        F.vec(ctx, 754, 424, 708, 424, K.param, { width: 1.8 });
        F.bow(ctx, 574, 408, 332, 366, K.hi, { bend: -16, width: 1.7, head: 6.5, dash: [4, 3] });
        F.tx(ctx, 'To FP8', 466, 366, { size: 10, color: K.hi });
      });
    }, { st: 0 });

    s.step(
      'Even after hiding communication behind compute, training hits hardware FLOP limits: NVIDIA H100 SXM5 dense FP8 Tensor Cores reach 1,979 TFLOP/s, about 2.00x (2.001x) BF16 peak (989 TFLOP/s).',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Stability is the bottleneck: as shown on tile 52, naive FP8 pretraining diverges quickly and Nanotron’s early FP8 recipe turns upward after about 1,000 steps while BF16 descends smoothly.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'Lower precision amplifies outlier clipping and accumulation bias, turning small perturbations into loss spikes.');
      }
    );
    s.step(
      'DeepSeek-V3’s FP8 framework keeps inter-layer activations in BF16, casts Input X and Weight W to FP8 right before Fprop GEMM, accumulates in FP32, and writes Output Y back in BF16.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Every heavy Linear GEMM (Fprop, Dgrad, Wgrad) runs in FP8 while non-matmul ops and residual streams stay in BF16/FP32.');
      }
    );
    s.step(
      'In the backward pass, both Dgrad (dY × W) and Wgrad (dY × X) execute as FP8 GEMMs with FP32 accumulation; dX returns to BF16 while dW accumulates directly in FP32.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Keeping dW accumulation in FP32 prevents gradient swamping across micro-batches during gradient accumulation.');
      }
    );
    s.step(
      'Finally, Adam updates FP32 master weights using compact BF16 optimizer states, then casts updated weights to FP8 for the next forward step, yielding 15 bytes/param total.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'Three FP8 GEMMs target the 2x Tensor Core peak; the report measures loss within 0.25% of a BF16 baseline.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 6 (#s-fp8-tiling): Per-Tensor vs DeepSeek-V3 1x128/128x128 (6 steps, with code)
   * ================================================================ */
  (function () {
    const code = {
      title: 'DeepSeek-V3 Tile Quantization',
      lang: 'py',
      lines: [
        ['1', '# Per-tensor (one global amax)'],
        ['2', 's_all = x.abs().amax() / 448.0'],
        ['3', 'q_all = (x / s_all).to(fp8_e4m3)'],
        ['4', '# DeepSeek-V3: 1x128 act tiles'],
        ['5', 'tiles = x.reshape(M, K // 128, 128)'],
        ['6', 's_tile = tiles.abs().amax(-1) / 448'],
        ['7', 'q_tile = (tiles / s_tile[..., None])'],
      ],
      vars: { s_all: K.oom, q_all: K.grad, tiles: K.act, s_tile: K.hi, q_tile: K.ok },
    };

    const s = new Scene('#s-fp8-tiling', { code });
    F.title(s, 'Per-tensor scaling vs DeepSeek-V3 1×128 / 128×128 blockwise FP8');
    const n = F.note(s, 'A stale scale clips sudden spikes, and one huge outlier stretches a per-tensor scale over the whole matrix.');

    const gData = D.fp8_gemm;

    const L = F.layer(s, (ctx, p) => {
      const showPerTensor = F.R(p, 0, 1);
      const showDelayedPlot = F.R(p, 1, 2);
      const showTiles = F.R(p, 2, 3);
      const showWidePlot = F.R(p, 3, 4);
      const showWeightTile = F.R(p, 4, 5);

      // TOP-LEFT: Visual activation matrix X (6 rows x 8 tile columns) showing outlier isolation
      const mx = 52, my = 80, mw = 468, mh = 122;
      F.panel(ctx, mx - 10, my - 30, mw + 20, mh + 48, {
        title: showTiles > 0.4 ? 'X partitioned into 1×128 token-group tiles' : 'Activation matrix X (M × K)',
        titleColor: showTiles > 0.4 ? K.ok : K.act, titleSize: 12, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.7,
      });

      const nRows = 6, nCols = 8;
      const cw = mw / nCols, ch = mh / nRows;
      for (let r = 0; r < nRows; r++) {
        for (let c = 0; c < nCols; c++) {
          const isOutlier = (r === 0 && c === 0) || (r === 2 && c === 5);
          let col = K.act;
          let alpha = 0.26;
          if (isOutlier) {
            col = K.oom; alpha = 0.78;
          } else if (showPerTensor > 0.4 && showTiles < 0.5) {
            col = K.grad; alpha = 0.14;
          } else if (showTiles >= 0.5) {
            col = K.ok; alpha = 0.34;
          }
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha = alpha;
          ctx.fillRect(mx + c * cw + 1, my + r * ch + 1, cw - 2, ch - 2);
          ctx.strokeStyle = showTiles >= 0.5 ? (isOutlier ? K.oom : K.ok) : '#252a38';
          ctx.lineWidth = showTiles >= 0.5 ? 1.4 : 0.8;
          ctx.strokeRect(mx + c * cw + 1, my + r * ch + 1, cw - 2, ch - 2);
          ctx.restore();
          if (isOutlier) {
            F.tx(ctx, showWidePlot > 0.5 ? '500k×' : '25×', mx + c * cw + cw / 2, my + r * ch + ch / 2 + 1, { size: 9.5, color: C.WHITE, bold: true, font: 'mono' });
          }
        }
      }
      F.tx(ctx, showTiles > 0.4 ? '46/48 normal tiles keep full E4M3FN precision' : '1 global scale polluted by 2 outlier tiles',
        mx + mw / 2, my + mh + 10, { size: 11, color: showTiles > 0.4 ? K.ok : K.oom });

      // TOP-RIGHT: Weight matrix W (128x128 blocks)
      const wx = 562, wy = 80, ww = 348, wh = 122;
      F.panel(ctx, wx - 10, wy - 30, ww + 20, wh + 48, {
        title: showWeightTile > 0.3 ? 'Weight W: symmetric 128×128 block scales' : 'Weight matrix W (N × K)',
        titleColor: showWeightTile > 0.3 ? K.hi : K.param, titleSize: 12, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.7,
      });
      const wr = 3, wc = 4;
      const bw2 = ww / wc, bh2 = wh / wr;
      for (let r = 0; r < wr; r++) {
        for (let c = 0; c < wc; c++) {
          ctx.save();
          ctx.fillStyle = K.param; ctx.globalAlpha = showWeightTile > 0.3 ? 0.32 : 0.18;
          ctx.fillRect(wx + c * bw2 + 2, wy + r * bh2 + 2, bw2 - 4, bh2 - 4);
          ctx.strokeStyle = showWeightTile > 0.3 ? K.hi : K.param;
          ctx.lineWidth = showWeightTile > 0.3 ? 1.5 : 0.9;
          ctx.strokeRect(wx + c * bw2 + 2, wy + r * bh2 + 2, bw2 - 4, bh2 - 4);
          ctx.restore();
          if (showWeightTile > 0.3) {
            F.tx(ctx, `s_{${r}${c}}`, wx + c * bw2 + bw2 / 2, wy + r * bh2 + bh2 / 2 + 1, {
              size: 11, color: K.hi, font: 'math',
            });
          }
        }
      }
      F.tx(ctx, showWeightTile > 0.3 ? '1 FP32 scale per 16,384 weights (0.024% overhead)' : 'Symmetric grid matches W and W^{T}',
        wx + ww / 2, wy + wh + 10, { size: 11, color: C.GREY_B, font: 'math' });

      // BOTTOM-LEFT PLOT: Switch smoothly between Regime A (Delayed 1x..50x spike) and Regime B (Wide-range 1x..500k)
      const isWide = showWidePlot > 0.5;
      const P = F.axes({
        x: 92, y: 248, w: 516, h: 186,
        xr: isWide ? [0, 5] : [0, 52],
        yr: [0, 95],
        xt: isWide ? [0, 1, 2, 3, 4, 5] : [1, 10, 25, 50],
        yt: [0, 25, 50, 75],
        fx: isWide
          ? (i => ['1×', '10k×', '50k×', '100k×', '250k×', '500k×'][i] || '')
          : (v => `${v}×`),
        fy: v => `${v}%`,
        xlab: isWide
          ? 'Outlier ratio amax/|x|, points evenly spaced, not to scale (normal rows, 10 seeds)'
          : 'Step-to-step channel spike (delayed vs 1×128, 10 seeds)',
        ylab: 'Relative GEMM error (%)',
        ylabDx: 44,
      });

      F.fade(ctx, 0.3 + 0.7 * showDelayedPlot, () => {
        P.draw(ctx);
        if (!isWide) {
          const ptsDel = gData.delayed_sweep.map(r => [r.spike, r.delayed_mean_pct]);
          const ptsBlk = gData.delayed_sweep.map(r => [r.spike, r.block_mean_pct]);
          drawClipped(ctx, P, () => {
            F.polyline(ctx, P, ptsDel, K.oom, { u: showDelayedPlot, width: 2.6, dots: true });
            F.polyline(ctx, P, ptsBlk, K.ok, { u: showDelayedPlot, width: 2.6, dots: true });
          });
          F.tx(ctx, 'Delayed per-tensor: 84.5% at 50×', P.X(28), P.Y(79), { size: 11, color: K.oom, bold: true });
          F.tx(ctx, 'DeepSeek-V3 1×128: 3.1% (27.6× lower)', P.X(27), P.Y(14), { size: 11, color: K.ok, bold: true });
        } else {
          const ptsTen = gData.wide_sweep.map((r, i) => [i, r.tensor_normal_pct]);
          const ptsBlk = gData.wide_sweep.map((r, i) => [i, r.block_normal_pct]);
          drawClipped(ctx, P, () => {
            F.polyline(ctx, P, ptsTen, K.grad, { width: 2.6, dots: true });
            F.polyline(ctx, P, ptsBlk, K.ok, { width: 2.6, dots: true });
          });
          F.tx(ctx, 'Online per-tensor: 62.3% (72.4% zeroed)', P.X(2.9), P.Y(68), { size: 11, color: K.grad, bold: true });
          F.tx(ctx, 'Blockwise 1×128: flat 3.69% (16.9× lower)', P.X(1.25), P.Y(17), { size: 11, color: K.ok, bold: true });
        }
      });

      // BOTTOM-RIGHT: Paired 10-seed benchmark readout panel
      const d50 = gData.delayed_sweep[gData.delayed_sweep.length - 1];
      const w500 = gData.wide_sweep[gData.wide_sweep.length - 1];
      const fp8Facts = isWide ? [
        ['E4M3 normal', '28,672× span', K.act],
        ['Zero floor', '458,752×', K.oom],
        ['500k× tensor', `${w500.tensor_normal_pct}%`, K.grad],
        ['Zeroed X', `${w500.tensor_zero_pct}%`, K.oom],
        ['1×128 block', `${w500.block_normal_pct}%`, K.ok],
        ['Error gain', `${w500.gain_mean}× lower`, K.hi],
      ] : [
        ['GEMM shape', '128×1024×256', C.WHITE],
        ['25× delayed', '63.64%', K.oom],
        ['50× delayed', `${d50.delayed_mean_pct}%`, K.oom],
        ['50× 1×128', `${d50.block_mean_pct}%`, K.ok],
        ['Error gain', `${d50.gain_mean}× lower`, K.hi],
        ['Scale cost', '0.024% of W', K.opt],
      ];
      F.facts(ctx, 640, 248, 280, fp8Facts, { title: 'Measured FP8 E4M3FN (10 seeds)', size: 11.5, lh: 25 });
    }, { st: 0 });

    s.step(
      'Transformer Engine’s baseline computes one global amax scale per tensor (delayed across steps via an amax history buffer) to avoid an extra HBM read pass.',
      { hl: ['1', '2'], tok: ['s_all'], watch: { regime: 'Per-tensor', scales_X: '1', scales_W: '1' }, trace: 's<sub>all</sub> = amax(|X|) / 448' },
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'When two channels spike in a single step, the scale from the previous step is too small: delayed scaling clips the spike hard at 448 × s_prev.',
      { hl: ['2', '3'], tok: ['s_all', 'q_all'], watch: { spike: '25×', delayed_err: '63.64%', clipped: 'yes' }, trace: 'clip(X / s<sub>prev</sub>, ±448) saturates spikes' },
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'Delayed scaling relies on yesterday’s amax: a sudden 25x spike saturates to 448 and drives 63.6% GEMM error.');
      }
    );
    s.step(
      'Across 10 seeded trials (128×1024 @ 1024×256 in PyTorch float8_e4m3fn), delayed per-tensor error climbs to 84.47% at a 50x spike while online 1×128 blockwise stays at 3.06% (27.64x lower).',
      { hl: ['3'], tok: ['q_all'], watch: { err_50x_del: '84.47%', err_50x_blk: '3.06%', gain: '27.64×' }, trace: '50× spike: 84.47% vs 3.06% = <b>27.64×</b> reduction' },
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'The gain here comes from measuring amax online: one online per-tensor scale also reaches 3.74% at 50x. Tiles matter for far larger outliers.');
      }
    );
    s.step(
      'DeepSeek-V3 reshapes X into 1×128 token-group tiles and computes one FP32 scale per 128 activations; the 2 outlier tiles absorb the spike while 46/48 normal tiles keep full resolution.',
      { hl: ['4', '5', '6', '7'], tok: ['tiles', 's_tile', 'q_tile'], watch: { act_tile: '1×128', normal_tiles: '46 / 48' }, trace: 's<sub>tile</sub>(m, g) = amax(|X<sub>m, 128g:128g+128</sub>|) / 448' },
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Isolating outliers inside 1×128 groups lets every unaffected token and channel group use the full 448 E4M3 ceiling.');
      }
    );
    s.step(
      'Even with exact online per-tensor scaling, an extreme 500,000x intra-tensor outlier exceeds E4M3FN’s 28,672x normal span, zeroing 72.4% of normal rows (62.27% error); blockwise stays flat at 3.69%.',
      { hl: ['6', '7'], tok: ['s_tile', 'q_tile'], watch: { zeroed_ten: '72.4%', err_ten: '62.27%', err_blk: '3.69%' }, trace: 'Normal rows at 500k× outlier: <b>16.87×</b> lower error' },
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'E4M3FN normal range covers 28,672x; once intra-tensor spread passes that floor, only tile scaling stops flush-to-zero.');
      }
    );
    s.step(
      'Weights use 128×128 2D block scaling so both forward (W) and backward (W^T) reuse the exact same scale grid at tiny memory cost (1 FP32 scale per 16,384 weights = 0.024% overhead).',
      { hl: ['5', '6'], tok: ['s_tile'], watch: { weight_tile: '128×128', overhead: '0.024%' }, trace: '4 B / 16,384 B = <b>0.024%</b> extra memory for W scales' },
      t => {
        t.to(L, { st: 5 }, { dur: 0.7 });
        F.say(t, n, 'Symmetric 128×128 weight tiles match W and W^T identically, keeping forward and backward quantization consistent.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 7 (#s-wgmma-drift): Hopper WGMMA Truncation vs FP32 Promotion (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-wgmma-drift');
    F.title(s, 'Modeled Hopper FP8 WGMMA drift vs DeepSeek-V3 FP32 promotion');
    const n = F.note(s, 'Hopper FP8 Tensor Cores truncate while they accumulate; promoting to FP32 every N_{C} = 128 elements stops the drift.');

    const wData = D.wgmma_drift;

    const L = F.layer(s, (ctx, p) => {
      const showDrift = F.R(p, 0, 1);
      const showPromo = F.R(p, 1, 2);
      const showCurve = F.R(p, 2, 3);
      const showHighK = F.R(p, 3, 4);

      // TOP: Hardware architecture diagram of Hopper Tensor Core WGMMA vs CUDA Core FP32 promotion
      F.panel(ctx, 44, 58, 872, 152, {
        title: 'Inner-Dimension Reduction Loop (K = 4,096 = 128 WGMMA chunks of 32)',
        titleSize: 12, color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.72,
      });

      // Left pipeline: Naive WGMMA chain
      F.box(ctx, 64, 92, 134, 46, 'FP8 Tile A × B', K.act, { size: 11.5, fillAlpha: 0.22, sub: 'K-chunk = 32', subSize: 10 });
      F.vec(ctx, 200, 115, 232, 115, K.hi, { width: 1.9 });
      F.box(ctx, 236, 88, 198, 54, 'Hopper WGMMA Accum', showDrift > 0.3 && showPromo < 0.5 ? K.oom : K.grad, {
        size: 11.5, bold: true, fillAlpha: 0.26, sub: '13–14 mantissa bits (truncated)', subSize: 10,
      });

      // Naive self-loop arrow (x2 < x1 flips bow() bend sign, so negative bend arcs downward cleanly)
      F.fade(ctx, 1 - 0.55 * showPromo, () => {
        F.bow(ctx, 390, 144, 280, 144, K.oom, { bend: -28, width: 1.9, head: 7 });
        F.tx(ctx, '128 chunks without promotion -> bias accumulates', 335, 184, { size: 10.5, color: K.oom });
      });

      // Right pipeline: DeepSeek-V3 periodic FP32 promotion every N_C = 128 (4 chunks)
      F.fade(ctx, 0.25 + 0.75 * showPromo, () => {
        F.vec(ctx, 438, 115, 502, 115, K.ok, { u: Math.max(0.25, showPromo), width: 2.2 });
        F.tx(ctx, 'Every 4', 470, 90, { size: 10, color: K.ok, bold: true });
        F.tx(ctx, 'chunks', 470, 102, { size: 10, color: K.ok, bold: true });
        F.tx(ctx, 'N_{C}=128', 470, 130, { size: 10, color: K.ok, font: 'math' });

        F.box(ctx, 506, 86, 204, 58, 'CUDA Core FP32 Register', K.ok, {
          size: 11.5, bold: true, fillAlpha: 0.28, sub: 'Full 23-bit mantissa + block scale', subSize: 10,
        });
        F.vec(ctx, 714, 115, 748, 115, K.ok, { width: 1.9 });
        F.box(ctx, 752, 92, 148, 46, 'Final Output Y', K.fwd, { size: 11.5, fillAlpha: 0.24, sub: 'K-independent (~0.012%)', subSize: 9.8 });
        F.tx(ctx, 'Scale s_{X} · s_{W} applied cleanly at each 128-element promotion boundary', 692, 178, {
          size: 10.5, color: K.ok, font: 'math',
        });
      });

      // BOTTOM: Measured 8-trial error curve vs K (128 to 8,192) from CH08.wgmma_drift
      const P = F.axes({
        x: 92, y: 244, w: 544, h: 204,
        xr: [-0.25, 6.25], yr: [0, 0.68],
        xt: [0, 1, 2, 3, 4, 5, 6],
        yt: [0, 0.2, 0.4, 0.6],
        fx: i => String(wData.k_sweep[i] ? wData.k_sweep[i].K : ''),
        fy: v => `${v.toFixed(1)}%`,
        xlab: 'Inner GEMM dimension K (log2-spaced, 8 seeded trials)',
        ylab: 'Relative matmul error (%)',
        ylabDx: 48,
      });

      F.fade(ctx, 0.25 + 0.75 * showCurve, () => {
        P.draw(ctx);
        const ptsNaive = wData.k_sweep.map((r, i) => [i, r.naive_pct]);
        const ptsProm = wData.k_sweep.map((r, i) => [i, r.promoted_pct]);
        const uLine = showCurve;

        drawClipped(ctx, P, () => {
          F.polyline(ctx, P, ptsNaive, K.oom, { u: uLine, width: 2.8, dots: true });
          F.polyline(ctx, P, ptsProm, K.ok, { u: uLine, width: 2.8, dots: true });
        });

        if (uLine > 0.6) {
          F.tx(ctx, 'Naive 13-bit WGMMA (grows linearly with K)', P.X(0.15), P.Y(0.50), {
            size: 11, color: K.oom, align: 'left', bold: true,
          });
          F.tx(ctx, 'FP32 promo (N_{C} = 128): flat 0.012%', P.X(6.15), P.Y(0.075), {
            size: 10.5, color: K.ok, align: 'right', font: 'math', bold: true,
          });
        }
      });

      // Right-side measured table
      const k4 = wData.k_sweep.find(r => r.K === 4096);
      const k8 = wData.k_sweep.find(r => r.K === 8192);
      const items = [
        ['Accum mantissa', '13 bits', K.oom],
        ['Promo interval', 'every 128', K.ok],
        ['K = 4096 naive', `${k4.naive_pct.toFixed(3)}%`, K.oom],
        ['K = 4096 promo', `${k4.promoted_pct.toFixed(4)}%`, K.ok],
        ['K = 4096 gain', `${k4.reduction.toFixed(1)}×`, K.hi],
        ['K = 8192 gain', showHighK > 0.3 ? `${k8.reduction.toFixed(1)}×` : '...', K.hi],
      ];
      F.facts(ctx, 666, 244, 250, items, { title: 'Drift in Our CPU Model', size: 11.5, lh: 25 });
    }, { st: 0 });

    s.step(
      'Hopper’s FP8 Tensor Core WGMMA instruction keeps only about 14 bits while accumulating inner products (DeepSeek-V3 report), not full 23-bit FP32.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Across a short inner dimension K = 128, truncation error is tiny (0.0127%), but keeping all chunks inside the Tensor Core accumulator lets downward truncation bias compound every step.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'Over thousands of inner-dimension elements, chopping the bottom 9 to 10 mantissa bits creates systematic numerical drift.');
      }
    );
    s.step(
      'DeepSeek-V3 fixes this by promoting partial sums from Tensor Core accumulators into full 23-bit FP32 CUDA-core registers every N_C = 128 elements (4 WGMMA chunks of 32).',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Conveniently, N_C = 128 matches the 1×128 / 128×128 tile width, so per-tile scale factors multiply in right at promotion.');
      }
    );
    s.step(
      'In our 8-trial CPU simulation (CH08), naive 13-bit accumulation drift scales linearly with K, reaching 0.3077% at K = 4,096 while FP32 promotion holds steady at 0.0120% (25.6x lower).',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'FP32 promotion breaks the linear error growth completely, flattening accumulation error across hidden width.');
      }
    );
    s.step(
      'At frontier width K = 8,192 (half of Llama 3 405B’s 16,384), naive drift reaches 0.5965% versus 0.0117% with periodic FP32 promotion, a 50.9x drift reduction in the model.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'DeepSeek overlaps the promotion: one warpgroup promotes on CUDA cores while another issues WGMMA.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 8 (#s-fp8-memory): Mixed-Precision Memory Table (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-fp8-memory');
    F.title(s, 'Static memory per parameter across all six playbook recipes (tiles 52–53)');
    const n = F.note(s, 'Moving GEMMs to FP8 doubles compute speed, while quantizing weights, gradients, and optimizer states cuts memory up to 55%.');

    const recs = D.recipes.recipes;
    const barsData = recs.map(r => ({
      label: r.id === 'bf16_fp32acc' ? 'BF16+acc'
        : r.id === 'bf16_noacc' ? 'BF16'
          : r.id === 'te_fp8' ? 'TE FP8'
            : r.id === 'deepseek_v3' ? 'DeepSeek-V3'
              : r.id === 'nanotron_fp8' ? 'Nanotron'
                : 'FP8-LM O3',
      sub: r.reduction_pct > 0 ? `-${r.reduction_pct}%` : 'baseline',
      master: r.master,
      acc_grad: r.acc_grad,
      weight: r.weight,
      grad: r.grad,
      opt: r.opt,
    }));

    const segs = [
      { key: 'master', name: 'Master W', color: K.param },
      { key: 'acc_grad', name: 'Acc grad', color: K.tp },
      { key: 'weight', name: 'Model W', color: K.act },
      { key: 'grad', name: 'Grad', color: K.grad },
      { key: 'opt', name: 'Opt (m, v)', color: K.opt },
    ];

    const L = F.layer(s, (ctx, p) => {
      const hiIdx = p.st < 0.5 ? 0 : p.st < 1.5 ? 2 : p.st < 2.5 ? 3 : p.st < 3.5 ? 4 : 5;
      F.memBars(ctx, barsData, {
        x: 78, y: 76, w: 604, h: 314,
        maxGB: 24, unit: 'B',
        ylab: 'Static bytes per parameter',
        yt: [0, 5, 10, 15, 20],
        segments: segs,
        segLabels: true,
        highlightIdx: hiIdx,
        legendX: 702, legendY: 84,
      });

      const cur = recs[hiIdx];
      F.facts(ctx, 700, 232, 238, [
        ['GEMM', cur.gemm.toUpperCase(), K.hi],
        ['Total', `${cur.total} B/param`, K.ok],
        ['vs 20 B', cur.reduction_pct ? `-${cur.reduction_pct}%` : '0% (base)', K.hi],
        ['70B model', `${cur.gb_70b} GB`, C.WHITE],
        ['405B model', `${cur.gb_405b} GB`, C.WHITE],
        ['671B model', `${cur.gb_671b} GB`, K.act],
      ], { title: cur.name, size: 11.5, lh: 24 });
    }, { st: 0 });

    s.step(
      'The full BF16 mixed-precision baseline with FP32 gradient accumulation takes 4 + 4 + 2 + 2 + 8 = 20 bytes/param (16 bytes without a separate FP32 accumulation buffer).',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'NVIDIA Transformer Engine keeps weights, gradients, and Adam states in FP32 (4 + 4 + 8 = 16 bytes, -20% vs 20B) and casts to FP8 on the fly for GEMMs, prioritizing stability over memory savings.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'Transformer Engine gets the 2x FP8 GEMM peak while leaving parameter and optimizer memory at 16 bytes/param.');
      }
    );
    s.step(
      'DeepSeek-V3 stores active weights in FP8 (1B), gradients in BF16 (2B), optimizer states in BF16+BF16 (4B), and keeps FP32 master weights and accumulated grads (4+4B) for 15 bytes/param (-25%).',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'On a 671B model, DeepSeek-V3’s 15 B/param saves 3,355 GB (3.36 TB) of static memory compared to the 20 B baseline.');
      }
    );
    s.step(
      'Hugging Face Nanotron’s experimental FP8 recipe pushes further to 10 bytes/param (-50%): BF16 master weights (2B), FP32 grad acc (4B), FP8 weights/grads (1+1B), and FP8+FP8 optimizer states (2B).',
      t => {
        t.to(L, { st: 3 }, { dur: 0.7 });
        F.say(t, n, 'Quantizing Adam moments to FP8 halves static memory (700 GB for 70B), though low-bit moments are more sensitive to LR spikes.');
      }
    );
    s.step(
      'FP8-LM O3 reaches the tightest footprint at 9 bytes/param (-55%): FP16 master weights and grad acc (2+2B), FP8 weights/grads (1+1B), and FP8+FP16 moments (1+2B), cutting 405B from 8.1 TB to 3.65 TB.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.7 });
        F.say(t, n, 'Every step down from 20 B to 9 B trades extra quantization complexity and stability risk for dramatic cluster HBM savings.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 9 (#s-llama3-4d): Conclusion & Llama-3 4D Mesh (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-llama3-4d');
    F.title(s, 'Conclusion: reading Llama-3’s 4D parallelism mesh [TP, CP, PP, DP]');
    const n = F.note(s, 'Every GPU sits at a 4D coordinate [TP, CP, PP, DP], ordered from fastest intra-node NVLink to outermost inter-node FSDP.');

    const mesh = D.llama3_4d;

    const L = F.layer(s, (ctx, p) => {
      const hiAxis = p.st < 0.5 ? 'all' : p.st < 1.5 ? 'tpcp' : p.st < 2.5 ? 'ppdp' : 'scale';
      const showScale = F.R(p, 2, 3);
      const show128k = F.R(p, 3, 4);

      if (showScale < 0.5) {
        // Steps 0..2: Exact 16-GPU Figure 5 [TP=2, CP=2, PP=2, DP=2] hypercube from tile 53
        // Non-overlapping geometry: bh = 42, CP1 shifted (-60 px) -> 18 px clear vertical gap;
        // TP1 offset (+212 px) vs CP1 (+36 px, bw 166) -> 10 px clear horizontal gap.
        F.fade(ctx, 1 - 1.8 * showScale, () => {
          const dpOffsets = [28, 502]; // DP0 left half, DP1 right half (60 px central gap)
          const ppOffsets = [120, 314]; // PP0 top, PP1 bottom (92 px clear corridor y=162..254)
          const cpShift = [[0, 0], [36, -60]]; // CP0 front, CP1 back-up-right (18 px vertical gap)
          const tpOffsets = [0, 212]; // TP0 left, TP1 right (46 px TP gap)
          const bw = 166, bh = 42;

          // Compute exact box centers for all 16 GPUs
          const pos = {};
          mesh.mini16.forEach(node => {
            const bx = dpOffsets[node.dp] + tpOffsets[node.tp] + cpShift[node.cp][0];
            const by = ppOffsets[node.pp] + cpShift[node.cp][1];
            pos[node.rank] = { x: bx, y: by, cx: bx + bw / 2, cy: by + bh / 2, node };
          });

          // Draw CP1 (back layer) first, then CP0 (front layer) for clean depth ordering
          [1, 0].forEach(cpLayer => {
            mesh.mini16.filter(nd => nd.cp === cpLayer).forEach(nd => {
              const g = pos[nd.rank];
              const isG0 = nd.rank === 0;
              const isTp = hiAxis === 'tpcp' && (nd.rank === 0 || nd.rank === 1);
              const isCp = hiAxis === 'tpcp' && (nd.rank === 0 || nd.rank === 2);
              const isPp = hiAxis === 'ppdp' && (nd.rank === 0 || nd.rank === 4);
              const isDp = hiAxis === 'ppdp' && (nd.rank === 0 || nd.rank === 8);
              const col = isG0 ? K.hi
                : isTp ? K.tp
                  : isCp ? K.cp
                    : isPp ? K.pp
                      : isDp ? K.ok
                        : C.GREY_C;
              const active = isG0 || isTp || isCp || isPp || isDp || hiAxis === 'all';
              F.fade(ctx, active ? 1 : 0.35, () => {
                F.box(ctx, g.x, g.y, bw, bh, `GPU ${nd.rank}`, col, {
                  size: 11.5, bold: isG0 || isTp || isCp || isPp || isDp,
                  fillAlpha: isG0 ? 0.34 : (active && hiAxis !== 'all' ? 0.28 : 0.12),
                  sub: `TP${nd.tp} · CP${nd.cp} · PP${nd.pp} · DP${nd.dp}`,
                  subFont: 'mono', subSize: 9.2,
                });
              });
            });
          });

          // Draw explicit 4D axis arrows for GPU 0 peers (all clear of boxes & pointing strictly to targets)
          if (hiAxis === 'tpcp' || hiAxis === 'all') {
            // TP: GPU 0 right edge -> GPU 1 left edge
            F.vec(ctx, pos[0].x + bw + 2, pos[0].cy, pos[1].x - 2, pos[1].cy, K.tp, { width: 2.5, head: 7.5 });
            F.tx(ctx, 'TP', (pos[0].x + bw + pos[1].x) / 2, pos[0].cy - 12, { size: 10.5, color: K.tp, bold: true });
            // CP: GPU 0 top edge -> GPU 2 bottom edge (strictly upward dy = -18 px!)
            F.vec(ctx, pos[0].cx + 6, pos[0].y - 1, pos[2].cx - 12, pos[2].y + bh + 1, K.cp, { width: 2.3, head: 6.5 });
            F.tx(ctx, 'CP', pos[0].cx - 14, pos[0].y - 9, { size: 10.5, color: K.cp, bold: true });
          }
          if (hiAxis === 'ppdp' || hiAxis === 'all') {
            // PP: vertical lane at x = 44 (inside GPU 0/4 [28..194] and 20 px left of GPU 6 [64..230])
            const xPp = pos[0].x + 16;
            F.vec(ctx, xPp, pos[0].y + bh + 2, xPp, pos[4].y - 2, K.pp, { width: 2.5, head: 7.5 });
            F.tx(ctx, 'PP', xPp - 14, (pos[0].y + bh + pos[4].y) / 2, { size: 11, color: K.pp, bold: true });
            // DP: smooth bow in the 92 px corridor y = 162..254 from GPU 0 to GPU 8
            F.bow(ctx, pos[0].cx, pos[0].y + bh + 2, pos[8].cx, pos[8].y + bh + 2, K.ok, { bend: 46, width: 2.5, head: 8 });
            F.tx(ctx, 'DP / FSDP (outermost IB)', (pos[0].cx + pos[8].cx) / 2, 206, { size: 11, color: K.ok, bold: true });
          }

          // Bottom axis hierarchy ribbon (y = 398..452, 42 px below PP1-CP0 bottom 356)
          F.box(ctx, 88, 398, 784, 54, 'Axis order [TP, CP, PP, DP]: fastest intra-node collective innermost -> outermost IB FSDP', K.hi, {
            size: 12, bold: true, fillAlpha: 0.14,
            sub: 'GPU 0 peers: TP = {0, 1} · CP = {0, 2} · PP = {0, 4} · DP = {0, 8}', subFont: 'mono', subSize: 11,
          });
        });
      } else {
        // Steps 3..4: Llama-3 405B on 16,384 H100s (8K -> 128K context extension)
        F.fade(ctx, (showScale - 0.5) * 2, () => {
          const phases = mesh.scale405b;
          const activePhase = show128k > 0.5 ? 3 : 0;

          // Top: 4D factorization cards across 8K, 32K, 64K, 128K
          phases.forEach((ph, idx) => {
            const px = 42 + idx * 224;
            const py = 66;
            const pw = 210, phH = 192;
            const isHi = idx === activePhase;
            F.panel(ctx, px, py, pw, phH, {
              title: ph.phase.replace('extend', idx === 3 ? 'extend' : '(ours)'),
              titleColor: isHi ? K.hi : C.GREY_A,
              color: isHi ? K.hi : C.GREY_D,
              fill: isHi ? K.hi : '#0d1018',
              fillAlpha: isHi ? 0.10 : 0.65,
            });
            F.facts(ctx, px + 8, py + 32, pw - 16, [
              ['TP (NVLink)', String(ph.tp), K.tp],
              ['CP (all-gather)', String(ph.cp), K.cp],
              ['PP (1F1B)', String(ph.pp), K.pp],
              ['DP (FSDP)', String(ph.dp), K.ok],
              ['Seq / GPU', `${ph.local_seq.toLocaleString()}`, K.act],
              ['HBM total', `${ph.total_sel_gb} GB`, K.ok],
            ], { size: 11, lh: 23, color: '#222634' });
          });

          // Bottom: Invariant conservation summary + Full Playbook 8-Chapter Synthesis
          F.panel(ctx, 42, 278, 876, 184, {
            title: show128k > 0.5
              ? '128K Extension Invariant: CP × 16 & DP / 16 holds Seq/GPU = 8,192 and modeled HBM = 72.3 GB'
              : 'Llama-3 405B on 16,384 H100s (2,048 nodes): 8 × CP × 16 × DP = 16,384 GPUs',
            titleColor: K.ok, titleSize: 12.5, color: K.ok, fill: K.ok, fillAlpha: 0.06,
          });

          const pills = [
            ['Ch 1: Act Recomp', '34·L·s·h sel', K.act],
            ['Ch 2: FSDP / ZeRO', '0.40 GB static', K.opt],
            ['Ch 3: TP + SP = 8', 'Inside NVLink', K.tp],
            ['Ch 4: CP 1 -> 16', 'All-gather of K, V', K.cp],
            ['Ch 5: PP = 16', '1F1B + GAS 16', K.pp],
            ['Ch 7: FlashAttn', 'SRAM online', K.fwd],
            ['Ch 8: BF16 / FP8', '2× Tensor Core', K.hi],
          ];
          pills.forEach((pl, i) => {
            const colI = i % 4;
            const rowI = Math.floor(i / 4);
            const bx = 62 + colI * 212;
            const by = 318 + rowI * 68;
            F.box(ctx, bx, by, 198, 52, pl[0], pl[2], {
              size: 11.5, bold: true, fillAlpha: 0.22, sub: pl[1], subSize: 10.5,
            });
          });
          F.box(ctx, 698, 386, 198, 52, 'Total: 16,384 H100s', K.ok, {
            size: 11.5, bold: true, fillAlpha: 0.30, sub: '72.3 GB in our model', subSize: 10.5,
          });
        });
      }
    }, { st: 0 });

    s.step(
      'Playbook Figure 5 maps 16 GPUs onto a 4D hypercube [TP=2, CP=2, PP=2, DP=2]: every GPU carries a 4-tuple coordinate [D1, D2, D3, D4] identifying its four process groups.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Innermost dimensions sit on the fastest links: GPU 0 pairs with GPU 1 for intra-node TP and with GPU 2 for sequence-sharded CP. Llama 3 gathers keys and values with an all-gather, not a ring.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.8 });
        F.say(t, n, 'TP runs on every layer’s critical path and stays inside NVLink; CP comes next and all-gathers keys and values.');
      }
    );
    s.step(
      'Outermost dimensions absorb lower inter-node bandwidth: GPU 0 pairs with GPU 4 across Pipeline stages (PP) and with GPU 8 across Data Parallel / FSDP replicas (DP).',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'PP passes only boundary activations while FSDP overlaps AllGather and ReduceScatter across inter-node IB.');
      }
    );
    s.step(
      'Scaling the exact same topology to Llama-3 405B on 16,384 H100s starts 8K pretraining at TP = 8, CP = 1, PP = 16, DP = 128 (8 × 1 × 16 × 128 = 16,384 GPUs, 16M tokens GBS).',
      t => {
        t.to(L, { st: 3 }, { dur: 0.9 });
        F.say(t, n, 'TP = 8 stays strictly inside each 8-GPU H100 node; fully sharded static memory is 0.40 GB/GPU, or 6.67 GB when weights stay unsharded as Meta reports.');
      }
    );
    s.step(
      'Extending context 16x from 8K to 128K shifts CP from 1 to 16 and DP from 128 to 8: GPU count (16,384), local sequence (8,192), GAS (16), and modeled HBM (72.3 GB) stay invariant.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'Chapters 1 through 8 compose into one coherent engineering stack: memory fit, 4D/5D placement, fused SRAM kernels, and mixed precision.');
      }
    );
    s.done();
  })();
})();
