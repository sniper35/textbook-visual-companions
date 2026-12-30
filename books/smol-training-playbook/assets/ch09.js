/* Allal et al., The Smol Training Playbook, Ch 9 (pp. 158 to 186):
 * GPU Architecture, Roofline and Interconnects.
 * Ten animated 3b1b-style canvas scenes built on SmolFig and window.CH09.
 * Zero dash asides, zero exclamation marks, exact integer Bt()/R() bounds,
 * and nonzero animation phases on every step after step 0.
 */
(function () {
  'use strict';
  const F = SmolFig, K = F.K, C = F.C;
  const { lerp, clamp, R, G, Bt, regrow, seg, vec, dot, tx, wrap, rrect, panel, facts, fade, layer, title, note, say, legend, axes, polyline } = F;
  const D = window.CH09;

  function withClip(ctx, P, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  function ml(ctx, str, x, y, o = {}) {
    const parts = String(str).split('\n');
    const lh = o.lh ?? (o.size ?? 12) * 1.25;
    const y0 = y - ((parts.length - 1) * lh) / 2;
    parts.forEach((line, i) => tx(ctx, line, x, y0 + i * lh, o));
  }

  function pill(ctx, cx, cy, w, h, text, color, o = {}) {
    ctx.save();
    rrect(ctx, cx - w / 2, cy - h / 2, w, h, o.r ?? 6);
    ctx.fillStyle = o.bg || '#0d1118';
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = o.width ?? 1.5;
    ctx.stroke();
    ctx.restore();
    ml(ctx, text, cx, cy, { size: o.size ?? 12, color: o.textColor || color, bold: o.bold ?? true, font: o.font || 'sans' });
  }

  // ==================================================================
  // SCENE 1: Inside an H100 SXM5 (132 SMs, warp scheduling, Tensor Cores)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-gpu-sm');
    title(s, 'Inside an H100 SXM5: 132 SMs and latency-hiding warp schedulers (p. 159)');
    const n = F.note(s, 'An H100 SXM5 packs 132 independent Streaming Multiprocessors (SMs) across the die, each executing 32-thread warps.');

    const L = layer(s, (ctx, p) => {
      // Left: 12 x 11 grid representing 132 SMs on H100 SXM5
      const gx = 38, gy = 78, cols = 12, rows = 11, cw = 20, ch = 17, gap = 3;
      const gw = cols * (cw + gap) - gap, gh = rows * (ch + gap) - gap;
      panel(ctx, gx - 10, 50, gw + 20, 278, { color: C.GREY_D, title: 'H100 die: 132 SMs', titleColor: K.base, fill: K.base, fillAlpha: 0.04 });
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c;
          const isZoom = idx === 41;
          const pulse = (p.st >= 1 && p.st <= 3) ? (0.45 + 0.55 * clamp(Math.sin((idx * 0.4 + p.st * 2.1)))) : 0.72;
          const x = gx + c * (cw + gap), y = gy + r * (ch + gap);
          ctx.save();
          ctx.fillStyle = isZoom ? K.hi : K.base;
          ctx.globalAlpha *= isZoom ? 0.95 : (p.st >= 1 ? 0.25 + 0.35 * pulse : 0.55);
          rrect(ctx, x, y, cw, ch, 2.5);
          ctx.fill();
          ctx.restore();
          if (isZoom) {
            ctx.save();
            ctx.strokeStyle = C.WHITE;
            ctx.lineWidth = 1.6;
            rrect(ctx, x - 1, y - 1, cw + 2, ch + 2, 3);
            ctx.stroke();
            ctx.restore();
          }
        }
      }
      // Shared L2 bar directly below SM array (stays 7 px inside panel bottom y=328)
      ctx.save();
      ctx.fillStyle = K.cand;
      ctx.globalAlpha *= 0.22;
      rrect(ctx, gx, gy + gh + 8, gw, 18, 3);
      ctx.fill();
      ctx.strokeStyle = K.cand;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();
      tx(ctx, '50 MB L2 cache (~13 TB/s)', gx + gw / 2, gy + gh + 17, { size: 11, color: K.cand, bold: true });

      // Callout line from zoomed SM to enlarged SM panel
      const zx = gx + 5 * (cw + gap) + cw, zy = gy + 3 * (ch + gap) + ch / 2;
      seg(ctx, zx + 2, zy, 344, 146, K.hi, { width: 1.4, dash: [4, 4] });

      // Middle: Single SM anatomy
      const sx = 346, sy = 50, sw = 270, sh = 278;
      panel(ctx, sx, sy, sw, sh, { color: K.hi, title: 'One Streaming Multiprocessor', titleColor: K.hi, fill: K.hi, fillAlpha: 0.03 });
      // Warp scheduler & register file
      const hiSched = Bt(p, 1, 2);
      panel(ctx, sx + 16, sy + 36, sw - 32, 38, { color: hiSched > 0.1 ? K.lr : C.GREY_D, fill: K.lr, fillAlpha: 0.08 + 0.12 * hiSched });
      tx(ctx, 'Warp schedulers (32 threads/warp)', sx + sw / 2, sy + 55, { size: 12, color: K.lr, bold: true });

      panel(ctx, sx + 16, sy + 84, sw - 32, 34, { color: K.data, fill: K.data, fillAlpha: 0.09 });
      tx(ctx, 'Register file (256 KB per SM)', sx + sw / 2, sy + 101, { size: 12, color: K.data, bold: true });

      // CUDA cores vs Tensor Cores
      const tcHi = Bt(p, 3, 4);
      panel(ctx, sx + 16, sy + 130, 114, 72, { color: K.base, fill: K.base, fillAlpha: 0.1 });
      tx(ctx, 'CUDA cores', sx + 73, sy + 150, { size: 12, color: K.base, bold: true });
      tx(ctx, 'Scalar FP32', sx + 73, sy + 170, { size: 11.5, color: C.GREY_A });
      tx(ctx, '67 TF chip', sx + 73, sy + 188, { size: 11.5, color: C.GREY_C, font: 'mono' });

      panel(ctx, sx + 140, sy + 130, 114, 72, { color: tcHi > 0.1 ? K.ok : K.cand, fill: tcHi > 0.1 ? K.ok : K.cand, fillAlpha: 0.12 + 0.16 * tcHi, width: 1.5 + tcHi });
      tx(ctx, 'Tensor Cores', sx + 197, sy + 150, { size: 12, color: tcHi > 0.1 ? K.ok : K.cand, bold: true });
      tx(ctx, 'Matrix MMA', sx + 197, sy + 170, { size: 11.5, color: C.GREY_A });
      tx(ctx, '989 TF BF16', sx + 197, sy + 188, { size: 11.5, color: K.ok, font: 'mono' });

      // L1 / SMEM
      panel(ctx, sx + 16, sy + 214, sw - 32, 48, { color: K.mem, fill: K.mem, fillAlpha: 0.1 });
      tx(ctx, 'L1 cache + shared memory (SMEM)', sx + sw / 2, sy + 231, { size: 12, color: K.mem, bold: true });
      tx(ctx, '256 KB SRAM/SM (~31 TB/s chip agg.)', sx + sw / 2, sy + 249, { size: 11.2, color: C.GREY_A });

      // Right: 4-warp SIMT latency-hiding timeline (always drawn from step 0 as complete picture)
      const tx0 = 638, ty0 = 50, tw0 = 296, th0 = 278;
      panel(ctx, tx0, ty0, tw0, th0, { color: C.GREY_D, title: 'Warp latency hiding (cycles)', titleColor: C.WHITE, fill: '#11151d', fillAlpha: 0.55 });
      const lx = tx0 + 54, rx = tx0 + tw0 - 18, barW = rx - lx;
      const warps = [
        { name: 'Warp 0', segs: [[0.0, 0.25, 'exec'], [0.25, 0.72, 'stall'], [0.72, 1.0, 'exec']] },
        { name: 'Warp 1', segs: [[0.0, 0.25, 'wait'], [0.25, 0.48, 'exec'], [0.48, 0.92, 'stall'], [0.92, 1.0, 'exec']] },
        { name: 'Warp 2', segs: [[0.0, 0.48, 'wait'], [0.48, 0.62, 'exec'], [0.62, 0.96, 'stall']] },
        { name: 'Warp 3', segs: [[0.0, 0.62, 'wait'], [0.62, 0.72, 'exec'], [0.72, 0.90, 'stall']] },
      ];
      const reveal = p.st === 0 ? 1.0 : clamp(0.25 + 0.75 * G(p, 1));
      const sweepU = p.st === 2 ? R(p, 1, 2) : (p.st >= 3 ? 1.0 : 0.0);
      warps.forEach((wp, i) => {
        const wy = ty0 + 54 + i * 38;
        tx(ctx, wp.name, tx0 + 12, wy + 10, { size: 11.5, color: C.GREY_B, align: 'left' });
        wp.segs.forEach(([a, b, kind]) => {
          const ea = a, eb = Math.min(b, reveal);
          if (eb <= ea) return;
          const x1 = lx + ea * barW, w1 = (eb - ea) * barW;
          const col = kind === 'exec' ? K.ok : (kind === 'stall' ? K.spike : '#2a303c');
          ctx.save();
          ctx.fillStyle = col;
          ctx.globalAlpha *= kind === 'wait' ? 0.5 : 0.85;
          rrect(ctx, x1, wy, Math.max(2, w1 - 1), 20, 3);
          ctx.fill();
          ctx.restore();
        });
      });
      // Issue cursor when stepping through latency hiding
      if (p.st >= 1 && p.st <= 2) {
        const cx = lx + lerp(0.08, 0.94, sweepU) * barW;
        seg(ctx, cx, ty0 + 44, cx, ty0 + 204, K.hi, { width: 1.8, dash: [3, 3] });
      }
      // Combined issue utilization bar
      const uy = ty0 + 218;
      tx(ctx, 'Issued', tx0 + 12, uy + 10, { size: 11.5, color: K.hi, align: 'left', bold: true });
      ctx.save();
      ctx.fillStyle = K.ok;
      ctx.globalAlpha *= 0.88;
      rrect(ctx, lx, uy, barW * reveal, 20, 3);
      ctx.fill();
      ctx.restore();
      tx(ctx, '100% pipe busy via switching', lx + barW / 2, uy + 10, { size: 10.8, color: '#091108', bold: true });

      legend(ctx, tx0 + 18, ty0 + 258, [
        { label: 'Execute', color: K.ok, swatch: true },
        { label: 'HBM stall', color: K.spike, swatch: true },
        { label: 'Ready/queued', color: '#394150', swatch: true },
      ], { gap: 12, size: 11.2 });

      // Bottom summary cards strip
      const cy = 346;
      facts(ctx, 38, cy, 286, [
        ['Active SMs', '132', K.base],
        ['Warp width', '32 threads', K.lr],
        ['HBM3 capacity', '80 GB', K.mem],
      ], { title: 'H100 SXM5 geometry', color: K.base, lh: 22, size: 12.5 });

      facts(ctx, 346, cy, 270, [
        ['FP64 CUDA / TC', '34 / 67 TF', C.GREY_A],
        ['FP32 / TF32 TC', '67 / 495 TF', K.lr],
        ['BF16 dense TC', '989 TF', K.ok],
      ], { title: 'Compute ratios (p. 160)', color: K.ok, lh: 22, size: 12.5 });

      const f3Col = p.st >= 4 ? K.hi : K.cand;
      facts(ctx, 638, cy, 296, [
        ['FP8 dense TC', '1,979 TF', K.cand],
        ['FP8 2:4 sparse', '3,958 TF', K.spike],
        ['Compile target', 'sm_90', f3Col],
      ], { title: 'Precision and CC check (p. 161)', color: f3Col, lh: 22, size: 12.5 });
    }, { st: 0 });

    s.step('H100 SXM5 packs 132 Streaming Multiprocessors feeding off a shared 50 MB L2 cache, with 32-thread warps executed in lockstep.', t => {
      t.mark();
    });
    s.step('Warp schedulers issue ready instructions from another warp whenever one stalls on global memory, keeping the compute pipe busy.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'When Warp 0 stalls waiting on HBM data, the scheduler immediately switches to Warp 1, hiding hundreds of cycles of latency.');
      t.mark();
    });
    s.step('Four staggered warps fill the issue slot completely without needing a massive single-thread reorder buffer like a CPU core.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      say(t, n, 'GPUs trade single-thread latency for massive throughput: tens of thousands of resident threads keep execution units saturated.');
      t.mark();
    });
    s.step('Specialized Tensor Cores perform matrix multiply-accumulate (MMA) ops at 14.8 times the speed of scalar FP32 CUDA cores.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, '989 TFLOPS BF16 Tensor Core peak vs 67 TFLOPS FP32 CUDA peak explains why transformers live and die on matmul shapes.');
      t.mark();
    });
    s.step('Lower precision doubles throughput per step, yet kernels must be compiled for compute capability sm_90 rather than sm_75.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Allal et al. (p. 161) caught PyTorch falling back to Turing sm_75 kernels on H100s, costing roughly 220 TFLOPS silently.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 2: Theoretical peak vs achieved GEMM TFLOPS and MFU (pp. 160-161)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-flops-mfu');
    title(s, 'H100 dense vs 2:4 sparse peaks, Llama 70B GEMMs, and end-to-end MFU (pp. 160 to 161)');
    const n = F.note(s, 'Mixing dense BF16 (989 TF) with 2:4 sparse FP8 (3,958 TF) creates an illusory 4x jump and understates dense FP8 utilization.');

    const L = layer(s, (ctx, p) => {
      // Left panel: H100 Precision peaks (dense vs sparse correction)
      const lx = 70, ly = 72, lw = 380, lh = 250;
      const P1 = axes({
        x: lx, y: ly, w: lw, h: lh,
        xr: [0, 4], yr: [0, 4200],
        xt: [], yt: [0, 1000, 2000, 3000, 4000],
        fy: v => `${(v / 1000).toFixed(0)}k`,
        ylab: 'TFLOPS',
        ylabDx: 44,
      });
      P1.draw(ctx);
      tx(ctx, 'H100 peak vs achieved kernels', lx + lw / 2, ly - 18, { size: 13, color: C.WHITE, bold: true });

      const bars = [
        { label: 'BF16\npeak', val: 989, col: K.base, sub: 'dense' },
        { label: 'BF16\nGEMM', val: 737.5, col: K.cand, sub: '74.5%' },
        { label: 'FP8\nscaled_mm', val: 1334, col: K.ok, sub: '67% d.' },
        { label: 'FP8\ndense vs sp.', val: 1979, col: K.lr, extra: 3958, sub: '1,979 / 3,958' },
      ];
      const gap = 16, bw = (lw - gap * 5) / 4;
      const revSp = p.st >= 1 ? R(p, 0, 1) : 0;
      bars.forEach((b, i) => {
        const bx = lx + gap + i * (bw + gap);
        const by = P1.Y(b.val), bh = P1.Y(0) - by;
        ctx.save();
        ctx.fillStyle = b.col;
        ctx.globalAlpha *= 0.84;
        rrect(ctx, bx, by, bw, bh, 4);
        ctx.fill();
        ctx.restore();
        tx(ctx, b.val === 737.5 ? '715-758' : (b.val === 1334 ? '1.21-1.46k' : `${Math.round(b.val)}`), bx + bw / 2, by - 12, { size: 10.6, color: b.col, font: 'mono', bold: true });
        if (b.extra) {
          const topY = P1.Y(lerp(b.val, b.extra, revSp));
          if (revSp > 0.05) {
            ctx.save();
            ctx.fillStyle = K.spike;
            ctx.globalAlpha *= 0.34;
            ctx.strokeStyle = K.spike;
            ctx.lineWidth = 1.6;
            ctx.setLineDash([5, 3]);
            ctx.fillRect(bx, topY, bw, by - topY);
            ctx.strokeRect(bx, topY, bw, by - topY);
            ctx.restore();
            tx(ctx, '3,958 sparse', bx + bw / 2, topY - 12, { size: 10.5, color: K.spike, bold: true });
          } else {
            ctx.save();
            ctx.strokeStyle = K.spike;
            ctx.lineWidth = 1.4;
            ctx.setLineDash([4, 3]);
            ctx.strokeRect(bx, P1.Y(b.extra), bw, by - P1.Y(b.extra));
            ctx.restore();
            tx(ctx, '3,958 sp.', bx + bw / 2, P1.Y(b.extra) - 11, { size: 10.3, color: K.spike });
          }
        }
        const parts = b.label.split('\n');
        tx(ctx, parts[0], bx + bw / 2, ly + lh + 15, { size: 11.2, color: C.GREY_A });
        tx(ctx, parts[1], bx + bw / 2, ly + lh + 29, { size: 11, color: C.GREY_C });
      });
      // Highlight bar for TE.Linear vs scaled_mm when step 2 arrives
      fade(ctx, G(p, 2), () => {
        const bx = lx + gap + 2 * (bw + gap);
        const yTeLo = P1.Y(547), yTeHi = P1.Y(1121);
        seg(ctx, bx + bw - 8, yTeLo, bx + bw - 8, yTeHi, K.hi, { width: 3 });
        dot(ctx, bx + bw - 8, yTeLo, K.hi, 3.5);
        dot(ctx, bx + bw - 8, yTeHi, K.hi, 3.5);
        // Place TE.Linear annotation cleanly above 1.21-1.46k with subtle leader to range bar
        seg(ctx, bx + bw - 8, yTeHi, bx + bw - 8, P1.Y(2260), K.hi, { width: 1.1, dash: [3, 3] });
        ml(ctx, 'TE.Linear\n547-1,121', bx + bw / 2, P1.Y(2540), { size: 10.2, color: K.hi });
      });

      // Right panel: End-to-end MFU gap vs BF16 GEMM ceiling (p. 161)
      const rx = 516, ry = 72, rw = 414, rh = 250;
      const P2 = axes({
        x: rx, y: ry, w: rw, h: rh,
        xr: [0, 5], yr: [0, 100],
        xt: [], yt: [0, 25, 50, 75, 100],
        fy: v => `${v}%`,
        ylab: 'MFU (% peak)',
        ylabDx: 44,
      });
      P2.draw(ctx);
      tx(ctx, 'MFU relative to 989 TF BF16 peak (p. 161)', rx + rw / 2, ry - 18, { size: 13, color: C.WHITE, bold: true });

      const mfuItems = D.mfu.slice(1); // GEMM, Inference, Llama3, SmolLM3, DeepSeek-v3
      const mg = 12, mbw = (rw - mg * 6) / 5;
      const mfuRev = regrow(p, 2, 3, 0);
      const mfuCols = { gemm: K.cand, inf: K.base, train: K.ok, smol: K.hi, moe: K.loss };
      // Dashed 77% achievable kernel ceiling
      const cY = P2.Y(77);
      seg(ctx, rx, cY, rx + rw, cY, K.cand, { width: 1.5, dash: [6, 4] });
      tx(ctx, '77% BF16 GEMM ceiling', rx + rw - 4, cY - 10, { size: 11, color: K.cand, align: 'right' });

      mfuItems.forEach((it, i) => {
        const bx = rx + mg + i * (mbw + mg);
        const hVal = lerp(0, it.val, i >= 2 ? mfuRev : 1);
        const by = P2.Y(hVal), bh = P2.Y(0) - by;
        const col = mfuCols[it.kind] || K.base;
        ctx.save();
        ctx.fillStyle = col;
        ctx.globalAlpha *= (p.st === 4 && it.kind === 'smol') ? 0.98 : 0.78;
        rrect(ctx, bx, by, mbw, bh, 4);
        ctx.fill();
        ctx.restore();
        const labelTxt = it.kind === 'train' ? '38-41%' : (it.kind === 'moe' ? '20-30%' : (it.kind === 'gemm' ? '72-77%' : (it.kind === 'inf' ? '>70%' : '~30%')));
        if (it.kind === 'inf') {
          tx(ctx, labelTxt, bx + mbw / 2, by + 18, { size: 10.6, color: '#071117', font: 'mono', bold: true });
        } else {
          tx(ctx, labelTxt, bx + mbw / 2, by - 12, { size: 10.6, color: col, font: 'mono', bold: true });
        }
        const parts = it.label.split('\n');
        tx(ctx, parts[0], bx + mbw / 2, ry + rh + 15, { size: 10.6, color: C.GREY_A });
        tx(ctx, parts[1] || '', bx + mbw / 2, ry + rh + 29, { size: 10.2, color: C.GREY_C });
      });

      // Bottom decomposition bar explaining the gap from 77% to 30%
      const dy = 382, dx = 70, dw = 860;
      panel(ctx, dx, dy - 16, dw, 84, { color: C.GREY_D, title: 'Where SmolLM3 loses ~70% of theoretical peak (100% down to ~30% MFU)', titleColor: C.WHITE, fill: '#10141c', fillAlpha: 0.7 });
      const segs = [
        { lbl: 'SmolLM3 MFU (~30%)', pct: 30, col: K.ok },
        { lbl: 'Comm + non-matmul (~45%)', pct: 45, col: K.loss },
        { lbl: 'Kernel gap (25%)', pct: 25, col: K.mem },
      ];
      let sx = dx + 18;
      const barTot = dw - 36;
      const showDec = regrow(p, 3, 4, 0.05);
      segs.forEach(sg => {
        const w = barTot * (sg.pct / 100) * showDec;
        ctx.save();
        ctx.fillStyle = sg.col;
        ctx.globalAlpha *= 0.85;
        rrect(ctx, sx, dy + 22, Math.max(4, w - 3), 26, 4);
        ctx.fill();
        ctx.restore();
        if (w > 130) {
          tx(ctx, sg.lbl, sx + w / 2, dy + 35, { size: 11.8, color: '#0a0d12', bold: true });
        }
        sx += w;
      });
    }, { st: 0 });

    s.step('H100 delivers 989 TF dense BF16 (715 to 758 TF achieved in Llama 70B GEMMs) and 1,979 TF dense FP8, while 3,958 TF assumes 2:4 sparsity.', t => {
      t.mark();
    });
    s.step('Notice the dashed red box: book p. 160 lists 3,960 TF sparse FP8 beside dense 990 TF BF16, doubling the apparent FP8 speedup.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Against dense 1,979 TF FP8, torch._scaled_mm (1,210 to 1,457 TF) hits 61 to 74% utilization rather than 31 to 37%.');
      t.mark();
    });
    s.step('API choice alone creates a 2x swing on identical hardware: torch._scaled_mm outpaces TE.Linear (547 to 1,121 TF) across shapes.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'On (8192, 8192, 8192) FP8, arithmetic intensity is 5,461 FLOP/B, over 9x above the dense FP8 ridge point of 591 FLOP/B.');
      t.mark();
    });
    s.step('End-to-end training MFU sits well below the 77% GEMM ceiling: Llama 3 405B reaches 38 to 41%, SmolLM3 ~30%, and DeepSeek-v3 MoE 20 to 30%.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Llama 3 hits 49 to 53% of the 77% BF16 GEMM ceiling; SmolLM3 sits at 39%, below the “roughly 50-55%” p. 161 gives for all.');
      t.mark();
    });
    s.step('Plan cluster budgets using achieved MFU (roughly 30%), never marketing peaks, because communication and non-matmul ops dominate.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'From about 75% in the kernel to 30% in training: 45 points lost. p. 161 blames mostly inter-node communication; it prints no breakdown.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 3: H100 Memory Hierarchy & nvbandwidth device_local_copy (pp. 162-165)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-mem-hierarchy');
    title(s, 'H100 memory hierarchy and device_local_copy bandwidth ramp (pp. 163 to 165)');
    const n = F.note(s, 'On-chip SRAM is fast but tiny (kilobytes to 50 MB); off-chip HBM3 is large (80 GB) yet roughly 10x slower than L1/SMEM aggregate.');

    const tiers = D.mem_tiers;
    // Representative read-off curve of p. 165 device_local_copy (latency -> L2 spike ~16 MiB -> HBM3 plateau ~1,519 GB/s)
    const copyPts = [
      [4, 0.2], [32, 1.5], [256, 12], [2048, 85], [16384, 52],
      [65536, 95], [131072, 180], [262144, 240], [1048576, 400],
      [8388608, 1380], [16777216, 1980], [67108864, 1440],
      [268435456, 1400], [536870912, 1519],
    ];

    const L = layer(s, (ctx, p) => {
      // Left: Inverted memory pyramid with log bandwidth bars
      const px = 42, py = 74, pw = 408, ph = 286;
      panel(ctx, px, py - 24, pw, ph + 54, { color: C.GREY_D, title: 'H100 SXM5 tiers (bandwidth vs capacity)', titleColor: C.WHITE, fill: '#0f131b', fillAlpha: 0.65 });
      const widths = [236, 266, 306, 366];
      const cx = px + pw / 2;
      tiers.forEach((tr, i) => {
        const y = py + 12 + i * 68;
        const w = widths[i];
        const hi = (p.st === 1 && i === 1) || (p.st === 2 && i === 2) || (p.st === 3 && i === 3);
        ctx.save();
        ctx.fillStyle = tr.color;
        ctx.globalAlpha *= hi ? 0.34 : 0.16;
        rrect(ctx, cx - w / 2, y, w, 52, 6);
        ctx.fill();
        ctx.strokeStyle = tr.color;
        ctx.lineWidth = hi ? 2.5 : 1.4;
        ctx.stroke();
        ctx.restore();
        tx(ctx, tr.name, cx, y + 18, { size: 12.2, color: tr.color, bold: true });
        tx(ctx, `${tr.cap_label}  |  ${tr.bw_label}`, cx, y + 37, { size: 10.6, color: C.GREY_A });
        if (i < 3) {
          vec(ctx, cx, y + 54, cx, y + 66, C.GREY_C, { width: 1.4, head: 5.5 });
        }
      });
      tx(ctx, 'SRAM tiers above, HBM3 DRAM below (p. 164 corrected agg. BW)', cx, py + ph + 14, { size: 10.6, color: C.GREY_C });

      // Right: nvbandwidth device_local_copy curve (p. 165)
      const rx = 514, ry = 74, rw = 414, rh = 248;
      const P = axes({
        x: rx, y: ry, w: rw, h: rh,
        logx: true, gridX: true,
        xr: [4, 536870912], yr: [0, 2200],
        xt: [4, 256, 16384, 1048576, 16777216, 536870912],
        yt: [0, 500, 1000, 1500, 2000],
        fx: v => (v < 1024 ? `${v}B` : (v < 1048576 ? `${v / 1024}K` : `${v / 1048576}M`)),
        fy: v => `${v}`,
        xlab: 'Message size (bytes, log scale)',
        ylab: 'Copy BW (GB/s)',
        ylabDx: 48,
      });
      P.draw(ctx);
      tx(ctx, 'device_local_copy curve (schematic of p. 165)', rx + rw / 2, ry - 18, { size: 12.6, color: C.WHITE, bold: true });

      // Dashed 1,519 GB/s read/write plateau line
      const p1519 = P.Y(1519);
      seg(ctx, rx, p1519, rx + rw, p1519, K.mem, { width: 1.4, dash: [5, 4] });
      tx(ctx, '1,519 GB/s read (~3.04 TB/s bidir)', rx + 6, p1519 + 14, { size: 10.6, color: K.mem, align: 'left' });

      // Shaded 50 MB L2 cache zone (place label cleanly left of the 16 MiB peak)
      fade(ctx, G(p, 2), () => {
        const l2x = P.X(4 * 1048576), l2x2 = P.X(50 * 1048576);
        ctx.save();
        ctx.fillStyle = K.base;
        ctx.globalAlpha *= 0.14;
        ctx.fillRect(l2x, ry, l2x2 - l2x, rh);
        ctx.restore();
        const pkX = P.X(16777216), pkY = P.Y(1980);
        seg(ctx, l2x - 8, pkY, pkX - 6, pkY, K.base, { width: 1.2, dash: [3, 3] });
        ml(ctx, 'L2 resident spike\n(~16 MiB, ~2 TB/s)', l2x - 14, pkY, { size: 10.2, color: K.base, bold: true, align: 'right' });
      });

      const drawU = p.st === 0 ? 1.0 : clamp(0.45 + 0.55 * G(p, 1));
      withClip(ctx, P, () => {
        polyline(ctx, P, copyPts, K.loss, { width: 2.6, u: drawU, dots: true, r: 3 });
      });

      // Bottom summary card
      facts(ctx, 514, 384, 414, [
        ['nvbandwidth mean read (8 GPUs)', '1,519.14 GB/s', K.loss],
        ['Read + write bidirectional HBM3', '3.038 TB/s (90.7%)', K.ok],
      ], { color: K.loss, lh: 22, size: 12.2 });
    }, { st: 0 });

    s.step('H100 organizes memory from fast private registers down to 80 GB of off-chip HBM3, trading speed against capacity at every step.', t => {
      t.mark();
    });
    s.step('L1/SMEM combines 256 KB SRAM per SM; ~31 TB/s is the aggregate bandwidth across all 132 SMs (128 B/cyc at 1.83 GHz), not per SM.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Keeping tiles inside registers and SMEM multiplies effective bandwidth nearly 10x relative to fetching every intermediate from HBM3.');
      t.mark();
    });
    s.step('Small transfers below 1 MiB are latency-bound; near 16 MiB the copy fits inside the 50 MB L2 cache and spikes toward 2,000 GB/s.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Page 165 summarizes a monotonic rise, yet the plotted curve clearly peaks inside the 50 MB L2 before dropping to HBM3.');
      t.mark();
    });
    s.step('Above 50 MiB, buffers spill to HBM3 and settle at 1,519 GB/s read (3.038 TB/s read plus write, 90.7% of the 3.35 TB/s spec).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Operator fusion targets this HBM3 wall: any extra read or write between kernels pays the 3 TB/s ceiling instead of 31 TB/s SRAM.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 4: Flash Attention tiling vs standard O(S^2) materialization
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-flash-attn');
    title(s, 'Flash Attention: O(S) peak capacity vs tile-dependent HBM traffic (p. 164)');
    const n = F.note(s, 'Standard attention materializes S x S matrices in HBM; Flash Attention keeps tiles in SMEM using online softmax rescaling.');

    const attn = D.attn_curves;
    const L = layer(s, (ctx, p) => {
      // Top-left: Standard unfused pipeline
      const sx = 38, sy = 56, sw = 420, sh = 128;
      panel(ctx, sx, sy, sw, sh, { color: K.spike, title: 'Unfused standard attention (3 HBM passes)', titleColor: K.spike, fill: K.spike, fillAlpha: 0.05 });
      pill(ctx, sx + 66, sy + 64, 96, 40, 'Q @ K^{T}', K.base, { size: 12 });
      vec(ctx, sx + 116, sy + 64, sx + 150, sy + 64, K.spike, { width: 1.8, head: 7 });
      pill(ctx, sx + 206, sy + 64, 108, 40, 'S -> HBM', K.spike, { size: 11.8 });
      vec(ctx, sx + 262, sy + 64, sx + 296, sy + 64, K.spike, { width: 1.8, head: 7 });
      pill(ctx, sx + 354, sy + 64, 110, 40, 'softmax -> P', K.loss, { size: 11.4 });
      tx(ctx, 'Writes & reads full S x S matrix: O(S^{2}) capacity & traffic', sx + sw / 2, sy + 108, { size: 11.2, color: K.spike });

      // Bottom-left: Flash Attention tiled SRAM kernel
      const fx = 38, fy = 200, fw = 420, fh = 186;
      panel(ctx, fx, fy, fw, fh, { color: K.cand, title: 'Flash Attention (tiled online softmax in SMEM)', titleColor: K.cand, fill: K.cand, fillAlpha: 0.06 });
      // Tile matrix visual
      const mx = fx + 22, my = fy + 40, ts = 26;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const active = (p.st === 0 && r === 1 && c === 2) ||
            (p.st === 1 && r === 1 && c <= 1) ||
            (p.st === 2 && r === 1 && c === 2) ||
            (p.st === 3 && r === 1 && c === 3) ||
            (p.st >= 4 && r <= 2);
          ctx.save();
          ctx.fillStyle = active ? K.cand : '#1b222d';
          ctx.globalAlpha *= active ? (c === Math.min(3, Math.max(0, Math.floor(p.st))) && r === 1 ? 0.92 : 0.42) : 0.7;
          rrect(ctx, mx + c * (ts + 3), my + r * (ts + 3), ts, ts, 3);
          ctx.fill();
          ctx.restore();
        }
      }
      tx(ctx, 'S_{ij} tiles stay in SMEM', mx + 57, my + 128, { size: 10.6, color: K.cand });

      // Online softmax running state equations
      const ex = fx + 162;
      tx(ctx, 'Running row state:', ex, fy + 52, { size: 11.8, color: C.WHITE, align: 'left', bold: true });
      tx(ctx, 'm_{new} = max(m_{i}, max(S_{ij}))', ex, fy + 76, { size: 11.8, color: K.lr, align: 'left', font: 'math' });
      tx(ctx, 'α = exp(m_{i} − m_{new})', ex, fy + 100, { size: 11.8, color: K.hi, align: 'left', font: 'math' });
      tx(ctx, 'l_{i} ← α · l_{i} + Σ exp(S_{ij} − m_{new})', ex, fy + 124, { size: 11.6, color: K.cand, align: 'left', font: 'math' });
      tx(ctx, 'O_{i} ← α · O_{i} + P_{ij} V_{j}', ex, fy + 148, { size: 11.8, color: K.ok, align: 'left', font: 'math' });
      tx(ctx, 'Output: O_{i} / l_{i} written once', ex, fy + 170, { size: 11.0, color: C.GREY_B, align: 'left' });

      // Right: Log-log HBM traffic vs sequence length S (BH=32, d=128, BF16)
      const px = 524, py = 64, pw = 408, ph = 290;
      const P = axes({
        x: px, y: py, w: pw, h: ph,
        logx: true, logy: true, gridX: true,
        xr: [512, 32768], yr: [0.01, 700],
        xt: [512, 1024, 2048, 4096, 8192, 16384, 32768],
        yt: [0.01, 0.1, 1, 10, 100],
        fx: v => (v < 1024 ? `${v}` : `${v / 1024}k`),
        fy: v => (v < 1 ? `${v}` : `${v}`),
        xlab: 'Sequence length S (BH = 32, d = 128, BF16)',
        ylab: 'HBM traffic (GB, log)',
        ylabDx: 48,
      });
      P.draw(ctx);
      tx(ctx, 'Exact uncached HBM traffic vs O(S) floor', px + pw / 2, py - 14, { size: 12.6, color: C.WHITE, bold: true });

      const drawProg = p.st === 0 ? 1.0 : clamp(0.4 + 0.6 * G(p, 1));
      withClip(ctx, P, () => {
        polyline(ctx, P, attn.map(a => [a.s, a.std_fp32_sp_gb]), K.spike, { width: 2.3, dash: [6, 3], u: drawProg });
        polyline(ctx, P, attn.map(a => [a.s, a.std_gb]), K.loss, { width: 2.3, u: drawProg });
        polyline(ctx, P, attn.map(a => [a.s, a.flash128_gb]), K.cand, { width: 2.6, u: drawProg, dots: true, r: 3 });
        fade(ctx, G(p, 3), () => {
          polyline(ctx, P, attn.map(a => [a.s, a.ideal_os_gb]), K.ok, { width: 2.2, dash: [4, 4] });
        });
      });

      // Two-row legend under left panel so it never collides with bottom-right facts card
      legend(ctx, 44, 412, [
        { label: 'Std (FP32 S,P)', color: K.spike, dash: [6, 3] },
        { label: 'Std (BF16 S,P)', color: K.loss },
      ], { gap: 28, size: 11.8 });
      legend(ctx, 44, 436, [
        { label: 'Flash B_{r}=128 (2x less)', color: K.cand },
        { label: 'Ideal O(S) Q,K,V,O floor', color: K.ok, dash: [4, 4] },
      ], { gap: 18, size: 11.8 });

      // Peak capacity comparison pill
      fade(ctx, G(p, 4), () => {
        facts(ctx, 524, 398, 408, [
          ['S=16k std FP32 cap (1 matrix)', '34.9 GB (OOM at 32k)', K.spike],
          ['S=16k Flash peak cap (Q,K,V,O,LSE)', '0.539 GB (O(S))', K.ok],
        ], { color: K.ok, lh: 22, size: 11.4 });
      });
    }, { st: 0 });

    s.step('Standard attention writes the S x S score and probability matrices to HBM; Flash Attention tiles Q, K, and V through on-chip SRAM.', t => {
      t.mark();
    });
    s.step('Online softmax tracks a running row maximum mᵢ and normalizer lᵢ, rescaling the accumulator Oᵢ as each new K, V tile arrives.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Rescaling by exp(m_{i} minus m_{new}) matches full-matrix softmax to machine precision (rel. err 5.7e-16 in float64 on our CPU test).');
      t.mark();
    });
    s.step('Crucial nuance: uncached HBM traffic scales as S² d / Bᵣ, saving a factor 2 Bᵣ / d over BF16 standard attention (2x at Bᵣ=128).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'At B_{r}=64, d=128, re-reading K and V cancels the BF16 score saving; larger tiles (B_{r}=128, 256) and L2 hits drive real speedups.');
      t.mark();
    });
    s.step('The dashed green line shows the ideal O(S) floor (reading Q, K, V and writing O once); L2 residency pulls real kernels toward it.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'At S=16k and BH=32, FP32 standard attention moves 138 GB while Flash B_{r}=128 moves 34.6 GB and the O(S) floor is 0.539 GB.');
      t.mark();
    });
    s.step('What strictly drops from O(S²) to O(S) is peak HBM capacity allocated: 34.9 GB down to 0.539 GB at S=16k, avoiding OOM entirely.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Remember both effects when reading p. 164: O(S) holds for memory capacity and fused intermediate writes, while traffic scales as S^{2} d^{2} / M.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 5: H100 Roofline Model (theoretical vs achieved, BF16 vs FP8)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-roofline');
    title(s, 'H100 SXM5 Roofline: theoretical vs achieved ceilings and ridge points (pp. 165 to 167)');
    const n = F.note(s, 'A kernel below the ridge point is memory-bound (reduce bytes); above the ridge point it is compute-bound (use faster Tensor Cores).');

    const L = layer(s, (ctx, p) => {
      const px = 76, py = 64, pw = 576, ph = 326;
      const P = axes({
        x: px, y: py, w: pw, h: ph,
        logx: true, logy: true, gridX: true,
        xr: [1, 10000], yr: [1, 5000],
        xt: [1, 10, 100, 300, 1000, 10000],
        yt: [1, 10, 100, 500, 1000, 2000, 4000],
        fx: v => `${v}`,
        fy: v => `${v}`,
        xlab: 'Arithmetic Intensity (FLOPs / byte, log scale)',
        ylab: 'Performance (TFLOPS, log scale)',
        ylabDx: 52,
      });
      P.draw(ctx);

      function roofPts(peak, bw, xMin = 1, xMax = 10000) {
        const ridge = peak / bw;
        return [[xMin, Math.min(peak, bw * xMin)], [ridge, peak], [xMax, peak]];
      }

      // Shaded memory-bound vs compute-bound background zones
      ctx.save();
      ctx.fillStyle = K.spike;
      ctx.globalAlpha *= 0.045;
      ctx.fillRect(px, py, P.X(295.2) - px, ph);
      ctx.fillStyle = K.base;
      
      ctx.fillRect(P.X(295.2), py, px + pw - P.X(295.2), ph);
      ctx.restore();
      tx(ctx, 'MEMORY-BOUND', (px + P.X(295.2)) / 2, py + 18, { size: 11, color: K.spike, bold: true });
      tx(ctx, 'COMPUTE-BOUND', P.X(3400), py + 18, { size: 11, color: K.base, bold: true });

      withClip(ctx, P, () => {
        // Theoretical BF16 (989 TF, 3.35 TB/s)
        polyline(ctx, P, roofPts(989, 3.35), K.base, { width: 2.6 });
        // Achieved BF16 (720 TF, 3.038 TB/s measured)
        fade(ctx, G(p, 1), () => {
          polyline(ctx, P, roofPts(720, 3.038), K.cand, { width: 2.4, dash: [6, 3] });
        });
        // FP8 dense (1,979 TF) & sparse (3,958 TF) ceilings
        fade(ctx, G(p, 3), () => {
          polyline(ctx, P, roofPts(1979, 3.35), K.lr, { width: 2.2 });
          polyline(ctx, P, roofPts(3958, 3.35), K.spike, { width: 1.8, dash: [4, 4] });
        });
      });

      // Ridge point dashed guide and label (dots drawn in final pass below)
      const rTheo = 989 / 3.35;
      const rAch = 720 / 3.038;
      seg(ctx, P.X(rTheo), P.Y(989), P.X(rTheo), py + ph, K.hi, { width: 1.2, dash: [3, 4] });
      tx(ctx, '295.2', P.X(rTheo) + 8, py + ph - 12, { size: 10.6, color: K.hi, font: 'mono', align: 'left' });

      // Plotted kernels: 3-pass draw order (leaders -> pills/labels -> dots) so zero pill can hide a dot.
      const kernels = [
        { name: 'LayerNorm', ai: 2.5, tf: 7.5, col: K.loss, st: 0, mode: 'text', lx: 150, ly: 324 },
        { name: 'Std attn 4k', ai: 62.1, tf: 190, col: K.spike, st: 2, px: 396, py: 224, pw: 78, ph: 19 },
        { name: 'Flash B_{r}=128', ai: 124.2, tf: 360, col: K.cand, st: 2, px: 274, py: 148, pw: 94, ph: 19 },
        { name: 'Llama 70B BF16', ai: 2731, tf: 729.4, col: K.base, st: 0, px: 500, py: 188, pw: 104, ph: 19 },
        { name: 'FP8 scaled_mm', ai: 5461, tf: 1334, col: K.ok, st: 3, px: 530, py: 110, pw: 98, ph: 19 },
        { name: 'FP8 TE.Linear', ai: 5461, tf: 1029.1, col: K.lr, st: 3, px: 582, py: 234, pw: 96, ph: 19 },
      ];
      // Pass 1: leaders
      kernels.forEach(kn => {
        if (kn.mode === 'text') return;
        fade(ctx, kn.st === 0 ? 1.0 : G(p, kn.st), () => {
          seg(ctx, P.X(kn.ai), P.Y(kn.tf), kn.px, kn.py, kn.col, { width: 1.1 });
        });
      });
      // Pass 2: backdrop pills and plain labels
      fade(ctx, G(p, 1), () => {
        pill(ctx, P.X(rAch) - 70, P.Y(720) - 24, 78, 19, '237.0 (ach)', K.cand, { size: 9.8, bg: '#090b10', width: 1 });
      });
      kernels.forEach(kn => {
        fade(ctx, kn.st === 0 ? 1.0 : G(p, kn.st), () => {
          if (kn.mode === 'text') {
            tx(ctx, kn.name, kn.lx, kn.ly, { size: 10.6, color: kn.col, align: 'left' });
          } else {
            pill(ctx, kn.px, kn.py, kn.pw, kn.ph, kn.name, kn.col, { size: 9.8, bg: '#090b10', width: 1 });
          }
        });
      });
      // Pass 3: all data dots strictly on top
      dot(ctx, P.X(rTheo), P.Y(989), K.hi, 5.5);
      fade(ctx, G(p, 1), () => {
        dot(ctx, P.X(rAch), P.Y(720), K.cand, 5);
      });
      kernels.forEach(kn => {
        fade(ctx, kn.st === 0 ? 1.0 : G(p, kn.st), () => {
          dot(ctx, P.X(kn.ai), P.Y(kn.tf), kn.col, 5.5);
        });
      });

      // Right-hand side readout panel
      const rx = 678, rw = 258;
      facts(ctx, rx, 64, rw, [
        ['BF16 theo ridge', '295.2 FLOP/B', K.hi],
        ['BF16 ach / 3.35', '214.9 FLOP/B', K.cand],
        ['BF16 ach / 3.04', '237.0 FLOP/B', K.cand],
        ['FP8 dense ridge', '590.7 FLOP/B', K.lr],
        ['FP8 sparse ridge', '1,181.5 FLOP/B', K.spike],
      ], { title: 'H100 ridge points', color: K.hi, lh: 24, size: 11.4 });

      fade(ctx, G(p, 4), () => {
        facts(ctx, rx, 244, rw, [
          ['(8192)^{3} BF16 AI', '2,731 FLOP/B', K.base],
          ['(8192)^{3} FP8 AI', '5,461 FLOP/B', K.ok],
          ['Margin vs dense', '9.2x compute', K.ok],
        ], { title: 'Llama 70B square GEMM', color: K.ok, lh: 24, size: 11.4 });
      });

      legend(ctx, 76, 448, [
        { label: 'BF16 theo (989 TF, 3.35 TB/s)', color: K.base },
        { label: 'BF16 ach (720 TF, 3.04 TB/s)', color: K.cand, dash: [6, 3] },
        { label: 'FP8 dense (1,979 TF)', color: K.lr },
        { label: 'FP8 sparse (3,958 TF)', color: K.spike, dash: [4, 4] },
      ], { gap: 18, size: 11.8 });
    }, { st: 0 });

    s.step('The Roofline plots P = min(Ppeak, BW · AI) on log-log axes; the bend at AI* = Ppeak / BW separates memory-bound from compute-bound kernels.', t => {
      t.mark();
    });
    s.step('Replacing theoretical specs (989 TF, 3.35 TB/s) with achieved ceilings (720 TF, 3.04 TB/s) shifts the BF16 ridge point from 295.2 to 237.0 FLOP/B.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'A realistic ceiling prevents chasing phantom headroom: the vertical gap from a plotted point to the achieved roof is what fusion or tuning can win.');
      t.mark();
    });
    s.step('Unfused 4k attention sits near AI = 62 FLOP/B (memory-bound); SRAM tiling with Bᵣ=128 doubles AI toward 124 FLOP/B, moving right up the slope.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'On the memory-bound slope, doubling compute speed gives zero speedup; only reducing bytes transferred moves a kernel upward.');
      t.mark();
    });
    s.step('FP8 doubles the compute ceiling to 1,979 TF dense (ridge 590.7 FLOP/B), placing both TE.Linear and torch._scaled_mm far inside the compute zone.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Both calls move the same bytes for the same (8192)^{3} product, so the p. 161 gap between them comes from the kernels, not from HBM bandwidth.');
      t.mark();
    });
    s.step('Check arithmetic intensity before optimizing: AI = 2,731 (BF16) and 5,461 (FP8) sit over 9x past the respective dense ridge points.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      say(t, n, 'Use the interactive Roofline explorer below to test arbitrary GPU generations, precisions, and GEMM shapes.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 6: Outside the GPU: AWS p5 PCIe topology & NUMA affinity (pp. 168-173)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-pcie-numa');
    title(s, 'AWS p5 CPU-to-GPU topology: PCIe Gen4 x8 bottleneck and NUMA affinity (pp. 168 to 173)');
    const n = F.note(s, 'Each CPU socket connects to four PCIe switches over Gen4 x8 (15.75 GB/s), throttling CPU-GPU transfers below the Gen5 x16 GPU link.');

    const h2dPts = [
      [4, 0.005], [32, 0.04], [256, 0.25], [2048, 1.5], [16384, 5.2],
      [65536, 9.6], [131072, 12.2], [1048576, 13.9], [8388608, 14.2],
      [67108864, 14.2], [536870912, 14.2],
    ];

    const L = layer(s, (ctx, p) => {
      // Left: Simplified 2-NUMA-socket AWS p5 topology diagram
      const tx0 = 36, ty0 = 56, tw0 = 492, th0 = 368;
      panel(ctx, tx0, ty0, tw0, th0, { color: C.GREY_D, title: 'AWS p5.48xlarge (dual AMD EPYC 7R13)', titleColor: C.WHITE, fill: '#0f131b', fillAlpha: 0.65 });

      // NUMA 0 & NUMA 1 CPU boxes
      const c0x = tx0 + 132, c1x = tx0 + 360, cyCpu = ty0 + 62;
      const numaBad = Bt(p, 2, 2);
      panel(ctx, c0x - 84, cyCpu - 22, 168, 44, { color: K.ok, fill: K.ok, fillAlpha: 0.14 });
      tx(ctx, 'NUMA 0 (48 cores)', c0x, cyCpu - 5, { size: 11.4, color: K.ok, bold: true });
      tx(ctx, 'Local dist: 10', c0x, cyCpu + 12, { size: 10.6, color: C.GREY_A, font: 'mono' });

      panel(ctx, c1x - 84, cyCpu - 22, 168, 44, { color: numaBad > 0.1 ? K.spike : K.base, fill: numaBad > 0.1 ? K.spike : K.base, fillAlpha: 0.12 + 0.1 * numaBad });
      tx(ctx, 'NUMA 1 (48 cores)', c1x, cyCpu - 5, { size: 11.4, color: numaBad > 0.1 ? K.spike : K.base, bold: true });
      tx(ctx, 'Remote dist: 32', c1x, cyCpu + 12, { size: 10.6, color: numaBad > 0.1 ? K.spike : C.GREY_A, font: 'mono' });

      // Infinity Fabric bridge between sockets
      seg(ctx, c0x + 86, cyCpu, c1x - 86, cyCpu, numaBad > 0.1 ? K.spike : C.GREY_B, { width: 2.2 + 1.4 * numaBad, dash: [4, 3] });
      ml(ctx, 'Infinity\nFabric', (c0x + c1x) / 2, cyCpu - 18, { size: 9.8, color: numaBad > 0.1 ? K.spike : C.GREY_C });

      // PCIe Switches (showing 2 switches per socket for clarity)
      const swPos = [tx0 + 78, tx0 + 186, tx0 + 306, tx0 + 414];
      const swY = ty0 + 184;
      swPos.forEach((sx, i) => {
        const cpuX = i < 2 ? c0x : c1x;
        const isHot = i === 0;
        const bCol = isHot ? K.spike : C.GREY_C;
        seg(ctx, cpuX, cyCpu + 24, sx, swY - 22, bCol, { width: isHot ? 3.2 : 1.5 });
        pill(ctx, sx, swY, 84, 38, 'PCIe Sw', isHot ? K.loss : C.GREY_B, { size: 11.2 });
        if (i === 0) {
          ml(ctx, 'Gen4 x8\n15.75 GB/s', tx0 + 16, ty0 + 112, { size: 9.6, color: K.spike, bold: true, align: 'left' });
        }

        // EFA side stub placed slightly right/below switch line so nothing collides
        pill(ctx, sx + 22, swY - 34, 38, 16, '4xEFA', K.lr, { size: 8.4, width: 1 });
        // Gen5 x16 hop to H100 GPU
        const gpuY = ty0 + 260;
        seg(ctx, sx, swY + 20, sx, gpuY - 20, isHot ? K.cand : C.GREY_B, { width: isHot ? 3.4 : 1.6 });
        if (i === 0) ml(ctx, 'Gen5 x16\n63.02 GB/s', sx + 10, (swY + gpuY) / 2 - 2, { size: 9.6, color: K.cand, align: 'left' });
        pill(ctx, sx, gpuY, 72, 36, `GPU ${i < 2 ? i : i + 4}`, isHot ? K.hi : K.base, { size: 11.4 });
      });

      // NVSwitch bar linking all GPUs
      const nvY = ty0 + 314;
      panel(ctx, tx0 + 38, nvY - 14, tw0 - 76, 28, { color: K.cand, fill: K.cand, fillAlpha: 0.14 });
      tx(ctx, '4x NVSwitch fabric (NVLink 4.0: 900 GB/s bidir per GPU)', tx0 + tw0 / 2, nvY, { size: 11, color: K.cand, bold: true });
      swPos.forEach(sx => seg(ctx, sx, ty0 + 280, sx, nvY - 15, K.cand, { width: 2 }));

      // Cross-NUMA bad path arrow overlay on step 2 (label in clean bottom slot below NVSwitch bar)
      fade(ctx, numaBad, () => {
        ctx.save();
        ctx.strokeStyle = K.spike;
        ctx.lineWidth = 2.4;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(c1x - 42, cyCpu + 22);
        ctx.quadraticCurveTo(c0x + 70, cyCpu + 58, swPos[0] + 10, swY - 20);
        ctx.stroke();
        ctx.restore();
        pill(ctx, tx0 + tw0 / 2, ty0 + 349, 266, 22, 'Remote NUMA node: distance 32 vs 10', K.spike, { size: 10.6, bg: '#0b0d12', width: 1.3 });
      });

      // Step 4: the two CPU-to-GPU paths side by side, drawn over the p5 diagram
      fade(ctx, G(p, 3), () => {
        ctx.save();
        ctx.fillStyle = '#0b0e14';
        ctx.fillRect(tx0 + 3, ty0 + 3, tw0 - 6, th0 - 6);
        ctx.restore();
        const row = (y, head, col, nodes, hops) => {
          tx(ctx, head, tx0 + 24, y - 44, { size: 12.5, color: col, bold: true, align: 'left' });
          nodes.forEach(([x, w, lab, c]) => pill(ctx, tx0 + x, y, w, 40, lab, c, { size: 11.4 }));
          hops.forEach(([x1, x2, lab, w]) => {
            seg(ctx, tx0 + x1, y, tx0 + x2, y, col, { width: w });
            ml(ctx, lab, tx0 + (x1 + x2) / 2, y + 40, { size: 10.6, color: col, bold: true });
          });
        };
        row(ty0 + 112, 'x86 + H100 (AWS p5): two PCIe hops through one switch', K.spike,
          [[72, 92, 'x86 CPU', K.base], [246, 92, 'PCIe Sw', K.loss], [420, 92, 'H100', K.hi]],
          [[118, 200, 'Gen4 x8\n15.75 GB/s per way', 2], [292, 374, 'Gen5 x16\n63.02 GB/s per way', 4]]);
        row(ty0 + 262, 'Grace Hopper (p. 173): one CPU per GPU, no PCIe in between', K.ok,
          [[72, 92, 'Grace CPU', K.base], [420, 92, 'Hopper GPU', K.hi]],
          [[118, 374, 'NVLink-C2C, 900 GB/s bidirectional\n(450 GB/s per way)', 12]]);
      });

      // Right: host_to_device_memcpy_ce measured ramp (p. 171)
      const rx = 594, ry = 74, rw = 336, rh = 216;
      const P = axes({
        x: rx, y: ry, w: rw, h: rh,
        logx: true, gridX: true,
        xr: [4, 536870912], yr: [0, 17],
        xt: [4, 256, 16384, 1048576, 536870912],
        yt: [0, 4, 8, 12, 16],
        fx: v => (v < 1024 ? `${v}B` : (v < 1048576 ? `${v / 1024}K` : `${v / 1048576}M`)),
        fy: v => `${v}`,
        xlab: 'Transfer size (bytes)',
        ylab: 'H2D BW (GB/s)',
        ylabDx: 40,
      });
      P.draw(ctx);
      tx(ctx, 'host_to_device_memcpy_ce (p. 171)', rx + rw / 2, ry - 18, { size: 12.2, color: C.WHITE, bold: true });
      seg(ctx, rx, P.Y(15.754), rx + rw, P.Y(15.754), K.spike, { width: 1.4, dash: [5, 4] });
      tx(ctx, 'Gen4 x8 spec (15.75 GB/s)', rx + 6, P.Y(15.754) - 10, { size: 10.2, color: K.spike, align: 'left' });
      withClip(ctx, P, () => {
        polyline(ctx, P, h2dPts, K.loss, { width: 2.5, u: p.st === 0 ? 1 : clamp(0.4 + 0.6 * G(p, 1)), dots: true, r: 2.8 });
      });

      // Bottom-right facts comparing PCIe Gen4/Gen5 vs Grace Hopper NVLink-C2C
      facts(ctx, 558, 344, 372, [
        ['Measured H2D plateau', '14.2 GB/s (90.1%)', K.loss],
        ['CPU-GPU RTT (prose / axis slip)', '1.4 us (axis: 1.4k)', K.spike],
        ['Grace Hopper NVLink-C2C', '900 GB/s (7x PCIe)', K.ok],
      ], { title: 'CPU-GPU link metrics (pp. 171 to 173)', color: p.st >= 3 ? K.ok : K.lr, lh: 22, size: 11.4 });
    }, { st: 0 });

    s.step('AWS p5 routes CPU to GPU through two PCIe hops: Gen4 x8 (15.75 GB/s) to the switch, then Gen5 x16 (63.02 GB/s) to the H100.', t => {
      t.mark();
    });
    s.step('Because the narrower hop sets the ceiling, nvbandwidth host_to_device_memcpy_ce saturates at 14.2 GB/s (90.1% of Gen4 x8).', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Small messages stay latency-bound near 1.4 microseconds round trip; note p. 172 mislabels its y-axis 0k to 1.4k microseconds (1,000x unit slip).');
      t.mark();
    });
    s.step('Pinning a GPU process to the remote CPU socket forces traffic across AMD Infinity Fabric, raising the reported NUMA distance from 10 to 32. That is a firmware rating, not a measured latency.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Check numactl --hardware and align DataLoader workers and NCCL threads with each GPU local socket.');
      t.mark();
    });
    s.step('Grace Hopper replaces the PCIe lanes between CPU and GPU with NVLink-C2C (900 GB/s bidirectional vs 128 GB/s for PCIe Gen5 x16) and pairs one CPU with each GPU.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'On x86+Hopper nodes, keep host transfers off the critical path and batch launches so the 1.4 us hop never starves Tensor Cores.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 7: CUDA Graphs, MoE CPU-GPU sync, and local Apple M3 Max timing
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-cuda-graphs');
    title(s, 'Launch overhead: eager MoE sync stalls vs CUDA Graphs and CPU batching (pp. 172 to 173)');
    const n = F.note(s, 'Launching thousands of tiny kernels with host sync points exposes microseconds of round-trip latency between every GPU burst.');

    const bench = D.dispatch_bench;
    const L = layer(s, (ctx, p) => {
      // Top timeline panel: Eager + MoE sync vs CUDA Graph / fused routing
      const tx0 = 40, ty0 = 54, tw0 = 880, th0 = 192;
      panel(ctx, tx0, ty0, tw0, th0, { color: C.GREY_D, title: 'Execution timeline schematic: launch latency & host sync gaps', titleColor: C.WHITE, fill: '#0f131b', fillAlpha: 0.7 });

      // Row 1: Eager eager launches + sync bubbles
      const rx0 = tx0 + 132, maxW = tw0 - 156;
      ml(ctx, 'Eager MoE\n(1,043 kernels)', tx0 + 66, ty0 + 66, { size: 11.2, color: K.spike, bold: true });
      let cx = rx0;
      const showEager = p.st === 0 ? 1.0 : 1.0;
      for (let i = 0; i < 8; i++) {
        // CPU launch arrow / gap
        ctx.save();
        ctx.fillStyle = K.spike;
        ctx.globalAlpha *= 0.25;
        ctx.fillRect(cx, ty0 + 52, 24, 28);
        ctx.restore();
        tx(ctx, 'gap', cx + 12, ty0 + 66, { size: 8.8, color: K.spike });
        cx += 25;
        // GPU tiny kernel burst
        ctx.save();
        ctx.fillStyle = K.base;
        ctx.globalAlpha *= 0.85 * showEager;
        rrect(ctx, cx, ty0 + 52, 46, 28, 3);
        ctx.fill();
        ctx.restore();
        tx(ctx, `K${i + 1}`, cx + 23, ty0 + 66, { size: 10.2, color: '#091018', bold: true });
        cx += 48;
        if (i === 2 || i === 5) {
          // Host sync barrier
          ctx.save();
          ctx.fillStyle = K.hi;
          ctx.globalAlpha *= 0.9;
          ctx.fillRect(cx, ty0 + 48, 32, 36);
          ctx.restore();
          tx(ctx, 'sync', cx + 16, ty0 + 66, { size: 9.2, color: '#090909', bold: true });
          cx += 34;
        }
      }
      tx(ctx, '67 CPU-GPU syncs', rx0 + maxW - 10, ty0 + 96, { size: 10.4, color: K.hi, align: 'right' });

      // Row 2: CUDA Graph / fused routing
      const r2y = ty0 + 128;
      const rev2 = p.st === 0 ? 0.92 : clamp(0.35 + 0.65 * G(p, 1));
      ml(ctx, 'Fewer launches\nand syncs', tx0 + 66, r2y + 14, { size: 11.2, color: K.ok, bold: true });
      ctx.save();
      ctx.fillStyle = K.lr;
      ctx.globalAlpha *= 0.85;
      rrect(ctx, rx0, r2y, 28, 28, 3);
      ctx.fill();
      ctx.restore();
      tx(ctx, 'go', rx0 + 14, r2y + 14, { size: 10, color: '#090909', bold: true });
      let gx = rx0 + 31;
      for (let i = 0; i < 8; i++) {
        ctx.save();
        ctx.fillStyle = K.ok;
        ctx.globalAlpha *= 0.88 * rev2;
        rrect(ctx, gx, r2y, 44, 28, 3);
        ctx.fill();
        ctx.restore();
        tx(ctx, `K${i + 1}`, gx + 22, r2y + 14, { size: 10.2, color: '#091208', bold: true });
        gx += 46;
      }
      // Saved wall-time bracket
      const savedX0 = gx + 10, savedX1 = cx - 4;
      if (savedX1 > savedX0 + 40 && rev2 > 0.6) {
        vec(ctx, savedX0, r2y + 14, savedX1, r2y + 14, K.cand, { width: 1.8, head: 7 });
        tx(ctx, 'time saved (schematic)', (savedX0 + savedX1) / 2, r2y + 34, { size: 10.6, color: K.cand, bold: true });
      }

      // Bottom-left: DeepSeek MoE MakoGenerate counts (pp. 172-173)
      facts(ctx, 40, 266, 368, [
        ['Kernel launches', '1,043 -> 533 (-48.9%)', K.base],
        ['CPU-GPU sync points', '67 -> 3 (-95.5% cnt)', K.hi],
        ['Book overhead claim', '-97% sync overhead', K.lr],
        ['End-to-end latency', '-44% latency', K.ok],
      ], { title: 'DeepSeek MoE routing fix (pp. 172 to 173)', color: K.cand, lh: 25, size: 11.4 });

      // Bottom-right: Real Apple M3 Max CPU dispatch-vs-batched micro-benchmark
      const bx = 468, by = 278, bw = 450, bh = 148;
      const P = axes({
        x: bx, y: by, w: bw, h: bh,
        xr: [0, 4], yr: [0, 0.28],
        xt: [], yt: [0, 0.1, 0.2],
        fy: v => `${v.toFixed(1)}`,
        ylab: 'Median ms',
        ylabDx: 44,
      });
      P.draw(ctx);
      tx(ctx, 'Local Apple M3 Max CPU analogue: eager loop vs torch.bmm (n=30)', bx + bw / 2, by - 14, { size: 11.4, color: C.WHITE, bold: true });

      const bg = 16, gw = (bw - bg * 5) / 4;
      const bShow = regrow(p, 1, 2, 0);
      bench.forEach((it, i) => {
        const x0 = bx + bg + i * (gw + bg);
        const w2 = (gw - 4) / 2;
        const ye = P.Y(it.eager_med_ms * bShow), yb = P.Y(it.batch_med_ms * bShow);
        ctx.save();
        ctx.fillStyle = K.spike; ctx.globalAlpha *= 0.85;
        rrect(ctx, x0, ye, w2, P.Y(0) - ye, 3); ctx.fill();
        ctx.fillStyle = K.ok; ctx.globalAlpha *= 0.88 / 0.85;
        rrect(ctx, x0 + w2 + 4, yb, w2, P.Y(0) - yb, 3); ctx.fill();
        ctx.restore();
        tx(ctx, `${it.speedup.toFixed(2)}x`, x0 + gw / 2, ye - 10, { size: 10.6, color: K.hi, font: 'mono', bold: true });
        tx(ctx, `${it.n_ops}x${it.dim}`, x0 + gw / 2, by + bh + 15, { size: 10.4, color: C.GREY_A, font: 'mono' });
      });
      legend(ctx, bx + 14, by + bh + 34, [
        { label: 'Eager torch.mm loop', color: K.spike, swatch: true },
        { label: 'Single torch.bmm', color: K.ok, swatch: true },
      ], { gap: 16, size: 11 });
    }, { st: 0 });

    s.step('In eager mode, every small kernel pays CPU-to-GPU launch overhead; MoE host sync barriers stall the entire GPU stream.', t => {
      t.mark();
    });
    s.step('CUDA Graphs capture the launch sequence once and replay it in a single command, packing GPU kernels tightly back to back.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'A different fix, no CUDA Graph: MakoGenerate restructured MoE routing and cut launches from 1,043 to 533 and sync points from 67 to 3 (-95.5% count; 97% overhead cited).');
      t.mark();
    });
    s.step('On our Apple M3 Max CPU (ATen dispatch analogue, 30 runs), batching 128 tiny 32x32 matmuls into torch.bmm runs 2.08x faster.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Note: CPU dispatch measures Python/ATen overhead rather than PCIe round trips, so we report it strictly as a local analogue.');
      t.mark();
    });
    s.step('When individual matmuls grow to 64x64, arithmetic dominates dispatch and the speedup shrinks from 2.08x to 1.57x.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      say(t, n, 'Always ask whether a kernel is launch-bound or compute-bound: CUDA Graphs rescue small decode and MoE steps, not large prefill GEMMs.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 8: Intra-node GPU-GPU paths & NVLink SHARP (pp. 173-179)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-intranode-paths');
    title(s, 'Intra-node GPU-to-GPU paths: SHM vs EFA GDRDMA vs NVLink 4.0 (pp. 173 to 179)');
    const n = F.note(s, 'Accidentally setting NCCL_P2P_DISABLE=1 drops GPU-GPU bandwidth from 365 GB/s NVLink down to 38 GB/s EFA or 3.24 GB/s CPU SHM.');

    const intra = D.intranode;
    const L = layer(s, (ctx, p) => {
      // Left: Three stacked path diagrams from GPU 0 to GPU 1
      const px = 38, pw = 452;
      const paths = [
        { y: 66, label: '1. Through CPU / SHM', sub: 'NCCL_P2P_DISABLE=1, FI_PROVIDER=tcp', hops: ['GPU 0', 'PCIe', 'DRAM', 'PCIe', 'GPU 1'], bw: `${intra.cpu_shm_sr} GB/s`, col: K.spike, st: 1 },
        { y: 184, label: '2. GPUDirect RDMA / EFA', sub: 'FI_PROVIDER=efa, NCCL_P2P_DISABLE=1 (bypass CPU)', hops: ['GPU 0', 'PCIe Sw', '4xEFA', 'PCIe Sw', 'GPU 1'], bw: `${intra.efa_sr} GB/s`, col: K.lr, st: 2 },
        { y: 302, label: '3. NVLink 4.0 + NVSwitch', sub: '18 links x 50 GB/s bidir (default)', hops: ['GPU 0', 'NVSwitch', 'GPU 1'], bw: `${intra.nvlink_sr} GB/s`, col: K.cand, st: 3 },
      ];
      paths.forEach(pt => {
        const hi = p.st === pt.st;
        panel(ctx, px, pt.y, pw, 98, { color: hi ? pt.col : C.GREY_D, title: pt.label, titleColor: pt.col, fill: pt.col, fillAlpha: hi ? 0.12 : 0.04, width: hi ? 2.2 : 1.2 });
        tx(ctx, pt.sub, px + pw / 2, pt.y + 34, { size: 10.6, color: C.GREY_B });
        const m = pt.hops.length;
        const x0 = px + 44, x1 = px + pw - 134;
        pt.hops.forEach((h, i) => {
          const hx = lerp(x0, x1, i / (m - 1));
          const hy = pt.y + 68;
          if (i < m - 1) {
            const nx = lerp(x0, x1, (i + 1) / (m - 1));
            vec(ctx, hx + (m === 3 ? 34 : 26), hy, nx - (m === 3 ? 34 : 26), hy, pt.col, { width: 2, head: 6 });
            // Animated packet dot when active
            if (hi) {
              const frac = (p.st * 1.3 + i * 0.25) % 1;
              dot(ctx, lerp(hx + (m === 3 ? 34 : 26), nx - (m === 3 ? 34 : 26), frac), hy, K.hi, 3.8);
            }
          }
          pill(ctx, hx, hy, m === 3 ? 64 : 50, 26, h, pt.col, { size: 9.8 });
        });
        tx(ctx, pt.bw, px + pw - 12, pt.y + 68, { size: 11.8, color: pt.col, align: 'right', font: 'mono', bold: true });
      });

      // Right: Bar chart of measured SendRecv, nvbandwidth, All-Reduce (NVLS), All-to-All
      const bx = 562, by = 78, bw = 368, bh = 258;
      const P = axes({
        x: bx, y: by, w: bw, h: bh,
        xr: [0, 5], yr: [0, 880],
        xt: [], yt: [0, 200, 400, 600, 800],
        fy: v => `${v}`,
        ylab: 'Bandwidth (GB/s)',
        ylabDx: 48,
      });
      P.draw(ctx);
      tx(ctx, 'Measured H100 intra-node BW (pp. 177 to 179)', bx + bw / 2, by - 18, { size: 12, color: C.WHITE, bold: true });

      const metrics = [
        { lbl: 'CPU\nSHM', val: intra.cpu_shm_sr, col: K.spike, st: 0 },
        { lbl: 'EFA\nSR', val: intra.efa_sr, col: K.lr, st: 0 },
        { lbl: 'NVLink\nSR uni', val: intra.nvlink_sr, col: K.cand, st: 0 },
        { lbl: 'All-To-All\n(no NVLS)', val: intra.alltoall_busbw, col: K.loss, st: 4 },
        { lbl: 'All-Red.\n(NVLS)', val: intra.allreduce_busbw, col: K.ok, st: 4 },
      ];
      // Dashed 450 GB/s uni spec line (label placed on clear left side above tiny SHM/EFA bars)
      seg(ctx, bx, P.Y(450), bx + bw, P.Y(450), K.hi, { width: 1.4, dash: [5, 4] });
      tx(ctx, 'NVLink 4.0 uni spec (450 GB/s)', bx + 8, P.Y(450) - 10, { size: 10, color: K.hi, align: 'left' });

      const gg = 12, gw = (bw - gg * 6) / 5;
      metrics.forEach((m, i) => {
        const lit = m.st === 0 ? 1.0 : clamp(0.4 + 0.6 * G(p, m.st)); // full height always, dim before its step
        const x0 = bx + gg + i * (gw + gg);
        const yTop = P.Y(m.val);
        ctx.save();
        ctx.fillStyle = m.col;
        ctx.globalAlpha *= 0.86 * lit;
        rrect(ctx, x0, yTop, gw, P.Y(0) - yTop, 4);
        ctx.fill();
        ctx.restore();
        tx(ctx, `${m.val.toFixed(0)}`, x0 + gw / 2, yTop - 11, { size: 10.6, color: m.col, font: 'mono', bold: true });
        const pts = m.lbl.split('\n');
        tx(ctx, pts[0], x0 + gw / 2, by + bh + 15, { size: 10.2, color: C.GREY_A });
        tx(ctx, pts[1], x0 + gw / 2, by + bh + 29, { size: 9.8, color: C.GREY_C });
      });

      facts(ctx, 520, 392, 410, [
        ['nvbandwidth bidir mean (8x8)', '785.95 GB/s (87.3%)', K.base],
        ['SendRecv NVLink / EFA / CPU', '9.56x / 112.6x', K.ok],
      ], { color: K.base, lh: 22, size: 11.4 });
    }, { st: 0 });

    s.step('Three paths connect GPUs inside an AWS p5 node: CPU shared memory, GPUDirect RDMA over EFA, and NVLink 4.0 through NVSwitches.', t => {
      t.mark();
    });
    s.step('CPU/SHM double-hops PCIe Gen4 x8 and host DRAM, yielding only 3.24 GB/s SendRecv bandwidth (NCCL_DEBUG prints via SHM/direct/direct).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'With 4 H100s sharing one socket memory bus, CPU-mediated collectives collapse fast.');
      t.mark();
    });
    s.step('GPUDirect RDMA via four 100 Gbps EFA NICs bypasses the CPU entirely, reaching 38.16 GB/s of the 50 GB/s theoretical cap.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'With FI_PROVIDER=efa and NCCL_P2P_DISABLE=1 (or when crossing nodes), NCCL_DEBUG=INFO prints NET/Libfabric/0/GDRDMA/Shared.');
      t.mark();
    });
    s.step('NVLink 4.0 pushes 364.93 GB/s unidirectional SendRecv (9.56x EFA, 112.6x CPU) and 785.95 GB/s mean bidirectional (87.3% of 900 GB/s).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Book p. 176 shifts the NVLink bandwidth table one column left; Hopper NVLink 4.0 is 900 GB/s bidir, Blackwell NVLink 5.0 is 1,800 GB/s.');
      t.mark();
    });
    s.step('In-switch NVLink SHARP (NVLS) boosts All-Reduce to 480 GB/s, above the 450 GB/s uni spec; All-to-All misses NVLS and stops at 340 GB/s.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, '480 GB/s is a ring-equivalent number: with NVLS each GPU sends its tensor once, at 274 GB/s, well under the 450 GB/s link.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 9: Ring All-Reduce mechanics & Ring vs Tree bus bandwidth
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-ring-allreduce');
    title(s, 'Ring All-Reduce (Reduce-Scatter + All-Gather) and bus-bandwidth scaling');
    const n = F.note(s, 'A 4-GPU ring moves 2(N-1)/N = 1.5x the tensor size per GPU in 2(N-1) = 6 steps, keeping bandwidth constant as N grows.');

    const L = layer(s, (ctx, p) => {
      // Left: 4-GPU ring with 4 chunks per GPU
      const cx = 246, cy = 228, rad = 122;
      const gpos = [
        [cx - rad, cy - 72], // G0 top-left
        [cx + rad, cy - 72], // G1 top-right
        [cx + rad, cy + 72], // G2 bottom-right
        [cx - rad, cy + 72], // G3 bottom-left
      ];
      // Ring arrows clockwise 0 -> 1 -> 2 -> 3 -> 0
      const stepIdx = Math.round(p.st);
      const isRS = stepIdx >= 1 && stepIdx <= 3;
      const isAG = stepIdx >= 4 && stepIdx <= 5;
      for (let i = 0; i < 4; i++) {
        const a = gpos[i], b = gpos[(i + 1) % 4];
        const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
        const sx = a[0] + Math.cos(ang) * 62, sy = a[1] + Math.sin(ang) * 38;
        const ex = b[0] - Math.cos(ang) * 62, ey = b[1] - Math.sin(ang) * 38;
        vec(ctx, sx, sy, ex, ey, isAG ? K.ok : (isRS ? K.cand : C.GREY_B), { width: 2.2, head: 7.5 });
        if (isRS || isAG) {
          const frac = clamp(p.st - Math.floor(p.st));
          const u = frac > 0.01 ? frac : 0.5;
          dot(ctx, lerp(sx, ex, u), lerp(sy, ey, u), isAG ? K.ok : K.hi, 4.5);
        }
      }
      // Center phase label
      const phaseTxt = stepIdx === 0 ? 'Initial:\n4 chunks/GPU' : (isRS ? `Reduce-Scatter\nstep ${stepIdx} / 3` : (stepIdx === 4 ? 'All-Gather\nstep 1 / 3' : 'All-Gather\ncomplete (sum)'));
      ml(ctx, phaseTxt, cx, cy, { size: 12.2, color: isAG ? K.ok : (isRS ? K.cand : K.hi), bold: true });

      // Draw each GPU card with 4 chunk squares showing accumulation state (1..4 terms)
      const cCols = [K.base, K.cand, K.lr, K.data];
      for (let r = 0; r < 4; r++) {
        const [gx, gy] = gpos[r];
        panel(ctx, gx - 56, gy - 32, 112, 64, { color: C.GREY_D, title: `GPU ${r}`, titleColor: C.WHITE, titleSize: 11.4, fill: '#121620', fillAlpha: 0.9 });
        for (let ch = 0; ch < 4; ch++) {
          let level = 1; // 1 = local shard, 2..3 = partial sum, 4 = full sum
          if (stepIdx >= 1) {
            const dist = (r - ch + 4) % 4;
            if (stepIdx <= 3) {
              if (stepIdx === 1 && dist === 1) level = 2;
              else if (stepIdx === 2 && dist === 1) level = 2;
              else if (stepIdx === 2 && dist === 2) level = 3;
              else if (stepIdx === 3 && dist === 1) level = 2;
              else if (stepIdx === 3 && dist === 2) level = 3;
              else if (stepIdx === 3 && dist === 3) level = 4;
            } else if (stepIdx === 4) {
              level = (dist === 3 || dist === 0) ? 4 : (dist === 2 ? 3 : 2);
            } else {
              level = 4;
            }
          }
          const qx = gx - 46 + ch * 24, qy = gy - 2;
          ctx.save();
          ctx.fillStyle = level === 4 ? K.ok : cCols[ch];
          ctx.globalAlpha *= level === 4 ? 0.92 : (0.28 + 0.16 * level);
          rrect(ctx, qx, qy, 20, 22, 3);
          ctx.fill();
          ctx.restore();
          tx(ctx, `${level === 4 ? 'Σ' : level}`, qx + 10, qy + 11, { size: 10.6, color: level === 4 ? '#071107' : C.WHITE, bold: true, font: 'mono' });
        }
      }

      // Right: Ring vs Tree latency/bandwidth equations & crossover diagram
      const rx = 492, ry = 54, rw = 436, rh = 192;
      facts(ctx, rx, ry, rw, [
        ['Ring bytes / GPU', '2(N−1)/N · S', K.cand],
        ['NCCL algo-BW', 'algbw = S / t', K.base],
        ['NCCL bus-BW', 'algbw · 2(N−1)/N', K.ok],
        ['Ring steps (latency)', '2(N−1) · α', K.loss],
        ['Tree steps (latency)', '2 log_{2}(N) · α', K.lr],
      ], { title: 'Ring vs Tree alpha-beta formulas', color: K.cand, lh: 26, size: 11.8, valueFont: 'sans' });

      // Bottom-right: Latency vs message size plot (schematic 16-GPU EFA: Ring vs Tree crossover)
      const px = 548, py = 278, pw = 376, ph = 152;
      const P = axes({
        x: px, y: py, w: pw, h: ph,
        logx: true, logy: true, gridX: true,
        xr: [1e4, 1e9], yr: [1e-4, 0.2],
        xt: [1e4, 1e5, 1e6, 1e7, 1e8, 1e9],
        yt: [1e-4, 1e-3, 1e-2, 1e-1],
        fx: v => (v < 1e6 ? `${v / 1e3}K` : (v < 1e9 ? `${v / 1e6}M` : '1G')),
        fy: v => `${v * 1e3 < 1 ? (v * 1e6).toFixed(0) + 'u' : (v * 1e3).toFixed(0) + 'm'}`,
        xlab: 'Message size S (bytes, N=8 EFA 50 GB/s)',
        ylab: 'Time',
        ylabDx: 44,
      });
      P.draw(ctx);
      const ptsR = [], ptsT = [];
      for (let i = 0; i <= 40; i++) {
        const S = Math.pow(10, lerp(4, 9, i / 40));
        // N=8, alpha=46.5 us (SendRecv midpoint), B=50 GB/s (widget default fabric, NOT EX3!)
        const tR = 2 * 7 * 46.5e-6 + (2 * 7 / 8) * S / 50e9;
        const tT = 2 * 3 * 46.5e-6 + 2 * S / 50e9;
        ptsR.push([S, tR]);
        ptsT.push([S, tT]);
      }
      withClip(ctx, P, () => {
        polyline(ctx, P, ptsR, K.loss, { width: 2.3 });
        polyline(ctx, P, ptsT, K.lr, { width: 2.3, dash: [6, 3] });
      });
      legend(ctx, px + 8, py + 12, [
        { label: 'Ring', color: K.loss },
        { label: 'Tree', color: K.lr, dash: [6, 3] },
      ], { gap: 16, size: 10.6 });
    }, { st: 0 });

    s.step('Four GPUs start with one local shard per chunk (label 1); a Ring All-Reduce finishes in 2(N-1) = 6 synchronized hops.', t => {
      t.mark();
    });
    s.step('Reduce-Scatter step 1: each GPU sends one chunk clockwise and adds the incoming chunk to its own (partials reach 2).', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Simultaneous bidirectional ring links keep every GPU sending and receiving at full bandwidth during every step.');
      t.mark();
    });
    s.step('Reduce-Scatter step 2: partial sums of length 2 advance one hop and accumulate a third rank contribution (partials reach 3).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'No central root bottlenecks the network; every link carries the exact same S/N payload per step.');
      t.mark();
    });
    s.step('Reduce-Scatter step 3: one distinct chunk on each GPU now holds the complete sum Σ across all four ranks.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Total sent in Reduce-Scatter is (N-1)/N · S per GPU, asymptotically equal to S as N grows large.');
      t.mark();
    });
    s.step('All-Gather step 1: each GPU forwards its finished Σ chunk clockwise to replace partial copies without adding.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Ring All-Reduce doubles Reduce-Scatter bytes to 2(N-1)/N · S, yielding NCCL busbw = algbw · 2(N-1)/N.');
      t.mark();
    });
    s.step('All-Gather completes with Σ replicated everywhere; Tree wins at small S via 2 log₂(N) latency steps while Ring wins at large S.', t => {
      t.to(L, { st: 5 }, { dur: 0.75 });
      say(t, n, 'NCCL switches dynamically between Tree and Ring based on message size and topology; explore the crossover in Widget 2 below.');
      t.mark();
    });
    s.done();
  })();

  // ==================================================================
  // SCENE 10: Multi-node AWS p5 scaling (1 -> 16 nodes) & NVSHMEM (pp. 180-186)
  // ==================================================================
  (function () {
    const s = new Companion.Scene('#s-internode-scaling');
    title(s, 'AWS p5 multi-node scaling (1 to 16 nodes): bandwidth and latency (pp. 182 to 185)');
    const n = F.note(s, 'All-Reduce stays near 320 to 350 GB/s across 3 to 16 nodes, while All-to-All collapses from 344 GB/s down to 45 to 58 GB/s.');

    const sc = D.p5_scaling;
    const L = layer(s, (ctx, p) => {
      // Left: Bus bandwidth vs node count (1..16)
      const lx = 70, ly = 74, lw = 388, lh = 266;
      const P1 = axes({
        x: lx, y: ly, w: lw, h: lh,
        gridX: true,
        xr: [1, 16], yr: [0, 520],
        xt: [1, 2, 4, 8, 12, 16],
        yt: [0, 100, 200, 300, 400, 500],
        fx: v => `${v}`,
        fy: v => `${v}`,
        xlab: 'Number of nodes (8 H100s/node)',
        ylab: 'Bus BW (GB/s)',
        ylabDx: 44,
      });
      P1.draw(ctx);
      tx(ctx, 'Peak bus bandwidth scaling (p. 182)', lx + lw / 2, ly - 18, { size: 12.6, color: C.WHITE, bold: true });

      const arPts = sc.allreduce_bw_gbs.map(d => [d.nodes, d.bw]);
      const a2aPts = sc.alltoall_bw_gbs.map(d => [d.nodes, d.bw]);
      const srPts = sc.sendrecv_bw_gbs.map(d => [d.nodes, d.bw]);

      withClip(ctx, P1, () => {
        polyline(ctx, P1, arPts, K.ok, { width: 2.6, dots: true, r: 4, u: regrow(p, 0, 1, 0) });
        polyline(ctx, P1, a2aPts, K.spike, { width: 2.6, dots: true, r: 4, u: regrow(p, 1, 2, 0) });
        polyline(ctx, P1, srPts, K.lr, { width: 2.4, dash: [5, 3], dots: true, r: 3.5 });
      });
      ml(ctx, 'All-Reduce\n320-350', P1.X(11.5), P1.Y(390), { size: 10.6, color: K.ok, bold: true });
      ml(ctx, 'All-to-All\n45-58', P1.X(11.5), P1.Y(112), { size: 10.6, color: K.spike, bold: true });
      // Range-midpoint disclaimer placed in clear empty middle-right zone
      ml(ctx, 'Dots at 4/8/16n AR & 16n A2A\nmark range midpoints', P1.X(12.0), P1.Y(275), { size: 9.4, color: C.GREY_C });
      fade(ctx, G(p, 2), () => {
        seg(ctx, P1.X(5.0), P1.Y(21), P1.X(5.4), P1.Y(150), K.lr, { width: 1.1, dash: [3, 3] });
        pill(ctx, P1.X(5.4), P1.Y(165), 108, 30, '5+ node cliff:\n42.5 -> 21 GB/s', K.lr, { size: 9.2, bg: '#090b10', width: 1 });
      });

      // Right: Small-message latency jump (1, 2, 16 nodes)
      const rx = 536, ry = 74, rw = 392, rh = 266;
      const P2 = axes({
        x: rx, y: ry, w: rw, h: rh,
        xr: [0, 3], yr: [0, 700],
        xt: [], yt: [0, 200, 400, 600],
        fy: v => `${v}`,
        ylab: 'Latency (us)',
        ylabDx: 44,
      });
      P2.draw(ctx);
      tx(ctx, 'Small-message collective latency (p. 184)', rx + rw / 2, ry - 18, { size: 12.6, color: C.WHITE, bold: true });

      const latGroups = [
        { lbl: '1 node\n(NVLink)', vals: [sc.latency_us.allreduce_1n, sc.latency_us.alltoall_1n] },
        { lbl: '2 nodes\n(EFA)', vals: [sc.latency_us.allreduce_2n, sc.latency_us.alltoall_2n] },
        { lbl: '16 nodes\n(EFA)', vals: [sc.latency_us.allreduce_16n, sc.latency_us.alltoall_16n] },
      ];
      const gg = 24, gw = (rw - gg * 4) / 3;
      const revL = regrow(p, 2, 3, 0);
      latGroups.forEach((gr, i) => {
        const x0 = rx + gg + i * (gw + gg);
        const w2 = (gw - 6) / 2;
        const y0 = P2.Y(gr.vals[0] * revL), y1 = P2.Y(gr.vals[1] * revL);
        ctx.save();
        ctx.fillStyle = K.ok; ctx.globalAlpha *= 0.85;
        rrect(ctx, x0, y0, w2, P2.Y(0) - y0, 3); ctx.fill();
        ctx.fillStyle = K.spike; 
        rrect(ctx, x0 + w2 + 6, y1, w2, P2.Y(0) - y1, 3); ctx.fill();
        ctx.restore();
        tx(ctx, `${gr.vals[0]}`, x0 + w2 / 2, y0 - 11, { size: 10, color: K.ok, font: 'mono' });
        tx(ctx, `${gr.vals[1]}`, x0 + w2 + 6 + w2 / 2, y1 - 11, { size: 10, color: K.spike, font: 'mono' });
        const pts = gr.lbl.split('\n');
        tx(ctx, pts[0], x0 + gw / 2, ry + rh + 15, { size: 10.8, color: C.GREY_A });
        tx(ctx, pts[1], x0 + gw / 2, ry + rh + 29, { size: 10, color: C.GREY_C });
      });

      // Legend top-left inside latency bar chart
      legend(ctx, rx + 16, ry + 18, [
        { label: 'All-Reduce', color: K.ok, swatch: true },
        { label: 'All-to-All', color: K.spike, swatch: true },
      ], { gap: 16, size: 10.6 });

      // Bottom strip: NVSHMEM & troubleshooting checklist summary
      const ty = 408;
      panel(ctx, 70, ty - 14, 858, 66, { color: K.cand, fill: K.cand, fillAlpha: 0.08 });
      tx(ctx, 'NVSHMEM / GPUDirect Async (p. 185): GPU-initiated PGAS skips CPU proxy, up to 9.5x faster on <1 KiB messages', 499, ty + 6, { size: 11.8, color: K.cand, bold: true });
      tx(ctx, 'Checklist (pp. 185 to 186):  lib versions  |  NUMA/CPU affinity  |  EC2 topology API  |  Docker --shm-size=1g --ulimit memlock=-1 --cap-add SYS_NICE  |  mount /sys', 499, ty + 30, { size: 10.6, color: C.GREY_A });
    }, { st: 0 });

    s.step('Crossing node boundaries swaps per-GPU NVLink (450 GB/s uni, 900 GB/s bidir) for per-node AWS EFA (400 GB/s uni total: 50 GB/s per GPU across four 12.5 GB/s NICs each).', t => {
      t.mark();
    });
    s.step('All-Reduce holds steady at 320 to 350 GB/s across 3 to 16 nodes. A ring leaves each node once per rail, so its ceiling is the node total, 8 × 50 = 400 GB/s.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'The ceiling does not depend on the node count. The runs stop at 16 nodes (128 GPUs); larger scales are the book’s extrapolation.');
      t.mark();
    });
    s.step('All-to-All drops steeply to 45 to 58 GB/s, while SendRecv halves from 42.5 to 21 GB/s past 4 nodes when NCCL reduces channels/peer.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'All-to-All traffic mostly leaves the node through 50 GB/s per GPU, which caps it at 94 GB/s on 2 nodes and 53 GB/s on 16.');
      t.mark();
    });
    s.step('Latency climbs from 12.9 us (1n) to 235 us (16n) for All-Reduce and 7.6 us to 621 us for All-to-All; NVSHMEM bypasses CPU proxies.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Pair NVSHMEM with careful topology placement, pinned library versions, and proper container flags before launching month-long runs.');
      t.mark();
    });
    s.done();
  })();
})();
