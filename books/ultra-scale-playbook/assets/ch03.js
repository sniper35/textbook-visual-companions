/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 3 animated scenes.
 * Tensor Parallelism and Sequence Parallelism (tiles 19 to 25).
 * Load after engine/scene.js, engine/plot.js, assets/fig.js, and assets/ch03-data.js.
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig, K = F.K;
  const { lerp, clamp, W, G, R, Bt } = F;
  const DATA = window.CH03 || {};

  // Shared helper: draw a compact matrix grid with integer/string cells
  function drawMat(ctx, x, y, rows, cols, vals, cellW, cellH, col, o = {}) {
    const w = cols * cellW, h = rows * cellH;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = x + c * cellW, cy = y + r * cellH;
        const cellCol = typeof col === 'function' ? col(r, c) : col;
        ctx.save(); const a0 = ctx.globalAlpha;
        ctx.globalAlpha *= o.fillAlpha ?? 0.24;
        ctx.fillStyle = cellCol;
        ctx.fillRect(cx + 1, cy + 1, cellW - 2, cellH - 2);
        ctx.globalAlpha = a0;
        ctx.strokeStyle = cellCol;
        ctx.lineWidth = o.width ?? 1.4;
        ctx.strokeRect(cx + 1, cy + 1, cellW - 2, cellH - 2);
        ctx.restore();
        if (vals && vals[r] && vals[r][c] !== undefined) {
          F.tx(ctx, String(vals[r][c]), cx + cellW / 2, cy + cellH / 2 + 1, {
            size: o.size ?? 12, color: C.WHITE, font: 'mono', bold: o.bold,
          });
        }
      }
    }
    if (o.label) {
      F.tx(ctx, o.label, x + w / 2, y - 13, {
        size: o.labelSize ?? 13, color: o.labelColor || C.WHITE, font: o.labelFont || 'math', bold: true,
      });
    }
    if (o.shape) {
      F.tx(ctx, o.shape, x + w / 2, y + h + 14, {
        size: 11, color: C.GREY_B, font: 'mono',
      });
    }
    return { w, h };
  }

  // =========================================================================
  // SCENE 1: Column-linear vs Row-linear matrix multiplication (tiles 19-20)
  // =========================================================================
  (function () {
    const s = new Scene('#s-matmul-tp');
    F.title(s, 'Matrix multiplication split two ways: Column-linear and Row-linear');

    const X = [[0, 1], [2, 3], [4, 5], [6, 7]];
    const Wmat = [[10, 30], [20, 40]];
    const Y = [[20, 40], [80, 180], [140, 320], [200, 460]];
    const Ycol0 = [[20], [80], [140], [200]];
    const Ycol1 = [[40], [180], [320], [460]];
    const Xr0 = [[0], [2], [4], [6]];
    const Xr1 = [[1], [3], [5], [7]];
    const Yr0 = [[0, 0], [20, 60], [40, 120], [60, 180]];
    const Yr1 = [[20, 40], [60, 120], [100, 200], [140, 280]];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Step 0: Unsharded reference + both equations preview
      F.fade(ctx, Bt(p, 0, 0), () => {
        F.panel(ctx, 36, 62, 888, 250, {
          color: C.GREY_D, title: 'Unsharded Linear layer: Y = X @ W on a single GPU', titleColor: C.WHITE,
        });
        drawMat(ctx, 118, 126, 4, 2, X, 44, 34, K.act, { label: 'X', shape: '(4, 2)' });
        F.tx(ctx, '@', 248, 194, { size: 22, color: C.GREY_A, bold: true });
        drawMat(ctx, 290, 160, 2, 2, Wmat, 46, 34, K.param, { label: 'W', shape: '(2, 2)' });
        F.tx(ctx, '=', 424, 194, { size: 22, color: C.GREY_A, bold: true });
        drawMat(ctx, 464, 126, 4, 2, Y, 54, 34, K.ok, { label: 'Y', shape: '(4, 2)' });

        F.facts(ctx, 616, 116, 286, [
          ['Input X', '(4, 2) activations', K.act],
          ['Weight W', '(2, 2) parameters', K.param],
          ['Output Y', '(4, 2) exact product', K.ok],
          ['Split option 1', 'Columns of W', K.tp],
          ['Split option 2', 'Rows of W + cols X', K.comm],
        ], { title: 'Two TP decompositions', size: 11.5, lh: 26, color: C.GREY_D });

        F.panel(ctx, 36, 330, 430, 118, { color: K.tp, fill: K.tp, fillAlpha: 0.06, title: '1. Column-linear (split W by columns)', titleColor: K.tp });
        F.tx(ctx, 'X · [W_{0}  W_{1}] = [X W_{0}  X W_{1}]', 251, 384, { size: 16, color: C.WHITE, font: 'math' });
        F.tx(ctx, 'Broadcast X  ->  local GEMM  ->  AllGather Y', 251, 418, { size: 12.5, color: C.GREY_A });

        F.panel(ctx, 494, 330, 430, 118, { color: K.comm, fill: K.comm, fillAlpha: 0.06, title: '2. Row-linear (split W by rows)', titleColor: K.comm });
        F.tx(ctx, '[X_{0}  X_{1}] · [W_{0}; W_{1}] = X_{0}W_{0} + X_{1}W_{1}', 709, 384, { size: 16, color: C.WHITE, font: 'math' });
        F.tx(ctx, 'Scatter X  ->  local GEMM  ->  AllReduce sum Y', 709, 418, { size: 12.5, color: C.GREY_A });
      });

      // Steps 1-2: Column-linear on 2 GPUs
      F.fade(ctx, Bt(p, 1, 2), () => {
        const uGather = R(p, 1, 2);
        F.panel(ctx, 26, 58, 908, 396, {
          color: K.tp, title: 'Column-linear: Broadcast full X, shard W by columns, AllGather Y', titleColor: K.tp,
        });
        // Input X on left
        drawMat(ctx, 48, 186, 4, 2, X, 34, 30, K.act, { label: 'Full X', shape: '(4, 2)', size: 11.5 });
        F.vec(ctx, 122, 224, 206, 152, K.comm, { width: 2.1 });
        F.vec(ctx, 122, 268, 206, 338, K.comm, { width: 2.1 });
        F.tx(ctx, 'Broadcast', 146, 158, { size: 11.5, color: K.comm, bold: true });
        F.tx(ctx, 'Broadcast', 146, 336, { size: 11.5, color: K.comm, bold: true });

        // GPU 0 lane
        F.panel(ctx, 212, 92, 430, 154, { color: K.GPU[0], fill: K.GPU[0], fillAlpha: 0.05, title: 'GPU 0', titleColor: K.GPU[0] });
        drawMat(ctx, 232, 128, 4, 2, X, 32, 24, K.act, { label: 'X', size: 11 });
        F.tx(ctx, '@', 312, 176, { size: 18, color: C.GREY_A });
        drawMat(ctx, 332, 152, 2, 1, [[10], [20]], 44, 26, K.GPU[0], { label: 'W_{0}', shape: '(2,1)', size: 11.5 });
        // The products belong to the next step
        F.fade(ctx, uGather, () => {
          F.vec(ctx, 386, 176, 444, 176, C.GREY_B, { width: 1.8 });
          F.tx(ctx, 'col 0 done', 576, 176, { size: 11.5, color: K.ok });
          drawMat(ctx, 456, 128, 4, 1, Ycol0, 56, 24, K.ok, { label: 'Y_{0}', shape: '(4,1)', size: 11.5 });
        });

        // GPU 1 lane
        F.panel(ctx, 212, 268, 430, 154, { color: K.GPU[1], fill: K.GPU[1], fillAlpha: 0.05, title: 'GPU 1', titleColor: K.GPU[1] });
        drawMat(ctx, 232, 304, 4, 2, X, 32, 24, K.act, { label: 'X', size: 11 });
        F.tx(ctx, '@', 312, 352, { size: 18, color: C.GREY_A });
        drawMat(ctx, 332, 328, 2, 1, [[30], [40]], 44, 26, K.GPU[1], { label: 'W_{1}', shape: '(2,1)', size: 11.5 });
        F.fade(ctx, uGather, () => {
          F.vec(ctx, 386, 352, 444, 352, C.GREY_B, { width: 1.8 });
          F.tx(ctx, 'col 1 done', 576, 352, { size: 11.5, color: K.ok });
          drawMat(ctx, 456, 304, 4, 1, Ycol1, 56, 24, K.ok, { label: 'Y_{1}', shape: '(4,1)', size: 11.5 });
        });

        // AllGather -> Y
        F.fade(ctx, uGather, () => {
          F.vec(ctx, 648, 176, 772, 232, K.comm, { width: 2.3, u: uGather });
          F.vec(ctx, 648, 352, 772, 286, K.comm, { width: 2.3, u: uGather });
          F.box(ctx, 666, 236, 94, 44, 'AllGather', K.comm, { size: 12, bold: true, sub: 'concat cols', subSize: 10.5 });
          drawMat(ctx, 784, 186, 4, 2, Y, 56, 30, K.ok, { label: 'Full Y', shape: '(4, 2)', size: 11.5 });
        });
      });

      // Steps 3-4: Row-linear on 2 GPUs
      F.fade(ctx, Bt(p, 3, 4), () => {
        const uRed = R(p, 3, 4);
        F.panel(ctx, 26, 58, 908, 396, {
          color: K.comm, title: 'Row-linear: Scatter X columns, shard W by rows, AllReduce partial sums', titleColor: K.comm,
        });
        drawMat(ctx, 48, 186, 4, 2, X, 34, 30, (r, c) => (c === 0 ? K.GPU[0] : K.GPU[1]), { label: 'Split X', shape: '(4, 2)', size: 11.5 });
        F.vec(ctx, 122, 224, 206, 152, K.comm, { width: 2.1 });
        F.vec(ctx, 122, 268, 206, 338, K.comm, { width: 2.1 });
        F.tx(ctx, 'Scatter col 0', 142, 154, { size: 11.5, color: K.GPU[0], bold: true });
        F.tx(ctx, 'Scatter col 1', 142, 340, { size: 11.5, color: K.GPU[1], bold: true });

        // GPU 0 lane
        F.panel(ctx, 212, 92, 430, 154, { color: K.GPU[0], fill: K.GPU[0], fillAlpha: 0.05, title: 'GPU 0', titleColor: K.GPU[0] });
        drawMat(ctx, 238, 128, 4, 1, Xr0, 38, 24, K.GPU[0], { label: 'X_{0}', shape: '(4,1)', size: 11.5 });
        F.tx(ctx, '@', 298, 176, { size: 18, color: C.GREY_A });
        drawMat(ctx, 316, 162, 1, 2, [[10, 30]], 42, 28, K.GPU[0], { label: 'W_{0}', shape: '(1,2)', size: 11.5 });
        F.fade(ctx, uRed, () => {
          F.vec(ctx, 408, 176, 456, 176, C.GREY_B, { width: 1.8 });
          drawMat(ctx, 468, 128, 4, 2, Yr0, 48, 24, K.bwd, { label: 'Y_{0} (partial)', shape: '(4,2)', size: 11 });
        });

        // GPU 1 lane
        F.panel(ctx, 212, 268, 430, 154, { color: K.GPU[1], fill: K.GPU[1], fillAlpha: 0.05, title: 'GPU 1', titleColor: K.GPU[1] });
        drawMat(ctx, 238, 304, 4, 1, Xr1, 38, 24, K.GPU[1], { label: 'X_{1}', shape: '(4,1)', size: 11.5 });
        F.tx(ctx, '@', 298, 352, { size: 18, color: C.GREY_A });
        drawMat(ctx, 316, 338, 1, 2, [[20, 40]], 42, 28, K.GPU[1], { label: 'W_{1}', shape: '(1,2)', size: 11.5 });
        F.fade(ctx, uRed, () => {
          F.vec(ctx, 408, 352, 456, 352, C.GREY_B, { width: 1.8 });
          drawMat(ctx, 468, 304, 4, 2, Yr1, 48, 24, K.bwd, { label: 'Y_{1} (partial)', shape: '(4,2)', size: 11 });
        });

        // AllReduce -> Y
        F.fade(ctx, uRed, () => {
          F.vec(ctx, 648, 176, 772, 232, K.comm, { width: 2.3, u: uRed });
          F.vec(ctx, 648, 352, 772, 286, K.comm, { width: 2.3, u: uRed });
          F.box(ctx, 662, 236, 102, 44, 'AllReduce', K.comm, { size: 12, bold: true, sub: 'elementwise +', subSize: 10.5 });
          drawMat(ctx, 784, 186, 4, 2, Y, 56, 30, K.ok, { label: 'Full Y', shape: '(4, 2)', size: 11.5 });
        });
      });
    }, { st: 0 });

    const n = F.note(s, 'A single Linear layer Y = X @ W admits two exact sharding identities across GPUs.');
    s.step('Single-GPU baseline: Y = X @ W with concrete 4x2 and 2x2 matrices.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'Every entry of Y is an inner product over the shared dimension; we can split columns of W or rows of W.');
    });
    s.step('Column-linear split: broadcast X and partition W vertically into W_0 and W_1.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Column-linear keeps X full on both GPUs and splits W along its output columns into (2,1) shards.');
    });
    s.step('Column-linear gather: each GPU produces distinct columns Y_0 and Y_1, then AllGather assembles Y.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'GPU 0 computes column 0 [20, 80, 140, 200] and GPU 1 computes column 1 [40, 180, 320, 460]; AllGather concatenates them.');
    });
    s.step('Row-linear split: scatter columns of X and partition W horizontally into W_0 and W_1.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Row-linear splits both the contracting columns of X and the matching rows of W across GPUs.');
    });
    s.step('Row-linear reduction: each GPU holds a full-shape partial sum, combined by AllReduce to recover Y.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Adding partial matrices Y_0 and Y_1 via AllReduce yields the exact same output Y without gathering W.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 2: Megatron-LM TP MLP + Conjugate f / f* with live code trace
  // =========================================================================
  (function () {
    const s = new Scene('#s-tp-mlp', {
      code: {
        title: 'Megatron-LM TP MLP (2 GPUs)',
        lang: 'py',
        lines: [
          ['1', 'x_r = f(x)                 # fwd id, bwd AR'],
          ['2', 'z_r = x_r @ W1_col[r]      # (b, s, 4h/tp)'],
          ['3', 'a_r = gelu(z_r)            # local, 0 comm'],
          ['4', 'y_part = a_r @ W2_row[r]   # (b, s, h) part'],
          ['5', 'y = f_star(y_part)         # fwd AR, bwd id'],
        ],
        vars: { x_r: K.act, W1_col: K.tp, a_r: K.ok, W2_row: K.param, y: K.comm },
      },
    });
    F.title(s, 'Megatron-LM MLP: ColumnLinear + GeLU + RowLinear with conjugates f and f*');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const isBwd = st >= 3.5;

      // Top summary strip showing f and f* conjugate roles
      F.box(ctx, 40, 56, 424, 42, 'Operator f (enter TP):  fwd = no-op,   bwd = AllReduce', isBwd ? K.bwd : K.act, {
        fillAlpha: isBwd ? 0.24 : 0.12, size: 12.5, bold: isBwd,
      });
      F.box(ctx, 496, 56, 424, 42, 'Operator f* (exit TP):  fwd = AllReduce,   bwd = no-op', (!isBwd && st >= 2.5) ? K.comm : K.param, {
        fillAlpha: (!isBwd && st >= 2.5) ? 0.24 : 0.12, size: 12.5, bold: (!isBwd && st >= 2.5),
      });

      // Left replicated input X
      F.box(ctx, 34, 214, 78, 96, isBwd ? 'dX' : 'X', isBwd ? K.bwd : K.act, {
        fillAlpha: 0.22, size: 15, font: 'math', bold: true, sub: '(b, s, h)', subSize: 11,
      });

      // Operator f vertical gate (broken cleanly around opaque badge)
      F.seg(ctx, 146, 114, 146, 244, isBwd ? K.comm : C.GREY_B, { width: isBwd ? 3 : 1.6, dash: [6, 4] });
      F.seg(ctx, 146, 280, 146, 426, isBwd ? K.comm : C.GREY_B, { width: isBwd ? 3 : 1.6, dash: [6, 4] });
      ctx.save(); F.rrect(ctx, 126, 246, 40, 32, 5); ctx.fillStyle = '#090b10'; ctx.fill(); ctx.restore();
      F.box(ctx, 126, 246, 40, 32, 'f', isBwd ? K.comm : C.GREY_A, {
        fillAlpha: isBwd ? 0.32 : 0.16, size: 15, font: 'math', bold: true,
      });

      // Two GPU lanes inside TP region
      const laneY = [126, 286];
      for (let g = 0; g < 2; g++) {
        const y0 = laneY[g], col = K.GPU[g];
        F.panel(ctx, 184, y0, 564, 132, {
          color: col, fill: col, fillAlpha: 0.05,
          title: `GPU ${g}  (TP rank ${g} of 2)`, titleColor: col,
        });

        const hiCol = st >= 0.5 && st < 1.5;
        const hiAct = st >= 1.5 && st < 2.5;
        const hiRow = st >= 2.5 && st < 3.5;

        F.box(ctx, 206, y0 + 44, 124, 62, `ColumnLinear`, K.tp, {
          fillAlpha: hiCol ? 0.34 : 0.15, width: hiCol ? 2.5 : 1.4, size: 12.5, bold: hiCol,
          sub: `W_{1,${g}}: (h, 4h/2)`, subFont: 'math', subSize: 11,
        });
        if (isBwd) F.vec(ctx, 376, y0 + 75, 332, y0 + 75, K.bwd, { width: 2 });
        else F.vec(ctx, 332, y0 + 75, 376, y0 + 75, K.ok, { width: 2 });
        F.box(ctx, 378, y0 + 44, 126, 62, 'GeLU', K.ok, {
          fillAlpha: hiAct ? 0.34 : 0.15, width: hiAct ? 2.5 : 1.4, size: 13, bold: hiAct,
          sub: '(b, s, 4h/2) local', subSize: 11,
        });
        if (isBwd) F.vec(ctx, 550, y0 + 75, 506, y0 + 75, K.bwd, { width: 2 });
        else F.vec(ctx, 506, y0 + 75, 550, y0 + 75, K.param, { width: 2 });
        F.box(ctx, 552, y0 + 44, 174, 62, 'RowLinear', K.param, {
          fillAlpha: hiRow ? 0.34 : 0.15, width: hiRow ? 2.5 : 1.4, size: 12.5, bold: hiRow,
          sub: `W_{2,${g}}: (4h/2, h)`, subFont: 'math', subSize: 11,
        });

        // Arrows connecting X <-> lanes <-> Y
        if (!isBwd) {
          F.vec(ctx, 114, 246 + g * 32, 204, y0 + 75, K.act, { width: 2 });
          F.vec(ctx, 728, y0 + 75, 844, 246 + g * 32, st >= 2.5 ? K.comm : C.GREY_B, { width: 2.2 });
        } else {
          F.vec(ctx, 844, 246 + g * 32, 728, y0 + 75, K.bwd, { width: 2 });
          F.vec(ctx, 204, y0 + 75, 114, 246 + g * 32, K.comm, { width: 2.4 });
        }
      }

      // Operator f* vertical gate (broken cleanly around opaque badge)
      const arFwd = !isBwd && st >= 2.5;
      F.seg(ctx, 788, 114, 788, 244, arFwd ? K.comm : C.GREY_B, { width: arFwd ? 3 : 1.6, dash: [6, 4] });
      F.seg(ctx, 788, 280, 788, 426, arFwd ? K.comm : C.GREY_B, { width: arFwd ? 3 : 1.6, dash: [6, 4] });
      ctx.save(); F.rrect(ctx, 768, 246, 40, 32, 5); ctx.fillStyle = '#090b10'; ctx.fill(); ctx.restore();
      F.box(ctx, 768, 246, 40, 32, 'f*', arFwd ? K.comm : C.GREY_A, {
        fillAlpha: arFwd ? 0.32 : 0.16, size: 15, font: 'math', bold: true,
      });

      // Right replicated output Y
      F.box(ctx, 846, 214, 80, 96, isBwd ? 'dY' : 'Y', isBwd ? K.bwd : K.ok, {
        fillAlpha: 0.22, size: 15, font: 'math', bold: true, sub: '(b, s, h)', subSize: 11,
      });

      // Bottom explanation callout per step
      F.fade(ctx, Bt(p, 2, 2), () => {
        F.box(ctx, 184, 434, 564, 34, 'GeLU(z_{0} | z_{1}) = [GeLU(z_{0}) | GeLU(z_{1})]: exact elementwise split', K.ok, {
          fillAlpha: 0.2, size: 12, font: 'math', bold: true,
        });
      });
      F.fade(ctx, Bt(p, 4, 4), () => {
        F.box(ctx, 184, 434, 564, 34, 'Backward AllReduce sums dX = dZ_{0} W_{1,0}^{T} + dZ_{1} W_{1,1}^{T} at gate f', K.comm, {
          fillAlpha: 0.2, size: 12, font: 'math', bold: true,
        });
      });
    }, { st: 0 });

    const n = F.note(s, 'Pairing ColumnLinear then RowLinear keeps intermediate activations sharded with zero mid-layer sync.');
    s.step('Full Megatron-LM MLP block across 2 TP ranks: 1 forward AllReduce, 1 backward AllReduce.', {
      hl: ['1', '5'], watch: { syncs_fwd: '1 (at f*)', syncs_bwd: '1 (at f)' },
    }, t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'Inputs X start synced across TP ranks; placing ColumnLinear before RowLinear eliminates any intermediate AllGather.');
    });
    s.step('Gate f and ColumnLinear: each GPU multiplies full X by half the columns of W1.', {
      hl: ['1', '2'], tok: ['x_r', 'W1_col'], watch: { x_shape: '(b,s,h)', z_shape: '(b,s,2h)' },
      trace: 'z<sub>r</sub> = x @ W<sub>1,r</sub> splits 4h width into 2h per GPU',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Gate f is a forward no-op because X is already replicated; ColumnLinear splits the 4h inner width cleanly.');
    });
    s.step('Elementwise GeLU runs independently on each GPU shard with zero communication.', {
      hl: ['3'], tok: ['a_r'], watch: { comm_mid: '0 bytes', a_shape: '(b,s,2h)' },
      trace: 'GeLU(X W<sub>1</sub>) = [GeLU(z<sub>0</sub>), GeLU(z<sub>1</sub>)], zero sync',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Why not RowLinear first? Nonlinear GeLU(Y_{0} + Y_{1}) ≠ GeLU(Y_{0}) + GeLU(Y_{1}), forcing an extra AllReduce.');
    });
    s.step('RowLinear contracts local 2h shards into partial (b, s, h) outputs, summed once at gate f*.', {
      hl: ['4', '5'], tok: ['W2_row', 'y'], watch: { gate_f_star: 'AllReduce', y_shape: '(b,s,h)' },
      trace: 'y = y<sub>0</sub> + y<sub>1</sub> via 1 forward AllReduce at f<sup>*</sup>',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'RowLinear naturally accepts the sharded hidden width and outputs partial sums that f* reduces into full Y.');
    });
    s.step('Backward pass reverses conjugates: f* is identity on replicated dY, while f runs one AllReduce on dX.', {
      hl: ['5', '1'], tok: ['y', 'x_r'], watch: { gate_f_star_bwd: 'no-op', gate_f_bwd: 'AllReduce' },
      trace: 'dX = Σ<sub>r</sub> dZ<sub>r</sub> W<sub>1,r</sub><sup>T</sup> summed at gate f',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'In backward, replicated dY passes straight through f*, weights get exact local grads, and f sums partial dX.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 3: Tensor-Parallel MHA & GQA Head Sharding and KV Replication
  // =========================================================================
  (function () {
    const s = new Scene('#s-tp-gqa');
    F.title(s, 'Tensor-Parallel Attention: intact heads per GPU and the GQA KV ceiling');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const isRep = st >= 2.5;

      // Left mode header
      const modeTitle = st < 1.5
        ? 'MHA (8 Q heads, 8 KV heads) at TP = 4: 2 intact Q/K/V heads per GPU'
        : st < 2.5
          ? 'GQA (8 Q heads, 4 KV heads) at TP = 4: 2 Q heads share 1 unique KV head'
          : 'GQA (8 Q heads, 2 KV heads) at TP = 8: TP > n_kv forces 4x KV replication';
      F.box(ctx, 34, 56, 892, 34, modeTitle, isRep ? K.oom : K.fwd, {
        fillAlpha: isRep ? 0.2 : 0.14, size: 12.5, bold: true,
      });

      if (!isRep) {
        // 4 GPU cards in a 2x2 or 4-column layout showing Q, K, V -> Attn -> W_O -> AllReduce
        const gqa = st >= 1.5;
        for (let g = 0; g < 4; g++) {
          const gx = 34 + g * 226, gy = 104, gw = 212, gh = 266;
          const col = K.GPU[g];
          F.panel(ctx, gx, gy, gw, gh, {
            color: col, fill: col, fillAlpha: 0.05, title: `GPU ${g}`, titleColor: col,
          });
          // Q heads
          F.box(ctx, gx + 12, gy + 36, 90, 42, `Q_{${2 * g}}, Q_{${2 * g + 1}}`, K.fwd, {
            size: 12, font: 'math', sub: '2 Q heads', subSize: 10.5,
          });
          // K/V heads
          const kvLbl = gqa ? `KV_{${g}}` : `KV_{${2 * g}}, KV_{${2 * g + 1}}`;
          const kvSub = gqa ? '1 shared KV' : '2 KV heads';
          F.box(ctx, gx + 110, gy + 36, 90, 42, kvLbl, K.bwd, {
            size: 11.5, font: 'math', sub: kvSub, subSize: 10.5,
          });
          F.vec(ctx, gx + 57, gy + 80, gx + 106, gy + 112, K.fwd, { width: 1.7 });
          F.vec(ctx, gx + 155, gy + 80, gx + 106, gy + 112, K.bwd, { width: 1.7 });

          // Local SDPA
          const hiAttn = st >= 0.5 && st < 1.5;
          F.box(ctx, gx + 18, gy + 114, 176, 52, 'Local Softmax(QK^{T})V', K.ok, {
            fillAlpha: hiAttn ? 0.34 : 0.16, width: hiAttn ? 2.4 : 1.4, size: 12, font: 'math',
            sub: 'zero cross-GPU comm', subSize: 10.5,
          });
          F.vec(ctx, gx + 106, gy + 168, gx + 106, gy + 198, K.ok, { width: 1.8 });

          // Row-linear W_O
          F.box(ctx, gx + 18, gy + 200, 176, 48, `RowLinear W_{O,${g}}`, K.tp, {
            size: 12, font: 'math', sub: 'partial (b, s, h)', subSize: 10.5,
          });
          F.vec(ctx, gx + 106, gy + 250, 480, 404, K.comm, { width: 1.9 });
        }
        F.box(ctx, 290, 406, 380, 46, 'Single Forward AllReduce (gate f*) -> Full Attention Output', K.comm, {
          fillAlpha: 0.25, size: 12.5, bold: true,
        });
      } else {
        // 8 GPUs showing 2 KV heads replicated across 2 groups of 4 GPUs!
        const showSync = st >= 3.5;
        const grpCols = [K.GPU[0], K.GPU[1]];
        for (let grp = 0; grp < 2; grp++) {
          const bx = 34 + grp * 456, bw = 436;
          F.panel(ctx, bx, 102, bw, 250, {
            color: grpCols[grp], fill: grpCols[grp], fillAlpha: 0.05,
            title: `Replica Group ${grp}: 4 GPUs duplicate KV_{${grp}}`, titleColor: grpCols[grp],
          });
          for (let k = 0; k < 4; k++) {
            const g = grp * 4 + k;
            const gx = bx + 12 + k * 105, gy = 138;
            F.box(ctx, gx, gy, 96, 128, '', C.GREY_D, { fillAlpha: 0.08 });
            F.tx(ctx, `GPU ${g}`, gx + 48, gy + 16, { size: 11.5, color: C.WHITE, bold: true });
            F.box(ctx, gx + 8, gy + 28, 80, 32, `Q_{${g}}`, K.fwd, { size: 12, font: 'math' });
            F.box(ctx, gx + 8, gy + 68, 80, 36, `KV_{${grp}} copy`, K.oom, {
              fillAlpha: 0.28, size: 11, font: 'math', sub: 'duplicated', subSize: 9.5,
            });
            F.tx(ctx, 'local attn', gx + 48, gy + 117, { size: 10.5, color: K.ok });
          }
          // Extra backward AllReduce inside replica group
          F.fade(ctx, showSync ? 1 : 0.3, () => {
            const ay = 304;
            for (let k = 0; k < 3; k++) {
              const x1 = bx + 60 + k * 105, x2 = bx + 60 + (k + 1) * 105;
              F.bow(ctx, x1, ay, x2, ay, K.comm, { bend: -14, width: 2, head: 7 });
              F.bow(ctx, x2, ay, x1, ay, K.comm, { bend: -14, width: 2, head: 7 });
            }
            F.tx(ctx, `Extra bwd AllReduce on dW_{K,${grp}}, dW_{V,${grp}}`, bx + bw / 2, 332, {
              size: 12, color: K.comm, font: 'math', bold: true,
            });
          });
        }
        F.facts(ctx, 34, 366, 892, [
          ['Llama-3 8B / 70B / 405B', 'n_kv_heads = 8  ->  advantageous TP cap is TP <= 8 (1 unique KV head/GPU)', K.ok],
          ['When TP > n_kv_heads', 'Must duplicate KV weights across TP / n_kv ranks + AllReduce KV grads in bwd', K.oom],
          ['Verified in code/ch03_examples.py', 'TP=8, n_kv=2 (4x KV replication) matches dense GQA to 6.08e-16 (fp64)', K.hi],
        ], { size: 11.5, lh: 25, color: C.GREY_D });
      }
    }, { st: 0 });

    const n = F.note(s, 'Attention heads are independent across the head axis, so ColumnLinear on Q, K, V keeps attention local.');
    s.step('MHA at TP = 4: Q, K, and V are column-sharded so each GPU owns 2 intact heads.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'Each GPU computes its own Q, K, and V projections for its assigned subset of heads with zero communication.');
    });
    s.step('Independent local attention: Softmax(QK^T)V runs entirely on-GPU, followed by RowLinear W_O and AllReduce.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Because attention heads never mix until the output projection W_O, only one AllReduce is needed per attention block.');
    });
    s.step('GQA at TP = 4 with 4 KV heads: each GPU holds 2 Q heads sharing 1 unique KV head cleanly.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'As long as TP <= n_kv_heads (such as Llama-3 8B with 8 KV heads at TP <= 8), every rank holds distinct KV heads.');
    });
    s.step('Exceeding the ceiling (TP = 8, n_kv = 2): KV heads must be duplicated across 4-GPU replica groups.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Once TP exceeds n_kv_heads, intact KV heads can no longer be uniquely partitioned; each KV head is copied across ranks.');
    });
    s.step('Replica synchronization: duplicated KV weights require a backward AllReduce within each replica group.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Without summing KV gradients inside each replica group, copied KV weights diverge; our PyTorch test confirms exact parity once synced.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 4: Exposed AllReduce Timeline & NVLink vs Inter-Node EFA Cliff
  // =========================================================================
  (function () {
    const s = new Scene('#s-nvlink-roof');
    F.title(s, 'Exposed critical-path AllReduce and the cost of leaving the node');

    const pb = DATA.playbook_3b || {
      tp_vals: [2, 4, 8, 16, 32],
      tp_drops_pct: [0, -10.8, -12.2, -42.7, -65.6],
      tp_tok_s_gpu: [13800, 12310, 10808, 6193, 2130],
    };
    const roof3 = (DATA.roofline && DATA.roofline['3b']) || [
      { tp: 2, ratio: 0.084 }, { tp: 4, ratio: 0.252 }, { tp: 8, ratio: 0.588 },
      { tp: 16, ratio: 1.5187 }, { tp: 32, ratio: 7.0909 },
    ];
    const roof70 = (DATA.roofline && DATA.roofline['70b']) || [
      { tp: 2, ratio: 0.0315 }, { tp: 4, ratio: 0.0945 }, { tp: 8, ratio: 0.2205 },
      { tp: 16, ratio: 0.5695 }, { tp: 32, ratio: 2.6591 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top panel: Exposed TP MLP profiling timeline (from p-21.png)
      F.panel(ctx, 26, 52, 908, 146, {
        color: C.GREY_D, title: 'TP MLP critical path (tile 21): AllReduce blocks next LayerNorm', titleColor: C.WHITE,
      });
      const arHi = st >= 0.5 && st < 1.5;
      F.overlapTimeline(ctx, {
        x: 38, y: 80, w: 880, labelW: 112, laneH: 34, gap: 12, t0: 0, t1: 10, tCur: 10,
        tLabel: 'wall-clock time',
        lanes: [
          {
            name: 'GPU Compute', color: K.fwd,
            blocks: [
              { t0: 0.2, t1: 1.4, label: 'LN', kind: 'fwd' },
              { t0: 1.5, t1: 3.3, label: 'FC1 (Col)', color: K.tp },
              { t0: 3.4, t1: 4.4, label: 'GeLU', kind: 'ok' },
              { t0: 4.5, t1: 6.3, label: 'FC2 (Row)', kind: 'fwd' },
              { t0: 8.1, t1: 9.4, label: 'Next LN', kind: 'fwd' },
            ],
          },
          {
            name: 'GPU Comm', color: K.comm,
            blocks: [
              { t0: 6.3, t1: 8.1, label: 'AllReduce (AR)', color: arHi ? K.hi : K.comm, fillAlpha: arHi ? 0.45 : 0.3 },
            ],
          },
        ],
        stalls: [{ lane: 0, t0: 6.3, t1: 8.1, label: 'Exposed stall' }],
        deps: [
          { fromLane: 0, fromT: 6.3, toLane: 1, toT: 6.3, color: K.comm },
          { fromLane: 1, fromT: 8.1, toLane: 0, toT: 8.1, color: K.comm },
        ],
      });

      // Bottom-left: Playbook 3B H100 Throughput Scaling (tile 21)
      F.panel(ctx, 26, 210, 444, 258, {
        color: C.GREY_D, title: 'Playbook 3B H100 TP throughput (tile 21)', titleColor: C.WHITE,
      });
      const bx0 = 86, by0 = 250, bw0 = 360, bh0 = 166;
      const maxTps = 16000;
      for (const v of [0, 5000, 10000, 15000]) {
        const yy = by0 + bh0 - (v / maxTps) * bh0;
        F.seg(ctx, bx0, yy, bx0 + bw0, yy, '#1d2029', { width: 1 });
        F.tx(ctx, v === 0 ? '0' : `${v / 1000}k`, bx0 - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, bx0, by0 + bh0, bx0 + bw0, by0 + bh0, C.GREY_C, { width: 1.2 });
      F.seg(ctx, bx0, by0, bx0, by0 + bh0, C.GREY_C, { width: 1.2 });

      // NVLink vs EFA divider between TP=8 and TP=16
      const divX = bx0 + 3 * 70 - 2;
      F.seg(ctx, divX, by0 - 4, divX, by0 + bh0, K.oom, { width: 1.8, dash: [5, 4] });
      F.tx(ctx, 'NVLink <=8', divX - 10, by0 + 10, { size: 10.5, color: K.ok, align: 'right', bold: true });
      F.tx(ctx, 'EFA >8', divX + 10, by0 + 10, { size: 10.5, color: K.oom, align: 'left', bold: true });

      pb.tp_vals.forEach((tpv, i) => {
        const xBar = bx0 + 16 + i * 70;
        const val = pb.tp_tok_s_gpu[i];
        const barH = (val / maxTps) * bh0;
        const intra = tpv <= 8;
        const hi = (st >= 1.5 && st < 2.5 && intra) || (st >= 2.5 && st < 3.5 && !intra);
        const col = intra ? K.act : K.oom;
        ctx.save();
        ctx.globalAlpha = hi ? 0.92 : 0.72;
        ctx.fillStyle = col;
        ctx.fillRect(xBar, by0 + bh0 - barH, 40, barH);
        ctx.restore();
        F.tx(ctx, String(tpv), xBar + 20, by0 + bh0 + 14, { size: 11.5, color: C.GREY_A, font: 'mono' });
        if (i > 0) {
          const drop = pb.tp_drops_pct[i];
          F.tx(ctx, `${drop.toFixed(1)}%`, xBar + 20, by0 + bh0 - barH - 10, {
            size: 10.5, color: intra ? K.hi : K.oom, font: 'mono', bold: true,
          });
        }
      });
      F.tx(ctx, 'Tensor Parallelism (TP)  [tok/s/GPU]', bx0 + bw0 / 2, by0 + bh0 + 33, { size: 11.5, color: C.GREY_B });

      // Bottom-right: Analytical t_comm / t_compute ratio (log-Y clipped cleanly)
      F.panel(ctx, 486, 210, 448, 258, {
        color: C.GREY_D, title: 'Modeled t_comm / t_compute (450 TFLOPS, log-log axes)', titleColor: C.WHITE,
      });
      const A = F.axes({
        x: 552, y: 250, w: 356, h: 166,
        xr: [1.5, 36], yr: [0.02, 40], logx: true, logy: true,
        xt: [2, 4, 8, 16, 32], yt: [0.1, 1, 10],
        fx: v => String(v), fy: v => (v < 1 ? v.toFixed(1) : String(v)),
        xlab: 'TP degree (AllReduce 436, 361.7, 160.1 GB/s on 1, 2, 4 nodes)', ylab: 't_comm / t_compute', ylabDx: 44,
      });
      A.draw(ctx);

      // Threshold line ratio = 1.0 (label cleanly in open right space below line)
      F.seg(ctx, A.x, A.Y(1), A.x + A.w, A.Y(1), K.oom, { width: 1.6, dash: [6, 4] });
      F.tx(ctx, 'ratio = 1 (comm bound)', A.x + 6, A.Y(1) - 10, { size: 10.5, color: K.oom, align: 'left', bold: true });

      const pts3 = roof3.filter(r => r.tp >= 2).map(r => [r.tp, clamp(r.ratio, 0.02, 40)]);
      const pts70 = roof70.filter(r => r.tp >= 2).map(r => [r.tp, clamp(r.ratio, 0.02, 40)]);
      F.polyline(ctx, A, pts3, K.bwd, { width: 2.4, dots: true, r: 3.8 });
      F.polyline(ctx, A, pts70, K.ok, { width: 2.4, dots: true, r: 3.8 });
      F.tx(ctx, '3B (h=3072)', A.X(4) - 6, A.Y(0.275) - 18, { size: 11, color: K.bwd, align: 'center', bold: true });
      F.tx(ctx, '70B (h=8192)', A.X(16) - 4, A.Y(0.2) + 8, { size: 11, color: K.ok, align: 'left', bold: true });

      F.fade(ctx, Bt(p, 4, 4), () => {
        F.box(ctx, 560, 254, 240, 26, 't_comm / t_comp ~ ((TP-1)/4h) (F/B)', K.hi, {
          fillAlpha: 0.2, size: 11, font: 'mono', bold: true,
        });
      });
    }, { st: 0 });

    const n = F.note(s, 'Because AllReduce sits directly on the critical path, TP scaling tracks interconnect bandwidth closely.');
    s.step('Complete picture: exposed TP AllReduce stall, 3B H100 scaling curve, and analytical comm/compute ratio.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'TP trades memory capacity against critical-path communication; staying inside one 8-GPU NVLink node is essential.');
    });
    s.step('Critical-path stall: AllReduce must finish after FC2 before the next LayerNorm can start.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Unlike ZeRO backward buckets, the RowLinear AllReduce blocks the next LayerNorm directly on the forward critical path.');
    });
    s.step('Intra-node NVLink regime (TP = 2, 4, 8): modest drops (-10.8%, -12.2%) while compute dominates.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Inside an 8xH100 node, NVLink (436 GB/s AllReduce in the playbook) keeps comm/compute below 1 even for a 3B model.');
    });
    s.step('Leaving the node (TP = 16, 32): AllReduce bandwidth falls to 361.7 and then 160.1 GB/s, and measured throughput drops by 42.7% and 65.6%.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'The modeled 3B forward ratio passes 1 at TP = 16 (1.52) and reaches 7.1 at TP = 32.');
    });
    s.step('Scaling law: sequence length s and batch size b cancel out, leaving only (TP − 1) / h times F / B.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Wider hidden size h (70B vs 3B) lowers the ratio proportionally: 0.57 for 70B at TP = 16 against 1.52 for 3B.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 5: Sequence Parallelism (SP) Regions & Conjugate g / g* (tiles 22-23)
  // =========================================================================
  (function () {
    const s = new Scene('#s-sp-regions');
    F.title(s, 'Sequence Parallelism: sharding LayerNorm and Dropout with conjugates g and g*');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left column: Vanilla TP (f / f*)
      F.panel(ctx, 26, 56, 342, 408, {
        color: C.GREY_D, title: 'Vanilla TP (replicated LN & Dropout)', titleColor: C.GREY_A,
      });
      const lx = 78, lw = 236;
      F.box(ctx, lx, 90, lw, 44, 'LayerNorm', K.oom, { fillAlpha: 0.16, size: 12.5, sub: 'full (b, s, h) on all GPUs', subSize: 10.5 });
      F.vec(ctx, lx + lw / 2, 134, lx + lw / 2, 164, C.GREY_B, { width: 1.7 });
      F.box(ctx, lx + lw / 2 + 12, 139, 104, 20, 'f  (fwd no-op)', C.GREY_A, { fillAlpha: 0.2, size: 10.5 });

      F.panel(ctx, lx - 14, 168, lw + 28, 178, { color: K.tp, fill: K.tp, fillAlpha: 0.07, title: 'TP Region', titleColor: K.tp });
      F.box(ctx, lx + 8, 198, lw - 16, 36, 'ColumnLinear (W_{1})', K.tp, { size: 12, font: 'math' });
      F.box(ctx, lx + 8, 242, lw - 16, 34, 'GeLU  (b, s, 4h/TP)', K.ok, { size: 11.5 });
      F.box(ctx, lx + 8, 284, lw - 16, 36, 'RowLinear (W_{2})', K.param, { size: 12, font: 'math' });

      F.vec(ctx, lx + lw / 2, 346, lx + lw / 2, 384, K.comm, { width: 2 });
      F.box(ctx, lx + lw / 2 + 12, 353, 138, 22, 'f*  (fwd AllReduce)', K.comm, { fillAlpha: 0.28, size: 11, bold: true });
      F.box(ctx, lx, 388, lw, 50, 'Dropout + Residual', K.oom, { fillAlpha: 0.16, size: 12.5, sub: 'full (b, s, h) replicated', subSize: 10.5 });

      // Right panel: TP + SP with 2 GPUs and animated tensor shapes
      F.panel(ctx, 388, 56, 546, 408, {
        color: K.act, title: 'TP + Sequence Parallelism (2 GPUs, shapes at every boundary)', titleColor: K.act,
      });

      const hiSP1 = st >= 0.5 && st < 1.5;
      const hiG = st >= 1.5 && st < 2.5;
      const hiTP = st >= 2.5 && st < 3.5;
      const hiGs = st >= 3.5 && st < 4.5;
      const hiSP2 = st >= 4.5;

      // SP Region 1 (top)
      F.panel(ctx, 412, 88, 356, 84, {
        color: K.act, fill: K.act, fillAlpha: hiSP1 ? 0.2 : 0.08, title: 'SP Region: LayerNorm on s/2 chunks', titleColor: K.act,
      });
      F.box(ctx, 434, 118, 146, 40, 'GPU 0: LN(X_{0}*)', K.GPU[0], { size: 12, font: 'math', sub: '(b, s/2, h)', subSize: 10.5 });
      F.box(ctx, 600, 118, 146, 40, 'GPU 1: LN(X_{1}*)', K.GPU[1], { size: 12, font: 'math', sub: '(b, s/2, h)', subSize: 10.5 });

      // Gate g (AllGather): stop dashed line at box edges + opaque dark fill behind badge
      F.seg(ctx, 404, 188, 468, 188, hiG ? K.hi : K.comm, { width: hiG ? 3 : 1.8, dash: [6, 4] });
      F.seg(ctx, 712, 188, 776, 188, hiG ? K.hi : K.comm, { width: hiG ? 3 : 1.8, dash: [6, 4] });
      ctx.save(); F.rrect(ctx, 470, 174, 240, 28, 5); ctx.fillStyle = '#090b10'; ctx.fill(); ctx.restore();
      F.box(ctx, 470, 174, 240, 28, 'g : fwd AllGather / bwd ReduceScatter', hiG ? K.hi : K.comm, {
        fillAlpha: hiG ? 0.36 : 0.2, size: 11.5, bold: true,
      });

      // TP Region (middle)
      F.panel(ctx, 412, 210, 356, 126, {
        color: K.tp, fill: K.tp, fillAlpha: hiTP ? 0.18 : 0.06, title: 'TP Region: Column -> GeLU -> Row', titleColor: K.tp,
      });
      F.box(ctx, 434, 240, 146, 36, 'Col + GeLU (G0)', K.tp, { size: 11.5, sub: '(b, s, 4h/2)', subSize: 10.5 });
      F.box(ctx, 600, 240, 146, 36, 'Col + GeLU (G1)', K.tp, { size: 11.5, sub: '(b, s, 4h/2)', subSize: 10.5 });
      F.box(ctx, 434, 286, 146, 38, 'RowLinear (G0)', K.param, { size: 11.5, sub: 'part (b, s, h)', subSize: 10.5 });
      F.box(ctx, 600, 286, 146, 38, 'RowLinear (G1)', K.param, { size: 11.5, sub: 'part (b, s, h)', subSize: 10.5 });

      // Gate g* (ReduceScatter): stop dashed line at box edges + opaque dark fill behind badge
      F.seg(ctx, 404, 352, 460, 352, hiGs ? K.hi : K.comm, { width: hiGs ? 3 : 1.8, dash: [6, 4] });
      F.seg(ctx, 720, 352, 776, 352, hiGs ? K.hi : K.comm, { width: hiGs ? 3 : 1.8, dash: [6, 4] });
      ctx.save(); F.rrect(ctx, 462, 338, 256, 28, 5); ctx.fillStyle = '#090b10'; ctx.fill(); ctx.restore();
      F.box(ctx, 462, 338, 256, 28, 'g* : fwd ReduceScatter / bwd AllGather', hiGs ? K.hi : K.comm, {
        fillAlpha: hiGs ? 0.36 : 0.2, size: 11.5, bold: true,
      });

      // SP Region 2 (bottom)
      F.panel(ctx, 412, 374, 356, 78, {
        color: K.act, fill: K.act, fillAlpha: hiSP2 ? 0.2 : 0.08, title: 'SP Region: Dropout + Residual on s/2', titleColor: K.act,
      });
      F.box(ctx, 434, 402, 146, 38, 'GPU 0: Drop+Add', K.GPU[0], { size: 11.5, sub: '(b, s/2, h)', subSize: 10.5 });
      F.box(ctx, 600, 402, 146, 38, 'GPU 1: Drop+Add', K.GPU[1], { size: 11.5, sub: '(b, s/2, h)', subSize: 10.5 });

      // Right shape callout column inside right panel
      F.tx(ctx, 'Stored size', 852, 100, { size: 11.5, color: C.GREY_B, bold: true });
      const badges = [
        { y: 138, txt: 'b s h / TP', col: hiSP1 ? K.hi : K.act },
        { y: 188, txt: 'AG -> full', col: hiG ? K.hi : K.comm },
        { y: 266, txt: 'b s (4h/TP)', col: hiTP ? K.hi : K.tp },
        { y: 352, txt: 'RS -> s/TP', col: hiGs ? K.hi : K.comm },
        { y: 420, txt: 'b s h / TP', col: hiSP2 ? K.hi : K.act },
      ];
      badges.forEach(b => {
        F.box(ctx, 786, b.y - 16, 132, 32, b.txt, b.col, { fillAlpha: 0.16, size: 11.5, font: 'mono', bold: true });
      });
    }, { st: 0 });

    const n = F.note(s, 'Sequence Parallelism shards LayerNorm and Dropout along the sequence axis so peak stored size drops by 1/TP.');
    s.step('Overview: vanilla TP keeps (b, s, h) replicated outside GEMMs; TP+SP shards those regions to (b, s/TP, h).', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'Every operation in a TP+SP block is sharded along either the sequence axis s or the hidden axis h.');
    });
    s.step('SP Region 1 (LayerNorm): needs full hidden dim h, yet tokens are independent so s/TP sharding is exact.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'LayerNorm computes mean and variance across h per token; splitting s across GPUs cuts its activations by 1/TP.');
    });
    s.step('Transition g (SP to TP): forward AllGather restores (b, s, h) for ColumnLinear; backward runs ReduceScatter.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Megatron-LM saves only the (b, s/TP, h) input shard and re-AllGathers it in backward so no full copy persists.');
    });
    s.step('TP Region (ColumnLinear, GeLU, RowLinear): hidden dim is sharded to 4h/TP, then RowLinear emits partial (b, s, h).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Inside the TP region, weights and intermediate GEMM activations remain sharded along the hidden dimension.');
    });
    s.step('Transition g* (TP to SP): forward ReduceScatter sums partials and scatters along s into (b, s/TP, h).', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'ReduceScatter replaces AllReduce at the RowLinear exit, summing partial outputs while delivering sharded chunks.');
    });
    s.step('SP Region 2 (Dropout + Residual): local s/TP masks, plus a tiny AllReduce on LayerNorm weight grads in backward.', t => {
      t.to(L, { st: 5 }, { dur: 0.75 });
      F.say(t, n, 'Because each GPU sees a distinct sequence chunk in LayerNorm, backward must AllReduce dgamma and dbeta (<0.03% comm).');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 6: Ring AllReduce == ReduceScatter + AllGather Volume Equivalence
  // =========================================================================
  (function () {
    const s = new Scene('#s-comm-equiv');
    F.title(s, 'Communication volume equivalence: AllReduce equals ReduceScatter plus AllGather');

    const c70 = DATA.comm_70b || [
      { tp: 2, fwd_mib: 128, total_mib: 256, ln_kib: 64, ln_pct: 0.0244 },
      { tp: 4, fwd_mib: 192, total_mib: 384, ln_kib: 96, ln_pct: 0.0244 },
      { tp: 8, fwd_mib: 224, total_mib: 448, ln_kib: 112, ln_pct: 0.0244 },
      { tp: 16, fwd_mib: 240, total_mib: 480, ln_kib: 120, ln_pct: 0.0244 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top left: Ring decomposition diagram
      F.panel(ctx, 26, 56, 468, 224, {
        color: C.GREY_D, title: 'Ring AllReduce = ReduceScatter + AllGather', titleColor: C.WHITE,
      });
      const hiRS = st >= 0.5 && st < 1.5;
      const hiAG = st >= 1.5 && st < 2.5;

      // Big AllReduce bar
      F.box(ctx, 48, 92, 424, 44, '1 Ring AllReduce  =  2 · ((TP − 1) / TP) · M  bytes / GPU', K.comm, {
        fillAlpha: st < 0.5 ? 0.3 : 0.14, size: 12.5, bold: true,
      });
      F.tx(ctx, '=', 260, 152, { size: 18, color: C.WHITE, bold: true });
      // Split into RS + AG
      F.box(ctx, 48, 168, 200, 56, 'ReduceScatter (g*)', K.tp, {
        fillAlpha: hiRS ? 0.36 : 0.16, width: hiRS ? 2.5 : 1.4, size: 12.5, bold: true,
        sub: '((TP − 1) / TP) · M', subSize: 11,
      });
      F.tx(ctx, '+', 260, 196, { size: 18, color: C.WHITE, bold: true });
      F.box(ctx, 272, 168, 200, 56, 'AllGather (g)', K.act, {
        fillAlpha: hiAG ? 0.36 : 0.16, width: hiAG ? 2.5 : 1.4, size: 12.5, bold: true,
        sub: '((TP − 1) / TP) · M', subSize: 11,
      });
      F.tx(ctx, 'Ring takes (TP−1) hops for RS + (TP−1) hops for AG = identical bytes', 260, 254, {
        size: 11.5, color: C.GREY_A,
      });

      // Top right: Exact per-layer byte accounting (70B, h=8192, s=4096, b=1, BF16)
      F.panel(ctx, 512, 56, 422, 224, {
        color: C.GREY_D, title: '70B per-layer bytes/GPU (s=4096, b=1, BF16)', titleColor: C.WHITE,
      });
      const r8 = c70.find(r => r.tp === 8) || c70[2];
      F.facts(ctx, 528, 92, 390, [
        ['Tensor M = 2 b s h', '64.00 MiB', K.act],
        ['TP fwd (2 AllReduces)', `${r8.fwd_mib.toFixed(1)} MiB`, K.comm],
        ['TP+SP fwd (2 AG + 2 RS)', `${r8.fwd_mib.toFixed(1)} MiB`, K.ok],
        ['Full layer (fwd + bwd)', `${r8.total_mib.toFixed(1)} MiB`, K.hi],
        ['SP LN grad AllReduce', `${r8.ln_kib.toFixed(1)} KiB (${r8.ln_pct}%)`, K.tp],
      ], { size: 11.5, lh: 29, color: st >= 2.5 && st < 3.5 ? K.ok : C.GREY_D });

      // Bottom: MLP Timeline comparison (TP vs TP+SP from p-24.png)
      F.panel(ctx, 26, 294, 908, 174, {
        color: C.GREY_D, title: 'Forward MLP timeline: Vanilla TP (1 AR) vs TP + SP (1 AG + 1 RS)', titleColor: C.WHITE,
      });
      const hiTL = st >= 3.5;
      F.overlapTimeline(ctx, {
        x: 38, y: 322, w: 880, labelW: 116, laneH: 38, gap: 16, t0: 0, t1: 10, tCur: 10,
        tLabel: 'same total comm bytes, 2x collective calls',
        lanes: [
          {
            name: 'Vanilla TP', color: C.GREY_A,
            blocks: [
              { t0: 0.2, t1: 1.4, label: 'LN (full)', color: K.oom },
              { t0: 1.5, t1: 3.3, label: 'FC1', color: K.tp },
              { t0: 3.4, t1: 4.3, label: 'GeLU', kind: 'ok' },
              { t0: 4.4, t1: 6.2, label: 'FC2', kind: 'fwd' },
              { t0: 6.3, t1: 8.3, label: 'AllReduce (2x)', color: K.comm },
              { t0: 8.4, t1: 9.6, label: 'LN (full)', color: K.oom },
            ],
          },
          {
            name: 'TP + SP', color: K.act,
            blocks: [
              { t0: 0.2, t1: 0.9, label: 'LN/TP', color: K.act },
              { t0: 1.0, t1: 2.0, label: 'AG (1x)', color: hiTL ? K.hi : K.comm },
              { t0: 2.1, t1: 3.9, label: 'FC1', color: K.tp },
              { t0: 4.0, t1: 4.9, label: 'GeLU', kind: 'ok' },
              { t0: 5.0, t1: 6.8, label: 'FC2', kind: 'fwd' },
              { t0: 6.9, t1: 7.9, label: 'RS (1x)', color: hiTL ? K.hi : K.comm },
              { t0: 8.0, t1: 8.7, label: 'LN/TP', color: K.act },
            ],
          },
        ],
      });
    }, { st: 0 });

    const n = F.note(s, 'TP+SP doubles the count of collectives per layer yet transfers the exact same number of bytes as vanilla TP.');
    s.step('Ring identity: one AllReduce of size M decomposes into one ReduceScatter plus one AllGather.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'A ring AllReduce moves 2(TP − 1)/TP · M bytes per GPU by running ReduceScatter followed directly by AllGather.');
    });
    s.step('ReduceScatter phase (g*): takes TP − 1 ring hops and transfers (TP − 1)/TP · M bytes per GPU.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Exiting RowLinear, ReduceScatter executes the first half of an AllReduce while sharding outputs along sequence s.');
    });
    s.step('AllGather phase (g): takes TP − 1 ring hops and transfers (TP − 1)/TP · M bytes per GPU.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Entering the next ColumnLinear, AllGather executes the second half to rebuild full sequence activations.');
    });
    s.step('Exact 70B byte accounting: 224 MiB forward and 448 MiB total per layer at TP = 8 for both TP and TP+SP.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Even after adding LayerNorm gradient synchronization (112 KiB = 0.024%), total communication volume is unchanged.');
    });
    s.step('Timeline view: splitting AR into AG before FC1 and RS after FC2 also unlocks async AG + FC1 overlap.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Breaking the monolithic AllReduce into AG and RS creates a natural overlap window with block matrix multiplication.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 7: Korthikanti Activation Anatomy & 70B HBM Fit (tiles 22 & 24)
  // =========================================================================
  (function () {
    const s = new Scene('#s-act-savings');
    F.title(s, 'Korthikanti activation anatomy (34 = 10 SP + 24 TP) and 70B HBM fit');

    const m70 = DATA.mem_70b || {};
    const h8 = (DATA.hooks_bf16 && DATA.hooks_bf16['8']) || {
      tp_saved_bytes: 1837056, tpsp_saved_bytes: 688384, saving_pct: 62.53, ratio_tp_over_tpsp: 2.67,
    };

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Linear activation coefficient per layer (bytes / sbh) across TP=1..16
      F.panel(ctx, 26, 56, 434, 408, {
        color: C.GREY_D, title: 'Linear activation coeff. (bytes per s b h, selective)', titleColor: C.WHITE,
      });

      const showSP = st >= 1.5;
      const tps = [1, 2, 4, 8, 16];
      const bx = 76, by = 104, bw = 356, bh = 216, maxC = 38;
      for (const v of [0, 10, 20, 30]) {
        const yy = by + bh - (v / maxC) * bh;
        F.seg(ctx, bx, yy, bx + bw, yy, '#1d2029', { width: 1 });
        F.tx(ctx, String(v), bx - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, bx, by + bh, bx + bw, by + bh, C.GREY_C, { width: 1.2 });
      F.seg(ctx, bx, by, bx, by + bh, C.GREY_C, { width: 1.2 });

      // Red floor line at 10 sbh for Vanilla TP (label cleanly in open sky above TP4/TP8/TP16)
      const y10 = by + bh - (10 / maxC) * bh;
      F.seg(ctx, bx, y10, bx + bw, y10, K.oom, { width: 1.5, dash: [5, 4] });
      F.tx(ctx, '10 sbh unsharded floor', bx + bw - 6, 152, { size: 11, color: K.oom, align: 'right', bold: true });
      F.vec(ctx, bx + bw - 8, 162, bx + bw - 8, y10 - 3, K.oom, { width: 1.4, head: 6.5, dash: [3, 2] });

      tps.forEach((tpv, i) => {
        const gx = bx + 12 + i * 68;
        const spRep = 10.0;
        const tpPart = 24.0 / tpv;
        const spSharded = 10.0 / tpv;
        // Left bar: Vanilla TP
        const hSpRep = (spRep / maxC) * bh;
        const hTpPart = (tpPart / maxC) * bh;
        ctx.save();
        ctx.fillStyle = K.oom; ctx.globalAlpha = 0.78;
        ctx.fillRect(gx, by + bh - hSpRep, 22, hSpRep);
        ctx.fillStyle = K.tp; ctx.globalAlpha = 0.8;
        ctx.fillRect(gx, by + bh - hSpRep - hTpPart, 22, hTpPart);
        ctx.restore();

        // Right bar: TP + SP (animated reveal on step >= 2)
        if (showSP) {
          const hSpS = (spSharded / maxC) * bh;
          ctx.save();
          ctx.fillStyle = K.act; ctx.globalAlpha = 0.85;
          ctx.fillRect(gx + 25, by + bh - hSpS, 22, hSpS);
          ctx.fillStyle = K.tp; ctx.globalAlpha = 0.85;
          ctx.fillRect(gx + 25, by + bh - hSpS - hTpPart, 22, hTpPart);
          ctx.restore();
        }
        F.tx(ctx, `TP${tpv}`, gx + 23, by + bh + 14, { size: 11, color: C.GREY_A, font: 'mono' });
      });

      // Legend & measured PyTorch hooks summary below left plot
      F.facts(ctx, 44, 346, 398, [
        ['Vanilla TP=8 (selective)', '10 + 24/8 = 13.00 sbh', K.oom],
        ['TP + SP = 8 (selective)', '34 / 8 = 4.25 sbh (-67.3%)', K.ok],
        ['PyTorch hooks (TP=8 MLP)', `${(h8.saving_pct).toFixed(1)}% saved (${h8.ratio_tp_over_tpsp.toFixed(2)}x)`, K.hi],
      ], { size: 11.5, lh: 26, color: st >= 3.5 ? K.hi : C.GREY_D });

      // Right panel: 70B HBM fit (TP=16 at seq=1k, 4k, 16k: Vanilla TP vs TP+SP, playbook 12N convention)
      F.panel(ctx, 476, 56, 458, 408, {
        color: C.GREY_D, title: 'Llama-3.1-70B at TP=16 (12N static + selective act)', titleColor: C.WHITE,
      });

      const d1k = (m70['16'] && m70['16']['1024']) || { param_gib: 8.21, grad_gib: 8.21, opt_8n_gib: 32.85, tp_act_sel_gib: 7.19, sp_act_sel_gib: 1.33 };
      const d4k = (m70['16'] && m70['16']['4096']) || { param_gib: 8.21, grad_gib: 8.21, opt_8n_gib: 32.85, tp_act_sel_gib: 28.75, sp_act_sel_gib: 5.31 };
      const d16k = (m70['16'] && m70['16']['16384']) || { param_gib: 8.21, grad_gib: 8.21, opt_8n_gib: 32.85, tp_act_sel_gib: 115.0, sp_act_sel_gib: 21.25 };

      const bars = st < 2.5
        ? [
          { label: 'TP 1k', param: d1k.param_gib, grad: d1k.grad_gib, opt: d1k.opt_8n_gib, act: d1k.tp_act_sel_gib },
          { label: 'TP 4k', param: d4k.param_gib, grad: d4k.grad_gib, opt: d4k.opt_8n_gib, act: d4k.tp_act_sel_gib },
          { label: 'TP 16k', param: d16k.param_gib, grad: d16k.grad_gib, opt: d16k.opt_8n_gib, act: d16k.tp_act_sel_gib },
        ]
        : [
          { label: 'TP 16k', sub: 'no SP', param: d16k.param_gib, grad: d16k.grad_gib, opt: d16k.opt_8n_gib, act: d16k.tp_act_sel_gib },
          { label: 'SP 4k', sub: 'TP+SP', param: d4k.param_gib, grad: d4k.grad_gib, opt: d4k.opt_8n_gib, act: d4k.sp_act_sel_gib },
          { label: 'SP 16k', sub: 'TP+SP', param: d16k.param_gib, grad: d16k.grad_gib, opt: d16k.opt_8n_gib, act: d16k.sp_act_sel_gib },
        ];

      // Custom collision-free stacked bars (clean clearance from 80 GiB dashed line & OOM badge)
      const rx = 532, ry = 122, rw = 278, rh = 248, maxGB = 200;
      const Ym = v => ry + rh - clamp(v / maxGB, 0, 1) * rh;
      for (const v of [0, 50, 100, 150, 200]) {
        const yy = Ym(v);
        F.seg(ctx, rx, yy, rx + rw, yy, '#1d2029', { width: 1 });
        F.tx(ctx, String(v), rx - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, rx, ry + rh, rx + rw, ry + rh, C.GREY_C, { width: 1.3 });
      F.seg(ctx, rx, ry, rx, ry + rh, C.GREY_C, { width: 1.3 });
      ctx.save(); ctx.translate(rx - 40, ry + rh / 2); ctx.rotate(-Math.PI / 2);
      F.tx(ctx, 'Memory per GPU (GiB)', 0, 0, { size: 11.5, color: C.GREY_B }); ctx.restore();

      const segDefs = [
        { key: 'param', name: 'Params', color: K.param },
        { key: 'grad', name: 'Grads', color: K.grad },
        { key: 'opt', name: 'Opt states', color: K.opt },
        { key: 'act', name: 'Activations', color: K.act },
      ];
      const y80 = Ym(80);
      F.seg(ctx, rx, y80, rx + rw, y80, K.oom, { width: 1.8, dash: [6, 4] });
      F.tx(ctx, '80 GiB', rx + rw + 10, y80 - 6, { size: 11, color: K.oom, align: 'left', bold: true });
      F.tx(ctx, 'H100 cap', rx + rw + 10, y80 + 9, { size: 10.5, color: K.oom, align: 'left' });

      const bw70 = 54, gap70 = 28;
      const bxStart = rx + (rw - (3 * bw70 + 2 * gap70)) / 2;
      bars.forEach((b, idx) => {
        const bxBar = bxStart + idx * (bw70 + gap70);
        let acc = 0;
        segDefs.forEach(sg => {
          const val = b[sg.key] || 0;
          if (val <= 0.01) return;
          const yTop = Ym(acc + val), yBot = Ym(acc);
          ctx.save();
          ctx.globalAlpha = idx === 2 ? 0.9 : 0.78;
          ctx.fillStyle = sg.color;
          ctx.fillRect(bxBar, yTop, bw70, yBot - yTop);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#090b10'; ctx.lineWidth = 1;
          ctx.strokeRect(bxBar, yTop, bw70, yBot - yTop);
          ctx.restore();
          acc += val;
        });
        const yBarTop = Ym(acc);
        const oom = acc > 80;
        if (idx === 2) {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 1.8;
          ctx.strokeRect(bxBar - 2, yBarTop - 2, bw70 + 4, ry + rh - yBarTop + 4); ctx.restore();
        }
        // Keep bar total label >= 14 px away from 80 GiB dashed line
        let lblY = yBarTop - 12;
        if (!oom && Math.abs(lblY - y80) < 15) {
          lblY = y80 - 15;
          F.seg(ctx, bxBar + bw70 / 2, lblY + 7, bxBar + bw70 / 2, yBarTop - 2, C.GREY_B, { width: 1.1 });
        }
        const totStr = `${acc.toFixed(1)} GiB`;
        F.tx(ctx, totStr, bxBar + bw70 / 2, lblY, { size: 11.5, color: oom ? K.oom : C.WHITE, font: 'mono', bold: oom });
        if (oom) {
          F.box(ctx, bxBar + bw70 / 2 - 22, lblY - 27, 44, 17, 'OOM', K.oom, { size: 10.5, bold: true, fillAlpha: 0.3, radius: 4 });
        }
        F.tx(ctx, b.label, bxBar + bw70 / 2, ry + rh + 16, { size: 12, color: idx === 2 ? K.hi : C.GREY_A, bold: idx === 2 });
        if (b.sub) F.tx(ctx, b.sub, bxBar + bw70 / 2, ry + rh + 31, { size: 10.5, color: C.GREY_C });
      });

      // Right legend inside panel
      segDefs.forEach((sg, idx) => {
        const ly = 128 + idx * 24;
        ctx.save(); ctx.fillStyle = sg.color; ctx.fillRect(822, ly - 6, 12, 12); ctx.restore();
        F.tx(ctx, sg.name, 840, ly + 1, { size: 11.5, color: C.GREY_A, align: 'left' });
      });

      F.tx(ctx, 'Adding 4N FP32 master weights (+16.4 GiB at TP=16) raises SP 16k to 87.0 GiB', 705, 444, {
        size: 10.5, color: C.GREY_B,
      });
    }, { st: 0 });

    const n = F.note(s, 'Vanilla TP leaves 10 s b h of LayerNorm and Dropout activations unsharded; SP cuts all 34 bytes by 1/TP.');
    s.step('Linear activation breakdown: 24 s b h shrink with TP, while 10 s b h sit replicated on every rank.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'Under FlashAttention (selective recomputation), the 10 s b h floor quickly dominates as TP increases.');
    });
    s.step('Scaling Vanilla TP from 1 to 16: the 24/TP portion shrinks, yet the 10 s b h floor refuses to budge.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'At TP = 8, vanilla TP still holds 13.00 s b h; at TP = 16, it holds 11.50 s b h (87% of it replicated).');
    });
    s.step('Enabling Sequence Parallelism: all 34 bytes scale as 34/TP, cutting TP = 8 linear activations by 67.3%.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'TP + SP slashes TP = 8 linear activations from 13.00 to 4.25 s b h, a 3.06x reduction with zero extra comm bytes.');
    });
    s.step('70B HBM fit (tiles 22 and 24): at TP = 16 and seq = 16,384, vanilla TP hits 164.3 GiB OOM while TP+SP fits at 70.5 GiB.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'On the playbook 12N static convention, SP cuts 93.75 GiB of activations at 16k tokens, fitting 70B under 80 GiB.');
    });
    s.step('Local PyTorch saved_tensors_hooks check confirms exact single-byte elimination of replicated SP tensors.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Measuring rank-0 BF16 saved tensors in PyTorch confirms 62.5% fewer MLP activation bytes at TP = 8 (2.67x smaller).');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 8: Playbook 3B TP vs TP+SP Benchmarks & Bridge to CP / PP (tile 25)
  // =========================================================================
  (function () {
    const s = new Scene('#s-tpsp-bench');
    F.title(s, 'Playbook 3B H100 benchmarks: TP vs TP+SP and the bridge to CP and PP');

    const pb = DATA.playbook_3b || {
      tp_vals: [2, 4, 8, 16, 32],
      tp_tok_s_gpu: [13800, 12310, 10808, 6193, 2130],
      tp_max_bs: [3, 8, 12, 16, 20],
      tpsp_tok_s_gpu: [14100, 13395, 10837, 6134, 3594],
      tpsp_max_bs: [4, 10, 20, 40, 100],
    };

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left chart: Throughput comparison (tok/s/GPU)
      F.panel(ctx, 26, 56, 444, 294, {
        color: C.GREY_D, title: '3B Throughput (tok/s/GPU, seq=4096, H100)', titleColor: C.WHITE,
      });
      const lx = 84, ly = 96, lw = 364, lh = 196, maxT = 16000;
      for (const v of [0, 5000, 10000, 15000]) {
        const yy = ly + lh - (v / maxT) * lh;
        F.seg(ctx, lx, yy, lx + lw, yy, '#1d2029', { width: 1 });
        F.tx(ctx, v === 0 ? '0' : `${v / 1000}k`, lx - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, lx, ly + lh, lx + lw, ly + lh, C.GREY_C, { width: 1.2 });
      F.seg(ctx, lx, ly, lx, ly + lh, C.GREY_C, { width: 1.2 });

      const div1 = lx + 3 * 72 - 4;
      F.seg(ctx, div1, ly, div1, ly + lh, K.oom, { width: 1.6, dash: [5, 4] });
      F.tx(ctx, 'NVLink', div1 - 8, ly + 10, { size: 10.5, color: K.ok, align: 'right', bold: true });
      F.tx(ctx, 'EFA cliff', div1 + 8, ly + 10, { size: 10.5, color: K.oom, align: 'left', bold: true });

      pb.tp_vals.forEach((tpv, i) => {
        const gx = lx + 12 + i * 72;
        const h1 = (pb.tp_tok_s_gpu[i] / maxT) * lh;
        const h2 = (pb.tpsp_tok_s_gpu[i] / maxT) * lh;
        const dim = (st >= 0.5 && st < 1.5 && tpv > 8) || (st >= 1.5 && st < 2.5 && tpv <= 8);
        ctx.save();
        ctx.globalAlpha = dim ? 0.35 : 0.85;
        ctx.fillStyle = K.param;
        ctx.fillRect(gx, ly + lh - h1, 22, h1);
        ctx.fillStyle = K.act;
        ctx.fillRect(gx + 25, ly + lh - h2, 22, h2);
        ctx.restore();
        F.tx(ctx, `TP${tpv}`, gx + 23, ly + lh + 15, { size: 11, color: C.GREY_A, font: 'mono' });
      });
      // Compact legend
      ctx.save();
      ctx.fillStyle = K.param; ctx.fillRect(lx + 10, 326, 12, 10);
      ctx.fillStyle = K.act; ctx.fillRect(lx + 118, 326, 12, 10);
      ctx.restore();
      F.tx(ctx, 'Vanilla TP', lx + 28, 331, { size: 11.5, color: C.GREY_A, align: 'left' });
      F.tx(ctx, 'TP + SP', lx + 136, 331, { size: 11.5, color: K.act, align: 'left', bold: true });

      // Right chart: Max Batch Size comparison (TP vs TP+SP)
      F.panel(ctx, 488, 56, 446, 294, {
        color: C.GREY_D, title: 'Max batch size per TP group (3B, seq=4096)', titleColor: C.WHITE,
      });
      const rx = 542, ry = 96, rw = 368, rh = 196, maxB = 110;
      for (const v of [0, 25, 50, 75, 100]) {
        const yy = ry + rh - (v / maxB) * rh;
        F.seg(ctx, rx, yy, rx + rw, yy, '#1d2029', { width: 1 });
        F.tx(ctx, String(v), rx - 8, yy, { size: 11, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, rx, ry + rh, rx + rw, ry + rh, C.GREY_C, { width: 1.2 });
      F.seg(ctx, rx, ry, rx, ry + rh, C.GREY_C, { width: 1.2 });

      pb.tp_vals.forEach((tpv, i) => {
        const gx = rx + 12 + i * 72;
        const b1 = pb.tp_max_bs[i], b2 = pb.tpsp_max_bs[i];
        const h1 = (b1 / maxB) * rh, h2 = (b2 / maxB) * rh;
        ctx.save();
        ctx.fillStyle = K.param; ctx.globalAlpha = 0.8;
        ctx.fillRect(gx, ry + rh - h1, 22, h1);
        ctx.fillStyle = K.ok; ctx.globalAlpha = 0.88;
        ctx.fillRect(gx + 25, ry + rh - h2, 22, h2);
        ctx.restore();
        F.tx(ctx, String(b1), gx + 11, ry + rh - h1 - 9, { size: 10.5, color: K.param, font: 'mono' });
        F.tx(ctx, String(b2), gx + 36, ry + rh - h2 - 9, { size: 10.5, color: K.ok, font: 'mono', bold: true });
        F.tx(ctx, `TP${tpv}`, gx + 23, ry + rh + 15, { size: 11, color: C.GREY_A, font: 'mono' });
      });
      F.tx(ctx, 'TP+SP batch gain: 1.67x at TP8 (20 vs 12), 5.0x at TP32 (100 vs 20)', 711, 331, {
        size: 10.5, color: K.ok, bold: true,
      });

      // Bottom bridge to Ch 4 (CP) and Ch 5 (PP)
      const hiCP = st >= 2.5 && st < 3.5;
      const hiPP = st >= 3.5;
      F.panel(ctx, 26, 364, 444, 102, {
        color: hiCP ? K.hi : K.cp, fill: K.cp, fillAlpha: hiCP ? 0.2 : 0.07,
        title: 'Limit 1: Ultra-long sequences (128k+) -> Context Parallelism', titleColor: hiCP ? K.hi : K.cp,
      });
      F.tx(ctx, 'Inside the TP region, attention still processes full sequence length s.', 248, 412, { size: 12, color: C.WHITE });
      F.tx(ctx, 'Chapter 4 shards s across the entire block via Ring Attention.', 248, 438, { size: 11.5, color: C.GREY_A });

      F.panel(ctx, 488, 364, 446, 102, {
        color: hiPP ? K.hi : K.pp, fill: K.pp, fillAlpha: hiPP ? 0.2 : 0.07,
        title: 'Limit 2: Models exceeding 1 node (TP=8) -> Pipeline Parallelism', titleColor: hiPP ? K.hi : K.pp,
      });
      F.tx(ctx, 'Crossing nodes with TP=16 triggers a 43% throughput cliff over EFA.', 711, 412, { size: 12, color: C.WHITE });
      F.tx(ctx, 'Chapter 5 splits layers across nodes using tiny P2P boundary transfers.', 711, 438, { size: 11.5, color: C.GREY_A });
    }, { st: 0 });

    const n = F.note(s, 'TP+SP matches TP throughput while unlocking dramatically larger batches, yet still caps at one node.');
    s.step('Playbook 3B H100 cluster benchmarks: per-GPU throughput (left) and max batch size (right) for TP vs TP+SP.', t => {
      t.set(L, { st: 0 });
      F.say(t, n, 'TP+SP delivers strictly more memory headroom at equal communication volume across every TP degree.');
    });
    s.step('Intra-node sweet spot (TP = 2, 4, 8): equal throughput (~10.8k at TP=8) with +67% larger batch (20 vs 12).', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Within one 8-GPU NVLink node, enabling SP is essentially free and expands maximum batch size from 12 to 20.');
    });
    s.step('Inter-node cliff (TP = 16, 32): both methods drop ~43% at TP=16 over EFA, even as TP+SP fits batch size 100.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'High TP+SP shrinks activations enough to fit 5x larger batches at TP=32, but inter-node EFA still starves compute.');
    });
    s.step('Remaining limit 1: scaling context to 128k+ still overflows TP-region attention -> Context Parallelism (Ch 4).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Because attention inside the TP region sees full sequence length s, long contexts need Context Parallelism.');
    });
    s.step('Remaining limit 2: models too large for 1 node (TP = 8) cannot cross EFA with TP -> Pipeline Parallelism (Ch 5).', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'To scale beyond 8 GPUs without inter-node AllReduce stalls, Chapter 5 partitions layers via Pipeline Parallelism.');
    });
    s.done();
  })();
})();
