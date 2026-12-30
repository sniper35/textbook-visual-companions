/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 5:
 * "Training" (book pp. 51-71, PDF pp. 52-72).
 * Uses engine/scene.js, engine/plot.js, assets/fig.js (ScaleFig), and assets/ch05-data.js (window.CH05).
 *
 * Colour key (ScaleFig.K):
 *   K.comp GREEN (compute-bound, MXU FLOPs/s C, T_math, backward dL/dx)
 *   K.comm RED (comms-bound, T_comms, pipeline bubbles, contracting dim)
 *   K.weight PURPLE_A (weights W_in, W_out)
 *   K.act BLUE (activations In, Tmp, Out, HBM BW, backward dL/dW)
 *   K.ici ORANGE (ICI links, collectives, pipeline forward pass)
 *   K.axisX TEAL (mesh axis X / DP / FSDP)
 *   K.axisY GOLD (mesh axis Y / Tensor Parallelism, roofline ridge point)
 *   K.axisZ PINK (mesh axis Z / Pipeline Parallelism, DCN)
 *   K.opt MAROON_A (optimizer states, HBM capacity wall)
 *   K.hi YELLOW (active hop, {U_X} partial-sum badge, operating point)
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = window.ScaleFig;
  const D = window.CH05;
  if (!F || !D) return;

  const {
    K, lerp, clamp, G, R,
    vec, seg, dot, tx, panel, box, bow, fade, layer, facts, axes, polyline,
    roofline, torusMesh, ringCollective, shardGrid, shardedMatmul, pipelineSchedule,
  } = F;

  const go = (t, L, st, dur = 0.85) => t.to(L, { st }, { dur });
  const fx = (v, d = 1) => Number(v).toFixed(d);

  // ==================================================================
  // Scene 1: Four Training Parallelism Schemes (Sec 5.1, Book Fig. 10, pp. 51-52)
  // ==================================================================
  function sceneFourSchemes() {
    const s = new Scene('#s-four-schemes');

    const schemes = [
      {
        name: 'Unsharded Transformer MLP block (Book Fig. 10)',
        formula: 'In[B, D] ·_{D} W_{in}[D, F] ·_{F} W_{out}[F, D] → Out[B, D]',
        inRows: 1, inCols: 1, inR: 'B', inC: 'D', inRep: true,
        w1Rows: 1, w1Cols: 1, w1R: 'D', w1C: 'F', w1Rep: true,
        w2Rows: 1, w2Cols: 1, w2R: 'F', w2C: 'D', w2Rep: true,
        facts: [
          ['Fwd FLOPs / layer', '4 B D F', K.comp],
          ['Bwd FLOPs / layer', '8 B D F', K.comp],
          ['Total per layer', '12 B D F', K.hi],
          ['Single-chip rule', 'B > C / W_HBM', K.axisY],
          ['v5p HBM ridge', '163.9 tokens', K.act],
        ],
      },
      {
        name: '1. Pure Data Parallelism (axis X shards batch B)',
        formula: 'In[B_{X}, D] ·_{D} W_{in}[D, F] ·_{F} W_{out}[F, D] → Out[B_{X}, D]',
        inRows: 4, inCols: 1, inR: 'B_{X}', inC: 'D', inRep: false,
        w1Rows: 1, w1Cols: 1, w1R: 'D', w1C: 'F', w1Rep: true,
        w2Rows: 1, w2Cols: 1, w2R: 'F', w2C: 'D', w2Rep: true,
        facts: [
          ['Params & Adam', 'replicated (10P)', K.opt],
          ['Fwd comms', '0 bytes', K.comp],
          ['Bwd comms', 'AllReduce 8DF', K.ici],
          ['Comms-bound if', 'B/X < 2550/n', K.comm],
          ['v5p max model', '~9.6B params', K.opt],
        ],
      },
      {
        name: '2. Fully-Sharded Data Parallelism (FSDP / ZeRO-3)',
        formula: 'In[B_{X}, D] ·_{D} W_{in}[D_{X}, F] ·_{F} W_{out}[F, D_{X}] → Out[B_{X}, D]',
        inRows: 4, inCols: 1, inR: 'B_{X}', inC: 'D', inRep: false,
        w1Rows: 4, w1Cols: 1, w1R: 'D_{X}', w1C: 'F', w1Rep: false,
        w2Rows: 1, w2Cols: 4, w2R: 'F', w2C: 'D_{X}', w2Rep: false,
        facts: [
          ['Params & Adam', '10P / X per chip', K.comp],
          ['Fwd comms', 'AllGather 4DF', K.ici],
          ['Bwd comms', 'RS+AG 8DF', K.ici],
          ['Comms-bound if', 'B/X < 2550/n', K.axisX],
          ['Overlap', 'async off path', K.comp],
        ],
      },
      {
        name: '3. Tensor Parallelism (Megatron / axis Y shards F)',
        formula: 'In[B, D_{Y}] ·_{D} W_{in}[D, F_{Y}] ·_{F} W_{out}[F_{Y}, D] → Out[B, D_{Y}]',
        inRows: 1, inCols: 4, inR: 'B', inC: 'D_{Y}', inRep: false,
        w1Rows: 1, w1Cols: 4, w1R: 'D', w1C: 'F_{Y}', w1Rep: false,
        w2Rows: 4, w2Cols: 1, w2R: 'F_{Y}', w2C: 'D', w2Rep: false,
        facts: [
          ['Activations', 'moved on path', K.comm],
          ['Fwd comms', 'AG + RS 4BD', K.ici],
          ['Bwd comms', 'AG + RS 4BD', K.ici],
          ['Comms-bound if', 'Y > n F / 2550', K.axisY],
          ['Batch dependence', 'independent of B', K.hi],
        ],
      },
      {
        name: '4. Pipeline Parallelism (axis Z shards L layers)',
        formula: 'In[L_{Z}, B, D][i] ·_{D} W_{in}[L_{Z}, D, F][i] ·_{F} W_{out}[L_{Z}, F, D][i] → Out[L_{Z}, B, D][i]',
        inRows: 2, inCols: 2, inR: 'L_{Z}', inC: 'B, D', inRep: false,
        w1Rows: 2, w1Cols: 2, w1R: 'L_{Z}', w1C: 'D, F', w1Rep: false,
        w2Rows: 2, w2Cols: 2, w2R: 'L_{Z}', w2C: 'F, D', w2Rep: false,
        facts: [
          ['Weights split', 'L / Z layers', K.axisZ],
          ['Stage hop comms', '2 B D per boundary', K.comp],
          ['Link tolerance', 'works on slow DCN', K.axisZ],
          ['Main overhead', 'pipeline bubble', K.comm],
          ['Bubble (1F1B)', '(P-1)/(P-1+M)', K.hi],
        ],
      },
    ];

    const L = layer(s, (ctx, p) => {
      const idx = clamp(Math.round(p.st), 0, 4);
      const sc = schemes[idx];
      tx(ctx, sc.name, 480, 26, { size: 16, color: C.WHITE, bold: true });

      // Top formula banner
      panel(ctx, 42, 46, 876, 42, { color: K.ici, fill: K.ici, fillAlpha: 0.08, radius: 8 });
      tx(ctx, sc.formula, 480, 67, { size: 14.5, color: K.hi, font: 'math', bold: true });

      const axisCol = idx === 3 ? K.axisY : idx === 4 ? K.axisZ : K.axisX;
      const cellCol = (base, rep) => (r, c, k) => (rep ? base : K.CHIP[k % 4]);
      const cellTxt = (prefix, rep) => (r, c, k) => (rep ? prefix : `T${k}`);

      // Three matrices across left-to-center (x = 58 .. 610)
      const gIn = shardGrid(ctx, {
        x: 62, y: 142, w: 128, h: 122, rows: sc.inRows, cols: sc.inCols,
        name: 'In', nameColor: K.act,
        rowLabel: sc.inR, rowColor: idx === 1 || idx === 2 ? K.axisX : idx === 4 ? K.axisZ : K.act,
        colLabel: sc.inC, colColor: idx === 3 ? K.axisY : C.GREY_B,
        replicated: sc.inRep,
        cellColor: cellCol(K.act, sc.inRep),
        cellText: cellTxt('All', sc.inRep),
        cellSize: 11.5,
      });

      tx(ctx, '·_{D}', gIn.right + 12, gIn.cy, { size: 17, color: K.comm, font: 'math', bold: true });

      const gW1 = shardGrid(ctx, {
        x: 254, y: 142, w: 136, h: 122, rows: sc.w1Rows, cols: sc.w1Cols,
        name: 'W_{in}', nameColor: K.weight,
        rowLabel: sc.w1R, rowColor: idx === 2 ? K.axisX : idx === 4 ? K.axisZ : K.weight,
        colLabel: sc.w1C, colColor: idx === 3 ? K.axisY : C.GREY_B,
        replicated: sc.w1Rep,
        cellColor: cellCol(K.weight, sc.w1Rep),
        cellText: cellTxt('Rep', sc.w1Rep),
        cellSize: 11.5,
      });

      tx(ctx, '·_{F}', gW1.right + 12, gW1.cy, { size: 17, color: K.comm, font: 'math', bold: true });

      const gW2 = shardGrid(ctx, {
        x: 454, y: 142, w: 136, h: 122, rows: sc.w2Rows, cols: sc.w2Cols,
        name: 'W_{out}', nameColor: K.weight,
        rowLabel: sc.w2R, rowColor: idx === 3 ? K.axisY : idx === 4 ? K.axisZ : K.weight,
        colLabel: sc.w2C, colColor: idx === 2 ? K.axisX : C.GREY_B,
        replicated: sc.w2Rep,
        cellColor: cellCol(K.weight, sc.w2Rep),
        cellText: cellTxt('Rep', sc.w2Rep),
        cellSize: 11.5,
      });

      // Right facts panel (w = 304 -> inner = 280, size = 11.5)
      facts(ctx, 622, 118, 296, sc.facts, {
        title: 'Scaling profile (TPU v5p)', titleColor: axisCol, color: axisCol,
        size: 11.5, lh: 26,
      });

      // Bottom visual bar comparing communication volume & memory scaling
      panel(ctx, 42, 326, 876, 174, {
        title: 'Communication locus and per-chip memory scaling across the 4 schemes',
        titleColor: C.GREY_A, color: C.GREY_D,
      });

      const cols = [
        { k: 'DP', col: K.axisX, mem: '10P (full)', comm: 'Bwd AR(W)', tag: 'Batch B', active: idx === 1 },
        { k: 'FSDP', col: K.axisX, mem: '10P / X', comm: 'AG(W)+RS(dW)', tag: 'Weights W', active: idx === 2 },
        { k: 'TP (MP)', col: K.axisY, mem: '10P / Y', comm: 'AG+RS(Act)', tag: 'Activations', active: idx === 3 },
        { k: 'Pipeline', col: K.axisZ, mem: '10P / Z', comm: '1-hop Act', tag: 'Layers L', active: idx === 4 },
      ];
      cols.forEach((it, j) => {
        const bx = 66 + j * 212, by = 368, bw = 194, bh = 112;
        const hi = it.active || idx === 0;
        panel(ctx, bx, by, bw, bh, {
          color: it.active ? it.col : C.GREY_D,
          fill: it.col, fillAlpha: it.active ? 0.16 : 0.04,
          radius: 7, width: it.active ? 2.4 : 1.3,
        });
        tx(ctx, it.k, bx + bw / 2, by + 20, { size: 14, color: hi ? it.col : C.GREY_B, bold: true });
        tx(ctx, `State: ${it.mem}`, bx + bw / 2, by + 48, { size: 12, color: hi ? C.WHITE : C.GREY_B, font: 'mono' });
        tx(ctx, it.comm, bx + bw / 2, by + 72, { size: 12, color: hi ? K.ici : C.GREY_C, font: 'mono' });
        tx(ctx, `Moves / splits: ${it.tag}`, bx + bw / 2, by + 95, { size: 11.5, color: C.GREY_B });
      });
    }, { st: 0 });

    s.step(
      'Chapter 5 simplifies each Transformer layer to two MLP matmuls (Book Fig. 10), W_in[D, F] and W_out[F, D], consuming 4BDF forward and 8BDF backward FLOPs. Every training strategy is uniquely defined by how it shards In, W_in, and W_out.',
      t => { t.mark(); }
    );
    s.step(
      'Pure data parallelism (DP) shards only the batch axis B across X chips and replicates every weight and optimizer state. Forward communication is zero, while backward runs an asynchronous AllReduce on weight gradients.',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'Fully-sharded data parallelism (FSDP or ZeRO-3) also shards weights and optimizer states along X, cutting parameter memory by X while replacing each backward AllReduce with an AllGather plus ReduceScatter of the same byte volume.',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Tensor parallelism (Megatron sharding) shards the hidden dimension D on activations and the feed-forward dimension F on weights along axis Y. Activations move on the critical path, and the compute-bound limit Y < n_axes F / 2550 does not depend on batch size B.',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Pipeline parallelism shards L layers along axis Z and passes microbatched activations across one hop between adjacent stages. Its communication volume is tiny (2BD per boundary), trading bandwidth pressure for pipeline bubbles.',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 2: Pure DP vs ZeRO-1/2/3 Memory & Collective Equivalence (Sec 5.1.1-5.1.2 & App. A)
  // ==================================================================
  function sceneDpVsFsdp() {
    const s = new Scene('#s-dp-vs-fsdp');
    const za = D.dp_fsdp.zero_appendix_a;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Pure DP vs ZeRO-1 / ZeRO-2 / ZeRO-3 memory and collective equivalence', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Left half: Stacked bar chart of per-device model state memory (Appendix A Fig. 1: 7.5B, N_d = 64)
      panel(ctx, 34, 52, 466, 444, {
        title: 'Per-chip model state (7.5B params, N = 64, K = 12)',
        titleColor: K.opt, color: C.GREY_D,
      });

      const stages = [
        { name: 'Pure DP', opt: 90.0, grad: 15.0, param: 15.0, tot: za.baseline_gb, hi: p.st < 0.5 },
        { name: 'ZeRO-1', opt: 90.0 / 64, grad: 15.0, param: 15.0, tot: za.zero1_gb, hi: p.st >= 0.5 && p.st < 1.5 },
        { name: 'ZeRO-2', opt: 90.0 / 64, grad: 15.0 / 64, param: 15.0, tot: za.zero2_gb, hi: p.st >= 1.5 && p.st < 2.5 },
        { name: 'ZeRO-3', opt: 90.0 / 64, grad: 15.0 / 64, param: 15.0 / 64, tot: za.zero3_gb, hi: p.st >= 2.5 },
      ];

      // Horizontal log-scaled / clamped bar chart so 120 GB and 1.88 GB are both legible
      const bx0 = 114, bwMax = 300, maxGB = 125;
      const hbmX = bx0 + (96 / maxGB) * bwMax;

      // TPU v5p 96 GB HBM wall line
      seg(ctx, hbmX, 94, hbmX, 342, K.comm, { width: 2, dash: [5, 4] });
      tx(ctx, 'TPU v5p HBM (96 GB)', hbmX - 4, 86, { size: 11.5, color: K.comm, align: 'right', bold: true });

      stages.forEach((st, i) => {
        const y = 108 + i * 60;
        const rev = i === 0 ? 1 : clamp(G(p, i));
        const active = st.hi;
        tx(ctx, st.name, bx0 - 10, y + 18, {
          size: 13, color: active ? C.WHITE : C.GREY_B, align: 'right', bold: active,
        });
        const wP = (st.param / maxGB) * bwMax * rev;
        const wG = (st.grad / maxGB) * bwMax * rev;
        const wO = (st.opt / maxGB) * bwMax * rev;

        if (wP > 0.5) box(ctx, bx0, y + 2, Math.max(4, wP), 30, '', K.weight, { fill: K.weight, fillAlpha: 0.5, radius: 3 });
        if (wG > 0.5) box(ctx, bx0 + Math.max(4, wP), y + 2, Math.max(4, wG), 30, '', K.act, { fill: K.act, fillAlpha: 0.5, radius: 3 });
        if (wO > 0.5) box(ctx, bx0 + Math.max(4, wP) + Math.max(4, wG), y + 2, Math.max(4, wO), 30, '', K.opt, { fill: K.opt, fillAlpha: 0.5, radius: 3 });

        if (rev > 0.3) {
          const endX = bx0 + Math.max(4, wP) + Math.max(4, wG) + Math.max(4, wO);
          tx(ctx, `${fx(st.tot, 1)} GB`, endX + 8, y + 18, {
            size: 12.5, color: st.tot > 96 ? K.comm : K.comp, font: 'mono', align: 'left', bold: true,
          });
        }
      });

      // Legend inside left panel
      const leg = [
        [K.weight, 'Params (2B)'],
        [K.act, 'Grads (2B)'],
        [K.opt, 'Adam fp32 (12B)'],
      ];
      leg.forEach((it, idx) => {
        const lx = 54 + idx * 144, ly = 362;
        box(ctx, lx, ly, 14, 14, '', it[0], { fill: it[0], fillAlpha: 0.55, radius: 3 });
        tx(ctx, it[1], lx + 20, ly + 7, { size: 12, color: C.GREY_A, align: 'left' });
      });

      // Note comparing 10 bytes/param (book p. 54) vs 16 bytes/param (App. A ZeRO)
      panel(ctx, 50, 392, 434, 88, { color: K.axisX, fill: K.axisX, fillAlpha: 0.06, radius: 7 });
      tx(ctx, 'Memory accounting note (book p. 54 vs p. 70)', 62, 411, {
        size: 12.5, color: K.axisX, align: 'left', bold: true,
      });
      tx(ctx, 'Book Ch 5 body: 10 bytes/param (bf16 W + fp32 m, v)', 62, 434, { size: 11.8, color: C.GREY_A, align: 'left' });
      tx(ctx, 'App. A ZeRO Fig. 1: 16 bytes/param (+ fp32 master, grads)', 62, 456, { size: 11.8, color: C.GREY_B, align: 'left' });

      // Right half: Ring collective decomposition AllReduce = ReduceScatter + AllGather
      panel(ctx, 518, 52, 408, 444, {
        title: 'Why ZeRO-3 has the same ICI threshold as Pure DP',
        titleColor: K.ici, color: C.GREY_D,
      });

      const kRing = clamp(Math.round(p.st), 0, 4);   // one collective per step
      const hopU = (p.st + 0.5) % 1;                 // packets rest halfway along each link
      const isRS = kRing === 2 || kRing === 4, isAG = kRing === 3;
      const ringLines = [
        ['Pure DP', 'AllReduce(dW)', '2V / W_ICI'],
        ['ZeRO-1', 'AllReduce(dW)', '2V / W_ICI'],
        ['ZeRO-2', 'ReduceScatter(dW)', 'V / W_ICI'],
        ['FSDP fwd', 'AllGather(W)', 'V / W_ICI'],
        ['FSDP bwd', 'ReduceScatter(dW)', 'V / W_ICI'],
      ][kRing];
      ringLines.forEach((line, k) => tx(ctx, line, 722, 188 + k * 20, {
        size: k === 1 ? 14 : 12, color: k === 1 ? K.ici : C.GREY_B, bold: k === 1, ...(k === 2 ? { font: 'mono' } : {}),
      }));

      ringCollective(ctx, {
        cx: 722, cy: 208, rx: 120, ry: 78, n: 4, bidirectional: true,
        chipW: 92, chipH: 48,
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`,
          shards: [0, 1, 2, 3].map(k => ({
            text: String(k),
            empty: isRS && k !== i,
          })),
        })),
        transfers: [0, 1, 2, 3].map(i => ({
          from: i, to: (i + 1) % 4, u: hopU, bend: -30,
          color: isAG ? K.axisX : K.ici,
          text: isAG ? `W${i}` : `g${i}`,
        })),
      });

      facts(ctx, 538, 336, 368, [
        ['Pure DP comms / layer', '0 fwd + 8DF bwd', K.ici],
        ['FSDP comms / layer', '4DF fwd + 8DF bwd', K.axisX],
        ['Fwd math / comms ratio', '(B/X) / (C/W_ICI)', K.comp],
        ['Bwd math / comms ratio', '(B/X) / (C/W_ICI)', K.comp],
        ['TPU v5p threshold (3D)', 'B/X > 850 tokens', K.hi],
      ], { title: 'Identical compute-bound threshold', titleColor: K.comp, color: K.comp, size: 11.5, lh: 24 });
    }, { st: 0 });

    s.step(
      'In Pure DP (baseline, Appendix A Fig. 1), a 7.5B parameter model with 16 bytes/param mixed-precision Adam uses 120.0 GB per chip, exceeding TPU v5p HBM (96 GB). Under the book body rule of 10 bytes/param, pure DP caps out near 9.6B parameters.',
      t => { t.mark(); }
    );
    s.step(
      'ZeRO-1 shards the 12-byte Adam optimizer states across N = 64 devices, cutting per-chip state from 120.0 GB down to 31.4 GB while keeping gradients and bf16 weights replicated.',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'ZeRO-2 additionally shards gradients across the 64 devices: each gradient goes through a ReduceScatter instead of a full AllReduce, so a chip keeps only its own 1/64, cutting state further to 16.6 GB per chip.',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'ZeRO-3 (FSDP) shards parameters as well, slashing state by 64x to 1.88 GB per chip. Forward pass runs AllGather(W) on demand (4DF bytes) and frees full weights immediately after each matmul.',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'In the backward pass, FSDP runs AllGather(W) plus ReduceScatter(dW) (8DF bytes total) against 8BDF/X FLOPs. Both forward and backward share the exact same operational intensity threshold as Pure DP: B/X > C / (n_axes W_ICI), or 850 tokens/chip on 3D TPU v5p.',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 3: Code-Mapped FSDP Prefetch & Overlap Timeline (Sec 5.1.2, book p. 56)
  // ==================================================================
  function sceneFsdpOverlap() {
    const s = new Scene('#s-fsdp-overlap', {
      code: {
        title: 'FSDP layer (book p. 56)',
        lang: 'py',
        lines: [
          ['1', 'W_in  = AllGather_X(W_in[D_X, F])'],
          ['2', 'Tmp   = In[B_X, D] @ W_in   # free W_in'],
          ['3', 'W_out = AllGather_X(W_out[F, D_X])'],
          ['4', 'Out   = Tmp[B_X, F] @ W_out # free W_out'],
          ['5', 'dWout = ReduceScatter_X(Tmp.T @ dOut)'],
          ['6', 'W_out = AllGather_X(W_out[F, D_X])'],
          ['7', 'dTmp  = dOut @ W_out.T'],
          ['8', 'dWin  = ReduceScatter_X(dTmp.T @ In)'],
          ['9', 'dIn   = dTmp @ AllGather_X(W_in).T'],
        ],
        vars: {
          W_in: K.weight, W_out: K.weight, In: K.act, Tmp: K.act, Out: K.act,
          AllGather_X: K.ici, ReduceScatter_X: K.ici,
        },
      },
    });

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Overlapping MXU compute and ICI collectives in FSDP (ZeRO-3)', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Dual-track timeline (MXU compute stream vs ICI network stream)
      const x0 = 132, twW = 770, yMXU = 84, yICI = 166, rh = 58;
      panel(ctx, x0, yMXU, twW, rh, { color: K.comp, fill: K.comp, fillAlpha: 0.05, radius: 6 });
      panel(ctx, x0, yICI, twW, rh, { color: K.ici, fill: K.ici, fillAlpha: 0.05, radius: 6 });
      tx(ctx, 'MXU Compute', x0 - 12, yMXU + rh / 2, { size: 13, color: K.comp, align: 'right', bold: true });
      tx(ctx, 'ICI Collectives', x0 - 12, yICI + rh / 2, { size: 13, color: K.ici, align: 'right', bold: true });

      // Smoothly interpolate B/X from compute-bound (1200) to threshold (850) to comms-bound (450)
      const bxTok = p.st <= 3 ? 1200 : lerp(1200, 450, clamp(p.st - 3));
      const commScale = 850 / bxTok; // <1 compute-bound, >1 comms-bound
      // Time unit = one ICI collective (4DF/X bytes, fixed). A matmul lasts m = (B/X)/850 units, so it shrinks with B/X.
      // A matmul starts when the one before it is done and its weights have arrived; collectives share one lane.
      const m = bxTok / 850, U = 75, gap = 0.3;
      const f1 = Math.max(1, m), f2 = f1 + Math.max(1, m), fEnd = f2 + m;      // forward matmuls start here
      const b0 = fEnd + gap, tmp = b0 + Math.max(1, m), rs1 = tmp;             // dW_out, dTmp, RS(dW_out)
      const dwi = tmp + m, ag4 = Math.max(rs1 + 1, dwi), din = Math.max(ag4 + 1, dwi + m);
      const tEnd = din + Math.max(1, m);
      const mxuBlocks = [
        { t: 0, lbl: 'prev layer', col: C.GREY_C, g: 0 }, { t: f1, lbl: 'Fwd W_in', col: K.comp, g: 0 }, { t: f2, lbl: 'Fwd W_out', col: K.comp, g: 0 },
        { t: b0, lbl: 'dW_out', col: K.act, g: 1 }, { t: tmp, lbl: 'dTmp', col: K.comp, g: 1 },
        { t: dwi, lbl: 'dW_in', col: K.act, g: 2 }, { t: din, lbl: 'dIn', col: K.comp, g: 2 },
      ];
      const iciBlocks = [
        { t: 0, lbl: 'AG W_in', col: K.ici, g: 0 }, { t: f1, lbl: 'AG W_out', col: K.ici, g: 0 },
        { t: b0, lbl: 'AG W_out', col: K.ici, g: 1 }, { t: rs1, lbl: 'RS dW_out', col: K.axisX, g: 1 },
        { t: ag4, lbl: 'AG W_in', col: K.ici, g: 2 }, { t: din, lbl: 'RS dW_in', col: K.axisX, g: 2 },
      ];
      const stalls = [[m, f1, 0], [f1 + m, f2, 0], [b0 + m, tmp, 1], [dwi + m, din, 2], [din + m, tEnd, 2]];
      const X = t => x0 + 4 + t * U;
      // Playhead rests at the end of the work each step describes: forward, dW_out + dTmp, dW_in + dIn.
      const tPlay = p.st < 1 ? lerp(fEnd, tmp + m, p.st) : lerp(tmp + m, tEnd, clamp(p.st - 1));
      const shown = g => (g === 0 ? 1 : clamp(G(p, g)));

      const lane = (blocks, y, dur, size) => blocks.forEach(b => {
        if (shown(b.g) <= 0.01) return;
        fade(ctx, shown(b.g), () => {
          box(ctx, X(b.t) + 1, y + 8, dur * U - 2, rh - 16, dur * U < 60 ? b.lbl.replace('Fwd ', '').replace(' layer', '') : b.lbl, b.col, {
            fill: b.col, fillAlpha: 0.34, radius: 5, size, font: 'mono', bold: true,
          });
        });
      });
      lane(mxuBlocks, yMXU, m, 11);
      lane(iciBlocks, yICI, 1, 10.5);

      // Time the MXU spends waiting for a collective
      stalls.forEach(([a, b, g]) => {
        if (b - a < 0.04) return;
        fade(ctx, shown(g), () => {
          ctx.save();
          ctx.globalAlpha *= 0.2; ctx.fillStyle = K.comm; ctx.fillRect(X(a) + 1, yMXU + 14, (b - a) * U - 2, rh - 28);
          ctx.restore();
          if ((b - a) * U > 32) tx(ctx, 'stall', (X(a) + X(b)) / 2, yMXU + rh / 2, { size: 10.5, color: K.comm, bold: true });
        });
      });

      // Weights arrive, then the matmul that needs them can start
      [[1, f1, 0], [f1 + 1, f2, 0], [b0 + 1, tmp, 1], [ag4 + 1, din, 2]].forEach(([from, to, g]) => {
        fade(ctx, shown(g), () => bow(ctx, X(from) - 4, yICI + 8, X(to) + 5, yMXU + rh - 8, K.hi, { bend: -6, width: 1.6 }));
      });
      tx(ctx, 'forward', X(fEnd / 2), yMXU - 8, { size: 11, color: C.GREY_B });
      fade(ctx, shown(1), () => tx(ctx, 'backward', X((b0 + tEnd) / 2), yMXU - 8, { size: 11, color: C.GREY_B }));
      if (commScale > 1.05) {
        tx(ctx, `Each collective outlasts its matmul: the MXU stalls ${((1 - m) * 100).toFixed(0)}% of the time waiting for ICI.`, x0 + twW / 2, yICI + rh + 18, {
          size: 13, color: K.comm, bold: true,
        });
      } else {
        tx(ctx, 'Prefetched AllGather and async ReduceScatter hide completely behind MXU math', x0 + twW / 2, yICI + rh + 18, {
          size: 12.5, color: K.comp, bold: true,
        });
      }

      // Bottom split: Left operational intensity gauge, Right real-world scaling examples (book p. 57)
      panel(ctx, 42, 266, 440, 232, {
        title: 'Compute vs ICI time ratio (3D TPU v5p, alpha/3 = 850)',
        titleColor: commScale > 1 ? K.comm : K.comp, color: C.GREY_D,
      });

      const ratio = bxTok / 850;
      const barX = 72, barW = 380;
      // Math bar
      tx(ctx, `T_math  (B/X = ${Math.round(bxTok)} tok/chip)`, barX, 318, { size: 12, color: K.comp, align: 'left', font: 'mono' });
      box(ctx, barX, 330, barW * clamp(bxTok / 1400), 28, '', K.comp, { fill: K.comp, fillAlpha: 0.45, radius: 4 });
      // Comms bar (fixed independent of B/X)
      tx(ctx, 'T_comms (fixed 4DF / (3 W_ICI) per layer)', barX, 384, { size: 12, color: K.ici, align: 'left', font: 'mono' });
      box(ctx, barX, 396, barW * (850 / 1400), 28, '', commScale > 1 ? K.comm : K.ici, {
        fill: commScale > 1 ? K.comm : K.ici, fillAlpha: 0.45, radius: 4,
      });
      // Threshold line at 850
      const thrX = barX + barW * (850 / 1400);
      seg(ctx, thrX, 324, thrX, 372, K.axisY, { width: 2, dash: [4, 3] });
      seg(ctx, thrX, 394, thrX, 434, K.axisY, { width: 2, dash: [4, 3] });
      tx(ctx, '850 tok/chip', thrX, 448, { size: 11.5, color: K.axisY, font: 'mono', bold: true });

      const statusTxt = ratio >= 1
        ? `Compute-bound: T_math / T_comms = ${fx(ratio, 2)}x`
        : `Comms-bound: T_math / T_comms = ${fx(ratio, 2)}x (stalled)`;
      tx(ctx, statusTxt, 262, 476, { size: 13, color: ratio >= 1 ? K.comp : K.comm, bold: true });

      // Right facts panel: Book p. 57 scaling numbers + JAX 8-vCPU check
      facts(ctx, 504, 266, 414, [
        ['1-axis v5p threshold', 'B/X > 2,550 tok/chip', K.axisY],
        ['3-axis v5p threshold', 'B/X > 850 tok/chip', K.comp],
        ['1 full v5p pod (8960)', 'B > 7.62M tokens', K.act],
        ['DeepSeek-V2 (40M)', '~47,059 chips (~5.3 pods)', K.ici],
        ['LLaMA-3 70B (16M)', '~18,824 chips (16.9d @50%)', K.weight],
        ['8-vCPU JAX FSDP err', `${D.jax_verify.fsdp_dwin_rel.toExponential(2)}`, K.comp],
      ], { title: 'Verified FSDP scaling limits (book p. 57)', titleColor: K.axisX, color: K.axisX, size: 11.5, lh: 29 });

      // Subtle progress indicator along timeline
      if (p.st < 2.5) {
        seg(ctx, X(tPlay), yMXU - 4, X(tPlay), yICI + rh + 4, K.hi, { width: 1.6, dash: [3, 3] });
      }
    }, { st: 0 });

    s.step(
      'In the forward pass, FSDP prefetches W_in and W_out along axis X during the preceding layer, runs the local matmuls on In[B_X, D], and immediately frees the full weight buffers to keep HBM lean.',
      { hl: ['1', '2', '3', '4'], tok: ['W_in', 'W_out', 'AllGather_X'], watch: { 'B/X': '1200', regime: 'compute-bound' } },
      t => { t.mark(); }
    );
    s.step(
      'When the backward pass starts, dW_out is computed locally as an unreduced partial sum {U_X} and ReduceScattered asynchronously while W_out is re-gathered to compute activation gradient dTmp.',
      { hl: ['5', '6', '7'], tok: ['ReduceScatter_X', 'W_out'], watch: { 'B/X': '1200', comms: 'overlapped' } },
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'Next, dW_in is ReduceScattered across X while W_in is re-gathered for dIn. Every backward collective sits off the critical path and overlaps cleanly with the 8BDF/X backward FLOPs.',
      { hl: ['8', '9'], tok: ['ReduceScatter_X', 'W_in'], watch: { 'B/X': '1200', ratio: '1.41x' } },
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Because communication volume per layer is fixed at 4DF forward and 8DF backward while compute scales with B/X, pure FSDP reaches ~18,824 TPU v5p chips for a 16M-token LLaMA-3 70B batch (16.9 days at 50% MFU).',
      { hl: ['1', '5', '8'], tok: ['AllGather_X', 'ReduceScatter_X'], watch: { 'B/X': '1200', limit: '850/chip' } },
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Once per-device batch B/X drops below 850 tokens/chip (shown here at 450 tok/chip), T_math shrinks below the fixed ICI AllGather/ReduceScatter duration and MXUs stall waiting on weights.',
      { hl: ['1', '3', '6', '9'], tok: ['AllGather_X'], watch: { 'B/X': '450', regime: 'comms-bound' } },
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 4: Megatron Tensor Parallelism & Batch-Independent Y_max (Sec 5.1.3)
  // ==================================================================
  function sceneTpMegatron() {
    const s = new Scene('#s-tp-megatron', {
      code: {
        title: 'Tensor Parallelism (book p. 59)',
        lang: 'py',
        lines: [
          ['1', 'In[B, D]       = AllGather_Y(In[B, D_Y])'],
          ['2', 'Tmp[B, F_Y]    = In[B, D] @ W_in[D, F_Y]'],
          ['3', 'Out[B, D]{U_Y} = Tmp[B, F_Y] @ W_out[F_Y, D]'],
          ['4', 'Out[B, D_Y]    = ReduceScatter_Y(Out{U_Y})'],
        ],
        vars: {
          In: K.act, Tmp: K.act, Out: K.act, W_in: K.weight, W_out: K.weight,
          AllGather_Y: K.ici, ReduceScatter_Y: K.ici,
        },
      },
    });

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Megatron 1D Tensor Parallelism: moving activations instead of weights', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Top half: 4-stage pipeline across the single MLP block (In[B, D_Y] -> In[B, D] -> Tmp[B, F_Y] -> Out{U_Y} -> Out[B, D_Y])
      const yG = 94, hG = 94;
      const g1 = shardGrid(ctx, {
        x: 44, y: yG, w: 94, h: hG, rows: 1, cols: 4,
        name: 'In[B, D_{Y}]', nameColor: K.act, nameSize: 13.5,
        colLabel: 'D_{Y}', colColor: K.axisY, cellSize: 10.5,
      });

      const uAG = clamp(G(p, 0));
      vec(ctx, g1.right + 8, g1.cy, 206, g1.cy, K.comm, { width: 2.4, u: uAG });
      tx(ctx, 'AllGather_{Y}', 174, g1.cy - 22, { size: 11.5, color: K.comm, font: 'math', bold: true });
      tx(ctx, '2BD bytes', 174, g1.cy + 18, { size: 11, color: C.GREY_B, font: 'mono' });

      const g2 = shardGrid(ctx, {
        x: 214, y: yG, w: 94, h: hG, rows: 1, cols: 1,
        name: 'In[B, D]', nameColor: K.act, nameSize: 13.5,
        replicated: true, cellColor: () => K.act, cellText: () => 'Full', cellSize: 11.5,
      });

      tx(ctx, '· W_{in}[D, F_{Y}]', 354, g2.cy - 18, { size: 12, color: K.weight, font: 'math', bold: true });
      vec(ctx, g2.right + 8, g2.cy, 398, g2.cy, K.comp, { width: 2.2, u: clamp(G(p, 1)) });
      tx(ctx, '0 comms', 354, g2.cy + 18, { size: 11, color: K.comp, font: 'mono' });

      let g3, g4;
      fade(ctx, Math.max(0.25, G(p, 1)), () => {
        g3 = shardGrid(ctx, {
          x: 406, y: yG, w: 104, h: hG, rows: 1, cols: 4,
          name: 'Tmp[B, F_{Y}]', nameColor: K.comp, nameSize: 13.5,
          colLabel: 'F_{Y}', colColor: K.axisY, cellSize: 10.5,
        });
      });

      tx(ctx, '· W_{out}[F_{Y}, D]', 566, g3.cy - 18, { size: 12, color: K.weight, font: 'math', bold: true });
      vec(ctx, g3.right + 8, g3.cy, 616, g3.cy, K.weight, { width: 2.2, u: clamp(G(p, 2)) });
      tx(ctx, 'local sum', 566, g3.cy + 18, { size: 11, color: K.hi, font: 'mono' });

      fade(ctx, Math.max(0.25, G(p, 2)), () => {
        g4 = shardGrid(ctx, {
          x: 624, y: yG, w: 94, h: hG, rows: 1, cols: 1,
          name: 'Out[B, D]{U_{Y}}', nameColor: K.hi, nameSize: 13.5,
          cellColor: () => K.hi, cellText: () => 'Part', cellSize: 11.5,
        });
      });

      const uRS = clamp(G(p, 3));
      vec(ctx, g4.right + 8, g4.cy, 804, g4.cy, K.comm, { width: 2.4, u: uRS });
      tx(ctx, 'ReduceScatter_{Y}', 766, g4.cy - 22, { size: 11.5, color: K.comm, font: 'math', bold: true });
      tx(ctx, '2BD bytes', 766, g4.cy + 18, { size: 11, color: C.GREY_B, font: 'mono' });

      fade(ctx, Math.max(0.25, uRS), () => {
        shardGrid(ctx, {
          x: 812, y: yG, w: 96, h: hG, rows: 1, cols: 4,
          name: 'Out[B, D_{Y}]', nameColor: K.act, nameSize: 13.5,
          colLabel: 'D_{Y}', colColor: K.axisY, cellSize: 10.5,
        });
      });

      // Bottom left: Y_max bar chart across real models on TPU v5p (alpha = 2550)
      panel(ctx, 42, 246, 514, 250, {
        title: 'Maximum compute-bound TP degree Y_{max} = F / 2550 (1 ICI axis, TPU v5p)',
        titleColor: K.axisY, color: C.GREY_D,
      });

      const models = [
        { name: '8B dense (F=16.4k)', yMax: 16384 / 2550, col: K.act },
        { name: 'LLaMA-3 70B (F=28.7k)', yMax: D.tp.y_max_llama3_v5p_exact, col: K.axisY },
        { name: 'Gemma 7B (F=49.2k)', yMax: D.tp.y_max_gemma7b_exact, col: K.comp },
      ];
      const bx0 = 216, bwMax = 290, yCap = 24;
      // Reference dashed lines at Y = 8 and Y = 16
      [8, 16].forEach(yv => {
        const xv = bx0 + (yv / yCap) * bwMax;
        seg(ctx, xv, 286, xv, 440, C.GREY_D, { width: 1.4, dash: [4, 3] });
        tx(ctx, `Y=${yv}`, xv, 454, { size: 11.5, color: C.GREY_B, font: 'mono' });
      });

      models.forEach((m, i) => {
        const yy = 298 + i * 48;
        tx(ctx, m.name, bx0 - 10, yy + 14, { size: 12, color: C.GREY_A, align: 'right' });
        const bw = (m.yMax / yCap) * bwMax;
        box(ctx, bx0, yy, bw, 28, '', m.col, { fill: m.col, fillAlpha: 0.42, radius: 4 });
        tx(ctx, `${fx(m.yMax, 1)}-way`, bx0 + bw + 8, yy + 14, {
          size: 12, color: m.col, font: 'mono', align: 'left', bold: true,
        });
      });

      tx(ctx, 'Notice B cancels in T_math / T_comms = (4BDF / YC) / (4BD / W_ICI) = F / (Y alpha)', 299, 480, {
        size: 11.8, color: K.hi,
      });

      // Bottom right: Precision invariance & critical path facts
      facts(ctx, 576, 246, 342, [
        ['Fwd + Bwd comms', '4BD + 4BD bytes', K.ici],
        ['Critical path?', 'Yes (blocks matmul)', K.comm],
        ['Compute-bound iff', 'Y < n_axes F / 2550', K.axisY],
        ['8-way TP min F (v5p)', '20,400 (v4p: 24,444)', K.act],
        ['bf16 vs int8 limit', 'Identical (2x cancels)', K.comp],
        ['Multi-axis TP', 'Scales Y_max by n_axes', K.hi],
      ], { title: 'Tensor parallelism invariants', titleColor: K.axisY, color: K.axisY, size: 11.5, lh: 30 });
    }, { st: 0 });

    s.step(
      'Tensor parallelism begins with activations sharded on D along Y. Because W_in[D, F_Y] does not shard the contracting dimension D, step 1 must AllGather In[B, D_Y] into In[B, D] directly on the critical path (2BD bytes).',
      { hl: ['1'], tok: ['In', 'AllGather_Y'], watch: { comms: '2BD bytes', path: 'critical' } },
      t => { t.mark(); }
    );
    s.step(
      'Multiplying In[B, D] by W_in[D, F_Y] requires zero communication and leaves the wide hidden activation Tmp[B, F_Y] naturally sharded across Y chips, matching the row sharding of W_out[F_Y, D].',
      { hl: ['2'], tok: ['Tmp', 'W_in'], watch: { comms: '0 bytes', layout: '[B, F_Y]' } },
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'The down-projection contracts the sharded F_Y axis locally on every chip, producing an unreduced partial sum Out[B, D]{U_Y} without an intermediate AllReduce between the two matrices.',
      { hl: ['3'], tok: ['W_out', 'Out'], watch: { state: 'unreduced {U_Y}' } },
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Step 4 finishes the block with ReduceScatter_Y(Out{U_Y}), restoring Out[B, D_Y] for the next layer (another 2BD bytes). Total forward communication is 4BD bytes instead of two full AllReduces.',
      { hl: ['4'], tok: ['ReduceScatter_Y', 'Out'], watch: { total_fwd: '4BD bytes' } },
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Dividing T_math = 4BDF / (YC) by T_comms = 4BD / W_ICI cancels B and D completely, leaving Y < n_axes F / 2550 on TPU v5p (independent of batch size and precision). On 1 axis, LLaMA-3 70B supports up to 11.2-way (8-way safe) and Gemma 7B up to 19.3-way (16-way safe).',
      { hl: ['1', '4'], tok: ['AllGather_Y', 'ReduceScatter_Y'], watch: { 'Y_max(70B)': '11.2-way', 'Y_max(7B)': '19.3-way' } },
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 5: True 2D Mixed FSDP + TP vs Book Fig. 14 Slip & X_opt (Sec 5.1.4)
  // ==================================================================
  function sceneMixed2D() {
    const s = new Scene('#s-mixed-2d');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Mixed 2D FSDP (axis X) + Tensor Parallelism (axis Y) and optimal X_{opt}', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const showSlip = p.st < 0.5;
      // Left panel: 2D sharding of In[B_X, D_Y] and W_in[D_X, F_Y] on 2x2 mesh
      panel(ctx, 36, 52, 464, 246, {
        title: showSlip
          ? 'Book Fig. 14 slip: wrongly labels X axis as replicated'
          : 'True 2D mixed sharding: zero weight duplication',
        titleColor: showSlip ? K.comm : K.comp, color: showSlip ? K.comm : K.comp,
        fill: showSlip ? K.comm : K.comp, fillAlpha: 0.05,
      });

      const inRows = showSlip ? 1 : 2;
      const wRows = showSlip ? 1 : 2;
      shardGrid(ctx, {
        x: 68, y: 116, w: 158, h: 112, rows: inRows, cols: 2,
        name: showSlip ? 'In[B, D_{Y}] (slip)' : 'In[B_{X}, D_{Y}]',
        nameColor: K.act, nameSize: 13.5,
        rowLabel: showSlip ? 'B' : 'B_{X}', rowColor: showSlip ? K.comm : K.axisX,
        colLabel: 'D_{Y}', colColor: K.axisY,
        localShape: showSlip ? '[B, D/Y]' : '[B/X, D/Y]',
        replicated: showSlip,
        cellColor: (r, c, k) => K.CHIP[(showSlip ? c : r * 2 + c) % 4],
        cellText: (r, c) => (showSlip ? `T${c},${c + 2}` : `T(${r},${c})`),
        cellSize: 11.5,
      });

      shardGrid(ctx, {
        x: 294, y: 116, w: 170, h: 112, rows: wRows, cols: 2,
        name: showSlip ? 'W_{in}[D, F_{Y}] (slip)' : 'W_{in}[D_{X}, F_{Y}]',
        nameColor: K.weight, nameSize: 13.5,
        rowLabel: showSlip ? 'D' : 'D_{X}', rowColor: showSlip ? K.comm : K.axisX,
        colLabel: 'F_{Y}', colColor: K.axisY,
        localShape: showSlip ? '[D, F/Y]' : '[D/X, F/Y]',
        replicated: showSlip,
        cellColor: (r, c, k) => K.CHIP[(showSlip ? c : r * 2 + c) % 4],
        cellText: (r, c) => (showSlip ? `T${c},${c + 2}` : `T(${r},${c})`),
        cellSize: 11.5,
      });

      // Right top panel: 2D torus communication shrinkage diagram
      panel(ctx, 518, 52, 406, 246, {
        title: 'Each axis shrinks the other axis collective',
        titleColor: K.ici, color: C.GREY_D,
      });

      torusMesh(ctx, {
        x: 654, y: 128, nx: 4, ny: 2, nz: 1, dx: 70, dy: 80, chipW: 44, chipH: 28,
        wrapX: true, wrapY: false, axisLabels: ['FSDP X', 'TP Y'],
        chipLabel: (ix, iy) => `${ix},${iy}`,
        chipColor: (ix, iy) => (iy === 0 ? K.axisX : K.axisY),
        activeLinks: p.st >= 1.5
          ? [
              { a: [0, 0, 0], b: [1, 0, 0], color: K.axisX, width: 2.8, arrow: true },
              { a: [1, 0, 0], b: [2, 0, 0], color: K.axisX, width: 2.8, arrow: true },
              { a: [2, 0, 0], b: [3, 0, 0], color: K.axisX, width: 2.8, arrow: true },
              { a: [2, 0, 0], b: [2, 1, 0], color: K.axisY, width: 2.8, arrow: true },
              { a: [0, 0, 0], b: [0, 1, 0], color: K.axisY, width: 2.8, arrow: true },
            ]
          : [],
        packets: p.st >= 1.5
          ? [
              { a: [0, 0, 0], b: [3, 0, 0], u: 0.5, color: K.axisX, label: 'W/Y' },
              { a: [0, 0, 0], b: [0, 1, 0], u: 0.5, color: K.axisY },
              { a: [2, 0, 0], b: [2, 1, 0], u: 0.5, color: K.axisY },,
            ]
          : [],
      });

      if (p.st >= 1.5) {
        tx(ctx, 'In/X', 664, 168, { size: 11.5, color: K.axisY, font: 'mono', align: 'left', bold: true });
        tx(ctx, 'In/X', 804, 168, { size: 11.5, color: K.axisY, font: 'mono', align: 'left', bold: true });
      }

      // Bottom half: T_comms(X) U-shaped optimization curve (N=64, B=48,000, F=32,768, M_X=2, M_Y=1)
      panel(ctx, 36, 314, 560, 190, {
        title: 'Minimizing total ICI comms vs FSDP degree X (N = 64, B = 48k, F = 32,768)',
        titleColor: K.hi, color: C.GREY_D,
      });

      const P = axes({
        x: 96, y: 348, w: 478, h: 112,
        xr: [1, 64], yr: [0, 9],
        xt: [1, 4, 8, 16, 32, 64], yt: [0, 2, 4, 6, 8],
        fx: v => String(v), fy: v => `${v}ms`,
        xlab: 'FSDP degree X (with Y = 64 / X)', ylab: 'Time', ylabDx: 38,
        logx: true, xgrid: true,
      });
      P.draw(ctx);

      const D_ex = 8192, F_ex = 32768, B_ex = 48000, N_ex = 64, W_ici = 1.8e11, C_chip = 4.59e14;
      const tMathMs = (4 * B_ex * D_ex * F_ex) / (N_ex * C_chip) * 1e3; // 1.754 ms
      const xs = [];
      for (let i = 0; i <= 48; i++) xs.push(Math.pow(64, i / 48));
      const ptsF = xs.map(x => [x, (4 * D_ex * F_ex) / ((N_ex / x) * W_ici * 2) * 1e3]);
      const ptsM = xs.map(x => [x, (4 * B_ex * D_ex) / (x * W_ici * 1) * 1e3]);
      const ptsT = xs.map((x, i) => [x, ptsF[i][1] + ptsM[i][1]]);

      // Step 3 draws the two collectives, step 4 their sum and its minimum.
      if (p.st > 1.02) {
        polyline(ctx, P, ptsF, K.axisX, { width: 2, dash: [4, 3], u: G(p, 2) });
        polyline(ctx, P, ptsM, K.axisY, { width: 2, dash: [4, 3], u: G(p, 2) });
      }
      if (p.st > 2.02) polyline(ctx, P, ptsT, K.ici, { width: 2.8, u: G(p, 3) });

      // T_math horizontal line
      seg(ctx, P.x, P.Y(tMathMs), P.x + P.w, P.Y(tMathMs), K.comp, { width: 2, dash: [5, 4] });
      tx(ctx, `T_math = ${fx(tMathMs, 2)} ms`, P.x + 6, P.Y(tMathMs) - 10, {
        size: 11.5, color: K.comp, align: 'left', bold: true,
      });

      // Optimal point X_opt = 13.69 and integer choice X = 16, Y = 4
      const xOpt = D.mixed.x_opt_4x4x4_f32768;
      const yOptMs = (4 * D_ex * F_ex) / ((N_ex / xOpt) * W_ici * 2) * 1e3 + (4 * B_ex * D_ex) / (xOpt * W_ici) * 1e3;
      if (p.st >= 2.9) {
        dot(ctx, P.X(xOpt), P.Y(yOptMs), K.hi, 5.5);
        tx(ctx, `X_opt=${fx(xOpt, 1)}`, P.X(xOpt) + 4, P.Y(tMathMs) - 10, {
          size: 11.5, color: K.hi, align: 'right', font: 'mono', bold: true,
        });
      }
      if (p.st >= 3.5) {
        const y16Ms = (4 * D_ex * F_ex) / (4 * W_ici * 2) * 1e3 + (4 * B_ex * D_ex) / (16 * W_ici) * 1e3;
        dot(ctx, P.X(16), P.Y(y16Ms), K.comp, 5.5);
        tx(ctx, 'X=16, Y=4', P.X(16) - 2, P.Y(tMathMs) - 10, {
          size: 11.5, color: K.comp, align: 'left', font: 'mono', bold: true,
        });
      }

      // Bottom right facts card
      facts(ctx, 612, 314, 312, [
        ['FSDP comms', '4DF / (Y W M_X)', K.axisX],
        ['TP comms', '4BD / (X W M_Y)', K.axisY],
        ['Optimal X_opt', 'sqrt((B/F)(M_X/M_Y)N)', K.hi],
        ['Exact X_opt', `${fx(xOpt, 2)} (pick 16x4)`, K.comp],
        ['Min B/N (v5p)', `${fx(D.mixed.b_per_chip_min_f32768, 0)} tok/chip`, K.ici],
        ['8-vCPU 4x2 err', `${D.jax_verify.mixed2d_dwin_rel.toExponential(2)}`, K.comp],
      ], { title: '2D balance (book p. 62)', titleColor: K.hi, color: K.hi, size: 11.5, lh: 24 });
    }, { st: 0 });

    s.step(
      'Book Figure 14 (p. 60) contains a diagram slip: it labels the FSDP axis on In and W_in as replicated (copying Figure 13), even though the surrounding text states mixed FSDP + TP has zero parameter duplication.',
      t => { t.mark(); }
    );
    s.step(
      'In true 2D mixed sharding, In[B_X, D_Y] has local shape [B/X, D/Y] and W_in[D_X, F_Y] has local shape [D/X, F/Y], partitioning every weight and activation across all X*Y chips.',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'The two schemes reinforce each other across the 2D mesh: sharding F by Y shrinks the FSDP weight AllGather by Y, while sharding B by X shrinks the TP activation AllGather by X.',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Minimizing T_FSDP(X) + T_MP(X) with XY = N yields X_opt = sqrt((B/F)(M_X/M_Y)N), where the rising FSDP weight curve meets the falling TP activation curve. For N = 64, B = 48k, F = 32,768, exact X_opt = 13.69 (book rounds to 13.9 using F = 32k).',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Choosing the nearest power-of-2 mesh split X = 16, Y = 4 keeps total ICI communication (1.29 ms) safely beneath T_math (1.75 ms), pushing the minimum compute-bound batch size down to ~397 tokens/chip (half of pure 3D FSDP).',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 6: Reproduction of Book Figures 15 & 16 (Sec 5.1.4, pp. 63-64)
  // ==================================================================
  function sceneMixedRoofline() {
    const s = new Scene('#s-mixed-roofline');
    const f15 = D.mixed.fig15_curves;
    const f16 = D.mixed.fig16_data;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Batch-size regimes: reproducing Book Figures 15 and 16 on TPU v5p', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const showFig16 = p.st >= 2.5;
      if (!showFig16) {
        // Book Fig. 15: T_math / T_comms vs B/N on 4x4x4 TPU v5p (F = 30k)
        const P = axes({
          x: 92, y: 72, w: 582, h: 360,
          xr: [0, 2000], yr: [0.01, 5.0],
          xt: [0, 250, 433.5, 850, 1250, 1500, 2000],
          yt: [0.01, 0.1, 1.0],
          fx: v => (v === 433.5 ? '434' : String(v)),
          fy: v => (v === 1 ? '10^{0}' : v === 0.1 ? '10^{-1}' : '10^{-2}'),
          xlab: 'Per-chip batch size B / N (tokens per chip, F = 30k)',
          ylab: 'T_{math} / T_{comms} (compute / comms ratio)',
          ylabDx: 52, logx: false, logy: true, xgrid: true,
        });

        // Shade three vertical regimes inside plot box
        ctx.save();
        ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
        const xA = P.X(433.5), xB = P.X(850);
        ctx.fillStyle = K.comm; ctx.globalAlpha = 0.09; ctx.fillRect(P.x, P.y, xA - P.x, P.h);
        ctx.fillStyle = K.axisY; ctx.globalAlpha = 0.09; ctx.fillRect(xA, P.y, xB - xA, P.h);
        ctx.fillStyle = K.comp; ctx.globalAlpha = 0.09; ctx.fillRect(xB, P.y, P.x + P.w - xB, P.h);
        ctx.restore();

        P.draw(ctx);

        // Unity line (T_math == T_comms): place regime labels on open left side away from curves
        seg(ctx, P.x, P.Y(1.0), P.x + P.w, P.Y(1.0), C.WHITE, { width: 1.8, dash: [5, 4] });
        tx(ctx, 'Compute-bound (> 1)', P.x + 8, P.Y(1.0) - 12, { size: 11, color: K.comp, align: 'left', bold: true });
        tx(ctx, 'Comms-bound (< 1)', P.x + 8, P.Y(1.0) + 16, { size: 11, color: K.comm, align: 'left', bold: true });

        // Vertical dividers
        seg(ctx, xA, P.y, xA, P.y + P.h, K.axisY, { width: 1.5, dash: [4, 4] });
        seg(ctx, xB, P.y, xB, P.y + P.h, K.axisX, { width: 1.5, dash: [4, 4] });

        const ptsFSDP = f15.map(r => [r.bn, r.fsdp]);
        const ptsMP = f15.map(r => [r.bn, r.mp]);
        const ptsMix = f15.map(r => [r.bn, r.mixed]);

        polyline(ctx, P, ptsFSDP, K.axisX, { width: 2.6, u: 1 });
        polyline(ctx, P, ptsMP, K.axisY, { width: 2.4, u: G(p, 1) });
        polyline(ctx, P, ptsMix, K.comp, { width: 3.0, u: G(p, 2) });

        // Curve end labels with generous vertical clearance (>= 45 px apart)
        tx(ctx, 'FSDP only (~B)', P.X(1940), P.Y(2.35) - 14, { size: 12, color: K.axisX, align: 'right', bold: true });
        if (p.st >= 0.6) {
          tx(ctx, 'MP only (const)', P.X(1940), P.Y(0.55) + 18, { size: 12, color: K.axisY, align: 'right', bold: true });
        }
        if (p.st >= 1.6) {
          tx(ctx, 'Mixed FSDP+TP (~sqrt(B))', P.X(1940), P.Y(1.38) + 2, { size: 12, color: K.comp, align: 'right', bold: true });
        }

        // Regime callouts inside top of plot
        tx(ctx, 'All comms-bound', (P.x + xA) / 2, P.y + 18, { size: 11.5, color: K.comm, bold: true });
        tx(ctx, 'Only Mixed works', (xA + xB) / 2, P.y + 18, { size: 11.5, color: K.axisY, bold: true });
        tx(ctx, 'Pure FSDP & Mixed work', (xB + P.x + P.w) / 2, P.y + 18, { size: 11.5, color: K.comp, bold: true });

        // Right-side summary card
        facts(ctx, 694, 72, 242, [
          ['Slice', '4x4x4 (64)', K.act],
          ['F (d_ff)', '30,000', K.weight],
          ['Mixed min', '434 tok/chip', K.comp],
          ['FSDP min', '850 tok/chip', K.axisX],
          ['Mixed rate', 'sqrt(B)', K.hi],
          ['p. 63 slip', 'square -> sqrt', K.comm],
        ], { title: 'Fig. 15 summary', titleColor: K.comp, color: K.comp, size: 11.5, lh: 28 });
      } else {
        // Book Fig. 16: Step time vs global batch size B on 16x16x16 TPU v5p (N=4096, D=8192, F=32,768)
        const P = axes({
          x: 92, y: 72, w: 572, h: 360,
          xr: [10, 1e8], yr: [3e-9, 30],
          xt: [10, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8],
          yt: [1e-7, 1e-5, 1e-3, 1e-1, 10],
          fx: v => `10^{${Math.round(Math.log10(v))}}`,
          fy: v => `10^{${Math.round(Math.log10(v))}}`,
          xlab: 'Global batch size B (tokens, 16x16x16 TPU v5p, N = 4096)',
          ylab: 'Per-layer forward time (seconds)',
          ylabDx: 52, logx: true, logy: true, xgrid: true,
        });
        P.draw(ctx);

        const toPts = arr => f16.B.map((b, i) => [b, clamp(arr[i], 3e-9, 30)]);
        const u16 = clamp((p.st - 2.5) / 0.5);

        polyline(ctx, P, toPts(f16.t_math), C.WHITE, { width: 2.6, dash: [6, 4], u: 1 });
        polyline(ctx, P, toPts(f16.fsdp_4096), K.weight, { width: 2.4, u: u16 });
        polyline(ctx, P, toPts(f16.mp8_fsdp512), K.comp, { width: 2.8, u: u16 });
        polyline(ctx, P, toPts(f16.mp16_fsdp256), K.ici, { width: 2.0, u: u16 });
        polyline(ctx, P, toPts(f16.mp_4096), K.act, { width: 2.0, u: u16 });

        // Highlight exact crossover B = 1.63e6 (flagging book's 1.6e10 typo) with clean callout above
        const bCrit = D.mixed.b_crit_fig16_exact;
        const tCrit = (4 * bCrit * 8192 * 32768) / (4096 * 4.59e14);
        const xCrit = P.X(bCrit), yCrit = P.Y(tCrit);
        seg(ctx, xCrit, P.y, xCrit, P.y + P.h, K.hi, { width: 1.5, dash: [4, 3] });
        dot(ctx, xCrit, yCrit, K.hi, 6);
        seg(ctx, xCrit - 4, yCrit - 6, xCrit - 32, yCrit - 54, K.hi, { width: 1.4 });
        tx(ctx, 'B = 1.63e6', xCrit - 36, yCrit - 60, {
          size: 12, color: K.hi, align: 'right', font: 'mono', bold: true,
        });

        // Highlight mixed-to-FSDP crossover at 4.54e6 in open dark region below all curves
        if (p.st >= 3.5) {
          const bCross = D.mixed.b_cross_mp8_fsdp4096;
          const tCross = (4 * 8192 * 32768) / (3 * 1.8e11);
          const xCross = P.X(bCross), yCross = P.Y(tCross);
          dot(ctx, xCross, yCross, K.weight, 5.5);
          seg(ctx, xCross + 3, yCross + 6, xCross + 36, yCross + 66, K.weight, { width: 1.4 });
          tx(ctx, '4.54M: FSDP sends less', P.x + P.w - 8, yCross + 80, {
            size: 11.5, color: K.weight, align: 'right', font: 'mono', bold: true,
          });
        }

        // Right legend + verified slip card
        facts(ctx, 684, 72, 252, [
          ['Dashed', 'T_math (FLOPs)', C.WHITE],
          ['Green', '8-MP / 512-FSDP', K.comp],
          ['Purple', '4096-way FSDP', K.weight],
          ['Orange', '16-MP / 256-FSDP', K.ici],
          ['Blue', '4096-way MP', K.act],
          ['B_crit', '1.63e6 tokens', K.hi],
          ['p. 64 slip', 'printed 1.6e10', K.comm],
        ], { title: 'Fig. 16 (16x16x16)', titleColor: K.hi, color: K.hi, size: 11.5, lh: 28 });
      }
    }, { st: 0 });

    s.step(
      'Reproducing Book Figure 15 on a 4x4x4 TPU v5p slice (F = 30k): pure 3D FSDP scales linearly with B/N and crosses the compute-bound line (ratio = 1) at B/N = 850 tokens/chip.',
      t => { t.mark(); }
    );
    s.step(
      'Pure 64-way tensor parallelism is a horizontal line independent of batch size B, stuck below unity because Y = 64 far exceeds the 3-axis limit 3 * F / 2550 = 35.3.',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'Optimal mixed FSDP + TP scales as sqrt(B) (note book p. 63 text briefly says "square" by slip, while its equation and Fig. 15 caption give sqrt(B)). Between 434 and 850 tokens/chip (397 to 850 at F = 32,768), only mixed FSDP + TP stays compute-bound.',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Switching to Book Figure 16 on a 16x16x16 slice (N = 4096, D = 8192, F = 32,768): any strategy curve above the dashed T_math line is communication-bound. The green 8-way MP / 512-way FSDP curve crosses T_math at B = 1.63e6 tokens (fixing book p. 64 typo 1.6e10).',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Above B = 4.54M tokens, the flat purple 4096-way 3D FSDP curve drops below the rising 8-way MP / 512-way FSDP curve, so pure FSDP communicates less. Both curves are already under the dashed T_math line there, so with overlap the step takes T_math on either plan.',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 7: Pipeline Schedules: Naive, GPipe, 1F1B, Interleaved, Zero-Bubble (Sec 5.1.5)
  // ==================================================================
  function scenePipelineSchedules() {
    const s = new Scene('#s-pipeline-schedules');
    const P = D.pipelines;

    const configs = [
      {
        title: 'Naive 1-microbatch pipeline (P = 4, M = 1): 75.0% idle bubble',
        sim: P.naive_4x1,
        slots: 12,
        stats: [
          ['Stages / MBs', 'P=4, M=1', K.axisZ],
          ['Makespan', '12 ticks', K.comm],
          ['Idle bubble', '75.0% (3/4)', K.comm],
          ['Peak Stage-0 act', '1 microbatch', K.act],
        ],
      },
      {
        title: 'GPipe microbatched pipeline (P = 4, M = 8): 27.3% bubble, high memory',
        sim: P.gpipe_4x8,
        slots: 33,
        stats: [
          ['Stages / MBs', 'P=4, M=8', K.axisZ],
          ['Makespan', '33 ticks', K.ici],
          ['Idle bubble', '27.3% (3/11)', K.axisY],
          ['Peak Stage-0 act', '8 MBs (all M)', K.comm],
        ],
      },
      {
        title: '1F1B steady-state schedule (P = 4, M = 8): same bubble, 2x less memory',
        sim: P.onef1b_4x8,
        slots: 33,
        stats: [
          ['Stages / MBs', 'P=4, M=8', K.axisZ],
          ['Makespan', '33 ticks', K.comp],
          ['Idle bubble', '27.3% (3/11)', K.axisY],
          ['Peak Stage-0 act', '4 MBs (P not M)', K.comp],
        ],
      },
      {
        title: 'Interleaved 1F1B (P = 4, M = 8, v = 2 chunks): 15.8% bubble',
        sim: P.interleaved_4x8_v2,
        slots: 29,
        stats: [
          ['Virtual chunks', 'v = 2 / rank', K.axisZ],
          ['Makespan', '28.5 ticks', K.comp],
          ['Idle bubble', '15.8% (3/19)', K.comp],
          ['Peak Stage-0 act', '6.0 MBs (+50%)', K.axisY],
        ],
      },
      {
        title: 'Split-dX / dW Zero-Bubble (ZB-H1, P = 4, M = 8): deferring dL/dW fills idle slots',
        sim: P.zero_bubble_4x8,
        slots: 29,
        stats: [
          ['Backward split', 'dL/dx then dL/dW', K.comp],
          ['Makespan', '29 ticks', K.comp],
          ['Idle bubble', '17.2% (vs 27.3%)', K.comp],
          ['DualPipe / ZB-2', 'bidirectional -> ~0%', K.hi],
        ],
      },
      {
        title: 'Why GPUs love PP while TPUs often avoid it: ICI vs DCN hops & activation cost',
        sim: P.zero_bubble_4x8,
        slots: 29,
        stats: [
          ['1-hop volume', '2 B_mb D bytes', K.comp],
          ['Hop (B=3M,M=16)', '3.07 GB / hop', K.act],
          ['ICI, one way (90GB/s)', '34.1 ms / hop', K.ici],
          ['DCN, one way (12.5)', '245.8 ms / hop', K.axisZ],
        ],
      },
    ];

    const L = layer(s, (ctx, p) => {
      const idx = clamp(Math.round(p.st), 0, 5);
      const cfg = configs[idx];
      tx(ctx, cfg.title, 480, 26, { size: 15.5, color: C.WHITE, bold: true });

      const frac = clamp(p.st - Math.floor(p.st));
      const uTime = idx === 0 ? 1 : (frac < 0.05 || frac > 0.95 ? 1 : clamp(0.25 + 0.75 * frac));

      pipelineSchedule(ctx, {
        x: 96, y: 84, w: 822, h: 256,
        stages: 4, slots: cfg.slots,
        u: uTime,
        stageLabels: ['Stage 0', 'Stage 1', 'Stage 2', 'Stage 3'],
        blocks: cfg.sim.blocks,
        showBubble: true,
        bubbleText: `Bubble: ${fx(cfg.sim.bubble_frac * 100, 1)}%  (peak S0: ${cfg.sim.peak_acts[0]} MBs)`,
      });

      // Bottom comparison strip: left facts, right activation memory bar across schedules
      facts(ctx, 42, 392, 412, cfg.stats, {
        title: 'Schedule metrics (T_F = 1, T_B = 2)', titleColor: K.axisZ, color: K.axisZ,
        size: 11.5, lh: 22,
      });

      panel(ctx, 474, 392, 444, 128, {
        title: 'Bubble vs Stage-0 peak activations (P = 4, M = 8)',
        titleColor: K.hi, color: C.GREY_D,
      });
      const rowsData = [
        ['GPipe', '27.3%', '8.0 MBs', idx === 1 ? K.hi : C.GREY_B],
        ['1F1B', '27.3%', '4.0 MBs', idx === 2 ? K.hi : C.GREY_B],
        ['Interleaved v=2', '15.8%', '6.0 MBs', idx === 3 ? K.hi : C.GREY_B],
        ['Split dX/dW', '17.2%', '8.0 MBs', idx >= 4 ? K.hi : C.GREY_B],
      ];
      rowsData.forEach((r, i) => {
        const yy = 434 + i * 20;
        tx(ctx, r[0], 492, yy, { size: 11.5, color: r[3], align: 'left', bold: r[3] === K.hi });
        tx(ctx, `bubble ${r[1]}`, 672, yy, { size: 11.5, color: r[3], font: 'mono', align: 'center', bold: r[3] === K.hi });
        tx(ctx, `peak ${r[2]}`, 902, yy, { size: 11.5, color: r[3], font: 'mono', align: 'right', bold: r[3] === K.hi });
      });
    }, { st: 0 });

    s.step(
      'Without microbatching (M = 1 across P = 4 stages), only one stage works at a time. The idle bubble consumes (P - 1) / P = 75.0% of total step time (matching the naive pseudocode on book p. 66).',
      t => { t.mark(); }
    );
    s.step(
      'GPipe splits the batch into M = 8 microbatches, running all 8 forwards before all 8 backwards. The bubble drops to (P - 1) / (P - 1 + M) = 3/11 = 27.3%, but Stage 0 must keep all 8 microbatches of activations alive simultaneously.',
      t => { go(t, L, 1, 0.9); t.mark(); }
    );
    s.step(
      '1F1B (One-Forward-One-Backward) runs P - s warm-up forwards and then alternates one backward with one forward, freeing each activation immediately. Makespan (33 ticks) and bubble (27.3%) stay identical while Stage-0 peak memory halves from 8 to 4 microbatches.',
      t => { go(t, L, 2, 0.9); t.mark(); }
    );
    s.step(
      'Interleaved 1F1B assigns v = 2 non-contiguous model chunks per rank so microbatches loop twice around the ring. The bubble drops to (P - 1) / (P - 1 + vM) = 3/19 = 15.8% at the cost of v-times more stage hops and 6.0 peak microbatches.',
      t => { go(t, L, 3, 0.9); t.mark(); }
    );
    s.step(
      'Splitting backward into critical-path activation gradients dL/dx (green X) and dependency-free weight gradients dL/dW (teal W) lets dL/dW fill idle slots, cutting the bubble to 17.2% here and near zero in bidirectional schedules like DeepSeek-V3 DualPipe (Book Fig. 17).',
      t => { go(t, L, 4, 0.9); t.mark(); }
    );
    s.step(
      'Each stage boundary moves just 2 B_mb D bytes across a single hop (34.1 ms at the 90 GB/s one-way rate of a single ICI link for a 3M-token, 16-microbatch step). That low bandwidth demand makes PP essential on GPU clusters across slower InfiniBand, while dense TPU ICI pods rarely need it inside a single pod.',
      t => { go(t, L, 5, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 8: Multi-Pod Scaling Over DCN & Four-Tier Roofline (Sec 5.1.6, p. 67)
  // ==================================================================
  function sceneMultipodDcn() {
    const s = new Scene('#s-multipod-dcn');
    const mp = D.multipod;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Scaling beyond one TPU v5p pod: intra-pod ICI vs inter-pod DCN rooflines', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const showRoof = p.st >= 1.5;
      if (!showRoof) {
        // Multi-pod diagram: Pod 0 and Pod 1 (each 16x20x28 = 8,960 chips, 2,240 hosts) linked by DCN
        const podBox = (px, py, titleStr, subStr, col) => {
          panel(ctx, px, py, 332, 248, { title: titleStr, titleColor: col, color: col, fill: col, fillAlpha: 0.06, radius: 10 });
          tx(ctx, subStr, px + 166, py + 40, { size: 12, color: C.GREY_B, font: 'mono' });
          torusMesh(ctx, {
            x: px + 108, y: py + 94, nx: 3, ny: 2, nz: 2, dx: 64, dy: 52, dzx: 24, dzy: -18,
            chipW: 36, chipH: 22, wrapX: false, wrapY: false,
            axisLabels: ['FSDP X', 'TP Y', 'Z'],
            chipLabel: () => 'v5p', chipColor: () => col, chipSize: 10,
          });
        };
        podBox(48, 62, 'TPU v5p Pod 0 (8,960 chips)', '2,240 hosts · 3D ICI (180 GB/s)', K.axisX);
        podBox(580, 62, 'TPU v5p Pod 1 (8,960 chips)', '2,240 hosts · 3D ICI (180 GB/s)', K.axisY);

        // DCN bridge arrows between Pod 0 and Pod 1
        vec(ctx, 386, 164, 574, 164, K.axisZ, { width: 3.0 });
        vec(ctx, 574, 208, 386, 208, K.axisZ, { width: 3.0 });
        tx(ctx, 'Pure DP over DCN', 480, 144, { size: 13.5, color: K.axisZ, bold: true });
        tx(ctx, '25 GB/s / host x 2,240', 480, 186, { size: 11.5, color: C.WHITE, font: 'mono' });
        tx(ctx, '= 56 TB/s pod DCN', 480, 228, { size: 12, color: K.hi, font: 'mono', bold: true });

        // Bottom facts comparing pod compute vs pod DCN and flagging the book p. 67 sign slip
        facts(ctx, 48, 330, 412, [
          ['Pod compute C_pod', '4.11e18 FLOPs/s (8960)', K.comp],
          ['Pod DCN W_DCN_pod', '5.60e13 B/s (2240 hosts)', K.axisZ],
          ['Exact B_pod_crit', '73,440 tok/pod', K.hi],
          ['Book rounded', '76,000 (8k chips, 4.5e14)', C.GREY_B],
          ['Pod-size invariance', '4 * C_chip / W_host', K.comp],
        ], { title: 'Pod-level DCN operational intensity', titleColor: K.axisZ, color: K.axisZ, size: 11.5, lh: 26 });

        panel(ctx, 484, 330, 428, 170, {
          title: 'Book p. 67 sign slip verified directly',
          titleColor: K.comm, color: K.comm, fill: K.comm, fillAlpha: 0.06, radius: 8,
        });
        tx(ctx, 'T_math_pod = 4 B_pod P / C_pod', 502, 376, { size: 12.5, color: K.comp, font: 'mono', align: 'left' });
        tx(ctx, 'T_dcn_pod  = 4 P / W_DCN_pod', 502, 400, { size: 12.5, color: K.axisZ, font: 'mono', align: 'left' });
        tx(ctx, 'Comms-bound when B_pod < 73,440 (not > 73,440)', 502, 430, { size: 12.5, color: K.comm, align: 'left', bold: true });
        tx(ctx, 'At B_pod=40k: ratio=0.54x (comms-bound)', 502, 456, { size: 11.8, color: C.GREY_A, font: 'mono', align: 'left' });
        tx(ctx, 'At B_pod=1.0M: ratio=13.6x (compute-bound)', 502, 478, { size: 11.8, color: K.comp, font: 'mono', align: 'left' });
      } else {
        // Four-tier roofline plot on TPU v5p (yr max = 3.2e15 > 6x peak 4.59e14 for generous clearance)
        const C_v5p = 4.59e14;
        const { P } = roofline(ctx, {
          x: 92, y: 66, w: 564, h: 356,
          xr: [10, 1e7], yr: [5e10, 3.2e15],
          xt: [10, 100, 1000, 1e4, 1e5, 1e6, 1e7],
          yt: [1e11, 1e12, 1e13, 1e14, 1e15],
          fx: v => `10^{${Math.round(Math.log10(v))}}`,
          xlab: 'Per-unit batch size (tokens/chip for HBM/ICI; tokens/pod for DCN)',
          ylab: 'Per-chip throughput (FLOPs/s)',
          ylabDx: 52, shade: false,
          curves: [
            { bw: 2.8e12, peak: C_v5p, color: K.act, ridgeColor: K.act, ridgeLabel: ' ', u: 1 },
            { bw: 3 * 1.8e11, peak: C_v5p, color: K.axisX, ridgeColor: K.axisX, ridgeLabel: ' ', u: 1 },
            { bw: 1.8e11, peak: C_v5p, color: K.ici, ridgeColor: K.ici, ridgeLabel: ' ', u: 1 },
            { bw: 2.5e10 / 4, peak: C_v5p, color: K.axisZ, ridgeColor: K.axisZ, ridgeLabel: ' ', u: 1 },
          ],
          points: p.st >= 2.5
            ? [
                { I: 4e6, y: C_v5p, color: K.comp, label: '10 pods (4M/pod)', dx: -12, dy: 20, align: 'right' },
                { I: 40000, y: (2.5e10 / 4) * 40000, color: K.comm, label: '40k/pod', dx: -34, dy: 16, align: 'right' },
              ]
            : [],
        });

        // Custom non-overlapping ridge annotations above peak line (yPeak ~ 133, top y = 66)
        const yPeak = P.Y(C_v5p);
        tx(ctx, 'HBM', P.X(164), yPeak - 18, { size: 11.5, color: K.act, bold: true });
        tx(ctx, '164', P.X(164), yPeak - 34, { size: 11, color: K.act, font: 'mono' });

        tx(ctx, '3D ICI', P.X(850) - 4, yPeak - 18, { size: 11.5, color: K.axisX, align: 'right', bold: true });
        tx(ctx, '850', P.X(850) - 4, yPeak - 34, { size: 11, color: K.axisX, align: 'right', font: 'mono' });

        tx(ctx, '1D ICI', P.X(2550) + 4, yPeak - 18, { size: 11.5, color: K.ici, align: 'left', bold: true });
        tx(ctx, '2550', P.X(2550) + 4, yPeak - 34, { size: 11, color: K.ici, align: 'left', font: 'mono' });
        tx(ctx, 'Pod DCN', P.X(73440), yPeak - 18, { size: 11.5, color: K.axisZ, bold: true });
        tx(ctx, '73.4k/pod', P.X(73440), yPeak - 34, { size: 11, color: K.axisZ, font: 'mono' });

        // Right facts panel: 10-pod and 40-pod LLaMA-3 70B scaling
        facts(ctx, 676, 66, 260, [
          ['HBM ridge (v5p)', '164 tok/chip', K.act],
          ['3D ICI ridge', '850 tok/chip', K.axisX],
          ['1D ICI ridge', '2,550 tok/chip', K.ici],
          ['Pod DCN ridge', '73,440 tok/pod', K.axisZ],
          ['v5e Pod DCN', '63,040 tok/pod', K.axisZ],
          ['10 pods (89.6k)', `${fx(mp.days_10pods_50mfu, 2)}d @50%`, K.comp],
          ['10 pods peak', `${fx(mp.days_10pods_100mfu, 2)}d @100%`, C.GREY_B],
          ['40 pods (358k)', `${fx(mp.days_40pods_full_50mfu, 2)}d @50%`, K.hi],
        ], { title: 'Four-tier v5p roofline', titleColor: K.axisZ, color: K.axisZ, size: 11.5, lh: 29 });
      }
    }, { st: 0 });

    s.step(
      'Beyond a single 8,960-chip TPU v5p pod, inter-pod links drop from 180 GB/s ICI to 25 GB/s host DCN. Inside each pod we run FSDP + TP over fast 3D ICI; across pods we run pure data parallelism over DCN.',
      t => { t.mark(); }
    );
    s.step(
      'Because each of the 2,240 hosts holds a distinct FSDP shard, all hosts AllReduce over DCN in parallel (56 TB/s pod DCN vs 4.11e18 FLOPs/s pod compute). The pod DCN ridge is 4 C_chip / W_host = 73,440 tokens/pod (independent of pod size), and communication bottlenecks arise when B_pod < 73,440 (correcting book p. 67 reversed > sign).',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'Plotting all four TPU v5p rooflines together reveals the full scaling hierarchy: HBM (164 tok/chip), 3D ICI (850 tok/chip), 1D ICI (2,550 tok/chip), and pod-level DCN (73,440 tok/pod).',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'Because the DCN ridge applies per pod rather than per chip, a 10-pod run (89,600 chips) with a 40M-token global batch gives 4M tokens/pod, sitting 54x above the DCN ridge and deeply compute-bound. At 40,000 tokens/pod (red) the same link would hold the pod to 0.54 of peak.',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'At that scale, LLaMA-3 70B (6.3e24 FLOPs) finishes in 3.55 days at 50% MFU (1.77 days at 100% peak, matching book p. 67 "~2 days"), and 40 pods complete it in under one day (0.89 days at 50% MFU).',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 9: Appendix B Backward Duality & Appendix C Quadratic Discriminant
  // ==================================================================
  function sceneBackwardDuality() {
    const s = new Scene('#s-backward-duality');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Appendix B (backward comms duality) and Appendix C (quadratic discriminant)', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Left half: Four backward matmuls (Appendix B, book pp. 70-71) with corrected eq. 3
      panel(ctx, 34, 52, 444, 448, {
        title: 'Appendix B: four backward matmuls from Y = X A',
        titleColor: K.act, color: C.GREY_D,
      });

      const bwdRows = [
        {
          no: '1', eq: 'dW_{out}[F, D] = Tmp[B, F] ·_{B} dOut[B, D]',
          note: 'B sharded on X -> {U_X} -> ReduceScatter_X',
          col: K.act, active: p.st < 0.5,
        },
        {
          no: '2', eq: 'dTmp[B, F] = dOut[B, D] ·_{D} W_{out}[F, D]',
          note: 'Needs full W_out[F, D] -> AllGather_X(W_out)',
          col: K.comp, active: p.st >= 0.5 && p.st < 1.5,
        },
        {
          no: '3', eq: 'dW_{in}[D, F] = dTmp[B, F] ·_{B} In[B, D]',
          note: 'Fixes p. 71 slip (printed Tmp[B,F] twice) -> RS_X',
          col: K.hi, active: p.st >= 1.5 && p.st < 2.5,
        },
        {
          no: '4', eq: 'dIn[B, D] = dTmp[B, F] ·_{F} W_{in}[D, F]',
          note: 'F sharded on Y -> {U_Y} -> ReduceScatter_Y',
          col: K.axisY, active: p.st >= 1.5 && p.st < 2.5,
        },
      ];

      bwdRows.forEach((r, i) => {
        const yy = 94 + i * 96;
        const rev = i === 0 ? 1 : G(p, Math.min(i, 2));
        fade(ctx, Math.max(0.35, rev), () => {
          panel(ctx, 50, yy, 412, 82, {
            color: r.active ? r.col : C.GREY_D,
            fill: r.col, fillAlpha: r.active ? 0.14 : 0.04, radius: 7,
            width: r.active ? 2.2 : 1.3,
          });
          tx(ctx, `${r.no}.  ${r.eq}`, 64, yy + 28, { size: 13.5, color: C.WHITE, font: 'math', align: 'left', bold: true });
          tx(ctx, r.note, 64, yy + 58, { size: 11.8, color: r.active ? r.col : C.GREY_B, align: 'left' });
        });
      });

      // Right half: Appendix C quadratic f(X) = X^2 F/(N M_X) - X B F/(N alpha) + B/M_Y
      panel(ctx, 496, 52, 430, 448, {
        title: 'Appendix C: quadratic f(X) <= 0 for compute-bound X',
        titleColor: K.comp, color: C.GREY_D,
      });

      const P = axes({
        x: 556, y: 100, w: 348, h: 214,
        xr: [0, 32], yr: [-1.6, 2.4],
        xt: [0, 8, 16, 24, 32], yt: [-1, 0, 1, 2],
        fx: v => String(v), fy: v => fx(v, 0),
        xlab: 'FSDP degree X (N = 64, F = 32,768, M_X=2, M_Y=1)',
        ylab: 'Normalized f(X)', ylabDx: 38,
        logx: false, logy: false, xgrid: true,
      });
      P.draw(ctx);

      // Zero line: f(X) <= 0 means T_comms <= T_math (compute-bound)
      seg(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), C.WHITE, { width: 1.6, dash: [4, 4] });
      tx(ctx, 'compute-bound', P.X(14.44), P.Y(0) + 16, { size: 11, color: K.comp, bold: true });

      const alpha = 2550, N = 64, Fdim = 32768, Mx = 2, My = 1;
      const B_crit = (4 * alpha * alpha * N) / (Mx * My * Fdim); // 25,400
      const quad = (Bval, x) => {
        // Scale by 1e-4 so curves sit nicely in [-1.5, 2.2]
        const a = Fdim / (N * Mx);
        const b = -(Bval * Fdim) / (N * alpha);
        const c = Bval / My;
        return (a * x * x + b * x + c) / 20000;
      };

      const makePts = Bval => {
        const pts = [];
        for (let i = 0; i <= 60; i++) {
          const x = (32 * i) / 60;
          const y = quad(Bval, x);
          if (y >= -1.6 && y <= 2.4) pts.push([x, y]);
        }
        return pts;
      };

      // Three curves: B > B_crit (2 roots), B = B_crit (tangent), B < B_crit (no real root)
      polyline(ctx, P, makePts(B_crit * 1.45), K.comp, { width: 2.5, u: 1 });
      if (p.st >= 2.05) {
        polyline(ctx, P, makePts(B_crit), K.hi, { width: 2.6, u: G(p, 3) });
        const xV = (B_crit * Mx) / (2 * alpha); // vertex X = 9.96
        if (p.st >= 2.6) dot(ctx, P.X(xV), P.Y(0), K.hi, 5.5);
      }
      if (p.st >= 3.05) {
        polyline(ctx, P, makePts(B_crit * 0.65), K.comm, { width: 2.4, u: G(p, 4) });
      }

      // Bottom right summary of discriminant algebra
      facts(ctx, 514, 362, 394, [
        ['Green (B > B_crit)', '2 real roots: interval works', K.comp],
        ['Yellow (B = B_crit)', 'Discriminant Delta = 0', K.hi],
        ['Red (B < B_crit)', 'Delta < 0: no X works', K.comm],
        ['Critical bound', 'B/N > 4 alpha^2 / (M_X M_Y F)', K.axisY],
      ], { title: 'Discriminant yields the exact same bound', titleColor: K.comp, color: K.comp, size: 11.5, lh: 23 });
    }, { st: 0 });

    s.step(
      'Appendix B derives every backward collective from the four unsharded chain-rule matmuls. Equation 1 contracts batch B across X, leaving dW_out{U_X} which requires ReduceScatter_X.',
      t => { t.mark(); }
    );
    s.step(
      'Equation 2 computes dTmp = dOut . W_out^T; because W_out is sharded along contracting D_X in FSDP, we AllGather_X(W_out) ahead of time, matching forward-backward duality.',
      t => { go(t, L, 1, 0.85); t.mark(); }
    );
    s.step(
      'Equation 3 contracts dTmp[B, F] with input In[B, D] along B to produce dW_in[D, F] (correcting book p. 71 typo that printed Tmp[B, F] twice), followed by ReduceScatter_X. Equation 4 contracts F to return dIn[B, D], which needs ReduceScatter_Y when TP shards F.',
      t => { go(t, L, 2, 0.85); t.mark(); }
    );
    s.step(
      'In Appendix C, setting T_comms(X) = T_math produces a quadratic f(X) = 0. When B > B_crit (green), f(X) dips below zero across an entire interval of compute-bound FSDP degrees; at B = B_crit (yellow), the parabola is tangent to zero (discriminant = 0).',
      t => { go(t, L, 3, 0.85); t.mark(); }
    );
    s.step(
      'Once B drops below B_crit (red), the discriminant turns negative and f(X) > 0 for every positive X, proving algebraically that no (X, Y) split can stay compute-bound below B/N = 4 alpha^2 / (M_X M_Y F).',
      t => { go(t, L, 4, 0.85); t.mark(); }
    );
    s.done();
  }

  // Boot all 9 scenes (46 animation steps total)
  sceneFourSchemes();
  sceneDpVsFsdp();
  sceneFsdpOverlap();
  sceneTpMegatron();
  sceneMixed2D();
  sceneMixedRoofline();
  scenePipelineSchedules();
  sceneMultipodDcn();
  sceneBackwardDuality();
})();
