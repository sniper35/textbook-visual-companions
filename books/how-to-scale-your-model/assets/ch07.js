/* Austin et al., How to Scale Your Model (Google DeepMind, 2025):
 * Chapter 7 animated scenes (All about Transformer inference, book pp. 77-101, PDF pp. 78-102).
 * 9 scenes, 45 steps total. Depends on engine/scene.js, engine/plot.js, assets/fig.js, assets/ch07-data.js.
 */
(function () {
  'use strict';
  const { Scene } = Companion;
  const F = ScaleFig, K = F.K, C = F.C;
  const D = window.CH07 || {};

  // =========================================================================
  // SCENE 1: Prefill vs Generation with a KV Cache (Section 7.1, pp. 77-79)
  // =========================================================================
  {
    const s = new Scene('#s-prefill-decode');
    F.title(s, 'Prefill vs Generation: How the KV Cache Cuts Re-Computation');
    const n = F.note(s, 'Naive sampling re-runs the full prefix at every token: O(n^2) MLP and O(n^3) attention.');

    const tokens = ['The', 'TPU', 'scales', 'fast', 'when', 'batched'];
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const isNaive = st < 0.5;
      const activeN = st < 0.5 ? 4 : st < 1.5 ? 4 : st < 2.5 ? 5 : 6;
      const queryStart = st < 1.5 ? 0 : activeN - 1; // prefill queries 0..3; decode queries last token only

      // Left panel: Causal Attention Matrix (6 x 6 grid)
      F.panel(ctx, 24, 52, 434, 404, {
        color: C.GREY_D, titleColor: C.GREY_A, title: isNaive ? 'Naive Re-Computation (All Rows)' : st < 1.5 ? 'Prefill Pass (All Prompt Tokens)' : 'Decode Step (Single Query Row)',
        titleColor: isNaive ? K.comm : st < 1.5 ? K.comp : K.act,
      });

      const gx = 96, gy = 120, cell = 48;
      // Column (Key) and Row (Query) labels
      for (let i = 0; i < 6; i++) {
        const dim = i >= activeN;
        F.tx(ctx, tokens[i], gx + i * cell + cell / 2, gy - 12, {
          size: 11.5, color: dim ? C.GREY_C : K.axisX, font: 'sans', bold: !dim,
        });
        F.tx(ctx, tokens[i], gx - 8, gy + i * cell + cell / 2, {
          size: 11.5, color: dim ? C.GREY_C : (i >= queryStart ? K.act : C.GREY_B), align: 'right', bold: !dim && i >= queryStart,
        });
      }
      F.tx(ctx, 'Keys (K)', gx + 3 * cell, gy - 29, { size: 12, color: K.axisX, bold: true });
      F.tx(ctx, 'Queries', gx - 36, gy - 12, { size: 11.5, color: K.act, bold: true });

      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          const bx = gx + c * cell + 2, by = gy + r * cell + 2, bs = cell - 4;
          if (c > r) {
            F.box(ctx, bx, by, bs, bs, '', C.GREY_D, { fill: C.GREY_D, fillAlpha: 0.04, radius: 4, width: 1 });
          } else if (r >= activeN) {
            F.box(ctx, bx, by, bs, bs, '', C.GREY_D, { fill: C.GREY_D, fillAlpha: 0.06, radius: 4, width: 1, dash: [3, 2] });
          } else if (isNaive) {
            F.box(ctx, bx, by, bs, bs, 'q·k', K.comm, { fill: K.comm, fillAlpha: 0.28, radius: 4, size: 11, font: 'math' });
          } else if (r >= queryStart) {
            const col = st < 1.5 ? K.comp : K.hi;
            F.box(ctx, bx, by, bs, bs, 'q·k', col, { fill: col, fillAlpha: 0.34, radius: 4, size: 11, font: 'math', bold: true });
          } else {
            F.box(ctx, bx, by, bs, bs, 'saved', K.axisX, { fill: K.axisX, fillAlpha: 0.14, radius: 4, size: 10.5, textColor: K.axisX });
          }
        }
      }

      // Legend line under matrix
      F.tx(ctx, isNaive ? 'Re-runs Q, K, V and MLP for all 4 tokens at step 4'
        : st < 1.5 ? 'Computes all 4 prompt tokens in parallel; saves K, V'
        : `Projects only token ${activeN - 1}; attends across ${activeN} cached KVs`,
        241, 434, { size: 12.5, color: C.GREY_A });

      // Right top panel: KV Cache Memory Layout
      F.panel(ctx, 478, 52, 458, 174, {
        color: K.axisX, title: 'HBM KV Cache (Appended One Slot per Step)', titleColor: K.axisX,
      });
      const kx0 = 540, kyK = 98, kyV = 148, sw = 58, sh = 36;
      F.tx(ctx, 'K:', kx0 - 16, kyK + sh / 2, { size: 13.5, color: K.axisX, font: 'math', bold: true, align: 'right' });
      F.tx(ctx, 'V:', kx0 - 16, kyV + sh / 2, { size: 13.5, color: K.weight, font: 'math', bold: true, align: 'right' });
      for (let i = 0; i < 6; i++) {
        const sx = kx0 + i * (sw + 6);
        const present = !isNaive && i < activeN;
        const isNew = !isNaive && i >= queryStart && i < activeN;
        const colK = !present ? C.GREY_D : isNew ? K.hi : K.axisX;
        const colV = !present ? C.GREY_D : isNew ? K.hi : K.weight;
        F.box(ctx, sx, kyK, sw, sh, present ? `k_{${i}}` : '', colK, {
          fill: colK, fillAlpha: present ? (isNew ? 0.36 : 0.22) : 0.04,
          dash: present ? null : [3, 2], radius: 5, size: 13, font: 'math', bold: isNew,
        });
        F.box(ctx, sx, kyV, sw, sh, present ? `v_{${i}}` : '', colV, {
          fill: colV, fillAlpha: present ? (isNew ? 0.36 : 0.22) : 0.04,
          dash: present ? null : [3, 2], radius: 5, size: 13, font: 'math', bold: isNew,
        });
      }
      F.tx(ctx, isNaive ? 'No cache: past K and V activations are discarded'
        : `Cached slots: ${activeN} of 6 (read ${activeN} slots, write ${activeN - queryStart} new)`,
        707, 206, { size: 12.5, color: isNaive ? K.comm : C.GREY_A });

      // Right bottom panel: Complexity & Regime Comparison
      const items = isNaive
        ? [
            ['MLP total (n tokens)', 'O(n^2) redundant FLOPs', K.comm],
            ['Attention total', 'O(n^3) full re-prefill', K.comm],
            ['KV cache HBM', '0 bytes (none stored)', C.GREY_B],
            ['Primary bottleneck', 'Wasted compute', K.comm],
          ]
        : st < 1.5
        ? [
            ['Active query tokens', 'T = 4 (entire prompt)', K.comp],
            ['Metric optimized', 'TTFT (time to 1st tok)', K.comp],
            ['Linear intensity', 'I = T (compute-bound)', K.comp],
            ['KV cache traffic', 'Write T slots once', K.axisX],
          ]
        : st < 3.5
        ? [
            ['Active query tokens', 'T = 1 (new token only)', K.act],
            ['MLP total (n tokens)', 'O(n) (no re-prefill)', K.comp],
            ['Attention total', 'O(n^2) (1 row per step)', K.axisX],
            ['KV cache traffic', `Read ${activeN} slots per step`, K.comm],
          ]
        : [
            ['Prefill regime', 'Compute-bound (TTFT)', K.comp],
            ['Decode regime', 'HBM BW-bound (ITL)', K.comm],
            ['MLP complexity', 'O(n^2) -> O(n)', K.comp],
            ['Attention complexity', 'O(n^3) -> O(n^2)', K.axisX],
          ];
      F.facts(ctx, 478, 242, 458, items, {
        title: st >= 3.5 ? 'Two Tasks in Disguise: Prefill vs Decode' : 'Current Phase Accounting',
        titleColor: st >= 3.5 ? K.axisY : C.GREY_A,
        size: 12, lh: 34, color: st >= 3.5 ? K.axisY : C.GREY_D,
      });
    }, { st: 0 });

    s.step('Naive autoregressive sampling feeds the whole prefix back into the Transformer on every step, costing `O(n^2)` MLP FLOPs and `O(n^3)` attention FLOPs.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Prefill processes all prompt tokens in parallel, computes the causal triangle once, and writes every token\'s `K` and `V` vectors into HBM.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Prefill populates K_0..K_3 and V_0..V_3 in one parallel compute-bound pass (TTFT).');
    });
    s.step('First decode step (`t = 4`): only the single newly sampled token enters the MLP and QKV projections, appending `(k_4, v_4)` and attending to all 5 cached slots.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Decode step t = 4 computes one query row and appends k_4, v_4 to the KV cache.');
    });
    s.step('Second decode step (`t = 5`): the single query attends over 6 cached slots; MLP work drops to `O(n)` total, while HBM must stream the growing KV cache every step.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Each step reads all S cached KVs from HBM for just one new query token.');
    });
    s.step('Transformer inference is two tasks in disguise: compute-bound parallel prefill (TTFT) followed by memory-bandwidth-bound sequential decode (ITL).', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Prefill optimizes TTFT under compute; decode optimizes ITL under HBM bandwidth.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 2: Linear & Attention Rooflines on TPU v5e (7.1.3-7.1.4, pp. 79-82)
  // =========================================================================
  {
    const s = new Scene('#s-inference-roofline');
    F.title(s, 'TPU v5e Inference Rooflines: Linear Matmuls vs Flash Attention');
    const n = F.note(s, 'On TPU v5e (bf16), linear matmuls need B > 243 tokens (book ~240) to reach peak MXU FLOPs.');

    const v5e = (D.rooflines && D.rooflines.v5e) || {
      hbm_bw: 8.1e11, flops_bf16: 1.97e14, flops_int8: 3.94e14, b_crit_bf16: 243.21, b_crit_w8a16: 121.6,
    };

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const showQuant = F.G(p, 2);
      const showAttnPre = F.G(p, 3);
      const showAttnDec = F.G(p, 4);

      const curves = [
        {
          bw: v5e.hbm_bw, peak: v5e.flops_bf16, color: K.comp, width: 2.8,
          ridgeLabel: ' ', ridgeColor: K.axisY,
        },
      ];
      if (showQuant > 0.05) {
        curves.push({
          bw: v5e.hbm_bw, peak: v5e.flops_int8, color: K.act, width: 2.4, dash: [6, 4],
          ridgeLabel: ' ', ridgeColor: K.act, u: showQuant,
        });
      }

      const pts = [];
      // Step 0 & 1: sliding decode linear batch point vs prefill linear point
      const bLin = F.lerp(1, 243.2, F.clamp(st, 0, 1));
      if (st < 1.5) {
        pts.push({
          I: bLin, curveIdx: 0, color: bLin < 240 ? K.comm : K.axisY,
          label: bLin < 20 ? 'Decode B=1' : bLin < 200 ? `Linear B=${Math.round(bLin)}` : 'Linear B=243',
          dx: bLin < 200 ? 12 : -12, dy: bLin < 200 ? 16 : -14, align: bLin < 200 ? 'left' : 'right',
        });
        pts.push({
          I: 1024, curveIdx: 0, color: K.comp,
          label: 'Prefill T=1024', dx: 0, dy: -16, align: 'center',
        });
      }
      if (showQuant > 0.2 && st < 2.5) {
        // int8 weights halve HBM bytes per FLOP, so arithmetic intensity is I = 2*B.
        pts.push({
          I: 243.2, y: v5e.flops_bf16, curveIdx: 0, color: K.axisY,
          label: 'W8A16: B=122 (I=243)', dx: -12, dy: -12, align: 'right', u: showQuant,
        });
        pts.push({
          I: 486.4, y: v5e.flops_int8, curveIdx: 1, color: K.act,
          label: 'W8A8: B=243 (I=486)', dx: -10, dy: -16, align: 'right', u: showQuant,
        });
      }
      if (showAttnPre > 0.1) {
        pts.push({
          I: 512, curveIdx: 0, color: K.axisX,
          label: 'Attn Prefill (T/2=512)', dx: 8, dy: 38, align: 'left', u: showAttnPre,
        });
      }
      if (showAttnDec > 0.1) {
        pts.push({
          I: 1.0, curveIdx: 0, color: K.comm,
          label: 'Attn Decode (I ~ 1)', dx: 14, dy: 14, align: 'left', u: showAttnDec,
        });
      }

      const rf = F.roofline(ctx, {
        x: 84, y: 66, w: 564, h: 344,
        xr: [0.5, 5000], yr: [1e11, 2e15],
        xt: [1, 10, 100, 243, 1000],
        yt: [1e11, 1e12, 1e13, 1e14, 1e15],
        fx: v => (v === 243 ? '243' : v >= 1000 ? '1k' : String(v)),
        xlab: 'Arithmetic Intensity I (FLOPs / byte)',
        ylab: 'Throughput (FLOPs / s)',
        ylabDx: 52,
        curves, points: pts,
        leftLabel: 'HBM BW-bound', rightLabel: 'MXU Compute-bound',
      });

      // Custom well-spaced curve labels (no collision with ridge or top border)
      const P = rf.P;
      F.tx(ctx, 'bf16: 197 TF/s', P.x + P.w - 10, P.Y(v5e.flops_bf16) + 18, {
        size: 11.5, color: K.comp, align: 'right', bold: true,
      });
      if (showQuant > 0.5) {
        F.tx(ctx, 'int8: 394 TOPs/s', P.x + P.w - 10, P.Y(v5e.flops_int8) - 14, {
          size: 11.5, color: K.act, align: 'right', bold: true,
        });
      }

      // Right-hand facts panel
      const panelItems = st < 1.5
        ? [
            ['TPU v5e HBM BW', '810 GB/s', K.act],
            ['bf16 MXU peak', '197 TF/s', K.comp],
            ['Ridge I_crit', '243 (book 240)', K.axisY],
            ['Linear I(B)', 'Approx B tok', C.WHITE],
            ['B = 1 util.', '0.41% of MXU', K.comm],
          ]
        : st < 2.5
        ? [
            ['bf16 W16A16', 'B_crit = 243', K.comp],
            ['int8 W8A16', 'B_crit = 122', K.axisY],
            ['int8 W8A8', 'B_crit = 243 (2x)', K.act],
            ['int4 W4A8', 'B_crit = 122 (2x)', K.axisX],
            ['Key rule', 'Halve W -> halve B', C.GREY_A],
          ]
        : st < 3.5
        ? [
            ['Flash Attn I', 'S*T / (S + T)', K.axisX],
            ['Prefill (S=T)', 'I = T / 2', K.comp],
            ['v5e bf16 cutoff', 'T > 486 (bk 480)', K.axisY],
            ['At T = 1024', 'I = 512 (MXU)', K.comp],
            ['No S x T matrix', 'Stays in VMEM', C.GREY_A],
          ]
        : [
            ['Decode (T=1)', 'I = S / (S + 1)', K.comm],
            ['At S = 8,192', 'I = 0.9999', K.comm],
            ['Below ridge by', '243x (bf16)', K.comm],
            ['Batch effect', 'B cancels out', K.comm],
            ['Consequence', 'Always HBM-bound', K.comm],
          ];
      F.facts(ctx, 668, 66, 268, panelItems, {
        title: 'Roofline Accounting', titleColor: K.axisY, size: 11.5, lh: 44, h: 344,
      });
    }, { st: 0 });

    s.step('On TPU v5e (`197 TF/s`, `810 GB/s`), bf16 linear matmuls cross from HBM-bound to compute-bound at `B_crit = 243` tokens (book rounds to `240`).', t => {
      t.set(L, { st: 0 });
    });
    s.step('Batching decode sequences slides linear matmuls right along the HBM slope (`I ≈ B`) until the MXU saturates at `B = 243`.', t => {
      t.to(L, { st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Increasing batch B reuses the same weights across B tokens, raising linear intensity I ~ B.');
    });
    s.step('Weight quantization (`int8` weights double intensity to `I = 2B`): `W8A16` hits the `I = 243` ridge at half the batch (`B = 122`), while `W8A8` doubles MXU peak to `394 TOPs/s` (`I = 486` at `B = 243`).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'int8 weights double intensity (I = 2B): W8A16 hits 197 TF/s at B=122; W8A8 hits 394 TOPs/s at B=243.');
    });
    s.step('Fused Flash Attention has intensity `ST / (S + T)`: during prefill (`S = T`), `I = T / 2`, turning compute-bound above `T > 486` tokens (book `> 480`).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Prefill Flash Attention scales as T/2, entering the compute-bound regime past T = 486.');
    });
    s.step('During decode (`T = 1`), batch `B` cancels because every sequence brings its own KV cache: `I = S / (S + 1) ≈ 1`, permanently `243x` below the compute ridge.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Decode attention is pinned at I ~ 1 FLOP/byte: always HBM bandwidth-bound at any batch size.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 3: Latency-Throughput Pareto & KV Wall (LLaMA 2-13B, pp. 82-85)
  // =========================================================================
  {
    const s = new Scene('#s-pareto-kv');
    F.title(s, 'Latency-Throughput Pareto Frontier: LLaMA 2-13B on 8x TPU v5e');
    const n = F.note(s, 'Full MHA (K=40) no longer fits 128 GB at B=16; 1:5 GQA fits B=64 for about 5x the throughput.');

    const mha = (D.llama2_13b && D.llama2_13b.mha) || [
      { B: 1, kv_gb: 6.71, hbm_gb: 32.74, ms: 5.05, thr: 197.9, fits: true },
      { B: 8, kv_gb: 53.69, hbm_gb: 79.72, ms: 12.3, thr: 650.3, fits: true },
      { B: 16, kv_gb: 107.37, hbm_gb: 133.41, ms: 20.59, thr: 777.2, fits: false },
      { B: 32, kv_gb: 214.75, hbm_gb: 240.78, ms: 37.16, thr: 861.2, fits: false },
      { B: 64, kv_gb: 429.5, hbm_gb: 455.53, ms: 70.3, thr: 910.4, fits: false },
      { B: 240, kv_gb: 1610.61, hbm_gb: 1636.64, ms: 252.57, thr: 950.2, fits: false },
    ];
    const gqa = (D.llama2_13b && D.llama2_13b.gqa) || [
      { B: 1, kv_gb: 1.34, hbm_gb: 24.01, ms: 3.71, thr: 269.8, fits: true },
      { B: 8, kv_gb: 10.74, hbm_gb: 33.41, ms: 5.16, thr: 1551.6, fits: true },
      { B: 16, kv_gb: 21.47, hbm_gb: 44.15, ms: 6.81, thr: 2348.5, fits: true },
      { B: 32, kv_gb: 42.95, hbm_gb: 65.62, ms: 10.13, thr: 3159.9, fits: true },
      { B: 64, kv_gb: 85.9, hbm_gb: 108.57, ms: 16.76, thr: 3819.7, fits: true },
      { B: 240, kv_gb: 322.12, hbm_gb: 344.79, ms: 53.21, thr: 4510.5, fits: false },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const showGqa = F.G(p, 3);
      const P = F.axes({
        x: 84, y: 68, w: 500, h: 338,
        xr: [2.5, 350], yr: [0, 5000],
        xt: [4, 10, 20, 50, 100, 250],
        yt: [0, 1000, 2000, 3000, 4000, 5000],
        fx: v => `${v}ms`, fy: v => (v === 0 ? '0' : `${v / 1000}k`),
        xlab: 'Per-Step Decode Latency (ms, log scale)',
        ylab: 'Aggregate Throughput (tok / s)',
        ylabDx: 52, logx: true, xgrid: true,
      });
      P.draw(ctx);

      // Plot MHA curve
      const mhaPts = mha.map(r => [r.ms, r.thr]);
      F.polyline(ctx, P, mhaPts, K.comm, { width: 2.8 });
      mha.forEach(r => {
        F.dot(ctx, P.X(r.ms), P.Y(r.thr), r.fits ? K.comm : C.GREY_C, r.fits ? 5.5 : 4.5, { hollow: !r.fits });
      });
      F.tx(ctx, 'MHA (K=40)', P.X(70), P.Y(910) + 18, { size: 12, color: K.comm, bold: true });
      F.tx(ctx, 'OOM from B=16', P.X(28), P.Y(777) - 16, { size: 11, color: C.GREY_B });

      // Plot GQA curve when step >= 3
      if (showGqa > 0.05) {
        const gqaPts = gqa.map(r => [r.ms, r.thr]);
        F.polyline(ctx, P, gqaPts, K.comp, { width: 2.8, u: showGqa });
        if (showGqa > 0.6) {
          gqa.forEach(r => {
            F.dot(ctx, P.X(r.ms), P.Y(r.thr), r.fits ? K.comp : C.GREY_C, r.fits ? 5.5 : 4.5, { hollow: !r.fits });
          });
          F.tx(ctx, '1:5 GQA (K=8)', P.X(7.5), P.Y(3600), { size: 12, color: K.comp, bold: true });
          F.tx(ctx, 'B=64 fits', P.X(22), P.Y(3360), { size: 11, color: K.comp, align: 'left' });
        }
      }

      // Highlight selected operating point
      let sel = mha[0], selCol = K.hi, selName = 'MHA B=1';
      if (st >= 1.5 && st < 2.5) { sel = mha[2]; selCol = K.comm; selName = 'MHA B=16 (OOM)'; }
      else if (st >= 2.5 && st < 3.5) { sel = gqa[4]; selCol = K.comp; selName = 'GQA B=64 (Fits)'; }
      else if (st >= 3.5) { sel = gqa[5]; selCol = K.axisY; selName = 'GQA B=240 (Knee)'; }
      F.dot(ctx, P.X(sel.ms), P.Y(sel.thr), selCol, 8, { hollow: true, width: 2.4 });

      // Right panel: HBM Capacity Bar (vs 128 GB slice wall) + Eq. (4) Time Split
      F.panel(ctx, 608, 68, 328, 174, {
        color: sel.fits ? K.axisX : K.comm, title: `HBM Budget: ${selName}`, titleColor: selCol,
      });
      const bx = 626, by = 122, bw = 290, bh = 30;
      const maxGb = Math.max(160, Math.min(360, sel.hbm_gb * 1.1));
      const wGb = sel.hbm_gb - sel.kv_gb;
      const wPx = Math.min(bw, (wGb / maxGb) * bw);
      const kvPx = Math.min(bw - wPx, (sel.kv_gb / maxGb) * bw);
      const wallPx = (128 / maxGb) * bw;

      F.box(ctx, bx, by, bw, bh, '', C.GREY_D, { fill: C.GREY_D, fillAlpha: 0.08, radius: 4 });
      F.box(ctx, bx, by, Math.max(4, wPx), bh, wPx > 44 ? 'Weights' : '', K.weight, { fill: K.weight, fillAlpha: 0.4, radius: 4, size: 11 });
      F.box(ctx, bx + wPx, by, Math.max(4, kvPx), bh, kvPx > 50 ? 'KV Cache' : '', K.axisX, { fill: K.axisX, fillAlpha: 0.38, radius: 4, size: 11 });
      F.seg(ctx, bx + wallPx, by - 10, bx + wallPx, by + bh + 12, K.opt, { width: 2.4, dash: [4, 3] });
      F.tx(ctx, '128 GB wall', bx + wallPx, by - 16, { size: 11, color: K.opt, bold: true });
      F.tx(ctx, `Weights: ${wGb.toFixed(1)} GB  |  KV: ${sel.kv_gb.toFixed(1)} GB`, 772, by + bh + 28, { size: 11.5, color: C.GREY_A });
      F.tx(ctx, `Total: ${sel.hbm_gb.toFixed(1)} GB (${sel.fits ? 'fits 8x v5e' : 'exceeds 128 GB'})`, 772, by + bh + 48, {
        size: 12, color: sel.fits ? K.comp : K.comm, bold: true,
      });

      // Right bottom panel: Eq. (4) Breakdown facts
      const tAttn = (sel.kv_gb * 1e9) / (8 * 8.1e11) * 1e3;
      const tMlp = Math.max(0.01, sel.ms - tAttn);
      F.facts(ctx, 608, 256, 328, [
        ['Attn KV HBM time', `${tAttn.toFixed(2)} ms`, K.axisX],
        ['MLP max(math, HBM)', `${tMlp.toFixed(2)} ms`, sel.B >= 243.2 ? K.comp : sel.B >= 240 ? K.axisY : K.weight],
        ['Total step time', `${sel.ms.toFixed(2)} ms`, selCol],
        ['Slice throughput', `${Math.round(sel.thr)} tok/s`, K.axisY],
      ], { title: 'Eq. (4) Step-Time Split', titleColor: K.axisY, size: 11.5, lh: 27 });
    }, { st: 0 });

    s.step('On 8x TPU v5e (128 GB HBM, 6.48 TB/s), LLaMA 2-13B with full MHA (`K=40`, `6.71 GB` per 8K sequence) suffers sharp diminishing returns and runs out of HBM at `B = 16` (`B = 15` is the last that fits).', t => {
      t.set(L, { st: 0 });
    });
    s.step('At `B = 1` (lowest latency, `5.05 ms`), weight reads (`26.0 GB`) dominate KV reads (`6.7 GB`), yielding just `198 tok/s` across 8 chips.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Small batch B = 1 minimizes latency (5.05 ms) but leaves over 99% of MXU FLOPs idle.');
    });
    s.step('At `B = 16` under MHA, KV caches swell to `107.4 GB` (`4.1x` the weights), and with `26 GB` of weights they overflow the `128 GB` slice; the model puts throughput at `777 tok/s`.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'At B = 16 the MHA KV caches take 107 GB and the 26 GB of weights push the total past 128 GB.');
    });
    s.step('Shrinking the KV cache 5x with 1:5 GQA (`K = 8`, `1.34 GB/seq`) shifts the entire Pareto curve upward: `B = 64` fits in `108.6 GB` at `16.8 ms` and `3,820 tok/s`.', t => {
      t.to(L, { st: 3.1 }, { dur: 0.85 });
      F.say(t, n, '1:5 GQA slashes KV HBM 5x, fitting B = 64 in 108.6 GB and lifting throughput about 5x over MHA at B = 15.');
    });
    s.step('At `B = 240` (just below exact `B_crit = 243.2`), 11.34B GQA weight loading (`3.50 ms`) virtually meets MXU compute (`3.45 ms`), yet KV streaming (`49.71 ms`) still dominates `93.4%` of step time.', t => {
      t.to(L, { st: 4.1 }, { dur: 0.8 });
      F.say(t, n, 'Even right at the B = 240 near-ridge knee (3.50 ms MLP), KV reads (49.71 ms) dominate Eq. (4).');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 4: Four KV-Cache Compression Tricks (Section 7.2, pp. 86-88)
  // =========================================================================
  {
    const s = new Scene('#s-kv-tricks');
    F.title(s, 'Cutting the KV Cache by >10x: Architectural and Runtime Tricks');
    const n = F.note(s, 'Combining GQA/MQA, local attention windows, cross-layer sharing, quantization, and PagedAttention cuts KV memory by >10x.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const hi = idx => (st < 0.5 ? 1 : Math.abs(st - idx) < 0.6 ? 1 : 0.34);

      // 1. Top-Left: GQA / MQA Head Sharing
      F.fade(ctx, hi(1), () => {
        F.panel(ctx, 24, 54, 444, 192, {
          color: st >= 0.5 && st < 1.5 ? K.axisX : C.GREY_D, titleColor: C.GREY_A,
          title: '1. Grouped / Multi-Query Attention (GQA / MQA)', titleColor: K.axisX,
        });
        for (let i = 0; i < 8; i++) {
          const qx = 50 + i * 48;
          F.box(ctx, qx, 96, 36, 26, `Q_{${i}}`, K.act, { fill: K.act, fillAlpha: 0.25, radius: 4, size: 11.5, font: 'math' });
          const g = Math.floor(i / 4);
          const kx = g === 0 ? 116 : 308;
          F.seg(ctx, qx + 18, 122, kx + 32, 166, K.axisX, { width: 1.5 });
        }
        F.box(ctx, 116, 166, 64, 30, 'KV_{0}', K.axisX, { fill: K.axisX, fillAlpha: 0.34, radius: 5, size: 12.5, font: 'math', bold: true });
        F.box(ctx, 308, 166, 64, 30, 'KV_{1}', K.axisX, { fill: K.axisX, fillAlpha: 0.34, radius: 5, size: 12.5, font: 'math', bold: true });
        F.tx(ctx, '4x smaller KV cache + 4x higher attention intensity', 246, 224, { size: 12, color: C.GREY_A });
      });

      // 2. Top-Right: Local Sliding-Window Attention
      F.fade(ctx, hi(2), () => {
        F.panel(ctx, 492, 54, 444, 192, {
          color: st >= 1.5 && st < 2.5 ? K.comp : C.GREY_D, titleColor: C.GREY_A,
          title: '2. Interleaved Local Sliding-Window Layers', titleColor: K.comp,
        });
        const drawMask = (x0, y0, local, label) => {
          const sz = 16;
          for (let r = 0; r < 6; r++) {
            for (let c = 0; c < 6; c++) {
              const ok = c <= r && (!local || r - c < 3);
              F.box(ctx, x0 + c * sz, y0 + r * sz, sz - 2, sz - 2, '', ok ? (local ? K.comp : K.act) : C.GREY_D, {
                fill: ok ? (local ? K.comp : K.act) : C.GREY_D, fillAlpha: ok ? 0.42 : 0.06, radius: 2, width: 1,
              });
            }
          }
          F.tx(ctx, label, x0 + 48, y0 + 112, { size: 11.5, color: local ? K.comp : K.act, bold: true });
        };
        drawMask(548, 96, false, 'Global: O(S)');
        F.vec(ctx, 666, 144, 718, 144, K.axisY, { width: 2.2 });
        drawMask(740, 96, true, 'Local (w=3): O(w)');
        F.tx(ctx, 'Caps KV ring buffer to fixed window w on local layers', 714, 228, { size: 12, color: C.GREY_A });
      });

      // 3. Bottom-Left: Cross-Layer KV Sharing + Quantization
      F.fade(ctx, hi(3), () => {
        F.panel(ctx, 24, 260, 444, 196, {
          color: st >= 2.5 && st < 3.5 ? K.weight : C.GREY_D, titleColor: C.GREY_A,
          title: '3. Cross-Layer KV Sharing & int8 / fp8 Quantization', titleColor: K.weight,
        });
        const lyrs = ['L0', 'L1', 'L2', 'L3'];
        lyrs.forEach((lb, i) => {
          const lx = 50 + i * 98;
          F.box(ctx, lx, 304, 74, 34, lb, K.act, { fill: K.act, fillAlpha: 0.2, radius: 5, size: 12.5, font: 'mono', bold: true });
        });
        F.box(ctx, 84, 368, 104, 32, 'Shared KV_{01}', K.weight, { fill: K.weight, fillAlpha: 0.34, radius: 5, size: 12, font: 'math', bold: true });
        F.box(ctx, 280, 368, 104, 32, 'Shared KV_{23}', K.weight, { fill: K.weight, fillAlpha: 0.34, radius: 5, size: 12, font: 'math', bold: true });
        F.seg(ctx, 87, 338, 120, 368, K.weight, { width: 1.6 });
        F.seg(ctx, 185, 338, 152, 368, K.weight, { width: 1.6 });
        F.seg(ctx, 283, 338, 316, 368, K.weight, { width: 1.6 });
        F.seg(ctx, 381, 338, 348, 368, K.weight, { width: 1.6 });
        F.tx(ctx, 'Saves HBM capacity (re-reads still cost HBM BW); int8 halves both', 246, 434, { size: 11.5, color: C.GREY_A });
      });

      // 4. Bottom-Right: PagedAttention Block Table
      F.fade(ctx, hi(4), () => {
        F.panel(ctx, 492, 260, 444, 196, {
          color: st >= 3.5 ? K.axisY : C.GREY_D, titleColor: C.GREY_A,
          title: '4. PagedAttention (OS-Style KV Block Table)', titleColor: K.axisY,
        });
        // Logical blocks (Req A: 2 blocks, Req B: 1 block)
        F.tx(ctx, 'Logical', 554, 298, { size: 11.5, color: C.GREY_B, bold: true });
        F.box(ctx, 514, 312, 80, 26, 'Req A b0', K.act, { fill: K.act, fillAlpha: 0.28, radius: 4, size: 11 });
        F.box(ctx, 514, 348, 80, 26, 'Req A b1', K.act, { fill: K.act, fillAlpha: 0.28, radius: 4, size: 11 });
        F.box(ctx, 514, 384, 80, 26, 'Req B b0', K.ici, { fill: K.ici, fillAlpha: 0.28, radius: 4, size: 11 });

        // Physical HBM Pool in one clean right-hand column so arrows never cross boxes
        F.tx(ctx, 'Physical HBM Pages (16 tok / blk)', 814, 298, { size: 11.5, color: K.axisY, bold: true });
        const phys = [
          { lbl: 'P0: Req B b0', col: K.ici },
          { lbl: 'P1: Req A b0', col: K.act },
          { lbl: 'P2: free slot', col: C.GREY_D },
          { lbl: 'P3: Req A b1', col: K.act },
        ];
        phys.forEach((ph, i) => {
          const py = 308 + i * 28;
          F.box(ctx, 720, py, 192, 23, ph.lbl, ph.col, {
            fill: ph.col, fillAlpha: ph.col === C.GREY_D ? 0.06 : 0.3,
            dash: ph.col === C.GREY_D ? [3, 2] : null, radius: 4, size: 11.5, font: 'mono',
          });
        });
        // Open corridor arrows (x = 596..716) never touch any box
        F.vec(ctx, 596, 325, 718, 347, K.act, { width: 1.7, head: 6 });
        F.vec(ctx, 596, 361, 718, 403, K.act, { width: 1.7, head: 6 });
        F.vec(ctx, 596, 397, 718, 319, K.ici, { width: 1.7, head: 6 });
        F.tx(ctx, 'Waste drops from 75.5% static padding to 0.41% (blk=16)', 714, 438, { size: 11.5, color: K.comp, bold: true });
      });
    }, { st: 0 });

    s.step('Four complementary optimizations attack KV cache size and bandwidth: GQA/MQA head sharing, local sliding windows, cross-layer sharing with quantization, and PagedAttention.', t => {
      t.set(L, { st: 0 });
    });
    s.step('GQA and MQA share `K` KV heads across `N` query heads, shrinking KV bytes by `N / K` while raising decode attention arithmetic intensity by the same factor.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'GQA shares KV heads across groups of query heads: LLaMA 3-70B cuts KV size 8x (N=64, K=8).');
    });
    s.step('Mixing local sliding-window attention layers with occasional global layers caps local KV caches to a fixed window `w`, decoupling memory from total context `S`.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Local layers mask attention to a diagonal band of width w, capping their KV cache at O(w).');
    });
    s.step('Cross-layer KV sharing saves HBM capacity (though shared KVs may still be re-read per layer), while `int8` or `fp8` KV quantization halves both HBM storage and bandwidth.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Cross-layer sharing reduces capacity; int8/fp8 quantization cuts both KV footprint and read time.');
    });
    s.step('PagedAttention allocates non-contiguous 16-token KV pages on demand: on 64 variable-length requests (128 to 4096 vs 8192 max), memory waste drops from `75.5%` to `0.41%`.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'PagedAttention eliminates max-length padding waste without changing model weights or quality.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 5: Speculative Sampling Exactness & Speedup (7.2.1, pp. 88-90)
  // =========================================================================
  {
    const s = new Scene('#s-speculative');
    F.title(s, 'Speculative Sampling: Free Verification FLOPs and Exact Rejection');
    const n = F.note(s, 'A fast draft model proposes K tokens; the large target verifies all K+1 positions in one memory-bound pass.');

    const sp = D.speculative || {
      alpha_exact: 0.82, alpha_emp: 0.8202, tv_dist: 0.00147,
      curves: {
        xsum_like: { best_K: 3, best_speedup: 1.77, pts: [{ K: 0, speedup: 1 }, { K: 1, speedup: 1.488 }, { K: 2, speedup: 1.703 }, { K: 3, speedup: 1.773 }, { K: 4, speedup: 1.766 }, { K: 5, speedup: 1.721 }, { K: 6, speedup: 1.659 }, { K: 7, speedup: 1.592 }] },
        humaneval_like: { best_K: 7, best_speedup: 2.67, pts: [{ K: 0, speedup: 1 }, { K: 1, speedup: 1.645 }, { K: 2, speedup: 2.065 }, { K: 3, speedup: 2.345 }, { K: 4, speedup: 2.52 }, { K: 5, speedup: 2.619 }, { K: 6, speedup: 2.664 }, { K: 7, speedup: 2.67 }] },
      },
    };

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top panel: Draft -> Parallel Verify -> Accept/Reject Timeline
      F.panel(ctx, 26, 52, 908, 206, { color: C.GREY_D, titleColor: C.GREY_A, title: 'One Speculative Decoding Cycle (K = 4)', titleColor: K.axisY });

      // Prompt box
      F.box(ctx, 44, 108, 118, 44, 'Prefix', C.GREY_B, { fill: C.GREY_D, fillAlpha: 0.24, radius: 6, size: 13, sub: 'cached KV' });

      // Draft tokens (K=4 sequential cheap steps)
      const draftToks = [
        { tok: '"def"', q: 0.72, p: 0.81, ok: true },
        { tok: '" fib"', q: 0.65, p: 0.74, ok: true },
        { tok: '"(m)"', q: 0.60, p: 0.18, ok: false },
        { tok: '":"', q: 0.85, p: 0.05, ok: false },
      ];
      const showDraft = F.G(p, 0);
      const showVerify = F.G(p, 1);
      const showDecision = F.G(p, 2);
      const showResample = F.G(p, 3);

      draftToks.forEach((tk, i) => {
        const tx0 = 194 + i * 144;
        F.vec(ctx, tx0 - 26, 130, tx0 - 4, 130, K.act, { width: 1.8, head: 7, u: showDraft });
        let col = K.act, sub = `q=${tk.q.toFixed(2)}`;
        if (showDecision > 0.5) {
          if (i < 2) { col = K.comp; sub = `p/q>=1 ok`; }
          else if (i === 2) { col = K.comm; sub = `p/q=0.30 rej`; }
          else { col = C.GREY_C; sub = 'discarded'; }
        }
        F.box(ctx, tx0, 108, 112, 44, tk.tok, col, {
          fill: col, fillAlpha: i === 3 && showDecision > 0.5 ? 0.08 : 0.26,
          dash: i === 3 && showDecision > 0.5 ? [4, 3] : null,
          radius: 6, size: 13, font: 'mono', bold: true, sub,
        });
      });
      F.tx(ctx, 'Draft model q (4 small sequential steps)', 322, 92, { size: 11.5, color: K.act, bold: true });

      // Parallel target verification bar below
      F.fade(ctx, showVerify, () => {
        F.box(ctx, 194, 174, 544, 36, 'Target model p: one parallel forward pass scores all K+1 positions', K.weight, {
          fill: K.weight, fillAlpha: 0.24, radius: 6, size: 12.5, bold: true,
        });
        for (let i = 0; i < 4; i++) {
          const cx = 250 + i * 144;
          F.vec(ctx, cx, 174, cx, 154, K.weight, { width: 1.5, head: 6 });
        }
      });

      // Resampled token from residual distribution (arc routed cleanly ABOVE boxes, clear of Target bar)
      F.fade(ctx, showResample, () => {
        F.box(ctx, 766, 108, 152, 44, '"(n)"', K.hi, {
          fill: K.hi, fillAlpha: 0.34, radius: 6, size: 13.5, font: 'mono', bold: true, sub: 'norm(max(0,p-q))',
        });
        F.bow(ctx, 538, 106, 842, 106, K.hi, { bend: -26, width: 2.2 });
        F.tx(ctx, 'exact residual draw', 706, 82, { size: 11.5, color: K.hi, bold: true });
        F.tx(ctx, 'Output: 3 exact target tokens in 1 target step', 468, 236, { size: 12.5, color: K.comp, bold: true });
      });

      // Bottom-left: Speedup vs Lookahead K plot
      const P = F.axes({
        x: 84, y: 280, w: 486, h: 162,
        xr: [0, 7.2], yr: [0.8, 3.0],
        xt: [0, 1, 2, 3, 4, 5, 6, 7],
        yt: [1.0, 1.5, 2.0, 2.5, 3.0],
        fx: String, fy: v => `${v.toFixed(1)}x`,
        xlab: 'Speculation Lookahead K (draft tokens)',
        ylab: 'Net Speedup',
        ylabDx: 46, xgrid: true,
      });
      P.draw(ctx);

      const xPts = sp.curves.xsum_like.pts.slice(0, 8).map(r => [r.K, r.speedup]);
      const hPts = sp.curves.humaneval_like.pts.slice(0, 8).map(r => [r.K, r.speedup]);
      F.polyline(ctx, P, hPts, K.comp, { width: 2.6, dots: true });
      F.polyline(ctx, P, xPts, K.ici, { width: 2.6, dots: true });
      F.tx(ctx, 'Code (a=0.88, K*=7: 2.67x)', P.X(4.3), P.Y(2.74), { size: 11.5, color: K.comp, bold: true });
      F.tx(ctx, 'Prose (a=0.70, K*=3: 1.77x)', P.X(4.5), P.Y(1.38), { size: 11.5, color: K.ici, bold: true });

      // Bottom-right: Verification facts box
      F.facts(ctx, 594, 276, 340, [
        ['Accept rule', 'min(1, p(x) / q(x))', K.comp],
        ['Reject resample', 'norm(max(0, p - q))', K.hi],
        ['Expected tokens', '(1-a^(K+1)) / (1-a)', K.axisY],
        ['200k MC alpha', `${Number(sp.alpha_emp).toFixed(4)} vs ${Number(sp.alpha_exact).toFixed(4)}`, K.act],
        ['Marginal TV(emp,p)', `${sp.tv_dist} (exact p)`, K.comp],
      ], { title: 'Exactness & Speedup (c = 0.143)', titleColor: K.axisY, size: 11.5, lh: 27 });
    }, { st: 0 });

    s.step('A fast draft model `q` proposes `K = 4` candidate tokens sequentially while the large target model `p` sits idle.', t => {
      t.set(L, { st: 0 });
    });
    s.step('The target model `p` scores all `K + 1` prefix positions in one parallel forward pass, turning unused MXU capacity into near-free verification.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Scoring K+1 tokens in parallel stays below B_crit, costing roughly the same HBM read as 1 token.');
    });
    s.step('Each draft token `x` is accepted with probability `min(1, p(x) / q(x))`: tokens 1 and 2 pass, while token 3 (`p/q = 0.30`) is rejected and token 4 is discarded.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Modified rejection accepts tokens where target agrees and stops at the first mismatch.');
    });
    s.step('On rejection, drawing one replacement token from `norm(max(0, p - q))` guarantees the output marginal matches target `p` identically (`TV = 0.00147` over 200k draws).', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Zero distribution shift: every step outputs between 1 and K+1 exact target tokens.');
    });
    s.step('Net speedup `(1 - a^(K+1)) / ((1 - a)(1 + K c))` peaks around `K* = 3` (`1.77x`) on prose (`a = 0.70`) and `K* = 7` (`2.67x`) on predictable code (`a = 0.88`), the same optima as Fig. 23.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Higher draft acceptance rate a rewards deeper lookahead K before draft overhead c catches up.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 6: Distributed Prefill vs Decode Sharding (7.3.1-7.3.2, pp. 90-91)
  // =========================================================================
  {
    const s = new Scene('#s-tp-sharding');
    F.title(s, 'Distributing Inference: Why Decode Shards Far Past F / alpha');
    const n = F.note(s, 'FSDP moves weights over slow ICI; generation uses weight-stationary TP up to the HBM-ICI bound Y < F / (B * beta).');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Weight-stationary Megatron TP diagram vs FSDP failure
      F.panel(ctx, 24, 54, 424, 396, {
        color: st < 1.5 ? K.comm : K.axisY,
        title: st < 1.5 ? 'Why FSDP Fails During Generation' : 'Megatron Weight-Stationary TP (Y Chips)',
        titleColor: st < 1.5 ? K.comm : K.axisY,
      });

      if (st < 1.5) {
        // Show massive weight transfer over slow ICI vs HBM
        F.box(ctx, 48, 108, 150, 70, 'Weights W', K.weight, { fill: K.weight, fillAlpha: 0.3, radius: 6, size: 14, sub: '2 D F bytes' });
        F.box(ctx, 272, 108, 150, 70, 'MXU Compute', K.comp, { fill: K.comp, fillAlpha: 0.2, radius: 6, size: 14, sub: 'tiny B=32' });
        F.vec(ctx, 198, 143, 272, 143, K.comm, { width: 3.4 });
        F.tx(ctx, 'AllGather W via ICI', 235, 94, { size: 11.5, color: K.comm, bold: true });
        F.tx(ctx, '9x slower than HBM', 235, 194, { size: 11.5, color: K.comm });

        F.facts(ctx, 44, 218, 384, [
          ['FSDP (AllGather W)', 'Moves big W on slow ICI', K.comm],
          ['Pure DP (Replicate)', 'No weight-load speedup', K.comm],
          ['Sequence Parallel', 'Decode has T = 1', K.comm],
          ['Winner for decode', 'Weight-stationary TP', K.comp],
        ], { title: 'Sharding Options During Decode', titleColor: C.GREY_A, size: 11.5, lh: 34 });
      } else {
        // Draw Megatron sharded MLP: X[B,D] * W_in[D, F_Y] -> Tmp[B, F_Y] * W_out[F_Y, D] -> AllReduce X[B,D]
        F.shardGrid(ctx, {
          x: 46, y: 118, w: 68, h: 66, rows: 1, cols: 1,
          name: 'X[B, D]', nameSize: 13, replicated: true,
          cellText: () => 'rep', cellColor: () => K.act,
        });
        F.tx(ctx, '·', 129, 151, { size: 22, color: K.comm, font: 'math', bold: true });
        F.shardGrid(ctx, {
          x: 148, y: 118, w: 120, h: 66, rows: 1, cols: 4,
          name: 'W_{in}[D, F_{Y}]', nameSize: 13,
          cellText: (r, c) => `Y${c}`, cellColor: () => K.weight, cellSize: 11.5,
        });
        F.vec(ctx, 282, 151, 314, 151, K.ici, { width: 2.2 });
        F.shardGrid(ctx, {
          x: 326, y: 118, w: 96, h: 66, rows: 1, cols: 4,
          name: 'H[B, F_{Y}]', nameSize: 13,
          cellText: (r, c) => `Y${c}`, cellColor: () => K.axisY, cellSize: 11,
        });

        // Second matmul + AllReduce
        F.tx(ctx, 'W_{out}[F_{Y}, D] -> X[B, D]{U_{Y}}  +  AllReduce_{Y}', 236, 232, {
          size: 12.5, color: K.ici, font: 'math', bold: true,
        });
        F.facts(ctx, 44, 256, 384, [
          ['Weight HBM time', '2 D F / (Y * W_HBM)', K.weight],
          ['MXU FLOPs time', '2 B D F / (Y * C)', K.comp],
          ['ICI comms time', '2 B D / W_ICI', K.ici],
          ['Compute-ICI limit', 'Y <= F / alpha', K.axisY],
          ['Decode HBM-ICI limit', 'Y <= F / (B * beta)', K.comp],
        ], { title: 'Per-Layer MLP Scaling (1 Axis)', titleColor: K.axisY, size: 11.5, lh: 27 });
      }

      // Right panel: Log-log T_HBM vs T_math vs T_ICI as function of Y (1..64)
      // F = 16384, D = 4096, B = 32 on TPU v5e (W_HBM=8.1e11, W_ICI=9e10, C=1.97e14)
      const Fdim = 16384, Ddim = 4096, Bdec = st < 2.5 ? 256 : 32;
      const W_hbm = 8.1e11, W_ici = 9.0e10, C_bf16 = 1.97e14;
      const P = F.axes({
        x: 526, y: 74, w: 404, h: 326,
        xr: [1, 64], yr: [0.25, 500],
        xt: [1, 2, 4, 8, 16, 32, 64],
        yt: [0.5, 2, 10, 50, 200, 500],
        fx: String, fy: v => `${v}us`,
        xlab: 'Tensor Parallelism Degree Y (1 Axis)',
        ylab: 'Matmul / Comms Time (us, log)',
        ylabDx: 50, logx: true, logy: true, xgrid: true,
      });
      P.draw(ctx);

      const ys = [1, 2, 4, 8, 16, 32, 64];
      const hbmPts = ys.map(Y => [Y, (2 * Ddim * Fdim) / (Y * W_hbm) * 1e6]);
      const mathPts = ys.map(Y => [Y, (2 * Bdec * Ddim * Fdim) / (Y * C_bf16) * 1e6]);
      const iciVal = (2 * Bdec * Ddim) / W_ici * 1e6;
      const iciPts = [[1, iciVal], [64, iciVal]];

      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      F.polyline(ctx, P, hbmPts, K.weight, { width: 2.6 });
      F.polyline(ctx, P, mathPts, K.comp, { width: 2.4, dash: [6, 4] });
      F.polyline(ctx, P, iciPts, K.ici, { width: 2.8 });
      ctx.restore();

      // Crossing points
      const yCompCross = Fdim / (C_bf16 / W_ici); // 7.49
      const yHbmCross = Fdim / (Bdec * (W_hbm / W_ici)); // 7.11 at B=256, 56.9 at B=32

      if (st < 2.5) {
        const cx = P.X(yCompCross), cy = P.Y(iciVal);
        F.seg(ctx, cx, cy, cx, P.y + P.h, K.axisY, { width: 1.6, dash: [4, 3] });
        F.dot(ctx, cx, cy, K.axisY, 6);
        F.tx(ctx, `Prefill/Big-B limit: Y ~ 7.5`, cx + 8, cy - 16, { size: 11.5, color: K.axisY, align: 'left', bold: true });
      } else {
        const cx = P.X(Math.min(64, yHbmCross)), cy = P.Y(iciVal);
        F.seg(ctx, cx, cy, cx, P.y + P.h, K.comp, { width: 1.6, dash: [4, 3] });
        F.dot(ctx, cx, cy, K.comp, 6);
        F.tx(ctx, `Decode limit: Y ~ 57`, cx - 8, cy + 16, { size: 11.5, color: K.comp, align: 'right', bold: true });
      }

      // Curve labels well separated inside the plot frame
      F.tx(ctx, 'T_HBM (weights)', P.X(1.3), P.Y(hbmPts[0][1]) - 14, { size: 11.5, color: K.weight, align: 'left', bold: true });
      F.tx(ctx, `T_ICI (B=${Bdec})`, P.X(1.3), P.Y(iciVal) - 12, { size: 11.5, color: K.ici, align: 'left', bold: true });
      const mi = st < 2.5 ? 4 : 2; // label point: Y = 16 at B = 256, Y = 4 at B = 32
      F.tx(ctx, 'T_math', P.X(ys[mi] * 1.12), P.Y(mathPts[mi][1]) - 9, { size: 11.5, color: K.comp, align: 'left', bold: true });
    }, { st: 0 });

    s.step('During generation, FSDP fails because it moves huge weight matrices across ICI (`9x` slower than HBM on TPU v5e), pure DP gives no weight-load speedup, and `T = 1` leaves no sequence to shard.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Weight-stationary Megatron Tensor Parallelism keeps `W_in[D, F_Y]` and `W_out[F_Y, D]` pinned in HBM and communicates only the small `[B, D]` activations over ICI.', t => {
      t.to(L, { st: 1.6 }, { dur: 0.75 });
      F.say(t, n, 'Megatron TP cuts both weight HBM load and FLOPs by 1/Y while keeping ICI traffic fixed at 2BD/W_ICI.');
    });
    s.step('For prefill or large batches (`B = 256`), compute dominates weights, so TP hits the FLOPs-ICI wall at `Y <= F / alpha` (`~7.5` ways on 1 TPU v5e axis for `F = 16,384`).', t => {
      t.to(L, { st: 2.2 }, { dur: 0.7 });
      F.say(t, n, 'Compute-bound prefill uses TP up to F / alpha, then adds Sequence Parallelism along T.');
    });
    s.step('For low-batch decode (`B = 32`), weights dominate compute; we can shard TP far past `F / alpha` up to `Y <= F / (B * beta)` (`~57` ways on v5e, book `~64` with `beta = 8`) to unlock HBM bandwidth.', t => {
      t.to(L, { st: 3.3 }, { dur: 0.8 });
      F.say(t, n, 'Because T_HBM > T_math at small B, extra TP cuts latency until T_ICI meets T_HBM at F/(B*beta).');
    });
    s.step('Aggressive decode TP pays off only if the KV cache stays fully sharded rather than replicated when `Y > K`; Section 7.3.3 solves that with 2D batch-sharded KV caches.', t => {
      t.to(L, { st: 4.2 }, { dur: 0.7 });
      F.say(t, n, 'Pushing TP past K KV heads requires sharding the KV cache along the batch axis too.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 7: Section 7.3.3 12-Line KV Batch-Sharded Attention (pp. 92-93)
  // =========================================================================
  {
    const s = new Scene('#s-kv-batch-shard');
    F.title(s, 'When TP Exceeds KV Heads (Y_tot > K): Batch-Sharded KV Attention');
    const n = F.note(s, 'With 8 chips (Z=2, Y=4) and K=4 KV heads, sharding KV as [B_Z, S, K_Y, H] avoids 2x KV replication.');

    const jErr = (D.distributed && D.distributed.jax_err8) || 5.01e-6;
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left side: 2D Mesh (Z=2 rows x Y=4 cols = 8 chips) showing active tensor layout
      F.panel(ctx, 24, 54, 466, 396, {
        color: C.GREY_D, titleColor: C.GREY_A, title: '8-Chip 2D Mesh (Z = 2 batch-KV, Y = 4 head-KV)', titleColor: K.axisY,
      });

      // Top grid: Stationary KV Cache [B_Z, S, K_Y, H]
      const kvActive = st >= 2.5 && st < 3.6;
      F.shardGrid(ctx, {
        x: 68, y: 114, w: 380, h: 96, rows: 2, cols: 4,
        name: 'KV[2, B_{Z}, S, K_{Y}, H]  (Stationary in HBM)',
        nameSize: 13.5, nameColor: kvActive ? K.hi : K.axisX,
        rowLabel: 'B_{Z}', rowColor: K.axisZ, colLabel: 'K_{Y} (4 heads)', colColor: K.axisY,
        borderColor: kvActive ? K.hi : K.axisX,
        cellText: (r, c) => `b${r},k${c}`,
        cellColor: (r, c) => (kvActive ? K.hi : K.axisX),
        cellSize: 12, fillAlpha: kvActive ? 0.34 : 0.18,
      });

      // Bottom grid: Activation tensor Q / O changing sharding across steps
      let actName = 'Replicated KV wastes 2x HBM BW if only head-sharded';
      let actRow = 'Z', actCol = 'Y', actCell = (r, c) => `Q(m${r},k${c})`, actColor = K.act;
      if (st < 0.5) {
        actName = 'Pure Head Shard (TP=8 > K=4): duplicates KV 2x';
        actCell = (r, c) => `dup k${c}`; actColor = K.comm;
      } else if (st < 1.5) {
        actName = 'Line 3: Q[B, N_{YZ}, H] = X[B, D] · W_{Q}[D, N_{YZ}, H]';
        actRow = 'M_{Z}'; actCol = 'K_{Y}'; actCell = (r, c) => `B,m${r},k${c}`; actColor = K.act;
      } else if (st < 2.5) {
        actName = 'Line 4: AllToAll_{Z->B} -> Q[B_{Z}, K_{Y}, M, H]';
        actRow = 'B_{Z}'; actCol = 'K_{Y}'; actCell = (r, c) => `b${r},M,k${c}`; actColor = K.ici;
      } else if (st < 3.5) {
        actName = 'Lines 6-7: Local GQA Attn -> O[B_{Z}, K_{Y}, M, H]';
        actRow = 'B_{Z}'; actCol = 'K_{Y}'; actCell = (r, c) => `O(b${r},k${c})`; actColor = K.comp;
      } else {
        actName = 'Lines 8-9: AllToAll_{Z->M} + W_{O} + AllReduce_{YZ}';
        actRow = 'M_{Z}'; actCol = 'K_{Y}'; actCell = () => 'X[B, D]'; actColor = K.hi;
      }

      F.shardGrid(ctx, {
        x: 68, y: 294, w: 380, h: 96, rows: 2, cols: 4,
        name: actName, nameSize: 12.5, nameColor: actColor,
        rowLabel: actRow, rowColor: K.axisZ, colLabel: actCol, colColor: K.axisY,
        borderColor: actColor,
        cellText: actCell, cellColor: () => actColor, cellSize: 11.5, fillAlpha: 0.28,
      });

      // Vertical communication arrows between Z=0 and Z=1 during AllToAll steps
      if ((st >= 1.5 && st < 2.5) || st >= 3.5) {
        for (let c = 0; c < 4; c++) {
          const cx = 68 + c * 96 + 46;
          F.vec(ctx, cx - 10, 326, cx - 10, 360, K.ici, { width: 2.2, head: 6 });
          F.vec(ctx, cx + 10, 360, cx + 10, 326, K.ici, { width: 2.2, head: 6 });
        }
      }

      // Right side: Section 7.3.3 Algorithm Steps + Live Highlight
      const alg = [
        [1, 'X[B, D] replicated from prev layer'],
        [2, 'K, V[B_Z, S, K_Y, H] stationary'],
        [3, 'Q[B, N_YZ, H] = X * W_Q[D, N_YZ, H]'],
        [4, 'Q[B_Z, N_Y, H] = AllToAll_Z->B(Q)'],
        [5, 'Q[B_Z, K_Y, M, H] = Reshape(Q)'],
        [6, 'S = Q * K_cache; A = Softmax(S)'],
        [7, 'O[B_Z, K_Y, M, H] = A * V_cache'],
        [8, 'O[B, K_Y, M_Z, H] = AllToAll_Z->M(O)'],
        [9, 'Out = AllReduce_YZ(O * W_O)'],
      ];
      const hl = st < 0.5 ? [2] : st < 1.5 ? [1, 3] : st < 2.5 ? [4, 5] : st < 3.5 ? [2, 6, 7] : [8, 9];
      F.code(ctx, 510, 54, 426, alg, hl, {
        title: 'Section 7.3.3 KV Batch-Sharded Attention', size: 12, lh: 26, hlColor: K.hi,
      });

      F.facts(ctx, 510, 336, 426, [
        ['KV HBM replication', '1x (zero duplication)', K.comp],
        ['Extra collectives', '2 small AllToAll on Z', K.ici],
        ['JAX 8-dev max err', `${jErr.toExponential(2)} vs prefill`, K.comp],
      ], { title: 'Verified on 8 Virtual XLA Devices', titleColor: K.axisY, size: 11.5, lh: 26 });
    }, { st: 0 });

    s.step('When TP exceeds the number of KV heads (`TP = 8 > K = 4`), pure head sharding duplicates every KV head twice, wasting half of HBM capacity and bandwidth.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Instead, factor the 8-chip mesh as `(Z = 2, Y = 4)`: keep `K` and `V` stationary as `[B_Z, S, K_Y, H]` and project `Q[B, N_{YZ}, H]` across all 8 chips.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Line 3 shards W_Q across all 8 chips (Y x Z), producing head-sharded Q[B, N_YZ, H].');
    });
    s.step('Line 4 runs a cheap `AllToAll` along `Z` (`1/4` the cost of an AllGather on a long ring, `1/2` at `Z = 2`), trading head-group sharding `M_Z` for batch sharding `B_Z` to match the stationary KV cache.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'AllToAll_Z->B moves tiny query activations instead of gigantic KV caches across ICI.');
    });
    s.step('Lines 6 to 7 execute local GQA dot-product attention on each chip against its local `1/8` slice of the KV cache with zero cross-chip KV communication.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'Every chip streams only 1/8 of the KV cache from its own HBM during local attention.');
    });
    s.step('Lines 8 to 9 run a second `AllToAll` to restore head sharding before `W_O` and `AllReduce_{YZ}`; our 8-device JAX `shard_map` matches unsharded causal prefill to `5.01e-6`.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Two lightweight AllToAlls save 2x KV HBM bandwidth; verified to 5.01e-6 on 8 XLA devices.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 8: Inference Engine Evolution & Prefix Caching (7.4, pp. 93-97)
  // =========================================================================
  {
    const s = new Scene('#s-serving-engine');
    F.title(s, 'Inference Engine Design: Static, Interleaved, Disaggregated & Prefix Cache');
    const n = F.note(s, 'Static batching couples prefill and decode, causing head-of-line blocking, padding waste, and idle slots.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top: Timeline Gantt across 4 slots (x=96..926, y=68..288)
      const mode = st < 0.5 ? 0 : st < 1.5 ? 1 : st < 3.5 ? 2 : 3;
      const modeTitle = [
        '1. Static Batching (Coupled Prefill + Decode, Idle Bubble Slots)',
        '2. Interleaved Continuous Batching (Prefill Pauses All Decodes)',
        '3. Disaggregated Prefill & Decode Slices (JetStream Threads)',
        '4. Disaggregated + LRU Radix Prefix Cache (Skip Shared Prefill)',
      ][mode];

      F.panel(ctx, 24, 52, 912, 246, { color: mode >= 2 ? K.comp : C.GREY_D, titleColor: C.GREY_A, title: modeTitle, titleColor: mode >= 2 ? K.comp : K.axisY });

      const gx = 104, gy = 92, gw = 810, gh = 176, rows = 4, rh = gh / rows;
      const labels = mode >= 2 ? ['Prefill 0', 'Prefill 1', 'Decode S0', 'Decode S1'] : ['Slot 0 (A)', 'Slot 1 (B)', 'Slot 2 (C)', 'Slot 3 (D)'];
      for (let r = 0; r < rows; r++) {
        const sy = gy + r * rh;
        ctx.save();
        ctx.fillStyle = r % 2 === 0 ? '#11141c' : '#0b0d13';
        ctx.fillRect(gx, sy, gw, rh);
        ctx.strokeStyle = '#1e222d'; ctx.lineWidth = 1;
        ctx.strokeRect(gx, sy, gw, rh);
        ctx.restore();
        F.tx(ctx, labels[r], gx - 10, sy + rh / 2, { size: 11.5, color: C.GREY_A, align: 'right', font: 'mono' });
      }

      const blk = (row, t0, dur, text, col, dash) => {
        const bx = gx + (t0 / 16) * gw + 2;
        const bw = Math.max(4, (dur / 16) * gw - 4);
        const by = gy + row * rh + 5;
        F.box(ctx, bx, by, bw, rh - 10, text, col, { fill: col, fillAlpha: dash ? 0.08 : 0.32, dash, radius: 4, size: 11, font: 'mono', bold: !dash });
      };

      if (mode === 0) {
        // Static batching: batched padded prefill, then synchronized decode with idle holes
        blk(0, 0, 4, 'Prefill A', K.ici);
        blk(1, 0, 2.2, 'Pre B', K.ici); blk(1, 2.2, 1.8, 'pad', K.comm, [3, 2]);
        blk(2, 0, 3.0, 'Pre C', K.ici); blk(2, 3.0, 1.0, 'pad', K.comm, [3, 2]);
        blk(3, 0, 1.6, 'Pre D', K.ici); blk(3, 1.6, 2.4, 'pad', K.comm, [3, 2]);
        blk(0, 4, 11, 'Decode A (long)', K.act);
        blk(1, 4, 4, 'Dec B', K.act); blk(1, 8, 7, 'IDLE slot', K.comm, [3, 2]);
        blk(2, 4, 7, 'Decode C', K.act); blk(2, 11, 4, 'IDLE', K.comm, [3, 2]);
        blk(3, 4, 3, 'Dec D', K.act); blk(3, 7, 8, 'IDLE slot', K.comm, [3, 2]);
      } else if (mode === 1) {
        // Interleaved: BS=1 prefill stalls decode globally
        blk(0, 0, 1.8, 'Pre A', K.ici);
        blk(0, 1.8, 3.2, 'Dec A', K.act);
        blk(1, 5.0, 1.5, 'Pre B', K.ici);
        blk(0, 5.0, 1.5, 'stall', K.comm, [3, 2]);
        blk(0, 6.5, 4.0, 'Dec A', K.act); blk(1, 6.5, 4.0, 'Dec B', K.act);
        blk(2, 10.5, 1.8, 'Pre C', K.ici);
        blk(0, 10.5, 1.8, 'stall', K.comm, [3, 2]); blk(1, 10.5, 1.8, 'stall', K.comm, [3, 2]);
        blk(0, 12.3, 3.5, 'Dec A', K.act); blk(1, 12.3, 3.5, 'Dec B', K.act); blk(2, 12.3, 3.5, 'Dec C', K.act);
        blk(3, 1.8, 14.0, 'Next req enters immediately when slot frees', C.GREY_C, [3, 2]);
      } else {
        // Disaggregated: Prefill slices run BS=1 independently; Decode slices stream smoothly.
        const pDur = mode === 3 ? 1.45 : 2.2, tB = 2.9;
        blk(0, 0, pDur, mode === 3 ? 'Hit+P A' : 'Pre A (B=1)', mode === 3 ? K.comp : K.ici);
        blk(1, tB, pDur, mode === 3 ? 'Hit+P B' : 'Pre B (B=1)', mode === 3 ? K.comp : K.ici);
        blk(0, 3.6, pDur, mode === 3 ? 'Hit+P C' : 'Pre C (B=1)', mode === 3 ? K.comp : K.ici);
        blk(1, 5.4, pDur, mode === 3 ? 'Hit+P D' : 'Pre D (B=1)', mode === 3 ? K.comp : K.ici);
        // Transfer arrows
        F.vec(ctx, gx + (pDur / 16) * gw, gy + 0.8 * rh, gx + ((pDur + 0.6) / 16) * gw, gy + 2.1 * rh, K.axisY, { width: 2, head: 6 });
        F.vec(ctx, gx + ((tB + pDur) / 16) * gw, gy + 1.8 * rh, gx + ((tB + 0.6 + pDur) / 16) * gw, gy + 3.1 * rh, K.axisY, { width: 2, head: 6 });
        // Continuous uninterrupted decode streams
        blk(2, pDur + 0.5, 15.3 - pDur, 'Decode Stream (A -> C -> E, zero prefill stalls)', K.comp);
        blk(3, tB + 0.5 + pDur, 15.3 - tB - pDur, 'Continuous Decode Stream (B -> D -> F, smooth ITL)', K.act);
      }
      F.tx(ctx, 'Wall-Clock Time ->', gx + gw / 2, gy + gh + 18, { size: 12, color: C.GREY_B });

      // Bottom panel: Left = JetStream 3-Thread Architecture, Right = LRU Prefix Cache Trie
      F.panel(ctx, 24, 312, 444, 144, { color: st >= 1.5 && st < 3.5 ? K.ici : C.GREY_D, title: 'JetStream Disaggregated Engine (3 Threads)', titleColor: K.ici });
      F.box(ctx, 42, 358, 114, 52, 'prefill()', K.ici, { fill: K.ici, fillAlpha: 0.25, radius: 6, size: 12.5, font: 'mono', bold: true, sub: 'compute slice' });
      F.vec(ctx, 156, 384, 186, 384, K.axisY, { width: 2.2 });
      F.box(ctx, 188, 358, 114, 52, 'insert()', K.axisY, { fill: K.axisY, fillAlpha: 0.25, radius: 6, size: 12.5, font: 'mono', bold: true, sub: 'KV transfer' });
      F.vec(ctx, 302, 384, 332, 384, K.comp, { width: 2.2 });
      F.box(ctx, 334, 358, 118, 52, 'generate()', K.comp, { fill: K.comp, fillAlpha: 0.25, radius: 6, size: 12.5, font: 'mono', bold: true, sub: 'decode slice' });
      F.tx(ctx, 'Independent sharding & scaling for prefill vs decode', 246, 434, { size: 11.5, color: C.GREY_A });

      F.panel(ctx, 488, 312, 448, 144, {
        color: st >= 3.5 ? K.comp : C.GREY_D,
        title: 'LRU Prefix Cache Tree (HBM + Host DRAM)', titleColor: st >= 3.5 ? K.comp : K.axisX,
      });
      F.box(ctx, 506, 366, 84, 34, '"I"', K.axisX, { fill: K.axisX, fillAlpha: 0.3, radius: 5, size: 12, font: 'mono', bold: true });
      F.vec(ctx, 590, 383, 616, 383, K.axisX, { width: 1.8 });
      F.box(ctx, 618, 366, 94, 34, '"like"', K.axisX, { fill: K.axisX, fillAlpha: 0.3, radius: 5, size: 12, font: 'mono', bold: true });
      F.vec(ctx, 712, 376, 754, 356, K.comp, { width: 1.8 });
      F.vec(ctx, 712, 390, 754, 408, K.hi, { width: 1.8 });
      F.box(ctx, 756, 342, 160, 28, '"dogs" (cached)', K.comp, { fill: K.comp, fillAlpha: 0.24, radius: 5, size: 11.5, font: 'mono' });
      F.box(ctx, 756, 392, 160, 28, '"cats" (1/3 prefill)', K.hi, { fill: K.hi, fillAlpha: 0.3, radius: 5, size: 11.5, font: 'mono', bold: true });
      F.tx(ctx, 'Shared 48-tok system prompt skips 78.7% of prefill FLOPs', 712, 438, { size: 11.5, color: K.comp });
    }, { st: 0 });

    s.step('Static batching pads every prompt to the longest sequence, blocks TTFT on the whole prefill batch, and leaves idle decode slots whenever shorter sequences finish early.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Interleaved continuous batching runs batch-1 prefill whenever a decode slot frees, eliminating padding and idle slots, but every incoming prefill stalls all active decodes.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      F.say(t, n, 'Interleaved serving maximizes bulk throughput for evals, yet causes jittery per-token decode stalls.');
    });
    s.step('Disaggregated serving splits prefill and generation onto separate TPU slices with tailored shardings; a transfer thread streams finished KVs into active decode batches with zero stalls.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      F.say(t, n, 'Disaggregation lets prefill and decode scale and shard independently, stabilizing both TTFT and ITL.');
    });
    s.step('JetStream structures this cleanly into three engine methods (`prefill`, `insert`, `generate`), with a 70B 8K int8 KV cache taking `107.4 ms` over a `12.5 GB/s` one-way DCN link.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      F.say(t, n, 'The transfer adds once to the time to first token; it never stalls a running decode.');
    });
    s.step('Storing cached prefix KVs in spare prefill HBM and host DRAM (450 GiB on 8x v5e) via an LRU trie cuts prefill work by `2/3` on `["I", "like", "cats"]` and `78.7%` on our 48-token system prompt.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      F.say(t, n, 'Affinity routing directs follow-up turns to the replica holding their warm KV prefix trie.');
    });
    s.done();
  }

  // =========================================================================
  // SCENE 9: Appendices A-C (B>240 Knee, 2D Weight-Stationary, ICI Latency)
  // =========================================================================
  {
    const s = new Scene('#s-2d-ws-latency');
    F.title(s, 'Appendices A-C: B > 240 Knee, 2D Weight-Stationary & ICI Latency Floor');
    const n = F.note(s, 'Appendix A: a 600M-param layer on 4x TPU v5e has a roofline corner at B = 243; the book measured the same corner, higher up.');

    const appA = (D.appendices && D.appendices.appA && D.appendices.appA.pts) || [
      { B: 1, t_us: 370.4 }, { B: 64, t_us: 370.4 }, { B: 128, t_us: 370.4 },
      { B: 240, t_us: 370.4 }, { B: 512, t_us: 779.7 }, { B: 1024, t_us: 1559.4 },
    ];

    // Read off the plot on book p. 99 (PDF p. 100); good to about +-30 us
    const appABook = (D.appendices && D.appendices.appA && D.appendices.appA.book_plot) || [
      { B: 16, t_us: 505 }, { B: 256, t_us: 990 }, { B: 1024, t_us: 3870 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      if (st < 1.0) {
        // Appendix A: B > 240 Step-Time Knee & Throughput Plateau
        const P1 = F.axes({
          x: 84, y: 74, w: 380, h: 334,
          xr: [0, 1050], yr: [0, 4000],
          xt: [0, 240, 500, 750, 1000], yt: [0, 1000, 2000, 3000, 4000],
          fx: String, fy: v => `${v}`,
          xlab: 'Batch Size B (tokens)', ylab: 'Layer Time (us)', ylabDx: 52, xgrid: true,
        });
        P1.draw(ctx);
        F.polyline(ctx, P1, appABook.map(r => [r.B, r.t_us]), C.GREY_A, { width: 2.2, dots: true });
        F.tx(ctx, 'Measured (book plot)', P1.X(690), P1.Y(3180), { size: 12, color: C.GREY_A, align: 'right' });
        F.tx(ctx, 'Roofline', P1.X(800), P1.Y(760), { size: 12, color: K.act, align: 'left', bold: true });
        F.polyline(ctx, P1, appA.map(r => [r.B, r.t_us]), K.act, { width: 2.8, dots: true });
        F.seg(ctx, P1.X(243), P1.y, P1.X(243), P1.y + P1.h, K.comm, { width: 2, dash: [4, 3] });
        F.tx(ctx, 'Knee B = 243', P1.X(243) + 8, P1.Y(3700), { size: 12, color: K.comm, align: 'left', bold: true });
        F.tx(ctx, 'Floor ~370 us', P1.X(120), P1.Y(370) + 16, { size: 11.5, color: K.weight, bold: true });

        const P2 = F.axes({
          x: 544, y: 74, w: 386, h: 334,
          xr: [0, 1050], yr: [0, 0.8],
          xt: [0, 240, 500, 750, 1000], yt: [0, 0.2, 0.4, 0.6, 0.8],
          fx: String, fy: v => v.toFixed(1),
          xlab: 'Batch Size B (tokens)', ylab: 'Layer Throughput (tok / us)', ylabDx: 52, xgrid: true,
        });
        P2.draw(ctx);
        F.polyline(ctx, P2, appABook.map(r => [r.B, r.B / r.t_us]), C.GREY_A, { width: 2.2, dots: true });
        F.tx(ctx, 'Measured (book plot)', P2.X(640), P2.Y(0.31), { size: 12, color: C.GREY_A });
        F.polyline(ctx, P2, appA.map(r => [r.B, r.B / r.t_us]), K.comp, { width: 2.8, dots: true });
        F.seg(ctx, P2.X(243), P2.y, P2.X(243), P2.y + P2.h, K.axisY, { width: 2, dash: [4, 3] });
        F.tx(ctx, 'Roofline plateaus past B=243', P2.X(620), P2.Y(0.71), { size: 12, color: K.comp, bold: true });
      } else if (st < 3.0) {
        // Appendix B: 1D vs 2D Weight-Stationary Sharding (no spoiler of Exercise 7.7)
        F.panel(ctx, 24, 54, 444, 396, { color: st < 1.9 ? K.act : C.GREY_D, title: '1D Weight-Stationary (Pure Megatron)', titleColor: K.act });
        F.shardGrid(ctx, {
          x: 84, y: 118, w: 324, h: 86, rows: 1, cols: 4,
          name: 'W_{in}[D, F_{XYZ}]  (1D sharded on F)', nameSize: 13, nameColor: K.weight,
          cellText: (r, c) => `F/${4}`, cellColor: () => K.weight,
        });
        F.facts(ctx, 44, 248, 404, [
          ['Before W_in', 'AllGather_XYZ(In[B,D])', K.ici],
          ['After W_out', 'ReduceScatter_XYZ', K.ici],
          ['Total ICI comms', '4 B D / (3 W_ICI)', K.comm],
          ['Scaling with N', 'Flat O(1) vs chip N', K.comm],
        ], { title: '1D-WS Comms on 3D Mesh', titleColor: K.act, size: 11.5, lh: 32 });

        F.panel(ctx, 492, 54, 444, 396, { color: st < 1.9 ? C.GREY_D : K.comp, title: '2D Weight-Stationary (Shards Both D & F)', titleColor: K.comp });
        F.shardGrid(ctx, {
          x: 552, y: 118, w: 324, h: 86, rows: 2, cols: 4,
          name: 'W_{in}[D_{X}, F_{YZ}]  (Square 2D tiles)', nameSize: 13, nameColor: K.comp,
          rowLabel: 'D_{X}', rowColor: K.axisX, colLabel: 'F_{YZ}', colColor: K.axisY,
          cellText: (r, c) => `x${r},y${c}`, cellColor: () => K.comp, cellSize: 11,
        });
        F.facts(ctx, 512, 248, 404, [
          ['Before W_in', 'AllGather_YZ(In[B,D_X])', K.ici],
          ['Mid-MLP (Tmp)', 'AllReduce_X(Tmp[B,F_YZ])', K.axisY],
          ['After W_out', 'ReduceScatter_YZ', K.ici],
          ['Scaling with N', 'Shrinks as O(1/sqrt(N))', K.comp],
        ], { title: '2D-WS Comms on 3D Mesh (App. B)', titleColor: K.comp, size: 11.5, lh: 32 });
      } else {
        // Appendix C: Latency-Bound ICI Communications (45 kB/shard floor on TPU v5e)
        const P = F.axes({
          x: 88, y: 74, w: 540, h: 334,
          xr: [10, 5000], yr: [1, 100],
          xt: [10, 45, 131, 360, 1000, 4000],
          yt: [1, 4, 10, 40, 100],
          fx: v => (v >= 1000 ? `${v / 1000}MB` : `${v}kB`),
          fy: v => `${v}us`,
          xlab: 'Activation Buffer Size (kB, log scale)',
          ylab: '8-Way AllGather Time (us, log)',
          ylabDx: 52, logx: true, logy: true, xgrid: true,
        });

        // Shade latency-bound (< 360 kB) vs bandwidth-bound (> 360 kB)
        const xCut = P.X(360);
        ctx.save();
        ctx.fillStyle = K.comm; ctx.globalAlpha = 0.11; ctx.fillRect(P.x, P.y, xCut - P.x, P.h);
        ctx.fillStyle = K.comp; ctx.globalAlpha = 0.10; ctx.fillRect(xCut, P.y, P.x + P.w - xCut, P.h);
        ctx.restore();
        P.draw(ctx);

        // Curve: T = max(T_min * 8 / 2, bytes / W_ICI_bidi) = max(4 us, bytes / 9e10)
        const pts = [];
        for (const kb of [10, 30, 100, 131.1, 360, 1000, 2000, 4500]) {
          const tUs = Math.max(4.0, (kb * 1e3) / 9.0e10 * 1e6);
          pts.push([kb, tUs]);
        }
        F.polyline(ctx, P, pts, K.ici, { width: 2.8 });
        F.seg(ctx, xCut, P.y, xCut, P.y + P.h, K.axisY, { width: 1.8, dash: [4, 3] });
        F.dot(ctx, xCut, P.Y(4.0), K.axisY, 6);
        F.tx(ctx, 'Latency-bound', (P.x + xCut) / 2, P.y + 20, { size: 12.5, color: K.comm, bold: true });
        F.tx(ctx, 'BW-bound', (xCut + P.x + P.w) / 2, P.y + 20, { size: 12.5, color: K.comp, bold: true });
        F.tx(ctx, 'Cutoff: 360 kB (8 x 45 kB)', xCut + 10, P.Y(4.0) + 18, { size: 11.5, color: K.axisY, align: 'left', bold: true });

        if (st >= 3.6) {
          const px = P.X(131.1), py = P.Y(4.0);
          F.dot(ctx, px, py, K.hi, 7);
          F.tx(ctx, 'B=16, D=8192 int8 (131 kB)', px, py - 18, { size: 11.5, color: K.hi, bold: true });
        }

        F.facts(ctx, 650, 74, 286, [
          ['Hop latency T_min', '1.0 us / hop', K.comm],
          ['v5e uni ICI BW', '45 GB/s', K.ici],
          ['Cutoff / shard', '45 kB / shard', K.axisY],
          ['8-way TP cutoff', '360 kB total', K.axisY],
          ['B=16, D=8192 int8', '131.1 kB (lat)', K.hi],
          ['Bound when', 'Y > B*D / 45,000', K.comm],
        ], { title: 'Appendix C ICI Floor', titleColor: K.comm, size: 11.5, lh: 38, h: 334 });
      }
    }, { st: 0 });

    s.step('Appendix A: on 4x TPU v5e, a 600M-param bf16 layer has a roofline floor of `~370 us` (book `~365 us`) until `B = 243`. The measured curve on p. 99 (grey) turns at the same batch but runs up to `2.5x` slower.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Appendix B: as chip count grows large, 1D weight-stationary Megatron sharding leaves `F / N` narrow while ICI comms stay flat at `4BD / (3 W_ICI)`.', t => {
      t.to(L, { st: 1.4 }, { dur: 0.75 });
      F.say(t, n, '1D: the ICI term does not shrink with N, so at large N it is what is left of the step time.');
    });
    s.step('Splitting `W_in[D_X, F_{YZ}]` trades larger 3-axis AllGathers for a `YZ` AllGather plus an `X` AllReduce, making total ICI communication shrink as `O(1 / sqrt(N))` (worked in Exercise 7.7).', t => {
      t.to(L, { st: 2.4 }, { dur: 0.75 });
      F.say(t, n, 'Unlike 1D TP, 2D weight-stationary communication continues shrinking as total chip count N grows.');
    });
    s.step('Appendix C: each ring hop carries a `~1 us` fixed dispatch latency, so TPU v5e (`45 GB/s` unidirectional ICI) hits a latency floor whenever `bytes / n_shards < 45 kB`.', t => {
      t.to(L, { st: 3.3 }, { dur: 0.75 });
      F.say(t, n, 'At 8-way TP, any activation tensor under 360 kB hits the 4 us ring-hop latency floor.');
    });
    s.step('Inference activations are small: `B = 16, D = 8,192` in `int8` is only `131.1 kB`, already latency-bound past `Y > BD / 45,000 = 2.91` chips per axis.', t => {
      t.to(L, { st: 4.2 }, { dur: 0.75 });
      F.say(t, n, 'Low-batch decode collectives hit the ICI hop-latency wall well before saturating link bandwidth.');
    });
    s.done();
  }
})();
