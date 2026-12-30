/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 6 (Training LLaMA 3 on TPUs).
 * Nine real-figure scenes, 45 animation steps total. Draws on the 960 x 540 logical stage using
 * ScaleFig (assets/fig.js) and verified numbers from window.CH06 (assets/ch06-data.js).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = ScaleFig;
  const K = F.K;
  const D = window.CH06 || {};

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
  // SCENE 1: LLaMA 3-70B config.json to Decoder Block Anatomy (Sec 6.1)
  // =========================================================================
  (function sceneLlama3Anatomy() {
    const s = new Scene('#s-llama3-anatomy');
    const title = F.title(s, 'LLaMA 3-70B: From HuggingFace config.json to Decoder Block Anatomy');
    const n = F.note(s, 'Every architectural dimension in the 70B model is read directly from its public config.json.');

    const cfgLines = [
      ['1', '"num_hidden_layers": 80'],
      ['2', '"hidden_size": 8192'],
      ['3', '"intermediate_size": 28672'],
      ['4', '"num_attention_heads": 64'],
      ['5', '"num_key_value_heads": 8'],
      ['6', '"hidden_act": "silu"'],
      ['7', '"vocab_size": 128256'],
      ['8', '"tie_word_embeddings": false'],
      ['9', '"rope_theta": 500000.0'],
      ['10', '"max_position_embeddings": 8192'],
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const hl = st < 0.6 ? ['1', '2', '3', '4', '5']
        : st < 1.6 ? ['4', '5', '9']
        : st < 2.6 ? ['2', '3', '6']
        : st < 3.6 ? ['7', '8']
        : ['1', '2', '3', '4', '5', '6', '7', '8'];

      // Left panel: config.json snippet
      F.code(ctx, 24, 58, 304, cfgLines, hl, {
        title: 'Meta-Llama-3-70B / config.json',
        size: 11.5, lh: 24, color: C.GREY_D, hlColor: K.hi,
      });

      // Bottom-left compact comparison card (8B vs 70B; keeps 405B unspoiled for Ex 6.2)
      F.facts(ctx, 24, 344, 304, [
        ['LLaMA 3-8B', 'L=32 D=4096 F=14336', K.act],
        ['LLaMA 3-70B', 'L=80 D=8192 F=28672', K.weight],
        ['FFW ratio F / D', '3.50 (both 8B, 70B)', K.comp],
        ['GQA groups N / K', '4 (8B) vs 8 (70B)', K.axisX],
      ], { title: '8B vs 70B Scaling', size: 11.5, lh: 22, color: C.GREY_D });

      // Right panel: Decoder block diagram (L = 80 layers)
      F.panel(ctx, 348, 58, 588, 412, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: 'One Decoder Layer (repeated L = 80 times) + Untied Embeddings',
      });

      // Top bar: Input embedding -> Residual stream
      const embCol = st >= 2.6 && st < 3.6 ? K.hi : K.act;
      F.box(ctx, 372, 86, 168, 42, 'Embed [V, D]', embCol, {
        sub: '128,256 × 8,192 (1.05B)', size: 12.5, subSize: 11, fillAlpha: st >= 2.6 && st < 3.6 ? 0.32 : 0.16,
      });
      F.vec(ctx, 540, 107, 576, 107, C.GREY_A, { width: 2 });
      F.box(ctx, 578, 86, 146, 42, 'Residual Stream', K.act, {
        sub: 'X [B, T, 8192]', size: 12.5, subSize: 11, fillAlpha: 0.16,
      });
      F.vec(ctx, 724, 107, 756, 107, C.GREY_A, { width: 2 });
      F.box(ctx, 758, 86, 158, 42, 'Unembed [D, V]', embCol, {
        sub: 'untied (1.05B)', size: 12.5, subSize: 11, fillAlpha: st >= 2.6 && st < 3.6 ? 0.32 : 0.16,
      });

      // Sub-layer 1: GQA Self-Attention
      const gqaHi = st >= 0.6 && st < 1.6;
      F.panel(ctx, 372, 160, 544, 132, {
        color: gqaHi ? K.axisX : C.GREY_D,
        fill: gqaHi ? K.axisX : null, fillAlpha: 0.08,
        title: 'Sub-layer 1: RMSNorm + RoPE (θ = 500k) + GQA (64 Q heads, 8 KV heads, H = 128)',
        titleSize: 12, titleColor: gqaHi ? K.axisX : C.GREY_A,
      });
      F.box(ctx, 388, 198, 118, 64, 'W_{Q}', K.weight, {
        font: 'math', sub: '8192 × 8192', size: 14, subSize: 11, fillAlpha: gqaHi ? 0.3 : 0.18,
      });
      F.box(ctx, 520, 198, 116, 64, 'W_{K}, W_{V}', K.axisX, {
        font: 'math', sub: '2 × (8192 × 1024)', size: 13.5, subSize: 10.5, fillAlpha: gqaHi ? 0.34 : 0.2,
      });
      F.box(ctx, 650, 198, 118, 64, 'GQA Attn', K.comm, {
        sub: '8 Q per KV head', size: 13, subSize: 11, fillAlpha: gqaHi ? 0.32 : 0.18,
      });
      F.box(ctx, 782, 198, 118, 64, 'W_{O}', K.weight, {
        font: 'math', sub: '8192 × 8192', size: 14, subSize: 11, fillAlpha: gqaHi ? 0.3 : 0.18,
      });
      F.vec(ctx, 506, 230, 520, 230, C.GREY_B, { width: 1.6, head: 6 });
      F.vec(ctx, 636, 230, 650, 230, C.GREY_B, { width: 1.6, head: 6 });
      F.vec(ctx, 768, 230, 782, 230, C.GREY_B, { width: 1.6, head: 6 });
      F.tx(ctx, 'Attention weights: 151.0M / layer  × 80 = 12.08B (8× smaller KV cache than MHA)', 644, 278, {
        size: 11.5, color: gqaHi ? K.axisX : C.GREY_B,
      });

      // Sub-layer 2: SwiGLU 3-Matrix Gated MLP
      const mlpHi = st >= 1.6 && st < 2.6;
      F.panel(ctx, 372, 302, 544, 156, {
        color: mlpHi ? K.weight : C.GREY_D,
        fill: mlpHi ? K.weight : null, fillAlpha: 0.08,
        title: 'Sub-layer 2: RMSNorm + SwiGLU 3-Matrix Gated MLP (F = 28,672 = 3.5 D)',
        titleSize: 12, titleColor: mlpHi ? K.weight : C.GREY_A,
      });
      F.box(ctx, 388, 338, 126, 42, 'W_{gate} [D, F]', K.weight, {
        font: 'math', sub: '8192 × 28,672', size: 13, subSize: 10.5, fillAlpha: mlpHi ? 0.36 : 0.2,
      });
      F.box(ctx, 388, 388, 126, 42, 'W_{up} [D, F]', K.weight, {
        font: 'math', sub: '8192 × 28,672', size: 13, subSize: 10.5, fillAlpha: mlpHi ? 0.36 : 0.2,
      });
      F.box(ctx, 544, 338, 74, 42, 'SiLU', K.ici, { size: 13, fillAlpha: mlpHi ? 0.34 : 0.18 });
      F.box(ctx, 646, 362, 44, 42, '⊙', K.hi, { size: 18, bold: true, fillAlpha: mlpHi ? 0.36 : 0.2 });
      F.box(ctx, 720, 354, 180, 58, 'W_{down} [F, D]', K.weight, {
        font: 'math', sub: '28,672 × 8192', size: 13.5, subSize: 11, fillAlpha: mlpHi ? 0.36 : 0.2,
      });
      F.vec(ctx, 514, 359, 544, 359, C.GREY_B, { width: 1.6, head: 6 });
      F.vec(ctx, 618, 359, 646, 376, C.GREY_B, { width: 1.6, head: 6 });
      F.vec(ctx, 514, 409, 646, 388, C.GREY_B, { width: 1.6, head: 6 });
      F.vec(ctx, 690, 383, 720, 383, C.GREY_B, { width: 1.6, head: 6 });
      F.tx(ctx, 'SwiGLU MLP weights: 3 × 8192 × 28,672 = 704.6M / layer  × 80 = 56.37B (79.9% of 70.55B)', 644, 444, {
        size: 11.5, color: mlpHi ? K.weight : C.GREY_B,
      });

      // Step 4 badge: total summary cleanly placed in 24px lane between top row and Sub-layer 1
      if (st > 3.3) {
        F.fade(ctx, R(p, 3.3, 4.0), () => {
          F.box(ctx, 372, 134, 544, 20, 'Total = 56.37B (MLP) + 12.08B (Attn) + 2.10B (Vocab) + 1.32M (RMSNorm) = 70.55B', K.comp, {
            fillAlpha: 0.26, size: 11.5, bold: true,
          });
        });
      }
    }, { st: 0 });

    s.step('Every hyperparameter in LLaMA 3-70B maps directly from HuggingFace config.json to the 80-layer decoder stack.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Grouped Query Attention uses 64 query heads sharing 8 key-value heads (group size G = 8) with head dimension H = 128 and RoPE base 500,000.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'GQA shrinks W_{K}, W_{V}, and the inference KV cache by 8× while preserving 64 full query heads.');
    });
    s.step('The SwiGLU MLP holds three [8192, 28672] weight matrices per layer (<i>W</i><sub>gate</sub>, <i>W</i><sub>up</sub>, <i>W</i><sub>down</sub>) using SiLU activation, accounting for 79.9% of all parameters.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'With F = 3.5 D = 28,672 and 3 matrices per layer, MLP weights dominate both memory and FLOPs.');
    });
    s.step('Input and output embeddings are untied (tie_word_embeddings: false) over 128,256 BPE tokens, adding 2 × 128,256 × 8,192 = 2.10B parameters.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Untied 128K-token embeddings contribute 2.10B parameters (3.0% of the 70.55B total).');
    });
    s.step('Summing all 80 layers, untied embeddings, and 161 RMSNorm vectors yields exactly 70,553,706,496 parameters (70.55B).', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Notice F / D = 3.5 is floating-point division; integer floor division F // D would be 3.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 2: Parameter Share (70.55B) & Linear vs Causal Attention FLOPs (6.2)
  // =========================================================================
  (function sceneParamFlopShare() {
    const s = new Scene('#s-param-flop-share');
    F.title(s, 'LLaMA 3-70B Parameter Share (70.55B) and Linear vs Attention FLOPs');
    const n = F.note(s, 'MLP weights hold 79.9% of parameters; linear projections dominate training FLOPs until very long contexts.');

    const seqRows = (D.arch && D.arch.models && D.arch.models.llama3_70b && D.arch.models.llama3_70b.seq_sweep) || [
      { T: 4096, linear_gflops: 423.3, attn_causal_gflops: 16.1, attn_full_gflops: 32.2, causal_share_pct: 3.7, full_share_pct: 7.1 },
      { T: 8192, linear_gflops: 423.3, attn_causal_gflops: 32.2, attn_full_gflops: 64.4, causal_share_pct: 7.1, full_share_pct: 13.2 },
      { T: 16384, linear_gflops: 423.3, attn_causal_gflops: 64.4, attn_full_gflops: 128.8, causal_share_pct: 13.2, full_share_pct: 23.3 },
      { T: 32768, linear_gflops: 423.3, attn_causal_gflops: 128.8, attn_full_gflops: 257.7, causal_share_pct: 23.3, full_share_pct: 37.8 },
      { T: 65536, linear_gflops: 423.3, attn_causal_gflops: 257.7, attn_full_gflops: 515.4, causal_share_pct: 37.8, full_share_pct: 54.9 },
      { T: 131072, linear_gflops: 423.3, attn_causal_gflops: 515.4, attn_full_gflops: 1030.8, causal_share_pct: 54.9, full_share_pct: 70.9 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top panel: Proportional horizontal stacked bar of 70.55B parameters
      F.panel(ctx, 28, 56, 904, 134, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Exact Parameter Breakdown: 70,553,706,496 params (vs book rounded 70.4B)' });
      const bx = 48, by = 96, bw = 864, bh = 44;
      const wMlp = bw * (56.3714 / 70.5537);
      const wAttn = bw * (12.0796 / 70.5537);
      const wVoc = bw - wMlp - wAttn;
      drawBar(ctx, bx, by, wMlp, bh, K.weight, st < 1.5 ? 0.36 : 0.24);
      drawBar(ctx, bx + wMlp + 2, by, wAttn - 2, bh, K.axisX, st >= 0.5 && st < 1.5 ? 0.38 : 0.24);
      drawBar(ctx, bx + wMlp + wAttn + 2, by, wVoc - 2, bh, K.act, 0.32);

      F.tx(ctx, 'SwiGLU MLP: 56.37B (79.9%)', bx + wMlp / 2, by + bh / 2, { size: 13.5, color: C.WHITE, bold: true });
      F.tx(ctx, 'GQA: 12.08B (17.1%)', bx + wMlp + wAttn / 2, by + bh / 2, { size: 12, color: C.WHITE, bold: true });
      F.tx(ctx, 'Vocab: 2.10B (3.0%)', bx + wMlp + wAttn - 42, by + bh + 18, { size: 11.5, color: K.act, align: 'right' });
      F.tx(ctx, 'RMSNorm: 1.32M (0.002%)', bx + 8, by + bh + 18, { size: 11.5, color: C.GREY_B, align: 'left' });
      F.tx(ctx, 'Book p. 73 rounds 56.37 -> 56.3B and 12.08 -> 12B (sum 70.4B)', bx + bw / 2 - 40, by + bh + 18, { size: 11.5, color: K.hi });

      // Bottom-left panel: Stacked bar chart of FLOPs/token vs sequence length T
      F.panel(ctx, 28, 204, 574, 268, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Training FLOPs / Token vs Context Length T (6P Linear + Causal Attention)' });
      const P = F.axes({
        x: 92, y: 244, w: 486, h: 174,
        xr: [-0.5, 5.5], yr: [0, 1050],
        xt: [0, 1, 2, 3, 4, 5],
        yt: [0, 200, 400, 600, 800, 1000],
        fx: i => `${seqRows[i].T / 1024}K`,
        fy: v => String(v),
        xlab: 'Sequence length T (tokens)',
        ylab: 'GFLOPs / token',
        ylabDx: 44,
      });
      P.draw(ctx);

      const uAttn = G(p, 2);
      const uLong = G(p, 3);
      seqRows.forEach((row, i) => {
        const showCol = i <= 1 ? 1 : uLong;
        if (showCol <= 0.02) return;
        const cx = P.X(i);
        const colW = 42;
        const y0 = P.Y(0);
        const yLin = P.Y(row.linear_gflops);
        const hLin = y0 - yLin;
        F.fade(ctx, showCol, () => {
          drawBar(ctx, cx - colW / 2, yLin, colW, hLin, K.comp, 0.3);
          if (uAttn > 0.02) {
            const hAtt = (P.Y(0) - P.Y(row.attn_causal_gflops)) * uAttn;
            drawBar(ctx, cx - colW / 2, yLin - hAtt, colW, hAtt, K.comm, 0.42);
            if (uAttn > 0.7) {
              F.tx(ctx, `${row.causal_share_pct.toFixed(0)}%`, cx, yLin - hAtt - 10, {
                size: 11, color: K.comm, bold: true,
              });
            }
          }
        });
      });

      // Reference line at 6P = 423.3 GFLOPs/tok
      F.seg(ctx, P.x, P.Y(423.3), P.x + P.w, P.Y(423.3), K.comp, { width: 1.4, dash: [4, 4] });
      F.tx(ctx, '6 P = 423.3 GFLOPs/tok', P.x + 8, P.Y(620), { size: 11, color: K.comp, align: 'left', bold: true });

      // Legend inside chart top-left
      drawBar(ctx, P.x + 12, P.y + 8, 12, 12, K.comp, 0.38);
      F.tx(ctx, 'Linear matmuls (6P)', P.x + 30, P.y + 14, { size: 11.5, color: C.GREY_A, align: 'left' });
      drawBar(ctx, P.x + 178, P.y + 8, 12, 12, K.comm, 0.46);
      F.tx(ctx, 'Causal attention (6LTD)', P.x + 196, P.y + 14, { size: 11.5, color: C.GREY_A, align: 'left' });

      // Bottom-right panel: Facts card (checked width: 310px -> inner 286px)
      const items = [
        ['Linear (book 6×70B)', '420.0 GFLOPs', K.comp],
        ['Linear (exact 6×70.55B)', '423.3 GFLOPs', K.comp],
        ['Causal attn (T = 4K)', '+16.1 (3.7%)', K.comm],
        ['Causal attn (T = 8K)', '+32.2 (7.1%)', K.comm],
        ['Causal attn (T = 128K)', '+515.4 (54.9%)', K.comm],
        ['Causal 50/50 parity', 'T = 107.7K', K.axisY],
        ['1 TPU v5p (420 GF)', '0.915 ms/tok', K.hi],
      ];
      F.facts(ctx, 618, 204, 314, items, {
        title: 'Per-Token FLOP Accounting', size: 11.5, lh: 23, color: C.GREY_D,
      });

      if (st > 3.4) {
        F.fade(ctx, R(p, 3.4, 4.0), () => {
          F.box(ctx, 618, 424, 314, 36, '15T tokens × 420 GF = 6.30 YottaFLOPs', K.hi, {
            fillAlpha: 0.2, size: 12, bold: true,
          });
        });
      }
    }, { st: 0 });

    s.step('LLaMA 3-70B holds 70.55B parameters in total: 79.9% in the three SwiGLU MLP matrices, 17.1% in GQA attention, and 3.0% in untied embeddings.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Each linear matmul costs 6 FLOPs per parameter per token (2 forward plus 4 backward), giving 420.0 GFLOPs/token nominally and 423.3 GFLOPs/token exactly.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At 459 TFLOPs/s on one TPU v5p, 420 GFLOPs/token takes 0.915 ms (the book rounds to ~1 ms).');
    });
    s.step('Causal dot-product attention adds 6 L T D FLOPs/token (half of unmasked 12 L T D): just 3.7% extra at T = 4K and 7.1% at T = 8K.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'During 4K and 8K pretraining, ignoring quadratic attention introduces under 8% FLOP error.');
    });
    s.step('Extending context length to 32K, 64K, and 128K makes quadratic attention overtake linear projections past T = 107.7K tokens.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Long-context continual pretraining (128K in LLaMA 3.1) spends more than half its FLOPs inside attention.');
    });
    s.step('Multiplying 420 GFLOPs/token by 15 trillion training tokens yields 6.30 &times; 10<sup>24</sup> FLOPs (6.30 yottaFLOPs; 6.35 yottaFLOPs exact).', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'That 6.30 yottaFLOP compute mountain dictates why we need thousands of TPU chips.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 3: Scale Ladder from 1 Chip (435 yr) to 8,960-Chip Pod (44.3 days)
  // =========================================================================
  (function sceneComputeBudget() {
    const s = new Scene('#s-compute-budget');
    F.title(s, 'Training LLaMA 3-70B for 15T Tokens: Cluster Size vs Wall-Clock Time');
    const n = F.note(s, 'One chip at 100% of peak needs 435 years; one full pod at 40% MFU needs 44.3 days.');

    const pts = [
      { chips: 1, days: 434.94 * 365.25 / 0.4, label: '1 chip', sub: '1,087 yr @40%' },
      { chips: 256, days: 1551.4, label: '256' },
      { chips: 512, days: 775.7, label: '512' },
      { chips: 1024, days: 387.8, label: '1,024' },
      { chips: 2048, days: 193.9, label: '2,048' },
      { chips: 4096, days: 97.0, label: '4,096' },
      { chips: 8192, days: 48.5, label: '8,192' },
      { chips: 8960, days: 44.32, label: '8,960 (1 pod)' },
    ];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const P = F.axes({
        x: 96, y: 74, w: 530, h: 334,
        xr: [1, 16000], yr: [10, 1e6],
        xt: [1, 10, 100, 1000, 8960],
        yt: [10, 100, 1000, 1e4, 1e5, 1e6],
        fx: v => (v === 8960 ? '8960' : v >= 1000 ? `${v / 1000}k` : String(v)),
        fy: v => (v >= 1e5 ? `${v / 1e3}k` : v >= 1000 ? `${v / 1000}k` : String(v)),
        xlab: 'TPU v5p chips N (log scale)',
        ylab: 'Training time for 15T tokens (days, log)',
        ylabDx: 54,
        logx: true, logy: true, xgrid: true,
      });
      P.draw(ctx);

      // Ideal 100% MFU line (dashed) and 40% MFU line (solid green)
      const curve100 = [[1, 158861], [8960, 17.73]];
      const curve40 = [[1, 397152], [8960, 44.325]];
      F.polyline(ctx, P, curve100, C.GREY_B, { width: 1.8, dash: [5, 4] });
      if (st > 0.02) {
        F.polyline(ctx, P, curve40, K.comp, { width: 2.8, u: G(p, 1) });
        F.fade(ctx, G(p, 1), () => {
          F.tx(ctx, '40% MFU (compute-bound)', P.X(35), P.Y(18000), { size: 12, color: K.comp, align: 'left', bold: true });
        });
      }
      F.tx(ctx, '100% MFU (peak theoretical)', P.X(40), P.Y(1500), { size: 11.5, color: C.GREY_B, align: 'right' });

      // Highlight key milestones
      // 1 chip at 100% MFU (435 yr)
      F.dot(ctx, P.X(1), P.Y(158861), K.comm, 5.5);
      F.tx(ctx, '435 yr', P.X(1) + 8, P.Y(158861) + 70, { size: 11.5, color: K.comm, align: 'left', bold: true });
      F.tx(ctx, '1 chip @100%', P.X(1) + 8, P.Y(158861) + 54, { size: 11.5, color: K.comm, align: 'left', bold: true });

      // 225 chips minimum memory fit (1,752 days = 4.80 yr @ 40% MFU)
      if (st >= 1.5) {
        F.fade(ctx, G(p, 2), () => {
          const x225 = P.X(225), y225 = P.Y(1752.2);
          F.seg(ctx, x225, y225, x225, P.y + P.h, K.opt, { width: 1.4, dash: [4, 3] });
          F.dot(ctx, x225, y225, K.opt, 6);
          F.tx(ctx, '225 chips (min HBM): 1,752 d (4.8 yr)', x225 + 10, y225 - 14, {
            size: 11.5, color: K.opt, align: 'left', bold: true,
          });
        });
      }

      // Slice dots 256..8192
      if (st >= 0.5) {
        F.fade(ctx, G(p, 1), () => {
          [256, 1024, 4096].forEach(nc => {
            const dy = 44.3247 * 8960 / nc;
            F.dot(ctx, P.X(nc), P.Y(dy), K.act, 4.5);
          });
        });
      }

      // Full pod 8,960 chips (44.3 days @ 40% MFU)
      if (st >= 2.5) {
        F.fade(ctx, G(p, 3), () => {
          const xp = P.X(8960), yp = P.Y(44.325);
          F.seg(ctx, xp, yp, xp, P.y + P.h, K.hi, { width: 1.6, dash: [4, 3] });
          F.seg(ctx, P.x, yp, xp, yp, K.hi, { width: 1.4, dash: [4, 3] });
          F.dot(ctx, xp, yp, K.hi, 7);
          F.tx(ctx, 'full pod: 44.3 d', P.X(2800), yp + 15, {
            size: 12, color: K.hi, align: 'right', bold: true,
          });
        });
      }

      // Right-hand summary card (width 296px -> inner 272px)
      const items = [
        ['Total FLOPs (nom)', '6.30e24 (6.3 YF)', K.comp],
        ['Total FLOPs (exact)', '6.35e24 FLOPs', K.comp],
        ['1 TPU v5p peak', '459 TFLOPs/s', K.act],
        ['1 pod peak (8960)', '4.11 EFLOPs/s', K.act],
        ['1 pod @ 40% MFU', '1.65 EFLOPs/s', K.hi],
        ['1-pod wall time', '3.83e6 s (44.3 d)', K.hi],
        ['225-chip wall time', '1,752 d (4.80 yr)', K.opt],
      ];
      F.facts(ctx, 646, 74, 290, items, {
        title: '15T-Token Compute Budget', size: 11.5, lh: 27, color: C.GREY_D,
      });

      // Bottom-right throughput formula box
      F.panel(ctx, 646, 314, 290, 128, { color: st >= 3.5 ? K.comp : C.GREY_D, titleColor: C.GREY_A, title: 'Wall-Clock Formula' });
      F.tx(ctx, 'T_{train} = 6 P D_{tok} / (N · C · MFU)', 791, 366, { size: 13.5, color: C.WHITE, font: 'math', bold: true });
      F.tx(ctx, 'Double N at fixed MFU → halve time.', 791, 396, { size: 12, color: C.GREY_A });
      F.tx(ctx, 'FLOPs, not HBM, drive pod scale.', 791, 418, { size: 12, color: K.comp, bold: true });
    }, { st: 0 });

    s.step('On a single TPU v5p running at impossible 100% MFU, 6.30 yottaFLOPs takes 1.37 &times; 10<sup>10</sup> seconds (435 years).', t => {
      t.set(L, { st: 0 });
    });
    s.step('At realistic 40% MFU, wall-clock duration drops inversely with chip count N along the green compute-bound line.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'A 1,024-chip slice takes 388 days; 4,096 chips take 97 days; 8,192 chips take 48.5 days.');
    });
    s.step('The minimum HBM-feasible cluster (225 chips) fits the model in memory but would require 1,752 days (4.80 years) to finish.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Fitting in HBM is far too slow; large pods are purchased for aggregate FLOPs/s.');
    });
    s.step('A full 16 &times; 20 &times; 28 TPU v5p pod (8,960 chips) delivers 1.65 EFLOPs/s at 40% MFU, finishing 15T tokens in 3.83 &times; 10<sup>6</sup> seconds (44.3 days).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, '44.3 days (44.7 days using exact 70.55B params) assumes we keep communication hidden behind math.');
    });
    s.step('The core engineering problem of Section 6.3 is keeping MFU near 40% on 8,960 chips without hitting the ICI communication wall.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Before sharding for ICI bandwidth, we check exact HBM usage across weights, optimizer, and checkpoints.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 4: 21.67 TB HBM Waterfall, Minimum Chips, & Book p. 74 Slips (6.2)
  // =========================================================================
  (function sceneHbmWaterfall() {
    const s = new Scene('#s-hbm-waterfall');
    F.title(s, 'Training HBM Waterfall (4M Batch): Why Checkpoints Dominate Memory');
    const n = F.note(s, 'Activation checkpoints (20.97 TB) dwarf weights and Adam states (0.70 TB) by 30x, yet vanish on 8,960 chips.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Global HBM stacked bar comparison (3 ckpt vs 4 ckpt vs 12 ckpt)
      F.panel(ctx, 26, 56, 540, 412, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Global Cluster HBM Footprint (LLaMA 3-70B, B = 4M tokens)' });
      const P = F.axes({
        x: 92, y: 100, w: 452, h: 274,
        xr: [-0.5, 3.5], yr: [0, 70],
        xt: [0, 1, 2, 3],
        yt: [0, 10, 20, 30, 40, 50, 60, 70],
        fx: i => ['1 ckpt/L', '3 ckpt/L', '4 ckpt/L', '12 ckpt/L'][i],
        fy: v => `${v} TB`,
        xlab: 'Gradient checkpointing density (per layer, 80 layers)',
        ylab: 'Total cluster HBM (TB)',
        ylabDx: 58,
      });
      P.draw(ctx);

      const bars = [
        { ck: 1, act: 5.24, tot: 5.94, chips: 62 },
        { ck: 3, act: 15.73, tot: 16.43, chips: 172 },
        { ck: 4, act: 20.97, tot: 21.67, chips: 226 },
        { ck: 12, act: 62.91, tot: 63.61, chips: 663 },
      ];
      const uAll = G(p, 1);
      const u12 = G(p, 3);
      bars.forEach((b, i) => {
        const show = i === 2 ? 1 : (i === 3 ? u12 : uAll);
        if (show <= 0.02) return;
        const cx = P.X(i), bw = 64;
        const y0 = P.Y(0);
        const yStat = P.Y(0.70);
        const yTot = P.Y(b.tot);
        const hi = (i === 2 && st < 2.6) || (i === 1 && st >= 1.5 && st < 2.6) || (i === 3 && st >= 2.6);
        F.fade(ctx, show, () => {
          // Weights + Adam static slice (0.70 TB = 140 GB + 560 GB)
          drawBar(ctx, cx - bw / 2, yStat, bw, Math.max(4, y0 - yStat), K.opt, 0.7);
          // Activation checkpoints slice
          drawBar(ctx, cx - bw / 2, yTot, bw, yStat - yTot, K.act, hi ? 0.45 : 0.24);
          F.tx(ctx, `${b.tot.toFixed(1)} TB`, cx, yTot - 12, { size: 12, color: hi ? K.hi : C.WHITE, bold: true });
          F.tx(ctx, `≥${b.chips} chips`, cx, yTot - 27, { size: 11, color: C.GREY_B });
        });
      });

      // Legend inside top-left of chart
      drawBar(ctx, P.x + 12, P.y + 8, 12, 12, K.opt, 0.7);
      F.tx(ctx, 'Weights (140 GB) + fp32 Adam (560 GB) = 0.70 TB', P.x + 30, P.y + 14, { size: 11.5, color: C.GREY_A, align: 'left' });
      drawBar(ctx, P.x + 12, P.y + 28, 12, 12, K.act, 0.45);
      F.tx(ctx, 'bf16 checkpoints: 2 × D × B × ckpts × L', P.x + 30, P.y + 34, { size: 11.5, color: C.GREY_A, align: 'left' });

      // Right-top panel: Per-chip HBM gauge on 8,960 chips vs 96 GB wall
      F.panel(ctx, 586, 56, 350, 198, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Per-Chip HBM on 1 Full Pod (8,960 chips)' });
      const gx = 610, gy = 104, gw = 302, gh = 34;
      // 96 GB capacity rail
      F.box(ctx, gx, gy, gw, gh, '', C.GREY_D, { fillAlpha: 0.08, radius: 5 });
      const usedGb = st < 2.6 ? 2.42 : 7.10;
      const usedW = Math.max(8, gw * (usedGb / 96.0));
      drawBar(ctx, gx, gy, usedW, gh, st < 2.6 ? K.comp : K.act, 0.6);
      F.tx(ctx, `${usedGb.toFixed(2)} GB / 96 GB (${(usedGb / 96 * 100).toFixed(1)}%)`, gx + gw / 2, gy + gh / 2, {
        size: 12.5, color: C.WHITE, bold: true,
      });
      F.tx(ctx, '0 GB', gx, gy + gh + 16, { size: 11, color: C.GREY_C, align: 'left' });
      F.tx(ctx, '96 GB HBM wall', gx + gw, gy + gh + 16, { size: 11, color: K.opt, align: 'right', bold: true });

      // Mini breakdown facts inside top-right panel (inner width 326px)
      F.facts(ctx, 598, 166, 326, [
        ['4 ckpts/L (4e6 tok)', '2.42 GB/chip (2.5%)', K.comp],
        ['4 ckpts/L (4 Mi tok)', '2.53 GB/chip (2.6%)', K.comp],
        ['12 ckpts/L (4e6 tok)', '7.10 GB/chip (7.4%)', K.act],
      ], { size: 11.5, lh: 22, color: C.GREY_D });

      // Right-bottom panel: Book p. 74 slip reconciliation card (explicit +0.70 TB static)
      F.panel(ctx, 586, 268, 350, 200, {
        color: st >= 1.5 && st < 2.6 ? K.hi : C.GREY_D, titleColor: C.GREY_A,
        title: 'Book p. 74 Audit (+0.70 TB Static Weights+Adam)',
        titleSize: 12,
      });
      F.facts(ctx, 598, 304, 326, [
        ['3 ckpt + 0.7 TB', '16.43 TB (171 ch)', K.comm],
        ['4 ckpt + 0.7 TB', '21.67 TB (226 ch)', K.comp],
        ['44 d × 8960 / 225', '1,752 d (4.80 yr)', K.comp],
        ['44 d × 8960 / 171', '2,305 d (6.31 yr)', K.comm],
        ['fp32 master (+4B)', '+282 GB (+31 MB/ch)', C.GREY_A],
      ], { size: 11.5, lh: 27, color: C.GREY_D });
    }, { st: 0 });

    s.step('With 4 checkpoints per layer at B = 4M tokens, activation memory reaches 20.97 TB, 30× larger than bf16 weights (140 GB) plus fp32 Adam states (560 GB).', t => {
      t.set(L, { st: 0 });
    });
    s.step('Total HBM is 21.67 TB (book rounds to 21.6 TB), requiring at least 21.6 TB / 96 GB = 225 TPU v5p chips just to fit without microbatching.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Cutting checkpoints from 4 to 1 per layer drops minimum cluster size from 226 chips to 62 chips.');
    });
    s.step('Book p. 74 mixes a 3-checkpoint draft (15.73 TB, 171 chips, 6.31 years) with a 4-checkpoint edit (20.97 TB, 225 chips, 1,752 days = 4.80 years).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Checking every intermediate number catches the stale /171 denominator and 6.5-year label immediately.');
    });
    s.step('Spread across a full 8,960-chip pod, 21.67 TB shrinks to 2.42 GB per chip (2.5% of HBM); even 12 checkpoints/layer uses only 7.10 GB (7.4%).', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'At pod scale, HBM capacity is abundant; ICI bandwidth is the real constraint.');
    });
    s.step('Adding an optional fp32 master weight copy (+4 bytes/param = +282 GB) adds just 31 MB per chip on an 8,960-chip pod.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Because memory is nearly free at 8,960 chips, sharding choices are governed purely by ICI rooflines.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 5: Why Pure DP & 3D FSDP Hit the Wall on 8,960 Chips (Sec 6.3)
  // =========================================================================
  (function sceneFsdpLimits() {
    const s = new Scene('#s-fsdp-limits');
    F.title(s, 'Section 6.3: Why Pure DP Caps at 1,024 Chips and 3D FSDP Is ICI-Bound');
    const n = F.note(s, 'Batch-only DP leaves 88.6% of the pod idle; adding sequence sharding still lands below the 850-token ICI ridge.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: 3D TPU pod view (scaled 4x3x2 visual proxy of 16x20x28 = 8,960 chips)
      F.panel(ctx, 24, 58, 376, 412, {
        color: C.GREY_D, titleColor: C.GREY_A,
        title: st < 0.5 ? 'Attempt 1: Batch-Only DP (1,024 / 8,960 active)'
          : st < 3.5 ? 'Attempt 2: 3D FSDP + Context Parallel (8,960 active)'
          : 'Same 3D FSDP at B = 16M: 1,872 tokens per chip',
        titleSize: 12.5,
      });

      const showAll = st >= 0.5, big = st >= 3.5;
      F.torusMesh(ctx, {
        x: 106, y: 158, nx: 4, ny: 3, nz: 2,
        dx: 56, dy: 56, dzx: 32, dzy: -22,
        chipW: 36, chipH: 25,
        wrapX: showAll, wrapY: showAll, wrapZ: showAll,
        axisLabels: ['X', 'Y', 'Z'],
        chipColor: (ix, iy, iz) => {
          if (!showAll) return (ix === 0 && iy === 0) ? K.axisX : C.GREY_D;
          return big ? K.comp : st >= 1.5 ? K.comm : K.axisX;
        },
        chipLabel: (ix, iy, iz, id) => (!showAll ? (ix === 0 && iy === 0 ? 'seq' : 'idle') : big ? '1.9k' : '468t'),
        chipSize: 10.5,
      });

      // Bottom-left facts inside mesh panel (inner width 324px)
      F.facts(ctx, 38, 344, 348, [
        ['Global batch B', big ? '16,777,216 (2048 × 8K)' : '4,194,304 (1024 × 4K)', K.act],
        ['Batch-only DP cap', big ? '2,048 chips (22.9%)' : '1,024 chips (11.4%)', K.comm],
        ['3D FSDP per-chip', big ? '1,872.5 tokens / chip' : '468.1 tokens / chip', K.axisX],
        ['3-axis ICI floor', '2550 / 3 = 850 tok', K.axisY],
      ], { size: 11.5, lh: 23, color: C.GREY_D });

      // Right panel: TPU v5p 3-axis FSDP Roofline (yr >= 3.5x peak 4.59e14 -> 3e15)
      F.panel(ctx, 416, 58, 520, 412, { color: C.GREY_D, titleColor: C.GREY_A, title: 'TPU v5p ICI Roofline (Per-Chip Batch B / N vs Throughput)' });
      const C_v5p = 4.59e14;
      const W_3d = 3 * 1.8e11; // effective 3-axis FSDP bandwidth -> ridge 850
      const W_1d = 1.8e11;     // 1-axis FSDP bandwidth -> ridge 2550

      const pts = [];
      if (st >= 1.02) {
        pts.push({
          I: 468.11,
          color: K.comm,
          label: '3D FSDP (468.1)',
          dx: -12, dy: -46, align: 'right',
          u: G(p, 2),
        });
      }
      if (st >= 3.2) {
        pts.push({
          I: 1872.5,
          color: K.comp,
          label: '16M batch (1,872)',
          dx: 0, dy: -34, align: 'center',
          u: R(p, 3.2, 4.0),
        });
      }

      const rf = F.roofline(ctx, {
        x: 492, y: 106, w: 416, h: 274,
        xr: [50, 1e4], yr: [1e13, 3e15],
        xt: [100, 468, 850, 2550, 1e4],
        yt: [1e13, 1e14, 4.59e14, 1e15],
        fx: v => (v === 468 ? '468' : v === 850 ? '850' : v === 2550 ? '2550' : v >= 1000 ? `${v / 1000}k` : String(v)),
        fy: v => (Math.abs(v - 4.59e14) < 1e12 ? '459T' : v === 1e15 ? '1P' : v === 1e14 ? '100T' : '10T'),
        xlab: 'Per-chip batch B / N (tokens / chip)',
        ylab: 'Achievable FLOPs / s',
        ylabDx: 48,
        leftLabel: 'ICI-bound',
        rightLabel: 'Compute-bound',
        curves: [
          {
            bw: W_3d, peak: C_v5p, color: K.comp,
            label: '3-axis ICI', labelI: 6600,
            ridgeLabel: ' ', ridgeColor: K.axisY,
          },
          {
            bw: W_1d, peak: C_v5p, color: C.GREY_B, dash: [5, 4],
            label: ' ', ridgeLabel: ' ', ridgeColor: C.GREY_C,
            u: G(p, 1),
          },
        ],
        points: pts,
      });

      // Custom well-spaced ridge labels: 850 below roof right of drop-line, 16M well above roof
      F.tx(ctx, '850', rf.P.X(850) + 8, rf.P.Y(C_v5p) + 16, { size: 11.5, color: K.axisY, align: 'left', bold: true });
      if (st >= 0.8) {
        F.tx(ctx, '1-axis ridge: 2550', rf.P.X(2550) + 8, rf.P.Y(C_v5p) + 48, { size: 11, color: C.GREY_B, align: 'left' });
      }
      if (st >= 2.5) {
        F.fade(ctx, G(p, 3), () => {
          F.box(ctx, 492, 424, 416, 32, big ? '3D FSDP (1,872 tok/chip): T_{comms} / T_{math} = 0.45 (compute-bound)'
            : '3D FSDP (468.1 tok/chip): T_{comms} / T_{math} = 1.82 (MFU 40% -> 22.0%)', big ? K.comp : K.comm, {
            fillAlpha: 0.2, size: 11.5, bold: true,
          });
        });
      }
    }, { st: 0 });

    s.step('LLaMA 3 begins at 4M tokens with 4K sequences (1,024 sequences total), capping pure data parallelism at 1,024 chips and leaving 88.6% of the pod idle.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Relaxing batch-only sharding to shard both batch and sequence across all 3 torus axes puts 4,194,304 / 8,960 = 468.1 tokens on every chip.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'A 3D TPU v5p torus triples FSDP bandwidth, lowering the ICI ridge from 2,550 to 850 tokens/chip.');
    });
    s.step('Plotting 468.1 tokens/chip on the 3-axis TPU v5p roofline lands deeply in the red ICI bandwidth-bound region below 850.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'At 468.1 < 850, weight AllGather and gradient ReduceScatter take 1.82× longer than the MXU math.');
    });
    s.step('That 1.82× communication slowdown slashes effective MFU from 40% to 22.0%, stretching the 44.3-day run to 80.5 days.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Pure 3D FSDP cannot saturate an 8,960-chip pod at a 4M-token batch size.');
    });
    s.step('A larger global batch makes pure 3D FSDP compute-bound: 8M tokens (936 tokens/chip) just clears 850, and 16M (1,872) clears it with room. At 4M tokens we must mix FSDP with Tensor Parallelism.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Next: combine 2-axis FSDP with 1-axis Tensor Parallelism to cut the critical batch from 850 to 453.6.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 6: Mixed FSDP + TP Quadratic Curve, Feasible Window & Factorizations
  // =========================================================================
  (function sceneMixedQuadratic() {
    const s = new Scene('#s-mixed-quadratic');
    F.title(s, 'Mixed FSDP (X, 2 axes) + TP (Y, 1 axis): Balancing Two ICI Collectives');
    const n = F.note(s, 'Mixed FSDP + TP lowers the critical per-chip batch from 850 to 453.6, opening a compute-bound window around X = 1,619.');

    const uCurve = (D.sharding && D.sharding.u_curve) || [];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left plot: T_comms / T_math vs FSDP degree X (log-X, linear-Y)
      F.panel(ctx, 24, 56, 588, 412, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Communication-to-Compute Ratio T_{comms} / T_{math} on 8,960 Chips (B = 4 Mi)' });
      const P = F.axes({
        x: 84, y: 102, w: 504, h: 300,
        xr: [280, 4480], yr: [0, 3.0],
        xt: [280, 560, 1120, 1619, 2240, 4480],
        yt: [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        fx: v => String(v),
        fy: v => v.toFixed(1),
        xlab: 'FSDP degree X (with Y = 8,960 / X tensor-parallel)',
        ylab: 'T_{comms} / T_{math}',
        ylabDx: 42,
        logx: true, xgrid: true,
      });

      // Shaded compute-bound zone (y <= 1.0) and feasible window [1355, 1935]
      ctx.save();
      ctx.fillStyle = K.comp; ctx.globalAlpha = 0.08;
      ctx.fillRect(P.x, P.Y(1.0), P.w, P.Y(0) - P.Y(1.0));
      if (st >= 1.5) {
        ctx.fillStyle = K.hi; ctx.globalAlpha = 0.14 * G(p, 2);
        const xL = P.X(1355.0), xH = P.X(1934.7);
        ctx.fillRect(xL, P.y, xH - xL, P.h);
      }
      ctx.restore();

      P.draw(ctx);

      // Compute-bound horizontal line at ratio = 1.0 (label on empty left side)
      F.seg(ctx, P.x, P.Y(1.0), P.x + P.w, P.Y(1.0), K.comp, { width: 1.8, dash: [5, 4] });
      F.tx(ctx, 'Compute-bound (≤ 1.0)', P.x + 8, P.Y(1.0) + 18, { size: 11.5, color: K.comp, align: 'left', bold: true });

      if (uCurve.length > 1) {
        const ptsFsdp = uCurve.map(r => [r.X, Math.min(3.0, r.r_fsdp)]);
        const ptsTp = uCurve.map(r => [r.X, Math.min(3.0, r.r_tp)]);
        const ptsSum = uCurve.map(r => [r.X, Math.min(3.0, r.r_sum)]);

        F.polyline(ctx, P, ptsFsdp, K.axisX, { width: 2.0, dash: [4, 3] });
        F.polyline(ctx, P, ptsTp, K.axisY, { width: 2.0, dash: [4, 3] });
        F.polyline(ctx, P, ptsSum, K.comm, { width: 3.0 });

        F.tx(ctx, 'TP comms ∝ Y = N / X', P.X(340), P.Y(2.68), { size: 11.5, color: K.axisY, align: 'left', bold: true });
        F.tx(ctx, 'FSDP comms ∝ X', P.X(4300), P.Y(1.62), { size: 11.5, color: K.axisX, align: 'right', bold: true });
        F.tx(ctx, 'Additive sum T_{fsdp} + T_{tp}', P.X(520), P.Y(1.94), { size: 12, color: K.comm, align: 'left', bold: true });
      }

      // Optimal continuous minimum X_opt = 1619 (ratio = 0.984) below curve, 100px right of Compute-bound
      if (st >= 1.5) {
        F.fade(ctx, G(p, 2), () => {
          const xo = P.X(1619.1), yo = P.Y(0.9844);
          F.dot(ctx, xo, yo, K.hi, 6);
          F.tx(ctx, 'X_{opt} = 1,619 (0.984)', xo, yo + 20, { size: 11.5, color: K.hi, bold: true });
          F.tx(ctx, '[1,355 .. 1,935]', xo, P.y + 16, { size: 11, color: K.hi, bold: true });
        });
      }

      // Discrete candidate markers placed inside wide-open U-cup interior with vertical leaders
      if (st >= 2.5) {
        F.fade(ctx, G(p, 3), () => {
          const x4 = P.X(2240), y4 = P.Y(1.0367);
          const x8 = P.X(1120), y8 = P.Y(1.0520);
          F.dot(ctx, x4, y4, K.ici, 5.5);
          F.seg(ctx, x4, y4 - 6, x4, 222, K.ici, { width: 1.2, dash: [3, 2] });
          F.tx(ctx, '(2240, 4): 1.037', x4, 212, { size: 11, color: K.ici, align: 'center', bold: true });
          F.dot(ctx, x8, y8, K.weight, 5.5);
          F.seg(ctx, x8, y8 - 6, x8, 266, K.weight, { width: 1.2, dash: [3, 2] });
          F.tx(ctx, '(1120, 8): 1.052', x8, 256, { size: 11, color: K.weight, align: 'center', bold: true });
        });
      }

      // Axis-overlapped markers (max instead of sum) clearly separated below X_opt
      if (st >= 3.4) {
        F.fade(ctx, R(p, 3.4, 4.0), () => {
          const x4 = P.X(2240), y4o = P.Y(0.6809);
          const x8 = P.X(1120), y8o = P.Y(0.7115);
          F.dot(ctx, x4, y4o, K.comp, 6);
          F.tx(ctx, 'overlapped: 0.681', x4 + 8, y4o + 18, { size: 11, color: K.comp, align: 'left', bold: true });
          F.dot(ctx, x8, y8o, K.comp, 6);
          F.tx(ctx, 'overlapped: 0.711', x8 - 8, y8o + 18, { size: 11, color: K.comp, align: 'right', bold: true });
        });
      }

      // Right-top card: Discriminant & quadratic formula
      F.panel(ctx, 628, 56, 308, 174, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Discriminant & Roots (Sec 6.3)' });
      F.facts(ctx, 640, 92, 284, [
        ['b_{crit} = 2·2550²/F', '453.6 tok/chip', K.axisY],
        ['Actual B / 8960', '468.1 (+3.2%)', K.comp],
        ['X_{opt} = √(2BN/F)', '1,619 (Y=5.53)', K.hi],
        ['Book X_{+} (4.19M)', '1643+284 = 1927', K.ici],
      ], { size: 11.5, lh: 27, color: C.GREY_D });

      // Right-bottom card: Discrete factorization comparison (inner width 284px)
      F.facts(ctx, 628, 246, 308, [
        ['8192: (2048, 4)', '0.978 (compute)', K.comp],
        ['8960: (1792, 5)', '0.989 (5∤K=8)', K.axisY],
        ['8960: (2240, 4)', '1.037 / 0.681 ovl', K.ici],
        ['8960: (1120, 8)', '1.052 / 0.711 ovl', K.weight],
        ['8960: 3D FSDP', '1.816 (comms)', K.comm],
      ], { title: 'Discrete Pod Factorizations', size: 11.5, lh: 31, color: C.GREY_D });
    }, { st: 0 });

    s.step('Splitting the 3D torus into 2 FSDP axes (X) and 1 TP axis (Y = N/X) trades rising FSDP cost against falling TP cost, forming a U-shaped curve.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Because 468.1 tokens/chip exceeds the mixed discriminant floor 2 × 2550² / 28,672 = 453.6, the red sum dips below 1.0.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'The quadratic discriminant is positive, proving a compute-bound (X, Y) split exists.');
    });
    s.step('The compute-bound window spans <i>X</i> &isin; [1,355, 1,935] with minimum ratio 0.984 at <i>X</i><sub>opt</sub> = 1,619 (<i>Y</i> = 5.53); book p. 75 evaluates the upper root <i>X</i><sub>+</sub> = 1,927.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Notice that book p. 75 rounds 1,927 up to 2,048 × 4 = 8,192 chips, a clean power-of-two sub-pod.');
    });
    s.step('On an exact 8,192-chip slice, (2048, 4) hits 0.978 < 1; on all 8,960 chips, clean powers of two (2240, 4) and (1120, 8) sit at 1.037 and 1.052 additively.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Factoring 8,960 = 16 × 20 × 28 avoids awkward Y = 5 or Y = 7 splits that do not divide K = 8 KV heads.');
    });
    s.step('Because FSDP runs on two torus axes while TP runs on the orthogonal third axis, overlapping both drops the ratio to 0.681 or 0.711 (strictly compute-bound).', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Orthogonal torus axes turn borderline additive ratios into comfortable compute-bound execution.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 7: Code-Mapped 2D (FSDP, TP) SwiGLU + GQA Step on 3D Torus (Sec 6.3)
  // =========================================================================
  (function sceneTorus3dMapping() {
    const s = new Scene('#s-torus-3d-mapping', {
      code: {
        title: '2D (FSDP=X, TP=Y) LLaMA 3 Block',
        lang: 'py',
        lines: [
          ['1', 'wq = all_gather(wq_l, "X", axis=0)   # [D, N/Y, H]'],
          ['2', 'wk = all_gather(wk_l, "X", axis=0)   # [D, K/Y, H]'],
          ['3', 'attn_p = gqa_local(h, wq, wk, wv, wo)# {U_Y}'],
          ['4', 'r1 = x_l + psum(attn_p, "Y")         # TP AllReduce'],
          ['5', 'wg, wu = all_gather((wg_l, wu_l),"X")# [D, F/Y]'],
          ['6', 'ff = silu(h2 @ wg) * (h2 @ wu)       # [B/X,T,F/Y]'],
          ['7', 'out = r1 + psum(ff @ wd, "Y")        # TP AllReduce'],
        ],
        vars: {
          wq: K.weight, wk: K.axisX, attn_p: K.hi, r1: K.act,
          wg: K.weight, wu: K.weight, ff: K.comp, out: K.comp,
        },
      },
    });

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Top-left: 3D mesh mapping (X=DP+SP across 2 axes, Y=TP across 1 axis)
      F.panel(ctx, 20, 48, 356, 240, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Mesh Mapping: X = (DP × SP) on 2 Axes, Y = TP on 1 Axis', titleSize: 12 });
      const activeLinks = [];
      if (st < 0.5 || (st >= 1.5 && st < 2.5)) {
        // Highlight FSDP axis X links
        for (let iy = 0; iy < 2; iy++) {
          activeLinks.push({ a: [0, iy, 0], b: [1, iy, 0], color: K.axisX, width: 3 });
          activeLinks.push({ a: [1, iy, 0], b: [2, iy, 0], color: K.axisX, width: 3 });
          activeLinks.push({ a: [2, iy, 0], b: [3, iy, 0], color: K.axisX, width: 3 });
        }
      } else {
        // Highlight TP axis Y links
        for (let ix = 0; ix < 4; ix++) {
          activeLinks.push({ a: [ix, 0, 0], b: [ix, 1, 0], color: K.axisY, width: 3.2, arrow: true });
        }
      }
      const tm = F.torusMesh(ctx, {
        x: 106, y: 128, nx: 4, ny: 2, nz: 2,
        dx: 52, dy: 62, dzx: 28, dzy: -20,
        chipW: 36, chipH: 25,
        wrapX: true, wrapY: false, wrapZ: false,
        axisLabels: ['X', 'Y', ''],
        activeLinks,
        chipColor: (ix, iy) => (iy === 0 ? K.axisX : K.axisY),
        chipLabel: (ix, iy) => `x${ix}y${iy}`,
        chipSize: 10.5,
      });
      // Custom SP (depth) axis arrow + label well clear of chip x3y0
      const [z0x, z0y] = tm.pos(3, 0, 0), [z1x, z1y] = tm.pos(3, 0, 1);
      F.vec(ctx, z0x + 26, z0y + 6, z1x + 26, z1y + 6, K.axisZ, { width: 2, head: 7 });
      F.tx(ctx, 'SP (2)', z1x + 48, z1y + 4, { size: 12, color: K.axisZ, align: 'center', bold: true });

      // Top-right: Active sharded tensor contraction grid
      F.panel(ctx, 392, 48, 548, 240, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Active Sharded Tensor Shapes on 2D Mesh (X=4, Y=2 Verification)' });
      if (st < 0.5) {
        F.shardedMatmul(ctx, {
          A: { x: 422, y: 112, w: 100, h: 92, rows: 4, cols: 1, name: 'H[B_{X}, D]', localShape: '[B/X, D]', cellText: r => `b${r}`, cellColor: () => K.act },
          B: { x: 564, y: 112, w: 104, h: 92, rows: 1, cols: 2, name: 'W_{Q}[D, N_{Y}H]', localShape: 'AG(X) -> [D,N/Y,H]', cellText: (_, c) => `h${c}`, cellColor: () => K.weight },
          C: { x: 724, y: 112, w: 112, h: 92, rows: 4, cols: 2, name: 'Q[B_{X}, N_{Y}, H]', localShape: 'local heads', cellText: (r, c) => `${r},${c}`, cellColor: (_, c) => (c === 0 ? K.axisX : K.axisY) },
          opLabel: '·',
        });
      } else if (st < 1.5) {
        F.shardedMatmul(ctx, {
          A: { x: 416, y: 112, w: 96, h: 92, rows: 4, cols: 2, name: 'Ctx[B_{X}, N_{Y}H]', localShape: 'local heads', cellText: (r, c) => `${r},${c}`, cellColor: () => K.act, contractSide: 'right' },
          B: { x: 544, y: 112, w: 90, h: 92, rows: 2, cols: 1, name: 'W_{O}[N_{Y}H, D]', localShape: 'AG(X)', cellText: r => `y${r}`, cellColor: () => K.weight, contractSide: 'top' },
          C: { x: 670, y: 112, w: 86, h: 92, rows: 4, cols: 1, name: 'Out {U_{Y}}', nameColor: K.hi, localShape: 'partial', cellText: r => `p${r}`, cellColor: () => K.hi },
          collective: { label: 'psum(Y)', sub: 'AllReduce', color: K.axisY, u: 1 },
          Cout: { x: 840, y: 112, w: 86, h: 92, rows: 4, cols: 1, name: 'r_{1}[B_{X}, D]', localShape: 'reduced', cellText: r => `b${r}`, cellColor: () => K.comp },
          opLabel: '·',
        });
      } else if (st < 2.5) {
        F.shardedMatmul(ctx, {
          A: { x: 422, y: 112, w: 100, h: 92, rows: 4, cols: 1, name: 'H_{2}[B_{X}, D]', localShape: '[B/X, D]', cellText: r => `b${r}`, cellColor: () => K.act },
          B: { x: 564, y: 112, w: 108, h: 92, rows: 1, cols: 2, name: 'W_{gate,up}[D, F_{Y}]', localShape: 'AG(X) -> [D,F/Y]', cellText: (_, c) => `f${c}`, cellColor: () => K.weight },
          C: { x: 726, y: 112, w: 118, h: 92, rows: 4, cols: 2, name: 'FF[B_{X}, F_{Y}]', localShape: 'SiLU ⊙ Up', cellText: (r, c) => `${r},${c}`, cellColor: () => K.comp },
          opLabel: '·',
        });
      } else {
        F.shardedMatmul(ctx, {
          A: { x: 416, y: 112, w: 96, h: 92, rows: 4, cols: 2, name: 'FF[B_{X}, F_{Y}]', localShape: '[B/X, F/Y]', cellText: (r, c) => `${r},${c}`, cellColor: () => K.comp, contractSide: 'right' },
          B: { x: 544, y: 112, w: 90, h: 92, rows: 2, cols: 1, name: 'W_{down}[F_{Y}, D]', localShape: 'AG(X)', cellText: r => `y${r}`, cellColor: () => K.weight, contractSide: 'top' },
          C: { x: 670, y: 112, w: 86, h: 92, rows: 4, cols: 1, name: 'Out {U_{Y}}', nameColor: K.hi, localShape: 'partial', cellText: r => `p${r}`, cellColor: () => K.hi },
          collective: { label: 'psum(Y)', sub: 'AllReduce', color: K.axisY, u: 1 },
          Cout: { x: 840, y: 112, w: 86, h: 92, rows: 4, cols: 1, name: 'Out[B_{X}, D]', localShape: 'exact match', cellText: r => `b${r}`, cellColor: () => K.comp },
          opLabel: '·',
        });
      }

      // Bottom strip: JAX 8-device verification readout (real Apple M3 Max numbers from window.CH06)
      const jb = D.jax_block || { loss_rel_err: 7.08e-8, max_grad_rel_err: 5.42e-7 };
      F.facts(ctx, 20, 304, 920, [
        ['Local 8-CPU JAX (4×2)', `loss err ${jb.loss_rel_err.toExponential(2)} | max grad err ${jb.max_grad_rel_err.toExponential(2)}`, K.comp],
        ['Pod mapping (8,192 / 8,960)', '1024 DP × 2 SP (= 2048 FSDP, 2 axes) × 4 TP (1 axis, Y | K=8)', K.axisX],
      ], { title: 'Verified 2D Sharding Parity (Apple M3 Max, 8 Virtual XLA CPU Devices)', size: 11.5, lh: 26, color: C.GREY_D });
    }, { st: 0 });

    s.step('Attention projections shard weights across both X and Y: FSDP AllGather along X reconstructs D while heads N/Y and K/Y stay partitioned along Y.',
      { hl: ['1', '2'], tok: ['wq', 'wk'], watch: { active_axis: 'X (FSDP)', wq_shape: '[D, N/Y, H]', wk_shape: '[D, K/Y, H]' }, trace: 'Each TP rank owns <code>64/Y</code> Q and <code>8/Y</code> KV heads (Y | 8).' },
      t => { t.set(L, { st: 0 }); });
    s.step('GQA attention executes completely locally per head shard, then <i>W</i><sub>O</sub> contracts the sharded head axis and runs a single TP AllReduce (<code>psum_Y</code>).',
      { hl: ['3', '4'], tok: ['attn_p', 'r1'], watch: { active_axis: 'Y (TP)', collective: 'psum_Y', residual: '[B/X, T, D]' }, trace: 'Only <code>attn_p</code> crosses Y; Q, K, V scores stay local.' },
      t => { t.to(L, { st: 1 }, { dur: 0.7 }); });
    s.step('In the SwiGLU MLP, <i>W</i><sub>gate</sub> and <i>W</i><sub>up</sub> gather <i>D</i> along <i>X</i> while keeping <i>F</i> = 28,672 sharded along <i>Y</i>; SiLU and gating stay local.',
      { hl: ['5', '6'], tok: ['wg', 'wu', 'ff'], watch: { active_axis: 'X (FSDP)', ff_shape: '[B/X, T, F/Y]', F_local: '28672 / Y' }, trace: '<code>silu(h2 @ wg) * (h2 @ wu)</code> needs zero comms.' },
      t => { t.to(L, { st: 2 }, { dur: 0.7 }); });
    s.step('<i>W</i><sub>down</sub> contracts the sharded <i>F</i><sub>Y</sub> axis and sums partials across <i>Y</i>, completing the layer with two TP collectives and zero parameter duplication.',
      { hl: ['7'], tok: ['ff', 'out'], watch: { active_axis: 'Y (TP)', collective: 'psum_Y', dup_params: '0%' }, trace: 'Scales from 8 CPUs to 8,960 TPU v5p chips.' },
      t => { t.to(L, { st: 3 }, { dur: 0.7 }); });
    s.step('Running this exact 2D shard_map block on 8 virtual XLA CPU devices matches unsharded jax.value_and_grad to 7.08e-8 (loss) and 5.42e-7 (all 8 gradients).',
      { hl: ['1', '4', '6', '7'], tok: ['wq', 'r1', 'ff', 'out'], watch: { loss_err: '7.08e-8', grad_err: '5.42e-7', status: 'PASS' }, trace: 'All 8 gradients match within 5 &times; fp32 eps.' },
      t => { t.to(L, { st: 4 }, { dur: 0.7 }); });
    s.done();
  })();

  // =========================================================================
  // SCENE 8: TPU v5p Slice Sweep (256 to 8,960 Chips) Across 4M, 8M, 16M Batch
  // =========================================================================
  (function sceneSliceSweep() {
    const s = new Scene('#s-slice-sweep');
    F.title(s, 'TPU v5p Slice Sweep (256 to 8,960 Chips): MFU Across 4M, 8M, and 16M Batches');
    const n = F.note(s, 'Pure 3D FSDP collapses past 4,096 chips at B = 4M; Mixed FSDP + TP or ramping B to 8M/16M restores 40% MFU.');

    const sw = (D.slice_sweep && D.slice_sweep.sweep) || { '4M': [], '8M': [], '16M': [] };
    const slices = [256, 512, 1024, 2048, 4096, 8192, 8960];

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left plot: Effective MFU (%) vs TPU v5p slice size (256..8960)
      F.panel(ctx, 24, 56, 560, 412, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Effective MFU (%) vs TPU v5p Slice Size (40% Nominal Peak)' });
      const P = F.axes({
        x: 84, y: 102, w: 476, h: 300,
        xr: [200, 11000], yr: [0, 48],
        xt: [256, 512, 1024, 2048, 4096, 8960],
        yt: [0, 10, 20, 30, 40],
        fx: v => (v >= 1000 ? `${(v / 1000).toFixed(v === 8960 ? 1 : 0)}k` : String(v)),
        fy: v => `${v}%`,
        xlab: 'TPU v5p slice size N (chips, log scale)',
        ylab: 'Effective MFU (%)',
        ylabDx: 42,
        logx: true, xgrid: true,
      });
      P.draw(ctx);

      F.seg(ctx, P.x, P.Y(40), P.x + P.w, P.Y(40), C.GREY_B, { width: 1.4, dash: [4, 4] });
      F.tx(ctx, '40% nominal compute ceiling', P.x + 8, P.Y(40) - 10, { size: 11, color: C.GREY_B, align: 'left' });

      const r4 = sw['4M'] || [];
      const r8 = sw['8M'] || [];
      const r16 = sw['16M'] || [];

      if (r4.length > 1) {
        // Pure 3D FSDP at 4M (red collapse past 4096)
        const ptsFsdp4 = r4.map(r => [r.n_chips, r.fsdp_mfu * 100]);
        F.polyline(ctx, P, ptsFsdp4, K.comm, { width: 2.8, dots: true, r: 4 });
        F.tx(ctx, '22.0%', P.X(8960) - 6, P.Y(22.0) + 18, { size: 11.5, color: K.comm, align: 'right', bold: true });

        // Best Mixed FSDP+TP at 4M (green)
        if (st >= 0.8) {
          const ptsMix4 = r4.map(r => [r.n_chips, r.best_mfu * 100]);
          F.polyline(ctx, P, ptsMix4, K.comp, { width: 2.8, dots: true, r: 4, u: G(p, 1) });
          if (st >= 0.9) {
            F.tx(ctx, '38.6% (40% ovl)', P.X(8960) - 6, P.Y(38.6) - 24, { size: 11, color: K.comp, align: 'right', bold: true });
          }
        }

        // Pure 3D FSDP at 8M (blue dashed)
        if (st >= 1.8 && r8.length > 1) {
          const ptsFsdp8 = r8.map(r => [r.n_chips, r.fsdp_mfu * 100]);
          F.polyline(ctx, P, ptsFsdp8, K.act, { width: 2.2, dash: [5, 3], dots: true, r: 3.5, u: G(p, 2) });
        }

        // 16M batch stays at 40% everywhere with pure 3D FSDP (teal)
        if (st >= 2.8 && r16.length > 1) {
          const ptsFsdp16 = r16.map(r => [r.n_chips, r.fsdp_mfu * 100]);
          F.polyline(ctx, P, ptsFsdp16, K.axisX, { width: 2.4, u: G(p, 3) });
        }

        // Clean non-overlapping legend box in empty lower-left quadrant (y < 20%)
        const lx = P.x + 12, ly = P.Y(18.5);
        F.panel(ctx, lx, ly, 296, 98, { color: C.GREY_D, fill: C.BG, fillAlpha: 0.88, radius: 6 });
        F.seg(ctx, lx + 12, ly + 18, lx + 34, ly + 18, K.comm, { width: 2.8 });
        F.tx(ctx, 'Pure 3D FSDP @ 4 Mi (22.0% on 1 pod)', lx + 42, ly + 18, { size: 11, color: K.comm, align: 'left', bold: true });
        if (st >= 0.8) {
          F.seg(ctx, lx + 12, ly + 40, lx + 34, ly + 40, K.comp, { width: 2.8 });
          F.tx(ctx, 'Mixed FSDP+TP @ 4 Mi (38.6% / 40% ovl)', lx + 42, ly + 40, { size: 11, color: K.comp, align: 'left', bold: true });
        }
        if (st >= 1.8) {
          F.seg(ctx, lx + 12, ly + 62, lx + 34, ly + 62, K.act, { width: 2.2, dash: [5, 3] });
          F.tx(ctx, 'Pure 3D FSDP @ 8 Mi (40.0% all slices)', lx + 42, ly + 62, { size: 11, color: K.act, align: 'left', bold: true });
        }
        if (st >= 2.8) {
          F.seg(ctx, lx + 12, ly + 84, lx + 34, ly + 84, K.axisX, { width: 2.4 });
          F.tx(ctx, 'Pure 3D FSDP @ 16 Mi (0.45× ratio)', lx + 42, ly + 84, { size: 11, color: K.axisX, align: 'left', bold: true });
        }
      }

      // Right panel: Step-time & HBM summary table across slices (B = 4M)
      const rowsCard = r4.map(r => [
        `${r.n_chips} (${r.best_X}×${r.best_Y})`,
        `${r.hbm_gb.toFixed(1)} GB | ${r.best_days.toFixed(0)} d`,
        r.n_chips === 256 ? K.opt : (r.n_chips >= 8192 ? K.hi : C.WHITE),
      ]);
      F.facts(ctx, 600, 56, 336, rowsCard, {
        title: 'B = 4 Mi Slice Summary (HBM | 15T Days)', size: 11.5, lh: 27, color: C.GREY_D,
      });

      // Bottom-right insight panel: LLaMA 3 batch ramp schedule
      F.panel(ctx, 600, 300, 336, 168, { color: st >= 3.2 ? K.axisX : C.GREY_D, titleColor: C.GREY_A, title: 'LLaMA 3 Pretraining Batch Ramp' });
      F.facts(ctx, 612, 336, 312, [
        ['Phase 1 (0 -> 252M)', '4M tok (4K seq)', K.comm],
        ['Phase 2 (to 2.87T)', '8M tok (8K seq)', K.act],
        ['Phase 3 (to 15T)', '16M tok (8K seq)', K.comp],
        ['256-chip HBM @ 4M', '88.7 / 96 GB (tight)', K.opt],
      ], { size: 11.5, lh: 27, color: C.GREY_D });
    }, { st: 0 });

    s.step('At B = 4M tokens, pure 3D FSDP holds 40% MFU from 256 through 4,096 chips, then collapses to 24.1% on 8,192 chips and 22.0% on 8,960 chips.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Adding 4-way Tensor Parallelism restores 40.0% MFU on 8,192 chips (2048 × 4) and 38.6% to 40.0% on a full 8,960-chip pod (2240 × 4).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Every slice from 256 to 8,960 chips fits in 96 GB HBM; 256 chips sits near the wall at 88.7 GB.');
    });
    s.step('Doubling the batch to 8M tokens raises per-chip batch on 8,960 chips to 936.2 > 850, making even pure 3D FSDP compute-bound across a full pod.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'At 8M tokens, per-chip batch clears the 850-token 3-axis FSDP ridge with 10% headroom.');
    });
    s.step('At 16M tokens (Phase 3 of LLaMA 3 pretraining), pure 3D FSDP runs at 0.45× communication ratio on 1 pod and can even scale across multiple pods.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'At 16M tokens the ICI collectives take under half of the compute time, so one pod has room to spare.');
    });
    s.step('Strong scaling at fixed 4M batch therefore requires 2D (FSDP + TP) on 1 pod, and an additional parallelism axis when pushing beyond 1 pod.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Next: test your roofline intuition on 4-pod LLaMA 3-70B and 8-pod LLaMA 3-405B in Section 6.4.');
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 9: Visual Setup for Exercises 6.1 and 6.2 (No Spoilers)
  // =========================================================================
  (function sceneExPrompts() {
    const s = new Scene('#s-ex-prompts');
    F.title(s, 'Section 6.4 Worked Problems: Scaling Beyond One TPU v5p Pod');
    const n = F.note(s, 'Try Exercises 6.1 and 6.2 by hand before opening the folded solutions: check both ICI and DCN rooflines.');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;

      // Left panel: Exercise 6.1 setup (4 pods, LLaMA 3-70B, same 4M batch)
      F.panel(ctx, 26, 62, 440, 400, {
        color: st < 2.5 ? K.axisX : C.GREY_D,
        fill: st < 2.5 ? K.axisX : null, fillAlpha: 0.05,
        title: 'Exercise 6.1: LLaMA 3-70B on 4 TPU v5p Pods',
      });
      // Draw 4 pods connected by DCN links
      const podPos = [[90, 152], [280, 152], [90, 260], [280, 260]];
      F.seg(ctx, 198, 178, 280, 178, K.axisZ, { width: 2.4, dash: [5, 3] });
      F.seg(ctx, 198, 286, 280, 286, K.axisZ, { width: 2.4, dash: [5, 3] });
      F.seg(ctx, 134, 204, 134, 260, K.axisZ, { width: 2.4, dash: [5, 3] });
      F.seg(ctx, 324, 204, 324, 260, K.axisZ, { width: 2.4, dash: [5, 3] });
      F.tx(ctx, 'DCN fabric', 229, 232, { size: 12, color: K.axisZ, bold: true });

      podPos.forEach(([px, py], i) => {
        F.box(ctx, px, py, 108, 52, `Pod ${i}`, K.act, {
          sub: '8,960 v5p', size: 13, subSize: 11, fillAlpha: 0.22,
        });
      });

      F.facts(ctx, 42, 332, 408, [
        ['Total chips', '4 × 8,960 = 35,840', K.act],
        ['Fixed global batch', 'B = 4M tokens', K.act],
        ['Scheme (DP vs PP)?', 'Try before opening fold', K.hi],
        ['Regime & duration?', 'Check correct roofline', K.hi],
      ], { size: 11.5, lh: 26, color: C.GREY_D });

      // Right panel: Exercise 6.2 setup (8 pods, LLaMA 3.1-405B)
      F.panel(ctx, 494, 62, 440, 400, {
        color: st >= 2.5 ? K.weight : C.GREY_D,
        fill: st >= 2.5 ? K.weight : null, fillAlpha: 0.05,
        title: 'Exercise 6.2: LLaMA 3.1-405B on 8 TPU v5p Pods',
      });
      // Draw 8 pods (2 rows x 4 cols) connected over DCN
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 4; c++) {
          const px = 516 + c * 102, py = 148 + r * 92;
          if (c < 3) F.seg(ctx, px + 88, py + 24, px + 102, py + 24, K.axisZ, { width: 2, dash: [4, 3] });
          if (r === 0) F.seg(ctx, px + 44, py + 48, px + 44, py + 92, K.axisZ, { width: 2, dash: [4, 3] });
          F.box(ctx, px, py, 88, 48, `Pod ${r * 4 + c}`, K.weight, {
            sub: '8,960 v5p', size: 12, subSize: 10.5, fillAlpha: 0.22,
          });
        }
      }
      F.tx(ctx, '8-Pod DCN Cluster (71,680 TPU v5p chips)', 714, 124, { size: 12, color: K.axisZ, bold: true });

      F.facts(ctx, 510, 332, 408, [
        ['Part 1: Config table', 'L, D, F, N, K, H, V -> ?', K.hi],
        ['Part 1: Params & 15T', 'Exact sum & FLOPs -> ?', K.hi],
        ['Part 2: 8-pod scheme', 'DP / PP / FSDP / TP -> ?', K.hi],
        ['Part 2: Regime & days', 'Compare batch options', K.hi],
      ], { size: 11.5, lh: 26, color: C.GREY_D });
    }, { st: 0 });

    s.step('Exercise 6.1 scales LLaMA 3-70B from 1 pod to 4 TPU v5p pods (35,840 chips) while keeping global batch fixed at 4M tokens.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Ask first what happens to per-chip batch size if you split the batch across 4 pods with DCN data parallelism, and compare against the ICI roofline.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Hint from book p. 76: apply the communication roofline whenever T_{comms} exceeds T_{math}.');
    });
    s.step('Then ask whether changing the inter-pod axis to pipeline parallelism changes the intra-pod batch size and memory footprint.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Compare total wall-clock time under both inter-pod strategies before checking the folded solution.');
    });
    s.step('Exercise 6.2 moves up to LLaMA 3.1-405B: first tabulate its config.json dimensions, exact parameter count, step FLOPs, and 15T-token compute.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Check how a wider F changes both the maximum TP degree and the mixed FSDP + TP critical batch.');
    });
    s.step('Finally design an 8-pod (71,680-chip) parallelism scheme for LLaMA 3.1-405B and check whether the run is compute-bound or communication-bound.', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      F.say(t, n, 'Open the folded answers in Section 6.4 below to verify every equation and number.');
    });
    s.done();
  })();
})();
