/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 4 (Transformers).
 * Nine scenes, 45 steps total. Draws on the 960 x 540 logical stage using ScaleFig (assets/fig.js)
 * and verified numbers from window.CH04 (assets/ch04-data.js).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = ScaleFig;
  const K = F.K;
  const D = window.CH04 || {};

  const { lerp, clamp, W, G, R } = F;

  function drawMatrix(ctx, x, y, w, h, label, shapeStr, col, o = {}) {
    F.box(ctx, x, y, w, h, label, col, {
      fill: col, fillAlpha: o.fillAlpha ?? 0.2, radius: 6,
      size: o.size ?? 15, font: o.font || 'math', bold: true,
      sub: shapeStr, subSize: 12, subFont: 'sans', subColor: C.GREY_A,
    });
    if (o.contractSide === 'right') F.seg(ctx, x + w + 3, y + 3, x + w + 3, y + h - 3, K.comm, { width: 3.5 });
    if (o.contractSide === 'left') F.seg(ctx, x - 3, y + 3, x - 3, y + h - 3, K.comm, { width: 3.5 });
    if (o.contractSide === 'top') F.seg(ctx, x + 3, y - 3, x + w - 3, y - 3, K.comm, { width: 3.5 });
    if (o.contractSide === 'bottom') F.seg(ctx, x + 3, y + h + 3, x + w - 3, y + h + 3, K.comm, { width: 3.5 });
  }

  // =========================================================================
  // SCENE 1: Counting Dots and the 2:4:6 Forward-Backward Matmul Split (4.1)
  // =========================================================================
  (function sceneDotsBwd() {
    const s = new Scene('#s-dots-bwd', {
      code: {
        title: 'Forward + Reverse VJP (Sec 4.1.1)',
        lang: 'py',
        lines: [
          ['1', 'C = A @ B          # [N,P]@[P,M] -> 2NPM'],
          ['2', '# Backprop receives dC = dL/dC [N,M]'],
          ['3', 'dB = A.T @ dC      # [P,N]@[N,M] -> 2NPM'],
          ['4', 'dA = dC @ B.T      # [N,M]@[M,P] -> 2NPM'],
          ['5', 'train_flops = 2NPM + 4NPM  # 6NPM total'],
        ],
        vars: { A: K.act, B: K.weight, C: K.comp, dC: K.hi, dB: K.act, dA: K.comp },
      },
    });

    const L = F.layer(s, (ctx, p) => {
      // Top diagram: active matrix multiplication for current phase
      const st = p.st;
      const uFwd = clamp(1 - R(p, 1.0, 1.5)) + clamp(R(p, 3.6, 4.0)) * 0;
      const uBwdB = clamp(W(p, 2));
      const uBwdA = clamp(W(p, 3));
      const uSum = G(p, 4);

      // Left-top card: Matrix multiplication geometry
      F.panel(ctx, 28, 52, 540, 224, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Active contraction (red edge = contracting dim)' });

      if (st < 1.5) {
        // Forward pass: A[N,P] * B[P,M] -> C[N,M]
        const u = clamp(1 - (st - 0.8) * 1.4);
        F.fade(ctx, u > 0 ? 1 : 0, () => {
          drawMatrix(ctx, 56, 114, 108, 84, 'A', 'N × P', K.act, { contractSide: 'right' });
          F.tx(ctx, '·', 184, 156, { size: 24, color: K.comm, bold: true });
          drawMatrix(ctx, 204, 100, 96, 112, 'B', 'P × M', K.weight, { contractSide: 'top' });
          F.vec(ctx, 316, 156, 368, 156, C.GREY_A, { width: 2.2 });
          drawMatrix(ctx, 384, 114, 108, 84, 'C', 'N × M', K.comp);
          F.tx(ctx, 'Forward: 2 N P M FLOPs  (contract P)', 298, 246, { size: 13.5, color: K.comp, bold: true });
        });
      } else if (st < 2.5) {
        // Backward dL/dB = A^T @ dL/dC
        drawMatrix(ctx, 56, 100, 92, 112, 'A^{T}', 'P × N', K.act, { contractSide: 'right' });
        F.tx(ctx, '·', 168, 156, { size: 24, color: K.comm, bold: true });
        drawMatrix(ctx, 188, 114, 108, 84, '∂L/∂C', 'N × M', K.hi, { contractSide: 'top' });
        F.vec(ctx, 312, 156, 366, 156, K.act, { width: 2.2 });
        drawMatrix(ctx, 384, 100, 104, 112, '∂L/∂B', 'P × M', K.act);
        F.tx(ctx, 'Weight grad: 2 N P M FLOPs  (contract N)', 298, 246, { size: 13.5, color: K.act, bold: true });
      } else if (st < 3.5) {
        // Backward dL/dA = dL/dC @ B^T
        drawMatrix(ctx, 56, 114, 108, 84, '∂L/∂C', 'N × M', K.hi, { contractSide: 'right' });
        F.tx(ctx, '·', 184, 156, { size: 24, color: K.comm, bold: true });
        drawMatrix(ctx, 204, 110, 104, 92, 'B^{T}', 'M × P', K.weight, { contractSide: 'top' });
        F.vec(ctx, 322, 156, 372, 156, K.comp, { width: 2.2 });
        drawMatrix(ctx, 388, 114, 108, 84, '∂L/∂A', 'N × P', K.comp);
        F.tx(ctx, 'Activation grad: 2 N P M FLOPs  (contract M)', 298, 246, { size: 13.5, color: K.comp, bold: true });
      } else {
        // Step 4: All three contractions side by side
        F.box(ctx, 48, 104, 154, 102, '', K.ici);
        F.tx(ctx, 'Forward', 125, 126, { size: 14, color: C.WHITE, bold: true });
        F.tx(ctx, 'A · B → C', 125, 154, { size: 13, color: C.GREY_A, font: 'math' });
        F.tx(ctx, '2 N P M', 125, 180, { size: 13, color: K.ici, bold: true });

        F.box(ctx, 222, 104, 154, 102, '', K.act);
        F.tx(ctx, 'Weight Grad', 299, 126, { size: 14, color: C.WHITE, bold: true });
        F.tx(ctx, 'A^{T} · dC → dB', 299, 154, { size: 13, color: C.GREY_A, font: 'math' });
        F.tx(ctx, '2 N P M', 299, 180, { size: 13, color: K.act, bold: true });

        F.box(ctx, 396, 104, 154, 102, '', K.comp);
        F.tx(ctx, 'Input Grad', 473, 126, { size: 14, color: C.WHITE, bold: true });
        F.tx(ctx, 'dC · B^{T} → dA', 473, 154, { size: 13, color: C.GREY_A, font: 'math' });
        F.tx(ctx, '2 N P M', 473, 180, { size: 13, color: K.comp, bold: true });

        F.tx(ctx, 'Total training = 6 N P M = 6 × tokens × params (3× inference)', 298, 244, {
          size: 13.5, color: K.hi, bold: true,
        });
      }

      // Right-top card: Cubic O(N^3) vs Quadratic O(N^2) scaling
      F.panel(ctx, 588, 52, 344, 224, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Why matmuls scale: O(N^{3}) vs O(N^{2})' });
      const P = F.axes({
        x: 646, y: 92, w: 264, h: 140,
        xr: [64, 4096], yr: [10, 2000],
        xt: [64, 256, 1024, 4096], yt: [20, 240, 1500],
        fx: v => (v >= 1024 ? `${v / 1024}k` : String(v)),
        fy: v => String(v),
        xlab: 'Square matrix size N', ylab: 'FLOPs/B', ylabDx: 40,
        logx: true, logy: true,
      });
      P.draw(ctx);
      // Horizontal TPU v5e ridge line at 243 FLOPs/B
      const ry = P.Y(243);
      F.seg(ctx, P.x, ry, P.x + P.w, ry, K.axisY, { width: 1.5, dash: [5, 4] });
      F.tx(ctx, 'TPU v5e ridge 243', P.x + 8, ry - 10, { size: 11.5, color: K.axisY, align: 'left', bold: true });
      const pts = [[64, 64 / 3], [128, 128 / 3], [256, 256 / 3], [512, 512 / 3], [1024, 1024 / 3], [2048, 2048 / 3], [4096, 4096 / 3]];
      F.polyline(ctx, P, pts, K.comp, { width: 2.6, dots: true, r: 3.5 });
      F.tx(ctx, 'I = N / 3', P.X(2048) - 24, P.Y(2048 / 3) - 14, { size: 12.5, color: K.comp, bold: true });

      // Bottom bar: Cumulative FLOPs progress (2NPM -> 4NPM -> 6NPM)
      F.panel(ctx, 28, 294, 904, 162, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Concrete check: N = 32, P = 64, M = 48 (exact jax.grad match: 0.00e+00 error)' });
      const bx0 = 60, by0 = 342, bwMax = 560, bh = 46;
      const wFwd = bwMax / 3;
      const wBwdB = bwMax / 3 * clamp(R(p, 1.2, 2.0));
      const wBwdA = bwMax / 3 * clamp(R(p, 2.2, 3.0));

      F.box(ctx, bx0, by0, wFwd, bh, 'Fwd: 2NPM', K.ici, { sub: '196,608', size: 13, bold: true });
      if (wBwdB > 4) {
        F.box(ctx, bx0 + wFwd + 4, by0, wBwdB - 4, bh, wBwdB > 90 ? 'dL/dB: 2NPM' : '', K.act, {
          sub: wBwdB > 90 ? '196,608' : null, size: 13, bold: true,
        });
      }
      if (wBwdA > 4) {
        F.box(ctx, bx0 + 2 * wFwd + 4, by0, wBwdA - 4, bh, wBwdA > 90 ? 'dL/dA: 2NPM' : '', K.comp, {
          sub: wBwdA > 90 ? '196,608' : null, size: 13, bold: true,
        });
      }

      // General contraction rule card on bottom right
      F.facts(ctx, 646, 330, 266, [
        ['Forward FLOPs', '2 N P M', K.ici],
        ['Backward FLOPs', '4 N P M', K.act],
        ['Training total', '6 N P M', K.hi],
        ['Train / Infer', '3.0x', K.comp],
      ], { lh: 26, size: 13 });

      F.fade(ctx, G(p, 1), () => {
        F.tx(ctx, 'General rule: 2 × (all axes of C) × (free axes of D)   [batch & contract dims counted once]', 340, 424, {
          size: 13, color: C.GREY_A,
        });
      });
    }, { st: 0 });

    F.title(s, 'Counting Dots: Forward (2NPM) and Backward (4NPM) Matrix Multiplies');
    const n = F.note(s, 'Forward C = A · B contracts P for 2NPM FLOPs. Because work grows as O(N^{3}) and bytes as O(N^{2}), big matmuls saturate compute.');

    s.step('Forward pass: A[N,P] · B[P,M] costs 2NPM FLOPs, while arithmetic intensity for square N×N matmuls rises linearly as N/3.', {
      hl: ['1'], tok: ['A', 'B', 'C'], watch: { fwd: '196,608', bwd: '0', total: '196,608' },
      trace: 'C = A[32,64] @ B[64,48] → 196,608 FLOPs',
    }, t => { t.mark(); });

    s.step('General tensor contractions count every batching and contracting axis once, doubling the product unless no axis contracts.', {
      hl: ['1', '2'], tok: ['A', 'B', 'dC'], watch: { fwd: '196,608', bwd: '0', total: '196,608' },
      trace: 'C[GHIJKL]·D[GHMNKL] → 725,760 FLOPs (p. 41)',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'A general einsum counts batching (blue) and contracting (red) axes once; elementwise ops drop the factor of 2.');
      t.mark();
    });

    s.step('Backward pass step 1: weight gradient ∂L/∂B = A<sup>T</sup> · ∂L/∂C contracts over batch dimension N for another 2NPM FLOPs.', {
      hl: ['3'], tok: ['A', 'dC', 'dB'], watch: { fwd: '196,608', bwd: '196,608', total: '393,216' },
      trace: 'dB = A.T @ dC → +196,608 FLOPs (jax.grad exact)',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Weight gradient ∂L/∂B = A^{T}(∂L/∂C) contracts over N and matches jax.grad to 0.00e+00 on Apple M3 Max.');
      t.mark();
    });

    s.step('Backward pass step 2: activation gradient ∂L/∂A = ∂L/∂C · B<sup>T</sup> contracts over output M for a third 2NPM matmul.', {
      hl: ['4'], tok: ['dC', 'B', 'dA'], watch: { fwd: '196,608', bwd: '393,216', total: '589,824' },
      trace: 'dA = dC @ B.T → +196,608 FLOPs (to earlier layers)',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'Input gradient ∂L/∂A = (∂L/∂C)B^{T} passes error to earlier layers, completing 4NPM backward FLOPs.');
      t.mark();
    });

    s.step('Summing forward (2NPM) and backward (4NPM) gives 6NPM = 6 × tokens × parameters, the foundation of Transformer FLOPs accounting.', {
      hl: ['5'], tok: ['C', 'dB', 'dA'], watch: { fwd: '196,608', bwd: '393,216', total: '589,824' },
      trace: 'Total = 6 N P M = 3 × forward FLOPs',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'One forward matmul (2NPM) plus two backward matmuls (4NPM) yields the universal 6 × tokens × params rule.');
      t.mark();
    });

    s.done();
  })();

  // =========================================================================
  // SCENE 2: Anatomy of One Transformer Decoder Layer (Book Figure 8, Sec 4.2)
  // =========================================================================
  (function sceneTransformerBlock() {
    const s = new Scene('#s-transformer-block');

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Left: Attention block panel (x: 34..470)
      F.panel(ctx, 32, 54, 434, 404, {
        color: st < 2.5 ? K.act : C.GREY_D, titleColor: C.GREY_A,
        title: 'Attention Sub-layer (GQA / MHA)',
        titleColor: K.act,
      });

      // Input X at top of Attention
      F.box(ctx, 174, 84, 150, 32, 'X [B, T, D]', K.act, { size: 13, bold: true });

      // Q, K, V projections
      const qCol = st >= 0 && st < 1.5 ? K.hi : K.weight;
      F.vec(ctx, 210, 116, 108, 146, K.act, { width: 1.8 });
      F.vec(ctx, 249, 116, 249, 146, K.act, { width: 1.8 });
      F.vec(ctx, 288, 116, 390, 146, K.act, { width: 1.8 });

      F.box(ctx, 48, 146, 120, 44, 'W_{Q} [D,N,H]', qCol, { sub: 'Q [B,T,N,H]', size: 12.5, bold: true });
      F.box(ctx, 189, 146, 120, 44, 'W_{K} [D,K,H]', qCol, { sub: 'K [B,S,K,H]', size: 12.5, bold: true });
      F.box(ctx, 330, 146, 120, 44, 'W_{V} [D,K,H]', qCol, { sub: 'V [B,S,K,H]', size: 12.5, bold: true });

      // GQA reshape & Dot-product Attention
      const dpAlpha = clamp(0.45 + 0.55 * G(p, 1));
      const dpCol = W(p, 1) > 0.3 ? K.hi : K.comp;
      F.fade(ctx, dpAlpha, () => {
        F.vec(ctx, 108, 190, 152, 224, K.act, { width: 1.8 });
        F.vec(ctx, 249, 190, 214, 224, K.act, { width: 1.8 });
        F.box(ctx, 64, 224, 248, 42, 'Q[B,T,K,G,H] ·_{H} K[B,S,K,H]', dpCol, {
          sub: 'Logits [B,T,S,K,G] → softmax_{S}', size: 11.5, subSize: 11, bold: true,
        });
        F.vec(ctx, 188, 266, 236, 294, dpCol, { width: 1.8 });
        F.vec(ctx, 390, 190, 324, 294, K.act, { width: 1.8 });
        F.box(ctx, 134, 294, 260, 40, 'S[B,T,S,K,G] ·_{S} V[B,S,K,H]', dpCol, {
          sub: 'Context [B,T,N,H] (K·G → N)', size: 11.5, subSize: 11, bold: true,
        });
      });

      // Output projection + residual + norm
      const oAlpha = clamp(0.45 + 0.55 * G(p, 2));
      const oCol = W(p, 2) > 0.3 ? K.hi : K.weight;
      F.fade(ctx, oAlpha, () => {
        F.vec(ctx, 264, 334, 264, 358, K.act, { width: 1.8 });
        F.box(ctx, 148, 358, 232, 38, 'W_{O} [N,H,D] -> [B,T,D]', oCol, { size: 12.5, bold: true });
        F.vec(ctx, 264, 396, 264, 414, K.act, { width: 1.8 });
        F.box(ctx, 148, 414, 232, 32, 'Residual (+) + RMSNorm_{D}', K.axisX, { size: 12.5, bold: true });
        // Residual skip arrow along left edge
        F.seg(ctx, 174, 100, 40, 100, K.axisX, { width: 1.6, dash: [4, 3] });
        F.seg(ctx, 40, 100, 40, 430, K.axisX, { width: 1.6, dash: [4, 3] });
        F.vec(ctx, 40, 430, 146, 430, K.axisX, { width: 1.6 });
      });

      // Bridge arrow from Attention to MLP
      F.fade(ctx, G(p, 2), () => {
        F.vec(ctx, 380, 430, 502, 100, K.axisX, { width: 2, dash: [4, 3], u: G(p, 2) });
      });

      // Right-top: Gated MLP block panel (x: 492..930, y: 54..310)
      const mlpAlpha = clamp(0.45 + 0.55 * G(p, 3));
      const mlpCol = W(p, 3) > 0.3 ? K.hi : K.weight;
      F.panel(ctx, 492, 54, 438, 258, {
        color: W(p, 3) > 0.3 ? K.hi : C.GREY_D,
        title: 'Gated MLP Sub-layer (SwiGLU / GeGLU: 3 D F)',
        titleColor: K.weight,
      });
      F.fade(ctx, mlpAlpha, () => {
        F.box(ctx, 636, 84, 150, 30, 'H [B, T, D]', K.act, { size: 13, bold: true });
        F.vec(ctx, 678, 114, 606, 138, K.act, { width: 1.8 });
        F.vec(ctx, 744, 114, 814, 138, K.act, { width: 1.8 });
        F.box(ctx, 520, 138, 172, 42, 'W_{in1} [D, F]', mlpCol, { sub: 'σ(A_{in1}) [B,T,F]', size: 12.5, bold: true });
        F.box(ctx, 728, 138, 172, 42, 'W_{in2} [D, F]', mlpCol, { sub: 'A_{in2} [B,T,F]', size: 12.5, bold: true });
        F.vec(ctx, 606, 180, 686, 206, K.comp, { width: 1.8 });
        F.vec(ctx, 814, 180, 736, 206, K.comp, { width: 1.8 });
        F.box(ctx, 646, 202, 130, 28, 'Gate (*) [B,T,F]', K.comp, { size: 12, bold: true });
        F.vec(ctx, 711, 230, 711, 250, K.comp, { width: 1.8 });
        F.box(ctx, 566, 250, 290, 44, 'W_{out} [F, D] + Residual + Norm', mlpCol, {
          sub: 'Output [B, T, D] -> next layer', size: 12, bold: true,
        });
      });

      // Right-bottom: Symbol Legend & MHA/GQA/MQA Panel (x: 492..930, y: 326..458)
      if (st < 3.5) {
        F.facts(ctx, 492, 326, 212, [
          ['B, L', 'batch, layers', K.act],
          ['T, S', 'Q len, KV len', K.act],
          ['D, F', 'd_model, d_ff', K.weight],
          ['V', 'vocab size', K.axisY],
        ], { title: 'Book Fig. 8 Symbols', lh: 23, size: 12.5 });
        F.facts(ctx, 718, 326, 212, [
          ['N', 'query heads', K.comp],
          ['K', 'KV heads', K.axisX],
          ['H', 'head dim', K.comp],
          ['G', 'N // K ratio', K.hi],
        ], { title: 'Head Layout', lh: 23, size: 12.5 });
      } else {
        F.panel(ctx, 492, 326, 438, 132, { color: K.axisX, title: 'MHA vs GQA vs MQA (KV heads K dividing N)' });
        const modes = [
          { x: 512, t: 'MHA (K = N)', l1: 'G = 1', l2: '100% KV size', c: K.act },
          { x: 648, t: 'GQA (K | N)', l1: 'G = N / K', l2: '1/G KV size', c: K.axisX },
          { x: 784, t: 'MQA (K = 1)', l1: 'G = N', l2: '1/N KV size', c: K.hi },
        ];
        modes.forEach(m => {
          F.box(ctx, m.x, 366, 126, 76, '', m.c);
          F.tx(ctx, m.t, m.x + 63, 384, { size: 12.5, color: C.WHITE, bold: true });
          F.tx(ctx, m.l1, m.x + 63, 405, { size: 12, color: m.c, bold: true });
          F.tx(ctx, m.l2, m.x + 63, 424, { size: 11.5, color: C.GREY_B });
        });
      }
    }, { st: 0 });

    F.title(s, 'One Transformer Decoder Layer (Book Figure 8): Exact Tensor Shapes');
    const n = F.note(s, 'Every layer has 4 attention projections (Q, K, V, O), batched dot-product attention, and 3 gated MLP projections.');

    s.step('Input X[B,T,D] enters Q, K, V weight projections (purple), producing Q[B,T,N,H] and KV tensors of shape [B,S,K,H].', t => { t.mark(); });
    s.step('Reshaping N = K·G pairs G query heads with each KV head; Q·K contracts H and S·V contracts S, batched over B, K, G.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Dot-product attention has zero trainable weights; it batches two matmuls (T·H×H·S and T·S×S·H) over B and N heads.');
      t.mark();
    });
    s.step('Output projection <i>W</i><sub><i>O</i></sub>[<i>N,H,D</i>] maps head outputs back to <i>D</i>, followed by a residual addition and RMSNorm or LayerNorm.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'W_{O} restores shape [B,T,D]. Residual skip connections and norms cost only O(BTD) FLOPs, tiny compared to matmuls.');
      t.mark();
    });
    s.step('Modern LLMs use a gated MLP (SwiGLU or GeGLU): two up-projections <i>W</i><sub>in1</sub>, <i>W</i><sub>in2</sub> multiplied elementwise, then <i>W</i><sub>out</sub> (3<i>DF</i> params).', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'Gating splits the up-projection into W_{in1} and W_{in2}, raising per-layer MLP parameters from 2DF to 3DF.');
      t.mark();
    });
    s.step('Varying KV head count K interpolates cleanly between MHA (K=N), GQA (1 &lt; K &lt; N, e.g. LLaMA 3), and MQA (K=1), shrinking K,V weights and KV cache by G.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'Grouped Query Attention (GQA) shrinks both W_{K}, W_{V} parameters and inference KV cache memory by G = N / K.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 3: Global FLOPs, 6NT Rule, and the T = 8D Crossover (Sec 4.3)
  // =========================================================================
  (function sceneGlobalFlops() {
    const s = new Scene('#s-global-flops');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Left panel: Per-layer FLOP breakdown bars (T = 4k -> 32k -> 64k -> 128k for D=4096, F=4D, NH=D)
      F.panel(ctx, 28, 56, 408, 398, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Per-layer train FLOPs (F = 4D, NH = D)' });
      // Stacked proportion bar for canonical model at varying T/D
      const cases = [
        { lbl: 'T = D (4k)', ratio: 0.125, u: 1 },
        { lbl: 'T = 2D (8k)', ratio: 0.25, u: G(p, 1) },
        { lbl: 'T = 4D (16k)', ratio: 0.50, u: G(p, 2) },
        { lbl: 'T = 8D (32k)', ratio: 1.00, u: G(p, 3) },
        { lbl: 'T = 16D (64k)', ratio: 2.00, u: G(p, 4) },
      ];
      // Matmul FLOPs = 72 (MLP) + 24 (QKVO) = 96 units; Attention = 12*(T/D) units
      const xBar = 132, maxBarW = 282;
      cases.forEach((c, idx) => {
        const yy = 104 + idx * 62;
        const tot = 96 + 96 * c.ratio;
        const wMlp = (72 / tot) * maxBarW;
        const wQkvo = (24 / tot) * maxBarW;
        const wAttn = ((96 * c.ratio) / tot) * maxBarW;
        F.fade(ctx, c.u, () => {
          F.tx(ctx, c.lbl, xBar - 10, yy + 18, { size: 12.5, color: C.GREY_A, align: 'right', bold: true });
          F.box(ctx, xBar, yy, wMlp, 36, wMlp > 55 ? 'MLP' : '', K.weight, { size: 12, bold: true });
          F.box(ctx, xBar + wMlp + 2, yy, Math.max(8, wQkvo - 2), 36, wQkvo > 42 ? 'QKVO' : '', K.act, { size: 11, bold: true });
          F.box(ctx, xBar + wMlp + wQkvo + 2, yy, Math.max(8, wAttn - 2), 36, wAttn > 44 ? 'Attn' : '', K.comm, { size: 11.5, bold: true });
          const pct = (100 * c.ratio / (1 + c.ratio)).toFixed(0);
          F.tx(ctx, `${pct}% attn`, xBar + maxBarW / 2, yy + 47, { size: 11.5, color: c.ratio >= 1 ? K.comm : C.GREY_B });
        });
      });

      // Legend at bottom of left panel
      F.box(ctx, 48, 424, 14, 14, '', K.weight, { fillAlpha: 0.5, radius: 3 });
      F.tx(ctx, 'MLP 18BTDF', 68, 431, { size: 11.5, color: C.GREY_A, align: 'left' });
      F.box(ctx, 166, 424, 14, 14, '', K.act, { fillAlpha: 0.5, radius: 3 });
      F.tx(ctx, 'QKVO 24BTD^{2}', 186, 431, { size: 11.5, color: C.GREY_A, align: 'left' });
      F.box(ctx, 294, 424, 14, 14, '', K.comm, { fillAlpha: 0.5, radius: 3 });
      F.tx(ctx, 'Attn 12BT^{2}D', 314, 431, { size: 11.5, color: C.GREY_A, align: 'left' });

      // Right panel: Log-log Attention / Matmul FLOPs ratio vs context length T
      F.panel(ctx, 456, 56, 476, 398, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Attention / Matmul FLOPs = T / (8 D)' });
      const P = F.axes({
        x: 528, y: 102, w: 382, h: 276,
        xr: [1024, 262144], yr: [0.01, 10],
        xt: [1024, 4096, 16384, 65536, 262144],
        yt: [0.01, 0.1, 1, 10],
        fx: v => `${v / 1024}k`,
        fy: v => (v < 1 ? String(v) : `${v}×`),
        xlab: 'Sequence length T (tokens)', ylab: 'Attn / Matmul FLOPs', ylabDx: 48,
        logx: true, logy: true, xgrid: true,
      });
      P.draw(ctx);

      // Parity line y = 1.0
      const y1 = P.Y(1.0);
      F.seg(ctx, P.x, y1, P.x + P.w, y1, K.axisY, { width: 1.8, dash: [6, 4] });
      F.tx(ctx, 'Parity (1.0×)', P.x + 8, y1 - 14, { size: 12, color: K.axisY, align: 'left', bold: true });

      const ts = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
      const curveGemma = ts.map(t => [t, t / (8 * 4608)]);
      const curveLlama70 = ts.map(t => [t, t / (8 * 8192)]);

      F.polyline(ctx, P, curveLlama70, K.comp, { width: 2.6 });
      F.fade(ctx, G(p, 2), () => {
        F.polyline(ctx, P, curveGemma, K.ici, { width: 2.6, u: G(p, 2) });
      });

      // Highlight crossover markers at step 3 & 4 (staggered well clear of both curves)
      F.fade(ctx, G(p, 3), () => {
        const xg = P.X(36864), xl = P.X(65536);
        F.seg(ctx, xg, y1, xg, P.y + P.h, K.ici, { width: 1.3, dash: [3, 3] });
        F.dot(ctx, xg, y1, K.ici, 5.5);
        F.tx(ctx, 'D=4608: 36.9k', xg - 10, y1 - 16, { size: 11.5, color: K.ici, align: 'right', bold: true });

        F.seg(ctx, xl, y1, xl, P.y + P.h, K.comp, { width: 1.3, dash: [3, 3] });
        F.dot(ctx, xl, y1, K.comp, 5.5);
        F.tx(ctx, 'D=8192: 65.5k', xl + 8, y1 + 26, { size: 11.5, color: K.comp, align: 'left', bold: true });
      });

      // Legend inside plot top-left
      F.seg(ctx, P.x + 12, P.y + 18, P.x + 28, P.y + 18, K.comp, { width: 2.6 });
      F.tx(ctx, 'D = 8192 (8D = 65.5k)', P.x + 34, P.y + 18, { size: 12, color: K.comp, align: 'left', bold: true });
      F.fade(ctx, G(p, 2), () => {
        F.seg(ctx, P.x + 12, P.y + 36, P.x + 28, P.y + 36, K.ici, { width: 2.6 });
        F.tx(ctx, 'D = 4608 (8D = 36.9k)', P.x + 34, P.y + 36, { size: 12, color: K.ici, align: 'left', bold: true });
      });

      // Formula banner at bottom right
      F.fade(ctx, G(p, 4), () => {
        F.tx(ctx, 'Short context (T ≪ 8D): FLOPs ≈ 6 · N_{params} · N_{tokens}', 694, 434, {
          size: 13, color: K.hi, bold: true,
        });
      });
    }, { st: 0 });

    F.title(s, 'Global FLOPs Accounting and the T = 8D Quadratic Crossover');
    const n = F.note(s, 'At T = D (4k), MLP + QKVO matmuls consume 89% of training FLOPs; dot-product attention is only 11%.');

    s.step('Per layer, MLP matmuls cost 18<i>BTDF</i> and QKVO matmuls cost 24<i>BTDNH</i>. At <i>T</i> = <i>D</i>, dot-product attention (12<i>BT</i><sup>2</sup><i>D</i>) is just 11% of FLOPs.', t => { t.mark(); });
    s.step('Doubling context length to T = 2D (8k for D = 4096) makes attention equal to QKVO projections, yet still only 20% of layer FLOPs.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Because MLP takes 72 BTD^{2} FLOPs (3× QKVO), attention remains secondary even when it matches QKVO.');
      t.mark();
    });
    s.step('Smaller width D crosses parity sooner: at D = 4608 (Gemma-27B width), 8D = 36,864 tokens versus 65,536 for D = 8192.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Narrower models hit the quadratic wall at shorter contexts because linear matmul FLOPs scale as D^{2} while attention scales as D.');
      t.mark();
    });
    s.step('Exact crossover T = 8D (for F = 4D, NH = D): attention FLOPs reach 50% of per-layer compute at 36.9k (D=4608) and 65.5k (D=8192).', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'Only once T > 8D does quadratic attention exceed all linear projections combined.');
      t.mark();
    });
    s.step('For T ≪ 8D, dropping attention leaves 6·BT·(3DF + 4DNH) = 6 × tokens × parameters, while at T = 16D attention climbs to 67% of compute.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'For standard pretraining contexts (4k to 8k), 6NT is accurate within ~10 to 20%; at 64k+ context, include 12LBT^{2}NH.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 4: Mixture-of-Experts (MoE) Routing and AllToAll (Sec 4.4.1)
  // =========================================================================
  (function sceneMoeRouting() {
    const s = new Scene('#s-moe-routing');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Left panel: Book Figure 9 MoE routing flow (x: 28..560)
      F.panel(ctx, 28, 54, 536, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'MoE Layer (Book Fig. 9): E = 8 Experts, Top-k = 2 Active' });

      // Token input at bottom
      F.box(ctx, 224, 396, 144, 40, 'Token x [D]', K.act, { size: 13.5, bold: true });
      F.vec(ctx, 296, 396, 296, 362, K.act, { width: 2 });

      // Router / Gating Network
      F.box(ctx, 198, 316, 196, 44, 'Router W_{g} [D, E]', K.hi, {
        sub: 'Top-2: E_{2} (0.62), E_{5} (0.38)', size: 13, bold: true,
      });

      // AllToAll 1 badge
      F.fade(ctx, G(p, 2), () => {
        F.box(ctx, 408, 286, 140, 32, 'AllToAll #1 (dispatch)', K.ici, { size: 11.5, bold: true });
      });

      // 8 Experts row
      const exW = 54, exGap = 8, exX0 = 52, exY = 196;
      const activeSet = new Set([1, 4]); // E2, E5 (0-indexed 1, 4)
      for (let i = 0; i < 8; i++) {
        const ex = exX0 + i * (exW + exGap);
        const isAct = activeSet.has(i);
        const activeNow = isAct && st >= 0.5;
        const col = activeNow ? K.comp : K.weight;
        const alpha = (st >= 1 && !isAct) ? 0.35 : 1.0;
        F.fade(ctx, alpha, () => {
          F.box(ctx, ex, exY, exW, 56, `E_{${i + 1}}`, col, {
            sub: activeNow ? 'active' : 'idle', size: 13, bold: true,
            fillAlpha: activeNow ? 0.32 : 0.12,
          });
        });
        if (isAct) {
          F.vec(ctx, 296, 316, ex + exW / 2, exY + 56, K.ici, { width: 2.2 });
          const uRet = G(p, 3);
          if (uRet > 0.02) {
            F.vec(ctx, ex + exW / 2, exY, 296, 146, K.comp, { width: 2.2, u: uRet });
          }
        }
      }

      // AllToAll 2 badge
      F.fade(ctx, G(p, 3), () => {
        F.box(ctx, 408, 138, 140, 32, 'AllToAll #2 (return)', K.ici, { size: 11.5, bold: true });
      });

      // Weighted sum & Output at top
      F.fade(ctx, clamp(0.45 + 0.55 * G(p, 3)), () => {
        F.box(ctx, 186, 98, 220, 46, 'Weighted Sum (+)', K.comp, {
          sub: '0.62·E_{2}(x) + 0.38·E_{5}(x)', size: 13, bold: true,
        });
      });

      // Right panel: Dense vs MoE parameter & FLOPs comparison (Mixtral-8x7B vs Mistral-7B)
      F.panel(ctx, 584, 54, 348, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Mixtral-8×7B vs Dense 7B (Verified)' });
      const items = [
        { lbl: 'Dense 7B\nTotal', val: 7.24, col: K.weight, u: 1 },
        { lbl: 'Mixtral\nActive (k=2)', val: 12.88, col: K.comp, u: G(p, 1) },
        { lbl: 'Mixtral\nTotal (E=8)', val: 46.70, col: K.axisY, u: G(p, 1) },
      ];
      const baseY = 278, maxH = 158, maxV = 52;
      items.forEach((it, i) => {
        const bx = 616 + i * 102;
        const bh = (it.val / maxV) * maxH * clamp(it.u);
        F.fade(ctx, it.u, () => {
          F.box(ctx, bx, baseY - bh, 74, Math.max(8, bh), `${it.val.toFixed(1)}B`, it.col, {
            fillAlpha: 0.34, size: 13.5, bold: true,
          });
          F.tx(ctx, it.lbl.split('\n')[0], bx + 37, baseY + 16, { size: 12, color: C.GREY_A, bold: true });
          F.tx(ctx, it.lbl.split('\n')[1], bx + 37, baseY + 32, { size: 11.5, color: C.GREY_B });
        });
      });
      F.seg(ctx, 600, baseY, 916, baseY, C.GREY_C, { width: 1.4 });

      // Key MoE facts card at bottom right
      F.fade(ctx, G(p, 3), () => {
        F.facts(ctx, 602, 330, 312, [
          ['Capacity multiplier', '3.63x active', K.axisY],
          ['FLOPs per token', '6 × 12.9B', K.comp],
          ['Extra comms', '2x AllToAll', K.ici],
          ['AllToAll vs AG', 'D / 4(D-1)', K.axisX],
        ], { lh: 26, size: 12.5 });
      });
    }, { st: 0 });

    F.title(s, 'Mixture of Experts (MoE): Sparse Capacity with Dual AllToAll Routing');
    const n = F.note(s, 'An MoE layer replaces one dense MLP with E = 8 independent MLPs; each token activates only k = 2 experts.');

    s.step('Each token enters the router <i>W</i><sub><i>g</i></sub>[<i>D,E</i>], which scores all <i>E</i> = 8 experts and selects top-<i>k</i> = 2 (here <i>E</i><sub>2</sub> and <i>E</i><sub>5</sub>).', t => { t.mark(); });
    s.step('Only k = 2 experts execute per token: Mixtral-8×7B stores 46.7B total parameters (6.4× dense 7B) while activating 12.9B per token.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Total MLP parameters scale by O(E), while per-token FLOPs scale only with activated experts k.');
      t.mark();
    });
    s.step('When experts are sharded across chips along the same axis as data, AllToAll #1 dispatches each token to its assigned expert chip.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Before running expert MLPs, an AllToAll routes tokens from their data-parallel home chip to the expert-owning chip.');
      t.mark();
    });
    s.step('After expert MLPs finish, AllToAll #2 returns outputs to each token home chip for the router-weighted sum.', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'A second AllToAll brings expert outputs back. On a bidirectional ring of D chips it costs D / 4(D-1) of an AllGather, toward 1/4.');
      t.mark();
    });
    s.step('Result: MoE decouples model capacity (46.7B weights in HBM) from per-token FLOPs (6 × 12.9B), trading memory for compute efficiency.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'Two AllToAlls cost D / 2(D-1) of one AllGather: two thirds on 4 chips, toward half on a long ring.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 5: Gradient Checkpointing / Rematerialization (Sec 4.4.2)
  // =========================================================================
  (function sceneGradCkpt() {
    const s = new Scene('#s-grad-ckpt');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Left panel: Activation chain across layers showing what is saved vs recomputed
      F.panel(ctx, 28, 54, 466, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Saved Activations vs Recomputed Ops (1 Layer Zoom)' });

      const nodes = [
        { lbl: 'Layer Input X', kind: 'in' },
        { lbl: 'Q, K, V matmuls (3)', kind: 'dot' },
        { lbl: 'Attn Q·K, softmax, S·V', kind: 'non' },
        { lbl: 'Output proj W_{O}', kind: 'dot' },
        { lbl: 'RMSNorm + Residual', kind: 'non' },
        { lbl: 'MLP W_{in1}, W_{in2} (2)', kind: 'dot' },
        { lbl: 'SiLU / GeLU + Gate (*)', kind: 'non' },
        { lbl: 'MLP W_{out} + Residual', kind: 'dot' },
      ];
      // Policy mode by step:
      // st < 1.5 -> Save all (~20 tensors)
      // 1.5 <= st < 2.5 -> Block remat (save input X only)
      // st >= 2.5 -> Big matmuls only (save input + 7 matmuls)
      const mode = st < 1.5 ? 'all' : st < 2.5 ? 'block' : 'dots';

      nodes.forEach((nd, i) => {
        const ny = 92 + i * 44;
        let saved = true;
        if (mode === 'block') saved = nd.kind === 'in';
        if (mode === 'dots') saved = nd.kind === 'in' || nd.kind === 'dot';

        const col = saved ? K.opt : K.hi;
        const badge = saved ? 'Saved (HBM)' : 'Recompute';
        F.box(ctx, 52, ny, 260, 32, nd.lbl, col, {
          fillAlpha: saved ? 0.28 : 0.12, dash: saved ? null : [4, 3], size: 12.5, bold: true,
        });
        F.box(ctx, 324, ny, 148, 32, badge, col, {
          fillAlpha: saved ? 0.32 : 0.16, size: 11.5, font: 'mono', bold: true,
        });
        if (i < nodes.length - 1) {
          F.vec(ctx, 182, ny + 32, 182, ny + 44, C.GREY_B, { width: 1.4, head: 5 });
        }
      });

      // Right-top panel: Memory (TB) vs Compute overhead (%) for BT=4M, L=64, D=8192 bf16
      F.panel(ctx, 514, 54, 418, 250, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Memory vs Extra FLOPs (BT=4M, L=64, D=8192)' });
      const P = F.axes({
        x: 582, y: 94, w: 326, h: 162,
        xr: [0, 40], yr: [0, 95],
        xt: [0, 10, 20, 33.3], yt: [0, 30, 60, 84],
        fx: v => `+${v.toFixed(0)}%`,
        fy: v => `${v} TB`,
        xlab: 'Extra training FLOPs overhead', ylab: 'Activations', ylabDx: 58,
      });
      P.draw(ctx);

      const pAll = [0, 83.89];
      const pDots = [3.7, 29.36];
      const pBlock = [33.33, 4.19];

      // Pareto curve connecting policies
      F.fade(ctx, G(p, 3), () => {
        F.polyline(ctx, P, [pAll, pDots, pBlock], K.axisY, { width: 2.2, dash: [5, 4], u: G(p, 3) });
      });

      // Point 1: Save all
      F.dot(ctx, P.X(pAll[0]), P.Y(pAll[1]), K.opt, 7);
      F.tx(ctx, 'Save all (20/L): 83.9 TB', P.X(pAll[0]) + 12, P.Y(pAll[1]) + 2, { size: 12, color: K.opt, align: 'left', bold: true });

      // Point 2: Block remat
      F.fade(ctx, G(p, 2), () => {
        F.dot(ctx, P.X(pBlock[0]), P.Y(pBlock[1]), K.comm, 7);
        F.tx(ctx, 'Block remat (1/L): 4.2 TB', P.X(pBlock[0]) + 40, P.Y(pBlock[1]) - 36, { size: 12, color: K.comm, align: 'right', bold: true });
      });

      // Point 3: Big matmuls only
      F.fade(ctx, G(p, 3), () => {
        F.dot(ctx, P.X(pDots[0]), P.Y(pDots[1]), K.comp, 7.5);
        F.tx(ctx, '7 matmuls: 29.4 TB (+3.7%*)', P.X(pDots[0]) + 14, P.Y(pDots[1]) - 10, { size: 12, color: K.comp, align: 'left', bold: true });
      });

      // Right-bottom: Real JAX StableHLO verification card (2-layer Transformer)
      F.facts(ctx, 514, 318, 418, [
        ['Save all (JAX none)', '51 dots  (83.9 TB)', K.opt],
        ['dots_no_batch (7 matmuls)', '55 dots (+4 attn)', K.comp],
        ['Block jax.checkpoint', '67 dots (+16 all)', K.comm],
        ['Max gradient diff vs none', '1.40e-09 (exact)', K.axisX],
      ], { title: 'Verified JAX StableHLO Dot Count (2 Layers)', lh: 26, size: 12.5 });
    }, { st: 0 });

    F.title(s, 'Gradient Checkpointing: Trading Recompute FLOPs for HBM Memory');
    const n = F.note(s, 'Saving all ~20 intermediate activations per layer requires 83.9 TB for BT = 4M, L = 64, D = 8192 in bf16.');

    s.step('Baseline backprop saves ~20 activations per layer to avoid <i>O</i>(<i>L</i><sup>2</sup>) compute, consuming 2×20×4M×8192×64 = 83.9 TB of HBM.', t => { t.mark(); });
    s.step('Chain rule f(x) = exp(g(x)) needs forward intermediates to compute df/dx; without checkpointing, HBM fills long before weights do.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      F.say(t, n, 'Activation memory scales linearly with batch tokens BT and layers L, easily dwarfing model weights and optimizer states.');
      t.mark();
    });
    s.step('Block remat (jax.checkpoint per layer) saves only 1 input per layer (4.19 TB, 20× smaller), recomputing forward FLOPs (6N -> 8N, +33%).', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Block remat cuts HBM 20× down to 4.19 TB at the price of repeating the forward pass during backward (+33.3% FLOPs).');
      t.mark();
    });
    s.step('Big-matmuls-only policy saves the 7 weight-matmul outputs (29.4 TB) and recomputes only elementwise ops and attention (*at T = D).', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'JAX dots_with_no_batch_dims_saveable keeps all 7 weight matmuls and recomputes only the cheap non-matmul and attention ops.');
      t.mark();
    });
    s.step('Our local JAX StableHLO check on 2 full layers confirms +4 attention dots for dots_no_batch versus +16 total dots for block remat.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'All three policies yield identical gradients (1.40e-09 max diff) while spanning a 20× activation memory range.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 6: KV Cache Memory Layout and GQA / MQA Compression (Sec 4.4.3)
  // =========================================================================
  (function sceneKvCache() {
    const s = new Scene('#s-kv-cache');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Left panel: Growing 5D KV tensor [2, S, L, K, H]
      F.panel(ctx, 28, 54, 444, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'KV Cache Tensor [2, S, L, K, H] Growing Over Context S' });

      // Prefill block + Decode incremental tokens
      const nPrefill = 5;
      const nDecode = Math.round(5 * clamp(R(p, 0.1, 1)));
      const slotW = 34, slotH = 54, sx0 = 64;

      // Key row
      F.tx(ctx, 'Keys K', 56, 134, { size: 12.5, color: K.axisX, align: 'left', bold: true });
      F.tx(ctx, 'Values V', 56, 224, { size: 12.5, color: K.act, align: 'left', bold: true });
      for (let t = 0; t < nPrefill + nDecode; t++) {
        const isPre = t < nPrefill;
        const bx = sx0 + t * (slotW + 4);
        const kCol = isPre ? K.axisX : K.hi;
        const vCol = isPre ? K.act : K.ici;
        F.box(ctx, bx, 146, slotW, slotH, `k_{${t + 1}}`, kCol, { fillAlpha: isPre ? 0.26 : 0.36, size: 11.5, bold: true });
        F.box(ctx, bx, 236, slotW, slotH, `v_{${t + 1}}`, vCol, { fillAlpha: isPre ? 0.26 : 0.36, size: 11.5, bold: true });
      }

      // Brace labels for Prefill vs Decode
      F.seg(ctx, sx0, 306, sx0 + nPrefill * 38 - 4, 306, K.axisX, { width: 2 });
      F.tx(ctx, 'Prefill (prompt)', sx0 + (nPrefill * 38) / 2, 322, { size: 12, color: K.axisX, bold: true });
      if (nDecode > 0) F.seg(ctx, sx0 + nPrefill * 38, 306, sx0 + (nPrefill + nDecode) * 38 - 4, 306, K.hi, { width: 2 });
      if (nDecode > 1) F.tx(ctx, 'Decode (+1/step)', sx0 + (nPrefill + nDecode / 2) * 38, 322, { size: 12, color: K.hi, bold: true });

      // Formula box inside left panel
      F.facts(ctx, 50, 344, 400, [
        ['Bytes per token', '2·L·K·H·b', K.axisX],
        ['MHA int8 (S=8k, L=64)', '8.00 GiB exact', K.hi],
        ['Same model in bf16', '16.00 GiB / seq', K.comm],
      ], { lh: 27, size: 12.5 });

      // Right panel: Compression bars against TPU v5e 16 GB HBM wall
      F.panel(ctx, 492, 54, 440, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Per-Sequence KV Size at S = 8192 (L=64, D=8192)' });
      const P = F.axes({
        x: 564, y: 102, w: 344, h: 256,
        xr: [0, 4], yr: [0, 18],
        xt: [], yt: [0, 4, 8, 12, 16],
        fy: v => `${v} GiB`,
        ylab: 'KV cache per seq', ylabDx: 52,
      });
      P.draw(ctx);

      // TPU v5e HBM capacity wall at 16 GiB
      const yWall = P.Y(16);
      F.seg(ctx, P.x, yWall, P.x + P.w, yWall, K.opt, { width: 2, dash: [6, 4] });
      F.tx(ctx, 'TPU v5e HBM (16 GB)', P.x + P.w - 6, yWall - 12, { size: 12, color: K.opt, align: 'right', bold: true });

      const bars = [
        { lbl: 'MHA\nbf16', gb: 16.0, col: K.comm, u: 1 },
        { lbl: 'MHA\nint8', gb: 8.0, col: K.ici, u: G(p, 1) },
        { lbl: 'GQA G=8\nint8', gb: 1.0, col: K.axisX, u: G(p, 2) },
        { lbl: 'MQA K=1\nint8', gb: 0.125, col: K.comp, u: G(p, 3) },
      ];
      bars.forEach((b, i) => {
        const bx = P.x + 22 + i * 82;
        const bh = Math.max(4, (P.Y(0) - P.Y(b.gb)) * clamp(b.u));
        F.fade(ctx, b.u, () => {
          F.box(ctx, bx, P.Y(0) - bh, 58, bh, '', b.col, { fillAlpha: 0.36 });
          const valStr = b.gb >= 1 ? `${b.gb.toFixed(1)} GiB` : '128 MiB';
          F.tx(ctx, valStr, bx + 29, P.Y(0) - bh - 12, { size: 11.5, color: b.col, bold: true });
          F.tx(ctx, b.lbl.split('\n')[0], bx + 29, P.Y(0) + 16, { size: 11.5, color: C.GREY_A, bold: true });
          F.tx(ctx, b.lbl.split('\n')[1], bx + 29, P.Y(0) + 32, { size: 11, color: C.GREY_B });
        });
      });

      F.fade(ctx, G(p, 4), () => {
        F.tx(ctx, 'LLaMA-3-70B (GQA G=8, L=80): 320 KiB/tok bf16 -> 2.50 GiB at 8k', 712, 428, {
          size: 12.5, color: K.comp, bold: true,
        });
      });
    }, { st: 0 });

    F.title(s, 'KV Cache Footprint [2, S, L, K, H] and GQA / MQA Compression');
    const n = F.note(s, 'Prefill caches K and V for the whole prompt; each decode step appends one slice so past tokens are never recomputed.');

    s.step('Prefill populates keys and values for all prompt tokens; an MHA bf16 sequence (L=64, D=8192, S=8192) fills 16 GiB by itself.', t => { t.mark(); });
    s.step('During generation, each new token appends one [2, 1, L, K, H] slice; quantizing KV to int8 halves the footprint from 16 GiB to 8 GiB.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Quantizing the KV cache from bf16 to int8 halves memory to 2·8192·64·8192 = 8.00 GiB exact per sequence.');
      t.mark();
    });
    s.step('Even at 8 GiB per sequence, batch size B = 16 would need 128 GiB just for KV cache. GQA (G = 8) slashes this 8× to 1.00 GiB.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Grouped Query Attention (K = N / G) reduces KV cache linearly by G without shrinking query head expressiveness.');
      t.mark();
    });
    s.step('Multi-Query Attention (K = 1, G = 64) pushes the same 8k sequence down to 128 MiB (64× smaller than MHA int8).', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'MQA (K = 1) maximizes batch size on HBM-constrained accelerators, fitting 128 sequences in 16 GiB.');
      t.mark();
    });
    s.step('Real benchmark: LLaMA-3-70B uses L = 80, K = 8, H = 128 (G = 8), keeping bf16 KV cache to 320 KiB/token (2.50 GiB at 8k context).', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'Combining GQA with int8 or fp8 KV quantization is essential for high-batch long-context LLM serving (Ch 7).');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 7: Real Model Accounting Atlas (Sec 4.5 Key Takeaways)
  // =========================================================================
  (function sceneModelAtlas() {
    const s = new Scene('#s-model-atlas');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      const models = [
        { name: 'LLaMA-3-8B', total: 8.03, active: 8.03, mlpShare: 70.1, attnShare: 16.7, vocabShare: 13.1, kvKib: 128, tCross: 26.6 },
        { name: 'LLaMA-3-70B', total: 70.55, active: 70.55, mlpShare: 79.9, attnShare: 17.1, vocabShare: 3.0, kvKib: 320, tCross: 52.2 },
        { name: 'Gemma-2-27B', total: 27.23, active: 27.23, mlpShare: 86.1, attnShare: 9.6, vocabShare: 4.3, kvKib: 368, tCross: 69.1 },
        { name: 'Mixtral-8×7B', total: 46.70, active: 12.88, mlpShare: 96.6, attnShare: 2.9, vocabShare: 0.6, kvKib: 128, tCross: 48.1 },
      ];

      // Left panel: Parameter composition (MLP vs Attention vs Vocab)
      F.panel(ctx, 28, 54, 468, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Parameter Breakdown: MLP Dominates Every Model' });
      const x0 = 148, barW = 318;
      models.forEach((m, i) => {
        const yy = 104 + i * 82;
        const u = G(p, i);
        F.fade(ctx, u, () => {
          F.tx(ctx, m.name, x0 - 10, yy + 14, { size: 12.5, color: C.WHITE, align: 'right', bold: true });
          F.tx(ctx, `${m.total.toFixed(1)}B (${m.active.toFixed(1)}B act)`, x0 - 10, yy + 32, { size: 11, color: C.GREY_B, align: 'right' });
          const wM = (m.mlpShare / 100) * barW * u;
          const wA = (m.attnShare / 100) * barW * u;
          const wV = (m.vocabShare / 100) * barW * u;
          F.box(ctx, x0, yy, Math.max(4, wM), 38, wM > 50 ? `MLP ${m.mlpShare.toFixed(0)}%` : '', K.weight, { size: 12, bold: true });
          F.box(ctx, x0 + wM + 1, yy, Math.max(3, wA - 1), 38, wA > 42 ? `Attn ${m.attnShare.toFixed(0)}%` : '', K.act, { size: 10.5, bold: true });
          F.box(ctx, x0 + wM + wA + 2, yy, Math.max(3, wV - 2), 38, wV > 32 ? 'Voc' : '', K.axisY, { size: 10, bold: true });
          F.tx(ctx, `Exact attn parity: T = ${m.tCross.toFixed(1)}k   |   KV: ${m.kvKib} KiB/tok (bf16)`, x0, yy + 53, {
            size: 11.5, color: C.GREY_B, align: 'left',
          });
        });
      });

      // Right panel: Active 6NT FLOPs per token vs KV Cache Footprint (log-linear comparison)
      F.panel(ctx, 514, 54, 418, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'Active Training FLOPs/Token (6 N_{active}) vs KV/Token' });
      const P = F.axes({
        x: 584, y: 102, w: 326, h: 224,
        xr: [0, 420], yr: [0, 460],
        xt: [0, 128, 256, 384], yt: [0, 100, 200, 300, 420],
        fx: v => `${v}`,
        fy: v => `${v}G`,
        xlab: 'bf16 KV cache per token (KiB)', ylab: '6·N_{active} GFLOPs/tok', ylabDx: 50,
      });
      P.draw(ctx);

      const cols = [K.act, K.comp, K.ici, K.axisY];
      models.forEach((m, i) => {
        const gflopsTok = 6 * m.active; // GFLOPs per token
        const u = G(p, i);
        F.fade(ctx, u, () => {
          const px = P.X(m.kvKib), py = P.Y(gflopsTok);
          F.dot(ctx, px, py, cols[i], 7.5);
          const dx = i === 1 || i === 2 ? -10 : 10;
          const al = i === 1 || i === 2 ? 'right' : 'left';
          const dy = i === 0 ? 14 : i === 3 ? -12 : -10;
          F.tx(ctx, `${m.name}`, px + dx, py + dy, { size: 12, color: cols[i], align: al, bold: true });
        });
      });

      F.facts(ctx, 532, 368, 382, [
        ['Rule of thumb (T ≪ 8D)', '6 · N_active · tokens', K.comp],
        ['MLP share (dense / MoE)', '70% to 97% of weights', K.weight],
      ], { lh: 28, size: 12.5 });
    }, { st: 0 });

    F.title(s, 'Transformer Accounting Atlas: Four Real Architectures Side by Side');
    const n = F.note(s, 'Across dense and sparse architectures, MLP weights dominate parameter count while GQA controls KV cache growth.');

    s.step('LLaMA-3-8B (8.03B params): large 128k vocabulary takes 13.1% of weights, while GQA (G = 4) keeps bf16 KV cache to 128 KiB/token.', t => { t.mark(); });
    s.step('LLaMA-3-70B (70.55B params): MLP reaches 80% of weights, vocabulary shrinks to 3%, and attention parity rises to T = 52.2k tokens.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Scaling width D from 4096 to 8192 shrinks the vocabulary share from 13% to 3% and doubles the long-context crossover.');
      t.mark();
    });
    s.step('Gemma-2-27B (27.23B, tied embeddings, F = 8D): wide FFW gives 86% MLP weights and pushes exact attention parity to T = 69.1k.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'When F/D = 8 (Gemma-2-27B) instead of 4, exact attention parity T = 69.1k is nearly double the 8D = 36.9k heuristic.');
      t.mark();
    });
    s.step('Mixtral-8×7B (46.70B total, 12.88B active): 8 experts put 96.6% of parameters in MLP while matching LLaMA-3-8B KV size (128 KiB/tok).', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'Mixtral achieves 5.8× the parameter count of LLaMA-3-8B at the exact same KV cache footprint and only 1.6× the FLOPs/token.');
      t.mark();
    });
    s.step('Takeaway (Sec 4.5): count MLP (3<i>DF</i>), QKVO (2<i>DH</i>(<i>N</i>+<i>K</i>)), and KV (2<i>SLKH</i>) first; add quadratic 12<i>LBT</i><sup>2</sup><i>NH</i> once context approaches 8<i>D</i>.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'Every architecture obeys the same four accounting equations verified in checks/ch04_checks.py.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 8: Appendix A Flash Attention Tiling and HBM vs SRAM I/O (Sec 4.7)
  // =========================================================================
  (function sceneFlashTiling() {
    const s = new Scene('#s-flash-tiling', {
      code: {
        title: 'FlashAttention Alg. 1 (book p. 50)',
        lang: 'py',
        lines: [
          ['1', 'for j in range(T_c):         # outer KV loop'],
          ['2', '  load K_j, V_j from HBM -> SRAM'],
          ['3', '  for i in range(T_r):       # inner Q loop'],
          ['4', '    load Q_i, O_i, l_i, m_i -> SRAM'],
          ['5', '    S_ij = Q_i @ K_j.T       # stays in SRAM'],
          ['6', '    update m_i, l_i, O_i online -> HBM'],
          ['7', '# FlashAttention-2: loops swapped'],
          ['8', 'for i in range(T_r):         # outer Q loop'],
          ['9', '  load Q_i; O_i stays in SRAM'],
          ['10', '  for j in range(T_c):       # inner KV loop'],
          ['11', '    load K_j, V_j; S_ij, O_i as above'],
          ['12', '  write O_i -> HBM           # once per i'],
        ],
        vars: { K_j: K.axisX, V_j: K.axisX, Q_i: K.act, O_i: K.comp, S_ij: K.hi },
      },
    });

    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Top-left: HBM bank holding Q, K, V, O (no N x N matrix!)
      F.panel(ctx, 26, 52, 412, 186, { color: K.opt, title: 'Off-chip HBM (slow: 0.81 to 2.8 TB/s, holds Q, K, V, O)' });

      // Draw Q, K, V, O tiled strips in HBM
      const tileJ = st < 1.5 ? 0 : st < 2.5 ? 1 : st < 3.5 ? 2 : 3;
      const tileI = tileJ;
      const outerQ = st >= 2.5;   // FlashAttention-2 order: outer i (row), inner j (column)
      const drawStrip = (x, y, lbl, col, activeIdx, nTiles) => {
        F.tx(ctx, lbl, x + 28, y - 10, { size: 12, color: col, bold: true });
        for (let k = 0; k < nTiles; k++) {
          const isAct = k === activeIdx;
          F.box(ctx, x, y + k * 28, 56, 24, `${lbl}_{${k + 1}}`, isAct ? K.hi : col, {
            fillAlpha: isAct ? 0.4 : 0.16, size: 11, bold: isAct,
          });
        }
      };
      drawStrip(46, 102, 'Q', K.act, tileI, 4);
      drawStrip(120, 102, 'K', K.axisX, tileJ, 4);
      drawStrip(194, 102, 'V', K.axisX, tileJ, 4);
      drawStrip(268, 102, 'O', K.comp, tileI, 4);

      // Crossed-out N x N HBM matrix (never materialized)
      F.box(ctx, 342, 108, 82, 82, '', K.comm, { fillAlpha: 0.08, dash: [4, 3] });
      F.tx(ctx, 'N × N', 383, 134, { size: 13, color: C.WHITE, bold: true });
      F.tx(ctx, 'Never in HBM', 383, 162, { size: 10.5, color: K.comm, bold: true });
      F.seg(ctx, 346, 112, 420, 186, K.comm, { width: 2.0 });
      F.seg(ctx, 420, 112, 346, 186, K.comm, { width: 2.0 });

      // Bottom-left: On-chip SRAM / TPU VMEM computing active [B_r, B_c] tile
      F.panel(ctx, 26, 264, 412, 192, { color: K.axisX, title: 'On-chip SRAM / TPU VMEM (fast, holds only active tile)' });
      // Streaming arrow HBM -> SRAM
      F.vec(ctx, 148, 238, 148, 264, K.axisX, { width: 2.4 });
      F.vec(ctx, 296, 264, 296, 238, K.comp, { width: 2.2 });

      F.box(ctx, 44, 304, 86, 56, `Q_{${tileI + 1}}`, K.act, { sub: 'B_{r} × d', size: 12.5, bold: true });
      F.box(ctx, 44, 372, 86, 56, `K_{${tileJ + 1}}, V_{${tileJ + 1}}`, K.axisX, { sub: 'B_{c} × d', size: 12, bold: true });
      F.vec(ctx, 130, 332, 168, 356, K.hi, { width: 2 });
      F.vec(ctx, 130, 400, 168, 376, K.hi, { width: 2 });

      F.box(ctx, 170, 322, 108, 90, '', K.hi, { fillAlpha: 0.3 });
      F.tx(ctx, `S_{${tileI + 1},${tileJ + 1}}`, 224, 344, { size: 13.5, color: C.WHITE, bold: true });
      F.tx(ctx, 'B_{r} × B_{c}', 224, 368, { size: 12, color: K.hi, bold: true });
      F.tx(ctx, 'local softmax', 224, 390, { size: 11.5, color: C.GREY_B });

      F.vec(ctx, 278, 367, 314, 367, K.comp, { width: 2 });
      F.box(ctx, 316, 314, 106, 106, '', K.comp, { fillAlpha: 0.25 });
      F.tx(ctx, `O_{${tileI + 1}}`, 369, 342, { size: 14, color: C.WHITE, bold: true });
      F.tx(ctx, 'm_{i}, l_{i}', 369, 368, { size: 12.5, color: K.comp, bold: true });
      F.tx(ctx, 'rescaled', 369, 392, { size: 11.5, color: C.GREY_B });

      // Right side: Tiled grid (4x4) + HBM Byte Reduction bar chart
      F.panel(ctx, 458, 52, 474, 404, { color: C.GREY_D, titleColor: C.GREY_A, title: 'HBM Traffic at N = 8192, d = 128, bf16 (Verified)' });

      // Top-right: 4x4 Tile execution map
      const gx0 = 486, gy0 = 96, gsz = 38;
      F.tx(ctx, outerQ ? 'Row by row: outer Q' : 'Column by column: outer KV', gx0 + 76, gy0 - 12, { size: 12, color: C.GREY_A, bold: true });
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const idx = outerQ ? r * 4 + c : c * 4 + r;
          const curIdx = outerQ ? tileI * 4 + tileJ : tileJ * 4 + tileI;
          const done = idx < curIdx;
          const active = idx === curIdx;
          const col = active ? K.hi : done ? K.comp : C.GREY_D;
          F.box(ctx, gx0 + c * (gsz + 3), gy0 + r * (gsz + 3), gsz, gsz, `${r + 1},${c + 1}`, col, {
            fillAlpha: active ? 0.45 : done ? 0.24 : 0.08, size: 11, font: 'mono', bold: active,
          });
        }
      }

      // Top-right summary of tile dimensions
      F.facts(ctx, 666, 94, 248, [
        ['Standard HBM', 'O(N² + Nd)', K.comm],
        ['Flash HBM', 'O(N²d² / M)', K.comp],
        ['Total FLOPs', '4 N² d (same)', K.axisY],
        ['HBM matrix', '0 bytes', K.axisX],
      ], { lh: 26, size: 12 });

      // Bottom-right: Bar comparison of HBM traffic (MB) at N=8192, d=128, bf16
      const bars = [
        { lbl: 'Standard (unfused)', mb: 545.3, col: K.comm, u: 1 },
        { lbl: 'FA-1 (256 KB SRAM)', mb: 205.5, col: K.ici, u: G(p, 2) },
        { lbl: 'FA-2 (256 KB SRAM)', mb: 138.4, col: K.axisY, u: G(p, 3) },
        { lbl: 'FA-2 (16 MB VMEM)', mb: 8.4, col: K.comp, u: G(p, 4) },
      ];
      bars.forEach((b, idx) => {
        const by = 286 + idx * 38;
        const bw = Math.max(8, (b.mb / 560) * 196 * clamp(b.u));
        F.fade(ctx, b.u, () => {
          F.tx(ctx, b.lbl, 636, by + 13, { size: 11.5, color: C.GREY_A, align: 'right', bold: true });
          F.box(ctx, 646, by, bw, 24, '', b.col, { fillAlpha: 0.36 });
          F.tx(ctx, `${b.mb.toFixed(1)} MB`, 646 + bw + 8, by + 13, { size: 12, color: b.col, align: 'left', bold: true });
        });
      });
    }, { st: 0 });

    F.title(s, 'Flash Attention Tiling: Streaming Blocks Through On-Chip SRAM / VMEM');
    const n = F.note(s, 'Standard attention writes the full [N,N] score matrix to HBM; Flash Attention computes [B_{r},B_{c}] tiles entirely on chip.');

    s.step('Algorithm 1 splits <i>Q</i>, <i>O</i> into <i>T</i><sub><i>r</i></sub> blocks of <i>B</i><sub><i>r</i></sub> rows and <i>K</i>, <i>V</i> into <i>T</i><sub><i>c</i></sub> blocks of <i>B</i><sub><i>c</i></sub> rows. The full <i>N</i>×<i>N</i> matrix is never written to HBM.', {
      hl: ['1', '2'], tok: ['K_j', 'V_j'], watch: { tile_j: 1, tile_i: 1, HBM_N2: '0 B' },
      trace: 'Load K<sub>1</sub>, V<sub>1</sub> [B<sub>c</sub>, d] from HBM → SRAM/VMEM',
    }, t => { t.mark(); });

    s.step('Inner loop loads <i>Q</i><sub><i>i</i></sub>, <i>O</i><sub><i>i</i></sub>, <i>l</i><sub><i>i</i></sub>, <i>m</i><sub><i>i</i></sub> and computes <i>S</i><sub><i>ij</i></sub> = <i>Q</i><sub><i>i</i></sub> <i>K</i><sub><i>j</i></sub><sup>T</sup> inside SRAM, keeping all intermediate softmax scores on chip.', {
      hl: ['3', '4', '5'], tok: ['Q_i', 'S_ij', 'O_i'], watch: { tile_j: 1, tile_i: 1, HBM_N2: '0 B' },
      trace: 'S₁₁ stays in SRAM; zero N² bytes cross HBM',
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Each tile computes local max m̃, local exp sum l̃, and rescales running output O_{i} in place.');
      t.mark();
    });

    s.step('As outer tile <i>j</i> advances, every <i>K</i><sub><i>j</i></sub>, <i>V</i><sub><i>j</i></sub> block updates all <i>Q</i><sub><i>i</i></sub> blocks; on 256 KB SRAM (<i>N</i> = 8192, <i>d</i> = 128), FA-1 cuts HBM I/O from 545 MB to 206 MB.', {
      hl: ['1', '6'], tok: ['K_j', 'O_i'], watch: { tile_j: 2, tile_i: 2, FA1_MB: '205.5' },
      trace: 'FA-1: 205.5 MB vs 545.3 MB std (2.7× less I/O)',
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Total FLOPs remain quadratic (4N^{2}d), but HBM bytes drop from O(N^{2}) to O(N^{2}d^{2} / M), raising arithmetic intensity.');
      t.mark();
    });

    s.step('Swapping the loops (FlashAttention-2, outer <i>Q</i> and inner <i>KV</i>) keeps <i>Q</i><sub><i>i</i></sub> and <i>O</i><sub><i>i</i></sub> resident in SRAM/VMEM, cutting 256 KB SRAM traffic to 138.4 MB.', {
      hl: ['8', '9', '10', '11'], tok: ['Q_i', 'K_j', 'O_i'], watch: { tile_i: 3, tile_j: 3, FA2_MB: '138.4' },
      trace: 'FA-2 pins Qᵢ, Oᵢ on chip → 138.4 MB (3.9× win)',
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'Keeping Q_{i} and O_{i} pinned in VMEM avoids repeated O_{i} reads/writes, as the book text on p. 50 describes.');
      t.mark();
    });

    s.step('With a 16 MB share of TPU VMEM, tiles grow large enough that FA-2 moves just 8.4 MB for <i>N</i> = 8192 (65× less HBM I/O than unfused 545.3 MB).', {
      hl: ['8', '12'], tok: ['Q_i', 'O_i'], watch: { tile_i: 4, tile_j: 4, VMEM_FA2: '8.4 MB', speedup_IO: '65.0x' },
      trace: '16 MB VMEM → 8.4 MB I/O (at 4Nd floor, 65×)',
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'With 16 MB VMEM, Flash Attention becomes compute-bound even at long contexts because HBM bytes approach the 4Nd floor.');
      t.mark();
    });
    s.done();
  })();

  // =========================================================================
  // SCENE 9: Online Softmax Merging & Flash VJP Identity (Sec 4.7 Appendix A)
  // =========================================================================
  (function sceneFlashOnlineVjp() {
    const s = new Scene('#s-flash-online-vjp');
    const L = F.layer(s, (ctx, p) => {
      const st = p.st;
      // Top panel: Online Softmax two-chunk exact merging (book p. 49)
      F.panel(ctx, 28, 52, 904, 198, {
        color: st < 2.5 ? K.act : C.GREY_D, titleColor: C.GREY_A,
        title: 'Part 1: Exact Online Softmax Across Contiguous Key Chunks K^{(1)} and K^{(2)}',
      });

      // Chunk 1 box
      F.box(ctx, 50, 92, 224, 96, '', K.act);
      F.tx(ctx, 'Chunk 1: Q · K^{(1)}', 162, 112, { size: 13.5, color: C.WHITE, bold: true });
      F.tx(ctx, 'M_{1} = max(s^{(1)})', 162, 138, { size: 12.5, color: K.act, bold: true });
      F.tx(ctx, 'L_{1} = Σ exp(s^{(1)} − M_{1})', 162, 164, { size: 12, color: C.GREY_A });

      // Chunk 2 box
      F.fade(ctx, clamp(0.45 + 0.55 * G(p, 1)), () => {
        F.box(ctx, 304, 92, 224, 96, '', K.axisX);
        F.tx(ctx, 'Chunk 2: Q · K^{(2)}', 416, 112, { size: 13.5, color: C.WHITE, bold: true });
        F.tx(ctx, 'M_{2} = max(s^{(2)})', 416, 138, { size: 12.5, color: K.axisX, bold: true });
        F.tx(ctx, 'L_{2} = Σ exp(s^{(2)} − M_{2})', 416, 164, { size: 12, color: C.GREY_A });
      });

      // Arrows to combined online state
      const uMerge = G(p, 2);
      F.fade(ctx, uMerge, () => {
        F.vec(ctx, 274, 140, 302, 140, K.hi, { width: 2.2 });
        F.vec(ctx, 528, 140, 566, 140, K.hi, { width: 2.2 });
      });

      // Combined result box
      F.fade(ctx, clamp(0.4 + 0.6 * G(p, 2)), () => {
        F.box(ctx, 568, 86, 344, 108, '', K.comp);
        F.tx(ctx, 'Exact Rescaled Merge (M = max(M_{1}, M_{2}))', 740, 108, { size: 12.5, color: C.WHITE, bold: true });
        F.tx(ctx, 'L_{new} = e^{M_{1}−M} L_{1} + e^{M_{2}−M} L_{2}', 740, 136, { size: 12, color: K.comp, bold: true });
        F.tx(ctx, 'O_{new} = (e^{M_{1}−M} L_{1} O_{1} + e^{M_{2}−M} P_{2} V_{2}) / L_{new}', 740, 166, { size: 11.5, color: C.GREY_A });
      });
      F.tx(ctx, 'Verified error vs dense softmax (non-dividing Br=11, Bc=13, causal & non-causal): 6.66e-16', 480, 224, {
        size: 12.5, color: K.comp, bold: true,
      });

      // Bottom panel: Flash VJP Contraction Identity (book p. 50)
      F.panel(ctx, 28, 266, 904, 194, {
        color: st >= 2.5 ? K.hi : C.GREY_D, titleColor: C.GREY_A,
        title: 'Part 2: Flash VJP Identity (Eliminating the Sequence-Length Contraction, Book p. 50)',
      });

      // Left: Naive backward needs full sequence contraction over j (size S)
      F.fade(ctx, clamp(0.4 + 0.6 * G(p, 3)), () => {
        F.box(ctx, 52, 310, 344, 96, '', K.comm);
        F.tx(ctx, 'Naive: Σ_{j=1}^{S} S_{ij} · dS_{ij}', 224, 334, { size: 14, color: C.WHITE, bold: true });
        F.tx(ctx, 'Contracts over full key length S', 224, 362, { size: 12, color: K.comm, bold: true });
        F.tx(ctx, 'Blocks tile-local backward pass', 224, 386, { size: 12, color: C.GREY_B });
      });

      // Center identity arrow
      F.fade(ctx, G(p, 4), () => {
        F.vec(ctx, 404, 358, 502, 358, K.hi, { width: 3, u: G(p, 4) });
        F.tx(ctx, 'dS_{ij} = dO_{i}·V_{j}', 453, 336, { size: 11.5, color: K.hi, bold: true });
        F.tx(ctx, 'Σ_{j} S_{ij} V_{jd} = O_{id}', 453, 380, { size: 11.5, color: K.comp, bold: true });
      });

      // Right: Flash VJP uses local depth contraction over d (size H)
      F.fade(ctx, G(p, 4), () => {
        F.box(ctx, 510, 310, 400, 96, '', K.comp);
        F.tx(ctx, 'Flash VJP: D_{i} = Σ_{d=1}^{H} dO_{id} · O_{id}', 710, 334, { size: 14, color: C.WHITE, bold: true });
        F.tx(ctx, 'Contracts only over local head dim d (H = 128)', 710, 360, { size: 12, color: K.comp, bold: true });
        F.tx(ctx, 'd(q_{i}·k_{j}) = τ S_{ij} (dS_{ij} − D_{i})  [τ = 1/√d]', 710, 386, { size: 12, color: C.GREY_A });
      });

      F.fade(ctx, G(p, 4), () => {
        F.tx(ctx, 'End-to-end Flash VJP vs jax.grad: max err dQ = 8.94e-08, dK = 5.96e-08, dV = 0.00e+00 (fp32)', 480, 434, {
          size: 12.5, color: K.axisY, bold: true,
        });
      });
    }, { st: 0 });

    F.title(s, 'Online Softmax Rescaling and the Sequence-Local Flash VJP Identity');
    const n = F.note(s, 'Because exp(a + b) = exp(b)·exp(a), local softmax statistics (M_{1}, L_{1}) and (M_{2}, L_{2}) combine exactly with zero approximation.');

    s.step('Chunk 1 computes local max <i>M</i><sub>1</sub> and shifted sum <i>L</i><sub>1</sub> = Σ exp(<i>Q</i>·<i>K</i><sup>(1)</sup> − <i>M</i><sub>1</sub>) using only <i>O</i>(<i>B</i><sub><i>r</i></sub>) memory for running statistics.', t => { t.mark(); });
    s.step('Chunk 2 computes its own local max <i>M</i><sub>2</sub> and <i>L</i><sub>2</sub> = Σ exp(<i>Q</i>·<i>K</i><sup>(2)</sup> − <i>M</i><sub>2</sub>); note book p. 49 has a print typo writing <i>K</i><sup>1</sup> in <i>L</i><sup>2</sup>.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      F.say(t, n, 'Each chunk subtracts its own local max for numerical stability before the exact rescaling step.');
      t.mark();
    });
    s.step('Multiplying each chunk by exp(<i>M</i><sub><i>k</i></sub> − max(<i>M</i><sub>1</sub>, <i>M</i><sub>2</sub>)) aligns both bases to the global max, reproducing dense attention to 6.66e-16.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      F.say(t, n, 'Rescaling both denominator L and numerator L·O by exp(M_{old} − M_{new}) makes online softmax algebraically exact.');
      t.mark();
    });
    s.step('In the backward pass, <i>d</i>(<i>q</i><sub><i>i</i></sub>·<i>k</i><sub><i>j</i></sub>) = τ (<i>dS</i><sub><i>ij</i></sub> − Σ<sub><i>j</i></sub> <i>S</i><sub><i>ij</i></sub> <i>dS</i><sub><i>ij</i></sub>) <i>S</i><sub><i>ij</i></sub> (τ = 1/√<i>d</i>) appears to need a contraction over the full sequence <i>S</i>.', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      F.say(t, n, 'The sum over j needs every key tile, so a backward pass that works one tile at a time cannot finish it.');
      t.mark();
    });
    s.step('Replacing Σ<sub><i>j</i></sub> <i>S</i><sub><i>ij</i></sub> <i>dS</i><sub><i>ij</i></sub> with the local dot product <i>D</i><sub><i>i</i></sub> = <i>dO</i><sub><i>i</i></sub> · <i>O</i><sub><i>i</i></sub> makes Flash backward and Ring Attention fully block-local.', t => {
      t.to(L, { st: 4 }, { dur: 0.85 });
      F.say(t, n, 'Substituting dS_{ij} = Σ_{d} dO_{id} V_{jd} and swapping sums turns Σ_{j} S_{ij} V_{jd} into the already-computed output O_{id}.');
      t.mark();
    });
    s.done();
  })();

  Companion.applyOnly();
})();
