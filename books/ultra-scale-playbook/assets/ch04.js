/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 4 animated scenes.
 * Nine real-figure animated scenes (40 steps total) covering tiles 25 to 28:
 *   1. #s-cp-wall          : 8B long-context activation wall (16K to 128K, TP=2 CP=1 vs CP=4)
 *   2. #s-cp-block         : Full-model CP vs TP+SP Transformer block communication map
 *   3. #s-ring-fwd         : Ring Attention forward pass with side-by-side code & KV circulation
 *   4. #s-online-softmax   : Online softmax rescaling walkthrough vs naive chunk averaging
 *   5. #s-ring-bwd         : Ring Attention backward pass circulating (K, V, dK, dV)
 *   6. #s-causal-imbalance : Contiguous 16x16 causal mask and 4-GPU straggler timeline
 *   7. #s-zigzag           : Zig-Zag 2*CP symmetric chunk pairing and step-by-step balance
 *   8. #s-ag-vs-ring       : AllGather KV vs Ring P2P overlap timelines and HBM trade-off
 *   9. #s-overlap-roofline : Ring Attention compute-to-comm crossover (NVLink vs IB, GQA)
 * Requires engine/scene.js, assets/fig.js, and assets/ch04-data.js (window.CH04).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig;
  const K = F.K;
  const D = window.CH04;
  if (!D) return;

  /* ================================================================
   * Scene 1 (#s-cp-wall): 8B Long-Context Activation Wall (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-cp-wall');
    F.title(s, '8B Transformer memory across sequence length: why CP is required');
    const n = F.note(s, 'At 16K tokens without recomputation, TP=2 CP=1 still overflows 80 GB HBM (100.5 GB); CP=4 brings it to 73.1 GB.');

    const W1 = D.c1_activation_wall;
    const bySeq = {};
    W1.rows.forEach(r => { bySeq[r.seq] = r; });

    const states = [
      {
        tag: 'seq = 16,384 (FlashAttn, no recomp)',
        maxGB: 220, yt: [0, 40, 80, 120, 160, 200], hi: 2,
        bars: [
          { label: 'No Par', sub: '1 GPU', param: 16, grad: 16, opt: 96, act: bySeq[16384].act_fa_gb },
          { label: 'TP=2 CP=1', sub: '2 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[16384].act_fa_tp2_cp1_gb },
          { label: 'TP=2 CP=4', sub: '8 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[16384].act_fa_tp2_cp4_gb },
          { label: 'TP=2 CP=8', sub: '16 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[16384].act_fa_tp2_cp8_gb },
        ],
        facts: [
          ['Sequence len', '16,384 tok', K.act],
          ['Static (TP=2)', '64.0 GB', K.param],
          ['Act (TP2/CP1)', '36.5 GB', K.oom],
          ['Act (TP2/CP4)', '9.1 GB', K.ok],
          ['CP savings', '4.0x on act', K.ok],
        ],
      },
      {
        tag: 'seq = 65,536 (FlashAttn, no recomp)',
        maxGB: 440, yt: [0, 80, 160, 240, 320, 400], hi: 2,
        bars: [
          { label: 'No Par', sub: '1 GPU', param: 16, grad: 16, opt: 96, act: bySeq[65536].act_fa_gb },
          { label: 'TP=2 CP=1', sub: '2 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[65536].act_fa_tp2_cp1_gb },
          { label: 'TP=2 CP=4', sub: '8 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[65536].act_fa_tp2_cp4_gb },
          { label: 'TP=2 CP=8', sub: '16 GPUs', param: 8, grad: 8, opt: 48, act: bySeq[65536].act_fa_tp2_cp8_gb },
        ],
        facts: [
          ['Sequence len', '65,536 tok', K.act],
          ['Act (No Par)', '292.1 GB', K.oom],
          ['Act (TP2/CP1)', '146.0 GB', K.oom],
          ['Act (TP2/CP4)', '36.5 GB', K.hi],
          ['Act (TP2/CP8)', '18.3 GB', K.ok],
        ],
      },
      {
        tag: 'seq = 131,072 (128K: FlashAttn vs Full Recomp)',
        maxGB: 380, yt: [0, 80, 160, 240, 320], hi: 3,
        bars: [
          { label: 'TP2 CP1', sub: 'no recomp', param: 8, grad: 8, opt: 48, act: bySeq[131072].act_fa_tp2_cp1_gb },
          { label: 'TP2 CP4', sub: 'no recomp', param: 8, grad: 8, opt: 48, act: bySeq[131072].act_fa_tp2_cp4_gb },
          { label: 'TP2 CP1', sub: 'full recomp', param: 8, grad: 8, opt: 48, act: bySeq[131072].act_recomp_tp2_cp1_gb },
          { label: 'TP2 CP4', sub: 'full recomp', param: 8, grad: 8, opt: 48, act: bySeq[131072].act_recomp_tp2_cp4_gb },
        ],
        facts: [
          ['Sequence len', '131,072 tok', K.act],
          ['Boundary act', '34.36 GB', K.oom],
          ['TP2 CP1 rec', '81.2 GB OOM', K.oom],
          ['TP2 CP4 rec', '68.3 GB OK', K.ok],
          ['Recomp act', '4.29 GB', K.ok],
        ],
      },
      {
        tag: 'Linear activation scaling with sequence length (b=1)',
        maxGB: 165, yt: [0, 20, 40, 60, 80, 100, 120, 140, 160], hi: 2,
        bars: [
          { label: '4K', sub: 'TP2 CP4', param: 8, grad: 8, opt: 48, act: bySeq[4096].act_fa_tp2_cp4_gb },
          { label: '16K', sub: 'TP2 CP4', param: 8, grad: 8, opt: 48, act: bySeq[16384].act_fa_tp2_cp4_gb },
          { label: '64K', sub: 'TP2 CP4', param: 8, grad: 8, opt: 48, act: bySeq[65536].act_fa_tp2_cp4_gb },
          { label: '128K', sub: 'TP2 CP4', param: 8, grad: 8, opt: 48, act: bySeq[131072].act_fa_tp2_cp4_gb },
        ],
        facts: [
          ['Static state', '64.0 GB', K.param],
          ['CP shards act', '1 / CP', K.ok],
          ['CP shards W', 'No (1.0x)', K.dim],
          ['Combine with', 'ZeRO / TP', K.comm],
          ['At 128K + rec', '68.3 GB OK', K.ok],
        ],
      },
    ];

    function drawCpMemBars(ctx, bars, o) {
      const x = o.x, y = o.y, w = o.w, h = o.h, maxGB = o.maxGB, hbmCap = o.hbmCap;
      const segs = [
        { key: 'param', name: 'Params', color: K.param },
        { key: 'grad', name: 'Grads', color: K.grad },
        { key: 'opt', name: 'Opt states', color: K.opt },
        { key: 'act', name: 'Activations', color: K.act },
      ];
      const Y = v => y + h - F.clamp(v / maxGB, 0, 1.03) * h;
      for (const v of o.yt) {
        const yy = Y(v);
        F.seg(ctx, x, yy, x + w, yy, '#1d2029', { width: 1 });
        F.tx(ctx, `${v}`, x - 8, yy, { size: 12, color: C.GREY_C, align: 'right', font: 'mono' });
      }
      F.seg(ctx, x, y + h, x + w, y + h, C.GREY_C, { width: 1.4 });
      F.seg(ctx, x, y, x, y + h, C.GREY_C, { width: 1.4 });
      ctx.save(); ctx.translate(x - 46, y + h / 2); ctx.rotate(-Math.PI / 2);
      F.tx(ctx, 'Memory per GPU (GB)', 0, 0, { size: 12.5, color: C.GREY_B });
      ctx.restore();

      const n = bars.length, gap = 28, bw = 78;
      const x0 = x + (w - (n * bw + (n - 1) * gap)) / 2;
      const yCap = Y(hbmCap);

      bars.forEach((b, i) => {
        const bx = x0 + i * (bw + gap);
        let acc = 0;
        const isHi = o.highlightIdx === i;
        segs.forEach(sg => {
          const val = b[sg.key] || 0;
          if (val <= 0.001) return;
          const yTop = Y(acc + val), yBot = Y(acc);
          ctx.save();
          ctx.globalAlpha = isHi ? 0.92 : 0.78;
          ctx.fillStyle = sg.color;
          ctx.fillRect(bx, yTop, bw, Math.max(0, yBot - yTop));
          ctx.globalAlpha = 1;
          ctx.strokeStyle = '#090b10'; ctx.lineWidth = 1;
          ctx.strokeRect(bx, yTop, bw, Math.max(0, yBot - yTop));
          ctx.restore();
          acc += val;
        });
        const oom = acc > hbmCap;
        const yTopBar = Y(acc);
        if (isHi) {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2;
          ctx.strokeRect(bx - 2, yTopBar - 2, bw + 4, y + h - yTopBar + 4); ctx.restore();
        }
        const totStr = acc >= 100 ? `${Math.round(acc)} GB` : `${acc.toFixed(1)} GB`;
        // Keep labels >= 16 px clear of the 80 GB HBM dashed line
        const nearCapBelow = !oom && (yTopBar - yCap) < 26;
        const nearCapAbove = oom && (yCap - yTopBar) < 22;
        if (nearCapBelow) {
          // Place high-contrast dark pill inside upper bar, >= 16 px below 80 GB line
          const pillY = Math.max(yCap + 18, yTopBar + 16);
          ctx.save(); ctx.fillStyle = 'rgba(9,11,16,0.88)';
          F.rrect(ctx, bx + 5, pillY - 9, bw - 10, 18, 4); ctx.fill(); ctx.restore();
          F.tx(ctx, totStr, bx + bw / 2, pillY, { size: 11.5, color: K.ok, font: 'mono', bold: true });
        } else {
          const labelY = nearCapAbove ? Math.min(yCap - 16, yTopBar - 12) : Math.max(y - 10, yTopBar - 12);
          F.tx(ctx, totStr, bx + bw / 2, labelY, { size: 12, color: oom ? K.oom : C.WHITE, font: 'mono', bold: oom });
          if (oom) {
            F.box(ctx, bx + bw / 2 - 22, labelY - 27, 44, 16, 'OOM', K.oom, { size: 10.5, bold: true, fillAlpha: 0.28, radius: 4 });
          }
        }
        F.tx(ctx, b.label, bx + bw / 2, y + h + 15, { size: 12.5, color: isHi ? K.hi : C.GREY_A, bold: isHi });
        if (b.sub) F.tx(ctx, b.sub, bx + bw / 2, y + h + 30, { size: 11, color: C.GREY_C });
      });

      // HBM capacity limit line + label anchored cleanly in right gutter outside bars
      F.seg(ctx, x, yCap, x + w + 8, yCap, K.oom, { width: 2, dash: [7, 5] });
      F.tx(ctx, '80 GB HBM', x + w + 12, yCap, { size: 11.5, color: K.oom, align: 'left', bold: true });

      segs.forEach((sg, idx) => {
        const yy = o.legendY + idx * 24;
        ctx.save(); ctx.fillStyle = sg.color; ctx.fillRect(o.legendX, yy - 6, 13, 13); ctx.restore();
        F.tx(ctx, sg.name, o.legendX + 20, yy + 1, { size: 12.5, color: C.GREY_A, align: 'left' });
      });
    }

    const L = F.layer(s, (ctx, p) => {
      const idx = Math.min(3, Math.max(0, Math.round(p.st)));
      const st = states[idx];
      F.tx(ctx, st.tag, 355, 56, { size: 13.5, color: K.hi, bold: true });
      drawCpMemBars(ctx, st.bars, {
        x: 78, y: 80, w: 486, h: 318,
        maxGB: st.maxGB, hbmCap: 80,
        yt: st.yt, highlightIdx: st.hi, legendX: 594, legendY: 84,
      });
      F.facts(ctx, 686, 210, 252, st.facts, {
        title: '8B Memory Budget', size: 11.5, lh: 24, color: K.cp,
      });
    }, { st: 0 });

    s.step('At 16K tokens without activation recomputation, 8B static states plus FlashAttention activations push TP=2 CP=1 to 100.5 GB (OOM), while adding CP=4 cuts activations 4× to 9.1 GB so total memory fits at 73.1 GB.', t => {
      t.set(L, { st: 0 });
    });
    s.step('At 64K tokens, linear activations quadruple to 292.1 GB unsharded (146.0 GB under TP=2 CP=1); CP=4 cuts them to 36.5 GB, showing that CP scales activations as 1/CP while leaving static weights untouched.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'At 64K tokens, FlashAttention activations hit 292.1 GB unsharded; CP divides activations by 1/CP while static states stay constant.');
    });
    s.step('At 128K tokens, even full activation recomputation leaves 34.36 GB of layer-boundary inputs (17.18 GB at TP=2 CP=1, totaling 81.2 GB OOM); adding CP=4 shrinks boundary inputs to 4.29 GB so the model fits at 68.3 GB.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Even under full recomputation (~30% compute cost), 128K boundary activations need CP=4 to drop from 17.2 GB to 4.3 GB and fit.');
    });
    s.step('Across 4K to 128K tokens, Context Parallelism is the orthogonal axis dedicated to sequence length: combine CP with TP, ZeRO, or PP when static parameters also need sharding.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'CP shards every activation along s/CP across the full model, pairing cleanly with TP and ZeRO for 128K to 1M contexts.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 2 (#s-cp-block): Full-Model CP vs TP+SP Transformer Block (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-cp-block');
    F.title(s, 'Transformer block sharding: TP + SP regions vs full-model Context Parallelism');
    const n = F.note(s, 'TP+SP re-gathers the full sequence s entering Attention and MLP; CP keeps every activation sharded at s/CP.');

    const L = F.layer(s, (ctx, p) => {
      const lx = 44, lw = 380, rx = 472, rw = 446;
      F.panel(ctx, lx, 50, lw, 408, { title: 'TP + SP (Ch 3)', color: K.tp, fill: K.tp, fillAlpha: 0.04 });
      F.panel(ctx, rx, 50, rw, 408, { title: 'Context Parallelism (Ch 4)', color: K.cp, fill: K.cp, fillAlpha: 0.04 });

      const layersLeft = [
        { y: 398, h: 42, lbl: 'Input X', sub: 'shape (b, s/TP, h)', col: K.act },
        { y: 340, h: 38, lbl: 'RMSNorm (SP)', sub: 'local s/TP · AllGather g -> s', col: K.tp },
        { y: 266, h: 50, lbl: 'Attention (TP)', sub: 'full seq s · hidden h/TP', col: K.oom },
        { y: 204, h: 38, lbl: 'RMSNorm (SP)', sub: 'ReduceScatter g* -> s/TP', col: K.tp },
        { y: 132, h: 50, lbl: 'SwiGLU MLP (TP)', sub: 'full seq s · hidden h/TP', col: K.oom },
      ];
      layersLeft.forEach((b, i) => {
        F.box(ctx, lx + 26, b.y, lw - 52, b.h, b.lbl, b.col, { sub: b.sub, size: 12.5, subSize: 11 });
        if (i < layersLeft.length - 1) {
          const nxt = layersLeft[i + 1];
          F.vec(ctx, lx + lw / 2, b.y - 2, lx + lw / 2, nxt.y + nxt.h + 2, C.GREY_B, { width: 1.6, head: 6.5 });
        }
      });

      const tokIndHi = F.W(p, 1);
      const attnHi = F.W(p, 2);
      const bwdHi = F.G(p, 3);

      const layersRight = [
        { y: 398, h: 42, lbl: 'Input X_{r}', sub: 'shape (b, s/CP, h)', col: K.act, kind: 'in' },
        { y: 340, h: 38, lbl: 'RMSNorm', sub: 'token-wise · 0 comm (s/CP)', col: tokIndHi > 0.3 ? K.ok : K.cp, kind: 'tok' },
        { y: 266, h: 50, lbl: 'Attention (Ring / AG)', sub: 'Q_{r} local · KV exchanged across CP', col: attnHi > 0.3 ? K.hi : K.comm, kind: 'attn' },
        { y: 204, h: 38, lbl: 'RMSNorm', sub: 'token-wise · 0 comm (s/CP)', col: tokIndHi > 0.3 ? K.ok : K.cp, kind: 'tok' },
        { y: 132, h: 50, lbl: 'SwiGLU MLP', sub: 'token-wise · 0 comm (s/CP)', col: tokIndHi > 0.3 ? K.ok : K.cp, kind: 'tok' },
      ];
      layersRight.forEach((b, i) => {
        const bw = 276;
        const bx = rx + 20;
        const wLine = (b.kind === 'tok' && tokIndHi > 0.3) || (b.kind === 'attn' && attnHi > 0.3) ? 2.5 : 1.6;
        F.box(ctx, bx, b.y, bw, b.h, b.lbl, b.col, { sub: b.sub, size: 12.5, subSize: 11, width: wLine, font: 'math' });
        if (i < layersRight.length - 1) {
          const nxt = layersRight[i + 1];
          F.vec(ctx, bx + bw / 2, b.y - 2, bx + bw / 2, nxt.y + nxt.h + 2, C.GREY_B, { width: 1.6, head: 6.5 });
        }
      });

      // Right annotation column inside CP panel
      const ax = rx + 312, aw = 118;
      F.fade(ctx, 0.35 + 0.65 * tokIndHi, () => {
        F.box(ctx, ax, 132, aw, 50, 'No comm', K.ok, { sub: 'per-token op', size: 12, subSize: 10.5 });
        F.box(ctx, ax, 340, aw, 38, 'No comm', K.ok, { sub: 'local norm', size: 12, subSize: 10.5 });
      });
      F.fade(ctx, 0.35 + 0.65 * attnHi, () => {
        F.box(ctx, ax, 266, aw, 50, 'KV exchange', K.comm, { sub: 'Ring or AG', size: 12, subSize: 10.5 });
        F.vec(ctx, rx + 298, 291, ax - 3, 291, K.comm, { width: 2, head: 6.5 });
      });
      F.fade(ctx, bwdHi, () => {
        F.box(ctx, rx + 20, 90, rw - 40, 28, 'Backward: AllReduce weight grads across CP group (like DP)', K.grad, { size: 11.5, fillAlpha: 0.22 });
      });
      F.tx(ctx, 'TP regions hold full s', lx + lw / 2, 102, { size: 12, color: K.oom, bold: true });
    }, { st: 0 });

    s.step('Under TP + SP, AllGather restores the full sequence length s entering Attention and MLP; under Context Parallelism, the sequence stays split at s/CP through every module of the Transformer block.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Token-independent modules (RMSNorm, linear projections, SwiGLU MLP, and residuals) operate on each token independently, so sharding s/CP adds zero activation communication in those layers.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'RMSNorm, linear projections, and MLP act per token: sharding s/CP requires zero activation collectives there.');
    });
    s.step('Attention is the sole exception: every local query shard Q_r needs access to keys and values from all other sequence shards (or all prior tokens under causal masking).', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Only Attention couples positions across the sequence, requiring KV exchange via Ring Attention or AllGather.');
    });
    s.step('Because each CP rank holds identical layer weights and processes distinct sequence slices, backward synchronizes weight gradients across the CP group via AllReduce just like Data Parallelism.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Just like DP, weight gradients computed on different sequence shards are synchronized with an AllReduce across CP.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 3 (#s-ring-fwd): Ring Attention Forward with Side-by-Side Code (6 steps)
   * ================================================================ */
  (function () {
    const code = {
      title: 'Ring Attention forward (rank r)',
      lang: 'py',
      vars: { Q: C.BLUE, K: C.ORANGE, V: C.ORANGE, O: C.TEAL, m: C.YELLOW, l: C.GREEN, step: C.GOLD },
      lines: [
        ['1', 'O, m, l = zeros, -inf, zeros'],
        ['2', 'cur_K, cur_V = K_local, V_local'],
        ['3', 'for step in range(CP):'],
        ['4', '  if step < CP - 1:'],
        ['5', '    req = isend_irecv(cur_K, cur_V)'],
        ['6', '  O, m, l = online_attn(Q, cur_K, cur_V)'],
        ['7', '  if step < CP - 1:'],
        ['8', '    cur_K, cur_V = req.wait()'],
        ['9', 'O = O / l;  LSE = m + log(l)'],
      ],
    };
    const s = new Scene('#s-ring-fwd', { code });
    F.title(s, 'Discovering Ring Attention: stationary Q with overlapped KV ring circulation');
    const n = F.note(s, 'Step 1/4: every GPU launches async send of its local K,V while computing Attn(Q_i, K_i, V_i).');

    const L = F.layer(s, (ctx, p) => {
      const stepIdx = Math.min(3, Math.max(0, Math.floor(p.step)));
      const transit = p.transit;
      const doneFinal = p.doneFinal > 0.5;

      F.ringAttn(ctx, {
        cx: 268, cy: 256, r: 132, nGpus: 4,
        step: stepIdx, u: transit, showOnline: true,
      });

      // Right-hand live ring schedule matrix (4 GPUs x 4 steps)
      const mx = 526, my = 86, mw = 406, mh = 236;
      F.panel(ctx, mx, my, mw, mh, {
        title: 'Per-GPU KV tiles processed across ring steps',
        color: C.GREY_D, titleColor: C.WHITE, fill: K.fwd, fillAlpha: 0.03,
      });
      const colW = 76, rowH = 38, gx0 = mx + 80, gy0 = my + 48;
      for (let k = 0; k < 4; k++) {
        F.tx(ctx, `Step ${k + 1}`, gx0 + k * colW + colW / 2, gy0 - 12, {
          size: 11.5, color: k === stepIdx && !doneFinal ? K.hi : C.GREY_B, bold: k === stepIdx && !doneFinal,
        });
      }
      for (let g = 0; g < 4; g++) {
        const ry = gy0 + g * (rowH + 6);
        F.tx(ctx, `GPU ${g}`, mx + 40, ry + rowH / 2, { size: 12, color: K.GPU[g], bold: true });
        for (let k = 0; k < 4; k++) {
          const kv = ((g - k) % 4 + 4) % 4;
          const active = k === stepIdx && !doneFinal;
          const past = k < stepIdx || doneFinal;
          const cx = gx0 + k * colW;
          if (active || past) {
            F.box(ctx, cx + 3, ry, colW - 6, rowH, `Q_{${g}}·K_{${kv}}`, active ? K.hi : K.ok, {
              size: 11.5, font: 'math', fillAlpha: active ? 0.28 : 0.14, width: active ? 2.1 : 1.2,
            });
          } else {
            F.box(ctx, cx + 3, ry, colW - 6, rowH, 'pending', C.GREY_D, {
              size: 10.5, fillAlpha: 0.05, textColor: C.GREY_C,
            });
          }
        }
      }

      // Live memory & overlap facts below matrix
      F.facts(ctx, mx, 342, mw, [
        ['Ring P2P hops', `${Math.min(3, stepIdx + (transit > 0.2 ? 1 : 0))} / 3`, K.comm],
        ['KV chunks in HBM', '2 of 4 (curr + recv)', K.ok],
        ['Output state', doneFinal ? 'O / l finalized' : 'running (O, m, l)', doneFinal ? K.ok : K.hi],
      ], { title: 'Ring step telemetry (CP = 4)', size: 11.5, lh: 23, color: K.comm });
    }, { step: 0, transit: 0, doneFinal: 0 });

    s.step(
      'Step 1 of 4: every GPU begins with its local shard (Q_i, K_i, V_i), launches a non-blocking send of (K_i, V_i) clockwise, and computes local online attention in parallel.',
      { hl: ['1', '2', '3', '5', '6'], tok: ['Q', 'K', 'V', 'step'], watch: { step: '0 / 3', active: 'Q_r · K_r', kv_buf: '2 chunks' }, trace: 'GPU 0..3: isend(K_i, V_i) || online_attn(Q_i, K_i, V_i)' },
      t => {
        t.set(L, { step: 0, transit: 0, doneFinal: 0 });
      }
    );
    s.step(
      'While local attention executes on the Tensor Cores, the four (K, V) packets travel clockwise around the ring; req.wait() completes with zero stall when transfer time is shorter than compute.',
      { hl: ['5', '8'], tok: ['K', 'V'], watch: { step: '0 -> 1', transit: 'in flight', stall: '0 ms (hidden)' }, trace: 'K_0,V_0 -> GPU 1 | K_1,V_1 -> GPU 2 | K_2,V_2 -> GPU 3 | K_3,V_3 -> GPU 0' },
      t => {
        t.to(L, { transit: 0.5 }, { dur: 0.9 });
        F.say(t, n, 'Non-blocking P2P sends circulate every KV shard one hop clockwise while local attention runs.');
        t.mark();
      }
    );
    s.step(
      'Step 2 of 4: each GPU receives its neighbor’s KV shard, launches the second async hop, and merges the new attention block into running (O, m, l) via online softmax.',
      { hl: ['3', '5', '6'], tok: ['Q', 'K', 'V', 'O', 'm', 'l', 'step'], watch: { step: '1 / 3', active: 'Q_r · K_(r-1)', tiles: '2 / 4' }, trace: 'GPU 0 merges (K_3,V_3); GPU 1 merges (K_0,V_0); GPU 2 merges (K_1,V_1)' },
      t => {
        t.to(L, { transit: 0.96 }, { dur: 0.45 });
        t.then();
        t.set(L, { step: 1, transit: 0 });
        t.then();
        t.to(L, { transit: 0.5 }, { dur: 0.65 });
        F.say(t, n, 'Step 2/4: each rank merges its 1-hop neighbor KV into (O, m, l) while prefetching the next hop.');
        t.mark();
      }
    );
    s.step(
      'Step 3 of 4: 2-hop KV shards arrive and merge into every GPU’s running statistics while the third and final P2P ring hop runs asynchronously.',
      { hl: ['3', '5', '6'], tok: ['O', 'm', 'l', 'step'], watch: { step: '2 / 3', active: 'Q_r · K_(r-2)', tiles: '3 / 4' }, trace: '3 of 4 KV blocks merged on every GPU; final P2P hop in flight' },
      t => {
        t.to(L, { transit: 0.96 }, { dur: 0.45 });
        t.then();
        t.set(L, { step: 2, transit: 0 });
        t.then();
        t.to(L, { transit: 0.5 }, { dur: 0.65 });
        F.say(t, n, 'Step 3/4: 2-hop KV chunks merge while the final (CP - 1 = 3rd) P2P send travels.');
        t.mark();
      }
    );
    s.step(
      'Step 4 of 4 (step = CP − 1): the outgoing send guard skips communication because every rank now holds its fourth and final KV shard, completing all 4 tiles.',
      { hl: ['4', '6'], tok: ['Q', 'K', 'V', 'step'], watch: { step: '3 / 3', comm: 'skipped', tiles: '4 / 4' }, trace: 'step == CP - 1: no send launched; merge final 3-hop KV shard' },
      t => {
        t.to(L, { transit: 0.96 }, { dur: 0.55 });
        t.then();
        t.set(L, { step: 3, transit: 0, doneFinal: 0 });
        F.say(t, n, 'Step 4/4: no P2P send needed on the last step; every GPU finishes all 4 KV shards.');
        t.mark();
      }
    );
    s.step(
      'Final normalization divides accumulated O by running denominator l and stores scalar log-sum-exp LSE = m + log(l) per query token so backward never stores the s × s score matrix.',
      { hl: ['9'], tok: ['O', 'm', 'l'], watch: { output: 'O / l exact', saved: 'LSE (s/CP)', err_fp64: '5.55e-16' }, trace: 'O_r = acc_r / l_r;  LSE_r = m_r + log(l_r)  (matches dense SDPA)' },
      t => {
        t.to(L, { doneFinal: 1 }, { dur: 0.6 });
        F.say(t, n, 'Dividing O / l produces the exact global attention output with only 2 KV chunks in HBM at once.');
        t.mark();
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 4 (#s-online-softmax): Online Softmax Rescaling Walkthrough (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-online-softmax');
    F.title(s, 'Online softmax rescaling merges KV chunks without materializing s × s scores');
    const n = F.note(s, 'Chunk 0 arrives with logits [1.0, 2.0]: local max m_0 = 2.0, denominator l_0 = 1.368, local output = 17.31.');

    const OS = D.c3_online_softmax;
    const L = F.layer(s, (ctx, p) => {
      // Top input cards: Chunk 0 (GPU 0) and Chunk 1 (GPU 1)
      F.panel(ctx, 36, 58, 390, 122, { title: 'Chunk 0 (keys 0, 1)', color: K.fwd, fill: K.fwd, fillAlpha: 0.05 });
      F.box(ctx, 56, 92, 165, 36, 's_{0} = 1.0,  v_{0} = 10', K.fwd, { size: 12, font: 'math' });
      F.box(ctx, 238, 92, 165, 36, 's_{1} = 2.0,  v_{1} = 20', K.fwd, { size: 12, font: 'math' });
      F.tx(ctx, `m_{0} = 2.00   l_{0} = ${OS.chunk0.l.toFixed(3)}   O_{0,loc} = ${OS.chunk0.o_local.toFixed(2)}`, 231, 154, { size: 12, color: K.hi, font: 'math' });

      const showC1 = F.G(p, 1);
      F.fade(ctx, 0.22 + 0.78 * showC1, () => {
        F.panel(ctx, 456, 58, 468, 122, { title: 'Chunk 1 (keys 2, 3) arriving on step 2', color: K.bwd, fill: K.bwd, fillAlpha: 0.05 });
        F.box(ctx, 480, 92, 198, 36, 's_{2} = 4.0,  v_{2} = 40', K.bwd, { size: 12, font: 'math' });
        F.box(ctx, 698, 92, 198, 36, 's_{3} = 3.0,  v_{3} = 30', K.bwd, { size: 12, font: 'math' });
        F.tx(ctx, `m_{blk} = 4.00   m_{new} = max(2, 4) = 4.00   O_{1,loc} = ${OS.chunk1.o_local.toFixed(2)}`, 690, 154, { size: 12, color: K.bwd, font: 'math' });
      });

      // Lower-left: Unnormalized / rescaled probability weight bars for the 4 keys
      const bx = 36, by = 200, bw = 516, bh = 256;
      F.panel(ctx, bx, by, bw, bh, { title: 'Effective attention weights across the 4 keys', color: C.GREY_D, titleColor: C.WHITE });
      const P = F.axes({
        x: bx + 62, y: by + 44, w: bw - 92, h: bh - 92,
        xr: [0, 4], yr: [0, 1.05],
        xt: [0.5, 1.5, 2.5, 3.5], fx: v => `Key ${Math.floor(v)}`,
        yt: [0, 0.25, 0.5, 0.75, 1.0], fy: v => v.toFixed(2),
        ylab: 'Weight', ylabDx: 44,
      });
      P.draw(ctx);

      const uFinal = F.G(p, 3);

      // Compute displayed bar heights using exact integer-completing ramps R(p, a, b)
      const wLoc0 = [Math.exp(-1) / OS.chunk0.l, 1.0 / OS.chunk0.l, 0, 0];
      const wNaive = [0.5 * wLoc0[0], 0.5 * wLoc0[1], 0.5 * 1.0 / OS.chunk0.l, 0.5 * Math.exp(-1) / OS.chunk0.l];
      const wScaled0 = [Math.exp(-3), Math.exp(-2), 0, 0]; // raw exp(s - 4) for chunk 0
      const wExact = OS.exact_probs;

      let vals = wLoc0;
      let modeTag = 'Chunk 0 local weights (sum = 1.00)';
      let modeCol = K.fwd;
      if (p.st <= 1.0) {
        const u = F.R(p, 0, 1);
        vals = wLoc0.map((v, i) => F.lerp(v, wNaive[i], u));
        if (p.st >= 0.5) {
          modeTag = 'Naive average gives 50% mass to weak Chunk 0 (wrong)';
          modeCol = K.oom;
        }
      } else if (p.st <= 2.0) {
        const u = F.R(p, 1, 2);
        vals = wNaive.map((v, i) => F.lerp(v, wScaled0[i], u));
        modeTag = 'Rescale Chunk 0 by α = exp(2 - 4) = 0.1353';
        modeCol = K.hi;
      } else {
        const u = F.R(p, 2, 3);
        vals = wScaled0.map((v, i) => F.lerp(v, wExact[i], u));
        modeTag = 'Exact online weights (matches global softmax)';
        modeCol = K.ok;
      }
      F.tx(ctx, modeTag, bx + bw / 2, by + 32, { size: 11.5, color: modeCol, bold: true });

      const barW = 54;
      vals.forEach((v, i) => {
        const cx = P.X(i + 0.5);
        const top = P.Y(v), bot = P.Y(0);
        const col = i < 2 ? K.fwd : K.bwd;
        ctx.save();
        ctx.fillStyle = col; ctx.globalAlpha = 0.78;
        ctx.fillRect(cx - barW / 2, top, barW, Math.max(0, bot - top));
        ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.5;
        ctx.strokeRect(cx - barW / 2, top, barW, Math.max(0, bot - top));
        ctx.restore();
        if (v > 0.015) {
          F.tx(ctx, v.toFixed(3), cx, Math.max(P.y + 10, top - 10), { size: 11, color: C.WHITE, font: 'mono' });
        }
      });

      // Lower-right: Online update equations & comparison readout
      const rx = 576, rw = 348;
      F.panel(ctx, rx, 200, rw, 114, { title: 'Online Softmax Recurrence', color: K.hi, fill: K.hi, fillAlpha: 0.04 });
      F.tx(ctx, 'm_{new} = max(m_{old}, m_{blk}),   α = e^{m_{old} − m_{new}}', rx + rw / 2, 238, { size: 12, color: K.hi, font: 'math' });
      F.tx(ctx, 'l_{new} = α · l_{old} + Σ exp(s_{blk} − m_{new})', rx + rw / 2, 266, { size: 12, color: K.ok, font: 'math' });
      F.tx(ctx, 'acc_{new} = α · acc_{old} + exp(s_{blk} − m_{new}) · V_{blk}', rx + rw / 2, 294, { size: 12, color: K.act, font: 'math' });

      const items = p.st < 0.8 ? [
        ['Step 1 max m_{0}', '2.0000', K.hi],
        ['Step 1 denom l_{0}', OS.chunk0.l.toFixed(4), K.ok],
        ['Local output', OS.chunk0.o_local.toFixed(4), K.fwd],
        ['Status', '1 of 2 chunks', C.GREY_B],
      ] : p.st < 1.8 ? [
        ['Chunk 0 local O', OS.chunk0.o_local.toFixed(4), K.fwd],
        ['Chunk 1 local O', OS.chunk1.o_local.toFixed(4), K.bwd],
        ['Naive avg O', OS.o_naive_avg.toFixed(4), K.oom],
        ['Error vs exact', `-${OS.naive_err.toFixed(2)} (wrong)`, K.oom],
      ] : p.st < 2.8 ? [
        ['New max m_{new}', '4.0000', K.hi],
        ['Scale α = e^{-2}', OS.chunk1.alpha.toFixed(4), K.hi],
        ['Scaled l_{0}·α', (OS.chunk0.l * OS.chunk1.alpha).toFixed(4), K.ok],
        ['Scaled acc_{0}·α', (OS.chunk0.acc * OS.chunk1.alpha).toFixed(4), K.act],
      ] : [
        ['Online O = acc/l', OS.chunk1.o_online.toFixed(6), K.ok],
        ['Global exact O', OS.o_exact.toFixed(6), K.fwd],
        ['Residual |ΔO|', '0.00e+00', K.ok],
        ['Naive avg error', '7.62 (wrong)', K.oom],
      ];
      F.facts(ctx, rx, 326, rw, items, { title: 'Numerical Verification', size: 11.5, lh: 24, color: uFinal > 0.5 ? K.ok : K.comm });
    }, { st: 0 });

    s.step('Step 1 processes Chunk 0 (logits [1, 2], values [10, 20]): the running maximum is m_0 = 2.0, denominator l_0 = 1.3679, and local output is 17.31.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Why naive per-chunk softmax fails: Chunk 1 has local output 37.31, so averaging both local outputs yields 27.31 (an error of 7.62) because it gives 50% weight to Chunk 0 despite its logits being 2.0 lower.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'Averaging local softmax outputs produces 27.31 instead of 34.93 (error 7.62): chunks share no common denominator.');
    });
    s.step('Online softmax updates m_new = max(2.0, 4.0) = 4.0 and multiplies Chunk 0’s running accumulator and denominator by α = exp(2 − 4) = 0.1353.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      F.say(t, n, 'Rescaling Chunk 0 by α = exp(m_old - m_new) = 0.1353 places its partial sums on the new m_new = 4.0 baseline.');
    });
    s.step('Adding Chunk 1’s shifted weights exp(s − 4) = [1.000, 0.368] yields l_new = 1.5530 and acc_new = 54.241, whose ratio is 34.9265.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'Adding Chunk 1’s shifted contributions yields acc_new / l_new = 34.9265, matching global softmax exactly.');
    });
    s.step('Across all CP ranks, online softmax achieves exact mathematical parity with single-GPU attention (0.00e+00 residual here; ≤ 4.44e-15 in FP64 across CP=2..8) while keeping HBM linear in s/CP.', t => {
      t.to(L, { st: 4 }, { dur: 0.5 });
      F.say(t, n, 'Only O(s/CP) running state (acc, m, l) lives in HBM; exact global attention is recovered at the end of the ring.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 5 (#s-ring-bwd): Ring Attention Backward Pass (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-ring-bwd');
    F.title(s, 'Ring Attention backward: circulate (K, V, dK, dV) while accumulating dQ locally');
    const n = F.note(s, 'Backward keeps (Q_r, O_r, dO_r, LSE_r) stationary on rank r and recomputes attention tiles from LSE_r.');

    const L = F.layer(s, (ctx, p) => {
      const cx = 248, cy = 262, r = 132, nGpus = 4;
      const step = Math.max(0, Math.round(p.step));
      const u = F.clamp(p.u);
      const isHome = p.home > 0.5;

      const pts = Array.from({ length: nGpus }, (_, i) => {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / nGpus;
        return [cx + r * Math.cos(ang), cy + r * Math.sin(ang)];
      });
      for (let i = 0; i < nGpus; i++) {
        const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % nGpus];
        const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
        F.bow(ctx, x1 + (dx / len) * 46, y1 + (dy / len) * 46, x2 - (dx / len) * 46, y2 - (dy / len) * 46, K.comm, { bend: -20, width: 2.1, head: 7.5 });
      }
      for (let i = 0; i < nGpus; i++) {
        const [px, py] = pts[i];
        const j = ((i - step) % 4 + 4) % 4;
        F.box(ctx, px - 56, py - 30, 112, 60, `GPU ${i}  (dQ_{${i}})`, K.GPU[i], {
          size: 11.5, font: 'math', fillAlpha: 0.16,
          sub: `holds K_{${j}},V_{${j}} + dK_{${j}},dV_{${j}}`, subSize: 10.5, subColor: K.hi, subFont: 'math',
        });
      }
      if (u > 0.03 && u < 0.98) {
        for (let i = 0; i < nGpus; i++) {
          const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % nGpus];
          const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
          const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
          const cpx = mx + (dy / len) * 20, cpy = my - (dx / len) * 20;
          const px = (1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * cpx + u * u * x2;
          const py = (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * cpy + u * u * y2;
          const j = ((i - step) % 4 + 4) % 4;
          F.box(ctx, px - 34, py - 12, 68, 24, `K,V,dK,dV_{${j}}`, K.opt, { size: 10, font: 'math', fillAlpha: 0.36, opaque: true });
        }
      }
      F.tx(ctx, isHome ? 'dK, dV back home' : `Bwd hop ${(step % 4) + 1} / 4`, cx, cy - 6, { size: 12.5, color: isHome ? K.ok : K.hi, bold: true });
      F.tx(ctx, '4 tensors/hop (2x fwd)', cx, cy + 12, { size: 11, color: C.GREY_B });

      // Right-hand backward math pipeline + verified PyTorch residuals
      const rx = 492, rw = 434;
      F.panel(ctx, rx, 66, rw, 212, { title: 'Local FlashAttention Backward Tile Update (rank r)', color: K.bwd, fill: K.bwd, fillAlpha: 0.04 });
      const eqs = [
        ['1. Recompute P:', 'P_{blk} = exp(Q_{r} K_{j}^{T} / √d − LSE_{r})', K.fwd],
        ['2. Value grad:', 'dV_{j} ← dV_{j} + P_{blk}^{T} · dO_{r}', K.opt],
        ['3. Score grad:', 'dS_{blk} = P_{blk} ⊙ (dO_{r} V_{j}^{T} − D_{r}) / √d', K.bwd],
        ['4. Local dQ:', 'dQ_{r} ← dQ_{r} + dS_{blk} · K_{j}', K.fwd],
        ['5. Circulate dK:', 'dK_{j} ← dK_{j} + dS_{blk}^{T} · Q_{r}', K.opt],
      ];
      eqs.forEach((row, i) => {
        const yy = 110 + i * 32;
        const hi = (p.st >= 0.8 && p.st < 1.8 && i <= 2) || (p.st >= 1.8 && i >= 3);
        F.tx(ctx, row[0], rx + 14, yy, { size: 11.5, color: hi ? K.hi : C.GREY_B, align: 'left', bold: hi });
        F.tx(ctx, row[1], rx + 132, yy, { size: 12, color: row[2], align: 'left', font: 'math' });
      });

      const P2 = D.c2_ring_parity;
      F.facts(ctx, rx, 294, rw, [
        ['Bwd comm / hop', '2x fwd (K, V, dK, dV)', K.comm],
        ['Bwd FLOPs / hop', '2.5x fwd (overlap holds)', K.ok],
        ['PyTorch FP64 max err', P2.max_fp64_err.toExponential(2), K.ok],
        ['PyTorch FP32 max err', P2.max_fp32_err.toExponential(2), K.ok],
        ['Tested CP degrees', 'CP = 2, 4, 8 (+ GQA-4)', K.act],
      ], { title: 'Verified Parity vs Dense Autograd (M3 Max CPU)', size: 11.5, lh: 23, color: K.ok });
    }, { step: 0, u: 0, home: 0, st: 0 });

    s.step('Backward starts with stationary (Q_r, O_r, dO_r, LSE_r) on each rank, precomputes the row scalar D_r = sum(dO_r · O_r), and initializes local dQ_r and circulating (dK_r, dV_r) to zero.', t => {
      t.set(L, { step: 0, u: 0, home: 0, st: 0 });
    });
    s.step('On every ring step, rank r reconstructs exact attention probabilities P_blk = exp(Q_r K_j^T / √d − LSE_r) on the fly without storing the s × s score matrix, updating local dQ_r and resident (dK_j, dV_j).', t => {
      t.to(L, { st: 1, u: 0.5 }, { dur: 0.8 });
      F.say(t, n, 'Saved LSE_r reconstructs exact block probabilities P_blk so backward updates dQ_r locally and adds into dK_j, dV_j.');
    });
    s.step('Each ring hop sends four tensors (K_j, V_j, dK_j, dV_j) clockwise: double the forward P2P volume, yet still hidden because backward attention performs 2.5× the forward FLOPs.', t => {
      t.set(L, { step: 1, u: 0, st: 2 });
      t.to(L, { step: 2, u: 0.5 }, { dur: 0.9 });
      F.say(t, n, 'Circulating (K, V, dK, dV) doubles ring bytes, but backward attention FLOPs rise 2.5x so overlap stays intact.');
    });
    s.step('After CP full rotations (one extra pass so every dK_j, dV_j returns to owner rank j), gradients match single-GPU autograd to 4.44e-15 in FP64 and 1.31e-06 in FP32 across CP = 2, 4, and 8.', t => {
      t.set(L, { step: 3, u: 0 });
      t.to(L, { u: 0.96, st: 3 }, { dur: 0.55 });
      t.then();
      t.set(L, { step: 4, u: 0, home: 1 });
      F.say(t, n, 'After CP rotations, every (dK_r, dV_r) arrives back at its owner rank with exact summed gradients across all Q shards.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 6 (#s-causal-imbalance): Contiguous Causal Mask & Stragglers (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-causal-imbalance');
    F.title(s, 'Contiguous causal sharding creates 7× work disparity and straggler bubbles');
    const n = F.note(s, 'Playbook 16-token grid (CP=4): GPU 0 owns 10 causal cells while GPU 3 owns 58 (5.8x discrete, 7.0x large-s limit).');

    const C16 = D.c4_causal_balance.n16_cp4.contiguous;

    const L = F.layer(s, (ctx, p) => {
      // Left: 16x16 contiguous causal mask with step-highlighting
      const mx = 52, my = 86, sz = 272, nTok = 16, cell = sz / nTok;
      const stepFocus = p.stepFocus; // -1 = all, 0 = step 0 diag, 1 = remote steps

      for (let r = 0; r < nTok; r++) {
        const g = Math.floor(r / 4);
        const col = K.GPU[g];
        for (let c = 0; c < nTok; c++) {
          const cx = mx + c * cell, cy = my + r * cell;
          const kOwner = Math.floor(c / 4);
          if (c <= r) {
            let alpha = 0.78;
            if (stepFocus === 0 && kOwner !== g) alpha = 0.16;
            if (stepFocus === 1 && kOwner === g) alpha = 0.22;
            ctx.save();
            ctx.globalAlpha = alpha; ctx.fillStyle = col;
            ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2);
            ctx.restore();
          } else {
            ctx.save();
            ctx.fillStyle = '#11141c';
            ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2);
            ctx.restore();
          }
        }
      }
      // 4x4 block dividers
      for (let k = 1; k < 4; k++) {
        F.seg(ctx, mx + k * 4 * cell, my, mx + k * 4 * cell, my + sz, C.GREY_B, { width: 1.1, dash: [3, 3] });
        F.seg(ctx, mx, my + k * 4 * cell, mx + sz, my + k * 4 * cell, C.GREY_B, { width: 1.1, dash: [3, 3] });
      }
      ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.4; ctx.strokeRect(mx, my, sz, sz); ctx.restore();
      F.tx(ctx, 'Contiguous 16×16 Causal Mask', mx + sz / 2, my - 14, { size: 13, color: K.oom, bold: true });
      F.tx(ctx, 'Key token j (1..16)', mx + sz / 2, my + sz + 16, { size: 11.5, color: C.GREY_B });
      for (let g = 0; g < 4; g++) {
        const gy = my + g * 4 * cell + 2 * cell;
        F.tx(ctx, `G${g}`, mx - 14, gy, { size: 12, color: K.GPU[g], bold: true, font: 'mono' });
      }

      // Per-GPU work bar summary under mask
      const by0 = my + sz + 36;
      C16.per_rank.forEach((cnt, g) => {
        const bx = mx + g * 70;
        F.box(ctx, bx, by0, 64, 34, `G${g}: ${cnt}`, K.GPU[g], { size: 11.5, font: 'mono', fillAlpha: 0.22 });
      });

      // Right: 4-GPU ring-step timeline showing exposed idle bubbles
      const tx0 = 360, ty0 = 86, tw = 568;
      F.tx(ctx, 'Synchronous Ring Steps (barriers wait for straggler GPU 3)', tx0 + tw / 2 + 24, ty0 - 14, { size: 13, color: C.WHITE, bold: true });
      const tCur = p.tCur;
      // Step 0 takes 0.5 unit (diag); Steps 1..3 take 1.0 unit each -> total 3.5 units
      const lanes = [
        { name: 'GPU 0', color: K.GPU[0], blocks: [{ t0: 0, t1: 0.5, label: 'diag', color: K.GPU[0] }] },
        { name: 'GPU 1', color: K.GPU[1], blocks: [{ t0: 0, t1: 0.5, label: 'diag', color: K.GPU[1] }, { t0: 0.5, t1: 1.5, label: 'K0 (full)', color: K.GPU[1] }] },
        { name: 'GPU 2', color: K.GPU[2], blocks: [{ t0: 0, t1: 0.5, label: 'diag', color: K.GPU[2] }, { t0: 0.5, t1: 1.5, label: 'K1', color: K.GPU[2] }, { t0: 1.5, t1: 2.5, label: 'K0', color: K.GPU[2] }] },
        { name: 'GPU 3', color: K.GPU[3], blocks: [{ t0: 0, t1: 0.5, label: 'diag', color: K.GPU[3] }, { t0: 0.5, t1: 1.5, label: 'K2', color: K.GPU[3] }, { t0: 1.5, t1: 2.5, label: 'K1', color: K.GPU[3] }, { t0: 2.5, t1: 3.5, label: 'K0', color: K.GPU[3] }] },
      ];
      const stalls = [
        { lane: 0, t0: 0.5, t1: 3.5, label: 'idle (3 steps skipped)' },
        { lane: 1, t0: 1.5, t1: 3.5, label: 'idle (2 steps)' },
        { lane: 2, t0: 2.5, t1: 3.5, label: 'idle' },
      ];
      F.overlapTimeline(ctx, {
        x: tx0, y: ty0, w: tw, labelW: 64, laneH: 36, gap: 12,
        t0: 0, t1: 3.5, tCur, lanes, stalls, tLabel: 'block-time units (ideal = 2.0)',
      });

      // Bottom-right quantitative facts
      F.facts(ctx, 424, 314, 504, [
        ['16-token cells / GPU', '10, 26, 42, 58 (total 136)', K.oom],
        ['Large-s causal fractions', '1/16, 3/16, 5/16, 7/16', K.oom],
        ['Straggler max / mean', '(2·CP−1)/CP = 1.75x (CP=4)', K.hi],
        ['GPU 3 / GPU 0 ratio', '2·CP−1 = 7.00x (CP=4)', K.oom],
      ], { title: 'Contiguous Causal Imbalance', size: 11.5, lh: 24, color: K.oom });
    }, { stepFocus: -1, tCur: 3.5 });

    s.step('Under contiguous sharding on the playbook’s 16-token grid (CP = 4), GPU 0 owns rows 1 to 4 (10 active cells) while GPU 3 owns rows 13 to 16 (58 active cells), creating immediate load skew.', t => {
      t.set(L, { stepFocus: -1, tCur: 3.5 });
    });
    s.step('On Step 0 (diagonal blocks), every GPU computes an equal local causal triangle (10 pairs each, 0.5 full-block time), so imbalance has not yet appeared.', t => {
      t.to(L, { stepFocus: 0, tCur: 0.5 }, { dur: 0.65 });
      F.say(t, n, 'Step 0 computes local causal diagonals: all 4 GPUs finish in 0.5 block-time units.');
    });
    s.step('On remote steps 1 to 3, GPU 0 skips all three future KV blocks and sits completely idle while GPU 3 computes a full block on every step, stalling the synchronous ring for 3.5 block-time units instead of 2.0.', t => {
      t.to(L, { stepFocus: 1, tCur: 3.5 }, { dur: 0.9 });
      F.say(t, n, 'Remote steps expose severe straggler bubbles: GPU 0 is idle 86% of the time while GPU 3 drives wall time to 3.5 units.');
    });
    s.step('In the large-s limit, contiguous rank r computes (2r + 1)/CP² of the causal triangle, making the slowest GPU (2·CP − 1)/CP times the mean (1.75× at CP = 4, 1.875× at CP = 8, approaching 2× waste).', t => {
      t.set(L, { stepFocus: -1, tCur: 3.5 });
      F.say(t, n, 'As CP grows, contiguous causal Ring Attention wastes nearly half of cluster attention compute ((2CP-1)/CP -> 2.0x).');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 7 (#s-zigzag): Zig-Zag 2*CP Chunk Pairing & Exact Balance (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zigzag');
    F.title(s, 'Zig-Zag Ring Attention pairs early and late chunks for exact 1.00× balance');
    const n = F.note(s, 'Split sequence into 2*CP = 8 chunks and fold symmetrically: GPU r owns chunks (r, 2*CP - 1 - r).');

    const Z16 = D.c4_causal_balance.n16_cp4.zigzag;
    const B6 = D.c6_cpu_bench;

    const L = F.layer(s, (ctx, p) => {
      // Top strip: 8 chunks [0..7] showing symmetric pairing arcs
      const sx = 54, sy = 54, cw = 52, gap = 6;
      const chunkOwner = c => (c < 4 ? c : 7 - c);
      for (let c = 0; c < 8; c++) {
        const g = chunkOwner(c);
        const cx = sx + c * (cw + gap);
        F.box(ctx, cx, sy, cw, 28, `C${c}`, K.GPU[g], { size: 11.5, font: 'mono', fillAlpha: 0.25 });
      }
      // Pairing arcs below chunks (always visible on poster frame)
      const arcU = F.clamp(p.arcU);
      for (let r = 0; r < 4; r++) {
        const x1 = sx + r * (cw + gap) + cw / 2;
        const x2 = sx + (7 - r) * (cw + gap) + cw / 2;
        F.bow(ctx, x1, sy + 30, x2, sy + 30, K.GPU[r], { bend: 10 + (3 - r) * 6, u: arcU, width: 1.7, head: 0 });
      }
      F.tx(ctx, '8 chunks folded onto 4 GPUs: (0,7)  (1,6)  (2,5)  (3,4)', sx + 228, sy + 64, { size: 11.5, color: K.ok, bold: true });

      // Lower-left: 16x16 Zig-Zag causal mask (exact tiles 27-28 layout)
      const mx = 54, my = 160, sz = 240, nTok = 16, cell = sz / nTok;
      const ownerOf = idx => { const ch = Math.floor(idx / 2); return ch < 4 ? ch : 7 - ch; };
      const focusStep = p.focusStep; // -1 all, 0 local (j==r), 1 remote (j!=r)

      for (let r = 0; r < nTok; r++) {
        const g = ownerOf(r);
        for (let c = 0; c < nTok; c++) {
          const cx = mx + c * cell, cy = my + r * cell;
          const ko = ownerOf(c);
          if (c <= r) {
            let alpha = 0.80;
            if (focusStep === 0 && ko !== g) alpha = 0.16;
            if (focusStep === 1 && ko === g) alpha = 0.16;
            ctx.save();
            ctx.globalAlpha = alpha; ctx.fillStyle = K.GPU[g];
            ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2);
            ctx.restore();
          } else {
            ctx.save(); ctx.fillStyle = '#11141c';
            ctx.fillRect(cx + 0.6, cy + 0.6, cell - 1.2, cell - 1.2); ctx.restore();
          }
        }
      }
      ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.4; ctx.strokeRect(mx, my, sz, sz); ctx.restore();
      F.tx(ctx, 'Zig-Zag 16×16 Mask: 34 cells / GPU', mx + sz / 2, my - 14, { size: 12.5, color: K.ok, bold: true });

      const by0 = my + sz + 14;
      Z16.per_rank.forEach((cnt, g) => {
        F.box(ctx, mx + g * 62, by0, 56, 26, `G${g}:${cnt}`, K.GPU[g], { size: 11, font: 'mono', fillAlpha: 0.24 });
      });

      // Right: Perfectly balanced 4-GPU Zig-Zag Ring Timeline (2.0 block-time units, zero bubbles)
      const tx0 = 356, ty0 = 160, tw = 572;
      F.tx(ctx, 'Zig-Zag Ring Timeline: 0.5 block-units per step on every GPU', tx0 + tw / 2 + 24, ty0 - 14, { size: 12.5, color: K.ok, bold: true });
      const tCur = p.tCur;
      const lanes = [0, 1, 2, 3].map(g => ({
        name: `GPU ${g}`, color: K.GPU[g],
        blocks: [
          { t0: 0.0, t1: 0.5, label: 'loc(10)', color: K.GPU[g] },
          { t0: 0.5, t1: 1.0, label: 'rem(8)', color: K.GPU[g] },
          { t0: 1.0, t1: 1.5, label: 'rem(8)', color: K.GPU[g] },
          { t0: 1.5, t1: 2.0, label: 'rem(8)', color: K.GPU[g] },
        ],
      }));
      F.overlapTimeline(ctx, {
        x: tx0, y: ty0, w: tw, labelW: 64, laneH: 32, gap: 10,
        t0: 0, t1: 3.5, tCur, lanes,
        stalls: [],
        tLabel: 'block-time units (saved 1.5 units = 1.75x faster)',
      });
      // Green saved-time bracket from t=2.0 to t=3.5
      if (tCur >= 1.95) {
        const bx1 = tx0 + 64 + (2.0 / 3.5) * (tw - 64);
        const bx2 = tx0 + tw;
        F.box(ctx, bx1 + 4, ty0 + 16, bx2 - bx1 - 8, 126, '1.5 units saved', K.ok, {
          sub: '1.75x ceiling (CP=4)', size: 12.5, subSize: 11, fillAlpha: 0.12, dash: [4, 3],
        });
      }

      // Bottom-right facts (exact discrete + Apple M3 Max CPU measurement)
      F.facts(ctx, 420, 356, 508, [
        ['Step 0 pairs / GPU', '10, 10, 10, 10 (2 diag + 1 full)', K.ok],
        ['Remote step pairs / GPU', '8, 8, 8, 8 (exact 2 half-blocks)', K.ok],
        ['Theoretical speedup', '1.75x (CP=4), 1.875x (CP=8)', K.hi],
        ['M3 Max CPU (seq=2048)', `${B6.contiguous_ms.median.toFixed(1)} -> ${B6.zigzag_ms.median.toFixed(1)} ms (${B6.paired_speedup.median.toFixed(2)}x)`, K.act],
      ], { title: 'Exact Per-Step Balance & Local Verification', size: 11.5, lh: 20, color: K.ok });
    }, { focusStep: -1, tCur: 2.0, arcU: 1 });

    s.step('Zig-Zag Ring Attention splits the sequence into 2·CP chunks (8 chunks for CP = 4) and assigns symmetric pair (r, 2·CP − 1 − r) to GPU r, mixing early and late tokens on every device.', t => {
      t.set(L, { focusStep: -1, tCur: 2.0, arcU: 1 });
    });
    s.step('Pairing token i with token N + 1 − i sums to N + 1 = 17 for every pair, so all four GPUs compute exactly 34 of the 136 causal cells (1.000× exact balance, versus [28, 32, 36, 40] for Striped Attention at N = 16).', t => {
      t.to(L, { focusStep: -1, tCur: 0.5 }, { dur: 0.6 });
      F.say(t, n, 'Every GPU holds exactly 34 causal cells (3+31, 7+27, 11+23, 15+19), achieving exact 1.000x total balance.');
    });
    s.step('On Step 0 (local j = r), every GPU computes two half-diagonals plus one full lower half-block (3 + 3 + 4 = 10 pairs = 0.5 full-block equivalent) with zero imbalance.', t => {
      t.to(L, { focusStep: 0, tCur: 0.5 }, { dur: 0.6 });
      F.say(t, n, 'Step 0 computes (early,early), (late,late), and (late,early): exact 10 pairs (0.5 block-unit) on every GPU.');
    });
    s.step('On every remote step (<i>j</i> ≠ <i>r</i>), if <i>j</i> &lt; <i>r</i> both <i>Q</i> halves attend to <i>K</i><sub><i>j</i>,early</sub>, while if <i>j</i> &gt; <i>r</i> <i>Q</i><sub>late</sub> attends to both <i>K</i><sub><i>j</i></sub> halves: exactly 2 full half-blocks (8 pairs = 0.5 block-unit) on every GPU at every step.', t => {
      t.to(L, { focusStep: 1, tCur: 2.0 }, { dur: 0.9 });
      F.say(t, n, 'Every remote step executes exact 2 non-causal half-blocks (8 pairs) per GPU: zero straggler bubbles on any hop.');
    });
    s.step('Eliminating all bubbles cuts synchronous ring time from 3.5 to 2.0 block-units (1.75× ceiling at CP = 4, 1.875× at CP = 8); on Apple M3 Max CPU (seq = 2048, 7 paired trials), zero-copy Zig-Zag cuts median step time from 16.84 ms to 12.48 ms (1.35×).', t => {
      t.set(L, { focusStep: -1, tCur: 2.0 });
      F.say(t, n, 'Zig-Zag eliminates every straggler bubble while keeping contiguous half-chunks compatible with standard FlashAttention.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 8 (#s-ag-vs-ring): AllGather KV vs Ring P2P Trade-Off (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-ag-vs-ring');
    F.title(s, 'AllGather KV vs Ring P2P: overlap schedules and temporary HBM footprint');
    const n = F.note(s, 'Tile 28 compares gathering full KV once (AllGather) against streaming one chunk per step (Ring P2P).');

    const KV = D.c5_overlap_memory.kv_memory;

    const L = F.layer(s, (ctx, p) => {
      // Left side: stacked tile-28 timelines (Top: AllGather, Bottom: Ring P2P)
      const tx0 = 26, tw = 562;
      F.tx(ctx, '1. AllGather KV Implementation (1 collective, full KV buffer)', tx0 + tw / 2 + 30, 68, { size: 12.5, color: K.tp, bold: true });
      F.overlapTimeline(ctx, {
        x: tx0, y: 80, w: tw, labelW: 92, laneH: 30, gap: 8,
        t0: 0, t1: 10, tCur: p.agCur,
        lanes: [
          {
            name: 'Compute', color: K.fwd,
            blocks: [
              { t0: 0, t1: 1.8, label: 'Attn KV0', color: K.fwd },
              { t0: 3.4, t1: 5.2, label: 'Attn KV1', color: K.fwd },
              { t0: 5.2, t1: 7.0, label: 'Attn KV2', color: K.fwd },
              { t0: 7.0, t1: 8.8, label: 'Attn KV3', color: K.fwd },
            ],
          },
          {
            name: 'AllGather', color: K.comm,
            blocks: [{ t0: 0, t1: 3.4, label: 'AG(K, V) full seq', color: K.tp }],
          },
        ],
        stalls: [{ lane: 0, t0: 1.8, t1: 3.4, label: 'wait AG' }],
        tLabel: 'time (exposed stall if T_AG > T_local)',
      });

      F.tx(ctx, '2. Ring P2P Implementation (CP − 1 overlapped hops, 2-chunk buffer)', tx0 + tw / 2 + 30, 238, { size: 12.5, color: K.ok, bold: true });
      F.overlapTimeline(ctx, {
        x: tx0, y: 250, w: tw, labelW: 92, laneH: 30, gap: 8,
        t0: 0, t1: 10, tCur: p.ringCur,
        lanes: [
          {
            name: 'Compute', color: K.fwd,
            blocks: [
              { t0: 0, t1: 1.8, label: 'Attn KV0', color: K.fwd },
              { t0: 1.8, t1: 3.6, label: 'Attn KV1', color: K.fwd },
              { t0: 3.6, t1: 5.4, label: 'Attn KV2', color: K.fwd },
              { t0: 5.4, t1: 7.2, label: 'Attn KV3', color: K.fwd },
            ],
          },
          {
            name: 'Ring P2P', color: K.ok,
            blocks: [
              { t0: 0, t1: 1.6, label: 'Send KV1', color: K.ok },
              { t0: 1.8, t1: 3.4, label: 'Send KV2', color: K.ok },
              { t0: 3.6, t1: 5.2, label: 'Send KV3', color: K.ok },
            ],
          },
        ],
        stalls: [],
        tLabel: 'time (back-to-back compute, zero exposed wait)',
      });

      // Right side: Temporary KV HBM comparison (GQA-4 128K vs MHA 1M)
      const rx = 618, ry = 66, rw = 318, rh = 382;
      F.panel(ctx, rx, ry, rw, rh, { title: 'Temp KV HBM per active layer', color: C.GREY_D, titleColor: C.WHITE });

      const showMha = p.st >= 2.5;
      const caseIdx = showMha ? 4 : 0; // 0 = Llama-3 8B 128K CP=8 GQA-4; 4 = 70B MHA 1M CP=16
      const row = KV[caseIdx];
      F.tx(ctx, showMha ? '70B MHA · 1M tok · CP=16' : 'Llama-3 8B GQA-4 · 128K · CP=8', rx + rw / 2, ry + 38, {
        size: 11.5, color: showMha ? K.oom : K.ok, bold: true,
      });

      const maxV = showMha ? 40 : 1.0;
      const by = ry + 230, bh = 160;
      const drawBar = (bx, val, col, lbl) => {
        const hBar = Math.max(4, (val / maxV) * bh);
        ctx.save();
        ctx.fillStyle = col; ctx.globalAlpha = 0.78;
        ctx.fillRect(bx, by - hBar, 74, hBar);
        ctx.globalAlpha = 1; ctx.strokeStyle = col; ctx.lineWidth = 1.6;
        ctx.strokeRect(bx, by - hBar, 74, hBar);
        ctx.restore();
        F.tx(ctx, `${val.toFixed(2)} GB`, bx + 37, by - hBar - 11, { size: 11.5, color: C.WHITE, font: 'mono', bold: true });
        F.tx(ctx, lbl, bx + 37, by + 16, { size: 11.5, color: col, bold: true });
      };
      drawBar(rx + 56, row.ag_kv_gb, K.tp, 'AllGather');
      drawBar(rx + 188, row.ring_kv_gb, K.ok, 'Ring P2P');
      F.seg(ctx, rx + 24, by, rx + rw - 24, by, C.GREY_C, { width: 1.2 });

      F.facts(ctx, rx + 14, by + 34, rw - 28, [
        ['KV memory ratio', `CP/2 = ${row.savings_x.toFixed(1)}x`, K.ok],
        ['Collectives', '1 AG vs CP−1 P2P', K.comm],
        ['Preferred here', showMha ? 'Ring P2P' : 'AllGather KV', showMha ? K.ok : K.tp],
      ], { size: 11.5, lh: 23, color: showMha ? K.ok : K.tp });
    }, { agCur: 10, ringCur: 10, st: 0 });

    s.step('AllGather KV gathers every rank’s keys and values in a single collective alongside local attention, requiring temporary HBM for the full unsharded (K, V) tensor and exposing a wait gap if AllGather exceeds local compute.', t => {
      t.set(L, { agCur: 10, ringCur: 1.8, st: 0 });
    });
    s.step('Ring P2P spreads KV transfer across CP − 1 overlapped hops so compute runs back-to-back and HBM holds only two chunks (current plus next receive buffer), cutting temporary KV memory by CP / 2.', t => {
      t.to(L, { ringCur: 10, st: 1 }, { dur: 0.9 });
      F.say(t, n, 'Ring P2P overlaps each KV hop with the previous attention block and cuts temporary KV HBM by CP / 2.');
    });
    s.step('When GQA shrinks KV heads (Llama-3 8B GQA-4 at 128K, CP = 8), a full layer’s BF16 KV tensor is only 0.54 GB, so AllGather fits easily in HBM. Llama 3 gathers its keys and values for this reason and to handle document masks.', t => {
      t.to(L, { st: 2 }, { dur: 0.6 });
      F.say(t, n, 'Under GQA-4/GQA-8 at 128K, full KV is under 1 GB per layer: AllGather is simpler and avoids multi-hop P2P latency.');
    });
    s.step('Under MHA or 1M-token contexts (70B MHA, s = 1M, CP = 16), AllGather’s temporary KV buffer explodes to 34.36 GB per layer, making Ring P2P double-buffering (4.29 GB, 8× smaller) essential.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'At 1M tokens with MHA, AllGather needs 34.36 GB just for one layer’s KV; Ring P2P shrinks it 8x to 4.29 GB.');
    });
    s.done();
  })();

  /* ================================================================
   * Scene 9 (#s-overlap-roofline): Ring Attention Overlap Roofline (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-overlap-roofline');
    F.title(s, 'Ring Attention overlap crossover: local sequence length s/CP vs comm/compute ratio');
    const n = F.note(s, 'Overlap succeeds when T_comm / T_attn <= 1, giving (s/CP)_crit = (2 / g) * (F_peak / BW).');

    const L = F.layer(s, (ctx, p) => {
      const P = F.axes({
        x: 84, y: 74, w: 546, h: 334,
        logx: true, logy: true,
        xr: [128, 65536], yr: [0.02, 50],
        xt: [256, 1024, 4096, 16384, 65536],
        fx: v => (v >= 1024 ? `${v / 1024}K` : String(v)),
        yt: [0.05, 0.1, 0.25, 1, 4, 16],
        fy: v => (v < 1 ? v.toFixed(2) : `${v}x`),
        xlab: 'Local sequence length per GPU (s / CP tokens)',
        ylab: 'T_comm / T_attn (lower is better)', ylabDx: 52,
      });
      P.draw(ctx);

      // Shaded overlap region below y = 1.0
      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      ctx.fillStyle = K.ok; ctx.globalAlpha = 0.08;
      ctx.fillRect(P.x, P.Y(1.0), P.w, P.y + P.h - P.Y(1.0));
      ctx.fillStyle = K.oom; ctx.globalAlpha = 0.06;
      ctx.fillRect(P.x, P.y, P.w, P.Y(1.0) - P.y);
      ctx.restore();

      // Overlap threshold line at y = 1.0
      F.seg(ctx, P.x, P.Y(1.0), P.x + P.w, P.Y(1.0), K.hi, { width: 2, dash: [7, 5] });
      F.tx(ctx, '1.0x: T_comm = T_attn', P.x + P.w - 6, P.Y(1.0) - 13, { size: 11.5, color: K.hi, align: 'right', bold: true });
      F.tx(ctx, 'Compute-bound (comm hidden)', P.x + 12, P.Y(0.032), { size: 11.5, color: K.ok, align: 'left', bold: true });
      F.tx(ctx, 'Comm-bound (exposed stall)', P.x + P.w - 8, P.Y(28), { size: 11.5, color: K.oom, align: 'right', bold: true });

      const xs = [];
      for (let e = 7; e <= 16; e += 0.25) xs.push(Math.pow(2, e));

      // Curves: ratio(s_loc) = crit / s_loc, clipped to plot frame. Each name runs along its own line, above it (side 1) or below it (-1).
      const curves = [
        { name: 'NVLink GQA-8', crit: 333.33, col: K.ok, dash: [], show: 1, lx: 300, side: 1 },
        { name: 'NVLink GQA-4', crit: 666.67, col: K.act, dash: [], show: 1, lx: 300, side: 1 },
        { name: 'NVLink MHA', crit: 2666.67, col: K.fwd, dash: [], show: 1, lx: 500, side: 1 },
        { name: 'IB GQA-8', crit: 2000.0, col: K.hi, dash: [6, 4], show: F.G(p, 1), lx: 500, side: -1 },
        { name: 'IB GQA-4', crit: 4000.0, col: K.comm, dash: [6, 4], show: F.G(p, 1), lx: 250, side: 1 },
        { name: 'IB MHA', crit: 16000.0, col: K.oom, dash: [6, 4], show: F.G(p, 1), lx: 380, side: 1 },
      ];

      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      curves.forEach(c => {
        if (c.show <= 0.01) return;
        F.fade(ctx, c.show, () => {
          const pts = xs.map(x => [x, c.crit / x]);
          F.polyline(ctx, P, pts, c.col, { width: 2.2, dash: c.dash, u: c.show });
          if (c.crit >= 128 && c.crit <= 65536) {
            F.dot(ctx, P.X(c.crit), P.Y(1.0), c.col, 5);
          }
          if (c.show > 0.5) {
            const onLine = x => P.Y(c.crit / (128 * Math.pow(512, (x - P.x) / P.w)));
            ctx.save();
            ctx.translate(c.lx, onLine(c.lx)); ctx.rotate(Math.atan2(onLine(c.lx + 20) - onLine(c.lx), 20));
            F.tx(ctx, c.name, 0, c.side > 0 ? -8 : 9, { size: 10.5, color: c.col, bold: true });
            ctx.restore();
          }
        });
      });

      // Highlight s/CP = 8,192 (128K across CP = 16) on step 3
      const showMark = F.G(p, 3);
      if (showMark > 0.05) {
        F.fade(ctx, showMark, () => {
          const x8k = P.X(8192);
          F.seg(ctx, x8k, P.y, x8k, P.y + P.h, C.WHITE, { width: 1.5, dash: [3, 3] });
          F.dot(ctx, x8k, P.Y(16000 / 8192), K.oom, 5.5);
          F.dot(ctx, x8k, P.Y(4000 / 8192), K.comm, 5.5);
          F.dot(ctx, x8k, P.Y(2000 / 8192), K.hi, 5.5);
        });
      }
      ctx.restore();

      if (showMark > 0.5) {
        F.tx(ctx, '128K / CP=16', P.X(8192), P.y - 10, { size: 11, color: C.WHITE, bold: true });
      }

      // Right-hand formula + critical lengths table
      const rx = 656, rw = 282;
      F.panel(ctx, rx, 74, rw, 94, { title: 'Causal Zig-Zag Overlap Rule', color: K.hi, fill: K.hi, fillAlpha: 0.04 });
      F.tx(ctx, '(s / CP)_{crit} = (2 / g) · (F_{peak} / BW)', rx + rw / 2, 118, { size: 12.5, color: K.hi, font: 'math' });
      F.tx(ctx, 'Model: 400 TFLOP/s H100 FA2/3', rx + rw / 2, 146, { size: 11, color: C.GREY_B });

      const rows = p.st < 0.8 ? [
        ['NVLink MHA (g=1)', '2,667 tok/GPU', K.fwd],
        ['NVLink GQA-4', '667 tok/GPU', K.act],
        ['NVLink GQA-8', '333 tok/GPU', K.ok],
        ['Bandwidth used', '300 GB/s P2P', C.GREY_B],
      ] : p.st < 2.8 ? [
        ['NVLink MHA / GQA8', '2,667 / 333', K.fwd],
        ['IB 50G MHA (g=1)', '16,000 tok/GPU', K.oom],
        ['IB 50G GQA-4', '4,000 tok/GPU', K.comm],
        ['IB 50G GQA-8', '2,000 tok/GPU', K.hi],
        ['GQA gain', 'g-fold lower', K.ok],
      ] : [
        ['Test point', 's=128K, CP=16', C.WHITE],
        ['Local s / CP', '8,192 tok/GPU', K.act],
        ['IB GQA-8 ratio', '0.24x (hidden)', K.hi],
        ['IB GQA-4 ratio', '0.49x (hidden)', K.comm],
        ['IB MHA ratio', '1.95x (stall)', K.oom],
      ];
      F.facts(ctx, rx, 184, rw, rows, { title: 'Critical (s / CP) Thresholds', size: 11.5, lh: 25, color: K.comm });
    }, { st: 0 });

    s.step('On intra-node NVLink (300 GB/s P2P at 400 TFLOP/s H100 FlashAttention), causal Zig-Zag Ring Attention hides communication once local context exceeds 2,667 tokens/GPU for MHA, 667 for GQA-4, and 333 for GQA-8.', t => {
      t.set(L, { st: 0 });
    });
    s.step('Crossing node boundaries onto 50 GB/s InfiniBand or EFA shifts every curve upward by 6×: critical local context jumps to 16,000 tokens/GPU for MHA, 4,000 for GQA-4, and 2,000 for GQA-8.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      F.say(t, n, 'A 6x inter-node bandwidth drop (300 -> 50 GB/s) raises critical s/CP 6x across every model geometry.');
    });
    s.step('Grouped-Query Attention multiplies overlap headroom by the GQA ratio g = n_heads / n_kv_heads: KV transfer bytes drop by 1/g while query attention FLOPs stay unchanged.', t => {
      t.to(L, { st: 2 }, { dur: 0.6 });
      F.say(t, n, 'GQA-8 cuts P2P KV volume 8x without shrinking Q attention FLOPs, turning inter-node Ring Attention compute-bound.');
    });
    s.step('At 128K context across CP = 16 (8,192 tokens/GPU) over 50 GB/s InfiniBand, GQA-8 (0.24×) and GQA-4 (0.49×) overlap completely, whereas MHA (1.95×) stalls almost 2× on communication.', t => {
      t.to(L, { st: 3 }, { dur: 0.7 });
      F.say(t, n, 'At s/CP = 8,192 on 50 GB/s IB: GQA-8 and GQA-4 hide comm completely, while MHA hits a 1.95x comm bottleneck.');
    });
    s.done();
  })();
})();
