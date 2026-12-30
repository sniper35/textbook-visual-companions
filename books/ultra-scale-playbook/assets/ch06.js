/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 6 animated scenes.
 * Nine real-figure animated scenes (46 steps total) covering tiles 34 to 41:
 *   1. #s-moe-ep          : MoE Expert Parallelism (E=8 across EP=4, top-2 dispatch & combine)
 *   2. #s-ep-dp-code      : EP+DP All-to-All dispatch/combine algorithm with side-by-side code
 *   3. #s-node-routing    : DeepSeek-V3 node-bounded routing (M-node cap) & Zipf capacity skew
 *   4. #s-zero3-vs-pp     : ZeRO-3 weight prefetch vs Pipeline Parallelism 1F1B & volume crossover
 *   5. #s-5d-layer        : Complete 5D Parallelism MoE Transformer layer (TP+SP+CP+EP+PP+FSDP)
 *   6. #s-8b-memory-grid  : 8B memory comparison across 6 parallelism strategies (Selective vs Full)
 *   7. #s-3step-recipe    : 3-step configuration search recipe on NVLink vs IB hardware hierarchy
 *   8. #s-4000-heatmap    : Playbook 4,000+ cluster benchmark heatmap (1.34B to 80B, 1 to 64 nodes)
 *   9. #s-sm-contention   : Operational benchmarking lessons & hidden NCCL SM contention (Ch 7 bridge)
 * Requires engine/scene.js, assets/fig.js, and assets/ch06-data.js (window.CH06).
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = UspFig;
  const K = F.K;
  const D = window.CH06;
  if (!D) return;

  function heatColor(mfu) {
    // Viridis-inspired accessible palette from deep purple (5%) -> teal (25%) -> green (38%) -> yellow (47%).
    const t = F.clamp((mfu - 5) / 42, 0, 1);
    const stops = [
      [68, 22, 92],
      [53, 95, 141],
      [33, 145, 140],
      [94, 201, 98],
      [234, 212, 68],
    ];
    const scaled = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const u = scaled - i;
    const r = Math.round(F.lerp(stops[i][0], stops[i + 1][0], u));
    const g = Math.round(F.lerp(stops[i][1], stops[i + 1][1], u));
    const b = Math.round(F.lerp(stops[i][2], stops[i + 1][2], u));
    return `rgb(${r},${g},${b})`;
  }

  /* ================================================================
   * Scene 1 (#s-moe-ep): MoE & Expert Parallelism (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-moe-ep');
    F.title(s, 'Expert Parallelism (EP): routing tokens across E = 8 experts on 4 GPUs');
    const n = F.note(s, 'In a Mixture-of-Experts layer, a lightweight router sends each token to its top-2 experts instead of a single dense FFN.');

    const L = F.layer(s, (ctx, p) => {
      const gx = [64, 286, 508, 730];
      const gw = 186;
      const showDispatch = F.R(p, 1, 2);
      const showCompute = F.R(p, 2, 3);
      const showCombine = F.R(p, 3, 4);
      const showDpNote = F.R(p, 4, 5);

      // 4 GPU columns holding 2 local experts each (E = 8, EP = 4)
      for (let g = 0; g < 4; g++) {
        const col = K.GPU[g];
        F.panel(ctx, gx[g], 64, gw, 380, {
          title: `GPU ${g} (EP rank ${g})`,
          titleColor: col, color: C.GREY_D, fill: col, fillAlpha: 0.04,
        });

        // Non-MoE attention + local token shard (DP + EP)
        const attnLabel = showDpNote > 0.4 ? `Attn (DP batch X_{${g}})` : `Local tokens X_{${g}}`;
        F.box(ctx, gx[g] + 12, 94, gw - 24, 42, attnLabel, showDpNote > 0.4 ? K.ok : K.act, {
          size: 11.5, font: 'math', fillAlpha: showDpNote > 0.4 ? 0.25 : 0.16,
          sub: showDpNote > 0.4 ? 'unique batch shard' : 'b / (DP · EP) tokens', subSize: 10,
        });

        // Router box
        F.box(ctx, gx[g] + 12, 146, gw - 24, 30, 'Top-2 Router (W_{g})', K.hi, {
          size: 11.5, font: 'math', fillAlpha: 0.2,
        });

        // Local experts (2 per GPU)
        const activeExp = showCompute > 0.2;
        for (let le = 0; le < 2; le++) {
          const eid = g * 2 + le;
          const ex = gx[g] + 12 + le * 84;
          F.box(ctx, ex, 242, 78, 56, `E_{${eid}}`, activeExp ? K.ep : C.GREY_B, {
            size: 13, font: 'math', bold: activeExp,
            fillAlpha: activeExp ? 0.34 : 0.12,
            sub: 'SwiGLU', subSize: 10,
          });
        }

        // Output residual box
        const outReady = showCombine > 0.5;
        F.box(ctx, gx[g] + 12, 366, gw - 24, 42, `Output Y_{${g}}`, outReady ? K.ok : C.GREY_D, {
          size: 12, font: 'math', fillAlpha: outReady ? 0.28 : 0.08,
          sub: outReady ? 'weighted sum p₁·E + p₂·E' : 'awaiting combine', subSize: 10,
        });
      }

      // All-to-All Dispatch band (y = 186..234)
      F.fade(ctx, 0.25 + 0.75 * showDispatch, () => {
        F.box(ctx, 64, 190, 852, 34, '', K.comm, { fillAlpha: showDispatch > 0.2 ? 0.28 : 0.1 });
        // The text stands right of x = 700, where no arrow crosses the band.
        F.tx(ctx, 'All-to-All Dispatch', 823, 201, { size: 12, color: C.WHITE, bold: true });
        F.tx(ctx, 'token states go to experts', 823, 215, { size: 10.5, color: C.GREY_A });
        if (showDispatch > 0.1) {
          const pairs = [[0, 2], [0, 1], [1, 3], [2, 0], [3, 1]];
          pairs.forEach(([a, b]) => {
            const x1 = gx[a] + gw / 2, x2 = gx[b] + gw / 2;
            F.vec(ctx, x1, 178, x2, 238, K.comm, { u: showDispatch, width: 1.9, head: 7 });
          });
        }
      });

      // All-to-All Combine band (y = 310..356)
      F.fade(ctx, 0.2 + 0.8 * showCombine, () => {
        F.box(ctx, 64, 314, 852, 34, '', K.comm, { fillAlpha: showCombine > 0.2 ? 0.28 : 0.1 });
        F.tx(ctx, 'All-to-All Combine', 823, 325, { size: 12, color: C.WHITE, bold: true });
        F.tx(ctx, 'outputs return to tokens', 823, 339, { size: 10.5, color: C.GREY_A });
        if (showCombine > 0.1) {
          const pairs = [[2, 0], [1, 0], [3, 1], [0, 2], [1, 3]];
          pairs.forEach(([a, b]) => {
            const x1 = gx[a] + gw / 2, x2 = gx[b] + gw / 2;
            F.vec(ctx, x1, 300, x2, 364, K.ok, { u: showCombine, width: 1.9, head: 7 });
          });
        }
      });

      // Bottom summary badge
      if (showDpNote > 0.15) {
        F.fade(ctx, showDpNote, () => {
          F.box(ctx, 118, 452, 724, 24,
            'EP+DP rule: Attention and LayerNorm process distinct DP shards; only MoE weights shard by EP',
            K.ok, { size: 11.5, fillAlpha: 0.22, radius: 5 });
        });
      }
    }, { st: 0 });

    s.step(
      'An MoE layer replaces one dense FFN with E = 8 independent SwiGLU experts placed two per GPU across EP = 4 ranks; every GPU holds its own local token batch and replicated router.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Step 1 (All-to-All Dispatch): each GPU evaluates top-2 softmax routing on its local tokens and packs hidden states by destination rank; roughly (EP - 1)/EP = 75% of assignments cross GPUs.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'All-to-All dispatch routes each token hidden state to the exact GPUs holding its top-2 experts.');
      }
    );
    s.step(
      'Step 2 (Local Expert FFN): unlike Tensor Parallelism, each expert matrix multiplication stays completely intact on its owning GPU with zero intra-FFN AllReduce.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Every GPU executes its local experts independently; no hidden-dimension matmul split is required.');
      }
    );
    s.step(
      'Step 3 (All-to-All Combine): processed expert outputs travel back to their originating GPUs and accumulate into Y_r weighted by each token’s softmax gate probabilities.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'All-to-All combine restores token locality so each GPU computes the weighted sum p1·E_a(x) + p2·E_b(x).');
      }
    );
    s.step(
      'Because EP only shards MoE FFNs and not Attention or LayerNorm, pure EP wastes compute on identical inputs; production stacks pair EP with DP so every non-MoE block processes unique tokens.',
      t => {
        t.to(L, { st: 5 }, { dur: 0.8 });
        F.say(t, n, 'Combining EP with DP shards both expert weights and input batches, eliminating redundant Attention compute.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 2 (#s-ep-dp-code): EP+DP All-to-All Algorithm & Parity (6 steps)
   * ================================================================ */
  (function () {
    const code = {
      title: 'EP+DP MoE Forward (All-to-All)',
      lang: 'py',
      vars: {
        x: K.act, gate: K.hi, idx: K.ep, send: K.comm, out: K.ok, y: K.fwd,
      },
      lines: [
        ['1', 'logits = x @ W_gate.T          # (T_r, E)'],
        ['2', 'vals, idx = topk(logits, k=2)  # (T_r, 2)'],
        ['3', 'gate = softmax(vals, dim=-1)'],
        ['4', 'send = pack_by_rank(x, idx // E_local)'],
        ['5', 'recv = all_to_all(send)        # dispatch'],
        ['6', 'out  = local_experts(recv)     # SwiGLU'],
        ['7', 'ret  = all_to_all(out)         # combine'],
        ['8', 'y    = scatter_add(ret * gate, tok_id)'],
      ],
    };
    const s = new Scene('#s-ep-dp-code', { code });
    F.title(s, 'Step-by-step EP+DP All-to-All tensor shapes and exact gradient parity');
    const n = F.note(s, 'Each of 4 ranks starts with T_r = 16 local tokens (64 total) and scores all E = 8 experts locally.');

    const epStats = D.epParity.fp64_e8_ep4;
    const epFp32 = D.epParity.fp32_e8_ep4;
    // Exact 4x4 dispatch matrix from the verified FP64 E=8, EP=4, t_per_rank=16, seed=2026 run
    const mat = epStats.dispatch_matrix;
    const totSlots = epStats.total_assignments;
    const remSlots = epStats.remote_assignments;
    const remPct = (100 * epStats.remote_frac).toFixed(1);
    const fp64Max = epStats.max_overall_err.toExponential(2);
    const fp32Max = epFp32.max_overall_err.toExponential(2);

    const L = F.layer(s, (ctx, p) => {
      const stage = Math.round(p.stage);
      const ux = 56, uy = 84;

      // Left panel: 4x4 All-to-All traffic matrix (src rank -> dst rank)
      F.panel(ctx, ux, uy, 444, 286, {
        title: `All-to-All token slot matrix (src -> dst, ${totSlots} slots)`,
        color: C.GREY_D, titleColor: C.WHITE, fill: K.comm, fillAlpha: 0.03,
      });

      const cw = 76, ch = 44, x0 = ux + 104, y0 = uy + 56;
      for (let d = 0; d < 4; d++) {
        F.tx(ctx, `Dst G${d}`, x0 + d * cw + cw / 2, y0 - 14, { size: 11.5, color: K.GPU[d], bold: true });
      }
      for (let r = 0; r < 4; r++) {
        const ry = y0 + r * (ch + 6);
        F.tx(ctx, `Src G${r}`, ux + 52, ry + ch / 2, { size: 11.5, color: K.GPU[r], bold: true });
        for (let d = 0; d < 4; d++) {
          const isLocal = r === d;
          const cx = x0 + d * cw;
          let col = C.GREY_D, alpha = 0.08;
          if (stage >= 1 && stage < 2) {
            col = K.hi; alpha = 0.16;
          } else if (stage === 2) {
            col = isLocal ? K.act : K.comm; alpha = isLocal ? 0.2 : 0.3;
          } else if (stage === 3) {
            col = K.ep; alpha = 0.28;
          } else if (stage >= 4) {
            col = K.ok; alpha = isLocal ? 0.18 : 0.28;
          }
          F.box(ctx, cx + 3, ry, cw - 6, ch, `${mat[r][d]} slots`, col, {
            size: 11.5, font: 'mono', fillAlpha: alpha,
            sub: isLocal ? 'local' : 'remote', subSize: 9.5,
          });
        }
      }

      // Right panel: Stage flow + verified PyTorch FP64/FP32 parity facts
      const rx = 524, rw = 392;
      const stages = [
        ['1. Top-2 Router', 'logits (16, 8) -> idx, gate (16, 2)', K.hi],
        ['2. All-to-All Dispatch', `pack & exchange ${remSlots}/${totSlots} remote slots`, K.comm],
        ['3. Local SwiGLU FFNs', 'rank r runs E_{2r}, E_{2r+1} intact', K.ep],
        ['4. All-to-All Combine', 'return outputs + weighted scatter_add', K.ok],
      ];
      stages.forEach((st, i) => {
        const active = (stage === 0 && i === 0) || (stage === 1 && i === 0) ||
          (stage === 2 && i === 1) || (stage === 3 && i === 2) || (stage >= 4 && i === 3);
        const done = stage > i + 1 || stage === 5;
        F.box(ctx, rx, uy + i * 54, rw, 44, st[0], active ? st[2] : (done ? K.ok : C.GREY_D), {
          size: 12.5, bold: active, fillAlpha: active ? 0.3 : (done ? 0.12 : 0.05),
          sub: st[1], subSize: 10.5,
        });
      });

      F.facts(ctx, rx, uy + 226, rw, [
        ['FP64 max |dY|', `${epStats.max_y_err.toExponential(2)}`, K.ok],
        ['FP64 max |dX|', `${epStats.max_dx_err.toExponential(2)}`, K.ok],
        ['FP64 |dW_exp|', `${epStats.max_dw_expert_err.toExponential(2)}`, K.ok],
        ['Remote traffic', `${remSlots}/${totSlots} (${remPct}%)`, K.comm],
      ], { title: 'Verified PyTorch EP parity (E=8, EP=4)', size: 11.5, lh: 22, color: K.ok });
    }, { stage: 0 });

    s.step(
      'Each GPU begins with its local batch shard x of shape (T_r, H) and computes router logits across all E = 8 experts using the replicated gate matrix W_gate.',
      { hl: ['1'], tok: ['x'], watch: { shape: '(16, 32)', experts: 'E = 8', ep: '4 ranks' }, trace: 'Rank 0..3: logits = x @ W_gate.T  ->  (16, 8)' },
      t => { t.set(L, { stage: 0 }); }
    );
    s.step(
      `Top-2 selection picks two expert indices per token and normalizes their gate weights via softmax, yielding 32 token-expert assignments per rank (${totSlots} total).`,
      { hl: ['2', '3'], tok: ['idx', 'gate'], watch: { top_k: '2', slots: '32 / rank', remote: `${remPct}%` }, trace: 'idx = topk(logits, k=2);  gate = softmax(vals)' },
      t => {
        t.to(L, { stage: 1 }, { dur: 0.6 });
        F.say(t, n, 'Softmax normalizes only the selected top-2 logits so each token’s two expert outputs form a convex combination.');
      }
    );
    s.step(
      `Tokens are grouped by destination rank (idx // E_local) and exchanged via a single All-to-All dispatch collective; diagonal cells stay local while ${remSlots} of ${totSlots} (${remPct}%) cross the fabric.`,
      { hl: ['4', '5'], tok: ['x', 'idx', 'send'], watch: { op: 'All-to-All', mode: 'dispatch', cross: `${remSlots} / ${totSlots}` }, trace: 'recv = all_to_all(pack_by_rank(x, idx // 2))' },
      t => {
        t.to(L, { stage: 2 }, { dur: 0.6 });
        F.say(t, n, `All-to-All dispatch moves all ${remSlots} off-diagonal token slots (${remPct}%) to the rank hosting each assigned expert.`);
      }
    );
    s.step(
      'Every rank executes its two local SwiGLU experts (E<sub>2r</sub> and E<sub>2r+1</sub>) on the received tokens with full dense GEMM efficiency and zero inter-GPU synchronization.',
      { hl: ['6'], tok: ['out'], watch: { local: '2 SwiGLU', sync: 'none', grad: 'local dW' }, trace: 'Rank r runs E<sub>2r</sub>, E<sub>2r+1</sub> on received tokens' },
      t => {
        t.to(L, { stage: 3 }, { dur: 0.6 });
        F.say(t, n, 'Local expert FFNs run independently; in backward, each expert accumulates its own weight gradient locally.');
      }
    );
    s.step(
      'A symmetric All-to-All combine returns processed token representations to their home ranks, where scatter_add multiplies each branch by its gate probability and sums the top-2 outputs.',
      { hl: ['7', '8'], tok: ['out', 'gate', 'y'], watch: { op: 'All-to-All', mode: 'combine', err: epStats.max_y_err.toExponential(2) }, trace: 'y = scatter_add(all_to_all(out) * gate, tok_id)' },
      t => {
        t.to(L, { stage: 4 }, { dur: 0.6 });
        F.say(t, n, 'All-to-All combine restores original token order; backward reverses the exact same two All-to-All hops.');
      }
    );
    s.step(
      `Verified in PyTorch (code/ch06_examples.py): EP+DP MoE matches single-device unsharded MoE on forward outputs and all backward gradients (dX, dW_gate, dW_experts) to ${fp64Max} in FP64 (${fp32Max} in FP32).`,
      { hl: ['5', '6', '7', '8'], tok: ['x', 'gate', 'out', 'y'], watch: { fp64_err: fp64Max, fp32_err: fp32Max, status: 'exact' }, trace: 'Verified: Y, dX, dW_gate, dW_exp match dense MoE' },
      t => {
        t.to(L, { stage: 5 }, { dur: 0.6 });
        F.say(t, n, 'Forward and autograd backward gradients agree to machine precision across all 8 experts and 4 EP ranks.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 3 (#s-node-routing): Node-Bounded Routing & Load Skew (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-node-routing');
    F.title(s, 'DeepSeek-V3 node-bounded routing (M nodes max) and capacity-factor skew');
    const n = F.note(s, 'Across 32 nodes (256 experts, top-8), unconstrained routing hits 7.04 distinct remote nodes per token over slow IB.');

    const NR = D.nodeRouting;
    const KB = nodes => nodes * 4 * 7168 / 1e3; // dispatch + combine, BF16, h = 7,168
    const L = F.layer(s, (ctx, p) => {
      const showM4 = F.R(p, 1, 2);
      const showBarComp = F.R(p, 2, 3);
      const showSkew = F.R(p, 3, 4);
      const showCfFix = F.R(p, 4, 5);

      // Left side (x = 40..470): Inter-node routing diagram (Source Node 0 -> 8 representative remote nodes)
      F.panel(ctx, 36, 62, 434, 396, {
        title: showM4 > 0.5 ? 'Node-bounded top-8 routing (M = 4 nodes cap)' : 'Unconstrained top-8 routing (up to 8 nodes)',
        color: showM4 > 0.5 ? K.ok : K.oom, titleColor: showM4 > 0.5 ? K.ok : K.oom,
        fill: showM4 > 0.5 ? K.ok : K.oom, fillAlpha: 0.04,
      });

      // Source node at top center
      F.box(ctx, 168, 102, 170, 44, 'Source Node 0', K.act, {
        size: 12.5, bold: true, fillAlpha: 0.25, sub: 'token h = 7,168 BF16', subSize: 10.5,
      });

      // 8 target nodes in 2 rows of 4
      const activeCount = showM4 > 0.5 ? 4 : 8;
      for (let i = 0; i < 8; i++) {
        const col = i % 4, row = Math.floor(i / 4);
        const nx = 54 + col * 102, ny = 216 + row * 82;
        const active = i < activeCount;
        const nCol = active ? (showM4 > 0.5 ? K.ok : K.comm) : C.GREY_D;
        F.box(ctx, nx, ny, 88, 52, `Node ${i + 1}`, nCol, {
          size: 11.5, bold: active, fillAlpha: active ? 0.24 : 0.05,
          sub: active ? (showM4 > 0.5 ? '2 experts' : '1 expert') : 'pruned', subSize: 10,
        });
        if (active) {
          const sx = 253, sy = 148;
          const ex = nx + 44, ey = ny - 2;
          const aCol = showM4 > 0.5 ? K.ok : K.oom;
          if (row === 0) F.vec(ctx, sx, sy, ex, ey, aCol, { width: showM4 > 0.5 ? 2.1 : 1.7, head: 7 });
          else {
            // Row 2 is reached through the gap between two boxes of row 1, clear of their labels.
            const gx = col < 2 ? 149 : 353;
            F.seg(ctx, sx, sy, gx, 214, aCol, { width: 1.7, dash: [4, 3] });
            F.seg(ctx, gx, 214, gx, 272, aCol, { width: 1.7, dash: [4, 3] });
            F.vec(ctx, gx, 272, ex, ey, aCol, { width: 1.7, head: 7, dash: [4, 3] });
          }
        }
      }

      // IB traffic facts at bottom of left panel
      F.facts(ctx, 54, 366, 398, [
        ['Mean remote nodes', showM4 > 0.5 ? `${NR.exact_m4_rem.toFixed(2)} (max 4)` : `${NR.exact_unconstrained_rem.toFixed(2)} (max 8)`, showM4 > 0.5 ? K.ok : K.oom],
        ['IB bytes / token', showM4 > 0.5 ? `${KB(NR.exact_m4_rem).toFixed(1)} KB` : `${KB(NR.exact_unconstrained_rem).toFixed(1)} KB`, showM4 > 0.5 ? K.ok : K.comm],
        ['Worst-case IB cap', showM4 > 0.5 ? '2.00x reduction' : '1.00x (baseline)', showM4 > 0.5 ? K.ok : C.GREY_B],
      ], { size: 11.5, lh: 22, color: C.GREY_D });

      // Right side (x = 492..924): IB byte bar comparison (steps 0..2) switching to Zipf load skew & CF dropping (steps 3..4)
      if (showSkew < 0.4) {
        F.panel(ctx, 492, 62, 432, 396, {
          title: 'Inter-node IB traffic per token (E=256, 32 nodes, top-8)',
          color: C.GREY_D, titleColor: C.WHITE, fill: K.comm, fillAlpha: 0.03,
        });
        const items = [
          ['Unconstrained', KB(NR.exact_unconstrained_rem), K.oom],
          ['DeepSeek M = 4', KB(NR.exact_m4_rem), K.ok],
          ['Tight M = 2', KB(NR.exact_m2_rem), K.act],
          ['Single M = 1', KB(NR.exact_m1_rem), K.fwd],
        ];
        const maxKb = 220;
        items.forEach((it, idx) => {
          const yy = 114 + idx * 72;
          const u = idx === 0 ? 1 : (idx === 1 ? showM4 : showBarComp); // bar and value come together, in their own step
          F.tx(ctx, it[0], 508, yy, { size: 12, color: C.GREY_A, align: 'left', bold: idx === 1 });
          F.fade(ctx, u, () => F.tx(ctx, `${it[1].toFixed(1)} KB/tok`, 908, yy, { size: 12, color: it[2], align: 'right', font: 'mono', bold: true }));
          ctx.save();
          ctx.fillStyle = '#131722'; ctx.fillRect(508, yy + 10, 400, 24);
          ctx.globalAlpha *= 0.82; ctx.fillStyle = it[2];
          ctx.fillRect(508, yy + 10, (it[1] / maxKb) * 400 * u, 24);
          ctx.restore();
        });
        F.box(ctx, 508, 400, 400, 42, 'Deduplicated send: 1 IB copy per node serves all local experts', K.hi, {
          size: 11.5, fillAlpha: 0.16, sub: 'Intra-node NVLink (300 GB/s) fans out 6x faster than IB', subSize: 10.5,
        });
      } else {
        F.panel(ctx, 492, 62, 432, 396, {
          title: showCfFix > 0.5 ? 'Capacity Factor CF = 2.00 vs 1.25 (load skew)' : 'Load skew: hot experts overflow capacity',
          color: showCfFix > 0.5 ? K.hi : K.oom, titleColor: showCfFix > 0.5 ? K.hi : K.oom,
          fill: K.ep, fillAlpha: 0.03,
        });
        // 8 representative experts sorted by popularity under skewed routing (normalized to ideal = 1.0)
        const loads = [2.5, 1.9, 1.5, 1.1, 0.8, 0.6, 0.4, 0.2];
        const cfVal = showCfFix > 0.5 ? 2.0 : 1.25;
        const bx0 = 532, by0 = 326, bw = 34, gap = 12, maxLoad = 2.8, chartH = 200;
        const Yl = v => by0 - (v / maxLoad) * chartH;

        loads.forEach((ld, i) => {
          const bx = bx0 + i * (bw + gap);
          const kept = Math.min(ld, cfVal);
          const dropped = Math.max(0, ld - cfVal);
          // Kept portion
          ctx.save();
          ctx.globalAlpha *= 0.78; ctx.fillStyle = K.ep;
          ctx.fillRect(bx, Yl(kept), bw, by0 - Yl(kept));
          if (dropped > 0.01) {
            ctx.fillStyle = K.oom;
            ctx.fillRect(bx, Yl(ld), bw, Yl(kept) - Yl(ld));
          }
          ctx.restore();
          F.tx(ctx, `E${i}`, bx + bw / 2, by0 + 14, { size: 11, color: C.GREY_B, font: 'mono' });
        });

        // Capacity line and ideal mean line
        F.seg(ctx, bx0 - 8, Yl(1.0), bx0 + 8 * (bw + gap), Yl(1.0), K.ok, { width: 1.4, dash: [4, 4] });
        F.tx(ctx, 'ideal 1.0x', bx0 + 8 * (bw + gap) - 2, Yl(1.0) - 9, { size: 10.5, color: K.ok, align: 'right' });

        F.seg(ctx, bx0 - 8, Yl(cfVal), bx0 + 8 * (bw + gap), Yl(cfVal), K.hi, { width: 2, dash: [6, 4] });
        F.tx(ctx, `cap CF = ${cfVal.toFixed(2)}x`, bx0 + 8 * (bw + gap) - 2, Yl(cfVal) - 10, { size: 11, color: K.hi, align: 'right', bold: true });

        F.facts(ctx, 508, 356, 400, [
          ['Hot expert E0 load', '2.50x ideal mean', K.oom],
          ['Drop on E0 (CF=1.25)', '50.0% dropped', showCfFix > 0.5 ? C.GREY_B : K.oom],
          ['Drop on E0 (CF=2.00)', '20.0% (2x buffer HBM)', showCfFix > 0.5 ? K.hi : C.GREY_B],
        ], { size: 11.5, lh: 22, color: C.GREY_D });
      }
    }, { st: 0 });

    s.step(
      'At DeepSeek-V3 scale (E = 256 experts on 32 nodes, top-8 routing), unconstrained uniform selection hits 7.04 distinct remote nodes per token (201.8 KB/token over InfiniBand).',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'DeepSeek-V3 node-bounded routing restricts each token to its top M = 4 nodes before picking top-8 experts, cutting mean IB traffic by 1.82x (to 111.1 KB/token) and worst-case traffic by 2.00x.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Capping each token to M = 4 nodes sends one IB copy per node and lets fast NVLink fan out to local experts.');
      }
    );
    s.step(
      'Tightening M further (M = 2 or M = 1) shrinks inter-node traffic down to 55.6 KB or 27.8 KB per token, trading routing freedom for fabric bandwidth.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Lower M reduces IB bytes linearly (M · 31/32 remote nodes), but overly tight M restricts expert specialization.');
      }
    );
    s.step(
      'Router load skew creates a second hazard: when popular experts draw 2.5x the mean token count, a tight capacity factor CF = 1.25 drops 50% of tokens arriving at the hot expert.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'Red bars show tokens dropped above capacity limit CF = 1.25; dropped tokens skip the MoE FFN via residual.');
      }
    );
    s.step(
      'Raising CF to 2.00 cuts hot-expert drops from 50% to 20% at the cost of larger padded activation buffers; DeepSeek-V3 avoids dropping via auxiliary-loss-free per-expert bias tuning.',
      t => {
        t.to(L, { st: 5 }, { dur: 0.8 });
        F.say(t, n, 'Higher CF cushions skew using extra HBM, while load-balancing bias updates keep router counts near 1.0x.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 4 (#s-zero3-vs-pp): ZeRO-3 vs Pipeline Parallelism (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-zero3-vs-pp');
    F.title(s, '5D Synthesis: ZeRO-3 (weight comms) vs Pipeline Parallelism (activation comms)');
    const n = F.note(s, 'Both ZeRO-3 and PP shard model depth across GPUs, but ZeRO-3 moves weights while PP moves boundary activations.');

    const ZP = D.zero3VsPp;
    const L = F.layer(s, (ctx, p) => {
      const u1 = F.R(p, 0, 1);
      const uVol = F.R(p, 1, 2);
      const uBub = F.R(p, 2, 3);
      const uComp = F.R(p, 3, 4);

      // Top Left: ZeRO-3 fractional layer + AllGather weights
      F.panel(ctx, 36, 62, 434, 188, {
        title: 'ZeRO-3 / FSDP: store 1/DP of every layer, AllGather weights',
        color: K.opt, titleColor: K.opt, fill: K.opt, fillAlpha: 0.04,
      });
      for (let g = 0; g < 4; g++) {
        const bx = 54 + g * 102;
        F.box(ctx, bx, 96, 88, 36, `GPU ${g}`, K.GPU[g], { size: 11.5, bold: true, fillAlpha: 0.16, sub: `shard W_{${g}}`, subSize: 10, subFont: 'math' });
        F.box(ctx, bx, 148, 88, 30, 'Full Layer i', K.comm, { size: 11, fillAlpha: 0.22, dash: [3, 3] });
      }
      F.bow(ctx, 98, 198, 398, 198, K.comm, { bend: 14, width: 2, head: 7, label: 'AllGather 2Ψ + ReduceScatter Ψ (3Ψ elems = 6Ψ B)' });
      F.tx(ctx, 'Prefers large mbs & seq_len to hide weight AllGather', 253, 236, { size: 11.5, color: C.GREY_B });

      // Top Right: Pipeline Parallelism full layer + P2P activations
      F.panel(ctx, 490, 62, 434, 188, {
        title: 'Pipeline Parallelism: store full layers, P2P activations',
        color: K.pp, titleColor: K.pp, fill: K.pp, fillAlpha: 0.04,
      });
      for (let g = 0; g < 4; g++) {
        const bx = 508 + g * 102;
        F.box(ctx, bx, 96, 88, 48, `GPU ${g}`, K.GPU[g], { size: 11.5, bold: true, fillAlpha: 0.18, sub: `Layers ${g * 20}..${g * 20 + 19}`, subSize: 9.5 });
        if (g < 3) {
          F.vec(ctx, bx + 90, 120, bx + 100, 120, K.act, { width: 2.2, head: 6.5 });
        }
      }
      F.box(ctx, 508, 162, 398, 32, 'P2P boundary activation: 4 · mbs · seq · h bytes (fwd + bwd)', K.act, { size: 11, fillAlpha: 0.18 });
      F.tx(ctx, 'Prefers large grad_acc (GAS) to shrink (PP - 1)/GAS bubble', 707, 236, { size: 11.5, color: C.GREY_B });

      // Bottom area: Volume comparison (steps 0..2) vs Composition matrix (steps 3..4)
      if (uComp < 0.4) {
        F.panel(ctx, 36, 266, 434, 198, {
          title: 'Per-layer comm volume (80B GLU, h = 8,192)',
          color: C.GREY_D, titleColor: C.WHITE, fill: K.comm, fillAlpha: 0.03,
        });
        const vRows = [
          ['ZeRO-3 (1 layer, 3x)', ZP.zero3_gb_per_layer, K.opt],
          ['PP (s=4K, mbs=1)', 0.134, K.act],
          ['PP (s=16K, mbs=4)', 2.147, K.pp],
        ];
        vRows.forEach((r, idx) => {
          const yy = 312 + idx * 46;
          const uRow = idx === 0 ? 1 : uVol; // bar and value come together, in step 2
          const barW = (r[1] / 6.8) * 184 * uRow;
          F.tx(ctx, r[0], 50, yy, { size: 11.5, color: C.GREY_A, align: 'left' });
          ctx.save();
          ctx.fillStyle = r[2]; ctx.globalAlpha *= 0.8;
          ctx.fillRect(198, yy - 8, barW, 16);
          ctx.restore();
          F.fade(ctx, uRow, () => F.tx(ctx, `${r[1].toFixed(3)} GB`, 456, yy, { size: 11.5, color: r[2], align: 'right', font: 'mono', bold: true }));
        });
        F.fade(ctx, uVol, () => F.tx(ctx, 'PP moves 48.0x fewer bytes at s=4K, mbs=1 (crossover: 196,608 tok/mb)', 253, 448, { size: 11, color: K.hi }));

        F.panel(ctx, 490, 266, 434, 198, {
          title: 'PP = 8 1F1B bubble fraction vs grad_acc (GAS)',
          color: C.GREY_D, titleColor: C.WHITE, fill: K.bubble, fillAlpha: 0.03,
        });
        const gasList = [8, 16, 32, 64, 128, 256];
        const bVals = gasList.map(g => ZP.pp8_bubbles_pct[String(g)]);
        gasList.forEach((g, i) => {
          const bx = 516 + i * 64;
          const bh = (bVals[i] / 52) * 116 * uBub; // bar and value come together, in step 3
          const col = bVals[i] > 20 ? K.oom : (bVals[i] > 10 ? K.hi : K.ok);
          ctx.save();
          ctx.fillStyle = col; ctx.globalAlpha *= 0.8;
          ctx.fillRect(bx, 424 - bh, 42, bh);
          ctx.restore();
          F.fade(ctx, uBub, () => F.tx(ctx, `${bVals[i].toFixed(1)}%`, bx + 21, 414 - bh, { size: 10.5, color: col, font: 'mono' }));
          F.tx(ctx, `G=${g}`, bx + 21, 440, { size: 10.5, color: C.GREY_B, font: 'mono' });
        });
      } else {
        F.panel(ctx, 36, 266, 888, 198, {
          title: 'Production composition rules: which combinations work cleanly together',
          color: K.ok, titleColor: K.ok, fill: K.ok, fillAlpha: 0.04,
        });
        const cards = [
          ['PP + ZeRO-1 / ZeRO-2', 'Recommended (DeepSeek-V3)', 'PP shards weights; ZeRO-1/2 shards opt & grads with 0 extra weight comm', K.ok],
          ['PP + ZeRO-3', 'Rarely combined', 'Needs huge GBS or pinning ZeRO-3 weights across all PP micro-batches', K.oom],
          ['TP+SP + (PP or ZeRO-3)', 'Core 3D backbone', 'Keep TP inside 8-GPU NVLink node; run PP or ZeRO-3 across IB nodes', K.fwd],
          ['Add CP and EP', 'Orthogonal dimensions', 'CP shards attention sequence (128K+); EP shards MoE experts across nodes', K.ep],
        ];
        cards.forEach((c, i) => {
          const col = i % 2, row = Math.floor(i / 2);
          const cx = 56 + col * 432, cy = 304 + row * 76;
          F.box(ctx, cx, cy, 416, 62, `${c[0]}  (${c[1]})`, c[3], {
            size: 12, bold: true, fillAlpha: 0.16, sub: c[2], subSize: 10.5,
          });
        });
      }
    }, { st: 0 });

    s.step(
      'Both ZeRO-3 and Pipeline Parallelism partition model parameters across GPUs along the depth axis, but ZeRO-3 communicates weights per layer while PP communicates boundary activations.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'On an 80B GLU layer (h = 8,192), uncached ZeRO-3 moves 6.442 GB/layer across DP whereas PP moves just 0.134 GB of activations at s = 4K, mbs = 1 (48.0x smaller).',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'PP transfers 48x fewer bytes than uncached ZeRO-3 at s=4K, mbs=1; volumes only cross at 196,608 tokens per micro-batch.');
      }
    );
    s.step(
      'PP pays for its low bandwidth with pipeline bubbles: at PP = 8, 1F1B idle time is 46.7% when GAS = 8, dropping to 9.9% at GAS = 64 and 2.7% at GAS = 256.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'Rule of thumb from tile 36: ZeRO-3 wants large mbs and seq_len; PP wants large grad_acc (GAS) to amortize bubbles.');
      }
    );
    s.step(
      'Combining PP with ZeRO-1 or ZeRO-2 is effortless and widely used (DeepSeek-V3 pairs PP with ZeRO-1), whereas combining PP with ZeRO-3 requires caching weights across micro-batches.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'PP + ZeRO-1 splits weights by depth and optimizer states across DP replicas without re-fetching weights every micro-batch.');
      }
    );
    s.step(
      'Hardware hierarchy ties all five dimensions together: TP+SP stays inside 8-GPU NVLink nodes while PP, DP/ZeRO, CP, and EP scale out across inter-node InfiniBand.',
      t => {
        t.to(L, { st: 5 }, { dur: 0.6 });
        F.say(t, n, 'Keep critical-path TP inside NVLink nodes; map lower-bandwidth PP, DP/ZeRO, CP, and EP onto inter-node fabrics.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 5 (#s-5d-layer): Full 5D Parallelism MoE Layer (6 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-5d-layer');
    F.title(s, 'All 5 parallelism dimensions in one MoE Transformer layer (TP+SP+CP+EP+PP+FSDP)');
    const n = F.note(s, 'Each activation tensor carries batch b/(DP·EP), sequence s/CP (or s/(CP·TP) in SP), and hidden h (or h/TP in TP).');

    function diamond(ctx, x, y, r, label, sub, col, active) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y);
      ctx.closePath();
      ctx.globalAlpha *= active ? 0.36 : 0.14; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = active ? 1 : 0.45; ctx.strokeStyle = col; ctx.lineWidth = active ? 2.1 : 1.2; ctx.stroke();
      ctx.restore();
      F.tx(ctx, label, x, y + 1, { size: 10.5, color: C.WHITE, bold: true });
      if (sub) F.tx(ctx, sub, x, y + r + 11, { size: 10, color: col, bold: active });
    }

    function circleComm(ctx, x, y, r, label, sub, col, active) {
      ctx.save();
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.globalAlpha *= active ? 0.36 : 0.14; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = active ? 1 : 0.45; ctx.strokeStyle = col; ctx.lineWidth = active ? 2.1 : 1.2; ctx.stroke();
      ctx.restore();
      F.tx(ctx, label, x, y + 1, { size: 10, color: C.WHITE, bold: true });
      if (sub) F.tx(ctx, sub, x, y + r + 11, { size: 10, color: col, bold: active });
    }

    const L = F.layer(s, (ctx, p) => {
      const focus = Math.round(p.st); // 0=all overview, 1=PP+FSDP, 2=TP+SP, 3=CP, 4=EP, 5=all verified
      const hiPP = focus === 0 || focus === 1 || focus === 5;
      const hiTP = focus === 0 || focus === 2 || focus === 5;
      const hiCP = focus === 0 || focus === 3 || focus === 5;
      const hiEP = focus === 0 || focus === 4 || focus === 5;

      // Outer PP + FSDP layer frame
      F.panel(ctx, 26, 62, 908, 320, {
        title: 'PP domain (Layer i on stage p)  ·  FSDP shards parameters across DP',
        color: hiPP ? K.pp : C.GREY_D, titleColor: hiPP ? K.pp : C.GREY_C,
        fill: K.pp, fillAlpha: hiPP ? 0.04 : 0.01,
      });

      // Domain background boxes inside Layer i
      F.panel(ctx, 92, 98, 256, 178, { title: 'TP domain (Attn)', color: hiTP ? K.tp : C.GREY_D, titleColor: hiTP ? K.tp : C.GREY_C, fill: K.tp, fillAlpha: hiTP ? 0.06 : 0.01 });
      F.panel(ctx, 176, 129, 86, 134, { title: 'CP', color: hiCP ? K.cp : C.GREY_D, titleColor: hiCP ? K.cp : C.GREY_C, fill: K.cp, fillAlpha: hiCP ? 0.12 : 0.02, titleSize: 11.5 });
      F.panel(ctx, 360, 98, 128, 178, { title: 'SP domain', color: hiTP ? K.fwd : C.GREY_D, titleColor: hiTP ? K.fwd : C.GREY_C, fill: K.fwd, fillAlpha: hiTP ? 0.06 : 0.01 });
      F.panel(ctx, 500, 98, 250, 178, { title: 'EP + TP domain (MoE)', color: hiEP ? K.ep : C.GREY_D, titleColor: hiEP ? K.ep : C.GREY_C, fill: K.ep, fillAlpha: hiEP ? 0.08 : 0.01 });
      F.panel(ctx, 762, 98, 102, 178, { title: 'SP domain', color: hiTP ? K.fwd : C.GREY_D, titleColor: hiTP ? K.fwd : C.GREY_C, fill: K.fwd, fillAlpha: hiTP ? 0.06 : 0.01 });

      // Module blocks along the forward dataflow
      const mods = [
        [102, 162, 64, 58, 'QKV', 'W/TP', hiTP ? K.tp : C.GREY_B],
        [186, 162, 66, 58, 'Self', 'Attn', hiCP ? K.cp : C.GREY_B],
        [272, 162, 66, 58, 'Out', 'W/TP', hiTP ? K.tp : C.GREY_B],
        [372, 162, 50, 58, 'LN', 's/TP', hiTP ? K.fwd : C.GREY_B],
        [432, 162, 46, 58, 'Gate', 'MoE', hiEP ? K.hi : C.GREY_B],
        [516, 162, 102, 58, 'Exp FFN 1', 'W/(EP·TP)', hiEP ? K.ep : C.GREY_B],
        [634, 162, 102, 58, 'Exp FFN 2', 'W/(EP·TP)', hiEP ? K.ep : C.GREY_B],
        [776, 162, 74, 58, 'LN', 's/TP', hiTP ? K.fwd : C.GREY_B],
      ];
      mods.forEach(m => {
        F.box(ctx, m[0], m[1], m[2], m[3], m[4], m[6], {
          size: 11.5, bold: true, fillAlpha: 0.24, sub: m[5], subSize: 9.5,
        });
      });

      // Flow arrows between modules
      const xs = [[62, 100], [168, 184], [254, 270], [340, 370], [424, 430], [480, 514], [620, 632], [738, 774], [852, 898]];
      xs.forEach(([a, b]) => F.vec(ctx, a, 191, b, 191, C.GREY_B, { width: 1.6, head: 5.5 }));

      // Shape annotations inside each domain (compact stacked lines so labels stay clear of borders)
      F.tx(ctx, 'b/(DP·EP)', 134, 236, { size: 9.5, color: K.act });
      F.tx(ctx, 's/CP, h', 134, 250, { size: 9.5, color: K.act });
      F.tx(ctx, 's/(CP·TP), h', 424, 244, { size: 10, color: K.fwd });
      F.tx(ctx, 's/CP, h/TP', 626, 244, { size: 10, color: K.ep });
      F.tx(ctx, 's/(CP·TP), h', 813, 244, { size: 10, color: K.fwd });

      // Communication markers along bottom row (y = 324): Diamonds = activations, Circles = parameters.
      // Alternating TP transitions: RS (348) -> AG (516) -> RS (708) -> AG (856).
      diamond(ctx, 46, 324, 18, 'P2P', 'PP', K.pp, hiPP);
      circleComm(ctx, 92, 324, 17, 'AG', 'FSDP', K.opt, hiPP);
      diamond(ctx, 216, 324, 18, 'AG', 'CP', K.cp, hiCP);
      diamond(ctx, 348, 324, 18, 'RS', 'TP', K.tp, hiTP);
      diamond(ctx, 468, 324, 19, 'A2A', 'EP', K.ep, hiEP);
      diamond(ctx, 516, 324, 18, 'AG', 'TP', K.tp, hiTP);
      diamond(ctx, 708, 324, 18, 'RS', 'TP', K.tp, hiTP);
      diamond(ctx, 758, 324, 19, 'A2A', 'EP', K.ep, hiEP);
      diamond(ctx, 856, 324, 18, 'AG', 'TP', K.tp, hiTP);
      diamond(ctx, 906, 324, 18, 'P2P', 'PP', K.pp, hiPP);

      // Legend strip at bottom
      F.panel(ctx, 26, 396, 908, 70, { color: C.GREY_D, fill: K.comm, fillAlpha: 0.03 });
      F.tx(ctx, 'Legend:', 44, 419, { size: 12, color: C.WHITE, align: 'left', bold: true });
      F.tx(ctx, 'Diamonds = activation comms (P2P, CP AG/Ring, TP RS/AG, EP All2All)', 106, 419, { size: 11.5, color: K.comm, align: 'left' });
      F.tx(ctx, 'Circle = parameter comms (FSDP / ZeRO-3 AllGather is the only collective moving weights)', 106, 444, { size: 11.5, color: K.opt, align: 'left' });
      F.tx(ctx, 'TP alternates RS -> AG -> RS -> AG', 918, 444, { size: 11, color: K.hi, align: 'right', bold: true });
    }, { st: 0 });

    s.step(
      'One MoE Transformer layer can combine all five parallelism dimensions simultaneously: DP/FSDP, PP, TP+SP, CP, and EP, each sharding an orthogonal tensor axis.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Layer boundaries host PP P2P activation transfers (between pipeline stages) and FSDP/ZeRO-3 parameter AllGathers (the circle marker: the sole collective moving weights rather than activations).',
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'PP hands off boundary activations between stages; FSDP AllGather prefetches weights across DP replicas.');
      }
    );
    s.step(
      'Inside the layer, TP shards QKV, Output, and Expert projections along hidden width h/TP, while SP shards LayerNorm activations along sequence s/(CP·TP) using RS on TP exit and AG on TP entry.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'TP+SP alternates ReduceScatter (leaving TP) and AllGather (entering TP); tile 36 misprints the middle AG as RS.');
      }
    );
    s.step(
      'Context Parallelism (CP) keeps every activation at length s/CP throughout the layer and communicates only inside Self-Attention (via Ring P2P or KV AllGather).',
      t => {
        t.to(L, { st: 3 }, { dur: 0.7 });
        F.say(t, n, 'CP is model-agnostic outside Self-Attention, shrinking long-context activations linearly in 1/CP.');
      }
    );
    s.step(
      'Expert Parallelism (EP) wraps only the MoE block: after the Router, All-to-All dispatches tokens to expert weights sharded by 1/(EP·TP), and a second All-to-All combines outputs back.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.7 });
        F.say(t, n, 'EP and CP act on completely independent dimensions (experts vs sequence) and compose without conflict.');
      }
    );
    s.step(
      'Complete 5D synthesis: every GPU in a cluster of N = TP · PP · CP · DP GPUs (with EP dividing DP) stores a tiny slice of parameters and activations while matching dense math exactly.',
      t => {
        t.to(L, { st: 5 }, { dur: 0.7 });
        F.say(t, n, 'Together, 5D parallelism scales models past trillions of parameters and 128K+ token contexts.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 6 (#s-8b-memory-grid): 8B Memory Across 6 Strategies (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-8b-memory-grid');
    F.title(s, 'Memory usage for an 8B model (16Ψ mixed precision): comparing all 6 strategies');
    const n = F.note(s, 'At s = 1,024 selective recompute, No Parallelism and CP = 8 both overflow 80 GB HBM because static states stay 128 GB.');

    const MG = D.memGrid8B;
    const names = ['No Parallelism', 'DP=8 (ZeRO-3)', 'TP=8 w/ SP', 'PP=8 (1F1B)', 'CP=8', 'EP=8 (MoE)'];
    const shortLbl = ['No Par', 'DP8 Z3', 'TP8+SP', 'PP8', 'CP8', 'EP8'];
    const subLbl = ['1 GPU', '8 GPUs', '8 GPUs', '8 GPUs', '8 GPUs', '8 MoE'];

    function makeBars(rec, seqKey) {
      return names.map((nm, i) => {
        const row = MG[rec][nm][seqKey];
        return { label: shortLbl[i], sub: subLbl[i], param: row.param, grad: row.grad, opt: row.opt, act: row.act };
      });
    }

    const frames = [
      { rec: 'selective', seq: '1024', tag: 's = 1,024 · Selective recompute (static dominates)', maxGB: 190, yt: [0, 40, 80, 120, 160], hi: 2 },
      { rec: 'selective', seq: '4096', tag: 's = 4,096 · Selective recompute (activations grow)', maxGB: 200, yt: [0, 40, 80, 120, 160, 200], hi: 2 },
      { rec: 'selective', seq: '16384', tag: 's = 16,384 · Selective recompute (only TP=8 w/SP fits)', maxGB: 260, yt: [0, 40, 80, 120, 160, 200, 240], hi: 2 },
      { rec: 'full', seq: '16384', tag: 's = 16,384 · Full recompute (rescues ZeRO-3, PP, EP)', maxGB: 190, yt: [0, 40, 80, 120, 160], hi: 1 },
      { rec: 'full', seq: '16384', tag: 'Takeaway: combine static sharding + activation sharding', maxGB: 190, yt: [0, 40, 80, 120, 160], hi: 2 },
    ];

    const L = F.layer(s, (ctx, p) => {
      const idx = Math.min(4, Math.max(0, Math.round(p.st)));
      const fr = frames[idx];
      const bars = makeBars(fr.rec, fr.seq);
      const mx = 70, my = 86, mw = 636, mh = 312;
      F.tx(ctx, fr.tag, 388, 54, { size: 13.5, color: K.hi, bold: true });
      F.memBars(ctx, bars, {
        x: mx, y: my, w: mw, h: mh,
        maxGB: fr.maxGB, hbmCap: 80, hbmLabel: '80 GB HBM limit',
        yt: fr.yt, highlightIdx: fr.hi, legendX: 726, legendY: 88, maxBarW: 72,
        showOom: false,
      });

      // Draw custom OOM pills with >= 10 px vertical clearance above total GB labels (without editing fig.js).
      const gap = Math.max(14, Math.min(34, mw * 0.06));
      const bw = Math.min(72, (mw - gap * (bars.length + 1)) / bars.length);
      const span = bars.length * bw + (bars.length - 1) * gap;
      const x0 = mx + (mw - span) / 2;
      bars.forEach((b, i) => {
        const tot = b.param + b.grad + b.opt + b.act;
        if (tot > 80) {
          const bx = x0 + i * (bw + gap);
          const barTop = my + mh - F.clamp(tot / fr.maxGB, 0, 1.04) * mh;
          const labelY = Math.max(my - 10, barTop - 12);
          F.box(ctx, bx + bw / 2 - 22, labelY - 30, 44, 15, 'OOM', K.oom, {
            size: 10, bold: true, fillAlpha: 0.28, radius: 4,
          });
        }
      });

      const z3 = MG[fr.rec]['DP=8 (ZeRO-3)'][fr.seq].total;
      const tp = MG[fr.rec]['TP=8 w/ SP'][fr.seq].total;
      const pp = MG[fr.rec]['PP=8 (1F1B)'][fr.seq].total;
      const cp = MG[fr.rec]['CP=8'][fr.seq].total;
      const ep = MG[fr.rec]['EP=8 (MoE)'][fr.seq].total;
      F.facts(ctx, 720, 212, 220, [
        ['DP=8 ZeRO-3', `${z3.toFixed(1)} GB`, z3 <= 80 ? K.ok : K.oom],
        ['TP=8 w/ SP', `${tp.toFixed(1)} GB`, tp <= 80 ? K.ok : K.oom],
        ['PP=8 (1F1B)', `${pp.toFixed(1)} GB`, pp <= 80 ? K.ok : K.oom],
        ['CP=8 only', `${cp.toFixed(1)} GB`, K.oom],
        ['EP=8 (MoE)', `${ep.toFixed(1)} GB`, ep <= 80 ? K.ok : K.oom],
      ], { title: 'Per-GPU total (16Ψ)', size: 11.5, lh: 22, color: C.GREY_D });
    }, { st: 0 });

    s.step(
      'At short sequence s = 1,024 with selective recomputation, 16Ψ mixed-precision static states (128 GB) cause No Parallelism and CP = 8 to OOM, while ZeRO-3, TP+SP, PP, and EP all fit easily.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'At s = 4,096, unsharded selective activations add 18.25 GB on ZeRO-3, PP (8 in-flight micro-batches), and EP, pushing EP = 8 to 62.3 GB while TP = 8 w/SP stays tiny at 18.3 GB.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'At s = 4,096, TP=8 with SP is the only strategy that shards both weights and activations simultaneously.');
      }
    );
    s.step(
      'At s = 16,384 under selective recomputation, unsharded activations swell to 73.01 GB, pushing DP = 8 ZeRO-3 (89.0 GB), PP = 8 (89.0 GB), and EP = 8 (117.0 GB) over 80 GB; only TP = 8 w/SP (25.1 GB) survives.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'At 16K tokens without full recompute, ZeRO-3 and PP overflow 80 GB because neither shards activations.');
      }
    );
    s.step(
      'Switching to full activation recomputation cuts activations 17x (73.01 GB to 4.29 GB), rescuing ZeRO-3 (20.3 GB), PP (20.3 GB), and EP (48.3 GB) at the cost of roughly 30% extra compute FLOPs.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.7 });
        F.say(t, n, 'Full recomputation rescues ZeRO-3, PP, and EP at 16K, matching the bottom row of the playbook’s tile 38 chart.');
      }
    );
    s.step(
      'No single parallelism method is a silver bullet: CP needs static sharding (ZeRO/TP/PP), ZeRO-3 and PP need activation control (TP+SP, CP, or recompute), and EP needs DP.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.7 });
        F.say(t, n, 'The chart shows why production training composes static sharders (ZeRO/PP/TP) with activation sharders (SP/CP).');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 7 (#s-3step-recipe): 3-Step Configuration Search Recipe (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-3step-recipe');
    F.title(s, 'Finding the best training configuration: the playbook’s 3-step recipe');
    const n = F.note(s, 'Step 1 fits one model instance inside 80 GB HBM; Step 2 locks target GBS; Step 3 tunes throughput and MFU.');

    const tpComp = D.solver.tp8_vs_tp16;
    const L = F.layer(s, (ctx, p) => {
      const step = Math.round(p.st); // 0=overview, 1=Step 1, 2=Step 2, 3=Step 3, 4=NVLink vs IB proof

      // Top 3-step pipeline cards
      const cards = [
        ['Step 1: Fit in HBM', 'Shard weights & acts <= 80 GB', K.oom],
        ['Step 2: Lock Target GBS', 'DP · GAS · MBS · s = 1M tok', K.hi],
        ['Step 3: Maximize MFU', 'Hide comms & shrink bubbles', K.ok],
      ];
      cards.forEach((c, i) => {
        const cx = 42 + i * 304;
        const active = step === 0 || step === i + 1 || (step === 4 && i === 2);
        F.box(ctx, cx, 66, 268, 62, c[0], active ? c[2] : C.GREY_D, {
          size: 13.5, bold: active, fillAlpha: active ? 0.25 : 0.06,
          sub: c[1], subSize: 11,
        });
        if (i < 2) F.vec(ctx, cx + 272, 97, cx + 300, 97, C.GREY_B, { width: 2, head: 7 });
      });

      // Left lower panel: Hardware hierarchy mapping (always shown, highlighted by step)
      F.panel(ctx, 42, 150, 446, 314, {
        title: 'Cluster hardware hierarchy (8xH100 nodes)',
        color: C.GREY_D, titleColor: C.WHITE, fill: K.fwd, fillAlpha: 0.03,
      });

      // Node 0 and Node 1 boxes
      for (let nd = 0; nd < 2; nd++) {
        const ny = 186 + nd * 124;
        F.panel(ctx, 60, ny, 410, 92, {
          title: `Node ${nd}: 8 x H100 GPUs · NVLink (intra-node TP <= 8)`,
          titleSize: 11.5, titleColor: K.tp, color: step >= 3 ? K.tp : C.GREY_D, fill: K.tp, fillAlpha: 0.05,
        });
        for (let g = 0; g < 8; g++) {
          F.box(ctx, 72 + g * 48, ny + 34, 42, 42, `G${g}`, K.GPU[g], { size: 11, fillAlpha: 0.22 });
        }
      }
      // Inter-node InfiniBand link between Node 0 and Node 1
      F.vec(ctx, 210, 280, 210, 308, K.comm, { width: 2.4, head: 7 });
      F.vec(ctx, 320, 308, 320, 280, K.comm, { width: 2.4, head: 7 });
      F.tx(ctx, 'Inter-node IB: 50 GB/s per GPU -> PP, DP/ZeRO, CP, EP', 265, 422, { size: 11.5, color: K.comm, bold: true });
      F.tx(ctx, 'Rule of thumb: keep TP inside a node (80B on 64 nodes broke it)', 265, 444, { size: 11, color: C.GREY_B });

      // Right lower panel: Context-dependent walkthrough for an 80B model on 16 nodes (128 GPUs)
      const rx = 508, rw = 410;
      if (step <= 1) {
        F.panel(ctx, rx, 150, rw, 314, {
          title: 'Step 1 walkthrough: 80B model (1,280 GB static states)',
          color: K.oom, titleColor: K.oom, fill: K.oom, fillAlpha: 0.03,
        });
        F.facts(ctx, rx + 14, 192, rw - 28, [
          ['1 node (8 GPUs)', '640 GB HBM -> OOM', K.oom],
          ['2 nodes (16 GPUs)', '1,280 GB -> OOM (+acts)', K.oom],
          ['GPU-rich (16n, 128G)', 'TP=4/8 + PP or ZeRO-3', K.ok],
          ['GPU-poor (4n, 32G)', 'Full recompute + GAS', K.hi],
          ['1024+ GPU recipe', 'TP=8 + PP + ZeRO-2', K.fwd],
        ], { title: 'Decision rules (tile 39)', size: 11.5, lh: 26, color: C.GREY_D });
        F.box(ctx, rx + 14, 386, rw - 28, 60, 'Special additions when needed', K.ep, {
          size: 12, bold: true, fillAlpha: 0.14,
          sub: 'Add CP across nodes for 128K+ context; add EP for MoEs', subSize: 10.5,
        });
      } else if (step === 2) {
        F.panel(ctx, rx, 150, rw, 314, {
          title: 'Step 2 walkthrough: locking GBS = 1,048,576 tokens',
          color: K.hi, titleColor: K.hi, fill: K.hi, fillAlpha: 0.03,
        });
        F.box(ctx, rx + 18, 192, rw - 36, 46, 'GBS = DP × GAS × MBS × seq_len = 256 × 4,096', K.hi, {
          size: 12, bold: true, fillAlpha: 0.2,
        });
        F.facts(ctx, rx + 18, 254, rw - 36, [
          ['Too small GBS', 'Raise DP, GAS, or CP', K.ok],
          ['Too large GBS', 'Cut DP -> raise TP/PP', K.comm],
          ['80B @ 16n (DP=1)', 'GAS=256, MBS=1 (exact)', K.act],
          ['80B @ 32n (DP=4)', 'GAS=64, MBS=1 (exact)', K.act],
          ['80B @ 64n (DP=32)', 'GAS=4, MBS=2 (exact)', K.act],
        ], { title: 'Exact batch budget (s = 4,096)', size: 11.5, lh: 26, color: C.GREY_D });
      } else {
        F.panel(ctx, rx, 150, rw, 314, {
          title: step === 4 ? 'Step 3 model: TP=8 on one node vs TP=16 on two' : 'Step 3 walkthrough: tuning throughput and MFU',
          color: K.ok, titleColor: K.ok, fill: K.ok, fillAlpha: 0.03,
        });
        const tp8 = tpComp.tp8, tp16 = tpComp.tp16;
        // Side-by-side comparison bars for TP=8 vs TP=16 on 80B @ 16 nodes
        const rows = [
          ['TP=8, PP=4 (436 GB/s)', tp8.mfu_pct, tp8.t_tp_ms, K.ok],
          ['TP=16, PP=2 (361.7 GB/s)', tp16.mfu_pct, tp16.t_tp_ms, K.oom],
        ];
        rows.forEach((r, i) => {
          const yy = 200 + i * 74;
          F.tx(ctx, r[0], rx + 18, yy, { size: 12, color: r[3], align: 'left', bold: true });
          F.tx(ctx, `MFU ${r[1].toFixed(2)}%`, rx + rw - 18, yy, { size: 12, color: r[3], align: 'right', font: 'mono', bold: true });
          ctx.save();
          ctx.fillStyle = '#131722'; ctx.fillRect(rx + 18, yy + 10, rw - 36, 20);
          ctx.fillStyle = r[3]; ctx.globalAlpha = 0.8;
          ctx.fillRect(rx + 18, yy + 10, (r[1] / 35) * (rw - 36), 20);
          ctx.restore();
          F.tx(ctx, `TP comm per step: ${r[2].toFixed(0)} ms`, rx + 18, yy + 44, { size: 11, color: C.GREY_B, align: 'left', font: 'mono' });
        });
        F.facts(ctx, rx + 18, 356, rw - 36, [
          ['TP comm, TP=16 / TP=8', `${(tp16.t_tp_ms / tp8.t_tp_ms).toFixed(1)}x (2x is layers per GPU)`, K.oom],
          ['MFU advantage', `${(tp8.mfu_pct / tp16.mfu_pct).toFixed(2)}x for TP=8 (model)`, K.ok],
          ['Final step', 'Sweep MBS & ZeRO live', K.hi],
        ], { size: 11.5, lh: 24, color: C.GREY_D });
      }
    }, { st: 0 });

    s.step(
      'The playbook condenses 5D tuning into a 3-step recipe: (1) fit one model replica inside GPU HBM, (2) achieve target global batch size GBS, and (3) optimize throughput across the cluster.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'Step 1 (Fit in Memory): an 80B model holds 1,280 GB of mixed-precision states so 1 to 2 nodes OOM; GPU-rich clusters combine TP = 8 with PP or ZeRO-3, while GPU-poor runs add full recompute.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'At 1,024+ GPUs, the playbook recommends TP=8 intra-node combined with Pipeline Parallelism and ZeRO-2.');
      }
    );
    s.step(
      'Step 2 (Target GBS): lock DP · GAS · MBS · seq_len to the exact optimization batch size (1M tokens = 256 sequences at 4K), adjusting DP, GAS, or CP rather than letting batch size drift.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'Every valid config must satisfy DP · GAS · MBS = 256; adding GPUs without raising GBS shrinks GAS per rank.');
      }
    );
    s.step(
      'Step 3 (Maximize MFU): scale TP up to node size (8 GPUs on NVLink), trade ZeRO-3 for PP once inter-node DP comms saturate IB, and sweep MBS to keep Tensor Cores fed.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.7 });
        F.say(t, n, 'Aligning each parallelism axis with hardware bandwidth prevents critical-path collectives from crossing slow IB.');
      }
    );
    s.step(
      'Our cost model compares two layouts of 80B on 16 nodes at the playbook’s measured AllReduce bandwidth: TP collectives take 1,042 ms per step with TP = 8, PP = 4 and 3,159 ms with TP = 16, PP = 2, and MFU changes from 30.4% to 26.8%.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.7 });
        F.say(t, n, 'Of the 3.0x, a factor 2 comes from PP = 2 keeping twice the layers on each GPU. These are model values, not timings.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 8 (#s-4000-heatmap): Playbook 4,000+ Cluster Sweep (5 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-4000-heatmap');
    F.title(s, 'Benchmarking 4,000+ configs on 1 to 64 8xH100 nodes (seq = 4K, GBS = 1M)');
    const n = F.note(s, 'All 26 empirical cells from tile 40 satisfy DP·TP·PP = 8·nodes and DP·GAS·MBS = 256; peak MFU is 46.68%.');

    const nodesList = [64, 32, 16, 8, 4, 2, 1];
    const modelsList = ['1.34', '3.57', '8.86', '80.0'];
    const map = {};
    D.heatmap.forEach(item => { map[`${item.nodes}_${item.model}`] = item.cell; });

    const L = F.layer(s, (ctx, p) => {
      const mode = Math.round(p.st); // 0=all MFU, 1=1-node peak, 2=1.34B collapse, 3=80B U-curve, 4=ZeRO-0/1 dominance

      const gx = 92, gy = 72, cw = 132, ch = 50;
      // Column headers
      modelsList.forEach((m, c) => {
        F.tx(ctx, `${m}B`, gx + c * cw + cw / 2, gy - 12, { size: 12.5, color: C.WHITE, bold: true });
      });
      F.tx(ctx, 'Nodes', gx - 42, gy - 12, { size: 11.5, color: C.GREY_B, bold: true });

      nodesList.forEach((nd, r) => {
        const ry = gy + r * ch;
        F.tx(ctx, `${nd}n (${nd * 8}G)`, gx - 10, ry + ch / 2 + 1, { size: 11, color: C.GREY_A, align: 'right', font: 'mono' });
        modelsList.forEach((m, c) => {
          const cx = gx + c * cw;
          const cell = map[`${nd}_${m}`];
          if (!cell) {
            ctx.save();
            ctx.fillStyle = '#141720'; ctx.fillRect(cx + 2, ry + 2, cw - 4, ch - 4);
            ctx.strokeStyle = K.oom; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
            ctx.strokeRect(cx + 2, ry + 2, cw - 4, ch - 4);
            ctx.restore();
            F.tx(ctx, 'OOM (>80 GB)', cx + cw / 2, ry + ch / 2 + 1, { size: 10.5, color: K.oom });
            return;
          }

          let hi = false, dim = false;
          if (mode === 1) { hi = nd === 1; dim = nd !== 1; }
          else if (mode === 2) { hi = m === '1.34'; dim = m !== '1.34'; }
          else if (mode === 3) { hi = m === '80.0'; dim = m !== '80.0'; }
          else if (mode === 4) { hi = cell.zero === 0; }

          ctx.save();
          ctx.fillStyle = heatColor(cell.mfu);
          ctx.globalAlpha = dim ? 0.25 : 0.92;
          ctx.fillRect(cx + 2, ry + 2, cw - 4, ch - 4);
          ctx.globalAlpha = 1;
          ctx.strokeStyle = hi ? K.hi : '#090b10';
          ctx.lineWidth = hi ? 2.4 : 1.2;
          ctx.strokeRect(cx + 2, ry + 2, cw - 4, ch - 4);
          ctx.restore();

          const darkText = cell.mfu > 30 && !dim;
          const tCol = darkText ? '#090b10' : C.WHITE;
          F.tx(ctx, `${cell.mfu.toFixed(2)}%  ${(Math.round(cell.mem * 10 + 1e-6) / 10).toFixed(1)}G`, cx + cw / 2, ry + 17, {
            size: 11, color: tCol, font: 'mono', bold: true,
          });
          F.tx(ctx, `D${cell.dp} T${cell.tp} P${cell.pp} Z${cell.zero}`, cx + cw / 2, ry + 35, {
            size: 10, color: darkText ? '#1a2028' : '#d8d4c8', font: 'mono',
          });
        });
      });

      // Right-hand insight panel
      const rx = 640, rw = 294;
      const titles = [
        'Measured H100 sweep (tile 40)',
        '1-Node Peak Efficiency',
        '1.34B Strong-Scaling Wall',
        '80B Memory-to-Peak Curve',
        'ZeRO-0/1 Swept All 26 Cells',
      ];
      const panels = [
        [
          ['Total cells', '26 valid / 2 OOM', K.ok],
          ['Fixed context', 's = 4,096 tok', K.act],
          ['Fixed GBS', '1M tok (256 seq)', K.hi],
          ['Peak MFU', '46.68% (3.57B 1n)', K.ok],
          ['Lowest MFU', '5.25% (1.34B 64n)', K.oom],
        ],
        [
          ['1.34B @ 1n', '44.32% (PP2 Z1)', K.ok],
          ['3.57B @ 1n', '46.68% (PP2 Z1)', K.ok],
          ['8.86B @ 1n', '45.22% (PP4 Z1)', K.ok],
          ['80.0B @ 1-2n', 'OOM (<1280 GB)', K.oom],
          ['Why high?', 'High GAS, NVLink', K.hi],
        ],
        [
          ['1n -> 64n MFU', '44.32% -> 5.25%', K.oom],
          ['MFU drop', '8.44x collapse', K.oom],
          ['64x GPU speed', 'Only 7.58x faster', K.oom],
          ['64n config', 'DP128 TP2 PP2', K.comm],
          ['PP2 GAS=1', '50% idle bubble', K.oom],
        ],
        [
          ['4n (32 GPUs)', '14.76% (66.0 GB)', K.oom],
          ['8n (64 GPUs)', '30.65% (PP16)', K.hi],
          ['16n (128G)', '34.29% PEAK', K.ok],
          ['32n (256G)', '30.75% (PP16 Z1)', K.ok],
          ['64n (512G)', '17.79% (TP16 IB)', K.comm],
        ],
        [
          ['ZeRO-1 wins', '16 of 26 cells', K.ok],
          ['ZeRO-0 wins', '10 of 26 cells', K.fwd],
          ['ZeRO-2 / 3', '0 of 26 cells', K.hi],
          ['Why PP won', 'Optimized nanotron', K.pp],
          ['Lesson', 'Impl quality rules', K.hi],
        ],
      ];
      F.facts(ctx, rx, 72, rw, panels[mode], { title: titles[mode], size: 11.5, lh: 27, color: K.hi });

      // Mini MFU scaling sparkline below facts panel
      F.panel(ctx, rx, 266, rw, 156, { title: 'Measured MFU vs nodes', color: C.GREY_D, titleColor: C.GREY_A });
      const A = F.axes({
        x: rx + 36, y: 298, w: rw - 52, h: 92,
        xr: [1, 64], yr: [0, 52], logx: true,
        xt: [1, 4, 16, 64], yt: [0, 25, 50],
        fx: v => `${v}n`, fy: v => `${v}%`,
      });
      A.draw(ctx);
      const series = [
        ['1.34', K.oom],
        ['8.86', K.ok],
        ['80.0', K.fwd],
      ];
      series.forEach(([m, col]) => {
        const pts = [1, 2, 4, 8, 16, 32, 64]
          .filter(nd => map[`${nd}_${m}`])
          .map(nd => [nd, map[`${nd}_${m}`].mfu]);
        F.polyline(ctx, A, pts, col, { width: 2.2, dots: true, r: 3 });
      });
      F.tx(ctx, '1.34B', rx + 82, 412, { size: 10.5, color: K.oom, bold: true });
      F.tx(ctx, '8.86B', rx + 162, 412, { size: 10.5, color: K.ok, bold: true });
      F.tx(ctx, '80B', rx + 236, 412, { size: 10.5, color: K.fwd, bold: true });
    }, { st: 0 });

    s.step(
      'The playbook swept several thousand nanotron configurations across 1 to 64 8xH100 nodes (seq = 4K, GBS = 1M tokens); every winning cell reports its MFU, peak memory, and (DP, TP, PP, ZeRO) tuple.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'On 1 node (8 GPUs over NVLink), 1.34B, 3.57B, and 8.86B reach 44.32% to 46.68% MFU using PP+ZeRO-1 with high GAS; 80B cannot fit inside 640 GB of total HBM.',
      t => {
        t.to(L, { st: 1 }, { dur: 0.7 });
        F.say(t, n, 'Single-node NVLink achieves peak 46.68% MFU because communication is local and GAS = 16..128 hides bubbles.');
      }
    );
    s.step(
      'Scaling 1.34B to 64 nodes (512 GPUs) at fixed 1M GBS causes an 8.44x MFU collapse (44.32% down to 5.25%, only 7.58x speedup on 64x GPUs) as DP = 128 shrinks GAS to 1 and PP = 2 idles 50% of time.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.7 });
        F.say(t, n, 'Small models hit a hard strong-scaling wall when fixed GBS starves per-GPU compute relative to 512-GPU comms.');
      }
    );
    s.step(
      '80B displays a peaked curve: barely fitting at 4 nodes (14.76% MFU, 66.0 GB), surging to 34.29% peak at 16 nodes (PP = 32, TP = 4, GAS = 256), then falling to 17.79% at 64 nodes when TP = 16 crosses IB.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.7 });
        F.say(t, n, '80B achieves super-linear 9.29x speedup from 4 to 16 nodes once freed from tight memory constraints.');
      }
    );
    s.step(
      'Striking empirical finding: ZeRO-1 (16 cells) and ZeRO-0 (10 cells) won all 26 entries while ZeRO-3 won zero; the authors emphasize that code maturity (optimized PP vs unoverlapped TP) shifts winners.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.7 });
        F.say(t, n, 'Implementation quality matters as much as theory: optimizing PP flipped the lead over TP in nanotron.');
      }
    );
    s.done();
  })();

  /* ================================================================
   * Scene 9 (#s-sm-contention): Lessons Learned & SM Contention (4 steps)
   * ================================================================ */
  (function () {
    const s = new Scene('#s-sm-contention');
    F.title(s, 'Hidden contention: why overlapped NCCL steals GPU SMs from GEMM compute');
    const n = F.note(s, '5D theory assumed compute and communication overlap for free; on real H100s, NCCL kernels occupy compute SMs.');

    const L = F.layer(s, (ctx, p) => {
      const showContend = F.R(p, 1, 2);
      const showSmMap = F.R(p, 2, 3);
      const showBridge = F.R(p, 3, 4);

      // Top timeline: Ideal free overlap (0% slowdown)
      F.tx(ctx, 'Ideal 5D overlap assumption (132/132 SMs for GEMM, 0% contention)', 480, 62, { size: 12.5, color: K.ok, bold: true });
      F.overlapTimeline(ctx, {
        x: 42, y: 76, w: 876, laneH: 34, gap: 10, labelW: 130, t0: 0, t1: 10, tCur: 10, tLabel: 'ideal step = 6.0 ms (example)',
        lanes: [
          { name: 'Compute (GEMM)', color: K.fwd, blocks: [
            { t0: 0, t1: 2.0, label: 'Bwd L3', kind: 'bwd' },
            { t0: 2.0, t1: 4.0, label: 'Bwd L2', kind: 'bwd' },
            { t0: 4.0, t1: 6.0, label: 'Bwd L1', kind: 'bwd' },
          ] },
          { name: 'Comm (NCCL)', color: K.comm, blocks: [
            { t0: 2.0, t1: 3.8, label: 'AllReduce L3', kind: 'ar' },
            { t0: 4.0, t1: 5.8, label: 'AllReduce L2', kind: 'ar' },
          ] },
        ],
      });

      // Middle timeline: Realistic SM contention (NCCL uses 24 SMs -> 2.0 ms blocks take 2.44 ms at 108/132 SMs, total 6.9 ms = +15%)
      F.fade(ctx, 0.2 + 0.8 * showContend, () => {
        F.tx(ctx, 'Example with shared SMs: communication takes 24, overlapped GEMMs stretch', 480, 200, { size: 12.5, color: K.oom, bold: true });
        const tl = F.overlapTimeline(ctx, {
          x: 42, y: 238, w: 876, laneH: 32, gap: 10, labelW: 130, t0: 0, t1: 10, tCur: 10, tLabel: 'step = 6.9 ms (+15%, computed)',
          lanes: [
            { name: 'Compute (108 SMs)', color: K.bwd, blocks: [
              { t0: 0, t1: 2.0, label: 'Bwd L3 (full)', kind: 'bwd' },
              { t0: 2.0, t1: 4.44, label: 'Bwd L2 (slowed)', kind: 'bwd' },
              { t0: 4.44, t1: 6.88, label: 'Bwd L1 (slowed)', kind: 'bwd' },
            ] },
            { name: 'NCCL (24 SMs)', color: K.comm, blocks: [
              { t0: 2.0, t1: 4.4, label: 'NCCL AR L3', kind: 'ar' },
              { t0: 4.44, t1: 6.84, label: 'NCCL AR L2', kind: 'ar' },
            ] },
          ],
        });
        // Clean non-colliding callout bracket above Lane 0 spanning ideal end (6.0 ms) to slowed end (6.88 ms)
        const xIdeal = tl.X(6.0), xAct = tl.X(6.88);
        F.seg(ctx, xIdeal, 224, xIdeal, 238, K.oom, { width: 1.4 });
        F.seg(ctx, xAct, 224, xAct, 238, K.oom, { width: 1.4 });
        F.seg(ctx, xIdeal, 228, xAct, 228, K.oom, { width: 1.8 });
        F.tx(ctx, '+0.9 ms', (xIdeal + xAct) / 2, 220, { size: 11, color: K.oom, bold: true });
      });

      // Bottom: 132 H100 SM grid (left) + Operational lessons & Ch 7 bridge (right)
      F.fade(ctx, 0.15 + 0.85 * showSmMap, () => {
        F.panel(ctx, 42, 360, 426, 110, {
          title: 'Example split of 132 SMs during overlap',
          color: C.GREY_D, titleColor: C.WHITE,
        });
        // Draw 33 x 4 tiny SM cells (132 total): 108 blue GEMM, 24 gold NCCL
        for (let i = 0; i < 132; i++) {
          const col = i % 33, row = Math.floor(i / 33);
          const sx = 58 + col * 12, sy = 392 + row * 14;
          const isNccl = i >= 108;
          ctx.save();
          ctx.fillStyle = isNccl ? K.comm : K.fwd;
          ctx.globalAlpha *= 0.85;
          ctx.fillRect(sx, sy, 9, 10);
          ctx.restore();
        }
        F.tx(ctx, '108 SMs GEMM (81.8%)', 148, 458, { size: 11, color: K.fwd, bold: true });
        F.tx(ctx, '24 SMs NCCL (18.2%)', 362, 458, { size: 11, color: K.comm, bold: true });
      });

      F.fade(ctx, 0.15 + 0.85 * showBridge, () => {
        F.facts(ctx, 488, 360, 430, [
          ['Cluster hazards', 'Slurm kills, NCCL hangs', K.oom],
          ['Debug focus', 'NCCL logs & CUDA alloc', K.hi],
          ['Next frontier', 'Ch 7: SMs, Fusion, Flash', K.ok],
        ], { title: 'Lessons learned (tile 41)', size: 11.5, lh: 23, color: K.ok });
      });
    }, { st: 0 });

    s.step(
      'Every overlap inequality in Chapters 2 through 6 assumed communication streams run asynchronously on separate hardware with zero impact on GPU matrix-multiply throughput.',
      t => { t.set(L, { st: 0 }); }
    );
    s.step(
      'In reality, NCCL send/recv and AllReduce kernels execute on the exact same GPU Streaming Multiprocessors (SMs) as Tensor Core GEMMs, stretching overlapped backward blocks.',
      t => {
        t.to(L, { st: 2 }, { dur: 0.8 });
        F.say(t, n, 'Overlapping NCCL with GEMM reduces the SMs available to matrix math, creating hidden slowdown even with zero exposed comm.');
      }
    );
    s.step(
      'If communication takes 24 of 132 SMs, 82% remain for GEMMs and an overlapped 2.0 ms block needs 2.4 ms. DeepSeek-V3 reserves 20 SMs for its all-to-all kernels. The playbook gives no measured slowdown.',
      t => {
        t.to(L, { st: 3 }, { dur: 0.8 });
        F.say(t, n, 'SM contention is one reason why hidden communication is not free. Its size here is an example, not a measurement.');
      }
    );
    s.step(
      'Running 4,000+ Slurm jobs also surfaced operational bottlenecks (process cleanup, NCCL hangs, CUDA allocator fragmentation) and motivates diving inside GPU SMs, Triton fusion, and FlashAttention in Chapter 7.',
      t => {
        t.to(L, { st: 4 }, { dur: 0.8 });
        F.say(t, n, 'To push MFU further, Chapter 7 dives inside the GPU: SMs, SRAM tiling, kernel fusion, and FlashAttention.');
      }
    );
    s.done();
  })();
})();
