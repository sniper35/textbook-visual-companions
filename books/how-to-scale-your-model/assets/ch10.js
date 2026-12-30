/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 10:
 * "Programming TPUs in JAX" (book pp. 119-125, PDF pp. 120-126).
 * Uses engine/scene.js, engine/plot.js, assets/fig.js (ScaleFig), and assets/ch10-data.js (window.CH10).
 *
 * Colour key (ScaleFig.K):
 *   K.comp GREEN (compute-bound, MXU FLOPs/s C, T_math, backward dL/dx)
 *   K.comm RED (comms-bound, T_comms, exposed communication, contracting dim)
 *   K.weight PURPLE_A (weights W, W_in, W_out)
 *   K.act BLUE (activations In, Tmp, Out, HBM bandwidth, backward dL/dW)
 *   K.ici ORANGE (ICI links, collectives, ppermute / all_gather / psum / psum_scatter)
 *   K.axisX TEAL (mesh axis X / data & FSDP axis)
 *   K.axisY GOLD (mesh axis Y / tensor-parallel axis, roofline ridge point)
 *   K.axisZ PINK (mesh axis Z / third torus axis)
 *   K.opt MAROON_A (memory / optimizer states, overhead wall)
 *   K.hi YELLOW (active hop, chunk highlight, {U_Y} partial-sum badge, operating point)
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = window.ScaleFig;
  const D = window.CH10;
  if (!F || !D) return;

  const {
    K, lerp, clamp, W, G, Bt,
    vec, seg, dot, tx, panel, box, bow, fade, layer, facts,
    roofline, torusMesh, ringCollective, shardGrid, shardedMatmul,
  } = F;

  const go = (t, L, st, dur = 0.8) => t.to(L, { st }, { dur });
  const fx = (v, d = 1) => Number(v).toFixed(d);

  // ==================================================================
  // Scene 1: Two Schools of JAX Parallelism (Sec 10.1, book p. 119)
  // ==================================================================
  function sceneTwoSchools() {
    const s = new Scene('#s-two-schools');
    const n = F.note(s, 'A single logical tensor A[B, D] is physically distributed across an 8-chip 2x4 TPU mesh via NamedSharding(mesh, PartitionSpec).');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Two Schools of Multi-Device Programming in JAX', 480, 26, {
        size: 16.5, color: C.WHITE, bold: true,
      });

      // Top center: Physical 2x4 mesh (X=2 rows, Y=4 cols)
      panel(ctx, 28, 48, 434, 206, {
        title: 'Physical 2x4 Mesh (X=2, Y=4, 8 devices)',
        titleColor: K.axisX, color: C.GREY_D,
      });
      torusMesh(ctx, {
        x: 132, y: 112, nx: 4, ny: 2, nz: 1,
        dx: 86, dy: 64, chipW: 60, chipH: 34,
        wrapX: false, wrapY: false,
        axisLabels: ['Y', 'X'],
        chipLabel: (ix, iy) => `(${iy},${ix})`,
        chipColor: (ix, iy) => (p.st >= 2.5 && p.st < 3.5 ? K.ici : iy === 0 ? K.axisX : K.axisY),
        // only while GSPMD inserts collectives (step 3); a bare shard_map body sends nothing
        activeLinks: p.st >= 1.5 && p.st < 2.5 ? [
          { a: [0, 0], b: [1, 0], color: K.ici, arrow: true },
          { a: [1, 0], b: [2, 0], color: K.ici, arrow: true },
          { a: [2, 0], b: [3, 0], color: K.ici, arrow: true },
        ] : [],
      });

      // Top right: Logical sharded tensor A[B_X, D_Y]
      panel(ctx, 482, 48, 450, 206, {
        title: 'NamedSharding(mesh, P(\'X\', \'Y\'))',
        titleColor: K.act, color: C.GREY_D,
      });
      shardGrid(ctx, {
        x: 560, y: 112, w: 296, h: 92, rows: 2, cols: 4, gap: 5,
        name: 'In[B_{X}, D_{Y}]', nameColor: K.act,
        rowLabel: 'B_{X}', colLabel: 'D_{Y}',
        rowColor: K.axisX, colColor: K.axisY,
        localShape: 'local shard: [B/2, D/4]',
        cellText: (r, c) => `T(${r},${c})`,
        cellColor: (r, c) => (p.st >= 2.5 && p.st < 3.5 ? K.ici : r === 0 ? K.axisX : K.axisY),
      });

      // Bottom left: School 1 (jax.jit GSPMD)
      const jitOn = (p.st >= 0.5 && p.st < 2.5) || p.st >= 3.5; // step 5 uses both
      const jitGlow = jitOn ? 0.14 : 0.05;
      panel(ctx, 28, 272, 434, 198, {
        title: 'School 1: jax.jit (Automatic GSPMD)',
        titleColor: K.comp, color: jitOn ? K.comp : C.GREY_D,
        fill: K.comp, fillAlpha: jitGlow,
      });
      box(ctx, 48, 314, 118, 46, 'Global Array', K.act, { sub: '[B, D] view', size: 12.5, subSize: 11 });
      vec(ctx, 170, 337, 204, 337, K.comp, { width: 2.2, head: 7 });
      box(ctx, 208, 314, 112, 46, 'GSPMD / XLA', K.comp, { sub: 'infers comms', size: 12.5, subSize: 11 });
      vec(ctx, 324, 337, 354, 337, K.ici, { width: 2.2, head: 7 });
      box(ctx, 358, 314, 88, 46, 'HLO Ops', K.ici, { sub: 'auto AR/AG', size: 12.5, subSize: 11 });
      facts(ctx, 44, 370, 402, [
        ['Code view', 'Single global device', K.act],
        ['Control knobs', 'in/out + sharding_constraint', K.comp],
        ['Failure mode', 'Unintended blocking AllGather', K.comm],
      ], { size: 11.5, lh: 24, color: C.GREY_D });

      // Bottom right: School 2 (jax.shard_map)
      const smGlow = p.st >= 2.5 ? 0.14 : 0.05;
      panel(ctx, 482, 272, 450, 198, {
        title: 'School 2: jax.shard_map (Explicit Manual)',
        titleColor: K.ici, color: p.st >= 2.5 ? K.ici : C.GREY_D,
        fill: K.ici, fillAlpha: smGlow,
      });
      box(ctx, 502, 314, 118, 46, 'Local Shard', K.axisX, { sub: '[B/2, D/4]', size: 12.5, subSize: 11 });
      vec(ctx, 624, 337, 658, 337, K.ici, { width: 2.2, head: 7 });
      box(ctx, 662, 314, 122, 46, 'Explicit lax', K.ici, { sub: 'psum / ppermute', size: 12.5, subSize: 11 });
      vec(ctx, 788, 337, 818, 337, K.comp, { width: 2.2, head: 7 });
      box(ctx, 822, 314, 94, 46, 'Exact HLO', K.comp, { sub: 'overlapped', size: 12.5, subSize: 11 });
      facts(ctx, 498, 370, 418, [
        ['Code view', 'Per-chip local shard', K.axisX],
        ['Control knobs', 'in_specs, out_specs, lax.*', K.ici],
        ['Payoff', 'Custom overlap, zero surprise', K.comp],
      ], { size: 11.5, lh: 24, color: C.GREY_D });
    }, { st: 0 });

    s.step(
      'Every JAX multi-device program starts by binding physical chips into a named `Mesh` (here `2×4` with axes `X` and `Y`) and attaching a `NamedSharding(mesh, PartitionSpec(...))` to each logical array.',
      t => { t.mark(); }
    );
    s.step(
      'Under School 1 (`jax.jit`), you write single-device code over global shapes `[B, D]`. You specify `in_shardings` and `out_shardings`, and XLA GSPMD propagates shardings through the graph.',
      t => { go(t, L, 1); F.say(t, n, 'jax.jit keeps a global array view: GSPMD partitions operations automatically from boundary shardings.'); t.mark(); }
    );
    s.step(
      'Whenever GSPMD encounters a mismatched contracting axis or output sharding, it inserts collectives (`AllReduce`, `AllGather`, or `ReduceScatter`) automatically, which is fast to write but can emit unwanted blocking gathers.',
      t => { go(t, L, 2); F.say(t, n, 'Automatic collectives work well in the common case, yet profiling sometimes reveals an unintended blocking AllGather.'); t.mark(); }
    );
    s.step(
      'Under School 2 (`jax.shard_map`), your Python function receives only one chip\'s local shard `[B/2, D/4]`. Zero communication happens unless you invoke explicit `jax.lax` collectives.',
      t => { go(t, L, 3); F.say(t, n, 'jax.shard_map exposes local shard shapes directly so every byte crossing ICI is written explicitly.'); t.mark(); }
    );
    s.step(
      'In practice, both APIs compose seamlessly: `jax.jit` wraps `jax.shard_map` so you can drop into explicit ring collectives only for critical kernels while letting GSPMD handle the rest of the model.',
      t => { go(t, L, 4); F.say(t, n, 'Use jax.jit for rapid whole-model partitioning and jax.shard_map where explicit communication overlap matters.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 2: Code-Mapped jax.jit matmul_square & HLO (Sec 10.1.1, pp. 119-120)
  // ==================================================================
  function sceneJitMatmulHlo() {
    const jm = D.jit_matmul_hlo;
    const slip1 = D.book_slips.slip1_p120_ops_typo;
    const s = new Scene('#s-jit-matmul-hlo', {
      code: {
        title: 'jax.jit matmul_square (pp. 119-120)',
        lang: 'py',
        lines: [
          ['1', "mesh = Mesh(devs.reshape(2, 2), ('X', 'Y'))"],
          ['2', "P = lambda *a: NamedSharding(mesh, PartitionSpec(*a))"],
          ['3', "In = jnp.zeros((8, 2048), bf16, device=P('X', 'Y'))"],
          ['4', "W  = jnp.zeros((2048, 8192), bf16, device=P('Y', None))"],
          ['5', "def matmul_square(In, W):"],
          ['6', "    return jnp.einsum('bd,df->bf', jnp.square(In), W)"],
          ['7', "jit_mm = jax.jit(matmul_square, out_shardings=P('X', None))"],
          ['8', "compiled = jit_mm.lower(In, W).compile()"],
        ],
        vars: {
          mesh: K.axisX, In: K.act, W: K.weight, jit_mm: K.comp, compiled: K.ici,
        },
      },
    });
    const n = F.note(s, 'Step through the book\'s Section 10.1.1 example on a 2x2 mesh: In[B_X, D_Y] contracts with W[D_Y, F] along sharded D_Y.');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Automatic SPMD Partitioning & Real XLA HLO (Section 10.1.1)', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const isSlip = p.st >= 3.5;

      // Top sharded matmul diagram
      shardedMatmul(ctx, {
        A: {
          x: 42, y: 92, w: 152, h: 112, rows: 2, cols: 2,
          name: 'In[B_{X}, D_{Y}]', nameColor: K.act,
          rowLabel: 'B_{X}', colLabel: 'D_{Y}',
          rowColor: K.axisX, colColor: K.axisY,
          localShape: 'bf16[4, 1024]',
          contractSide: 'right',
          cellText: (r, c) => `(${r},${c})`,
          cellColor: (r, c) => (c === 0 ? K.axisX : K.axisY),
        },
        B: {
          x: 242, y: 92, w: 152, h: 112, rows: 2, cols: 1,
          name: isSlip ? 'W[D_{X}, F] (slip)' : 'W[D_{Y}, F]',
          nameColor: isSlip ? K.comm : K.weight,
          rowLabel: '', colLabel: 'F',
          rowColor: isSlip ? K.comm : K.axisY, colColor: K.weight,
          localShape: 'bf16[1024, 8192]',
          contractSide: 'top',
          cellText: (r) => (isSlip ? `X=${r}` : `Y=${r}`),
          cellColor: () => (isSlip ? K.comm : K.weight),
        },
        C: {
          x: 454, y: 92, w: 152, h: 112, rows: 2, cols: 1,
          name: '', nameColor: K.comp,
          rowLabel: '', colLabel: 'F',
          rowColor: K.axisX, colColor: K.comp,
          localShape: 'bf16[4, 8192]',
          unreduced: p.st >= 0.5 ? '{U_{Y}}' : null, // the matmul's own output stays a partial sum
          cellText: (r) => (p.st >= 0.5 ? `X=${r}` : ''),
          cellColor: () => (p.st >= 0.5 ? K.hi : C.GREY_D),
        },
        opLabel: '·_{D}',
        collective: p.st >= 1.5 ? {
          label: 'AllReduce_{Y}',
          sub: isSlip ? 'after permute' : 'spmd_generated',
          color: K.ici,
          u: clamp((p.st - 1.5) * 2),
        } : null,
        Cout: p.st >= 1.5 ? {
          x: 744, y: 92, w: 162, h: 112, rows: 2, cols: 1,
          name: 'Out[B_{X}, F]', nameColor: K.comp,
          rowLabel: '', colLabel: 'F',
          rowColor: K.axisX, colColor: K.comp,
          localShape: 'bf16[4, 8192]',
          cellText: (r) => `X=${r} done`,
          cellColor: () => K.comp,
        } : null,
      });
      // Place C's title left-aligned so it clears the right-aligned {U_Y} badge cleanly.
      tx(ctx, 'Out[B_{X}, F]', 450, 70, { size: 14.5, color: K.comp, font: 'math', align: 'left', bold: true });

      // Bottom left: Real XLA HLO excerpt
      panel(ctx, 36, 266, 540, 204, {
        title: isSlip ? 'Real HLO if W[D_X, F] (compiled with W cut to 256x512)' : 'Real Compiled HLO (JAX 0.12.1, 2x2 XLA CPU)',
        titleColor: isSlip ? K.comm : K.ici, color: isSlip ? K.comm : C.GREY_D,
        fill: isSlip ? K.comm : K.ici, fillAlpha: 0.05,
      });
      const hloLines = isSlip ? [
        ['%cp  = f32[128,512] collective-permute(%w)', K.comm],
        ['       source_target_pairs={{0,0},{1,2},{2,1},{3,3}}', K.comm],
        ['%dot = bf16[4,512] dot(%in_sq, %cp)', K.comp],
        ['%ar  = f32[4,512] all-reduce(%dot), groups=[2,2]', K.ici],
        ['Chips 1 and 2 swap their halves of W first', K.hi],
      ] : [
        ['%sq  = bf16[4,1024] multiply(%In, %In)', K.act],
        ['%dot = bf16[4,8192] dot(%sq, %W)', K.comp],
        ['       lhs_contract={1}, rhs_contract={0}', C.GREY_B],
        ['%ar  = f32[4,8192] all-reduce(%dot), groups=[2,2]', K.ici],
        ['       frontend_attributes={is_spmd_generated="true"}', K.hi],
      ];
      hloLines.forEach(([txt, col], idx) => {
        const y = 312 + idx * 30;
        if (isSlip ? idx < 2 : (p.st >= 0.5 && p.st < 1.5 && idx < 3) || (p.st >= 1.5 && p.st < 2.5 && idx > 2) || p.st >= 2.5) {
          ctx.save(); ctx.globalAlpha = 0.14; ctx.fillStyle = col;
          ctx.fillRect(46, y - 12, 520, 24); ctx.restore();
        }
        tx(ctx, txt, 54, y, { size: 12, color: col, font: 'mono', align: 'left' });
      });

      // Bottom right: Verified metrics panel
      facts(ctx, 596, 266, 330, isSlip ? [
        ['Code W spec', "P('Y', None)", K.comp],
        ['Prose p. 120 typo', 'W[D_X, F]', K.comm],
        ['Extra permute ops', String(slip1['collective-permute']), K.comm],
        ['AllReduce ops', String(slip1['all-reduce']), K.ici],
        ['Extra traffic', '2 of 4 chips swap W shards', K.comm],
      ] : [
        ['Local In shape', `(${jm.in_local[0]}, ${jm.in_local[1]})`, K.act],
        ['Local W shape', `(${jm.w_local[0]}, ${jm.w_local[1]})`, K.weight],
        ['Local Out shape', `(${jm.out_local[0]}, ${jm.out_local[1]})`, K.comp],
        ['HLO collectives', `${jm.ops['all-reduce']} AR, ${jm.ops['all-gather']} AG`, K.ici],
        ['bf16 rel error', jm.rel_err.toExponential(2), K.hi],
      ], { title: 'Verified 8-device XLA check', titleColor: K.comp, size: 11.5, lh: 30 });
    }, { st: 0 });

    s.step(
      'We build a `2×2` mesh `(\'X\', \'Y\')`, shard `In` across both axes (`bf16[8, 2048]` → local `[4, 1024]`), and shard `W` along contracting axis `Y` (`bf16[2048, 8192]` → local `[1024, 8192]`).',
      { hl: ['1', '2', '3', '4'], tok: ['mesh', 'In', 'W'], watch: { In_local: '(4,1024)', W_local: '(1024,8192)' } },
      t => { t.mark(); }
    );
    s.step(
      'Each chip squares its local `In` slice and runs a local `dot` over its `1024` contracting elements, yielding an unreduced partial sum `Out[B_X, F]{U_Y}` of local shape `[4, 8192]`.',
      { hl: ['5', '6'], tok: ['In', 'W'], watch: { dot_out: 'bf16[4,8192]{U_Y}' } },
      t => { go(t, L, 1); F.say(t, n, 'Contracting along sharded D_Y produces unreduced partial sums {U_Y} on each Y-axis pair.'); t.mark(); }
    );
    s.step(
      'Because `out_shardings=P(\'X\', None)` requests `F` replicated across `Y`, GSPMD automatically inserts a single `all-reduce` over `replica_groups=[2,2]` (`is_spmd_generated="true"`), reducing in promoted `f32` and casting back to `bf16`.',
      { hl: ['7', '8'], tok: ['jit_mm', 'compiled'], watch: { HLO_AR: 1, HLO_AG: 0, rel_err: '2.82e-3' } },
      t => { go(t, L, 2); F.say(t, n, 'Real XLA HLO confirms exactly 1 all-reduce and 0 all-gathers, matching unsharded bf16 to 2.82e-3.'); t.mark(); }
    );
    s.step(
      'Inspecting `.lower(In, W).compile().as_text()` lets you verify local shapes and collectives before ever launching a large training run on TPU slices.',
      { hl: ['8'], tok: ['compiled'], watch: { verified: 'yes' } },
      t => { go(t, L, 3); F.say(t, n, 'Always check compiled HLO text to confirm GSPMD inserted only the collectives you expect.'); t.mark(); }
    );
    s.step(
      'Book p. 120 slip check: bullet 1 prints `W[D_X, F]` while the code uses `P(\'Y\', None)` (`W[D_Y, F]`). Compiling `W[D_X, F]` in XLA forces an extra `collective-permute` on `W` before the `all-reduce`.',
      { hl: ['4'], tok: ['W'], watch: { typo_permutes: 1, typo_AR: 1 } },
      t => { go(t, L, 4); F.say(t, n, 'Mismatched axis W[D_X, F] forces XLA to permute W across chips before summing, confirming the p. 120 typo.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 3: Steering GSPMD with with_sharding_constraint (Sec 10.1.1, p. 121)
  // ==================================================================
  function sceneShardingConstraint() {
    const jm = D.jit_matmul_hlo;
    const s = new Scene('#s-sharding-constraint', {
      code: {
        title: 'with_sharding_constraint (p. 121)',
        lang: 'py',
        lines: [
          ['1', "def mlp(x, Win, Wout):"],
          ['2', "    hidden = jnp.einsum('bd,df->bf', x, Win)"],
          ['3', "    hidden = jax.lax.with_sharding_constraint("],
          ['4', "        hidden, P('X', 'Y'))  # vs P('X', None)"],
          ['5', "    return jnp.einsum('bf,df->bd', hidden, Wout)"],
        ],
        vars: { x: K.act, Win: K.weight, Wout: K.weight, hidden: K.hi },
      },
    });
    const n = F.note(s, 'Inside jax.jit, with_sharding_constraint is the primary lever to prevent GSPMD from inserting unwanted intermediate AllGathers.');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Steering GSPMD Intermediates with with_sharding_constraint', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const badMode = p.st >= 2 && p.st < 3;
      const fixedMode = p.st >= 3;

      // Top pipeline: x -> Win -> hidden -> Wout -> out
      panel(ctx, 28, 52, 904, 212, {
        title: badMode ? 'Bad Constraint: hidden constrained to P(\'X\', None) -> Unwanted AllGather'
          : fixedMode ? 'Megatron TP Constraint: hidden constrained to P(\'X\', \'Y\') -> Optimal 1 AllReduce'
          : 'Two-Layer MLP Graph inside jax.jit',
        titleColor: badMode ? K.comm : fixedMode ? K.comp : K.act,
        color: badMode ? K.comm : fixedMode ? K.comp : C.GREY_D,
      });

      shardGrid(ctx, {
        x: 64, y: 112, w: 84, h: 94, rows: 2, cols: 1,
        name: 'x[B_{X}, D]', nameColor: K.act, rowLabel: 'B_{X}', colLabel: 'D',
        cellText: r => `X=${r}`, cellColor: () => K.act,
      });
      if (p.st < 0.5) { // step 1: the inputs and the two sharded weights, nothing computed yet
        [[300, 'W_{in}[D, F_{Y}]'], [560, 'W_{out}[D, F_{Y}]']].forEach(([gx, nm]) => shardGrid(ctx, {
          x: gx, y: 112, w: 150, h: 94, rows: 1, cols: 2,
          name: nm, nameColor: K.weight, rowLabel: 'D', rowColor: C.GREY_B, colLabel: 'F_{Y}',
          cellText: (r, c) => `Y=${c}`, cellColor: () => K.weight,
        }));
        return bottom();
      }
      vec(ctx, 160, 159, 234, 159, K.weight, { width: 2.2, head: 7 });
      tx(ctx, 'W_{in}[D, F_{Y}]', 197, 134, { size: 11.5, color: K.weight, font: 'math', bold: true });

      shardGrid(ctx, {
        x: 248, y: 112, w: 106, h: 94, rows: 2, cols: 2,
        name: 'hidden[B_{X}, F_{Y}]', nameColor: K.hi, colLabel: 'F_{Y}',
        cellText: (r, c) => `(${r},${c})`, cellColor: (r, c) => (c === 0 ? K.axisX : K.axisY),
      });

      if (p.st < 1.5) { // step 2: the first contraction only
        box(ctx, 788, 108, 130, 102, '0 comms', K.comp, { sub: 'first matmul', size: 15, subSize: 12, bold: true });
        return bottom();
      }

      // Constraint arrow + optional bad AllGather box (no rowLabel on middle/right grids so arrows never hit text)
      if (badMode) {
        vec(ctx, 366, 159, 440, 159, K.comm, { width: 3, head: 8 });
        tx(ctx, 'AllGather_{Y}', 403, 134, { size: 12, color: K.comm, bold: true });
        shardGrid(ctx, {
          x: 454, y: 112, w: 106, h: 94, rows: 2, cols: 1, replicated: true,
          name: 'hidden[B_{X}, F]', nameColor: K.comm, colLabel: 'F (rep)',
          cellText: r => `Full F (X=${r})`, cellColor: () => K.comm, cellSize: 11,
        });
      } else {
        vec(ctx, 366, 159, 440, 159, fixedMode ? K.comp : K.hi, { width: 2.6, head: 8 });
        tx(ctx, fixedMode ? '0 comms' : 'constraint', 403, 134, { size: 12, color: fixedMode ? K.comp : K.hi, bold: true });
        shardGrid(ctx, {
          x: 454, y: 112, w: 106, h: 94, rows: 2, cols: 2,
          name: 'hidden[B_{X}, F_{Y}]', nameColor: fixedMode ? K.comp : K.hi,
          colLabel: 'F_{Y}',
          cellText: (r, c) => `(${r},${c})`, cellColor: () => (fixedMode ? K.comp : K.hi),
        });
      }

      vec(ctx, 572, 159, 654, 159, K.ici, { width: 2.5, head: 8 });
      tx(ctx, 'W_{out}[D, F_{Y}]', 613, 134, { size: 11.5, color: K.weight, font: 'math', bold: true });
      tx(ctx, 'AllReduce_{Y}', 613, 184, { size: 11.5, color: K.ici, bold: true });

      shardGrid(ctx, {
        x: 668, y: 112, w: 96, h: 94, rows: 2, cols: 1,
        name: 'Out[B_{X}, D]', nameColor: K.comp, colLabel: 'D',
        cellText: r => `X=${r}`, cellColor: () => K.comp,
      });

      // Right mini-summary inside top panel
      box(ctx, 788, 108, 130, 102, badMode ? '2 comms' : '1 comm', badMode ? K.comm : K.comp, {
        sub: badMode ? '1 AG + 1 AR' : '0 AG + 1 AR', size: 15, subSize: 12, bold: true,
      });

      bottom();

      // Bottom comparison panels
      function bottom() {
      facts(ctx, 36, 282, 434, [
        ['Constraint', "P('X', 'Y')", K.comp],
        ['HLO dot ops', String(jm.ops_tp.dot), K.act],
        ['HLO all-gather ops', String(jm.ops_tp['all-gather']), K.comp],
        ['HLO all-reduce ops', String(jm.ops_tp['all-reduce']), K.ici],
        ['Verdict', 'Optimal Megatron TP', K.comp],
      ], { title: 'TP-Constrained HLO (Verified)', titleColor: K.comp, color: fixedMode ? K.comp : C.GREY_D, size: 11.5, lh: 29 });

      facts(ctx, 490, 282, 434, [
        ['Constraint', "P('X', None)", K.comm],
        ['HLO dot ops', String(jm.ops_rep.dot), K.act],
        ['HLO all-gather ops', String(jm.ops_rep['all-gather']), K.comm],
        ['HLO all-reduce ops', String(jm.ops_rep['all-reduce']), K.ici],
        ['Numerical diff', jm.mlp_max_diff.toExponential(1), K.hi],
      ], { title: 'Replicated-Hidden HLO (Verified)', titleColor: K.comm, color: badMode ? K.comm : C.GREY_D, size: 11.5, lh: 29 });
      }
    }, { st: 0 });

    s.step(
      'In a two-layer MLP (`x @ Win` followed by `hidden @ Wout`), `x` starts as `[B_X, D]` and both `Win` and `Wout` are sharded along `F_Y` (`[D, F_Y]`).',
      { hl: ['1', '2'], tok: ['x', 'Win', 'hidden'], watch: { x: '[B_X,D]', Win: '[D,F_Y]' } },
      t => { t.mark(); }
    );
    s.step(
      'The first contraction `einsum(\'bd,df->bf\', x, Win)` naturally produces `hidden[B_X, F_Y]` with zero communication across the mesh.',
      { hl: ['2'], tok: ['hidden'], watch: { hidden: '[B_X,F_Y]', comms: 0 } },
      t => { go(t, L, 1); F.say(t, n, 'Up-projection keeps hidden activations sharded along F_Y with zero ICI traffic.'); t.mark(); }
    );
    s.step(
      'If GSPMD (or a bad constraint `P(\'X\', None)`) replicates `hidden` along `F`, XLA inserts a giant `AllGather` across `Y` right before the second matmul. Our real HLO test records `1 all-gather + 1 all-reduce`.',
      { hl: ['3', '4'], tok: ['hidden'], watch: { constraint: "P('X',None)", AG: 1, AR: 1 } },
      t => { go(t, L, 2); F.say(t, n, 'Replicating hidden forces an unnecessary AllGather of the wide [B/X, F] tensor.'); t.mark(); }
    );
    s.step(
      'Annotating `hidden = jax.lax.with_sharding_constraint(hidden, P(\'X\', \'Y\'))` forces GSPMD to keep `hidden` sharded along `F_Y`, eliminating the `AllGather` completely (`0 all-gather + 1 all-reduce`).',
      { hl: ['3', '4', '5'], tok: ['hidden', 'Wout'], watch: { constraint: "P('X','Y')", AG: 0, AR: 1 } },
      t => { go(t, L, 3); F.say(t, n, 'Constraining hidden to P(\'X\', \'Y\') drops HLO all-gathers to 0 while keeping outputs bit-identical.'); t.mark(); }
    );
    s.step(
      'Both variants produce identical outputs (`max_diff = 0.0e+0`), yet the constrained graph avoids communicating the wide hidden dimension `F`. The authors of the book say 90% of what they do to control shardings under `jax.jit` is boundary shardings plus such constraints.',
      { hl: ['3', '4', '5'], tok: ['hidden', 'Wout'], watch: { max_diff: '0.0e+0' } },
      t => { go(t, L, 4); F.say(t, n, 'Same mathematics, completely different ICI traffic: always verify constraints in compiled HLO.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 4: Code-Mapped shard_map slice_and_average (Sec 10.1.2, p. 121)
  // ==================================================================
  function sceneSliceAverage() {
    const sl = D.shard_map_slice;
    const s = new Scene('#s-slice-average', {
      code: {
        title: 'slice_and_average (book p. 121)',
        lang: 'py',
        lines: [
          ['1', "mesh = Mesh(devs.reshape(2, 4), ('x', 'y'))"],
          ['2', "x = jnp.arange(512, device=NamedSharding(mesh, P(('x','y'))))"],
          ['3', "@shard_map(mesh=mesh, in_specs=P(('x','y')), out_specs=P(None))"],
          ['4', "def slice_and_average(local_x):"],
          ['5', "    assert local_x.shape == (64,)"],
          ['6', "    return jax.lax.pmean(local_x[:4], axis_name=('x', 'y'))"],
          ['7', "out = slice_and_average(x)  # shape (4,)"],
        ],
        vars: { mesh: K.axisX, x: K.act, local_x: K.hi, out: K.comp },
      },
    });
    const n = F.note(s, 'Inside shard_map, each of the 8 chips sees only its 64-element slice of arange(512).');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Device-Local Programming in jax.shard_map: slice_and_average', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Global array strip at top
      panel(ctx, 28, 52, 904, 74, {
        title: 'Global Logical Array x = arange(512), sharded P((\'x\', \'y\')) across 8 chips',
        titleColor: K.act, color: C.GREY_D,
      });
      for (let k = 0; k < 8; k++) {
        const bx = 46 + k * 109;
        const lo = k * 64, hi = lo + 63;
        box(ctx, bx, 84, 102, 32, `${lo}..${hi}`, K.CHIP[k], {
          size: 12, font: 'mono', bold: true, fillAlpha: 0.22,
        });
      }

      // Middle: 8 local device cards showing local_x[:4]
      const showSlice = p.st >= 1;
      for (let k = 0; k < 8; k++) {
        const colIdx = k % 4, rowIdx = Math.floor(k / 4);
        const cx = 42 + colIdx * 224, cy = 148 + rowIdx * 108;
        const base = k * 64;
        panel(ctx, cx, cy, 206, 92, {
          title: `Chip (${rowIdx},${colIdx}) · id=${k}`,
          titleColor: K.CHIP[k], color: showSlice ? K.CHIP[k] : C.GREY_D,
          fill: K.CHIP[k], fillAlpha: showSlice ? 0.08 : 0.03,
        });
        tx(ctx, `local_x: [${base}..${base + 63}]`, cx + 103, cy + 44, {
          size: 12, color: C.GREY_A, font: 'mono',
        });
        if (showSlice) {
          box(ctx, cx + 12, cy + 56, 182, 26,
            `[:4] = [${base},${base + 1},${base + 2},${base + 3}]`,
            K.hi, { size: 11.5, font: 'mono', bold: true, fillAlpha: 0.24 });
        } else {
          tx(ctx, 'local shape: (64,)', cx + 103, cy + 68, { size: 12, color: C.GREY_B, font: 'mono' });
        }
      }

      // Bottom: pmean across ('x', 'y') -> [224, 225, 226, 227]
      const showMean = p.st >= 2;
      panel(ctx, 28, 372, 904, 100, {
        title: showMean ? 'jax.lax.pmean(local_x[:4], axis_name=(\'x\', \'y\')) -> out_specs=P(None)' : 'Waiting for cross-device reduction',
        titleColor: showMean ? K.comp : C.GREY_B,
        color: showMean ? K.comp : C.GREY_D,
        fill: K.comp, fillAlpha: showMean ? 0.08 : 0.02,
      });
      if (showMean) {
        tx(ctx, 'Mean of 64·k + [0, 1, 2, 3] over k = 0..7:', 50, 418, {
          size: 13, color: C.GREY_A, align: 'left',
        });
        tx(ctx, '64 · (0+1+2+3+4+5+6+7)/8 = 224', 50, 444, {
          size: 13, color: K.hi, font: 'mono', align: 'left', bold: true,
        });
        const vals = sl.out_values;
        vals.forEach((v, i) => {
          box(ctx, 470 + i * 110, 404, 96, 48, `${v.toFixed(1)}`, K.comp, {
            sub: `out[${i}]`, size: 15, font: 'mono', bold: true, subSize: 11.5,
          });
        });
      } else {
        tx(ctx, showSlice ? 'Eight (4,) slices, one per chip. Nothing has crossed ICI yet.' : 'Each chip holds a 1/8th shard, shape (64,).', 480, 430, {
          size: 13.5, color: C.GREY_B,
        });
      }
    }, { st: 0 });

    s.step(
      'We shard a 1D array `arange(512)` across both axes `(\'x\', \'y\')` of a `2×4` mesh (`8` chips). Each chip holds `512 / 8 = 64` consecutive integers.',
      { hl: ['1', '2'], tok: ['mesh', 'x'], watch: { global: '(512,)', local: '(64,)' } },
      t => { t.mark(); }
    );
    s.step(
      'Inside `slice_and_average`, `local_x.shape` is `(64,)`, not `(512,)`. Slicing `local_x[:4]` grabs `[0,1,2,3]` on chip 0, `[64,65,66,67]` on chip 1, up to `[448,449,450,451]` on chip 7 simultaneously.',
      { hl: ['3', '4', '5'], tok: ['local_x'], watch: { slice_len: 4, stride: 64 } },
      t => { go(t, L, 1); F.say(t, n, 'A simple local slice x[:4] extracts a strided non-uniform selection across all 8 chips with zero reshuffling.'); t.mark(); }
    );
    s.step(
      'Calling `jax.lax.pmean(local_x[:4], axis_name=(\'x\', \'y\'))` averages those eight 4-element vectors into `[224.0, 225.0, 226.0, 227.0]`, matching our closed-form check with `max_abs_err = 0.0`.',
      { hl: ['6', '7'], tok: ['local_x', 'out'], watch: { out: '[224,225,226,227]', err: 0.0 } },
      t => { go(t, L, 2); F.say(t, n, 'pmean reduces across all 8 chips into a replicated (4,) array: [224.0, 225.0, 226.0, 227.0].'); t.mark(); }
    );
    s.step(
      'Expressing this strided local slice in global `jax.jit` would require index gathering and reshaping that can confuse GSPMD. In `shard_map`, the intent is two lines of exact local code.',
      { hl: ['4', '6'], tok: ['local_x', 'out'], watch: { out_shape: '(4,)' } },
      t => { go(t, L, 3); F.say(t, n, 'Local per-chip semantics make non-uniform slicing and custom ring collectives straightforward.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 5: Code-Mapped AllGather Collective Matmul on 4-Chip Ring (pp. 122-123)
  // ==================================================================
  function sceneCollectiveMatmulRing() {
    const s = new Scene('#s-collective-matmul-ring', {
      code: {
        title: 'AllGather Collective Matmul (pp. 122-123)',
        lang: 'py',
        lines: [
          ['1', "axis_size = jax.lax.axis_size('Y')   # 4"],
          ['2', "idx = jax.lax.axis_index('Y')        # 0..3"],
          ['3', "for i in range(axis_size - 1):       # i = 0,1,2"],
          ['4', "    off = ((idx + i) % 4) * chunk_size"],
          ['5', "    rhs_c = dynamic_slice_in_dim(rhs, off, chunk_size, 0)"],
          ['6', "    accum = accum + lhs @ rhs_c"],
          ['7', "    lhs = ppermute(lhs, 'Y', [(j,(j-1)%4)...])"],
          ['8', "rhs_last = dynamic_slice_in_dim(rhs, ((idx+3)%4)*c, c, 0)"],
          ['9', "return accum + lhs @ rhs_last"],
        ],
        vars: { lhs: K.act, rhs_c: K.weight, accum: K.comp, ppermute: K.ici },
      },
    });
    const n = F.note(s, 'AllGather collective matmul computes A[B_X, D_Y] @ W[D, F_Y] -> Out[B_X, F_Y] by overlapping chunk matmuls with circular left ppermutes.');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'AllGather Collective Matmul on a 4-Chip Y-Ring (Y = 4)', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const stepIdx = Math.min(3, Math.floor(p.st));
      const frac = p.st - Math.floor(p.st);
      const isPermuting = p.st >= 0.5 && p.st < 4;
      const done = p.st >= 4;

      // Left: 4-chip ring showing which A shard each chip holds at iteration stepIdx
      panel(ctx, 24, 48, 524, 424, {
        title: done ? 'Finished: All 4 Chunks Accumulated on Every Chip'
          : `Iteration i = ${stepIdx}: Multiply cur_lhs @ W_chunk${stepIdx === 3 ? ', no shift' : isPermuting ? ' while shifting left' : ''}`,
        titleColor: done ? K.comp : K.ici, color: C.GREY_D,
      });

      const chips = [0, 1, 2, 3].map(chip => {
        const curA = (chip + Math.min(stepIdx, 3)) % 4;
        return {
          label: `TPU ${chip} (idx=${chip})`,
          color: K.CHIP[chip],
          shards: [0, 1, 2, 3].map(k => {
            const accDone = done ? true : k < stepIdx + 1;
            const srcK = (chip + k) % 4;
            return {
              text: `A${srcK}`,
              color: srcK === curA && !done ? K.hi : K.CHIP[srcK],
              empty: !accDone,
            };
          }),
        };
      });

      const transfers = (isPermuting && stepIdx < 3) ? [0, 1, 2, 3].map(chip => {
        const curA = (chip + stepIdx) % 4;
        return {
          from: chip,
          to: (chip - 1 + 4) % 4,
          dir: -1,
          u: frac > 0.05 ? frac : 0.52,
          color: K.CHIP[curA],
          text: `A${curA}`,
        };
      }) : [];

      ringCollective(ctx, {
        cx: 286, cy: 256, rx: 166, ry: 120, n: 4, bidirectional: false,
        chipW: 128, chipH: 58,
        centerTitle: done ? '4/4 chunks summed' : `Step i = ${stepIdx} of 3`,
        centerSub: done ? '0 AG, 3 ppermutes' : `perm: j -> (j-1) mod 4`,
        chips,
        transfers,
      });

      // Right: Detailed view of TPU 0's local computation & W slice
      panel(ctx, 566, 48, 370, 232, {
        title: 'Inside TPU 0 (idx = 0): Local Chunk Matmul',
        titleColor: K.act, color: C.GREY_D,
      });
      const activeK = Math.min(stepIdx, 3);
      shardGrid(ctx, {
        x: 590, y: 106, w: 96, h: 112, rows: 1, cols: 1,
        name: `cur_lhs = A_{${activeK}}`, nameColor: K.CHIP[activeK],
        localShape: '[B/2, D/4]',
        cellText: () => `A${activeK}`, cellColor: () => K.CHIP[activeK],
      });
      tx(ctx, '·', 704, 162, { size: 22, color: K.comm, font: 'math', bold: true });
      shardGrid(ctx, {
        x: 722, y: 106, w: 86, h: 112, rows: 4, cols: 1, gap: 3,
        name: 'W[D, F_{0}]', nameColor: K.weight,
        localShape: '[D, F/4]',
        cellText: r => `W${r}`,
        cellColor: r => (r === activeK ? K.hi : r < activeK || done ? K.comp : C.GREY_D),
        cellSize: 11.5,
      });
      vec(ctx, 816, 162, 838, 162, K.comp, { width: 2.2, head: 7 });
      box(ctx, 844, 118, 78, 88, done ? 'Out₀' : `acc`, done ? K.comp : K.hi, {
        sub: `${Math.min(stepIdx + 1, 4)}/4`, size: 13, subSize: 12, font: 'mono', bold: true,
      });

      // Bottom right: Verified HLO & state facts
      facts(ctx, 566, 294, 370, [
        ['TPU 0 holds lhs', `A${activeK} (offset ${activeK}·D/4)`, K.CHIP[activeK]],
        ['W slice offset', `((0+${activeK})%4)·D/4`, K.weight],
        ['HLO ppermutes', String(D.collective_matmul_ag.hlo_cm['collective-permute']), K.ici],
        ['HLO all-gather', String(D.collective_matmul_ag.hlo_cm['all-gather']), K.comp],
        ['fp32 rel error', D.collective_matmul_ag.rel_err.toExponential(2), K.hi],
      ], { title: 'Verified 8-device XLA check', titleColor: K.comp, size: 11.5, lh: 27 });
    }, { st: 0 });

    s.step(
      'At `i = 0`, every chip `idx` holds its own local shard <code>A<sub>idx</sub></code> (`[B/2, D/4]`) and the full contracting dimension of its weight slice <code>W[:, F<sub>idx</sub>]</code> (`[D, F/4]`). TPU 0 multiplies <code>A<sub>0</sub> @ W<sub>0</sub></code>.',
      { hl: ['1', '2', '3', '4', '5', '6'], tok: ['lhs', 'rhs_c', 'accum'], watch: { i: 0, TPU0_lhs: 'A0', W_slice: 'W0' } },
      t => { t.mark(); }
    );
    s.step(
      'While `lhs @ rhs_c` executes on the MXU, `jax.lax.ppermute` shifts `lhs` one chip left (`j -> (j-1) mod 4`). At `i = 1`, TPU 0 now holds <code>A<sub>1</sub></code> and slices <code>W<sub>1</sub></code> at offset `((0+1)%4)*chunk`.',
      { hl: ['4', '5', '6', '7'], tok: ['lhs', 'rhs_c', 'ppermute'], watch: { i: 1, TPU0_lhs: 'A1', W_slice: 'W1' } },
      t => { go(t, L, 1); F.say(t, n, 'Step i = 1: TPU 0 multiplies A_{1} @ W_{1} while ppermute delivers A_{2} from TPU 1.'); t.mark(); }
    );
    s.step(
      'At `i = 2`, TPU 0 receives <code>A<sub>2</sub></code> and accumulates <code>A<sub>2</sub> @ W<sub>2</sub></code>, while a third circular left shift brings <code>A<sub>3</sub></code> onto TPU 0.',
      { hl: ['4', '5', '6', '7'], tok: ['lhs', 'rhs_c', 'ppermute'], watch: { i: 2, TPU0_lhs: 'A2', W_slice: 'W2' } },
      t => { go(t, L, 2); F.say(t, n, 'Step i = 2: third chunk matmul overlaps with the third and final ppermute.'); t.mark(); }
    );
    s.step(
      'At the final chunk `i = 3` (`axis_size - 1`), TPU 0 multiplies <code>A<sub>3</sub> @ W<sub>3</sub></code> and skips the trailing `ppermute` because `lhs` is discarded on return.',
      { hl: ['8', '9'], tok: ['lhs', 'accum'], watch: { i: 3, TPU0_lhs: 'A3', permutes: 3 } },
      t => { go(t, L, 3); F.say(t, n, 'Final step i = 3 omits the trailing ppermute, saving one redundant ICI hop.'); t.mark(); }
    );
    s.step(
      'Book p. 123 comment note: after `3` left shifts, TPU `idx` holds <code>A<sub>(idx+3)%4</sub></code> (`[3, 0, 1, 2]`), not its original shard <code>A<sub>idx</sub></code>. Skipping the 4th permute saves communication rather than restoring `lhs`.',
      { hl: ['8', '9'], tok: ['lhs'], watch: { final_lhs: '[A3,A0,A1,A2]' } },
      t => { go(t, L, 4); F.say(t, n, 'Every chip finishes with the exact full sum A_{0}·W_{0} + A_{1}·W_{1} + A_{2}·W_{2} + A_{3}·W_{3}.'); t.mark(); }
    );
    s.step(
      'Real XLA HLO confirms `3 collective-permute` ops, `4 dot` ops, and `0 all-gather` ops, matching `jax.jit` with exact integer equality and `3.00e-7` fp32 relative error.',
      { hl: ['9'], tok: ['accum'], watch: { ppermutes: 3, AG: 0, rel_err: '3.00e-7' } },
      t => { go(t, L, 5); F.say(t, n, 'Zero blocking AllGather remains in HLO: communication is decomposed into 3 overlapped ring hops.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 6: Blocking jax.jit vs Overlapped shard_map Timeline (pp. 123-124)
  // ==================================================================
  function sceneOverlapTimeline() {
    const sl2 = D.book_slips;
    const s = new Scene('#s-overlap-timeline');
    const n = F.note(s, 'Comparing the book\'s TPU Trace Viewer profiles (pp. 123-124): blocking AllGather (311.989 us) vs overlapped collective matmul (234.826 us) vs unsharded compute floor (224 us).', { y: 496 });

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Execution Timeline: Blocking jax.jit vs Overlapped shard_map (Book pp. 123-124)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const x0 = 152, wT = 740, maxUs = 330;
      const toX = us => x0 + (us / maxUs) * wT;

      // Time axis ticks
      for (const tick of [0, 50, 100, 150, 200, 224, 250, 300]) {
        if (tick === 224 && p.st < 1.5) continue; // the floor belongs to track 3
        const txp = toX(tick);
        seg(ctx, txp, 52, txp, 290, tick === 224 ? K.comp : '#1d2029', {
          width: tick === 224 ? 1.5 : 1, dash: tick === 224 ? [4, 4] : null,
        });
        tx(ctx, `${tick} us`, txp, 304, {
          size: 11.5, color: tick === 224 ? K.comp : C.GREY_C, font: 'mono',
        });
      }

      // Row 1: Blocking jax.jit (311.989 us = 87.989 us blocking AllGather + 224 us fusion)
      const r1y = 58;
      tx(ctx, '1. jax.jit', 138, r1y + 18, { size: 13, color: K.comm, align: 'right', bold: true });
      tx(ctx, '311.989 us', 138, r1y + 36, { size: 11.5, color: C.GREY_B, font: 'mono', align: 'right' });
      panel(ctx, x0, r1y, wT, 60, { color: C.GREY_D, radius: 5 });
      box(ctx, toX(0), r1y + 5, toX(87.99) - toX(0), 22, 'all-gather.6 (88 us)', K.comm, { size: 11, font: 'mono', bold: true });
      box(ctx, toX(0), r1y + 32, toX(87.99) - toX(0), 22, 'MXU idle', K.opt, { size: 10.5, font: 'mono', fillAlpha: 0.14, dash: [3, 3] });
      box(ctx, toX(87.99), r1y + 32, toX(311.99) - toX(87.99), 22, '', K.comp);
      tx(ctx, 'fusion / dot_general (224 us)', toX(155), r1y + 44, { size: 11.5, color: C.WHITE, font: 'mono', bold: true });

      // Row 2: Overlapped shard_map (234.826 us screenshot / 244 us text)
      const u2 = clamp(p.st);
      fade(ctx, u2, () => {
        const r2y = 136;
        tx(ctx, '2. shard_map', 138, r2y + 18, { size: 13, color: K.ici, align: 'right', bold: true });
        tx(ctx, '234.826 us*', 138, r2y + 36, { size: 11.5, color: K.hi, font: 'mono', align: 'right' });
        panel(ctx, x0, r2y, wT, 60, { color: u2 > 0.5 ? K.ici : C.GREY_D, radius: 5 });
        // Read off the p. 124 screenshot: one 4.3 us collective op, then four fusions filling the span.
        const startShift = 4.3;
        const chunkW = (234.826 - startShift) / 4;
        for (let k = 0; k < 4; k++) {
          const sx = toX(startShift + k * chunkW);
          const sw = toX(startShift + (k + 1) * chunkW) - sx - 2;
          box(ctx, sx, r2y + 32, sw, 22, `dot ${k}`, K.comp, { size: 11, font: 'mono', bold: true });
          if (k < 3) {
            box(ctx, sx + 4, r2y + 5, sw - 6, 22, `A shard ${k + 1} in flight`, K.ici, { size: 10.5, dash: [3, 3] });
          }
        }
        box(ctx, toX(0), r2y + 5, toX(startShift) - toX(0), 49, '', K.hi, { fillAlpha: 0.35 });
      });

      // Row 3: Unsharded compute floor (224 us)
      const u3 = clamp(p.st - 1);
      fade(ctx, u3, () => {
        const r3y = 214;
        tx(ctx, '3. Compute floor', 138, r3y + 18, { size: 13, color: K.comp, align: 'right', bold: true });
        tx(ctx, '224.0 us', 138, r3y + 36, { size: 11.5, color: K.comp, font: 'mono', align: 'right' });
        panel(ctx, x0, r3y, wT, 60, { color: u3 > 0.5 ? K.comp : C.GREY_D, radius: 5 });
        box(ctx, toX(0), r3y + 32, toX(224) - toX(0), 22, 'Unsharded contracting matmul (224 us)', K.comp, { size: 11.5, font: 'mono', bold: true });
        tx(ctx, '0 ICI communication (baseline lower bound)', toX(112), r3y + 16, { size: 11.5, color: C.GREY_B });
      });

      // Bottom summary cards cleanly above F.note (y = 324..432 vs F.note at y = 496)
      facts(ctx, 28, 324, 444, [
        ['Blocking jax.jit (p. 123)', `${sl2.slip2_p124_t_jit_img_us.toFixed(3)} us`, K.comm],
        ['shard_map screenshot (p. 124)', `${sl2.slip2_p124_t_cm_img_us.toFixed(3)} us`, K.comp],
        ['shard_map prose (p. 124)', `${sl2.slip2_p124_t_cm_text_us.toFixed(1)} us`, K.hi],
      ], { title: 'Book TPU Trace Viewer Numbers', titleColor: K.ici, size: 11.5, lh: 23 });

      facts(ctx, 488, 324, 444, [
        ['Speedup (screenshot / prose)', `${sl2.slip2_p124_speedup_img.toFixed(3)}x / ${sl2.slip2_p124_speedup_text.toFixed(3)}x`, K.comp],
        ['Overhead cut (img / prose)', `${sl2.slip2_p124_overhead_cut_img_pct.toFixed(1)}% / ${sl2.slip2_p124_overhead_cut_text_pct.toFixed(1)}%`, K.hi],
        ['Gap to 224 us floor', '10.8 us (4.8%) / 20 us (8.9%)', K.act],
      ], { title: 'Measured Overlap Efficiency', titleColor: K.comp, size: 11.5, lh: 23 });
    }, { st: 0 });

    s.step(
      'In the default `jax.jit` profile (book p. 123), the MXU sits completely idle for ~88 us while `all-gather.6` fetches `A`, then spends `224 us` computing `fusion`, totaling `311.989 us`.',
      t => { t.mark(); }
    );
    s.step(
      'In the overlapped `shard_map` collective matmul (book p. 124), XLA runs the 3 `collective-permute` hops on ICI concurrently with the 4 `dot_general` chunks on the MXU.',
      t => { go(t, L, 1); F.say(t, n, 'Overlapping 3 ring permutes behind 4 MXU chunk matmuls removes the 88 us gap; one 4 us collective op still shows in the trace. Dashed bars are schematic.'); t.mark(); }
    );
    s.step(
      'Comparing against the unsharded compute floor (`224 us`, bottom track), the collective matmul closes `87.7%` of the communication overhead based on the `234.826 us` screenshot span (`77.0%` using the `244 us` prose figure).',
      t => { go(t, L, 2); F.say(t, n, 'Note the minor book p. 124 slip: the Trace Viewer banner reads 234.826 us while the caption prose prints 244 us.'); t.mark(); }
    );
    s.step(
      'Where do the last `10.8 us` go? In the screenshot one collective op of about `4 us` stands alone, and the four fusions take about `58 us` each against `56 us` for a quarter of the unsharded matmul. Overlap keeps working only while `T_chunk_math >= T_chunk_comm`, and raising `Y` makes that harder: chunk math shrinks as `1/Y²`, chunk traffic only as `1/Y`.',
      t => { go(t, L, 3); F.say(t, n, 'Collective matmuls approach the unsharded compute floor while each chunk matmul takes longer than one ring hop.'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 7: 2D FSDP + TP MLP Parity in shard_map (8 virtual XLA devices)
  // ==================================================================
  function sceneFsdpTpShardmap() {
    const fp = D.fsdp_tp_parity;
    const s = new Scene('#s-fsdp-tp-shardmap', {
      code: {
        title: '4x2 FSDP + TP in shard_map',
        lang: 'py',
        lines: [
          ['1', "win_f  = all_gather(win_loc, 'X', axis=0, tiled=True)"],
          ['2', "wout_f = all_gather(wout_loc, 'X', axis=1, tiled=True)"],
          ['3', "h = gelu(x_loc @ win_f)            # [B/4, F/2]"],
          ['4', "y = psum(h @ wout_f, 'Y')          # [B/4, D]"],
          ['5', "dx = psum(dx_partial, 'Y')         # TP bwd AR"],
          ['6', "dwin = psum_scatter(dwin_f, 'X', 0, tiled=True)"],
          ['7', "dwout = psum_scatter(dwout_f, 'X', 1, tiled=True)"],
        ],
        vars: { win_f: K.weight, wout_f: K.weight, h: K.act, y: K.comp, dx: K.comp, dwin: K.act, dwout: K.act },
      },
    });
    const n = F.note(s, 'Combining FSDP along X (4 chips) and Megatron TP along Y (2 chips) in jax.shard_map reproduces unsharded and jax.jit gradients to 2.51e-7.');

    const L = layer(s, (ctx, p) => {
      tx(ctx, '2D FSDP (X=4) + Tensor Parallelism (Y=2) in jax.shard_map', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Left: 4x2 mesh with active axis highlights
      panel(ctx, 28, 52, 360, 252, {
        title: '8-Device Mesh (X=4 FSDP, Y=2 TP)',
        titleColor: K.axisX, color: C.GREY_D,
      });
      // steps 2 and 3 are psums over Y; steps 1 and 4 run along X; step 5 compares results, no collective
      const actY = p.st >= 0.5 && p.st < 2.5;
      const done = p.st >= 3.5;
      torusMesh(ctx, {
        x: 138, y: 112, nx: 2, ny: 4, nz: 1,
        dx: 134, dy: 44, chipW: 66, chipH: 28,
        wrapX: false, wrapY: false,
        axisLabels: ['Y', 'X'],
        chipLabel: (ix, iy) => `(${iy},${ix})`,
        chipColor: (ix, iy) => (actY ? K.axisY : K.axisX),
        activeLinks: done ? [] : actY
          ? [0, 1, 2, 3].map(r => ({ a: [0, r], b: [1, r], color: K.axisY, arrow: true }))
          : [0, 1].flatMap(c => [0, 1, 2].map(r => ({ a: [c, r], b: [c, r + 1], color: K.axisX, arrow: true }))),
      });

      // Right: Step-by-step dataflow diagram
      panel(ctx, 404, 52, 528, 252, {
        title: p.st < 1 ? '1. Forward FSDP: AllGather_X on Weights'
          : p.st < 2 ? '2. Forward TP: Local MLP + psum_Y on Output'
          : p.st < 3 ? '3. Backward TP: psum_Y on Input Gradients dX'
          : done ? '5. Same Loss and Gradients in All Three Versions'
          : '4. Backward FSDP: psum_scatter_X on Weight Gradients',
        titleColor: p.st < 2 ? K.ici : K.comp, color: C.GREY_D,
      });

      const stages = [
        { lbl: 'AG_X(W)', sub: '[D/4,F/2]->[D,F/2]', col: K.axisX, active: p.st < 1 },
        { lbl: 'gelu(x@W)', sub: '[B/4,F/2] local', col: K.comp, active: p.st >= 1 && p.st < 2 },
        { lbl: 'psum_Y(y)', sub: 'AllReduce on Y', col: K.axisY, active: p.st >= 1 && p.st < 2 },
        { lbl: 'psum_Y(dX)', sub: 'Bwd TP grad', col: K.comp, active: p.st >= 2 && p.st < 3 },
        { lbl: 'RS_X(dW)', sub: 'psum_scatter X', col: K.ici, active: p.st >= 3 && !done },
      ];
      stages.forEach((stItem, idx) => {
        const bx = 420 + idx * 100;
        box(ctx, bx, 108, 92, 64, stItem.lbl, stItem.active ? stItem.col : C.GREY_D, {
          sub: stItem.sub, size: 12, subSize: 9.8, bold: stItem.active,
          fillAlpha: stItem.active ? 0.3 : 0.08,
        });
        if (idx < stages.length - 1) {
          vec(ctx, bx + 93, 140, bx + 100, 140, C.GREY_B, { width: 1.6, head: 5 });
        }
      });

      // VJP scaling callout inside right panel (fits well inside x = 420..916)
      panel(ctx, 420, 192, 496, 96, {
        title: 'Why local loss divides by X·Y with check_vma=False',
        titleColor: K.hi, color: K.hi, fill: K.hi, fillAlpha: 0.06,
      });
      tx(ctx, 'y = psum_{Y}(h @ W_{out}) is replicated across Y; VJP(psum_{Y}) = psum_{Y}.', 432, 236, {
        size: 11.5, color: C.GREY_A, align: 'left',
      });
      tx(ctx, 'With the default check_vma=True the VJP only broadcasts: divide by X alone.', 432, 260, {
        size: 11.5, color: K.hi, align: 'left',
      });

      // Bottom: Verified 3-way parity table (Unsharded vs jax.jit vs jax.shard_map)
      facts(ctx, 28, 320, 444, [
        ['Unsharded loss', fp.loss_ref.toFixed(6), K.white],
        ['jax.jit loss abs err', fp.loss_jit_err.toExponential(2), K.comp],
        ['jax.jit max grad rel err', Math.max(fp.jit_dx_rel, fp.jit_dwin_rel, fp.jit_dwout_rel).toExponential(2), K.comp],
        ['all_to_all [B,D_Y]->[B_Y,D]', fp.a2a_max_err.toExponential(1), K.ici],
      ], { title: 'jax.jit (GSPMD) & AllToAll Parity', titleColor: K.comp, size: 11.5, lh: 24 });

      facts(ctx, 488, 320, 444, [
        ['shard_map loss abs err', fp.loss_sm_err.toExponential(2), K.ici],
        ['shard_map dX rel err', fp.sm_dx_rel.toExponential(2), K.comp],
        ['shard_map dW_in rel err', fp.sm_dwin_rel.toExponential(2), K.act],
        ['shard_map dW_out rel err', fp.sm_dwout_rel.toExponential(2), K.act],
      ], { title: 'Explicit jax.shard_map Parity (Verified)', titleColor: K.ici, size: 11.5, lh: 24 });
    }, { st: 0 });

    s.step(
      'On a `4×2` mesh (`X=4` FSDP, `Y=2` TP), weights start 2D-sharded as `W_in[D_X, F_Y]` and `W_out[F_Y, D_X]`. Step 1 calls `jax.lax.all_gather` along `X` so each chip holds `[D, F/2]` and `[F/2, D]`.',
      { hl: ['1', '2'], tok: ['win_f', 'wout_f'], watch: { win_local: '(64,64)', wout_local: '(64,64)' } },
      t => { t.mark(); }
    );
    s.step(
      'Step 2 executes the local Megatron TP MLP: `h = gelu(x_loc @ win_f)` (shape `[B/4, F/2]`), then contracts `h @ wout_f` and sums across `Y` via `jax.lax.psum(..., \'Y\')` to produce `y[B_X, D]`.',
      { hl: ['3', '4'], tok: ['h', 'y'], watch: { y_shape: '[8,64]', loss: '0.039012' } },
      t => { go(t, L, 1); F.say(t, n, 'Forward pass combines FSDP AllGather along X with Megatron TP AllReduce (psum) along Y.'); t.mark(); }
    );
    s.step(
      'In the backward pass, `dX` starts unreduced `{U_Y}` because `h` was sharded along `F_Y`, so `jax.lax.psum(dx_partial, \'Y\')` completes the input gradient across each TP pair.',
      { hl: ['5'], tok: ['dx'], watch: { dX_rel: '2.51e-7' } },
      t => { go(t, L, 2); F.say(t, n, 'Backward TP mirrors forward TP: dX needs a psum across Y while local loss divides by X·Y.'); t.mark(); }
    );
    s.step(
      'Next, `jax.lax.psum_scatter` along `X` sums and re-shards `dW_in` and `dW_out` back to `[D_X, F_Y]` and `[F_Y, D_X]`, matching the FSDP parameter shardings.',
      { hl: ['6', '7'], tok: ['dwin', 'dwout'], watch: { dWi_rel: '2.03e-7', dWo_rel: '1.81e-7' } },
      t => { go(t, L, 3); F.say(t, n, 'psum_scatter is the exact reverse-mode dual of all_gather, returning gradients in sharded FSDP layout.'); t.mark(); }
    );
    s.step(
      'Across all 8 virtual XLA CPU devices, unsharded `value_and_grad`, automatic `jax.jit`, and explicit `jax.shard_map` agree to `2.51e-7` relative error, and `jax.lax.all_to_all` reshards `[B, D_Y] → [B_Y, D]` with `0.0` error.',
      { hl: ['1', '4', '6'], tok: ['win_f', 'y', 'dwin'], watch: { max_err: '2.51e-7', a2a: '0.0' } },
      t => { go(t, L, 4); F.say(t, n, 'Three independent implementations match to machine fp32 precision (~2.5e-7).'); t.mark(); }
    );
    s.done();
  }

  // ==================================================================
  // Scene 8: Atlas of the 5 Core jax.lax Collectives in shard_map
  // ==================================================================
  function sceneCollectivePrimitives() {
    const s = new Scene('#s-collective-primitives');
    const ops = [
      {
        name: 'jax.lax.all_gather(x, \'Y\', tiled=True)',
        sig: '[A, B_{Y}] → [A, B]',
        cost: 'V / W_{ICI, bidi}',
        costMono: 'V / W_bidi',
        desc: 'Gathers every chip\'s shard so all Y chips hold the full tensor. Used in FSDP weights and naive TP.',
        transfers: [0, 1, 2, 3].map(i => ({ from: i, to: (i + 1) % 4, u: 0.55, color: K.CHIP[i], text: `S${i}` })),
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`, shards: [0, 1, 2, 3].map(k => ({ text: String(k), empty: false })),
        })),
        facts: [
          ['Bytes / chip', '(Y-1)/Y · V', K.ici],
          ['Ring hops (bidi)', 'Y/2 hops', K.axisY],
          ['Reverse VJP dual', 'psum_scatter', K.comp],
          ['XLA HLO op', 'all-gather', K.act],
        ],
      },
      {
        name: 'jax.lax.psum_scatter(x, \'Y\', tiled=True)',
        sig: '[A, B]{U_{Y}} → [A, B_{Y}]',
        cost: 'V / W_{ICI, bidi}',
        costMono: 'V / W_bidi',
        desc: 'Sums partial values across Y and scatters distinct 1/Y slices to each chip. Half the cost of AllReduce.',
        transfers: [0, 1, 2, 3].map(i => ({ from: i, to: (i + 1) % 4, u: 0.55, color: K.ici, text: `+${i}` })),
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`, shards: [0, 1, 2, 3].map(k => ({ text: `Σ${k}`, empty: k !== i })),
        })),
        facts: [
          ['Bytes / chip', '(Y-1)/Y · V', K.ici],
          ['Ring hops (bidi)', 'Y/2 hops', K.axisY],
          ['Reverse VJP dual', 'all_gather', K.comp],
          ['XLA HLO op', 'reduce-scatter', K.act],
        ],
      },
      {
        name: 'jax.lax.psum(x, \'Y\')  (AllReduce)',
        sig: '[A, B]{U_{Y}} → [A, B]',
        cost: '2V / W_{ICI, bidi}',
        costMono: '2V / W_bidi',
        desc: 'Sums partials across Y and replicates the full sum on every chip. Equivalent to ReduceScatter + AllGather.',
        transfers: [0, 1, 2, 3].map(i => ({ from: i, to: (i + 1) % 4, u: 0.55, color: K.comm, text: 'Σ' })),
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`, shards: [0, 1, 2, 3].map(k => ({ text: `Σ${k}`, color: K.comp, empty: false })),
        })),
        facts: [
          ['Bytes / chip', '2·(Y-1)/Y · V', K.comm],
          ['Decomposition', 'RS + AG', K.ici],
          ['Reverse VJP dual', 'psum (check_vma=False)', K.hi],
          ['XLA HLO op', 'all-reduce', K.act],
        ],
      },
      {
        name: 'jax.lax.ppermute(x, \'Y\', perm)',
        sig: 'chip j → chip perm(j)',
        cost: 'V_{shard} / W_{ICI, 1way}',
        costMono: '(V/Y) / W_1way',
        desc: 'Point-to-point ring shift sending each chip\'s local tensor to its neighbor. Building block of overlapped collective matmuls.',
        transfers: [0, 1, 2, 3].map(i => ({ from: i, to: (i - 1 + 4) % 4, dir: -1, u: 0.55, color: K.hi, text: `C${i}` })),
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`, shards: [{ text: `C${(i + 1) % 4}`, color: K.CHIP[(i + 1) % 4] }],
        })),
        facts: [
          ['Bytes / hop', 'V / Y per chip', K.comp],
          ['Direction', 'Explicit perm list', K.axisY],
          ['Bidirectional', '2 parallel ppermutes', K.ici],
          ['XLA HLO op', 'collective-permute', K.act],
        ],
      },
      {
        name: 'jax.lax.all_to_all(x, \'Y\', split, concat)',
        sig: '[A, B_{Y}] → [A_{Y}, B]',
        cost: 'V / (4 · W_{ICI, bidi})',
        costMono: 'V / (4 W_bidi)',
        desc: 'Transposes sharding from one tensor dimension to another (or routes MoE tokens to experts). About a quarter of AllGather cost on a large ring.',
        transfers: [0, 1, 2, 3].map(i => ({ from: i, to: (i + 1) % 4, u: 0.55, color: K.axisX, text: `T${i}` })),
        chips: [0, 1, 2, 3].map(i => ({
          label: `TPU ${i}`, shards: [0, 1, 2, 3].map(k => ({ text: `${i}${k}`, color: K.CHIP[k] })),
        })),
        facts: [
          ['Bidi ring cost', 'AllGather / 4, large Y', K.comp],
          ['Use case', 'MoE / seq-head swap', K.axisX],
          ['Reverse VJP dual', 'all_to_all (swap)', K.hi],
          ['XLA HLO op', 'all-to-all', K.act],
        ],
      },
    ];
    const n = F.note(s, ops[0].desc);

    const L = layer(s, (ctx, p) => {
      const idx = Math.min(ops.length - 1, Math.round(p.st));
      const cur = ops[idx];
      tx(ctx, 'The Five Core jax.lax Collectives Inside shard_map', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Top selector pills
      const labels = ['all_gather', 'psum_scatter', 'psum', 'ppermute', 'all_to_all'];
      labels.forEach((lb, k) => {
        const bx = 56 + k * 174;
        const on = k === idx;
        box(ctx, bx, 48, 160, 28, lb, on ? K.ici : C.GREY_D, {
          size: 12.5, font: 'mono', bold: on, fillAlpha: on ? 0.3 : 0.08,
        });
      });

      // Left: Ring diagram
      panel(ctx, 28, 90, 504, 380, {
        title: cur.name, titleColor: K.ici, color: C.GREY_D,
      });
      ringCollective(ctx, {
        cx: 280, cy: 294, rx: 164, ry: 112, n: 4, bidirectional: idx !== 3,
        chipW: 116, chipH: 54,
        centerTitle: cur.sig,
        centerSub: `Cost ~ ${cur.costMono}`,
        chips: cur.chips,
        transfers: cur.transfers,
      });

      // Right: Properties + transformation summary
      panel(ctx, 548, 90, 384, 152, {
        title: 'Sharding Transformation', titleColor: K.act, color: C.GREY_D,
      });
      tx(ctx, cur.sig, 740, 154, { size: 17, color: K.hi, font: 'math', bold: true });
      tx(ctx, `Asymptotic ICI time: ${cur.cost}`, 740, 198, { size: 13.5, color: K.comp, font: 'math' });

      facts(ctx, 548, 258, 384, cur.facts, {
        title: 'Hardware & HLO Profile', titleColor: K.comp, size: 11.5, lh: 34,
      });
    }, { st: 0 });

    ops.forEach((op, i) => {
      const cap = i === 0
        ? '`jax.lax.all_gather` gathers `[A, B_Y] → [A, B]` at cost `V / W_ICI_bidi`, matching FSDP parameter gathers and naive TP activation gathers.'
        : i === 1
        ? '`jax.lax.psum_scatter` sums and shards `[A, B]{U_Y} → [A, B_Y]` at the same `V / W_ICI_bidi` cost, serving as the exact reverse-mode VJP dual of `all_gather`.'
        : i === 2
        ? '`jax.lax.psum` executes a full `AllReduce` (`ReduceScatter + AllGather`), costing `2V / W_ICI_bidi` and leaving the reduced sum replicated across axis `Y`.'
        : i === 3
        ? '`jax.lax.ppermute` performs explicit neighbor-to-neighbor shifts over a user-supplied `(src, dst)` permutation list, enabling overlapped collective matmuls and Ring Attention.'
        : '`jax.lax.all_to_all` transposes sharding between two dimensions (`[A, B_Y] → [A_Y, B]`) at about `AllGather / 4` cost on a large bidirectional ring (`1/3` at `Y = 4`, `1/2` at `Y = 2`).';
      s.step(cap, t => {
        if (i > 0) { go(t, L, i, 0.65); F.say(t, n, op.desc); }
        t.mark();
      });
    });
    s.done();
  }

  // ==================================================================
  // Scene 9: Roofline of Overlapped Collective Matmuls (Uni vs Bidi ICI)
  // ==================================================================
  function sceneOverlapRoofline() {
    const v5p = D.tpu_specs.tpu_v5p;
    const sweep = D.analytical.llama_sweep.tpu_v5p;
    const s = new Scene('#s-overlap-roofline');
    const n = F.note(s, 'Per-chunk overlap requires F/Y >= C / W_ICI (bf16). Bidirectional rings halve that ridge from 5,100 down to 2,550 on TPU v5p.');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Collective Matmul Overlap Roofline: Unidirectional vs Bidirectional ICI (TPU v5p)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showBidi = p.st >= 1;
      const showPts = p.st >= 2;
      const focusY8 = p.st >= 3;

      // Arithmetic intensity I = FLOPs / Bytes for AllGather/ReduceScatter CM = (2*(B/X)*D*(F/Y)) / (2*(B/X)*D) = F/Y (bf16)!
      const curves = [
        {
          bw: v5p.ici_1way, peak: v5p.bf16_flops,
          color: K.comm, dash: [6, 4], width: 2.5,
          ridgeColor: K.comm, ridgeLabel: ' ',
          label: ' ',
        },
      ];
      if (showBidi) {
        curves.push({
          bw: v5p.ici_bidi, peak: v5p.bf16_flops,
          color: K.comp, width: 2.9,
          ridgeColor: K.axisY, ridgeLabel: ' ',
          label: ' ',
        });
      }

      const points = [];
      if (showPts) {
        sweep.forEach(row => {
          const I = row.F_per_Y;
          const achievedBidi = Math.min(v5p.bf16_flops, v5p.ici_bidi * I);
          const achievedUni = Math.min(v5p.bf16_flops, v5p.ici_1way * I);
          if (row.Y === 8 && focusY8) {
            points.push({ I, y: achievedUni, color: K.comm, r: 6.5, label: 'uni', dx: 9, dy: 17, align: 'left' });
            points.push({ I, y: achievedBidi, color: K.hi, r: 7, label: 'Y=8 bidi (peak)', dx: 0, dy: -20, align: 'center' });
          } else {
            points.push({
              I, y: showBidi ? achievedBidi : achievedUni,
              color: row.Y === 16 ? K.comm : K.act,
              r: 5.5,
              label: `Y=${row.Y}`,
              dx: row.Y === 16 ? -12 : 7,
              dy: row.Y === 16 ? -14 : row.Y === 8 ? -16 : 20, // Y=8 below would sit on the uni line
              align: row.Y === 16 ? 'right' : 'left',
            });
          }
        });
      }

      const rf = roofline(ctx, {
        x: 92, y: 60, w: 560, h: 350,
        xr: [400, 3e4], yr: [2e13, 2e15], // yr upper = 2e15 > 4.3x v5p peak (4.59e14)
        xt: [500, 1000, 2550, 5100, 10000, 20000],
        yt: [5e13, 1e14, 2e14, 4.59e14, 1e15],
        fx: v => (v >= 10000 ? `${v / 1000}k` : String(v)),
        fy: v => (Math.abs(v - 4.59e14) < 1e12 ? '459T' : `${Math.round(v / 1e12)}T`),
        xlab: 'Per-Shard Width F / Y  (equals bf16 ICI Arithmetic Intensity FLOPs / byte)',
        ylab: 'Effective Throughput (FLOPs / s)',
        ylabDx: 56,
        shade: true, compareBand: showBidi, regionLabels: !showBidi,
        leftLabel: 'ICI-bound (comms exposed)', rightLabel: 'MXU-bound (fully overlapped)',
        curves, points,
      });

      // Custom non-colliding ridge & curve labels with >= 24 px clearance from all points and sloped lines
      const xUni = rf.P.X(5100), xBidi = rf.P.X(2550), yPeak = rf.P.Y(v5p.bf16_flops);
      tx(ctx, 'Uni ridge: 5,100', xUni + 10, yPeak - 56, { size: 12, color: K.comm, align: 'left', bold: true });
      if (showBidi) {
        tx(ctx, 'Bidi ridge: 2,550', xBidi - 10, yPeak - 56, { size: 12, color: K.axisY, align: 'right', bold: true });
        tx(ctx, '2x ICI BW (bidi)', rf.P.X(1100) - 26, rf.P.Y(1.98e14) - 21, { size: 12, color: K.comp, align: 'right', bold: true });
      }
      tx(ctx, '1x ICI BW (uni)', rf.P.X(900) - 22, rf.P.Y(8.1e13) + 32, { size: 12, color: K.comm, align: 'left', bold: true });

      // Right facts panel (LLaMA-3 70B sweep, D=8192, F=28672, B/X=512, TPU v5p)
      const r4 = sweep[1], r8 = sweep[2], r16 = sweep[3];
      facts(ctx, 672, 60, 262, [
        ['v5p bidi ridge', 'F/Y >= 2,550', K.axisY],
        ['v5p uni ridge', 'F/Y >= 5,100', K.comm],
        ['v5e bidi (Y=16)', 'F/Y >= 2,189', K.axisX],
        ['Y=4: bidi vs jit', `${r4.mlp_bidi_us.toFixed(0)} vs ${r4.mlp_jit_us.toFixed(0)} us`, K.comp],
        ['Y=8: bidi vs uni', `${r8.mlp_bidi_us.toFixed(0)} vs ${r8.mlp_uni_us.toFixed(0)} us`, K.hi],
        ['Y=16: bidi vs uni', `${r16.mlp_bidi_us.toFixed(0)} vs ${r16.mlp_uni_us.toFixed(0)} us`, K.comm],
        ['Y=16: uni / bidi', `${r16.mlp_bidi_vs_uni.toFixed(2)}x speedup`, K.comp],
      ], { title: 'LLaMA-3 70B MLP (v5p)', titleColor: K.axisY, size: 11.5, lh: 34 });
    }, { st: 0 });

    s.step(
      'For a bf16 AllGather or ReduceScatter collective matmul, the per-chunk ICI operational intensity equals `F / Y`. Under unidirectional `ppermute` (`W_ICI_1way = 90 GB/s` on TPU v5p), communication is hidden only when `F / Y >= 5,100`.',
      t => { t.mark(); }
    );
    s.step(
      'Upgrading to bidirectional dual-ring `ppermute` doubles usable ICI bandwidth to `W_ICI_bidi = 180 GB/s`, halving the overlap ridge on TPU v5p from `5,100` down to `2,550` (`2,189` on TPU v5e). This needs an axis that wraps: a multiple of 4 on v5p, 16 on v5e.',
      t => { go(t, L, 1); F.say(t, n, 'Bidirectional communication doubles ICI bandwidth and cuts the minimum compute-bound shard width in half.'); t.mark(); }
    );
    s.step(
      'Plotting LLaMA-3 70B (`F = 28,672`) across `Y = 2, 4, 8, 16`: at `Y = 2` and `Y = 4`, both unidirectional and bidirectional collective matmuls reach the compute floor (`524 us` and `262 us`).',
      t => { go(t, L, 2); F.say(t, n, 'At Y = 2 and Y = 4, F/Y exceeds 5,100 so even unidirectional collective matmul hides all ICI traffic.'); t.mark(); }
    );
    s.step(
      'At `Y = 8` (`F / Y = 3,584`), unidirectional `shard_map` falls into the gold ICI-bound zone (`179.5 us`) while bidirectional stays at the `131.0 us` compute floor (`1.37x` faster). At `Y = 16`, unidirectional (`178.9 us`) is slower than blocking `jax.jit` (`152.9 us`), whereas bidirectional reaches `91.5 us` (`1.96x` over unidirectional).',
      t => { go(t, L, 3); F.say(t, n, 'Between 2,550 and 5,100, bidirectional overlap recovers full peak FLOPs where unidirectional stalls.'); t.mark(); }
    );
    s.done();
  }

  sceneTwoSchools();
  sceneJitMatmulHlo();
  sceneShardingConstraint();
  sceneSliceAverage();
  sceneCollectiveMatmulRing();
  sceneOverlapTimeline();
  sceneFsdpTpShardmap();
  sceneCollectivePrimitives();
  sceneOverlapRoofline();
  Companion.applyOnly();
})();
