/* Animated scenes for Austin et al., How to Scale Your Model, Chapter 3:
 * "Sharded matrices and how to multiply them" (book pp. 25-40, PDF pp. 26-41).
 * Uses engine/scene.js, engine/plot.js, assets/fig.js (ScaleFig), and assets/ch03-data.js (window.CH03).
 *
 * Colour key (ScaleFig.K):
 *   K.comp GREEN (compute-bound, MXU FLOPs/s C, T_math)
 *   K.comm RED (comms-bound, T_comms, latency floor, contracting axis J)
 *   K.weight PURPLE_A (weights B, C)
 *   K.act BLUE (activations A, x, HBM BW)
 *   K.ici ORANGE (ICI links, collectives AllGather/ReduceScatter/AllReduce/AllToAll)
 *   K.axisX TEAL (mesh axis X)
 *   K.axisY GOLD (mesh axis Y, ridge point)
 *   K.axisZ PINK (mesh axis Z)
 *   K.opt MAROON_A (memory capacity wall, forbidden sharding)
 *   K.hi YELLOW (active hop, {U_X} partial-sum badge, operating point)
 */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = window.ScaleFig;
  const D = window.CH03;
  if (!F || !D) return;

  const {
    K, lerp, clamp, G, R,
    vec, seg, dot, tx, panel, box, bow, fade, layer, facts, axes, polyline,
    torusMesh, ringCollective, shardGrid, shardedMatmul,
  } = F;

  const go = (t, L, st, dur = 0.85) => t.to(L, { st }, { dur });
  const fx = (v, d = 1) => Number(v).toFixed(d);

  // Helper: draw a miniature 2x2 device panel showing which quadrants of A each TPU holds.
  function drawDeviceMap(ctx, x, y, w, h, devices, titleStr, titleCol, o = {}) {
    panel(ctx, x, y, w, h, {
      color: o.border || C.GREY_D, titleColor: C.GREY_A, title: titleStr, titleColor: titleCol || C.WHITE,
      titleSize: 13.5, fill: o.fill, fillAlpha: o.fillAlpha ?? 0.05,
    });
    const gx0 = x + 16, gy0 = y + 36, gw = (w - 44) / 2, gh = (h - 58) / 2;
    const tileCols = [K.comp, K.weight, K.axisY, K.act]; // TL, TR, BL, BR quadrants
    devices.forEach((dev, idx) => {
      const col = idx % 2, row = Math.floor(idx / 2);
      const dx = gx0 + col * (gw + 12), dy = gy0 + row * (gh + 10);
      panel(ctx, dx, dy, gw, gh, {
        color: dev.border || C.GREY_D, fill: '#0e1118', fillAlpha: 0.9, radius: 6, width: 1.5,
      });
      tx(ctx, dev.label, dx + 8, dy + 13, { size: 11.5, color: K.CHIP[idx], font: 'mono', align: 'left', bold: true });
      if (dev.sub) {
        tx(ctx, dev.sub, dx + gw - 7, dy + 13, { size: 10.5, color: C.GREY_B, font: 'mono', align: 'right' });
      }
      // Draw mini-grid of logical shards owned by this device
      const cells = dev.cells || []; // list of { r, c, rows, cols, color, text }
      const ix = dx + 10, iy = dy + 24, iw = gw - 20, ih = gh - 32;
      cells.forEach(cell => {
        const cw = iw / cell.cols, ch = ih / cell.rows;
        const cx = ix + cell.c * cw, cy = iy + cell.r * ch;
        const cc = cell.color || tileCols[(cell.r % 2) * 2 + (cell.c % 2)];
        box(ctx, cx + 1.5, cy + 1.5, cw - 3, ch - 3, cell.text || '', cc, {
          fill: cc, fillAlpha: cell.dim ? 0.06 : 0.34,
          dash: cell.dim ? [3, 2] : null,
          radius: 3, size: 10.5, font: 'mono', bold: !cell.dim,
          textColor: cell.dim ? C.GREY_C : C.WHITE,
        });
      });
    });
  }

  // ==================================================================
  // Scene 1: Named-Axis Sharding Atlas (Sec 3.1.1, Book Fig. 7 & pp. 26-28)
  // ==================================================================
  function sceneShardingGrid() {
    const s = new Scene('#s-sharding-grid');

    const fullCells = [
      { r: 0, c: 0, rows: 2, cols: 2, text: '00' },
      { r: 0, c: 1, rows: 2, cols: 2, text: '01' },
      { r: 1, c: 0, rows: 2, cols: 2, text: '10' },
      { r: 1, c: 1, rows: 2, cols: 2, text: '11' },
    ];

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Named-axis sharding on a 2x2 TPU mesh (Book Fig. 7 and pp. 26 to 28)', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Left side: logical tensor A[I, J] reference and physical 2x2 mesh
      const stepIdx = Math.round(p.st);
      shardGrid(ctx, {
        x: 54, y: 88, w: 184, h: 152, rows: 2, cols: 2,
        name: 'Global A[I, J]', nameColor: K.act,
        rowLabel: 'I', rowColor: K.axisX, colLabel: 'J', colColor: K.axisY,
        localShape: 'global: (I, J)',
        cellColor: (r, c) => [K.comp, K.weight, K.axisY, K.act][r * 2 + c],
        cellText: (r, c) => `A${r}${c}`,
      });

      // Physical 2x2 mesh box below
      panel(ctx, 42, 304, 210, 178, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'Mesh (X: 2, Y: 2)', titleColor: C.GREY_A, titleSize: 13,
      });
      const mpos = [[94, 368], [194, 368], [94, 434], [194, 434]];
      seg(ctx, 94, 368, 194, 368, K.axisY, { width: 2 });
      seg(ctx, 94, 434, 194, 434, K.axisY, { width: 2 });
      seg(ctx, 94, 368, 94, 434, K.axisX, { width: 2 });
      seg(ctx, 194, 368, 194, 434, K.axisX, { width: 2 });
      mpos.forEach(([mx, my], i) => {
        box(ctx, mx - 30, my - 16, 60, 32, `TPU ${i}`, K.CHIP[i], {
          fill: K.CHIP[i], fillAlpha: 0.25, radius: 5, size: 12, font: 'mono', bold: true,
        });
      });
      tx(ctx, 'X', 55, 401, { size: 12.5, color: K.axisX, bold: true });
      tx(ctx, 'Y', 144, 344, { size: 12.5, color: K.axisY, bold: true });

      // Right side: active sharding layout across the 4 TPUs
      let titleStr = 'A[I, J]  (fully replicated)';
      let titleCol = K.act;
      let devs = [];
      let localStr = '(I, J)  |  1x per chip';
      let totalStr = '4x total bytes across 4 TPUs';
      let statusStr = 'Valid: replicated across X and Y';
      let statusCol = K.comp;

      if (p.st < 0.5) {
        // Step 0: fully replicated A[I, J]
        devs = [0, 1, 2, 3].map(i => ({ label: `TPU ${i}`, sub: 'full', cells: fullCells }));
      } else if (p.st < 1.5) {
        // Step 1: A[I_X, J] partially replicated along Y
        titleStr = 'A[I_{X}, J]  (sharded on X, replicated on Y)';
        titleCol = K.axisX;
        const topRow = [
          { r: 0, c: 0, rows: 1, cols: 2, color: K.comp, text: 'A00' },
          { r: 0, c: 1, rows: 1, cols: 2, color: K.weight, text: 'A01' },
        ];
        const botRow = [
          { r: 0, c: 0, rows: 1, cols: 2, color: K.axisY, text: 'A10' },
          { r: 0, c: 1, rows: 1, cols: 2, color: K.act, text: 'A11' },
        ];
        devs = [
          { label: 'TPU 0', sub: 'I/2, J', cells: topRow },
          { label: 'TPU 1', sub: 'I/2, J', cells: topRow },
          { label: 'TPU 2', sub: 'I/2, J', cells: botRow },
          { label: 'TPU 3', sub: 'I/2, J', cells: botRow },
        ];
        localStr = '(I / 2, J)  |  1/2 per chip';
        totalStr = '2x total bytes (replicated along Y)';
        statusStr = 'Valid: each Y-replica holds half';
      } else if (p.st < 2.5) {
        // Step 2: A[I_X, J_Y] (Book Fig. 7)
        titleStr = 'A[I_{X}, J_{Y}]  (2D sharded, Book Fig. 7)';
        titleCol = K.comp;
        const single = (col, txt) => [{ r: 0, c: 0, rows: 1, cols: 1, color: col, text: txt }];
        devs = [
          { label: 'TPU 0', sub: 'I/2, J/2', cells: single(K.comp, 'A00') },
          { label: 'TPU 1', sub: 'I/2, J/2', cells: single(K.weight, 'A01') },
          { label: 'TPU 2', sub: 'I/2, J/2', cells: single(K.axisY, 'A10') },
          { label: 'TPU 3', sub: 'I/2, J/2', cells: single(K.act, 'A11') },
        ];
        localStr = '(I / 2, J / 2)  |  1/4 per chip';
        totalStr = '1x total bytes (zero duplication)';
        statusStr = 'Valid: 1/(|X|*|Y|) = 1/4 per TPU';
      } else if (p.st < 3.5) {
        // Step 3: Multi-axis A[I_{XY}, J] vs A[I_{YX}, J] traversal order
        titleStr = 'A[I_{XY}, J] vs A[I_{YX}, J]  (traversal order)';
        titleCol = K.ici;
        const strip = (col, txt) => [{ r: 0, c: 0, rows: 1, cols: 1, color: col, text: txt }];
        devs = [
          { label: 'TPU 0', sub: 'strip 0', cells: strip(K.comp, 'row 0') },
          { label: 'TPU 1', sub: 'XY:1 / YX:2', cells: strip(K.weight, 'XY:1 | YX:2') },
          { label: 'TPU 2', sub: 'XY:2 / YX:1', cells: strip(K.axisY, 'XY:2 | YX:1') },
          { label: 'TPU 3', sub: 'strip 3', cells: strip(K.act, 'row 3') },
        ];
        localStr = '(I / 4, J)  |  1/4 per chip';
        totalStr = '1x total bytes (flattened X*Y = 4)';
        statusStr = 'Order matters: XY = row-major, YX = col-major';
      } else {
        // Step 4: Forbidden A[I_X, J_X]
        titleStr = 'A[I_{X}, J_{X}]  (Forbidden: axis X spent twice)';
        titleCol = K.comm;
        devs = [
          { label: 'TPU 0', sub: 'X=0', border: K.comm, cells: [
            { r: 0, c: 0, rows: 2, cols: 2, color: K.comp, text: 'A00' },
            { r: 0, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
          ] },
          { label: 'TPU 1', sub: 'X=0', border: K.comm, cells: [
            { r: 0, c: 0, rows: 2, cols: 2, color: K.comp, text: 'A00' },
            { r: 0, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
          ] },
          { label: 'TPU 2', sub: 'X=1', border: K.comm, cells: [
            { r: 0, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 0, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 1, rows: 2, cols: 2, color: K.act, text: 'A11' },
          ] },
          { label: 'TPU 3', sub: 'X=1', border: K.comm, cells: [
            { r: 0, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 0, c: 1, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 0, rows: 2, cols: 2, dim: true, text: '?' },
            { r: 1, c: 1, rows: 2, cols: 2, color: K.act, text: 'A11' },
          ] },
        ];
        localStr = 'Invalid: A01 and A10 live nowhere';
        totalStr = 'Off-diagonal blocks are lost';
        statusStr = 'Rule: each mesh axis appears at most once';
        statusCol = K.comm;
      }

      drawDeviceMap(ctx, 290, 56, 624, 294, devs, titleStr, titleCol, {
        border: p.st >= 3.5 ? K.comm : C.GREY_D,
      });

      // Z-traversal overlay arrow on step 3
      const travAlpha = clamp(1 - Math.abs(p.st - 3));
      fade(ctx, travAlpha, () => {
        vec(ctx, 560, 150, 626, 150, K.ici, { width: 2.5, head: 8 });
        vec(ctx, 626, 175, 560, 232, K.ici, { width: 2.5, head: 8 });
        vec(ctx, 560, 258, 626, 258, K.ici, { width: 2.5, head: 8 });
        tx(ctx, 'XY order', 593, 134, { size: 11.5, color: K.ici, bold: true });
      });

      facts(ctx, 290, 368, 624, [
        ['Local shard shape', localStr, titleCol],
        ['Total cluster memory', totalStr, C.WHITE],
        ['Sharding invariant', statusStr, statusCol],
      ], { title: 'Sharding readout (4-chip 2x2 mesh)', h: 114, labelFont: 'sans', valueFont: 'sans' });
    }, { st: 0 });

    s.step('With no subscripts, `A[I, J]` is **fully replicated**: every chip in the 2×2 mesh stores all four quadrants (`A00` through `A11`), using 4× the memory of one logical copy.', t => { t.mark(); });
    s.step('Adding one subscript, `A[I_X, J]`, partitions rows along <span class="c-t">axis X</span> while leaving columns replicated across <span class="c-r">axis Y</span>. Each TPU holds half the array and total memory drops to 2×.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Book Figure 7: `A[I_X, J_Y]` shards rows along <span class="c-t">X</span> and columns along <span class="c-r">Y</span>. Every device holds a distinct quarter of shape `(I/2, J/2)` with zero duplication across the cluster.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Multi-axis sharding `A[I_XY, J]` flattens `X` and `Y` into one 4-way partition of `I` with local shape `(I/4, J)`. Swapping the subscript order to `A[I_YX, J]` changes traversal order across the physical grid.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Once a mesh axis is used, it is spent. `A[I_X, J_X]` is **forbidden**: chips with `X = 0` hold only `A00` and chips with `X = 1` hold only `A11`, leaving off-diagonal blocks `A01` and `A10` absent from every device.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 2: Code-mapped JAX SPMD Sharding (Sec 3.1.2, book p. 29)
  // ==================================================================
  function sceneJaxSpmd() {
    const s = new Scene('#s-jax-spmd', {
      code: {
        title: 'JAX NamedSharding + XLA SPMD (book p. 29)',
        lang: 'py',
        lines: [
          ['1', 'mesh = Mesh(devices.reshape(4, 2), ("X", "Y"))'],
          ['2', 'P = lambda *a: NamedSharding(mesh, PartitionSpec(*a))'],
          ['3', 'A = device_put(A_host, P("X", "Y"))   # (8, 256) -> (2, 128)'],
          ['4', 'B = device_put(B_host, P(None, "Y"))  # (256, 512) -> (256, 256)'],
          ['5', 'fn = jax.jit(lambda a, b: jnp.einsum("BD,DF->BF", a, b),'],
          ['6', '             out_shardings=P("X", "Y"))'],
          ['7', 'Y = fn(A, B)  # XLA inserts AllGather_Y(A) automatically'],
        ],
        vars: {
          mesh: K.axisX, A: K.act, B: K.weight, Y: K.comp,
        },
      },
    });

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'How JAX NamedSharding maps to an 8-device 4x2 mesh and XLA SPMD', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      // Left: 4x2 physical mesh (X=4 rows, Y=2 cols)
      const gA = G(p, 1), gB = G(p, 2), gAG = G(p, 3), gY = G(p, 4);
      const uAG = clamp(p.st - 2.1);

      panel(ctx, 36, 54, 412, 306, {
        color: C.GREY_D, titleColor: C.GREY_A, title: '8-device mesh (X: 4, Y: 2)', titleColor: K.axisX,
      });
      const x0 = 132, y0 = 114, dx = 166, dy = 56;
      for (let ix = 0; ix < 4; ix++) {
        const yy = y0 + ix * dy;
        seg(ctx, x0, yy, x0 + dx, yy, gAG > 0.2 ? K.ici : C.GREY_D, { width: gAG > 0.2 ? 2.6 : 1.6 });
        if (ix < 3) {
          seg(ctx, x0, yy, x0, yy + dy, C.GREY_D, { width: 1.5 });
          seg(ctx, x0 + dx, yy, x0 + dx, yy + dy, C.GREY_D, { width: 1.5 });
        }
        // Animated AllGather_Y exchange packets between Y=0 and Y=1
        if (p.st > 2.05 && p.st < 3.95) {
          const u = clamp((p.st - 2.15) / 0.7);
          if (u > 0.02 && u < 0.98) {
            dot(ctx, lerp(x0 + 48, x0 + dx - 48, u), yy - 6, K.ici, 5);
            dot(ctx, lerp(x0 + dx - 48, x0 + 48, u), yy + 6, K.hi, 5);
          }
        }
        for (let iy = 0; iy < 2; iy++) {
          const xx = x0 + iy * dx;
          const id = ix * 2 + iy;
          let lbl = `dev ${id} (${ix},${iy})`;
          let sub = 'idle';
          let col = K.axisX;
          if (gY > 0.5) {
            sub = 'Y: (2, 256)';
            col = K.comp;
          } else if (gAG > 0.5) {
            sub = 'A: (2, 256) gathered';
            col = K.ici;
          } else if (gB > 0.5) {
            sub = `A(2,128) B(256,256)`;
            col = K.weight;
          } else if (gA > 0.5) {
            sub = `A[${ix},${iy}]: (2, 128)`;
            col = K.act;
          }
          box(ctx, xx - 68, yy - 20, 136, 40, lbl, col, {
            fill: col, fillAlpha: 0.2, radius: 6, size: 11.5, font: 'mono', bold: true,
            sub, subSize: 10.5, subFont: 'mono',
          });
        }
      }
      tx(ctx, 'X (4)', 50, 200, { size: 12.5, color: K.axisX, bold: true });
      tx(ctx, 'Y = 0', x0, 86, { size: 12, color: K.axisY, bold: true });
      tx(ctx, 'Y = 1', x0 + dx, 86, { size: 12, color: K.axisY, bold: true });

      // Right: XLA compiler action & local shapes panel
      panel(ctx, 468, 54, 456, 306, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'Global vs local shapes and XLA SPMD lowering', titleColor: C.WHITE,
      });

      shardGrid(ctx, {
        x: 492, y: 112, w: 112, h: 96, rows: 4, cols: gAG > 0.5 ? 1 : 2,
        name: gAG > 0.5 ? 'A[B_{X}, D]' : 'A[B_{X}, D_{Y}]', nameColor: gAG > 0.5 ? K.ici : K.act,
        nameSize: 14, localShape: gAG > 0.5 ? 'local (2, 256)' : 'local (2, 128)',
        contractSide: 'right', contractColor: K.comm,
        cellColor: (r, c) => (gAG > 0.5 ? K.ici : K.act),
        cellText: (r, c) => (gAG > 0.5 ? `B${r}` : `${r},${c}`), cellSize: 10.5,
      });

      fade(ctx, Math.max(0.18, gB), () => {
        tx(ctx, '·', 626, 160, { size: 22, color: K.comm, font: 'math', bold: true });
        shardGrid(ctx, {
          x: 648, y: 112, w: 104, h: 96, rows: 1, cols: 2,
          name: 'B[D, F_{Y}]', nameColor: K.weight, nameSize: 14,
          localShape: 'local (256, 256)',
          contractSide: 'left', contractColor: K.comm,
          cellColor: () => K.weight,
          cellText: (r, c) => `Y=${c}`, cellSize: 11,
        });
      });

      fade(ctx, Math.max(0.18, gY), () => {
        vec(ctx, 762, 160, 788, 160, K.comp, { width: 2.2, head: 7 });
        shardGrid(ctx, {
          x: 798, y: 112, w: 106, h: 96, rows: 4, cols: 2,
          name: 'Y[B_{X}, F_{Y}]', nameColor: K.comp, nameSize: 14,
          localShape: 'local (2, 256)',
          cellColor: () => K.comp,
          cellText: (r, c) => `${r},${c}`, cellSize: 10.5,
        });
      });

      const hloMsg = gY > 0.5
        ? 'Verified on 8 virtual XLA CPU devices: max abs err = 0.000e+00'
        : gAG > 0.5
          ? 'XLA HLO inserts 1 collective: all-gather along Y on A'
          : gB > 0.5
            ? 'Contracting dim D is sharded on A (Y) but replicated on B -> Case 2'
            : gA > 0.5
              ? 'A.shape reports global (8, 256); addressable_shards has (2, 128)'
              : 'Mesh assigns logical names X (size 4) and Y (size 2) to 8 devices';
      tx(ctx, hloMsg, 696, 310, { size: 12.5, color: gAG > 0.5 ? K.hi : C.GREY_A, bold: gAG > 0.5 });

      facts(ctx, 36, 378, 888, [
        ['A global / local', '(8, 256) global -> (2, 128) local [before AllGather_Y]', K.act],
        ['B global / local', '(256, 512) global -> (256, 256) local [replicated X]', K.weight],
        ['XLA HLO (JAX 0.12)', '1 all-gather on A (Y), local dot -> Y (2, 256), err 0.0', K.comp],
      ], { title: 'Measured in code/ch03_examples.py (Apple M3 Max, 8 virtual XLA CPU devices)', h: 114, size: 12, labelFont: 'sans', valueFont: 'mono' });
    }, { st: 0 });

    s.step('Line 1 builds a 4×2 `Mesh` with axis names <span class="c-t">X</span> and <span class="c-r">Y</span> over 8 devices, and line 2 defines a shorthand `NamedSharding` helper.', {
      hl: ['1', '2'], tok: ['mesh'], watch: { mesh: '(4, 2)' }, trace: 'Mesh shape (4, 2) with axes (X, Y)',
    }, t => { t.mark(); });
    s.step('Line 3 places <span class="c-q">A</span> with sharding `P("X", "Y")`. Globally `A.shape` is `(8, 256)`, while each device locally holds only `(2, 128)` inside `A.addressable_shards`.', {
      hl: ['3'], tok: ['A'], watch: { A: '(2, 128) local' }, trace: 'A[B_X, D_Y]: 1/8 of A per device',
    }, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Line 4 places <span class="c-u">B</span> with sharding `P(None, "Y")`. Contracting axis `D` is replicated on `B` while `F` is sharded on `Y`, giving local shape `(256, 256)`.', {
      hl: ['4'], tok: ['B'], watch: { A: '(2, 128)', B: '(256, 256)' }, trace: 'Mismatch on contracting dim D: sharded on A, replicated on B',
    }, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Lines 5 and 6 compile the einsum with `out_shardings=P("X", "Y")`. XLA SPMD detects the contracting mismatch and automatically inserts `AllGather_Y(A)` across each 2-device Y-pair.', {
      hl: ['5', '6'], tok: ['A', 'B'], watch: { collective: 'AllGather_Y(A)' }, trace: 'HLO: %all-gather = all-gather(A) along Y -> local (2, 256)',
    }, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Line 7 runs the local dots `A[B_X, D] · B[D, F_Y]` with zero further communication, producing <span class="c-n">Y[B_X, F_Y]</span> of local shape `(2, 256)` matching dense einsum with 0.000e+00 error.', {
      hl: ['7'], tok: ['Y'], watch: { Y: '(2, 256) local', err: '0.0' }, trace: 'Verified on 8 virtual XLA CPU devices (ch03_examples.py)',
    }, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 3: Block Matrix Multiplication & Case 1 (Sec 3.2, book pp. 30-31)
  // ==================================================================
  function sceneBlockCase1() {
    const s = new Scene('#s-block-case1');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Block matrix multiplication (eq. 3) and Case 1: zero-communication sharded matmul', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      const showMesh = G(p, 1), showDot = G(p, 2), showOut = G(p, 3), showTable = G(p, 4);

      // Top visual: Sharded matmul A[I_X, J] . B[J, K_Y] -> C[I_X, K_Y]
      shardedMatmul(ctx, {
        A: {
          x: 68, y: 102, w: 164, h: 124, rows: 2, cols: 1,
          name: 'A[I_{X}, J]', nameColor: K.act,
          rowLabel: 'I_{X}', rowColor: K.axisX, colLabel: 'J (replicated)', colColor: C.GREY_B,
          localShape: 'local: (I/2, J)', contractSide: 'right', contractColor: K.comm,
          cellColor: (r) => (r === 0 ? K.comp : K.axisY),
          cellText: (r) => (r === 0 ? 'A0  (X=0)' : 'A1  (X=1)'),
        },
        B: {
          x: 312, y: 102, w: 164, h: 124, rows: 1, cols: 2,
          name: 'B[J, K_{Y}]', nameColor: K.weight,
          rowLabel: 'J', rowColor: C.GREY_B, colLabel: 'K_{Y}', colColor: K.axisY,
          localShape: 'local: (J, K/2)', contractSide: 'left', contractColor: K.comm,
          cellColor: (r, c) => (c === 0 ? K.weight : K.act),
          cellText: (r, c) => (c === 0 ? 'B0 (Y=0)' : 'B1 (Y=1)'),
        },
        C: {
          x: 562, y: 102, w: 176, h: 124, rows: 2, cols: 2,
          name: 'C[I_{X}, K_{Y}]', nameColor: K.comp,
          rowLabel: 'I_{X}', rowColor: K.axisX, colLabel: 'K_{Y}', colColor: K.axisY,
          localShape: 'local: (I/2, K/2)',
          cellColor: (r, c) => K.CHIP[r * 2 + c],
          cellText: (r, c) => (showOut > 0.3 ? `A${r}·B${c}` : `C${r}${c}`),
        },
        opLabel: '·_{J}',
      });

      // Right-hand summary badge
      panel(ctx, 766, 94, 160, 140, {
        color: K.comp, title: 'Case 1 rule', titleColor: K.comp, fill: K.comp, fillAlpha: 0.08,
      });
      tx(ctx, 'ICI comms:', 846, 146, { size: 13, color: C.GREY_B });
      tx(ctx, '0 bytes', 846, 174, { size: 22, color: K.comp, bold: true });
      tx(ctx, 'T_{comms} = 0', 846, 206, { size: 13.5, color: K.comp, font: 'math' });

      // Bottom left: 2x2 device local computation grid showing each TPU owns its exact row/col pair
      fade(ctx, Math.max(0.25, showMesh), () => {
        panel(ctx, 48, 294, 468, 202, {
          color: C.GREY_D, titleColor: C.GREY_A, title: 'What each TPU holds and multiplies locally (zero network hops)', titleColor: C.WHITE,
        });
        const coords = [
          { id: 0, x: 64, y: 334, lbl: 'TPU 0 (X=0, Y=0)', op: 'A0 · B0 = C00', fl: '2(I/2)J(K/2)' },
          { id: 1, x: 288, y: 334, lbl: 'TPU 1 (X=0, Y=1)', op: 'A0 · B1 = C01', fl: '2(I/2)J(K/2)' },
          { id: 2, x: 64, y: 414, lbl: 'TPU 2 (X=1, Y=0)', op: 'A1 · B0 = C10', fl: '2(I/2)J(K/2)' },
          { id: 3, x: 288, y: 414, lbl: 'TPU 3 (X=1, Y=1)', op: 'A1 · B1 = C11', fl: '2(I/2)J(K/2)' },
        ];
        coords.forEach(c => {
          const col = showDot > 0.4 ? K.CHIP[c.id] : C.GREY_C;
          box(ctx, c.x, c.y, 212, 66, c.lbl, col, {
            fill: col, fillAlpha: showDot > 0.4 ? 0.18 : 0.08, radius: 6, size: 12, font: 'mono', bold: true,
            sub: showDot > 0.4 ? `${c.op}  (${c.fl})` : `holds A${c.id >> 1}, B${c.id & 1} (all of J)`,
            subSize: 11, subFont: 'mono', subColor: showDot > 0.4 ? K.hi : C.GREY_B,
          });
        });
      });

      // Bottom right: All four valid Case 1 signatures (book p. 31)
      fade(ctx, Math.max(0.2, showTable), () => {
        facts(ctx, 536, 294, 390, [
          ['Replicated', 'A[I, J] · B[J, K] -> C[I, K]', C.GREY_A],
          ['Batch (DP)', 'A[I_{X}, J] · B[J, K] -> C[I_{X}, K]', K.axisX],
          ['Output (TP)', 'A[I, J] · B[J, K_{Y}] -> C[I, K_{Y}]', K.axisY],
          ['2D (DP+TP)', 'A[I_{X}, J] · B[J, K_{Y}] -> C[I_{X}, K_{Y}]', K.comp],
        ], {
          title: 'All valid zero-comms Case 1 forms (book p. 31)',
          h: 202, lh: 36, size: 11.5, labelFont: 'sans', valueFont: 'math',
        });
      });
    }, { st: 0 });

    s.step('Equation (3) partitions a matrix product into block multiplications. In **Case 1**, neither <span class="c-q">A[I<sub>X</sub>, J]</span> nor <span class="c-u">B[J, K<sub>Y</sub>]</span> is sharded along the contracting dimension <span class="c-bad">J</span>.', t => { t.mark(); });
    s.step('Because <span class="c-t">X</span> and <span class="c-r">Y</span> are distinct axes, `A0` is replicated across `Y = 0, 1` and `B0` is replicated across `X = 0, 1`. Every TPU already holds the entire contracting dimension `J`.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Each chip runs an independent local matrix multiply `A_i · B_j` on its `(I/2, J)` and `(J, K/2)` blocks, dividing total FLOPs cleanly by `|X| · |Y| = 4`.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('The four local products `A0·B0`, `A0·B1`, `A1·B0`, `A1·B1` form the exact quadrants of <span class="c-n">C[I<sub>X</sub>, K<sub>Y</sub>]</span> with **zero ICI communication** (`T_comms = 0`), verified to 0.000e+00 error in JAX.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('The Case 1 Lemma covers all four sharding patterns on book p. 31, including pure data parallelism (`I_X`), pure tensor parallelism (`K_Y`), and mixed DP plus TP (`I_X, K_Y`), provided non-contracting axes stay disjoint.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 4: Case 2 & Bidirectional Ring AllGather (Sec 3.2, pp. 31-32)
  // ==================================================================
  function sceneCase2AllGather() {
    const s = new Scene('#s-case2-allgather');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Case 2: AllGather on a 4-TPU bidirectional ring and why |X| cancels out', 480, 26, {
        size: 16, color: C.WHITE, bold: true,
      });

      // Top banner: Case 2 equation
      panel(ctx, 44, 48, 872, 46, { color: K.ici, fill: K.ici, fillAlpha: 0.08, radius: 7 });
      tx(ctx, 'A[I, J_{X}] · B[J, K]   ->   AllGather_{X}(A[I, J_{X}]) -> A[I, J],   then local   A[I, J] · B[J, K] -> C[I, K]', 480, 71, {
        size: 13.5, color: C.WHITE, font: 'math', bold: true,
      });

      // Left: 4-chip bidirectional ring animating hop 0 -> hop 1 -> hop 2 -> complete
      const hopPhase1 = R(p, 0.8, 1.8);
      const hopPhase2 = R(p, 1.8, 2.8);
      const doneAll = G(p, 3);

      const chipState = i => {
        const have = new Set([i]);
        if (p.st >= 1.75) { have.add((i + 3) % 4); have.add((i + 1) % 4); }
        if (p.st >= 2.75) { have.add((i + 2) % 4); }
        return {
          label: `TPU ${i}`,
          color: K.CHIP[i],
          shards: [0, 1, 2, 3].map(k => ({
            text: `J${k}`,
            color: K.CHIP[k],
            empty: !have.has(k),
          })),
        };
      };

      const transfers = [];
      if (hopPhase1 > 0.02 && hopPhase1 < 0.98) {
        for (let i = 0; i < 4; i++) {
          transfers.push({ from: i, to: (i + 1) % 4, dir: 1, u: hopPhase1, color: K.CHIP[i], text: `J${i}` });
          transfers.push({ from: i, to: (i + 3) % 4, dir: -1, u: hopPhase1, color: K.CHIP[i], text: `J${i}` });
        }
      }
      if (hopPhase2 > 0.02 && hopPhase2 < 0.98) {
        for (let i = 0; i < 4; i++) {
          // Forward the shard received in hop 1 one more step (antipodal arrives)
          // half of it on each side, which is what makes the exact factor (|X| - 1) / |X|
          const cwShard = (i + 3) % 4, ccwShard = (i + 1) % 4;
          transfers.push({ from: i, to: (i + 1) % 4, dir: 1, u: hopPhase2, color: K.CHIP[cwShard], text: `½J${cwShard}` });
          transfers.push({ from: i, to: (i + 3) % 4, dir: -1, u: hopPhase2, color: K.CHIP[ccwShard], text: `½J${ccwShard}` });
        }
      }

      const centerSub = p.st < 0.5
        ? 'Start: 1/4 shard'
        : p.st <= 1.85
          ? 'Hop 1: CW + CCW'
          : p.st < 2.75
            ? 'Hop 2: antipodal'
            : p.st <= 2.85
              ? 'Hop 2 done: 4/4 shards'
              : 'Done: 4/4 shards';

      ringCollective(ctx, {
        cx: 274, cy: 294, rx: 166, ry: 126, n: 4, bidirectional: true,
        chips: [0, 1, 2, 3].map(chipState),
        transfers,
        centerTitle: 'Ring AllGather',
        centerSub,
        chipW: 114, chipH: 56,
      });

      // Right side: Derivation & |X| cancellation panel
      panel(ctx, 514, 114, 402, 232, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'Why throughput-bound time is independent of |X|', titleColor: K.axisY,
      });
      tx(ctx, '1. Per-hop bytes in each direction:  V / |X|', 530, 160, { size: 13.5, color: C.GREY_A, font: 'math', align: 'left' });
      tx(ctx, '2. Per-hop time (W_{ICI} = 2 · W_{1way}):', 530, 190, { size: 13.5, color: C.GREY_A, font: 'math', align: 'left' });
      tx(ctx, 'T_{hop}  =  (V / |X|) / W_{1way}  =  2 · V / (|X| · W_{ICI})', 715, 218, { size: 13.5, color: K.ici, font: 'math', bold: true });
      tx(ctx, '3. Total hops on bidirectional ring:  |X| / 2', 530, 250, { size: 13.5, color: C.GREY_A, font: 'math', align: 'left' });

      const hiEq = G(p, 3);
      box(ctx, 534, 272, 362, 56, '', hiEq > 0.4 ? K.comp : C.GREY_C, {
        fill: hiEq > 0.4 ? K.comp : C.GREY_D, fillAlpha: hiEq > 0.4 ? 0.16 : 0.08, radius: 6,
      });
      tx(ctx, 'T_{total} = (|X| / 2) · 2V / (|X| · W_{ICI}) = V / W_{ICI}', 715, 294, {
        size: 14, color: hiEq > 0.4 ? K.comp : C.WHITE, font: 'math', bold: true,
      });
      tx(ctx, 'Exact ring factor: ((|X| - 1) / |X|) · V / W_{ICI}', 715, 316, {
        size: 12, color: K.axisY, font: 'math',
      });

      // Bottom-right facts: exact simulator numbers at D=4, 8, 16
      facts(ctx, 514, 362, 402, [
        ['D = 4 (exact)', '0.750 · V/W_{bidi}  (3/4)', K.axisX],
        ['D = 8 (exact)', '0.875 · V/W_{bidi}  (7/8)', K.axisY],
        ['D = 16 (exact)', '0.938 · V/W_{bidi}  (15/16)', K.comp],
        ['Large D limit', '1.000 · V/W_{bidi}  (|X| cancels)', K.hi],
      ], { title: 'Simulated ring volume per bidi BW (checks/ch03)', h: 128, size: 11.5, labelFont: 'sans', valueFont: 'math' });
    }, { st: 0 });

    s.step('In **Case 2**, only <span class="c-q">A[I, J<sub>X</sub>]</span> is sharded along contracting axis <span class="c-bad">J</span> while `B[J, K]` is replicated. Each of the 4 TPUs starts with only one quarter (`J0` through `J3`) of the columns it needs.', t => { t.mark(); });
    s.step('**Hop 1 of bidirectional ring AllGather**: every TPU simultaneously sends its `V / |X|` shard clockwise and counterclockwise. After 1 hop, each TPU holds 3 of the 4 shards.', t => { go(t, L, 1.8); t.then(); t.mark(); });
    s.step('**Hop 2**: each TPU forwards its neighbor shard one more step so the antipodal shard arrives. Every TPU now holds the full `A[I, J]` and can multiply locally against `B[J, K]`.', t => { go(t, L, 2.8); t.then(); t.mark(); });
    s.step('Multiplying `|X| / 2` hops by `2V / (|X| · W_ICI)` cancels `|X|` completely: in the throughput-bound regime, <span class="c-n">T<sub>total</sub> = V / W<sub>ICI</sub></span> depends only on array size `V` and link bandwidth, not ring size.', t => { go(t, L, 3.5); t.then(); t.mark(); });
    s.step('Exact discrete simulation confirms the finite-ring factor `(|X| - 1) / |X|`: `0.75` at `|X| = 4`, `0.875` at `|X| = 8`, and `0.938` at `|X| = 16`, converging rapidly to the book formula `V / W_ICI`.', t => { go(t, L, 4.0); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 5: Latency Floor, Multi-Axis Torus & Pop Quiz 2 (Sec 3.2, p. 33)
  // ==================================================================
  function sceneLatencyMultiAxis() {
    const s = new Scene('#s-latency-multiaxis');
    const v5e = D.hardware.tpu_v5e;

    const P = axes({
      x: 92, y: 74, w: 540, h: 356,
      xr: [1e3, 1e8], yr: [0.5, 4e3],
      xt: [1e3, 1e4, 1e5, 1e6, 1e7, 1e8],
      yt: [1, 10, 100, 1000],
      fx: v => (v >= 1e6 ? `${v / 1e6}MB` : `${v / 1e3}kB`),
      fy: v => (v >= 1000 ? `${v / 1000}ms` : `${v}us`),
      xlab: 'Total array volume V (bytes, log scale)',
      ylab: 'AllGather time T_{total} (us, log scale)',
      ylabDx: 52, logx: true, logy: true, xgrid: true,
    });

    const mkCurve = (bw, latUs) => {
      const pts = [];
      for (let i = 0; i <= 60; i++) {
        const V = Math.pow(10, lerp(3, 8, i / 60));
        pts.push([V, Math.max(latUs, (V / bw) * 1e6)]);
      }
      return pts;
    };

    // 1-axis ring (|Y|=4, wraparound, lat = 2 us, W_bidi = 9e10)
    const c1Ring = mkCurve(v5e.ici_bidi, 2.0);
    // 1-axis NO wraparound (TPU v5e |Y|=4, lat = 3 us, eff BW = (4/3)*4.5e10 = 6e10)
    const c1NoWrap = mkCurve(v5e.ici_1way * (4 / 3), 3.0);
    // 2-axis ring (X=4, Y=4, lat = 4 us, 2 * W_bidi = 1.8e11)
    const c2Axis = mkCurve(2 * v5e.ici_bidi, 4.0);
    // 3-axis ring (TPU v4p 4x4x4, lat = 6 us, 3 * W_bidi = 2.7e11)
    const c3Axis = mkCurve(3 * v5e.ici_bidi, 6.0);

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Latency-bound floor, multi-axis torus speedup, and wraparound links (book p. 33)', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showMulti = G(p, 2), showNoWrap = G(p, 3), showOps = G(p, 4);

      // Shaded latency-bound region left of 180 kB (for |Y|=4 ring: 4 * 45 kB = 180 kB)
      ctx.save();
      ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      const xKnee = P.X(1.8e5);
      ctx.fillStyle = K.comm; ctx.globalAlpha = 0.08;
      ctx.fillRect(P.x, P.y, xKnee - P.x, P.h);
      ctx.fillStyle = K.comp; ctx.globalAlpha = 0.06;
      ctx.fillRect(xKnee, P.y, P.x + P.w - xKnee, P.h);
      ctx.restore();

      P.draw(ctx);

      tx(ctx, 'Latency-bound', (P.x + xKnee) / 2, P.y + 18, { size: 12, color: K.comm, bold: true });
      tx(ctx, 'Bandwidth-bound (slope 1)', (xKnee + P.x + P.w) / 2, P.y + 18, { size: 12, color: K.comp, bold: true });

      // Primary 1-axis ring curve
      polyline(ctx, P, c1Ring, K.ici, { width: 2.8 });

      // Highlight latency floor at step >= 1
      const gLat = G(p, 1);
      fade(ctx, gLat, () => {
        seg(ctx, xKnee, P.Y(2.0), xKnee, P.y + P.h, K.axisY, { width: 1.4, dash: [4, 4] });
        dot(ctx, xKnee, P.Y(2.0), K.axisY, 5);
        tx(ctx, '45 kB/shard (180 kB total)', xKnee + 10, P.Y(2.0) + 18, { size: 11.5, color: K.axisY, align: 'left', bold: true });
      });

      // Multi-axis curves (2-axis and 3-axis)
      fade(ctx, showMulti, () => {
        polyline(ctx, P, c2Axis, K.axisX, { width: 2.4 });
        polyline(ctx, P, c3Axis, K.axisZ, { width: 2.4, dash: [6, 3] });
      });

      // Non-wraparound TPU v5e |Y|=4 line curve
      fade(ctx, showNoWrap, () => {
        polyline(ctx, P, c1NoWrap, K.comm, { width: 2.6 });
      });

      // Crisp non-overlapping top-left curve legend inside the empty upper-left plot area
      const legX = P.x + 12, legY = P.y + 34, legW = 216;
      const legRows = [
        { col: K.ici, lbl: '1-axis ring (W_{bidi})', a: 1, dash: null },
        { col: K.axisX, lbl: '2-axis torus (2x BW)', a: showMulti, dash: null },
        { col: K.axisZ, lbl: '3-axis torus (3x BW)', a: showMulti, dash: [5, 3] },
        { col: K.comm, lbl: 'No-wrap |Y|=4 (1.5x slower)', a: showNoWrap, dash: null },
      ].filter(r => r.a > 0.05);
      const legH = 14 + legRows.length * 20;
      panel(ctx, legX, legY, legW, legH, { color: C.GREY_D, fill: '#0b0d14', fillAlpha: 0.9, radius: 6, width: 1.2 });
      legRows.forEach((r, idx) => {
        fade(ctx, r.a, () => {
          const ry = legY + 17 + idx * 20;
          seg(ctx, legX + 10, ry, legX + 30, ry, r.col, { width: 2.6, dash: r.dash });
          tx(ctx, r.lbl, legX + 38, ry, { size: 11.5, color: r.col, align: 'left', bold: true });
        });
      });

      // Illustrative operating points (16 MB bandwidth-bound vs 64 kB latency-bound on |Y|=4)
      fade(ctx, showOps, () => {
        const vBig = 16e6;
        const tBigRing = (vBig / v5e.ici_bidi) * 1e6; // 177.8 us
        const tBigNoWrap = tBigRing * 1.5; // 266.7 us
        const ax = P.X(vBig);
        const yRing = P.Y(tBigRing), yNoWrap = P.Y(tBigNoWrap);
        dot(ctx, ax, yRing, K.ici, 5.5);
        dot(ctx, ax, yNoWrap, K.comm, 6);
        tx(ctx, '16 MB no-wrap: 267 us', ax - 14, yNoWrap - 18, { size: 11.5, color: K.comm, align: 'right', bold: true });
        // Place 16 MB ring label in open space below all 4 curves with a short dashed leader
        seg(ctx, ax, yRing + 6, 574, 294, K.ici, { width: 1.2, dash: [3, 3] });
        tx(ctx, '16 MB ring: 178 us', 624, 306, { size: 11.5, color: K.ici, align: 'right', bold: true });

        const vSmall = 64e3; // 16 kB/shard < 45 kB
        const bx = P.X(vSmall);
        dot(ctx, bx, P.Y(3.0), K.hi, 6);
        tx(ctx, '64 kB: 3 us floor', bx - 8, P.Y(3.0) + 28, { size: 11.5, color: K.hi, align: 'right', bold: true });
      });

      // Right-hand summary card
      panel(ctx, 654, 74, 274, 150, {
        color: C.GREY_D, titleColor: C.GREY_A, title: 'General multi-axis formula', titleColor: C.WHITE,
      });
      tx(ctx, 'T_{total} = max(', 668, 122, { size: 13, color: C.GREY_A, font: 'math', align: 'left' });
      tx(ctx, 'T_{min} · Σ|X_{i}| / 2,', 792, 148, { size: 13.5, color: K.comm, font: 'math', bold: true });
      tx(ctx, 'V / (W_{ICI} · n_{axes})', 792, 174, { size: 13.5, color: K.comp, font: 'math', bold: true });
      tx(ctx, ')', 668, 198, { size: 13, color: C.GREY_A, font: 'math', align: 'left' });

      facts(ctx, 654, 240, 274, [
        ['v4p/v5e hop', 'T_{min} = 1.0 us', K.comm],
        ['v4p/v5e knee', '45 kB / hop', K.axisY],
        ['v5p/v6e knee', '90 kB / hop', K.axisX],
        ['2-axis torus', '2x ICI BW', K.axisX],
        ['3-axis torus', '3x ICI BW', K.axisZ],
        ['v5e |Y|=4', '1.5x ring time', K.comm],
      ], { title: 'Torus scaling rules (p. 33)', h: 192, lh: 24, size: 11.5, labelFont: 'sans', valueFont: 'sans' });
    }, { st: 0 });

    s.step('Plotting AllGather runtime `T_total` against total array bytes `V` on TPU v5e reveals two regimes: a flat <span class="c-bad">latency floor</span> on the left and a slope-1 <span class="c-n">bandwidth ramp</span> on the right.', t => { t.mark(); });
    s.step('Each ICI hop has `T_min ≈ 1 us` fixed overhead. On TPU v5e (`4.5e10` B/s unidirectional), any per-hop buffer below <span class="c-r">45 kB</span> (`180 kB` total for `|Y| = 4`) is latency-bound, so `T_total` scales with `|X|`.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Gathering across `n_axes` torus dimensions simultaneously multiplies aggregate ICI bandwidth by `n_axes`: <span class="c-t">2-axis</span> halves bandwidth time and <span class="c-e">3-axis</span> cuts it by 3×, while hop latency sums across axes.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Topology constraint on TPU v5e: wraparound links exist only along a full 16-chip axis. On `|Y| = 4`, edge chips traverse 3 unidirectional hops, raising bandwidth time by <span class="c-bad">1.5×</span> (`3·(V/4)/W_1way`).', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Comparing two sample tensors on TPU v5e `|Y| = 4`: a 16 MB gather takes `178 us` on a ring versus `267 us` without wraparound, while a 64 kB gather (`16 kB/shard < 45 kB`) hits the 3 us latency floor. Test these rules in Pop Quiz 2 below.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 6: Case 3 Outer Products, {U_X}, ReduceScatter & AllReduce (pp. 34-35)
  // ==================================================================
  function sceneCase3AllReduce() {
    const s = new Scene('#s-case3-allreduce');

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Case 3: outer-product partial sums {U_{X}} and AllReduce = ReduceScatter + AllGather', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showOuter = p.st < 1.5;
      const inRS = p.st >= 1.5 && p.st < 3.5;
      const inAG = p.st >= 3.5;

      // Top bar: Case 3 equation stages
      panel(ctx, 42, 48, 876, 48, { color: K.hi, fill: K.hi, fillAlpha: 0.07, radius: 7 });
      const eqText = p.st < 1.5
        ? 'A[I, J_{X}] ·_{LOCAL} B[J_{X}, K]  ->  C[I, K]{U_{X}}    (sum of outer products  Σ_{d} A_{:,d} ⊗ B_{d,:})'
        : p.st < 3.5
          ? 'Phase 1:  ReduceScatter_{X, K}( C[I, K]{U_{X}} )  ->  C[I, K_{X}]    (cost = V / W_{ICI})'
          : 'Phase 2:  AllGather_{X}( C[I, K_{X}] )  ->  C[I, K]    (total AllReduce = 2 · V / W_{ICI})';
      tx(ctx, eqText, 480, 72, { size: 13.5, color: C.WHITE, font: 'math', bold: true });

      if (showOuter) {
        // Steps 0-1: Visual sharded matmul showing outer-product partial sums C[I, K]{U_X}
        shardedMatmul(ctx, {
          A: {
            x: 68, y: 146, w: 168, h: 132, rows: 1, cols: 4,
            name: 'A[I, J_{X}]', nameColor: K.act,
            rowLabel: 'I', rowColor: C.GREY_A, colLabel: 'J_{X}', colColor: K.axisX,
            localShape: 'local: (I, J/4)', contractSide: 'right', contractColor: K.comm,
            cellColor: (r, c) => K.CHIP[c], cellText: (r, c) => `A${c}`,
          },
          B: {
            x: 318, y: 146, w: 168, h: 132, rows: 4, cols: 1,
            name: 'B[J_{X}, K]', nameColor: K.weight,
            rowLabel: 'J_{X}', rowColor: K.axisX, colLabel: 'K', colColor: C.GREY_A,
            localShape: 'local: (J/4, K)', contractSide: 'top', contractColor: K.comm,
            cellColor: (r) => K.CHIP[r], cellText: (r) => `B${r}`,
          },
          C: {
            x: 590, y: 146, w: 192, h: 132, rows: 1, cols: 1,
            name: 'C[I, K]{U_{X}}', nameColor: K.hi,
            unreduced: '{U_{X}}',
            localShape: 'each TPU holds full (I, K) partial',
            cellColor: () => K.hi, cellText: () => 'Pd = Ad · Bd',
          },
          opLabel: '·_{LOCAL}',
        });

        // Bottom outer-product visual cards for the 4 devices
        const gOut = G(p, 1);
        fade(ctx, Math.max(0.25, gOut), () => {
          panel(ctx, 48, 336, 864, 152, {
            color: C.GREY_D, titleColor: C.GREY_A, title: 'Each TPU computes its own full-size (I, K) partial sum: C = P0 + P1 + P2 + P3', titleColor: K.hi,
          });
          for (let d = 0; d < 4; d++) {
            const bx = 66 + d * 212;
            box(ctx, bx, 378, 174, 88, `TPU ${d}: P${d}`, K.CHIP[d], {
              fill: K.CHIP[d], fillAlpha: 0.2, radius: 6, size: 13.5, font: 'mono', bold: true,
              sub: `A[:, J${d}] · B[J${d}, :]`, subSize: 11.5, subFont: 'mono',
            });
            if (d < 3) tx(ctx, '+', bx + 193, 422, { size: 22, color: K.hi, bold: true });
          }
        });
      } else {
        // Steps 2-5: Animated 4-chip ring performing ReduceScatter -> (optional defer) -> AllGather
        const rsU = R(p, 1.8, 2.8);
        const agU = R(p, 3.8, 4.8);
        const rsDone = p.st >= 2.75;
        const agDone = p.st >= 4.75;

        const chips = [0, 1, 2, 3].map(i => {
          let shards;
          if (!rsDone) {
            // Before ReduceScatter finishes, each chip holds 4 unreduced partial chunks
            shards = [0, 1, 2, 3].map(k => ({ text: `p${k}`, color: K.CHIP[i], empty: false }));
          } else if (!agDone) {
            // After ReduceScatter: chip i holds ONLY reduced chunk i (C_i = sum_d P_{d, i})
            shards = [0, 1, 2, 3].map(k => ({
              text: k === i ? `S${k}` : '--',
              color: k === i ? K.comp : C.GREY_D,
              empty: k !== i,
            }));
          } else {
            // After AllGather: every chip holds all 4 reduced chunks S0..S3
            shards = [0, 1, 2, 3].map(k => ({ text: `S${k}`, color: K.comp, empty: false }));
          }
          return {
            label: `TPU ${i}`,
            color: K.CHIP[i],
            shards,
            unreduced: !rsDone ? '{U_{X}}' : null,
          };
        });

        const transfers = [];
        if (rsU > 0.02 && rsU < 0.98) {
          for (let i = 0; i < 4; i++) {
            transfers.push({ from: i, to: (i + 1) % 4, dir: 1, u: rsU, color: K.hi, text: `+p${(i + 1) % 4}` });
          }
        }
        if (agU > 0.02 && agU < 0.98) {
          for (let i = 0; i < 4; i++) {
            transfers.push({ from: i, to: (i + 1) % 4, dir: 1, u: agU, color: K.comp, text: `S${i}` });
            transfers.push({ from: i, to: (i + 3) % 4, dir: -1, u: agU, color: K.comp, text: `S${i}` });
          }
        }

        ringCollective(ctx, {
          cx: 274, cy: 298, rx: 166, ry: 124, n: 4, bidirectional: true,
          chips, transfers,
          centerTitle: inRS ? '1: ReduceScatter' : '2: AllGather',
          centerSub: !rsDone ? 'Sum onto owner' : (!agDone ? 'C[I, K_X] ready' : 'C[I, K] done'),
          chipW: 114, chipH: 56,
        });

        // Right-side cost comparison bars
        panel(ctx, 514, 114, 404, 214, {
          color: C.GREY_D, titleColor: C.GREY_A, title: 'Communication cost breakdown (throughput-bound)', titleColor: C.WHITE,
        });
        const barW = 240;
        const wRS = rsDone ? barW * 0.5 : barW * 0.5 * rsU;
        const wAG = agDone ? barW * 0.5 : (inAG ? barW * 0.5 * agU : 0);

        tx(ctx, 'ReduceScatter_{X, K}', 530, 166, { size: 13, color: K.ici, font: 'math', align: 'left', bold: true });
        box(ctx, 666, 152, Math.max(8, wRS), 26, rsDone ? 'V / W' : '', K.ici, { fill: K.ici, fillAlpha: 0.35, radius: 4, size: 12 });

        tx(ctx, 'AllGather_{X}', 530, 210, { size: 13, color: K.comp, font: 'math', align: 'left', bold: true });
        if (wAG > 1) box(ctx, 666, 196, Math.max(8, wAG), 26, agDone ? 'V / W' : '', K.comp, { fill: K.comp, fillAlpha: 0.35, radius: 4, size: 12 });

        tx(ctx, 'Full AllReduce_{X}', 530, 260, { size: 13, color: K.comm, font: 'math', align: 'left', bold: true });
        box(ctx, 666, 246, Math.max(8, wRS + wAG), 26, agDone ? '2 · V / W' : (rsDone ? '1 · V / W so far' : ''), K.comm, {
          fill: K.comm, fillAlpha: 0.3, radius: 4, size: 12,
        });

        tx(ctx, 'AllReduce = ReduceScatter + AllGather  (exact 2x cost)', 716, 304, {
          size: 12.5, color: K.axisY, bold: true,
        });

        facts(ctx, 514, 344, 404, [
          ['ReduceScatter', 'C[I, K_{X}] or C[I_{X}, K]', K.ici],
          ['AllReduce', 'C[I, K] (replicated on X)', K.comp],
          ['JAX identity', 'rel err = 0.00e+00', K.hi],
          ['Defer gather', '50% less ICI traffic', K.axisX],
        ], { title: 'Why ReduceScatter matters in practice', h: 146, lh: 26, size: 11.5, labelFont: 'sans', valueFont: 'math' });
      }
    }, { st: 0 });

    s.step('In **Case 3**, both <span class="c-q">A[I, J<sub>X</sub>]</span> and <span class="c-u">B[J<sub>X</sub>, K]</span> are sharded along the contracting axis <span class="c-bad">J</span> on the same mesh axis `X`. Local blocks share matching `J` indices and can multiply immediately.', t => { t.mark(); });
    s.step('By the outer-product identity `A · B = Σ A_{:, d} ⊗ B_{d, :}`, each TPU produces a full-size `(I, K)` partial sum `P_d`. We write <span class="c-a">C[I, K]{U<sub>X</sub>}</span> to mark that the sum across `X` is still unreduced.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('To resolve `{U_X}` efficiently, **Phase 1 (ReduceScatter)** passes chunks around the ring and sums them onto their destination chip. Its bandwidth cost is `V / W_ICI`, matching one AllGather.', t => { go(t, L, 2.8); t.then(); t.mark(); });
    s.step('At the end of ReduceScatter, `{U_X}` is gone and each TPU holds one fully summed shard `S_i` of `C[I, K_X]`. If the downstream layer accepts sharded activations, we can stop here and pay only `V / W_ICI`.', t => { go(t, L, 3.4); t.then(); t.mark(); });
    s.step('When a replicated `C[I, K]` is required, **Phase 2 (AllGather)** broadcasts the reduced shards `S_0` through `S_3` around the ring for another `V / W_ICI`.', t => { go(t, L, 4.8); t.then(); t.mark(); });
    s.step('Therefore `AllReduce_X = AllGather_X ∘ ReduceScatter_X` costs exactly <span class="c-bad">2 · V / W<sub>ICI</sub></span>. Both Case 3 variants and the exact composition identity pass with 0.00e+00 error in `code/ch03_examples.py`.', t => { go(t, L, 5.2); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 7: Case 4 Non-Contracting Axis Conflict (Sec 3.2, book p. 35)
  // ==================================================================
  function sceneCase4Conflict() {
    const s = new Scene('#s-case4-conflict');
    const c4 = D.case4_counterexample;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Case 4: why A[I_{X}, J] · B[J, K_{X}] fails and its two AllGather resolutions', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showResA = G(p, 2), showResB = G(p, 3), showPick = G(p, 4);

      if (p.st < 1.5) {
        // Steps 0-1: Show the invalid diagonal-only C[I_X, K_X] result!
        shardedMatmul(ctx, {
          A: {
            x: 60, y: 106, w: 146, h: 156, rows: 4, cols: 1,
            name: 'A[I_{X}, J]', nameColor: K.act,
            rowLabel: 'I_{X}', rowColor: K.axisX, colLabel: 'J', colColor: C.GREY_B,
            localShape: 'local: (I/4, J)',
            cellColor: (r) => K.CHIP[r], cellText: (r) => `A${r} (T${r})`, cellSize: 11.5,
          },
          B: {
            x: 278, y: 106, w: 156, h: 156, rows: 1, cols: 4,
            name: 'B[J, K_{X}]', nameColor: K.weight,
            rowLabel: 'J', rowColor: C.GREY_B, colLabel: 'K_{X}', colColor: K.axisX,
            localShape: 'local: (J, K/4)',
            cellColor: (r, c) => K.CHIP[c], cellText: (r, c) => `B${c}`, cellSize: 11.5,
          },
          C: {
            x: 526, y: 106, w: 204, h: 156, rows: 4, cols: 4,
            name: 'Invalid C[I_{X}, K_{X}]', nameColor: K.comm,
            borderColor: K.comm,
            localShape: 'only 4 of 16 blocks exist',
            cellColor: (r, c) => (r === c ? K.CHIP[r] : K.comm),
            cellText: (r, c) => (r === c ? `C${r}${c}` : 'miss'),
            fillAlpha: 0.22, cellSize: 10.5,
          },
          opLabel: '·_{J}',
        });

        // Emphasize missing off-diagonals at step 1
        const gMiss = G(p, 1);
        panel(ctx, 756, 102, 168, 164, {
          color: K.comm, title: 'Missing data', titleColor: K.comm, fill: K.comm, fillAlpha: 0.1,
        });
        tx(ctx, '12 / 16 blocks', 840, 162, { size: 16, color: K.comm, bold: true });
        tx(ctx, `${fx(c4.missing_block_fraction * 100, 0)}% missing`, 840, 192, { size: 15, color: K.hi, bold: true });
        tx(ctx, `(${fx(c4.missing_frobenius_fraction * 100, 1)}% of norm)`, 840, 222, { size: 12, color: C.GREY_A });

        fade(ctx, Math.max(0.2, gMiss), () => {
          facts(ctx, 48, 326, 876, [
            ['What TPU d holds', 'Row block A_{d} and col block B_{d} only -> can compute only diagonal C_{d,d}', K.hi],
            ['What is missing', 'Every off-diagonal block C_{i,j} (i ≠ j) needs A_{i} and B_{j} on the same chip', K.comm],
            ['Checked counterexample (X=4)', `Diagonal error = ${c4.diag_max_err.toExponential(1)}, missing ${fx(c4.missing_block_fraction * 100, 0)}% of blocks`, K.axisY],
          ], { title: 'Why a mesh axis can never shard both I and K simultaneously', h: 156, lh: 34, labelFont: 'sans', valueFont: 'sans' });
        });
      } else {
        // Steps 2-4: Side-by-side comparison of Option 1 (AllGather_X A) vs Option 2 (AllGather_X B)
        panel(ctx, 36, 56, 434, 274, {
          color: showResA > 0.4 ? K.act : C.GREY_D, titleColor: C.GREY_A,
          title: 'Option 1: AllGather_{X}(A)  ->  C[I, K_{X}]',
          titleColor: K.act, fill: K.act, fillAlpha: showResA > 0.4 ? 0.08 : 0.03,
        });
        shardGrid(ctx, {
          x: 56, y: 120, w: 94, h: 98, rows: 1, cols: 1,
          name: 'A[I, J]', nameColor: K.ici, nameSize: 13.5,
          localShape: 'gathered', cellColor: () => K.ici, cellText: () => 'full A', cellSize: 11.5,
        });
        tx(ctx, '·', 168, 169, { size: 20, color: K.comm, font: 'math', bold: true });
        shardGrid(ctx, {
          x: 186, y: 120, w: 102, h: 98, rows: 1, cols: 4,
          name: 'B[J, K_{X}]', nameColor: K.weight, nameSize: 13.5,
          localShape: 'sharded K', cellColor: (r, c) => K.CHIP[c], cellText: (r, c) => `B${c}`, cellSize: 10.5,
        });
        vec(ctx, 296, 169, 322, 169, K.comp, { width: 2, head: 7 });
        shardGrid(ctx, {
          x: 332, y: 120, w: 116, h: 98, rows: 1, cols: 4,
          name: 'C[I, K_{X}]', nameColor: K.comp, nameSize: 13.5,
          localShape: 'local (I, K/4)', cellColor: (r, c) => K.CHIP[c], cellText: (r, c) => `C:,${c}`, cellSize: 10.5,
        });
        tx(ctx, 'Comms volume:  2 · I · J  bytes  (size of A)', 253, 298, { size: 13, color: K.act, bold: true });

        fade(ctx, Math.max(0.25, showResB), () => {
          panel(ctx, 490, 56, 434, 274, {
            color: showResB > 0.4 ? K.weight : C.GREY_D, titleColor: C.GREY_A,
            title: 'Option 2: AllGather_{X}(B)  ->  C[I_{X}, K]',
            titleColor: K.weight, fill: K.weight, fillAlpha: showResB > 0.4 ? 0.08 : 0.03,
          });
          shardGrid(ctx, {
            x: 510, y: 120, w: 94, h: 98, rows: 4, cols: 1,
            name: 'A[I_{X}, J]', nameColor: K.act, nameSize: 13.5,
            localShape: 'sharded I', cellColor: (r) => K.CHIP[r], cellText: (r) => `A${r}`, cellSize: 10.5,
          });
          tx(ctx, '·', 622, 169, { size: 20, color: K.comm, font: 'math', bold: true });
          shardGrid(ctx, {
            x: 640, y: 120, w: 102, h: 98, rows: 1, cols: 1,
            name: 'B[J, K]', nameColor: K.ici, nameSize: 13.5,
            localShape: 'gathered', cellColor: () => K.ici, cellText: () => 'full B', cellSize: 11.5,
          });
          vec(ctx, 750, 169, 776, 169, K.comp, { width: 2, head: 7 });
          shardGrid(ctx, {
            x: 786, y: 120, w: 116, h: 98, rows: 4, cols: 1,
            name: 'C[I_{X}, K]', nameColor: K.comp, nameSize: 13.5,
            localShape: 'local (I/4, K)', cellColor: (r) => K.CHIP[r], cellText: (r) => `C${r},:`, cellSize: 10.5,
          });
          tx(ctx, 'Comms volume:  2 · J · K  bytes  (size of B)', 707, 298, { size: 13, color: K.weight, bold: true });
        });

        fade(ctx, Math.max(0.25, showPick), () => {
          facts(ctx, 36, 350, 888, [
            ['Smaller communication choice', 'Gather A if I < K (smaller activations); gather B if K < I (smaller weights)', K.hi],
            ['Downstream layout constraint', 'Option 1 yields C[I, K_{X}]; Option 2 yields C[I_{X}, K] (matches DP batch)', K.axisX],
            ['JAX shard_map verification', 'Option 1 matches full A @ B with rel_err = 0.000e+00 (ch03_examples.py)', K.comp],
          ], { title: 'Choosing between Option 1 and Option 2 (book p. 35)', h: 140, lh: 30, labelFont: 'sans', valueFont: 'math' });
        });
      }
    }, { st: 0 });

    s.step('In **Case 4**, both non-contracting dimensions (`I` on `A` and `K` on `B`) share the same mesh axis <span class="c-t">X</span>. Naively multiplying local shards attempts to form the forbidden layout `C[I_X, K_X]`.', t => { t.mark(); });
    s.step('On `|X| = 4` devices, TPU `d` only holds `A_d` and `B_d`, so local multiplication recovers only the 4 diagonal blocks `C_00, C_11, C_22, C_33`. The other 12 off-diagonal blocks (**75%** of `C`) exist nowhere.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('**Option 1**: run `AllGather_X(A[I_X, J]) -> A[I, J]` first (moving `2 I J` bytes), then multiply locally against `B[J, K_X]` to produce the valid sharded matrix <span class="c-n">C[I, K<sub>X</sub>]</span>.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('**Option 2**: instead run `AllGather_X(B[J, K_X]) -> B[J, K]` (moving `2 J K` bytes), then multiply locally against `A[I_X, J]` to preserve batch sharding in <span class="c-n">C[I<sub>X</sub>, K]</span>.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.step('Pick whichever option moves fewer bytes (`I < K` favors gathering `A`; `K < I` favors gathering `B`) or aligns `C` with the sharding expected by the next layer without a second collective.', t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 8: AllToAll against AllGather, tending to 1/4 on a long two-way ring (Sec 3.3.1, p. 36)
  // ==================================================================
  function sceneAllToAllRing() {
    const s = new Scene('#s-alltoall-ring');

    const P = axes({
      x: 544, y: 122, w: 360, h: 196,
      xr: [2, 32], yr: [0, 4.4],
      xt: [2, 4, 8, 16, 32], yt: [0, 1, 2, 3, 4],
      fx: String, fy: v => `${v}x`,
      xlab: 'Ring size D (devices)', ylab: 'AllGather / AllToAll',
      ylabDx: 40, logx: true, xgrid: true,
    });
    const bidiPts = D.ring_scaling.filter(r => r.D >= 2).map(r => [r.D, r.ratio_bidi_ag_over_a2a]);
    const uniPts = D.ring_scaling.filter(r => r.D >= 2).map(r => [r.D, r.ratio_uni_ag_over_a2a]);

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'AllToAll resharding A[I_{X}, J] -> A[I, J_{X}] against AllGather, one way and both ways', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      panel(ctx, 44, 48, 872, 42, { color: K.ici, fill: K.ici, fillAlpha: 0.08, radius: 7 });
      tx(ctx, 'AllToAll_{X, J}( A[I_{X}, J] )  ->  A[I, J_{X}]      |      One way: 1/2 of AllGather      |      Both ways: D / 4(D - 1) of AllGather, toward 1/4', 480, 69, {
        size: 13, color: C.WHITE, font: 'math', bold: true,
      });

      // Left: 4-chip ring showing sub-block routing (each chip starts with row i = [i0, i1, i2, i3], ends with col i = [0i, 1i, 2i, 3i])
      // st 0..2: one-way ring, three hops, rest 1 in the middle of hop 2; st 2..4: both ways, two hops, rest 3 in hop 1.
      const isBidi = p.st > 2.02;
      const nHop = isBidi ? 2 : 3;
      const v = !isBidi
        ? (p.st <= 1 ? 1.5 * R(p, 0.1, 1) : lerp(1.5, 3, R(p, 1, 1.9)))
        : (p.st <= 3 ? 0.5 * R(p, 2.3, 3) : lerp(0.5, 2, R(p, 3, 3.9)));
      const h = Math.min(nHop, Math.floor(v + 1e-6)), u = h < nHop ? v - h : 0;
      const isStart = v < 0.02, isDone = h >= nHop;
      const arrived = (k, i) => {
        const d = (i - k + 4) % 4;
        return isBidi ? Math.min(d, 4 - d) <= h : d <= h;
      };

      // Block ij travels from chip i to chip j. In flight, a chip shows only what has reached its own column.
      const chips = [0, 1, 2, 3].map(i => ({
        label: `TPU ${i}`,
        color: K.CHIP[i],
        shards: [0, 1, 2, 3].map(k => ({
          text: isStart ? `${i}${k}` : `${k}${i}`,
          color: isStart ? K.CHIP[i] : K.CHIP[k],
          empty: !isStart && !arrived(k, i),
        })),
      }));

      const transfers = [];
      if (!isStart && !isDone) {
        for (let i = 0; i < 4; i++) {
          if (!isBidi) {
            const src = (i + 4 - h) % 4;
            const txt = [];
            for (let d = h + 1; d <= 3; d++) txt.push(`${src}${(src + d) % 4}`);
            transfers.push({ from: i, to: (i + 1) % 4, dir: 1, u, color: K.CHIP[src], text: txt.join(' ') });
          } else {
            [1, 3].forEach(d => {
              const src = h === 0 ? i : (i + 4 - d) % 4;
              const far = `½${src}${(src + 2) % 4}`;
              transfers.push({
                from: i, to: (i + d) % 4, dir: d === 1 ? 1 : -1, u, color: K.CHIP[src],
                text: h === 0 ? `${i}${(i + d) % 4} ${far}` : far,
              });
            });
          }
        }
      }

      ringCollective(ctx, {
        cx: 266, cy: 252, rx: 162, ry: 106, n: 4, bidirectional: isBidi,
        chips, transfers,
        centerTitle: isDone ? 'Transpose Done' : isBidi ? 'Both Ways' : 'One Way',
        centerSub: isStart ? 'Row i -> Col i' : isDone ? `${nHop} hops` : `Hop ${h + 1} of ${nHop}`,
        chipW: 112, chipH: 52,
      });

      // Right top: Speedup curve AG / A2A vs D
      P.draw(ctx);
      tx(ctx, 'Simulated AllGather / AllToAll link-volume ratio', 724, 110, { size: 12.5, color: C.GREY_A, bold: true });
      seg(ctx, P.x, P.Y(4.0), P.x + P.w, P.Y(4.0), K.comp, { width: 1.2, dash: [4, 4] });
      polyline(ctx, P, uniPts, K.axisY, { width: 2.3, dots: true, r: 3 });
      tx(ctx, 'Unidirectional: exact 2x', P.X(11), P.Y(1.45), { size: 11.5, color: K.axisY, bold: true });

      const gBidiPlot = G(p, 3);
      fade(ctx, gBidiPlot, () => {
        polyline(ctx, P, bidiPts, K.comp, { width: 2.8, dots: true, r: 3.5 });
        tx(ctx, 'Bidirectional: 4(D-1)/D -> 4x', P.X(11), P.Y(3.15), { size: 11.5, color: K.comp, bold: true });
      });

      // Bottom facts panel (y=414, h=100; TPU 2 bottom edge is 252+106+26=384 -> 30 px clearance)
      facts(ctx, 48, 414, 868, [
        ['Unidirectional (2x)', 'AllGather sends D-1 strips; AllToAll drops 1 block/hop -> D(D-1)/2', K.axisY],
        ['Bidirectional (to 4x)', 'AllGather gains 2x from 2 links; AllToAll gains 4(D-1)/D (half load, half dist)', K.comp],
      ], { title: 'Where 1/2 and the 1/4 limit come from (Exercise 3.10 and book p. 36 fn. 5)', h: 100, lh: 28, size: 12, labelFont: 'sans', valueFont: 'sans' });
    }, { st: 0 });

    s.step('**AllToAll** moves a sharding subscript from one logical dimension to another (`A[I_X, J] -> A[I, J_X]`), essential for Mixture-of-Experts routing. Each TPU starts with one row of 4 sub-blocks (`00..03` on TPU 0).', t => { t.mark(); });
    s.step('Unlike AllGather, a TPU does not broadcast every sub-block to every chip. On a one-way ring block `00` stays, `01` is dropped at TPU 1, and `02 03` ride on to TPU 2, where `02` is dropped. All four rows move at once.', t => { go(t, L, 1, 1.4); t.then(); t.mark(); });
    s.step('After transposition, TPU `i` holds column `i` (`0i, 1i, 2i, 3i`). On a unidirectional ring, dropping one block per hop turns the rectangular sum `D(D-1)` into the triangular sum `D(D-1)/2`, an exact **2×** savings for every `D`.', t => { go(t, L, 2, 1.4); t.then(); t.mark(); });
    s.step('Adding **bidirectional links** helps AllGather by 2× (splitting strips both ways), but helps AllToAll by `4(D-1)/D`, up to **4×** (`3×` on these 4 chips): half the sub-blocks route left, half route right, and maximum hop distance drops from `D-1` to `D/2`.', t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.step('Combining both factors makes AllToAll `4(D-1)/D` times cheaper than AllGather on a two-way ring of even size (`3.0×` at `D = 4`, `3.5×` at `D = 8`, `3.75×` at `D = 16`, approaching `4.0×` as `D -> ∞`), verified by our discrete simulator and JAX.', t => { go(t, L, 4, 1.4); t.then(); t.mark(); });
    s.done();
  }

  // ==================================================================
  // Scene 9: Forward-Backward VJP Duality (Sec 3.3.2, book pp. 36-37)
  // ==================================================================
  function sceneVjpDuality() {
    const s = new Scene('#s-vjp-duality');
    const vjpErr = D.exercises.ex38.jax_bench.vjp_duality_rel_err;

    const L = layer(s, (ctx, p) => {
      tx(ctx, 'Reverse-mode VJP duality: AllGather and ReduceScatter are mathematical adjoints', 480, 26, {
        size: 15.5, color: C.WHITE, bold: true,
      });

      const showBwd = G(p, 1), showRev = G(p, 2), showFSDP = G(p, 3);

      // Top lane: Forward AllGather <-> Backward ReduceScatter
      panel(ctx, 42, 56, 876, 178, {
        color: K.ici, title: 'Duality Pair 1: Forward AllGather  <-->  Backward ReduceScatter', titleColor: K.ici,
        fill: K.ici, fillAlpha: 0.05,
      });

      // Left box: Sharded A[I_X]
      box(ctx, 76, 102, 168, 52, 'A[I_{X}]', K.axisX, {
        fill: K.axisX, fillAlpha: 0.22, radius: 6, size: 15, font: 'math', bold: true,
        sub: 'sharded along X', subSize: 11.5,
      });
      // Right box: Replicated A[I]
      box(ctx, 434, 102, 168, 52, 'A[I]', K.act, {
        fill: K.act, fillAlpha: 0.22, radius: 6, size: 15, font: 'math', bold: true,
        sub: 'replicated on X', subSize: 11.5,
      });
      // Forward arrow
      vec(ctx, 250, 128, 426, 128, K.ici, { width: 2.8, head: 9 });
      tx(ctx, 'Forward:  AllGather_{X}', 338, 112, { size: 13, color: K.ici, font: 'math', bold: true });

      // Backward arrow (Step >= 1)
      fade(ctx, showBwd, () => {
        vec(ctx, 426, 194, 250, 194, K.comp, { width: 2.8, head: 9 });
        tx(ctx, 'Backward (VJP):  ReduceScatter_{X}', 338, 178, { size: 13, color: K.comp, font: 'math', bold: true });
        box(ctx, 76, 170, 168, 48, 'dL / dA[I_{X}]', K.comp, {
          fill: K.comp, fillAlpha: 0.2, radius: 6, size: 13.5, font: 'math', bold: true,
        });
        box(ctx, 434, 170, 168, 48, 'dL / dA[I]{U_{X}}', K.hi, {
          fill: K.hi, fillAlpha: 0.2, radius: 6, size: 13.5, font: 'math', bold: true,
        });
      });

      // Right annotation inside Pair 1
      panel(ctx, 636, 98, 260, 120, { color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.9, radius: 6 });
      tx(ctx, 'Why?', 766, 118, { size: 13, color: K.axisY, bold: true });
      tx(ctx, 'Forward copies each shard', 766, 142, { size: 12, color: C.GREY_A });
      tx(ctx, 'to all |X| chips (fan-out).', 766, 160, { size: 12, color: C.GREY_A });
      tx(ctx, 'Chain rule sums all |X| upstream', 766, 182, { size: 12, color: K.comp });
      tx(ctx, 'grads back onto owner (fan-in).', 766, 200, { size: 12, color: K.comp });

      // Bottom lane: Forward ReduceScatter <-> Backward AllGather (Step >= 2)
      fade(ctx, Math.max(0.2, showRev), () => {
        panel(ctx, 42, 254, 876, 134, {
          color: K.weight, title: 'Duality Pair 2: Forward ReduceScatter  <-->  Backward AllGather', titleColor: K.weight,
          fill: K.weight, fillAlpha: 0.05,
        });
        box(ctx, 76, 298, 168, 66, 'Y[I]{U_{X}}', K.hi, {
          fill: K.hi, fillAlpha: 0.2, radius: 6, size: 14.5, font: 'math', bold: true,
          sub: 'unreduced partial', subSize: 11.5,
        });
        box(ctx, 434, 298, 168, 66, 'Y[I_{X}]', K.axisX, {
          fill: K.axisX, fillAlpha: 0.22, radius: 6, size: 14.5, font: 'math', bold: true,
          sub: 'summed & sharded', subSize: 11.5,
        });
        vec(ctx, 250, 316, 426, 316, K.ici, { width: 2.6, head: 8 });
        tx(ctx, 'Forward:  ReduceScatter_{X}', 338, 300, { size: 12.5, color: K.ici, font: 'math', bold: true });
        vec(ctx, 426, 350, 250, 350, K.weight, { width: 2.6, head: 8 });
        tx(ctx, 'Backward (VJP):  AllGather_{X}', 338, 368, { size: 12.5, color: K.weight, font: 'math', bold: true });

        panel(ctx, 636, 294, 260, 74, { color: C.GREY_D, fill: '#0d1018', fillAlpha: 0.9, radius: 6 });
        tx(ctx, 'Summation adjoint = broadcast:', 766, 318, { size: 12, color: K.weight, bold: true });
        tx(ctx, 'each shard gradient copies back', 766, 340, { size: 12, color: C.GREY_A });
        tx(ctx, 'to every contributor on axis X.', 766, 356, { size: 12, color: C.GREY_A });
      });

      // Bottom verification & Ch 5 FSDP/TP preview bar
      fade(ctx, Math.max(0.25, showFSDP), () => {
        facts(ctx, 42, 404, 876, [
          ['JAX vjp check (8 dev)', `rel_err(VJP(all_gather), psum_scatter) = ${vjpErr.toExponential(2)}`, K.comp],
          ['FSDP symmetry (Ch 5)', 'Forward AllGather W <-> Backward ReduceScatter dW (same cost)', K.axisX],
        ], { title: 'Verified adjointness and why FSDP training pairs AllGather with ReduceScatter', h: 98, lh: 28, size: 12, labelFont: 'sans', valueFont: 'sans' });
      });
    }, { st: 0 });

    s.step('In the forward pass, `AllGather_X(A[I_X]) -> A[I]` fans each shard out to all `|X|` chips. Every chip then uses the full `A[I]` inside its own local batch computation.', t => { t.mark(); });
    s.step('In reverse-mode differentiation, each chip produces a distinct upstream gradient `dL/dA[I]{U_X}`. The chain rule sums those `|X|` contributions back onto each shard owner, which is exactly <span class="c-n">ReduceScatter<sub>X</sub></span>.', t => { go(t, L, 1); t.then(); t.mark(); });
    s.step('Symmetrically, the derivative of a forward `ReduceScatter_X(Y[I]{U_X}) -> Y[I_X]` (a fan-in sum) is a backward <span class="c-u">AllGather<sub>X</sub></span> that broadcasts each summed shard gradient back to all contributors.', t => { go(t, L, 2); t.then(); t.mark(); });
    s.step('Calling `jax.vjp` on `jax.lax.all_gather` across 8 virtual devices matches `jax.lax.psum_scatter` to `0.00e+00` relative error, establishing the exact forward-AllGather / backward-ReduceScatter symmetry behind FSDP.', t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // Mount all 9 scenes
  sceneShardingGrid();
  sceneJaxSpmd();
  sceneBlockCase1();
  sceneCase2AllGather();
  sceneLatencyMultiAxis();
  sceneCase3AllReduce();
  sceneCase4Conflict();
  sceneAllToAllRing();
  sceneVjpDuality();
})();
