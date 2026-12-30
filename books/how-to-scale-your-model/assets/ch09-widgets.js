/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 9: Profiling.
 * Reads verified hardware and profiling constants from window.CH09 (assets/ch09-data.js).
 */
(function () {
  'use strict';
  const D = window.CH09 || {};
  const HW = D.hardware || {
    v2_core: { name: 'TPU v2 core', flops: 23e12, hbm_bw: 3.0e11, ici_bidi: 1.2e11, hbm_gib: 8.0 },
    v5e: { name: 'TPU v5e', flops: 1.97e14, hbm_bw: 8.1e11, ici_bidi: 9.0e10, hbm_gib: 16.0 },
    v5p: { name: 'TPU v5p', flops: 4.59e14, hbm_bw: 2.8e12, ici_bidi: 1.8e11, hbm_gib: 96.0 },
  };

  const COL = {
    comp: '#83c167',
    comm: '#fc6255',
    weight: '#b189c6',
    act: '#58c4dd',
    ici: '#ff862f',
    axisX: '#5cd0b3',
    axisY: '#f0ac5f',
    axisZ: '#ff77a8',
    opt: '#c55f73',
    hi: '#ffff00',
    grid: '#232836',
    axis: '#7d8699',
    text: '#e6eaf2',
    muted: '#9ca5b8',
    panel: '#12151e',
  };

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    if (attrs) {
      Object.keys(attrs).forEach(k => el.setAttribute(k, String(attrs[k])));
    }
    if (text != null) el.textContent = String(text);
    return el;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtBytes(b) {
    if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
    if (b >= 1e3) return `${(b / 1e3).toFixed(2)} KB`;
    return `${Math.round(b)} B`;
  }

  function fmtTimeUs(us) {
    if (us >= 1e3) return `${(us / 1e3).toFixed(3)} ms`;
    return `${us.toFixed(2)} us`;
  }

  function addSubLabel(parent, x, y, base, sub, attrs) {
    const t = svgEl('text', Object.assign({ x, y }, attrs));
    t.appendChild(document.createTextNode(base));
    t.appendChild(svgEl('tspan', { dy: '3', 'font-size': '0.78em' }, sub));
    parent.appendChild(t);
    return t;
  }

  /* ==================================================================
   * WIDGET 1: XLA Tensor Tiling, Padding Waste, and Retile Copy Explorer
   * ================================================================== */
  (function initTilingExplorer() {
    const host = document.getElementById('w-tiling-explorer');
    if (!host) return;
    const svg = host.querySelector('svg');
    const readout = host.querySelector('.readout');
    const btns = Array.from(host.querySelectorAll('.btn-row button'));

    const elD0 = host.querySelector('#t-d0');
    const elD1 = host.querySelector('#t-d1');
    const elDtype = host.querySelector('#t-dtype');
    const elTile = host.querySelector('#t-tile');
    const elChip = host.querySelector('#t-chip');
    const outD0 = host.querySelector('#t-d0-out');
    const outD1 = host.querySelector('#t-d1-out');

    const TILES = {
      t8x128: { t0: 8, t1: 128, inner: [2, 1], label: 'T(8,128)(2,1)' },
      t2x2: { t0: 2, t1: 2, inner: null, label: 'T(2,2)' },
      t2x4: { t0: 2, t1: 4, inner: [2, 1], label: 'T(2,4)(2,1)' },
    };

    const PRESETS = {
      book3x5: { d0: 3, d1: 5, dtype: 4, tile: 't2x2', chip: 'v5e' },
      book4x8: { d0: 4, d1: 8, dtype: 2, tile: 't2x4', chip: 'v5e' },
      moe3x50: { d0: 3, d1: 50, dtype: 2, tile: 't8x128', chip: 'v5e' },
      tiny4x64: { d0: 4, d1: 64, dtype: 2, tile: 't8x128', chip: 'v5e' },
      vocab: { d0: 4, d1: 1025, dtype: 2, tile: 't8x128', chip: 'v5e' },
      aligned: { d0: 1024, d1: 8192, dtype: 2, tile: 't8x128', chip: 'v5e' },
    };

    function setActiveBtn(key) {
      btns.forEach(b => {
        const on = b.dataset.preset === key;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }

    function render() {
      const d0 = Math.max(1, parseInt(elD0.value, 10) || 1);
      const d1 = Math.max(1, parseInt(elD1.value, 10) || 1);
      const bpe = parseInt(elDtype.value, 10) || 2;
      const tileKey = elTile.value in TILES ? elTile.value : 't8x128';
      const tile = TILES[tileKey];
      const chipKey = elChip.value in HW ? elChip.value : 'v5e';
      const chip = HW[chipKey];

      outD0.textContent = String(d0);
      outD1.textContent = String(d1);

      const p0 = Math.ceil(d0 / tile.t0) * tile.t0;
      const p1 = Math.ceil(d1 / tile.t1) * tile.t1;
      const logElems = d0 * d1;
      const padElems = p0 * p1;
      const expansion = padElems / logElems;
      const wastePct = 100.0 * (1.0 - logElems / padElems);
      const logBytes = logElems * bpe;
      const padBytes = padElems * bpe;
      const retileTraffic = 2 * padBytes;
      const retileUs = (retileTraffic / chip.hbm_bw) * 1e6;
      const dtypeName = bpe === 4 ? 'f32' : bpe === 2 ? 'bf16' : 'int8';
      const tileStr = (tileKey === 't2x2' || bpe !== 2) ? `T(${tile.t0},${tile.t1})` : tile.label;

      clear(svg);
      const defs = svgEl('defs');
      const pat = svgEl('pattern', {
        id: 'ch09-pad-hatch', width: 8, height: 8, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)',
      });
      pat.appendChild(svgEl('rect', { width: 8, height: 8, fill: COL.comm, 'fill-opacity': 0.14 }));
      pat.appendChild(svgEl('line', { x1: 0, y1: 0, x2: 0, y2: 8, stroke: COL.comm, 'stroke-width': 2, 'stroke-opacity': 0.55 }));
      defs.appendChild(pat);
      svg.appendChild(defs);

      // Left panel: Visual Tiling Map
      svg.appendChild(svgEl('rect', {
        x: 12, y: 12, width: 432, height: 276, rx: 8,
        fill: COL.panel, stroke: COL.grid, 'stroke-width': 1.4,
      }));
      svg.appendChild(svgEl('text', {
        x: 228, y: 34, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle',
      }, `${dtypeName}[${d0}, ${d1}]{1,0:${tileStr}} -> Padded [${p0}, ${p1}]`));

      const boxX = 48, boxY = 54, boxW = 368, boxH = 192;
      if (p0 <= 12 && p1 <= 16) {
        // Exact cell-by-cell tiled grid
        const cw = Math.min(44, Math.floor(boxW / p1));
        const ch = Math.min(44, Math.floor(boxH / p0));
        const gx = boxX + (boxW - cw * p1) / 2;
        const gy = boxY + (boxH - ch * p0) / 2;
        const qCols = [COL.act, COL.ici, COL.comp, COL.axisZ, COL.axisY, COL.weight];

        // Compute linear offsets for small grids
        const i0 = (tile.inner && bpe === 2) ? tile.inner[0] : 1;
        const i1 = (tile.inner && bpe === 2) ? tile.inner[1] : 1;
        const offs = Array.from({ length: p0 }, () => Array(p1).fill(0));
        let addr = 0;
        for (let tr = 0; tr < p0; tr += tile.t0) {
          for (let tc = 0; tc < p1; tc += tile.t1) {
            for (let ir = 0; ir < tile.t0; ir += i0) {
              for (let ic = 0; ic < tile.t1; ic += i1) {
                for (let rr = 0; rr < i0; rr++) {
                  for (let cc = 0; cc < i1; cc++) {
                    if (tr + ir + rr < p0 && tc + ic + cc < p1) {
                      offs[tr + ir + rr][tc + ic + cc] = addr++;
                    }
                  }
                }
              }
            }
          }
        }

        for (let r = 0; r < p0; r++) {
          for (let c = 0; c < p1; c++) {
            const isPad = r >= d0 || c >= d1;
            const tIdx = (Math.floor(r / tile.t0) * Math.ceil(p1 / tile.t1) + Math.floor(c / tile.t1)) % qCols.length;
            const col = qCols[tIdx];
            const rx = gx + c * cw, ry = gy + r * ch;
            svg.appendChild(svgEl('rect', {
              x: rx + 1.5, y: ry + 1.5, width: cw - 3, height: ch - 3, rx: 3,
              fill: isPad ? 'url(#ch09-pad-hatch)' : col,
              'fill-opacity': isPad ? 1 : 0.28,
              stroke: isPad ? COL.comm : col, 'stroke-width': 1.2,
            }));
            if (cw >= 24 && ch >= 20) {
              const lbl = isPad ? 'pad' : (tileKey === 't2x4' && bpe === 2 ? String(offs[r][c]) : `${r},${c}`);
              svg.appendChild(svgEl('text', {
                x: rx + cw / 2, y: ry + ch / 2 + 4,
                fill: isPad ? COL.comm : COL.text, 'font-size': cw >= 32 ? 11 : 9.5,
                'font-family': 'var(--mono)', 'text-anchor': 'middle',
              }, lbl));
            }
          }
        }
        // Inner (2,1) red word boxes for T(2,4)(2,1) bf16
        if (tileKey === 't2x4' && bpe === 2) {
          for (let br = 0; br < p0; br += 2) {
            for (let c = 0; c < p1; c++) {
              svg.appendChild(svgEl('rect', {
                x: gx + c * cw + 2.5, y: gy + br * ch + 2.5, width: cw - 5, height: 2 * ch - 5, rx: 4,
                fill: 'none', stroke: COL.comm, 'stroke-width': 1.8,
              }));
            }
          }
        }
        // Outer tile dividers
        for (let tr = 0; tr < p0; tr += tile.t0) {
          for (let tc = 0; tc < p1; tc += tile.t1) {
            svg.appendChild(svgEl('rect', {
              x: gx + tc * cw, y: gy + tr * ch, width: tile.t1 * cw, height: tile.t0 * ch,
              fill: 'none', stroke: COL.text, 'stroke-width': 1.8,
            }));
          }
        }
      } else {
        // Proportional tile footprint diagram for large TPU tensors
        const liveW = Math.max(12, (d1 / p1) * boxW);
        const liveH = Math.max(12, (d0 / p0) * boxH);
        // Full padded rectangle (hatched red padding background)
        svg.appendChild(svgEl('rect', {
          x: boxX, y: boxY, width: boxW, height: boxH, rx: 4,
          fill: 'url(#ch09-pad-hatch)', stroke: COL.comm, 'stroke-width': 1.8,
        }));
        // Opaque dark backdrop under Live region so red padding hatch never bleeds through
        svg.appendChild(svgEl('rect', {
          x: boxX, y: boxY, width: liveW, height: liveH, rx: 3,
          fill: COL.panel, stroke: 'none',
        }));
        // Live logical tensor area
        svg.appendChild(svgEl('rect', {
          x: boxX, y: boxY, width: liveW, height: liveH, rx: 3,
          fill: COL.comp, 'fill-opacity': 0.36, stroke: COL.comp, 'stroke-width': 2.0,
        }));
        svg.appendChild(svgEl('text', {
          x: boxX + liveW / 2, y: boxY + liveH / 2 + 4,
          fill: COL.text, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle',
        }, liveW > 74 && liveH > 26 ? `Live (${d0}x${d1})` : 'Live'));
        if (wastePct > 0.5) {
          const padLblX = (boxW - liveW) > 95 ? boxX + liveW + (boxW - liveW) / 2 : boxX + boxW / 2;
          const padLblY = (boxW - liveW) > 95 ? boxY + boxH / 2 + 4 : boxY + liveH + (boxH - liveH) / 2 + 4;
          svg.appendChild(svgEl('text', {
            x: padLblX, y: padLblY, fill: COL.comm, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle',
          }, `Padding (${wastePct.toFixed(1)}%)`));
        }
        // Dimension annotations
        const n1 = Math.ceil(d1 / tile.t1);
        svg.appendChild(svgEl('text', {
          x: boxX + boxW / 2, y: boxY + boxH + 18, fill: COL.muted, 'font-size': 11, 'font-family': 'var(--mono)', 'text-anchor': 'middle',
        }, `minor dim1: ${d1} -> ${p1} (${n1} ${n1 === 1 ? 'tile' : 'tiles'} of ${tile.t1})`));
      }

      const nTiles0 = Math.ceil(d0 / tile.t0), nTiles1 = Math.ceil(d1 / tile.t1), nTilesTot = nTiles0 * nTiles1;
      svg.appendChild(svgEl('text', {
        x: 228, y: 276, fill: COL.axisY, 'font-size': 11.5, 'text-anchor': 'middle',
      }, `Tiles: ${nTiles0} x ${nTiles1} = ${nTilesTot} outer ${tile.t0}x${tile.t1} ${nTilesTot === 1 ? 'tile' : 'tiles'}`));

      // Right panel: HBM Footprint & Retile Copy Cost Bars
      svg.appendChild(svgEl('rect', {
        x: 458, y: 12, width: 390, height: 276, rx: 8,
        fill: COL.panel, stroke: COL.grid, 'stroke-width': 1.4,
      }));
      svg.appendChild(svgEl('text', {
        x: 653, y: 34, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle',
      }, 'HBM Footprint & Retiling Copy Overhead'));

      const barX = 480, barMaxW = 344;
      const logFrac = logBytes / padBytes;
      // Logical bar
      svg.appendChild(svgEl('text', { x: barX, y: 66, fill: COL.comp, 'font-size': 12, 'font-weight': 600 }, `Logical Payload: ${fmtBytes(logBytes)}`));
      svg.appendChild(svgEl('rect', { x: barX, y: 74, width: barMaxW, height: 24, rx: 4, fill: '#191d28' }));
      svg.appendChild(svgEl('rect', {
        x: barX, y: 74, width: Math.max(4, barMaxW * logFrac), height: 24, rx: 4,
        fill: COL.comp, 'fill-opacity': 0.55, stroke: COL.comp, 'stroke-width': 1.5,
      }));

      // Padded bar (live + padding split)
      const expColor = expansion > 2 ? COL.comm : expansion > 1.05 ? COL.axisY : COL.comp;
      svg.appendChild(svgEl('text', { x: barX, y: 126, fill: expColor, 'font-size': 12, 'font-weight': 600 },
        `Tiled HBM Footprint: ${fmtBytes(padBytes)} (${expansion.toFixed(2)}x)`));
      svg.appendChild(svgEl('rect', {
        x: barX, y: 134, width: Math.max(4, barMaxW * logFrac), height: 24, rx: 3,
        fill: COL.comp, 'fill-opacity': 0.45, stroke: COL.comp, 'stroke-width': 1.4,
      }));
      if (barMaxW * (1 - logFrac) > 1.5) {
        svg.appendChild(svgEl('rect', {
          x: barX + barMaxW * logFrac, y: 134, width: barMaxW * (1 - logFrac), height: 24, rx: 3,
          fill: 'url(#ch09-pad-hatch)', stroke: COL.comm, 'stroke-width': 1.4,
        }));
      }

      // Scorecard rows
      const rows = [
        ['Padding expansion', `${expansion.toFixed(3)}x (${wastePct.toFixed(1)}% wasted)`, expColor],
        ['Wasted HBM per tensor', fmtBytes(padBytes - logBytes), wastePct > 0.1 ? COL.comm : COL.comp],
        ['Retile copy traffic (R+W)', fmtBytes(retileTraffic), COL.act],
        [`Retile copy time (${chip.name})`, fmtTimeUs(retileUs), COL.axisY],
      ];
      rows.forEach((rw, idx) => {
        const yy = 190 + idx * 24;
        svg.appendChild(svgEl('text', { x: barX, y: yy, fill: COL.muted, 'font-size': 11.5 }, rw[0]));
        svg.appendChild(svgEl('text', {
          x: barX + barMaxW, y: yy, fill: rw[2], 'font-size': 11.5, 'font-family': 'var(--mono)', 'text-anchor': 'end', 'font-weight': 600,
        }, rw[1]));
      });

      const advice = wastePct < 0.1
        ? 'Both minor dimensions divide the tile cleanly: 0% padding waste.'
        : `Padding inflates HBM usage by ${expansion.toFixed(2)}x (${wastePct.toFixed(1)}% dead slots). Align minor dims to multiples of (${tile.t0}, ${tile.t1}) to eliminate padding.`;
      readout.innerHTML = `<p><b>${dtypeName}[${d0}, ${d1}]{1,0:${tileStr}}</b> pads to <code>[${p0}, ${p1}]</code> (${fmtBytes(logBytes)} logical &rarr; ${fmtBytes(padBytes)} stored). ${advice} An XLA retiling <code>copy</code> on ${chip.name} streams ${fmtBytes(retileTraffic)} in <b>${fmtTimeUs(retileUs)}</b>.</p>`;
    }

    btns.forEach(b => {
      b.addEventListener('click', () => {
        const p = PRESETS[b.dataset.preset];
        if (!p) return;
        elD0.value = p.d0;
        elD1.value = p.d1;
        elDtype.value = p.dtype;
        elTile.value = p.tile;
        elChip.value = p.chip;
        setActiveBtn(b.dataset.preset);
        render();
      });
    });

    [elD0, elD1, elDtype, elTile, elChip].forEach(ctrl => {
      ctrl.addEventListener('input', () => { setActiveBtn(''); render(); });
      ctrl.addEventListener('change', () => { setActiveBtn(''); render(); });
    });

    setActiveBtn('moe3x50');
    render();
  })();

  /* ==================================================================
   * WIDGET 2: Interactive TPU Trace Roofline & Memory Profile Analyzer
   * ================================================================== */
  (function initProfileAnalyzer() {
    const host = document.getElementById('w-profile-analyzer');
    if (!host) return;
    const svg = host.querySelector('svg');
    const readout = host.querySelector('.readout');
    const btns = Array.from(host.querySelectorAll('.btn-row button'));

    const elChip = host.querySelector('#p-chip');
    const elB = host.querySelector('#p-b');
    const elT = host.querySelector('#p-t');
    const elD = host.querySelector('#p-d');
    const elF = host.querySelector('#p-f');
    const elDP = host.querySelector('#p-dp');
    const elMP = host.querySelector('#p-mp');
    const elL = host.querySelector('#p-l');
    const elFrag = host.querySelector('#p-frag');
    const elRemat = host.querySelector('#p-remat');

    const outB = host.querySelector('#p-b-out');
    const outT = host.querySelector('#p-t-out');
    const outL = host.querySelector('#p-l-out');
    const outFrag = host.querySelector('#p-frag-out');

    const PRESETS = {
      ffw_v2: { chip: 'v2_core', b: 32, t: 1024, d: 8192, f: 32768, dp: 4, mp: 2, l: 6, frag: 2, remat: false },
      q32_v2: { chip: 'v2_core', b: 32, t: 1024, d: 8192, f: 8192, dp: 4, mp: 2, l: 6, frag: 2, remat: false },
      qshot_v2: { chip: 'v2_core', b: 32, t: 1024, d: 8192, f: 4096, dp: 4, mp: 2, l: 6, frag: 2, remat: false },
      decode: { chip: 'v2_core', b: 1, t: 1, d: 8192, f: 8192, dp: 1, mp: 2, l: 6, frag: 5, remat: false },
      oom28: { chip: 'v5e', b: 32, t: 1024, d: 4096, f: 16384, dp: 4, mp: 1, l: 28, frag: 12, remat: false },
      remat28: { chip: 'v5e', b: 32, t: 1024, d: 4096, f: 16384, dp: 4, mp: 1, l: 28, frag: 12, remat: true },
    };

    function setActiveBtn(key) {
      btns.forEach(b => {
        const on = b.dataset.preset === key;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }

    function render() {
      const chipKey = elChip.value in HW ? elChip.value : 'v2_core';
      const chip = HW[chipKey];
      const B = Math.max(1, parseInt(elB.value, 10) || 1);
      const T = Math.max(1, parseInt(elT.value, 10) || 1);
      const Dm = parseInt(elD.value, 10) || 4096;
      const Fm = parseInt(elF.value, 10) || 16384;
      const DP = Math.max(1, parseInt(elDP.value, 10) || 1);
      const MP = Math.max(1, parseInt(elMP.value, 10) || 1);
      const L = Math.max(1, parseInt(elL.value, 10) || 12);
      const fragPct = Math.max(0, Math.min(40, parseInt(elFrag.value, 10) || 0));
      const remat = elRemat.checked;

      outB.textContent = String(B);
      outT.textContent = String(T);
      outL.textContent = String(L);
      outFrag.textContent = `${fragPct}%`;

      // Per-chip matmul roofline (bf16)
      const bLoc = Math.max(1, B / DP);
      const fLoc = Math.max(128, Fm / MP);
      const flopsCore = 2 * bLoc * T * Dm * fLoc;
      const hbmBytesCore = 2 * (bLoc * T * Dm + Dm * fLoc + bLoc * T * fLoc);
      const intensity = flopsCore / hbmBytesCore;
      const iCrit = chip.flops / chip.hbm_bw;
      const tMathMs = (flopsCore / chip.flops) * 1e3;
      const tHbmMs = (hbmBytesCore / chip.hbm_bw) * 1e3;
      const tOpMs = Math.max(tMathMs, tHbmMs);

      // MP ReduceScatter time (Ch 3 bidirectional ring: V / W_bidi at MP=2, ((MP-1)/MP)*V / W_bidi for ring MP>2)
      const rsVolBytes = MP > 1 ? 2 * bLoc * T * Dm : 0;
      const rsMs = MP === 2
        ? (rsVolBytes / chip.ici_bidi) * 1e3
        : (MP > 2 ? (((MP - 1) / MP) * rsVolBytes / chip.ici_bidi) * 1e3 : 0);
      const totExposedMs = tOpMs + rsMs;
      const mfuEst = 100.0 * (tMathMs / totExposedMs);
      const regime = tHbmMs > tMathMs ? 'HBM-bound' : (rsMs > 0.25 * tMathMs ? 'ICI-exposed' : 'Compute-bound');
      const regCol = regime === 'Compute-bound' ? COL.comp : (regime === 'ICI-exposed' ? COL.ici : COL.comm);

      // Memory Profile calculation (matching Ch 9.2.5 / SC 9.3: 512 MiB = 0.50 GiB backward gradient workspace)
      const hbmCap = chip.hbm_gib;
      const stackGib = Math.min(1.70, hbmCap * 0.12);
      const staticHeapGib = chipKey === 'v5e' ? 5.80 : (chipKey === 'v2_core' ? 2.60 : 18.0);
      const baselineGib = stackGib + staticHeapGib;
      const bufGib = (2 * bLoc * T * Dm) / (1024 ** 3);
      const actGib = remat ? (L * bufGib + 4 * bufGib) : (L * 4 * bufGib);
      const wsGib = 0.50;
      const liveDynGib = actGib + wsGib;
      const resDynGib = liveDynGib / (1.0 - fragPct / 100.0);
      const peakGib = baselineGib + resDynGib;
      const oom = peakGib > hbmCap;

      clear(svg);

      // LEFT PANEL: Mini Trace Viewer Roofline Gantt
      svg.appendChild(svgEl('rect', {
        x: 12, y: 12, width: 410, height: 296, rx: 8,
        fill: COL.panel, stroke: COL.grid, 'stroke-width': 1.4,
      }));
      svg.appendChild(svgEl('text', {
        x: 217, y: 34, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle',
      }, `Trace Viewer Roofline (${chip.name})`));

      // Regime badge
      svg.appendChild(svgEl('rect', {
        x: 30, y: 46, width: 146, height: 24, rx: 4,
        fill: regCol, 'fill-opacity': 0.20, stroke: regCol, 'stroke-width': 1.4,
      }));
      svg.appendChild(svgEl('text', {
        x: 103, y: 62, fill: regCol, 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'middle',
      }, regime));
      svg.appendChild(svgEl('text', {
        x: 404, y: 62, fill: COL.axisY, 'font-size': 11.5, 'font-family': 'var(--mono)', 'text-anchor': 'end', 'font-weight': 600,
      }, `Est. MFU: ${mfuEst.toFixed(1)}%`));

      // Horizontal timeline bars (T_math, T_HBM, T_RS)
      const maxBarMs = Math.max(tMathMs, tHbmMs, rsMs, 1e-6);
      const gx = 104, gw = 294;
      const bars = [
        { base: 'T', sub: 'math', val: tMathMs, col: COL.comp },
        { base: 'T', sub: 'HBM', val: tHbmMs, col: COL.act },
        { base: 'T', sub: 'RS', val: rsMs, col: COL.ici },
      ];
      bars.forEach((b, i) => {
        const by = 92 + i * 38;
        addSubLabel(svg, gx - 10, by + 16, b.base, b.sub, {
          fill: b.col, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'end',
        });
        svg.appendChild(svgEl('rect', { x: gx, y: by, width: gw, height: 24, rx: 4, fill: '#191d28' }));
        const bw = b.val > 0 ? Math.max(4, (b.val / maxBarMs) * gw) : 0;
        if (bw > 0) {
          svg.appendChild(svgEl('rect', {
            x: gx, y: by, width: bw, height: 24, rx: 4,
            fill: b.col, 'fill-opacity': 0.42, stroke: b.col, 'stroke-width': 1.5,
          }));
        }
        const lbl = b.val === 0 ? '0 ms (MP=1)' : fmtTimeUs(b.val * 1e3);
        svg.appendChild(svgEl('text', {
          x: gx + gw - 6, y: by + 16, fill: COL.text, 'font-size': 11, 'font-family': 'var(--mono)', 'text-anchor': 'end',
        }, lbl));
      });

      // Roofline metrics table inside left panel
      const lRows = [
        ['Local matmul shape', `[${bLoc.toFixed(0)},${T},${Dm}] x [${Dm},${fLoc.toFixed(0)}]`, COL.text],
        ['Arithmetic intensity I', `${intensity.toFixed(1)} FLOPs/B (ridge ${iCrit.toFixed(0)})`, regCol],
        ['Exposed step lower bound', fmtTimeUs(totExposedMs * 1e3), COL.axisY],
      ];
      lRows.forEach((rw, idx) => {
        const yy = 228 + idx * 24;
        svg.appendChild(svgEl('text', { x: 30, y: yy, fill: COL.muted, 'font-size': 11.5 }, rw[0]));
        svg.appendChild(svgEl('text', {
          x: 404, y: yy, fill: rw[2], 'font-size': 11.2, 'font-family': 'var(--mono)', 'text-anchor': 'end', 'font-weight': 600,
        }, rw[1]));
      });

      // RIGHT PANEL: Memory Profile Stacked Timeline
      svg.appendChild(svgEl('rect', {
        x: 438, y: 12, width: 410, height: 296, rx: 8,
        fill: COL.panel, stroke: oom ? COL.comm : COL.grid, 'stroke-width': oom ? 2.0 : 1.4,
      }));
      svg.appendChild(svgEl('text', {
        x: 643, y: 34, fill: oom ? COL.comm : COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle',
      }, oom ? `Memory Profile: OOM (${peakGib.toFixed(2)} > ${hbmCap} GiB)` : `Memory Profile (${peakGib.toFixed(2)} / ${hbmCap} GiB)`));

      // Plot area inside right panel
      const px = 492, py = 54, pw = 336, ph = 166;
      const yMax = Math.max(hbmCap * 1.15, peakGib * 1.12);
      const Y = v => py + ph - (Math.min(v, yMax) / yMax) * ph;
      const X = u => px + u * pw;

      // Grid & ticks
      [0, 0.25, 0.5, 0.75, 1.0].forEach(f => {
        const gv = hbmCap * f;
        svg.appendChild(svgEl('line', { x1: px, y1: Y(gv), x2: px + pw, y2: Y(gv), stroke: '#1f2433', 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', {
          x: px - 6, y: Y(gv) + 4, fill: COL.muted, 'font-size': 10, 'font-family': 'var(--mono)', 'text-anchor': 'end',
        }, `${gv.toFixed(0)}G`));
      });

      // 11-point timeline curve (0..10: forward climb 0..5, backward unwind 5..10)
      const prof = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.85, 0.65, 0.42, 0.2, 0];
      const polyBand = (arrBot, arrTop, fillCol, op) => {
        const pts = [];
        for (let i = 0; i < prof.length; i++) pts.push(`${X(i / 10).toFixed(1)},${Y(arrTop[i]).toFixed(1)}`);
        for (let i = prof.length - 1; i >= 0; i--) pts.push(`${X(i / 10).toFixed(1)},${Y(arrBot[i]).toFixed(1)}`);
        svg.appendChild(svgEl('polygon', { points: pts.join(' '), fill: fillCol, 'fill-opacity': op }));
      };

      const zArr = prof.map(() => 0);
      const stArr = prof.map(() => stackGib);
      const bsArr = prof.map(() => baselineGib);
      const lvArr = prof.map(f => baselineGib + f * liveDynGib);
      const rsArr = prof.map(f => baselineGib + f * resDynGib);
      const capArr = prof.map(() => hbmCap);

      // Free HBM band (where reserved < cap)
      polyBand(rsArr.map(v => Math.min(hbmCap, v)), capArr, COL.comp, 0.14);
      polyBand(zArr, stArr, COL.opt, 0.36);
      polyBand(stArr, bsArr, COL.axisY, 0.30);
      polyBand(bsArr, lvArr, COL.act, 0.34);
      if (fragPct > 0) polyBand(lvArr, rsArr, COL.comm, 0.34);

      // Dashed HBM ceiling
      svg.appendChild(svgEl('line', {
        x1: px, y1: Y(hbmCap), x2: px + pw, y2: Y(hbmCap),
        stroke: COL.comm, 'stroke-width': 2, 'stroke-dasharray': '5,4',
      }));
      // Peak dot
      svg.appendChild(svgEl('circle', {
        cx: X(0.5), cy: Y(peakGib), r: 4.5, fill: oom ? COL.comm : COL.hi,
      }));

      // Bottom summary rows in right panel
      const mRows = [
        ['Static baseline (stack + heap)', `${baselineGib.toFixed(2)} GiB`, COL.axisY],
        [`Dynamic live (${remat ? 'checkpoint' : 'full acts'})`, `${liveDynGib.toFixed(2)} GiB (${fragPct}% frag -> ${resDynGib.toFixed(2)})`, COL.act],
        ['Peak headroom vs HBM wall', oom ? `OOM by +${(peakGib - hbmCap).toFixed(2)} GiB` : `+${(hbmCap - peakGib).toFixed(2)} GiB free`, oom ? COL.comm : COL.comp],
      ];
      mRows.forEach((rw, idx) => {
        const yy = 244 + idx * 22;
        svg.appendChild(svgEl('text', { x: 454, y: yy, fill: COL.muted, 'font-size': 11.2 }, rw[0]));
        svg.appendChild(svgEl('text', {
          x: 832, y: yy, fill: rw[2], 'font-size': 11, 'font-family': 'var(--mono)', 'text-anchor': 'end', 'font-weight': 600,
        }, rw[1]));
      });

      const memNote = oom
        ? `Peak reserved HBM (${peakGib.toFixed(2)} GiB) exceeds ${chip.name}'s ${hbmCap} GiB ceiling; enable <code>jax.checkpoint</code> or increase DP sharding.`
        : `Peak reserved HBM (${peakGib.toFixed(2)} GiB) fits inside ${hbmCap} GiB with ${(hbmCap - peakGib).toFixed(2)} GiB headroom.`;
      readout.innerHTML = `<p><b>${regime}</b> on ${chip.name}: <i>I</i> = <b>${intensity.toFixed(1)}</b> FLOPs/B (ridge ${iCrit.toFixed(0)}), <i>T</i><sub>math</sub> = <b>${fmtTimeUs(tMathMs * 1e3)}</b>, <i>T</i><sub>HBM</sub> = <b>${fmtTimeUs(tHbmMs * 1e3)}</b>, <i>T</i><sub>RS</sub> = <b>${fmtTimeUs(rsMs * 1e3)}</b>. ${memNote}</p>`;
    }

    btns.forEach(b => {
      b.addEventListener('click', () => {
        const p = PRESETS[b.dataset.preset];
        if (!p) return;
        elChip.value = p.chip;
        elB.value = p.b;
        elT.value = p.t;
        elD.value = p.d;
        elF.value = p.f;
        elDP.value = p.dp;
        elMP.value = p.mp;
        elL.value = p.l;
        elFrag.value = p.frag;
        elRemat.checked = p.remat;
        setActiveBtn(b.dataset.preset);
        render();
      });
    });

    [elChip, elB, elT, elD, elF, elDP, elMP, elL, elFrag, elRemat].forEach(ctrl => {
      ctrl.addEventListener('input', () => { setActiveBtn(''); render(); });
      ctrl.addEventListener('change', () => { setActiveBtn(''); render(); });
    });

    setActiveBtn('ffw_v2');
    render();
  })();
})();
