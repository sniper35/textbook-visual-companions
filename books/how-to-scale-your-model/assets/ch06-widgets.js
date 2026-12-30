/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 6.
 * Reads verified LLaMA 3-70B and TPU v5p constants from window.CH06 (assets/ch06-data.js).
 */
(function () {
  'use strict';
  const D = window.CH06 || {};
  const HW = D.hardware || {
    pod_chips: 8960,
    hbm_bytes: 96e9,
    hbm_bw: 2.8e12,
    bf16_flops: 4.59e14,
    ici_bidi: 1.8e11,
  };
  const CFG = {
    L: 80, D: 8192, F: 28672, N: 64, K: 8, H: 128, V: 128256,
    dense_params: 70552387584,
    total_params: 70553706496,
    nom_params: 70e9,
  };
  const ALPHA = HW.bf16_flops / HW.ici_bidi; // 2550.0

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

  function svgSubText(attrs, base, sub, tail) {
    const el = svgEl('text', attrs);
    el.appendChild(document.createTextNode(base));
    const ts = svgEl('tspan', { dy: 3, 'font-size': '0.78em' }, sub);
    el.appendChild(ts);
    if (tail) {
      el.appendChild(svgEl('tspan', { dy: -3 }, tail));
    }
    return el;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function evalConfig(nChips, batchMi, tpY, ppZ, ckpts, zeroStage, overlapAxes, nomMfu) {
    const N = Math.max(1, Math.round(nChips));
    const B = Math.max(1, Math.round(batchMi * 1024 * 1024));
    // Clamp tpY and ppZ so tpY * ppZ <= N cleanly.
    const Z = Math.max(1, Math.min(ppZ, N));
    const remAfterZ = Math.max(1, Math.floor(N / Z));
    const Y = Math.max(1, Math.min(tpY, remAfterZ));
    const X = Math.max(1, Math.floor(N / (Y * Z)));
    const usedChips = X * Y * Z;

    const mX = Y === 1 ? 3 : 2;
    const mY = 1;
    const microbatches = 16;
    const effMb = Z > 1 ? microbatches : 1;
    const tokPerFsdp = B / X;
    const tokPerChipMb = tokPerFsdp / effMb;
    // Under ZeRO-3 + PP (Z > 1), weights must be AllGathered on every microbatch (M x traffic).
    const fsdpDenom = (zeroStage === 3 && Z > 1) ? tokPerChipMb : tokPerFsdp;
    const ratioFsdp = X === 1 ? 0 : (ALPHA / mX) / Math.max(fsdpDenom, 1e-9);
    const ratioTp = Y === 1 ? 0 : (Y * ALPHA) / (mY * CFG.F);
    const iciRatio = overlapAxes ? Math.max(ratioFsdp, ratioTp) : (ratioFsdp + ratioTp);

    const iHbm = HW.bf16_flops / HW.hbm_bw;
    const ratioHbmMb = iHbm / Math.max(tokPerChipMb, 1e-9);
    const effRatio = Math.max(iciRatio, ratioHbmMb);

    const bubbleFrac = Z === 1 ? 0 : (Z - 1) / (microbatches + Z - 1);
    const slowdown = Math.max(1.0, effRatio);
    const effMfu = nomMfu * (1.0 - bubbleFrac) / slowdown;

    const paramBytes = 2.0 * CFG.total_params;
    const optBytes = 8.0 * CFG.total_params;
    const ckptBytes = 2.0 * CFG.D * B * ckpts * CFG.L;

    const wDenom = zeroStage === 3 ? (Z * Y * X) : (Z * Y);
    const oDenom = Z * Y * X;
    const wGb = paramBytes / wDenom / 1e9;
    const gGb = (zeroStage === 3 ? 0 : paramBytes / wDenom) / 1e9;
    const oGb = optBytes / oDenom / 1e9;
    const actScale = Z > 1 ? Math.min(microbatches, Z) / microbatches : 1.0;
    const aGb = (ckptBytes / (X * Y * Z)) * actScale / 1e9;
    const totGb = wGb + gGb + oGb + aGb;
    const oom = totGb > 96.0;

    const totalFlops = 6.0 * CFG.nom_params * 15e12;
    const days = totalFlops / (usedChips * HW.bf16_flops * effMfu) / 86400.0;
    const stepMathMs = (6.0 * CFG.nom_params * B) / (usedChips * HW.bf16_flops) * 1e3;
    const stepRealMs = (6.0 * CFG.nom_params * B) / (usedChips * HW.bf16_flops * effMfu) * 1e3;

    return {
      N, usedChips, X, Y, Z, B, mX,
      tokPerChip: B / usedChips, tokPerChipMb,
      ratioFsdp, ratioTp, iciRatio, ratioHbmMb, effRatio, bubbleFrac, effMfu,
      computeBound: effRatio <= 1.0,
      wGb, gGb, oGb, aGb, totGb, oom, days, stepMathMs, stepRealMs,
    };
  }

  // =========================================================================
  // Widget 1: LLaMA 3-70B TPU v5p Sharding & HBM Budget Explorer
  // =========================================================================
  function initShardingHbmWidget() {
    const root = document.getElementById('w-sharding-hbm');
    if (!root) return;

    const selChips = root.querySelector('#w1-chips');
    const selBatch = root.querySelector('#w1-batch');
    const selTp = root.querySelector('#w1-tp');
    const selPp = root.querySelector('#w1-pp');
    const selCkpts = root.querySelector('#w1-ckpts');
    const selZero = root.querySelector('#w1-zero');
    const chkOvl = root.querySelector('#w1-ovl');
    const presets = root.querySelectorAll('[data-w1-preset]');
    const svg = root.querySelector('#w1-svg');
    const readout = root.querySelector('#w1-readout');

    const presetMap = {
      pod_mixed: { chips: 8960, batch: 4, tp: 4, pp: 1, ckpts: 4, zero: 3, ovl: false },
      pod_fsdp: { chips: 8960, batch: 4, tp: 1, pp: 1, ckpts: 4, zero: 3, ovl: false },
      slice_8192: { chips: 8192, batch: 4, tp: 4, pp: 1, ckpts: 4, zero: 3, ovl: false },
      slice_256: { chips: 256, batch: 4, tp: 1, pp: 1, ckpts: 4, zero: 3, ovl: false },
      single_oom: { chips: 1, batch: 4, tp: 1, pp: 1, ckpts: 4, zero: 3, ovl: false },
    };

    function applyPreset(key) {
      const p = presetMap[key];
      if (!p) return;
      selChips.value = String(p.chips);
      selBatch.value = String(p.batch);
      selTp.value = String(p.tp);
      selPp.value = String(p.pp);
      selCkpts.value = String(p.ckpts);
      selZero.value = String(p.zero);
      chkOvl.checked = p.ovl;
      presets.forEach(b => {
        const active = b.dataset.w1Preset === key;
        b.classList.toggle('on', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      render();
    }

    function render() {
      const r = evalConfig(
        Number(selChips.value),
        Number(selBatch.value),
        Number(selTp.value),
        Number(selPp.value),
        Number(selCkpts.value),
        Number(selZero.value),
        chkOvl.checked,
        0.40
      );

      clear(svg);
      // Background panels
      svg.appendChild(svgEl('rect', { x: 10, y: 10, width: 398, height: 292, rx: 10, fill: COL.panel, stroke: '#272d3d' }));
      svg.appendChild(svgEl('rect', { x: 422, y: 10, width: 408, height: 292, rx: 10, fill: COL.panel, stroke: '#272d3d' }));

      svg.appendChild(svgEl('text', { x: 209, y: 34, fill: COL.text, 'font-size': 13.5, 'font-weight': 600, 'text-anchor': 'middle' },
        `Per-Chip HBM Budget vs 96 GB Wall (${r.usedChips.toLocaleString()} chips)`));
      svg.appendChild(svgEl('text', { x: 626, y: 34, fill: COL.text, 'font-size': 13.5, 'font-weight': 600, 'text-anchor': 'middle' },
        `ICI Roofline & Effective MFU (X=${r.X}, Y=${r.Y}, Z=${r.Z})`));

      // --- Left Panel: Stacked HBM bar vs 96 GB ---
      const bx = 30, by = 64, bw = 358, bh = 38;
      const scaleMax = Math.max(96.0, r.totGb * 1.12);
      const px = gb => (gb / scaleMax) * bw;

      svg.appendChild(svgEl('rect', { x: bx, y: by, width: bw, height: bh, rx: 5, fill: '#191e2b', stroke: '#333b50' }));
      let curX = bx;
      const segs = [
        { name: 'Weights', gb: r.wGb, col: COL.weight },
        { name: 'Grads', gb: r.gGb, col: COL.ici },
        { name: 'Adam m,v', gb: r.oGb, col: COL.opt },
        { name: 'Checkpoints', gb: r.aGb, col: COL.act },
      ];
      segs.forEach(sg => {
        const w = px(sg.gb);
        if (w > 0.5) {
          svg.appendChild(svgEl('rect', { x: curX, y: by + 1, width: Math.min(w, bx + bw - curX), height: bh - 2, fill: sg.col, opacity: 0.72 }));
          curX += w;
        }
      });

      // 96 GB vertical wall line
      const wallX = bx + px(96.0);
      svg.appendChild(svgEl('line', { x1: wallX, y1: by - 8, x2: wallX, y2: by + bh + 10, stroke: COL.comm, 'stroke-width': 2, 'stroke-dasharray': '4,3' }));
      svg.appendChild(svgEl('text', { x: Math.min(wallX, bx + bw - 28), y: by - 12, fill: COL.comm, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' }, '96 GB wall'));

      // Status pill
      const statusCol = r.oom ? COL.comm : COL.comp;
      const statusTxt = r.oom
        ? `Exceeds HBM: ${r.totGb >= 1000 ? (r.totGb / 1000).toFixed(2) + ' TB' : r.totGb.toFixed(1) + ' GB'} / 96 GB (OOM)`
        : `Fits in HBM: ${r.totGb.toFixed(2)} GB / 96 GB (${(r.totGb / 96 * 100).toFixed(1)}%)`;
      svg.appendChild(svgEl('rect', { x: 30, y: 120, width: 358, height: 28, rx: 5, fill: statusCol, opacity: 0.16, stroke: statusCol }));
      svg.appendChild(svgEl('text', { x: 209, y: 138, fill: statusCol, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'middle' }, statusTxt));

      // Component breakdown rows
      segs.forEach((sg, idx) => {
        const ry = 172 + idx * 28;
        svg.appendChild(svgEl('rect', { x: 34, y: ry - 10, width: 12, height: 12, rx: 2, fill: sg.col, opacity: 0.85 }));
        svg.appendChild(svgEl('text', { x: 54, y: ry, fill: COL.muted, 'font-size': 12 }, sg.name));
        const valStr = sg.gb >= 1000 ? `${(sg.gb / 1000).toFixed(2)} TB` : sg.gb >= 0.1 ? `${sg.gb.toFixed(2)} GB` : `${(sg.gb * 1000).toFixed(1)} MB`;
        svg.appendChild(svgEl('text', { x: 384, y: ry, fill: COL.text, 'font-size': 12, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end' }, valStr));
      });
      svg.appendChild(svgEl('text', { x: 34, y: 288, fill: COL.muted, 'font-size': 11.5 },
        `Per-chip tokens B / N = ${r.tokPerChip.toFixed(1)} | Mixed floor = 453.6 tok`));

      // --- Right Panel: Normalized Communication-to-Compute Bars ---
      const rx = 516, rw = 286;
      const maxRatio = Math.max(2.2, r.effRatio * 1.15, r.ratioFsdp * 1.15, r.ratioTp * 1.15);
      const rpx = val => Math.min(rw, (val / maxRatio) * rw);
      const oneX = rx + rpx(1.0);

      // Compute-bound vertical guide at ratio = 1.0
      svg.appendChild(svgEl('line', { x1: oneX, y1: 56, x2: oneX, y2: 198, stroke: COL.comp, 'stroke-width': 1.8, 'stroke-dasharray': '4,3' }));
      svg.appendChild(svgSubText({ x: oneX, y: 50, fill: COL.comp, 'font-size': 10.5, 'font-weight': 600, 'text-anchor': 'middle' }, '1.0× (T', 'math', ')'));

      const barRows = [
        { base: 'T', sub: 'math', val: 1.0, col: COL.comp },
        { base: 'T', sub: 'fsdp', val: r.ratioFsdp, col: COL.axisX },
        { base: 'T', sub: 'tp', val: r.ratioTp, col: COL.axisY },
        { base: 'T', sub: 'comms', val: r.effRatio, col: r.computeBound ? COL.comp : COL.comm },
      ];
      barRows.forEach((br, idx) => {
        const y = 66 + idx * 33;
        svg.appendChild(svgSubText({ x: rx - 8, y: y + 16, fill: COL.muted, 'font-size': 11.5, 'text-anchor': 'end' }, br.base, br.sub));
        svg.appendChild(svgEl('rect', { x: rx, y, width: rw, height: 22, rx: 4, fill: '#191e2b' }));
        const w = rpx(br.val);
        if (w > 1) {
          svg.appendChild(svgEl('rect', { x: rx, y, width: w, height: 22, rx: 4, fill: br.col, opacity: 0.65 }));
        }
        svg.appendChild(svgEl('text', { x: Math.min(rx + rw - 4, rx + w + 6), y: y + 15, fill: COL.text, 'font-size': 11.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': w > rw - 46 ? 'end' : 'start' }, `${br.val.toFixed(2)}×`));
      });

      // Summary metrics box
      const regCol = r.computeBound ? COL.comp : COL.comm;
      const regLabel = r.computeBound
        ? 'Compute-bound'
        : (r.ratioHbmMb > r.iciRatio ? 'HBM microbatch-bound' : 'ICI communication-bound');
      svg.appendChild(svgEl('rect', { x: 440, y: 210, width: 372, height: 78, rx: 6, fill: '#171b27', stroke: regCol }));
      svg.appendChild(svgEl('text', { x: 454, y: 232, fill: regCol, 'font-size': 12.5, 'font-weight': 600 }, `Regime: ${regLabel}`));
      svg.appendChild(svgEl('text', { x: 800, y: 232, fill: COL.hi, 'font-size': 12.5, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end' },
        `MFU ${(r.effMfu * 100).toFixed(1)}%`));
      svg.appendChild(svgEl('text', { x: 454, y: 256, fill: COL.text, 'font-size': 12 },
        `Step time (40% nom): ${r.stepRealMs >= 1000 ? (r.stepRealMs / 1000).toFixed(2) + ' s' : r.stepRealMs.toFixed(0) + ' ms'}`));
      svg.appendChild(svgEl('text', { x: 800, y: 256, fill: COL.text, 'font-size': 12, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end' },
        `15T run: ${r.days >= 365 ? (r.days / 365.25).toFixed(1) + ' yr' : r.days.toFixed(1) + ' d'}`));
      svg.appendChild(svgEl('text', { x: 454, y: 277, fill: COL.muted, 'font-size': 11 },
        `Pipeline bubble (M=16): ${(r.bubbleFrac * 100).toFixed(1)}% | Mode: ${chkOvl.checked ? 'axis-overlapped max' : 'additive sum'}`));

      const z3Note = (Number(selZero.value) === 3 && r.Z > 1)
        ? ' Note: ZeRO-3 with pipeline parallelism re-gathers weights on all 16 microbatches, multiplying FSDP traffic by 16&times;.'
        : '';
      readout.innerHTML = `<p><b>Configuration:</b> <code>N = ${r.usedChips.toLocaleString()}</code> chips (<code>X = ${r.X}</code> FSDP over ${r.mX} axes, <code>Y = ${r.Y}</code> TP, <code>Z = ${r.Z}</code> PP), global batch <code>${Number(selBatch.value)} Mi</code> tokens (${r.tokPerChip.toFixed(1)} tokens/chip). ` +
        `Per-chip HBM is <b>${r.totGb >= 1000 ? (r.totGb / 1000).toFixed(2) + ' TB' : r.totGb.toFixed(2) + ' GB'}</b> (${r.oom ? '<span class="c-bad">OOM above 96 GB</span>' : '<span class="c-n">fits within 96 GB</span>'}). ` +
        `Roofline bottleneck ratio is <b>${r.effRatio.toFixed(3)}&times;</b> (${r.computeBound ? '<span class="c-n">compute-bound</span>' : `<span class="c-bad">${regLabel.toLowerCase()}</span>`}), giving <b>${(r.effMfu * 100).toFixed(1)}%</b> effective MFU and <b>${r.days >= 365 ? (r.days / 365.25).toFixed(2) + ' years' : r.days.toFixed(1) + ' days'}</b> for 15T tokens.${z3Note}</p>`;
    }

    presets.forEach(btn => btn.addEventListener('click', () => applyPreset(btn.dataset.w1Preset)));
    [selChips, selBatch, selTp, selPp, selCkpts, selZero, chkOvl].forEach(el => {
      el.addEventListener('change', () => {
        presets.forEach(b => {
          b.classList.remove('on');
          b.setAttribute('aria-pressed', 'false');
        });
        render();
      });
    });

    applyPreset('pod_mixed');
  }

  // =========================================================================
  // Widget 2: Step-Time, MFU Roofline & Batch-Size Tradeoff Simulator
  // =========================================================================
  function initRooflineBatchWidget() {
    const root = document.getElementById('w-roofline-batch');
    if (!root) return;

    const rngBatch = root.querySelector('#w2-batch');
    const lblBatch = root.querySelector('#w2-batch-val');
    const selChips = root.querySelector('#w2-chips');
    const selSeq = root.querySelector('#w2-seq');
    const rngMfu = root.querySelector('#w2-mfu');
    const lblMfu = root.querySelector('#w2-mfu-val');
    const chkOvl = root.querySelector('#w2-ovl');
    const svg = root.querySelector('#w2-svg');
    const readout = root.querySelector('#w2-readout');

    // Slider index 0..28 maps log2(batchMi) from -2 (0.25 Mi) to +5 (32 Mi)
    function sliderToBatchMi(idx) {
      return Math.pow(2, -2 + (idx / 28) * 7);
    }

    function bestMixedRatio(N, B, ovl) {
      let best = Infinity;
      let bestY = 1;
      for (const y of [1, 2, 4, 8, 16]) {
        if (N % y !== 0) continue;
        const x = N / y;
        const mX = y === 1 ? 3 : 2;
        const rf = x === 1 ? 0 : (ALPHA / mX) / (B / x);
        const rt = y === 1 ? 0 : (y * ALPHA) / CFG.F;
        const r = ovl ? Math.max(rf, rt) : (rf + rt);
        if (r < best) { best = r; bestY = y; }
      }
      return { ratio: best, Y: bestY, X: N / bestY };
    }

    function fixedTpRatio(N, B, y, ovl) {
      const x = Math.max(1, N / y);
      const mX = y === 1 ? 3 : 2;
      const rf = x === 1 ? 0 : (ALPHA / mX) / (B / x);
      const rt = y === 1 ? 0 : (y * ALPHA) / CFG.F;
      return ovl ? Math.max(rf, rt) : (rf + rt);
    }

    function render() {
      const batchMi = sliderToBatchMi(Number(rngBatch.value));
      const B = batchMi * 1024 * 1024;
      const N = Number(selChips.value);
      const T = Number(selSeq.value);
      const nomMfu = Number(rngMfu.value) / 100.0;
      const ovl = chkOvl.checked;

      lblBatch.textContent = batchMi >= 1 ? `${batchMi.toFixed(1)} Mi` : `${Math.round(batchMi * 1024)} Ki`;
      lblMfu.textContent = `${Math.round(nomMfu * 100)}%`;

      clear(svg);
      svg.appendChild(svgEl('rect', { x: 10, y: 10, width: 410, height: 300, rx: 10, fill: COL.panel, stroke: '#272d3d' }));
      svg.appendChild(svgEl('rect', { x: 432, y: 10, width: 398, height: 300, rx: 10, fill: COL.panel, stroke: '#272d3d' }));

      svg.appendChild(svgEl('text', { x: 215, y: 34, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Effective MFU vs Batch Size (${N.toLocaleString()} TPU v5p chips)`));
      svg.appendChild(svgEl('text', { x: 631, y: 34, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Step-Time Breakdown at B = ${lblBatch.textContent}, T = ${T / 1024}K`));

      // --- Left chart: MFU (%) vs log2(batchMi) ---
      const px0 = 58, py0 = 54, pw = 342, ph = 204;
      const xMap = bMi => px0 + ((Math.log2(bMi) - (-2)) / 7) * pw;
      const yMaxMfu = 60;
      const yMap = mPct => py0 + ph - (Math.min(yMaxMfu, Math.max(0, mPct)) / yMaxMfu) * ph;

      // Grid
      [0, 15, 30, 45, 60].forEach(v => {
        const y = yMap(v);
        svg.appendChild(svgEl('line', { x1: px0, y1: y, x2: px0 + pw, y2: y, stroke: COL.grid }));
        svg.appendChild(svgEl('text', { x: px0 - 6, y: y + 4, fill: COL.muted, 'font-size': 10.5, 'text-anchor': 'end' }, `${v}%`));
      });
      [0.25, 1, 4, 8, 16, 32].forEach(b => {
        const x = xMap(b);
        svg.appendChild(svgEl('line', { x1: x, y1: py0, x2: x, y2: py0 + ph, stroke: COL.grid }));
        svg.appendChild(svgEl('text', { x, y: py0 + ph + 15, fill: COL.muted, 'font-size': 10, 'text-anchor': 'middle' }, b < 1 ? '0.25 Mi' : `${b} Mi`));
      });
      svg.appendChild(svgEl('line', { x1: px0, y1: py0 + ph, x2: px0 + pw, y2: py0 + ph, stroke: COL.axis }));
      svg.appendChild(svgEl('line', { x1: px0, y1: py0, x2: px0, y2: py0 + ph, stroke: COL.axis }));

      // Critical batch markers respecting overlap mode (in binary Mi tokens = 2^20):
      // Additive: B / N >= 2 * alpha^2 / F = 453.58 tok/chip.
      // Overlapped orthogonal axes (continuous): B / N >= alpha^2 / (2 * F) = 113.39 tok/chip
      // (with power-of-2 Y=8: B / N >= 1275 / 8 = 159.38 tok/chip).
      const bCritPerChipMix = ovl ? (ALPHA * ALPHA) / (2.0 * CFG.F) : (2.0 * ALPHA * ALPHA) / CFG.F;
      const bCritMixMi = (bCritPerChipMix * N) / (1024 * 1024);
      const bCritFsdpMi = (850.0 * N) / (1024 * 1024);
      if (bCritMixMi >= 0.25 && bCritMixMi <= 32) {
        const xm = xMap(bCritMixMi);
        svg.appendChild(svgEl('line', { x1: xm, y1: py0, x2: xm, y2: py0 + ph, stroke: COL.axisY, 'stroke-width': 1.4, 'stroke-dasharray': '4,3' }));
        const alignM = xm > px0 + 96 ? 'end' : 'start';
        const dxM = alignM === 'end' ? -4 : 4;
        svg.appendChild(svgSubText({ x: xm + dxM, y: py0 + 13, fill: COL.axisY, 'font-size': 10, 'text-anchor': alignM },
          'B', 'mix', ` = ${bCritMixMi.toFixed(2)} Mi`));
      }
      if (bCritFsdpMi >= 0.25 && bCritFsdpMi <= 32) {
        const xf = xMap(bCritFsdpMi);
        svg.appendChild(svgEl('line', { x1: xf, y1: py0, x2: xf, y2: py0 + ph, stroke: COL.comm, 'stroke-width': 1.4, 'stroke-dasharray': '4,3' }));
        const alignF = xf < px0 + pw - 96 ? 'start' : 'end';
        const dxF = alignF === 'start' ? 4 : -4;
        svg.appendChild(svgSubText({ x: xf + dxF, y: py0 + 28, fill: COL.comm, 'font-size': 10, 'text-anchor': alignF },
          'B', 'fsdp', ` = ${bCritFsdpMi.toFixed(2)} Mi`));
      }

      // Build curves
      const ptsFsdp = [], ptsMix = [], ptsTp4 = [];
      for (let i = 0; i <= 56; i++) {
        const bm = Math.pow(2, -2 + (i / 56) * 7);
        const bv = bm * 1024 * 1024;
        const rF = fixedTpRatio(N, bv, 1, ovl);
        const rM = bestMixedRatio(N, bv, ovl).ratio;
        const r4 = fixedTpRatio(N, bv, 4, ovl);
        ptsFsdp.push(`${xMap(bm).toFixed(1)},${yMap((nomMfu * 100) / Math.max(1, rF)).toFixed(1)}`);
        ptsMix.push(`${xMap(bm).toFixed(1)},${yMap((nomMfu * 100) / Math.max(1, rM)).toFixed(1)}`);
        ptsTp4.push(`${xMap(bm).toFixed(1)},${yMap((nomMfu * 100) / Math.max(1, r4)).toFixed(1)}`);
      }
      svg.appendChild(svgEl('polyline', { points: ptsFsdp.join(' '), fill: 'none', stroke: COL.comm, 'stroke-width': 2.2 }));
      svg.appendChild(svgEl('polyline', { points: ptsTp4.join(' '), fill: 'none', stroke: COL.axisY, 'stroke-width': 2.0, 'stroke-dasharray': '5,3' }));
      svg.appendChild(svgEl('polyline', { points: ptsMix.join(' '), fill: 'none', stroke: COL.comp, 'stroke-width': 2.8 }));

      // Selected batch marker
      const curBest = bestMixedRatio(N, B, ovl);
      const curFsdpR = fixedTpRatio(N, B, 1, ovl);
      const curTp4R = fixedTpRatio(N, B, 4, ovl);
      const curTp8R = fixedTpRatio(N, B, 8, ovl);
      const cx = xMap(batchMi);
      const cyBest = yMap((nomMfu * 100) / Math.max(1, curBest.ratio));
      svg.appendChild(svgEl('line', { x1: cx, y1: py0, x2: cx, y2: py0 + ph, stroke: COL.hi, 'stroke-width': 1.2, 'stroke-dasharray': '2,2' }));
      svg.appendChild(svgEl('circle', { cx, cy: cyBest, r: 5.5, fill: COL.hi, stroke: COL.panel, 'stroke-width': 1.5 }));

      // Legend bottom-left
      const legY = 294;
      svg.appendChild(svgEl('line', { x1: 30, y1: legY - 4, x2: 48, y2: legY - 4, stroke: COL.comp, 'stroke-width': 2.8 }));
      svg.appendChild(svgEl('text', { x: 54, y: legY, fill: COL.muted, 'font-size': 11 }, 'Best Mixed'));
      svg.appendChild(svgEl('line', { x1: 138, y1: legY - 4, x2: 156, y2: legY - 4, stroke: COL.axisY, 'stroke-width': 2, 'stroke-dasharray': '4,2' }));
      svg.appendChild(svgEl('text', { x: 162, y: legY, fill: COL.muted, 'font-size': 11 }, 'Fixed TP=4'));
      svg.appendChild(svgEl('line', { x1: 246, y1: legY - 4, x2: 264, y2: legY - 4, stroke: COL.comm, 'stroke-width': 2.2 }));
      svg.appendChild(svgEl('text', { x: 270, y: legY, fill: COL.muted, 'font-size': 11 }, 'Pure 3D FSDP'));

      // --- Right panel: Step-time breakdown (ms) including causal attention at sequence length T ---
      const linFlops = 6.0 * CFG.dense_params * B;
      const attnFlops = 6.0 * CFG.L * T * CFG.N * CFG.H * B;
      const tLinMs = (linFlops / (N * HW.bf16_flops * nomMfu)) * 1e3;
      const tAttnMs = (attnFlops / (N * HW.bf16_flops * nomMfu)) * 1e3;
      const tCompMs = tLinMs + tAttnMs;

      const strats = [
        { name: '3D FSDP', ratio: curFsdpR, sub: `X=${N}, Y=1` },
        { name: 'Mixed TP=4', ratio: curTp4R, sub: `X=${N / 4}, Y=4` },
        { name: 'Mixed TP=8', ratio: curTp8R, sub: `X=${N / 8}, Y=8` },
      ];
      const maxMs = Math.max(...strats.map(s => tCompMs * Math.max(1.0, s.ratio))) * 1.18;
      const sx = 528, sw = 280;

      strats.forEach((st, idx) => {
        const y = 70 + idx * 62;
        const totMs = tCompMs * Math.max(1.0, st.ratio);
        const stallMs = Math.max(0, totMs - tCompMs);
        const wLin = (tLinMs / maxMs) * sw;
        const wAtt = (tAttnMs / maxMs) * sw;
        const wStl = (stallMs / maxMs) * sw;

        svg.appendChild(svgEl('text', { x: sx - 8, y: y + 13, fill: COL.text, 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'end' }, st.name));
        svg.appendChild(svgEl('text', { x: sx - 8, y: y + 27, fill: COL.muted, 'font-size': 10, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end' }, st.sub));

        svg.appendChild(svgEl('rect', { x: sx, y, width: sw, height: 30, rx: 4, fill: '#191e2b' }));
        svg.appendChild(svgEl('rect', { x: sx, y, width: Math.max(1, wLin), height: 30, fill: COL.comp, opacity: 0.7 }));
        svg.appendChild(svgEl('rect', { x: sx + wLin, y, width: Math.max(0.5, wAtt), height: 30, fill: COL.act, opacity: 0.8 }));
        if (wStl > 0.5) {
          svg.appendChild(svgEl('rect', { x: sx + wLin + wAtt, y, width: wStl, height: 30, fill: COL.comm, opacity: 0.78 }));
        }
        const mfuEff = (nomMfu * 100) / Math.max(1.0, st.ratio);
        const msTxt = totMs >= 1000 ? `${(totMs / 1000).toFixed(2)} s` : `${totMs.toFixed(0)} ms`;
        svg.appendChild(svgEl('text', { x: sx + sw - 4, y: y + 44, fill: stallMs > 0.1 ? COL.comm : COL.comp, 'font-size': 11, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end' },
          `${msTxt}/step | MFU ${mfuEff.toFixed(1)}%`));
      });

      // Legend bottom-right
      svg.appendChild(svgEl('rect', { x: 452, y: 274, width: 11, height: 11, rx: 2, fill: COL.comp, opacity: 0.75 }));
      svg.appendChild(svgEl('text', { x: 468, y: 284, fill: COL.muted, 'font-size': 11 }, 'Linear 6P'));
      svg.appendChild(svgEl('rect', { x: 544, y: 274, width: 11, height: 11, rx: 2, fill: COL.act, opacity: 0.85 }));
      svg.appendChild(svgEl('text', { x: 560, y: 284, fill: COL.muted, 'font-size': 11 }, `Attn (${(100 * attnFlops / (linFlops + attnFlops)).toFixed(1)}%)`));
      svg.appendChild(svgEl('rect', { x: 660, y: 274, width: 11, height: 11, rx: 2, fill: COL.comm, opacity: 0.82 }));
      svg.appendChild(svgEl('text', { x: 676, y: 284, fill: COL.muted, 'font-size': 11 }, 'ICI stall'));

      const mfuBest = (nomMfu * 100) / Math.max(1.0, curBest.ratio);
      const mfuFsdp = (nomMfu * 100) / Math.max(1.0, curFsdpR);
      const attnPct = 100.0 * attnFlops / (linFlops + attnFlops);
      readout.innerHTML = `<p><b>Operating point:</b> <code>N = ${N.toLocaleString()}</code> chips, <code>B = ${lblBatch.textContent}</code> (${Math.round(B).toLocaleString()} tokens; ${(B / N).toFixed(1)} tok/chip), <code>T = ${T.toLocaleString()}</code> tokens (causal attention adds <b>${attnPct.toFixed(1)}%</b> to linear FLOPs). ` +
        `Pure 3D FSDP achieves <b>${mfuFsdp.toFixed(1)}%</b> MFU (critical batch <code>${bCritFsdpMi.toFixed(2)} Mi</code> = ${(bCritFsdpMi * 1.048576).toFixed(2)}M dec); best mixed sharding (<code>X = ${curBest.X}, Y = ${curBest.Y}</code>, ${ovl ? 'axis-overlapped' : 'additive'}) achieves <b>${mfuBest.toFixed(1)}%</b> MFU (continuous floor <code>${bCritMixMi.toFixed(2)} Mi</code> = ${(bCritMixMi * 1.048576).toFixed(2)}M dec).</p>`;
    }

    [rngBatch, selChips, selSeq, rngMfu, chkOvl].forEach(el => {
      el.addEventListener('input', render);
      el.addEventListener('change', render);
    });
    render();
  }

  initShardingHbmWidget();
  initRooflineBatchWidget();
})();
