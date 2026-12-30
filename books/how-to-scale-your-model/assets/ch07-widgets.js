/* Austin et al., How to Scale Your Model (Google DeepMind, 2025):
 * Chapter 7 interactive SVG widgets (assets/ch07-widgets.js).
 * Widget 1 (#w-decode-pareto): Prefill vs Decode Roofline & Latency-Throughput Pareto Explorer.
 * Widget 2 (#w-dist-inference): Distributed TP Sharding / KV-Replication / ICI-Latency & Speculative Simulator.
 */
(function () {
  'use strict';

  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
    if (text != null) n.textContent = String(text);
    return n;
  };

  const HW = {
    v5e: { name: 'TPU v5e', hbm: 16e9, bw: 8.1e11, c16: 1.97e14, c8: 3.94e14, ici: 9.0e10, hop: 1e-6 },
    v5p: { name: 'TPU v5p', hbm: 96e9, bw: 2.8e12, c16: 4.59e14, c8: 9.18e14, ici: 1.8e11, hop: 1e-6 },
    v6e: { name: 'TPU v6e', hbm: 32e9, bw: 1.6e12, c16: 9.20e14, c8: 1.84e15, ici: 1.8e11, hop: 1e-6 },
  };

  const MODELS = {
    l2_mha: { name: 'LLaMA 2-13B (MHA, K=40)', L: 40, D: 5120, F: 13824, N: 40, K: 40, H: 128, V: 32000, params: 13015449600 },
    l2_gqa: { name: 'LLaMA 2-13B (1:5 GQA, K=8)', L: 40, D: 5120, F: 13824, N: 40, K: 8, H: 128, V: 32000, params: 11337728000 },
    l3_8b:  { name: 'LLaMA 3-8B (GQA, K=8)', L: 32, D: 4096, F: 14336, N: 32, K: 8, H: 128, V: 128256, params: 8030261248 },
    l3_70b: { name: 'LLaMA 3-70B (GQA, K=8)', L: 80, D: 8192, F: 28672, N: 64, K: 8, H: 128, V: 128256, params: 70553706496 },
  };

  const QUANTS = {
    bf16:  { name: 'bf16 (W16A16, KV16)', wB: 2.0, kvB: 2.0, int8Flops: false },
    w8a16: { name: 'W8A16 (int8 W/KV, bf16 MXU)', wB: 1.0, kvB: 1.0, int8Flops: false },
    w8a8:  { name: 'W8A8 (int8 W/KV/MXU)', wB: 1.0, kvB: 1.0, int8Flops: true },
    w4a8:  { name: 'W4A8 (int4 W, int8 KV/MXU)', wB: 0.5, kvB: 1.0, int8Flops: true },
  };

  function evalDecode(m, hw, chips, q, S, B) {
    const nC = Math.max(1, chips);
    const bVal = Math.max(1, B);
    const sVal = Math.max(1, S);
    const wBytes = m.params * q.wB;
    const kvPerTok = 2 * q.kvB * m.L * m.K * m.H;
    const kvBytes = bVal * sVal * kvPerTok;
    const totHbm = wBytes + kvBytes;
    const capHbm = nC * hw.hbm;
    const totBw = nC * hw.bw;
    const totC = nC * (q.int8Flops ? hw.c8 : hw.c16);

    const tAttn = kvBytes / totBw;
    const tMlpHbm = wBytes / totBw;
    const tMlpMath = (2 * bVal * m.params) / totC;
    const tMlp = Math.max(tMlpHbm, tMlpMath);
    const tStep = tAttn + tMlp;
    const bCrit = (q.wB * totC) / (2 * totBw);

    // Prefill single prompt of length S (linear + causal attention FLOPs)
    const prefillFlops = 2 * sVal * m.params + 2 * m.L * m.N * m.H * sVal * sVal;
    const ttftMs = Math.max(prefillFlops / totC, wBytes / totBw) * 1e3;

    return {
      B: bVal, S: sVal, wGb: wBytes / 1e9, kvGb: kvBytes / 1e9, totGb: totHbm / 1e9,
      capGb: capHbm / 1e9, fits: totHbm <= capHbm,
      tAttnMs: tAttn * 1e3, tMlpHbmMs: tMlpHbm * 1e3, tMlpMathMs: tMlpMath * 1e3,
      tMlpMs: tMlp * 1e3, tStepMs: tStep * 1e3,
      thrChip: (bVal / tStep) / nC, thrSlice: bVal / tStep,
      bCrit, ttftMs, mlpComputeBound: tMlpMath >= tMlpHbm,
    };
  }

  // =========================================================================
  // WIDGET 1: Prefill vs Decode Roofline & Latency-Throughput Pareto Explorer
  // =========================================================================
  function mountParetoWidget() {
    const root = document.getElementById('w-decode-pareto');
    if (!root) return;
    const svgBox = root.querySelector('.w-svg');
    const readout = root.querySelector('.readout');
    const selModel = document.getElementById('w1-model');
    const selTpu = document.getElementById('w1-tpu');
    const selChips = document.getElementById('w1-chips');
    const selQuant = document.getElementById('w1-quant');
    const rngSeq = document.getElementById('w1-seq');
    const rngBatch = document.getElementById('w1-batch');
    const outSeq = document.getElementById('w1-seq-out');
    const outBatch = document.getElementById('w1-batch-out');
    const btnLog = document.getElementById('w1-log');
    if (!svgBox || !selModel) return;

    let useLogX = true;

    function render() {
      const m = MODELS[selModel.value] || MODELS.l2_mha;
      const hw = HW[selTpu.value] || HW.v5e;
      const chips = Number(selChips.value) || 8;
      const q = QUANTS[selQuant.value] || QUANTS.bf16;
      const S = Number(rngSeq.value) || 8192;
      const B = Number(rngBatch.value) || 16;

      outSeq.textContent = S.toLocaleString();
      outBatch.textContent = String(B);

      const cur = evalDecode(m, hw, chips, q, S, B);
      const bList = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 240, 256, 384, 512];
      const pts = bList.map(b => evalDecode(m, hw, chips, q, S, b));

      const xMin = Math.max(0.4, pts[0].tStepMs * 0.7);
      const xMax = Math.max(xMin * 4, pts[pts.length - 1].tStepMs * 1.15);
      const yMax = Math.max(20, Math.max(...pts.map(r => r.thrChip)) * 1.18);

      const svg = el('svg', { viewBox: '0 0 880 330', role: 'img', 'aria-label': 'Decode latency vs throughput Pareto chart' });
      svg.appendChild(el('rect', { x: 0, y: 0, width: 880, height: 330, fill: '#0b0e16', rx: 10 }));

      // Left Panel: Pareto Curve
      const px = 68, py = 36, pw = 412, ph = 242;
      const mapX = v => {
        if (useLogX) {
          const l0 = Math.log10(xMin), l1 = Math.log10(xMax);
          return px + ((Math.log10(Math.max(xMin, v)) - l0) / (l1 - l0)) * pw;
        }
        return px + ((v - xMin) / (xMax - xMin)) * pw;
      };
      const mapY = v => py + ph - (Math.min(yMax, v) / yMax) * ph;

      svg.appendChild(el('text', { x: px + pw / 2, y: 20, fill: '#e6eaf2', 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Pareto Frontier (${chips}x ${hw.name}, S=${S.toLocaleString()})`));

      // Y gridlines
      for (let i = 0; i <= 4; i++) {
        const yv = (yMax * i) / 4;
        const yy = mapY(yv);
        svg.appendChild(el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: '#1d2230', 'stroke-width': 1 }));
        svg.appendChild(el('text', { x: px - 8, y: yy + 4, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)' },
          yv >= 1000 ? `${(yv / 1000).toFixed(1)}k` : Math.round(yv)));
      }
      // X ticks
      const xTicks = useLogX
        ? [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000].filter(v => v >= xMin * 0.95 && v <= xMax * 1.05)
        : [0, 0.25, 0.5, 0.75, 1].map(f => xMin + f * (xMax - xMin));
      xTicks.forEach(xv => {
        const xx = mapX(xv);
        if (xx < px - 2 || xx > px + pw + 2) return;
        svg.appendChild(el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: '#191d29', 'stroke-width': 1 }));
        const lbl = xv >= 100 ? `${Math.round(xv)}` : xv >= 10 ? xv.toFixed(0) : xv.toFixed(1);
        svg.appendChild(el('text', { x: xx, y: py + ph + 16, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, lbl));
      });
      svg.appendChild(el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('text', { x: px + pw / 2, y: py + ph + 36, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle' },
        `Step Latency / ITL (ms per token${useLogX ? ', log' : ', linear'})`));
      svg.appendChild(el('text', {
        x: 18, y: py + ph / 2, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle',
        transform: `rotate(-90 18 ${py + ph / 2})`,
      }, 'Throughput (tok / s / chip)'));

      // Draw feasible (solid green) vs OOM (dashed red/grey) curve segments
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1];
        const ok = a.fits && b.fits;
        svg.appendChild(el('line', {
          x1: mapX(a.tStepMs), y1: mapY(a.thrChip),
          x2: mapX(b.tStepMs), y2: mapY(b.thrChip),
          stroke: ok ? '#83c167' : '#e06c75',
          'stroke-width': ok ? 2.8 : 2,
          'stroke-dasharray': ok ? '' : '5,4',
          opacity: ok ? 1 : 0.65,
        }));
      }
      pts.forEach(r => {
        if ([1, 8, 16, 64, 240, 512].includes(r.B)) {
          svg.appendChild(el('circle', {
            cx: mapX(r.tStepMs), cy: mapY(r.thrChip), r: 3.5,
            fill: r.fits ? '#83c167' : '#0b0e16', stroke: r.fits ? '#83c167' : '#e06c75', 'stroke-width': 1.6,
          }));
        }
      });

      // Mark B_crit point on curve
      const critPt = evalDecode(m, hw, chips, q, S, Math.round(cur.bCrit));
      const cxCrit = mapX(critPt.tStepMs), cyCrit = mapY(critPt.thrChip);
      if (cxCrit >= px && cxCrit <= px + pw) {
        svg.appendChild(el('line', { x1: cxCrit, y1: cyCrit, x2: cxCrit, y2: py + ph, stroke: '#f0c674', 'stroke-width': 1.4, 'stroke-dasharray': '3,3' }));
        svg.appendChild(el('circle', { cx: cxCrit, cy: cyCrit, r: 4.5, fill: '#f0c674' }));
        const critTxt = el('text', { x: Math.min(px + pw - 52, Math.max(px + 42, cxCrit)), y: Math.max(py + 14, cyCrit - 10), fill: '#f0c674', 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' });
        critTxt.appendChild(el('tspan', { 'font-style': 'italic' }, 'B'));
        critTxt.appendChild(el('tspan', { dy: 3, 'font-size': 8.5 }, 'crit'));
        critTxt.appendChild(el('tspan', { dy: -3 }, ` = ${Math.round(cur.bCrit)}`));
        svg.appendChild(critTxt);
      }

      // Highlight current selected batch B
      const cx = mapX(cur.tStepMs), cy = mapY(cur.thrChip);
      svg.appendChild(el('circle', { cx, cy, r: 7, fill: cur.fits ? '#ffff00' : '#ff6b6b', stroke: '#0b0e16', 'stroke-width': 2 }));
      const lblX = cx > px + pw - 78 ? cx - 12 : cx + 12;
      const lblAnchor = cx > px + pw - 78 ? 'end' : 'start';
      svg.appendChild(el('text', { x: lblX, y: Math.max(py + 16, cy - 8), fill: cur.fits ? '#ffff00' : '#ff6b6b', 'font-size': 11.5, 'font-weight': 600, 'text-anchor': lblAnchor },
        `B=${B}${cur.fits ? '' : ' (OOM)'}`));

      // Right Panel: Stacked HBM Bar + Stacked Step-Time Breakdown
      const rx = 516, rw = 342;
      svg.appendChild(el('rect', { x: rx, y: 24, width: rw, height: 132, rx: 8, fill: '#111521', stroke: cur.fits ? '#2a3348' : '#a8444c' }));
      svg.appendChild(el('text', { x: rx + 14, y: 46, fill: '#e6eaf2', 'font-size': 12.5, 'font-weight': 600 },
        `HBM Capacity (${cur.totGb.toFixed(1)} / ${cur.capGb.toFixed(0)} GB)`));

      const barX = rx + 14, barW = rw - 28, barY = 62, barH = 26;
      const hbmScale = Math.max(cur.capGb * 1.15, cur.totGb * 1.05);
      const wW = Math.min(barW, (cur.wGb / hbmScale) * barW);
      const kvW = Math.min(barW - wW, (cur.kvGb / hbmScale) * barW);
      const wallX = barX + (cur.capGb / hbmScale) * barW;

      svg.appendChild(el('rect', { x: barX, y: barY, width: barW, height: barH, rx: 4, fill: '#1a2030' }));
      svg.appendChild(el('rect', { x: barX, y: barY, width: Math.max(2, wW), height: barH, rx: 3, fill: '#b189c6' }));
      svg.appendChild(el('rect', { x: barX + wW, y: barY, width: Math.max(2, kvW), height: barH, rx: 3, fill: '#5cd0b3' }));
      svg.appendChild(el('line', { x1: wallX, y1: barY - 6, x2: wallX, y2: barY + barH + 6, stroke: '#e06c75', 'stroke-width': 2.2, 'stroke-dasharray': '4,2' }));
      svg.appendChild(el('text', { x: barX, y: barY + barH + 22, fill: '#b189c6', 'font-size': 11.5 }, `Weights: ${cur.wGb.toFixed(1)} GB`));
      svg.appendChild(el('text', { x: barX + barW, y: barY + barH + 22, fill: '#5cd0b3', 'font-size': 11.5, 'text-anchor': 'end' }, `KV Cache: ${cur.kvGb.toFixed(1)} GB`));
      svg.appendChild(el('text', { x: barX, y: barY + barH + 42, fill: cur.fits ? '#83c167' : '#ff6b6b', 'font-size': 11.5, 'font-weight': 600 },
        cur.fits ? `Headroom: ${(cur.capGb - cur.totGb).toFixed(1)} GB free` : `Overflow: +${(cur.totGb - cur.capGb).toFixed(1)} GB over slice HBM`));

      // Bottom-Right Panel: Eq. (4) Step-Time Breakdown
      svg.appendChild(el('rect', { x: rx, y: 170, width: rw, height: 136, rx: 8, fill: '#111521', stroke: '#2a3348' }));
      svg.appendChild(el('text', { x: rx + 14, y: 192, fill: '#e6eaf2', 'font-size': 12.5, 'font-weight': 600 },
        `Eq. (4) Step Latency (${cur.tStepMs.toFixed(2)} ms)`));

      const tY = 208, tH = 26;
      const attnW = (cur.tAttnMs / cur.tStepMs) * barW;
      const mlpW = barW - attnW;
      svg.appendChild(el('rect', { x: barX, y: tY, width: Math.max(2, attnW), height: tH, rx: 3, fill: '#5cd0b3' }));
      svg.appendChild(el('rect', { x: barX + attnW, y: tY, width: Math.max(2, mlpW), height: tH, rx: 3, fill: cur.mlpComputeBound ? '#83c167' : '#b189c6' }));
      svg.appendChild(el('text', { x: barX, y: tY + tH + 22, fill: '#5cd0b3', 'font-size': 11.5 }, `Attn KV HBM: ${cur.tAttnMs.toFixed(2)} ms`));
      svg.appendChild(el('text', { x: barX + barW, y: tY + tH + 22, fill: cur.mlpComputeBound ? '#83c167' : '#b189c6', 'font-size': 11.5, 'text-anchor': 'end' },
        `${cur.mlpComputeBound ? 'MLP MXU' : 'MLP HBM'}: ${cur.tMlpMs.toFixed(2)} ms`));
      svg.appendChild(el('text', { x: barX, y: tY + tH + 44, fill: '#b5bfd4', 'font-size': 11.5 },
        `Single-prompt Prefill TTFT (T=${S.toLocaleString()}): ${cur.ttftMs.toFixed(1)} ms`));

      svgBox.innerHTML = '';
      svgBox.appendChild(svg);

      const kvShare = (100 * cur.tAttnMs / cur.tStepMs).toFixed(1);
      readout.innerHTML = `<p><b>${m.name}</b> on <b>${chips}x ${hw.name}</b> (${q.name}, <i>S</i> = ${S.toLocaleString()}, <i>B</i> = ${B}): step latency is <b>${cur.tStepMs.toFixed(2)} ms</b> (${kvShare}% from streaming KV caches), slice throughput is <b>${Math.round(cur.thrSlice).toLocaleString()} tok/s</b> (<b>${cur.thrChip.toFixed(1)} tok/s/chip</b>), and the MLP block is <b>${cur.mlpComputeBound ? 'compute-bound' : 'HBM bandwidth-bound'}</b> (<i>B</i><sub>crit</sub> = ${cur.bCrit.toFixed(1)}). Memory footprint is <b>${cur.totGb.toFixed(1)} GB</b> against ${cur.capGb.toFixed(0)} GB slice HBM (${cur.fits ? 'fits cleanly' : 'OOM: add chips, shrink KV via GQA/quantization, or lower B'}).</p>`;
    }

    [selModel, selTpu, selChips, selQuant, rngSeq, rngBatch].forEach(c => c.addEventListener('input', render));
    btnLog.addEventListener('click', () => {
      useLogX = !useLogX;
      btnLog.setAttribute('aria-pressed', String(useLogX));
      btnLog.textContent = useLogX ? 'Log X-axis' : 'Linear X-axis';
      render();
    });
    render();
  }

  // =========================================================================
  // WIDGET 2: Distributed TP Sharding / KV-Replication & Speculative Simulator
  // =========================================================================
  function mountDistWidget() {
    const root = document.getElementById('w-dist-inference');
    if (!root) return;
    const svgBox = root.querySelector('.w-svg');
    const readout = root.querySelector('.readout');
    const btnModeTp = document.getElementById('w2-mode-tp');
    const btnModeSpec = document.getElementById('w2-mode-spec');
    const grpTp = document.getElementById('w2-tp-controls');
    const grpSpec = document.getElementById('w2-spec-controls');

    // Mode A controls
    const rngY = document.getElementById('w2-y');
    const outY = document.getElementById('w2-y-out');
    const selK = document.getElementById('w2-k');
    const rngB = document.getElementById('w2-b');
    const outB = document.getElementById('w2-b-out');
    const selPrec = document.getElementById('w2-prec');
    const btnKvBatch = document.getElementById('w2-kv-batch');

    // Mode B controls
    const rngAlpha = document.getElementById('w2-alpha');
    const outAlpha = document.getElementById('w2-alpha-out');
    const rngSpecK = document.getElementById('w2-spec-k');
    const outSpecK = document.getElementById('w2-spec-k-out');
    const rngC = document.getElementById('w2-c');
    const outC = document.getElementById('w2-c-out');

    if (!svgBox || !btnModeTp) return;
    let mode = 'tp';
    let useKvBatch = true;

    function expTokens(alpha, K) {
      if (K <= 0 || alpha <= 0) return 1.0;
      if (Math.abs(1 - alpha) < 1e-9) return K + 1;
      return (1 - Math.pow(alpha, K + 1)) / (1 - alpha);
    }

    function renderTp() {
      const Y = Math.max(1, Number(rngY.value) || 8);
      const Kheads = Math.max(1, Number(selK.value) || 8);
      const B = Math.max(1, Number(rngB.value) || 32);
      const isInt8 = selPrec.value === 'int8';
      outY.textContent = String(Y);
      outB.textContent = String(B);

      // Reference layer: D=4096, F=16384, H=128, S=4096 on TPU v5e (1 axis ICI = 9e10, HBM = 8.1e11)
      const D = 4096, Fdim = 16384, H = 128, S = 4096;
      const bpe = isInt8 ? 1 : 2;
      const hw = HW.v5e;
      const C = isInt8 ? hw.c8 : hw.c16;

      function layerTimesUs(y) {
        const yy = Math.max(1, y);
        const tW = (bpe * D * Fdim) / (yy * hw.bw) * 1e6; // single MLP matrix load
        const tMath = (2 * B * D * Fdim) / (yy * C) * 1e6;
        // KV read: 2D batch-sharding can shard at most K * B independent KV streams (needs B >= Y / K for 1x rep).
        const kvShards = useKvBatch ? Math.min(yy, Kheads * B) : Math.min(yy, Kheads);
        const kvRep = yy / Math.max(1, kvShards);
        const tKv = (2 * bpe * B * S * Kheads * H) / (Math.max(1, kvShards) * hw.bw) * 1e6;
        // ICI AllGather/AllReduce bandwidth term vs Appendix C hop latency floor
        const actBytes = bpe * B * D;
        const tIciBw = yy === 1 ? 0.05 : (actBytes / hw.ici) * 1e6;
        const tIciLat = yy === 1 ? 0.05 : (hw.hop * yy / 2) * 1e6;
        const tIci = Math.max(tIciBw, tIciLat);
        return { tW, tMath, tKv, tIciBw, tIciLat, tIci, kvRep };
      }

      const cur = layerTimesUs(Y);
      const ys = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
      const rows = ys.map(y => ({ y, ...layerTimesUs(y) }));

      const svg = el('svg', { viewBox: '0 0 880 330', role: 'img', 'aria-label': 'Distributed TP sharding and ICI latency plot' });
      svg.appendChild(el('rect', { x: 0, y: 0, width: 880, height: 330, fill: '#0b0e16', rx: 10 }));

      const px = 70, py = 38, pw = 456, ph = 240;
      const xMin = 1, xMax = 64, yMin = 0.5, yMax = 5000;
      const mX = v => px + (Math.log10(Math.max(1, v)) / Math.log10(xMax)) * pw;
      const mYRaw = v => py + ph - ((Math.log10(Math.max(1e-4, v)) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
      const mY = v => mYRaw(Math.max(yMin, Math.min(yMax, v)));

      const defs = el('defs');
      const clip = el('clipPath', { id: 'w2-tp-clip' });
      clip.appendChild(el('rect', { x: px, y: py, width: pw, height: ph }));
      defs.appendChild(clip);
      svg.appendChild(defs);

      svg.appendChild(el('text', { x: px + pw / 2, y: 20, fill: '#e6eaf2', 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Per-Layer Decode Time vs TP Degree Y (TPU v5e, K=${Kheads}, B=${B}, ${isInt8 ? 'int8' : 'bf16'})`));

      [1, 10, 100, 1000].forEach(yv => {
        const yy = mY(yv);
        svg.appendChild(el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: '#1d2230', 'stroke-width': 1 }));
        svg.appendChild(el('text', { x: px - 8, y: yy + 4, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)' }, `${yv}us`));
      });
      [1, 2, 4, 8, 16, 32, 64].forEach(xv => {
        const xx = mX(xv);
        svg.appendChild(el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: '#191d29', 'stroke-width': 1 }));
        svg.appendChild(el('text', { x: xx, y: py + ph + 16, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, String(xv)));
      });
      svg.appendChild(el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('text', { x: px + pw / 2, y: py + ph + 36, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle' }, 'Tensor Parallelism Degree Y (log scale)'));
      svg.appendChild(el('text', { x: 18, y: py + ph / 2, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle', transform: `rotate(-90 18 ${py + ph / 2})` }, 'Time per Layer (us, log)'));

      const curveGroup = el('g', { 'clip-path': 'url(#w2-tp-clip)' });
      const drawPath = (getter, stroke, width, dash) => {
        const d = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${mX(r.y).toFixed(1)},${mYRaw(getter(r)).toFixed(1)}`).join(' ');
        curveGroup.appendChild(el('path', { d, fill: 'none', stroke, 'stroke-width': width, 'stroke-dasharray': dash || '' }));
      };
      drawPath(r => r.tKv, '#5cd0b3', 2.6, '');
      drawPath(r => r.tW, '#b189c6', 2.4, '');
      drawPath(r => r.tMath, '#83c167', 2.0, '5,4');
      drawPath(r => r.tIci, '#ff8c42', 2.6, '');
      svg.appendChild(curveGroup);

      // Vertical marker at Y = Kheads (KV replication boundary)
      if (Kheads < 64) {
        const kx = mX(Kheads);
        svg.appendChild(el('line', { x1: kx, y1: py, x2: kx, y2: py + ph, stroke: '#e06c75', 'stroke-width': 1.4, 'stroke-dasharray': '4,3' }));
        svg.appendChild(el('text', { x: kx + 4, y: py + 14, fill: '#e06c75', 'font-size': 10.5, 'font-weight': 600 }, `Y=K (${Kheads})`));
      }
      // Vertical marker at selected Y
      const selX = mX(Y);
      svg.appendChild(el('line', { x1: selX, y1: py, x2: selX, y2: py + ph, stroke: '#ffff00', 'stroke-width': 1.8 }));

      // Right-hand telemetry panel
      const rx = 548, rw = 310;
      svg.appendChild(el('rect', { x: rx, y: 26, width: rw, height: 274, rx: 8, fill: '#111521', stroke: '#2a3348' }));
      svg.appendChild(el('text', { x: rx + 14, y: 50, fill: '#e6eaf2', 'font-size': 13, 'font-weight': 600 }, `Operating Point: Y = ${Y}`));

      const actBytes = bpe * B * D;
      const latBound = Y > 1 && (actBytes / Y) < 45000;
      const yComputeLim = Fdim / (hw.c16 / hw.ici); // 7.49 (same for bf16 and int8)
      const yHbmLim = Fdim / (B * (hw.bw / hw.ici));
      const metrics = [
        ['KV HBM Read (S=4K)', `${cur.tKv.toFixed(1)} us`, '#5cd0b3'],
        ['Weight HBM Load', `${cur.tW.toFixed(1)} us`, '#b189c6'],
        ['MXU Compute Time', `${cur.tMath.toFixed(1)} us`, '#83c167'],
        ['ICI Comms (max BW,lat)', `${cur.tIci.toFixed(1)} us`, '#ff8c42'],
        ['ICI Regime', Y === 1 ? 'Single chip' : latBound ? 'Latency-bound' : 'BW-bound', latBound ? '#e06c75' : '#83c167'],
        ['KV Replication', `${cur.kvRep.toFixed(1)}x`, cur.kvRep > 1 ? '#e06c75' : '#5cd0b3'],
        ['FLOPs-ICI Limit F / \u03b1', `${yComputeLim.toFixed(1)} ways`, '#f0c674'],
        ['Decode HBM-ICI F / (B\u00b7\u03b2)', `${yHbmLim.toFixed(1)} ways`, '#58c4dd'],
      ];
      metrics.forEach(([k, v, col], idx) => {
        const yy = 78 + idx * 27;
        svg.appendChild(el('text', { x: rx + 14, y: yy, fill: '#b5bfd4', 'font-size': 11.5 }, k));
        svg.appendChild(el('text', { x: rx + rw - 14, y: yy, fill: col, 'font-size': 11.5, 'font-family': 'var(--mono)', 'font-weight': 600, 'text-anchor': 'end' }, v));
      });

      svgBox.innerHTML = '';
      svgBox.appendChild(svg);

      const kvNote = Y > Kheads
        ? (useKvBatch
          ? (cur.kvRep > 1.001
            ? `Because <i>Y</i> = ${Y} exceeds <i>K</i> &middot; <i>B</i> = ${Kheads * B}, 2D batch-sharding saturates at <i>Z</i> = ${B} and leaves <b>${cur.kvRep.toFixed(1)}x</b> residual KV replication (sequence sharding along <i>S</i> is needed to remove it).`
            : `Because <i>Y</i> = ${Y} exceeds <i>K</i> = ${Kheads} with sufficient batch <i>B</i> = ${B} &ge; <i>Y</i>/<i>K</i>, 2D batch-sharded KV (<code>KV[2, B_Z, S, K_Y, H]</code>) keeps KV replication at <b>1.0x</b> via two small activation <code>AllToAll</code>s.`)
          : `Because <i>Y</i> = ${Y} exceeds <i>K</i> = ${Kheads} without batch sharding, KV caches are replicated <b>${cur.kvRep.toFixed(1)}x</b>, flattening the teal KV HBM curve.`)
        : `Since <i>Y</i> = ${Y} &le; <i>K</i> = ${Kheads}, pure head sharding distributes KV caches cleanly with zero replication.`;
      readout.innerHTML = `<p><b>Distributed Decode (<i>Y</i> = ${Y}, <i>B</i> = ${B}, ${isInt8 ? 'int8' : 'bf16'}):</b> ${kvNote} Activation buffer is <b>${(actBytes / 1000).toFixed(1)} kB</b> (${(actBytes / Math.max(1, Y) / 1000).toFixed(1)} kB/shard vs TPU v5e's 45 kB/shard Appendix C cutoff), so ICI collectives are <b>${Y === 1 ? 'inactive' : latBound ? 'latency-bound at ' + cur.tIciLat.toFixed(1) + ' us' : 'bandwidth-bound at ' + cur.tIciBw.toFixed(1) + ' us'}</b>.</p>`;
    }

    function renderSpec() {
      const alpha = Number(rngAlpha.value);
      const K = Math.max(1, Number(rngSpecK.value) || 4);
      const c = Number(rngC.value) || 0.14;
      outAlpha.textContent = alpha.toFixed(2);
      outSpecK.textContent = String(K);
      outC.textContent = c.toFixed(2);

      const ks = Array.from({ length: 13 }, (_, i) => i);
      const pts = ks.map(k => {
        const et = expTokens(alpha, k);
        return { k, et, sp: et / (1 + k * c) };
      });
      let best = pts[0];
      pts.forEach(r => { if (r.sp > best.sp) best = r; });
      const cur = pts[Math.min(12, K)];

      const svg = el('svg', { viewBox: '0 0 880 330', role: 'img', 'aria-label': 'Speculative sampling speedup vs lookahead K' });
      svg.appendChild(el('rect', { x: 0, y: 0, width: 880, height: 330, fill: '#0b0e16', rx: 10 }));

      const px = 68, py = 38, pw = 456, ph = 240;
      const yMax = Math.max(2.0, Math.ceil((best.sp * 1.18) * 2) / 2);
      const mX = k => px + (k / 12) * pw;
      const mY = v => py + ph - (Math.min(yMax, v) / yMax) * ph;

      svg.appendChild(el('text', { x: px + pw / 2, y: 20, fill: '#e6eaf2', 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Speculative Speedup vs Lookahead K (alpha=${alpha.toFixed(2)}, c=${c.toFixed(2)})`));

      for (let i = 0; i <= 4; i++) {
        const yv = (yMax * i) / 4;
        const yy = mY(yv);
        svg.appendChild(el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: '#1d2230', 'stroke-width': 1 }));
        svg.appendChild(el('text', { x: px - 8, y: yy + 4, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)' }, `${yv.toFixed(1)}x`));
      }
      svg.appendChild(el('line', { x1: px, y1: mY(1.0), x2: px + pw, y2: mY(1.0), stroke: '#e06c75', 'stroke-width': 1.3, 'stroke-dasharray': '4,3' }));
      ks.forEach(k => {
        if (k % 2 === 0) {
          const xx = mX(k);
          svg.appendChild(el('text', { x: xx, y: py + ph + 16, fill: '#8b95ab', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, String(k)));
        }
      });
      svg.appendChild(el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: '#4c556a', 'stroke-width': 1.4 }));
      svg.appendChild(el('text', { x: px + pw / 2, y: py + ph + 36, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle' }, 'Draft Lookahead Tokens K'));
      svg.appendChild(el('text', { x: 18, y: py + ph / 2, fill: '#b5bfd4', 'font-size': 12, 'text-anchor': 'middle', transform: `rotate(-90 18 ${py + ph / 2})` }, 'Net Speedup (tok/s ratio)'));

      const d = pts.map((r, i) => `${i === 0 ? 'M' : 'L'}${mX(r.k).toFixed(1)},${mY(r.sp).toFixed(1)}`).join(' ');
      svg.appendChild(el('path', { d, fill: 'none', stroke: '#83c167', 'stroke-width': 2.8 }));
      pts.forEach(r => svg.appendChild(el('circle', { cx: mX(r.k), cy: mY(r.sp), r: 3.5, fill: '#83c167' })));

      // Mark optimal K* and current K
      svg.appendChild(el('circle', { cx: mX(best.k), cy: mY(best.sp), r: 6.5, fill: 'none', stroke: '#f0c674', 'stroke-width': 2.2 }));
      svg.appendChild(el('text', { x: mX(best.k), y: Math.max(py + 14, mY(best.sp) - 12), fill: '#f0c674', 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'middle' },
        `Opt K*=${best.k} (${best.sp.toFixed(2)}x)`));
      svg.appendChild(el('circle', { cx: mX(cur.k), cy: mY(cur.sp), r: 6, fill: '#ffff00', stroke: '#0b0e16', 'stroke-width': 2 }));

      // Right panel: Step breakdown & metrics
      const rx = 548, rw = 310;
      svg.appendChild(el('rect', { x: rx, y: 26, width: rw, height: 274, rx: 8, fill: '#111521', stroke: '#2a3348' }));
      svg.appendChild(el('text', { x: rx + 14, y: 50, fill: '#e6eaf2', 'font-size': 13, 'font-weight': 600 }, `Speculative Cycle at K = ${K}`));

      // Visual cycle time bar (Target=1.0 vs Draft=K*c)
      const bX = rx + 14, bW = rw - 28, bY = 66, bH = 24;
      const totCost = 1 + K * c;
      const tW = (1 / totCost) * bW;
      svg.appendChild(el('rect', { x: bX, y: bY, width: tW, height: bH, rx: 3, fill: '#b189c6' }));
      svg.appendChild(el('rect', { x: bX + tW, y: bY, width: bW - tW, height: bH, rx: 3, fill: '#58c4dd' }));
      svg.appendChild(el('text', { x: bX, y: bY + bH + 18, fill: '#b189c6', 'font-size': 11 }, `Target verify: 1.00`));
      svg.appendChild(el('text', { x: bX + bW, y: bY + bH + 18, fill: '#58c4dd', 'font-size': 11, 'text-anchor': 'end' }, `Draft (K*c): ${(K * c).toFixed(2)}`));

      const rowsSpec = [
        ['Accept rate alpha', alpha.toFixed(2), '#83c167'],
        ['Expected tokens / step', `${cur.et.toFixed(2)} tok`, '#f0c674'],
        ['Cycle time / target step', `${totCost.toFixed(2)}x`, '#58c4dd'],
        ['Net speedup at K', `${cur.sp.toFixed(2)}x`, cur.sp >= 1 ? '#83c167' : '#e06c75'],
        ['Optimal lookahead K*', `${best.k} (${best.sp.toFixed(2)}x)`, '#f0c674'],
        ['Target distribution', 'Exact (0 TV bias)', '#5cd0b3'],
      ];
      rowsSpec.forEach(([k, v, col], idx) => {
        const yy = 136 + idx * 27;
        svg.appendChild(el('text', { x: rx + 14, y: yy, fill: '#b5bfd4', 'font-size': 11.5 }, k));
        svg.appendChild(el('text', { x: rx + rw - 14, y: yy, fill: col, 'font-size': 11.5, 'font-family': 'var(--mono)', 'font-weight': 600, 'text-anchor': 'end' }, v));
      });

      svgBox.innerHTML = '';
      svgBox.appendChild(svg);

      readout.innerHTML = `<p><b>Speculative Decoding (&alpha; = ${alpha.toFixed(2)}, <i>K</i> = ${K}, <i>c</i> = ${c.toFixed(2)}):</b> Each verification cycle yields <b>${cur.et.toFixed(2)} exact target tokens</b> on average in <b>${totCost.toFixed(2)}x</b> the wall time of one target step, for a net speedup of <b>${cur.sp.toFixed(2)}x</b>. Peak speedup of <b>${best.sp.toFixed(2)}x</b> occurs at <b><i>K</i>* = ${best.k}</b>${cur.sp < 1 ? ' (at this low acceptance rate, drafting costs more than it saves)' : ''}.</p>`;
    }

    function render() {
      if (mode === 'tp') renderTp(); else renderSpec();
    }

    btnModeTp.addEventListener('click', () => {
      mode = 'tp';
      btnModeTp.setAttribute('aria-pressed', 'true');
      btnModeSpec.setAttribute('aria-pressed', 'false');
      grpTp.style.display = '';
      grpSpec.style.display = 'none';
      render();
    });
    btnModeSpec.addEventListener('click', () => {
      mode = 'spec';
      btnModeTp.setAttribute('aria-pressed', 'false');
      btnModeSpec.setAttribute('aria-pressed', 'true');
      grpTp.style.display = 'none';
      grpSpec.style.display = '';
      render();
    });
    btnKvBatch.addEventListener('click', () => {
      useKvBatch = !useKvBatch;
      btnKvBatch.setAttribute('aria-pressed', String(useKvBatch));
      btnKvBatch.textContent = useKvBatch ? '2D Batch-Sharded KV (Zero Dup)' : 'Naive Head-Only KV (Replicates Y>K)';
      render();
    });
    [rngY, selK, rngB, selPrec, rngAlpha, rngSpecK, rngC].forEach(c => c.addEventListener('input', render));
    render();
  }

  mountParetoWidget();
  mountDistWidget();
})();
