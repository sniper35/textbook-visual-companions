/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 8.
 * Reads verified LLaMA 3-70B and TPU specifications from window.CH08 (assets/ch08-data.js).
 */
(function () {
  'use strict';
  const D = window.CH08 || {};

  const TPU_HW = {
    v5e: { name: 'TPU v5e', hbm: 16e9, hbmBw: 8.1e11, bf16: 1.97e14, int8: 3.94e14, iciBidi: 9.0e10, hop: 1e-6, usdHr: 1.20 },
    v5p: { name: 'TPU v5p', hbm: 96e9, hbmBw: 2.8e12, bf16: 4.59e14, int8: 9.18e14, iciBidi: 1.8e11, hop: 1e-6, usdHr: 4.20 },
    v6e: { name: 'TPU v6e', hbm: 32e9, hbmBw: 1.6e12, bf16: 9.20e14, int8: 1.84e15, iciBidi: 1.8e11, hop: 1e-6, usdHr: 2.70 },
  };

  const CFG = {
    L: 80, D: 8192, F: 28672, N: 64, K: 8, H: 128, V: 128256,
    totalParams: 70553706496,
  };

  const PREC = {
    w8a16: { label: 'int8 W + bf16 FLOPs', wB: 1.0, kvB: 1.0, cMode: 'bf16' },
    bf16:  { label: 'bf16 W + bf16 FLOPs', wB: 2.0, kvB: 2.0, cMode: 'bf16' },
    w8a8:  { label: 'int8 W + int8 OPs',   wB: 1.0, kvB: 1.0, cMode: 'int8' },
    w4a16: { label: 'int4 W + bf16 FLOPs', wB: 0.5, kvB: 0.5, cMode: 'bf16' },
  };

  const COL = {
    comp: '#83c167',
    comm: '#fc6255',
    weight: '#b189c6',
    act: '#58c4dd',
    ici: '#ff862f',
    axisX: '#5cd0b3',
    axisY: '#f0ac5f',
    opt: '#c55f73',
    hi: '#ffff00',
    grid: '#232836',
    axis: '#7d8699',
    text: '#e6eaf2',
    muted: '#9ca5b8',
    panel: '#12151e',
  };

  const SLICE_COL = {
    4: '#b189c6',
    8: '#5cd0b3',
    16: '#83c167',
    32: '#58c4dd',
    64: '#f0ac5f',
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

  function factor2D(n) {
    if (n <= 1) return [1, 1];
    let r = 1, best = [1, n];
    while (r * r <= n) {
      if (n % r === 0) best = [r, n / r];
      r *= 2;
    }
    return best;
  }

  function evalDecode(tpuKey, precKey, Yraw, Braw, Sraw, repKv, includeIci, headroomFrac) {
    const hw = TPU_HW[tpuKey] || TPU_HW.v5e;
    const pr = PREC[precKey] || PREC.w8a16;
    const Y = Math.max(1, Math.round(Yraw));
    const B = Math.max(1, Math.round(Braw));
    const S = Math.max(1, Math.round(Sraw));
    const hr = Math.max(0, Math.min(0.5, headroomFrac || 0));

    const cFlops = pr.cMode === 'int8' ? hw.int8 : hw.bf16;
    const kvTok = 2 * CFG.L * CFG.K * CFG.H * pr.kvB;
    const kvRep = repKv ? Math.max(1, Y / CFG.K) : 1;

    const paramBytes = CFG.totalParams * pr.wB;
    const kvBytes = B * S * kvTok * kvRep;
    const availHbm = Y * hw.hbm * (1 - hr);
    const usedHbm = paramBytes + kvBytes;
    const oom = usedHbm > availHbm;

    const paramMs = (paramBytes / (Y * hw.hbmBw)) * 1e3;
    const kvMs = (kvBytes / (Y * hw.hbmBw)) * 1e3;
    const flopsMs = ((2 * CFG.totalParams * B) / (Y * cFlops)) * 1e3;
    const mlpMs = Math.max(paramMs, flopsMs);

    let iciMs = 0;
    if (Y > 1) {
      const [rx, ry] = factor2D(Y);
      // An axis is a ring only at 16 chips (v5e, v6e) or on slices of 4x4x4 and up (v5p); else an open line.
      let bwIn = 0, hops = 0;
      for (const m of [rx, ry]) {
        if (m < 2) continue;
        const wraps = tpuKey === 'v5p' ? Y >= 64 : m === 16;
        bwIn += hw.iciBidi * (wraps ? 1 : 0.5);
        hops += wraps ? m / 2 : m - 1;
      }
      const bwS = (2 * CFG.L * 2 * ((Y - 1) / Y) * (2 * B * CFG.D)) / bwIn;
      const latS = 2 * CFG.L * 2 * hops * hw.hop;
      iciMs = Math.max(bwS, latS) * 1e3;
    }

    const totalMs = mlpMs + kvMs + (includeIci ? iciMs : 0);
    const tokSChip = (B / (totalMs / 1e3)) / Y;
    const qpsChip = tokSChip / 512;
    const bCrit = (cFlops / hw.hbmBw) * (pr.wB / 2);

    return {
      Y, B, S, kvRep, oom,
      paramGbChip: paramBytes / Y / 1e9,
      kvGbChip: kvBytes / Y / 1e9,
      usedGbChip: usedHbm / Y / 1e9,
      capGbChip: hw.hbm / 1e9,
      availGbChip: availHbm / Y / 1e9,
      paramMs, kvMs, flopsMs, mlpMs, iciMs, totalMs,
      tokSChip, qpsChip, bCrit,
      computeBound: flopsMs >= paramMs,
    };
  }

  function maxBatchForSlice(tpuKey, precKey, Yraw, Sraw, repKv, headroomFrac) {
    const hw = TPU_HW[tpuKey] || TPU_HW.v5e;
    const pr = PREC[precKey] || PREC.w8a16;
    const Y = Math.max(1, Math.round(Yraw));
    const S = Math.max(1, Math.round(Sraw));
    const hr = Math.max(0, Math.min(0.5, headroomFrac || 0));
    const avail = Y * hw.hbm * (1 - hr);
    const rem = avail - CFG.totalParams * pr.wB;
    if (rem <= 0) return 0;
    const kvTok = 2 * CFG.L * CFG.K * CFG.H * pr.kvB;
    const kvRep = repKv ? Math.max(1, Y / CFG.K) : 1;
    return Math.floor(rem / (S * kvTok * kvRep));
  }

  // =========================================================================
  // WIDGET 1: LLaMA 3-70B Latency-Throughput Pareto Frontier Explorer
  // =========================================================================
  function initParetoExplorer() {
    const root = document.getElementById('w-pareto-explorer');
    if (root === null) return;

    const selTpu = root.querySelector('#w1-tpu');
    const selPrec = root.querySelector('#w1-prec');
    const rngSeq = root.querySelector('#w1-seq');
    const outSeq = root.querySelector('#w1-seq-out');
    const rngSla = root.querySelector('#w1-sla');
    const outSla = root.querySelector('#w1-sla-out');
    const chkRep = root.querySelector('#w1-rep');
    const chkIci = root.querySelector('#w1-ici');
    const sliceBtns = Array.from(root.querySelectorAll('[data-w1-slice]'));
    const presetBtns = Array.from(root.querySelectorAll('[data-w1-preset]'));
    const svg = root.querySelector('#w1-svg');
    const readout = root.querySelector('#w1-readout');

    const seqStops = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
    const activeSlices = new Set([8, 16, 32]);

    function syncSliceBtns() {
      sliceBtns.forEach(btn => {
        const y = Number(btn.getAttribute('data-w1-slice'));
        const on = activeSlices.has(y);
        btn.setAttribute('aria-pressed', on ? 'true' : 'false');
        btn.classList.toggle('on', on);
      });
    }

    function render() {
      const tpuKey = selTpu.value;
      const precKey = selPrec.value;
      const S = seqStops[Number(rngSeq.value)] || 8192;
      const slaMs = Number(rngSla.value);
      const repKv = chkRep.checked;
      const includeIci = chkIci.checked;

      outSeq.textContent = `${S / 1024}K`;
      outSla.textContent = `${slaMs} ms`;

      clear(svg);
      const W = 900, H = 376;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

      // Left plot: Pareto frontier (log-log)
      const lx = 70, ly = 36, lw = 490, lh = 280;
      const xMin = 1.0, xMax = 100.0;
      const yMin = 5.0, yMax = 5000.0;
      const X = v => lx + (Math.log10(Math.max(xMin, Math.min(xMax, v))) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin)) * lw;
      const Yp = v => ly + lh - (Math.log10(Math.max(yMin, Math.min(yMax, v))) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin)) * lh;

      svg.appendChild(svgEl('rect', { x: 10, y: 8, width: 566, height: 358, rx: 8, fill: COL.panel, stroke: COL.grid }));
      svg.appendChild(svgEl('text', { x: 293, y: 26, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Latency-Throughput Pareto Frontier (${TPU_HW[tpuKey].name}, ${PREC[precKey].label}, S=${S / 1024}K)`));

      // Grid & ticks
      [1, 2, 5, 10, 20, 40, 80].forEach(xv => {
        const px = X(xv);
        svg.appendChild(svgEl('line', { x1: px, y1: ly, x2: px, y2: ly + lh, stroke: COL.grid, 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', { x: px, y: ly + lh + 16, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, `${xv}`));
      });
      [10, 50, 200, 1000, 4000].forEach(yv => {
        const py = Yp(yv);
        svg.appendChild(svgEl('line', { x1: lx, y1: py, x2: lx + lw, y2: py, stroke: COL.grid, 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', { x: lx - 8, y: py + 4, fill: COL.muted, 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)' }, `${yv}`));
      });
      svg.appendChild(svgEl('line', { x1: lx, y1: ly + lh, x2: lx + lw, y2: ly + lh, stroke: COL.axis, 'stroke-width': 1.4 }));
      svg.appendChild(svgEl('line', { x1: lx, y1: ly, x2: lx, y2: ly + lh, stroke: COL.axis, 'stroke-width': 1.4 }));
      svg.appendChild(svgEl('text', { x: lx + lw / 2, y: ly + lh + 34, fill: COL.muted, 'font-size': 12, 'text-anchor': 'middle' }, 'Per-Token Latency (ms, log scale)'));
      svg.appendChild(svgEl('text', { x: 22, y: ly + lh / 2, fill: COL.muted, 'font-size': 12, 'text-anchor': 'middle', transform: `rotate(-90 22 ${ly + lh / 2})` }, 'Throughput (tokens / s / chip)'));

      // SLA vertical line
      const slaX = X(slaMs);
      svg.appendChild(svgEl('line', { x1: slaX, y1: ly, x2: slaX, y2: ly + lh, stroke: COL.hi, 'stroke-width': 1.8, 'stroke-dasharray': '5 4' }));
      svg.appendChild(svgEl('text', { x: Math.min(lx + lw - 42, slaX + 6), y: ly + 14, fill: COL.hi, 'font-size': 11, 'font-weight': 600 }, `SLA ${slaMs} ms`));

      const batchSamples = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 120, 128, 160, 192, 240, 256, 320, 384, 512, 768, 1024];
      const sortedSlices = Array.from(activeSlices).sort((a, b) => a - b);

      let bestPoint = null;
      const sliceSummaries = [];

      sortedSlices.forEach((Y, idx) => {
        const col = SLICE_COL[Y] || COL.act;
        const bMax = maxBatchForSlice(tpuKey, precKey, Y, S, repKv, 0);
        if (bMax < 1) {
          sliceSummaries.push({ Y, oom: true });
          return;
        }
        const bs = Array.from(new Set(batchSamples.filter(b => b <= bMax).concat([bMax]))).sort((a, b) => a - b);
        const pts = [];
        let sliceBest = null;

        bs.forEach(B => {
          const m = evalDecode(tpuKey, precKey, Y, B, S, repKv, includeIci, 0);
          pts.push(m);
          if (m.totalMs <= slaMs && (sliceBest === null || m.tokSChip > sliceBest.tokSChip)) {
            sliceBest = m;
          }
        });

        // Also refine exact integer B right under the SLA boundary via binary search
        let lo = 1, hi = Math.min(bMax, 2048);
        while (lo <= hi) {
          const mid = Math.floor((lo + hi) / 2);
          const m = evalDecode(tpuKey, precKey, Y, mid, S, repKv, includeIci, 0);
          if (m.totalMs <= slaMs) {
            if (sliceBest === null || m.tokSChip > sliceBest.tokSChip) sliceBest = m;
            lo = mid + 1;
          } else {
            hi = mid - 1;
          }
        }

        if (sliceBest !== null && (bestPoint === null || sliceBest.tokSChip > bestPoint.tokSChip)) {
          bestPoint = sliceBest;
        }
        sliceSummaries.push({ Y, oom: false, bMax, best: sliceBest, last: pts[pts.length - 1] });

        // Draw polyline
        const dPath = pts.map((m, i) => `${i === 0 ? 'M' : 'L'}${X(m.totalMs).toFixed(1)},${Yp(m.tokSChip).toFixed(1)}`).join(' ');
        svg.appendChild(svgEl('path', { d: dPath, fill: 'none', stroke: col, 'stroke-width': 2.5 }));
        // Mark HBM wall endpoint
        const last = pts[pts.length - 1];
        svg.appendChild(svgEl('circle', { cx: X(last.totalMs), cy: Yp(last.tokSChip), r: 4, fill: COL.comm, stroke: '#0c0e14', 'stroke-width': 1 }));
        // Legend pill inside top-left
        const legX = lx + 10 + idx * 78;
        svg.appendChild(svgEl('line', { x1: legX, y1: ly + 14, x2: legX + 16, y2: ly + 14, stroke: col, 'stroke-width': 3 }));
        svg.appendChild(svgEl('text', { x: legX + 20, y: ly + 18, fill: col, 'font-size': 11, 'font-weight': 600, 'font-family': 'var(--mono)' }, `Y=${Y}`));
      });

      if (bestPoint !== null) {
        svg.appendChild(svgEl('circle', { cx: X(bestPoint.totalMs), cy: Yp(bestPoint.tokSChip), r: 6.5, fill: COL.hi, stroke: '#0c0e14', 'stroke-width': 1.8 }));
      }

      // Right panel: Breakdown & HBM bar for optimal SLA operating point
      const rx = 588, ry = 8, rw = 302, rh = 358;
      svg.appendChild(svgEl('rect', { x: rx, y: ry, width: rw, height: rh, rx: 8, fill: COL.panel, stroke: COL.grid }));
      svg.appendChild(svgEl('text', { x: rx + rw / 2, y: 26, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        'Best Feasible Point Under SLA'));

      if (bestPoint === null) {
        svg.appendChild(svgEl('text', { x: rx + rw / 2, y: 150, fill: COL.comm, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
          'No selected slice fits SLA and HBM'));
        svg.appendChild(svgEl('text', { x: rx + rw / 2, y: 174, fill: COL.muted, 'font-size': 11.5, 'text-anchor': 'middle' },
          'Enable larger Y, raise SLA, or quantize'));
      } else {
        const bp = bestPoint;
        svg.appendChild(svgEl('text', { x: rx + rw / 2, y: 50, fill: COL.hi, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
          `Y=${bp.Y} chips, B=${bp.B}  (${bp.tokSChip.toFixed(1)} tok/s/chip)`));

        // Component bars (Param, FLOPs, KV, ICI)
        const comps = [
          { lbl: 'Weight HBM', val: bp.paramMs, col: COL.weight },
          { lbl: 'MLP FLOPs', val: bp.flopsMs, col: COL.comp },
          { lbl: 'KV HBM', val: bp.kvMs, col: COL.axisX },
          { lbl: includeIci ? 'ICI AllReduce' : 'ICI (off)', val: includeIci ? bp.iciMs : 0, col: COL.ici },
        ];
        const maxBarMs = Math.max(slaMs, bp.totalMs, 1);
        comps.forEach((c, idx) => {
          const y = 78 + idx * 38;
          const bw = Math.min(116, Math.max(2, (c.val / maxBarMs) * 116));
          svg.appendChild(svgEl('text', { x: rx + 14, y: y + 14, fill: c.col, 'font-size': 11.5, 'font-weight': 600 }, c.lbl));
          svg.appendChild(svgEl('rect', { x: rx + 102, y: y + 2, width: bw, height: 18, rx: 3, fill: c.col, 'fill-opacity': 0.38, stroke: c.col, 'stroke-width': 1.2 }));
          svg.appendChild(svgEl('text', { x: rx + rw - 12, y: y + 15, fill: COL.text, 'font-size': 11, 'text-anchor': 'end', 'font-family': 'var(--mono)' }, `${c.val.toFixed(2)} ms`));
        });

        // Total latency bar vs SLA
        const totY = 238;
        const totW = Math.min(270, (bp.totalMs / maxBarMs) * 240);
        svg.appendChild(svgEl('text', { x: rx + 14, y: totY, fill: COL.text, 'font-size': 11.5, 'font-weight': 600 },
          `Step Total: ${bp.totalMs.toFixed(2)} ms / ${slaMs} ms SLA`));
        svg.appendChild(svgEl('rect', { x: rx + 14, y: totY + 8, width: 274, height: 16, rx: 3, fill: '#191d28', stroke: COL.grid }));
        svg.appendChild(svgEl('rect', { x: rx + 14, y: totY + 8, width: Math.min(274, (bp.totalMs / slaMs) * 274), height: 16, rx: 3, fill: COL.act, 'fill-opacity': 0.55 }));

        // Per-chip HBM gauge
        const hbmY = 294;
        const pct = Math.min(100, (bp.usedGbChip / bp.capGbChip) * 100);
        const wPx = (bp.paramGbChip / bp.capGbChip) * 274;
        const kvPx = Math.min(274 - wPx, (bp.kvGbChip / bp.capGbChip) * 274);
        svg.appendChild(svgEl('text', { x: rx + 14, y: hbmY, fill: COL.text, 'font-size': 11.5, 'font-weight': 600 },
          `Per-Chip HBM: ${bp.usedGbChip.toFixed(2)} / ${bp.capGbChip.toFixed(0)} GB (${pct.toFixed(0)}%)`));
        svg.appendChild(svgEl('rect', { x: rx + 14, y: hbmY + 8, width: 274, height: 18, rx: 3, fill: '#191d28', stroke: COL.grid }));
        svg.appendChild(svgEl('rect', { x: rx + 14, y: hbmY + 8, width: Math.max(2, wPx), height: 18, rx: 3, fill: COL.weight, 'fill-opacity': 0.55 }));
        svg.appendChild(svgEl('rect', { x: rx + 14 + wPx, y: hbmY + 8, width: Math.max(0, kvPx), height: 18, rx: 2, fill: COL.axisX, 'fill-opacity': 0.55 }));
        svg.appendChild(svgEl('text', { x: rx + 14, y: hbmY + 42, fill: COL.muted, 'font-size': 11, 'font-family': 'var(--mono)' },
          `W: ${bp.paramGbChip.toFixed(1)} GB  |  KV: ${bp.kvGbChip.toFixed(1)} GB${bp.kvRep > 1 ? ` (${bp.kvRep}x rep)` : ''}`));
      }

      // Readout strictly wrapped in <p>...</p>
      if (bestPoint === null) {
        const oomList = sliceSummaries.filter(s => s.oom).map(s => `Y=${s.Y}`).join(', ');
        readout.innerHTML = `<p><b>Infeasible under current SLA (${slaMs} ms) and HBM limit.</b> ${oomList ? `OOM slices: ${oomList}. ` : ''}Enable a larger slice count, raise the latency SLA, or switch to int8/int4 precision.</p>`;
      } else {
        const bp = bestPoint;
        const regime = bp.computeBound ? 'MLP compute-bound' : 'MLP weight-bandwidth-bound';
        const kvNote = bp.kvMs > bp.flopsMs ? 'KV loading exceeds MLP FLOPs.' : 'MLP FLOPs still exceed KV loading.';
        const repNote = bp.kvRep > 1 ? ` <b>Warning:</b> naive head TP replicates KV heads ${bp.kvRep.toFixed(0)}&times; because Y=${bp.Y} &gt; K=8.` : '';
        readout.innerHTML = `<p><b>Optimal operating point:</b> <code>Y = ${bp.Y}</code> chips at batch <code>B = ${bp.B}</code> achieves <b>${bp.tokSChip.toFixed(1)} tok/s/chip</b> (${bp.qpsChip.toFixed(2)} QPS/chip at 512 decode tokens) with <b>${bp.totalMs.toFixed(2)} ms/tok</b> latency and ${bp.usedGbChip.toFixed(2)}/${bp.capGbChip.toFixed(0)} GB HBM/chip. Regime: ${regime} (<i>B</i><sub>crit</sub> = ${bp.bCrit.toFixed(1)}); ${kvNote}${repNote}</p>`;
      }
    }

    sliceBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const y = Number(btn.getAttribute('data-w1-slice'));
        if (activeSlices.has(y)) {
          if (activeSlices.size > 1) activeSlices.delete(y);
        } else {
          activeSlices.add(y);
        }
        syncSliceBtns();
        render();
      });
    });

    presetBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-w1-preset');
        activeSlices.clear();
        if (mode === 'book2k') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; rngSeq.value = '1'; rngSla.value = '15';
          chkRep.checked = false; chkIci.checked = false;
          [8, 16, 32].forEach(y => activeSlices.add(y));
        } else if (mode === 'book8k') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; rngSeq.value = '3'; rngSla.value = '20';
          chkRep.checked = false; chkIci.checked = false;
          [8, 16, 32].forEach(y => activeSlices.add(y));
        } else if (mode === 'oom32k') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; rngSeq.value = '5'; rngSla.value = '25';
          chkRep.checked = true; chkIci.checked = true;
          [8, 16, 32, 64].forEach(y => activeSlices.add(y));
        } else if (mode === 'v6e') {
          selTpu.value = 'v6e'; selPrec.value = 'w8a16'; rngSeq.value = '3'; rngSla.value = '10';
          chkRep.checked = false; chkIci.checked = false;
          [4, 8, 16].forEach(y => activeSlices.add(y));
        }
        syncSliceBtns();
        render();
      });
    });

    [selTpu, selPrec, rngSeq, rngSla, chkRep, chkIci].forEach(el => {
      el.addEventListener('input', render);
      el.addEventListener('change', render);
    });

    syncSliceBtns();
    render();
  }

  // =========================================================================
  // WIDGET 2: Disaggregated Prefill-Decode Cluster Sizing & HBM Budget Lab
  // =========================================================================
  function initDisaggLab() {
    const root = document.getElementById('w-disagg-lab');
    if (root === null) return;

    const selTpu = root.querySelector('#w2-tpu');
    const selPrec = root.querySelector('#w2-prec');
    const selPChips = root.querySelector('#w2-pchips');
    const selDChips = root.querySelector('#w2-dchips');
    const rngP = root.querySelector('#w2-prompt');
    const outP = root.querySelector('#w2-prompt-out');
    const rngG = root.querySelector('#w2-gen');
    const outG = root.querySelector('#w2-gen-out');
    const rngQps = root.querySelector('#w2-qps');
    const outQps = root.querySelector('#w2-qps-out');
    const rngMfu = root.querySelector('#w2-mfu');
    const outMfu = root.querySelector('#w2-mfu-out');
    const rngHead = root.querySelector('#w2-headroom');
    const outHead = root.querySelector('#w2-headroom-out');
    const presets = Array.from(root.querySelectorAll('[data-w2-preset]'));
    const svg = root.querySelector('#w2-svg');
    const readout = root.querySelector('#w2-readout');

    const pStops = [1024, 2048, 4096, 8192, 16384, 32768];
    const gStops = [128, 256, 512, 1024, 2048, 4096];

    function render() {
      const tpuKey = selTpu.value;
      const hw = TPU_HW[tpuKey] || TPU_HW.v5e;
      const precKey = selPrec.value;
      const pr = PREC[precKey] || PREC.bf16;
      const Np = Number(selPChips.value);
      const Nd = Number(selDChips.value);
      const P = pStops[Number(rngP.value)] || 8192;
      const G = gStops[Number(rngG.value)] || 512;
      const targetQps = Number(rngQps.value);
      const mfu = Number(rngMfu.value) / 100.0;
      const headroom = Number(rngHead.value) / 100.0;

      outP.textContent = `${P / 1024}K`;
      outG.textContent = `${G}`;
      outQps.textContent = `${targetQps} QPS`;
      outMfu.textContent = `${Math.round(mfu * 100)}%`;
      outHead.textContent = `${Math.round(headroom * 100)}%`;

      // Prefill calculation (linear + causal attention)
      const cFlops = pr.cMode === 'int8' ? hw.int8 : hw.bf16;
      const linFlops = 2 * CFG.totalParams * P;
      const attnFlops = 2 * CFG.L * P * P * CFG.D;
      const prefillLinS = linFlops / (Np * cFlops * mfu);
      const prefillTotS = (linFlops + attnFlops) / (Np * cFlops * mfu);
      const prefillWeightsOom = (CFG.totalParams * pr.wB) > (Np * hw.hbm * (1 - headroom));

      // Decode server sizing: pick max fitting batch B at total sequence length P (matching Ch 8)
      const bMax = maxBatchForSlice(tpuKey, precKey, Nd, P, false, headroom);
      const decodeOom = bMax < 1;
      const B = Math.max(1, bMax);
      const dec = evalDecode(tpuKey, precKey, Nd, B, P, false, false, headroom);
      const decStepS = dec.totalMs / 1e3;

      const pQpsPerSrv = 1.0 / prefillTotS;
      const dQpsPerSrv = decodeOom ? 0 : (B / (decStepS * G));
      const ratioPG = dQpsPerSrv > 0 ? (dQpsPerSrv / pQpsPerSrv) : 0;

      const nPreSrv = Math.max(1, Math.ceil(targetQps / pQpsPerSrv));
      const nDecSrv = dQpsPerSrv > 0 ? Math.max(1, Math.ceil(targetQps / dQpsPerSrv)) : 0;
      const totalChips = nPreSrv * Np + nDecSrv * Nd;
      const usdPerHr = totalChips * hw.usdHr;
      const kvPerSeqGb = (P * 2 * CFG.L * CFG.K * CFG.H * pr.kvB) / 1e9;
      const kvLinkGbS = kvPerSeqGb * targetQps;
      const evictTokStep = decodeOom ? 0 : (B * (P + G) / G);

      clear(svg);
      const W = 900, H = 354;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

      // Left panel: Decode slice per-chip HBM breakdown
      svg.appendChild(svgEl('rect', { x: 10, y: 8, width: 320, height: 338, rx: 8, fill: COL.panel, stroke: COL.grid }));
      svg.appendChild(svgEl('text', { x: 170, y: 28, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Decode Slice HBM / Chip (${Nd} x ${hw.name})`));

      const capGb = hw.hbm / 1e9;
      const wGb = (CFG.totalParams * pr.wB) / Nd / 1e9;
      const hrGb = capGb * headroom;
      const kvGb = decodeOom ? 0 : dec.kvGbChip;
      const barX = 112, barY = 56, barW = 116, barH = 216;

      // Full HBM container
      svg.appendChild(svgEl('rect', { x: barX, y: barY, width: barW, height: barH, rx: 5, fill: '#191d28', stroke: decodeOom ? COL.comm : COL.axis, 'stroke-width': 1.6 }));
      svg.appendChild(svgEl('text', { x: barX + barW / 2, y: barY - 8, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, `${capGb.toFixed(0)} GB HBM`));

      const hW = Math.min(barH, (wGb / capGb) * barH);
      const hKv = Math.min(Math.max(0, barH - hW), (kvGb / capGb) * barH);
      const hHr = Math.min(Math.max(0, barH - hW - hKv), (hrGb / capGb) * barH);

      // Draw stacked bottom-up: Weights, KV, Activation headroom
      svg.appendChild(svgEl('rect', { x: barX + 2, y: barY + barH - hW, width: barW - 4, height: Math.max(2, hW), fill: COL.weight, 'fill-opacity': 0.52 }));
      if (hKv > 1) {
        svg.appendChild(svgEl('rect', { x: barX + 2, y: barY + barH - hW - hKv, width: barW - 4, height: hKv, fill: COL.axisX, 'fill-opacity': 0.52 }));
      }
      if (hHr > 1) {
        svg.appendChild(svgEl('rect', { x: barX + 2, y: barY + 2, width: barW - 4, height: hHr, fill: COL.opt, 'fill-opacity': 0.45 }));
      }

      // Labels beside HBM stack
      svg.appendChild(svgEl('text', { x: barX + barW + 10, y: barY + barH - hW / 2 + 4, fill: COL.weight, 'font-size': 11, 'font-family': 'var(--mono)' }, `W: ${wGb.toFixed(1)}G`));
      if (hKv > 12) {
        svg.appendChild(svgEl('text', { x: barX + barW + 10, y: barY + barH - hW - hKv / 2 + 4, fill: COL.axisX, 'font-size': 11, 'font-family': 'var(--mono)' }, `KV: ${kvGb.toFixed(1)}G`));
      }
      if (hHr > 10) {
        svg.appendChild(svgEl('text', { x: barX + barW + 10, y: barY + hHr / 2 + 6, fill: COL.opt, 'font-size': 11, 'font-family': 'var(--mono)' }, `Act: ${hrGb.toFixed(1)}G`));
      }

      svg.appendChild(svgEl('text', { x: 170, y: 298, fill: decodeOom ? COL.comm : COL.hi, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        decodeOom ? 'OOM: weights exceed HBM' : `Max Batch B = ${B} (${dec.totalMs.toFixed(1)} ms/step)`));
      svg.appendChild(svgEl('text', { x: 170, y: 320, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        decodeOom ? 'Increase decode slice size' : `Eviction: ${evictTokStep.toFixed(1)} KV tok/step`));

      // Right panel: Disaggregated Prefill -> Decode cluster flow diagram
      const rx = 344, rw = 546;
      svg.appendChild(svgEl('rect', { x: rx, y: 8, width: rw, height: 338, rx: 8, fill: COL.panel, stroke: COL.grid }));
      svg.appendChild(svgEl('text', { x: rx + rw / 2, y: 28, fill: COL.text, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle' },
        `Disaggregated Cluster for ${targetQps} QPS (P=${P / 1024}K, G=${G})`));

      // Prefill pool box
      const pColor = prefillWeightsOom ? COL.comm : COL.comp;
      svg.appendChild(svgEl('rect', { x: rx + 20, y: 52, width: 178, height: 158, rx: 7, fill: pColor, 'fill-opacity': 0.12, stroke: pColor, 'stroke-width': 1.6 }));
      svg.appendChild(svgEl('text', { x: rx + 109, y: 74, fill: pColor, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'middle' }, 'Prefill Pool'));
      svg.appendChild(svgEl('text', { x: rx + 109, y: 102, fill: COL.text, 'font-size': 18, 'font-weight': 700, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        `${nPreSrv} srv (${nPreSrv * Np} chips)`));
      svg.appendChild(svgEl('text', { x: rx + 109, y: 128, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        `TTFT: ${prefillTotS.toFixed(2)} s (${prefillLinS.toFixed(2)} lin)`));
      svg.appendChild(svgEl('text', { x: rx + 109, y: 148, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        `${pQpsPerSrv.toFixed(2)} QPS / srv`));
      svg.appendChild(svgEl('text', { x: rx + 109, y: 174, fill: prefillWeightsOom ? COL.comm : COL.comp, 'font-size': 11, 'text-anchor': 'middle' },
        prefillWeightsOom ? 'Prefill slice OOM' : `Cap: ${(nPreSrv * pQpsPerSrv).toFixed(1)} QPS`));

      // Transfer arrow
      svg.appendChild(svgEl('line', { x1: rx + 206, y1: 130, x2: rx + 332, y2: 130, stroke: COL.ici, 'stroke-width': 2.6 }));
      svg.appendChild(svgEl('polygon', { points: `${rx + 338},130 ${rx + 328},124 ${rx + 328},136`, fill: COL.ici }));
      svg.appendChild(svgEl('text', { x: rx + 272, y: 112, fill: COL.ici, 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'middle' }, 'KV Transfer'));
      svg.appendChild(svgEl('text', { x: rx + 272, y: 150, fill: COL.text, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, `${kvPerSeqGb.toFixed(2)} GB/seq`));
      svg.appendChild(svgEl('text', { x: rx + 272, y: 168, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' }, `${kvLinkGbS.toFixed(1)} GB/s total`));

      // Decode pool box
      const dColor = decodeOom ? COL.comm : COL.axisX;
      svg.appendChild(svgEl('rect', { x: rx + 346, y: 52, width: 180, height: 158, rx: 7, fill: dColor, 'fill-opacity': 0.12, stroke: dColor, 'stroke-width': 1.6 }));
      svg.appendChild(svgEl('text', { x: rx + 436, y: 74, fill: dColor, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'middle' }, 'Decode Pool'));
      svg.appendChild(svgEl('text', { x: rx + 436, y: 102, fill: COL.text, 'font-size': 18, 'font-weight': 700, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        decodeOom ? 'OOM' : `${nDecSrv} srv (${nDecSrv * Nd} chips)`));
      svg.appendChild(svgEl('text', { x: rx + 436, y: 128, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        decodeOom ? 'Weights too large' : `Step: ${dec.totalMs.toFixed(1)} ms (B=${B})`));
      svg.appendChild(svgEl('text', { x: rx + 436, y: 148, fill: COL.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'var(--mono)' },
        decodeOom ? '0 QPS / srv' : `${dQpsPerSrv.toFixed(2)} QPS / srv`));
      svg.appendChild(svgEl('text', { x: rx + 436, y: 174, fill: dColor, 'font-size': 11, 'text-anchor': 'middle' },
        decodeOom ? 'Pick larger slice' : `Cap: ${(nDecSrv * dQpsPerSrv).toFixed(1)} QPS`));

      // Bottom summary strip inside right panel
      svg.appendChild(svgEl('rect', { x: rx + 20, y: 228, width: 506, height: 102, rx: 6, fill: '#171b26', stroke: COL.grid }));
      const chipSplitPct = totalChips > 0 ? (100 * (nPreSrv * Np) / totalChips).toFixed(0) : '0';
      svg.appendChild(svgEl('text', { x: rx + 36, y: 254, fill: COL.hi, 'font-size': 12.5, 'font-weight': 600, 'font-family': 'var(--mono)' },
        decodeOom ? 'Steady-state ratio P:G = undefined (decode OOM)' : `Steady-state server ratio P : G = ${ratioPG.toFixed(2)} : 1`));
      svg.appendChild(svgEl('text', { x: rx + 36, y: 280, fill: COL.text, 'font-size': 12, 'font-family': 'var(--mono)' },
        `Total Cluster: ${totalChips} ${hw.name} chips (${chipSplitPct}% prefill / ${100 - Number(chipSplitPct)}% decode)`));
      svg.appendChild(svgEl('text', { x: rx + 36, y: 306, fill: COL.axisY, 'font-size': 12, 'font-family': 'var(--mono)' },
        `Indicative Cloud Cost: $${usdPerHr.toFixed(1)}/hr  |  $${(usdPerHr / Math.max(1, targetQps * 3600) * 1e3).toFixed(3)} per 1K queries`));

      if (decodeOom || prefillWeightsOom) {
        readout.innerHTML = `<p><b>Configuration OOM:</b> ${prefillWeightsOom ? `Prefill slice (${Np} chips) cannot hold ${(CFG.totalParams * pr.wB / 1e9).toFixed(1)} GB weights with ${Math.round(headroom * 100)}% headroom. ` : ''}${decodeOom ? `Decode slice (${Nd} chips) cannot fit even B = 1 at S = ${P}. ` : ''}Increase slice size or quantize weights to int8/int4.</p>`;
      } else {
        readout.innerHTML = `<p><b>Cluster sizing:</b> At <i>P</i> = ${P.toLocaleString()} and <i>G</i> = ${G.toLocaleString()} (${pr.label}, ${Math.round(mfu * 100)}% prefill MFU), each ${Np}-chip prefill server finishes a prompt in <b>${prefillTotS.toFixed(2)} s</b> (${pQpsPerSrv.toFixed(2)} QPS), while each ${Nd}-chip decode server holds <b><i>B</i> = ${B}</b> at <b>${dec.totalMs.toFixed(1)} ms/step</b> (${dQpsPerSrv.toFixed(2)} QPS). Balanced serving needs <b>${ratioPG.toFixed(2)} prefill servers per decode server</b>; sustaining ${targetQps} QPS requires <b>${nPreSrv} prefill + ${nDecSrv} decode servers (${totalChips} chips)</b> and ${kvLinkGbS.toFixed(1)} GB/s of inter-pool KV transfer.</p>`;
      }
    }

    presets.forEach(btn => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-w2-preset');
        if (mode === 'book3to1') {
          selTpu.value = 'v5e'; selPrec.value = 'bf16'; selPChips.value = '16'; selDChips.value = '16';
          rngP.value = '3'; rngG.value = '2'; rngQps.value = '10'; rngMfu.value = '40'; rngHead.value = '10';
        } else if (mode === 'int8') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; selPChips.value = '16'; selDChips.value = '16';
          rngP.value = '3'; rngG.value = '2'; rngQps.value = '20'; rngMfu.value = '40'; rngHead.value = '10';
        } else if (mode === 'chat') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; selPChips.value = '8'; selDChips.value = '16';
          rngP.value = '1'; rngG.value = '3'; rngQps.value = '15'; rngMfu.value = '40'; rngHead.value = '10';
        } else if (mode === 'rag') {
          selTpu.value = 'v5e'; selPrec.value = 'w8a16'; selPChips.value = '16'; selDChips.value = '16';
          rngP.value = '5'; rngG.value = '1'; rngQps.value = '8'; rngMfu.value = '40'; rngHead.value = '10';
        }
        render();
      });
    });

    [selTpu, selPrec, selPChips, selDChips, rngP, rngG, rngQps, rngMfu, rngHead].forEach(el => {
      el.addEventListener('input', render);
      el.addEventListener('change', render);
    });

    render();
  }

  initParetoExplorer();
  initDisaggLab();
})();
