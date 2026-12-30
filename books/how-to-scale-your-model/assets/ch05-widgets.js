/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 5:
 *   1. #w-parallel-roofline : 3D Parallelism Strategy & Roofline Explorer (DP/FSDP/TP/DCN)
 *   2. #w-pipeline-viz      : Pipeline Schedule Bubble & Activation Memory Visualizer
 * Reads verified hardware specs from window.CH05 (assets/ch05-data.js).
 */
(function () {
  'use strict';
  const D = window.CH05;
  if (!D) return;

  const fx = (v, d = 2) => Number(v).toFixed(d);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmtTok = v => {
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
    return `${Math.round(v)}`;
  };
  const fmtTime = s => {
    if (s <= 0) return '0.00 ms';
    if (s >= 1) return `${s.toFixed(2)} s`;
    if (s >= 1e-3) return `${(s * 1e3).toFixed(2)} ms`;
    if (s >= 1e-6) return `${(s * 1e6).toFixed(1)} µs`;
    return `${(s * 1e9).toFixed(1)} ns`;
  };
  const fmtGB = gb => (gb >= 1000 ? `${(gb / 1000).toFixed(2)} TB` : `${gb.toFixed(2)} GB`);

  const SVG_NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (text != null) node.textContent = String(text);
    return node;
  }

  // ==================================================================
  // Widget 1: 3D Parallelism Strategy & Roofline Explorer
  // ==================================================================
  function initParallelRoofline() {
    const root = document.getElementById('w-parallel-roofline');
    if (!root) return;

    const nChoices = [1, 4, 16, 64, 256, 1024, 4096, 8960];
    const podChoices = [1, 2, 4, 8, 10, 16];
    const fChoices = [8192, 16384, 28672, 32768, 49152, 65536];

    const state = {
      chip: 'tpu_v5p',
      N: 4096,
      pods: 1,
      logB: 6.4, // ~2.51M tokens
      F: 32768,
      autoX: false,
      X: 512,
      overlapXY: false,
    };

    const chipBtns = root.querySelectorAll('[data-chip]');
    const presetBtns = root.querySelectorAll('[data-preset]');
    const selN = root.querySelector('#w-pr-n');
    const selPods = root.querySelector('#w-pr-pods');
    const selF = root.querySelector('#w-pr-f');
    const slB = root.querySelector('#w-pr-b');
    const outB = root.querySelector('#w-pr-b-out');
    const selX = root.querySelector('#w-pr-x');
    const chkAutoX = root.querySelector('#w-pr-autox');
    const chkOvl = root.querySelector('#w-pr-ovl');
    const svg = root.querySelector('#w-pr-svg');
    const readout = root.querySelector('#w-pr-readout');

    function divisorsOf(n) {
      const divs = [];
      for (let d = 1; d * d <= n; d++) {
        if (n % d === 0) {
          divs.push(d);
          if (d * d !== n) divs.push(n / d);
        }
      }
      return divs.sort((a, b) => a - b);
    }

    function rebuildXOptions() {
      const divs = divisorsOf(state.N);
      selX.innerHTML = '';
      divs.forEach(d => {
        const opt = document.createElement('option');
        opt.value = String(d);
        opt.textContent = `X=${d}, Y=${state.N / d}`;
        selX.appendChild(opt);
      });
      if (!divs.includes(state.X)) {
        // Pick nearest divisor to previous X
        state.X = divs.reduce((best, d) => (Math.abs(d - state.X) < Math.abs(best - state.X) ? d : best), divs[0]);
      }
      selX.value = String(state.X);
    }

    function computePoint(B_tot, hw, N, pods, Fdim, Xval, overlapXY) {
      const Ddim = Math.round(Fdim / 4);
      const C = hw.bf16_flops;
      const W = hw.ici_bidi;
      const axesN = hw.axes;
      const B_pod = Math.max(1, B_tot / Math.max(1, pods));
      const X = Math.max(1, Math.round(Xval));
      const Y = Math.max(1, Math.round(N / X));

      // Axis allocation: pure FSDP (Y=1) or pure TP (X=1) receives all axesN torus axes;
      // 2D mixed (X>1 and Y>1) splits 3D torus as M_X=2, M_Y=1 (2D as M_X=1, M_Y=1).
      const mx = Y <= 1 ? axesN : (axesN >= 3 ? 2 : 1);
      const my = X <= 1 ? axesN : 1;

      const tMath = (4 * B_pod * Ddim * Fdim) / (Math.max(1, N) * C);
      const tFsdpOnly = N <= 1 ? 0 : (4 * Ddim * Fdim) / (W * axesN);
      const tMpOnly = N <= 1 ? 0 : (4 * B_pod * Ddim) / (W * axesN);
      const tFsdpMix = X <= 1 ? 0 : (4 * Ddim * Fdim) / (Y * W * mx);
      const tMpMix = Y <= 1 ? 0 : (4 * B_pod * Ddim) / (X * W * my);
      const tMix = overlapXY ? Math.max(tFsdpMix, tMpMix) : (tFsdpMix + tMpMix);

      // Multi-pod DCN DP time (amortized forward-equivalent 4 D F / W_DCN_pod)
      const hostsSlice = Math.max(1, N / hw.chips_per_host);
      const wDcnSlice = hostsSlice * hw.dcn_host_bw;
      const tDcn = pods <= 1 ? 0 : (4 * Ddim * Fdim) / wDcnSlice;

      const mx2d = axesN >= 3 ? 2 : 1;
      const xOptCont = Math.sqrt((B_pod / Fdim) * mx2d * N);
      const alpha = C / W;
      const bMinMixedChip = (4 * alpha * alpha) / (mx2d * Fdim);
      return {
        Ddim, C, W, axesN, mx, my, B_pod, X, Y, Xval: X, Yval: Y,
        tMath, tFsdpOnly, tMpOnly, tFsdpMix, tMpMix, tMix, tDcn,
        xOptCont, alpha, bMinMixedChip,
      };
    }

    function syncControls() {
      chipBtns.forEach(b => {
        const on = b.dataset.chip === state.chip;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      selN.value = String(state.N);
      selPods.value = String(state.pods);
      selF.value = String(state.F);
      slB.value = String(state.logB);
      outB.textContent = `${fmtTok(Math.pow(10, state.logB))} tok`;
      chkAutoX.checked = state.autoX;
      chkOvl.checked = state.overlapXY;
      selX.disabled = state.autoX || state.N === 1;
      rebuildXOptions();
    }

    function render() {
      const hw = D.hardware[state.chip];
      const B_tot = Math.max(1, Math.pow(10, state.logB));

      // If autoX is checked, snap state.X to the divisor minimizing tMix
      if (state.autoX) {
        const divs = divisorsOf(state.N);
        let bestD = divs[0], bestT = Infinity;
        for (const d of divs) {
          const r = computePoint(B_tot, hw, state.N, state.pods, state.F, d, state.overlapXY);
          if (r.tMix < bestT) { bestT = r.tMix; bestD = d; }
        }
        state.X = bestD;
        selX.value = String(state.X);
      }

      const cur = computePoint(B_tot, hw, state.N, state.pods, state.F, state.X, state.overlapXY);
      const tCommEff = Math.max(cur.tMix, cur.tDcn);
      const ratio = tCommEff <= 0 ? Infinity : cur.tMath / tCommEff;

      svg.innerHTML = '';
      svg.setAttribute('viewBox', '0 0 880 350');

      // Left chart: log-log time (s) vs global batch size B (1 .. 1e8)
      const x0 = 76, y0 = 38, pw = 496, ph = 246;
      const logBMin = 0, logBMax = 8;
      const logTMin = -8, logTMax = 1;
      const X = lb => x0 + ((lb - logBMin) / (logBMax - logBMin)) * pw;
      const Y = t => {
        const lt = clamp(Math.log10(Math.max(1e-9, t)), logTMin, logTMax);
        return y0 + ph - ((lt - logTMin) / (logTMax - logTMin)) * ph;
      };

      svg.appendChild(el('rect', { x: x0, y: y0, width: pw, height: ph, fill: '#0e1118', stroke: '#252b3b', rx: 4 }));

      // Grid lines with clean <tspan> superscripts
      for (let e = logTMin; e <= logTMax; e += 2) {
        const yy = y0 + ph - ((e - logTMin) / (logTMax - logTMin)) * ph;
        svg.appendChild(el('line', { x1: x0, y1: yy, x2: x0 + pw, y2: yy, stroke: '#1b202d', 'stroke-width': 1 }));
        const yt = el('text', { x: x0 - 8, y: yy + 4, fill: '#94a0b8', 'font-size': 11, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' }, '10');
        yt.appendChild(el('tspan', { 'baseline-shift': 'super', 'font-size': 8.5 }, String(e)));
        svg.appendChild(yt);
      }
      for (let e = logBMin; e <= logBMax; e += 2) {
        const xx = X(e);
        svg.appendChild(el('line', { x1: xx, y1: y0, x2: xx, y2: y0 + ph, stroke: '#1b202d', 'stroke-width': 1 }));
        const xt = el('text', { x: xx, y: y0 + ph + 16, fill: '#94a0b8', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' }, '10');
        xt.appendChild(el('tspan', { 'baseline-shift': 'super', 'font-size': 8.5 }, String(e)));
        svg.appendChild(xt);
      }
      svg.appendChild(el('text', { x: x0 + pw / 2, y: y0 + ph + 36, fill: '#cbd5e1', 'font-size': 12, 'text-anchor': 'middle' }, 'Global batch size B (tokens)'));
      svg.appendChild(el('text', {
        x: 20, y: y0 + ph / 2, fill: '#cbd5e1', 'font-size': 12, 'text-anchor': 'middle',
        transform: `rotate(-90 20 ${y0 + ph / 2})`,
      }, 'Per-layer fwd time (s)'));

      const pathOf = fn => {
        const pts = [];
        for (let i = 0; i <= 48; i++) {
          const lb = logBMin + (i / 48) * (logBMax - logBMin);
          const tv = fn(Math.pow(10, lb));
          if (tv > 0) pts.push(`${i === 0 ? 'M' : 'L'}${X(lb).toFixed(1)},${Y(tv).toFixed(1)}`);
        }
        return pts.join(' ');
      };

      // Curves
      svg.appendChild(el('path', {
        d: pathOf(b => computePoint(b, hw, state.N, state.pods, state.F, state.X, state.overlapXY).tMath),
        fill: 'none', stroke: '#f8fafc', 'stroke-width': 2.4, 'stroke-dasharray': '6 4',
      }));
      if (state.N > 1) {
        svg.appendChild(el('path', {
          d: pathOf(b => computePoint(b, hw, state.N, state.pods, state.F, state.X, state.overlapXY).tFsdpOnly),
          fill: 'none', stroke: '#b189c6', 'stroke-width': 2.0,
        }));
        svg.appendChild(el('path', {
          d: pathOf(b => computePoint(b, hw, state.N, state.pods, state.F, state.X, state.overlapXY).tMix),
          fill: 'none', stroke: '#83c167', 'stroke-width': 2.8,
        }));
        svg.appendChild(el('path', {
          d: pathOf(b => computePoint(b, hw, state.N, state.pods, state.F, state.X, state.overlapXY).tMpOnly),
          fill: 'none', stroke: '#58c4dd', 'stroke-width': 1.7, 'stroke-opacity': 0.75,
        }));
      }
      if (state.pods > 1) {
        svg.appendChild(el('path', {
          d: pathOf(b => computePoint(b, hw, state.N, state.pods, state.F, state.X, state.overlapXY).tDcn),
          fill: 'none', stroke: '#e879a9', 'stroke-width': 2.2, 'stroke-dasharray': '4 3',
        }));
      }

      // Vertical marker at current logB
      const xCur = X(state.logB);
      svg.appendChild(el('line', { x1: xCur, y1: y0, x2: xCur, y2: y0 + ph, stroke: '#ffff00', 'stroke-width': 1.5, 'stroke-dasharray': '3 3' }));
      svg.appendChild(el('circle', { cx: xCur, cy: Y(cur.tMath), r: 5, fill: '#f8fafc', stroke: '#0e1118', 'stroke-width': 1.5 }));
      if (tCommEff > 0) {
        svg.appendChild(el('circle', { cx: xCur, cy: Y(tCommEff), r: 5.5, fill: ratio >= 1 ? '#83c167' : '#fc6255', stroke: '#0e1118', 'stroke-width': 1.5 }));
      }

      // Legend along top of left plot (clean <tspan> subscript and ample horizontal spacing)
      const legItems = [
        { col: '#f8fafc', kind: 'tmath' },
        { col: '#83c167', text: `Mixed (${cur.X}x${cur.Y})` },
        { col: '#b189c6', text: 'Pure FSDP' },
        { col: '#58c4dd', text: 'Pure TP' },
      ];
      if (state.pods > 1) legItems.push({ col: '#e879a9', text: 'DCN DP' });
      const legStep = state.pods > 1 ? 99 : 118;
      legItems.forEach((it, idx) => {
        const lx = x0 + 4 + idx * legStep;
        svg.appendChild(el('line', { x1: lx, y1: 18, x2: lx + 14, y2: 18, stroke: it.col, 'stroke-width': 2.5 }));
        if (it.kind === 'tmath') {
          const lt = el('text', { x: lx + 18, y: 22, fill: '#cbd5e1', 'font-size': 11 }, 'T');
          lt.appendChild(el('tspan', { 'baseline-shift': 'sub', 'font-size': 8.5 }, 'math'));
          svg.appendChild(lt);
        } else {
          svg.appendChild(el('text', { x: lx + 18, y: 22, fill: '#cbd5e1', 'font-size': 11 }, it.text));
        }
      });

      // Right panel: Per-chip HBM model state estimate (L=64 layers of 3 D F + 4 D^2 params, 10 B/param)
      const rx = 598, ry = 38, rw = 264, rh = 246;
      svg.appendChild(el('rect', { x: rx, y: ry, width: rw, height: rh, fill: '#0e1118', stroke: '#252b3b', rx: 6 }));
      svg.appendChild(el('text', { x: rx + rw / 2, y: ry + 20, fill: '#e6eaf2', 'font-size': 12.5, 'font-weight': '600', 'text-anchor': 'middle' }, 'Per-chip state vs HBM wall'));

      const estParams = 64 * (3 * cur.Ddim * state.F + 4 * cur.Ddim * cur.Ddim);
      const stateTotalGB = (10 * estParams) / 1e9;
      const dpGB = stateTotalGB;
      const fsdpGB = stateTotalGB / Math.max(1, state.N);
      const mixGB = stateTotalGB / Math.max(1, cur.X * cur.Y);
      const hbmGB = hw.hbm_gb;

      svg.appendChild(el('text', { x: rx + rw / 2, y: ry + 40, fill: '#94a0b8', 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' },
        `Est. ${(estParams / 1e9).toFixed(1)}B params (10 B/p) · HBM ${hbmGB} GB`));

      const bars = [
        { lbl: 'Pure DP', gb: dpGB, col: dpGB > hbmGB ? '#fc6255' : '#5cd0b3' },
        { lbl: `FSDP (${state.N})`, gb: fsdpGB, col: fsdpGB > hbmGB ? '#fc6255' : '#b189c6' },
        { lbl: `Mixed (${cur.X}x${cur.Y})`, gb: mixGB, col: mixGB > hbmGB ? '#fc6255' : '#83c167' },
      ];
      const maxScale = Math.max(hbmGB * 1.4, Math.min(dpGB, hbmGB * 4));
      const bx0 = rx + 16, bwMax = rw - 32;
      const hbmLineX = bx0 + (hbmGB / maxScale) * bwMax;

      bars.forEach((b, i) => {
        const yy = ry + 70 + i * 50;
        svg.appendChild(el('text', { x: bx0, y: yy, fill: '#cbd5e1', 'font-size': 11.5 }, b.lbl));
        svg.appendChild(el('text', { x: bx0 + bwMax, y: yy, fill: b.col, 'font-size': 11.5, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' },
          `${fmtGB(b.gb)}${b.gb > hbmGB ? ' (OOM)' : ''}`));
        // Subtle full track background + filled bar + HBM tick restricted to bar height (zero text collision)
        svg.appendChild(el('rect', { x: bx0, y: yy + 7, width: bwMax, height: 18, fill: '#151923', rx: 3 }));
        const wBar = clamp((b.gb / maxScale) * bwMax, 4, bwMax);
        svg.appendChild(el('rect', { x: bx0, y: yy + 7, width: wBar, height: 18, fill: b.col, 'fill-opacity': 0.45, stroke: b.col, rx: 3 }));
        svg.appendChild(el('line', { x1: hbmLineX, y1: yy + 4, x2: hbmLineX, y2: yy + 28, stroke: '#fc6255', 'stroke-width': 2, 'stroke-dasharray': '3 2' }));
      });

      const hbmAnchor = hbmLineX > rx + rw - 82 ? 'end' : 'start';
      const hbmLblX = hbmAnchor === 'end' ? hbmLineX - 4 : hbmLineX + 4;
      svg.appendChild(el('line', { x1: hbmLineX, y1: ry + 204, x2: hbmLineX, y2: ry + 224, stroke: '#fc6255', 'stroke-width': 1.6, 'stroke-dasharray': '3 2' }));
      svg.appendChild(el('text', { x: hbmLblX, y: ry + 234, fill: '#fc6255', 'font-size': 10.5, 'text-anchor': hbmAnchor, 'font-family': 'JetBrains Mono, monospace' }, `${hbmGB} GB HBM wall`));

      const verdict = state.N === 1 && state.pods === 1
        ? '<span class="c-n">Single-chip baseline</span> (zero ICI/DCN communication; compare against HBM ridge ' + fx(hw.i_hbm, 1) + ' tok).'
        : ratio >= 1
          ? `<span class="c-n">Compute-bound</span> (T<sub>math</sub> / T<sub>comms</sub> = <b>${fx(ratio, 2)}&times;</b>).`
          : `<span class="c-bad">Communication-bound</span> (T<sub>math</sub> / T<sub>comms</sub> = <b>${fx(ratio, 2)}&times;</b>; bottlenecked by ${cur.tDcn > cur.tMix ? 'inter-pod DCN' : (cur.tMpMix > cur.tFsdpMix ? 'TP axis Y' : 'FSDP axis X')}).`;

      readout.innerHTML = `<p><b>${hw.name}</b> &middot; ${state.pods} pod${state.pods > 1 ? 's' : ''} &times; ${state.N} chips (${state.pods * state.N} total) &middot; <i>B</i> = <b>${fmtTok(B_tot)}</b> (${fx(cur.B_pod / state.N, 1)} tok/chip) &middot; <i>F</i> = ${state.F.toLocaleString()} &middot; Split <b><i>X</i> = ${cur.X}, <i>Y</i> = ${cur.Y}</b> (continuous <i>X</i><sub>opt</sub> = ${fx(cur.xOptCont, 1)}).<br>`
        + `Per-layer fwd: <i>T</i><sub>math</sub> = <b>${fmtTime(cur.tMath)}</b>, <i>T</i><sub>FSDP</sub> = ${fmtTime(cur.tFsdpMix)}, <i>T</i><sub>TP</sub> = ${fmtTime(cur.tMpMix)}`
        + (state.pods > 1 ? `, <i>T</i><sub>DCN</sub> = ${fmtTime(cur.tDcn)}` : '')
        + `. ${verdict}</p>`;
    }

    // Populate dropdowns
    nChoices.forEach(n => {
      const opt = document.createElement('option');
      opt.value = String(n);
      opt.textContent = `${n} chip${n > 1 ? 's' : ''}`;
      selN.appendChild(opt);
    });
    podChoices.forEach(p => {
      const opt = document.createElement('option');
      opt.value = String(p);
      opt.textContent = `${p} pod${p > 1 ? 's' : ''}`;
      selPods.appendChild(opt);
    });
    fChoices.forEach(f => {
      const opt = document.createElement('option');
      opt.value = String(f);
      opt.textContent = `F = ${f.toLocaleString()}`;
      selF.appendChild(opt);
    });

    chipBtns.forEach(b => b.addEventListener('click', () => { state.chip = b.dataset.chip; syncControls(); render(); }));
    presetBtns.forEach(b => b.addEventListener('click', () => {
      const k = b.dataset.preset;
      if (k === 'fig16') {
        Object.assign(state, { chip: 'tpu_v5p', N: 4096, pods: 1, logB: 6.4, F: 32768, autoX: false, X: 512, overlapXY: false });
      } else if (k === 'fig15') {
        Object.assign(state, { chip: 'tpu_v5p', N: 64, pods: 1, logB: Math.log10(48000), F: 32768, autoX: false, X: 16, overlapXY: false });
      } else if (k === 'pods10') {
        Object.assign(state, { chip: 'tpu_v5p', N: 8960, pods: 10, logB: Math.log10(40e6), F: 28672, autoX: false, X: 1120, overlapXY: false });
      } else if (k === 'single') {
        Object.assign(state, { chip: 'tpu_v5e', N: 1, pods: 1, logB: Math.log10(256), F: 16384, autoX: false, X: 1, overlapXY: false });
      }
      syncControls(); render();
    }));
    selN.addEventListener('change', () => { state.N = Number(selN.value); syncControls(); render(); });
    selPods.addEventListener('change', () => { state.pods = Number(selPods.value); syncControls(); render(); });
    selF.addEventListener('change', () => { state.F = Number(selF.value); syncControls(); render(); });
    slB.addEventListener('input', () => { state.logB = Number(slB.value); outB.textContent = `${fmtTok(Math.pow(10, state.logB))} tok`; render(); });
    selX.addEventListener('change', () => { state.X = Number(selX.value); render(); });
    chkAutoX.addEventListener('change', () => { state.autoX = chkAutoX.checked; selX.disabled = state.autoX || state.N === 1; render(); });
    chkOvl.addEventListener('change', () => { state.overlapXY = chkOvl.checked; render(); });

    syncControls();
    render();
  }

  // ==================================================================
  // Widget 2: Pipeline Schedule Bubble & Activation Memory Visualizer
  // ==================================================================
  function simulatePipelineJS(schedule, P, M, v) {
    P = Math.max(1, Math.round(P));
    M = Math.max(1, Math.round(M));
    v = Math.max(1, Math.round(v));
    const tf = 1, tb = 2;
    const blocks = [];
    let makespan = 1, peakS0 = 1;

    if (schedule === 'gpipe') {
      const fEnd = (M + P - 1) * tf;
      for (let m = 0; m < M; m++) {
        for (let s = 0; s < P; s++) {
          blocks.push({ stage: s, start: (m + s) * tf, dur: tf, kind: 'F', label: `F${m}` });
        }
      }
      for (let m = 0; m < M; m++) {
        for (let s = P - 1; s >= 0; s--) {
          blocks.push({ stage: s, start: fEnd + (m + (P - 1 - s)) * tb, dur: tb, kind: 'B', label: `B${m}` });
        }
      }
      makespan = fEnd + (M + P - 1) * tb;
      peakS0 = M;
    } else if (schedule === '1f1b') {
      const stageFree = Array(P).fill(0);
      const fDone = new Map(), bDone = new Map();
      const nextF = Array(P).fill(0), nextB = Array(P).fill(0);
      const inFlight = Array(P).fill(0), peak = Array(P).fill(0);
      const key = (s, m) => `${s},${m}`;
      while (nextB.some(x => x < M)) {
        const cands = [];
        for (let s = 0; s < P; s++) {
          const mbB = nextB[s];
          if (mbB < M && fDone.has(key(s, mbB)) && (s === P - 1 || bDone.has(key(s + 1, mbB)))) {
            const dep = s === P - 1 ? fDone.get(key(s, mbB)) : Math.max(fDone.get(key(s, mbB)), bDone.get(key(s + 1, mbB)));
            cands.push([Math.max(stageFree[s], dep), 0, 'B', s, mbB]);
          }
          const mbF = nextF[s];
          if (mbF < M && inFlight[s] < P - s && (s === 0 || fDone.has(key(s - 1, mbF)))) {
            const dep = s === 0 ? 0 : fDone.get(key(s - 1, mbF));
            cands.push([Math.max(stageFree[s], dep), 1, 'F', s, mbF]);
          }
        }
        cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[3] - b[3]);
        const [t0, , kind, s, mb] = cands[0];
        if (kind === 'F') {
          const t1 = t0 + tf;
          blocks.push({ stage: s, start: t0, dur: tf, kind: 'F', label: `F${mb}` });
          stageFree[s] = t1; fDone.set(key(s, mb), t1);
          inFlight[s] += 1; peak[s] = Math.max(peak[s], inFlight[s]); nextF[s] += 1;
        } else {
          const t1 = t0 + tb;
          blocks.push({ stage: s, start: t0, dur: tb, kind: 'B', label: `B${mb}` });
          stageFree[s] = t1; bDone.set(key(s, mb), t1);
          inFlight[s] -= 1; nextB[s] += 1;
        }
      }
      makespan = Math.max(...stageFree);
      peakS0 = peak[0];
    } else if (schedule === 'interleaved') {
      // Deadlock-free dataflow Megatron Interleaved 1F1B for ALL (P, M, v) >= 1.
      const effV = (P > 1 && M >= P) ? v : 1;
      const vStages = effV * P;
      const fOrder = [], bOrder = [];
      for (let g0 = 0; g0 < M; g0 += P) {
        const gEnd = Math.min(M, g0 + P);
        for (let c = 0; c < effV; c++) for (let mb = g0; mb < gEnd; mb++) fOrder.push([c, mb]);
        for (let c = effV - 1; c >= 0; c--) for (let mb = g0; mb < gEnd; mb++) bOrder.push([c, mb]);
      }
      const total = fOrder.length;
      const nWarm = Array.from({ length: P }, (_, s) => Math.min(total, (effV - 1) * P + (P - 1 - s) * 2 + 1));
      const fi = Array(P).fill(0), bi = Array(P).fill(0);
      const lastKind = Array(P).fill('B');
      const stageFree = Array(P).fill(0);
      const fDone = new Map(), bDone = new Map();
      const inFlight = Array(P).fill(0), peakChunks = Array(P).fill(0);
      const key = (vs, m) => `${vs},${m}`;

      while (bi.some(x => x < total)) {
        const cands = [];
        for (let s = 0; s < P; s++) {
          let fCand = null;
          if (fi[s] < total) {
            const [cf, mbf] = fOrder[fi[s]];
            const vsf = cf * P + s;
            if (vsf === 0 || fDone.has(key(vsf - 1, mbf))) {
              const depF = vsf === 0 ? 0 : fDone.get(key(vsf - 1, mbf));
              fCand = [Math.max(stageFree[s], depF), s, 'F', cf, mbf];
            }
          }
          let bCand = null;
          if (bi[s] < total) {
            const [cb, mbb] = bOrder[bi[s]];
            const vsb = cb * P + s;
            if (fDone.has(key(vsb, mbb)) && (vsb === vStages - 1 || bDone.has(key(vsb + 1, mbb)))) {
              const depB = vsb === vStages - 1 ? fDone.get(key(vsb, mbb)) : Math.max(fDone.get(key(vsb, mbb)), bDone.get(key(vsb + 1, mbb)));
              bCand = [Math.max(stageFree[s], depB), s, 'B', cb, mbb];
            }
          }
          if (fCand && bCand) {
            if (fCand[0] < bCand[0]) cands.push(fCand);
            else if (bCand[0] < fCand[0]) cands.push(bCand);
            else if (fi[s] < nWarm[s] || lastKind[s] === 'B') cands.push(fCand);
            else cands.push(bCand);
          } else if (fCand) {
            cands.push(fCand);
          } else if (bCand) {
            cands.push(bCand);
          }
        }
        cands.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        const [t0, s, kind, ch, mb] = cands[0];
        const vs = ch * P + s;
        if (kind === 'F') {
          const t1 = t0 + tf;
          blocks.push({ stage: s, start: t0 / effV, dur: tf / effV, kind: 'F', label: effV > 1 ? `F${mb}.${ch}` : `F${mb}` });
          stageFree[s] = t1; fDone.set(key(vs, mb), t1);
          inFlight[s] += 1; peakChunks[s] = Math.max(peakChunks[s], inFlight[s]);
          fi[s] += 1; lastKind[s] = 'F';
        } else {
          const t1 = t0 + tb;
          blocks.push({ stage: s, start: t0 / effV, dur: tb / effV, kind: 'B', label: effV > 1 ? `B${mb}.${ch}` : `B${mb}` });
          stageFree[s] = t1; bDone.set(key(vs, mb), t1);
          inFlight[s] -= 1;
          bi[s] += 1; lastKind[s] = 'B';
        }
      }
      makespan = Math.max(...stageFree) / effV;
      peakS0 = peakChunks[0] / effV;
    } else {
      // Zero-Bubble ZB-H1 split backward (Bx=1, Bw=1)
      const stageFree = Array(P).fill(0);
      const fDone = new Map(), bxDone = new Map();
      const nextF = Array(P).fill(0), nextBx = Array(P).fill(0);
      const bwQ = Array.from({ length: P }, () => []);
      const inFlight = Array(P).fill(0), peak = Array(P).fill(0);
      const key = (s, m) => `${s},${m}`;
      while (nextBx.some(x => x < M) || bwQ.some(q => q.length > 0)) {
        const cands = [];
        for (let s = 0; s < P; s++) {
          const mbX = nextBx[s];
          if (mbX < M && fDone.has(key(s, mbX)) && (s === P - 1 || bxDone.has(key(s + 1, mbX)))) {
            const dep = s === P - 1 ? fDone.get(key(s, mbX)) : Math.max(fDone.get(key(s, mbX)), bxDone.get(key(s + 1, mbX)));
            cands.push([Math.max(stageFree[s], dep), 0, 'Bx', s, mbX]);
          }
          const mbF = nextF[s];
          const cap = Math.min(M, 2 * (P - s));
          if (mbF < M && inFlight[s] < cap && (s === 0 || fDone.has(key(s - 1, mbF)))) {
            const dep = s === 0 ? 0 : fDone.get(key(s - 1, mbF));
            cands.push([Math.max(stageFree[s], dep), 1, 'F', s, mbF]);
          }
          if (bwQ[s].length > 0) {
            const mbW = bwQ[s][0];
            cands.push([Math.max(stageFree[s], bxDone.get(key(s, mbW))), 2, 'Bw', s, mbW]);
          }
        }
        cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[3] - b[3]);
        const [t0, , kind, s, mb] = cands[0];
        const t1 = t0 + 1;
        if (kind === 'F') {
          blocks.push({ stage: s, start: t0, dur: 1, kind: 'F', label: `F${mb}` });
          stageFree[s] = t1; fDone.set(key(s, mb), t1);
          inFlight[s] += 1; peak[s] = Math.max(peak[s], inFlight[s]); nextF[s] += 1;
        } else if (kind === 'Bx') {
          blocks.push({ stage: s, start: t0, dur: 1, kind: 'Bx', label: `X${mb}` });
          stageFree[s] = t1; bxDone.set(key(s, mb), t1);
          bwQ[s].push(mb); nextBx[s] += 1;
        } else {
          bwQ[s].shift();
          blocks.push({ stage: s, start: t0, dur: 1, kind: 'Bw', label: `W${mb}` });
          stageFree[s] = t1; inFlight[s] -= 1;
        }
      }
      makespan = Math.max(...stageFree);
      peakS0 = peak[0];
    }

    // Build exact Stage-0 in-flight activation timeline curve from Stage-0 blocks
    const s0Events = [];
    const unitWeight = schedule === 'interleaved' && P > 1 && M >= P ? 1 / v : 1;
    for (const bl of blocks) {
      if (bl.stage !== 0) continue;
      if (bl.kind === 'F') s0Events.push([bl.start, +unitWeight]);
      if (bl.kind === 'B' || bl.kind === 'Bw') s0Events.push([bl.start + bl.dur, -unitWeight]);
    }
    s0Events.sort((a, b) => a[0] - b[0]);
    const memCurve = [[0, 0]];
    let curMem = 0;
    for (const [t, delta] of s0Events) {
      memCurve.push([t, curMem]);
      curMem = Math.max(0, curMem + delta);
      memCurve.push([t, curMem]);
    }
    memCurve.push([makespan, 0]);

    const busy = P * M * 3;
    const bubbleFrac = Math.max(0, 1 - busy / (P * makespan));
    return { blocks, makespan, bubbleFrac, peakS0, memCurve };
  }

  function initPipelineViz() {
    const root = document.getElementById('w-pipeline-viz');
    if (!root) return;

    const state = { sched: '1f1b', P: 4, M: 8, v: 2, link: 'ici' };
    const schedBtns = root.querySelectorAll('[data-sched]');
    const linkBtns = root.querySelectorAll('[data-link]');
    const slP = root.querySelector('#w-pp-p');
    const outP = root.querySelector('#w-pp-p-out');
    const slM = root.querySelector('#w-pp-m');
    const outM = root.querySelector('#w-pp-m-out');
    const slV = root.querySelector('#w-pp-v');
    const outV = root.querySelector('#w-pp-v-out');
    const svg = root.querySelector('#w-pp-svg');
    const readout = root.querySelector('#w-pp-readout');

    const kindColor = { F: '#ff862f', B: '#58c4dd', Bx: '#83c167', Bw: '#5cd0b3' };

    function sync() {
      schedBtns.forEach(b => {
        const on = b.dataset.sched === state.sched;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      linkBtns.forEach(b => {
        const on = b.dataset.link === state.link;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      slP.value = String(state.P); outP.textContent = String(state.P);
      slM.value = String(state.M); outM.textContent = String(state.M);
      slV.value = String(state.v); outV.textContent = String(state.v);
      slV.disabled = state.sched !== 'interleaved';
    }

    function render() {
      const sim = simulatePipelineJS(state.sched, state.P, state.M, state.v);
      const effV = (state.sched === 'interleaved' && state.P > 1 && state.M >= state.P) ? state.v : 1;

      const W = 880, ganttH = Math.max(120, Math.min(220, state.P * 38));
      const memTop = 36 + ganttH + 42;
      const memH = 88;
      const H = memTop + memH + 34;

      svg.innerHTML = '';
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

      const x0 = 76, pw = 782, y0 = 32;
      const rowH = ganttH / state.P;
      const slotW = pw / sim.makespan;

      // Legend along top
      const leg = state.sched === 'zero_bubble'
        ? [['#ff862f', 'Forward (F)'], ['#83c167', 'Bwd dL/dx (X)'], ['#5cd0b3', 'Bwd dL/dW (W)']]
        : [['#ff862f', 'Forward (F)'], ['#58c4dd', 'Backward (B)']];
      leg.forEach((it, idx) => {
        const lx = x0 + idx * 140;
        svg.appendChild(el('rect', { x: lx, y: 8, width: 14, height: 12, fill: it[0], 'fill-opacity': 0.5, stroke: it[0], rx: 2 }));
        svg.appendChild(el('text', { x: lx + 20, y: 18, fill: '#cbd5e1', 'font-size': 11.5 }, it[1]));
      });
      svg.appendChild(el('text', {
        x: x0 + pw, y: 18, fill: sim.bubbleFrac > 0.2 ? '#fc6255' : '#83c167',
        'font-size': 12, 'font-weight': '600', 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace',
      }, `Idle bubble: ${(sim.bubbleFrac * 100).toFixed(1)}% · Makespan: ${fx(sim.makespan, 1)}`));

      // Stage lanes
      for (let s = 0; s < state.P; s++) {
        const sy = y0 + s * rowH;
        svg.appendChild(el('rect', { x: x0, y: sy, width: pw, height: rowH, fill: s % 2 === 0 ? '#11141c' : '#0b0e14', stroke: '#222736' }));
        svg.appendChild(el('text', {
          x: x0 - 10, y: sy + rowH / 2 + 4, fill: '#cbd5e1', 'font-size': 11.5,
          'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace',
        }, `Stage ${s}`));
      }

      // Blocks
      for (const bl of sim.blocks) {
        const bx = x0 + bl.start * slotW + 1;
        const by = y0 + bl.stage * rowH + 3;
        const bw = Math.max(2, bl.dur * slotW - 2);
        const bh = Math.max(8, rowH - 6);
        const col = kindColor[bl.kind] || '#ff862f';
        svg.appendChild(el('rect', { x: bx, y: by, width: bw, height: bh, fill: col, 'fill-opacity': 0.38, stroke: col, 'stroke-width': 1.2, rx: 3 }));
        if (bw >= 20 && bh >= 16) {
          svg.appendChild(el('text', {
            x: bx + bw / 2, y: by + bh / 2 + 4, fill: '#ffffff',
            'font-size': Math.min(11, Math.max(8.5, bw * 0.34)), 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
          }, bl.label));
        }
      }

      // Synchronized Stage-0 Activation Memory plot below Gantt
      svg.appendChild(el('rect', { x: x0, y: memTop, width: pw, height: memH, fill: '#0e1118', stroke: '#252b3b', rx: 4 }));
      svg.appendChild(el('text', { x: x0, y: memTop - 10, fill: '#58c4dd', 'font-size': 12, 'font-weight': '600' },
        `Stage 0 in-flight activations over time (peak: ${fx(sim.peakS0, 1)} microbatches)`));

      const yMaxMem = Math.max(state.M, sim.peakS0, 2);
      const yMem = vMem => memTop + memH - (vMem / yMaxMem) * (memH - 12) - 4;
      const pts = sim.memCurve.map(([t, m]) => `${(x0 + t * slotW).toFixed(1)},${yMem(m).toFixed(1)}`).join(' ');
      const areaPts = `${x0},${memTop + memH - 4} ${pts} ${x0 + pw},${memTop + memH - 4}`;
      svg.appendChild(el('polygon', { points: areaPts, fill: '#58c4dd', 'fill-opacity': 0.18 }));
      svg.appendChild(el('polyline', { points: pts, fill: 'none', stroke: '#58c4dd', 'stroke-width': 2.2 }));

      // Y ticks on memory plot
      [0, Math.round(yMaxMem / 2), Math.ceil(yMaxMem)].forEach(mv => {
        const yy = yMem(mv);
        svg.appendChild(el('text', { x: x0 - 8, y: yy + 4, fill: '#94a0b8', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' }, `${mv}`));
      });
      svg.appendChild(el('text', { x: x0 + pw / 2, y: memTop + memH + 22, fill: '#94a0b8', 'font-size': 11.5, 'text-anchor': 'middle' },
        'Pipeline time (forward = 1 tick, backward = 2 ticks)'));

      // Hop communication estimate for B=3M, D=8192
      const bwLink = state.link === 'ici' ? 0.9e11 : 1.25e10; // one direction: half of the bidirectional figure
      const hopBytes = 2 * (3e6 / state.M) * 8192;
      const hopMs = (hopBytes / bwLink) * 1e3;
      const formulaBub = state.sched === 'interleaved'
        ? ((state.P - 1) / (state.P - 1 + effV * state.M)) * 100
        : ((state.P - 1) / (state.P - 1 + state.M)) * 100;

      const interNote = (state.sched === 'interleaved' && state.M < state.P && state.P > 1)
        ? ' (<i>M</i> &lt; <i>P</i> falls back to <i>v</i> = 1 because interleaving needs at least <i>P</i> microbatches.)'
        : (state.sched === 'interleaved' && state.P > 1 && state.M % state.P !== 0)
          ? ' (Partial tail wave since <i>M</i> is not a multiple of <i>P</i>; exact bound holds when <i>P</i> divides <i>M</i>.)'
          : '';

      readout.innerHTML = `<p><b>${state.sched.toUpperCase()}</b> on <b><i>P</i> = ${state.P}</b> stages, <b><i>M</i> = ${state.M}</b> microbatches`
        + (state.sched === 'interleaved' ? `, <b><i>v</i> = ${effV}</b> chunks` : '')
        + `: simulated bubble = <b>${fx(sim.bubbleFrac * 100, 2)}%</b>`
        + (state.sched === 'zero_bubble' ? ` (1F1B baseline: ${fx(formulaBub, 2)}%)` : ` (closed form: ${fx(formulaBub, 2)}%)`)
        + `, Stage-0 peak activations = <b>${fx(sim.peakS0, 1)}</b> microbatches`
        + ` (GPipe would hold ${state.M}). Single boundary hop for <i>B</i> = 3M, <i>D</i> = 8192 moves ${(hopBytes / 1e9).toFixed(2)} GB in <b>${fx(hopMs, 1)} ms</b> over ${state.link === 'ici' ? 'one ICI link (90 GB/s one way)' : 'one host DCN link (12.5 GB/s one way)'}.${interNote}</p>`;
    }

    schedBtns.forEach(b => b.addEventListener('click', () => { state.sched = b.dataset.sched; sync(); render(); }));
    linkBtns.forEach(b => b.addEventListener('click', () => { state.link = b.dataset.link; sync(); render(); }));
    slP.addEventListener('input', () => { state.P = Number(slP.value); sync(); render(); });
    slM.addEventListener('input', () => { state.M = Number(slM.value); sync(); render(); });
    slV.addEventListener('input', () => { state.v = Number(slV.value); sync(); render(); });

    sync();
    render();
  }

  initParallelRoofline();
  initPipelineViz();
})();
