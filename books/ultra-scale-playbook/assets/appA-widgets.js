/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Appendix A interactive SVG widgets.
 * Two interactive explorers:
 *   1. #w-collectives : Collective Volume & Ring-vs-Tree Latency-Bandwidth Explorer
 *   2. #w-overlap     : Appendix A3 Compute/Communication Overlap Inequality Lab (DP/ZeRO-3/TP/PP)
 * Requires assets/appA-data.js (window.APPA).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    fwd: '#58C4DD', bwd: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
    tp: '#FF69B4', pp: '#C55F73',
    fg: '#ece8dd', muted: '#a39f91', dim: '#6d6b63', grid: '#232734', bg: '#0b0d12',
  };

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (parent) parent.appendChild(node);
    return node;
  }

  function withInlineFill(attrs) {
    const out = Object.assign({}, attrs || {});
    if (out.fill) {
      out.style = `fill:${out.fill};${out.style || ''}`;
    }
    return out;
  }

  function svgText(parent, x, y, text, attrs) {
    const t = el('text', withInlineFill(Object.assign({ x, y }, attrs || {})), parent);
    t.textContent = text;
    return t;
  }

  function addSub(parent, x, y, base, sub, suffix, attrs) {
    const t = el('text', withInlineFill(Object.assign({ x, y }, attrs || {})), parent);
    t.appendChild(document.createTextNode(base));
    const ts = el('tspan', { dy: '3', 'font-size': '9.5' }, t);
    ts.textContent = sub;
    if (suffix) {
      const ts2 = el('tspan', { dy: '-3' }, t);
      ts2.textContent = suffix;
    }
    return t;
  }

  function setActive(buttons, activeVal, attr) {
    buttons.forEach(b => {
      const on = b.getAttribute(attr) === String(activeVal);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.classList.toggle('on', on);
    });
  }

  function fmtBytes(b) {
    if (b >= 1073741824) return `${(b / 1073741824).toFixed(2)} GiB`;
    if (b >= 1048576) return `${(b / 1048576).toFixed(b >= 10485760 ? 1 : 2)} MiB`;
    if (b >= 1024) return `${(b / 1024).toFixed(b >= 10240 ? 0 : 1)} KiB`;
    return `${Math.round(b)} B`;
  }

  function fmtMs(sec) {
    const ms = sec * 1e3;
    if (ms >= 100) return `${ms.toFixed(1)} ms`;
    if (ms >= 1) return `${ms.toFixed(2)} ms`;
    if (ms >= 0.01) return `${(ms * 1e3).toFixed(1)} µs`;
    return `${(ms * 1e3).toFixed(2)} µs`;
  }

  /* Pure math kernels exported for Node smoke-testing across all presets & sliders */
  function computeCollectives(op, n, msgBytes, bwGbps, alphaUs) {
    const bw = bwGbps * 1e9;
    const alpha = alphaUs * 1e-6;
    const logn = Math.log2(n);
    const rf = (n - 1) / n;

    // Exact per-rank bytes transferred (max over ranks for rooted ops; uniform for all-to-all/ring ops)
    const vols = {
      AllReduce: 2 * rf * msgBytes,
      ReduceScatter: rf * msgBytes,
      AllGather: rf * msgBytes,
      'All-to-All': rf * msgBytes,
      Broadcast: msgBytes,      // pipelined tree/ring per-rank steady-state payload
      Reduce: msgBytes,
    };

    const tRingAR = 2 * (n - 1) * alpha + 2 * rf * (msgBytes / bw);
    const tTreeAR = 2 * logn * alpha + 2 * logn * (msgBytes / bw);
    const mCross = n >= 4 ? (alpha * bw * ((n - 1) - logn)) / (logn - rf) : 0;

    // Active collective alpha-beta latency
    let tActive = tRingAR;
    let stepsActive = 2 * (n - 1);
    if (op === 'ReduceScatter' || op === 'AllGather') {
      tActive = (n - 1) * alpha + rf * (msgBytes / bw);
      stepsActive = n - 1;
    } else if (op === 'All-to-All') {
      tActive = alpha + rf * (msgBytes / bw);
      stepsActive = n - 1;
    } else if (op === 'Broadcast' || op === 'Reduce') {
      tActive = logn * alpha + logn * (msgBytes / bw);
      stepsActive = Math.round(logn);
    }

    return {
      vols,
      activeBytes: vols[op],
      tRingAR,
      tTreeAR,
      tActive,
      stepsActive,
      ringSteps: 2 * (n - 1),
      treeSteps: Math.round(2 * logn),
      mCross,
      winner: tTreeAR < tRingAR ? 'Tree' : 'Ring',
    };
  }

  // Three decimals, more for small ratios so that none of them prints as zero
  function fmtRatio(r) {
    return r < 0.001 ? r.toFixed(Math.min(9, 1 - Math.floor(Math.log10(r)))) : r.toFixed(r < 0.1 ? 4 : 3);
  }

  function computeOverlap(mode, h, L, b, p, tokens, bwGbps, fTflops) {
    const bw = bwGbps * 1e9;
    const fPeak = fTflops * 1e12;
    let ratio = 0;
    let tCommMs = 0;
    let tCompMs = 0;
    let threshLabel = '';
    let formula = '';

    if (mode === 'DP') {
      const N = 16 * h * h * L;
      const rf = (p - 1) / p;
      tCommMs = ((b * N * 2 * rf) / bw) * 1e3;
      tCompMs = ((4 * N * tokens) / fPeak) * 1e3;
      ratio = tCommMs / tCompMs;
      const tMin = (b / 2) * rf * (fPeak / bw);
      threshLabel = `min tokens in the micro-batch that syncs <code>seq·mbs</code> = ${Math.ceil(tMin).toLocaleString()} tokens (<code>gas</code> does not count)`;
      formula = 'b/(2T) · ((DP−1)/DP) · (F/BW)';
    } else if (mode === 'ZeRO3') {
      const rf = (p - 1) / p;
      tCommMs = ((b * 16 * h * h * rf) / bw) * 1e3;
      tCompMs = ((32 * h * h * tokens) / fPeak) * 1e3;
      ratio = tCommMs / tCompMs;
      const tMin = (b / 2) * rf * (fPeak / bw);
      threshLabel = `min micro-batch tokens <code>seq·mbs</code> = ${Math.ceil(tMin).toLocaleString()} tokens`;
      formula = 'b/(2·seq·mbs) · ((DP−1)/DP) · (F/BW)';
    } else if (mode === 'TP') {
      const tp = Math.min(p, 16);
      tCommMs = ((b * tokens * h * (tp - 1) / tp) / bw) * 1e3;
      tCompMs = ((2 * tokens * h * h / tp) / fPeak) * 1e3;
      ratio = tCommMs / tCompMs;
      const tpMax = Math.floor(1 + (2 * h / b) * (bw / fPeak));
      threshLabel = `critical <code>TP</code><sub>max</sub> = ${tpMax} (invariant to <code>seq</code> and <code>mbs</code>)`;
      formula = 'b(TP−1)/(2h) · (F/BW)';
    } else {
      const pp = Math.min(p, 16);
      const layersStage = Math.max(1, L / pp);
      tCommMs = ((b * tokens * h) / bw) * 1e3;
      tCompMs = ((32 * tokens * h * h * layersStage) / fPeak) * 1e3;
      ratio = tCommMs / tCompMs;
      const minLayers = (b * fPeak) / (32 * h * bw);
      threshLabel = `min layers/stage <i>L</i><sub>stage</sub> = ${fmtRatio(minLayers)} (current ${layersStage.toFixed(1)})`;
      formula = 'b·F / (32·h·L<sub>stage</sub>·BW)';
    }

    const hiddenPct = Math.min(100, (tCompMs / Math.max(tCommMs, 1e-12)) * 100);
    return { ratio, tCommMs, tCompMs, threshLabel, formula, hidden: ratio <= 1.0, hiddenPct };
  }

  /* ============================================================================
   * Widget 1 (#w-collectives): Collective Volume & Ring-vs-Tree Explorer
   * ============================================================================ */
  function initCollectivesWidget() {
    const fig = document.getElementById('w-collectives');
    if (!fig) return;

    const ops = ['AllReduce', 'ReduceScatter', 'AllGather', 'All-to-All', 'Broadcast', 'Reduce'];
    const nOpts = [2, 4, 8, 16, 32, 64, 128, 256];
    const mExps = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]; // 1 KiB .. 1 GiB
    const fabrics = {
      nvlink: { name: 'NVLink 450 GB/s', bw: 450, alpha: 5, nIdx: 2 },
      ib: { name: 'IB/EFA 50 GB/s', bw: 50, alpha: 10, nIdx: 4 },
      eth: { name: '100 GbE 12.5 GB/s', bw: 12.5, alpha: 25, nIdx: 4 },
    };

    const state = { op: 'AllReduce', fabric: 'ib', nIdx: 4, mIdx: 7, alpha: 10, bw: 50 }; // N=32, M=16 MiB, IB

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Collective operation">
          ${ops.map((o, i) => `<button type="button" id="col-op-${i}" data-op="${o}" class="${i === 0 ? 'on' : ''}" aria-pressed="${i === 0 ? 'true' : 'false'}">${o}</button>`).join('')}
        </div>
        <div class="seg" role="group" aria-label="Interconnect fabric">
          <button type="button" id="col-fab-nv" data-fab="nvlink" aria-pressed="false">NVLink 450 GB/s</button>
          <button type="button" id="col-fab-ib" data-fab="ib" class="on" aria-pressed="true">IB / EFA 50 GB/s</button>
          <button type="button" id="col-fab-eth" data-fab="eth" aria-pressed="false">100 GbE 12.5 GB/s</button>
        </div>
      </div>
      <div class="row sliders" style="margin-top:10px">
        <label><span>Ranks <i>N</i></span><input id="col-n" type="range" min="0" max="7" step="1" value="4"><output id="col-n-o">32</output></label>
        <label><span>Message <i>M</i></span><input id="col-m" type="range" min="0" max="10" step="1" value="7"><output id="col-m-o">16 MiB</output></label>
        <label><span>Hop latency <i>α</i></span><input id="col-a" type="range" min="1" max="50" step="1" value="10"><output id="col-a-o">10 µs</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="col-svg" viewBox="0 0 680 300" role="img" aria-label="Ring versus Binary Tree latency curve and collective volume comparison"></svg></div>
        <div class="readout" id="col-out"></div>
      </div>
    `);

    const opBtns = Array.from(fig.querySelectorAll('[data-op]'));
    const fabBtns = Array.from(fig.querySelectorAll('[data-fab]'));
    const sN = document.getElementById('col-n');
    const sM = document.getElementById('col-m');
    const sA = document.getElementById('col-a');
    const svg = document.getElementById('col-svg');
    const out = document.getElementById('col-out');

    function render() {
      const n = nOpts[state.nIdx];
      const msgBytes = Math.pow(2, mExps[state.mIdx]);
      const res = computeCollectives(state.op, n, msgBytes, state.bw, state.alpha);

      document.getElementById('col-n-o').textContent = String(n);
      document.getElementById('col-m-o').textContent = fmtBytes(msgBytes);
      document.getElementById('col-a-o').textContent = `${state.alpha} µs`;

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const cp = el('clipPath', { id: 'col-clip' }, defs);
      const lx = 54, ly = 38, lw = 316, lh = 204;
      el('rect', { x: lx, y: ly, width: lw, height: lh }, cp);

      el('rect', { x: 0, y: 0, width: 680, height: 300, rx: 6, fill: C.bg }, svg);

      // Left plot: Log-log Ring vs Binary-Tree AllReduce latency across 1 KiB..1 GiB
      svgText(svg, lx + lw / 2, 22, `AllReduce latency vs M (N = ${n}, ${state.bw} GB/s)`, {
        'text-anchor': 'middle', fill: C.fg, 'font-size': 12.5, 'font-weight': '600',
      });
      const xMin = Math.log10(1024), xMax = Math.log10(1073741824);
      const yMin = Math.log10(0.005), yMax = Math.log10(2000);
      const X = m => lx + ((Math.log10(m) - xMin) / (xMax - xMin)) * lw;
      const Y = ms => ly + lh - ((Math.log10(Math.max(ms, 0.001)) - yMin) / (yMax - yMin)) * lh;

      for (const yv of [0.01, 0.1, 1, 10, 100, 1000]) {
        const yy = Y(yv);
        el('line', { x1: lx, y1: yy, x2: lx + lw, y2: yy, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, lx - 6, yy + 3.5, String(yv), { 'text-anchor': 'end', fill: C.dim, 'font-size': 10 });
      }
      for (const xv of [1024, 65536, 1048576, 16777216, 268435456]) {
        const xx = X(xv);
        el('line', { x1: xx, y1: ly, x2: xx, y2: ly + lh, stroke: C.grid, 'stroke-width': 0.8 }, svg);
        const lbl = xv >= 1048576 ? `${Math.round(xv / 1048576)}M` : `${Math.round(xv / 1024)}K`;
        svgText(svg, xx, ly + lh + 15, lbl, { 'text-anchor': 'middle', fill: C.dim, 'font-size': 10 });
      }
      el('rect', { x: lx, y: ly, width: lw, height: lh, fill: 'none', stroke: C.dim, 'stroke-width': 1.1 }, svg);
      svgText(svg, lx + lw / 2, ly + lh + 32, 'Message size M (bytes)', { 'text-anchor': 'middle', fill: C.muted, 'font-size': 11 });
      svgText(svg, 14, ly + lh / 2, 'Latency (ms)', {
        'text-anchor': 'middle', fill: C.muted, 'font-size': 11, transform: `rotate(-90 14 ${ly + lh / 2})`,
      });

      const gClip = el('g', { 'clip-path': 'url(#col-clip)' }, svg);
      const ptsRing = [], ptsTree = [];
      for (let i = 0; i <= 40; i++) {
        const m = Math.pow(10, xMin + (i / 40) * (xMax - xMin));
        const r = computeCollectives(state.op, n, m, state.bw, state.alpha);
        ptsRing.push(`${X(m).toFixed(1)},${Y(r.tRingAR * 1e3).toFixed(1)}`);
        ptsTree.push(`${X(m).toFixed(1)},${Y(r.tTreeAR * 1e3).toFixed(1)}`);
      }
      el('polyline', { points: ptsRing.join(' '), fill: 'none', stroke: C.comm, 'stroke-width': 2.3 }, gClip);
      el('polyline', { points: ptsTree.join(' '), fill: 'none', stroke: C.act, 'stroke-width': 2.3 }, gClip);

      // Crossover marker if within frame
      if (res.mCross >= 1024 && res.mCross <= 1073741824) {
        const xc = X(res.mCross);
        el('line', { x1: xc, y1: ly + 19, x2: xc, y2: ly + lh, stroke: C.hi, 'stroke-width': 1.3, 'stroke-dasharray': '4 3' }, gClip);
        svgText(svg, Math.min(lx + lw - 42, Math.max(lx + 42, xc)), ly + 14, `M*=${fmtBytes(res.mCross)}`, {
          'text-anchor': 'middle', fill: C.hi, 'font-size': 10.5, 'font-weight': '600',
        });
      }

      // Current operating dot for Ring and Tree
      const cx = X(msgBytes);
      el('line', { x1: cx, y1: ly, x2: cx, y2: ly + lh, stroke: C.fg, 'stroke-width': 1, 'stroke-dasharray': '2 3', opacity: 0.45 }, gClip);
      el('circle', { cx, cy: Y(res.tRingAR * 1e3), r: 4.8, fill: C.comm, stroke: C.bg, 'stroke-width': 1.2 }, svg);
      el('circle', { cx, cy: Y(res.tTreeAR * 1e3), r: 4.8, fill: C.act, stroke: C.bg, 'stroke-width': 1.2 }, svg);

      // Legend under the axis title: inside the frame a curve or the M* line can always reach it
      el('line', { x1: lx + 58, y1: ly + lh + 47, x2: lx + 74, y2: ly + lh + 47, stroke: C.comm, 'stroke-width': 2.3 }, svg);
      svgText(svg, lx + 79, ly + lh + 51, 'Ring AllReduce', { fill: C.comm, 'font-size': 10.5 });
      el('line', { x1: lx + 178, y1: ly + lh + 47, x2: lx + 194, y2: ly + lh + 47, stroke: C.act, 'stroke-width': 2.3 }, svg);
      svgText(svg, lx + 199, ly + lh + 51, 'Binary Tree', { fill: C.act, 'font-size': 10.5 });

      // Right panel: Per-rank volume comparison across all 6 collectives
      const rx = 416, ry = 38, rw = 248, rh = 204;
      svgText(svg, rx + rw / 2, 22, `Per-rank bytes at M = ${fmtBytes(msgBytes)}`, {
        'text-anchor': 'middle', fill: C.fg, 'font-size': 12.5, 'font-weight': '600',
      });
      const maxV = Math.max(res.vols.AllReduce, msgBytes, 1);
      ops.forEach((opName, i) => {
        const y = ry + 10 + i * 32;
        const v = res.vols[opName];
        const isSel = opName === state.op;
        const bwBar = Math.max(4, (v / maxV) * 106);
        svgText(svg, rx + 76, y + 14, opName, {
          'text-anchor': 'end', fill: isSel ? C.hi : C.muted, 'font-size': 11, 'font-weight': isSel ? '600' : '400',
        });
        el('rect', { x: rx + 84, y: y + 3, width: 106, height: 16, rx: 3, fill: '#151923' }, svg);
        el('rect', {
          x: rx + 84, y: y + 3, width: bwBar, height: 16, rx: 3,
          fill: isSel ? C.hi : (opName === 'AllReduce' ? C.comm : C.fwd), opacity: isSel ? 0.92 : 0.65,
        }, svg);
        svgText(svg, rx + 196, y + 14, fmtBytes(v), {
          'text-anchor': 'start', fill: isSel ? C.fg : C.muted, 'font-size': 10,
        });
      });

      addSub(svg, 532, ry + rh + 28, 'AR: 2((N−1)/N)M | RS/AG/A2A: ((N−1)/N)M', '', '', {
        'text-anchor': 'middle', fill: C.muted, 'font-size': 9.5,
      });

      const crossStr = n >= 4 ? fmtBytes(res.mCross) : 'Ring beats unpipelined Tree for all M &gt; 0';
      const opNote = (state.op === 'Broadcast' || state.op === 'Reduce')
        ? ' Bar shows pipelined tree/ring per-rank volume M (an unpipelined star root transfers (N − 1)M).'
        : (state.op === 'All-to-All'
          ? ' Latency uses the idealized single-round 1·α model (α + ((N − 1)/N)M/BW) for full-bisection fabrics.'
          : '');
      out.innerHTML = `
        <p><strong>Active collective:</strong> <code>${state.op}</code> transfers <strong>${fmtBytes(res.activeBytes)}</strong> per rank in <strong>${res.stepsActive}</strong> steps (${fmtMs(res.tActive)} at ${state.bw} GB/s).${opNote}</p>
        <p><strong>Ring vs Binary Tree (AllReduce):</strong> Ring takes <strong>${fmtMs(res.tRingAR)}</strong> (${res.ringSteps} hops) versus Tree <strong>${fmtMs(res.tTreeAR)}</strong> (${res.treeSteps} hops). Regime winner: <strong style="color:${res.winner === 'Ring' ? C.comm : C.act}">${res.winner}</strong>.</p>
        <p><strong>Crossover M*:</strong> ${crossStr}. Below M*, O(log<sub>2</sub> N) hop latency wins; above M*, ring bandwidth saturation wins.</p>
      `;
    }

    opBtns.forEach(b => b.addEventListener('click', () => {
      state.op = b.getAttribute('data-op');
      setActive(opBtns, state.op, 'data-op');
      render();
    }));
    fabBtns.forEach(b => b.addEventListener('click', () => {
      const k = b.getAttribute('data-fab');
      state.fabric = k;
      state.bw = fabrics[k].bw;
      state.alpha = fabrics[k].alpha;
      state.nIdx = fabrics[k].nIdx;
      sN.value = String(state.nIdx);
      sA.value = String(state.alpha);
      setActive(fabBtns, k, 'data-fab');
      render();
    }));
    sN.addEventListener('input', () => { state.nIdx = Number(sN.value); render(); });
    sM.addEventListener('input', () => { state.mIdx = Number(sM.value); render(); });
    sA.addEventListener('input', () => { state.alpha = Number(sA.value); render(); });
    render();
  }

  /* ============================================================================
   * Widget 2 (#w-overlap): Appendix A3 Overlap Inequality Lab
   * ============================================================================ */
  function initOverlapWidget() {
    const fig = document.getElementById('w-overlap');
    if (!fig) return;

    const models = {
      m8: { name: 'Llama-8B', h: 4096, L: 32 },
      m70: { name: 'Llama-70B', h: 8192, L: 80 },
      m405: { name: 'Llama-405B', h: 16384, L: 126 },
    };
    const pOpts = [2, 4, 8, 16, 32, 64, 128];
    const tOpts = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
    const bwOpts = [12.5, 25, 50, 100, 200, 450, 900];
    const fOpts = [200, 400, 500, 750, 989, 1400, 1979];

    // Non-spoiler default: TP on Llama-405B, b=2, P=8, NVLink 450 GB/s, H100 989 TFLOP/s
    const state = { mode: 'TP', model: 'm405', b: 2, pIdx: 2, tIdx: 2, bwIdx: 5, fIdx: 4 };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Parallelism axis">
          <button type="button" id="ov-m-dp" data-mode="DP" aria-pressed="false">DP</button>
          <button type="button" id="ov-m-z3" data-mode="ZeRO3" aria-pressed="false">ZeRO-3 / FSDP</button>
          <button type="button" id="ov-m-tp" data-mode="TP" class="on" aria-pressed="true">TP</button>
          <button type="button" id="ov-m-pp" data-mode="PP" aria-pressed="false">PP</button>
        </div>
        <div class="seg" role="group" aria-label="Model scale">
          <button type="button" id="ov-mod-8" data-mod="m8" aria-pressed="false">8B (h=4096)</button>
          <button type="button" id="ov-mod-70" data-mod="m70" aria-pressed="false">70B (h=8192)</button>
          <button type="button" id="ov-mod-405" data-mod="m405" class="on" aria-pressed="true">405B (h=16384)</button>
        </div>
        <div class="seg" role="group" aria-label="Byte convention">
          <button type="button" id="ov-b-2" data-b="2" class="on" aria-pressed="true">BF16 bytes (b=2)</button>
          <button type="button" id="ov-b-1" data-b="1" aria-pressed="false">Element form (b=1)</button>
        </div>
      </div>
      <div class="row sliders" style="margin-top:10px">
        <label><span>Degree <i>P</i></span><input id="ov-p" type="range" min="0" max="6" step="1" value="2"><output id="ov-p-o">8</output></label>
        <label><span>Tokens <i>T</i></span><input id="ov-t" type="range" min="0" max="6" step="1" value="2"><output id="ov-t-o">4,096</output></label>
        <label><span>Link <i>BW</i></span><input id="ov-bw" type="range" min="0" max="6" step="1" value="5"><output id="ov-bw-o">450 GB/s</output></label>
        <label><span>Compute <i>F</i></span><input id="ov-f" type="range" min="0" max="6" step="1" value="4"><output id="ov-f-o">989 TF/s</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="ov-svg" viewBox="0 0 680 300" role="img" aria-label="Appendix A3 compute versus communication overlap ratio and bar comparison"></svg></div>
        <div class="readout" id="ov-out"></div>
      </div>
    `);

    const mBtns = Array.from(fig.querySelectorAll('[data-mode]'));
    const modBtns = Array.from(fig.querySelectorAll('[data-mod]'));
    const bBtns = Array.from(fig.querySelectorAll('[data-b]'));
    const sP = document.getElementById('ov-p');
    const sT = document.getElementById('ov-t');
    const sBw = document.getElementById('ov-bw');
    const sF = document.getElementById('ov-f');
    const svg = document.getElementById('ov-svg');
    const out = document.getElementById('ov-out');

    function render() {
      const mod = models[state.model];
      const rawP = pOpts[state.pIdx];
      const effP = (state.mode === 'TP' || state.mode === 'PP') ? Math.min(rawP, 16) : rawP;
      const tokens = tOpts[state.tIdx];
      const bw = bwOpts[state.bwIdx];
      const fTf = fOpts[state.fIdx];
      const res = computeOverlap(state.mode, mod.h, mod.L, state.b, effP, tokens, bw, fTf);

      document.getElementById('ov-p-o').textContent = String(effP);
      document.getElementById('ov-t-o').textContent = tokens.toLocaleString();
      document.getElementById('ov-bw-o').textContent = `${bw} GB/s`;
      document.getElementById('ov-f-o').textContent = `${fTf} TF/s`;

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const cp = el('clipPath', { id: 'ov-clip' }, defs);
      const lx = 54, ly = 38, lw = 322, lh = 204;
      el('rect', { x: lx, y: ly, width: lw, height: lh }, cp);
      el('rect', { x: 0, y: 0, width: 680, height: 300, rx: 6, fill: C.bg }, svg);

      // Left plot: ratio curve along active sweep axis. The log-y range of each axis holds every slider setting.
      const yRange = { DP: [5e-4, 300], ZeRO3: [5e-4, 300], TP: [0.004, 1000], PP: [5e-6, 10] }[state.mode];
      const yMin = Math.log10(yRange[0]), yMax = Math.log10(yRange[1]);
      const Y = r => ly + lh - ((Math.log10(Math.max(r, 1e-9)) - yMin) / (yMax - yMin)) * lh;
      const yOne = Y(1.0);

      // Shaded green hidden region below 1.0, red stall region above 1.0
      el('rect', { x: lx, y: yOne, width: lw, height: ly + lh - yOne, fill: C.ok, opacity: 0.09 }, svg);
      el('rect', { x: lx, y: ly, width: lw, height: yOne - ly, fill: C.oom, opacity: 0.06 }, svg);

      for (const e of [-5, -4, -3, -2, -1, 0, 1, 2]) {
        const yv = Number(`1e${e}`), yy = Y(yv);
        if (yv <= yRange[0] || yv >= yRange[1]) continue;
        el('line', { x1: lx, y1: yy, x2: lx + lw, y2: yy, stroke: yv === 1 ? C.ok : C.grid, 'stroke-width': yv === 1 ? 1.6 : 1, 'stroke-dasharray': yv === 1 ? '5 4' : '' }, svg);
        svgText(svg, lx - 6, yy + 3.5, e < -2 ? `10${{ 3: '⁻³', 4: '⁻⁴', 5: '⁻⁵' }[-e]}x` : `${yv}x`, { 'text-anchor': 'end', fill: yv === 1 ? C.ok : C.dim, 'font-size': 10 });
      }
      el('rect', { x: lx, y: ly, width: lw, height: lh, fill: 'none', stroke: C.dim, 'stroke-width': 1.1 }, svg);
      const yLbl = el('text', withInlineFill({
        x: 11, y: ly + lh / 2, 'text-anchor': 'middle', fill: C.muted, 'font-size': 10.5,
        transform: `rotate(-90 11 ${ly + lh / 2})`,
      }), svg);
      yLbl.appendChild(document.createTextNode('t'));
      el('tspan', { dy: '3', 'font-size': '8.5' }, yLbl).textContent = 'comm';
      el('tspan', { dy: '-3' }, yLbl).textContent = ' / t';
      el('tspan', { dy: '3', 'font-size': '8.5' }, yLbl).textContent = 'comp';

      const gClip = el('g', { 'clip-path': 'url(#ov-clip)' }, svg);
      let xTitle = '', curX = lx + lw / 2;
      const pts = [];

      if (state.mode === 'DP' || state.mode === 'ZeRO3') {
        const x0 = Math.log10(1024), x1 = Math.log10(65536);
        const X = v => lx + ((Math.log10(v) - x0) / (x1 - x0)) * lw;
        for (const xv of [1024, 4096, 16384, 65536]) {
          svgText(svg, X(xv), ly + lh + 15, `${xv / 1024}k`, { 'text-anchor': 'middle', fill: C.dim, 'font-size': 10 });
        }
        for (let i = 0; i <= 30; i++) {
          const tv = Math.pow(10, x0 + (i / 30) * (x1 - x0));
          const r = computeOverlap(state.mode, mod.h, mod.L, state.b, effP, tv, bw, fTf).ratio;
          pts.push(`${X(tv).toFixed(1)},${Y(r).toFixed(1)}`);
        }
        curX = X(tokens);
        xTitle = 'Local tokens per micro-batch (seq·mbs)';
      } else if (state.mode === 'TP') {
        const X = v => lx + ((v - 1) / 15) * lw;
        for (const xv of [1, 2, 4, 8, 12, 16]) {
          svgText(svg, X(xv), ly + lh + 15, String(xv), { 'text-anchor': 'middle', fill: C.dim, 'font-size': 10 });
        }
        for (let tp = 2; tp <= 16; tp++) {
          const r = computeOverlap('TP', mod.h, mod.L, state.b, tp, tokens, bw, fTf).ratio;
          pts.push(`${X(tp).toFixed(1)},${Y(r).toFixed(1)}`);
        }
        curX = X(effP);
        xTitle = 'Tensor Parallelism degree (TP)';
      } else {
        const X = v => lx + (Math.log2(v) / 6) * lw;
        for (const xv of [1, 2, 4, 8, 16, 32, 64]) {
          svgText(svg, X(xv), ly + lh + 15, String(xv), { 'text-anchor': 'middle', fill: C.dim, 'font-size': 10 });
        }
        for (let i = 0; i <= 24; i++) {
          const ls = Math.pow(2, i / 4);
          const r = computeOverlap('PP', mod.h, ls * effP, state.b, effP, tokens, bw, fTf).ratio;
          pts.push(`${X(ls).toFixed(1)},${Y(r).toFixed(1)}`);
        }
        curX = X(mod.L / effP);
        xTitle = 'Layers in next PP stage (L / PP), log scale';
      }

      const curveCol = res.hidden ? C.ok : C.oom;
      el('polyline', { points: pts.join(' '), fill: 'none', stroke: curveCol, 'stroke-width': 2.5 }, gClip);
      el('circle', { cx: curX, cy: Y(res.ratio), r: 5.5, fill: C.hi, stroke: C.bg, 'stroke-width': 1.4 }, svg);

      svgText(svg, lx + lw / 2, 22, `${state.mode} Overlap Ratio (${mod.name}, b=${state.b})`, {
        'text-anchor': 'middle', fill: C.fg, 'font-size': 12.5, 'font-weight': '600',
      });
      svgText(svg, lx + lw / 2, ly + lh + 32, xTitle, { 'text-anchor': 'middle', fill: C.muted, 'font-size': 11 });

      // Right panel: Compute vs Communication bar race
      const rx = 414, ry = 46, rw = 246;
      svgText(svg, rx + rw / 2, 22, 'Compute vs Communication Race', {
        'text-anchor': 'middle', fill: C.fg, 'font-size': 12.5, 'font-weight': '600',
      });
      const maxT = Math.max(res.tCompMs, res.tCommMs, 1e-6);
      const wComp = Math.max(6, (res.tCompMs / maxT) * 210);
      const wComm = Math.max(6, (res.tCommMs / maxT) * 210);

      svgText(svg, rx + 8, ry + 16, 'Compute time (hiding window)', { fill: C.fwd, 'font-size': 11, 'font-weight': '600' });
      el('rect', { x: rx + 8, y: ry + 24, width: 210, height: 24, rx: 4, fill: '#151923' }, svg);
      el('rect', { x: rx + 8, y: ry + 24, width: wComp, height: 24, rx: 4, fill: C.fwd, opacity: 0.88 }, svg);
      svgText(svg, wComp >= 68 ? rx + 14 : rx + 14 + wComp, ry + 40, fmtMs(res.tCompMs / 1e3), {
        fill: wComp >= 68 ? C.bg : C.fg, 'font-size': 11, 'font-weight': '600',
      });

      svgText(svg, rx + 8, ry + 78, 'Communication time', { fill: res.hidden ? C.ok : C.oom, 'font-size': 11, 'font-weight': '600' });
      el('rect', { x: rx + 8, y: ry + 86, width: 210, height: 24, rx: 4, fill: '#151923' }, svg);
      el('rect', { x: rx + 8, y: ry + 86, width: wComm, height: 24, rx: 4, fill: res.hidden ? C.ok : C.oom, opacity: 0.9 }, svg);
      svgText(svg, wComm >= 68 ? rx + 14 : rx + 14 + wComm, ry + 102, fmtMs(res.tCommMs / 1e3), {
        fill: wComm >= 68 ? C.bg : C.fg, 'font-size': 11, 'font-weight': '600',
      });

      // Status verdict card
      const vy = ry + 136;
      el('rect', {
        x: rx + 8, y: vy, width: 230, height: 74, rx: 6,
        fill: res.hidden ? C.ok : C.oom, 'fill-opacity': 0.14, stroke: res.hidden ? C.ok : C.oom, 'stroke-width': 1.5,
      }, svg);
      svgText(svg, rx + 123, vy + 26, res.hidden ? 'Overlap hidden (<= 1.0)' : 'Exposed comm stall (> 1.0)', {
        'text-anchor': 'middle', fill: res.hidden ? C.ok : C.oom, 'font-size': 12, 'font-weight': '600',
      });
      svgText(svg, rx + 123, vy + 52, `ratio = ${fmtRatio(res.ratio)}x`, {
        'text-anchor': 'middle', fill: C.fg, 'font-size': 13.5, 'font-weight': '600',
      });

      const pctText = res.hidden ? '100% of communication hidden behind compute.' : `Only ${res.hiddenPct.toFixed(1)}% hidden; ${(100 - res.hiddenPct).toFixed(1)}% stalls the GPU.`;
      out.innerHTML = `
        <p><strong>Formula:</strong> <code>t<sub>comm</sub> / t<sub>comp</sub> = ${res.formula}</code> = <strong style="color:${res.hidden ? C.ok : C.oom}">${fmtRatio(res.ratio)}x</strong>.</p>
        <p><strong>Timing race:</strong> <code>t<sub>comm</sub></code> = ${fmtMs(res.tCommMs / 1e3)} versus <code>t<sub>comp</sub></code> = ${fmtMs(res.tCompMs / 1e3)}. ${pctText}</p>
        <p><strong>Critical threshold:</strong> ${res.threshLabel}.</p>
      `;
    }

    mBtns.forEach(b => b.addEventListener('click', () => {
      state.mode = b.getAttribute('data-mode');
      setActive(mBtns, state.mode, 'data-mode');
      render();
    }));
    modBtns.forEach(b => b.addEventListener('click', () => {
      state.model = b.getAttribute('data-mod');
      setActive(modBtns, state.model, 'data-mod');
      render();
    }));
    bBtns.forEach(b => b.addEventListener('click', () => {
      state.b = Number(b.getAttribute('data-b'));
      setActive(bBtns, state.b, 'data-b');
      render();
    }));
    sP.addEventListener('input', () => { state.pIdx = Number(sP.value); render(); });
    sT.addEventListener('input', () => { state.tIdx = Number(sT.value); render(); });
    sBw.addEventListener('input', () => { state.bwIdx = Number(sBw.value); render(); });
    sF.addEventListener('input', () => { state.fIdx = Number(sF.value); render(); });
    render();
  }

  // Expose pure calculation helpers for Node verification without touching DOM
  if (typeof window !== 'undefined') {
    window.__APPA_WIDGET_MATH__ = { computeCollectives, computeOverlap };
    initCollectivesWidget();
    initOverlapWidget();
  }
})();
