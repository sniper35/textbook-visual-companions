/* Interactive and measured figures for Austin et al., How to Scale Your Model, Chapter 2.
 * Reads deterministic values from window.CH02 (assets/ch02-data.js).
 */
(function () {
  'use strict';
  const D = window.CH02;
  if (!D) return;

  const fx = (v, d = 1) => Number(v).toFixed(d);

  // ================================================================== Widget 1: Measured Apple M3 Max Memory Hierarchy
  function initM3HierarchyWidget() {
    const root = document.getElementById('w-m3-hierarchy');
    if (!root) return;
    const svg = root.querySelector('#w-m3-svg');
    const readout = root.querySelector('#w-m3-readout');
    const viewBtns = root.querySelectorAll('[data-m3view]');
    const state = { view: 'gbs' };

    const pts = D.m3_mem_bench.points;
    const dramBw = D.m3_mem_bench.dram_128mib_gb_s;

    function render() {
      const W = 560, H = 268;
      const pad = { l: 64, r: 28, t: 30, b: 44 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      const xMin = 16, xMax = 131072;
      const isRatio = state.view === 'ratio';
      const yMin = isRatio ? 0.8 : 60;
      const yMax = isRatio ? 2.5 : 195;

      const X = kib => pad.l + ((Math.log2(kib) - Math.log2(xMin)) / (Math.log2(xMax) - Math.log2(xMin))) * pw;
      const Y = v => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

      const val = p => (isRatio ? p.median_gb_s / dramBw : p.median_gb_s);
      const q25 = p => (isRatio ? p.q25_gb_s / dramBw : p.q25_gb_s);
      const q75 = p => (isRatio ? p.q75_gb_s / dramBw : p.q75_gb_s);

      // Build IQR band polygon
      const upper = pts.map(p => `${X(p.kib).toFixed(1)},${Y(q75(p)).toFixed(1)}`).join(' ');
      const lower = [...pts].reverse().map(p => `${X(p.kib).toFixed(1)},${Y(q25(p)).toFixed(1)}`).join(' ');
      const linePath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(p.kib).toFixed(1)},${Y(val(p)).toFixed(1)}`).join(' ');

      const xTicks = [16, 128, 1024, 16384, 131072];
      const fmtX = k => (k >= 1024 ? `${k / 1024} MiB` : `${k} KiB`);
      const yTicks = isRatio ? [1.0, 1.5, 2.0, 2.5] : [80, 110, 140, 170];

      // Cache tier vertical dividers at 128 KiB (L1 edge) and 16 MiB (L2/SLC drop)
      const xL1 = X(128), xL2 = X(16384);

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        <rect x="${pad.l}" y="${pad.t}" width="${(xL1 - pad.l).toFixed(1)}" height="${ph}" fill="#5CD0B3" fill-opacity="0.09"/>
        <rect x="${xL1.toFixed(1)}" y="${pad.t}" width="${(xL2 - xL1).toFixed(1)}" height="${ph}" fill="#58C4DD" fill-opacity="0.06"/>
        <rect x="${xL2.toFixed(1)}" y="${pad.t}" width="${(pad.l + pw - xL2).toFixed(1)}" height="${ph}" fill="#FC6255" fill-opacity="0.08"/>
        ${yTicks.map(v => {
          const yy = Y(v);
          return `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${pad.l + pw}" y2="${yy.toFixed(1)}" stroke="#1e2230" stroke-width="1"/>
                  <text x="${pad.l - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${isRatio ? fx(v, 1) + '×' : v}</text>`;
        }).join('')}
        ${xTicks.map(k => {
          const xx = X(k);
          return `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${pad.t + ph}" stroke="#191c26" stroke-width="1"/>
                  <text x="${xx.toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:10.5px;font-family:var(--mono)">${fmtX(k)}</text>`;
        }).join('')}
        <line x1="${xL1.toFixed(1)}" y1="${pad.t}" x2="${xL1.toFixed(1)}" y2="${pad.t + ph}" stroke="#5CD0B3" stroke-width="1.2" stroke-dasharray="4 3"/>
        <line x1="${xL2.toFixed(1)}" y1="${pad.t}" x2="${xL2.toFixed(1)}" y2="${pad.t + ph}" stroke="#FC6255" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="${((pad.l + xL1) / 2).toFixed(1)}" y="${pad.t + 15}" text-anchor="middle" style="fill:#5CD0B3;font-size:11px;font-weight:600">L1 (&le;128 KiB)</text>
        <text x="${((xL1 + xL2) / 2).toFixed(1)}" y="${pad.t + 15}" text-anchor="middle" style="fill:#58C4DD;font-size:11px;font-weight:600">L2 Cache</text>
        <text x="${((xL2 + pad.l + pw) / 2).toFixed(1)}" y="${pad.t + 15}" text-anchor="middle" style="fill:#FC6255;font-size:11px;font-weight:600">DRAM</text>
        <polygon points="${upper} ${lower}" fill="#83C167" fill-opacity="0.22"/>
        <path d="${linePath}" fill="none" stroke="#83C167" stroke-width="2.6"/>
        ${pts.map(p => `<circle cx="${X(p.kib).toFixed(1)}" cy="${Y(val(p)).toFixed(1)}" r="3.6" fill="#FFFF00" stroke="#0b0d12" stroke-width="1.2"/>`).join('')}
        <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
        <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#b8c0ce;font-size:11.5px">Working-set size (log2 scale, float32 NEON read+sum)</text>
        <text x="16" y="${pad.t + ph / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t + ph / 2})" style="fill:#b8c0ce;font-size:11.5px">${isRatio ? 'Bandwidth / 128 MiB DRAM' : 'Measured Bandwidth (GB/s)'}</text>
      `;

      const l2Pt = pts.find(p => p.kib === 2048) || pts[6];
      readout.innerHTML = `<p>Measured locally on <b>${D.m3_mem_bench.platform}</b> (<code>${D.m3_mem_bench.compiler}</code>, 9 trials per working set): streaming bandwidth drops cleanly from <b>${fx(D.m3_mem_bench.peak_l1_gb_s, 1)} GB/s</b> inside the 128 KiB L1 cache to <b>${fx(l2Pt.median_gb_s, 1)} GB/s</b> in L2 (256 KiB to 8 MiB) and <b>${fx(dramBw, 1)} GB/s</b> at 128 MiB DRAM (a <b>${fx(D.m3_mem_bench.ratio_l1_to_dram, 2)}&times;</b> single-core cliff). A Cloud TPU amplifies this same hierarchy wall to ~22&times; between programmer-managed VMEM (128 MiB on v5e) and off-die HBM.</p>`;
    }

    viewBtns.forEach(b => b.addEventListener('click', () => {
      state.view = b.dataset.m3view;
      viewBtns.forEach(x => x.classList.toggle('on', x === b));
      render();
    }));
    render();
  }

  // ================================================================== Widget 2: Interactive TPU ICI Collective Explorer
  function initTpuCollectiveWidget() {
    const root = document.getElementById('w-tpu-collective');
    if (!root) return;

    const chipBtns = root.querySelectorAll('[data-chip]');
    const collBtns = root.querySelectorAll('[data-coll]');
    const wrapBtns = root.querySelectorAll('[data-wrap]');
    const slN = root.querySelector('#w-ic-n');
    const outN = root.querySelector('#w-ic-n-out');
    const slV = root.querySelector('#w-ic-v');
    const outV = root.querySelector('#w-ic-v-out');
    const svg = root.querySelector('#w-ic-svg');
    const readout = root.querySelector('#w-ic-readout');

    const nVals = [2, 4, 8, 16];
    const vKibVals = [16, 64, 256, 1024, 4096, 16384, 65536, 262144];
    const state = { chip: 'tpu_v5p', coll: 'all_gather', wrap: true, N: 4, vKib: 65536 };

    const fmtSize = kib => (kib >= 1024 ? `${kib / 1024} MiB` : `${kib} KiB`);

    function evalCost(vBytes, N, bw1w, kind, wrap) {
      const bwEff = wrap ? 2 * bw1w : bw1w;
      const hops = wrap ? Math.floor(N / 2) : (N - 1);
      const ringF = (N - 1) / N;
      const tHop = 1e-6;
      let tLat, tBw;
      if (kind === 'all_gather' || kind === 'reduce_scatter') {
        tLat = tHop * hops;
        tBw = (vBytes * ringF) / bwEff;
      } else if (kind === 'all_reduce') {
        tLat = 2 * tHop * hops;
        tBw = (2 * vBytes * ringF) / bwEff;
      } else {
        // all_to_all: 0.25 * V / bwEff (bwEff already drops 2x from W_bidi to W_1way on open mesh)
        tLat = tHop * hops;
        tBw = (0.25 * vBytes) / bwEff;
      }
      return { hops, bwEff, tLat, tBw, tMax: Math.max(tLat, tBw), tSum: tLat + tBw };
    }

    function sync() {
      slN.min = 0; slN.max = nVals.length - 1; slN.value = nVals.indexOf(state.N);
      outN.textContent = String(state.N);
      slV.min = 0; slV.max = vKibVals.length - 1; slV.value = vKibVals.indexOf(state.vKib);
      outV.textContent = fmtSize(state.vKib);
      chipBtns.forEach(b => b.classList.toggle('on', b.dataset.chip === state.chip));
      collBtns.forEach(b => b.classList.toggle('on', b.dataset.coll === state.coll));
      wrapBtns.forEach(b => b.classList.toggle('on', (b.dataset.wrap === '1') === state.wrap));
    }

    function render() {
      const hw = D.hardware[state.chip];
      const vBytes = state.vKib * 1024;
      const cur = evalCost(vBytes, state.N, hw.ici_1way_bps, state.coll, state.wrap);
      const alt = evalCost(vBytes, state.N, hw.ici_1way_bps, state.coll, !state.wrap);

      // Crossover byte volume where tLat == tBw
      const vCross = vBytes * (cur.tLat / cur.tBw);

      const W = 560, H = 268;
      const pad = { l: 64, r: 28, t: 30, b: 44 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      const xMin = 16 * 1024, xMax = 262144 * 1024;
      const yMin = 1e-6, yMax = 5e-2;
      const X = b => pad.l + ((Math.log10(b) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
      const Y = t => pad.t + ph - ((Math.log10(Math.max(yMin, Math.min(yMax, t))) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;

      const sampleV = [];
      for (let i = 0; i <= 40; i++) {
        sampleV.push(Math.pow(10, Math.log10(xMin) + (i / 40) * (Math.log10(xMax) - Math.log10(xMin))));
      }
      const pathCur = sampleV.map((b, i) => `${i === 0 ? 'M' : 'L'}${X(b).toFixed(1)},${Y(evalCost(b, state.N, hw.ici_1way_bps, state.coll, state.wrap).tMax).toFixed(1)}`).join(' ');
      const pathAlt = sampleV.map((b, i) => `${i === 0 ? 'M' : 'L'}${X(b).toFixed(1)},${Y(evalCost(b, state.N, hw.ici_1way_bps, state.coll, !state.wrap).tMax).toFixed(1)}`).join(' ');

      const xTicks = [16 * 1024, 256 * 1024, 4096 * 1024, 65536 * 1024, 262144 * 1024];
      const fmtTick = b => (b >= 1024 * 1024 ? `${b / (1024 * 1024)}M` : `${b / 1024}K`);
      const yTicks = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2];
      const fmtT = t => (t >= 1e-3 ? `${fx(t * 1e3, 0)} ms` : `${fx(t * 1e6, 0)} us`);

      const px = X(vBytes), py = Y(cur.tMax);
      const isLatBound = cur.tLat >= cur.tBw;
      const ptCol = isLatBound ? '#FC6255' : '#83C167';
      const lblAlign = px > W - 160 ? 'end' : 'start';
      const lblDx = px > W - 160 ? -10 : 10;

      const xCross = vCross >= xMin && vCross <= xMax ? X(vCross) : null;

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        ${xCross ? `<rect x="${pad.l}" y="${pad.t}" width="${(xCross - pad.l).toFixed(1)}" height="${ph}" fill="#FC6255" fill-opacity="0.08"/>` : ''}
        ${xCross ? `<rect x="${xCross.toFixed(1)}" y="${pad.t}" width="${(pad.l + pw - xCross).toFixed(1)}" height="${ph}" fill="#83C167" fill-opacity="0.08"/>` : ''}
        ${yTicks.map(v => {
          const yy = Y(v);
          return `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${pad.l + pw}" y2="${yy.toFixed(1)}" stroke="#1e2230" stroke-width="1"/>
                  <text x="${pad.l - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:10.5px;font-family:var(--mono)">${fmtT(v)}</text>`;
        }).join('')}
        ${xTicks.map(b => {
          const xx = X(b);
          return `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${pad.t + ph}" stroke="#191c26" stroke-width="1"/>
                  <text x="${xx.toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:10.5px;font-family:var(--mono)">${fmtTick(b)}</text>`;
        }).join('')}
        ${xCross ? `<line x1="${xCross.toFixed(1)}" y1="${pad.t}" x2="${xCross.toFixed(1)}" y2="${pad.t + ph}" stroke="#F0AC5F" stroke-width="1.3" stroke-dasharray="4 3"/>
                    <text x="${xCross.toFixed(1)}" y="${pad.t + 14}" text-anchor="${xCross > W - 120 ? 'end' : 'start'}" dx="${xCross > W - 120 ? -6 : 6}" style="fill:#F0AC5F;font-size:10.5px;font-family:var(--mono)">lat=BW: ${vCross >= 1024 * 1024 ? fx(vCross / (1024 * 1024), 2) + ' MiB' : fx(vCross / 1024, 0) + ' KiB'}</text>` : ''}
        <path d="${pathAlt}" fill="none" stroke="#6c7484" stroke-width="1.6" stroke-dasharray="5 4"/>
        <path d="${pathCur}" fill="none" stroke="${state.wrap ? '#83C167' : '#FF862F'}" stroke-width="2.6"/>
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="5.5" fill="${ptCol}" stroke="#0b0d12" stroke-width="1.5"/>
        <text x="${(px + lblDx).toFixed(1)}" y="${Math.max(pad.t + 26, py - 10).toFixed(1)}" text-anchor="${lblAlign}" style="fill:${ptCol};font-size:11px;font-family:var(--mono);font-weight:600">${cur.tMax >= 1e-3 ? fx(cur.tMax * 1e3, 2) + ' ms' : fx(cur.tMax * 1e6, 1) + ' us'}</text>
        <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
        <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#b8c0ce;font-size:11.5px">Tensor volume V (bytes, log10 scale)</text>
        <text x="16" y="${pad.t + ph / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t + ph / 2})" style="fill:#b8c0ce;font-size:11.5px">Roofline max(T<tspan dy="3" font-size="8.5">lat</tspan><tspan dy="-3">, T</tspan><tspan dy="3" font-size="8.5">BW</tspan><tspan dy="-3">)</tspan></text>
      `;

      const modeName = state.wrap ? 'bidirectional ring (wraparound active)' : 'open mesh (no wraparound)';
      const ratioStr = state.wrap
        ? `${fx(alt.tMax / cur.tMax, 2)}&times; faster than open mesh`
        : `${fx(cur.tMax / alt.tMax, 2)}&times; slower than wrapped ring`;
      const regime = isLatBound ? '<span class="c-bad">latency-bound</span>' : '<span class="c-n">bandwidth-bound</span>';
      readout.innerHTML = `<p><b>${hw.name}</b> along a 1D axis of <i>N</i> = ${state.N} chips (${modeName}, effective ICI bandwidth <b>${fx(cur.bwEff / 1e9, 0)} GB/s</b>): for <b>${fmtSize(state.vKib)}</b>, latency floor is <b>${fx(cur.tLat * 1e6, 1)} &mu;s</b> (${cur.hops} hops) and bandwidth term is <b>${cur.tBw >= 1e-3 ? fx(cur.tBw * 1e3, 2) + ' ms' : fx(cur.tBw * 1e6, 1) + ' &mu;s'}</b>, giving roofline time max(<i>T</i><sub>lat</sub>, <i>T</i><sub>BW</sub>) = <b>${cur.tMax >= 1e-3 ? fx(cur.tMax * 1e3, 2) + ' ms' : fx(cur.tMax * 1e6, 1) + ' &mu;s'}</b> (${regime}; ${ratioStr}). Dashed grey curve shows the ${state.wrap ? 'open-mesh' : 'wrapped-ring'} alternative.</p>`;
    }

    chipBtns.forEach(b => b.addEventListener('click', () => { state.chip = b.dataset.chip; sync(); render(); }));
    collBtns.forEach(b => b.addEventListener('click', () => { state.coll = b.dataset.coll; sync(); render(); }));
    wrapBtns.forEach(b => b.addEventListener('click', () => { state.wrap = b.dataset.wrap === '1'; sync(); render(); }));
    slN.addEventListener('input', () => { state.N = nVals[Number(slN.value)]; sync(); render(); });
    slV.addEventListener('input', () => { state.vKib = vKibVals[Number(slV.value)]; sync(); render(); });
    sync();
    render();
  }

  // ================================================================== Widget 3: Interactive MXU Padding & Pipeline Explorer
  function initSystolicWidget() {
    const root = document.getElementById('w-systolic-eff');
    if (!root) return;

    const dimBtns = root.querySelectorAll('[data-mxudim]');
    const cntBtns = root.querySelectorAll('[data-nmxu]');
    const slM = root.querySelector('#w-mx-m');
    const outM = root.querySelector('#w-mx-m-out');
    const slK = root.querySelector('#w-mx-k');
    const outK = root.querySelector('#w-mx-k-out');
    const slN = root.querySelector('#w-mx-n');
    const outN = root.querySelector('#w-mx-n-out');
    const svg = root.querySelector('#w-mx-svg');
    const readout = root.querySelector('#w-mx-readout');

    const mVals = [8, 32, 64, 128, 256, 512, 1024, 2048];
    const knVals = [64, 128, 130, 192, 256, 260, 512, 1024];
    const state = { S: 128, nMxu: 1, M: 256, K: 130, N: 130 };

    function sync() {
      slM.min = 0; slM.max = mVals.length - 1; slM.value = mVals.indexOf(state.M);
      outM.textContent = String(state.M);
      slK.min = 0; slK.max = knVals.length - 1; slK.value = knVals.indexOf(state.K);
      outK.textContent = String(state.K);
      slN.min = 0; slN.max = knVals.length - 1; slN.value = knVals.indexOf(state.N);
      outN.textContent = String(state.N);
      dimBtns.forEach(b => b.classList.toggle('on', Number(b.dataset.mxudim) === state.S));
      cntBtns.forEach(b => b.classList.toggle('on', Number(b.dataset.nmxu) === state.nMxu));
    }

    function render() {
      const { S, nMxu, M, K, N } = state;
      const kPad = Math.ceil(K / S) * S;
      const nUnit = S * nMxu;
      const nPad = Math.ceil(N / nUnit) * nUnit;
      const spatial = (K / kPad) * (N / nPad);
      const temporal = M / (M + S - 1);
      const combined = spatial * temporal;

      const W = 560, H = 264;
      // Left: tiled K x N spatial padding visualization (180x180 box)
      const bx = 44, by = 48, bw = 176, bh = 176;
      const activeW = (N / nPad) * bw;
      const activeH = (K / kPad) * bh;
      const nTilesK = kPad / S;
      const nTilesN = nPad / nUnit;

      // Grid lines showing individual tiles
      let gridLines = '';
      for (let i = 1; i < nTilesN; i++) {
        const gx = bx + (i / nTilesN) * bw;
        gridLines += `<line x1="${gx.toFixed(1)}" y1="${by}" x2="${gx.toFixed(1)}" y2="${by + bh}" stroke="#9aa2b1" stroke-width="1" stroke-dasharray="3 2"/>`;
      }
      for (let j = 1; j < nTilesK; j++) {
        const gy = by + (j / nTilesK) * bh;
        gridLines += `<line x1="${bx}" y1="${gy.toFixed(1)}" x2="${bx + bw}" y2="${gy.toFixed(1)}" stroke="#9aa2b1" stroke-width="1" stroke-dasharray="3 2"/>`;
      }

      // Right: Three horizontal efficiency bars
      const bars = [
        { y: 66, lbl: `Spatial (K=${K}/${kPad}, N=${N}/${nPad})`, v: spatial, col: spatial >= 0.8 ? '#83C167' : '#FC6255' },
        { y: 128, lbl: `Temporal fill (M=${M} / (${M}+${S - 1}))`, v: temporal, col: temporal >= 0.7 ? '#58C4DD' : '#F0AC5F' },
        { y: 190, lbl: 'Combined MXU utilization', v: combined, col: combined >= 0.65 ? '#83C167' : (combined >= 0.35 ? '#F0AC5F' : '#FC6255') },
      ];

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        <text x="${bx + bw / 2}" y="28" text-anchor="middle" style="fill:#e6eaf2;font-size:12px;font-weight:600">Padded weight tile: ${kPad} × ${nPad}</text>
        <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="#FC6255" fill-opacity="0.16" stroke="#6c7484" stroke-width="1.4" rx="4"/>
        <rect x="${bx}" y="${by}" width="${activeW.toFixed(1)}" height="${activeH.toFixed(1)}" fill="#83C167" fill-opacity="0.46" stroke="#83C167" stroke-width="1.6" rx="3"/>
        ${gridLines}
        <text x="${bx + bw / 2}" y="${by + bh + 20}" text-anchor="middle" style="fill:#b8c0ce;font-size:11px;font-family:var(--mono)">Active ${K}×${N} (${fx(spatial * 100, 1)}%)</text>
        ${bars.map(b => {
          const rx = 264, rw = 264;
          return `<text x="${rx}" y="${b.y - 8}" text-anchor="start" style="fill:#cfd6e4;font-size:11.5px">${b.lbl}</text>
                  <rect x="${rx}" y="${b.y}" width="${rw}" height="24" fill="#171b24" stroke="#2c3345" stroke-width="1" rx="4"/>
                  <rect x="${rx}" y="${b.y}" width="${(rw * b.v).toFixed(1)}" height="24" fill="${b.col}" fill-opacity="0.55" stroke="${b.col}" stroke-width="1.4" rx="4"/>
                  <text x="${rx + rw - 8}" y="${b.y + 16}" text-anchor="end" style="fill:#ffffff;font-size:11.5px;font-family:var(--mono);font-weight:600">${fx(b.v * 100, 1)}%</text>`;
        }).join('')}
      `;

      readout.innerHTML = `<p>On a <b>${S}&times;${S}</b> systolic array with <b>${nMxu} MXU${nMxu > 1 ? 's' : ''}</b> (tiling unit ${S} on <i>K</i> and ${nUnit} on <i>N</i>), matrix shape [<i>M</i>=${M}, <i>K</i>=${K}] &middot; [<i>K</i>=${K}, <i>N</i>=${N}] pads to <b>${kPad}&times;${nPad}</b>, wasting <b>${fx((1 - spatial) * 100, 1)}%</b> of spatial MAC lanes. Across <i>M</i> = ${M} activation rows, the (${S}&minus;1)-cycle pipeline fill/drain bubble yields <b>${fx(temporal * 100, 1)}%</b> temporal efficiency and <b>${fx(combined * 100, 1)}%</b> combined utilization.</p>`;
    }

    dimBtns.forEach(b => b.addEventListener('click', () => { state.S = Number(b.dataset.mxudim); sync(); render(); }));
    cntBtns.forEach(b => b.addEventListener('click', () => { state.nMxu = Number(b.dataset.nmxu); sync(); render(); }));
    slM.addEventListener('input', () => { state.M = mVals[Number(slM.value)]; sync(); render(); });
    slK.addEventListener('input', () => { state.K = knVals[Number(slK.value)]; sync(); render(); });
    slN.addEventListener('input', () => { state.N = knVals[Number(slN.value)]; sync(); render(); });
    sync();
    render();
  }

  // ================================================================== Folded Chart: Exercise 2.4 (HBM vs VMEM latency)
  function initEx24Chart() {
    const svg = document.getElementById('w-ex24-svg');
    if (!svg) return;
    const ex = D.exercises.ex24;
    const curve = ex.curve;

    const W = 540, H = 276;
    const pad = { l: 64, r: 28, t: 28, b: 44 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

    const xMin = 1, xMax = 2048;
    const yMin = 0.2, yMax = 2000;
    const X = b => pad.l + ((Math.log10(b) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
    const Y = u => pad.t + ph - ((Math.log10(Math.max(yMin, Math.min(yMax, u))) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;

    const mkPath = key => curve.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(p.B).toFixed(1)},${Y(p[key]).toFixed(1)}`).join(' ');
    const xTicks = [1, 4, 16, 64, 256, 1024];
    const yTicks = [1, 10, 100, 1000];

    const xHbm = X(ex.b_crit_hbm_exact);
    const yHbm = Y(ex.t_math_coeff_us_per_b * ex.b_crit_hbm_exact);
    const xVmem = X(ex.b_crit_vmem_exact);
    const yVmem = Y(ex.t_math_coeff_us_per_b * ex.b_crit_vmem_exact);

    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
      ${yTicks.map(v => {
        const yy = Y(v);
        return `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${pad.l + pw}" y2="${yy.toFixed(1)}" stroke="#1e2230" stroke-width="1"/>
                <text x="${pad.l - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:10.5px;font-family:var(--mono)">${v} us</text>`;
      }).join('')}
      ${xTicks.map(b => {
        const xx = X(b);
        return `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${pad.t + ph}" stroke="#191c26" stroke-width="1"/>
                <text x="${xx.toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:10.5px;font-family:var(--mono)">${b}</text>`;
      }).join('')}
      <path d="${mkPath('t_hbm_us')}" fill="none" stroke="#58C4DD" stroke-width="2.2" stroke-dasharray="5 3"/>
      <path d="${mkPath('t_vmem_us')}" fill="none" stroke="#5CD0B3" stroke-width="2.2" stroke-dasharray="5 3"/>
      <path d="${mkPath('t_math_us')}" fill="none" stroke="#83C167" stroke-width="2.6"/>
      <line x1="${xHbm.toFixed(1)}" y1="${yHbm.toFixed(1)}" x2="${xHbm.toFixed(1)}" y2="${pad.t + ph}" stroke="#58C4DD" stroke-width="1.2" stroke-dasharray="3 3"/>
      <line x1="${xVmem.toFixed(1)}" y1="${yVmem.toFixed(1)}" x2="${xVmem.toFixed(1)}" y2="${pad.t + ph}" stroke="#5CD0B3" stroke-width="1.2" stroke-dasharray="3 3"/>
      <circle cx="${xHbm.toFixed(1)}" cy="${yHbm.toFixed(1)}" r="5" fill="#58C4DD" stroke="#0b0d12" stroke-width="1.4"/>
      <circle cx="${xVmem.toFixed(1)}" cy="${yVmem.toFixed(1)}" r="5" fill="#5CD0B3" stroke="#0b0d12" stroke-width="1.4"/>
      <text x="${(xHbm - 8).toFixed(1)}" y="${(yHbm - 10).toFixed(1)}" text-anchor="end" style="fill:#58C4DD;font-size:10.5px;font-family:var(--mono);font-weight:600">HBM knee: B = 262.7 (89.5 us)</text>
      <text x="${(xVmem + 8).toFixed(1)}" y="${(yVmem + 16).toFixed(1)}" text-anchor="start" style="fill:#5CD0B3;font-size:10.5px;font-family:var(--mono);font-weight:600">VMEM knee: B = 11.1 (3.8 us)</text>
      <text x="${pad.l + pw - 6}" y="${Y(curve[curve.length - 1].t_math_us) - 8}" text-anchor="end" style="fill:#83C167;font-size:11px;font-weight:600">T<tspan dy="3" font-size="8.5">math</tspan><tspan dy="-3"> (int8 MXU)</tspan></text>
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#6c7484" stroke-width="1.3"/>
      <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#b8c0ce;font-size:11.5px">Batch size B (log10 scale)</text>
      <text x="16" y="${pad.t + ph / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t + ph / 2})" style="fill:#b8c0ce;font-size:11.5px">Time (microseconds, log10)</text>
    `;
  }

  initM3HierarchyWidget();
  initTpuCollectiveWidget();
  initSystolicWidget();
  initEx24Chart();
})();
