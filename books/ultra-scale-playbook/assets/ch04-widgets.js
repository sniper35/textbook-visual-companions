/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 4 interactive SVG widgets.
 * Two interactive explorers:
 *   1. #w-mask-lab    : Contiguous vs Zig-Zag vs Striped causal mask & per-step load-balance lab
 *   2. #w-overlap-lab : Ring Attention vs AllGather KV overlap roofline & temporary HBM lab
 * Requires assets/ch04-data.js (window.CH04).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    fwd: '#58C4DD', bwd: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
    tp: '#D147BD', cp: '#ECABC1',
    fg: '#ece8dd', muted: '#a39f91', dim: '#6d6b63', grid: '#232734', bg: '#0b0d12',
    GPU: ['#58C4DD', '#FF862F', '#5CD0B3', '#CAA3E8', '#D147BD', '#F0AC5F', '#83C167', '#ECABC1'],
  };

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (parent) parent.appendChild(node);
    return node;
  }

  function svgText(parent, x, y, text, attrs) {
    const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = text;
    return t;
  }

  function addSub(parent, x, y, base, sub, tail, attrs) {
    const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
    t.appendChild(document.createTextNode(base));
    const ts = el('tspan', { dy: '3', 'font-size': '9' }, t);
    ts.textContent = sub;
    if (tail) {
      const t2 = el('tspan', { dy: '-3' }, t);
      t2.textContent = tail;
    }
    return t;
  }

  function setPressed(btns, activeVal, attr) {
    btns.forEach(b => {
      const on = b.getAttribute(attr) === String(activeVal);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.classList.toggle('on', on);
    });
  }

  /* ================================================================
   * Widget 1 (#w-mask-lab): Causal Attention Mask & Load-Balance Lab
   * ================================================================ */
  function initMaskLab() {
    const fig = document.getElementById('w-mask-lab');
    if (!fig) return;

    const state = { mode: 'zigzag', cp: 4, stepView: 0 }; // stepView: 0 = all steps, 1..cp = specific step

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Sequence sharding scheme">
          <button type="button" id="ml-m-contig" data-mode="contiguous" aria-pressed="false">Contiguous</button>
          <button type="button" id="ml-m-zigzag" data-mode="zigzag" aria-pressed="true" class="on">Zig-Zag (2×CP)</button>
          <button type="button" id="ml-m-striped" data-mode="striped" aria-pressed="false">Striped (mod CP)</button>
        </div>
        <div class="seg" role="group" aria-label="Context parallelism degree">
          <button type="button" id="ml-cp-2" data-cp="2" aria-pressed="false">CP = 2</button>
          <button type="button" id="ml-cp-4" data-cp="4" aria-pressed="true" class="on">CP = 4</button>
          <button type="button" id="ml-cp-8" data-cp="8" aria-pressed="false">CP = 8</button>
        </div>
        <label><span>Ring hop view</span> <input id="ml-step" type="range" min="0" max="4" step="1" value="0"> <output id="ml-step-o">All</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="ml-svg" viewBox="0 0 600 322" role="img" aria-label="Causal attention mask and per-GPU load balance"></svg></div>
        <div class="readout" id="ml-out"></div>
      </div>
    `);

    const modeBtns = Array.from(fig.querySelectorAll('[data-mode]'));
    const cpBtns = Array.from(fig.querySelectorAll('[data-cp]'));
    const sStep = document.getElementById('ml-step');
    const oStep = document.getElementById('ml-step-o');
    const svg = document.getElementById('ml-svg');
    const out = document.getElementById('ml-out');

    function ownerOf(idx, nTok, cp, mode) {
      if (mode === 'contiguous') return Math.min(cp - 1, Math.floor((idx * cp) / nTok));
      if (mode === 'striped') return idx % cp;
      const chunk = Math.floor((idx * 2 * cp) / nTok);
      return chunk < cp ? chunk : (2 * cp - 1 - chunk);
    }

    function render() {
      const cp = state.cp;
      const nTok = cp === 8 ? 32 : 16;
      sStep.max = String(cp);
      if (state.stepView > cp) {
        state.stepView = 0;
        sStep.value = '0';
      }
      oStep.textContent = state.stepView === 0 ? 'All' : `Step ${state.stepView}`;

      // Build exact per-rank and per-step pair counts
      const owners = Array.from({ length: nTok }, (_, i) => ownerOf(i, nTok, cp, state.mode));
      const totalPerRank = new Array(cp).fill(0);
      const activePerRank = new Array(cp).fill(0);
      const stepMat = Array.from({ length: cp }, () => new Array(cp).fill(0));

      for (let r = 0; r < nTok; r++) {
        const gQ = owners[r];
        for (let c = 0; c <= r; c++) {
          const gK = owners[c];
          const hop = ((gQ - gK) % cp + cp) % cp; // step k = 0..cp-1 when rank gQ holds K from gK
          totalPerRank[gQ]++;
          stepMat[hop][gQ]++;
          if (state.stepView === 0 || hop === state.stepView - 1) {
            activePerRank[gQ]++;
          }
        }
      }

      const totalPairs = (nTok * (nTok + 1)) / 2;
      const meanPairs = totalPairs / cp;
      const maxPairs = Math.max(...totalPerRank);
      const minPairs = Math.min(...totalPerRank);
      const maxOverMean = maxPairs / meanPairs;
      const maxOverMin = maxPairs / Math.max(1, minPairs);
      const syncWall = stepMat.reduce((acc, row) => acc + Math.max(...row), 0);
      const syncSlowdown = syncWall / meanPairs;

      // Contiguous baseline synchronous wall for exact speedup calculation
      const cOwners = Array.from({ length: nTok }, (_, i) => ownerOf(i, nTok, cp, 'contiguous'));
      const cStepMat = Array.from({ length: cp }, () => new Array(cp).fill(0));
      for (let r = 0; r < nTok; r++) {
        const gQ = cOwners[r];
        for (let c = 0; c <= r; c++) {
          const hop = ((gQ - cOwners[c]) % cp + cp) % cp;
          cStepMat[hop][gQ]++;
        }
      }
      const contigWall = cStepMat.reduce((acc, row) => acc + Math.max(...row), 0);
      const speedupVsContig = contigWall / syncWall;

      // Draw SVG
      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 600, height: 322, rx: 6, fill: C.bg }, svg);

      const mx = 36, my = 38, sz = 256, cell = sz / nTok;
      const modeTitle = state.mode === 'zigzag'
        ? `Zig-Zag ${nTok}×${nTok} Mask (CP = ${cp})`
        : state.mode === 'striped'
          ? `Striped ${nTok}×${nTok} Mask (CP = ${cp})`
          : `Contiguous ${nTok}×${nTok} Mask (CP = ${cp})`;
      svgText(svg, mx + sz / 2, 22, modeTitle, {
        'text-anchor': 'middle', fill: state.mode === 'zigzag' ? C.ok : state.mode === 'contiguous' ? C.oom : C.hi, 'font-weight': '600',
      });

      for (let r = 0; r < nTok; r++) {
        const gQ = owners[r];
        for (let c = 0; c < nTok; c++) {
          const cx = mx + c * cell, cy = my + r * cell;
          if (c <= r) {
            const gK = owners[c];
            const hop = ((gQ - gK) % cp + cp) % cp;
            const inStep = state.stepView === 0 || hop === state.stepView - 1;
            el('rect', {
              x: (cx + 0.4).toFixed(2), y: (cy + 0.4).toFixed(2),
              width: Math.max(1, cell - 0.8).toFixed(2), height: Math.max(1, cell - 0.8).toFixed(2),
              fill: C.GPU[gQ % C.GPU.length], opacity: inStep ? '0.84' : '0.14',
            }, svg);
          } else {
            el('rect', {
              x: (cx + 0.4).toFixed(2), y: (cy + 0.4).toFixed(2),
              width: Math.max(1, cell - 0.8).toFixed(2), height: Math.max(1, cell - 0.8).toFixed(2),
              fill: '#131620',
            }, svg);
          }
        }
      }
      el('rect', { x: mx, y: my, width: sz, height: sz, fill: 'none', stroke: C.dim, 'stroke-width': 1.2 }, svg);
      svgText(svg, mx + sz / 2, my + sz + 18, `Key / Value token j (1..${nTok})`, { 'text-anchor': 'middle', fill: C.muted, 'font-size': 11.5 });

      // Right chart: per-GPU causal pair counts (active step or total)
      const bx = 344, by = 46, bw = 204, bh = 240;
      const shown = activePerRank;
      const meanShown = shown.reduce((a, b) => a + b, 0) / cp;
      const maxBar = Math.max(...shown, meanShown, 1) * 1.12;
      const barTitle = state.stepView === 0 ? 'Total causal pairs / GPU' : `Ring Step ${state.stepView} pairs / GPU`;
      svgText(svg, bx + bw / 2, 22, barTitle, { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });

      const slotH = bh / cp;
      const barH = Math.min(26, slotH * 0.62);
      for (let g = 0; g < cp; g++) {
        const cy = by + g * slotH + (slotH - barH) / 2;
        const w = (shown[g] / maxBar) * bw;
        const col = C.GPU[g % C.GPU.length];
        svgText(svg, bx - 8, cy + barH / 2 + 4, `G${g}`, { 'text-anchor': 'end', fill: col, 'font-size': 11.5, 'font-family': 'var(--mono)', 'font-weight': '600' });
        el('rect', { x: bx, y: cy, width: bw, height: barH, rx: 3, fill: '#141822' }, svg);
        el('rect', { x: bx, y: cy, width: Math.max(0, w), height: barH, rx: 3, fill: col, opacity: '0.82' }, svg);
        svgText(svg, bx + bw + 8, cy + barH / 2 + 4, String(shown[g]), { 'text-anchor': 'start', fill: C.fg, 'font-size': 11.5, 'font-family': 'var(--mono)' });
      }
      // Dashed mean line
      const xMean = bx + (meanShown / maxBar) * bw;
      el('line', { x1: xMean, y1: by - 4, x2: xMean, y2: by + bh + 2, stroke: C.hi, 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, svg);
      svgText(svg, xMean, by + bh + 18, `mean ${meanShown.toFixed(1)}`, { 'text-anchor': 'middle', fill: C.hi, 'font-size': 11 });

      // Update readout (strictly wrapped in <p> / <dl>)
      const asymRatio = (2 * cp - 1) / cp;
      const bigCol = syncSlowdown <= 1.001 ? C.ok : syncSlowdown < 1.25 ? C.hi : C.oom;
      const stepNote = state.stepView === 0
        ? (state.mode === 'zigzag'
          ? `Every GPU holds exact ${meanPairs.toFixed(0)} causal pairs (1.000×) and every single ring hop executes identical pair counts (${stepMat[0][0]} on local step 1, ${stepMat[1][0]} on every remote hop).`
          : state.mode === 'striped'
            ? `Striped modulo assignment (token % ${cp}) keeps load nearly flat (${minPairs} to ${maxPairs} pairs, ${maxOverMean.toFixed(3)}×) at small N = ${nTok}, converging toward 1.0× as N grows, but loses contiguous half-chunks.`
            : `Contiguous sharding gives GPU 0 only ${minPairs} pairs and GPU ${cp - 1} ${maxPairs} pairs (${maxOverMin.toFixed(2)}× disparity), stalling the synchronous ring to ${syncSlowdown.toFixed(3)}× of ideal.`)
        : `Inspecting Ring Step ${state.stepView} of ${cp}: active pairs across GPUs are [${shown.join(', ')}]. ${Math.min(...shown) === Math.max(...shown) ? 'Exact per-step balance across every GPU.' : 'Faster GPUs wait at the ring barrier for the straggler.'}`;

      out.innerHTML = `
        <div class="big" style="color:${bigCol}">${syncSlowdown.toFixed(3)}× wall</div>
        <dl>
          <dt>Total causal pairs</dt><dd>${totalPairs} (${meanPairs.toFixed(1)} ideal / GPU)</dd>
          <dt>Per-GPU min / max</dt><dd>${minPairs} / ${maxPairs} (${maxOverMin.toFixed(2)}×)</dd>
          <dt>Total max / mean</dt><dd>${maxOverMean.toFixed(4)}× (asym contig ${asymRatio.toFixed(3)}×)</dd>
          <dt>Sync ring wall</dt><dd>${syncWall} pairs (${speedupVsContig.toFixed(2)}× vs contig)</dd>
        </dl>
        <p>${stepNote}</p>
      `;
    }

    modeBtns.forEach(b => b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      setPressed(modeBtns, state.mode, 'data-mode');
      render();
    }));
    cpBtns.forEach(b => b.addEventListener('click', () => {
      state.cp = Number(b.dataset.cp);
      setPressed(cpBtns, state.cp, 'data-cp');
      render();
    }));
    sStep.addEventListener('input', () => {
      state.stepView = Number(sStep.value);
      render();
    });
    render();
  }

  /* ================================================================
   * Widget 2 (#w-overlap-lab): Ring vs AllGather Overlap & KV Memory Lab
   * ================================================================ */
  function initOverlapLab() {
    const fig = document.getElementById('w-overlap-lab');
    if (!fig) return;

    const seqOpts = [16384, 32768, 65536, 131072, 262144, 524288, 1048576];
    const seqLabels = ['16K', '32K', '64K', '128K', '256K', '512K', '1M'];
    const cpOpts = [2, 4, 8, 16, 32];
    const gqaOpts = [1, 2, 4, 8];
    const hOpts = [4096, 8192];
    const F_PEAK = 400e12; // 400 TFLOP/s H100 FlashAttention compute model

    const state = { seqIdx: 3, cpIdx: 2, gqaIdx: 2, hIdx: 0, bw: 300 }; // Llama-3 8B 128K NVLink

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Cluster presets">
          <button type="button" id="ol-p-8b" data-preset="p8b" aria-pressed="true" class="on">Llama-3 8B 128K NVLink</button>
          <button type="button" id="ol-p-70b" data-preset="p70b" aria-pressed="false">Llama-3 70B 128K IB</button>
          <button type="button" id="ol-p-mha" data-preset="pmha" aria-pressed="false">70B MHA 1M IB</button>
          <button type="button" id="ol-p-stall" data-preset="pstall" aria-pressed="false">Short-context Stall</button>
        </div>
      </div>
      <div class="row" style="margin-top:10px">
        <label><span>Seq <i>s</i></span> <input id="ol-seq" type="range" min="0" max="6" step="1" value="3"> <output id="ol-seq-o">128K</output></label>
        <label><span>CP ranks</span> <input id="ol-cp" type="range" min="0" max="4" step="1" value="2"> <output id="ol-cp-o">8</output></label>
        <label><span>GQA ratio <i>g</i></span> <input id="ol-gqa" type="range" min="0" max="3" step="1" value="2"> <output id="ol-gqa-o">4</output></label>
        <label><span>Hidden <i>h</i></span> <input id="ol-h" type="range" min="0" max="1" step="1" value="0"> <output id="ol-h-o">4096</output></label>
        <label><span>Link BW</span> <input id="ol-bw" type="range" min="25" max="450" step="25" value="300"> <output id="ol-bw-o">300 GB/s</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="ol-svg" viewBox="0 0 600 300" role="img" aria-label="Ring Attention overlap curve and AllGather vs Ring KV memory"></svg></div>
        <div class="readout" id="ol-out"></div>
      </div>
    `);

    const presets = {
      p8b: { seqIdx: 3, cpIdx: 2, gqaIdx: 2, hIdx: 0, bw: 300 },
      p70b: { seqIdx: 3, cpIdx: 2, gqaIdx: 3, hIdx: 1, bw: 50 },
      pmha: { seqIdx: 6, cpIdx: 3, gqaIdx: 0, hIdx: 1, bw: 50 },
      pstall: { seqIdx: 1, cpIdx: 3, gqaIdx: 0, hIdx: 0, bw: 50 },
    };
    const pBtns = Array.from(fig.querySelectorAll('[data-preset]'));
    const sSeq = document.getElementById('ol-seq');
    const sCp = document.getElementById('ol-cp');
    const sGqa = document.getElementById('ol-gqa');
    const sH = document.getElementById('ol-h');
    const sBw = document.getElementById('ol-bw');
    const svg = document.getElementById('ol-svg');
    const out = document.getElementById('ol-out');

    function render() {
      const s = seqOpts[state.seqIdx];
      const cp = cpOpts[state.cpIdx];
      const g = gqaOpts[state.gqaIdx];
      const h = hOpts[state.hIdx];
      const bw = state.bw * 1e9;

      document.getElementById('ol-seq-o').textContent = seqLabels[state.seqIdx];
      document.getElementById('ol-cp-o').textContent = String(cp);
      document.getElementById('ol-gqa-o').textContent = g === 1 ? '1 (MHA)' : String(g);
      document.getElementById('ol-h-o').textContent = String(h);
      document.getElementById('ol-bw-o').textContent = `${state.bw} GB/s`;

      const sLoc = s / cp;
      const hKv = h / g;
      const tAttnMs = (2.0 * sLoc * sLoc * h / F_PEAK) * 1e3;
      const tCommMs = (4.0 * sLoc * hKv / bw) * 1e3;
      const ratio = tCommMs / tAttnMs;
      const sCrit = (2.0 / g) * (F_PEAK / bw);
      const agKvGb = (4.0 * s * hKv) / 1e9;
      const ringKvGb = (4.0 * (2.0 * sLoc) * hKv) / 1e9;
      const overlaps = ratio <= 1.0;

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 600, height: 300, rx: 6, fill: C.bg }, svg);

      // Left plot: log-log overlap curve T_comm / T_attn vs s/CP
      const lx = 56, ly = 40, lw = 286, lh = 204;
      const xMin = Math.log10(256), xMax = Math.log10(262144);
      const yMin = Math.log10(0.01), yMax = Math.log10(100);
      const X = v => lx + ((Math.log10(v) - xMin) / (xMax - xMin)) * lw;
      const Y = v => ly + lh - ((Math.log10(v) - yMin) / (yMax - yMin)) * lh;

      svgText(svg, lx + lw / 2, 22, 'Ring step comm / compute ratio', { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });

      // Clip path for left plot
      const defs = el('defs', {}, svg);
      const cpNode = el('clipPath', { id: 'ol-clip' }, defs);
      el('rect', { x: lx, y: ly, width: lw, height: lh }, cpNode);

      // Grid
      for (const yv of [0.02, 0.1, 1, 10]) {
        const yy = Y(yv);
        el('line', { x1: lx, y1: yy, x2: lx + lw, y2: yy, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, lx - 6, yy + 4, yv < 1 ? `${yv}x` : `${yv}x`, { 'text-anchor': 'end', fill: C.dim, 'font-size': 10.5 });
      }
      for (const xv of [512, 4096, 32768, 262144]) {
        const xx = X(xv);
        el('line', { x1: xx, y1: ly, x2: xx, y2: ly + lh, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, xx, ly + lh + 15, xv >= 1024 ? `${xv / 1024}K` : String(xv), { 'text-anchor': 'middle', fill: C.dim, 'font-size': 10.5 });
      }
      svgText(svg, lx + lw / 2, ly + lh + 34, 'Local sequence length s / CP (tokens)', { 'text-anchor': 'middle', fill: C.muted, 'font-size': 11 });

      // Shaded regions & clipped curve
      const grp = el('g', { 'clip-path': 'url(#ol-clip)' }, svg);
      el('rect', { x: lx, y: Y(1), width: lw, height: ly + lh - Y(1), fill: C.ok, opacity: '0.09' }, grp);
      el('rect', { x: lx, y: ly, width: lw, height: Y(1) - ly, fill: C.oom, opacity: '0.06' }, grp);
      el('line', { x1: lx, y1: Y(1), x2: lx + lw, y2: Y(1), stroke: C.hi, 'stroke-width': 1.6, 'stroke-dasharray': '5 4' }, grp);

      const pts = [];
      for (let e = 8; e <= 18; e += 0.25) {
        const xv = Math.pow(2, e);
        const yv = sCrit / xv;
        pts.push(`${X(xv).toFixed(1)},${Y(yv).toFixed(1)}`);
      }
      el('polyline', { points: pts.join(' '), fill: 'none', stroke: C.fwd, 'stroke-width': 2.2 }, grp);

      // Current operating dot (clamped to clip visually if extreme)
      const dotX = X(Math.max(256, Math.min(262144, sLoc)));
      const dotY = Y(Math.max(0.01, Math.min(100, ratio)));
      el('circle', { cx: dotX, cy: dotY, r: 5.5, fill: overlaps ? C.ok : C.oom, stroke: '#000', 'stroke-width': 1.2 }, grp);

      el('rect', { x: lx, y: ly, width: lw, height: lh, fill: 'none', stroke: C.dim, 'stroke-width': 1.2 }, svg);
      svgText(svg, lx + lw - 6, Y(1) - 7, '1.0x overlap limit', { 'text-anchor': 'end', fill: C.hi, 'font-size': 10.5 });

      // Right plot: Temporary KV HBM per layer (AllGather vs Ring P2P)
      const rx = 386, ry = 40, rw = 192, rh = 204;
      svgText(svg, rx + rw / 2, 22, 'Temp KV HBM / layer (GB)', { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });
      const maxMem = Math.max(agKvGb, 1.0) * 1.22;
      const my0 = ry + rh;
      el('line', { x1: rx + 10, y1: my0, x2: rx + rw - 10, y2: my0, stroke: C.dim, 'stroke-width': 1.2 }, svg);

      const bars = [
        { lbl: 'AllGather', val: agKvGb, col: agKvGb > 4.0 ? C.oom : C.tp, x: rx + 34 },
        { lbl: 'Ring P2P', val: ringKvGb, col: C.ok, x: rx + 114 },
      ];
      bars.forEach(b => {
        const bh = Math.max(4, (b.val / maxMem) * (rh - 26));
        el('rect', { x: b.x, y: my0 - bh, width: 48, height: bh, rx: 3, fill: b.col, opacity: '0.82' }, svg);
        el('rect', { x: b.x, y: my0 - bh, width: 48, height: bh, rx: 3, fill: 'none', stroke: b.col, 'stroke-width': 1.4 }, svg);
        const valTxt = b.val >= 10 ? `${b.val.toFixed(1)}G` : `${b.val.toFixed(2)}G`;
        svgText(svg, b.x + 24, my0 - bh - 7, valTxt, { 'text-anchor': 'middle', fill: C.fg, 'font-size': 11, 'font-family': 'var(--mono)' });
        svgText(svg, b.x + 24, my0 + 16, b.lbl, { 'text-anchor': 'middle', fill: b.col, 'font-size': 11.5, 'font-weight': '600' });
      });
      svgText(svg, rx + rw / 2, my0 + 36, `Savings: CP/2 = ${(cp / 2).toFixed(1)}×`, { 'text-anchor': 'middle', fill: C.ok, 'font-size': 11 });

      // Recommendation logic
      const rec = agKvGb <= 2.0
        ? 'AllGather KV (tiny KV buffer, 1 collective)'
        : 'Ring P2P (avoids large KV buffer)';
      const statusTxt = overlaps
        ? `Hidden (${ratio.toFixed(2)}×)`
        : `Stall (${ratio.toFixed(2)}×)`;

      out.innerHTML = `
        <div class="big" style="color:${overlaps ? C.ok : C.oom}">${statusTxt}</div>
        <dl>
          <dt>Local s / CP</dt><dd>${sLoc.toLocaleString()} tok/GPU</dd>
          <dt>Critical (s/CP)<sub>crit</sub></dt><dd>${Math.round(sCrit).toLocaleString()} tok/GPU</dd>
          <dt>Step T<sub>attn</sub> / T<sub>comm</sub></dt><dd>${tAttnMs.toFixed(2)} ms / ${tCommMs.toFixed(2)} ms</dd>
          <dt>Temp KV (AG / Ring)</dt><dd>${agKvGb.toFixed(2)} GB / ${ringKvGb.toFixed(2)} GB</dd>
          <dt>Preferred scheme</dt><dd>${rec}</dd>
        </dl>
        <p>Evaluated at 400 TFLOP/s achieved H100 FlashAttention throughput (causal Zig-Zag step FLOPs 2·b·(s/CP)²·h, BF16 KV). ${overlaps ? 'Compute exceeds P2P transfer, hiding communication.' : 'Transfer exceeds compute; increase s, lower CP, use GQA, or stay on NVLink.'}</p>
      `;
    }

    pBtns.forEach(b => b.addEventListener('click', () => {
      const pr = presets[b.dataset.preset];
      if (!pr) return;
      Object.assign(state, pr);
      sSeq.value = String(state.seqIdx);
      sCp.value = String(state.cpIdx);
      sGqa.value = String(state.gqaIdx);
      sH.value = String(state.hIdx);
      sBw.value = String(state.bw);
      setPressed(pBtns, b.dataset.preset, 'data-preset');
      render();
    }));

    function clearPreset() { pBtns.forEach(b => { b.setAttribute('aria-pressed', 'false'); b.classList.remove('on'); }); }
    sSeq.addEventListener('input', () => { state.seqIdx = Number(sSeq.value); clearPreset(); render(); });
    sCp.addEventListener('input', () => { state.cpIdx = Number(sCp.value); clearPreset(); render(); });
    sGqa.addEventListener('input', () => { state.gqaIdx = Number(sGqa.value); clearPreset(); render(); });
    sH.addEventListener('input', () => { state.hIdx = Number(sH.value); clearPreset(); render(); });
    sBw.addEventListener('input', () => { state.bw = Number(sBw.value); clearPreset(); render(); });

    render();
  }

  initMaskLab();
  initOverlapLab();
})();
