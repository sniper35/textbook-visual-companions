/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 2 interactive SVG widgets.
 * Three interactive explorers:
 *   1. #w-gbs      : 1D DP global batch size planner & playbook H100 throughput scaling chart
 *   2. #w-zero-mem : DP vs ZeRO-1/2/3 per-GPU memory & finite-ring communication comparator
 *   3. #w-timeline : Backward overlap, gradient bucketing, and ZeRO-3 prefetch timeline explorer
 * Requires assets/ch02-data.js (window.CH02).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    param: '#58C4DD', grad: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
    fg: '#ece8dd', muted: '#a39f91', dim: '#6d6b63', grid: '#232734', bg: '#0b0d12',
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

  function addSubLabel(parent, x, y, base, sub, attrs) {
    const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
    t.appendChild(document.createTextNode(base));
    const ts = el('tspan', { dy: '3', 'font-size': '9' }, t);
    ts.textContent = sub;
    return t;
  }

  function setPressed(buttons, activeVal, attr) {
    buttons.forEach(b => {
      const on = b.getAttribute(attr) === String(activeVal);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  /* ================================================================
   * Widget 1 (#w-gbs): 1D DP Global Batch Size Planner & Playbook H100 Curve
   * ================================================================ */
  function initGbsWidget() {
    const fig = document.getElementById('w-gbs');
    if (!fig || !window.CH02) return;
    const D = window.CH02.c2_dp_scaling;
    const gbstOpts = [1, 2, 4, 8];            // Million tokens (powers of 2: M = 1024^2)
    const seqOpts = [1024, 2048, 4096, 8192];
    const dpOpts = [8, 16, 32, 64, 128, 256, 512, 1024];

    const state = { gbstIdx: 2, seqIdx: 2, mbs: 2, dpIdx: 4 }; // default: 4M, seq=4096, mbs=2, dp=128

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="1D DP presets">
          <button type="button" id="gbs-p-128" data-preset="p128" aria-pressed="true">Playbook 128 GPUs</button>
          <button type="button" id="gbs-p-512" data-preset="p512" aria-pressed="false">Playbook 512 GPUs</button>
          <button type="button" id="gbs-p-32" data-preset="p32" aria-pressed="false">1M tok / 32 GPUs</button>
          <button type="button" id="gbs-p-rich" data-preset="prich" aria-pressed="false">GPU-rich (1024 GPUs)</button>
        </div>
      </div>
      <div class="row" style="margin-top:10px">
        <label>Target GBST <input id="gbs-tok" type="range" min="0" max="3" step="1" value="2"> <output id="gbs-tok-o">4M</output></label>
        <label>Seq length <input id="gbs-seq" type="range" min="0" max="3" step="1" value="2"> <output id="gbs-seq-o">4096</output></label>
        <label>Max mbs <input id="gbs-mbs" type="range" min="1" max="8" step="1" value="2"> <output id="gbs-mbs-o">2</output></label>
        <label>DP GPUs <input id="gbs-dp" type="range" min="0" max="7" step="1" value="4"> <output id="gbs-dp-o">128</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="gbs-svg" viewBox="0 0 600 285" role="img" aria-label="Playbook H100 DP throughput scaling and gradient accumulation trade-off"></svg></div>
        <div class="readout" id="gbs-out"></div>
      </div>
    `);

    const presets = {
      p128: { gbstIdx: 2, seqIdx: 2, mbs: 2, dpIdx: 4 },
      p512: { gbstIdx: 2, seqIdx: 2, mbs: 2, dpIdx: 6 },
      p32: { gbstIdx: 0, seqIdx: 1, mbs: 4, dpIdx: 2 },
      prich: { gbstIdx: 2, seqIdx: 2, mbs: 2, dpIdx: 7 },
    };
    const pBtns = Array.from(fig.querySelectorAll('[data-preset]'));
    const sTok = document.getElementById('gbs-tok');
    const sSeq = document.getElementById('gbs-seq');
    const sMbs = document.getElementById('gbs-mbs');
    const sDp = document.getElementById('gbs-dp');
    const svg = document.getElementById('gbs-svg');
    const out = document.getElementById('gbs-out');

    function render() {
      const gbstM = gbstOpts[state.gbstIdx];
      const seq = seqOpts[state.seqIdx];
      const mbs = state.mbs;
      const dp = dpOpts[state.dpIdx];
      document.getElementById('gbs-tok-o').textContent = `${gbstM}M`;
      document.getElementById('gbs-seq-o').textContent = String(seq);
      document.getElementById('gbs-mbs-o').textContent = String(mbs);
      document.getElementById('gbs-dp-o').textContent = String(dp);

      const gbst = gbstM * 1024 * 1024;
      const gbs = gbst / seq;
      const rawGas = gbs / (mbs * dp);
      const effGas = Math.max(1, Math.round(rawGas));
      const gpuRich = rawGas < 1.0 - 1e-9;
      const nonInt = !gpuRich && Math.abs(rawGas - Math.round(rawGas)) > 1e-6;

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 600, height: 285, rx: 6, fill: C.bg }, svg);

      // Left chart: Playbook p-14 H100 DP throughput scaling (DP = 8..256)
      svgText(svg, 178, 22, 'Playbook H100 throughput scaling (tok/s/GPU)', { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });
      const lx = 48, ly = 40, lw = 280, lh = 176, maxT = 44000;
      const Y = v => ly + lh - (v / maxT) * lh;
      for (const v of [0, 10000, 20000, 30000, 40000]) {
        el('line', { x1: lx, y1: Y(v), x2: lx + lw, y2: Y(v), stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, lx - 6, Y(v) + 4, `${v / 1000}k`, { 'text-anchor': 'end', fill: C.dim, 'font-size': 10.5 });
      }
      el('line', { x1: lx, y1: ly + lh, x2: lx + lw, y2: ly + lh, stroke: C.muted }, svg);
      el('line', { x1: lx, y1: ly, x2: lx, y2: ly + lh, stroke: C.muted }, svg);

      const bw = 30, gap = 14, x0 = lx + 14;
      D.dps.forEach((d, i) => {
        const bx = x0 + i * (bw + gap);
        const val = D.tps_per_gpu[i];
        const bh = (val / maxT) * lh;
        const selected = d === dp;
        const fill = selected ? C.hi : (i >= 4 ? C.oom : C.act);
        el('rect', { x: bx, y: Y(val), width: bw, height: bh, rx: 2, fill, opacity: selected ? 0.95 : 0.72 }, svg);
        if (selected) {
          el('rect', { x: bx - 2, y: Y(val) - 2, width: bw + 4, height: bh + 4, rx: 3, fill: 'none', stroke: C.hi, 'stroke-width': 1.8 }, svg);
        }
        svgText(svg, bx + bw / 2, ly + lh + 15, String(d), { 'text-anchor': 'middle', fill: selected ? C.hi : C.muted, 'font-size': 11 });
        if (i > 0) {
          svgText(svg, bx + bw / 2, Y(val) - 5, `${D.drops_pct[i]}%`, { 'text-anchor': 'middle', fill: i === 5 ? C.oom : C.muted, 'font-size': 9.5 });
        }
      });
      svgText(svg, lx + lw / 2, ly + lh + 34, 'DP degree (memory flat at 36.65 GB/GPU)', { 'text-anchor': 'middle', fill: C.muted, 'font-size': 11 });

      // Right panel: Batch decomposition & no_sync() traffic comparison
      const rx = 360, rw = 222;
      svgText(svg, rx + rw / 2, 22, 'Batch & no_sync() traffic', { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });
      el('rect', { x: rx, y: 38, width: rw, height: 102, rx: 6, fill: '#12151f', stroke: C.grid }, svg);
      svgText(svg, rx + 12, 58, `gbs = ${gbs} samples`, { fill: C.fg, 'font-size': 12.5, 'font-weight': '600' });
      svgText(svg, rx + 12, 78, `mbs × dp = ${mbs * dp} samples/pass`, { fill: C.param, 'font-size': 11.5 });
      svgText(svg, rx + 12, 98, gpuRich ? `ratio = ${rawGas.toFixed(2)} (< 1, GPU-rich)` : `grad_acc = ${rawGas.toFixed(nonInt ? 2 : 0)} micro-steps`, {
        fill: gpuRich ? C.hi : C.ok, 'font-size': 12, 'font-weight': '600',
      });
      svgText(svg, rx + 12, 122, dp >= 512 ? 'Ring latency warning (DP ≥ 512)' : 'Ring overlap feasible (DP < 512)', {
        fill: dp >= 512 ? C.oom : C.act, 'font-size': 11,
      });

      // no_sync bar comparison
      const barY = 160;
      el('rect', { x: rx, y: barY, width: rw, height: 84, rx: 6, fill: '#12151f', stroke: C.grid }, svg);
      svgText(svg, rx + 12, barY + 18, 'AllReduce passes / macro-step', { fill: C.muted, 'font-size': 11 });
      const maxPasses = Math.max(effGas, 1);
      const maxBar = rw - 92;
      // Naive bar
      el('rect', { x: rx + 68, y: barY + 30, width: maxBar, height: 16, rx: 3, fill: C.oom, opacity: 0.78 }, svg);
      svgText(svg, rx + 12, barY + 42, 'Naive', { fill: C.muted, 'font-size': 11 });
      svgText(svg, rx + 68 + maxBar - 4, barY + 42, `${maxPasses}×`, { 'text-anchor': 'end', fill: '#000', 'font-size': 11, 'font-weight': '600' });
      // no_sync bar
      const nsW = Math.max(22, maxBar / maxPasses);
      el('rect', { x: rx + 68, y: barY + 54, width: nsW, height: 16, rx: 3, fill: C.ok, opacity: 0.85 }, svg);
      svgText(svg, rx + 12, barY + 66, 'no_sync', { fill: C.ok, 'font-size': 11 });
      svgText(svg, rx + 68 + nsW + 6, barY + 66, '1×', { fill: C.ok, 'font-size': 11, 'font-weight': '600' });

      const statusMsg = gpuRich
        ? `Target batch (${gbs} samples) is smaller than mbs × dp (${mbs * dp}). Lower mbs to ${Math.max(1, Math.floor(gbs / dp))}, increase GBST, or use fewer DP ranks.`
        : dp >= 512
          ? `At DP = ${dp}, ring latency grows linearly with rank count and breaks AllReduce overlap. Combine DP with TP, PP, or CP rather than pushing DP further.`
          : `Using model.no_sync() on the first ${effGas - 1} micro-steps cuts AllReduce volume by ${effGas}.0× while matching single-GPU full-batch updates.`;

      out.innerHTML = `
        <p class="big">${gpuRich ? 'GPU-rich' : `grad_acc = ${rawGas.toFixed(nonInt ? 2 : 0)}`}</p>
        <dl>
          <dt>Global batch</dt><dd>${gbs} samples (${gbstM}M tok)</dd>
          <dt>Per-pass batch</dt><dd>${mbs * dp} samples (mbs=${mbs}, dp=${dp})</dd>
          <dt>no_sync() saving</dt><dd>${effGas}.0× fewer AllReduces</dd>
          <dt>Ring regime</dt><dd>${dp >= 512 ? 'Latency bound (DP ≥ 512)' : 'Bandwidth overlapped'}</dd>
        </dl>
        <p>${statusMsg}</p>
      `;
    }

    pBtns.forEach(btn => btn.addEventListener('click', () => {
      const pr = presets[btn.getAttribute('data-preset')];
      Object.assign(state, pr);
      sTok.value = state.gbstIdx; sSeq.value = state.seqIdx; sMbs.value = state.mbs; sDp.value = state.dpIdx;
      setPressed(pBtns, btn.getAttribute('data-preset'), 'data-preset');
      render();
    }));
    const onInput = () => {
      state.gbstIdx = +sTok.value; state.seqIdx = +sSeq.value; state.mbs = +sMbs.value; state.dpIdx = +sDp.value;
      setPressed(pBtns, '', 'data-preset');
      render();
    };
    [sTok, sSeq, sMbs, sDp].forEach(inp => inp.addEventListener('input', onInput));
    render();
  }

  /* ================================================================
   * Widget 2 (#w-zero-mem): DP vs ZeRO-1/2/3 Memory & Comm Comparator
   * ================================================================ */
  function initZeroMemWidget() {
    const fig = document.getElementById('w-zero-mem');
    if (!fig) return;
    const models = {
      '1B': { psi: 1e9, L: 16, h: 2048 },
      '8B': { psi: 8e9, L: 32, h: 4096 },
      '70B': { psi: 70e9, L: 80, h: 8192 },
      '405B': { psi: 405e9, L: 126, h: 16384 },
    };
    const ndOpts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
    const state = { model: '8B', ndIdx: 3, seq: 4096, fp32Acc: false, ckpt: false }; // default: 8B, N_d=8, seq=4096, FlashAttn unckpt

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Model size">
          <button type="button" id="zm-m-1b" data-model="1B" aria-pressed="false">1B</button>
          <button type="button" id="zm-m-8b" data-model="8B" aria-pressed="true">8B</button>
          <button type="button" id="zm-m-70b" data-model="70B" aria-pressed="false">70B</button>
          <button type="button" id="zm-m-405b" data-model="405B" aria-pressed="false">405B</button>
        </div>
        <div class="seg" role="group" aria-label="Sequence length">
          <button type="button" id="zm-s-1k" data-seq="1024" aria-pressed="false">seq 1k</button>
          <button type="button" id="zm-s-4k" data-seq="4096" aria-pressed="true">seq 4k</button>
          <button type="button" id="zm-s-16k" data-seq="16384" aria-pressed="false">seq 16k</button>
        </div>
      </div>
      <div class="row" style="margin-top:10px">
        <label><span>DP degree <i>N</i><sub>d</sub></span> <input id="zm-nd" type="range" min="0" max="9" step="1" value="3"> <output id="zm-nd-o">8</output></label>
        <label><input id="zm-fp32" type="checkbox"> FP32 grad acc (+4Ψ)</label>
        <label><input id="zm-ckpt" type="checkbox"> Full activation ckpt (2 instead of 34 bytes)</label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="zm-svg" viewBox="0 0 620 300" role="img" aria-label="DP and ZeRO-1/2/3 per-GPU memory and communication volume"></svg></div>
        <div class="readout" id="zm-out"></div>
      </div>
    `);

    const mBtns = Array.from(fig.querySelectorAll('[data-model]'));
    const sBtns = Array.from(fig.querySelectorAll('[data-seq]'));
    const sNd = document.getElementById('zm-nd');
    const cFp32 = document.getElementById('zm-fp32');
    const cCkpt = document.getElementById('zm-ckpt');
    const svg = document.getElementById('zm-svg');
    const out = document.getElementById('zm-out');

    function fmtGB(v) { return v >= 100 ? `${v.toFixed(0)} GB` : v >= 10 ? `${v.toFixed(1)} GB` : `${v.toFixed(2)} GB`; }

    function render() {
      const m = models[state.model];
      const nd = ndOpts[state.ndIdx];
      document.getElementById('zm-nd-o').textContent = String(nd);

      const pB = 2 * m.psi / 1e9;
      const gB = (state.fp32Acc ? 6 : 2) * m.psi / 1e9;
      const oB = 12 * m.psi / 1e9;
      // FlashAttention keeps no s x s maps: 34*L*seq*mbs*h (mbs=1), which is already what selective recomputation leaves.
      // Full recomputation keeps the layer inputs only: 2*L*seq*mbs*h.
      const actGB = ((state.ckpt ? 2 : 34) * m.L * state.seq * m.h) / 1e9;
      // ZeRO-3 double-buffered ephemeral working weights (current + prefetched layer)
      const ephemZ3 = nd > 1 ? 2 * (pB / m.L) : 0;

      const stages = [
        { name: 'DP', param: pB, grad: gB, opt: oB, act: actGB, ephem: 0 },
        { name: 'ZeRO-1', param: pB, grad: gB, opt: oB / nd, act: actGB, ephem: 0 },
        { name: 'ZeRO-2', param: pB, grad: gB / nd, opt: oB / nd, act: actGB, ephem: 0 },
        { name: 'ZeRO-3', param: pB / nd, grad: gB / nd, opt: oB / nd, act: actGB, ephem: ephemZ3 },
      ];
      stages.forEach(st => { st.total = st.param + st.grad + st.opt + st.act + st.ephem; });

      const ring = (nd - 1) / nd;
      const comm2 = 4 * (m.psi / 1e9) * ring;
      const comm3 = 6 * (m.psi / 1e9) * ring;

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 620, height: 300, rx: 6, fill: C.bg }, svg);

      // Left stacked bars: linear from zero up to the tallest bar, so that lengths compare
      const lx = 50, ly = 50, lw = 310, lh = 192;
      const capY = Math.max(100, Math.max(...stages.map(st => st.total)) * 1.08);
      const Y = v => ly + lh - (v / capY) * lh;
      const y80 = Y(80);
      svgText(svg, lx + lw / 2, 20, `Per-GPU memory (${state.model}, mbs=1, GB; dashed: H100 HBM)`, { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });

      const mag = 10 ** Math.floor(Math.log10(capY / 3));
      const tick = [1, 2, 2.5, 5, 10].map(k => k * mag).find(v => capY / v <= 5);
      const ticks = Array.from({ length: Math.floor(capY / tick) + 1 }, (_, i) => i * tick);
      for (const tv of ticks) {
        el('line', { x1: lx, y1: Y(tv), x2: lx + lw, y2: Y(tv), stroke: C.grid }, svg);
        svgText(svg, lx - 6, Y(tv) + 4, String(tv), { 'text-anchor': 'end', fill: C.dim, 'font-size': 10.5 });
      }
      el('line', { x1: lx, y1: ly + lh, x2: lx + lw, y2: ly + lh, stroke: C.muted }, svg);
      el('line', { x1: lx, y1: ly, x2: lx, y2: ly + lh, stroke: C.muted }, svg);

      const segs = [
        ['param', C.param, 'Params'], ['grad', C.grad, 'Grads'],
        ['opt', C.opt, 'Opt (k=12)'], ['act', C.act, 'Activations'], ['ephem', C.comm, 'Z3 prefetch'],
      ];
      const bw = 46, gap = 20, x0 = lx + 12; // leaves room for the 80 GB label at the right end
      stages.forEach((st, i) => {
        const bx = x0 + i * (bw + gap);
        let acc = 0;
        for (const [key, col] of segs) {
          const val = st[key];
          if (val <= 0.01) continue;
          const yTop = Y(acc + val), yBot = Y(acc), sh = Math.max(0, yBot - yTop);
          if (sh > 0.5) {
            el('rect', { x: bx, y: yTop, width: bw, height: sh, fill: col, opacity: 0.85, stroke: C.bg, 'stroke-width': 0.8 }, svg);
          }
          acc += val;
        }
        const oom = st.total > 80;
        const barTop = Y(acc);
        let topY = barTop - 7;
        if (y80 > topY - 12 && y80 < topY + 5) topY = y80 - 5; // keep the total off the 80 GB line
        svgText(svg, bx + bw / 2, topY, fmtGB(st.total), { 'text-anchor': 'middle', fill: oom ? C.oom : C.ok, 'font-size': 10.5, 'font-weight': '600' });
        svgText(svg, bx + bw / 2, ly + lh + 15, st.name, { 'text-anchor': 'middle', fill: C.fg, 'font-size': 11.5 });
        svgText(svg, bx + bw / 2, ly + lh + 29, oom ? 'OOM' : 'Fits', { 'text-anchor': 'middle', fill: oom ? C.oom : C.ok, 'font-size': 10, 'font-weight': '600' });
      });

      // 80 GB HBM line
      el('line', { x1: lx, y1: y80, x2: lx + lw, y2: y80, stroke: C.oom, 'stroke-width': 1.8, 'stroke-dasharray': '6,4' }, svg);
      svgText(svg, lx + lw, y80 - 5, '80 GB', { 'text-anchor': 'end', fill: C.oom, 'font-size': 10, 'font-weight': '600' });

      // Right side: Legend + Ring communication volume bars
      const rx = 388, rw = 216;
      svgText(svg, rx + rw / 2, 20, 'Ring comm / step (GB/rank)', { 'text-anchor': 'middle', fill: C.fg, 'font-weight': '600' });
      const commRows = [
        { lbl: 'DP (AR)', val: comm2, col: C.param, mult: '2Ψ' },
        { lbl: 'ZeRO-1', val: comm2, col: C.opt, mult: '2Ψ' },
        { lbl: 'ZeRO-2', val: comm2, col: C.ok, mult: '2Ψ' },
        { lbl: 'ZeRO-3', val: comm3, col: C.comm, mult: '3Ψ' },
      ];
      const maxC = Math.max(comm3, 0.1);
      commRows.forEach((cr, i) => {
        const cy = 42 + i * 32;
        svgText(svg, rx, cy + 13, cr.lbl, { fill: C.muted, 'font-size': 11 });
        const barW = nd === 1 ? 0 : Math.max(8, (cr.val / maxC) * 116);
        el('rect', { x: rx + 54, y: cy + 2, width: 116, height: 15, rx: 3, fill: '#151924' }, svg);
        if (barW > 0) el('rect', { x: rx + 54, y: cy + 2, width: barW, height: 15, rx: 3, fill: cr.col, opacity: 0.85 }, svg);
        svgText(svg, rx + 176, cy + 13, fmtGB(cr.val), { fill: C.fg, 'font-size': 10.5 });
      });

      // Compact color legend below comm bars
      const legY = 186;
      el('rect', { x: rx, y: legY, width: rw, height: 94, rx: 6, fill: '#12151f', stroke: C.grid }, svg);
      segs.forEach((sg, idx) => {
        const colIdx = idx % 2, rowIdx = Math.floor(idx / 2);
        const gx = rx + 12 + colIdx * 104, gy = legY + 22 + rowIdx * 24;
        el('rect', { x: gx, y: gy - 9, width: 10, height: 10, rx: 2, fill: sg[1] }, svg);
        svgText(svg, gx + 16, gy, sg[2], { fill: C.muted, 'font-size': 10.5 });
      });

      const firstFit = stages.find(st => st.total <= 80);
      const verdict = firstFit
        ? `Minimum stage fitting 80 GB: ${firstFit.name}`
        : 'Still OOM under ZeRO-3 (needs larger N<sub>d</sub>, TP, or CP)';
      const explain = firstFit
        ? firstFit.name === 'ZeRO-3'
          ? `ZeRO-2 leaves ${fmtGB(pB)} of replicated BF16 weights on every GPU, so ZeRO-3 is required. It adds 50% ring volume (${fmtGB(comm3)} vs ${fmtGB(comm2)}), which prefetching hides when layer compute exceeds layer AllGather.`
          : `${firstFit.name} fits in ${fmtGB(firstFit.total)} per GPU with zero extra communication volume (${fmtGB(comm2)} per rank per step).`
        : `Even with ZeRO-3 persistent states down to ${fmtGB(stages[3].param + stages[3].grad + stages[3].opt)}, activations (${fmtGB(actGB)}) or residual shards exceed 80 GB. Add Tensor or Context Parallelism.`;

      out.innerHTML = `
        <p class="big">${firstFit ? `${firstFit.name} fits (${fmtGB(firstFit.total)})` : 'Exceeds 80 GB HBM'}</p>
        <dl>
          <dt>DP / ZeRO-1</dt><dd>${fmtGB(stages[0].total)} / ${fmtGB(stages[1].total)}</dd>
          <dt>ZeRO-2 / ZeRO-3</dt><dd>${fmtGB(stages[2].total)} / ${fmtGB(stages[3].total)}</dd>
          <dt>Activations (mbs=1)</dt><dd>${fmtGB(actGB)} (${state.ckpt ? 'full ckpt, 2Lsbh' : 'FlashAttn, 34Lsbh'})</dd>
          <dt>Ring comm (Z2 vs Z3)</dt><dd>${fmtGB(comm2)} vs ${fmtGB(comm3)} (${nd > 1 ? '1.50×' : 'N/A'})</dd>
        </dl>
        <p>${verdict}. ${explain}</p>
      `;
    }

    mBtns.forEach(b => b.addEventListener('click', () => {
      state.model = b.getAttribute('data-model');
      setPressed(mBtns, state.model, 'data-model');
      render();
    }));
    sBtns.forEach(b => b.addEventListener('click', () => {
      state.seq = +b.getAttribute('data-seq');
      setPressed(sBtns, state.seq, 'data-seq');
      render();
    }));
    sNd.addEventListener('input', () => { state.ndIdx = +sNd.value; render(); });
    cFp32.addEventListener('change', () => { state.fp32Acc = cFp32.checked; render(); });
    cCkpt.addEventListener('change', () => { state.ckpt = cCkpt.checked; render(); });
    render();
  }

  /* ================================================================
   * Widget 3 (#w-timeline): Backward Bucket & ZeRO-3 Prefetch Timeline Explorer
   * ================================================================ */
  function initTimelineWidget() {
    const fig = document.getElementById('w-timeline');
    if (!fig) return;
    const state = { mode: 'bucket', bw: 120, units: 16, mbs: 1 };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Overlap strategy">
          <button type="button" id="tl-naive" data-mode="naive" aria-pressed="false">Naive DP</button>
          <button type="button" id="tl-hooks" data-mode="hooks" aria-pressed="false">Per-param Hooks</button>
          <button type="button" id="tl-bucket" data-mode="bucket" aria-pressed="true">Bucketed DP</button>
          <button type="button" id="tl-zero2" data-mode="zero2" aria-pressed="false">ZeRO-2</button>
          <button type="button" id="tl-zero3" data-mode="zero3" aria-pressed="false">ZeRO-3 + Prefetch</button>
        </div>
      </div>
      <div class="row" style="margin-top:10px">
        <label>Ring BW (GB/s) <input id="tl-bw" type="range" min="25" max="400" step="25" value="125"> <output id="tl-bw-o">125</output></label>
        <label>Buckets / Layers <input id="tl-u" type="range" min="4" max="32" step="4" value="16"> <output id="tl-u-o">16</output></label>
        <label>Micro-batch mbs <input id="tl-mbs" type="range" min="1" max="4" step="1" value="1"> <output id="tl-mbs-o">1</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="tl-svg" viewBox="0 0 640 250" role="img" aria-label="Compute and communication overlap timeline for DP and ZeRO"></svg></div>
        <div class="readout" id="tl-out"></div>
      </div>
    `);

    state.bw = 125;
    const modeBtns = Array.from(fig.querySelectorAll('[data-mode]'));
    const sBw = document.getElementById('tl-bw');
    const sU = document.getElementById('tl-u');
    const sMbs = document.getElementById('tl-mbs');
    const svg = document.getElementById('tl-svg');
    const out = document.getElementById('tl-out');

    function simulate() {
      // 8B model, N_d = 8 (ring factor 7/8), seq = 4096, achieved compute = 400 TFLOP/s, alpha = 0.4 ms
      const psi = 8e9, nd = 8, seq = 4096, flopsPerS = 400e12, alpha = 0.0004;
      const ring = (nd - 1) / nd;
      const tokens = state.mbs * seq;
      const tFwd = (2 * psi * tokens) / flopsPerS * 1e3; // ms
      const tBwd = (4 * psi * tokens) / flopsPerS * 1e3; // ms
      const tOpt = 6.0; // ms
      const vHalfGB = 2 * (psi / 1e9) * ring; // 14 GB (Psi BF16 elements * 7/8)
      const bw = state.bw;
      const B = state.units;

      const compBlocks = [];
      const commBlocks = [];
      const stallBlocks = [];
      let totalCommVolGB = 2 * vHalfGB;
      let exposedMs = 0;
      let totalMs = 0;

      if (state.mode === 'naive') {
        const tAr = (alpha + (2 * vHalfGB) / bw) * 1e3;
        compBlocks.push({ t0: 0, t1: tFwd, lbl: 'Forward', col: C.param });
        compBlocks.push({ t0: tFwd, t1: tFwd + tBwd, lbl: 'Backward', col: C.grad });
        commBlocks.push({ t0: tFwd + tBwd, t1: tFwd + tBwd + tAr, lbl: 'Blocking AllReduce (2Ψ)', col: C.oom });
        stallBlocks.push({ t0: tFwd + tBwd, t1: tFwd + tBwd + tAr });
        compBlocks.push({ t0: tFwd + tBwd + tAr, t1: tFwd + tBwd + tAr + tOpt, lbl: 'Opt', col: C.opt });
        exposedMs = tAr;
        totalMs = tFwd + tBwd + tAr + tOpt;
      } else if (state.mode === 'hooks' || state.mode === 'bucket') {
        const nCol = state.mode === 'hooks' ? 320 : B;
        const tChunk = (alpha + (2 * vHalfGB / nCol) / bw) * 1e3;
        compBlocks.push({ t0: 0, t1: tFwd, lbl: 'Forward', col: C.param });
        compBlocks.push({ t0: tFwd, t1: tFwd + tBwd, lbl: 'Backward', col: C.grad });
        let commFree = tFwd;
        const drawN = Math.min(nCol, 16);
        const stepVis = (nCol / drawN);
        for (let k = 0; k < nCol; k++) {
          const ready = tFwd + ((k + 1) / nCol) * tBwd;
          const st = Math.max(commFree, ready);
          commFree = st + tChunk;
          if (k % Math.ceil(stepVis) === 0 || k === nCol - 1) {
            const durVis = tChunk * Math.ceil(stepVis);
            commBlocks.push({
              t0: st, t1: Math.min(commFree + durVis - tChunk, commFree),
              lbl: state.mode === 'hooks' ? '' : (drawN <= 8 ? `AR${k}` : ''),
              col: st + tChunk > tFwd + tBwd ? C.comm : C.ok,
            });
          }
        }
        exposedMs = Math.max(0, commFree - (tFwd + tBwd));
        if (exposedMs > 0.2) stallBlocks.push({ t0: tFwd + tBwd, t1: commFree });
        const optStart = Math.max(tFwd + tBwd, commFree);
        compBlocks.push({ t0: optStart, t1: optStart + tOpt, lbl: 'Opt', col: C.opt });
        totalMs = optStart + tOpt;
      } else if (state.mode === 'zero2') {
        const tRsChunk = (alpha + (vHalfGB / B) / bw) * 1e3;
        const tAgAll = (alpha + vHalfGB / bw) * 1e3;
        compBlocks.push({ t0: 0, t1: tFwd, lbl: 'Forward', col: C.param });
        compBlocks.push({ t0: tFwd, t1: tFwd + tBwd, lbl: 'Backward', col: C.grad });
        let commFree = tFwd;
        for (let k = 0; k < B; k++) {
          const ready = tFwd + ((k + 1) / B) * tBwd;
          const st = Math.max(commFree, ready);
          commFree = st + tRsChunk;
          commBlocks.push({ t0: st, t1: commFree, lbl: B <= 8 ? `RS${k}` : '', col: C.ok });
        }
        const rsTail = Math.max(0, commFree - (tFwd + tBwd));
        if (rsTail > 0.2) stallBlocks.push({ t0: tFwd + tBwd, t1: commFree });
        const optStart = Math.max(tFwd + tBwd, commFree);
        const optEnd = optStart + tOpt / nd;
        compBlocks.push({ t0: optStart, t1: optEnd, lbl: 'Opt/N', col: C.opt });
        // Post-step AllGather of BF16 params (unoverlapped in basic ZeRO-2)
        commBlocks.push({ t0: optEnd, t1: optEnd + tAgAll, lbl: 'AllGather Params (Ψ)', col: C.comm });
        stallBlocks.push({ t0: optEnd, t1: optEnd + tAgAll });
        exposedMs = rsTail + tAgAll;
        totalMs = optEnd + tAgAll;
      } else {
        // ZeRO-3 + Prefetch across B layers (retaining last layer at turnaround: 2B - 1 AG + B RS)
        const L = B;
        totalCommVolGB = (3 - 1 / L) * vHalfGB;
        const tF = tFwd / L, tB = tBwd / L;
        const tAg = (alpha + (vHalfGB / L) / bw) * 1e3;
        const tRs = (alpha + (vHalfGB / L) / bw) * 1e3;

        // Initial AG(0) exposed before F(0)
        commBlocks.push({ t0: 0, t1: tAg, lbl: 'AG0', col: C.comm });
        stallBlocks.push({ t0: 0, t1: tAg });
        let compT = tAg, commT = tAg;
        for (let l = 0; l < L; l++) {
          // Prefetch AG(l+1) while F(l) runs
          const fStart = compT;
          compBlocks.push({ t0: fStart, t1: fStart + tF, lbl: L <= 8 ? `F${l}` : '', col: C.param });
          compT = fStart + tF;
          if (l + 1 < L) {
            const agStart = Math.max(commT, fStart);
            commBlocks.push({ t0: agStart, t1: agStart + tAg, lbl: '', col: agStart + tAg > compT ? C.oom : C.ok });
            commT = agStart + tAg;
            if (commT > compT) {
              stallBlocks.push({ t0: compT, t1: commT });
              compT = commT;
            }
          }
        }
        // Backward: L-1 already resident, prefetch AG(l-1) and launch RS(l)
        for (let l = L - 1; l >= 0; l--) {
          const bStart = compT;
          compBlocks.push({ t0: bStart, t1: bStart + tB, lbl: L <= 8 ? `B${l}` : '', col: C.grad });
          compT = bStart + tB;
          if (l > 0) {
            const agStart = Math.max(commT, bStart);
            commBlocks.push({ t0: agStart, t1: agStart + tAg, lbl: '', col: agStart + tAg > compT ? C.oom : C.ok });
            commT = agStart + tAg;
          }
          const rsStart = Math.max(commT, compT);
          commBlocks.push({ t0: rsStart, t1: rsStart + tRs, lbl: '', col: C.comm });
          commT = rsStart + tRs;
          if (l > 0 && commT > compT) {
            // Note: RS(l) does not block B(l-1), only AG(l-1) blocks B(l-1); keep realistic single-stream wait
            const agDone = rsStart;
            if (agDone > compT) {
              stallBlocks.push({ t0: compT, t1: agDone });
              compT = agDone;
            }
          }
        }
        const optStart = Math.max(compT, commT);
        if (optStart > compT) stallBlocks.push({ t0: compT, t1: optStart });
        const optEnd = optStart + tOpt / nd;
        compBlocks.push({ t0: optStart, t1: optEnd, lbl: 'Opt/N', col: C.opt });
        exposedMs = Math.max(0, optEnd - (tFwd + tBwd + tOpt / nd));
        totalMs = optEnd;
      }

      const rawCompute = tFwd + tBwd + (state.mode === 'zero2' || state.mode === 'zero3' ? tOpt / nd : tOpt);
      const rawComm = state.mode === 'hooks'
        ? (320 * alpha + totalCommVolGB / bw) * 1e3
        : ((state.mode === 'zero3' ? 3 * B - 1 : state.mode === 'zero2' ? B + 1 : state.mode === 'naive' ? 1 : B) * alpha + totalCommVolGB / bw) * 1e3;
      const overlapPct = rawComm > 0 ? Math.max(0, Math.min(100, 100 * (1 - exposedMs / rawComm))) : 100;
      return { compBlocks, commBlocks, stallBlocks, totalMs, rawCompute, rawComm, exposedMs, overlapPct, totalCommVolGB };
    }

    function render() {
      document.getElementById('tl-bw-o').textContent = String(state.bw);
      document.getElementById('tl-u-o').textContent = String(state.units);
      document.getElementById('tl-mbs-o').textContent = String(state.mbs);
      const R = simulate();

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 640, height: 250, rx: 6, fill: C.bg }, svg);

      const x0 = 96, w = 520, tMax = Math.max(R.totalMs * 1.04, 1);
      const X = t => x0 + (t / tMax) * w;

      svgText(svg, 320, 22, `8B model, DP = 8 (ring 7/8), seq = 4096, mbs = ${state.mbs}, BW = ${state.bw} GB/s`, {
        'text-anchor': 'middle', fill: C.fg, 'font-weight': '600',
      });

      // Lanes
      const lanes = [
        { y: 46, h: 48, lbl: 'GPU Compute', col: C.param },
        { y: 112, h: 48, lbl: 'GPU Comm', col: C.comm },
      ];
      lanes.forEach(ln => {
        svgText(svg, x0 - 10, ln.y + ln.h / 2 + 4, ln.lbl, { 'text-anchor': 'end', fill: ln.col, 'font-weight': '600', 'font-size': 11.5 });
        el('rect', { x: x0, y: ln.y, width: w, height: ln.h, rx: 4, fill: '#111520', stroke: C.grid }, svg);
      });

      // Compute blocks
      for (const b of R.compBlocks) {
        const bx = X(b.t0), bw = Math.max(1.5, X(b.t1) - bx);
        el('rect', { x: bx, y: 50, width: bw, height: 40, rx: 3, fill: b.col, opacity: 0.34, stroke: b.col, 'stroke-width': 1.2 }, svg);
        if (b.lbl && bw > 26) svgText(svg, bx + bw / 2, 74, b.lbl, { 'text-anchor': 'middle', fill: '#fff', 'font-size': 10.5 });
      }
      // Exposed stalls on compute lane
      for (const st of R.stallBlocks) {
        const sx = X(st.t0), sw = Math.max(1.5, X(st.t1) - sx);
        el('rect', { x: sx, y: 50, width: sw, height: 40, rx: 3, fill: C.oom, opacity: 0.25, stroke: C.oom, 'stroke-dasharray': '4,3', 'stroke-width': 1.2 }, svg);
        if (sw > 42) svgText(svg, sx + sw / 2, 74, 'stall', { 'text-anchor': 'middle', fill: C.oom, 'font-size': 10, 'font-weight': '600' });
      }
      // Comm blocks
      for (const b of R.commBlocks) {
        const bx = X(b.t0), bw = Math.max(1.5, X(b.t1) - bx);
        el('rect', { x: bx, y: 116, width: bw, height: 40, rx: 3, fill: b.col, opacity: 0.34, stroke: b.col, 'stroke-width': 1.1 }, svg);
        if (b.lbl && bw > 26) svgText(svg, bx + bw / 2, 140, b.lbl, { 'text-anchor': 'middle', fill: '#fff', 'font-size': 10 });
      }

      // Time axis ticks
      const axY = 180;
      el('line', { x1: x0, y1: axY, x2: x0 + w, y2: axY, stroke: C.muted }, svg);
      for (let i = 0; i <= 5; i++) {
        const tv = (tMax * i) / 5;
        el('line', { x1: X(tv), y1: axY - 4, x2: X(tv), y2: axY + 4, stroke: C.muted }, svg);
        svgText(svg, X(tv), axY + 17, `${tv.toFixed(0)} ms`, { 'text-anchor': 'middle', fill: C.muted, 'font-size': 10.5 });
      }

      // Legend bar (custom spacing so 'Overlapped comm' stays >= 28 px clear of 'Exposed stall')
      const legItems = [
        [26, C.param, 'Forward'],
        [118, C.grad, 'Backward'],
        [218, C.opt, 'Optimizer'],
        [322, C.ok, 'Overlapped comm'],
        [480, C.oom, 'Exposed stall'],
      ];
      legItems.forEach(([lx, col, lbl]) => {
        el('rect', { x: lx, y: 218, width: 11, height: 11, rx: 2, fill: col }, svg);
        svgText(svg, lx + 16, 227, lbl, { fill: C.muted, 'font-size': 10.5 });
      });

      const modeNames = {
        naive: 'Naive DP (blocking AllReduce)',
        hooks: 'Per-param hooks (320 tiny collectives)',
        bucket: `Bucketed DP (${state.units} contiguous buckets)`,
        zero2: `ZeRO-2 (${state.units} RS buckets + post-opt AG)`,
        zero3: `ZeRO-3 + Prefetch (${state.units} layers, 2L−1 AG + L RS)`,
      };
      const regime = R.exposedMs / R.totalMs < 0.1
        ? 'Compute-bound: communication is largely hidden behind forward and backward compute.'
        : 'Communication-bound: raise link bandwidth, increase micro-batch mbs, or adjust bucket granularity to recover compute utilization.';

      out.innerHTML = `
        <p class="big">${R.totalMs.toFixed(1)} ms / step (${R.overlapPct.toFixed(0)}% hidden)</p>
        <dl>
          <dt>Strategy</dt><dd>${modeNames[state.mode]}</dd>
          <dt>Raw compute / comm</dt><dd>${R.rawCompute.toFixed(1)} ms / ${R.rawComm.toFixed(1)} ms</dd>
          <dt>Exposed stall</dt><dd>${R.exposedMs.toFixed(1)} ms (${(100 * R.exposedMs / R.totalMs).toFixed(1)}% of step)</dd>
          <dt>Comm volume</dt><dd>${R.totalCommVolGB.toFixed(1)} GB/rank</dd>
        </dl>
        <p>${regime}</p>
      `;
    }

    modeBtns.forEach(b => b.addEventListener('click', () => {
      state.mode = b.getAttribute('data-mode');
      setPressed(modeBtns, state.mode, 'data-mode');
      render();
    }));
    [sBw, sU, sMbs].forEach(inp => inp.addEventListener('input', () => {
      state.bw = +sBw.value; state.units = +sU.value; state.mbs = +sMbs.value;
      render();
    }));
    render();
  }

  initGbsWidget();
  initZeroMemWidget();
  initTimelineWidget();
})();
