/* Allal et al., The Smol Training Playbook, Ch 9: two interactive SVG widgets.
 * 1. #w-gpu-roofline: 2-tab explorer (Roofline & GEMM AI; Flash Attention HBM Traffic).
 * 2. #w-interconnect-allreduce: 2-tab explorer (Link Alpha-Beta BW; Ring vs Tree All-Reduce).
 * Every colored SVG <text> sets inline style="fill: ..." because engine/companion.css
 * overrides fill attributes under .widget svg text.
 * Strict 3-pass SVG draw order (curves -> dots -> pills+text) with <clipPath>.
 */
(function () {
  'use strict';
  const D = window.CH09;
  const K = {
    base: '#58C4DD',
    cand: '#5CD0B3',
    lr: '#F0AC5F',
    loss: '#FF862F',
    spike: '#FC6255',
    ok: '#83C167',
    data: '#9A72AC',
    hi: '#F4D345',
    mem: '#C55F73',
    muted: '#a39f91',
    dim: '#6d6b63',
    fg: '#ece8dd',
    grid: '#232836',
    bg: '#0b0d12',
  };

  function el(tag, attrs, parent) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
    if (parent) parent.appendChild(n);
    return n;
  }

  function svgText(parent, x, y, txt, o = {}) {
    const t = el('text', {
      x: x.toFixed(1),
      y: y.toFixed(1),
      'text-anchor': o.anchor || 'start',
      'font-size': o.size || 11.5,
      'font-weight': o.bold ? '600' : '400',
      style: `fill: ${o.color || K.muted}; font-family: ${o.mono ? 'var(--mono)' : 'var(--sans)'};`,
    }, parent);
    t.textContent = txt;
    return t;
  }

  function pillText(layerBg, layerFg, cx, cy, txt, color, o = {}) {
    const fs = o.size || 11;
    const estW = txt.length * fs * (o.mono ? 0.62 : 0.56) + 12;
    const h = fs + 8;
    el('rect', {
      x: (cx - estW / 2).toFixed(1),
      y: (cy - h / 2).toFixed(1),
      width: estW.toFixed(1),
      height: h.toFixed(1),
      rx: 4,
      fill: '#0d1118',
      stroke: color,
      'stroke-width': 1.1,
    }, layerBg);
    svgText(layerFg, cx, cy + fs * 0.35, txt, {
      anchor: 'middle',
      size: fs,
      color,
      mono: o.mono,
      bold: o.bold ?? true,
    });
  }

  function setBtnGroup(btns, activeIdx) {
    btns.forEach((b, i) => {
      const on = i === activeIdx;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  function fmtBytes(b) {
    if (b >= 1e9) return `${(b / 1e9).toFixed(3)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
    if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
    return `${b.toFixed(0)} B`;
  }

  function fmtBinBytes(b) {
    const gib = 1024 * 1024 * 1024;
    const mib = 1024 * 1024;
    const kib = 1024;
    if (b >= gib) return `${(b / gib).toFixed(b >= 10 * gib ? 1 : 2)} GiB`;
    if (b >= mib) return `${(b / mib).toFixed(b >= 10 * mib ? 0 : 1)} MiB`;
    if (b >= kib) return `${(b / kib).toFixed(0)} KiB`;
    return `${Math.round(b)} B`;
  }

  function gemmRoofline(m, n, k, dtypeBytes, peakTf, hbmTbps) {
    const flops = 2.0 * m * n * k;
    const bytes = (m * k + k * n + m * n) * dtypeBytes;
    const ai = flops / bytes;
    const ridge = peakTf / hbmTbps;
    const att = Math.min(peakTf, hbmTbps * ai);
    const idealMs = (flops / (att * 1e12)) * 1e3;
    return { flops, bytes, ai, ridge, att, regime: ai >= ridge ? 'compute-bound' : 'memory-bound', idealMs };
  }

  function stdAttnBytes(bh, s, d, ioBytes, spBytes) {
    return ioBytes * bh * (4 * s * d) + spBytes * bh * (4 * s * s);
  }

  function flashAttnBytes(bh, s, d, br, ioBytes) {
    const tiles = Math.ceil(s / br);
    return 2 * bh * s * d * ioBytes + 2 * tiles * bh * s * d * ioBytes + bh * s * 4;
  }

  function allreduceModel(msgBytes, nGpus, alphaS, bwGbps, algo) {
    if (nGpus < 2 || msgBytes <= 0 || alphaS < 0 || bwGbps <= 0) {
      throw new Error('Invalid allreduceModel arguments');
    }
    const bwBps = bwGbps * 1e9;
    const factor = 2.0 * (nGpus - 1) / nGpus;
    let tS;
    if (algo === 'ring') {
      tS = 2.0 * (nGpus - 1) * alphaS + factor * msgBytes / bwBps;
    } else {
      const steps = Math.ceil(Math.log2(nGpus));
      const treeBwFactor = nGpus === 2 ? factor : 2.0;
      tS = 2.0 * steps * alphaS + treeBwFactor * msgBytes / bwBps;
    }
    const algbw = (msgBytes / tS) / 1e9;
    return { timeUs: tS * 1e6, algbw, busbw: algbw * factor, factor };
  }

  function makeSlider(id, labelHtml, min, max, step, val) {
    const lab = document.createElement('label');
    lab.setAttribute('for', id);
    const sp = document.createElement('span');
    sp.innerHTML = labelHtml;
    const inp = document.createElement('input');
    inp.type = 'range';
    inp.id = id;
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    inp.value = String(val);
    const out = document.createElement('output');
    out.setAttribute('for', id);
    lab.appendChild(sp);
    lab.appendChild(inp);
    lab.appendChild(out);
    return { lab, inp, out };
  }

  // ==================================================================
  // WIDGET 1: #w-gpu-roofline (Roofline & GEMM AI + Flash Attention)
  // ==================================================================
  function buildRooflineWidget() {
    const fig = document.getElementById('w-gpu-roofline');
    if (!fig) return;

    let tab = 0; // 0 = Roofline, 1 = Flash Attention
    let gpuIdx = 1; // H100
    let precIdx = 0; // BF16
    let mExp = 13; // 8192
    let nVal = 8192;
    let kVal = 8192;
    // Tab 2 state (default BH=32, S=4096, d=128, B_r=128, BF16 - distinct from EX2)
    let bh = 32;
    let sExp = 12; // 4096
    let dHead = 128;
    let brExp = 7; // 128
    let elemBytes = 2;

    const tabRow = document.createElement('div');
    tabRow.className = 'btn-row';
    tabRow.setAttribute('role', 'group');
    tabRow.setAttribute('aria-label', 'Explorer mode');
    const tabBtns = ['Roofline & GEMM AI', 'Flash Attention HBM Traffic'].map((lbl, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `rf-tab-${idx}`;
      b.textContent = lbl;
      b.addEventListener('click', () => {
        tab = idx;
        setBtnGroup(tabBtns, tab);
        ctrlRoof.style.display = tab === 0 ? 'grid' : 'none';
        ctrlFlash.style.display = tab === 1 ? 'grid' : 'none';
        render();
      });
      tabRow.appendChild(b);
      return b;
    });
    setBtnGroup(tabBtns, 0);

    // Tab 1 controls
    const ctrlRoof = document.createElement('div');
    ctrlRoof.className = 'ctrl-grid';
    ctrlRoof.style.marginTop = '12px';
    const gpuRow = document.createElement('div');
    gpuRow.className = 'row';
    const gpuLbl = document.createElement('span');
    gpuLbl.style.color = 'var(--muted)';
    gpuLbl.textContent = 'GPU:';
    gpuRow.appendChild(gpuLbl);
    const gpuBtnWrap = document.createElement('div');
    gpuBtnWrap.className = 'btn-row';
    const gpuBtns = D.gpus.map((g, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `rf-gpu-${g.id.toLowerCase()}`;
      b.textContent = g.id;
      b.addEventListener('click', () => {
        gpuIdx = i;
        setBtnGroup(gpuBtns, gpuIdx);
        render();
      });
      gpuBtnWrap.appendChild(b);
      return b;
    });
    setBtnGroup(gpuBtns, gpuIdx);
    gpuRow.appendChild(gpuBtnWrap);

    const precs = [
      { id: 'bf16', label: 'BF16 dense', bytes: 2 },
      { id: 'fp8d', label: 'FP8 dense', bytes: 1 },
      { id: 'fp8s', label: 'FP8 2:4 sparse', bytes: 1 },
      { id: 'tf32', label: 'TF32 dense', bytes: 4 },
    ];
    const precLbl = document.createElement('span');
    precLbl.style.color = 'var(--muted)';
    precLbl.textContent = 'Precision:';
    gpuRow.appendChild(precLbl);
    const precBtnWrap = document.createElement('div');
    precBtnWrap.className = 'btn-row';
    const precBtns = precs.map((pr, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `rf-prec-${pr.id}`;
      b.textContent = pr.label;
      b.addEventListener('click', () => {
        precIdx = i;
        setBtnGroup(precBtns, precIdx);
        render();
      });
      precBtnWrap.appendChild(b);
      return b;
    });
    setBtnGroup(precBtns, precIdx);
    gpuRow.appendChild(precBtnWrap);
    ctrlRoof.appendChild(gpuRow);

    const slRow1 = document.createElement('div');
    slRow1.className = 'row';
    const slM = makeSlider('rf-m', 'Batch×seq <i>M</i>', 4, 14, 1, mExp);
    const slN = makeSlider('rf-n', 'Out dim <i>N</i>', 1024, 16384, 1024, nVal);
    const slK = makeSlider('rf-k', 'In dim <i>K</i>', 1024, 16384, 1024, kVal);
    slM.inp.addEventListener('input', () => { mExp = Number(slM.inp.value); render(); });
    slN.inp.addEventListener('input', () => { nVal = Number(slN.inp.value); render(); });
    slK.inp.addEventListener('input', () => { kVal = Number(slK.inp.value); render(); });
    slRow1.appendChild(slM.lab);
    slRow1.appendChild(slN.lab);
    slRow1.appendChild(slK.lab);
    ctrlRoof.appendChild(slRow1);

    // Tab 2 controls
    const ctrlFlash = document.createElement('div');
    ctrlFlash.className = 'ctrl-grid';
    ctrlFlash.style.marginTop = '12px';
    ctrlFlash.style.display = 'none';
    const flRow1 = document.createElement('div');
    flRow1.className = 'row';
    const slS = makeSlider('fa-s', 'Seq len <i>S</i>', 9, 15, 1, sExp);
    const slBH = makeSlider('fa-bh', 'Batch×heads <i>BH</i>', 8, 64, 8, bh);
    const slD = makeSlider('fa-d', 'Head dim <i>d</i>', 64, 256, 64, dHead);
    const slBr = makeSlider('fa-br', 'Tile rows <i>B</i><sub>r</sub>', 5, 8, 1, brExp);
    slS.inp.addEventListener('input', () => { sExp = Number(slS.inp.value); render(); });
    slBH.inp.addEventListener('input', () => { bh = Number(slBH.inp.value); render(); });
    slD.inp.addEventListener('input', () => { dHead = Number(slD.inp.value); render(); });
    slBr.inp.addEventListener('input', () => { brExp = Number(slBr.inp.value); render(); });
    flRow1.appendChild(slS.lab);
    flRow1.appendChild(slBH.lab);
    flRow1.appendChild(slD.lab);
    flRow1.appendChild(slBr.lab);
    ctrlFlash.appendChild(flRow1);

    const flRow2 = document.createElement('div');
    flRow2.className = 'row';
    const ebLbl = document.createElement('span');
    ebLbl.style.color = 'var(--muted)';
    ebLbl.textContent = 'Score precision:';
    flRow2.appendChild(ebLbl);
    const ebWrap = document.createElement('div');
    ebWrap.className = 'btn-row';
    const ebBtns = [['BF16 (2 B)', 2], ['FP32 (4 B)', 4]].map(([lbl, val], i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `fa-eb-${val}`;
      b.textContent = lbl;
      b.addEventListener('click', () => {
        elemBytes = val;
        setBtnGroup(ebBtns, i);
        render();
      });
      ebWrap.appendChild(b);
      return b;
    });
    setBtnGroup(ebBtns, 0);
    flRow2.appendChild(ebWrap);
    ctrlFlash.appendChild(flRow2);

    const split = document.createElement('div');
    split.className = 'split';
    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 600 350', role: 'img', 'aria-label': 'Interactive roofline and attention HBM traffic plot' });
    scroll.appendChild(svg);
    const readout = document.createElement('div');
    readout.className = 'readout';
    split.appendChild(scroll);
    split.appendChild(readout);

    fig.appendChild(tabRow);
    fig.appendChild(ctrlRoof);
    fig.appendChild(ctrlFlash);
    fig.appendChild(split);

    function renderRoof() {
      const g = D.gpus[gpuIdx];
      const pr = precs[precIdx];
      const M = Math.pow(2, mExp);
      slM.out.textContent = String(M);
      slN.out.textContent = String(nVal);
      slK.out.textContent = String(kVal);

      let peak = g.bf16_dense;
      let peakAch = g.bf16_ach;
      let missingFp8 = false;
      if (pr.id === 'fp8d') {
        if (g.fp8_dense === null) { peak = g.bf16_dense; peakAch = g.bf16_ach; missingFp8 = true; }
        else { peak = g.fp8_dense; peakAch = g.id === 'H100' ? 1334 : peak * 0.68; }
      } else if (pr.id === 'fp8s') {
        if (g.fp8_sparse === null) { peak = g.bf16_dense; peakAch = g.bf16_ach; missingFp8 = true; }
        else { peak = g.fp8_sparse; peakAch = g.id === 'H100' ? 1334 : peak * 0.34; }
      } else if (pr.id === 'tf32') {
        peak = g.tf32_dense;
        peakAch = peak * 0.75;
      }
      const effBytes = missingFp8 ? 2 : pr.bytes;
      const achBw = g.id === 'H100' ? D.h100.meas_hbm_bidir_tbps : g.hbm_tbps;
      const res = gemmRoofline(M, nVal, kVal, effBytes, peak, g.hbm_tbps);
      const resAch = gemmRoofline(M, nVal, kVal, effBytes, peakAch, achBw);

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const clip = el('clipPath', { id: 'rf-clip' }, defs);
      const px = 64, py = 28, pw = 514, ph = 266;
      el('rect', { x: px, y: py, width: pw, height: ph }, clip);

      const x0 = 0, x1 = 4; // log10 AI in [1, 10000]
      const y0 = 0, y1 = 4; // log10 TF in [1, 10000]
      const X = v => px + (Math.log10(Math.max(1, v)) - x0) / (x1 - x0) * pw;
      const Y = v => py + ph - (Math.log10(Math.max(1, v)) - y0) / (y1 - y0) * ph;

      // Grid and axes
      const gAxes = el('g', {}, svg);
      [1, 10, 100, 1000, 10000].forEach(xv => {
        const xx = X(xv);
        el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, xx, py + ph + 16, String(xv), { anchor: 'middle', mono: true, color: K.muted });
      });
      [1, 10, 100, 1000, 10000].forEach(yv => {
        const yy = Y(yv);
        el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, px - 8, yy + 4, yv >= 1000 ? `${yv / 1000}k` : String(yv), { anchor: 'end', mono: true, color: K.muted });
      });
      el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      svgText(gAxes, px + pw / 2, py + ph + 38, 'Arithmetic Intensity (FLOPs / byte, log scale)', { anchor: 'middle', color: K.fg, size: 12 });
      const yl = svgText(gAxes, 18, py + ph / 2, 'TFLOPS (log)', { anchor: 'middle', color: K.fg, size: 12 });
      yl.setAttribute('transform', `rotate(-90 18 ${py + ph / 2})`);

      // Pass 1: shaded zones + clipped roofline curves + leaders
      const gCurves = el('g', { 'clip-path': 'url(#rf-clip)' }, svg);
      const rx = X(res.ridge);
      el('rect', { x: px, y: py, width: Math.max(0, rx - px), height: ph, fill: K.spike, opacity: 0.06 }, gCurves);
      el('rect', { x: rx, y: py, width: Math.max(0, px + pw - rx), height: ph, fill: K.base, opacity: 0.06 }, gCurves);
      const theoPts = [[1, Math.min(peak, g.hbm_tbps)], [res.ridge, peak], [10000, peak]];
      const achPts = [[1, Math.min(peakAch, achBw)], [peakAch / achBw, peakAch], [10000, peakAch]];
      el('polyline', {
        points: theoPts.map(pt => `${X(pt[0]).toFixed(1)},${Y(pt[1]).toFixed(1)}`).join(' '),
        fill: 'none', stroke: K.base, 'stroke-width': 2.6,
      }, gCurves);
      el('polyline', {
        points: achPts.map(pt => `${X(pt[0]).toFixed(1)},${Y(pt[1]).toFixed(1)}`).join(' '),
        fill: 'none', stroke: K.cand, 'stroke-width': 2.1, 'stroke-dasharray': '6 4',
      }, gCurves);
      // Vertical guide from operating point to ceiling
      const cxPt = X(Math.min(10000, Math.max(1, res.ai)));
      el('line', { x1: cxPt, y1: py + ph, x2: cxPt, y2: Y(res.att), stroke: K.hi, 'stroke-width': 1.3, 'stroke-dasharray': '3 3' }, gCurves);

      // Pass 2: dots
      const gDots = el('g', {}, svg);
      el('circle', { cx: Math.min(px + pw, Math.max(px, rx)), cy: Y(peak), r: 5, fill: K.hi }, gDots);
      el('circle', { cx: cxPt, cy: Y(res.att), r: 6.5, fill: res.regime === 'compute-bound' ? K.ok : K.spike, stroke: K.bg, 'stroke-width': 1.5 }, gDots);

      // Pass 3: pills & text
      const gBg = el('g', {}, svg);
      const gFg = el('g', {}, svg);
      pillText(gBg, gFg, Math.min(px + pw - 58, Math.max(px + 58, rx)), Math.max(py + 16, Y(peak) - 18), `Ridge ${res.ridge.toFixed(1)}`, K.hi, { size: 10.5, mono: true });
      const opLbl = `${res.regime === 'compute-bound' ? 'Compute' : 'Memory'} (${res.att.toFixed(0)} TF)`;
      const opX = cxPt > px + pw - 110 ? cxPt - 74 : cxPt + 74;
      const opY = Math.min(py + ph - 20, Math.max(py + 42, Y(res.att) + 22));
      pillText(gBg, gFg, opX, opY, opLbl, res.regime === 'compute-bound' ? K.ok : K.spike, { size: 10.5, mono: true });
      svgText(gFg, px + 10, py + 16, `Solid: ${g.id} ${missingFp8 ? 'BF16 (no FP8)' : pr.label} (${peak} TF, ${g.hbm_tbps} TB/s)`, { color: K.base, size: 10.6 });
      svgText(gFg, px + 10, py + 32, `Dashed: achieved ceiling (~${peakAch.toFixed(0)} TF, ${achBw.toFixed(3)} TB/s)`, { color: K.cand, size: 10.6 });

      const fp8Note = missingFp8 ? '<p style="color:#F0AC5F">A100 has no FP8 Tensor Cores; showing BF16 dense (312 TF).</p>' : '';
      readout.innerHTML =
        `<div class="big" style="color:${res.regime === 'compute-bound' ? K.ok : K.spike}">${res.regime}</div>` +
        fp8Note +
        `<dl>` +
        `<dt>GEMM shape</dt><dd>(${M}, ${nVal}, ${kVal})</dd>` +
        `<dt>Total FLOPs</dt><dd>${(res.flops / 1e9).toFixed(2)} GFLOP</dd>` +
        `<dt>HBM bytes</dt><dd>${fmtBytes(res.bytes)}</dd>` +
        `<dt>Arithmetic intensity</dt><dd style="color:${K.hi}">${res.ai.toFixed(2)} FLOP/B</dd>` +
        `<dt>Theo. ridge point</dt><dd>${res.ridge.toFixed(2)} FLOP/B</dd>` +
        `<dt>Theo. ceiling / time</dt><dd>${res.att.toFixed(1)} TF / ${res.idealMs.toFixed(4)} ms</dd>` +
        `<dt>Ach. ceiling / time</dt><dd style="color:${K.cand}">${resAch.att.toFixed(1)} TF / ${resAch.idealMs.toFixed(4)} ms</dd>` +
        `</dl>` +
        `<p>Hardware note: ${g.source_note}.</p>`;
    }

    function renderFlash() {
      const S = Math.pow(2, sExp);
      const br = Math.pow(2, brExp);
      slS.out.textContent = String(S);
      slBH.out.textContent = String(bh);
      slD.out.textContent = String(dHead);
      slBr.out.textContent = String(br);

      const ioBytes = 2; // Q, K, V, O stay BF16 (2 B); Score precision toggle switches only S and P intermediates.
      const sVals = [512, 1024, 2048, 4096, 8192, 16384, 32768];
      const stdPts = sVals.map(sv => [sv, stdAttnBytes(bh, sv, dHead, ioBytes, elemBytes) / 1e9]);
      const flPts = sVals.map(sv => [sv, flashAttnBytes(bh, sv, dHead, br, ioBytes) / 1e9]);
      const idealPts = sVals.map(sv => [sv, (ioBytes * bh * 4 * sv * dHead + bh * sv * 4) / 1e9]);

      const curStd = stdAttnBytes(bh, S, dHead, ioBytes, elemBytes);
      const curFl = flashAttnBytes(bh, S, dHead, br, ioBytes);
      const curIdeal = ioBytes * bh * 4 * S * dHead + bh * S * 4;
      const curFlops = 4.0 * bh * S * S * dHead;
      const capStd = ioBytes * bh * 4 * S * dHead + elemBytes * bh * S * S;
      const capFl = ioBytes * bh * 4 * S * dHead + 4 * bh * S;
      const factor = (2.0 * br) / dHead;
      const ratio = curStd / curFl;
      const pillTxt = ratio >= 1 ? `${ratio.toFixed(2)}x less` : `${(1 / ratio).toFixed(2)}x more`;
      const pillCol = ratio >= 1 ? K.hi : K.spike;

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const clip = el('clipPath', { id: 'fa-clip' }, defs);
      const px = 64, py = 28, pw = 514, ph = 266;
      el('rect', { x: px, y: py, width: pw, height: ph }, clip);

      const yMax = Math.max(200, stdPts[stdPts.length - 1][1] * 1.4);
      const yMin = 0.005;
      const lx0 = Math.log10(512), lx1 = Math.log10(32768);
      const ly0 = Math.log10(yMin), ly1 = Math.log10(yMax);
      const X = v => px + (Math.log10(v) - lx0) / (lx1 - lx0) * pw;
      const Y = v => py + ph - (Math.log10(Math.max(yMin, v)) - ly0) / (ly1 - ly0) * ph;

      const gAxes = el('g', {}, svg);
      sVals.forEach(sv => {
        const xx = X(sv);
        el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, xx, py + ph + 16, sv < 1024 ? String(sv) : `${sv / 1024}k`, { anchor: 'middle', mono: true });
      });
      [0.01, 0.1, 1, 10, 100, 1000].filter(v => v <= yMax).forEach(yv => {
        const yy = Y(yv);
        el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, px - 8, yy + 4, yv < 1 ? String(yv) : String(yv), { anchor: 'end', mono: true });
      });
      el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      svgText(gAxes, px + pw / 2, py + ph + 38, 'Sequence length S (log scale)', { anchor: 'middle', color: K.fg, size: 12 });
      const yl = svgText(gAxes, 18, py + ph / 2, 'HBM Traffic (GB, log)', { anchor: 'middle', color: K.fg, size: 12 });
      yl.setAttribute('transform', `rotate(-90 18 ${py + ph / 2})`);

      const gCurves = el('g', { 'clip-path': 'url(#fa-clip)' }, svg);
      el('polyline', { points: stdPts.map(pt => `${X(pt[0]).toFixed(1)},${Y(pt[1]).toFixed(1)}`).join(' '), fill: 'none', stroke: K.spike, 'stroke-width': 2.5 }, gCurves);
      el('polyline', { points: flPts.map(pt => `${X(pt[0]).toFixed(1)},${Y(pt[1]).toFixed(1)}`).join(' '), fill: 'none', stroke: K.cand, 'stroke-width': 2.5 }, gCurves);
      el('polyline', { points: idealPts.map(pt => `${X(pt[0]).toFixed(1)},${Y(pt[1]).toFixed(1)}`).join(' '), fill: 'none', stroke: K.ok, 'stroke-width': 2.0, 'stroke-dasharray': '5 4' }, gCurves);
      el('line', { x1: X(S), y1: py, x2: X(S), y2: py + ph, stroke: K.hi, 'stroke-width': 1.2, 'stroke-dasharray': '3 3' }, gCurves);

      const gDots = el('g', {}, svg);
      el('circle', { cx: X(S), cy: Y(curStd / 1e9), r: 5, fill: K.spike, stroke: K.bg, 'stroke-width': 1.3 }, gDots);
      el('circle', { cx: X(S), cy: Y(curFl / 1e9), r: 5, fill: K.cand, stroke: K.bg, 'stroke-width': 1.3 }, gDots);
      el('circle', { cx: X(S), cy: Y(curIdeal / 1e9), r: 4.5, fill: K.ok, stroke: K.bg, 'stroke-width': 1.3 }, gDots);

      const gBg = el('g', {}, svg);
      const gFg = el('g', {}, svg);
      svgText(gFg, px + 10, py + 16, `Standard unfused (${elemBytes === 2 ? 'BF16' : 'FP32'} S,P)`, { color: K.spike, size: 10.6 });
      const flLbl = svgText(gFg, px + 10, py + 31, 'Flash uncached (B', { color: K.cand, size: 10.6 });
      const ts1 = el('tspan', { dy: '3', 'font-size': '8.2' }, flLbl); ts1.textContent = 'r';
      const ts2 = el('tspan', { dy: '-3' }, flLbl); ts2.textContent = ` = ${br}, factor ${factor.toFixed(2)}×)`;
      const rfLbl = svgText(gFg, px + 10, py + 46, 'Ideal O(S) Q,K,V,O + LSE floor', { color: K.ok, size: 10.6 });
      void rfLbl;
      const pxS = X(S) > px + pw - 90 ? X(S) - 52 : X(S) + 52;
      pillText(gBg, gFg, pxS, Math.max(py + 64, Y(curFl / 1e9) + 20), pillTxt, pillCol, { size: 10.5, mono: true });

      const stdLabel = elemBytes === 2 ? 'BF16 standard attention' : 'BF16 standard attention (FP32 S,P doubles the S² term)';
      const asymPhrase = factor >= 1
        ? `shrinks by 2<i>B</i><sub>r</sub>/<i>d</i> = ${factor.toFixed(2)}× vs ${stdLabel}`
        : `expands by (2<i>B</i><sub>r</sub>/<i>d</i>)<sup>−1</sup> = ${(1 / factor).toFixed(2)}× vs ${stdLabel}`;
      readout.innerHTML =
        `<div class="big" style="color:${ratio >= 1 ? K.cand : K.spike}">${ratio.toFixed(2)}× traffic ratio</div>` +
        `<dl>` +
        `<dt>Std HBM traffic</dt><dd style="color:${K.spike}">${fmtBytes(curStd)}</dd>` +
        `<dt>Flash (B<sub>r</sub>=${br}) traffic</dt><dd style="color:${K.cand}">${fmtBytes(curFl)}</dd>` +
        `<dt>Ideal O(S) floor</dt><dd style="color:${K.ok}">${fmtBytes(curIdeal)}</dd>` +
        `<dt>AI std / Flash</dt><dd>${(curFlops / curStd).toFixed(1)} / ${(curFlops / curFl).toFixed(1)} FLOP/B</dd>` +
        `<dt>Std peak capacity</dt><dd style="color:${K.spike}">${fmtBytes(capStd)}${capStd > 80e9 ? ' (OOM 80G)' : ''}</dd>` +
        `<dt>Flash peak capacity</dt><dd style="color:${K.ok}">${fmtBytes(capFl)}</dd>` +
        `</dl>` +
        `<p>With tile width <i>B</i><sub>r</sub> = ${br} and <i>d</i> = ${dHead}, asymptotic uncached traffic ${asymPhrase}; peak memory capacity always shrinks strictly to <i>O</i>(<i>S</i>).</p>`;
    }

    function render() {
      if (tab === 0) renderRoof();
      else renderFlash();
    }
    render();
  }

  // ==================================================================
  // WIDGET 2: #w-interconnect-allreduce (Alpha-Beta & Ring vs Tree)
  // ==================================================================
  function buildInterconnectWidget() {
    const fig = document.getElementById('w-interconnect-allreduce');
    if (!fig) return;

    let tab = 0; // 0 = link alpha-beta, 1 = ring vs tree
    let linkIdx = 4; // NVLink 4.0 uni
    let msgExp = 24; // 16 MiB
    let effPct = 100;
    // Tab 2 state (default EFA 4x100G, N=8, S=64 MiB - distinct from EX3)
    let fabIdx = 1; // EFA
    let nExp = 3; // N=8
    let arExp = 26; // 64 MiB
    let showLat = false;

    const tabRow = document.createElement('div');
    tabRow.className = 'btn-row';
    tabRow.setAttribute('role', 'group');
    tabRow.setAttribute('aria-label', 'Interconnect mode');
    const tabBtns = ['Link Latency vs Bandwidth', 'Ring vs Tree All-Reduce'].map((lbl, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `ic-tab-${idx}`;
      b.textContent = lbl;
      b.addEventListener('click', () => {
        tab = idx;
        setBtnGroup(tabBtns, tab);
        ctrlLink.style.display = tab === 0 ? 'grid' : 'none';
        ctrlAr.style.display = tab === 1 ? 'grid' : 'none';
        render();
      });
      tabRow.appendChild(b);
      return b;
    });
    setBtnGroup(tabBtns, 0);

    // Tab 1 controls
    const ctrlLink = document.createElement('div');
    ctrlLink.className = 'ctrl-grid';
    ctrlLink.style.marginTop = '12px';
    const lkRow = document.createElement('div');
    lkRow.className = 'btn-row';
    const lkBtns = D.links.map((lk, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `ic-lk-${lk.id}`;
      b.textContent = lk.label;
      b.addEventListener('click', () => {
        linkIdx = i;
        setBtnGroup(lkBtns, linkIdx);
        render();
      });
      lkRow.appendChild(b);
      return b;
    });
    setBtnGroup(lkBtns, linkIdx);
    ctrlLink.appendChild(lkRow);

    const lkSl = document.createElement('div');
    lkSl.className = 'row';
    const slMsg = makeSlider('ic-msg', 'Message size <i>S</i>', 3, 33, 1, msgExp);
    const slEff = makeSlider('ic-eff', 'Link efficiency', 50, 100, 5, effPct);
    slMsg.inp.addEventListener('input', () => { msgExp = Number(slMsg.inp.value); render(); });
    slEff.inp.addEventListener('input', () => { effPct = Number(slEff.inp.value); render(); });
    lkSl.appendChild(slMsg.lab);
    lkSl.appendChild(slEff.lab);
    ctrlLink.appendChild(lkSl);

    // Tab 2 controls
    const ctrlAr = document.createElement('div');
    ctrlAr.className = 'ctrl-grid';
    ctrlAr.style.marginTop = '12px';
    ctrlAr.style.display = 'none';
    const fabRow = document.createElement('div');
    fabRow.className = 'row';
    const fabWrap = document.createElement('div');
    fabWrap.className = 'btn-row';
    const fabBtns = D.fabrics.map((fb, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `ar-fab-${fb.id}`;
      b.textContent = fb.label;
      b.addEventListener('click', () => {
        fabIdx = i;
        const maxE = Math.round(Math.log2(fb.max_n));
        slN.inp.max = String(maxE);
        if (nExp > maxE) { nExp = maxE; slN.inp.value = String(nExp); }
        setBtnGroup(fabBtns, fabIdx);
        render();
      });
      fabWrap.appendChild(b);
      return b;
    });
    setBtnGroup(fabBtns, fabIdx);
    fabRow.appendChild(fabWrap);

    const metricWrap = document.createElement('div');
    metricWrap.className = 'btn-row';
    const metricBtns = ['Bus BW (GB/s)', 'Time (ms)'].map((lbl, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `ar-met-${i}`;
      b.textContent = lbl;
      b.addEventListener('click', () => {
        showLat = i === 1;
        setBtnGroup(metricBtns, i);
        render();
      });
      metricWrap.appendChild(b);
      return b;
    });
    setBtnGroup(metricBtns, 0);
    fabRow.appendChild(metricWrap);
    ctrlAr.appendChild(fabRow);

    const arSl = document.createElement('div');
    arSl.className = 'row';
    const slN = makeSlider('ar-n', 'GPU count <i>N</i>', 1, 7, 1, nExp);
    const slArS = makeSlider('ar-s', 'Tensor size <i>S</i>', 10, 32, 1, arExp);
    slN.inp.addEventListener('input', () => { nExp = Number(slN.inp.value); render(); });
    slArS.inp.addEventListener('input', () => { arExp = Number(slArS.inp.value); render(); });
    arSl.appendChild(slN.lab);
    arSl.appendChild(slArS.lab);
    ctrlAr.appendChild(arSl);

    const split = document.createElement('div');
    split.className = 'split';
    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 600 350', role: 'img', 'aria-label': 'Interactive interconnect latency and All-Reduce scaling plot' });
    scroll.appendChild(svg);
    const readout = document.createElement('div');
    readout.className = 'readout';
    split.appendChild(scroll);
    split.appendChild(readout);

    fig.appendChild(tabRow);
    fig.appendChild(ctrlLink);
    fig.appendChild(ctrlAr);
    fig.appendChild(split);

    function renderLink() {
      const lk = D.links[linkIdx];
      const S = Math.pow(2, msgExp);
      const bwEff = lk.bw_gbs * (effPct / 100);
      const alphaS = lk.alpha_us * 1e-6;
      slMsg.out.textContent = fmtBinBytes(S);
      slEff.out.textContent = `${effPct}%`;

      const sHalf = alphaS * (bwEff * 1e9);
      const tS = alphaS + S / (bwEff * 1e9);
      const bwAchieved = (S / tS) / 1e9;
      const pctLat = (alphaS / tS) * 100;

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const clip = el('clipPath', { id: 'lk-clip' }, defs);
      const px = 64, py = 28, pw = 514, ph = 266;
      el('rect', { x: px, y: py, width: pw, height: ph }, clip);

      const x0 = Math.log10(8), x1 = Math.log10(Math.pow(2, 33));
      const yMax = Math.max(10, bwEff * 1.15);
      const X = v => px + (Math.log10(v) - x0) / (x1 - x0) * pw;
      const Y = v => py + ph - (v / yMax) * ph;

      const gAxes = el('g', {}, svg);
      [[8, '8B'], [256, '256B'], [8192, '8K'], [262144, '256K'], [8388608, '8M'], [268435456, '256M'], [8589934592, '8G']].forEach(([xv, lbl]) => {
        const xx = X(xv);
        el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, xx, py + ph + 16, lbl, { anchor: 'middle', mono: true });
      });
      const yStep = yMax > 400 ? 200 : (yMax > 100 ? 50 : (yMax > 30 ? 10 : (yMax > 8 ? 5 : 1)));
      for (let yv = 0; yv <= yMax; yv += yStep) {
        const yy = Y(yv);
        el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, px - 8, yy + 4, String(yv), { anchor: 'end', mono: true });
      }
      el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      svgText(gAxes, px + pw / 2, py + ph + 38, 'Message size S (bytes, log scale)', { anchor: 'middle', color: K.fg, size: 12 });
      const yl = svgText(gAxes, 18, py + ph / 2, 'Effective BW (GB/s)', { anchor: 'middle', color: K.fg, size: 12 });
      yl.setAttribute('transform', `rotate(-90 18 ${py + ph / 2})`);

      const gCurves = el('g', { 'clip-path': 'url(#lk-clip)' }, svg);
      // Compare all links softly behind selected link
      D.links.forEach((other, i) => {
        if (i === linkIdx) return;
        const pts = [];
        for (let k = 0; k <= 60; k++) {
          const sv = Math.pow(10, x0 + (x1 - x0) * k / 60);
          const obw = other.bw_gbs;
          if (obw > yMax * 2.5) continue;
          const b = (sv / (other.alpha_us * 1e-6 + sv / (obw * 1e9))) / 1e9;
          pts.push(`${X(sv).toFixed(1)},${Y(Math.min(yMax, b)).toFixed(1)}`);
        }
        if (pts.length) {
          el('polyline', { points: pts.join(' '), fill: 'none', stroke: other.color, opacity: 0.28, 'stroke-width': 1.4 }, gCurves);
        }
      });
      const selPts = [];
      for (let k = 0; k <= 80; k++) {
        const sv = Math.pow(10, x0 + (x1 - x0) * k / 80);
        const b = (sv / (alphaS + sv / (bwEff * 1e9))) / 1e9;
        selPts.push(`${X(sv).toFixed(1)},${Y(b).toFixed(1)}`);
      }
      el('line', { x1: px, y1: Y(bwEff), x2: px + pw, y2: Y(bwEff), stroke: lk.color, 'stroke-dasharray': '5 4', opacity: 0.65 }, gCurves);
      el('polyline', { points: selPts.join(' '), fill: 'none', stroke: lk.color, 'stroke-width': 2.8 }, gCurves);
      el('line', { x1: X(S), y1: py + ph, x2: X(S), y2: Y(bwAchieved), stroke: K.hi, 'stroke-width': 1.2, 'stroke-dasharray': '3 3' }, gCurves);

      const gDots = el('g', {}, svg);
      if (sHalf >= 8 && sHalf <= Math.pow(2, 33)) {
        el('circle', { cx: X(sHalf), cy: Y(bwEff * 0.5), r: 5, fill: K.cand, stroke: K.bg, 'stroke-width': 1.3 }, gDots);
      }
      el('circle', { cx: X(S), cy: Y(bwAchieved), r: 6, fill: K.hi, stroke: K.bg, 'stroke-width': 1.4 }, gDots);

      const gBg = el('g', {}, svg);
      const gFg = el('g', {}, svg);
      if (sHalf >= 8 && sHalf <= Math.pow(2, 33)) {
        const hX = X(sHalf) > px + pw - 95 ? X(sHalf) - 62 : X(sHalf) + 62;
        pillText(gBg, gFg, hX, Y(bwEff * 0.5) + 18, `50%: ${fmtBinBytes(sHalf)}`, K.cand, { size: 10.2, mono: true });
      }
      svgText(gFg, px + 10, py + 16, `${lk.label}: peak ${bwEff.toFixed(2)} GB/s, α = ${lk.alpha_us} μs`, { color: lk.color, size: 11 });

      const regime = pctLat >= 50 ? 'latency-bound' : 'bandwidth-bound';
      readout.innerHTML =
        `<div class="big" style="color:${lk.color}">${bwAchieved.toFixed(2)} GB/s</div>` +
        `<dl>` +
        `<dt>Regime</dt><dd style="color:${pctLat >= 50 ? K.spike : K.ok}">${regime}</dd>` +
        `<dt>Message size S</dt><dd>${fmtBinBytes(S)}</dd>` +
        `<dt>Transfer time</dt><dd>${tS < 1e-3 ? (tS * 1e6).toFixed(2) + ' μs' : (tS * 1e3).toFixed(3) + ' ms'}</dd>` +
        `<dt>Latency share α/T</dt><dd>${pctLat.toFixed(1)}%</dd>` +
        `<dt>50% crossover S*</dt><dd style="color:${K.cand}">${fmtBinBytes(sHalf)}</dd>` +
        `<dt>Effective cap</dt><dd>${bwEff.toFixed(2)} GB/s</dd>` +
        `</dl>` +
        `<p>${lk.note}.</p>`;
    }

    function renderAr() {
      const fb = D.fabrics[fabIdx];
      const N = Math.pow(2, nExp);
      const S = Math.pow(2, arExp);
      const alphaS = fb.alpha_us * 1e-6;
      slN.out.textContent = String(N);
      slArS.out.textContent = fmtBinBytes(S);

      const mr = allreduceModel(S, N, alphaS, fb.bw_gbs, 'ring');
      const mt = allreduceModel(S, N, alphaS, fb.bw_gbs, 'tree');
      const stepsTree = Math.ceil(Math.log2(N));
      const hasCross = N > 2 && (N - 1 - stepsTree) > 0;
      const sCross = hasCross ? N * (N - 1 - stepsTree) * alphaS * (fb.bw_gbs * 1e9) : Infinity;

      svg.innerHTML = '';
      const defs = el('defs', {}, svg);
      const clip = el('clipPath', { id: 'ar-clip' }, defs);
      const px = 64, py = 28, pw = 514, ph = 266;
      el('rect', { x: px, y: py, width: pw, height: ph }, clip);

      const x0 = Math.log10(1024), x1 = Math.log10(Math.pow(2, 32));
      const X = v => px + (Math.log10(v) - x0) / (x1 - x0) * pw;
      const yMaxBw = fb.bw_gbs * 1.12;
      const tMinLog = Math.log10(Math.max(1e-5, alphaS * 1.5));
      const tMaxLog = Math.log10(Math.max(0.01, (2.2 * Math.pow(2, 32)) / (fb.bw_gbs * 1e9)));
      const Y = v => showLat
        ? py + ph - (Math.log10(Math.max(Math.pow(10, tMinLog), v)) - tMinLog) / (tMaxLog - tMinLog) * ph
        : py + ph - (v / yMaxBw) * ph;

      const gAxes = el('g', {}, svg);
      [[1024, '1K'], [65536, '64K'], [1048576, '1M'], [16777216, '16M'], [268435456, '256M'], [4294967296, '4G']].forEach(([xv, lbl]) => {
        const xx = X(xv);
        el('line', { x1: xx, y1: py, x2: xx, y2: py + ph, stroke: K.grid, 'stroke-width': 1 }, gAxes);
        svgText(gAxes, xx, py + ph + 16, lbl, { anchor: 'middle', mono: true });
      });
      if (showLat) {
        [1e-4, 1e-3, 1e-2, 1e-1, 1].forEach(tv => {
          if (Math.log10(tv) < tMinLog || Math.log10(tv) > tMaxLog) return;
          const yy = Y(tv);
          el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: K.grid, 'stroke-width': 1 }, gAxes);
          svgText(gAxes, px - 8, yy + 4, tv < 1e-3 ? `${(tv * 1e6).toFixed(0)}μ` : `${(tv * 1e3).toFixed(tv < 0.01 ? 1 : 0)}m`, { anchor: 'end', mono: true });
        });
      } else {
        const step = fb.bw_gbs > 100 ? 100 : 10;
        for (let yv = 0; yv <= yMaxBw; yv += step) {
          const yy = Y(yv);
          el('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: K.grid, 'stroke-width': 1 }, gAxes);
          svgText(gAxes, px - 8, yy + 4, String(yv), { anchor: 'end', mono: true });
        }
      }
      el('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      el('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: K.muted, 'stroke-width': 1.3 }, gAxes);
      svgText(gAxes, px + pw / 2, py + ph + 38, 'Tensor size S (bytes, log scale)', { anchor: 'middle', color: K.fg, size: 12 });
      const yl = svgText(gAxes, 18, py + ph / 2, showLat ? 'Collective time (log)' : 'NCCL Bus BW (GB/s)', { anchor: 'middle', color: K.fg, size: 12 });
      yl.setAttribute('transform', `rotate(-90 18 ${py + ph / 2})`);

      const gCurves = el('g', { 'clip-path': 'url(#ar-clip)' }, svg);
      const rPts = [], tPts = [];
      for (let k = 0; k <= 80; k++) {
        const sv = Math.pow(10, x0 + (x1 - x0) * k / 80);
        const rr = allreduceModel(sv, N, alphaS, fb.bw_gbs, 'ring');
        const tt = allreduceModel(sv, N, alphaS, fb.bw_gbs, 'tree');
        rPts.push(`${X(sv).toFixed(1)},${Y(showLat ? rr.timeUs * 1e-6 : rr.busbw).toFixed(1)}`);
        tPts.push(`${X(sv).toFixed(1)},${Y(showLat ? tt.timeUs * 1e-6 : tt.busbw).toFixed(1)}`);
      }
      el('polyline', { points: rPts.join(' '), fill: 'none', stroke: K.loss, 'stroke-width': 2.6 }, gCurves);
      el('polyline', { points: tPts.join(' '), fill: 'none', stroke: K.lr, 'stroke-width': 2.4, 'stroke-dasharray': '6 4' }, gCurves);
      if (hasCross && sCross >= 1024 && sCross <= Math.pow(2, 32)) {
        el('line', { x1: X(sCross), y1: py, x2: X(sCross), y2: py + ph, stroke: K.hi, 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }, gCurves);
      }

      const gDots = el('g', {}, svg);
      el('circle', { cx: X(S), cy: Y(showLat ? mr.timeUs * 1e-6 : mr.busbw), r: 5.5, fill: K.loss, stroke: K.bg, 'stroke-width': 1.3 }, gDots);
      el('circle', { cx: X(S), cy: Y(showLat ? mt.timeUs * 1e-6 : mt.busbw), r: 5.5, fill: K.lr, stroke: K.bg, 'stroke-width': 1.3 }, gDots);

      const gBg = el('g', {}, svg);
      const gFg = el('g', {}, svg);
      svgText(gFg, px + 10, py + 16, `Ring: 2(N−1)α + 2(N−1)/N · S/B (N=${N})`, { color: K.loss, size: 10.6 });
      svgText(gFg, px + 10, py + 31, N === 2 ? 'Tree: 2α + 1 · S/B (direct 2-GPU pair)' : 'Tree: 2 log₂(N)α + 2 · S/B (ideal upper bound)', { color: K.lr, size: 10.6 });
      if (hasCross && sCross >= 1024 && sCross <= Math.pow(2, 32)) {
        const cx = X(sCross) > px + pw - 95 ? X(sCross) - 62 : X(sCross) + 62;
        pillText(gBg, gFg, cx, py + 54, `Cross: ${fmtBinBytes(sCross)}`, K.hi, { size: 10.2, mono: true });
      }

      const tied = Math.abs(mr.timeUs - mt.timeUs) < 1e-6;
      const winner = tied ? 'Tie (Ring = Tree)' : (mr.timeUs < mt.timeUs ? 'Ring wins' : 'Tree wins');
      const winCol = tied ? K.cand : (mr.timeUs < mt.timeUs ? K.loss : K.lr);
      readout.innerHTML =
        `<div class="big" style="color:${winCol}">${winner}</div>` +
        `<dl>` +
        `<dt>Ring time / algo-BW</dt><dd>${(mr.timeUs / 1e3).toFixed(3)} ms / ${mr.algbw.toFixed(2)} GB/s</dd>` +
        `<dt>Ring bus-BW</dt><dd style="color:${K.loss}">${mr.busbw.toFixed(2)} GB/s</dd>` +
        `<dt>Tree time / algo-BW</dt><dd>${(mt.timeUs / 1e3).toFixed(3)} ms / ${mt.algbw.toFixed(2)} GB/s</dd>` +
        `<dt>Tree bus-BW</dt><dd style="color:${K.lr}">${mt.busbw.toFixed(2)} GB/s</dd>` +
        `<dt>Factor 2(N−1)/N</dt><dd>${mr.factor.toFixed(4)}</dd>` +
        `<dt>Crossover S<sub>cross</sub></dt><dd style="color:${K.hi}">${hasCross ? fmtBinBytes(sCross) : 'none (N=2)'}</dd>` +
        `</dl>` +
        `<p>Idealized α-β model on ${fb.label} (${fb.bw_gbs} GB/s uni, α = ${fb.alpha_us} μs). Real NCCL switches dynamically between Tree and Ring and adds NVLS in-switch reduction inside H100 nodes.</p>`;
    }

    function render() {
      if (tab === 0) renderLink();
      else renderAr();
    }
    render();
  }

  buildRooflineWidget();
  buildInterconnectWidget();
})();
