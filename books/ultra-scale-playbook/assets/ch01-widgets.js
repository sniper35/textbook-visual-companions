/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 1 interactive widgets.
 * Widget 1 (#w-mem-budget): Single-GPU Transformer Memory Budget & H100 80 GiB OOM Explorer.
 * Widget 2 (#w-grad-acc-lab): Gradient Accumulation and HFU/MFU Recomputation Trade-Off Lab.
 * Load after assets/ch01-data.js.
 */
(function () {
  'use strict';
  const GIB = 1024 ** 3;
  const GB = 1e9;
  const H100_GIB = 80.0;
  const CUDA_CTX_GIB = 1.5;

  const COL = {
    param: '#58C4DD',
    grad: '#FF862F',
    opt: '#CAA3E8',
    act: '#5CD0B3',
    quad: '#F0AC5F',
    ok: '#83C167',
    oom: '#FC6255',
    hi: '#F4D345',
    muted: '#a39f91',
    dim: '#6d6b63',
    line: '#272b36',
    bg: '#0b0d12',
    fg: '#ece8dd',
  };

  function el(tag, attrs, html) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') node.className = v;
        else if (k === 'text') node.textContent = v;
        else node.setAttribute(k, String(v));
      }
    }
    if (html != null) node.innerHTML = html;
    return node;
  }

  function fmtGiB(v) {
    if (v >= 1000) return `${v.toFixed(0)} GiB`;
    if (v >= 100) return `${v.toFixed(1)} GiB`;
    return `${v.toFixed(2)} GiB`;
  }

  function fmtGB(v) {
    if (v >= 1000) return `${v.toFixed(0)} GB`;
    if (v >= 100) return `${v.toFixed(1)} GB`;
    return `${v.toFixed(2)} GB`;
  }

  // Pure analytical memory model (exposed for deterministic Node verification)
  const PRESETS = {
    llama1b: { label: 'Llama-3.2-1B', N: 1.24e9, L: 16, h: 2048, a: 32 },
    oom45b:  { label: '4.5B (Step-2 OOM)', N: 4.50e9, L: 32, h: 3072, a: 24 },
    llama8b: { label: 'Llama-3.1-8B', N: 8.03e9, L: 32, h: 4096, a: 32 },
    llama70b:{ label: 'Llama-3.1-70B', N: 70.55e9, L: 80, h: 8192, a: 64 },
    gpt3:    { label: 'GPT-3-175B', N: 175.0e9, L: 96, h: 12288, a: 96 },
  };

  function computeMemoryBudget(presetKey, seq, mbs, prec, recomp) {
    const m = PRESETS[presetKey] || PRESETS.llama1b;
    const N = m.N;
    let wBytes = 0, gBytes = 0, optBytes = 8 * N;
    const isFp32 = prec === 'fp32';
    if (isFp32) {
      wBytes = 4 * N; gBytes = 4 * N;
    } else if (prec === 'bf16_20') {
      wBytes = 6 * N; gBytes = 6 * N;
    } else {
      wBytes = 6 * N; gBytes = 2 * N;
    }
    // Float activations double in FP32 while 1-byte dropout masks stay 1 byte:
    // BF16: 34 = 16*2 + 2 masks -> FP32: 16*4 + 2 = 66; attn 5 = 2*2 + 1 -> 9; ckpt 2 -> 4.
    const linCoeff = isFp32 ? 66 : 34;
    const quadCoeff = isFp32 ? 9 : 5;
    const ckptCoeff = isFp32 ? 4 : 2;

    const linFullBytes = m.L * seq * mbs * m.h * linCoeff;
    const quadFullBytes = m.L * seq * mbs * quadCoeff * m.a * seq;
    let linBytes = linFullBytes, quadBytes = quadFullBytes;
    if (recomp === 'selective') {
      quadBytes = 0;
    } else if (recomp === 'full') {
      linBytes = m.L * seq * mbs * m.h * ckptCoeff;
      quadBytes = 0;
    }
    const actNoneGiB = (linFullBytes + quadFullBytes) / GIB;
    const actLinGiB = linBytes / GIB;
    const actQuadGiB = quadBytes / GIB;
    const actTotalGiB = actLinGiB + actQuadGiB;

    const wGiB = wBytes / GIB;
    const gGiB = gBytes / GIB;
    const optGiB = optBytes / GIB;
    const staticGiB = wGiB + gGiB + optGiB;

    const step1PeakGiB = wGiB + gGiB + CUDA_CTX_GIB + actTotalGiB;
    const step2PeakGiB = staticGiB + CUDA_CTX_GIB + actTotalGiB;
    const step2PeakGB = (wBytes + gBytes + optBytes + linBytes + quadBytes) / GB + CUDA_CTX_GIB * (GIB / GB);

    const sStar = (linCoeff * m.h) / (quadCoeff * m.a);
    const actSavePct = actNoneGiB > 0 ? Math.max(0, (1 - actTotalGiB / actNoneGiB) * 100) : 0;
    const minGpusStatic = Math.max(1, Math.ceil(staticGiB / (H100_GIB - CUDA_CTX_GIB)));

    return {
      model: m, seq, mbs, prec, recomp,
      linCoeff, quadCoeff, ckptCoeff,
      wGiB, gGiB, optGiB, staticGiB,
      actLinGiB, actQuadGiB, actTotalGiB, actNoneGiB, actSavePct,
      step1PeakGiB, step2PeakGiB, step2PeakGB,
      sStar, minGpusStatic,
      step1Fits: step1PeakGiB <= H100_GIB,
      step2Fits: step2PeakGiB <= H100_GIB,
    };
  }

  function computeGradAccLab(presetKey, gbs, mbsReq, seq, recomp) {
    const m = PRESETS[presetKey] || PRESETS.llama1b;
    const mbs = Math.min(mbsReq, gbs);
    const gradAcc = Math.max(1, Math.round(gbs / mbs));
    const effGbs = mbs * gradAcc;
    const bstTokens = effGbs * seq;

    // Selective: one more forward of the attention products, 4bs²h over 72bsh² + 12bs²h.
    const rMap = { none: 0.0, selective: 4 * seq / (72 * m.h + 12 * seq), full: 1 / 3 };
    const r = rMap[recomp] ?? 0.0;

    // Peak activation memory for full batch (no GA) vs micro-batch (with GA)
    const memFullBatch = computeMemoryBudget(presetKey, seq, effGbs, 'bf16_16', recomp);
    const memMicro = computeMemoryBudget(presetKey, seq, mbs, 'bf16_16', recomp);

    // Analytical H100 989 TFLOPS step-time model (for relative comparison; disclosed as analytical model)
    const peakTflops = 989.0;
    const modelFlopsPerStep = 6 * m.N * bstTokens;
    // Base compute efficiency improves slightly with larger mbs (better GEMM occupancy)
    const occFactor = Math.min(0.56, 0.36 + 0.045 * Math.log2(Math.max(1, mbs)));
    // HBM attention penalty when not using selective/FlashAttention at long sequences
    const hbmPenalty = recomp === 'none' ? (1 + 0.22 * (seq / 4096)) : (recomp === 'selective' ? 1.03 : 1.08);
    const baseComputeSec = (modelFlopsPerStep * (1 + r) / (peakTflops * 1e12)) / occFactor;
    // Small per-micro-batch kernel launch + optimizer overhead
    const stepSec = baseComputeSec * hbmPenalty + gradAcc * 0.002 + 0.012;

    const mfuPct = ((modelFlopsPerStep / stepSec) / (peakTflops * 1e12)) * 100;
    const hfuPct = mfuPct * (1 + r);
    const tokPerSec = bstTokens / stepSec;

    return {
      model: m, gbs: effGbs, mbs, gradAcc, seq, bstTokens, recomp, r,
      actFullGiB: memFullBatch.actTotalGiB,
      actMicroGiB: memMicro.actTotalGiB,
      step2PeakGiB: memMicro.step2PeakGiB,
      fitsH100: memMicro.step2PeakGiB <= H100_GIB,
      stepSec, mfuPct, hfuPct, tokPerSec,
      lossScaleStr: `1 / ${gradAcc}`,
    };
  }

  // Expose pure calculators for automated Node testing
  window.CH01_CALC = { PRESETS, computeMemoryBudget, computeGradAccLab };

  // =========================================================================
  // WIDGET 1: Single-GPU Transformer Memory Budget & H100 80 GiB OOM Explorer
  // =========================================================================
  const recompLeft = mode => ({ none: 'Selective or Full recomputation', selective: 'Full recomputation', full: '' }[mode]);

  function mountMemoryBudget() {
    const fig = document.getElementById('w-mem-budget');
    if (!fig) return;

    const SEQ_VALS = [512, 1024, 2048, 4096, 8192, 16384];
    const MBS_VALS = [1, 2, 4, 8, 16];
    const state = { preset: 'oom45b', seqIdx: 2, mbsIdx: 1, prec: 'bf16_16', recomp: 'none' };

    const row1 = el('div', { class: 'row' });
    const presetSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Model preset' });
    const presetBtns = {};
    for (const [key, cfg] of Object.entries(PRESETS)) {
      const b = el('button', { type: 'button', id: `w1-preset-${key}`, 'aria-pressed': key === state.preset ? 'true' : 'false', text: cfg.label });
      b.addEventListener('click', () => {
        state.preset = key;
        if (key === 'oom45b') { state.seqIdx = 2; state.mbsIdx = 1; state.prec = 'bf16_16'; state.recomp = 'none'; }
        else if (key === 'llama1b') { state.seqIdx = 3; state.mbsIdx = 1; state.prec = 'bf16_16'; state.recomp = 'none'; }
        else if (key === 'llama8b') { state.seqIdx = 4; state.mbsIdx = 0; state.prec = 'bf16_16'; state.recomp = 'none'; }
        syncControls();
        render();
      });
      presetBtns[key] = b;
      presetSeg.appendChild(b);
    }
    row1.appendChild(presetSeg);

    const row2 = el('div', { class: 'row', style: 'margin-top:10px' });
    const seqIn = el('input', { type: 'range', id: 'w1-seq', min: 0, max: SEQ_VALS.length - 1, step: 1, value: state.seqIdx });
    const seqOut = el('output', { id: 'w1-seq-out', text: String(SEQ_VALS[state.seqIdx]) });
    const seqLbl = el('label', { for: 'w1-seq' });
    seqLbl.append('Seq length ', seqIn, seqOut);

    const mbsIn = el('input', { type: 'range', id: 'w1-mbs', min: 0, max: MBS_VALS.length - 1, step: 1, value: state.mbsIdx });
    const mbsOut = el('output', { id: 'w1-mbs-out', text: String(MBS_VALS[state.mbsIdx]) });
    const mbsLbl = el('label', { for: 'w1-mbs' });
    mbsLbl.append('Micro-batch ', mbsIn, mbsOut);

    const precSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Precision mode' });
    const precBtns = {};
    [['bf16_16', 'BF16 (16N)'], ['bf16_20', 'BF16+FP32g (20N)'], ['fp32', 'FP32 (16N)']].forEach(([k, lbl]) => {
      const b = el('button', { type: 'button', id: `w1-prec-${k}`, 'aria-pressed': k === state.prec ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.prec = k; syncControls(); render(); });
      precBtns[k] = b;
      precSeg.appendChild(b);
    });

    const recSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Recomputation mode' });
    const recBtns = {};
    [['none', 'No recomp'], ['selective', 'Selective'], ['full', 'Full ckpt']].forEach(([k, lbl]) => {
      const b = el('button', { type: 'button', id: `w1-rec-${k}`, 'aria-pressed': k === state.recomp ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.recomp = k; syncControls(); render(); });
      recBtns[k] = b;
      recSeg.appendChild(b);
    });

    row2.append(seqLbl, mbsLbl, precSeg, recSeg);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('viewBox', '0 0 560 320');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Stacked GPU memory breakdown bar chart');
    scroll.appendChild(svg);

    const readout = el('div', { class: 'readout' });
    split.append(scroll, readout);
    fig.append(row1, row2, split);

    seqIn.addEventListener('input', () => { state.seqIdx = Number(seqIn.value); syncControls(); render(); });
    mbsIn.addEventListener('input', () => { state.mbsIdx = Number(mbsIn.value); syncControls(); render(); });

    function syncControls() {
      seqIn.value = String(state.seqIdx);
      seqOut.textContent = String(SEQ_VALS[state.seqIdx]);
      mbsIn.value = String(state.mbsIdx);
      mbsOut.textContent = String(MBS_VALS[state.mbsIdx]);
      for (const [k, b] of Object.entries(presetBtns)) b.setAttribute('aria-pressed', k === state.preset ? 'true' : 'false');
      for (const [k, b] of Object.entries(precBtns)) b.setAttribute('aria-pressed', k === state.prec ? 'true' : 'false');
      for (const [k, b] of Object.entries(recBtns)) b.setAttribute('aria-pressed', k === state.recomp ? 'true' : 'false');
    }

    function render() {
      const seq = SEQ_VALS[state.seqIdx];
      const mbs = MBS_VALS[state.mbsIdx];
      const d = computeMemoryBudget(state.preset, seq, mbs, state.prec, state.recomp);

      const maxVal = Math.max(100, d.step2PeakGiB * 1.16);
      const yTop = 36, yBot = 258, h = yBot - yTop;
      const Y = v => yBot - Math.min(1, v / maxVal) * h;

      // Grid ticks
      const rawStep = maxVal / 4;
      const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
      const tickStep = Math.ceil(rawStep / mag) * mag;
      let gridSvg = '';
      for (let v = 0; v <= maxVal * 1.01; v += tickStep) {
        const yy = Y(v);
        gridSvg += `<line x1="60" y1="${yy.toFixed(1)}" x2="318" y2="${yy.toFixed(1)}" stroke="#1d2029" stroke-width="1"/>`;
        gridSvg += `<text x="53" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="${COL.dim}" font-family="var(--mono)" font-size="10.5">${Math.round(v)}</text>`;
      }

      // Draw stacked bar helper
      function drawStack(cx, bw, segs, label, sub, peak, isOom) {
        let acc = 0;
        let out = '';
        segs.forEach(sg => {
          if (sg.val <= 0.001) return;
          const y1 = Y(acc + sg.val), y2 = Y(acc), sh = Math.max(0, y2 - y1);
          out += `<rect x="${cx}" y="${y1.toFixed(1)}" width="${bw}" height="${sh.toFixed(1)}" fill="${sg.col}" fill-opacity="0.82" stroke="${COL.bg}" stroke-width="1"/>`;
          acc += sg.val;
        });
        let topY = Math.max(16, Y(peak) - 8);
        // A total just under the limit would be struck by the 80 GiB line: print it above the line.
        const yLim = Y(H100_GIB);
        if (yLim > topY - 13 && yLim < topY + 5) topY = yLim - 6;
        out += `<text x="${cx + bw / 2}" y="${topY.toFixed(1)}" text-anchor="middle" fill="${isOom ? COL.oom : COL.fg}" font-family="var(--mono)" font-size="11.5" font-weight="600">${fmtGiB(peak)}</text>`;
        out += `<text x="${cx + bw / 2}" y="${yBot + 18}" text-anchor="middle" fill="${COL.fg}" font-size="11.5" font-weight="600">${label}</text>`;
        out += `<text x="${cx + bw / 2}" y="${yBot + 33}" text-anchor="middle" fill="${COL.muted}" font-size="10.5">${sub}</text>`;
        return out;
      }

      const bar1 = drawStack(74, 62, [
        { val: CUDA_CTX_GIB, col: '#4a5060' },
        { val: d.wGiB, col: COL.param },
        { val: d.gGiB, col: COL.grad },
        { val: d.actLinGiB, col: COL.act },
        { val: d.actQuadGiB, col: COL.quad },
      ], 'Step 1 peak', 'no m, v', d.step1PeakGiB, !d.step1Fits);

      const bar2 = drawStack(156, 62, [
        { val: CUDA_CTX_GIB, col: '#4a5060' },
        { val: d.wGiB, col: COL.param },
        { val: d.gGiB, col: COL.grad },
        { val: d.optGiB, col: COL.opt },
        { val: d.actLinGiB, col: COL.act },
        { val: d.actQuadGiB, col: COL.quad },
      ], 'Step 2+ peak', 'with m, v', d.step2PeakGiB, !d.step2Fits);

      // 80 GiB H100 HBM limit line: label sits in open right margin (x=228..318), clear of both bars
      const yCap = Y(H100_GIB);
      const capLabelY = Math.max(16, Math.min(yBot - 8, yCap - 6));
      const capSvg = `
        <line x1="60" y1="${yCap.toFixed(1)}" x2="318" y2="${yCap.toFixed(1)}" stroke="${COL.oom}" stroke-width="2" stroke-dasharray="6,4"/>
        <rect x="228" y="${(capLabelY - 12).toFixed(1)}" width="90" height="16" rx="3" fill="${COL.bg}" fill-opacity="0.92"/>
        <text x="315" y="${capLabelY.toFixed(1)}" text-anchor="end" fill="${COL.oom}" font-size="10.5" font-weight="600">80 GiB H100</text>`;

      // Right side: Activation decomposition bar (Linear vs Quadratic) + legend
      const actDenom = Math.max(0.01, d.actNoneGiB);
      const linW = (d.actLinGiB / actDenom) * 196;
      const quadW = (d.actQuadGiB / actDenom) * 196;
      const savedW = Math.max(0, 196 - linW - quadW);

      const linLabel = d.recomp === 'full' ? `Ckpt acts (${d.ckptCoeff}sbh)` : `Linear acts (${d.linCoeff}sbh)`;
      const legendItems = [
        ['Weights + master', COL.param, fmtGiB(d.wGiB)],
        ['Gradients', COL.grad, fmtGiB(d.gGiB)],
        ['AdamW (m, v)', COL.opt, fmtGiB(d.optGiB)],
        [linLabel, COL.act, fmtGiB(d.actLinGiB)],
        [`Quad attn (${d.quadCoeff}as²b)`, COL.quad, fmtGiB(d.actQuadGiB)],
      ];
      let legSvg = '';
      legendItems.forEach((it, idx) => {
        const ly = 60 + idx * 23;
        legSvg += `<rect x="346" y="${ly - 9}" width="11" height="11" rx="2" fill="${it[1]}"/>`;
        legSvg += `<text x="364" y="${ly}" fill="${COL.fg}" font-size="11">${it[0]}</text>`;
        legSvg += `<text x="546" y="${ly}" text-anchor="end" fill="${it[1]}" font-family="var(--mono)" font-size="11">${it[2]}</text>`;
      });

      const saveStr = d.recomp === 'none' || d.actSavePct <= 0.05 ? 'baseline' : `-${d.actSavePct.toFixed(1)}%`;
      const actBoxSvg = `
        <rect x="336" y="24" width="218" height="270" rx="7" fill="#0e1118" stroke="${COL.line}"/>
        <text x="445" y="40" text-anchor="middle" fill="${COL.muted}" font-size="11" font-weight="600">Step 2+ breakdown (GiB)</text>
        ${legSvg}
        <line x1="346" y1="176" x2="544" y2="176" stroke="${COL.line}"/>
        <text x="346" y="196" fill="${COL.muted}" font-size="11">Act saving vs none:</text>
        <text x="544" y="196" text-anchor="end" fill="${d.actSavePct > 0.05 ? COL.ok : COL.muted}" font-family="var(--mono)" font-size="11.5" font-weight="600">${saveStr}</text>
        <rect x="346" y="206" width="196" height="18" rx="3" fill="#171b25" stroke="${COL.line}"/>
        <rect x="346" y="206" width="${linW.toFixed(1)}" height="18" fill="${COL.act}"/>
        <rect x="${(346 + linW).toFixed(1)}" y="206" width="${quadW.toFixed(1)}" height="18" fill="${COL.quad}"/>
        ${savedW > 2 ? `<rect x="${(346 + linW + quadW).toFixed(1)}" y="206" width="${savedW.toFixed(1)}" height="18" fill="${COL.ok}" fill-opacity="0.2" stroke="${COL.ok}" stroke-dasharray="3,2"/>` : ''}
        <text x="346" y="244" fill="${COL.muted}" font-size="10.5">Crossover s<tspan dy="-3" font-size="8.5">*</tspan><tspan dy="3"> = ${d.linCoeff}h / (${d.quadCoeff}a)</tspan></text>
        <text x="544" y="244" text-anchor="end" fill="${COL.hi}" font-family="var(--mono)" font-size="11">${d.sStar.toFixed(0)} tok</text>
        <text x="346" y="264" fill="${COL.muted}" font-size="10.5">Current seq / s<tspan dy="-3" font-size="8.5">*</tspan><tspan dy="3"> ratio</tspan></text>
        <text x="544" y="264" text-anchor="end" fill="${seq > d.sStar ? COL.quad : COL.act}" font-family="var(--mono)" font-size="11">${(seq / d.sStar).toFixed(2)}x</text>
        <text x="346" y="284" fill="${COL.muted}" font-size="10.5">CUDA ctx reserve</text>
        <text x="544" y="284" text-anchor="end" fill="${COL.dim}" font-family="var(--mono)" font-size="11">${CUDA_CTX_GIB.toFixed(1)} GiB</text>`;

      svg.innerHTML = `
        <rect x="0" y="0" width="560" height="320" rx="7" fill="${COL.bg}"/>
        ${gridSvg}
        <line x1="60" y1="${yBot}" x2="318" y2="${yBot}" stroke="${COL.dim}" stroke-width="1.3"/>
        <line x1="60" y1="${yTop}" x2="60" y2="${yBot}" stroke="${COL.dim}" stroke-width="1.3"/>
        <text x="16" y="${(yTop + yBot) / 2}" transform="rotate(-90 16 ${(yTop + yBot) / 2})" text-anchor="middle" fill="${COL.muted}" font-size="11">Memory per GPU (GiB)</text>
        ${bar1}${bar2}${capSvg}${actBoxSvg}`;

      // Readout text
      let statusHtml = '';
      if (d.step2Fits) {
        statusHtml = `<span style="color:${COL.ok}">Fits on 1 H100 (${(H100_GIB - d.step2PeakGiB).toFixed(1)} GiB headroom)</span>`;
      } else if (d.step1Fits) {
        statusHtml = `<span style="color:${COL.hi}">Step-2 OOM trap: passes Step 1, overflows Step 2 by ${(d.step2PeakGiB - H100_GIB).toFixed(1)} GiB</span>`;
      } else {
        statusHtml = `<span style="color:${COL.oom}">OOM on 1 H100 (+${(d.step2PeakGiB - H100_GIB).toFixed(1)} GiB over 80 GiB)</span>`;
      }

      // Only the switches that are still open to the reader in this state.
      const recompWays = recompLeft(d.recomp);
      const ways = [recompWays, mbs > 1 ? 'a smaller mbs with gradient accumulation' : '', seq > SEQ_VALS[0] ? 'a shorter sequence' : ''].filter(Boolean);
      const remedy = `Activations may fill at most ${fmtGiB(H100_GIB - CUDA_CTX_GIB - d.staticGiB)}: try ${ways.length > 1 ? `${ways.slice(0, -1).join(', ')} or ${ways[ways.length - 1]}` : ways[0]}.`;

      const advice = d.step2Fits
        ? `At seq = ${seq} and mbs = ${mbs}, ${d.model.label} fits within 80 GiB HBM on a single H100 GPU.`
        : d.staticGiB + CUDA_CTX_GIB > H100_GIB
          ? `${d.step1Fits ? `Step 1 passes at ${fmtGiB(d.step1PeakGiB)} only because m and v do not exist yet. ` : ''}Static states (${fmtGiB(d.staticGiB)}) and the CUDA context already exceed 80 GiB, so no recomputation mode or micro-batch size can fit ${d.model.label} on one GPU: at least ${d.minGpusStatic} GPUs with ZeRO/TP/PP sharding are required.`
          : d.step1Fits
            ? `Step 1 succeeds at ${fmtGiB(d.step1PeakGiB)}, then AdamW allocates ${fmtGiB(d.optGiB)} of FP32 momentum and variance at the first optimizer step, pushing Step 2 to ${fmtGiB(d.step2PeakGiB)}. ${remedy}`
            : `Activations (${fmtGiB(d.actTotalGiB)}) push Step 2 past 80 GiB. ${remedy}`;

      readout.innerHTML = `
        <div class="big">${fmtGiB(d.step2PeakGiB)} <span style="font-size:0.55em;color:${COL.muted}">(${fmtGB(d.step2PeakGB)})</span></div>
        <p>${statusHtml}</p>
        <dl>
          <dt>Static states</dt><dd>${fmtGiB(d.staticGiB)} (${d.prec === 'bf16_20' ? '20N' : '16N'})</dd>
          <dt>Step-1 peak</dt><dd>${fmtGiB(d.step1PeakGiB)} (before AdamW m, v)</dd>
          <dt>Activations</dt><dd>${fmtGiB(d.actTotalGiB)} (lin ${fmtGiB(d.actLinGiB)}, quad ${fmtGiB(d.actQuadGiB)})</dd>
          <dt>Tokens / micro-batch</dt><dd>${(seq * mbs).toLocaleString()} tok (seq=${seq}, mbs=${mbs})</dd>
          <dt>Static-only GPUs</dt><dd>≥ ${d.minGpusStatic} × 80 GiB GPU${d.minGpusStatic > 1 ? 's' : ''}</dd>
        </dl>
        <p>${advice}</p>`;
    }

    syncControls();
    render();
  }

  // =========================================================================
  // WIDGET 2: Gradient Accumulation & Recomputation Trade-Off Lab
  // =========================================================================
  function mountGradAccLab() {
    const fig = document.getElementById('w-grad-acc-lab');
    if (!fig) return;

    const GBS_VALS = [8, 16, 32, 64, 128, 256, 512, 1024];
    const MBS_VALS = [1, 2, 4, 8, 16];
    const SEQ_VALS = [1024, 2048, 4096, 8192];
    const state = { preset: 'llama1b', gbsIdx: 3, mbsIdx: 1, seqIdx: 2, recomp: 'selective' };

    const row1 = el('div', { class: 'row' });
    const modSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Model size' });
    const modBtns = {};
    [['llama1b', 'Llama-3.2-1B'], ['llama8b', 'Llama-3.1-8B']].forEach(([k, lbl]) => {
      const b = el('button', { type: 'button', id: `w2-mod-${k}`, 'aria-pressed': k === state.preset ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.preset = k; sync(); render(); });
      modBtns[k] = b;
      modSeg.appendChild(b);
    });

    const recSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Recomputation policy' });
    const recBtns = {};
    [['none', 'None (r=0%)'], ['selective', 'Selective (r grows with s/h)'], ['full', 'Full (r=33.3%)']].forEach(([k, lbl]) => {
      const b = el('button', { type: 'button', id: `w2-rec-${k}`, 'aria-pressed': k === state.recomp ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.recomp = k; sync(); render(); });
      recBtns[k] = b;
      recSeg.appendChild(b);
    });
    row1.append(modSeg, recSeg);

    const row2 = el('div', { class: 'row', style: 'margin-top:10px' });
    const gbsIn = el('input', { type: 'range', id: 'w2-gbs', min: 0, max: GBS_VALS.length - 1, step: 1, value: state.gbsIdx });
    const gbsOut = el('output', { id: 'w2-gbs-out', text: String(GBS_VALS[state.gbsIdx]) });
    const gbsLbl = el('label', { for: 'w2-gbs' });
    gbsLbl.append('Target GBS ', gbsIn, gbsOut);

    const mbsIn = el('input', { type: 'range', id: 'w2-mbs', min: 0, max: MBS_VALS.length - 1, step: 1, value: state.mbsIdx });
    const mbsOut = el('output', { id: 'w2-mbs-out', text: String(MBS_VALS[state.mbsIdx]) });
    const mbsLbl = el('label', { for: 'w2-mbs' });
    mbsLbl.append('Micro-batch mbs ', mbsIn, mbsOut);

    const seqIn = el('input', { type: 'range', id: 'w2-seq', min: 0, max: SEQ_VALS.length - 1, step: 1, value: state.seqIdx });
    const seqOut = el('output', { id: 'w2-seq-out', text: String(SEQ_VALS[state.seqIdx]) });
    const seqLbl = el('label', { for: 'w2-seq' });
    seqLbl.append('Seq ', seqIn, seqOut);

    row2.append(gbsLbl, mbsLbl, seqLbl);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('viewBox', '0 0 560 300');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Gradient accumulation timeline and HFU vs MFU comparison');
    scroll.appendChild(svg);

    const readout = el('div', { class: 'readout' });
    split.append(scroll, readout);
    fig.append(row1, row2, split);

    gbsIn.addEventListener('input', () => { state.gbsIdx = Number(gbsIn.value); sync(); render(); });
    mbsIn.addEventListener('input', () => { state.mbsIdx = Number(mbsIn.value); sync(); render(); });
    seqIn.addEventListener('input', () => { state.seqIdx = Number(seqIn.value); sync(); render(); });

    function sync() {
      const gbs = GBS_VALS[state.gbsIdx];
      const mbs = Math.min(MBS_VALS[state.mbsIdx], gbs);
      gbsOut.textContent = String(gbs);
      mbsOut.textContent = String(mbs);
      seqOut.textContent = String(SEQ_VALS[state.seqIdx]);
      for (const [k, b] of Object.entries(modBtns)) b.setAttribute('aria-pressed', k === state.preset ? 'true' : 'false');
      for (const [k, b] of Object.entries(recBtns)) b.setAttribute('aria-pressed', k === state.recomp ? 'true' : 'false');
    }

    function render() {
      const gbs = GBS_VALS[state.gbsIdx];
      const mbs = MBS_VALS[state.mbsIdx];
      const seq = SEQ_VALS[state.seqIdx];
      const d = computeGradAccLab(state.preset, gbs, mbs, seq, state.recomp);

      // Top timeline: show up to 8 micro-batches explicitly, or 6 + ellipsis + last if K > 8
      const shown = Math.min(d.gradAcc, 6);
      const collapsed = d.gradAcc > 6;
      const trackX = 24, trackY = 48, optW = 48, trackW = 512 - optW - 10;
      const slots = collapsed ? shown + 2 : shown;
      const slotW = (trackW - (slots - 1) * 6) / slots;

      let tlSvg = `<text x="24" y="34" fill="${COL.fg}" font-size="11.5" font-weight="600">1 optimizer step = ${d.gradAcc} sequential micro-batch${d.gradAcc > 1 ? 'es' : ''} (mbs=${d.mbs}) + 1 AdamW update</text>`;
      for (let i = 0; i < slots; i++) {
        const bx = trackX + i * (slotW + 6);
        if (collapsed && i === shown) {
          tlSvg += `<rect x="${bx.toFixed(1)}" y="${trackY}" width="${slotW.toFixed(1)}" height="36" rx="4" fill="#141822" stroke="${COL.dim}" stroke-dasharray="3,2"/>`;
          tlSvg += `<text x="${(bx + slotW / 2).toFixed(1)}" y="${trackY + 22}" text-anchor="middle" fill="${COL.muted}" font-family="var(--mono)" font-size="11">×${d.gradAcc - shown - 1}</text>`;
        } else {
          const idx = (collapsed && i === slots - 1) ? d.gradAcc : (i + 1);
          const half = (slotW - 2) / 2;
          tlSvg += `<rect x="${bx.toFixed(1)}" y="${trackY}" width="${half.toFixed(1)}" height="36" rx="3" fill="${COL.param}" fill-opacity="0.34" stroke="${COL.param}"/>`;
          tlSvg += `<rect x="${(bx + half + 2).toFixed(1)}" y="${trackY}" width="${half.toFixed(1)}" height="36" rx="3" fill="${COL.grad}" fill-opacity="0.34" stroke="${COL.grad}"/>`;
          if (slotW >= 42) {
            tlSvg += `<text x="${(bx + half / 2).toFixed(1)}" y="${trackY + 22}" text-anchor="middle" fill="${COL.fg}" font-family="var(--mono)" font-size="10">F${idx}</text>`;
            tlSvg += `<text x="${(bx + half + 2 + half / 2).toFixed(1)}" y="${trackY + 22}" text-anchor="middle" fill="${COL.fg}" font-family="var(--mono)" font-size="10">B${idx}</text>`;
          }
        }
      }
      const optX = trackX + trackW + 8;
      tlSvg += `<rect x="${optX}" y="${trackY}" width="${optW}" height="36" rx="4" fill="${COL.opt}" fill-opacity="0.36" stroke="${COL.opt}"/>`;
      tlSvg += `<text x="${optX + optW / 2}" y="${trackY + 22}" text-anchor="middle" fill="${COL.fg}" font-family="var(--mono)" font-size="11" font-weight="600">Opt</text>`;

      // Middle: Activation Memory Savings (No GA vs With GA) — track ends at x=392 so labels stay inside x<=550
      const actMax = Math.max(d.actFullGiB, 1);
      const barW = 264;
      const wFull = barW;
      const wMicro = Math.max(4, (d.actMicroGiB / actMax) * barW);
      const memSvg = `
        <text x="24" y="118" fill="${COL.fg}" font-size="11.5" font-weight="600">Peak activation memory: full batch (no GA) vs micro-batch (GA)</text>
        <text x="120" y="144" text-anchor="end" fill="${COL.muted}" font-size="11">No GA (mbs=${d.gbs})</text>
        <rect x="128" y="130" width="${wFull}" height="18" rx="3" fill="${COL.oom}" fill-opacity="0.45" stroke="${COL.oom}"/>
        <text x="${128 + wFull + 8}" y="144" fill="${COL.oom}" font-family="var(--mono)" font-size="11">${fmtGiB(d.actFullGiB)}</text>

        <text x="120" y="172" text-anchor="end" fill="${COL.fg}" font-size="11" font-weight="600">With GA (mbs=${d.mbs})</text>
        <rect x="128" y="158" width="${barW}" height="18" rx="3" fill="#141822"/>
        <rect x="128" y="158" width="${wMicro.toFixed(1)}" height="18" rx="3" fill="${COL.act}" fill-opacity="0.85" stroke="${COL.act}"/>
        <text x="${128 + barW + 8}" y="172" fill="${COL.act}" font-family="var(--mono)" font-size="11" font-weight="600">${fmtGiB(d.actMicroGiB)} (${d.gradAcc}x cut)</text>`;

      // Bottom: Analytical HFU vs MFU meters
      const uMax = 75;
      const uBarW = 264;
      const wHfu = Math.min(uBarW, (d.hfuPct / uMax) * uBarW);
      const wMfu = Math.min(uBarW, (d.mfuPct / uMax) * uBarW);
      const utilSvg = `
        <text x="24" y="212" fill="${COL.fg}" font-size="11.5" font-weight="600">Analytical H100 utilization (HFU = (1 + r) · MFU)</text>
        <text x="120" y="238" text-anchor="end" fill="${COL.quad}" font-size="11">HFU (incl. recomp)</text>
        <rect x="128" y="224" width="${uBarW}" height="18" rx="3" fill="#141822"/>
        <rect x="128" y="224" width="${wHfu.toFixed(1)}" height="18" rx="3" fill="${COL.quad}" fill-opacity="0.82"/>
        <text x="${128 + uBarW + 8}" y="238" fill="${COL.quad}" font-family="var(--mono)" font-size="11" font-weight="600">${d.hfuPct.toFixed(1)}%</text>

        <text x="120" y="266" text-anchor="end" fill="${COL.ok}" font-size="11">MFU (model 6NT)</text>
        <rect x="128" y="252" width="${uBarW}" height="18" rx="3" fill="#141822"/>
        <rect x="128" y="252" width="${wMfu.toFixed(1)}" height="18" rx="3" fill="${COL.ok}" fill-opacity="0.85"/>
        <text x="${128 + uBarW + 8}" y="266" fill="${COL.ok}" font-family="var(--mono)" font-size="11" font-weight="600">${d.mfuPct.toFixed(1)}%</text>
        <text x="24" y="290" fill="${COL.dim}" font-size="10">989 TFLOPS peak, assumed efficiency factors: directions only, not measured.</text>`;

      svg.innerHTML = `<rect x="0" y="0" width="560" height="300" rx="7" fill="${COL.bg}"/>${tlSvg}${memSvg}${utilSvg}`;

      const bstM = d.bstTokens / 1e6;
      const modeNote = d.recomp === 'full'
        ? `Full recomputation adds +33.3% FLOPs, inflating HFU (${d.hfuPct.toFixed(1)}%) well above MFU (${d.mfuPct.toFixed(1)}%).`
        : d.recomp === 'selective'
          ? `Selective recomputation keeps HFU (${d.hfuPct.toFixed(1)}%) and MFU (${d.mfuPct.toFixed(1)}%) within ${(d.r * 100).toFixed(1)}% of each other while dropping quadratic attention activations.`
          : `With no recomputation, HFU equals MFU (${d.mfuPct.toFixed(1)}%), but long sequences suffer HBM attention bandwidth stalls and high activation memory.`;

      readout.innerHTML = `
        <div class="big">grad_acc = ${d.gradAcc} <span style="font-size:0.52em;color:${COL.muted}">(${bstM.toFixed(2)}M tok/step)</span></div>
        <dl>
          <dt>Batch split</dt><dd>GBS ${d.gbs} = mbs ${d.mbs} × grad_acc ${d.gradAcc}</dd>
          <dt>Loss divisor</dt><dd>loss / ${d.gradAcc} (exact mean gradient)</dd>
          <dt>Act memory cut</dt><dd>${fmtGiB(d.actFullGiB)} → ${fmtGiB(d.actMicroGiB)} (${d.gradAcc}×)</dd>
          <dt>Step-2 GPU peak</dt><dd style="color:${d.fitsH100 ? COL.ok : COL.oom}">${fmtGiB(d.step2PeakGiB)} ${d.fitsH100 ? '(fits 80 GiB)' : '(needs multi-GPU)'}</dd>
          <dt>HFU / MFU</dt><dd>${d.hfuPct.toFixed(1)}% / ${d.mfuPct.toFixed(1)}% (r = ${(d.r * 100).toFixed(1)}%)</dd>
        </dl>
        <p>${modeNote} Running ${d.gradAcc} independent micro-batches serially slows each step; distributing them across GPUs is Data Parallelism (Chapter 2).</p>`;
    }

    sync();
    render();
  }

  if (typeof document !== 'undefined') {
    mountMemoryBudget();
    mountGradAccLab();
  }
})();
