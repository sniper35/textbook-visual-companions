/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 3 interactive widgets.
 * Widget 1 (#w-tpsp-mem): TP vs TP+SP Activation Memory and Korthikanti Breakdown Explorer.
 * Widget 2 (#w-tp-roofline): Intra-Node NVLink vs Inter-Node EFA/IB TP Scaling Roofline Lab.
 * Load after assets/ch03-data.js.
 */
(function () {
  'use strict';
  const GIB = 1024 ** 3;
  const MIB = 1024 ** 2;
  const H100_GIB = 80.0;

  const COL = {
    param: '#58C4DD',
    grad: '#FF862F',
    opt: '#CAA3E8',
    act: '#5CD0B3',
    tp: '#F48FB1',
    comm: '#F0AC5F',
    ok: '#83C167',
    oom: '#FC6255',
    hi: '#F4D345',
    muted: '#a39f91',
    dim: '#6d6b63',
    line: '#272b36',
    bg: '#0b0d12',
    fg: '#ece8dd',
  };

  const SVG_NS = 'http://www.w3.org/2000/svg';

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

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }
    if (text != null) node.textContent = String(text);
    return node;
  }

  function fmtGiB(v) {
    if (v >= 1000) return `${v.toFixed(0)} GiB`;
    if (v >= 100) return `${v.toFixed(1)} GiB`;
    return `${v.toFixed(2)} GiB`;
  }

  const MODELS = {
    llama1b:  { label: 'Llama-3.2-1B',  N: 1.24e9,   L: 16,  h: 2048,  a: 32,  nKv: 8 },
    pb3b:     { label: 'Playbook 3B',   N: 3.00e9,   L: 28,  h: 3072,  a: 24,  nKv: 8 },
    llama8b:  { label: 'Llama-3.1-8B',  N: 8.03e9,   L: 32,  h: 4096,  a: 32,  nKv: 8 },
    llama70b: { label: 'Llama-3.1-70B', N: 70.55e9,  L: 80,  h: 8192,  a: 64,  nKv: 8 },
    llama405b:{ label: 'Llama-3.1-405B',N: 405.0e9,  L: 126, h: 16384, a: 128, nKv: 8 },
  };

  // Pure calculator 1: TP vs TP+SP memory & GQA check
  function computeTpSpMem(modelKey, tp, seq, mbs, recomp, staticMode) {
    const m = MODELS[modelKey] || MODELS.llama70b;
    const mult = staticMode === '12n' ? 12.0 : 16.0;
    const staticGiB = ((mult * m.N) / GIB) / tp;
    const sbh = m.L * seq * mbs * m.h;

    let tpSpLin = 0, tpTpLin = 0, tpQuad = 0;
    let spSpLin = 0, spTpLin = 0, spQuad = 0;

    if (recomp === 'full') {
      tpSpLin = (2.0 * sbh) / GIB;
      spSpLin = (2.0 * sbh / tp) / GIB;
    } else {
      tpSpLin = (10.0 * sbh) / GIB;
      tpTpLin = (24.0 * sbh / tp) / GIB;
      spSpLin = (10.0 * sbh / tp) / GIB;
      spTpLin = (24.0 * sbh / tp) / GIB;
      if (recomp === 'none') {
        const q = (m.L * 5.0 * m.a * seq * seq * mbs / tp) / GIB;
        tpQuad = q;
        spQuad = q;
      }
    }

    const tpActGiB = tpSpLin + tpTpLin + tpQuad;
    const spActGiB = spSpLin + spTpLin + spQuad;
    const tpTotalGiB = staticGiB + tpActGiB;
    const spTotalGiB = staticGiB + spActGiB;
    const actSaveGiB = Math.max(0, tpActGiB - spActGiB);
    const actSavePct = tpActGiB > 0 ? (actSaveGiB / tpActGiB) * 100.0 : 0.0;
    const actRatio = spActGiB > 0 ? tpActGiB / spActGiB : 1.0;

    const kvRep = tp > m.nKv ? Math.ceil(tp / m.nKv) : 1;
    const kvPerGpu = tp > m.nKv ? 1 : m.nKv / tp;
    const qPerGpu = m.a / tp;

    // Exact per-layer forward+backward activation comm bytes (identical for TP and TP+SP)
    const actTensorBytes = 2.0 * mbs * seq * m.h;
    const commLayerMiB = tp > 1 ? (8.0 * ((tp - 1) / tp) * actTensorBytes) / MIB : 0.0;

    return {
      model: m, tp, seq, mbs, recomp, staticMode,
      staticGiB,
      tpSpLin, tpTpLin, tpQuad, tpActGiB, tpTotalGiB,
      spSpLin, spTpLin, spQuad, spActGiB, spTotalGiB,
      actSaveGiB, actSavePct, actRatio,
      tpFits: tpTotalGiB <= H100_GIB,
      spFits: spTotalGiB <= H100_GIB,
      kvRep, kvPerGpu, qPerGpu,
      commLayerMiB,
    };
  }

  // Pure calculator 2: Intra-Node NVLink vs Inter-Node EFA TP Roofline
  function computeTpRoofline(modelKey, linkMode, effTflops, overlapFrac) {
    const m = MODELS[modelKey] || MODELS.pb3b;
    const tpVals = [1, 2, 4, 8, 16, 32];
    const bwFor = tp => {
      if (linkMode === 'nvlink4') return 400.0;
      if (linkMode === 'nvlink3') return 240.0;
      if (linkMode === 'efa') return 45.0;
      // Playbook AllReduce medians on 1, 2 and 4 nodes of 8 H100s (tiles 28-29).
      return tp <= 8 ? 436.0 : tp <= 16 ? 361.7 : 160.1;
    };
    const effFactor = 1.0 - overlapFrac;
    const points = tpVals.map(tp => {
      const bw = bwFor(tp);
      // Full-layer BF16 GLU forward ratio: ((tp-1)/(4h)) * (F/B)
      const rawRatio = tp <= 1 ? 0.0 : ((tp - 1.0) / (4.0 * m.h)) * ((effTflops * 1e12) / (bw * 1e9));
      const ratio = rawRatio * effFactor;
      // Whole step: backward repeats the traffic and doubles the FLOPs, so 2/3 of the forward ratio.
      const relTput = 1.0 / (1.0 + (2.0 / 3.0) * ratio);
      const actBytes = 2.0 * 1 * 4096 * m.h; // b=1, s=4096 BF16 reference
      const fwdCommMiB = tp <= 1 ? 0.0 : (4.0 * ((tp - 1) / tp) * actBytes) / MIB;
      return { tp, bw, rawRatio, ratio, relTput, fwdCommMiB };
    });

    const p8 = points.find(p => p.tp === 8);
    const p16 = points.find(p => p.tp === 16);
    const maxSafeTp = points.reduce((best, p) => (p.ratio <= 1.0 ? p.tp : best), 1);

    return {
      model: m, linkMode, effTflops, overlapFrac,
      points, p8, p16, maxSafeTp,
    };
  }

  window.CH03_CALC = { MODELS, computeTpSpMem, computeTpRoofline };

  // =========================================================================
  // WIDGET 1: TP vs TP+SP Activation Memory & Korthikanti Breakdown Explorer
  // =========================================================================
  function mountTpSpMemWidget() {
    const fig = document.getElementById('w-tpsp-mem');
    if (!fig) return;

    const TP_VALS = [1, 2, 4, 8, 16, 32];
    const SEQ_VALS = [1024, 2048, 4096, 8192, 16384];
    const MBS_VALS = [1, 2, 4, 8];
    const state = {
      model: 'llama70b',
      tpIdx: 4,      // TP = 16
      seqIdx: 4,     // seq = 16384
      mbsIdx: 0,     // mbs = 1
      recomp: 'selective',
      staticMode: '12n',
    };

    const row1 = el('div', { class: 'row btn-row' });
    const modelSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Model preset' });
    const modelBtns = {};
    for (const [key, cfg] of Object.entries(MODELS)) {
      const on = key === state.model;
      const b = el('button', {
        type: 'button', id: `w1-model-${key}`,
        class: on ? 'on' : '',
        'aria-pressed': on ? 'true' : 'false',
        text: cfg.label,
      });
      b.addEventListener('click', () => {
        state.model = key;
        if (key === 'llama70b') { state.tpIdx = 4; state.seqIdx = 4; state.mbsIdx = 0; state.recomp = 'selective'; }
        else if (key === 'pb3b') { state.tpIdx = 3; state.seqIdx = 2; state.mbsIdx = 2; state.recomp = 'selective'; }
        else if (key === 'llama8b') { state.tpIdx = 3; state.seqIdx = 3; state.mbsIdx = 1; state.recomp = 'selective'; }
        syncControls();
        render();
      });
      modelBtns[key] = b;
      modelSeg.appendChild(b);
    }
    row1.appendChild(modelSeg);

    const row2 = el('div', { class: 'row ch03-sliders', style: 'margin-top:10px' });
    const tpIn = el('input', { type: 'range', id: 'w1-tp', min: 0, max: TP_VALS.length - 1, step: 1, value: state.tpIdx });
    const tpOut = el('output', { id: 'w1-tp-out', text: String(TP_VALS[state.tpIdx]) });
    const tpLbl = el('label', { for: 'w1-tp' });
    tpLbl.append('TP degree ', tpIn, tpOut);

    const seqIn = el('input', { type: 'range', id: 'w1-seq', min: 0, max: SEQ_VALS.length - 1, step: 1, value: state.seqIdx });
    const seqOut = el('output', { id: 'w1-seq-out', text: String(SEQ_VALS[state.seqIdx]) });
    const seqLbl = el('label', { for: 'w1-seq' });
    seqLbl.append('Seq length ', seqIn, seqOut);

    const mbsIn = el('input', { type: 'range', id: 'w1-mbs', min: 0, max: MBS_VALS.length - 1, step: 1, value: state.mbsIdx });
    const mbsOut = el('output', { id: 'w1-mbs-out', text: String(MBS_VALS[state.mbsIdx]) });
    const mbsLbl = el('label', { for: 'w1-mbs' });
    mbsLbl.append('Micro-batch ', mbsIn, mbsOut);

    row2.append(tpLbl, seqLbl, mbsLbl);

    const row3 = el('div', { class: 'row btn-row', style: 'margin-top:10px' });
    const recSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Recomputation mode' });
    const recBtns = {};
    [['none', 'No recomp'], ['selective', 'Selective (FlashAttn)'], ['full', 'Full ckpt']].forEach(([k, lbl]) => {
      const on = k === state.recomp;
      const b = el('button', { type: 'button', id: `w1-rec-${k}`, class: on ? 'on' : '', 'aria-pressed': on ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.recomp = k; syncControls(); render(); });
      recBtns[k] = b;
      recSeg.appendChild(b);
    });

    const stSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Static memory convention' });
    const stBtns = {};
    [['12n', '12N (playbook chart)'], ['16n', '16N (+FP32 master)']].forEach(([k, lbl]) => {
      const on = k === state.staticMode;
      const b = el('button', { type: 'button', id: `w1-st-${k}`, class: on ? 'on' : '', 'aria-pressed': on ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.staticMode = k; syncControls(); render(); });
      stBtns[k] = b;
      stSeg.appendChild(b);
    });

    row3.append(recSeg, stSeg);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svg = svgEl('svg', {
      viewBox: '0 0 560 326',
      role: 'img',
      'aria-label': 'Per-GPU memory breakdown comparing Vanilla TP and TP plus Sequence Parallelism',
    });
    scroll.appendChild(svg);
    const readout = el('div', { class: 'readout' });
    split.append(scroll, readout);
    fig.append(row1, row2, row3, split);

    tpIn.addEventListener('input', () => { state.tpIdx = Number(tpIn.value); syncControls(); render(); });
    seqIn.addEventListener('input', () => { state.seqIdx = Number(seqIn.value); syncControls(); render(); });
    mbsIn.addEventListener('input', () => { state.mbsIdx = Number(mbsIn.value); syncControls(); render(); });

    function syncControls() {
      tpIn.value = String(state.tpIdx);
      tpOut.textContent = String(TP_VALS[state.tpIdx]);
      seqIn.value = String(state.seqIdx);
      seqOut.textContent = String(SEQ_VALS[state.seqIdx]);
      mbsIn.value = String(state.mbsIdx);
      mbsOut.textContent = String(MBS_VALS[state.mbsIdx]);
      for (const [k, b] of Object.entries(modelBtns)) {
        const on = k === state.model;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
      for (const [k, b] of Object.entries(recBtns)) {
        const on = k === state.recomp;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
      for (const [k, b] of Object.entries(stBtns)) {
        const on = k === state.staticMode;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
    }

    function render() {
      const r = computeTpSpMem(
        state.model, TP_VALS[state.tpIdx], SEQ_VALS[state.seqIdx],
        MBS_VALS[state.mbsIdx], state.recomp, state.staticMode
      );

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.appendChild(svgEl('rect', { x: 0, y: 0, width: 560, height: 326, rx: 8, fill: COL.bg, stroke: COL.line }));

      const px = 68, py = 36, pw = 318, ph = 228;
      const maxVal = Math.max(100, r.tpTotalGiB * 1.18, r.spTotalGiB * 1.18, H100_GIB * 1.25);
      const niceStep = maxVal <= 120 ? 20 : maxVal <= 240 ? 40 : maxVal <= 500 ? 100 : maxVal <= 1200 ? 200 : 500;
      const yMax = Math.ceil(maxVal / niceStep) * niceStep;
      const Y = v => py + ph - Math.min(1, v / yMax) * ph;

      for (let v = 0; v <= yMax; v += niceStep) {
        const yy = Y(v);
        svg.appendChild(svgEl('line', { x1: px, y1: yy, x2: px + pw, y2: yy, stroke: '#1b1f29', 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', {
          x: px - 8, y: yy + 4, fill: COL.muted, 'font-size': 11, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end',
        }, String(v)));
      }
      svg.appendChild(svgEl('line', { x1: px, y1: py + ph, x2: px + pw, y2: py + ph, stroke: COL.dim, 'stroke-width': 1.3 }));
      svg.appendChild(svgEl('line', { x1: px, y1: py, x2: px, y2: py + ph, stroke: COL.dim, 'stroke-width': 1.3 }));

      const yLbl = svgEl('text', {
        x: 18, y: py + ph / 2, fill: COL.muted, 'font-size': 11.5, 'font-family': 'Inter, sans-serif',
        'text-anchor': 'middle', transform: `rotate(-90 18 ${py + ph / 2})`,
      }, 'Per-GPU HBM (GiB)');
      svg.appendChild(yLbl);

      const cols = [
        {
          title: `Vanilla TP=${r.tp}`,
          x: px + 52, total: r.tpTotalGiB, fits: r.tpFits,
          segs: [
            { val: r.staticGiB, col: COL.param },
            { val: r.tpTpLin, col: COL.tp },
            { val: r.tpQuad, col: COL.comm },
            { val: r.tpSpLin, col: COL.oom },
          ],
        },
        {
          title: `TP=${r.tp} + SP`,
          x: px + 188, total: r.spTotalGiB, fits: r.spFits,
          segs: [
            { val: r.staticGiB, col: COL.param },
            { val: r.spTpLin, col: COL.tp },
            { val: r.spQuad, col: COL.comm },
            { val: r.spSpLin, col: COL.act },
          ],
        },
      ];

      const y80 = H100_GIB <= yMax ? Y(H100_GIB) : -999;

      // Draw H100 80 GiB dashed threshold line behind bar total labels
      if (H100_GIB <= yMax) {
        svg.appendChild(svgEl('line', {
          x1: px, y1: y80, x2: px + pw, y2: y80, stroke: COL.oom, 'stroke-width': 1.8, 'stroke-dasharray': '6 4',
        }));
        svg.appendChild(svgEl('text', {
          x: px + 4, y: y80 - 6, fill: COL.oom, 'font-size': 10.5, 'font-family': 'Inter, sans-serif',
          'font-weight': '600', 'text-anchor': 'start',
        }, '80 GiB'));
      }

      cols.forEach(c => {
        let acc = 0;
        const bw = 78;
        c.segs.forEach(sg => {
          if (sg.val <= 0.001) return;
          const yTop = Y(acc + sg.val), yBot = Y(acc);
          const sh = Math.max(0.8, yBot - yTop);
          svg.appendChild(svgEl('rect', {
            x: c.x, y: yTop, width: bw, height: sh, fill: sg.col, opacity: 0.85, stroke: COL.bg, 'stroke-width': 0.8,
          }));
          acc += sg.val;
        });
        const yBarTop = Y(c.total);
        let topY = Math.max(py - 8, yBarTop - 8);
        if (H100_GIB <= yMax && Math.abs(topY - y80) < 15) {
          topY = Math.max(py - 8, y80 - 13);
          svg.appendChild(svgEl('line', {
            x1: c.x + bw / 2, y1: topY + 3, x2: c.x + bw / 2, y2: yBarTop - 2,
            stroke: COL.muted, 'stroke-width': 1,
          }));
        }
        svg.appendChild(svgEl('text', {
          x: c.x + bw / 2, y: topY, fill: c.fits ? COL.ok : COL.oom,
          'font-size': 12, 'font-family': 'JetBrains Mono, monospace', 'font-weight': '600', 'text-anchor': 'middle',
        }, fmtGiB(c.total)));
        svg.appendChild(svgEl('text', {
          x: c.x + bw / 2, y: py + ph + 18, fill: COL.fg,
          'font-size': 12, 'font-family': 'Inter, sans-serif', 'font-weight': '600', 'text-anchor': 'middle',
        }, c.title));
        svg.appendChild(svgEl('text', {
          x: c.x + bw / 2, y: py + ph + 34, fill: c.fits ? COL.ok : COL.oom,
          'font-size': 11, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'middle',
        }, c.fits ? 'Fits 80 GiB' : 'OOM (>80 GiB)'));
      });

      // Right-hand legend inside SVG (adapts cleanly to Full ckpt / Selective / None)
      const isFull = r.recomp === 'full';
      const isSel = r.recomp === 'selective';
      const legItems = [
        [COL.param, `Static (${r.staticMode.toUpperCase()}/TP)`],
        [COL.tp, isFull ? 'TP linear (0, ckpt)' : 'TP linear (24/TP)'],
        [COL.comm, isFull ? 'Quad attn (0, ckpt)' : (isSel ? 'Quad attn (0, sel.)' : 'Quad attn (5as/ht)')],
        [COL.oom, isFull ? 'Unsharded SP (2)' : 'Unsharded SP (10)'],
        [COL.act, isFull ? 'Sharded SP (2/TP)' : 'Sharded SP (10/TP)'],
      ];
      const lx = 402, ly = 54;
      svg.appendChild(svgEl('text', {
        x: lx, y: ly - 14, fill: COL.fg, 'font-size': 11.5, 'font-family': 'Inter, sans-serif', 'font-weight': '600',
      }, 'Memory components'));
      legItems.forEach(([col, name], idx) => {
        const yy = ly + idx * 22;
        svg.appendChild(svgEl('rect', { x: lx, y: yy - 9, width: 12, height: 12, rx: 2, fill: col }));
        svg.appendChild(svgEl('text', {
          x: lx + 18, y: yy + 1, fill: COL.muted, 'font-size': 11, 'font-family': 'Inter, sans-serif',
        }, name));
      });
      // Dashed H100 limit entry in legend
      const yCapLeg = ly + 5 * 22;
      svg.appendChild(svgEl('line', {
        x1: lx, y1: yCapLeg - 3, x2: lx + 14, y2: yCapLeg - 3, stroke: COL.oom, 'stroke-width': 1.8, 'stroke-dasharray': '4 2',
      }));
      svg.appendChild(svgEl('text', {
        x: lx + 18, y: yCapLeg + 1, fill: COL.oom, 'font-size': 10.5, 'font-family': 'Inter, sans-serif', 'font-weight': '600',
      }, '80 GiB H100 limit'));

      // GQA status pill inside SVG
      const kvWarn = r.kvRep > 1;
      svg.appendChild(svgEl('rect', {
        x: lx, y: 196, width: 146, height: 64, rx: 6,
        fill: kvWarn ? 'rgba(252,98,85,0.14)' : 'rgba(131,193,103,0.12)',
        stroke: kvWarn ? COL.oom : COL.ok,
      }));
      svg.appendChild(svgEl('text', {
        x: lx + 10, y: 215, fill: kvWarn ? COL.oom : COL.ok, 'font-size': 11, 'font-family': 'Inter, sans-serif', 'font-weight': '600',
      }, kvWarn ? `GQA KV replicated ${r.kvRep}x` : 'GQA KV unique / GPU'));
      const tKv = svgEl('text', { x: lx + 10, y: 233, fill: COL.fg, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace' });
      tKv.appendChild(svgEl('tspan', {}, `n`));
      tKv.appendChild(svgEl('tspan', { dy: 3, 'font-size': 8.5 }, 'kv'));
      tKv.appendChild(svgEl('tspan', { dy: -3 }, `=${r.model.nKv}, TP=${r.tp}`));
      svg.appendChild(tKv);
      svg.appendChild(svgEl('text', {
        x: lx + 10, y: 250, fill: COL.muted, 'font-size': 10.5, 'font-family': 'Inter, sans-serif',
      }, kvWarn ? 'Extra bwd KV sync' : `${r.kvPerGpu.toFixed(r.kvPerGpu < 1 ? 2 : 0)} KV head / GPU`));

      readout.innerHTML =
        `<p><strong>${r.model.label}</strong> at <code>TP=${r.tp}</code>, <code>s=${r.seq}</code>, <code>mbs=${r.mbs}</code> (${r.recomp}): ` +
        `Vanilla TP uses <strong>${fmtGiB(r.tpTotalGiB)}</strong> (activations ${fmtGiB(r.tpActGiB)}), whereas ` +
        `TP+SP drops to <strong>${fmtGiB(r.spTotalGiB)}</strong> (activations ${fmtGiB(r.spActGiB)}).</p>` +
        `<p>Adding Sequence Parallelism saves <strong>${fmtGiB(r.actSaveGiB)}</strong> of activations ` +
        `(<strong>${r.actSavePct.toFixed(1)}%</strong> smaller, <strong>${r.actRatio.toFixed(2)}×</strong> reduction) ` +
        `while keeping forward+backward layer communication volume identical at <strong>${r.commLayerMiB.toFixed(1)} MiB/GPU</strong>.</p>`;
    }

    syncControls();
    render();
  }

  // =========================================================================
  // WIDGET 2: Intra-Node NVLink vs Inter-Node IB/EFA TP Scaling Roofline Lab
  // =========================================================================
  function mountTpRooflineWidget() {
    const fig = document.getElementById('w-tp-roofline');
    if (!fig) return;

    const state = {
      model: 'pb3b',
      linkMode: 'auto',
      effTflops: 450,
      overlapFrac: 0.0,
    };

    const row1 = el('div', { class: 'row btn-row' });
    const modelSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Model width preset' });
    const modelBtns = {};
    ['pb3b', 'llama8b', 'llama70b', 'llama405b'].forEach(key => {
      const cfg = MODELS[key];
      const on = key === state.model;
      const b = el('button', {
        type: 'button', id: `w2-model-${key}`, class: on ? 'on' : '',
        'aria-pressed': on ? 'true' : 'false',
        text: `${cfg.label} (h=${cfg.h})`,
      });
      b.addEventListener('click', () => { state.model = key; syncControls(); render(); });
      modelBtns[key] = b;
      modelSeg.appendChild(b);
    });
    row1.appendChild(modelSeg);

    const row2 = el('div', { class: 'row btn-row', style: 'margin-top:10px' });
    const linkSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Interconnect fabric' });
    const linkBtns = {};
    [
      ['auto', 'Playbook AllReduce (436 / 361.7 / 160.1 GB/s)'],
      ['nvlink4', 'NVLink 4 (400 GB/s)'],
      ['nvlink3', 'NVLink 3 (240 GB/s)'],
      ['efa', 'One 400G card per GPU (45 GB/s)'],
    ].forEach(([k, lbl]) => {
      const on = k === state.linkMode;
      const b = el('button', { type: 'button', id: `w2-link-${k}`, class: on ? 'on' : '', 'aria-pressed': on ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.linkMode = k; syncControls(); render(); });
      linkBtns[k] = b;
      linkSeg.appendChild(b);
    });
    row2.appendChild(linkSeg);

    const row3 = el('div', { class: 'row btn-row ch03-sliders', style: 'margin-top:10px' });
    const tfIn = el('input', { type: 'range', id: 'w2-tflops', min: 250, max: 700, step: 25, value: state.effTflops });
    const tfOut = el('output', { id: 'w2-tflops-out', text: `${state.effTflops} TFLOPS` });
    const tfLbl = el('label', { for: 'w2-tflops' });
    tfLbl.append('Effective compute ', tfIn, tfOut);

    const ovSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Overlap mode' });
    const ovBtns = {};
    [['0', 'Exposed (0% overlap)'], ['0.35', 'Async AG+FC1 (35% overlap)']].forEach(([k, lbl]) => {
      const on = Number(k) === state.overlapFrac;
      const b = el('button', { type: 'button', id: `w2-ov-${k.replace('.', '')}`, class: on ? 'on' : '', 'aria-pressed': on ? 'true' : 'false', text: lbl });
      b.addEventListener('click', () => { state.overlapFrac = Number(k); syncControls(); render(); });
      ovBtns[k] = b;
      ovSeg.appendChild(b);
    });
    row3.append(tfLbl, ovSeg);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svg = svgEl('svg', {
      viewBox: '0 0 560 320',
      role: 'img',
      'aria-label': 'TP communication to compute ratio and relative per-GPU throughput across TP degrees',
    });
    scroll.appendChild(svg);
    const readout = el('div', { class: 'readout' });
    split.append(scroll, readout);
    fig.append(row1, row2, row3, split);

    tfIn.addEventListener('input', () => { state.effTflops = Number(tfIn.value); syncControls(); render(); });

    function syncControls() {
      tfIn.value = String(state.effTflops);
      tfOut.textContent = `${state.effTflops} TFLOPS`;
      for (const [k, b] of Object.entries(modelBtns)) {
        const on = k === state.model;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
      for (const [k, b] of Object.entries(linkBtns)) {
        const on = k === state.linkMode;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
      for (const [k, b] of Object.entries(ovBtns)) {
        const on = Number(k) === state.overlapFrac;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
    }

    function render() {
      const r = computeTpRoofline(state.model, state.linkMode, state.effTflops, state.overlapFrac);
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.appendChild(svgEl('rect', { x: 0, y: 0, width: 560, height: 320, rx: 8, fill: COL.bg, stroke: COL.line }));

      // Left plot: log-Y t_comm / t_compute vs TP = 2..32
      const lx = 58, ly = 42, lw = 228, lh = 212;
      const yMin = 0.01, yMax = 50;
      const logY = v => Math.log10(Math.max(yMin, Math.min(yMax, v)));
      const tpList = [2, 4, 8, 16, 32];
      const X = tp => lx + (tpList.indexOf(tp) / (tpList.length - 1)) * lw;
      const Y = v => ly + lh - ((logY(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * lh;

      svg.appendChild(svgEl('text', {
        x: lx + lw / 2, y: 22, fill: COL.fg, 'font-size': 12, 'font-family': 'Inter, sans-serif', 'font-weight': '600', 'text-anchor': 'middle',
      }, 'Forward comm / compute (log scale)'));

      // Clip path for plotted curve
      const defs = svgEl('defs');
      const cp = svgEl('clipPath', { id: 'w2-clip' });
      cp.appendChild(svgEl('rect', { x: lx, y: ly, width: lw, height: lh }));
      defs.appendChild(cp);
      svg.appendChild(defs);

      [0.01, 0.1, 1, 10].forEach(v => {
        const yy = Y(v);
        svg.appendChild(svgEl('line', { x1: lx, y1: yy, x2: lx + lw, y2: yy, stroke: '#1b1f29', 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', {
          x: lx - 7, y: yy + 4, fill: COL.muted, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end',
        }, v < 1 ? String(v) : String(v)));
      });
      svg.appendChild(svgEl('line', { x1: lx, y1: ly + lh, x2: lx + lw, y2: ly + lh, stroke: COL.dim, 'stroke-width': 1.2 }));
      svg.appendChild(svgEl('line', { x1: lx, y1: ly, x2: lx, y2: ly + lh, stroke: COL.dim, 'stroke-width': 1.2 }));

      // Threshold ratio = 1 (placed in open left margin away from ascending curve)
      const y1 = Y(1.0);
      svg.appendChild(svgEl('line', {
        x1: lx, y1: y1, x2: lx + lw, y2: y1, stroke: COL.oom, 'stroke-width': 1.5, 'stroke-dasharray': '5 4',
      }));
      const tp2Ratio = r.points[1] ? r.points[1].ratio : 0.1;
      const lblY1 = tp2Ratio < 0.7 ? y1 - 7 : y1 + 14;
      svg.appendChild(svgEl('text', {
        x: lx + 5, y: lblY1, fill: COL.oom, 'font-size': 10, 'font-family': 'Inter, sans-serif', 'font-weight': '600',
      }, 'ratio = 1 (bound)'));

      if (r.linkMode === 'auto') {
        const xDiv = (X(8) + X(16)) / 2;
        svg.appendChild(svgEl('line', {
          x1: xDiv, y1: ly, x2: xDiv, y2: ly + lh, stroke: COL.hi, 'stroke-width': 1.2, 'stroke-dasharray': '4 3',
        }));
        svg.appendChild(svgEl('text', {
          x: xDiv - 6, y: ly + 13, fill: COL.ok, 'font-size': 9.5, 'font-family': 'Inter, sans-serif', 'text-anchor': 'end',
        }, 'NVLink'));
        svg.appendChild(svgEl('text', {
          x: xDiv + 6, y: ly + 13, fill: COL.oom, 'font-size': 9.5, 'font-family': 'Inter, sans-serif', 'text-anchor': 'start',
        }, 'EFA'));
      }

      const activePts = r.points.filter(p => p.tp >= 2);
      const pathD = activePts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${X(p.tp).toFixed(1)} ${Y(p.ratio).toFixed(1)}`).join(' ');
      svg.appendChild(svgEl('path', {
        d: pathD, fill: 'none', stroke: COL.comm, 'stroke-width': 2.4, 'clip-path': 'url(#w2-clip)',
      }));

      activePts.forEach(p => {
        const cx = X(p.tp), cy = Y(p.ratio);
        const bad = p.ratio > 1.0;
        svg.appendChild(svgEl('circle', { cx, cy, r: 4.2, fill: bad ? COL.oom : COL.ok, stroke: COL.bg, 'stroke-width': 1.2 }));
        svg.appendChild(svgEl('text', {
          x: cx, y: ly + lh + 16, fill: COL.muted, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'middle',
        }, String(p.tp)));
      });
      svg.appendChild(svgEl('text', {
        x: lx + lw / 2, y: ly + lh + 36, fill: COL.muted, 'font-size': 11, 'font-family': 'Inter, sans-serif', 'text-anchor': 'middle',
      }, 'Tensor Parallelism (TP)'));

      // Right plot: Relative per-GPU throughput bars (1 / (1 + ratio))
      const rx = 334, ry = 42, rw = 204, rh = 212;
      svg.appendChild(svgEl('text', {
        x: rx + rw / 2, y: 22, fill: COL.fg, 'font-size': 12, 'font-family': 'Inter, sans-serif', 'font-weight': '600', 'text-anchor': 'middle',
      }, 'Relative per-GPU throughput'));
      [0, 50, 100].forEach(pct => {
        const yy = ry + rh - (pct / 100) * rh;
        svg.appendChild(svgEl('line', { x1: rx, y1: yy, x2: rx + rw, y2: yy, stroke: '#1b1f29', 'stroke-width': 1 }));
        svg.appendChild(svgEl('text', {
          x: rx - 6, y: yy + 4, fill: COL.muted, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'end',
        }, `${pct}%`));
      });
      svg.appendChild(svgEl('line', { x1: rx, y1: ry + rh, x2: rx + rw, y2: ry + rh, stroke: COL.dim, 'stroke-width': 1.2 }));
      svg.appendChild(svgEl('line', { x1: rx, y1: ry, x2: rx, y2: ry + rh, stroke: COL.dim, 'stroke-width': 1.2 }));

      activePts.forEach((p, idx) => {
        const bx = rx + 10 + idx * 39;
        const pct = p.relTput * 100;
        const bh = (pct / 100) * rh;
        const col = p.ratio <= 0.5 ? COL.ok : p.ratio <= 1.0 ? COL.hi : COL.oom;
        svg.appendChild(svgEl('rect', { x: bx, y: ry + rh - bh, width: 26, height: bh, fill: col, opacity: 0.85 }));
        svg.appendChild(svgEl('text', {
          x: bx + 13, y: Math.max(ry + 10, ry + rh - bh - 6), fill: col,
          'font-size': 9.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'middle',
        }, `${Math.round(pct)}%`));
        svg.appendChild(svgEl('text', {
          x: bx + 13, y: ry + rh + 16, fill: COL.muted, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'text-anchor': 'middle',
        }, String(p.tp)));
      });
      svg.appendChild(svgEl('text', {
        x: rx + rw / 2, y: ry + rh + 36, fill: COL.muted, 'font-size': 11, 'font-family': 'Inter, sans-serif', 'text-anchor': 'middle',
      }, 'Model: 1 / (1 + 2/3 ratio)'));

      readout.innerHTML =
        `<p><strong>${r.model.label}</strong> (<code>h=${r.model.h}</code>, ${r.effTflops} TFLOPS, ${Math.round(r.overlapFrac * 100)}% overlap): ` +
        `at <code>TP=8</code> (${r.p8.bw} GB/s), <code>t_comm/t_compute = ${r.p8.ratio.toFixed(2)}</code> ` +
        `(${Math.round(r.p8.relTput * 100)}% relative throughput, ${r.p8.fwdCommMiB.toFixed(1)} MiB fwd/layer).</p>` +
        `<p>At <code>TP=16</code> (${r.p16.bw} GB/s), <code>t_comm/t_compute = ${r.p16.ratio.toFixed(2)}</code> ` +
        `(${Math.round(r.p16.relTput * 100)}% relative throughput). Highest compute-bound degree (` +
        `<code>ratio <= 1</code>): <strong>TP = ${r.maxSafeTp}</strong>. ` +
        `Because <code>s</code> and <code>b</code> cancel out of the ratio, larger batches cannot hide TP communication.</p>`;
    }

    syncControls();
    render();
  }

  function init() {
    mountTpSpMemWidget();
    mountTpRooflineWidget();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
