/* Allal et al., The Smol Training Playbook, Ch 5: two interactive SVG widgets.
 * 1. #w-data-mix: Stage 1/2/3 multi-domain mixture, finite-pool epochs, and annealing budget.
 * 2. #w-context-ext: 3-tab explorer (RoPE ABF & YaRN, Shuffle Variance, Spike Rewind Cost).
 * Inline style="fill: ..." is set on EVERY colored SVG <text> element because
 * engine/companion.css overrides SVG fill attributes under .widget svg text.
 */
(function () {
  'use strict';
  const D = window.CH05;
  const K = {
    base: '#58C4DD',
    cand: '#5CD0B3',
    lr: '#F0AC5F',
    loss: '#FF862F',
    spike: '#FC6255',
    ok: '#83C167',
    data: '#9A72AC',
    hi: '#F4D345',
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
      'font-size': o.size || 12,
      'font-weight': o.bold ? '600' : '400',
      style: `fill: ${o.color || K.muted}; font-family: ${o.mono ? 'var(--mono)' : 'var(--sans)'};`,
    }, parent);
    t.textContent = txt;
    return t;
  }

  function svgRich(parent, x, y, parts, o = {}) {
    const t = svgText(parent, x, y, '', o);
    for (const part of parts) {
      if (typeof part === 'string') {
        const s = el('tspan', {}, t);
        s.textContent = part;
      } else {
        const s = el('tspan', { 'baseline-shift': part.sub ? 'sub' : 'super', 'font-size': '80%' }, t);
        s.textContent = part.sub || part.sup;
      }
    }
    return t;
  }

  function setBtnGroup(btns, activeIdx) {
    btns.forEach((b, i) => {
      const on = i === activeIdx;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  // Exact shared math helpers mirroring code/ch05_examples.py
  function ropeWavelengths(dHead, base) {
    const n = dHead / 2;
    const out = new Array(n);
    for (let k = 0; k < n; k++) {
      const inv = Math.pow(base, (-2 * k) / dHead);
      out[k] = (2 * Math.PI) / inv;
    }
    return out;
  }

  function yarnWavelengths(dHead, base, scale, origCtx, alpha = 1.0, beta = 32.0) {
    const n = dHead / 2;
    const out = new Array(n);
    if (scale <= 1.0) {
      return { wl: ropeWavelengths(dHead, base), mscale: 1.0, rHigh: Infinity, rLow: Infinity };
    }
    const rHigh = (dHead / 2) * Math.log(origCtx / (2 * Math.PI * beta)) / Math.log(base);
    const rLow = (dHead / 2) * Math.log(origCtx / (2 * Math.PI * alpha)) / Math.log(base);
    for (let k = 0; k < n; k++) {
      const inv = Math.pow(base, (-2 * k) / dHead);
      const gamma = Math.max(0, Math.min(1, (rLow - k) / Math.max(rLow - rHigh, 1e-12)));
      const eff = (1 - gamma) * (inv / scale) + gamma * inv;
      out[k] = (2 * Math.PI) / eff;
    }
    const mscale = 0.1 * Math.log(scale) + 1.0;
    return { wl: out, mscale, rHigh, rLow };
  }

  // ==================================================================
  // WIDGET 1: #w-data-mix (Stage 1/2/3 Mixture & Finite-Pool Epochs)
  // ==================================================================
  function buildDataMix() {
    const fig = document.getElementById('w-data-mix');
    if (!fig) return;

    const presets = [
      { label: 'Stage 1 (8T, p. 99)', T: 8.0, multi: 12.0, code: 10.0, math: 3.0, poolCheck: true, note: 'Stage 1 rounded mix (p. 99) against Stage 1 unique pools (5.1T / 628B / 54B).' },
      { label: 'Stage 2 (2T, p. 111)', T: 2.0, multi: 0.0, code: 15.3, math: 10.2, poolCheck: false, note: 'p. 111 plots total Web only (no EN/ML split) and adds Stack-Edu, FineMath4+, and MegaMath; Stage 1 54B pool epochs are N/A here.' },
      { label: 'Stage 3 (1.1T, p. 111)', T: 1.1, multi: 0.0, code: 24.1, math: 13.9, poolCheck: false, note: 'p. 111 plots total Web only (no EN/ML split) and adds OpenMath/Code reasoning corpora; Stage 1 54B pool epochs are N/A here.' },
      { label: 'Anneal 50B (40/60)', T: 0.05, multi: 4.8, code: 4.0, math: 61.2, poolCheck: false, note: '40% Stage 1 (75/12/10/3) + 60% new MegaMath candidate (p. 99); Stage 1 54B pool epochs are N/A for the new dataset.' },
    ];
    let state = Object.assign({}, presets[0], { presetIdx: 0 });

    const cap = fig.querySelector('figcaption');
    const wrapDiv = document.createElement('div');
    wrapDiv.className = 'ctrl-grid';

    const btnRow = document.createElement('div');
    btnRow.className = 'btn-row';
    btnRow.setAttribute('role', 'group');
    btnRow.setAttribute('aria-label', 'Mixture presets');
    const presetBtns = presets.map((pr, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `dm-preset-${idx}`;
      b.textContent = pr.label;
      b.addEventListener('click', () => {
        state = Object.assign({}, pr, { presetIdx: idx });
        slT.value = String(pr.T);
        slMulti.value = String(pr.multi);
        slCode.value = String(pr.code);
        slMath.value = String(pr.math);
        setBtnGroup(presetBtns, idx);
        render();
      });
      btnRow.appendChild(b);
      return b;
    });
    setBtnGroup(presetBtns, 0);
    wrapDiv.appendChild(btnRow);

    function makeSlider(id, labelHtml, min, max, step, val, onInput) {
      const lab = document.createElement('label');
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
      inp.addEventListener('input', () => {
        setBtnGroup(presetBtns, -1);
        state.poolCheck = true;
        state.note = '';
        onInput(parseFloat(inp.value));
        render();
      });
      lab.appendChild(sp);
      lab.appendChild(inp);
      lab.appendChild(out);
      return { lab, inp, out };
    }

    const row = document.createElement('div');
    row.className = 'row';
    const sT = makeSlider('dm-horizon', 'Horizon <i>T</i>', 0.05, 12.0, 0.05, state.T, v => { state.T = v; });
    const sM = makeSlider('dm-multi', 'Multilingual %', 0, 30, 0.5, state.multi, v => { state.multi = v; });
    const sC = makeSlider('dm-code', 'Code %', 0, 35, 0.5, state.code, v => { state.code = v; });
    const sMa = makeSlider('dm-math', 'Math %', 0, 65, 0.5, state.math, v => { state.math = v; });
    const slT = sT.inp, slMulti = sM.inp, slCode = sC.inp, slMath = sMa.inp;
    [sT, sM, sC, sMa].forEach(s => row.appendChild(s.lab));
    wrapDiv.appendChild(row);

    const split = document.createElement('div');
    split.className = 'split';
    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 640 288', role: 'img', 'aria-label': 'Interactive data mixture stacked bar and epoch pressure meters' });
    scroll.appendChild(svg);
    const readout = document.createElement('div');
    readout.className = 'readout';
    split.appendChild(scroll);
    split.appendChild(readout);

    cap.after(wrapDiv);
    wrapDiv.after(split);

    function normalizedShares() {
      let multi = Math.max(0, state.multi);
      let code = Math.max(0, state.code);
      let math = Math.max(0, state.math);
      const nonEn = multi + code + math;
      if (nonEn > 100) {
        const f = 100 / nonEn;
        multi *= f;
        code *= f;
        math *= f;
      }
      const en = Math.max(0, 100 - (multi + code + math));
      return { en, multi, code, math };
    }

    function fmtTok(b) {
      return b >= 1000 ? `${(b / 1000).toFixed(2)}T` : `${b.toFixed(b < 100 ? 1 : 0)}B`;
    }

    function render() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      const sh = normalizedShares();
      const totalB = state.T * 1000;
      const pools = D.curation.poolsB;
      const dEn = totalB * (sh.en / 100);
      const dMl = totalB * (sh.multi / 100);
      const dCd = totalB * (sh.code / 100);
      const dMa = totalB * (sh.math / 100);
      const epEn = dEn / pools.english;
      const epMl = dMl / pools.multilingual;
      const epMa = dMa / pools.math;

      sT.out.textContent = fmtTok(totalB);
      sM.out.textContent = `${sh.multi.toFixed(1)}%`;
      sC.out.textContent = `${sh.code.toFixed(1)}%`;
      sMa.out.textContent = `${sh.math.toFixed(1)}%`;

      // Left panel: 100% stacked bars (S1, S2, S3 from p. 111 total Web/Code/Math vs Live recipe)
      svgText(svg, 152, 22, 'Domain share comparison (100% stacked)', { anchor: 'middle', size: 12.2, color: K.fg, bold: true });
      const by = 42, bh = 186;
      [0, 50, 100].forEach(pct => {
        const yy = by + bh - (bh * pct) / 100;
        el('line', { x1: 42, y1: yy, x2: 266, y2: yy, stroke: K.grid, 'stroke-width': 1 }, svg);
        svgText(svg, 36, yy + 4, `${pct}%`, { anchor: 'end', size: 10.5, color: K.dim, mono: true });
      });

      const cols = [
        { name: 'S1', web: 84.0, code: 12.5, math: 3.5, ref: true },
        { name: 'S2', web: 74.5, code: 15.3, math: 10.2, ref: true },
        { name: 'S3', web: 62.0, code: 24.1, math: 13.9, ref: true },
        { name: 'Live', en: sh.en, ml: sh.multi, code: sh.code, math: sh.math, ref: false },
      ];
      cols.forEach((c, i) => {
        const bx = 50 + i * 54;
        const bw = i === 3 ? 42 : 34;
        const segs = c.ref
          ? [[c.web, K.loss], [c.code, K.cand], [c.math, K.data]]
          : [[c.en, K.loss], [c.ml, K.base], [c.code, K.cand], [c.math, K.data]];
        let acc = 0;
        segs.forEach(([val, col]) => {
          const h = (bh * val) / 100;
          const y = by + bh - acc - h;
          if (h > 0.5) {
            el('rect', { x: bx, y, width: bw, height: h, fill: col, 'fill-opacity': c.ref ? 0.65 : 0.92, stroke: K.bg, 'stroke-width': 1 }, svg);
          }
          acc += h;
        });
        if (!c.ref) {
          el('rect', { x: bx - 1, y: by - 1, width: bw + 2, height: bh + 2, fill: 'none', stroke: K.hi, 'stroke-width': 2 }, svg);
        }
        svgText(svg, bx + bw / 2, by + bh + 18, c.name, { anchor: 'middle', size: 11.5, color: c.ref ? K.muted : K.hi, bold: !c.ref });
      });

      // Swatch legend matching bar colors consistently (S2/S3 p. 111 plots total Web)
      const sws = [['Web/EN', K.loss], ['Multi (S1)', K.base], ['Code', K.cand], ['Math', K.data]];
      sws.forEach(([lbl, col], i) => {
        const lx = 26 + i * 68;
        el('rect', { x: lx, y: 266, width: 9, height: 9, fill: col }, svg);
        svgText(svg, lx + 12, 275, lbl, { size: 10.0, color: K.muted });
      });

      // Right panel: Stage 1 finite-pool epoch meters (N/A once S2/S3/Anneal add new corpora)
      const checkOk = state.poolCheck !== false;
      svgText(svg, 466, 22, checkOk ? 'Stage 1 finite-pool epochs (5.1T / 628B / 54B)' : 'Stage 1 pool caps (N/A for added S2/S3 corpora)', { anchor: 'middle', size: 11.6, color: K.fg, bold: true });
      const mx = 310, mw = 266, maxEp = 10.0;
      const x1 = mx + (mw * 1.0) / maxEp;
      const x5 = mx + (mw * 5.0) / maxEp;
      el('line', { x1, y1: 42, x2: x1, y2: 222, stroke: K.ok, 'stroke-width': 1.3, 'stroke-dasharray': '4 3' }, svg);
      el('line', { x1: x5, y1: 42, x2: x5, y2: 222, stroke: K.spike, 'stroke-width': 1.6, 'stroke-dasharray': '5 3' }, svg);
      svgText(svg, x1, 236, '1×', { anchor: 'middle', size: 10.5, color: K.ok, mono: true });
      svgText(svg, x5, 236, '5× cap', { anchor: 'middle', size: 10.5, color: K.spike, mono: true });

      const meters = [
        { lbl: 'EN / Web', pool: '5.1T', ep: epEn, drawn: fmtTok(dEn), col: K.loss, na: !checkOk },
        { lbl: 'Multi (5)', pool: '628B', ep: epMl, drawn: fmtTok(dMl), col: K.base, na: !checkOk },
        { lbl: 'Math', pool: '54B', ep: epMa, drawn: fmtTok(dMa), col: K.data, na: !checkOk },
      ];
      meters.forEach((m, i) => {
        const my = 72 + i * 58;
        const lblStr = `${m.lbl} (S1 pool ${m.pool})`;
        const pillW = Math.min(200, Math.round(lblStr.length * 6.5) + 8);
        el('rect', { x: mx - 3, y: my - 21, width: pillW, height: 16, rx: 2, fill: '#101218' }, svg);
        svgText(svg, mx, my - 8, lblStr, { size: 11.2, color: K.fg });
        const valStr = m.na ? 'N/A' : `${m.ep.toFixed(2)}×`;
        el('rect', { x: mx + mw + 2, y: my - 21, width: 52, height: 16, rx: 2, fill: '#101218' }, svg);
        svgText(svg, mx + mw + 52, my - 8, valStr, { anchor: 'end', size: 11.6, color: m.na ? K.dim : (m.ep > 5.001 ? K.spike : K.ok), mono: true, bold: true });
        el('rect', { x: mx, y: my, width: mw, height: 18, rx: 3, fill: '#151924', stroke: K.grid }, svg);
        if (!m.na) {
          const w = Math.min(mw, (mw * m.ep) / maxEp);
          el('rect', { x: mx, y: my, width: Math.max(0, w), height: 18, rx: 3, fill: m.ep > 5.001 ? K.spike : m.col, 'fill-opacity': 0.85 }, svg);
        }
        svgText(svg, mx + mw + 52, my + 13, m.drawn, { anchor: 'end', size: 10.5, color: K.muted, mono: true });
      });

      const over = checkOk && (epMa > 5.001 || epMl > 5.001 || epEn > 5.001);
      const statusTxt = !checkOk
        ? 'S1 54B cap not applied (new S2/S3 or candidate data added).'
        : (over ? 'Warning: at least one Stage 1 pool exceeds 5× repetitions.' : 'All Stage 1 finite pools stay at or below 5× repetitions.');
      svgText(svg, 466, 272, statusTxt, {
        anchor: 'middle', size: 10.9, color: !checkOk ? K.hi : (over ? K.spike : K.ok), bold: true,
      });

      const noteHtml = state.note || (epMa > 5.001
        ? `Custom Stage 1 mix at ${sh.math.toFixed(1)}% math over ${fmtTok(totalB)} repeats the 54B math pool ${epMa.toFixed(2)} times, past SmolLM3’s 5× guideline (p. 99).`
        : `Custom Stage 1 mix at ${sh.math.toFixed(1)}% math over ${fmtTok(totalB)} repeats the 54B math pool ${epMa.toFixed(2)} times (within the 5× guideline).`);

      const webLabel = (!checkOk && sh.multi === 0) ? 'Total web' : 'English web';
      const mlDd = (!checkOk && sh.multi === 0) ? 'included in Web (p. 111)' : `${sh.multi.toFixed(1)}% · ${fmtTok(dMl)}${checkOk ? ` (${epMl.toFixed(2)}×)` : ''}`;
      readout.innerHTML =
        `<p class="big">${checkOk ? `${epMa.toFixed(2)}× math` : `${fmtTok(dMa)} math`}</p>` +
        `<dl>` +
        `<dt>${webLabel}</dt><dd>${sh.en.toFixed(1)}% · ${fmtTok(dEn)}${checkOk ? ` (${epEn.toFixed(2)}×)` : ''}</dd>` +
        `<dt>Multilingual</dt><dd>${mlDd}</dd>` +
        `<dt>Code</dt><dd>${sh.code.toFixed(1)}% · ${fmtTok(dCd)} (no fixed cap here)</dd>` +
        `<dt>Math</dt><dd>${sh.math.toFixed(1)}% · ${fmtTok(dMa)}${checkOk ? ` (${epMa.toFixed(2)}× on 54B)` : ' (S1 54B cap N/A)'}</dd>` +
        `</dl>` +
        `<p>${noteHtml}</p>`;
    }

    render();
  }

  // ==================================================================
  // WIDGET 2: #w-context-ext (3 tabs: RoPE/YaRN, Shuffle, Spike Rewind)
  // ==================================================================
  function buildContextExt() {
    const fig = document.getElementById('w-context-ext');
    if (!fig) return;
    const cap = fig.querySelector('figcaption');

    const tabs = ['RoPE ABF & YaRN', 'Shuffle Variance', 'Spike Rewind Cost'];
    let tabIdx = 0;

    // Tab 1 state (default: 4k -> 32k, base 2M, s=1.0; avoids #ex3 exact config)
    const bases = D.context.bases;
    const ctxOpts = [4096, 8192, 16384, 32768, 65536];
    const scaleOpts = [1.0, 1.5, 2.0, 4.0];
    let t1 = { baseIdx: 5, ctxIdx: 3, scaleIdx: 0 }; // 2M, 32k, s=1.0

    // Tab 2 state
    const bsList = D.shuffle.sweepB.map(r => r.batchSize);
    let t2 = { bsIdx: 2 }; // B = 16

    // Tab 3 state (default: 60 min, 250 batches, 14,000 tok/s/GPU; avoids #ex2 exact config)
    let t3 = { ckptMin: 60, skipBatches: 250, tpsGpu: 14000 };

    const tabRow = document.createElement('div');
    tabRow.className = 'btn-row';
    tabRow.setAttribute('role', 'tablist');
    const tabBtns = tabs.map((nm, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = `ce-tab-${i}`;
      b.setAttribute('role', 'tab');
      b.textContent = nm;
      b.addEventListener('click', () => {
        tabIdx = i;
        setBtnGroup(tabBtns, i);
        panels.forEach((p, j) => { p.style.display = j === i ? '' : 'none'; });
        render();
      });
      tabRow.appendChild(b);
      return b;
    });
    setBtnGroup(tabBtns, 0);

    const panels = tabs.map(() => {
      const div = document.createElement('div');
      div.className = 'row';
      div.style.marginTop = '10px';
      return div;
    });
    panels[1].style.display = 'none';
    panels[2].style.display = 'none';

    function makeCtrl(id, html, min, max, step, val, cb) {
      const lab = document.createElement('label');
      const sp = document.createElement('span');
      sp.innerHTML = html;
      const inp = document.createElement('input');
      inp.type = 'range';
      inp.id = id;
      inp.min = String(min);
      inp.max = String(max);
      inp.step = String(step);
      inp.value = String(val);
      const out = document.createElement('output');
      out.setAttribute('for', id);
      inp.addEventListener('input', () => { cb(parseFloat(inp.value)); render(); });
      lab.appendChild(sp);
      lab.appendChild(inp);
      lab.appendChild(out);
      return { lab, inp, out };
    }

    // Panel 0 controls (RoPE ABF & YaRN)
    const cBase = makeCtrl('ce-base', 'RoPE base <i>θ</i>', 0, bases.length - 1, 1, t1.baseIdx, v => { t1.baseIdx = Math.round(v); });
    const cCtx = makeCtrl('ce-ctx', 'Train ctx <i>L</i><sub>train</sub>', 0, ctxOpts.length - 1, 1, t1.ctxIdx, v => { t1.ctxIdx = Math.round(v); });
    const cSc = makeCtrl('ce-scale', 'YaRN scale <i>s</i>', 0, scaleOpts.length - 1, 1, t1.scaleIdx, v => { t1.scaleIdx = Math.round(v); });
    panels[0].append(cBase.lab, cCtx.lab, cSc.lab);

    // Panel 1 controls (Shuffle Variance)
    const cBs = makeCtrl('ce-bs', 'Batch size <i>B</i>', 0, bsList.length - 1, 1, t2.bsIdx, v => { t2.bsIdx = Math.round(v); });
    panels[1].append(cBs.lab);

    // Panel 2 controls (Spike Rewind Cost)
    const cCk = makeCtrl('ce-ckpt', 'Checkpoint gap (min)', 15, 180, 15, t3.ckptMin, v => { t3.ckptMin = v; });
    const cSk = makeCtrl('ce-skip', 'Skipped batches', 100, 600, 50, t3.skipBatches, v => { t3.skipBatches = v; });
    const cTp = makeCtrl('ce-tps', 'Throughput (tok/s/GPU)', 10000, 16000, 200, t3.tpsGpu, v => { t3.tpsGpu = v; });
    panels[2].append(cCk.lab, cSk.lab, cTp.lab);

    const split = document.createElement('div');
    split.className = 'split';
    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 640 286', role: 'img', 'aria-label': 'Interactive mid-training extension, shuffling variance, and spike rewind explorer' });
    scroll.appendChild(svg);
    const readout = document.createElement('div');
    readout.className = 'readout';
    split.append(scroll, readout);

    cap.after(tabRow);
    tabRow.after(panels[0]);
    panels[0].after(panels[1]);
    panels[1].after(panels[2]);
    panels[2].after(split);

    function renderRope() {
      const base = bases[t1.baseIdx];
      const origCtx = ctxOpts[t1.ctxIdx];
      const scale = scaleOpts[t1.scaleIdx];
      const effCtx = origCtx * scale;
      cBase.out.textContent = base >= 1e6 ? `${base / 1e6}M` : `${base / 1e3}k`;
      cCtx.out.textContent = `${origCtx / 1024}k`;
      cSc.out.textContent = `${scale.toFixed(1)}×`;

      const raw = ropeWavelengths(128, base);
      const yr = yarnWavelengths(128, base, scale, origCtx);
      const slowCount = yr.wl.filter(w => w > effCtx).length;
      const attnRatio = Math.pow(effCtx / 4096, 2);

      // Axes
      const x0 = 62, y0 = 36, w = 548, h = 198;
      const lMin = Math.log10(4), lMax = Math.log10(2e8);
      const X = k => x0 + (k / 63) * w;
      const Y = v => y0 + h - ((Math.min(lMax, Math.max(lMin, Math.log10(v))) - lMin) / (lMax - lMin)) * h;

      el('rect', { x: x0, y: y0, width: w, height: h, fill: K.bg, stroke: K.grid }, svg);
      [10, 1000, 1e5, 1e7].forEach(val => {
        const py = Y(val);
        el('line', { x1: x0, y1: py, x2: x0 + w, y2: py, stroke: K.grid, 'stroke-width': 1 }, svg);
        const lbl = val >= 1e6 ? `${val / 1e6}M` : (val >= 1e3 ? `${val / 1e3}k` : String(val));
        svgText(svg, x0 - 8, py + 4, lbl, { anchor: 'end', size: 10.5, color: K.dim, mono: true });
      });
      [0, 16, 32, 48, 63].forEach(k => {
        svgText(svg, X(k), y0 + h + 16, String(k), { anchor: 'middle', size: 10.5, color: K.dim, mono: true });
      });
      svgRich(svg, x0 + w / 2, y0 + h + 36, ['Dimension pair index k (d', { sub: 'head' }, ' = 128, 64 pairs)'], { anchor: 'middle', size: 11.4, color: K.muted });
      svgRich(svg, x0 + w / 2, 20, ['RoPE wavelength spectrum (base = ' + cBase.out.textContent + ', L', { sub: 'eff' }, ' = ' + (effCtx / 1024) + 'k)'], { anchor: 'middle', size: 12.2, color: K.fg, bold: true });

      // YaRN shading bands if scale > 1
      if (scale > 1.0 && isFinite(yr.rHigh) && isFinite(yr.rLow)) {
        const xH = Math.max(x0, Math.min(x0 + w, X(yr.rHigh)));
        const xL = Math.max(x0, Math.min(x0 + w, X(yr.rLow)));
        el('rect', { x: x0, y: y0, width: xH - x0, height: h, fill: K.ok, 'fill-opacity': 0.08 }, svg);
        el('rect', { x: xH, y: y0, width: Math.max(0, xL - xH), height: h, fill: K.hi, 'fill-opacity': 0.08 }, svg);
        el('rect', { x: xL, y: y0, width: x0 + w - xL, height: h, fill: K.data, 'fill-opacity': 0.08 }, svg);
      }

      // Context line
      const yCtx = Y(effCtx);
      el('line', { x1: x0, y1: yCtx, x2: x0 + w, y2: yCtx, stroke: K.hi, 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }, svg);
      svgRich(svg, x0 + 8, yCtx - 10, ['L', { sub: 'eff' }, ' = ' + (effCtx / 1024) + 'k'], { size: 10.6, color: K.hi, mono: true });

      // Curves
      const pRaw = raw.map((v, k) => `${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
      el('polyline', { points: pRaw, fill: 'none', stroke: K.base, 'stroke-width': 2.2 }, svg);
      if (scale > 1.0) {
        const pY = yr.wl.map((v, k) => `${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
        el('polyline', { points: pY, fill: 'none', stroke: K.cand, 'stroke-width': 2.5, 'stroke-dasharray': '6 3' }, svg);
      }

      readout.innerHTML =
        `<p class="big">${slowCount} / 64 slow pairs</p>` +
        `<dl>` +
        `<dt>Effective length</dt><dd>${effCtx.toLocaleString()} tokens (${effCtx / 1024}k)</dd>` +
        `<dt>Slowest λ (k=63)</dt><dd>${Math.round(yr.wl[63]).toLocaleString()} tokens</dd>` +
        `<dt>Attention (S/4k)²</dt><dd>${attnRatio.toLocaleString()}×</dd>` +
        `<dt>YaRN temp √(1/t)</dt><dd>${yr.mscale.toFixed(4)}</dd>` +
        `</dl>` +
        `<p>Pairs with wavelength above <i>L</i><sub>eff</sub> complete fewer than one full rotation inside the window. At <i>θ</i> = 10M, SmolLM3 reported GSM8k degradation despite higher RULER scores (p. 112).</p>`;
    }

    function renderShuffle() {
      const rows = D.shuffle.sweepB;
      const sel = rows[t2.bsIdx];
      cBs.out.textContent = `B = ${sel.batchSize}`;

      const x0 = 64, y0 = 40, w = 540, h = 190, maxV = 2.6;
      const Y = v => y0 + h - (Math.min(maxV, v) / maxV) * h;
      el('rect', { x: x0, y: y0, width: w, height: h, fill: K.bg, stroke: K.grid }, svg);
      [0, 0.5, 1.0, 1.5, 2.0, 2.5].forEach(v => {
        el('line', { x1: x0, y1: Y(v), x2: x0 + w, y2: Y(v), stroke: K.grid, 'stroke-width': 1 }, svg);
        svgText(svg, x0 - 8, Y(v) + 4, v.toFixed(1), { anchor: 'end', size: 10.5, color: K.dim, mono: true });
      });
      svgText(svg, x0 + w / 2, 22, 'Batch-mean variance: document-level vs sequence-level shuffle', { anchor: 'middle', size: 12.2, color: K.fg, bold: true });

      const slotW = w / rows.length;
      rows.forEach((r, i) => {
        const cx = x0 + i * slotW + slotW / 2;
        const on = i === t2.bsIdx;
        if (on) el('rect', { x: cx - 40, y: y0 + 2, width: 80, height: h - 4, fill: K.hi, 'fill-opacity': 0.08, stroke: K.hi, 'stroke-width': 1.4 }, svg);
        const hD = Y(0) - Y(r.docVar);
        const hS = Y(0) - Y(r.seqVar);
        el('rect', { x: cx - 26, y: Y(r.docVar), width: 24, height: Math.max(2, hD), rx: 2, fill: K.spike, 'fill-opacity': on ? 0.95 : 0.65 }, svg);
        el('rect', { x: cx + 2, y: Y(r.seqVar), width: 24, height: Math.max(2, hS), rx: 2, fill: K.ok, 'fill-opacity': on ? 0.95 : 0.65 }, svg);
        svgText(svg, cx, y0 + h + 18, `B=${r.batchSize}`, { anchor: 'middle', size: 11.2, color: on ? K.hi : K.muted, mono: true, bold: on });
        svgText(svg, cx, Y(r.docVar) - 6, `${r.ratio.toFixed(1)}×`, { anchor: 'middle', size: 10.5, color: on ? K.hi : K.muted, mono: true });
      });
      svgRich(svg, x0 + w / 2, y0 + h + 38, ['Numbers above bars show var', { sub: 'doc' }, ' / var', { sub: 'seq' }, ' ratio (8 epochs, window.CH05)'], { anchor: 'middle', size: 11, color: K.dim });

      readout.innerHTML =
        `<p class="big">${sel.ratio.toFixed(1)}× variance ratio</p>` +
        `<dl>` +
        `<dt>Batch size B</dt><dd>${sel.batchSize} sequences</dd>` +
        `<dt>Doc-level var</dt><dd>${sel.docVar.toFixed(4)}</dd>` +
        `<dt>Seq-level var</dt><dd>${sel.seqVar.toFixed(4)}</dd>` +
        `<dt>30-seed B=16</dt><dd>${D.shuffle.meanRatio30} ± ${D.shuffle.seRatio30}×</dd>` +
        `</dl>` +
        `<p>Increasing batch size shrinks sequence-shuffled variance rapidly (near 1/<i>B</i>), while long contiguous boilerplate files resist averaging under document-level shuffling.</p>`;
    }

    function renderRewind() {
      const nGpus = 384;
      const gbs = 2359296; // 576 * 4096 (SmolLM3 2.36M tokens, p. 92)
      const totalTps = nGpus * t3.tpsGpu;
      const ckptHr = t3.ckptMin / 60;
      const ckptToks = totalTps * ckptHr * 3600;
      const skipToks = t3.skipBatches * gbs;

      const ckptGpuHr = nGpus * ckptHr;

      // Skipped batches are never trained on, so they cost data but no compute.
      const totToks = ckptToks;
      const totGpuHr = ckptGpuHr;
      const pctOf1T = (100 * totToks) / 1e12;
      const marathonDays = 11e12 / totalTps / 86400;

      cCk.out.textContent = `${t3.ckptMin} min`;
      cSk.out.textContent = `${t3.skipBatches}`;
      cTp.out.textContent = `${(t3.tpsGpu / 1000).toFixed(1)}k`;

      const x0 = 56, y0 = 52, w = 528;
      svgText(svg, 320, 24, 'Wasted compute from one rewind-and-skip recovery (384 H100s)', { anchor: 'middle', size: 12.2, color: K.fg, bold: true });

      const maxB = Math.max(60, (totToks / 1e9) * 1.15);
      const wCk = (ckptToks / 1e9 / maxB) * w;

      svgText(svg, x0, y0 + 10, `Lost progress: ${(totToks / 1e9).toFixed(2)}B tokens (${pctOf1T.toFixed(2)}% of 1T)`, { size: 11.8, color: K.fg });
      el('rect', { x: x0, y: y0 + 22, width: w, height: 34, rx: 5, fill: '#151924', stroke: K.grid }, svg);
      el('rect', { x: x0, y: y0 + 22, width: Math.max(2, wCk), height: 34, rx: 4, fill: K.lr, 'fill-opacity': 0.88 }, svg);

      if (wCk >= 52) {
        svgText(svg, x0 + wCk / 2, y0 + 44, 'Rewind', { anchor: 'middle', size: 11, color: '#0b0d12', bold: true });
      }
      svgText(svg, x0, y0 + 74, `Skipped data (no compute): ${(skipToks / 1e9).toFixed(2)}B tokens`, { size: 10.8, color: K.spike });

      // Comparison bar: 1T TP=2 bug restart vs current rewind
      const by2 = y0 + 102;
      svgText(svg, x0, by2, 'Scale comparison: 1.0T restart vs this rewind', { size: 11.6, color: K.muted });
      const wTot = Math.max(3, (totToks / 1e12) * w);
      el('rect', { x: x0, y: by2 + 16, width: w, height: 22, rx: 4, fill: K.data, 'fill-opacity': 0.72 }, svg);
      svgText(svg, x0 + w / 2, by2 + 31, '1,000B tokens (1.0T restart)', { anchor: 'middle', size: 11, color: '#0b0d12', bold: true });
      el('rect', { x: x0, y: by2 + 48, width: w, height: 22, rx: 4, fill: '#151924', stroke: K.grid }, svg);
      el('rect', { x: x0, y: by2 + 48, width: wTot, height: 22, rx: 4, fill: K.ok }, svg);
      svgText(svg, x0 + Math.min(w - 130, wTot + 8), by2 + 63, `${(totToks / 1e9).toFixed(2)}B lost`, { size: 11, color: K.ok, mono: true });

      svgText(svg, 320, 260, `At ${t3.tpsGpu.toLocaleString()} tok/s/GPU, 11T tokens takes ${marathonDays.toFixed(1)} days on 384 H100s.`, { anchor: 'middle', size: 11.2, color: K.muted });

      readout.innerHTML =
        `<p class="big">${Math.round(totGpuHr).toLocaleString()} H100-h</p>` +
        `<dl>` +
        `<dt>Rewind waste</dt><dd>${(ckptToks / 1e9).toFixed(2)}B tok (${Math.round(ckptGpuHr)} H100-h)</dd>` +
        `<dt>Skipped data</dt><dd>${(skipToks / 1e9).toFixed(3)}B tok (0 H100-h)</dd>` +
        `<dt>Share of 1T</dt><dd>${pctOf1T.toFixed(3)}%</dd>` +
        `<dt>Total cluster</dt><dd>${(totalTps / 1e6).toFixed(3)}M tok/s</dd>` +
        `</dl>` +
        `<p>The checkpoint gap sets the cost of a spike. Skipped batches are never trained on, so they lose a little data and no compute.</p>`;
    }

    function render() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      if (tabIdx === 0) renderRope();
      else if (tabIdx === 1) renderShuffle();
      else renderRewind();
    }

    render();
  }

  buildDataMix();
  buildContextExt();
}());
