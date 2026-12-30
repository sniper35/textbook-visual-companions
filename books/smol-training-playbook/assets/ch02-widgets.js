/* Interactive SVG widgets for The Smol Training Playbook, Chapter 2.
 *   #w-kv-cache    MHA / GQA / MLA / MQA KV-cache memory curves across S, B, and precision (pp. 23-26)
 *   #w-rope-rnope  RoPE wavelength spectrum, ABF base scaling, YaRN ramp, and 36-layer RNoPE strip (pp. 41-47)
 *
 * Exact mathematical parity with code/ch02_examples.py and window.CH02.
 * Every colored SVG <text> sets inline style="fill: ..." to override companion.css line 218.
 */
(function () {
  'use strict';

  const D = window.CH02;
  const COL = {
    bg: '#0b0d12',
    grid: '#1d222c',
    axis: '#6d6b63',
    fg: '#ece8dd',
    muted: '#a39f91',
    base: '#58C4DD',
    cand: '#5CD0B3',
    lr: '#F0AC5F',
    loss: '#FF862F',
    spike: '#FC6255',
    ok: '#83C167',
    data: '#9A72AC',
    pref: '#FF729F',
    hi: '#F4D345',
    mem: '#C55F73',
  };

  function kvParamsPerToken(kind, nLayers, dHead, nQ, nKv, mlaFactor) {
    if (kind === 'mha') return 2 * nQ * nLayers * dHead;
    if (kind === 'mqa') return 2 * 1 * nLayers * dHead;
    if (kind === 'gqa') return 2 * nKv * nLayers * dHead;
    if (kind === 'mla') return (mlaFactor || 4.5) * nLayers * dHead;
    return 0;
  }

  function kvGiB(kind, batch, seqLen, bytesPerElem, preset, gqaKv) {
    const perTok = kvParamsPerToken(kind, preset.n_layers, preset.d_head, preset.n_q, gqaKv, preset.mla_factor);
    return batch * seqLen * bytesPerElem * perTok / Math.pow(1024, 3);
  }

  function fmtGiB(v) {
    if (v >= 100) return `${v.toFixed(1)} GiB`;
    if (v >= 10) return `${v.toFixed(2)} GiB`;
    if (v >= 0.1) return `${v.toFixed(3)} GiB`;
    return `${(v * 1024).toFixed(1)} MiB`;
  }

  function fmtSeq(s) {
    return s >= 1024 ? `${s / 1024}k` : String(s);
  }

  function fmtLen(v) {
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(v >= 1e4 ? 0 : 1)}k`;
    return v.toFixed(1);
  }

  function ropeOmega(dHead, base) {
    const half = dHead / 2;
    const out = [];
    for (let k = 0; k < half; k++) out.push(Math.pow(base, -k / half));
    return out;
  }

  function yarnFreqs(dHead, base, scale, origCtx, betaLow, betaHigh) {
    const omega = ropeOmega(dHead, base);
    const out = [];
    let extrap = 0, ramp = 0, interp = 0;
    for (let k = 0; k < omega.length; k++) {
      const lam = 2 * Math.PI / omega[k];
      const rot = origCtx / lam;
      let gamma = (rot - betaLow) / (betaHigh - betaLow);
      if (gamma <= 0) { gamma = 0; interp++; }
      else if (gamma >= 1) { gamma = 1; extrap++; }
      else { ramp++; }
      out.push(gamma * omega[k] + (1 - gamma) * (omega[k] / scale));
    }
    return { freqs: out, extrap, ramp, interp };
  }

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // Expose pure formulas for Node parity verification.
  window.CH02_WIDGET_MATH = { kvParamsPerToken, kvGiB, ropeOmega, yarnFreqs };

  // ------------------------------------------------------------------ Widget 1: KV-cache explorer
  function initKvWidget() {
    const root = document.getElementById('w-kv-cache');
    if (!root || !D) return;

    const presets = D.presets;
    const seqSteps = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
    const batchSteps = [1, 2, 4, 8, 16, 32, 64];
    const kvOpts = [1, 2, 4, 8, 16];

    const state = {
      presetId: 'llama31_8b',
      prec: 2,
      seqIdx: 3, // 8192
      batchIdx: 0, // 1
      gqaKv: 8,
    };

    const getPreset = () => presets.find(p => p.id === state.presetId) || presets[2];

    const presetBtns = root.querySelectorAll('[data-kv-preset]');
    const precBtns = root.querySelectorAll('[data-kv-prec]');
    const seqSlider = root.querySelector('#kv-seq-slider');
    const seqOut = root.querySelector('#kv-seq-out');
    const batchSlider = root.querySelector('#kv-batch-slider');
    const batchOut = root.querySelector('#kv-batch-out');
    const gqaBtns = root.querySelectorAll('[data-kv-gqa]');
    const svgWrap = root.querySelector('#kv-svg-wrap');
    const readout = root.querySelector('#kv-readout');

    function setActive(btns, attr, val) {
      btns.forEach(b => {
        const hit = String(b.getAttribute(attr)) === String(val);
        b.setAttribute('aria-pressed', hit ? 'true' : 'false');
        b.classList.toggle('on', hit);
      });
    }

    function render() {
      const preset = getPreset();
      const seqLen = seqSteps[state.seqIdx];
      const batch = batchSteps[state.batchIdx];
      const gqaKv = Math.min(state.gqaKv, preset.n_q);
      const bpe = state.prec;

      if (seqOut) seqOut.textContent = fmtSeq(seqLen);
      if (batchOut) batchOut.textContent = String(batch);
      setActive(presetBtns, 'data-kv-preset', state.presetId);
      setActive(precBtns, 'data-kv-prec', state.prec);
      setActive(gqaBtns, 'data-kv-gqa', gqaKv);

      const mha = kvGiB('mha', batch, seqLen, bpe, preset, gqaKv);
      const gqa = kvGiB('gqa', batch, seqLen, bpe, preset, gqaKv);
      const mla = kvGiB('mla', batch, seqLen, bpe, preset, gqaKv);
      const mqa = kvGiB('mqa', batch, seqLen, bpe, preset, gqaKv);
      const gqaPerTokKiB = bpe * kvParamsPerToken('gqa', preset.n_layers, preset.d_head, preset.n_q, gqaKv, preset.mla_factor) / 1024;
      const ratioVsMha = mha / Math.max(gqa, 1e-12);

      // SVG log-log chart: x = seq (1k..128k), y = GiB (0.01..1000)
      const W = 680, H = 340, padL = 62, padR = 24, padT = 30, padB = 56;
      const pw = W - padL - padR, ph = H - padT - padB;
      const xMin = Math.log10(1024), xMax = Math.log10(131072);
      const yMin = -2, yMax = 3; // 0.01 GiB .. 1000 GiB
      const X = s => padL + (Math.log10(s) - xMin) / (xMax - xMin) * pw;
      const Y = v => padT + ph - (Math.max(yMin, Math.min(yMax, Math.log10(Math.max(v, 1e-6)))) - yMin) / (yMax - yMin) * ph;

      const yTicks = [0.01, 0.1, 1, 10, 100, 1000];
      let out = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="KV-cache memory versus sequence length on log-log axes">`;
      out += `<rect x="0" y="0" width="${W}" height="${H}" rx="8" fill="${COL.bg}"/>`;

      // Grid and ticks
      yTicks.forEach(tv => {
        const py = Y(tv);
        out += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="${COL.grid}" stroke-width="1"/>`;
        const lbl = String(tv);
        out += `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" style="fill:${COL.muted};font-family:var(--mono);font-size:11px">${lbl}</text>`;
      });
      seqSteps.forEach(sv => {
        const px = X(sv);
        out += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + ph}" stroke="${COL.grid}" stroke-width="1"/>`;
        out += `<text x="${px.toFixed(1)}" y="${padT + ph + 17}" text-anchor="middle" style="fill:${COL.muted};font-family:var(--mono);font-size:11px">${fmtSeq(sv)}</text>`;
      });

      // Hardware budget reference lines (in GiB; stagger labels vertically/horizontally)
      const hwLines = [
        { v: 16, label: '16 GiB edge', col: COL.data, lx: padL + 6, dy: 12 },
        { v: 24, label: '24 GiB GPU', col: COL.lr, lx: padL + 108, dy: -4 },
        { v: 80, label: '80 GiB H100', col: COL.spike, lx: padL + 6, dy: -4 },
      ];
      hwLines.forEach(hw => {
        const py = Y(hw.v);
        out += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="${hw.col}" stroke-width="1.1" stroke-dasharray="4 4" opacity="0.7"/>`;
        out += `<text x="${hw.lx}" y="${(py + hw.dy).toFixed(1)}" text-anchor="start" style="fill:${hw.col};font-size:10.5px">${esc(hw.label)}</text>`;
      });

      // Curves
      const curves = [
        { kind: 'mha', name: 'MHA', col: COL.base, val: mha, dash: '' },
        { kind: 'gqa', name: `GQA-${gqaKv}`, col: COL.cand, val: gqa, dash: '' },
        { kind: 'mla', name: 'MLA', col: COL.mem, val: mla, dash: '6 3' },
        { kind: 'mqa', name: 'MQA', col: COL.ok, val: mqa, dash: '2 3' },
      ];
      const curX = X(seqLen);
      out += `<line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + ph}" stroke="${COL.hi}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.8"/>`;

      curves.forEach(cv => {
        const pts = seqSteps.map(sv => `${X(sv).toFixed(1)},${Y(kvGiB(cv.kind, batch, sv, bpe, preset, gqaKv)).toFixed(1)}`).join(' ');
        out += `<polyline fill="none" stroke="${cv.col}" stroke-width="2.4" ${cv.dash ? `stroke-dasharray="${cv.dash}"` : ''} points="${pts}"/>`;
        const cy = Y(cv.val);
        out += `<circle cx="${curX.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${cv.col}" stroke="${COL.bg}" stroke-width="1.2"/>`;
      });

      // Axes border and labels
      out += `<line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      out += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ph}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      out += `<text x="${padL + pw / 2}" y="${H - 22}" text-anchor="middle" style="fill:${COL.fg};font-size:12px">Sequence length S (tokens, log scale)</text>`;
      out += `<text transform="translate(18,${padT + ph / 2}) rotate(-90)" text-anchor="middle" style="fill:${COL.fg};font-size:12px">Total KV-cache (GiB, log scale)</text>`;

      // Top inline legend
      let lx = padL;
      curves.forEach(cv => {
        out += `<line x1="${lx}" y1="14" x2="${lx + 16}" y2="14" stroke="${cv.col}" stroke-width="2.6" ${cv.dash ? `stroke-dasharray="${cv.dash}"` : ''}/>`;
        out += `<text x="${lx + 21}" y="18" text-anchor="start" style="fill:${cv.col};font-size:11.5px;font-weight:600">${esc(cv.name)}</text>`;
        lx += 94;
      });
      out += `<text x="${W - padR}" y="18" text-anchor="end" style="fill:${COL.hi};font-family:var(--mono);font-size:11px">S = ${fmtSeq(seqLen)} · B = ${batch}</text>`;
      out += '</svg>';
      if (svgWrap) svgWrap.innerHTML = out;

      if (readout) {
        const fitMsg = gqa > 80
          ? 'Exceeds an 80 GiB H100 even before model weights.'
          : gqa > 24
            ? 'Needs >24 GiB: fits an 80 GiB H100 alongside small weights.'
            : gqa > 16
              ? 'Fits a 24 GiB GPU tightly; leaves no room on 16 GiB edge RAM.'
              : 'Fits inside 16 GiB RAM (remember weights and activations also need room).';
        readout.innerHTML = `
          <div class="big">${fmtGiB(gqa)}</div>
          <p><strong>${esc(preset.name)}</strong> with GQA-${gqaKv} at <i>S</i> = ${seqLen.toLocaleString()}, <i>B</i> = ${batch} (${bpe === 2 ? 'BF16/FP16' : bpe === 1 ? 'FP8' : 'INT4'}).</p>
          <dl>
            <dt>MHA (${preset.n_q} KV)</dt><dd style="color:${COL.base}">${fmtGiB(mha)}</dd>
            <dt>GQA (${gqaKv} KV)</dt><dd style="color:${COL.cand}">${fmtGiB(gqa)} (${ratioVsMha.toFixed(1)}× cut)</dd>
            <dt>MLA (4.5 d<sub>h</sub>)</dt><dd style="color:${COL.mem}">${fmtGiB(mla)} (≡ 2.25 KV)</dd>
            <dt>MQA (1 KV)</dt><dd style="color:${COL.ok}">${fmtGiB(mqa)}</dd>
            <dt>GQA per token</dt><dd>${gqaPerTokKiB.toFixed(2)} KiB/tok</dd>
          </dl>
          <p>${esc(fitMsg)}</p>
          <p style="font-size:12.5px">${esc(preset.note)}</p>`;
      }
    }

    presetBtns.forEach(b => b.addEventListener('click', () => {
      state.presetId = b.getAttribute('data-kv-preset');
      const pr = getPreset();
      state.gqaKv = Math.min(pr.n_kv, pr.n_q, 16);
      render();
    }));
    precBtns.forEach(b => b.addEventListener('click', () => {
      state.prec = Number(b.getAttribute('data-kv-prec'));
      render();
    }));
    gqaBtns.forEach(b => b.addEventListener('click', () => {
      state.gqaKv = Number(b.getAttribute('data-kv-gqa'));
      render();
    }));
    if (seqSlider) seqSlider.addEventListener('input', () => {
      state.seqIdx = Number(seqSlider.value);
      render();
    });
    if (batchSlider) batchSlider.addEventListener('input', () => {
      state.batchIdx = Number(batchSlider.value);
      render();
    });
    render();
  }

  // ------------------------------------------------------------------ Widget 2: RoPE / ABF / YaRN / RNoPE explorer
  function initRopeWidget() {
    const root = document.getElementById('w-rope-rnope');
    if (!root || !D) return;

    const baseOpts = [10000, 50000, 500000, 1000000, 5000000];
    const ctxOpts = [4096, 32768, 65536, 131072];

    const state = {
      method: 'yarn',
      dHead: 128,
      baseIdx: 0, // 10k default for YaRN; ABF shows higher base
      ctxIdx: 1, // 32k
      rnope: 'every4',
    };

    const methBtns = root.querySelectorAll('[data-rp-method]');
    const dimBtns = root.querySelectorAll('[data-rp-dim]');
    const baseSlider = root.querySelector('#rp-base-slider');
    const baseOut = root.querySelector('#rp-base-out');
    const ctxBtns = root.querySelectorAll('[data-rp-ctx]');
    const rnopeBtns = root.querySelectorAll('[data-rp-rnope]');
    const svgWrap = root.querySelector('#rp-svg-wrap');
    const readout = root.querySelector('#rp-readout');

    function setActive(btns, attr, val) {
      btns.forEach(b => {
        const hit = String(b.getAttribute(attr)) === String(val);
        b.setAttribute('aria-pressed', hit ? 'true' : 'false');
        b.classList.toggle('on', hit);
      });
    }

    function render() {
      const dHead = state.dHead;
      const half = dHead / 2;
      const targetCtx = ctxOpts[state.ctxIdx];
      const base = baseOpts[state.baseIdx];
      const origCtx = 4096;
      const scale = Math.max(1, targetCtx / origCtx);

      if (baseOut) baseOut.textContent = base >= 1e6 ? `${base / 1e6}M` : `${base / 1e3}k`;
      setActive(methBtns, 'data-rp-method', state.method);
      setActive(dimBtns, 'data-rp-dim', dHead);
      setActive(ctxBtns, 'data-rp-ctx', targetCtx);
      setActive(rnopeBtns, 'data-rp-rnope', state.rnope);

      const refOm = ropeOmega(dHead, 10000);
      const refLam = refOm.map(w => 2 * Math.PI / w);

      let activeOm, yarnInfo = null;
      if (state.method === 'rope') {
        activeOm = ropeOmega(dHead, 10000);
      } else if (state.method === 'abf') {
        activeOm = ropeOmega(dHead, base);
      } else {
        yarnInfo = yarnFreqs(dHead, base, scale, origCtx, 1.0, 32.0);
        activeOm = yarnInfo.freqs;
      }
      const activeLam = activeOm.map(w => 2 * Math.PI / w);
      const underRotated = activeLam.filter(l => l > targetCtx).length;

      // SVG plot: upper wavelength spectrum + lower 36-layer RNoPE pattern strip
      const W = 680, H = 356, padL = 62, padR = 24, padT = 30, plotH = 210;
      const pw = W - padL - padR;
      const X = k => padL + (k / (half - 1)) * pw;
      const yMin = 0, yMax = 7.2; // 1 .. ~15.8M tokens
      const Y = lam => padT + plotH - (Math.max(yMin, Math.min(yMax, Math.log10(Math.max(lam, 1)))) - yMin) / (yMax - yMin) * plotH;

      let out = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="RoPE wavelength spectrum across dimension pairs and 36-layer RNoPE map">`;
      out += `<rect x="0" y="0" width="${W}" height="${H}" rx="8" fill="${COL.bg}"/>`;

      // YaRN shaded zone bands if active
      if (yarnInfo) {
        const xEx = X(Math.max(0, yarnInfo.extrap - 0.5));
        const xRa = X(Math.min(half - 1, yarnInfo.extrap + yarnInfo.ramp - 0.5));
        if (xEx > padL) {
          out += `<rect x="${padL}" y="${padT}" width="${(xEx - padL).toFixed(1)}" height="${plotH}" fill="${COL.ok}" opacity="0.09"/>`;
          out += `<text x="${((padL + xEx) / 2).toFixed(1)}" y="${padT + 14}" text-anchor="middle" style="fill:${COL.ok};font-size:10px">Extrap.</text>`;
        }
        if (xRa > xEx) {
          out += `<rect x="${xEx.toFixed(1)}" y="${padT}" width="${(xRa - xEx).toFixed(1)}" height="${plotH}" fill="${COL.hi}" opacity="0.09"/>`;
          out += `<text x="${((xEx + xRa) / 2).toFixed(1)}" y="${padT + 14}" text-anchor="middle" style="fill:${COL.hi};font-size:10px">Ramp</text>`;
        }
        if (W - padR > xRa) {
          out += `<rect x="${xRa.toFixed(1)}" y="${padT}" width="${(W - padR - xRa).toFixed(1)}" height="${plotH}" fill="${COL.data}" opacity="0.09"/>`;
          out += `<text x="${((xRa + W - padR) / 2).toFixed(1)}" y="${padT + 14}" text-anchor="middle" style="fill:${COL.data};font-size:10px">Interp.</text>`;
        }
      }

      // Grid lines
      [1, 10, 100, 1000, 10000, 100000, 1000000, 10000000].forEach(tv => {
        const py = Y(tv);
        out += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="${COL.grid}" stroke-width="1"/>`;
        const lbl = tv >= 1e6 ? `${tv / 1e6}M` : tv >= 1e3 ? `${tv / 1e3}k` : String(tv);
        out += `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" style="fill:${COL.muted};font-family:var(--mono);font-size:10.5px">${lbl}</text>`;
      });

      const xTicks = dHead === 128 ? [0, 16, 32, 48, 63] : [0, 8, 16, 24, 31];
      xTicks.forEach(k => {
        const px = X(k);
        out += `<text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" style="fill:${COL.muted};font-family:var(--mono);font-size:10.5px">${k}</text>`;
      });

      // Target context line (label on left where reference RoPE curve sits far below L)
      const ctxY = Y(targetCtx);
      out += `<line x1="${padL}" y1="${ctxY.toFixed(1)}" x2="${W - padR}" y2="${ctxY.toFixed(1)}" stroke="${COL.cand}" stroke-width="1.4" stroke-dasharray="5 4"/>`;
      out += `<text x="${padL + 8}" y="${(ctxY - 6).toFixed(1)}" text-anchor="start" style="fill:${COL.cand};font-size:10.5px">Target L = ${fmtSeq(targetCtx)}</text>`;

      // Reference RoPE base=10k curve & active curve
      const refPts = refLam.map((l, k) => `${X(k).toFixed(1)},${Y(l).toFixed(1)}`).join(' ');
      const actPts = activeLam.map((l, k) => `${X(k).toFixed(1)},${Y(l).toFixed(1)}`).join(' ');
      out += `<polyline fill="none" stroke="${COL.base}" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.7" points="${refPts}"/>`;
      out += `<polyline fill="none" stroke="${COL.lr}" stroke-width="2.6" points="${actPts}"/>`;

      out += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      out += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      out += `<text x="${padL + pw / 2}" y="${padT + plotH + 34}" text-anchor="middle" style="fill:${COL.fg};font-size:11.5px">Dimension pair index k (0 = fastest, ${half - 1} = slowest)</text>`;
      out += `<text transform="translate(18,${padT + plotH / 2}) rotate(-90)" text-anchor="middle" style="fill:${COL.fg};font-size:11.5px">Wavelength λ<tspan dy="3" font-size="9">k</tspan><tspan dy="-3"> (tok)</tspan></text>`;

      // Inline legend
      out += `<line x1="${padL}" y1="14" x2="${padL + 16}" y2="14" stroke="${COL.base}" stroke-width="2" stroke-dasharray="4 3"/>`;
      out += `<text x="${padL + 21}" y="18" style="fill:${COL.base};font-size:11px">Ref RoPE (10k)</text>`;
      out += `<line x1="${padL + 128}" y1="14" x2="${padL + 144}" y2="14" stroke="${COL.lr}" stroke-width="2.6"/>`;
      const activeLabel = state.method === 'rope' ? 'RoPE (10k)' : state.method === 'abf' ? `ABF (${fmtLen(base)})` : 'YaRN';
      out += `<text x="${padL + 149}" y="18" style="fill:${COL.lr};font-size:11px;font-weight:600">Active: ${esc(activeLabel)}</text>`;

      // Lower strip: 36 decoder layers (RNoPE pattern)
      const sy = 304, sw = (pw - 35 * 3) / 36, sh = 24;
      let nRope = 0, nNope = 0;
      out += `<text x="${padL}" y="${sy - 8}" style="fill:${COL.fg};font-size:11px">36-layer positional stack (gold = RoPE, teal = NoPE)</text>`;
      for (let l = 0; l < 36; l++) {
        let isNope = false;
        if (state.rnope === 'every4') isNope = ((l + 1) % 4 === 0);
        else if (state.rnope === 'every2') isNope = ((l + 1) % 2 === 0);
        else if (state.rnope === 'all_nope') isNope = true;
        if (isNope) nNope++; else nRope++;
        const bx = padL + l * (sw + 3);
        out += `<rect x="${bx.toFixed(1)}" y="${sy}" width="${sw.toFixed(1)}" height="${sh}" rx="2.5" fill="${isNope ? COL.cand : COL.lr}" opacity="0.88"/>`;
      }
      out += `<text x="${W - padR}" y="${sy + sh + 16}" text-anchor="end" style="fill:${COL.muted};font-family:var(--mono);font-size:10.5px">${nRope} RoPE / ${nNope} NoPE layers</text>`;
      out += `<text x="${padL}" y="${sy + sh + 16}" text-anchor="start" style="fill:${COL.muted};font-family:var(--mono);font-size:10.5px">Layer 0 → Layer 35</text>`;
      out += '</svg>';
      if (svgWrap) svgWrap.innerHTML = out;

      if (readout) {
        const methLabel = state.method === 'rope' ? 'Standard RoPE (base 10k)' : state.method === 'abf' ? `ABF (base ${fmtLen(base)})` : `YaRN (${scale.toFixed(0)}× ramp from 4k)`;
        readout.innerHTML = `
          <div class="big">${fmtLen(activeLam[activeLam.length - 1])} tok</div>
          <p>Slowest wavelength λ<sub>${half - 1}</sub> under <strong>${esc(methLabel)}</strong> at <i>d</i><sub>head</sub> = ${dHead}.</p>
          <dl>
            <dt>Fastest λ<sub>0</sub></dt><dd style="color:${COL.spike}">${fmtLen(activeLam[0])} tok</dd>
            <dt>Slowest λ<sub>${half - 1}</sub></dt><dd style="color:${COL.lr}">${fmtLen(activeLam[activeLam.length - 1])} tok</dd>
            <dt>Pairs with λ<sub>k</sub> &gt; L</dt><dd style="color:${COL.cand}">${underRotated} / ${half}</dd>
            <dt>RNoPE split</dt><dd>${nRope} RoPE · ${nNope} NoPE</dd>
            ${yarnInfo ? `<dt>YaRN bands</dt><dd style="color:${COL.hi}">${yarnInfo.extrap} / ${yarnInfo.ramp} / ${yarnInfo.interp}</dd>` : ''}
          </dl>
          <p>${yarnInfo ? 'YaRN bands show extrapolated / ramped / linearly interpolated dimension pairs (β<sub>low</sub> = 1, β<sub>high</sub> = 32).' : 'Switch to YaRN to separate high-frequency extrapolation from low-frequency linear scaling.'}</p>`;
      }
    }

    methBtns.forEach(b => b.addEventListener('click', () => {
      state.method = b.getAttribute('data-rp-method');
      if (state.method === 'abf' && state.baseIdx === 0) {
        state.baseIdx = 2; // jump to 500k so ABF contrast is immediately visible
        if (baseSlider) baseSlider.value = String(state.baseIdx);
      }
      render();
    }));
    dimBtns.forEach(b => b.addEventListener('click', () => {
      state.dHead = Number(b.getAttribute('data-rp-dim'));
      render();
    }));
    ctxBtns.forEach(b => b.addEventListener('click', () => {
      state.ctxIdx = ctxOpts.indexOf(Number(b.getAttribute('data-rp-ctx')));
      render();
    }));
    rnopeBtns.forEach(b => b.addEventListener('click', () => {
      state.rnope = b.getAttribute('data-rp-rnope');
      render();
    }));
    if (baseSlider) baseSlider.addEventListener('input', () => {
      state.baseIdx = Number(baseSlider.value);
      render();
    });
    render();
  }

  initKvWidget();
  initRopeWidget();
})();
