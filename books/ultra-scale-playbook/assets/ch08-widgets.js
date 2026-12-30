/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 8 interactive SVG widgets.
 * Two interactive explorers:
 *   1. #w-fp-inspector : Floating-Point Bit Inspector, ULP Ruler & Swamping / Loss-Scaling Explorer
 *   2. #w-fp8-scaling  : FP8 Quantization Granularity, Outlier Isolation & WGMMA Drift Comparator
 * Requires assets/ch08-data.js (window.CH08).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    fwd: '#58C4DD', bwd: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
    tp: '#D147BD', pp: '#ECABC1',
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

  function setPressed(btns, activeVal, attr) {
    btns.forEach(b => {
      const on = b.getAttribute(attr) === String(activeVal);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.classList.toggle('on', on);
    });
  }

  function fmtSci(v) {
    if (!Number.isFinite(v)) return Number.isNaN(v) ? 'NaN' : (v > 0 ? '+Inf' : '-Inf');
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 1e-3 && a < 1e5) return Number(v.toPrecision(6)).toString();
    return v.toExponential(4);
  }

  /* ================================================================
   * Exact IEEE-754 / OCP FP8 Bit Codec (matches ch08_examples.py)
   * ================================================================ */
  const FP_SPECS = {
    FP32: { label: 'FP32', e: 8, m: 23, bias: 127, hasInf: true },
    FP16: { label: 'FP16', e: 5, m: 10, bias: 15, hasInf: true },
    BF16: { label: 'BF16', e: 8, m: 7, bias: 127, hasInf: true },
    E4M3: { label: 'FP8 E4M3FN', e: 4, m: 3, bias: 7, hasInf: false },
    E5M2: { label: 'FP8 E5M2', e: 5, m: 2, bias: 15, hasInf: true },
  };

  function decodeBitsArray(bits, spec) {
    const sBit = bits[0];
    const eBits = bits.slice(1, 1 + spec.e);
    const mBits = bits.slice(1 + spec.e);
    let eVal = 0;
    for (let i = 0; i < eBits.length; i++) eVal = eVal * 2 + eBits[i];
    let mVal = 0;
    for (let i = 0; i < mBits.length; i++) mVal = mVal * 2 + mBits[i];

    const eMax = (1 << spec.e) - 1;
    const mMax = (1 << spec.m) - 1;
    const sign = sBit ? -1 : 1;
    const frac = mVal / Math.pow(2, spec.m);
    const minNormExp = 1 - spec.bias;

    if (eVal === eMax) {
      if (spec.hasInf) {
        if (mVal === 0) {
          return { kind: 'inf', value: sign * Infinity, sign, eVal, mVal, exp: eVal - spec.bias, ulp: NaN, frac };
        }
        return { kind: 'nan', value: NaN, sign, eVal, mVal, exp: eVal - spec.bias, ulp: NaN, frac };
      }
      if (mVal === mMax) {
        return { kind: 'nan', value: NaN, sign, eVal, mVal, exp: eVal - spec.bias, ulp: NaN, frac };
      }
      const exp = eVal - spec.bias;
      const value = sign * (1 + frac) * Math.pow(2, exp);
      const ulp = Math.pow(2, exp - spec.m);
      return { kind: 'normal', value, sign, eVal, mVal, exp, ulp, frac };
    }
    if (eVal === 0) {
      const value = sign * frac * Math.pow(2, minNormExp);
      const ulp = Math.pow(2, minNormExp - spec.m);
      return { kind: mVal === 0 ? 'zero' : 'subnormal', value, sign, eVal, mVal, exp: minNormExp, ulp, frac };
    }
    const exp = eVal - spec.bias;
    const value = sign * (1 + frac) * Math.pow(2, exp);
    const ulp = Math.pow(2, exp - spec.m);
    return { kind: 'normal', value, sign, eVal, mVal, exp, ulp, frac };
  }

  function makePresetBits(fmtKey, presetName) {
    const spec = FP_SPECS[fmtKey];
    const total = 1 + spec.e + spec.m;
    const bits = new Array(total).fill(0);
    const setField = (start, len, val) => {
      for (let i = 0; i < len; i++) {
        bits[start + len - 1 - i] = (val >>> i) & 1;
      }
    };
    const eMax = (1 << spec.e) - 1;
    const mMax = (1 << spec.m) - 1;

    if (presetName === 'one') {
      setField(1, spec.e, spec.bias);
    } else if (presetName === 'one_eps') {
      setField(1, spec.e, spec.bias);
      setField(1 + spec.e, spec.m, 1);
    } else if (presetName === 'max') {
      if (spec.hasInf) {
        setField(1, spec.e, eMax - 1);
        setField(1 + spec.e, spec.m, mMax);
      } else {
        setField(1, spec.e, eMax);
        setField(1 + spec.e, spec.m, mMax - 1);
      }
    } else if (presetName === 'min_norm') {
      setField(1, spec.e, 1);
    } else if (presetName === 'min_sub') {
      setField(1, spec.e, 0);
      setField(1 + spec.e, spec.m, 1);
    } else if (presetName === 'grad_small') {
      // Encode closest representable value to 1.25e-4 (exp = -13) or min_sub if out of range
      const targetExp = -13;
      const biased = targetExp + spec.bias;
      if (biased >= 1 && biased < eMax) {
        setField(1, spec.e, biased);
      } else {
        setField(1, spec.e, 0);
        setField(1 + spec.e, spec.m, 1);
      }
    }
    return bits;
  }

  /* ================================================================
   * Widget 1 (#w-fp-inspector): Bit Inspector & Swamping / Loss Scaling Lab
   * ================================================================ */
  function initFpInspector() {
    const fig = document.getElementById('w-fp-inspector');
    if (!fig) return;

    const state = {
      fmt: 'BF16',
      bits: makePresetBits('BF16', 'one'),
      logDelta: -3.0, // 10^-3 = 0.001
      lossScale: 1,
    };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Floating-point format">
          <button type="button" id="w1-fmt-FP32" data-fmt="FP32" aria-pressed="false">FP32</button>
          <button type="button" id="w1-fmt-FP16" data-fmt="FP16" aria-pressed="false">FP16</button>
          <button type="button" id="w1-fmt-BF16" data-fmt="BF16" aria-pressed="true" class="on">BF16</button>
          <button type="button" id="w1-fmt-E4M3" data-fmt="E4M3" aria-pressed="false">FP8 E4M3FN</button>
          <button type="button" id="w1-fmt-E5M2" data-fmt="E5M2" aria-pressed="false">FP8 E5M2</button>
        </div>
        <div class="seg" role="group" aria-label="Preset values">
          <button type="button" id="w1-pre-one" data-pre="one">1.0</button>
          <button type="button" id="w1-pre-eps" data-pre="one_eps">1.0 + eps</button>
          <button type="button" id="w1-pre-max" data-pre="max">Max finite</button>
          <button type="button" id="w1-pre-minn" data-pre="min_norm">Min normal</button>
          <button type="button" id="w1-pre-mins" data-pre="min_sub">Min subnormal</button>
        </div>
      </div>
      <div class="row">
        <label for="w1-delta"><span>Update |lr · g|</span>
          <input type="range" id="w1-delta" min="-8" max="-0.5" step="0.05" value="-3.0">
          <output id="w1-delta-val">1.00e-3</output>
        </label>
        <div class="seg" role="group" aria-label="Loss scale S">
          <button type="button" id="w1-sc-1" data-sc="1" aria-pressed="true" class="on">S = 1</button>
          <button type="button" id="w1-sc-64" data-sc="64" aria-pressed="false">S = 64</button>
          <button type="button" id="w1-sc-1024" data-sc="1024" aria-pressed="false">S = 1,024</button>
          <button type="button" id="w1-sc-65536" data-sc="65536" aria-pressed="false">S = 65,536</button>
        </div>
      </div>
      <div class="scroll"><svg id="w1-svg" viewBox="0 0 880 350" style="width:100%;max-width:880px;display:block;margin:0 auto"></svg></div>
      <div class="readout" id="w1-readout"><p></p></div>
    `);

    const svg = fig.querySelector('#w1-svg');
    const readout = fig.querySelector('#w1-readout');
    const deltaSlider = fig.querySelector('#w1-delta');
    const deltaOut = fig.querySelector('#w1-delta-val');
    const fmtBtns = Array.from(fig.querySelectorAll('[data-fmt]'));
    const preBtns = Array.from(fig.querySelectorAll('[data-pre]'));
    const scBtns = Array.from(fig.querySelectorAll('[data-sc]'));

    function render() {
      const spec = FP_SPECS[state.fmt];
      const dec = decodeBitsArray(state.bits, spec);
      const delta = Math.pow(10, state.logDelta);
      const scaledGrad = delta * state.lossScale;
      deltaOut.textContent = fmtSci(delta);

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      el('rect', { x: 0, y: 0, width: 880, height: 350, fill: C.bg, rx: 8 }, svg);

      // Header hint
      svgText(svg, 440, 22, `${spec.label} (1 sign · ${spec.e} exponent · ${spec.m} mantissa · bias ${spec.bias}) · click any bit to flip`, {
        fill: C.fg, 'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'Inter, sans-serif',
      });

      // Clickable bit strip
      const totalBits = 1 + spec.e + spec.m;
      const cellW = totalBits === 32 ? 23 : totalBits === 16 ? 38 : 54;
      const cellH = 40;
      const gapField = 12;
      const totalW = totalBits * cellW + 2 * gapField;
      const xStart = (880 - totalW) / 2;
      const yBits = 54;

      // Field bracket labels
      const xS = xStart;
      const xE = xStart + cellW + gapField;
      const xM = xE + spec.e * cellW + gapField;

      svgText(svg, xS + cellW / 2, yBits - 10, 'S', { fill: C.oom, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' });
      svgText(svg, xE + (spec.e * cellW) / 2, yBits - 10, `Exponent (E = ${dec.eVal})`, { fill: C.fwd, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' });
      svgText(svg, xM + (spec.m * cellW) / 2, yBits - 10, `Mantissa (M = ${dec.mVal})`, { fill: C.act, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' });

      for (let i = 0; i < totalBits; i++) {
        const isSign = i === 0;
        const isExp = i >= 1 && i < 1 + spec.e;
        const col = isSign ? C.oom : (isExp ? C.fwd : C.act);
        let bx = xStart + i * cellW;
        if (i >= 1) bx += gapField;
        if (i >= 1 + spec.e) bx += gapField;

        const g = el('g', { style: 'cursor:pointer' }, svg);
        el('rect', {
          x: bx + 1, y: yBits, width: cellW - 2, height: cellH, rx: 4,
          fill: col, 'fill-opacity': state.bits[i] ? 0.34 : 0.09,
          stroke: col, 'stroke-width': state.bits[i] ? 1.8 : 1.1,
        }, g);
        svgText(g, bx + cellW / 2, yBits + 25, String(state.bits[i]), {
          fill: C.fg, 'font-size': totalBits === 32 ? 12.5 : 15, 'font-weight': 600,
          'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
        });
        g.addEventListener('click', () => {
          state.bits[i] = state.bits[i] ? 0 : 1;
          render();
        });
      }

      // Formula decoding card (y = 110..162) with genuine SVG <tspan> superscripts
      el('rect', { x: 40, y: 112, width: 800, height: 50, rx: 6, fill: '#121622', stroke: C.grid, 'stroke-width': 1.2 }, svg);
      const valStr = fmtSci(dec.value);
      const fText = el('text', {
        x: 440, y: 135,
        fill: dec.kind === 'nan' || dec.kind === 'inf' ? C.oom : C.hi,
        'font-size': 13, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
      }, svg);
      const addSpan = (str, sup) => {
        const sp = el('tspan', sup ? { dy: '-4', 'font-size': '10' } : {}, fText);
        sp.textContent = str;
        if (sup) {
          const rst = el('tspan', { dy: '4' }, fText);
          rst.textContent = '';
        }
      };
      if (dec.kind === 'nan') {
        addSpan(`NaN encoding (E = ${dec.eVal}, M = ${dec.mVal})`, false);
      } else if (dec.kind === 'inf') {
        addSpan(`${dec.sign < 0 ? '-' : '+'}Infinity (E = ${dec.eVal}, M = 0)`, false);
      } else if (dec.kind === 'zero') {
        addSpan(`${dec.sign < 0 ? '-' : '+'}0.0 (E = 0, M = 0 · min subnormal = ${fmtSci(dec.ulp)})`, false);
      } else if (dec.kind === 'subnormal') {
        addSpan(`Subnormal: (${dec.sign < 0 ? '−1' : '+1'}) × (${dec.mVal} / ${Math.pow(2, spec.m)}) × 2`, false);
        addSpan(`${dec.exp}`, true);
        addSpan(` = ${valStr}`, false);
      } else {
        addSpan(`Normal: (${dec.sign < 0 ? '−1' : '+1'}) × (1 + ${dec.mVal}/${Math.pow(2, spec.m)}) × 2`, false);
        addSpan(`${dec.eVal}−${spec.bias}`, true);
        addSpan(` = ${valStr}`, false);
      }
      const ulpStr = Number.isFinite(dec.ulp) ? `ulp(x) = ${fmtSci(dec.ulp)} · half-ULP swamping cutoff = ${fmtSci(0.5 * dec.ulp)}` : 'ULP undefined for Inf/NaN';
      svgText(svg, 440, 153, ulpStr, {
        fill: C.muted, 'font-size': 11.5, 'text-anchor': 'middle', 'font-family': 'Inter, sans-serif',
      });

      // Swamping & Loss-Scaling Number Line Panel (y = 178..336)
      el('rect', { x: 40, y: 178, width: 800, height: 158, rx: 6, fill: '#0e111a', stroke: C.grid, 'stroke-width': 1.2 }, svg);
      svgText(svg, 56, 198, 'Weight-Update Swamping Test: does x + |lr · g| move in this format?', {
        fill: C.fg, 'font-size': 12.5, 'font-weight': 600, 'font-family': 'Inter, sans-serif',
      });

      // Number line from 0 to 1.6 * ulp(x)
      const lx0 = 84, lx1 = 560, ly = 252;
      const ulp = Number.isFinite(dec.ulp) && dec.ulp > 0 ? dec.ulp : 1;
      const xUlp = frac => lx0 + Math.min(1.6, Math.max(0, frac)) / 1.6 * (lx1 - lx0);
      const halfX = xUlp(0.5);
      const fullX = xUlp(1.0);

      // Capture zone shading [0, 0.5 ulp]
      el('rect', { x: lx0, y: ly - 16, width: halfX - lx0, height: 32, fill: C.oom, 'fill-opacity': 0.16 }, svg);
      el('rect', { x: halfX, y: ly - 16, width: lx1 - halfX, height: 32, fill: C.ok, 'fill-opacity': 0.10 }, svg);
      el('line', { x1: lx0, y1: ly, x2: lx1, y2: ly, stroke: C.muted, 'stroke-width': 1.6 }, svg);

      // Rung ticks at x, x + 0.5*ulp, x + ulp
      el('line', { x1: lx0, y1: ly - 20, x2: lx0, y2: ly + 20, stroke: C.act, 'stroke-width': 2.6 }, svg);
      el('line', { x1: halfX, y1: ly - 24, x2: halfX, y2: ly + 20, stroke: C.oom, 'stroke-width': 1.8, 'stroke-dasharray': '4 3' }, svg);
      el('line', { x1: fullX, y1: ly - 20, x2: fullX, y2: ly + 20, stroke: C.act, 'stroke-width': 2.6 }, svg);

      svgText(svg, lx0, ly + 36, 'x', { fill: C.act, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle' });
      svgText(svg, halfX, ly - 30, '0.5 × ulp (cutoff)', { fill: C.oom, 'font-size': 10.5, 'font-weight': 600, 'text-anchor': 'middle' });
      svgText(svg, fullX, ly + 36, 'x + ulp(x)', { fill: C.act, 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'middle' });

      // Evaluate swamping & loss-scaled gradient health
      const ratioToUlp = Number.isFinite(dec.ulp) && dec.ulp > 0 ? delta / dec.ulp : 0;
      const isSwamped = Number.isFinite(dec.value) && dec.kind !== 'zero' && ratioToUlp < 0.5;
      const dotX = xUlp(Math.min(1.55, ratioToUlp));

      if (Number.isFinite(dec.value)) {
        el('circle', { cx: dotX, cy: ly, r: 6.5, fill: isSwamped ? C.oom : C.ok, stroke: C.bg, 'stroke-width': 1.5 }, svg);
        svgText(svg, dotX, ly + 52, `delta / ulp = ${ratioToUlp < 0.01 ? fmtSci(ratioToUlp) : ratioToUlp.toFixed(2)}×`, {
          fill: isSwamped ? C.oom : C.ok, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
        });
      }

      // Right status card inside bottom panel (x = 590..826)
      const fmtMeta = window.CH08 ? window.CH08.formats[state.fmt] : null;
      const minNorm = fmtMeta ? fmtMeta.min_normal : Math.pow(2, 1 - spec.bias);
      const minSub = fmtMeta ? fmtMeta.min_subnormal : Math.pow(2, 1 - spec.bias - spec.m);
      const maxFin = fmtMeta ? fmtMeta.max_finite : 65504;

      let gradStatus = 'Normal';
      let gradCol = C.ok;
      if (scaledGrad > maxFin) {
        gradStatus = `Overflow (> ${fmtSci(maxFin)})`;
        gradCol = C.oom;
      } else if (scaledGrad < 0.5 * minSub) {
        gradStatus = 'Flushes to 0 (underflow)';
        gradCol = C.oom;
      } else if (scaledGrad < minNorm) {
        gradStatus = 'Subnormal (loss of bits)';
        gradCol = C.comm;
      }

      const swStatus = !Number.isFinite(dec.value) ? 'Non-finite x'
        : isSwamped ? 'Swamped (needs FP32 master)'
          : 'Advances cleanly';
      const swCol = !Number.isFinite(dec.value) || isSwamped ? C.oom : C.ok;

      const fmtShort = v => {
        const a = Math.abs(v);
        return (a >= 1e-3 && a < 1e5) ? Number(v.toPrecision(4)).toString() : v.toExponential(2);
      };

      el('rect', { x: 586, y: 202, width: 240, height: 120, rx: 6, fill: '#141926', stroke: C.grid }, svg);
      svgText(svg, 598, 222, 'Weight update verdict:', { fill: C.muted, 'font-size': 11 });
      svgText(svg, 598, 239, swStatus, { fill: swCol, 'font-size': 12, 'font-weight': 600 });
      svgText(svg, 598, 264, `Scaled grad S·|g| = ${fmtSci(scaledGrad)}:`, { fill: C.muted, 'font-size': 11 });
      svgText(svg, 598, 281, gradStatus, { fill: gradCol, 'font-size': 12, 'font-weight': 600 });
      svgText(svg, 598, 302, `Normal: [${fmtShort(minNorm)}, ${fmtShort(maxFin)}]`, {
        fill: C.dim, 'font-size': 9.5, 'font-family': 'JetBrains Mono, monospace',
      });

      const pow2Note = (dec.kind === 'normal' && dec.mVal === 0)
        ? ` Note: because <code>${valStr}</code> sits on a power-of-two binade boundary, a <em>downward</em> step (<code>x − |lr · g|</code>) enters the denser lower binade and needs only half as much (<code>0.25 × ulp = ${fmtSci(0.25 * dec.ulp)}</code>).`
        : '';

      readout.innerHTML = `<p><b>${spec.label}</b> decodes to <code>${valStr}</code> (${dec.kind}), with upward <code>ulp(x) = ${fmtSci(dec.ulp)}</code> and half-ULP capture threshold <code>${fmtSci(0.5 * dec.ulp)}</code>. An upward update of <code>${fmtSci(delta)}</code> is <b>${isSwamped ? 'swamped (rounds back to x)' : 'large enough to step'}</b> in pure ${spec.label}; with loss scale <code>S = ${state.lossScale.toLocaleString()}</code>, scaled gradient <code>${fmtSci(scaledGrad)}</code> lands in <b>${gradStatus}</b>.${pow2Note}</p>`;
    }

    fmtBtns.forEach(btn => btn.addEventListener('click', () => {
      state.fmt = btn.getAttribute('data-fmt');
      state.bits = makePresetBits(state.fmt, 'one');
      setPressed(fmtBtns, state.fmt, 'data-fmt');
      render();
    }));
    preBtns.forEach(btn => btn.addEventListener('click', () => {
      state.bits = makePresetBits(state.fmt, btn.getAttribute('data-pre'));
      render();
    }));
    scBtns.forEach(btn => btn.addEventListener('click', () => {
      state.lossScale = Number(btn.getAttribute('data-sc'));
      setPressed(scBtns, state.lossScale, 'data-sc');
      render();
    }));
    deltaSlider.addEventListener('input', () => {
      state.logDelta = Number(deltaSlider.value);
      render();
    });

    render();
  }

  /* ================================================================
   * Widget 2 (#w-fp8-scaling): FP8 Granularity & WGMMA Drift Comparator
   * ================================================================ */
  function interpPairs(pts, x, yMin, yMax) {
    if (x <= pts[0][0]) return pts[0][1];
    const last = pts[pts.length - 1];
    if (x >= last[0]) {
      const prev = pts[pts.length - 2];
      const slope = (last[1] - prev[1]) / Math.max(1e-12, last[0] - prev[0]);
      const v = last[1] + slope * (x - last[0]);
      return Math.max(yMin, Math.min(yMax, v));
    }
    for (let i = 0; i < pts.length - 1; i++) {
      const [x0, y0] = pts[i], [x1, y1] = pts[i + 1];
      if (x >= x0 && x <= x1) {
        const u = (x - x0) / Math.max(1e-12, x1 - x0);
        return y0 + u * (y1 - y0);
      }
    }
    return last[1];
  }

  function computeFp8Model(regime, fmtKey, spikeVal, kDim) {
    // Interpolate directly from the paired 10-seed PyTorch float8_e4m3fn & WGMMA tables in window.CH08
    const D8 = window.CH08;
    const delRows = D8 ? D8.fp8_gemm.delayed_sweep : [];
    const wideRows = D8 ? D8.fp8_gemm.wide_sweep : [];
    const wgmmaRows = D8 ? D8.wgmma_drift.k_sweep : [];

    // E5M2 has 2 mantissa bits vs E4M3FN's 3 -> ~2x baseline quantization error, but 9.39e8 normal span
    const e5m2Scale = fmtKey === 'E4M3' ? 1.0 : 2.0;
    const baseE4 = 3.69;
    let errTensor = baseE4 * e5m2Scale;
    let errPerToken = baseE4 * e5m2Scale;
    let errBlock = baseE4 * e5m2Scale;
    let zeroPct = 0.0;
    let clippedTiles = 0;

    if (regime === 'delayed') {
      const s = Math.max(1, spikeVal);
      const delPts = delRows.map(r => [r.spike, r.delayed_mean_pct]);
      const blkPts = delRows.map(r => [r.spike, r.block_mean_pct]);
      const delE4 = delPts.length >= 2 ? interpPairs(delPts, s, 0, 96.0) : baseE4;
      const blkE4 = blkPts.length >= 2 ? interpPairs(blkPts, s, 2.5, 10.0) : baseE4;
      if (fmtKey === 'E4M3') {
        errTensor = delE4;
        errBlock = blkE4;
        errPerToken = interpPairs(delRows.map(r => [r.spike, r.per_token_mean_pct]), s, 2.5, 10.0);
      } else {
        // Delayed clipping error dominates similarly in E5M2, plus 2x baseline mantissa quantization floor
        const clipExtra = Math.max(0, delE4 - blkE4);
        errBlock = blkE4 * e5m2Scale;
        errTensor = Math.min(97.0, errBlock + clipExtra);
        errPerToken = e5m2Scale * interpPairs(delRows.map(r => [r.spike, r.per_token_mean_pct]), s, 2.5, 10.0);
      }
      clippedTiles = s > 1.5 ? 2 : 0;
    } else {
      // Wide-range intra-tensor outlier ratio (log10 in [0, 6]): interpolate exact CH08 wide_sweep on log10(ratio)
      const logR = spikeVal;
      const ratio = Math.pow(10, logR);
      if (fmtKey === 'E4M3') {
        const tenPts = wideRows.map(r => [Math.log10(r.outlier_ratio), r.tensor_normal_pct]);
        const blkPts = wideRows.map(r => [Math.log10(r.outlier_ratio), r.block_normal_pct]);
        const zPts = wideRows.map(r => [Math.log10(r.outlier_ratio), r.tensor_zero_pct]);
        errTensor = tenPts.length >= 2 ? interpPairs(tenPts, logR, baseE4, 98.5) : baseE4;
        errBlock = blkPts.length >= 2 ? interpPairs(blkPts, logR, 3.0, 10.0) : baseE4;
        zeroPct = zPts.length >= 2 ? interpPairs(zPts, logR, 0.0, 98.0) : 0.0;
        errPerToken = errBlock;
        clippedTiles = ratio > 28672 ? 46 : 0;
      } else {
        // E5M2 spans 9.39e8 normal range -> zero flush-to-zero across 1..10^6x, flat 2x mantissa error
        errTensor = baseE4 * e5m2Scale;
        errBlock = baseE4 * e5m2Scale;
        errPerToken = baseE4 * e5m2Scale;
        zeroPct = 0.0;
        clippedTiles = 0;
      }
    }

    // Interpolate Hopper WGMMA 13-bit drift vs N_C = 128 FP32 promotion directly from CH08.wgmma_drift
    const naivePts = wgmmaRows.map(r => [r.K, r.naive_pct]);
    const promoPts = wgmmaRows.map(r => [r.K, r.promoted_pct]);
    const wgmmaNaivePct = naivePts.length >= 2 ? interpPairs(naivePts, kDim, 0.01, 2.0) : (0.004 + 0.0000725 * kDim);
    const wgmmaPromoPct = promoPts.length >= 2 ? interpPairs(promoPts, kDim, 0.005, 0.1) : 0.012;
    // At a measured K use the logged gain: the percentages above are rounded, so their quotient can differ in the last digit.
    const kRow = wgmmaRows.find(r => r.K === kDim);
    const wgmmaGain = kRow ? kRow.reduction : wgmmaNaivePct / Math.max(wgmmaPromoPct, 1e-6);

    return {
      errTensor, errPerToken, errBlock, zeroPct, clippedTiles,
      gainVsTensor: errTensor / Math.max(errBlock, 0.1),
      wgmmaNaivePct, wgmmaPromoPct, wgmmaGain,
    };
  }

  function initFp8Comparator() {
    const fig = document.getElementById('w-fp8-scaling');
    if (!fig) return;

    const state = {
      regime: 'delayed',
      fmt: 'E4M3',
      spike: 25,       // delayed: 1..64; wide: log10(ratio) 0..6
      kDim: 4096,
    };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Failure regime">
          <button type="button" id="w2-reg-delayed" data-reg="delayed" aria-pressed="true" class="on">Delayed spike (1×–64×)</button>
          <button type="button" id="w2-reg-wide" data-reg="wide" aria-pressed="false">Wide-range outlier (1–10⁶×)</button>
        </div>
        <div class="seg" role="group" aria-label="FP8 format">
          <button type="button" id="w2-fmt-E4M3" data-f8="E4M3" aria-pressed="true" class="on">E4M3FN (max 448)</button>
          <button type="button" id="w2-fmt-E5M2" data-f8="E5M2" aria-pressed="false">E5M2 (max 57,344)</button>
        </div>
        <div class="seg" role="group" aria-label="Presets">
          <button type="button" id="w2-pre-calm" data-p2="calm">Calm</button>
          <button type="button" id="w2-pre-mod" data-p2="mod">Moderate</button>
          <button type="button" id="w2-pre-sev" data-p2="sev">Severe</button>
        </div>
      </div>
      <div class="row">
        <label for="w2-spike"><span id="w2-spike-lbl">Spike multiplier</span>
          <input type="range" id="w2-spike" min="1" max="64" step="1" value="25">
          <output id="w2-spike-val">25×</output>
        </label>
        <label for="w2-kdim"><span>Inner dim K</span>
          <input type="range" id="w2-kdim" min="256" max="8192" step="256" value="4096">
          <output id="w2-kdim-val">4,096</output>
        </label>
      </div>
      <div class="scroll"><svg id="w2-svg" viewBox="0 0 880 326" style="width:100%;max-width:880px;display:block;margin:0 auto"></svg></div>
      <div class="readout" id="w2-readout"><p></p></div>
    `);

    const svg = fig.querySelector('#w2-svg');
    const readout = fig.querySelector('#w2-readout');
    const spikeSlider = fig.querySelector('#w2-spike');
    const spikeLbl = fig.querySelector('#w2-spike-lbl');
    const spikeOut = fig.querySelector('#w2-spike-val');
    const kSlider = fig.querySelector('#w2-kdim');
    const kOut = fig.querySelector('#w2-kdim-val');
    const regBtns = Array.from(fig.querySelectorAll('[data-reg]'));
    const f8Btns = Array.from(fig.querySelectorAll('[data-f8]'));
    const p2Btns = Array.from(fig.querySelectorAll('[data-p2]'));

    function syncSliderBounds() {
      if (state.regime === 'delayed') {
        spikeLbl.textContent = 'Step spike';
        spikeSlider.min = '1';
        spikeSlider.max = '64';
        spikeSlider.step = '1';
        spikeSlider.value = String(state.spike);
      } else {
        spikeLbl.textContent = 'Outlier log10';
        spikeSlider.min = '0';
        spikeSlider.max = '6';
        spikeSlider.step = '0.1';
        spikeSlider.value = String(state.spike);
      }
    }

    function render() {
      const m = computeFp8Model(state.regime, state.fmt, state.spike, state.kDim);
      spikeOut.textContent = state.regime === 'delayed'
        ? `${Math.round(state.spike)}×`
        : `${Math.round(Math.pow(10, state.spike)).toLocaleString()}×`;
      kOut.textContent = state.kDim.toLocaleString();

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      el('rect', { x: 0, y: 0, width: 880, height: 326, fill: C.bg, rx: 8 }, svg);

      // LEFT PANEL: 6x8 Tile Grid visualizing Per-Tensor damage vs 1x128 isolation
      el('rect', { x: 24, y: 20, width: 396, height: 286, rx: 7, fill: '#0e121b', stroke: C.grid }, svg);
      svgText(svg, 222, 42, 'Activation Matrix X: 1×128 Tile Isolation Map', {
        fill: C.fg, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'middle',
      });

      const gx = 42, gy = 58, gw = 360, gh = 176;
      const rows = 6, cols = 8;
      const cw = gw / cols, ch = gh / rows;
      const stressHigh = m.errTensor > 10.0;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const isOutlier = (r === 0 && c === 0) || (r === 2 && c === 5);
          let fillCol = C.ok;
          let fillOp = 0.28;
          if (isOutlier) {
            fillCol = C.oom; fillOp = 0.78;
          } else if (stressHigh) {
            // Show top half (split diagonally by color) or dual indicator: border = blockwise OK, dim interior = tensor stress
            fillCol = state.regime === 'wide' ? C.bwd : C.act;
            fillOp = state.regime === 'wide' ? 0.16 : 0.26;
          }
          el('rect', {
            x: gx + c * cw + 2, y: gy + r * ch + 2, width: cw - 4, height: ch - 4, rx: 3,
            fill: fillCol, 'fill-opacity': fillOp,
            stroke: isOutlier ? C.oom : C.ok, 'stroke-width': isOutlier ? 1.8 : 1.1,
          }, svg);
          if (isOutlier) {
            svgText(svg, gx + c * cw + cw / 2, gy + r * ch + ch / 2 + 4, 'Spike', {
              fill: C.fg, 'font-size': 9.5, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'Inter, sans-serif',
            });
          }
        }
      }
      const gridSub = state.regime === 'delayed'
        ? (stressHigh ? 'Delayed clips 2 outlier tiles; 1×128 rescales online' : 'Calm step: delayed and online 1×128 match cleanly')
        : (m.zeroPct > 1 ? `Per-tensor zeros ${m.zeroPct.toFixed(1)}% rows; 1×128 saves 46/48 tiles` : `Inside ${state.fmt} normal span: zero normal rows flushed`);
      svgText(svg, 222, 254, gridSub, { fill: stressHigh ? C.bwd : C.ok, 'font-size': 10.5, 'text-anchor': 'middle' });
      svgText(svg, 222, 274, 'Scales: 1/128 acts (3.1%) · 1/16,384 wts (0.024%)', {
        fill: C.muted, 'font-size': 10.2, 'text-anchor': 'middle',
      });
      svgText(svg, 222, 294, `Gain vs ${state.regime === 'delayed' ? 'delayed' : 'per-tensor'}: ${m.gainVsTensor.toFixed(2)}× lower error`, {
        fill: C.hi, 'font-size': 11.2, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
      });

      // RIGHT-TOP PANEL: Comparative GEMM relative error bars
      el('rect', { x: 438, y: 20, width: 418, height: 158, rx: 7, fill: '#0e121b', stroke: C.grid }, svg);
      svgText(svg, 647, 42, `Relative FP8 ${state.fmt} GEMM Error (%)`, {
        fill: C.fg, 'font-size': 12.5, 'font-weight': 600, 'text-anchor': 'middle',
      });

      const barRows = [
        { name: state.regime === 'delayed' ? 'Delayed tensor' : 'Online tensor', val: m.errTensor, col: m.errTensor > 10 ? C.oom : C.bwd },
        { name: 'Per-token (1×K)', val: m.errPerToken, col: C.fwd },
        { name: 'DS-V3 1×128', val: m.errBlock, col: C.ok },
      ];
      const maxBar = Math.max(20, m.errTensor * 1.15);
      barRows.forEach((b, i) => {
        const by = 60 + i * 36;
        const bw = Math.max(4, (b.val / maxBar) * 206);
        svgText(svg, 566, by + 16, b.name, { fill: C.fg, 'font-size': 11.5, 'text-anchor': 'end' });
        el('rect', { x: 576, y: by + 2, width: bw, height: 20, rx: 3, fill: b.col, 'fill-opacity': 0.82 }, svg);
        svgText(svg, 576 + bw + 8, by + 16, `${b.val.toFixed(2)}%`, {
          fill: b.col, 'font-size': 11.5, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace',
        });
      });

      // RIGHT-BOTTOM PANEL: Hopper WGMMA 13-bit drift vs N_C = 128 FP32 promotion
      el('rect', { x: 438, y: 192, width: 418, height: 114, rx: 7, fill: '#0e121b', stroke: C.grid }, svg);
      svgText(svg, 647, 214, `Modeled WGMMA Accumulation Drift at K = ${state.kDim.toLocaleString()}`, {
        fill: C.fg, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle',
      });
      const maxW = Math.max(0.65, m.wgmmaNaivePct * 1.15);
      const wRows = [
        { name: 'Naive 13-bit TC', val: m.wgmmaNaivePct, col: C.oom },
        { name: 'FP32 promo (128)', val: m.wgmmaPromoPct, col: C.ok },
      ];
      wRows.forEach((w, i) => {
        const by = 228 + i * 30;
        const bw = Math.max(4, (w.val / maxW) * 200);
        svgText(svg, 566, by + 14, w.name, { fill: C.muted, 'font-size': 11, 'text-anchor': 'end' });
        el('rect', { x: 576, y: by + 2, width: bw, height: 16, rx: 3, fill: w.col, 'fill-opacity': 0.82 }, svg);
        svgText(svg, 576 + bw + 8, by + 14, `${w.val.toFixed(4)}%`, {
          fill: w.col, 'font-size': 11, 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace',
        });
      });
      svgText(svg, 647, 298, `Periodic FP32 promotion cuts drift by ${m.wgmmaGain.toFixed(1)}× (every 4 WGMMA chunks)`, {
        fill: C.hi, 'font-size': 10.8, 'text-anchor': 'middle',
      });

      readout.innerHTML = `<p>In <b>${state.regime === 'delayed' ? 'delayed spike' : 'wide-range outlier'}</b> mode with <b>${state.fmt}</b> at <code>${spikeOut.textContent}</code>, per-tensor GEMM error is <b>${m.errTensor.toFixed(2)}%</b> versus <b>${m.errBlock.toFixed(2)}%</b> under DeepSeek-V3 <code>1×128 / 128×128</code> blockwise scaling (<b>${m.gainVsTensor.toFixed(2)}×</b> lower).${state.regime === 'delayed' && state.fmt.includes('E4M3') ? ' One online scale for the whole tensor would give 3.74% at every measured spike from 1× to 50×.' : ''} At inner dimension <code>K = ${state.kDim.toLocaleString()}</code>, promoting Hopper WGMMA accumulators to FP32 every <code>N<sub>C</sub> = 128</code> cuts accumulation drift in our CPU model by <b>${m.wgmmaGain.toFixed(1)}×</b>.${state.fmt.includes('E5M2') ? ' E5M2 errors are the E4M3 measurements scaled by 2, the ratio we measured without outliers (Check 4).' : ''}</p>`;
    }

    regBtns.forEach(btn => btn.addEventListener('click', () => {
      state.regime = btn.getAttribute('data-reg');
      state.spike = state.regime === 'delayed' ? 25 : 5.4; // 25x or 250,000x default
      setPressed(regBtns, state.regime, 'data-reg');
      syncSliderBounds();
      render();
    }));
    f8Btns.forEach(btn => btn.addEventListener('click', () => {
      state.fmt = btn.getAttribute('data-f8');
      setPressed(f8Btns, state.fmt, 'data-f8');
      render();
    }));
    p2Btns.forEach(btn => btn.addEventListener('click', () => {
      const p = btn.getAttribute('data-p2');
      if (state.regime === 'delayed') {
        state.spike = p === 'calm' ? 1 : p === 'mod' ? 10 : 50;
      } else {
        state.spike = p === 'calm' ? 1.0 : p === 'mod' ? 4.7 : 5.7;
      }
      syncSliderBounds();
      render();
    }));
    spikeSlider.addEventListener('input', () => {
      state.spike = Number(spikeSlider.value);
      render();
    });
    kSlider.addEventListener('input', () => {
      state.kDim = Number(kSlider.value);
      render();
    });

    syncSliderBounds();
    render();
  }

  initFpInspector();
  initFp8Comparator();
})();
