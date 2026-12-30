/* Interactive and measured figures for Austin et al., How to Scale Your Model, Chapter 1.
 * Reads deterministic values from window.CH01 (assets/ch01-data.js).
 */
(function () {
  'use strict';
  const D = window.CH01;
  if (!D) return;

  const fx = (v, d = 2) => Number(v).toFixed(d);

  // ================================================================== Widget 1: TPU bf16 Roofline Explorer
  function initRooflineWidget() {
    const root = document.getElementById('w-roofline');
    if (!root) return;

    const CHIPS = {
      tpu_v5e: D.hardware.tpu_v5e,
      tpu_v4p: D.hardware.tpu_v4p,
      tpu_v5p: D.hardware.tpu_v5p,
      tpu_v6e: D.hardware.tpu_v6e,
    };
    const bVals = [8, 16, 32, 64, 128, 256, 384, 512, 1024, 2048, 4096];
    const dVals = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384];
    const fVals = [256, 512, 1024, 2048, 4096, 8192, 16384, 28672];

    const state = { chip: 'tpu_v5e', mode: 'hbm', B: 256, D: 8192, F: 28672 };

    const chipBtns = root.querySelectorAll('[data-chip]');
    const modeBtns = root.querySelectorAll('[data-mode]');
    const slB = root.querySelector('#w-rf-b');
    const outB = root.querySelector('#w-rf-b-out');
    const slD = root.querySelector('#w-rf-d');
    const outD = root.querySelector('#w-rf-d-out');
    const slF = root.querySelector('#w-rf-f');
    const outF = root.querySelector('#w-rf-f-out');
    const svg = root.querySelector('#w-rf-svg');
    const readout = root.querySelector('#w-rf-readout');

    function syncControls() {
      slB.min = 0; slB.max = bVals.length - 1; slB.value = Math.max(0, bVals.indexOf(state.B));
      outB.textContent = String(state.B);
      slD.min = 0; slD.max = dVals.length - 1; slD.value = Math.max(0, dVals.indexOf(state.D));
      outD.textContent = String(state.D);
      slF.min = 0; slF.max = fVals.length - 1; slF.value = Math.max(0, fVals.indexOf(state.F));
      outF.textContent = String(state.F);
      chipBtns.forEach(b => b.classList.toggle('on', b.dataset.chip === state.chip));
      modeBtns.forEach(b => b.classList.toggle('on', b.dataset.mode === state.mode));
    }

    function compute() {
      const hw = CHIPS[state.chip];
      const { B, D: Dv, F: Fv } = state;
      const peak = hw.bf16_flops;
      if (state.mode === 'hbm') {
        const bw = hw.hbm_bw;
        const flops = 2 * B * Dv * Fv;
        const bytes = 2 * (B * Dv + Dv * Fv + B * Fv);
        const I = flops / bytes;
        const ridge = peak / bw;
        const tMath = flops / peak;
        const tComm = bytes / bw;
        const tLow = Math.max(tMath, tComm);
        const tUp = tMath + tComm;
        const ach = flops / tLow;
        const denom = Dv * Fv - ridge * (Dv + Fv);
        const bCrit = denom > 0 ? (ridge * Dv * Fv) / denom : Infinity;
        return { hw, bw, peak, flops, bytes, I, ridge, tMath, tComm, tLow, tUp, ach, util: ach / peak, bCrit, dCrit: null };
      }
      // 2-chip contracting-dimension split over unidirectional ICI
      const bw = hw.ici_1way;
      const flops = B * Dv * Fv; // per chip
      const bytes = 2 * B * Fv;  // partial sum sent each way
      const I = flops / bytes;   // exact D / 2
      const ridge = peak / bw;
      const tMath = flops / peak;
      const tComm = bytes / bw;
      const tLow = Math.max(tMath, tComm);
      const tUp = tMath + tComm;
      const ach = flops / tLow;
      return { hw, bw, peak, flops, bytes, I, ridge, tMath, tComm, tLow, tUp, ach, util: ach / peak, bCrit: null, dCrit: 2 * ridge };
    }

    function render() {
      const m = compute();
      const W = 560, H = 264;
      const pad = { l: 64, r: 22, t: 30, b: 42 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      const xMin = state.mode === 'hbm' ? 4 : 64;
      const xMax = state.mode === 'hbm' ? 8000 : 32768;
      const yMin = state.mode === 'hbm' ? 5e11 : 1e12;
      const yMax = 4.5e15; // generous ceiling > 4x TPU v6e (9.2e14)

      const lx = v => Math.log10(Math.max(xMin, Math.min(xMax, v)));
      const ly = v => Math.log10(Math.max(yMin, Math.min(yMax, v)));
      const X = v => pad.l + ((lx(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
      const Y = v => pad.t + ph - ((ly(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;

      const xRidge = X(m.ridge);
      const yPeak = Y(m.peak);
      const xStart = X(xMin), yStart = Y(Math.min(m.peak, m.bw * xMin));
      const xEnd = X(xMax);

      const xTicks = state.mode === 'hbm' ? [10, 50, 200, 1000, 4000] : [100, 500, 2000, 8000, 20000];
      const yTicks = [1e12, 1e13, 1e14, 1e15];
      const ptX = X(m.I), ptY = Y(m.ach);
      const compBound = m.I >= m.ridge;
      const ptCol = compBound ? '#83C167' : '#FC6255';
      const lblAlign = ptX > W - 150 ? 'end' : 'start';
      const lblDx = ptX > W - 150 ? -10 : 10;

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        <rect x="${pad.l}" y="${pad.t}" width="${Math.max(0, xRidge - pad.l).toFixed(1)}" height="${ph}" fill="#FC6255" fill-opacity="0.09"/>
        <rect x="${xRidge.toFixed(1)}" y="${pad.t}" width="${Math.max(0, pad.l + pw - xRidge).toFixed(1)}" height="${ph}" fill="#83C167" fill-opacity="0.09"/>
        ${yTicks.map(v => {
          const yy = Y(v);
          const e = Math.round(Math.log10(v));
          return `<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${pad.l + pw}" y2="${yy.toFixed(1)}" stroke="#1e2230" stroke-width="1"/>
                  <text x="${pad.l - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">10<tspan dy="-4" font-size="8.5">${e}</tspan></text>`;
        }).join('')}
        ${xTicks.map(v => {
          const xx = X(v);
          const txt = v >= 1000 ? `${v / 1000}k` : String(v);
          return `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${pad.t + ph}" stroke="#1a1e2a" stroke-width="1"/>
                  <text x="${xx.toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${txt}</text>`;
        }).join('')}
        <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
        <line x1="${xRidge.toFixed(1)}" y1="${yPeak.toFixed(1)}" x2="${xRidge.toFixed(1)}" y2="${pad.t + ph}" stroke="#F0AC5F" stroke-width="1.4" stroke-dasharray="4 3"/>
        <polyline points="${xStart.toFixed(1)},${yStart.toFixed(1)} ${xRidge.toFixed(1)},${yPeak.toFixed(1)} ${xEnd.toFixed(1)},${yPeak.toFixed(1)}" fill="none" stroke="${state.mode === 'hbm' ? '#58C4DD' : '#FF862F'}" stroke-width="2.6"/>
        <circle cx="${xRidge.toFixed(1)}" cy="${yPeak.toFixed(1)}" r="4" fill="#F0AC5F"/>
        <text x="${xRidge.toFixed(1)}" y="${(yPeak - 10).toFixed(1)}" text-anchor="middle" style="fill:#F0AC5F;font-size:11px;font-family:var(--mono)">ridge ${fx(m.ridge, 0)}</text>
        <line x1="${ptX.toFixed(1)}" y1="${ptY.toFixed(1)}" x2="${ptX.toFixed(1)}" y2="${pad.t + ph}" stroke="${ptCol}" stroke-width="1.2" stroke-dasharray="3 3"/>
        <circle cx="${ptX.toFixed(1)}" cy="${ptY.toFixed(1)}" r="6" fill="${ptCol}" stroke="#0b0d12" stroke-width="2"/>
        <text x="${(ptX + lblDx).toFixed(1)}" y="${(ptY + 16).toFixed(1)}" text-anchor="${lblAlign}" style="fill:${ptCol};font-size:11.5px;font-weight:600;font-family:var(--mono)">I=${fx(m.I, 1)} (${fx(m.util * 100, 0)}%)</text>
        <text x="${pad.l + 8}" y="${pad.t + 16}" style="fill:#FC6255;font-size:11px;font-weight:600">${state.mode === 'hbm' ? 'HBM-bound' : 'ICI-bound'}</text>
        <text x="${pad.l + pw - 8}" y="${pad.t + 16}" text-anchor="end" style="fill:#83C167;font-size:11px;font-weight:600">Compute-bound</text>
        <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#bbb;font-size:11.5px">${state.mode === 'hbm' ? 'Arithmetic intensity I (FLOPs / byte)' : 'Network intensity I = D / 2 (FLOPs / byte)'}</text>
      `;

      const statusText = compBound
        ? 'Compute-bound: math hides data movement.'
        : (state.mode === 'hbm'
          ? (Number.isFinite(m.bCrit)
            ? `HBM bandwidth-bound: raise B above ${fx(m.bCrit, 1)} tokens to saturate ${m.hw.label}.`
            : `Impossible to reach peak on ${m.hw.label}: DF/(D+F) = ${fx((state.D * state.F) / (state.D + state.F), 1)} does not exceed ridge ${fx(m.ridge, 1)}.`)
          : `ICI bandwidth-bound: raise contracting dimension D above ${fx(m.dCrit, 0)} (B does not change I).`);

      readout.innerHTML = `
        <div class="big">${fx(m.ach / 1e12, 1)} TFLOPs/s (${fx(m.util * 100, 1)}% util)</div>
        <dl>
          <dt>Accelerator &amp; link</dt><dd>${m.hw.label} · ${state.mode === 'hbm' ? 'Single-chip HBM' : '2-chip ICI split'}</dd>
          <dt>Intensity vs ridge</dt><dd>${fx(m.I, 2)} vs ${fx(m.ridge, 2)} FLOPs/B</dd>
          <dt><i>T</i><sub>math</sub> / <i>T</i><sub>comms</sub></dt><dd>${fx(m.tMath * 1e3, 3)} ms / ${fx(m.tComm * 1e3, 3)} ms</dd>
          <dt>Bounds [<i>T</i><sub>lower</sub>, <i>T</i><sub>upper</sub>]</dt><dd>[${fx(m.tLow * 1e3, 3)}, ${fx(m.tUp * 1e3, 3)}] ms</dd>
          <dt>${state.mode === 'hbm' ? 'Exact <i>B</i><sub>crit</sub>(<i>D</i>, <i>F</i>)' : 'Exact <i>D</i><sub>crit</sub>'}</dt><dd>${state.mode === 'hbm' ? (Number.isFinite(m.bCrit) ? `${fx(m.bCrit, 1)} tokens` : '∞ (never)') : `${fx(m.dCrit, 1)} (independent of B)`}</dd>
        </dl>
        <p>${statusText}</p>
      `;
    }

    chipBtns.forEach(btn => btn.addEventListener('click', () => { state.chip = btn.dataset.chip; syncControls(); render(); }));
    modeBtns.forEach(btn => btn.addEventListener('click', () => { state.mode = btn.dataset.mode; syncControls(); render(); }));
    slB.addEventListener('input', () => { state.B = bVals[+slB.value]; outB.textContent = String(state.B); render(); });
    slD.addEventListener('input', () => { state.D = dVals[+slD.value]; outD.textContent = String(state.D); render(); });
    slF.addEventListener('input', () => { state.F = fVals[+slF.value]; outF.textContent = String(state.F); render(); });

    syncControls();
    render();
  }

  // ================================================================== Widget 2: Measured M3 Max GEMM Chart
  function initMeasuredWidget() {
    const root = document.getElementById('w-m3-measured');
    if (!root) return;

    const M3 = D.m3_gemm;
    const rows = M3.rows;
    let view = 'roofline'; // 'roofline' or 'time'

    const btns = root.querySelectorAll('[data-view]');
    const svg = root.querySelector('#w-m3-svg');
    const readout = root.querySelector('#w-m3-readout');

    function render() {
      btns.forEach(b => b.classList.toggle('on', b.dataset.view === view));
      const W = 560, H = 256;
      const pad = { l: 64, r: 22, t: 28, b: 42 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      if (view === 'roofline') {
        const xMin = 0.35, xMax = 800, yMin = 15, yMax = 5000;
        const X = v => pad.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
        const Y = v => pad.t + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
        const bw = M3.band_8_32_eff_bw_gbs;
        const pk = M3.peak_measured_gflops;
        const rd = M3.empirical_ridge_flops_per_byte;
        const pts = rows.map(r => `${X(r.intensity).toFixed(1)},${Y(r.gflops_med).toFixed(1)}`).join(' ');
        const xTicks = [0.5, 2, 8, 32, 128, 512];
        const yTicks = [20, 100, 500, 2000];

        svg.innerHTML = `
          <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
          ${yTicks.map(v => `<line x1="${pad.l}" y1="${Y(v).toFixed(1)}" x2="${pad.l + pw}" y2="${Y(v).toFixed(1)}" stroke="#1e2230"/>
            <text x="${pad.l - 8}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${v >= 1000 ? `${v / 1000}T` : `${v}G`}</text>`).join('')}
          ${xTicks.map(v => `<line x1="${X(v).toFixed(1)}" y1="${pad.t}" x2="${X(v).toFixed(1)}" y2="${pad.t + ph}" stroke="#1a1e2a"/>
            <text x="${X(v).toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${v}</text>`).join('')}
          <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
          <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
          <polyline points="${X(xMin).toFixed(1)},${Y(Math.max(yMin, bw * xMin)).toFixed(1)} ${X(rd).toFixed(1)},${Y(pk).toFixed(1)} ${X(xMax).toFixed(1)},${Y(pk).toFixed(1)}" fill="none" stroke="#F0AC5F" stroke-width="1.8" stroke-dasharray="5 4"/>
          <polyline points="${pts}" fill="none" stroke="#58C4DD" stroke-width="2.2"/>
          ${rows.map(r => {
            const cx = X(r.intensity), cy = Y(r.gflops_med);
            const y1 = Y(Math.max(yMin, r.gflops_lo)), y2 = Y(Math.min(yMax, r.gflops_hi));
            const col = r.B <= 32 ? '#FC6255' : (r.B >= 256 ? '#83C167' : '#F0AC5F');
            return `<line x1="${cx.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#ddd" stroke-width="1.4"/>
                    <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${col}"/>`;
          }).join('')}
          <text x="${pad.l + pw - 8}" y="${pad.t + 16}" text-anchor="end" style="fill:#F0AC5F;font-size:11px;font-family:var(--mono)">Fit: ${fx(bw, 1)} GB/s slope, ${fx(pk, 0)} GF/s peak</text>
          <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#bbb;font-size:11.5px">fp32 arithmetic intensity I(B) (FLOPs / byte)</text>
        `;
      } else {
        const xMin = 1, xMax = 2048, yMin = 0.5, yMax = 40;
        const X = v => pad.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
        const Y = v => pad.t + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;
        const pts = rows.map(r => `${X(r.B).toFixed(1)},${Y(r.median_ms).toFixed(1)}`).join(' ');
        const xTicks = [1, 4, 16, 64, 256, 1024, 2048];
        const yTicks = [1, 2, 5, 10, 30];

        svg.innerHTML = `
          <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
          ${yTicks.map(v => `<line x1="${pad.l}" y1="${Y(v).toFixed(1)}" x2="${pad.l + pw}" y2="${Y(v).toFixed(1)}" stroke="#1e2230"/>
            <text x="${pad.l - 8}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${v} ms</text>`).join('')}
          ${xTicks.map(v => `<line x1="${X(v).toFixed(1)}" y1="${pad.t}" x2="${X(v).toFixed(1)}" y2="${pad.t + ph}" stroke="#1a1e2a"/>
            <text x="${X(v).toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${v}</text>`).join('')}
          <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
          <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
          <rect x="${X(8).toFixed(1)}" y="${pad.t}" width="${(X(32) - X(8)).toFixed(1)}" height="${ph}" fill="#FC6255" fill-opacity="0.12"/>
          <polyline points="${pts}" fill="none" stroke="#FF862F" stroke-width="2.3"/>
          ${rows.map(r => {
            const cx = X(r.B), cy = Y(r.median_ms);
            const col = r.B <= 32 ? '#FC6255' : (r.B >= 256 ? '#83C167' : '#F0AC5F');
            return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${col}"/>`;
          }).join('')}
          <text x="${((X(8) + X(32)) / 2).toFixed(1)}" y="${pad.t + 16}" text-anchor="middle" style="fill:#FC6255;font-size:11px;font-weight:600">Flat ~1.5 ms floor</text>
          <text x="${pad.l + pw - 8}" y="${pad.t + 16}" text-anchor="end" style="fill:#83C167;font-size:11px;font-weight:600">Linear compute ramp</text>
          <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#bbb;font-size:11.5px">Batch size B (log scale)</text>
        `;
      }

      const r8 = rows[3], r32 = rows[5], rLast = rows[11];
      readout.innerHTML = `
        <div class="big">${fx(M3.peak_measured_gflops, 1)} GFLOPs/s peak</div>
        <dl>
          <dt>Host environment</dt><dd>Apple M3 Max (arm64, NumPy BLAS)</dd>
          <dt>B=8 to B=32 floor</dt><dd>${fx(r8.median_ms, 2)} ms to ${fx(r32.median_ms, 2)} ms (${fx(M3.band_8_32_eff_bw_gbs, 1)} GB/s)</dd>
          <dt>Empirical ridge</dt><dd>${fx(M3.empirical_ridge_flops_per_byte, 1)} FLOPs/B (fp32)</dd>
          <dt>B=2048 median (IQR)</dt><dd>${fx(rLast.median_ms, 2)} ms (${fx(rLast.q25_ms, 2)} to ${fx(rLast.q75_ms, 2)} ms)</dd>
        </dl>
        <p>${view === 'roofline'
          ? 'Red dots sit on the fixed-cost ramp, an effective rate below the 74 GB/s that B=1 reaches (with a small-B kernel dispatch dip at B=2 and B=4); green dots plateau at the compute ceiling.'
          : 'From B=8 to B=32, wall time stays flat near 1.5 ms while quadrupling FLOPs; from B=256 up, time grows nearly in proportion to batch size.'}</p>
      `;
    }

    btns.forEach(b => b.addEventListener('click', () => { view = b.dataset.view; render(); }));
    render();
  }

  // ================================================================== Folded Exercise 1.3 SVG Chart (W8A16 vs B)
  function initEx13Chart() {
    const svg = document.getElementById('w-ex13-svg');
    if (!svg) return;

    const ex13 = D.exercises.ex13;
    const colors = ['#83C167', '#58C4DD', '#F0AC5F', '#FF862F', '#FC6255'];
    const W = 540, H = 284;
    const pad = { l: 62, r: 24, t: 32, b: 44 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

    const xMin = 1, xMax = 8192, yMin = 1, yMax = 450; // TFLOPs/s (peak is 197 TFLOPs/s)
    const X = v => pad.l + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * pw;
    const Y = v => pad.t + ph - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * ph;

    const xTicks = [1, 8, 64, 122, 512, 2048, 8192];
    const yTicks = [1, 10, 50, 100, 197];

    const curvesSvg = ex13.curves.map((c, idx) => {
      const col = colors[idx % colors.length];
      const pts = c.points.map(pt => `${X(pt.B).toFixed(1)},${Y(pt.achieved_tflops).toFixed(1)}`).join(' ');
      const endPt = c.points[c.points.length - 1];
      const dotCrit = c.b_crit && c.b_crit <= xMax
        ? `<circle cx="${X(c.b_crit).toFixed(1)}" cy="${Y(197).toFixed(1)}" r="4" fill="${col}" stroke="#0b0d12" stroke-width="1.5"/>`
        : '';
      return `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2.2"/>${dotCrit}`;
    }).join('');

    // Place legend in wide-open bottom-right quadrant (x=294..510, y=134..230), well below all curves & peak line.
    const legX = 294, legY = 134, legW = 216, legH = 96;
    const legendSvg = `<rect x="${legX}" y="${legY}" width="${legW}" height="${legH}" rx="4" fill="#0b0d12" fill-opacity="0.90" stroke="#262b38"/>` +
      ex13.curves.map((c, idx) => {
        const col = colors[idx % colors.length];
        const lx = legX + 8;
        const ly = legY + 17 + idx * 17;
        const bc = c.b_crit
          ? `B<tspan dy="3" font-size="8">crit</tspan><tspan dy="-3">=${fx(c.b_crit, 0)}</tspan>`
          : `cap ${fx(c.ceiling_tflops, 0)} TF/s`;
        return `<line x1="${lx}" y1="${ly - 4}" x2="${lx + 14}" y2="${ly - 4}" stroke="${col}" stroke-width="2.4"/>
                <text x="${lx + 20}" y="${ly}" style="fill:${col};font-size:10px;font-family:var(--mono)">${c.label} (${bc})</text>`;
      }).join('');

    svg.innerHTML = `
      <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
      ${yTicks.map(v => `<line x1="${pad.l}" y1="${Y(v).toFixed(1)}" x2="${pad.l + pw}" y2="${Y(v).toFixed(1)}" stroke="${v === 197 ? '#83C167' : '#1e2230'}" stroke-dasharray="${v === 197 ? '5 4' : ''}"/>
        <text x="${pad.l - 8}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end" style="fill:${v === 197 ? '#83C167' : '#9aa2b1'};font-size:10.5px;font-family:var(--mono)">${v}T</text>`).join('')}
      ${xTicks.map(v => `<line x1="${X(v).toFixed(1)}" y1="${pad.t}" x2="${X(v).toFixed(1)}" y2="${pad.t + ph}" stroke="${v === 122 ? '#F0AC5F' : '#1a1e2a'}" stroke-dasharray="${v === 122 ? '4 3' : ''}"/>
        <text x="${X(v).toFixed(1)}" y="${pad.t + ph + 16}" text-anchor="middle" style="fill:${v === 122 ? '#F0AC5F' : '#9aa2b1'};font-size:10.5px;font-family:var(--mono)">${v >= 1024 ? `${v / 1024}K` : v}</text>`).join('')}
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#7e8797" stroke-width="1.3"/>
      ${curvesSvg}
      ${legendSvg}
      <text x="${pad.l + pw - 6}" y="${(Y(197) - 8).toFixed(1)}" text-anchor="end" style="fill:#83C167;font-size:10.5px;font-family:var(--mono)">TPU v5e bf16 peak (197 TFLOPs/s)</text>
      <text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" style="fill:#bbb;font-size:11.5px">Batch size B in tokens (W8A16 on TPU v5e, log-log)</text>
    `;
  }

  initRooflineWidget();
  initMeasuredWidget();
  initEx13Chart();
})();
