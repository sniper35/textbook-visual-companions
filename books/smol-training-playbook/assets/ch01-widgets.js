/* Interactive SVG widgets for The Smol Training Playbook, Chapter 1.
 *   #w-eval-signal      Discriminative power, pairing correlation, and sample-size curves (pp. 18-19)
 *   #w-ablation-budget  C = 6ND FLOPs, MFU, cluster sizing, and ablation reserve estimator (pp. 20, 160, 199)
 *
 * Formulas match code/ch01_examples.py exactly. Every colored SVG <text> sets inline style="fill: ..."
 * to override companion.css's `.widget svg text { fill: var(--muted); }`.
 */
(function () {
  'use strict';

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
    hi: '#F4D345',
    dark: '#0b0d12',
  };

  // Standard normal CDF (Abramowitz & Stegun 7.1.26, max error < 1.5e-7) and inverse CDF (Acklam).
  function normCdf(x) {
    const sign = x < 0 ? -1 : 1;
    const z = Math.abs(x) / Math.SQRT2;
    const t = 1.0 / (1.0 + 0.3275911 * z);
    const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
    const a4 = -1.453152027, a5 = 1.061405429;
    const erf = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-z * z);
    return 0.5 * (1.0 + sign * erf);
  }

  function normPdf(x) {
    return Math.exp(-0.5 * x * x) / Math.sqrt(2.0 * Math.PI);
  }

  function normInvCdf(p) {
    if (p <= 0 || p >= 1) return NaN;
    const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687,
               138.3577518672690, -30.66479806614716, 2.506628277459239];
    const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866,
               66.80131188771972, -13.28068155288572];
    const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
               -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996,
               3.754408661907416];
    const pLow = 0.02425, pHigh = 1 - pLow;
    let q, r;
    if (p < pLow) {
      q = Math.sqrt(-2 * Math.log(p));
      return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
             ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
    } else if (p <= pHigh) {
      q = p - 0.5;
      r = q * q;
      return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
             (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
    } else {
      q = Math.sqrt(-2 * Math.log(1 - p));
      return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
              ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
    }
  }

  function evalPower(p0, delta, n, rho, alpha) {
    const p1 = p0 + delta;
    if (!(p0 > 0 && p0 < 1) || !(p1 > 0 && p1 < 1) || n <= 0) {
      return null;
    }
    const v0 = p0 * (1 - p0);
    const v1 = p1 * (1 - p1);
    const denom = Math.sqrt(v0 * v1);
    const rhoMin = (Math.max(0, p0 + p1 - 1) - p0 * p1) / denom;
    const rhoMax = (Math.min(p0, p1) - p0 * p1) / denom;
    const rhoEff = Math.max(rhoMin, Math.min(rhoMax, rho));
    const clamped = Math.abs(rhoEff - rho) > 1e-9;
    const varDiff = Math.max(0, v0 + v1 - 2 * rhoEff * denom);
    const seNull = Math.sqrt(Math.max(0, 2 * v0 * (1 - rhoEff)) / n);
    const seAlt = Math.sqrt(varDiff / n);
    const zCrit = normInvCdf(1 - alpha / 2);
    const zBeta = normInvCdf(0.80);
    let power, zMean;
    if (seAlt === 0) {
      power = Math.abs(delta) > 0 ? 1 : alpha;
      zMean = delta > 0 ? 999 : (delta < 0 ? -999 : 0);
    } else {
      const thresh = zCrit * seNull;
      power = (1 - normCdf((thresh - delta) / seAlt)) + normCdf((-thresh - delta) / seAlt);
      zMean = delta / seAlt;
    }
    const nFor80 = Math.abs(delta) === 0
      ? Infinity
      : Math.pow((zCrit * Math.sqrt(Math.max(0, 2 * v0 * (1 - rhoEff))) + zBeta * Math.sqrt(varDiff)) / Math.abs(delta), 2);
    return { p0, p1, delta, n, rho: rhoEff, rhoReq: rho, rhoMin, rhoMax, clamped, alpha, seNull, seAlt, zCrit, zMean, power, nFor80 };
  }

  function costEstimator(paramsB, tokensT, mfu, peakTflops, numGpus, usdPerHr, reserveFrac) {
    const flops = 6 * (paramsB * 1e9) * (tokensT * 1e12);
    const effTf = peakTflops * mfu;
    const gpuHoursMain = flops / (effTf * 1e12 * 3600);
    const gpuHoursReserve = gpuHoursMain * reserveFrac;
    const gpuHoursTotal = gpuHoursMain + gpuHoursReserve;
    const daysMain = gpuHoursMain / (numGpus * 24);
    const daysTotal = gpuHoursTotal / (numGpus * 24);
    const gpusFor4w = gpuHoursMain / (28 * 24);
    const costTotal = gpuHoursTotal * usdPerHr;
    return { flops, effTf, gpuHoursMain, gpuHoursReserve, gpuHoursTotal, daysMain, daysTotal, gpusFor4w, costTotal };
  }

  // Export calculation helpers for Node parity tests.
  window.CH01_CALC = { normCdf, normInvCdf, evalPower, costEstimator };

  function fmtNum(v, dec = 0) {
    return Number(v).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  function fmtSci(v) {
    const e = Math.floor(Math.log10(v));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(2)} × 10<tspan dy="-4" font-size="9">${e}</tspan><tspan dy="4"> </tspan>`;
  }

  function fmtSciHtml(v) {
    const e = Math.floor(Math.log10(v));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(2)} × 10<sup>${e}</sup>`;
  }

  // ------------------------------------------------------------------ Widget 1: #w-eval-signal
  function mountEvalWidget() {
    const fig = document.getElementById('w-eval-signal');
    if (!fig) return;
    fig.innerHTML = `
      <figcaption><b>Explore</b>Discriminative power and paired evaluation noise floor</figcaption>
      <div class="row">
        <div class="seg" role="group" aria-label="Benchmark presets">
          <button type="button" id="ev-p-he" aria-pressed="false">HumanEval 164</button>
          <button type="button" id="ev-p-ob" aria-pressed="false">OpenBookQA 500</button>
          <button type="button" id="ev-p-1k" aria-pressed="true">Subsample 1,000</button>
          <button type="button" id="ev-p-wg" aria-pressed="false">WinoGrande 1,700</button>
          <button type="button" id="ev-p-mm" aria-pressed="false">MMLU 14,000</button>
        </div>
        <div class="seg" role="group" aria-label="Significance level">
          <button type="button" id="ev-a-05" aria-pressed="true">α = 0.05</button>
          <button type="button" id="ev-a-01" aria-pressed="false">α = 0.01</button>
        </div>
      </div>
      <div class="row" style="margin-top:12px;">
        <label><span>Items <i>n</i></span><input id="ev-n" type="range" min="100" max="14000" step="10" value="1000"><output id="ev-n-o">1,000</output></label>
        <label><span>True gain Δ (pp)</span><input id="ev-d" type="range" min="0.5" max="8.0" step="0.1" value="2.0"><output id="ev-d-o">2.0</output></label>
        <label><span>Baseline <i>p</i><sub>0</sub></span><input id="ev-p0" type="range" min="0.25" max="0.85" step="0.01" value="0.50"><output id="ev-p0-o">50%</output></label>
        <label><span>Pairing ρ</span><input id="ev-rho" type="range" min="0.00" max="0.95" step="0.05" value="0.00"><output id="ev-rho-o">0.00</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="ev-svg" viewBox="0 0 680 350" role="img" aria-label="Sampling distributions and statistical power curves"></svg></div>
        <div class="readout" id="ev-out"></div>
      </div>
    `;

    const presets = [
      ['ev-p-he', 164],
      ['ev-p-ob', 500],
      ['ev-p-1k', 1000],
      ['ev-p-wg', 1700],
      ['ev-p-mm', 14000],
    ];
    let alpha = 0.05;
    const $ = id => document.getElementById(id);

    function setPressed(ids, activeId) {
      ids.forEach(id => {
        const el = $(id);
        if (el) el.setAttribute('aria-pressed', id === activeId ? 'true' : 'false');
      });
    }

    function render() {
      const n = Number($('ev-n').value);
      const dPp = Number($('ev-d').value);
      const p0 = Number($('ev-p0').value);
      const rho = Number($('ev-rho').value);
      const delta = dPp / 100;

      $('ev-n-o').textContent = fmtNum(n);
      $('ev-d-o').textContent = dPp.toFixed(1);
      $('ev-p0-o').textContent = `${Math.round(p0 * 100)}%`;
      $('ev-rho-o').textContent = rho.toFixed(2);

      // Clamp p0 if p0 + delta would reach >= 0.99.
      const effP0 = Math.min(p0, 0.985 - delta);
      const r = evalPower(effP0, delta, n, rho, alpha);
      const rUnp = evalPower(effP0, delta, n, 0.0, alpha);
      if (!r || !rUnp) return;

      const threshPp = r.zCrit * r.seNull * 100;
      const seAltPp = r.seAlt * 100;
      const seNullPp = r.seNull * 100;

      // Top subplot: Null vs Alt PDFs over [-xmax, xmax] in percentage points
      const xMax = Math.max(6, Math.ceil(Math.max(3.6 * Math.max(seNullPp, seAltPp), dPp + 3.2 * seAltPp)));
      const tx0 = 52, tw0 = 598, ty0 = 26, th0 = 122;
      const X1 = x => tx0 + ((x + xMax) / (2 * xMax)) * tw0;
      const peakPdf = Math.max(normPdf(0) / Math.max(seNullPp, 0.05), normPdf(0) / Math.max(seAltPp, 0.05));
      const Y1 = y => ty0 + th0 - (y / (peakPdf * 1.12)) * th0;

      let nullPath = '', altPath = '', powArea = '';
      const steps = 160;
      let startedPow = false;
      for (let i = 0; i <= steps; i++) {
        const xv = -xMax + (2 * xMax * i) / steps;
        const yn = normPdf(xv / Math.max(seNullPp, 1e-6)) / Math.max(seNullPp, 1e-6);
        const ya = normPdf((xv - dPp) / Math.max(seAltPp, 1e-6)) / Math.max(seAltPp, 1e-6);
        nullPath += (i === 0 ? 'M' : 'L') + X1(xv).toFixed(1) + ',' + Y1(yn).toFixed(1);
        altPath += (i === 0 ? 'M' : 'L') + X1(xv).toFixed(1) + ',' + Y1(ya).toFixed(1);
        if (xv >= threshPp) {
          if (!startedPow) {
            powArea += `M${X1(threshPp).toFixed(1)},${Y1(0).toFixed(1)}`;
            startedPow = true;
          }
          powArea += `L${X1(xv).toFixed(1)},${Y1(ya).toFixed(1)}`;
        }
      }
      if (startedPow) powArea += `L${X1(xMax).toFixed(1)},${Y1(0).toFixed(1)}Z`;

      const xTicks1 = [];
      const stepTick = xMax <= 8 ? 2 : (xMax <= 14 ? 4 : 5);
      for (let t = -Math.floor(xMax / stepTick) * stepTick; t <= xMax; t += stepTick) xTicks1.push(t);

      // Bottom subplot: Power vs n (log x: 100 .. 15,000)
      const bx0 = 52, bw0 = 598, by0 = 200, bh0 = 112;
      const X2 = nv => bx0 + ((Math.log10(nv) - Math.log10(100)) / (Math.log10(15000) - Math.log10(100))) * bw0;
      const Y2 = pv => by0 + bh0 - pv * bh0;
      let pPathCur = '', pPathUnp = '';
      for (let i = 0; i <= 90; i++) {
        const nv = Math.pow(10, Math.log10(100) + (Math.log10(15000) - Math.log10(100)) * i / 90);
        const pc = evalPower(effP0, delta, nv, rho, alpha).power;
        const pu = evalPower(effP0, delta, nv, 0.0, alpha).power;
        pPathCur += (i === 0 ? 'M' : 'L') + X2(nv).toFixed(1) + ',' + Y2(pc).toFixed(1);
        pPathUnp += (i === 0 ? 'M' : 'L') + X2(nv).toFixed(1) + ',' + Y2(pu).toFixed(1);
      }

      const n80 = Number.isFinite(r.nFor80) ? Math.ceil(r.nFor80) : null;
      const n80Unp = Number.isFinite(rUnp.nFor80) ? Math.ceil(rUnp.nFor80) : null;
      const verdictCol = r.power >= 0.80 ? COL.ok : (r.power >= 0.50 ? COL.hi : COL.spike);
      const verdict = r.power >= 0.80 ? 'Well-powered' : (r.power >= 0.50 ? 'Borderline' : 'Noise-dominated');

      $('ev-svg').innerHTML = `
        <rect x="0" y="0" width="680" height="350" rx="6" fill="${COL.bg}"/>
        <text x="${tx0}" y="15" font-size="11.5" style="fill:${COL.fg};font-weight:600">Null (H<tspan dy="3" font-size="9">0</tspan><tspan dy="-3">: Δ = 0) vs alternative (Δ = +${dPp.toFixed(1)} pp) sampling distributions</tspan></text>
        <line x1="${tx0}" y1="${ty0 + th0}" x2="${tx0 + tw0}" y2="${ty0 + th0}" stroke="${COL.axis}" stroke-width="1.2"/>
        ${xTicks1.map(t => `<line x1="${X1(t).toFixed(1)}" y1="${ty0}" x2="${X1(t).toFixed(1)}" y2="${ty0 + th0}" stroke="${COL.grid}" stroke-width="1"/>
          <text x="${X1(t).toFixed(1)}" y="${ty0 + th0 + 14}" text-anchor="middle" font-size="10.5" style="fill:${COL.muted}">${t > 0 ? '+' + t : t}</text>`).join('')}
        ${powArea ? `<path d="${powArea}" fill="${COL.ok}" fill-opacity="0.28"/>` : ''}
        <path d="${nullPath}" fill="none" stroke="${COL.spike}" stroke-width="2" stroke-dasharray="5,3"/>
        <path d="${altPath}" fill="none" stroke="${COL.cand}" stroke-width="2.4"/>
        ${threshPp < xMax ? `<line x1="${X1(threshPp).toFixed(1)}" y1="${ty0}" x2="${X1(threshPp).toFixed(1)}" y2="${ty0 + th0}" stroke="${COL.hi}" stroke-width="1.6" stroke-dasharray="4,3"/>
          <text x="${Math.min(tx0 + tw0 - 6, X1(threshPp) + 5).toFixed(1)}" y="${ty0 + 12}" text-anchor="${X1(threshPp) > tx0 + tw0 - 110 ? 'end' : 'start'}" font-size="10" style="fill:${COL.hi}">crit +${threshPp.toFixed(2)} pp</text>` : ''}
        <text x="${tx0 + tw0}" y="${ty0 + th0 + 28}" text-anchor="end" font-size="10" style="fill:${COL.muted}">Observed difference Δ̂ (percentage points)</text>
        <text x="${tx0 + 6}" y="${ty0 + 12}" font-size="10" style="fill:${COL.ok}">Shaded: power ${(r.power * 100).toFixed(1)}%</text>

        <text x="${bx0}" y="${by0 - 10}" font-size="11.5" style="fill:${COL.fg};font-weight:600">Two-sided power vs item count n (log scale)</text>
        ${[0, 0.25, 0.5, 0.8, 1.0].map(pv => `<line x1="${bx0}" y1="${Y2(pv).toFixed(1)}" x2="${bx0 + bw0}" y2="${Y2(pv).toFixed(1)}" stroke="${pv === 0.8 ? COL.hi : COL.grid}" stroke-width="${pv === 0.8 ? 1.2 : 1}" ${pv === 0.8 ? 'stroke-dasharray="5,4"' : ''}/>
          <text x="${bx0 - 6}" y="${(Y2(pv) + 3.5).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${pv === 0.8 ? COL.hi : COL.muted}">${Math.round(pv * 100)}%</text>`).join('')}
        ${[164, 500, 1000, 2000, 5000, 14000].map(nv => `<line x1="${X2(nv).toFixed(1)}" y1="${by0}" x2="${X2(nv).toFixed(1)}" y2="${by0 + bh0}" stroke="${COL.grid}" stroke-width="1"/>
          <text x="${X2(nv).toFixed(1)}" y="${by0 + bh0 + 14}" text-anchor="middle" font-size="10" style="fill:${COL.muted}">${nv >= 1000 ? (nv / 1000) + 'k' : nv}</text>`).join('')}
        <line x1="${bx0}" y1="${by0 + bh0}" x2="${bx0 + bw0}" y2="${by0 + bh0}" stroke="${COL.axis}" stroke-width="1.2"/>
        <path d="${pPathUnp}" fill="none" stroke="${COL.spike}" stroke-width="1.8" stroke-dasharray="5,3"/>
        <path d="${pPathCur}" fill="none" stroke="${COL.cand}" stroke-width="2.5"/>
        <line x1="${X2(n).toFixed(1)}" y1="${by0}" x2="${X2(n).toFixed(1)}" y2="${by0 + bh0}" stroke="${COL.base}" stroke-width="1.4" stroke-dasharray="3,3"/>
        <circle cx="${X2(n).toFixed(1)}" cy="${Y2(r.power).toFixed(1)}" r="5" fill="${verdictCol}" stroke="${COL.dark}" stroke-width="1.5"/>
        ${n80 && n80 >= 100 && n80 <= 15000 ? `<circle cx="${X2(n80).toFixed(1)}" cy="${Y2(0.8).toFixed(1)}" r="4.5" fill="none" stroke="${COL.hi}" stroke-width="2"/>
          <text x="${(X2(n80) > bx0 + bw0 - 85 ? X2(n80) - 8 : X2(n80) + 8).toFixed(1)}" y="${(Y2(0.8) - 6).toFixed(1)}" text-anchor="${X2(n80) > bx0 + bw0 - 85 ? 'end' : 'start'}" font-size="10" style="fill:${COL.hi}">n*=${fmtNum(n80)}</text>` : ''}
        <text x="${bx0 + bw0}" y="${by0 + bh0 + 28}" text-anchor="end" font-size="10" style="fill:${COL.muted}">Dashed red: unpaired (ρ=0) · Solid teal: ρ=${r.rho.toFixed(2)}${r.clamped ? ' (clamped)' : ''}</text>
      `;

      const clampNote = r.clamped
        ? `<p style="color:${COL.hi}">Requested ρ = ${rho.toFixed(2)} exceeds the Fréchet-Hoeffding Bernoulli bound for p<sub>0</sub>=${effP0.toFixed(2)}, p<sub>1</sub>=${r.p1.toFixed(2)}; clamped to ρ<sub>max</sub> = ${r.rhoMax.toFixed(3)}.</p>`
        : '';

      $('ev-out').innerHTML = `
        <div class="big" style="color:${verdictCol}">${(r.power * 100).toFixed(1)}% power</div>
        <p><strong style="color:${verdictCol}">${verdict}</strong> at two-sided α = ${alpha.toFixed(2)}.</p>
        ${clampNote}
        <dl>
          <dt>Paired SE (alt)</dt><dd>${seAltPp.toFixed(2)} pp</dd>
          <dt>Unpaired SE</dt><dd>${(rUnp.seAlt * 100).toFixed(2)} pp</dd>
          <dt>Signal / SE (z)</dt><dd>${r.zMean.toFixed(2)}</dd>
          <dt>Critical cutoff</dt><dd>±${threshPp.toFixed(2)} pp</dd>
          <dt>Max valid ρ</dt><dd>${r.rhoMax.toFixed(3)}</dd>
          <dt>n* (80% power)</dt><dd>${n80 ? fmtNum(n80) : '∞'}</dd>
          <dt>n* unpaired</dt><dd>${n80Unp ? fmtNum(n80Unp) : '∞'}</dd>
        </dl>
        <p>Keep prompts identical across runs and record item-level outcomes so pairing (ρ &gt; 0) shrinks variance without spending extra training compute.</p>
      `;
    }

    presets.forEach(([id, nVal]) => {
      $(id).addEventListener('click', () => {
        $('ev-n').value = String(nVal);
        setPressed(presets.map(p => p[0]), id);
        render();
      });
    });
    $('ev-a-05').addEventListener('click', () => { alpha = 0.05; setPressed(['ev-a-05', 'ev-a-01'], 'ev-a-05'); render(); });
    $('ev-a-01').addEventListener('click', () => { alpha = 0.01; setPressed(['ev-a-05', 'ev-a-01'], 'ev-a-01'); render(); });
    ['ev-n', 'ev-d', 'ev-p0', 'ev-rho'].forEach(id => {
      $(id).addEventListener('input', () => {
        if (id === 'ev-n') setPressed(presets.map(p => p[0]), '');
        render();
      });
    });
    render();
  }

  // ------------------------------------------------------------------ Widget 2: #w-ablation-budget
  function mountBudgetWidget() {
    const fig = document.getElementById('w-ablation-budget');
    if (!fig) return;
    fig.innerHTML = `
      <figcaption><b>Explore</b>Compute budget (C = 6ND), MFU, cluster sizing, and ablation reserve</figcaption>
      <div class="row">
        <div class="seg" role="group" aria-label="Run presets">
          <button type="button" id="bg-p-1b30" aria-pressed="false">1B · 31.5B (p.15)</button>
          <button type="button" id="bg-p-1b45" aria-pressed="false">1B · 45B (p.13)</button>
          <button type="button" id="bg-p-3b100" aria-pressed="false">3B · 100B (abl.)</button>
          <button type="button" id="bg-p-smol" aria-pressed="true">SmolLM3 · 3B · 11T</button>
        </div>
        <div class="seg" role="group" aria-label="Reference H100 TFLOPS">
          <button type="button" id="bg-pk-720" aria-pressed="true">720 TF (p.199)</button>
          <button type="button" id="bg-pk-990" aria-pressed="false">990 TF (p.160)</button>
        </div>
      </div>
      <div class="row" style="margin-top:12px;">
        <label><span>Params <i>N</i> (B)</span><input id="bg-n" type="range" min="0" max="100" step="1" value="36"><output id="bg-n-o">3.0</output></label>
        <label><span>Tokens <i>D</i> (T)</span><input id="bg-d" type="range" min="0" max="100" step="1" value="96"><output id="bg-d-o">11.0</output></label>
        <label><span>MFU (%)</span><input id="bg-mfu" type="range" min="15" max="55" step="1" value="30"><output id="bg-mfu-o">30%</output></label>
        <label><span>GPUs</span><input id="bg-g" type="range" min="8" max="1024" step="8" value="384"><output id="bg-g-o">384</output></label>
        <label><span>$/GPU-h</span><input id="bg-usd" type="range" min="1.0" max="5.0" step="0.25" value="2.0"><output id="bg-usd-o">$2.00</output></label>
        <label><span>Reserve (%)</span><input id="bg-res" type="range" min="0" max="100" step="1" value="58"><output id="bg-res-o">58%</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="bg-svg" viewBox="0 0 680 350" role="img" aria-label="GPU-hour breakdown and wall-clock scaling curve"></svg></div>
        <div class="readout" id="bg-out"></div>
      </div>
    `;

    const $ = id => document.getElementById(id);
    const nMin = 0.5, nMax = 70.0;
    const dMin = 0.01, dMax = 15.0;
    const toLogVal = (s, lo, hi) => lo * Math.pow(hi / lo, s / 100);
    const toSlider = (v, lo, hi) => Math.round(100 * Math.log(v / lo) / Math.log(hi / lo));

    let peakTf = 720.0;
    let exactPreset = null;
    const presetDefs = {
      'bg-p-1b30': { n: 1.2358144, d: 0.03145728, mfu: 30, g: 8, res: 0, usd: 2.0 },
      'bg-p-1b45': { n: 1.2358144, d: 0.045, mfu: 30, g: 8, res: 0, usd: 2.0 },
      'bg-p-3b100': { n: 3.0, d: 0.10, mfu: 30, g: 64, res: 0, usd: 2.0 },
      'bg-p-smol': { n: 3.0, d: 11.0, mfu: 30, g: 384, res: 58, usd: 2.0 },
    };

    function setPressed(ids, activeId) {
      ids.forEach(id => {
        const el = $(id);
        if (el) el.setAttribute('aria-pressed', id === activeId ? 'true' : 'false');
      });
    }

    function render() {
      const nB = exactPreset ? exactPreset.n : toLogVal(Number($('bg-n').value), nMin, nMax);
      const dT = exactPreset ? exactPreset.d : toLogVal(Number($('bg-d').value), dMin, dMax);
      const mfuPct = Number($('bg-mfu').value);
      const numGpus = Number($('bg-g').value);
      const usd = Number($('bg-usd').value);
      const resPct = Number($('bg-res').value);

      $('bg-n-o').textContent = nB < 10 ? nB.toFixed(2) : nB.toFixed(1);
      $('bg-d-o').textContent = dT < 0.2 ? `${(dT * 1000).toFixed(0)}B` : dT.toFixed(2);
      $('bg-mfu-o').textContent = `${mfuPct}%`;
      $('bg-g-o').textContent = fmtNum(numGpus);
      $('bg-usd-o').textContent = `$${usd.toFixed(2)}`;
      $('bg-res-o').textContent = `${resPct}%`;

      const est = costEstimator(nB, dT, mfuPct / 100, peakTf, numGpus, usd, resPct / 100);
      const proxy = costEstimator(1.24, 0.045, mfuPct / 100, peakTf, 8, usd, 0);
      const speedup = est.flops / proxy.flops;

      // Top bar chart: Main + Reserve GPU-h vs 1.24B/45B proxy run (scaled cleanly)
      const bx0 = 56, bw0 = 592;
      const maxH = Math.max(est.gpuHoursTotal, 10);
      const wMain = Math.max(4, bw0 * (est.gpuHoursMain / maxH));
      const wRes = est.gpuHoursReserve > 0 ? Math.max(2, bw0 * (est.gpuHoursReserve / maxH)) : 0;
      const wProxy = Math.max(3, bw0 * Math.min(1, proxy.gpuHoursMain / maxH));

      // Bottom hyperbola: Wall-clock days vs GPU count (log-log)
      const cx0 = 56, cw0 = 592, cy0 = 186, ch0 = 128;
      const gLo = 8, gHi = 1024;
      const dLo = 0.25, dHi = Math.max(120, est.gpuHoursMain / (8 * 24) * 1.15);
      const Xg = g => cx0 + (Math.log10(g) - Math.log10(gLo)) / (Math.log10(gHi) - Math.log10(gLo)) * cw0;
      const Yd = d => cy0 + ch0 - (Math.log10(Math.max(dLo, Math.min(dHi, d))) - Math.log10(dLo)) / (Math.log10(dHi) - Math.log10(dLo)) * ch0;

      let curvePath = '';
      for (let i = 0; i <= 70; i++) {
        const g = Math.pow(10, Math.log10(gLo) + (Math.log10(gHi) - Math.log10(gLo)) * i / 70);
        const days = est.gpuHoursMain / (g * 24);
        curvePath += (i === 0 ? 'M' : 'L') + Xg(g).toFixed(1) + ',' + Yd(days).toFixed(1);
      }

      const dTicks = [0.5, 1, 3, 7, 14, 28, 90, 365].filter(v => v >= dLo && v <= dHi);
      const gTicks = [8, 16, 32, 64, 128, 256, 512, 1024];
      const fit4w = est.gpusFor4w >= gLo && est.gpusFor4w <= gHi;

      $('bg-svg').innerHTML = `
        <rect x="0" y="0" width="680" height="350" rx="6" fill="${COL.bg}"/>
        <text x="${bx0}" y="22" font-size="11.5" style="fill:${COL.fg};font-weight:600">Total GPU-hours: Main run + ${resPct}% ablation/debug reserve</text>
        <rect x="${bx0}" y="38" width="${wMain.toFixed(1)}" height="28" rx="3" fill="${COL.base}" fill-opacity="0.88"/>
        ${wRes > 0 ? `<rect x="${(bx0 + wMain + 1).toFixed(1)}" y="38" width="${wRes.toFixed(1)}" height="28" rx="3" fill="${COL.cand}" fill-opacity="0.88"/>` : ''}
        <text x="${bx0}" y="81" font-size="10.5" style="fill:${COL.base}">Main: ${fmtNum(est.gpuHoursMain)} GPU-h</text>
        <text x="${bx0 + 185}" y="81" font-size="10.5" style="fill:${COL.cand}">Reserve: ${fmtNum(est.gpuHoursReserve)} GPU-h</text>
        <text x="${bx0 + bw0}" y="81" text-anchor="end" font-size="10.5" style="fill:${COL.hi}">Total: ${fmtNum(est.gpuHoursTotal)} GPU-h</text>

        <text x="${bx0}" y="106" font-size="10.5" style="fill:${COL.muted}">1.24B / 45B-token proxy ablation (${fmtNum(proxy.gpuHoursMain)} GPU-h, ${speedup >= 1 ? fmtNum(speedup, speedup < 20 ? 1 : 0) + '× smaller' : (1 / speedup).toFixed(2) + '× larger'})</text>
        <rect x="${bx0}" y="114" width="${wProxy.toFixed(1)}" height="14" rx="2" fill="${COL.lr}" fill-opacity="0.85"/>

        <text x="${cx0}" y="${cy0 - 14}" font-size="11.5" style="fill:${COL.fg};font-weight:600">Main-run wall-clock days vs GPU count (log-log, ${peakTf} TF × ${mfuPct}% = ${est.effTf.toFixed(1)} TF/s)</text>
        ${dTicks.map(dv => `<line x1="${cx0}" y1="${Yd(dv).toFixed(1)}" x2="${cx0 + cw0}" y2="${Yd(dv).toFixed(1)}" stroke="${dv === 28 ? COL.hi : COL.grid}" stroke-width="${dv === 28 ? 1.2 : 1}" ${dv === 28 ? 'stroke-dasharray="5,4"' : ''}/>
          <text x="${cx0 - 6}" y="${(Yd(dv) + 3.5).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${dv === 28 ? COL.hi : COL.muted}">${dv < 1 ? dv : Math.round(dv)}d</text>`).join('')}
        ${gTicks.map(gv => `<line x1="${Xg(gv).toFixed(1)}" y1="${cy0}" x2="${Xg(gv).toFixed(1)}" y2="${cy0 + ch0}" stroke="${COL.grid}" stroke-width="1"/>
          <text x="${Xg(gv).toFixed(1)}" y="${cy0 + ch0 + 14}" text-anchor="middle" font-size="10" style="fill:${COL.muted}">${gv}</text>`).join('')}
        <line x1="${cx0}" y1="${cy0 + ch0}" x2="${cx0 + cw0}" y2="${cy0 + ch0}" stroke="${COL.axis}" stroke-width="1.2"/>
        <path d="${curvePath}" fill="none" stroke="${COL.base}" stroke-width="2.4"/>
        <circle cx="${Xg(numGpus).toFixed(1)}" cy="${Yd(est.daysMain).toFixed(1)}" r="5.5" fill="${COL.ok}" stroke="${COL.dark}" stroke-width="1.5"/>
        <text x="${Math.min(cx0 + cw0 - 6, Xg(numGpus) + 9).toFixed(1)}" y="${Math.min(cy0 + ch0 - 8, Math.max(cy0 + 12, Yd(est.daysMain) - 8)).toFixed(1)}" text-anchor="${Xg(numGpus) > cx0 + cw0 - 115 ? 'end' : 'start'}" font-size="10.2" style="fill:${COL.ok}">${numGpus} GPUs: ${est.daysMain.toFixed(1)}d</text>
        ${fit4w ? `<circle cx="${Xg(est.gpusFor4w).toFixed(1)}" cy="${Yd(28).toFixed(1)}" r="4.5" fill="none" stroke="${COL.hi}" stroke-width="2"/>` : ''}
        <text x="${cx0 + cw0}" y="${cy0 + ch0 + 28}" text-anchor="end" font-size="10" style="fill:${COL.muted}">Number of H100 GPUs (dashed yellow: 28-day target)</text>
      `;

      $('bg-out').innerHTML = `
        <div class="big" style="color:${COL.hi}">$${fmtNum(est.costTotal)}</div>
        <p>Main run takes <strong style="color:${COL.ok}">${est.daysMain.toFixed(1)} days</strong> on ${fmtNum(numGpus)} GPUs (${est.daysTotal.toFixed(1)} days with ${resPct}% reserve).</p>
        <dl>
          <dt>FLOPs (6ND)</dt><dd>${fmtSciHtml(est.flops)}</dd>
          <dt>Eff. per GPU</dt><dd>${est.effTf.toFixed(1)} TF/s</dd>
          <dt>Main GPU-h</dt><dd>${fmtNum(est.gpuHoursMain)}</dd>
          <dt>Reserve GPU-h</dt><dd>${fmtNum(est.gpuHoursReserve)}</dd>
          <dt>GPUs for 28 d</dt><dd>${Math.ceil(est.gpusFor4w).toLocaleString('en-US')} (${est.gpusFor4w.toFixed(1)})</dd>
          <dt>8-GPU nodes</dt><dd>${Math.ceil(est.gpusFor4w / 8)}</dd>
        </dl>
        <p>The p. 199 formula uses 720 TF (achieved BF16 GEMM) rather than the 990 TF datasheet peak (p. 160), inflating required GPU count by 990 / 720 = 1.375×.</p>
      `;
    }

    function applyPreset(id) {
      const p = presetDefs[id];
      exactPreset = { n: p.n, d: p.d };
      $('bg-n').value = String(toSlider(p.n, nMin, nMax));
      $('bg-d').value = String(toSlider(p.d, dMin, dMax));
      $('bg-mfu').value = String(p.mfu);
      $('bg-g').value = String(p.g);
      $('bg-res').value = String(p.res);
      $('bg-usd').value = String(p.usd);
      setPressed(Object.keys(presetDefs), id);
      render();
    }

    Object.keys(presetDefs).forEach(id => $(id).addEventListener('click', () => applyPreset(id)));
    $('bg-pk-720').addEventListener('click', () => { peakTf = 720.0; setPressed(['bg-pk-720', 'bg-pk-990'], 'bg-pk-720'); render(); });
    $('bg-pk-990').addEventListener('click', () => { peakTf = 990.0; setPressed(['bg-pk-720', 'bg-pk-990'], 'bg-pk-990'); render(); });
    ['bg-n', 'bg-d', 'bg-mfu', 'bg-g', 'bg-usd', 'bg-res'].forEach(id => {
      $(id).addEventListener('input', () => {
        if (id === 'bg-n' || id === 'bg-d') exactPreset = null;
        setPressed(Object.keys(presetDefs), '');
        render();
      });
    });
    applyPreset('bg-p-smol');
  }

  mountEvalWidget();
  mountBudgetWidget();
})();
