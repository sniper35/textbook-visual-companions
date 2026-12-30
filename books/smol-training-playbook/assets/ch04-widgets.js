/* Interactive SVG widgets for The Smol Training Playbook, Chapter 4.
 *   #w-wsd-schedules  Compare Cosine, Multi-Step, DeepSeek V2/V3, WSD decay branches, and sqrt(k) LR scaling (pp. 82-90)
 *   #w-overtraining   Chinchilla 20N vs overtraining lifecycle FLOPs (6ND + 2NI) explorer (pp. 90-94)
 *
 * Exact mathematical parity with code/ch04_examples.py and window.CH04.
 * Every colored SVG <text> sets inline style="fill: ..." to override companion.css line 218.
 */
(function () {
  'use strict';

  const D = window.CH04;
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

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // Exact schedule parity with code/ch04_examples.py:lr_at_step
  function lrAtStep(step, totalSteps, peakLr, kind, warmupSteps, minRatio, decayFrac) {
    if (step < warmupSteps) return peakLr * (step / Math.max(1, warmupSteps));
    if (kind === 'cosine') {
      const prog = Math.min(1, Math.max(0, (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps)));
      return peakLr * (minRatio + 0.5 * (1 - minRatio) * (1 + Math.cos(Math.PI * prog)));
    }
    if (kind === 'multistep_80_10_10') {
      const frac = step / totalSteps;
      if (frac < 0.80) return peakLr;
      return peakLr * (frac < 0.90 ? 0.316 : 0.10);
    }
    if (kind === 'deepseek_v2') {
      const frac = step / totalSteps;
      if (frac < 0.60) return peakLr;
      return peakLr * (frac < 0.90 ? 0.316 : 0.10);
    }
    if (kind === 'deepseek_v3') {
      const frac = step / totalSteps;
      if (frac < 0.67) return peakLr;
      if (frac < 0.97) {
        const u = (frac - 0.67) / 0.30;
        return peakLr * (0.10 + 0.5 * 0.90 * (1 + Math.cos(Math.PI * u)));
      }
      return peakLr * (frac < 0.99 ? 0.10 : 0.033);
    }
    if (kind === 'wsd') {
      const dStart = totalSteps * (1 - decayFrac);
      if (step < dStart) return peakLr;
      const u = Math.min(1, Math.max(0, (step - dStart) / Math.max(1, totalSteps - dStart)));
      return peakLr * (1 - u);
    }
    return peakLr;
  }

  function wsdBranchTokens(targetsB, decayFrac) {
    const sorted = targetsB.slice().sort((a, b) => a - b);
    const trunk = sorted[sorted.length - 1] * (1 - decayFrac);
    const decays = sorted.reduce((acc, t) => acc + t * decayFrac, 0);
    const wsdTotal = trunk + decays;
    const cosTotal = sorted.reduce((acc, t) => acc + t, 0);
    return {
      trunk,
      decays,
      wsdTotal,
      cosTotal,
      savedPct: 100 * (1 - wsdTotal / cosTotal),
    };
  }

  // Exact Hoffmann et al. (2022) Approach 3 parity with code/ch04_examples.py
  const H = (D && D.scaling && D.scaling.hoffmann) || { E: 1.69, A: 406.4, alpha: 0.34, B: 410.7, beta: 0.28 };

  function chinchillaLoss(N, Dtok) {
    return H.E + H.A / Math.pow(N, H.alpha) + H.B / Math.pow(Dtok, H.beta);
  }

  function lifecycleFlops(N, Dtok, I) {
    return 6 * N * Dtok + 2 * N * I;
  }

  function solveChinchillaForLoss(targetLoss, ratio) {
    let lo = 6.0, hi = 14.0;
    for (let i = 0; i < 90; i++) {
      const mid = 0.5 * (lo + hi);
      const nVal = Math.pow(10, mid);
      if (chinchillaLoss(nVal, ratio * nVal) > targetLoss) lo = mid;
      else hi = mid;
    }
    const nOpt = Math.pow(10, 0.5 * (lo + hi));
    return { N: nOpt, D: ratio * nOpt };
  }

  function optimalOvertrainingForLoss(targetLoss, I) {
    const gap = targetLoss - H.E;
    if (gap <= 1e-4) return null;
    let best = null;
    // Matches the exact 4,000-point grid in code/ch04_examples.py:optimal_overtraining_for_loss.
    for (let i = 0; i < 4000; i++) {
      const f = 0.02 + (0.96 * i) / 3999;
      const N = Math.pow(H.A / (f * gap), 1 / H.alpha);
      const Dtok = Math.pow(H.B / ((1 - f) * gap), 1 / H.beta);
      const tot = lifecycleFlops(N, Dtok, I);
      if (!best || tot < best.total) {
        best = { N, D: Dtok, ratio: Dtok / N, train: 6 * N * Dtok, inf: 2 * N * I, total: tot };
      }
    }
    return best;
  }

  window.CH04_WIDGET_MATH = {
    lrAtStep,
    wsdBranchTokens,
    chinchillaLoss,
    lifecycleFlops,
    solveChinchillaForLoss,
    optimalOvertrainingForLoss,
  };

  function fmtFlops(v) {
    if (!Number.isFinite(v) || v <= 0) return '0';
    const e = Math.floor(Math.log10(v));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(2)}×10<sup>${e}</sup>`;
  }

  function fmtSciText(v) {
    if (!Number.isFinite(v) || v <= 0) return '0';
    const e = Math.floor(Math.log10(v));
    const m = v / Math.pow(10, e);
    return `${m.toFixed(1)}e${e}`;
  }

  function fmtTok(t) {
    if (t >= 1e12) return `${(t / 1e12).toFixed(t >= 1e13 ? 1 : 2)}T`;
    if (t >= 1e9) return `${(t / 1e9).toFixed(1)}B`;
    return `${(t / 1e6).toFixed(0)}M`;
  }

  function fmtParams(n) {
    if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 1 : 2)}B`;
    return `${(n / 1e6).toFixed(0)}M`;
  }

  function setPressed(buttons, attr, val) {
    buttons.forEach(b => {
      const hit = b.getAttribute(attr) === String(val);
      b.classList.toggle('on', hit);
      b.setAttribute('aria-pressed', hit ? 'true' : 'false');
    });
  }

  // ------------------------------------------------------------------ Widget 1: WSD schedules & sqrt(k) LR scaling
  function initWsdWidget() {
    const root = document.getElementById('w-wsd-schedules');
    if (!root) return;

    const svgWrap = document.getElementById('wsd-svg-wrap');
    const readout = document.getElementById('wsd-readout');
    const totalEl = document.getElementById('wsd-total-slider');
    const totalOut = document.getElementById('wsd-total-out');
    const warmEl = document.getElementById('wsd-warm-slider');
    const warmOut = document.getElementById('wsd-warm-out');
    const decayEl = document.getElementById('wsd-decay-slider');
    const decayOut = document.getElementById('wsd-decay-out');
    const batchEl = document.getElementById('wsd-batch-slider');
    const batchOut = document.getElementById('wsd-batch-out');
    const branchBtns = Array.from(root.querySelectorAll('[data-wsd-branches]'));

    const state = { totalK: 30, warm: 2000, decayPct: 10, kBatch: 1, branches: 3 };
    const branchSets = {
      1: [1.0],
      2: [0.60, 1.0],
      3: [0.45, 0.72, 1.0],
    };

    function render() {
      const T = state.totalK * 1000;
      const warm = Math.min(state.warm, Math.round(T * 0.25));
      const df = state.decayPct / 100;
      const peakScale = Math.sqrt(state.kBatch);
      const linScale = state.kBatch;
      const yMax = Math.max(1.12, peakScale * 1.12);

      totalOut.textContent = `${state.totalK}k`;
      warmOut.textContent = `${warm}`;
      decayOut.textContent = `${state.decayPct}%`;
      batchOut.textContent = `${state.kBatch}×`;

      const W = 700, Hsvg = 320;
      const m = { l: 62, r: 24, t: 28, b: 48 };
      const pw = W - m.l - m.r, ph = Hsvg - m.t - m.b;
      const X = st => m.l + (st / T) * pw;
      const Y = v => m.t + ph - (v / yMax) * ph;

      const Nsamp = 140;
      const sampleMean = kind => {
        let sum = 0;
        for (let i = 0; i < Nsamp; i++) {
          sum += lrAtStep((i + 0.5) * T / Nsamp, T, peakScale, kind, warm, 0.1, df);
        }
        return sum / Nsamp;
      };
      const mkPath = (kind, scale) => {
        const pts = [];
        for (let i = 0; i <= Nsamp; i++) {
          const st = T * i / Nsamp;
          const v = lrAtStep(st, T, scale, kind, warm, 0.1, df);
          pts.push(`${i === 0 ? 'M' : 'L'}${X(st).toFixed(1)},${Y(v).toFixed(1)}`);
        }
        return pts.join(' ');
      };

      const dStart = T * (1 - df);
      const branchTargets = branchSets[state.branches].map(f => f * state.totalK);
      const brStats = wsdBranchTokens(branchTargets, df);

      let branchPaths = '';
      branchTargets.slice(0, -1).forEach(tk => {
        const tStep = tk * 1000;
        const bStart = tStep * (1 - df);
        branchPaths += `<line x1="${X(bStart).toFixed(1)}" y1="${Y(peakScale).toFixed(1)}" x2="${X(tStep).toFixed(1)}" y2="${Y(0).toFixed(1)}" stroke="${COL.cand}" stroke-width="2" stroke-dasharray="5,3" opacity="0.85"/>`;
        branchPaths += `<circle cx="${X(bStart).toFixed(1)}" cy="${Y(peakScale).toFixed(1)}" r="4" fill="${COL.hi}"/>`;
      });

      const yStep = yMax <= 1.5 ? 0.25 : (yMax <= 2.8 ? 0.5 : 1.0);
      let yGrid = '';
      for (let v = 0; v <= yMax + 1e-6; v += yStep) {
        if (v > yMax * 1.01) break;
        const py = Y(v).toFixed(1);
        yGrid += `<line x1="${m.l}" y1="${py}" x2="${W - m.r}" y2="${py}" stroke="${COL.grid}" stroke-width="1"/>`;
        yGrid += `<text x="${m.l - 8}" y="${(parseFloat(py) + 4).toFixed(1)}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">${v.toFixed(yStep < 1 ? 2 : 1)}×</text>`;
      }

      let xGrid = '';
      for (let i = 0; i <= 5; i++) {
        const st = T * i / 5;
        const px = X(st).toFixed(1);
        xGrid += `<line x1="${px}" y1="${m.t}" x2="${px}" y2="${m.t + ph}" stroke="${COL.grid}" stroke-width="1"/>`;
        xGrid += `<text x="${px}" y="${m.t + ph + 16}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">${Math.round(st / 1000)}k</text>`;
      }

      const refLine = state.kBatch > 1
        ? `<line x1="${m.l}" y1="${Y(1).toFixed(1)}" x2="${W - m.r}" y2="${Y(1).toFixed(1)}" stroke="${COL.muted}" stroke-width="1" stroke-dasharray="3,4"/><text x="${W - m.r - 4}" y="${(Y(1) - 5).toFixed(1)}" text-anchor="end" font-size="10.5" style="fill: ${COL.muted};">k=1 baseline (1.0×)</text>`
        : '';

      svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${Hsvg}" width="100%" style="max-width: ${W}px; display: block; margin-inline: auto;">
        <rect x="0" y="0" width="${W}" height="${Hsvg}" rx="8" fill="${COL.bg}"/>
        <rect x="${X(0).toFixed(1)}" y="${m.t}" width="${Math.max(0, X(warm) - X(0)).toFixed(1)}" height="${ph}" fill="${COL.data}" opacity="0.08"/>
        <rect x="${X(dStart).toFixed(1)}" y="${m.t}" width="${Math.max(0, X(T) - X(dStart)).toFixed(1)}" height="${ph}" fill="${COL.cand}" opacity="0.08"/>
        ${yGrid}${xGrid}${refLine}
        <line x1="${m.l}" y1="${m.t}" x2="${m.l}" y2="${m.t + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${m.l}" y1="${m.t + ph}" x2="${W - m.r}" y2="${m.t + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <path d="${mkPath('cosine', peakScale)}" fill="none" stroke="${COL.base}" stroke-width="2.4"/>
        <path d="${mkPath('multistep_80_10_10', peakScale)}" fill="none" stroke="${COL.ok}" stroke-width="2.0" opacity="0.9"/>
        <path d="${mkPath('deepseek_v3', peakScale)}" fill="none" stroke="${COL.pref}" stroke-width="2.0" stroke-dasharray="5,3"/>
        <path d="${mkPath('wsd', peakScale)}" fill="none" stroke="${COL.cand}" stroke-width="2.8"/>
        ${branchPaths}
        <text x="${(m.l + pw / 2).toFixed(1)}" y="${Hsvg - 10}" text-anchor="middle" font-size="12" style="fill: ${COL.fg};">Optimizer step (warmup ${warm} steps)</text>
        <text transform="translate(18,${(m.t + ph / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="12" style="fill: ${COL.fg};">η / η<tspan dy="3" font-size="9">0</tspan><tspan dy="-3"> (√k = ${peakScale.toFixed(2)}×)</tspan></text>
        <g font-size="11">
          <line x1="${m.l + 10}" y1="15" x2="${m.l + 28}" y2="15" stroke="${COL.cand}" stroke-width="2.8"/>
          <text x="${m.l + 34}" y="19" style="fill: ${COL.cand};">WSD (${state.decayPct}%)</text>
          <line x1="${m.l + 114}" y1="15" x2="${m.l + 132}" y2="15" stroke="${COL.base}" stroke-width="2.4"/>
          <text x="${m.l + 138}" y="19" style="fill: ${COL.base};">Cosine</text>
          <line x1="${m.l + 194}" y1="15" x2="${m.l + 212}" y2="15" stroke="${COL.ok}" stroke-width="2.1"/>
          <text x="${m.l + 218}" y="19" style="fill: ${COL.ok};">Multi-Step</text>
          <line x1="${m.l + 290}" y1="15" x2="${m.l + 308}" y2="15" stroke="${COL.pref}" stroke-width="2.1" stroke-dasharray="5,3"/>
          <text x="${m.l + 314}" y="19" style="fill: ${COL.pref};">DeepSeek V3</text>
          <circle cx="${m.l + 404}" cy="15" r="4" fill="${COL.hi}"/>
          <text x="${m.l + 414}" y="19" style="fill: ${COL.hi};">branch split</text>
        </g>
      </svg>`;

      const mCos = sampleMean('cosine');
      const mWsd = sampleMean('wsd');
      const mMs = sampleMean('multistep_80_10_10');
      const mV3 = sampleMean('deepseek_v3');
      const brLabel = state.branches === 1
        ? `Single run (${state.totalK}k steps): 0% branching savings.`
        : `${state.branches} horizons (${branchTargets.map(x => (Number.isInteger(x) ? x : x.toFixed(1)) + 'k').join(', ')}): WSD runs ${brStats.wsdTotal.toFixed(1)}k steps vs ${brStats.cosTotal.toFixed(1)}k for separate Cosine runs (saves <b>${brStats.savedPct.toFixed(1)}%</b>).`;

      readout.innerHTML = `<p><b>Mean η / η<sub>0</sub>:</b> WSD <b>${mWsd.toFixed(3)}×</b> · Multi-Step <b>${mMs.toFixed(3)}×</b> · DeepSeek V3 <b>${mV3.toFixed(3)}×</b> · Cosine <b>${mCos.toFixed(3)}×</b>.</p>`
        + `<p><b>Batch scaling (k = ${state.kBatch}×):</b> variance-preserving √k rule sets peak η = <b>${peakScale.toFixed(2)}× η<sub>0</sub></b> (linear scaling would push ${linScale.toFixed(0)}× η<sub>0</sub>, inflating update variance ${state.kBatch}×). ${brLabel}</p>`;
    }

    [totalEl, warmEl, decayEl, batchEl].forEach(el => el.addEventListener('input', () => {
      state.totalK = Number(totalEl.value);
      state.warm = Number(warmEl.value);
      state.decayPct = Number(decayEl.value);
      state.kBatch = Number(batchEl.value);
      render();
    }));
    branchBtns.forEach(btn => btn.addEventListener('click', () => {
      state.branches = Number(btn.getAttribute('data-wsd-branches'));
      setPressed(branchBtns, 'data-wsd-branches', state.branches);
      render();
    }));
    render();
  }

  // ------------------------------------------------------------------ Widget 2: Chinchilla vs Overtraining Lifecycle Cost
  function initOvertrainingWidget() {
    const root = document.getElementById('w-overtraining');
    if (!root) return;

    const svgWrap = document.getElementById('ot-svg-wrap');
    const readout = document.getElementById('ot-readout');
    const nEl = document.getElementById('ot-n-slider');
    const nOut = document.getElementById('ot-n-out');
    const rEl = document.getElementById('ot-r-slider');
    const rOut = document.getElementById('ot-r-out');
    const iEl = document.getElementById('ot-i-slider');
    const iOut = document.getElementById('ot-i-out');
    const presetBtns = Array.from(root.querySelectorAll('[data-ot-preset]'));
    const infBtns = Array.from(root.querySelectorAll('[data-ot-inf]'));

    const presets = {
      gpt3: { N_b: 175.0, ratio: 1.71, label: 'GPT-3 (175B, 300B)' },
      chin175: { N_b: 175.0, ratio: 21.1, label: 'Chinchilla-175B (3.7T)' },
      smollm3: { N_b: 3.0, ratio: 3667, label: 'SmolLM3 (3B, 11T)' },
      qwen3_4b: { N_b: 4.0, ratio: 9000, label: 'Qwen3 4B (36T claimed)' },
    };

    const state = { N_b: 3.0, ratio: 3667, logI: 13.0 }; // 10T default inference

    function syncSliders() {
      nEl.value = Math.log10(state.N_b).toFixed(3);
      rEl.value = Math.log10(state.ratio).toFixed(3);
      iEl.value = state.logI < 10.5 ? '0' : state.logI.toFixed(2);
    }

    function render() {
      const N = state.N_b * 1e9;
      const Dtok = state.ratio * N;
      const I = state.logI < 10.5 ? 0 : Math.pow(10, state.logI);

      nOut.textContent = fmtParams(N);
      rOut.textContent = `${Math.round(state.ratio).toLocaleString()} tok/p`;
      iOut.textContent = I === 0 ? '0 (train only)' : fmtTok(I);

      const L = chinchillaLoss(N, Dtok);
      const ch = solveChinchillaForLoss(L, 20.0);
      const opt = optimalOvertrainingForLoss(L, I);

      const cTrain = 6 * N * Dtok;
      const cInf = 2 * N * I;
      const cTot = cTrain + cInf;
      const chTrain = 6 * ch.N * ch.D;
      const chTot = lifecycleFlops(ch.N, ch.D, I);

      // Crossover I* against 20N equal-loss model (if N < ch.N)
      const iCross = Math.abs(ch.N - N) > 1e5
        ? 3 * (N * Dtok - ch.N * ch.D) / (ch.N - N)
        : NaN;

      // Dual SVG: Left = iso-loss (N, D) log-log; Right = Lifecycle FLOPs vs D/N at fixed target loss L
      const W = 740, Hsvg = 320;
      const lM = { x: 64, y: 42, w: 280, h: 224 };
      const rM = { x: 432, y: 42, w: 284, h: 224 };

      // Left axes: N in [0.5B, 400B], D in [0.02T, 100T]
      const lx0 = Math.log10(0.5), lx1 = Math.log10(400);
      const ly0 = Math.log10(0.02), ly1 = Math.log10(100);
      const LX = nb => lM.x + ((Math.log10(nb) - lx0) / (lx1 - lx0)) * lM.w;
      const LY = dt => lM.y + lM.h - ((Math.log10(dt) - ly0) / (ly1 - ly0)) * lM.h;

      const gap = L - H.E;
      let isoPts = [];
      for (let i = 0; i < 60; i++) {
        const f = 0.03 + (0.94 * i) / 59;
        const nv = Math.pow(H.A / (f * gap), 1 / H.alpha) / 1e9;
        const dv = Math.pow(H.B / ((1 - f) * gap), 1 / H.beta) / 1e12;
        if (nv >= 0.5 && nv <= 400 && dv >= 0.02 && dv <= 100) {
          isoPts.push(`${isoPts.length === 0 ? 'M' : 'L'}${LX(nv).toFixed(1)},${LY(dv).toFixed(1)}`);
        }
      }

      // D = 20N line across [1B, 400B]
      const chinLine = `M${LX(1).toFixed(1)},${LY(0.02).toFixed(1)} L${LX(400).toFixed(1)},${LY(8.0).toFixed(1)}`;

      let lGrid = '';
      [1, 3, 10, 30, 100, 300].forEach(nb => {
        const px = LX(nb).toFixed(1);
        lGrid += `<line x1="${px}" y1="${lM.y}" x2="${px}" y2="${lM.y + lM.h}" stroke="${COL.grid}" stroke-width="1"/>`;
        lGrid += `<text x="${px}" y="${lM.y + lM.h + 15}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">${nb}B</text>`;
      });
      [0.05, 0.2, 1, 5, 20, 80].forEach(dt => {
        const py = LY(dt).toFixed(1);
        lGrid += `<line x1="${lM.x}" y1="${py}" x2="${lM.x + lM.w}" y2="${py}" stroke="${COL.grid}" stroke-width="1"/>`;
        const lbl = dt < 1 ? `${Math.round(dt * 1000)}B` : `${dt}T`;
        lGrid += `<text x="${lM.x - 6}" y="${(parseFloat(py) + 4).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">${lbl}</text>`;
      });

      // Right axes: total lifecycle FLOPs vs D/N in [5, 15000] at fixed target loss L
      const rSamples = [];
      let minF = Infinity, maxF = 0;
      for (let i = 0; i < 65; i++) {
        const f = 0.04 + (0.92 * i) / 64;
        const nv = Math.pow(H.A / (f * gap), 1 / H.alpha);
        const dv = Math.pow(H.B / ((1 - f) * gap), 1 / H.beta);
        const rat = dv / nv;
        if (rat >= 5 && rat <= 15000) {
          const tot = lifecycleFlops(nv, dv, I);
          const tr = 6 * nv * dv;
          rSamples.push({ rat, tot, tr });
          if (tot < minF) minF = tot;
          if (tr < minF) minF = tr;
          if (tot > maxF) maxF = tot;
          if (tr > maxF) maxF = tr;
        }
      }
      const rx0 = Math.log10(5), rx1 = Math.log10(15000);
      const ryMin = Math.floor(Math.log10(Math.max(1e20, minF * 0.7)));
      const ryMax = Math.ceil(Math.log10(Math.max(1e21, maxF * 1.15)));
      const RX = r => rM.x + ((Math.log10(r) - rx0) / (rx1 - rx0)) * rM.w;
      const RY = fv => rM.y + rM.h - ((Math.log10(Math.max(1e19, fv)) - ryMin) / Math.max(1, ryMax - ryMin)) * rM.h;

      const totPath = rSamples.map((p, i) => `${i === 0 ? 'M' : 'L'}${RX(p.rat).toFixed(1)},${RY(p.tot).toFixed(1)}`).join(' ');
      const trPath = rSamples.map((p, i) => `${i === 0 ? 'M' : 'L'}${RX(p.rat).toFixed(1)},${RY(p.tr).toFixed(1)}`).join(' ');

      let rGrid = '';
      [10, 50, 200, 1000, 5000].forEach(rt => {
        const px = RX(rt).toFixed(1);
        rGrid += `<line x1="${px}" y1="${rM.y}" x2="${px}" y2="${rM.y + rM.h}" stroke="${COL.grid}" stroke-width="1"/>`;
        rGrid += `<text x="${px}" y="${rM.y + rM.h + 15}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">${rt}</text>`;
      });
      for (let e = ryMin; e <= ryMax; e++) {
        const py = RY(Math.pow(10, e)).toFixed(1);
        rGrid += `<line x1="${rM.x}" y1="${py}" x2="${rM.x + rM.w}" y2="${py}" stroke="${COL.grid}" stroke-width="1"/>`;
        rGrid += `<text x="${rM.x - 6}" y="${(parseFloat(py) + 4).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono, monospace" style="fill: ${COL.muted};">1e${e}</text>`;
      }

      const clampDot = (px, py, box) => [
        Math.max(box.x, Math.min(box.x + box.w, px)),
        Math.max(box.y, Math.min(box.y + box.h, py)),
      ];
      const [ux, uy] = clampDot(LX(state.N_b), LY(Dtok / 1e12), lM);
      const [cx, cy] = clampDot(LX(ch.N / 1e9), LY(ch.D / 1e12), lM);
      const [rux, ruy] = clampDot(RX(Math.max(5, Math.min(15000, state.ratio))), RY(cTot), rM);
      const optDot = opt && opt.ratio >= 5 && opt.ratio <= 15000
        ? `<circle cx="${RX(opt.ratio).toFixed(1)}" cy="${RY(opt.total).toFixed(1)}" r="6" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.5"/>`
        : '';

      svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${Hsvg}" width="100%" style="max-width: ${W}px; display: block; margin-inline: auto;">
        <defs>
          <clipPath id="ot-clip-l"><rect x="${lM.x}" y="${lM.y}" width="${lM.w}" height="${lM.h}"/></clipPath>
          <clipPath id="ot-clip-r"><rect x="${rM.x}" y="${rM.y}" width="${rM.w}" height="${rM.h}"/></clipPath>
        </defs>
        <rect x="0" y="0" width="${W}" height="${Hsvg}" rx="8" fill="${COL.bg}"/>
        ${lGrid}${rGrid}
        <line x1="${lM.x}" y1="${lM.y}" x2="${lM.x}" y2="${lM.y + lM.h}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${lM.x}" y1="${lM.y + lM.h}" x2="${lM.x + lM.w}" y2="${lM.y + lM.h}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${rM.x}" y1="${rM.y}" x2="${rM.x}" y2="${rM.y + rM.h}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${rM.x}" y1="${rM.y + rM.h}" x2="${rM.x + rM.w}" y2="${rM.y + rM.h}" stroke="${COL.axis}" stroke-width="1.3"/>
        <g clip-path="url(#ot-clip-l)">
          <path d="${chinLine}" fill="none" stroke="${COL.base}" stroke-width="2" stroke-dasharray="5,4"/>
          <path d="${isoPts.join(' ')}" fill="none" stroke="${COL.cand}" stroke-width="2.4"/>
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${COL.base}"/>
          <circle cx="${ux.toFixed(1)}" cy="${uy.toFixed(1)}" r="6.5" fill="${COL.ok}" stroke="${COL.bg}" stroke-width="1.5"/>
        </g>
        <g clip-path="url(#ot-clip-r)">
          <path d="${trPath}" fill="none" stroke="${COL.muted}" stroke-width="1.8" stroke-dasharray="4,3"/>
          <path d="${totPath}" fill="none" stroke="${COL.lr}" stroke-width="2.5"/>
          <circle cx="${rux.toFixed(1)}" cy="${ruy.toFixed(1)}" r="6" fill="${COL.ok}" stroke="${COL.bg}" stroke-width="1.5"/>
          ${optDot}
        </g>
        <text x="${(lM.x + lM.w / 2).toFixed(1)}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill: ${COL.cand};">Iso-loss L = ${L.toFixed(3)} in (N, D)</text>
        <text x="${(rM.x + rM.w / 2).toFixed(1)}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill: ${COL.lr};">Lifecycle FLOPs vs D/N (fixed L)</text>
        <text x="${(lM.x + lM.w / 2).toFixed(1)}" y="${Hsvg - 16}" text-anchor="middle" font-size="11.5" style="fill: ${COL.fg};">Parameters N (log)</text>
        <text x="${(rM.x + rM.w / 2).toFixed(1)}" y="${Hsvg - 16}" text-anchor="middle" font-size="11.5" style="fill: ${COL.fg};">Overtraining ratio D / N (tok/param)</text>
        <text transform="translate(18,${(lM.y + lM.h / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="11.5" style="fill: ${COL.fg};">Tokens D (log)</text>
        <text transform="translate(382,${(rM.y + rM.h / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="11.5" style="fill: ${COL.fg};">Total FLOPs (log)</text>
        <text x="${lM.x + 8}" y="${lM.y + 16}" font-size="10.5" style="fill: ${COL.ok};">● selected</text>
        <text x="${lM.x + 76}" y="${lM.y + 16}" font-size="10.5" style="fill: ${COL.base};">● 20N rule</text>
        <line x1="${rM.x + 8}" y1="${rM.y + 12}" x2="${rM.x + 22}" y2="${rM.y + 12}" stroke="${COL.lr}" stroke-width="2.4"/>
        <text x="${rM.x + 26}" y="${rM.y + 16}" font-size="10.5" style="fill: ${COL.lr};">train+inf</text>
        <line x1="${rM.x + 82}" y1="${rM.y + 12}" x2="${rM.x + 96}" y2="${rM.y + 12}" stroke="${COL.muted}" stroke-width="1.8" stroke-dasharray="4,3"/>
        <text x="${rM.x + 100}" y="${rM.y + 16}" font-size="10.5" style="fill: ${COL.muted};">train only</text>
        <text x="${rM.x + 164}" y="${rM.y + 16}" font-size="10.5" style="fill: ${COL.hi};">● min total</text>
      </svg>`;

      const crossText = Number.isFinite(iCross) && iCross > 0
        ? `Overtraining beats the 20N equal-loss model once lifetime inference exceeds <b>${fmtTok(iCross)}</b> tokens.`
        : (Number.isFinite(iCross) ? `Selected model is larger than its 20N equal-loss twin (${fmtParams(ch.N)}), so inference favours smaller models.` : '');
      const optText = opt
        ? `Optimal ratio at I = ${I === 0 ? '0' : fmtTok(I)} under Approach 3 is <b>${Math.round(opt.ratio).toLocaleString()} tok/param</b> (${fmtParams(opt.N)} × ${fmtTok(opt.D)}, total ${fmtFlops(opt.total)} FLOPs).`
        : '';

      readout.innerHTML = `<p><b>Selected (${fmtParams(N)} × ${fmtTok(Dtok)}):</b> predicted loss <i>L</i> = <b>${L.toFixed(4)}</b> (Hoffmann et al. 2022 rounded Approach 3); train 6<i>ND</i> = ${fmtFlops(cTrain)} FLOPs, inference 2<i>NI</i> = ${fmtFlops(cInf)} FLOPs, total = <b>${fmtFlops(cTot)}</b> FLOPs.</p>`
        + `<p><b>Equal-loss 20N twin (${fmtParams(ch.N)} × ${fmtTok(ch.D)}):</b> train ${fmtFlops(chTrain)} FLOPs, total = ${fmtFlops(chTot)} FLOPs. ${crossText} ${optText}</p>`;
    }

    nEl.addEventListener('input', () => {
      state.N_b = Math.pow(10, Number(nEl.value));
      setPressed(presetBtns, 'data-ot-preset', 'custom');
      render();
    });
    rEl.addEventListener('input', () => {
      state.ratio = Math.pow(10, Number(rEl.value));
      setPressed(presetBtns, 'data-ot-preset', 'custom');
      render();
    });
    iEl.addEventListener('input', () => {
      state.logI = Number(iEl.value);
      setPressed(infBtns, 'data-ot-inf', 'custom');
      render();
    });
    presetBtns.forEach(btn => btn.addEventListener('click', () => {
      const key = btn.getAttribute('data-ot-preset');
      const pr = presets[key];
      if (!pr) return;
      state.N_b = pr.N_b;
      state.ratio = pr.ratio;
      syncSliders();
      setPressed(presetBtns, 'data-ot-preset', key);
      render();
    }));
    infBtns.forEach(btn => btn.addEventListener('click', () => {
      const v = btn.getAttribute('data-ot-inf');
      state.logI = Number(v);
      syncSliders();
      setPressed(infBtns, 'data-ot-inf', v);
      render();
    }));

    syncSliders();
    render();
  }

  initWsdWidget();
  initOvertrainingWidget();
})();
