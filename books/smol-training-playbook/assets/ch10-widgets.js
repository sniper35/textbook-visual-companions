/* Interactive SVG widgets for The Smol Training Playbook, Chapter 10.
 *   #w-cluster-sizing   C = 6ND GPU sizing + Amdahl strong scaling + Young-Daly checkpointing
 *   #w-3d-parallelism   3D parallelism GBS constraint solver + per-GPU VRAM breakdown
 *
 * Exact mathematical parity with code/ch10_examples.py and window.CH10.
 * Every colored SVG <text> carries inline style="fill: ..." to override companion.css:218.
 */
(function () {
  'use strict';

  const D = window.CH10;
  if (!D) return;

  const COL = {
    bg: '#0b0d12',
    panel: '#10141c',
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

  function setBtnGroup(btns, activeVal) {
    btns.forEach(b => {
      const on = b.dataset.val === String(activeVal);
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  // Exact JS parity with code/ch10_examples.py
  function sizeGpuCluster(paramsB, tokensT, peakTflops, mfuRel, targetWeeks, gpusPerNode = 8) {
    if (paramsB <= 0 || tokensT <= 0 || peakTflops <= 0 || mfuRel <= 0 || mfuRel > 1 || targetWeeks <= 0) {
      return null;
    }
    const totalFlops = 6 * (paramsB * 1e9) * (tokensT * 1e12);
    const effFlopsS = (peakTflops * 1e12) * mfuRel;
    const targetS = targetWeeks * 7 * 24 * 3600;
    const rawGpus = totalFlops / (effFlopsS * targetS);
    const nodes = Math.ceil(rawGpus / gpusPerNode);
    return {
      totalFlops,
      effTflops: effFlopsS / 1e12,
      targetS,
      rawGpus,
      nodes,
      roundedGpus: nodes * gpusPerNode,
    };
  }

  function amdahl(s, p) {
    const speedup = 1 / (s + (1 - s) / p);
    return { speedup, effPct: (speedup / p) * 100 };
  }

  function youngDaly(deltaHours, mtbfHours, restartHours, tauHours) {
    if (deltaHours <= 0 || mtbfHours <= 0 || restartHours < 0) return null;
    const tauYoung = Math.sqrt(2 * deltaHours * mtbfHours);
    let lo = Math.min(1e-6 * mtbfHours, 0.1 * tauYoung);
    let hi = mtbfHours * (1 - 1e-9);
    for (let i = 0; i < 90; i++) {
      const mid = 0.5 * (lo + hi);
      const val = (1 - mid / mtbfHours) * Math.exp((mid + deltaHours) / mtbfHours) - 1;
      if (val > 0) lo = mid; else hi = mid;
    }
    const tauExact = 0.5 * (lo + hi);
    const tau = tauHours == null ? tauExact : tauHours;
    const lam = 1 / mtbfHours;
    const eCycle = Math.expm1(lam * (tau + deltaHours)) * (mtbfHours + restartHours);
    const exactGoodput = tau / eCycle;
    const exactWaste = 1 - exactGoodput;
    const approxWaste = deltaHours / tau + (0.5 * tau + restartHours) / mtbfHours;
    return { tauYoung, tauExact, tau, exactGoodput, exactWaste, approxWaste };
  }

  function parallelismCalc(cfg) {
    const { paramsB, totalGpus, tp, pp, zero, mbs, gradAcc, seqlen } = cfg;
    if (totalGpus % (tp * pp) !== 0) {
      return { valid: false, reason: `${totalGpus} is not divisible by TP × PP = ${tp * pp}.` };
    }
    const dp = totalGpus / (tp * pp);
    const nParams = paramsB * 1e9;
    const gib = 1024 ** 3;
    const shard = tp * pp;
    const bf16Gib = (nParams * (2 / shard / (zero === 3 ? dp : 1))) / gib;
    const masterGib = (nParams * (4 / shard / (zero >= 1 ? dp : 1))) / gib;
    const gradGib = (nParams * (4 / shard / (zero >= 2 ? dp : 1))) / gib;
    const adamGib = (nParams * (8 / shard / (zero >= 1 ? dp : 1))) / gib;
    const staticGib = bf16Gib + masterGib + gradGib + adamGib;
    const actBaseGib = 21288 / 1024;
    const overheadGib = 104 / 1024;
    const actGib = actBaseGib * (mbs / 1) * (seqlen / 4096) / shard;
    const peakGib = staticGib + actGib + overheadGib;
    const gbs = dp * mbs * gradAcc * seqlen;
    const tokPerGpu = gbs / totalGpus;
    const bubblePct = pp > 1 ? (100 * (pp - 1)) / (gradAcc + pp - 1) : 0;
    return {
      valid: true,
      dp,
      bf16Gib,
      masterGib,
      gradGib,
      adamGib,
      staticGib,
      actGib,
      overheadGib,
      peakGib,
      headroomGib: 80 - peakGib,
      fits: peakGib <= 80,
      gbs,
      tokPerGpu,
      bubblePct,
    };
  }

  // Export pure calculators for Node parity tests (no DOM needed).
  window.CH10_WIDGET_MATH = { sizeGpuCluster, amdahl, youngDaly, parallelismCalc };

  if (typeof document === 'undefined') return;

  // ------------------------------------------------------------------ Widget 1: #w-cluster-sizing
  (function () {
    const host = document.getElementById('w-cluster-sizing');
    if (!host) return;

    const state = {
      tab: 'sizing',
      paramsB: 3.0,
      tokensT: 11.0,
      peakTF: 720.0,
      mfuPct: 30,
      weeks: 4,
      serialPct: 5,
      // Young-Daly tab
      mtbfH: 24,
      deltaMin: 35.48 / 60, // /admin Lustre default
      restartMin: 5,
      tauH: 2.0,
    };

    host.innerHTML = `
      <div class="widget-head">
        <span class="tag">Explore · Widget 1</span>
        <h3>Cluster Sizing, Amdahl Strong Scaling and Young–Daly Checkpointing</h3>
      </div>
      <div class="controls">
        <div class="ctrl-row">
          <div class="btn-row" role="group" aria-label="Calculator mode">
            <button type="button" id="w1-tab-sz" data-val="sizing" class="on" aria-pressed="true">Sizing &amp; Amdahl</button>
            <button type="button" id="w1-tab-yd" data-val="yd" aria-pressed="false">Young–Daly Checkpointing</button>
          </div>
          <div class="btn-row" id="w1-presets" role="group" aria-label="Hardware peak presets">
            <button type="button" id="w1-pk-720" data-val="720" class="on" aria-pressed="true">720 TF (meas.)</button>
            <button type="button" id="w1-pk-989" data-val="989.4" aria-pressed="false">989.4 TF (spec)</button>
            <button type="button" id="w1-pk-500" data-val="500" aria-pressed="false">500 TF (sm_75)</button>
          </div>
          <div class="btn-row" id="w1-yd-presets" role="group" aria-label="Storage stall presets" style="display:none">
            <button type="button" id="w1-d-sc" data-val="0.0251" aria-pressed="false">/scratch (1.5 s)</button>
            <button type="button" id="w1-d-fsx" data-val="0.1587" aria-pressed="false">/fsx (9.5 s)</button>
            <button type="button" id="w1-d-adm" data-val="0.5913" class="on" aria-pressed="true">/admin (35.5 s)</button>
            <button type="button" id="w1-d-hv" data-val="6" aria-pressed="false">Heavy (6 m)</button>
          </div>
        </div>
        <div id="w1-sz-ctrls" class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-top: 10px;">
          <label for="w1-n"><span>Model <i>N</i> (B)</span><input id="w1-n" type="range" min="0.5" max="32" step="0.5" value="3"><output id="w1-n-out">3.0</output></label>
          <label for="w1-d"><span>Tokens <i>D</i> (T)</span><input id="w1-d" type="range" min="0.5" max="20" step="0.5" value="11"><output id="w1-d-out">11.0</output></label>
          <label for="w1-u"><span>Rel. util (%)</span><input id="w1-u" type="range" min="15" max="60" step="1" value="30"><output id="w1-u-out">30%</output></label>
          <label for="w1-t"><span>Target weeks</span><input id="w1-t" type="range" min="1" max="16" step="0.5" value="4"><output id="w1-t-out">4.0</output></label>
          <label for="w1-s"><span>Serial <i>s</i> (%)</span><input id="w1-s" type="range" min="0" max="20" step="0.5" value="5"><output id="w1-s-out">5.0%</output></label>
        </div>
        <div id="w1-yd-ctrls" class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); margin-top: 10px; display:none;">
          <label for="w1-m"><span>MTBF <i>M</i> (h)</span><input id="w1-m" type="range" min="4" max="96" step="2" value="24"><output id="w1-m-out">24</output></label>
          <label for="w1-dl"><span>Stall <i>δ</i> (min)</span><input id="w1-dl" type="range" min="0.01" max="15" step="0.01" value="0.59"><output id="w1-dl-out">0.59</output></label>
          <label for="w1-r"><span>Restart <i>R</i> (min)</span><input id="w1-r" type="range" min="0" max="30" step="1" value="5"><output id="w1-r-out">5</output></label>
          <label for="w1-tau"><span>Cadence <i>τ</i> (h)</span><input id="w1-tau" type="range" min="0.1" max="8" step="0.05" value="2.0"><output id="w1-tau-out">2.00</output></label>
        </div>
      </div>
      <div class="scroll"><svg id="w1-svg" viewBox="0 0 860 320" width="100%" role="img" aria-label="Cluster sizing and checkpoint waste plot"></svg></div>
      <div id="w1-readout" class="readout"></div>
    `;

    const svg = host.querySelector('#w1-svg');
    const readout = host.querySelector('#w1-readout');
    const tabBtns = [host.querySelector('#w1-tab-sz'), host.querySelector('#w1-tab-yd')];
    const pkBtns = Array.from(host.querySelectorAll('#w1-presets button'));
    const ydBtns = Array.from(host.querySelectorAll('#w1-yd-presets button'));
    const szBox = host.querySelector('#w1-sz-ctrls');
    const ydBox = host.querySelector('#w1-yd-ctrls');
    const pkWrap = host.querySelector('#w1-presets');
    const ydWrap = host.querySelector('#w1-yd-presets');

    function renderSizing() {
      const sz = sizeGpuCluster(state.paramsB, state.tokensT, state.peakTF, state.mfuPct / 100, state.weeks, 8);
      const s = state.serialPct / 100;
      const pMax = Math.max(500, Math.ceil((sz.roundedGpus * 1.15) / 100) * 100);
      const am = amdahl(s, sz.roundedGpus);
      const cap = s > 0 ? 1 / s : Infinity;
      const strictMfu = (sz.effTflops / 989.4) * 100;

      // Two side-by-side panels: Speedup S(P) and Efficiency E(P)
      const lx = 66, ly = 48, lw = 330, lh = 206;
      const rx = 492, ry = 48, rw = 330, rh = 206;
      const yMaxS = s === 0 ? Math.max(200, pMax) : Math.max(20, Math.min(pMax, cap * 1.25));
      const Xl = p => lx + ((p - 1) / (pMax - 1)) * lw;
      const Yl = v => ly + lh - (Math.min(v, yMaxS) / yMaxS) * lh;
      const Xr = p => rx + ((p - 1) / (pMax - 1)) * rw;
      const Yr = v => ry + rh - (Math.min(v, 100) / 100) * rh;

      // Pass 1: Grid + axes + leaders
      let p1 = `
        <defs>
          <clipPath id="w1-clip-l"><rect x="${lx}" y="${ly}" width="${lw}" height="${lh}"/></clipPath>
          <clipPath id="w1-clip-r"><rect x="${rx}" y="${ry}" width="${rw}" height="${rh}"/></clipPath>
        </defs>
        <rect x="0" y="0" width="860" height="320" fill="${COL.bg}" rx="8"/>
      `;
      const yTicksS = [0, 0.25, 0.5, 0.75, 1].map(f => yMaxS * f);
      yTicksS.forEach(tv => {
        const py = Yl(tv);
        p1 += `<line x1="${lx}" y1="${py}" x2="${lx + lw}" y2="${py}" stroke="${COL.grid}" stroke-width="1"/>`;
        p1 += `<text x="${lx - 8}" y="${py + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${tv >= 100 ? tv.toFixed(0) : tv.toFixed(1)}</text>`;
      });
      [0, 25, 50, 75, 100].forEach(ev => {
        const py = Yr(ev);
        p1 += `<line x1="${rx}" y1="${py}" x2="${rx + rw}" y2="${py}" stroke="${COL.grid}" stroke-width="1"/>`;
        p1 += `<text x="${rx - 8}" y="${py + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${ev}%</text>`;
      });
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {
        const pv = Math.round(1 + (pMax - 1) * f);
        p1 += `<text x="${Xl(pv)}" y="${ly + lh + 18}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${pv}</text>`;
        p1 += `<text x="${Xr(pv)}" y="${ry + rh + 18}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${pv}</text>`;
      });
      p1 += `<line x1="${lx}" y1="${ly + lh}" x2="${lx + lw}" y2="${ly + lh}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      p1 += `<line x1="${lx}" y1="${ly}" x2="${lx}" y2="${ly + lh}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      p1 += `<line x1="${rx}" y1="${ry + rh}" x2="${rx + rw}" y2="${ry + rh}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      p1 += `<line x1="${rx}" y1="${ry}" x2="${rx}" y2="${ry + rh}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      // Vertical GPU sizing leader
      const gxL = Xl(sz.roundedGpus), gxR = Xr(sz.roundedGpus);
      p1 += `<line x1="${gxL}" y1="${ly}" x2="${gxL}" y2="${ly + lh}" stroke="${COL.hi}" stroke-width="1.5" stroke-dasharray="5,4"/>`;
      p1 += `<line x1="${gxR}" y1="${ry}" x2="${gxR}" y2="${ry + rh}" stroke="${COL.hi}" stroke-width="1.5" stroke-dasharray="5,4"/>`;
      if (Number.isFinite(cap) && cap <= yMaxS) {
        const pyC = Yl(cap);
        p1 += `<line x1="${lx}" y1="${pyC}" x2="${lx + lw}" y2="${pyC}" stroke="${COL.spike}" stroke-width="1.3" stroke-dasharray="3,4"/>`;
      }

      // Pass 2: Clipped curves
      const ptsS = [], ptsE = [], refS = [];
      for (let i = 0; i <= 80; i++) {
        const pv = 1 + ((pMax - 1) * i) / 80;
        const v = amdahl(s, pv);
        ptsS.push(`${Xl(pv).toFixed(1)},${Yl(v.speedup).toFixed(1)}`);
        ptsE.push(`${Xr(pv).toFixed(1)},${Yr(v.effPct).toFixed(1)}`);
        const r = amdahl(0.01, pv);
        refS.push(`${Xl(pv).toFixed(1)},${Yl(r.speedup).toFixed(1)}`);
      }
      const p2 = `
        <g clip-path="url(#w1-clip-l)">
          <polyline fill="none" stroke="${COL.cand}" stroke-width="1.4" stroke-dasharray="4,4" opacity="0.55" points="${refS.join(' ')}"/>
          <polyline fill="none" stroke="${COL.base}" stroke-width="2.6" points="${ptsS.join(' ')}"/>
        </g>
        <g clip-path="url(#w1-clip-r)">
          <polyline fill="none" stroke="${COL.ok}" stroke-width="2.6" points="${ptsE.join(' ')}"/>
        </g>
      `;

      // Pass 3: Dots + labels
      const p3 = `
        <circle cx="${gxL}" cy="${Yl(am.speedup)}" r="5" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.8"/>
        <circle cx="${gxR}" cy="${Yr(am.effPct)}" r="5" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.8"/>
        <text x="${lx + lw / 2}" y="19" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">Amdahl Speedup S(P)  (dashed: s = 1%)</text>
        <text x="${rx + rw / 2}" y="19" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">Parallel Efficiency E(P) = S(P)/P</text>
        <text x="${lx + lw / 2}" y="${ly + lh + 40}" text-anchor="middle" font-size="12" style="fill:${COL.muted}">Number of GPUs (P)</text>
        <text x="${rx + rw / 2}" y="${ry + rh + 40}" text-anchor="middle" font-size="12" style="fill:${COL.muted}">Number of GPUs (P)</text>
        <text x="${Math.min(lx + lw - 28, Math.max(lx + 28, gxL))}" y="${ly - 10}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.hi}">P=${sz.roundedGpus}</text>
        <text x="${Math.min(rx + rw - 32, Math.max(rx + 32, gxR))}" y="${ry - 10}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.hi}">E=${am.effPct.toFixed(1)}%</text>
      `;
      svg.innerHTML = p1 + p2 + p3;

      const capStr = Number.isFinite(cap) ? `${cap.toFixed(1)}×` : 'unbounded';
      readout.innerHTML = `<p><b>Compute:</b> <i>C</i> = 6 × ${state.paramsB.toFixed(1)}B × ${state.tokensT.toFixed(1)}T = <b>${sz.totalFlops.toExponential(2)} FLOPs</b>. <b>Effective throughput:</b> ${state.peakTF.toFixed(1)} × ${state.mfuPct}% = <b>${sz.effTflops.toFixed(1)} TF/s</b> (strict datasheet MFU vs 989.4 TF = <b>${strictMfu.toFixed(2)}%</b>). <b>Cluster size:</b> ${sz.rawGpus.toFixed(2)} raw GPUs → <b>${sz.roundedGpus} GPUs (${sz.nodes} nodes)</b>. Under strong scaling with fixed <i>s</i> = ${state.serialPct.toFixed(1)}%, speedup caps at <b>${capStr}</b>, giving <i>S</i>(${sz.roundedGpus}) = <b>${am.speedup.toFixed(2)}×</b> and <i>E</i> = <b>${am.effPct.toFixed(2)}%</b>.</p>`;
    }

    function renderYD() {
      const dH = state.deltaMin / 60;
      const rH = state.restartMin / 60;
      const cur = youngDaly(dH, state.mtbfH, rH, state.tauH);
      const opt = youngDaly(dH, state.mtbfH, rH, null);
      const tauMax = Math.max(8, Math.min(24, opt.tauExact * 2.5));
      const lx = 70, ly = 36, lw = 740, lh = 220;
      const X = t => lx + (t / tauMax) * lw;
      const samplePts = [];
      let yMax = 5;
      for (let i = 0; i <= 120; i++) {
        const t = 0.08 + ((tauMax - 0.08) * i) / 120;
        const yd = youngDaly(dH, state.mtbfH, rH, t);
        const wE = 100 * yd.exactWaste;
        const wA = 100 * yd.approxWaste;
        samplePts.push({ t, wE, wA });
        if (t >= Math.max(0.2, opt.tauExact * 0.35) && wE < 60) yMax = Math.max(yMax, wE * 1.15);
      }
      yMax = Math.min(60, Math.max(6, Math.ceil(yMax / 2) * 2));
      const Y = v => ly + lh - (Math.min(v, yMax) / yMax) * lh;

      let p1 = `
        <defs><clipPath id="w1-clip-yd"><rect x="${lx}" y="${ly}" width="${lw}" height="${lh}"/></clipPath></defs>
        <rect x="0" y="0" width="860" height="320" fill="${COL.bg}" rx="8"/>
      `;
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {
        const v = yMax * f;
        p1 += `<line x1="${lx}" y1="${Y(v)}" x2="${lx + lw}" y2="${Y(v)}" stroke="${COL.grid}" stroke-width="1"/>`;
        p1 += `<text x="${lx - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${v.toFixed(0)}%</text>`;
      });
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {
        const t = tauMax * f;
        p1 += `<text x="${X(t)}" y="${ly + lh + 18}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${t.toFixed(1)}h</text>`;
      });
      p1 += `<line x1="${lx}" y1="${ly + lh}" x2="${lx + lw}" y2="${ly + lh}" stroke="${COL.axis}" stroke-width="1.3"/>`;
      p1 += `<line x1="${lx}" y1="${ly}" x2="${lx}" y2="${ly + lh}" stroke="${COL.axis}" stroke-width="1.3"/>`;

      const xOpt = X(Math.min(tauMax, opt.tauExact));
      const xCur = X(Math.min(tauMax, state.tauH));
      p1 += `<line x1="${xOpt}" y1="${ly}" x2="${xOpt}" y2="${ly + lh}" stroke="${COL.ok}" stroke-width="1.4" stroke-dasharray="5,4"/>`;
      p1 += `<line x1="${xCur}" y1="${ly}" x2="${xCur}" y2="${ly + lh}" stroke="${COL.hi}" stroke-width="1.4" stroke-dasharray="3,4"/>`;

      const eLine = samplePts.map(pt => `${X(pt.t).toFixed(1)},${Y(pt.wE).toFixed(1)}`).join(' ');
      const aLine = samplePts.map(pt => `${X(pt.t).toFixed(1)},${Y(pt.wA).toFixed(1)}`).join(' ');
      const p2 = `
        <g clip-path="url(#w1-clip-yd)">
          <polyline fill="none" stroke="${COL.lr}" stroke-width="1.8" stroke-dasharray="5,4" points="${aLine}"/>
          <polyline fill="none" stroke="${COL.spike}" stroke-width="2.7" points="${eLine}"/>
        </g>
      `;
      const p3 = `
        <circle cx="${xOpt}" cy="${Y(100 * opt.exactWaste)}" r="5.5" fill="${COL.ok}" stroke="${COL.bg}" stroke-width="1.8"/>
        <circle cx="${xCur}" cy="${Y(100 * cur.exactWaste)}" r="5.5" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.8"/>
        <text x="${lx + lw / 2}" y="22" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">Total Waste Fraction: Exact Renewal (solid) vs 1st-Order Young (dashed)</text>
        <text x="${lx + lw / 2}" y="${ly + lh + 40}" text-anchor="middle" font-size="12" style="fill:${COL.muted}">Checkpoint interval τ (hours)</text>
        <text x="${Math.min(lx + lw - 42, Math.max(lx + 42, xOpt))}" y="${ly + 14}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.ok}">τ*=${(opt.tauExact * 60).toFixed(1)}m</text>
        <text x="${Math.min(lx + lw - 42, Math.max(lx + 42, xCur))}" y="${ly + lh - 8}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.hi}">τ=${state.tauH.toFixed(2)}h</text>
      `;
      svg.innerHTML = p1 + p2 + p3;

      const extraHours24d = 24 * 24 * (cur.exactWaste - opt.exactWaste);
      readout.innerHTML = `<p><b>Optimal interval:</b> Young √(2<i>δM</i>) = <b>${(opt.tauYoung * 60).toFixed(1)} min</b>, exact renewal <i>τ</i>* = <b>${(opt.tauExact * 60).toFixed(1)} min</b> (goodput <b>${(100 * opt.exactGoodput).toFixed(2)}%</b>). <b>At chosen <i>τ</i> = ${state.tauH.toFixed(2)} h:</b> exact waste = <b>${(100 * cur.exactWaste).toFixed(2)}%</b> (1st-order: ${(100 * cur.approxWaste).toFixed(2)}%), goodput = <b>${(100 * cur.exactGoodput).toFixed(2)}%</b>, extra wall-clock lost vs <i>τ</i>* over 24 days = <b>${Math.max(0, extraHours24d).toFixed(1)} h</b>.</p>`;
    }

    function render() {
      const isSz = state.tab === 'sizing';
      szBox.style.display = isSz ? 'grid' : 'none';
      ydBox.style.display = isSz ? 'none' : 'grid';
      pkWrap.style.display = isSz ? 'inline-flex' : 'none';
      ydWrap.style.display = isSz ? 'none' : 'inline-flex';
      setBtnGroup(tabBtns, state.tab);
      if (isSz) renderSizing(); else renderYD();
    }

    tabBtns.forEach(b => b.addEventListener('click', () => { state.tab = b.dataset.val; render(); }));
    pkBtns.forEach(b => b.addEventListener('click', () => {
      state.peakTF = parseFloat(b.dataset.val);
      setBtnGroup(pkBtns, b.dataset.val);
      render();
    }));
    ydBtns.forEach(b => b.addEventListener('click', () => {
      state.deltaMin = parseFloat(b.dataset.val);
      host.querySelector('#w1-dl').value = state.deltaMin.toFixed(2);
      host.querySelector('#w1-dl-out').textContent = state.deltaMin.toFixed(2);
      setBtnGroup(ydBtns, b.dataset.val);
      render();
    }));

    const bind = (id, key, fmt, parse = parseFloat) => {
      const el = host.querySelector('#' + id);
      const out = host.querySelector('#' + id + '-out');
      el.addEventListener('input', () => {
        state[key] = parse(el.value);
        out.textContent = fmt(state[key]);
        render();
      });
    };
    bind('w1-n', 'paramsB', v => v.toFixed(1));
    bind('w1-d', 'tokensT', v => v.toFixed(1));
    bind('w1-u', 'mfuPct', v => `${v}%`, v => parseInt(v, 10));
    bind('w1-t', 'weeks', v => v.toFixed(1));
    bind('w1-s', 'serialPct', v => `${v.toFixed(1)}%`);
    bind('w1-m', 'mtbfH', v => String(v), v => parseInt(v, 10));
    bind('w1-dl', 'deltaMin', v => v.toFixed(2));
    bind('w1-r', 'restartMin', v => String(v), v => parseInt(v, 10));
    bind('w1-tau', 'tauH', v => v.toFixed(2));
    render();
  })();

  // ------------------------------------------------------------------ Widget 2: #w-3d-parallelism
  (function () {
    const host = document.getElementById('w-3d-parallelism');
    if (!host) return;

    const state = {
      paramsB: D.memory.paramsInferredB,
      totalGpus: 384,
      tp: 2,
      pp: 1,
      zero: 0,
      mbs: 3,
      gradAcc: 1,
      seqlen: 4096,
    };

    host.innerHTML = `
      <div class="widget-head">
        <span class="tag">Explore · Widget 2</span>
        <h3>3D Parallelism Solver, GBS Constraint and Per-GPU VRAM Breakdown</h3>
      </div>
      <div class="controls">
        <div class="ctrl-row" style="gap:14px; flex-wrap:wrap;">
          <div class="btn-row" id="w2-mod" role="group" aria-label="Model size">
            <button type="button" data-val="3.074949" class="on" aria-pressed="true">SmolLM3 (3.075B)</button>
            <button type="button" data-val="1.46" aria-pressed="false">1B Ablation (1.46B)</button>
            <button type="button" data-val="8.0" aria-pressed="false">8B Dense</button>
          </div>
          <div class="btn-row" id="w2-gpus" role="group" aria-label="Cluster GPUs">
            <button type="button" data-val="8" aria-pressed="false">8</button>
            <button type="button" data-val="64" aria-pressed="false">64</button>
            <button type="button" data-val="128" aria-pressed="false">128</button>
            <button type="button" data-val="384" class="on" aria-pressed="true">384</button>
            <button type="button" data-val="512" aria-pressed="false">512</button>
          </div>
          <div class="btn-row" id="w2-tp" role="group" aria-label="Tensor parallelism">
            <button type="button" data-val="1" aria-pressed="false">TP=1</button>
            <button type="button" data-val="2" class="on" aria-pressed="true">TP=2</button>
            <button type="button" data-val="4" aria-pressed="false">TP=4</button>
            <button type="button" data-val="8" aria-pressed="false">TP=8</button>
          </div>
          <div class="btn-row" id="w2-pp" role="group" aria-label="Pipeline parallelism">
            <button type="button" data-val="1" class="on" aria-pressed="true">PP=1</button>
            <button type="button" data-val="2" aria-pressed="false">PP=2</button>
            <button type="button" data-val="4" aria-pressed="false">PP=4</button>
            <button type="button" data-val="8" aria-pressed="false">PP=8</button>
          </div>
          <div class="btn-row" id="w2-zero" role="group" aria-label="ZeRO stage">
            <button type="button" data-val="0" class="on" aria-pressed="true">ZeRO-0</button>
            <button type="button" data-val="1" aria-pressed="false">ZeRO-1</button>
            <button type="button" data-val="2" aria-pressed="false">ZeRO-2</button>
            <button type="button" data-val="3" aria-pressed="false">ZeRO-3</button>
          </div>
          <div class="btn-row" id="w2-seq" role="group" aria-label="Sequence length">
            <button type="button" data-val="2048" aria-pressed="false">2k</button>
            <button type="button" data-val="4096" class="on" aria-pressed="true">4k</button>
            <button type="button" data-val="8192" aria-pressed="false">8k</button>
          </div>
        </div>
        <div class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); margin-top: 10px;">
          <label for="w2-mbs"><span>MBS (seqs/GPU)</span><input id="w2-mbs" type="range" min="1" max="8" step="1" value="3"><output id="w2-mbs-out">3</output></label>
          <label for="w2-ga"><span>GRAD_ACC</span><input id="w2-ga" type="range" min="1" max="16" step="1" value="1"><output id="w2-ga-out">1</output></label>
        </div>
      </div>
      <div class="scroll"><svg id="w2-svg" viewBox="0 0 860 280" width="100%" role="img" aria-label="Per-GPU VRAM breakdown and pipeline bubble chart"></svg></div>
      <div id="w2-readout" class="readout"></div>
    `;

    const svg = host.querySelector('#w2-svg');
    const readout = host.querySelector('#w2-readout');

    function render() {
      const r = parallelismCalc(state);
      if (!r.valid) {
        svg.innerHTML = `
          <rect x="0" y="0" width="860" height="280" fill="${COL.bg}" rx="8"/>
          <rect x="110" y="96" width="640" height="88" rx="10" fill="#241315" stroke="${COL.spike}" stroke-width="1.8"/>
          <text x="430" y="135" text-anchor="middle" font-size="15" font-weight="600" style="fill:${COL.spike}">Invalid GPU factorization</text>
          <text x="430" y="160" text-anchor="middle" font-size="13" style="fill:${COL.fg}">${esc(r.reason)} Pick TP, PP dividing ${state.totalGpus}.</text>
        `;
        readout.innerHTML = `<p><b>Constraint violated:</b> DP × TP × PP must equal ${state.totalGpus}. Adjust TP, PP, or cluster size.</p>`;
        return;
      }

      // Left horizontal stacked VRAM bar against 80 GiB H100 ceiling
      const maxMem = Math.max(92, Math.ceil(r.peakGib / 20) * 20);
      const bx = 42, by = 68, bw = 760, bh = 56;
      const X = v => bx + (v / maxMem) * bw;

      const segs = [
        ['BF16 wts', r.bf16Gib, COL.loss],
        ['FP32 master', r.masterGib, COL.lr],
        ['FP32 grads', r.gradGib, COL.cand],
        ['AdamW m,v', r.adamGib, COL.base],
        ['Activations', r.actGib, COL.pref],
        ['Overhead', r.overheadGib, COL.data],
      ];

      let p1 = `
        <rect x="0" y="0" width="860" height="280" fill="${COL.bg}" rx="8"/>
        <text x="${bx}" y="34" font-size="13.5" font-weight="600" style="fill:${COL.fg}">Per-GPU HBM3 Usage (activations scale from p. 202: 21,288 MiB, which we assume is MBS=1 at S=4096)</text>
      `;
      const ticks = [0, 20, 40, 60, 80];
      if (maxMem >= 100) ticks.push(100);
      if (maxMem >= 120) ticks.push(120);
      if (maxMem > 120) ticks.push(maxMem);
      ticks.forEach(tv => {
        const px = X(tv);
        p1 += `<line x1="${px}" y1="${by - 6}" x2="${px}" y2="${by + bh + 6}" stroke="${tv === 80 ? COL.spike : COL.grid}" stroke-width="${tv === 80 ? 2.1 : 1}" stroke-dasharray="${tv === 80 ? '6,4' : ''}"/>`;
        p1 += `<text x="${px}" y="${by + bh + 22}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${tv === 80 ? COL.spike : COL.muted}">${tv} GiB</text>`;
      });
      p1 += `<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="6" fill="#171b24"/>`;

      let acc = 0, p2 = '', p3 = '';
      segs.forEach(([name, val, col]) => {
        if (val <= 0.001) return;
        const x0 = X(acc), wSeg = Math.max(1.5, X(acc + val) - x0);
        p2 += `<rect x="${x0.toFixed(1)}" y="${by}" width="${wSeg.toFixed(1)}" height="${bh}" fill="${col}" stroke="${COL.bg}" stroke-width="1"/>`;
        if (wSeg >= 58) {
          p3 += `<text x="${(x0 + wSeg / 2).toFixed(1)}" y="${by + 24}" text-anchor="middle" font-size="10.5" font-weight="600" style="fill:#0b0d12">${esc(name)}</text>`;
          p3 += `<text x="${(x0 + wSeg / 2).toFixed(1)}" y="${by + 40}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:#0b0d12">${val.toFixed(1)}</text>`;
        }
        acc += val;
      });
      // Legend grid (2 rows x 3 cols) under bar for generous spacing
      segs.forEach(([name, val, col], idx) => {
        const colIdx = idx % 3;
        const rowIdx = Math.floor(idx / 3);
        const lx = bx + colIdx * 255;
        const lyLeg = 158 + rowIdx * 20;
        p3 += `<rect x="${lx}" y="${lyLeg - 9}" width="11" height="10" rx="2" fill="${col}"/>`;
        p3 += `<text x="${lx + 16}" y="${lyLeg}" font-size="11.5" style="fill:${COL.muted}">${esc(name)}: ${val.toFixed(2)} GiB</text>`;
      });

      // Bottom strip: 1F1B pipeline bubble bar
      const bubX = bx, bubY = 216, bubW = 420, bubH = 26;
      const effW = bubW * (1 - r.bubblePct / 100);
      p3 += `<text x="${bubX}" y="${bubY - 8}" font-size="12" font-weight="600" style="fill:${COL.fg}">1F1B Pipeline Efficiency (${r.bubblePct.toFixed(1)}% bubble at PP=${state.pp}, GA=${state.gradAcc})</text>`;
      p3 += `<rect x="${bubX}" y="${bubY}" width="${bubW}" height="${bubH}" rx="5" fill="${COL.spike}" opacity="0.35"/>`;
      p3 += `<rect x="${bubX}" y="${bubY}" width="${Math.max(4, effW).toFixed(1)}" height="${bubH}" rx="5" fill="${COL.ok}"/>`;
      p3 += `<text x="${bubX + bubW / 2}" y="${bubY + 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.fg}">Active: ${(100 - r.bubblePct).toFixed(1)}%   Bubble: ${r.bubblePct.toFixed(1)}%</text>`;

      // Status pill on bottom right
      const fitCol = r.fits ? COL.ok : COL.spike;
      const fitTxt = r.fits ? `Fits H100: ${r.headroomGib.toFixed(1)} GiB free` : `OOM: +${(-r.headroomGib).toFixed(1)} GiB over 80 GiB`;
      p3 += `<rect x="502" y="202" width="300" height="44" rx="8" fill="${COL.panel}" stroke="${fitCol}" stroke-width="1.8"/>`;
      p3 += `<text x="652" y="222" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${fitCol}">${fitTxt}</text>`;
      p3 += `<text x="652" y="238" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">Peak: ${r.peakGib.toFixed(2)} GiB / 80.0 GiB</text>`;

      svg.innerHTML = p1 + p2 + p3;

      const tpLink = state.tp === 1 ? 'none' : (state.tp <= 8 ? 'NVLink 4.0 (intra-node)' : 'EFA (inter-node)');
      const dpLink = r.dp === 1 ? 'none' : (r.dp * state.tp <= 8 ? 'NVLink' : 'EFA (inter-node)');
      readout.innerHTML = `<p><b>Layout:</b> DP = <b>${r.dp}</b>, TP = <b>${state.tp}</b>, PP = <b>${state.pp}</b>, ZeRO-<b>${state.zero}</b> (static = <b>${r.staticGib.toFixed(2)} GiB</b>/GPU, activations = <b>${r.actGib.toFixed(2)} GiB</b>/GPU). <b>Batch size:</b> GBS = ${r.dp} × ${state.mbs} × ${state.gradAcc} × ${state.seqlen} = <b>${r.gbs.toLocaleString()} tokens</b> (<b>${r.tokPerGpu.toLocaleString()} tok/GPU</b>). <b>Links:</b> TP uses ${tpLink}; DP uses ${dpLink}.</p>`;
    }

    const bindGroup = (id, key, parse = v => parseInt(v, 10)) => {
      const btns = Array.from(host.querySelectorAll(`#${id} button`));
      btns.forEach(b => b.addEventListener('click', () => {
        state[key] = parse(b.dataset.val);
        setBtnGroup(btns, b.dataset.val);
        render();
      }));
    };
    bindGroup('w2-mod', 'paramsB', parseFloat);
    bindGroup('w2-gpus', 'totalGpus');
    bindGroup('w2-tp', 'tp');
    bindGroup('w2-pp', 'pp');
    bindGroup('w2-zero', 'zero');
    bindGroup('w2-seq', 'seqlen');

    ['mbs', 'ga'].forEach(k => {
      const el = host.querySelector(`#w2-${k}`);
      const out = host.querySelector(`#w2-${k}-out`);
      el.addEventListener('input', () => {
        state[k === 'mbs' ? 'mbs' : 'gradAcc'] = parseInt(el.value, 10);
        out.textContent = el.value;
        render();
      });
    });
    render();
  })();
})();
