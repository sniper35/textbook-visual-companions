/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 6 interactive SVG widgets.
 * Two interactive explorers:
 *   1. #w-moe-ep-lab   : MoE Expert Parallelism All-to-All & Node-Bounded Routing Load-Skew Explorer
 *   2. #w-5d-config-lab: Interactive 5D Parallelism Cluster Configurator & Memory/MFU Optimizer
 * Requires assets/ch06-data.js (window.CH06).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    fwd: '#58C4DD', bwd: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
    tp: '#D147BD', ep: '#D147BD', pp: '#ECABC1', cp: '#ECABC1',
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

  function combLog(n, k) {
    if (k < 0 || k > n) return -Infinity;
    let s = 0;
    for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
    return s;
  }

  /* ================================================================
   * Widget 1 (#w-moe-ep-lab): MoE All-to-All & Node-Bounded Routing Lab
   * ================================================================ */
  function computeMoeMetrics(preset, alpha, mCap, cf) {
    const E = preset.E, nodes = preset.nodes, k = preset.k, h = preset.h;
    const effM = Math.max(1, Math.min(mCap, nodes, k));
    const aKey = String(alpha);
    const aKey1 = Number(alpha).toFixed(1);
    const wd = window.CH06 && window.CH06.nodeRouting && window.CH06.nodeRouting.moe_widget_data;
    const entry = wd && wd[preset.key] && (wd[preset.key][aKey] || wd[preset.key][aKey1]);
    const simM = entry && entry.by_m[String(effM)];

    let meanRemoteUncon, meanRemoteBounded, ibKbUncon, ibKbBounded, loads;
    if (simM) {
      meanRemoteUncon = entry.uncon_remote;
      ibKbUncon = entry.uncon_ib_kb;
      meanRemoteBounded = simM.mean_remote;
      ibKbBounded = simM.ib_kb;
      loads = simM.loads;
    } else {
      // Fallback exact uniform combinatorics (used only if CH06 data is unavailable).
      const ePerNode = E / nodes;
      meanRemoteUncon = nodes > 1 ? (nodes - 1) * (1 - Math.exp(combLog(E - ePerNode, k) - combLog(E, k))) : 0;
      meanRemoteBounded = nodes > 1 ? effM * ((nodes - 1) / nodes) : 0;
      ibKbUncon = (2 * meanRemoteUncon * h * 2) / 1e3;
      ibKbBounded = (2 * meanRemoteBounded * h * 2) / 1e3;
      loads = Array.from({ length: E }, () => 1.0);
    }

    const reduction = ibKbBounded > 0.01 ? (ibKbUncon / ibKbBounded) : 1.0;

    // Intra-node NVLink bytes per token for local fan-out (2 * k * h * 2 * (7/8)).
    const nvKb = (2 * k * h * 2 * 0.875) / 1e3;
    // Per-layer transfer time for T = 4,096 tokens/GPU on 50 GB/s IB vs 300 GB/s NVLink.
    const tIbMs = (4096 * ibKbBounded * 1e3) / 50e9 * 1e3;
    const tIbUnconMs = (4096 * ibKbUncon * 1e3) / 50e9 * 1e3;
    const tNvMs = (4096 * nvKb * 1e3) / 300e9 * 1e3;

    // Exact capacity-factor dropping matching simulate_node_bounded_routing (num_tokens = 8192).
    const numTokens = 8192;
    const idealLoad = (numTokens * k) / E;
    const cap = Math.ceil(cf * idealLoad);
    let dropped = 0;
    for (let i = 0; i < loads.length; i++) {
      const cnt = Math.round(loads[i] * idealLoad);
      if (cnt > cap) dropped += (cnt - cap);
    }
    const dropPct = (dropped / (numTokens * k)) * 100;
    const maxLoad = simM ? simM.max_to_mean : loads[0];

    // Pick 8 display bars spanning hottest to coolest experts (sorted descending by load).
    const dispIdx = [];
    for (let b = 0; b < 8; b++) {
      dispIdx.push(Math.min(E - 1, Math.floor((b * (E - 1)) / 7)));
    }
    const dispBars = dispIdx.map(idx => ({ label: `R${idx + 1}`, load: loads[idx] }));

    return {
      effM, unconRemote: meanRemoteUncon, boundedRemote: meanRemoteBounded,
      ibKbUncon, ibKbBounded, reduction, nvKb, tIbMs, tIbUnconMs, tNvMs,
      dropPct, maxLoad, dispBars, usedSimData: Boolean(simM),
    };
  }

  function initMoeLab() {
    const fig = document.getElementById('w-moe-ep-lab');
    if (!fig) return;

    const presets = {
      dsv3: { key: 'dsv3', name: 'DeepSeek-V3 (256E, 32n)', E: 256, nodes: 32, k: 8, h: 7168 },
      mid: { key: 'mid', name: 'Mid-MoE (64E, 8n)', E: 64, nodes: 8, k: 4, h: 5120 },
      mixtral: { key: 'mixtral', name: 'Mixtral-8x7B (8E, 1n)', E: 8, nodes: 1, k: 2, h: 4096 },
    };
    const state = { preset: 'dsv3', alpha: 0.35, mCap: 4, cf: 1.25 };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="MoE architecture preset">
          <button type="button" id="ep-p-dsv3" data-preset="dsv3" aria-pressed="true" class="on">DeepSeek-V3 (256E, 32n)</button>
          <button type="button" id="ep-p-mid" data-preset="mid" aria-pressed="false">Mid-MoE (64E, 8n)</button>
          <button type="button" id="ep-p-mixtral" data-preset="mixtral" aria-pressed="false">Mixtral (8E, 1n)</button>
        </div>
        <div class="seg" role="group" aria-label="Router skew distribution">
          <button type="button" id="ep-a-0" data-alpha="0" aria-pressed="false">Uniform (α=0)</button>
          <button type="button" id="ep-a-035" data-alpha="0.35" aria-pressed="true" class="on">Mod. skew (α=0.35)</button>
          <button type="button" id="ep-a-080" data-alpha="0.8" aria-pressed="false">High skew (α=0.8)</button>
        </div>
      </div>
      <div class="row">
        <label><span>Node cap <i>M</i></span> <input id="ep-m" type="range" min="1" max="8" step="1" value="4"> <output id="ep-m-o">4</output></label>
        <label><span>Capacity factor CF</span> <input id="ep-cf" type="range" min="1.00" max="2.00" step="0.05" value="1.25"> <output id="ep-cf-o">1.25</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="ep-svg" viewBox="0 0 620 318" role="img" aria-label="MoE load skew and node-bounded All-to-All traffic"></svg></div>
        <div class="readout" id="ep-out"></div>
      </div>
    `);

    const pBtns = Array.from(fig.querySelectorAll('[data-preset]'));
    const aBtns = Array.from(fig.querySelectorAll('[data-alpha]'));
    const sM = document.getElementById('ep-m');
    const oM = document.getElementById('ep-m-o');
    const sCf = document.getElementById('ep-cf');
    const oCf = document.getElementById('ep-cf-o');
    const svg = document.getElementById('ep-svg');
    const out = document.getElementById('ep-out');

    function render() {
      const pr = presets[state.preset];
      const maxM = Math.max(1, Math.min(pr.k, pr.nodes));
      sM.max = String(maxM);
      if (state.mCap > maxM) { state.mCap = maxM; sM.value = String(maxM); }
      oM.textContent = String(state.mCap);
      oCf.textContent = state.cf.toFixed(2);

      const m = computeMoeMetrics(pr, state.alpha, state.mCap, state.cf);
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      el('rect', { x: 0, y: 0, width: 620, height: 318, fill: C.bg, rx: 8 }, svg);

      // Left panel: Expert load histogram vs capacity limit CF
      el('rect', { x: 14, y: 16, width: 312, height: 286, fill: '#10131c', stroke: C.grid, rx: 6 }, svg);
      svgText(svg, 170, 36, 'Expert token load vs Capacity Factor (CF)', { fill: C.fg, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle' });

      const x0 = 42, yBot = 256, chartH = 190;
      const peakPlot = Math.max(2.4, m.maxLoad * 1.12);
      const tickStep = peakPlot <= 3 ? 1 : (peakPlot <= 7 ? 2 : (peakPlot <= 18 ? 5 : 10));
      const maxY = Math.ceil(peakPlot / tickStep) * tickStep;
      const Y = v => yBot - Math.min(1, v / maxY) * chartH;
      const bw = 24, gap = 10;

      // Dynamic labeled grid lines (never silently clip tall Zipf bars)
      for (let tick = 0; tick <= maxY; tick += tickStep) {
        const yy = Y(tick);
        el('line', { x1: x0 - 4, y1: yy, x2: 314, y2: yy, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, x0 - 8, yy + 4, `${tick}x`, { fill: C.muted, 'font-size': 10, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' });
      }

      m.dispBars.forEach((b, i) => {
        const bx = x0 + 4 + i * (bw + gap);
        const kept = Math.min(b.load, state.cf);
        const topK = Y(kept), topFull = Y(b.load);
        el('rect', { x: bx, y: topK, width: bw, height: Math.max(1, yBot - topK), fill: C.ep, opacity: 0.82 }, svg);
        if (b.load > state.cf) {
          el('rect', { x: bx, y: topFull, width: bw, height: Math.max(1, topK - topFull), fill: C.oom, opacity: 0.9 }, svg);
        }
        svgText(svg, bx + bw / 2, yBot + 14, b.label, { fill: C.muted, 'font-size': 9.5, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' });
      });

      // Ideal 1.0x and CF limit lines
      el('line', { x1: x0 - 4, y1: Y(1.0), x2: 314, y2: Y(1.0), stroke: C.ok, 'stroke-width': 1.4, 'stroke-dasharray': '4 3' }, svg);
      el('line', { x1: x0 - 4, y1: Y(state.cf), x2: 314, y2: Y(state.cf), stroke: C.hi, 'stroke-width': 2, 'stroke-dasharray': '6 4' }, svg);
      const cfLabelY = Math.min(Y(state.cf) - 6, yBot - 18);
      svgText(svg, 310, cfLabelY, `CF = ${state.cf.toFixed(2)}x`, { fill: C.hi, 'font-size': 10.5, 'font-weight': 600, 'text-anchor': 'end' });
      svgText(svg, 170, 290, `Global drop rate: ${m.dropPct.toFixed(2)}%  (peak expert ${m.maxLoad.toFixed(2)}x)`, {
        fill: m.dropPct > 5 ? C.oom : C.ok, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle',
      });

      // Right panel: Inter-node IB vs Intra-node NVLink All-to-All traffic
      el('rect', { x: 338, y: 16, width: 268, height: 286, fill: '#10131c', stroke: C.grid, rx: 6 }, svg);
      svgText(svg, 472, 36, 'All-to-All traffic & latency (T = 4K/GPU)', { fill: C.fg, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle' });

      const bars = [
        ['Unconstrained IB', m.ibKbUncon, `${m.tIbUnconMs.toFixed(2)} ms`, C.oom],
        [`Node-bound M=${m.effM} IB`, m.ibKbBounded, `${m.tIbMs.toFixed(2)} ms`, C.ok],
        ['Intra-node NVLink', m.nvKb, `${m.tNvMs.toFixed(2)} ms`, C.act],
      ];
      const maxKb = Math.max(220, m.ibKbUncon * 1.15, m.nvKb * 1.15);
      bars.forEach((b, i) => {
        const yy = 74 + i * 68;
        svgText(svg, 352, yy, b[0], { fill: C.fg, 'font-size': 11, 'font-weight': i === 1 ? 600 : 400 });
        svgText(svg, 592, yy, `${b[1].toFixed(1)} KB/tok`, { fill: b[3], 'font-size': 11, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace', 'font-weight': 600 });
        el('rect', { x: 352, y: yy + 8, width: 240, height: 20, fill: '#181c28', rx: 3 }, svg);
        el('rect', { x: 352, y: yy + 8, width: Math.max(2, (b[1] / maxKb) * 240), height: 20, fill: b[3], opacity: 0.85, rx: 3 }, svg);
        svgText(svg, 352, yy + 42, `Per-layer transfer: ${b[2]}`, { fill: C.muted, 'font-size': 10, 'font-family': 'JetBrains Mono, monospace' });
      });

      const badgeText = pr.nodes === 1
        ? 'Single-node EP: 0.0 KB inter-node IB traffic'
        : `IB reduction: ${m.reduction.toFixed(2)}x (${m.unconRemote.toFixed(2)} -> ${m.boundedRemote.toFixed(2)} nodes)`;
      svgText(svg, 472, 290, badgeText, { fill: C.hi, 'font-size': 11, 'font-weight': 600, 'text-anchor': 'middle' });

      out.innerHTML =
        `<p><strong>${pr.name}</strong> (top-${pr.k}, <i>h</i> = ${pr.h.toLocaleString()}, BF16):</p>` +
        `<p>Mean remote nodes contacted: <strong>${m.boundedRemote.toFixed(2)}</strong> vs ${m.unconRemote.toFixed(2)} unconstrained (` +
        `<span class="c-n">${m.reduction.toFixed(2)}× IB savings</span>).</p>` +
        `<p>Inter-node All-to-All: <strong>${m.ibKbBounded.toFixed(1)} KB/token</strong> (${m.tIbMs.toFixed(2)} ms/layer at 50 GB/s IB for 4,096 tokens/GPU); ` +
        `intra-node NVLink fan-out takes only ${m.tNvMs.toFixed(2)} ms.</p>` +
        `<p>Load balance (<i>α</i> = ${state.alpha.toFixed(2)}, CF = ${state.cf.toFixed(2)}): peak expert draws <strong>${m.maxLoad.toFixed(2)}×</strong> ideal mean, ` +
        `dropping <strong>${m.dropPct.toFixed(2)}%</strong> of assignments across the layer.</p>`;
    }

    pBtns.forEach(b => b.addEventListener('click', () => {
      state.preset = b.getAttribute('data-preset');
      setPressed(pBtns, state.preset, 'data-preset');
      render();
    }));
    aBtns.forEach(b => b.addEventListener('click', () => {
      state.alpha = parseFloat(b.getAttribute('data-alpha'));
      setPressed(aBtns, b.getAttribute('data-alpha'), 'data-alpha');
      render();
    }));
    sM.addEventListener('input', () => { state.mCap = parseInt(sM.value, 10); render(); });
    sCf.addEventListener('input', () => { state.cf = parseFloat(sCf.value); render(); });

    render();
  }

  /* ================================================================
   * Widget 2 (#w-5d-config-lab): 5D Parallelism Cluster Configurator
   * ================================================================ */
  const MODELS_5D = {
    '1.34': { name: '1.34B Dense', paramsB: 1.34, activeB: 1.34, L: 24, h: 2048, kvRatio: 1.0, moe: false, experts: 1, sharedFrac: 1.0 },
    '3.57': { name: '3.57B Dense', paramsB: 3.57, activeB: 3.57, L: 28, h: 3072, kvRatio: 0.25, moe: false, experts: 1, sharedFrac: 1.0 },
    '8.86': { name: '8.86B Dense', paramsB: 8.86, activeB: 8.86, L: 32, h: 4096, kvRatio: 0.25, moe: false, experts: 1, sharedFrac: 1.0 },
    '70.0': { name: '70B Dense', paramsB: 70.0, activeB: 70.0, L: 80, h: 8192, kvRatio: 0.125, moe: false, experts: 1, sharedFrac: 1.0 },
    '80.0': { name: '80.0B Dense', paramsB: 80.0, activeB: 80.0, L: 80, h: 8192, kvRatio: 0.125, moe: false, experts: 1, sharedFrac: 1.0 },
    'moe':  { name: '8x7B MoE (46.7B)', paramsB: 46.7, activeB: 12.9, L: 32, h: 4096, kvRatio: 0.25, moe: true, experts: 8, sharedFrac: 1.5 / 46.7 },
  };
  const NODE_STOPS = [1, 2, 4, 8, 16, 32, 64];

  function eval5D(spec, nodes, tp, pp, cp, zero, recomp) {
    const nGpus = nodes * 8;
    const seqLen = 4096;
    const gbsSeqs = 256; // 1M tokens at seq_len = 4096
    const gbsToks = gbsSeqs * seqLen;
    const grp = tp * pp * cp;
    if (nGpus % grp !== 0) {
      return { valid: false, reason: `N_gpus (${nGpus}) is not divisible by TP × PP × CP (${grp}).` };
    }
    const dp = nGpus / grp;
    if (dp > gbsSeqs) {
      return { valid: false, reason: `DP (${dp}) exceeds GBS = 256 sequences; raise TP, PP, or CP.` };
    }
    const ep = spec.moe ? Math.min(spec.experts, dp) : 1;

    // Pick largest MBS in {1, 2, 4, 8} that fits memory (or smallest if all OOM) and divides gbsSeqs/dp.
    let chosen = null;
    for (const mbs of [8, 4, 2, 1]) {
      if (gbsSeqs % (dp * mbs) !== 0) continue;
      const gas = gbsSeqs / (dp * mbs);
      const psi = spec.paramsB * 1e9;
      const sharedPsi = spec.moe ? psi * spec.sharedFrac : psi;
      const expertPsi = spec.moe ? psi * (1 - spec.sharedFrac) : 0;
      const dpExp = spec.moe ? Math.max(1, dp / ep) : dp;
      const sharedBase = sharedPsi / (tp * pp);
      const expertBase = expertPsi / (tp * pp * ep);
      const base = sharedBase + expertBase;

      const paramGb = (
        2 * sharedBase / (zero >= 3 ? dp : 1) +
        2 * expertBase / (zero >= 3 ? dpExp : 1)
      ) / 1e9;
      const gradGb = (
        2 * sharedBase / (zero >= 2 ? dp : 1) +
        2 * expertBase / (zero >= 2 ? dpExp : 1)
      ) / 1e9;
      const optGb = (
        12 * sharedBase / (zero >= 1 ? dp : 1) +
        12 * expertBase / (zero >= 1 ? dpExp : 1)
      ) / 1e9;

      const lLocal = spec.L / pp;
      const bpl = (recomp === 'full' ? 2 : 34) * seqLen * mbs * spec.h;
      const inFlight = pp > 1 ? Math.min(pp, gas) : 1;
      const actGb = (lLocal * bpl * inFlight / (tp * cp)) / 1e9;
      const totalGb = paramGb + gradGb + optGb + actGb;
      const fits = totalGb <= 80.0;

      // Analytical H100 step time model matching ch06_examples.py
      const peakFlops = 989e12;
      const hEff = 0.45 + 0.04 * Math.min(1, (spec.h - 2048) / 6144);
      const mbsEff = 1 - 0.04 / Math.sqrt(mbs);
      const effFlops = hEff * mbsEff * peakFlops;
      const recompMult = recomp === 'full' ? 1.30 : 1.0;
      const totalFlops = 6 * (spec.activeB * 1e9) * gbsToks;
      const tCompIdeal = (totalFlops * recompMult) / (nGpus * effFlops);
      const tMb = tCompIdeal / gas;
      const bubbleRatio = pp > 1 ? (pp - 1) / gas : 0;
      const tBubble = tCompIdeal * bubbleRatio;

      const bwTp = tp <= 8 ? 436e9 : 361.7e9; // playbook AllReduce medians, 1 and 2 nodes
      const bwIb = 50e9;
      const bwDp = nodes === 1 ? 300e9 : 50e9;

      const tpBytesMb = tp > 1 ? 4 * lLocal * (2 * (tp - 1) / tp) * mbs * (seqLen / cp) * spec.h * 2 : 0;
      const tTp = (tpBytesMb * gas / bwTp) * 0.70 + (tp > 1 ? 4 * lLocal * gas * (tp <= 8 ? 15e-6 : 65e-6) : 0);

      const dpRing = dp > 1 ? (dp - 1) / dp : 0;
      let tDp = 0;
      if (zero === 3) {
        const dpBytes = 3 * (2 * base) * dpRing * (1 + 0.15 * (gas - 1));
        const raw = dpBytes / bwDp + (dp > 1 ? 2 * lLocal * 45e-6 : 0);
        tDp = Math.max(0, raw - 0.65 * tCompIdeal) + 0.08 * raw;
      } else {
        const dpBytes = 2 * (2 * base) * dpRing;
        const raw = dpBytes / bwDp + (dp > 1 ? 120e-6 * Math.log2(Math.max(2, dp)) : 0);
        tDp = Math.max(0, raw - (2 / 3) * tMb) + 0.06 * raw;
      }

      const ppBytes = pp > 1 ? 2 * mbs * (seqLen / cp) * spec.h * 2 * gas : 0;
      const tPp = (ppBytes / bwIb) * 0.25 + (pp > 1 ? 2 * gas * 35e-6 : 0);
      const cpBytes = cp > 1 ? lLocal * 3 * (cp - 1) * 4 * mbs * (seqLen / cp) * (spec.h * spec.kvRatio) * gas : 0;
      const tCp = Math.max(0, cpBytes / bwIb - 0.25 * tCompIdeal);

      const interNode = nodes > 1 && (dp > 1 || pp > 1 || tp > 8 || cp > 1);
      const tComp = tCompIdeal * (interNode ? 1.04 : 1.0);
      const tStep = tComp + tBubble + tTp + tDp + tPp + tCp;
      const mfu = (totalFlops / (nGpus * peakFlops * tStep)) * 100;

      const cand = {
        valid: true, fits, dp, tp, pp, cp, ep, zero, mbs, gas, recomp,
        paramGb, gradGb, optGb, actGb, totalGb,
        bubblePct: (bubbleRatio / (1 + bubbleRatio)) * 100,
        tCompMs: tComp * 1e3, tBubbleMs: tBubble * 1e3, tTpMs: tTp * 1e3,
        tDpMs: tDp * 1e3, tOtherMs: (tPp + tCp) * 1e3, tStepMs: tStep * 1e3, mfu,
      };
      if (fits && (!chosen || !chosen.fits || cand.mfu > chosen.mfu)) chosen = cand;
      else if (!chosen) chosen = cand;
    }
    return chosen || { valid: false, reason: 'No valid MBS divides GBS / DP.' };
  }

  // Memory model of eval5D for one dense layout of tile 40 (decimal GB).
  function modelMemGb(spec, c, bytesPerToken) {
    const states = 16 * spec.paramsB / (c.tp * c.pp) - (c.zero >= 1 ? 12 * spec.paramsB / (c.tp * c.pp) * (1 - 1 / c.dp) : 0);
    return states + (spec.L / c.pp) * bytesPerToken * 4096 * c.mbs * spec.h * Math.min(c.pp, c.gas) / c.tp / 1e9;
  }

  function autoOptimize5D(spec, nodes) {
    let best = null;
    for (const tp of [1, 2, 4, 8, 16]) {
      for (const pp of [1, 2, 4, 8, 16, 32]) {
        for (const cp of [1, 2, 4]) {
          for (const zero of [0, 1, 2, 3]) {
            for (const recomp of ['selective', 'full']) {
              const r = eval5D(spec, nodes, tp, pp, cp, zero, recomp);
              if (r.valid && r.fits && (!best || r.mfu > best.mfu)) best = r;
            }
          }
        }
      }
    }
    return best;
  }

  function init5DLab() {
    const fig = document.getElementById('w-5d-config-lab');
    if (!fig) return;
    const D = window.CH06 || {};
    const heatMap = {};
    (D.heatmap || []).forEach(it => { heatMap[`${it.nodes}_${it.model}`] = it.cell; });

    const state = { model: '80.0', nodeIdx: 4, tp: 4, pp: 32, cp: 1, zero: 0, recomp: 'full' }; // 16 nodes = 128 GPUs

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Model size">
          <button type="button" id="c5-m-1" data-model="1.34" aria-pressed="false">1.34B</button>
          <button type="button" id="c5-m-3" data-model="3.57" aria-pressed="false">3.57B</button>
          <button type="button" id="c5-m-8" data-model="8.86" aria-pressed="false">8.86B</button>
          <button type="button" id="c5-m-70" data-model="70.0" aria-pressed="false">70B</button>
          <button type="button" id="c5-m-80" data-model="80.0" aria-pressed="true" class="on">80.0B</button>
          <button type="button" id="c5-m-moe" data-model="moe" aria-pressed="false">8×7B MoE</button>
        </div>
        <label><span>Cluster nodes</span> <input id="c5-nodes" type="range" min="0" max="6" step="1" value="4"> <output id="c5-nodes-o">16n (128G)</output></label>
        <div class="btn-row"><button type="button" id="c5-auto" aria-pressed="false">Auto-Optimize (3-Step)</button></div>
      </div>
      <div class="row">
        <div class="seg" role="group" aria-label="Tensor Parallelism">
          <button type="button" id="c5-tp-1" data-tp="1" aria-pressed="false">TP=1</button>
          <button type="button" id="c5-tp-2" data-tp="2" aria-pressed="false">TP=2</button>
          <button type="button" id="c5-tp-4" data-tp="4" aria-pressed="true" class="on">TP=4</button>
          <button type="button" id="c5-tp-8" data-tp="8" aria-pressed="false">TP=8</button>
          <button type="button" id="c5-tp-16" data-tp="16" aria-pressed="false">TP=16</button>
        </div>
        <div class="seg" role="group" aria-label="Pipeline Parallelism">
          <button type="button" id="c5-pp-1" data-pp="1" aria-pressed="false">PP=1</button>
          <button type="button" id="c5-pp-2" data-pp="2" aria-pressed="false">PP=2</button>
          <button type="button" id="c5-pp-4" data-pp="4" aria-pressed="false">PP=4</button>
          <button type="button" id="c5-pp-8" data-pp="8" aria-pressed="false">PP=8</button>
          <button type="button" id="c5-pp-16" data-pp="16" aria-pressed="false">PP=16</button>
          <button type="button" id="c5-pp-32" data-pp="32" aria-pressed="true" class="on">PP=32</button>
        </div>
      </div>
      <div class="row">
        <div class="seg" role="group" aria-label="Context Parallelism">
          <button type="button" id="c5-cp-1" data-cp="1" aria-pressed="true" class="on">CP=1</button>
          <button type="button" id="c5-cp-2" data-cp="2" aria-pressed="false">CP=2</button>
          <button type="button" id="c5-cp-4" data-cp="4" aria-pressed="false">CP=4</button>
        </div>
        <div class="seg" role="group" aria-label="ZeRO stage">
          <button type="button" id="c5-z-0" data-zero="0" aria-pressed="true" class="on">ZeRO-0</button>
          <button type="button" id="c5-z-1" data-zero="1" aria-pressed="false">ZeRO-1</button>
          <button type="button" id="c5-z-2" data-zero="2" aria-pressed="false">ZeRO-2</button>
          <button type="button" id="c5-z-3" data-zero="3" aria-pressed="false">ZeRO-3</button>
        </div>
        <div class="seg" role="group" aria-label="Activation recomputation">
          <button type="button" id="c5-r-sel" data-recomp="selective" aria-pressed="false">Selective rec</button>
          <button type="button" id="c5-r-full" data-recomp="full" aria-pressed="true" class="on">Full rec</button>
        </div>
      </div>
      <div class="split">
        <div class="scroll"><svg id="c5-svg" viewBox="0 0 620 326" role="img" aria-label="5D Parallelism HBM memory fit and step time breakdown"></svg></div>
        <div class="readout" id="c5-out"></div>
      </div>
    `);

    const mBtns = Array.from(fig.querySelectorAll('[data-model]'));
    const tpBtns = Array.from(fig.querySelectorAll('[data-tp]'));
    const ppBtns = Array.from(fig.querySelectorAll('[data-pp]'));
    const cpBtns = Array.from(fig.querySelectorAll('[data-cp]'));
    const zBtns = Array.from(fig.querySelectorAll('[data-zero]'));
    const rBtns = Array.from(fig.querySelectorAll('[data-recomp]'));
    const sNodes = document.getElementById('c5-nodes');
    const oNodes = document.getElementById('c5-nodes-o');
    const btnAuto = document.getElementById('c5-auto');
    const svg = document.getElementById('c5-svg');
    const out = document.getElementById('c5-out');

    function syncButtons() {
      setPressed(mBtns, state.model, 'data-model');
      setPressed(tpBtns, state.tp, 'data-tp');
      setPressed(ppBtns, state.pp, 'data-pp');
      setPressed(cpBtns, state.cp, 'data-cp');
      setPressed(zBtns, state.zero, 'data-zero');
      setPressed(rBtns, state.recomp, 'data-recomp');
    }

    function render() {
      const nodes = NODE_STOPS[state.nodeIdx];
      const spec = MODELS_5D[state.model];
      oNodes.textContent = `${nodes}n (${nodes * 8}G)`;
      const res = eval5D(spec, nodes, state.tp, state.pp, state.cp, state.zero, state.recomp);
      const measured = heatMap[`${nodes}_${state.model}`] || null;

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      el('rect', { x: 0, y: 0, width: 620, height: 326, fill: C.bg, rx: 8 }, svg);

      if (!res.valid) {
        el('rect', { x: 24, y: 80, width: 572, height: 140, fill: '#1b1114', stroke: C.oom, rx: 8, 'stroke-width': 1.8 }, svg);
        svgText(svg, 310, 134, 'Configuration constraint violated', { fill: C.oom, 'font-size': 15, 'font-weight': 600, 'text-anchor': 'middle' });
        svgText(svg, 310, 164, res.reason, { fill: C.fg, 'font-size': 12.5, 'text-anchor': 'middle' });
        svgText(svg, 310, 194, 'Click Auto-Optimize (3-Step) to snap to a valid memory-fitting layout.', { fill: C.hi, 'font-size': 11.5, 'text-anchor': 'middle' });
        out.innerHTML = `<p><strong>Invalid topology:</strong> ${res.reason}</p><p>Press <strong>Auto-Optimize (3-Step)</strong> to search valid (TP, PP, CP, DP, ZeRO, MBS) layouts for ${spec.name} on ${nodes * 8} GPUs.</p>`;
        return;
      }

      // Left panel: HBM memory breakdown stacked bar vs 80 GB limit
      el('rect', { x: 14, y: 16, width: 256, height: 294, fill: '#10131c', stroke: C.grid, rx: 6 }, svg);
      svgText(svg, 142, 36, 'Per-GPU HBM memory (16Ψ)', { fill: C.fg, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle' });

      const maxMem = Math.max(100, res.totalGb * 1.15);
      const yBot = 258, barH = 192, barX = 62, barW = 76;
      const Ym = v => yBot - Math.min(1.04, v / maxMem) * barH;

      [0, 40, 80, Math.round(maxMem)].forEach(tk => {
        if (tk > maxMem * 1.02) return;
        const yy = Ym(tk);
        el('line', { x1: 48, y1: yy, x2: 158, y2: yy, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, 44, yy + 4, `${tk}`, { fill: C.muted, 'font-size': 10, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' });
      });

      const segs = [
        ['Params', res.paramGb, C.fwd],
        ['Grads', res.gradGb, C.bwd],
        ['Opt', res.optGb, C.opt],
        ['Acts', res.actGb, C.act],
      ];
      let acc = 0;
      segs.forEach((sg, i) => {
        const yTop = Ym(acc + sg[1]), yLo = Ym(acc);
        el('rect', { x: barX, y: yTop, width: barW, height: Math.max(0.5, yLo - yTop), fill: sg[2], opacity: 0.86 }, svg);
        acc += sg[1];
        // Legend on right of bar
        const ly = 86 + i * 32;
        el('rect', { x: 168, y: ly - 8, width: 10, height: 10, fill: sg[2] }, svg);
        svgText(svg, 184, ly, `${sg[0]}`, { fill: C.fg, 'font-size': 10.5 });
        svgText(svg, 184, ly + 13, `${sg[1].toFixed(1)} GB`, { fill: sg[2], 'font-size': 10, 'font-family': 'JetBrains Mono, monospace' });
      });

      // 80 GB limit line
      el('line', { x1: 48, y1: Ym(80), x2: 158, y2: Ym(80), stroke: C.oom, 'stroke-width': 2, 'stroke-dasharray': '6 4' }, svg);
      svgText(svg, 156, Ym(80) - 5, '80 GB HBM', { fill: C.oom, 'font-size': 9.5, 'text-anchor': 'end', 'font-weight': 600 });

      const statusCol = res.fits ? C.ok : C.oom;
      svgText(svg, 142, 282, `Total: ${res.totalGb.toFixed(1)} GB  (${res.fits ? 'FITS' : 'OOM'})`, {
        fill: statusCol, 'font-size': 11.5, 'font-weight': 600, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
      });
      svgText(svg, 142, 298, `DP=${res.dp}  GAS=${res.gas}  MBS=${res.mbs}`, {
        fill: C.muted, 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace',
      });

      // Right panel: Step time breakdown & MFU vs Playbook measured H100 benchmark
      el('rect', { x: 282, y: 16, width: 324, height: 294, fill: '#10131c', stroke: C.grid, rx: 6 }, svg);
      svgText(svg, 444, 36, 'Analytical H100 step breakdown & MFU', { fill: C.fg, 'font-size': 12, 'font-weight': 600, 'text-anchor': 'middle' });

      const tParts = [
        ['Compute', res.tCompMs, C.fwd],
        ['PP Bubble', res.tBubbleMs, C.oom],
        ['TP Comm', res.tTpMs, C.tp],
        ['DP/ZeRO', res.tDpMs, C.comm],
        ['PP/CP Comm', res.tOtherMs, C.act],
      ];
      let curX = 300;
      const totW = 288;
      tParts.forEach(tp => {
        const w = (tp[1] / Math.max(0.01, res.tStepMs)) * totW;
        if (w > 0.4) el('rect', { x: curX, y: 56, width: w, height: 26, fill: tp[2], opacity: 0.88 }, svg);
        curX += w;
      });
      el('rect', { x: 300, y: 56, width: totW, height: 26, fill: 'none', stroke: C.grid }, svg);

      // Breakdown list
      tParts.forEach((tp, i) => {
        const ly = 104 + i * 22;
        const pct = (tp[1] / Math.max(0.01, res.tStepMs)) * 100;
        el('rect', { x: 300, y: ly - 8, width: 10, height: 10, fill: tp[2] }, svg);
        svgText(svg, 316, ly, tp[0], { fill: C.fg, 'font-size': 11 });
        svgText(svg, 588, ly, `${tp[1].toFixed(1)} ms (${pct.toFixed(1)}%)`, {
          fill: tp[2], 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace',
        });
      });

      // MFU bars: Analytical vs Playbook H100 measured
      const mfuY = 228;
      svgText(svg, 300, mfuY, `Analytical est MFU (this config)`, { fill: C.fg, 'font-size': 11 });
      svgText(svg, 588, mfuY, `${res.mfu.toFixed(2)}%`, { fill: res.fits ? C.ok : C.oom, 'font-size': 11.5, 'text-anchor': 'end', 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace' });
      el('rect', { x: 300, y: mfuY + 6, width: totW, height: 14, fill: '#181c28', rx: 3 }, svg);
      el('rect', { x: 300, y: mfuY + 6, width: Math.min(totW, (res.mfu / 55) * totW), height: 14, fill: res.fits ? C.ok : C.oom, opacity: 0.85, rx: 3 }, svg);

      const measY = 268;
      if (measured) {
        svgText(svg, 300, measY, `Playbook H100 best (${nodes}n, tile 40)`, { fill: C.hi, 'font-size': 11, 'font-weight': 600 });
        svgText(svg, 588, measY, `${measured.mfu.toFixed(2)}%`, { fill: C.hi, 'font-size': 11.5, 'text-anchor': 'end', 'font-weight': 600, 'font-family': 'JetBrains Mono, monospace' });
        el('rect', { x: 300, y: measY + 6, width: totW, height: 14, fill: '#181c28', rx: 3 }, svg);
        el('rect', { x: 300, y: measY + 6, width: Math.min(totW, (measured.mfu / 55) * totW), height: 14, fill: C.hi, opacity: 0.85, rx: 3 }, svg);
      } else {
        svgText(svg, 300, measY + 8, spec.moe ? 'MoE preset: not in dense tile-40 heatmap' : 'Playbook H100 tile 40: OOM / unmeasured', { fill: C.muted, 'font-size': 10.5 });
      }

      const measLine = measured
        ? `<p>Playbook tile 40 H100 winner for ${spec.name} on ${nodes} nodes: <strong>${measured.mfu.toFixed(2)}% MFU</strong>, ${measured.mem.toFixed(2)} GB (DP=${measured.dp}, TP=${measured.tp}, PP=${measured.pp}, GAS=${measured.gas}, MBS=${measured.mbs}, ZeRO-${measured.zero}). The memory there is a measurement. For that layout the model above gives ${modelMemGb(spec, measured, 34).toFixed(1)} GB with selective and ${modelMemGb(spec, measured, 2).toFixed(1)} GB with full recomputation. It counts parameters, gradients, optimizer states and saved activations only, and tile 40 does not say which recomputation was used.</p>`
        : `<p>Playbook tile 40 reference: ${state.model === '80.0' && nodes <= 2 ? '80.0B is OOM on 1 to 2 nodes (blank cell in heatmap).' : 'analytical model only (outside the 4 dense heatmap columns).'}</p>`;

      const tpNote = state.tp > 8 ? ' <span class="c-bad">Warning: TP = 16 spans two nodes. The model then uses 361.7 GB/s, the AllReduce bandwidth that the playbook measured over two nodes, where TP ≤ 8 gets 436 GB/s.</span>' : '';
      out.innerHTML =
        `<p><strong>${spec.name} on ${nodes} nodes (${nodes * 8} GPUs):</strong> DP=${res.dp}, TP=${res.tp}, PP=${res.pp}, CP=${res.cp}${spec.moe ? `, EP=${res.ep}` : ''}, ZeRO-${res.zero}, MBS=${res.mbs}, GAS=${res.gas} (${res.recomp} recompute).</p>` +
        `<p>Memory per GPU: <strong>${res.totalGb.toFixed(1)} GB</strong> (${res.fits ? `<span class="c-n">fits with ${(80 - res.totalGb).toFixed(1)} GB headroom</span>` : '<span class="c-bad">OOM above 80 GB</span>'}). ` +
        `1F1B bubble: <strong>${res.bubblePct.toFixed(1)}%</strong>. Analytical MFU: <strong>${res.mfu.toFixed(2)}%</strong>.${tpNote}</p>` +
        measLine;
    }

    mBtns.forEach(b => b.addEventListener('click', () => {
      state.model = b.getAttribute('data-model');
      syncButtons(); render();
    }));
    tpBtns.forEach(b => b.addEventListener('click', () => {
      state.tp = parseInt(b.getAttribute('data-tp'), 10);
      syncButtons(); render();
    }));
    ppBtns.forEach(b => b.addEventListener('click', () => {
      state.pp = parseInt(b.getAttribute('data-pp'), 10);
      syncButtons(); render();
    }));
    cpBtns.forEach(b => b.addEventListener('click', () => {
      state.cp = parseInt(b.getAttribute('data-cp'), 10);
      syncButtons(); render();
    }));
    zBtns.forEach(b => b.addEventListener('click', () => {
      state.zero = parseInt(b.getAttribute('data-zero'), 10);
      syncButtons(); render();
    }));
    rBtns.forEach(b => b.addEventListener('click', () => {
      state.recomp = b.getAttribute('data-recomp');
      syncButtons(); render();
    }));
    sNodes.addEventListener('input', () => {
      state.nodeIdx = parseInt(sNodes.value, 10);
      render();
    });
    btnAuto.addEventListener('click', () => {
      const nodes = NODE_STOPS[state.nodeIdx];
      const spec = MODELS_5D[state.model];
      const best = autoOptimize5D(spec, nodes);
      if (best) {
        state.tp = best.tp; state.pp = best.pp; state.cp = best.cp;
        state.zero = best.zero; state.recomp = best.recomp;
        syncButtons();
      }
      btnAuto.setAttribute('aria-pressed', 'true');
      btnAuto.classList.add('on');
      setTimeout(() => {
        btnAuto.setAttribute('aria-pressed', 'false');
        btnAuto.classList.remove('on');
      }, 600);
      render();
    });

    syncButtons();
    render();
  }

  // Expose pure calculation helpers for Node verification harness without polluting UI.
  window.__CH06_WIDGET_TEST = { computeMoeMetrics, eval5D, autoOptimize5D, MODELS_5D, NODE_STOPS };

  initMoeLab();
  init5DLab();
})();
