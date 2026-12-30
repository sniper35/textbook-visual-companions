/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 5 interactive widgets.
 * Two interactive SVG widgets:
 *   1. #w-pp-schedule       : Interactive Pipeline Schedule Gantt & Stage-0 Activation Explorer
 *                             (AFAB, 1F1B, Interleaved 1F1B [Depth/Megatron/Breadth], ZB-H1, ZB-H2, DualPipe)
 *   2. #w-pp-comm-tradeoff  : Pipeline Bubble vs Inter-Node P2P Latency & Interleaving Trade-Off Calculator
 * Pure simulation helpers are exposed via window.CH05_SIM (and module.exports in Node) for exhaustive testing.
 */
(function () {
  'use strict';

  const COL = {
    fwd: '#58c4dd',
    fwd2: '#5cd0b3',
    bwd: '#ff862f',
    bwd2: '#ff79c6',
    wgrad: '#c084fc',
    act: '#5cd0b3',
    comm: '#f0ac5f',
    ok: '#83c167',
    bubble: '#fc6255',
    hi: '#ffff00',
    grid: '#232838',
    axis: '#7f8799',
    text: '#e6eaf2',
    muted: '#9ba3b5',
    bg: '#0c0f16',
  };

  function round9(v) { return Math.round(v * 1e9) / 1e9; }

  // ------------------------------------------------------------------ Deadlock-free Pipeline Simulator
  function simulatePipeline(mode, p, m, v, tbRatio, chunkN) {
    p = Math.max(1, Math.round(p));
    m = Math.max(1, Math.round(m));
    v = Math.max(1, Math.round(v || 1));
    tbRatio = Number.isFinite(tbRatio) && tbRatio > 0 ? tbRatio : 2.0;
    if (mode === 'zb_h1' || mode === 'zb_h2') return simZeroBubble(mode, p, m, tbRatio);
    if (mode === 'dualpipe') return simDualPipe(p, m, tbRatio);

    const vEff = mode === 'interleaved' ? v : 1;
    const nVstages = p * vEff;
    const tf = 1.0 / vEff;
    const tb = tbRatio / vEff;
    const nWave = mode === 'afab' ? m : Math.max(1, Math.min(m, chunkN != null ? chunkN : p));
    const eps = 1e-11;

    const opsDone = new Map();
    const gpuBusy = new Array(p).fill(0);
    const scheduled = [];
    const live = Array.from({ length: p }, () => new Set());
    const peakChunks = new Array(p).fill(0);

    // Wave-ordered per-GPU queues for F (chunks 0..v-1) and B (chunks v-1..0).
    const pendingF = Array.from({ length: p }, () => []);
    const pendingB = Array.from({ length: p }, () => []);
    const nWaves = Math.ceil(m / nWave);
    for (let g = 0; g < p; g++) {
      for (let w = 0; w < nWaves; w++) {
        const mbEnd = Math.min(m, (w + 1) * nWave);
        for (let c = 0; c < vEff; c++) {
          const s = c * p + g;
          for (let mb = w * nWave; mb < mbEnd; mb++) pendingF[g].push([mb, s]);
        }
        for (let c = vEff - 1; c >= 0; c--) {
          const s = c * p + g;
          for (let mb = w * nWave; mb < mbEnd; mb++) pendingB[g].push([mb, s]);
        }
      }
    }

    const totalOps = 2 * m * nVstages;
    const keyOf = (k, mb, s) => `${k}:${mb}:${s}`;
    const doneAt = (k, mb, s) => {
      const val = opsDone.get(keyOf(k, mb, s));
      return val === undefined ? Infinity : val;
    };

    const fReady = (mb, s, t) =>
      (s === 0 || doneAt('F', mb, s - 1) <= t + eps) &&
      (mb === 0 || doneAt('F', mb - 1, s) <= t + eps);

    const bReady = (mb, s, t) => {
      if (doneAt('F', mb, s) > t + eps) return false;
      if (s < nVstages - 1 && doneAt('B', mb, s + 1) > t + eps) return false;
      if (mb > 0 && doneAt('B', mb - 1, s) > t + eps) return false;
      if (mode === 'afab' && pendingF[s % p].length > 0) return false;
      return true;
    };

    const warmup = new Array(p).fill(0);
    const chunkCap = new Array(p).fill(m * vEff);
    if (mode === 'interleaved') {
      for (let g = 0; g < p; g++) {
        if (nWave >= m) {
          warmup[g] = pendingF[g].length;
          chunkCap[g] = pendingF[g].length;
        } else if (nWave < p) {
          warmup[g] = Math.min(pendingF[g].length, (p - g) * vEff);
          chunkCap[g] = Math.max(vEff, (p - g) * vEff);
        } else {
          warmup[g] = Math.min(pendingF[g].length, (vEff - 1) * p + 2 * (p - 1 - g) + 1);
          chunkCap[g] = Math.max(vEff, (vEff - 1) * p + 2 * (p - 1 - g) + 1);
        }
      }
    }
    const fDoneCnt = new Array(p).fill(0);
    const lastKind = new Array(p).fill('F');

    let t = 0;
    const events = new Set([0]);
    let guard = 0;
    while (scheduled.length < totalOps) {
      if (++guard > totalOps * 10 + 100) throw new Error(`Guard exceeded in ${mode}`);
      let nextT = Infinity;
      for (const ev of events) { if (ev >= t - eps && ev < nextT) nextT = ev; }
      t = nextT;
      events.delete(t);

      for (let i = 0; i < scheduled.length; i++) {
        const op = scheduled[i];
        if (op.kind === 'B' && Math.abs(op.t1 - t) <= eps) {
          live[op.gpu].delete(`${op.mb}:${op.vstage}`);
        }
      }

      for (let g = 0; g < p; g++) {
        if (gpuBusy[g] > t + eps) continue;
        let pickKind = null, pickPair = null;

        if (mode === 'afab') {
          const rF = pendingF[g].filter(([mb, s]) => fReady(mb, s, t));
          const rB = pendingB[g].filter(([mb, s]) => bReady(mb, s, t));
          if (rF.length) {
            rF.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
            pickKind = 'F'; pickPair = rF[0];
          } else if (rB.length) {
            rB.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
            pickKind = 'B'; pickPair = rB[0];
          }
        } else if (mode === '1f1b') {
          const cap = p - g;
          const rF = pendingF[g].filter(([mb, s]) => fReady(mb, s, t));
          const rB = pendingB[g].filter(([mb, s]) => bReady(mb, s, t));
          if (rB.length && (live[g].size >= cap || !rF.length)) {
            rB.sort((a, b) => a[0] - b[0]);
            pickKind = 'B'; pickPair = rB[0];
          } else if (rF.length && live[g].size < cap) {
            rF.sort((a, b) => a[0] - b[0]);
            pickKind = 'F'; pickPair = rF[0];
          }
        } else {
          const bCand = pendingB[g].find(([mb, s]) => bReady(mb, s, t)) || null;
          const fCand = pendingF[g].find(([mb, s]) =>
            fReady(mb, s, t) && !(nWave < m && s < p && live[g].size >= chunkCap[g])
          ) || null;
          if (fDoneCnt[g] < warmup[g]) {
            if (fCand) { pickKind = 'F'; pickPair = fCand; }
            else if (bCand) { pickKind = 'B'; pickPair = bCand; }
          } else if (lastKind[g] === 'F') {
            if (bCand) { pickKind = 'B'; pickPair = bCand; }
            else if (fCand) { pickKind = 'F'; pickPair = fCand; }
          } else {
            if (fCand) { pickKind = 'F'; pickPair = fCand; }
            else if (bCand) { pickKind = 'B'; pickPair = bCand; }
          }
        }

        if (pickKind && pickPair) {
          const [mb, s] = pickPair;
          const dur = pickKind === 'F' ? tf : tb;
          const t1 = round9(t + dur);
          scheduled.push({ gpu: g, t0: round9(t), t1, kind: pickKind, mb, vstage: s, stream: 0 });
          opsDone.set(keyOf(pickKind, mb, s), t1);
          gpuBusy[g] = t1;
          events.add(t1);
          lastKind[g] = pickKind;
          if (pickKind === 'F') {
            const idx = pendingF[g].findIndex(x => x[0] === mb && x[1] === s);
            if (idx >= 0) pendingF[g].splice(idx, 1);
            fDoneCnt[g] += 1;
            live[g].add(`${mb}:${s}`);
            if (live[g].size > peakChunks[g]) peakChunks[g] = live[g].size;
          } else {
            const idx = pendingB[g].findIndex(x => x[0] === mb && x[1] === s);
            if (idx >= 0) pendingB[g].splice(idx, 1);
          }
        }
      }

      if (scheduled.length < totalOps) {
        let minF = Infinity;
        for (const ev of events) { if (ev > t + eps && ev < minF) minF = ev; }
        if (!Number.isFinite(minF)) throw new Error(`Deadlock in ${mode} (p=${p}, m=${m}, v=${vEff})`);
        t = minF;
      }
    }

    const makespan = scheduled.reduce((mx, o) => Math.max(mx, o.t1), 0);
    const tIdeal = m * (1.0 + tbRatio);
    const tBubble = Math.max(0, makespan - tIdeal);
    return {
      mode, p, m, v: vEff, chunkN: nWave,
      makespan, tIdeal, tBubble,
      rBubble: tBubble / tIdeal,
      fBubble: tBubble / makespan,
      utilPct: (1 - tBubble / makespan) * 100,
      peakS0: peakChunks[0] / vEff,
      hops: 2 * (nVstages - 1),
      ops: scheduled,
    };
  }

  function simZeroBubble(mode, p, m, tbRatio) {
    const tf = 1.0, tb = tbRatio / 2.0, tw = tbRatio / 2.0, eps = 1e-11;
    const opsDone = new Map();
    const gpuBusy = new Array(p).fill(0);
    const scheduled = [];
    const live = Array.from({ length: p }, () => new Set());
    const peak = new Array(p).fill(0);
    const pF = Array.from({ length: p }, () => Array.from({ length: m }, (_, i) => i));
    const pB = Array.from({ length: p }, () => Array.from({ length: m }, (_, i) => i));
    const pW = Array.from({ length: p }, () => Array.from({ length: m }, (_, i) => i));
    const totalOps = 3 * m * p;
    const doneAt = (k, mb, g) => { const v = opsDone.get(`${k}:${mb}:${g}`); return v === undefined ? Infinity : v; };

    let t = 0;
    const events = new Set([0]);
    let guard = 0;
    while (scheduled.length < totalOps) {
      if (++guard > totalOps * 10 + 100) throw new Error(`Guard exceeded in ${mode}`);
      let nextT = Infinity;
      for (const ev of events) { if (ev >= t - eps && ev < nextT) nextT = ev; }
      t = nextT; events.delete(t);
      for (let i = 0; i < scheduled.length; i++) {
        const op = scheduled[i];
        if (op.kind === 'B' && Math.abs(op.t1 - t) <= eps) live[op.gpu].delete(op.mb);
      }
      for (let g = 0; g < p; g++) {
        if (gpuBusy[g] > t + eps) continue;
        const rB = pB[g].filter(mb => doneAt('F', mb, g) <= t + eps && (g === p - 1 || doneAt('B', mb, g + 1) <= t + eps) && (mb === 0 || doneAt('B', mb - 1, g) <= t + eps));
        const rF = pF[g].filter(mb => (g === 0 || doneAt('F', mb, g - 1) <= t + eps) && (mb === 0 || doneAt('F', mb - 1, g) <= t + eps));
        const rW = pW[g].filter(mb => doneAt('B', mb, g) <= t + eps && (mb === 0 || doneAt('W', mb - 1, g) <= t + eps));
        const cap = mode === 'zb_h1' ? (p - g) : (2 * p - 1 - g);
        let k = null, mb = null;
        if (rB.length) { k = 'B'; mb = rB[0]; }
        else if (rF.length && live[g].size < cap) { k = 'F'; mb = rF[0]; }
        else if (rW.length) { k = 'W'; mb = rW[0]; }
        if (k) {
          const dur = k === 'F' ? tf : (k === 'B' ? tb : tw);
          const t1 = round9(t + dur);
          scheduled.push({ gpu: g, t0: round9(t), t1, kind: k, mb, vstage: g, stream: 0 });
          opsDone.set(`${k}:${mb}:${g}`, t1); gpuBusy[g] = t1; events.add(t1);
          if (k === 'F') { pF[g].splice(pF[g].indexOf(mb), 1); live[g].add(mb); if (live[g].size > peak[g]) peak[g] = live[g].size; }
          else if (k === 'B') pB[g].splice(pB[g].indexOf(mb), 1);
          else pW[g].splice(pW[g].indexOf(mb), 1);
        }
      }
      if (scheduled.length < totalOps) {
        let minF = Infinity;
        for (const ev of events) { if (ev > t + eps && ev < minF) minF = ev; }
        if (!Number.isFinite(minF)) throw new Error(`Deadlock in ${mode} (p=${p}, m=${m})`);
        t = minF;
      }
    }
    const makespan = scheduled.reduce((mx, o) => Math.max(mx, o.t1), 0);
    const tIdeal = m * (tf + tb + tw);
    let steadyPeriod = 0;
    for (let g = 0; g < p; g++) {
      let mn = Infinity, mx = 0;
      for (const o of scheduled) { if (o.gpu === g) { if (o.t0 < mn) mn = o.t0; if (o.t1 > mx) mx = o.t1; } }
      if (mx - mn > steadyPeriod) steadyPeriod = mx - mn;
    }
    const tBubble = Math.max(0, makespan - tIdeal);
    const tBubbleSteady = Math.max(0, steadyPeriod - tIdeal);
    return {
      mode, p, m, v: 1, chunkN: 1, makespan, steadyPeriod, tIdeal, tBubble,
      rBubble: tBubble / tIdeal, fBubble: tBubble / makespan,
      fBubbleSteady: tBubbleSteady / steadyPeriod,
      utilPct: (1 - tBubble / makespan) * 100, peakS0: peak[0],
      hops: 2 * (p - 1), ops: scheduled,
    };
  }

  function simDualPipe(p, m, tbRatio) {
    const m0 = Math.ceil(m / 2), m1 = Math.floor(m / 2);
    const tf = 1.0, tb = tbRatio / 2.0, tw = tbRatio / 2.0, eps = 1e-11;
    const gpuOf = (st, s) => (st === 0 ? s : p - 1 - s);
    const opsDone = new Map();
    const gpuBusy = new Array(p).fill(0);
    const scheduled = [];
    const liveStream = Array.from({ length: p }, () => [new Set(), new Set()]);
    const peak = new Array(p).fill(0);
    const pF = Array.from({ length: p }, () => []);
    const pB = Array.from({ length: p }, () => []);
    const pW = Array.from({ length: p }, () => []);
    for (let s = 0; s < p; s++) {
      for (let mb = 0; mb < m0; mb++) { const g = gpuOf(0, s); pF[g].push([0, mb, s]); pB[g].push([0, mb, s]); pW[g].push([0, mb, s]); }
      for (let mb = 0; mb < m1; mb++) { const g = gpuOf(1, s); pF[g].push([1, mb, s]); pB[g].push([1, mb, s]); pW[g].push([1, mb, s]); }
    }
    const totalOps = 3 * (m0 + m1) * p;
    const doneAt = (k, st, mb, s) => { const v = opsDone.get(`${k}:${st}:${mb}:${s}`); return v === undefined ? Infinity : v; };

    let t = 0;
    const events = new Set([0]);
    let guard = 0;
    while (scheduled.length < totalOps) {
      if (++guard > totalOps * 10 + 100) throw new Error('Guard exceeded in dualpipe');
      let nextT = Infinity;
      for (const ev of events) { if (ev >= t - eps && ev < nextT) nextT = ev; }
      t = nextT; events.delete(t);
      for (let i = 0; i < scheduled.length; i++) {
        const op = scheduled[i];
        if (op.kind === 'B' && Math.abs(op.t1 - t) <= eps) liveStream[op.gpu][op.stream].delete(op.mb);
      }
      for (let g = 0; g < p; g++) {
        if (gpuBusy[g] > t + eps) continue;
        const rB = pB[g].filter(([st, mb, s]) => doneAt('F', st, mb, s) <= t + eps && (s === p - 1 || doneAt('B', st, mb, s + 1) <= t + eps) && (mb === 0 || doneAt('B', st, mb - 1, s) <= t + eps));
        const rF = pF[g].filter(([st, mb, s]) => (s === 0 || doneAt('F', st, mb, s - 1) <= t + eps) && (mb === 0 || doneAt('F', st, mb - 1, s) <= t + eps) && liveStream[g][st].size < (p - s));
        const rW = pW[g].filter(([st, mb, s]) => doneAt('B', st, mb, s) <= t + eps && (mb === 0 || doneAt('W', st, mb - 1, s) <= t + eps));
        const pref = g < Math.floor(p / 2) ? 0 : 1;
        let k = null, item = null;
        if (rB.length) {
          rB.sort((a, b) => a[1] - b[1] || b[2] - a[2] || (a[0] !== pref ? 0 : 1) - (b[0] !== pref ? 0 : 1));
          k = 'B'; item = rB[0];
        } else if (rF.length) {
          rF.sort((a, b) => a[1] - b[1] || b[2] - a[2] || (a[0] === pref ? 0 : 1) - (b[0] === pref ? 0 : 1));
          k = 'F'; item = rF[0];
        } else if (rW.length) {
          rW.sort((a, b) => a[1] - b[1] || (a[0] === pref ? 0 : 1) - (b[0] === pref ? 0 : 1));
          k = 'W'; item = rW[0];
        }
        if (k && item) {
          const [st, mb, s] = item;
          const dur = k === 'F' ? tf : (k === 'B' ? tb : tw);
          const t1 = round9(t + dur);
          const mbGlob = st === 0 ? mb : m0 + mb;
          scheduled.push({ gpu: g, t0: round9(t), t1, kind: k, mb: mbGlob, vstage: s, stream: st });
          opsDone.set(`${k}:${st}:${mb}:${s}`, t1); gpuBusy[g] = t1; events.add(t1);
          const arr = k === 'F' ? pF[g] : (k === 'B' ? pB[g] : pW[g]);
          const idx = arr.findIndex(x => x[0] === st && x[1] === mb && x[2] === s);
          if (idx >= 0) arr.splice(idx, 1);
          if (k === 'F') {
            liveStream[g][st].add(mbGlob);
            const tot = liveStream[g][0].size + liveStream[g][1].size;
            if (tot > peak[g]) peak[g] = tot;
          }
        }
      }
      if (scheduled.length < totalOps) {
        let minF = Infinity;
        for (const ev of events) { if (ev > t + eps && ev < minF) minF = ev; }
        if (!Number.isFinite(minF)) throw new Error(`Deadlock in dualpipe (p=${p}, m=${m})`);
        t = minF;
      }
    }
    const makespan = scheduled.reduce((mx, o) => Math.max(mx, o.t1), 0);
    const tIdeal = (m0 + m1) * (tf + tb + tw);
    const tBubble = Math.max(0, makespan - tIdeal);
    return {
      mode: 'dualpipe', p, m, v: 1, chunkN: 1, makespan, tIdeal, tBubble,
      rBubble: tBubble / tIdeal, fBubble: tBubble / makespan,
      utilPct: (1 - tBubble / makespan) * 100, peakS0: peak[0],
      hops: 2 * (p - 1), ops: scheduled,
    };
  }

  function computeStage0Trace(res) {
    const evs = [];
    for (const op of res.ops) {
      if (op.gpu !== 0) continue;
      if (op.kind === 'F') evs.push([op.t0, 1 / res.v]);
      if (op.kind === 'B') evs.push([op.t1, -1 / res.v]);
    }
    evs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const pts = [[0, 0]];
    let cur = 0;
    for (const [t, d] of evs) {
      pts.push([t, cur]);
      cur = Math.max(0, Math.round((cur + d) * 1000) / 1000);
      pts.push([t, cur]);
    }
    pts.push([res.makespan, cur]);
    return pts;
  }

  // Trade-off calculator helper for Widget 2: restricts v strictly to exact integer divisors of L / p.
  function computeCommTradeoff(cfg) {
    const L = cfg.L, h = cfg.h, p = cfg.p, m = cfg.m;
    const b = cfg.b || 1, s = cfg.s || 4096;
    const F = (cfg.tflops || 480) * 1e12;
    const Bnet = cfg.bwGbs * 1e9;
    const alpha = cfg.latUs * 1e-6;
    const lStage = Math.max(1, Math.floor(L / p));
    const exactStage = (L % p === 0);
    const validVs = [];
    for (let v = 1; v <= lStage; v++) {
      if (lStage % v === 0) validVs.push(v);
    }
    if (!validVs.length) validVs.push(1);

    const rows = [];
    let bestV = validVs[0], bestStepMs = Infinity;
    for (const v of validVs) {
      const lVs = lStage / v; // exact integer >= 1
      const tF = (32 * b * s * h * h * lVs) / F;
      const tB = 2 * tF;
      const tIdeal = m * v * (tF + tB);
      const tBub = (p - 1) * (tF + tB);
      const tP2p = (2 * b * s * h) / Bnet + alpha;
      const tComm = 2 * m * v * tP2p;
      const tTotal = tIdeal + tBub + tComm;
      const bubPct = (tBub / tTotal) * 100;
      const commPct = (tComm / tTotal) * 100;
      const utilPct = (tIdeal / tTotal) * 100;
      const commToComp = tP2p / tF;
      if (tTotal * 1e3 < bestStepMs) { bestStepMs = tTotal * 1e3; bestV = v; }
      rows.push({
        v, lVs,
        tIdealMs: tIdeal * 1e3, tBubMs: tBub * 1e3, tCommMs: tComm * 1e3, tTotalMs: tTotal * 1e3,
        bubPct, commPct, utilPct, commToComp,
        rBubble: (p - 1) / (v * m),
      });
    }
    const ppRatioBf16 = F / (16 * h * lStage * Bnet);
    const ppRatioFp8 = F / (32 * h * lStage * Bnet);
    const tpRatioBf16 = ((p - 1) / (4 * h)) * (F / Bnet);
    return { rows, validVs, lStage, exactStage, bestV, bestStepMs, ppRatioBf16, ppRatioFp8, tpRatioBf16 };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { simulatePipeline, computeStage0Trace, computeCommTradeoff };
  }
  if (typeof window !== 'undefined') {
    window.CH05_SIM = { simulatePipeline, computeStage0Trace, computeCommTradeoff };
  }
  if (typeof document === 'undefined') return;

  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

  /* ================================================================
   * Widget 1 (#w-pp-schedule): Pipeline Schedule Gantt & Stage-0 Cap
   * ================================================================ */
  (function () {
    const root = document.querySelector('#w-pp-schedule');
    if (!root) return;

    const btnModes = Array.from(root.querySelectorAll('[data-mode]'));
    const btnOrders = Array.from(root.querySelectorAll('[data-order]'));
    const slP = root.querySelector('#pp-p');
    const slM = root.querySelector('#pp-m');
    const slV = root.querySelector('#pp-v');
    const slTb = root.querySelector('#pp-tb');
    const outP = root.querySelector('#pp-p-val');
    const outM = root.querySelector('#pp-m-val');
    const outV = root.querySelector('#pp-v-val');
    const outTb = root.querySelector('#pp-tb-val');
    const vWrap = root.querySelector('#pp-v-wrap');
    const orderRow = root.querySelector('#pp-order-row');
    const svgBox = root.querySelector('#pp-gantt-svg');
    const readout = root.querySelector('#pp-schedule-readout');

    let mode = '1f1b';
    let order = 'megatron'; // 'depth' | 'megatron' | 'breadth'

    function syncButtons() {
      btnModes.forEach(b => {
        const on = b.dataset.mode === mode;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      btnOrders.forEach(b => {
        const on = b.dataset.order === order;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      const isInter = mode === 'interleaved';
      if (vWrap) vWrap.style.opacity = isInter ? '1' : '0.42';
      if (slV) slV.disabled = !isInter;
      if (orderRow) orderRow.style.display = isInter ? 'flex' : 'none';
    }

    function render() {
      const p = Number(slP.value);
      const m = Number(slM.value);
      const v = mode === 'interleaved' ? Number(slV.value) : 1;
      const tbRatio = Number(slTb.value);
      outP.textContent = String(p);
      outM.textContent = String(m);
      outV.textContent = String(v);
      outTb.textContent = `${tbRatio.toFixed(1)}×`;

      const chunkN = order === 'depth' ? 1 : (order === 'breadth' ? m : p);
      const res = simulatePipeline(mode, p, m, v, tbRatio, chunkN);
      const trace = computeStage0Trace(res);

      // Build responsive wide SVG containing both Gantt chart and Stage-0 live activation strip.
      const W = 880;
      const rowH = Math.max(24, Math.min(34, Math.floor(220 / p)));
      const rowGap = 6;
      const gx = 74, gy = 30, gw = W - 96;
      const ganttH = p * (rowH + rowGap) - rowGap;
      const stripY = gy + ganttH + 54;
      const stripH = 104;
      const H = stripY + stripH + 26;
      const X = t => gx + (t / res.makespan) * gw;

      const parts = [];
      parts.push(`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Pipeline schedule Gantt and Stage 0 activation memory">`);
      parts.push(`<defs><pattern id="pp-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="${COL.bubble}" stroke-opacity="0.34" stroke-width="2"/></pattern></defs>`);
      parts.push(`<rect x="0" y="0" width="${W}" height="${H}" rx="8" fill="${COL.bg}"/>`);

      // Legend header.
      const leg = [['Forward (F)', COL.fwd], ['Backward (B)', COL.bwd]];
      if (mode === 'interleaved' && v > 1) leg.push(['Chunk 2+ (F)', COL.fwd2], ['Chunk 2+ (B)', COL.bwd2]);
      if (mode === 'zb_h1' || mode === 'zb_h2' || mode === 'dualpipe') leg.push(['Weight grad (W)', COL.wgrad]);
      if (mode === 'dualpipe') leg.push(['Stream 1 (F/B)', COL.fwd2]);
      leg.push(['Bubble (idle)', COL.bubble]);
      let lx = gx;
      for (const [lbl, col] of leg) {
        parts.push(`<rect x="${lx}" y="9" width="10" height="10" rx="2" fill="${col}" fill-opacity="0.82"/>`);
        parts.push(`<text x="${lx + 15}" y="18" fill="${COL.muted}" font-size="11.5" font-family="Inter,sans-serif">${esc(lbl)}</text>`);
        lx += lbl.length * 6.5 + 34;
      }

      // GPU rows + red hatched background rails (idle gaps show through automatically).
      for (let g = 0; g < p; g++) {
        const ry = gy + g * (rowH + rowGap);
        parts.push(`<text x="${gx - 10}" y="${ry + rowH / 2 + 4}" text-anchor="end" fill="${COL.text}" font-size="12" font-family="JetBrains Mono,monospace">GPU ${g}</text>`);
        parts.push(`<rect x="${gx}" y="${ry}" width="${gw}" height="${rowH}" rx="4" fill="#131722" stroke="${COL.grid}" stroke-width="1"/>`);
        parts.push(`<rect x="${gx + 1}" y="${ry + 1}" width="${gw - 2}" height="${rowH - 2}" rx="3" fill="url(#pp-hatch)"/>`);
      }

      // Active scheduled operation cells.
      for (const op of res.ops) {
        const ry = gy + op.gpu * (rowH + rowGap);
        const bx = X(op.t0), bw = Math.max(1.5, X(op.t1) - bx);
        const chunk = Math.floor(op.vstage / p);
        let col = op.kind === 'F' ? COL.fwd : (op.kind === 'B' ? COL.bwd : COL.wgrad);
        if (mode === 'interleaved' && v > 1) {
          if (op.kind === 'F') col = chunk % 2 === 0 ? COL.fwd : COL.fwd2;
          if (op.kind === 'B') col = chunk % 2 === 0 ? COL.bwd : COL.bwd2;
        }
        if (mode === 'dualpipe') {
          if (op.kind === 'F') col = op.stream === 0 ? COL.fwd : COL.fwd2;
          if (op.kind === 'B') col = op.stream === 0 ? COL.bwd : COL.bwd2;
        }
        parts.push(`<rect x="${(bx + 0.8).toFixed(1)}" y="${ry + 2}" width="${Math.max(1, bw - 1.6).toFixed(1)}" height="${rowH - 4}" rx="3" fill="#0d111a"/>`);
        parts.push(`<rect x="${(bx + 0.8).toFixed(1)}" y="${ry + 2}" width="${Math.max(1, bw - 1.6).toFixed(1)}" height="${rowH - 4}" rx="3" fill="${col}" fill-opacity="0.34" stroke="${col}" stroke-width="1.3"/>`);
        const fs = bw < 26 ? 9.5 : 11;
        if (bw >= `${op.kind}${op.mb}`.length * fs * 0.6 + 4) {
          parts.push(`<text x="${(bx + bw / 2).toFixed(1)}" y="${ry + rowH / 2 + 4}" text-anchor="middle" fill="#ffffff" font-size="${fs}" font-family="JetBrains Mono,monospace" font-weight="600">${op.kind}${op.mb}</text>`);
        }
      }

      // Time axis ticks with x-axis label shifted cleanly +14 px below ticks.
      const stepTick = res.makespan > 40 ? 10 : (res.makespan > 20 ? 5 : (res.makespan > 10 ? 2 : 1));
      const tickY = gy + ganttH + 16;
      for (let tk = 0; tk <= Math.floor(res.makespan); tk += stepTick) {
        parts.push(`<text x="${X(tk).toFixed(1)}" y="${tickY}" text-anchor="middle" fill="${COL.axis}" font-size="10.5" font-family="JetBrains Mono,monospace">${tk}</text>`);
      }
      parts.push(`<text x="${gx + gw / 2}" y="${tickY + 16}" text-anchor="middle" fill="${COL.muted}" font-size="10.5" font-family="Inter,sans-serif">time (t<tspan dy="3" font-size="8.5">f</tspan><tspan dy="-3"> units)</tspan></text>`);

      // Synchronized Stage-0 live activation strip chart.
      const maxY = Math.max(m, p, res.peakS0, 2);
      const sy0 = stripY + 18, sh = stripH - 28;
      const Ys = val => sy0 + sh - (val / maxY) * sh;
      parts.push(`<rect x="${gx}" y="${stripY}" width="${gw}" height="${stripH}" rx="6" fill="#0f131c" stroke="${COL.grid}" stroke-width="1"/>`);
      parts.push(`<text x="${gx + 10}" y="${stripY + 13}" fill="${COL.act}" font-size="11" font-family="Inter,sans-serif" font-weight="600">Stage-0 live activations (microbatch equivalents)</text>`);
      parts.push(`<text x="${gx + gw - 10}" y="${stripY + 13}" text-anchor="end" fill="${COL.muted}" font-size="11" font-family="JetBrains Mono,monospace">peak = ${res.peakS0.toFixed(1)} (AFAB = ${m}, 1F1B cap = ${Math.min(m, p)})</text>`);

      // Dashed reference lines for 1F1B cap (min(m,p)) and AFAB peak (m).
      const yCap = Ys(Math.min(m, p));
      parts.push(`<line x1="${gx}" y1="${yCap.toFixed(1)}" x2="${gx + gw}" y2="${yCap.toFixed(1)}" stroke="${COL.ok}" stroke-opacity="0.55" stroke-dasharray="4,3" stroke-width="1.2"/>`);
      parts.push(`<text x="${gx - 8}" y="${(yCap + 3).toFixed(1)}" text-anchor="end" fill="${COL.ok}" font-size="10" font-family="JetBrains Mono,monospace">p=${Math.min(m, p)}</text>`);
      if (m !== Math.min(m, p)) {
        const yM = Ys(m);
        parts.push(`<line x1="${gx}" y1="${yM.toFixed(1)}" x2="${gx + gw}" y2="${yM.toFixed(1)}" stroke="${COL.bubble}" stroke-opacity="0.45" stroke-dasharray="3,3" stroke-width="1.1"/>`);
        parts.push(`<text x="${gx - 8}" y="${(yM + 3).toFixed(1)}" text-anchor="end" fill="${COL.bubble}" font-size="10" font-family="JetBrains Mono,monospace">m=${m}</text>`);
      }

      const dPath = trace.map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${X(pt[0]).toFixed(1)},${Ys(pt[1]).toFixed(1)}`).join(' ');
      parts.push(`<path d="${dPath}" fill="none" stroke="${COL.act}" stroke-width="2.3"/>`);
      parts.push(`<text x="${gx - 8}" y="${(Ys(0) + 3).toFixed(1)}" text-anchor="end" fill="${COL.axis}" font-size="10" font-family="JetBrains Mono,monospace">0</text>`);
      parts.push('</svg>');
      svgBox.innerHTML = parts.join('');

      const modeNames = {
        afab: 'AFAB (GPipe)',
        '1f1b': '1F1B',
        interleaved: `Interleaved 1F1B (v = ${v}, N = ${res.chunkN})`,
        zb_h1: 'Zero-Bubble ZB-H1',
        zb_h2: 'Zero-Bubble ZB-H2',
        dualpipe: 'DualPipe (bidirectional)',
      };
      const zbNote = mode === 'zb_h2'
        ? ` Staggered multi-iteration period = <code>${res.steadyPeriod.toFixed(1)}</code> (<code>${(res.fBubbleSteady * 100).toFixed(1)}%</code> steady-state bubble).` : '';
      const oddNote = (mode === 'dualpipe' && (p % 2 === 1 || m % 2 === 1))
        ? ' DualPipe balances best when both <i>p</i> and <i>m</i> are even.' : '';
      const wtNote = mode === 'dualpipe' ? ' Weight storage per GPU: <b>2×</b> stage weights.' : '';
      readout.innerHTML =
        `<p><strong>${modeNames[mode]}</strong> at <i>p</i> = ${p}, <i>m</i> = ${m}, <i>t</i><sub>b</sub>/<i>t</i><sub>f</sub> = ${tbRatio.toFixed(1)}: ` +
        `makespan = <code>${res.makespan.toFixed(1)}</code> (ideal <code>${res.tIdeal.toFixed(1)}</code>), ` +
        `playbook bubble ratio <i>r</i><sub>bubble</sub> = <code>${res.rBubble.toFixed(3)}</code>, ` +
        `wall-clock idle <i>f</i><sub>bubble</sub> = <code>${(res.fBubble * 100).toFixed(1)}%</code> ` +
        `(utilization <code>${res.utilPct.toFixed(1)}%</code>), ` +
        `Stage-0 peak activations = <code>${res.peakS0.toFixed(1)}</code> microbatch equivalents, ` +
        `P2P hops/microbatch = <code>${res.hops}</code>.${zbNote}${wtNote}${oddNote}</p>`;
    }

    btnModes.forEach(b => b.addEventListener('click', () => { mode = b.dataset.mode; syncButtons(); render(); }));
    btnOrders.forEach(b => b.addEventListener('click', () => { order = b.dataset.order; syncButtons(); render(); }));
    [slP, slM, slV, slTb].forEach(el => el.addEventListener('input', render));
    syncButtons();
    render();
  })();

  /* ================================================================
   * Widget 2 (#w-pp-comm-tradeoff): Bubble vs Inter-Node P2P Trade-Off
   * ================================================================ */
  (function () {
    const root = document.querySelector('#w-pp-comm-tradeoff');
    if (!root) return;

    const presets = {
      '8b': { L: 32, h: 4096, p: 8, m: 16, bw: 45, lat: 15 },
      '70b': { L: 80, h: 8192, p: 8, m: 16, bw: 25, lat: 15 },
      '405b': { L: 128, h: 16384, p: 16, m: 32, bw: 45, lat: 20 },
    };
    const btnPresets = Array.from(root.querySelectorAll('[data-preset]'));
    const slL = root.querySelector('#tr-L');
    const slH = root.querySelector('#tr-h');
    const slP = root.querySelector('#tr-p');
    const slM = root.querySelector('#tr-m');
    const slBw = root.querySelector('#tr-bw');
    const slLat = root.querySelector('#tr-lat');
    const outL = root.querySelector('#tr-L-val');
    const outH = root.querySelector('#tr-h-val');
    const outP = root.querySelector('#tr-p-val');
    const outM = root.querySelector('#tr-m-val');
    const outBw = root.querySelector('#tr-bw-val');
    const outLat = root.querySelector('#tr-lat-val');
    const svgBox = root.querySelector('#tr-chart-svg');
    const readout = root.querySelector('#tr-readout');

    let activePreset = '70b';

    function syncPresetBtns() {
      btnPresets.forEach(b => {
        const on = b.dataset.preset === activePreset;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }

    function render() {
      const L = Number(slL.value);
      const h = Number(slH.value);
      const p = Number(slP.value);
      const m = Number(slM.value);
      const bwGbs = Number(slBw.value);
      const latUs = Number(slLat.value);
      outL.textContent = String(L);
      outH.textContent = String(h);
      outP.textContent = String(p);
      outM.textContent = String(m);
      outBw.textContent = `${bwGbs} GB/s`;
      outLat.textContent = `${latUs} µs`;

      const res = computeCommTradeoff({ L, h, p, m, bwGbs, latUs, b: 1, s: 4096, tflops: 480 });
      const rows = res.rows;
      const maxOver = Math.max(25, Math.min(90, Math.ceil(Math.max(...rows.map(r => r.bubPct + r.commPct)) / 10) * 10 + 10));

      const W = 860, H = 314;
      const px = 68, py = 36, pw = 540, ph = 216;
      const nPts = rows.length;
      const Xidx = i => (nPts === 1 ? px + pw / 2 : px + (i / (nPts - 1)) * pw);
      const Y = pct => py + ph - Math.min(1, Math.max(0, pct / maxOver)) * ph;

      const parts = [];
      parts.push(`<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Pipeline bubble versus P2P communication overhead across valid integer virtual stages v">`);
      parts.push(`<rect x="0" y="0" width="${W}" height="${H}" rx="8" fill="${COL.bg}"/>`);
      parts.push(`<clipPath id="tr-clip"><rect x="${px}" y="${py}" width="${pw}" height="${ph}"/></clipPath>`);

      // Y grid & labels.
      const nTicks = 4;
      for (let i = 0; i <= nTicks; i++) {
        const val = (maxOver / nTicks) * i;
        const yy = Y(val);
        parts.push(`<line x1="${px}" y1="${yy.toFixed(1)}" x2="${px + pw}" y2="${yy.toFixed(1)}" stroke="${COL.grid}" stroke-width="1"/>`);
        parts.push(`<text x="${px - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="${COL.axis}" font-size="11" font-family="JetBrains Mono,monospace">${Math.round(val)}%</text>`);
      }
      parts.push(`<line x1="${px}" y1="${py + ph}" x2="${px + pw}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>`);
      parts.push(`<line x1="${px}" y1="${py}" x2="${px}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>`);

      rows.forEach((r, i) => {
        const xx = Xidx(i);
        parts.push(`<text x="${xx.toFixed(1)}" y="${py + ph + 16}" text-anchor="middle" fill="${COL.axis}" font-size="11" font-family="JetBrains Mono,monospace">v=${r.v}</text>`);
        parts.push(`<text x="${xx.toFixed(1)}" y="${py + ph + 29}" text-anchor="middle" fill="${COL.muted}" font-size="9.5" font-family="JetBrains Mono,monospace">${r.lVs}L</text>`);
      });
      parts.push(`<text x="${px + pw / 2}" y="${H - 8}" text-anchor="middle" fill="${COL.muted}" font-size="11.5" font-family="Inter,sans-serif">Valid integer divisors v of L/p = ${res.lStage} (layers per chunk shown below)</text>`);
      parts.push(`<text x="18" y="${py + ph / 2}" text-anchor="middle" fill="${COL.muted}" font-size="12" font-family="Inter,sans-serif" transform="rotate(-90 18 ${py + ph / 2})">Overhead (% of step time)</text>`);

      const lineOf = fn => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${Xidx(i).toFixed(1)},${Y(fn(r)).toFixed(1)}`).join(' ');
      parts.push(`<g clip-path="url(#tr-clip)">`);
      if (nPts > 1) {
        parts.push(`<path d="${lineOf(r => r.bubPct)}" fill="none" stroke="${COL.bubble}" stroke-width="2.3" stroke-dasharray="5,3"/>`);
        parts.push(`<path d="${lineOf(r => r.commPct)}" fill="none" stroke="${COL.comm}" stroke-width="2.3" stroke-dasharray="3,3"/>`);
        parts.push(`<path d="${lineOf(r => r.bubPct + r.commPct)}" fill="none" stroke="${COL.fwd}" stroke-width="2.8"/>`);
      }
      rows.forEach((r, i) => {
        parts.push(`<circle cx="${Xidx(i).toFixed(1)}" cy="${Y(r.bubPct + r.commPct).toFixed(1)}" r="${r.v === res.bestV ? 6 : 4}" fill="${r.v === res.bestV ? COL.ok : COL.fwd}"/>`);
      });
      parts.push(`</g>`);

      // Mark optimal integer divisor v*.
      const bestIdx = rows.findIndex(r => r.v === res.bestV);
      const bestRow = rows[bestIdx];
      const bx = Xidx(bestIdx), by = Y(bestRow.bubPct + bestRow.commPct);
      parts.push(`<line x1="${bx.toFixed(1)}" y1="${py}" x2="${bx.toFixed(1)}" y2="${py + ph}" stroke="${COL.ok}" stroke-opacity="0.55" stroke-dasharray="4,3" stroke-width="1.3"/>`);
      parts.push(`<text x="${Math.min(px + pw - 6, bx + 8).toFixed(1)}" y="${Math.max(py + 15, by - 12).toFixed(1)}" text-anchor="${bx > px + pw - 105 ? 'end' : 'start'}" fill="${COL.ok}" font-size="11.5" font-family="JetBrains Mono,monospace" font-weight="600">v* = ${res.bestV} (${bestRow.utilPct.toFixed(1)}% util)</text>`);

      // Right-hand legend & PP vs TP comparison box.
      const rx = 632, ry = 36, rw = 212;
      parts.push(`<rect x="${rx}" y="${ry}" width="${rw}" height="216" rx="7" fill="#10141e" stroke="${COL.grid}" stroke-width="1.2"/>`);
      parts.push(`<text x="${rx + 12}" y="${ry + 22}" fill="${COL.text}" font-size="12" font-family="Inter,sans-serif" font-weight="600">Curves &amp; PP vs TP</text>`);
      const legItems = [
        ['Total overhead (bub + P2P)', COL.fwd],
        ['Bubble overhead (~1/v)', COL.bubble],
        ['Exposed P2P (~v)', COL.comm],
      ];
      legItems.forEach(([txt, col], idx) => {
        const yy = ry + 44 + idx * 20;
        parts.push(`<line x1="${rx + 12}" y1="${yy - 4}" x2="${rx + 28}" y2="${yy - 4}" stroke="${col}" stroke-width="2.5"/>`);
        parts.push(`<text x="${rx + 34}" y="${yy}" fill="${COL.muted}" font-size="11" font-family="Inter,sans-serif">${esc(txt)}</text>`);
      });

      const adv = res.tpRatioBf16 / res.ppRatioBf16;
      const stats = [
        ['Optimal v*', `${res.bestV} (${bestRow.lVs} L/chunk)`, COL.ok],
        ['PP (v=1) comm/comp', `${res.ppRatioBf16.toFixed(4)}`, COL.ok],
        ['TP (t=p) comm/comp', `${res.tpRatioBf16.toFixed(2)}`, res.tpRatioBf16 > 1 ? COL.bubble : COL.comm],
        ['PP / TP advantage', `${adv.toFixed(0)}×`, COL.hi],
      ];
      stats.forEach(([k, val, col], idx) => {
        const yy = ry + 116 + idx * 24;
        parts.push(`<text x="${rx + 12}" y="${yy}" fill="${COL.muted}" font-size="11" font-family="Inter,sans-serif">${esc(k)}</text>`);
        parts.push(`<text x="${rx + rw - 12}" y="${yy}" text-anchor="end" fill="${col}" font-size="11.5" font-family="JetBrains Mono,monospace" font-weight="600">${esc(val)}</text>`);
      });
      parts.push('</svg>');
      svgBox.innerHTML = parts.join('');

      const r1 = rows[0], rb = bestRow;
      const divNote = res.exactStage ? '' : ` (Note: ${L} is not divisible by ${p}, using ⌊<i>L</i>/<i>p</i>⌋ = ${res.lStage} layers/stage.)`;
      readout.innerHTML =
        `<p>At <i>L</i> = ${L}, <i>h</i> = ${h}, <i>p</i> = ${p} (${res.lStage} layers/stage, valid integer divisors <i>v</i> ∈ {${res.validVs.join(', ')}}), <i>m</i> = ${m}, and <i>B</i><sub>net</sub> = ${bwGbs} GB/s (${latUs} µs latency, 480 TFLOPS BF16, <i>b</i> = 1, <i>s</i> = 4096): ` +
        `the optimal valid virtual-stage count is <strong><i>v</i><sup>*</sup> = ${res.bestV}</strong> (${rb.lVs} layers/chunk), cutting bubble overhead from ` +
        `<code>${r1.bubPct.toFixed(1)}%</code> to <code>${rb.bubPct.toFixed(1)}%</code> while P2P overhead grows from ` +
        `<code>${r1.commPct.toFixed(1)}%</code> to <code>${rb.commPct.toFixed(1)}%</code>, raising net utilization from ` +
        `<code>${r1.utilPct.toFixed(1)}%</code> to <code>${rb.utilPct.toFixed(1)}%</code>. ` +
        `At the same <i>B</i><sub>net</sub>, PP's BF16 <i>t</i><sub>comm</sub>/<i>t</i><sub>compute</sub> = <code>${res.ppRatioBf16.toFixed(4)}</code> ` +
        `(Appendix A3 FP8: <code>${res.ppRatioFp8.toFixed(4)}</code>) beats TP = ${p} (<code>${res.tpRatioBf16.toFixed(2)}</code>) by ` +
        `<strong>${adv.toFixed(0)}×</strong>.${divNote}</p>`;
    }

    btnPresets.forEach(b => b.addEventListener('click', () => {
      activePreset = b.dataset.preset;
      const pr = presets[activePreset];
      if (pr) { slL.value = pr.L; slH.value = pr.h; slP.value = pr.p; slM.value = pr.m; slBw.value = pr.bw; slLat.value = pr.lat; }
      syncPresetBtns();
      render();
    }));
    [slL, slH, slP, slM, slBw, slLat].forEach(el => el.addEventListener('input', () => {
      activePreset = '';
      syncPresetBtns();
      render();
    }));
    syncPresetBtns();
    render();
  })();
})();
