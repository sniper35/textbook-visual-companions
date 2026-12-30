/* Tazi et al., The Ultra-Scale Playbook (Hugging Face, 2025): Chapter 7 interactive SVG widgets.
 * Two interactive explorers:
 *   1. #w-roofline-lab : GPU Kernel Roofline, Shared-Memory Tiling, Coalescing, and Fusion Lab
 *   2. #w-flash-lab    : FlashAttention-1 vs FlashAttention-2 vs Standard Attention HBM I/O & SRAM Explorer
 * Requires assets/ch07-data.js (window.CH07).
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const C = {
    fwd: '#58C4DD', bwd: '#FF862F', opt: '#CAA3E8', act: '#5CD0B3',
    comm: '#F0AC5F', ok: '#83C167', oom: '#FC6255', hi: '#F4D345',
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

  function addSub(parent, x, y, base, sub, tail, attrs) {
    const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
    t.appendChild(document.createTextNode(base));
    const ts = el('tspan', { dy: '3', 'font-size': '9' }, t);
    ts.textContent = sub;
    if (tail) {
      const t2 = el('tspan', { dy: '-3' }, t);
      t2.textContent = tail;
    }
    return t;
  }

  function setPressed(btns, activeVal, attr) {
    btns.forEach(b => {
      const on = b.getAttribute(attr) === String(activeVal);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.classList.toggle('on', on);
    });
  }

  function fmtMB(mb) {
    if (mb >= 1000) return `${(mb / 1000).toFixed(2)} GB`;
    if (mb >= 10) return `${mb.toFixed(1)} MB`;
    return `${mb.toFixed(2)} MB`;
  }

  /* ============================================================================
   * Pure math kernels (exported via window.CH07_WIDGET_MATH for Node verification)
   * ========================================================================== */
  function computeRooflineState(st) {
    const gpuSpecs = {
      h100: { name: 'H100 SXM5', bw: 3.35, bf16: 989.0, fp32: 67.0 },
      a100: { name: 'A100 80GB SXM4', bw: 2.039, bf16: 312.0, fp32: 19.5 },
    };
    const g = gpuSpecs[st.gpu] || gpuSpecs.h100;
    const isBf16 = st.prec === 'bf16';
    const elemB = isBf16 ? 2 : 4;
    const peak = isBf16 ? g.bf16 : g.fp32;
    const ridge = peak / g.bw;

    // Coalescing efficiency for a 32-thread warp when memory is fetched in 32-byte sectors
    const elemsPerSector = 32 / elemB;
    const touched = new Set();
    for (let t = 0; t < 32; t++) touched.add(Math.floor((t * st.stride) / elemsPerSector));
    const coalEff = (32 * elemB) / (touched.size * 32);

    // 1. Naive untiled GEMM with no cache hits (intensity reduced by unused sector bytes)
    const aiNaive = (2 / (2 * elemB)) * coalEff; // 2 FLOP per 2 elements loaded, scaled by coalescing
    const tfNaive = Math.min(peak, aiNaive * g.bw) / st.div;

    // 2. Shared-memory tiled GEMM (B_t x B_t tile, coalesced loads, affected by warp divergence)
    const aiTiled = st.bt / elemB;
    const tfTiled = Math.min(peak, aiTiled * g.bw) / st.div;

    // 3. Pointwise chain: k_ops sequential ops (2 full-tensor inputs + 1 output for k_ops>=2, e.g. SC1(c))
    // At k_ops = 1 (single unary op): unfused = fused = 2N elems -> exact 1.00x (zero intermediates).
    // For k_ops >= 2: unfused = (2*k_ops + 1)N elems vs fused = 3N elems -> k_ops=5 gives 11N->3N (3.67x).
    const unfusedElems = st.kOps === 1 ? 2 : 2 * st.kOps + 1;
    const fusedElems = st.kOps === 1 ? 2 : 3;
    const flopsChain = Math.max(2, 3 * st.kOps);
    const aiUnfused = flopsChain / (unfusedElems * elemB);
    const aiFused = flopsChain / (fusedElems * elemB);
    const tfUnfused = Math.min(peak, aiUnfused * g.bw);
    const tfFused = Math.min(peak, aiFused * g.bw);
    const fusionGain = unfusedElems / fusedElems;

    return {
      gpuName: g.name, bw: g.bw, peak, ridge, elemB,
      sectorsTouched: touched.size, coalEff,
      aiNaive, tfNaive,
      aiTiled, tfTiled,
      aiUnfused, tfUnfused,
      aiFused, tfFused, fusionGain,
      unfusedElems, fusedElems,
      divEff: 1 / st.div,
    };
  }

  function computeFlashState(st) {
    const N = st.N, d = st.d, Br = st.Br, Bc = st.Bc, causal = st.causal;
    const elemB = 2; // BF16
    const Tr = Math.ceil(N / Br);
    const Tc = Math.ceil(N / Bc);

    // Standard Attention: read Q,K,V + write O (4Nd) + write/read S,P (4N^2)
    const stdBytes = (4 * N * d + 4 * N * N) * elemB;
    const stdPeakBytes = (4 * N * d + 2 * N * N) * elemB;

    // Exact block-level sums (non-causal and causal)
    let fa1Elems = 2 * N * d;
    let fa2Elems = 2 * N * d;
    let activeBlocks = 0;
    for (let i = 0; i < Tr; i++) {
      const r0 = i * Br, r1 = Math.min(r0 + Br, N), nr = r1 - r0;
      for (let j = 0; j < Tc; j++) {
        const c0 = j * Bc, c1 = Math.min(c0 + Bc, N), nc = c1 - c0;
        if (causal && c0 > r1 - 1) continue;
        activeBlocks += 1;
        fa1Elems += 3 * nr * d;
        fa2Elems += 2 * nc * d;
      }
    }
    const fa1Bytes = fa1Elems * elemB;
    const fa2Bytes = fa2Elems * elemB;
    const fa2PeakBytes = 4 * N * d * elemB + 4 * N; // Q,K,V,O in BF16 + LSE in FP32

    // SRAM footprint in KB (Q_i BF16, K_j+V_j BF16, S_ij/P_ij BF16, O_acc FP32)
    const kbQ = (Br * d * 2) / 1024;
    const kbKV = (2 * Bc * d * 2) / 1024;
    const kbSP = (Br * Bc * 2) / 1024;
    const kbO = (Br * d * 4) / 1024;
    const sramTotalKB = kbQ + kbKV + kbSP + kbO;

    return {
      Tr, Tc, activeBlocks, totalBlocks: Tr * Tc,
      stdMB: stdBytes / 1e6,
      fa1MB: fa1Bytes / 1e6,
      fa2MB: fa2Bytes / 1e6,
      stdPeakMB: stdPeakBytes / 1e6,
      fa2PeakMB: fa2PeakBytes / 1e6,
      stdOverFa2: stdBytes / fa2Bytes,
      fa1OverFa2: fa1Bytes / fa2Bytes,
      peakReduction: stdPeakBytes / fa2PeakBytes,
      kbQ, kbKV, kbSP, kbO, sramTotalKB,
      fitsSram: sramTotalKB <= st.sramKB,
    };
  }

  function layoutRooflineLabels(st, m) {
    const x0 = 66, y0 = 32, pw = 508, ph = 236;
    const xr = [0.05, 2048], yr = [0.2, 4000];
    const lx = v => Math.log10(Math.max(xr[0], Math.min(xr[1], v)));
    const ly = v => Math.log10(Math.max(yr[0], Math.min(yr[1], v)));
    const X = v => x0 + ((lx(v) - Math.log10(xr[0])) / (Math.log10(xr[1]) - Math.log10(xr[0]))) * pw;
    const Y = v => y0 + ph - ((ly(v) - Math.log10(yr[0])) / (Math.log10(yr[1]) - Math.log10(yr[0]))) * ph;

    const rx = X(m.ridge);
    const ridgeRight = rx > x0 + pw - 135;
    const ridgeLbl = `Ridge ${m.ridge.toFixed(1)} FLOP/B`;
    const ridgeW = ridgeLbl.length * 6.5 + 8;
    const ridgeTx = ridgeRight ? rx - 7 : rx + 7;
    const ridgeBx = ridgeRight ? ridgeTx - ridgeW + 4 : ridgeTx - 4;

    const peakLbl = `Peak ${m.peak} TFLOP/s`;
    const peakW = peakLbl.length * 6.3 + 8;
    const peakY = Y(m.peak) - 10;

    // Fixed boxes that point labels must never overlap
    const placed = [
      { id: 'ridge', x1: ridgeBx, y1: y0 + ph - 22, x2: ridgeBx + ridgeW, y2: y0 + ph - 6 },
      { id: 'peak', x1: x0 + pw - 8 - peakW, y1: peakY - 12, x2: x0 + pw - 4, y2: peakY + 4 },
    ];

    const overlaps = (a, b, pad = 3) => !(a.x2 + pad <= b.x1 || b.x2 + pad <= a.x1 || a.y2 + pad <= b.y1 || b.y2 + pad <= a.y1);
    const inBounds = b => b.x1 >= x0 + 2 && b.x2 <= x0 + pw - 2 && b.y1 >= y0 + 2 && b.y2 <= y0 + ph - 2;

    const specs = [
      { id: 'fused', ai: m.aiFused, tf: m.tfFused, col: C.act, label: `Fused (${m.aiFused.toFixed(2)} F/B)`, pref: 'above-left' },
      { id: 'unfused', ai: m.aiUnfused, tf: m.tfUnfused, col: C.comm, label: `Unfused (${m.aiUnfused.toFixed(2)} F/B)`, pref: 'above-left' },
      { id: 'naive', ai: m.aiNaive, tf: m.tfNaive, col: C.oom, label: `Naive GEMM (${m.tfNaive.toFixed(1)} TF)`, pref: 'below-right' },
      { id: 'tiled', ai: m.aiTiled, tf: m.tfTiled, col: C.fwd, label: `Tiled B=${st.bt} (${m.tfTiled.toFixed(1)} TF)`, pref: 'below-right' },
    ];

    // Seed all 4 dot bounding boxes (r=5.5 + margin -> +/-7 px) so no label pill covers any dot
    const dotBoxes = specs.map(sp => {
      const dpx = X(sp.ai), dpy = Y(Math.max(yr[0] * 1.1, sp.tf));
      return { id: `dot-${sp.id}`, x1: dpx - 7, y1: dpy - 7, x2: dpx + 7, y2: dpy + 7 };
    });

    // Segment-vs-AABB intersection helper so preferred candidates avoid leaders crossing other labels
    const segHitsBox = (x1, y1, x2, y2, b) => {
      let t0 = 0, t1 = 1;
      const dx = x2 - x1, dy = y2 - y1;
      const checks = [[-dx, x1 - b.x1], [dx, b.x2 - x1], [-dy, y1 - b.y1], [dy, b.y2 - y1]];
      for (const [p, q] of checks) {
        if (Math.abs(p) < 1e-9) { if (q < 0) return false; }
        else {
          const r = q / p;
          if (p < 0) { if (r > t1) return false; if (r > t0) t0 = r; }
          else { if (r < t0) return false; if (r < t1) t1 = r; }
        }
      }
      return t0 <= t1;
    };

    const leaderTarget = (px, py, c) => {
      const lx = Math.max(c.bx, Math.min(c.bx + c.w, px));
      const ly = Math.max(c.by, Math.min(c.by + c.h, py));
      return { lx, ly, dist: Math.hypot(lx - px, ly - py) };
    };

    const outPts = [];
    for (const sp of specs) {
      const px = X(sp.ai), py = Y(Math.max(yr[0] * 1.1, sp.tf));
      const estW = sp.label.length * 6.4 + 10;
      const makeBox = (anchor, tx, ty) => {
        const bx = anchor === 'end' ? tx - estW + 4 : tx - 4;
        return { anchor, tx, ty, bx, by: ty - 11, w: estW, h: 15, x1: bx, y1: ty - 11, x2: bx + estW, y2: ty + 4 };
      };
      const cands = sp.pref === 'above-left' ? [
        makeBox('end', px - 10, py - 12),
        makeBox('start', x0 + 6, py - 24),
        makeBox('start', px + 10, py + 16),
        makeBox('start', px + 10, py + 21),
        makeBox('end', px - 10, py - 30),
        makeBox('start', x0 + 6, py - 42),
        makeBox('start', px + 10, py - 14),
        makeBox('start', px + 10, py + 34),
      ] : [
        makeBox('start', px + 10, py + 15),
        makeBox('start', px + 10, py + 20),
        makeBox('start', px + 10, py + 25),
        makeBox('end', px - 10, py + 17),
        makeBox('start', px + 10, py + 33),
        makeBox('end', px - 10, py - 12),
        makeBox('start', px + 10, py - 14),
        makeBox('start', x0 + 6, py + 33),
      ];
      // Add vertical and horizontal fallback sweeps to guarantee zero label-label AND zero label-dot overlap
      for (let shift = -18; shift >= -140; shift -= 16) {
        cands.push(makeBox('start', Math.min(x0 + pw - estW - 4, Math.max(x0 + 6, px + 10)), py + shift));
        cands.push(makeBox('end', Math.min(x0 + pw - 6, Math.max(x0 + estW + 4, px - 10)), py + shift));
        cands.push(makeBox('start', x0 + 6, py + shift));
      }
      for (let shift = 18; shift <= 140; shift += 16) {
        cands.push(makeBox('start', Math.min(x0 + pw - estW - 4, Math.max(x0 + 6, px + 10)), py + shift));
        cands.push(makeBox('end', Math.min(x0 + pw - 6, Math.max(x0 + estW + 4, px - 10)), py + shift));
        cands.push(makeBox('start', x0 + 6, py + shift));
      }
      // Final full-grid safety sweep across clean columns
      for (const colX of [x0 + 6, x0 + 180, x0 + pw - estW - 6]) {
        for (let rowY = y0 + 20; rowY <= y0 + ph - 26; rowY += 18) {
          cands.push(makeBox('start', colX, rowY));
        }
      }
      const baseValid = c => inBounds(c) && placed.every(p => !overlaps(c, p)) && dotBoxes.every(d => !overlaps(c, d, 1));
      const cleanLeader = c => {
        const lt = leaderTarget(px, py, c);
        if (lt.dist <= 24) return true;
        return placed.every(p => !segHitsBox(px, py, lt.lx, lt.ly, p));
      };
      let chosen = cands.find(c => baseValid(c) && cleanLeader(c));
      if (!chosen) chosen = cands.find(baseValid);
      if (!chosen) chosen = cands.find(c => inBounds(c) && placed.every(p => !overlaps(c, p))) || cands[0];
      const lt = leaderTarget(px, py, chosen);
      placed.push(Object.assign({ id: sp.id }, chosen));
      outPts.push(Object.assign({}, sp, chosen, { px, py, leaderX: lt.lx, leaderY: lt.ly, leaderDist: lt.dist }));
    }
    return { x0, y0, pw, ph, xr, yr, X, Y, rx, ridgeRight, ridgeLbl, ridgeW, ridgeTx, ridgeBx, peakLbl, peakY, outPts, placed, dotBoxes };
  }

  if (typeof window !== 'undefined') {
    window.CH07_WIDGET_MATH = { computeRooflineState, computeFlashState, layoutRooflineLabels };
  }

  /* ============================================================================
   * Widget 1 (#w-roofline-lab): GPU Kernel Roofline, Tiling & Fusion Lab
   * ========================================================================== */
  function initRooflineLab() {
    const fig = document.getElementById('w-roofline-lab');
    if (!fig) return;

    const st = { gpu: 'h100', prec: 'bf16', bt: 64, stride: 1, kOps: 4, div: 1 };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="GPU hardware preset">
          <button type="button" id="rl-gpu-h100" data-gpu="h100" aria-pressed="true" class="on">H100 SXM5</button>
          <button type="button" id="rl-gpu-a100" data-gpu="a100" aria-pressed="false">A100 80GB</button>
        </div>
        <div class="seg" role="group" aria-label="Precision mode">
          <button type="button" id="rl-p-bf16" data-prec="bf16" aria-pressed="true" class="on">BF16 Tensor</button>
          <button type="button" id="rl-p-fp32" data-prec="fp32" aria-pressed="false">FP32 CUDA</button>
        </div>
        <label><span>Tile <i>B</i><sub>t</sub></span> <input id="rl-bt" type="range" min="8" max="256" step="8" value="64"> <output id="rl-bt-o">64</output></label>
      </div>
      <div class="row">
        <label><span>Stride <i>s</i></span> <input id="rl-stride" type="range" min="1" max="32" step="1" value="1"> <output id="rl-stride-o">1</output></label>
        <label><span>Fused ops <i>k</i></span> <input id="rl-kops" type="range" min="1" max="6" step="1" value="4"> <output id="rl-kops-o">4</output></label>
        <label><span>Divergence <i>d</i><sub>w</sub></span> <input id="rl-div" type="range" min="1" max="4" step="1" value="1"> <output id="rl-div-o">1x</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="rl-svg" viewBox="0 0 600 328" role="img" aria-label="Log-log GPU Roofline showing tiled GEMM, strided naive GEMM, and fused pointwise kernels"></svg></div>
        <div class="readout" id="rl-out"></div>
      </div>
    `);

    const gpuBtns = Array.from(fig.querySelectorAll('[data-gpu]'));
    const precBtns = Array.from(fig.querySelectorAll('[data-prec]'));
    const inBt = document.getElementById('rl-bt');
    const outBt = document.getElementById('rl-bt-o');
    const inStride = document.getElementById('rl-stride');
    const outStride = document.getElementById('rl-stride-o');
    const inKops = document.getElementById('rl-kops');
    const outKops = document.getElementById('rl-kops-o');
    const inDiv = document.getElementById('rl-div');
    const outDiv = document.getElementById('rl-div-o');
    const svg = document.getElementById('rl-svg');
    const out = document.getElementById('rl-out');

    function render() {
      const m = computeRooflineState(st);
      outBt.textContent = String(st.bt);
      outStride.textContent = String(st.stride);
      outKops.textContent = String(st.kOps);
      outDiv.textContent = `${st.div}x`;

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 600, height: 328, fill: C.bg, rx: 6 }, svg);

      const lay = layoutRooflineLabels(st, m);
      const { x0, y0, pw, ph, xr, yr, X, Y, rx, ridgeRight, ridgeLbl, ridgeW, ridgeTx, ridgeBx, peakLbl, peakY, outPts } = lay;

      // Clip group for plot interior
      const defs = el('defs', {}, svg);
      const cp = el('clipPath', { id: 'rl-clip' }, defs);
      el('rect', { x: x0, y: y0, width: pw, height: ph }, cp);

      // Grid lines
      for (const yv of [1, 10, 100, 1000]) {
        const yy = Y(yv);
        el('line', { x1: x0, y1: yy, x2: x0 + pw, y2: yy, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, x0 - 8, yy + 4, String(yv), { fill: C.muted, 'font-size': 11, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace' });
      }
      for (const xv of [0.1, 1, 10, 100, 1000]) {
        const xx = X(xv);
        el('line', { x1: xx, y1: y0, x2: xx, y2: y0 + ph, stroke: C.grid, 'stroke-width': 1 }, svg);
        svgText(svg, xx, y0 + ph + 16, String(xv), { fill: C.muted, 'font-size': 11, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace' });
      }
      el('rect', { x: x0, y: y0, width: pw, height: ph, fill: 'none', stroke: C.dim, 'stroke-width': 1.2 }, svg);

      svgText(svg, x0 + pw / 2, y0 + ph + 36, 'Arithmetic Intensity (FLOP / byte from HBM)', { fill: C.muted, 'font-size': 11.5, 'text-anchor': 'middle' });
      svgText(svg, 18, y0 + ph / 2, 'Achievable TFLOP/s', {
        fill: C.muted, 'font-size': 11.5, 'text-anchor': 'middle',
        transform: `rotate(-90 18 ${y0 + ph / 2})`,
      });
      svgText(svg, x0 + pw / 2, 20, `${m.gpuName} Roofline (${st.prec === 'bf16' ? 'BF16 Tensor' : 'FP32 CUDA'}: ${m.peak} TFLOP/s, ${m.bw} TB/s HBM)`, {
        fill: C.fg, 'font-size': 12.5, 'font-weight': '600', 'text-anchor': 'middle',
      });

      const plotG = el('g', { 'clip-path': 'url(#rl-clip)' }, svg);
      // Roofline polyline
      const rPts = [
        `${X(xr[0]).toFixed(1)},${Y(xr[0] * m.bw).toFixed(1)}`,
        `${X(m.ridge).toFixed(1)},${Y(m.peak).toFixed(1)}`,
        `${X(xr[1]).toFixed(1)},${Y(m.peak).toFixed(1)}`,
      ].join(' ');
      el('polyline', { points: rPts, fill: 'none', stroke: C.ok, 'stroke-width': 2.4 }, plotG);

      // Ridge vertical line (label anchored near bottom of plot, never colliding with Peak roof label)
      el('line', {
        x1: rx, y1: y0, x2: rx, y2: y0 + ph,
        stroke: C.hi, 'stroke-width': 1.3, 'stroke-dasharray': '5,4',
      }, plotG);
      el('rect', {
        x: ridgeBx, y: y0 + ph - 22, width: ridgeW, height: 16, rx: 3,
        fill: C.bg, 'fill-opacity': 0.88,
      }, plotG);
      svgText(plotG, ridgeTx, y0 + ph - 10, ridgeLbl, {
        fill: C.hi, 'font-size': 10.5, 'text-anchor': ridgeRight ? 'end' : 'start', 'font-family': 'JetBrains Mono, monospace',
      });

      // Roof ceiling label well above flat roof line
      svgText(plotG, x0 + pw - 8, peakY, peakLbl, {
        fill: C.ok, 'font-size': 10.5, 'text-anchor': 'end', 'font-weight': '600',
      });

      // Fusion jump arrow from unfused to fused pointwise
      el('line', {
        x1: X(m.aiUnfused), y1: Y(Math.max(0.22, m.tfUnfused)),
        x2: X(m.aiFused), y2: Y(Math.max(0.22, m.tfFused)),
        stroke: C.act, 'stroke-width': 1.8, 'stroke-dasharray': '3,2',
      }, plotG);

      // 3-pass z-order draw: (1) leader lines, (2) dots, (3) pill backgrounds + text labels on top
      outPts.forEach(pt => {
        if (pt.leaderDist > 24) {
          el('line', {
            x1: pt.px, y1: pt.py, x2: pt.leaderX, y2: pt.leaderY,
            stroke: pt.col, 'stroke-width': 0.9, 'stroke-opacity': 0.65,
          }, plotG);
        }
      });
      outPts.forEach(pt => {
        el('circle', { cx: pt.px, cy: pt.py, r: 5.5, fill: pt.col, stroke: C.bg, 'stroke-width': 1.5 }, plotG);
      });
      outPts.forEach(pt => {
        el('rect', { x: pt.bx, y: pt.by, width: pt.w, height: pt.h, rx: 3, fill: C.bg, 'fill-opacity': 0.88 }, plotG);
        svgText(plotG, pt.tx, pt.ty, pt.label, { fill: pt.col, 'font-size': 10.5, 'text-anchor': pt.anchor, 'font-weight': '600' });
      });

      // Compact legend row at bottom
      const legY = 319;
      const legs = [
        [C.oom, 'Naive/strided'], [C.fwd, 'Tiled GEMM'], [C.comm, 'Unfused chain'], [C.act, 'Fused chain'],
      ];
      legs.forEach(([col, txt], i) => {
        const lx = 70 + i * 130;
        el('circle', { cx: lx, cy: legY - 4, r: 4, fill: col }, svg);
        svgText(svg, lx + 9, legY, txt, { fill: C.muted, 'font-size': 10.5 });
      });

      const regime = m.aiTiled >= m.ridge ? 'Compute-bound' : 'HBM memory-bound';
      const tileSpeedup = m.tfTiled / Math.max(1e-6, m.tfNaive);
      out.innerHTML = `
        <p><b>${m.gpuName} (${st.prec === 'bf16' ? 'BF16' : 'FP32'})</b></p>
        <p>Ridge point: <span class="c-a">${m.ridge.toFixed(1)} FLOP/B</span> (${m.peak} TF / ${m.bw} TB/s).</p>
        <p><b>Tiled GEMM (<i>B</i><sub>t</sub> = ${st.bt})</b>: AI = <span class="c-q">${m.aiTiled.toFixed(1)} FLOP/B</span> → <span class="c-q">${m.tfTiled.toFixed(1)} TFLOP/s</span> (${regime}; ${tileSpeedup.toFixed(1)}× over an untiled kernel with no cache hits).</p>
        <p><b>Coalescing (stride ${st.stride})</b>: warp touches <span class="c-bad">${m.sectorsTouched}</span> 32-byte sectors (<span class="c-bad">${(m.coalEff * 100).toFixed(1)}%</span> bus efficiency).</p>
        <p><b>Fusion (${st.kOps} pointwise ops)</b>: HBM traffic drops from ${m.unfusedElems}<i>N</i> to ${m.fusedElems}<i>N</i> elements (<span class="c-n">${m.fusionGain.toFixed(2)}× speedup</span> on HBM-bound shapes).</p>
        <p><b>Warp divergence (${st.div}-way)</b>: effective lane utilization = <span class="c-r">${(m.divEff * 100).toFixed(1)}%</span>.</p>
      `;
    }

    gpuBtns.forEach(b => b.addEventListener('click', () => {
      st.gpu = b.getAttribute('data-gpu');
      setPressed(gpuBtns, st.gpu, 'data-gpu');
      render();
    }));
    precBtns.forEach(b => b.addEventListener('click', () => {
      st.prec = b.getAttribute('data-prec');
      setPressed(precBtns, st.prec, 'data-prec');
      render();
    }));
    inBt.addEventListener('input', () => { st.bt = Number(inBt.value); render(); });
    inStride.addEventListener('input', () => { st.stride = Number(inStride.value); render(); });
    inKops.addEventListener('input', () => { st.kOps = Number(inKops.value); render(); });
    inDiv.addEventListener('input', () => { st.div = Number(inDiv.value); render(); });

    render();
  }

  /* ============================================================================
   * Widget 2 (#w-flash-lab): FlashAttention 1 vs 2 vs Standard HBM & SRAM Explorer
   * ========================================================================== */
  function initFlashLab() {
    const fig = document.getElementById('w-flash-lab');
    if (!fig) return;

    const st = { N: 8192, d: 128, Br: 128, Bc: 64, sramKB: 160, causal: false };

    fig.insertAdjacentHTML('beforeend', `
      <div class="row">
        <div class="seg" role="group" aria-label="Sequence length N">
          <button type="button" id="fl-n-2k" data-n="2048" aria-pressed="false">N = 2K</button>
          <button type="button" id="fl-n-8k" data-n="8192" aria-pressed="true" class="on">N = 8K</button>
          <button type="button" id="fl-n-32k" data-n="32768" aria-pressed="false">N = 32K</button>
          <button type="button" id="fl-n-64k" data-n="65536" aria-pressed="false">N = 64K</button>
        </div>
        <div class="seg" role="group" aria-label="Head dimension d">
          <button type="button" id="fl-d-64" data-d="64" aria-pressed="false">d = 64</button>
          <button type="button" id="fl-d-128" data-d="128" aria-pressed="true" class="on">d = 128</button>
        </div>
        <div class="seg" role="group" aria-label="Causal mask toggle">
          <button type="button" id="fl-c-off" data-causal="false" aria-pressed="true" class="on">Non-causal</button>
          <button type="button" id="fl-c-on" data-causal="true" aria-pressed="false">Causal</button>
        </div>
      </div>
      <div class="row">
        <label><span>Query tile <i>B</i><sub>r</sub></span> <input id="fl-br" type="range" min="32" max="256" step="32" value="128"> <output id="fl-br-o">128</output></label>
        <label><span>KV tile <i>B</i><sub>c</sub></span> <input id="fl-bc" type="range" min="32" max="256" step="32" value="64"> <output id="fl-bc-o">64</output></label>
        <label><span>SRAM cap <i>M</i></span> <input id="fl-sram" type="range" min="64" max="228" step="4" value="160"> <output id="fl-sram-o">160 KB</output></label>
      </div>
      <div class="split">
        <div class="scroll"><svg id="fl-svg" viewBox="0 0 600 332" role="img" aria-label="FlashAttention 1 vs 2 vs Standard Attention HBM traffic and SM SRAM footprint"></svg></div>
        <div class="readout" id="fl-out"></div>
      </div>
    `);

    const nBtns = Array.from(fig.querySelectorAll('[data-n]'));
    const dBtns = Array.from(fig.querySelectorAll('[data-d]'));
    const cBtns = Array.from(fig.querySelectorAll('[data-causal]'));
    const inBr = document.getElementById('fl-br');
    const outBr = document.getElementById('fl-br-o');
    const inBc = document.getElementById('fl-bc');
    const outBc = document.getElementById('fl-bc-o');
    const inSram = document.getElementById('fl-sram');
    const outSram = document.getElementById('fl-sram-o');
    const svg = document.getElementById('fl-svg');
    const out = document.getElementById('fl-out');

    function render() {
      const m = computeFlashState(st);
      outBr.textContent = String(st.Br);
      outBc.textContent = String(st.Bc);
      outSram.textContent = `${st.sramKB} KB`;

      svg.innerHTML = '';
      el('rect', { x: 0, y: 0, width: 600, height: 332, fill: C.bg, rx: 6 }, svg);

      // Top panel: HBM Traffic comparison bars
      svgText(svg, 300, 22, `Exact BF16 HBM Traffic per Head (N = ${st.N.toLocaleString()}, d = ${st.d}, ${st.causal ? 'Causal' : 'Non-causal'})`, {
        fill: C.fg, 'font-size': 12.5, 'font-weight': '600', 'text-anchor': 'middle',
      });

      const maxMB = Math.max(m.stdMB, m.fa1MB, m.fa2MB, 1);
      const bx0 = 136, bwMax = 340;
      const rows = [
        { lbl: 'Standard Attn', mb: m.stdMB, col: C.oom },
        { lbl: 'FA-1 (outer K,V)', mb: m.fa1MB, col: C.comm },
        { lbl: 'FA-2 (outer Q)', mb: m.fa2MB, col: C.ok },
      ];
      rows.forEach((r, idx) => {
        const ry = 42 + idx * 36;
        svgText(svg, bx0 - 10, ry + 16, r.lbl, { fill: r.col, 'font-size': 11.5, 'text-anchor': 'end', 'font-weight': '600' });
        el('rect', { x: bx0, y: ry, width: bwMax, height: 22, fill: '#121620', stroke: C.grid, rx: 3 }, svg);
        const w = Math.max(4, (r.mb / maxMB) * bwMax);
        el('rect', { x: bx0, y: ry, width: w, height: 22, fill: r.col, 'fill-opacity': 0.78, rx: 3 }, svg);
        svgText(svg, bx0 + bwMax + 10, ry + 16, fmtMB(r.mb), {
          fill: C.fg, 'font-size': 11.5, 'font-family': 'JetBrains Mono, monospace',
        });
      });

      // Divider
      el('line', { x1: 20, y1: 160, x2: 580, y2: 160, stroke: C.grid, 'stroke-width': 1 }, svg);

      // Middle: Peak HBM Memory bar (Standard O(N^2) vs FlashAttention O(N)) with proper SVG superscript
      const peakTitle = el('text', { x: 300, y: 180, fill: C.fg, 'font-size': 12, 'font-weight': '600', 'text-anchor': 'middle' }, svg);
      peakTitle.appendChild(document.createTextNode('Peak HBM Memory per Head: O(N'));
      const sup2 = el('tspan', { dy: '-3', 'font-size': '9' }, peakTitle);
      sup2.textContent = '2';
      const tail2 = el('tspan', { dy: '3' }, peakTitle);
      tail2.textContent = ') Materialized S, P vs O(N) Tiled';
      const maxPeak = Math.max(m.stdPeakMB, m.fa2PeakMB, 1);
      const pRows = [
        { lbl: 'Standard Peak', mb: m.stdPeakMB, col: C.oom },
        { lbl: 'FlashAttn Peak', mb: m.fa2PeakMB, col: C.act },
      ];
      pRows.forEach((r, idx) => {
        const ry = 192 + idx * 28;
        svgText(svg, bx0 - 10, ry + 14, r.lbl, { fill: r.col, 'font-size': 11, 'text-anchor': 'end', 'font-weight': '600' });
        el('rect', { x: bx0, y: ry, width: bwMax, height: 18, fill: '#121620', stroke: C.grid, rx: 3 }, svg);
        const w = Math.max(3, (r.mb / maxPeak) * bwMax);
        el('rect', { x: bx0, y: ry, width: w, height: 18, fill: r.col, 'fill-opacity': 0.8, rx: 3 }, svg);
        svgText(svg, bx0 + bwMax + 10, ry + 14, fmtMB(r.mb), {
          fill: C.fg, 'font-size': 11, 'font-family': 'JetBrains Mono, monospace',
        });
      });

      // Bottom: On-Chip SM Tile Residency Bar (SRAM + FP32 O Registers) vs M KB Cap
      el('line', { x1: 20, y1: 256, x2: 580, y2: 256, stroke: C.grid, 'stroke-width': 1 }, svg);
      svgText(svg, 24, 274, `On-Chip Tile Footprint (SRAM + O Regs: ${m.sramTotalKB.toFixed(1)} KB vs ${st.sramKB} KB cap):`, {
        fill: m.fitsSram ? C.ok : C.oom, 'font-size': 11, 'font-weight': '600',
      });
      svgText(svg, 576, 274, m.fitsSram ? 'Fits budget' : 'Exceeds cap', {
        fill: m.fitsSram ? C.ok : C.oom, 'font-size': 11, 'font-weight': '600', 'text-anchor': 'end',
      });

      const sx0 = 24, swMax = 552, maxKB = Math.max(240, st.sramKB * 1.15, m.sramTotalKB * 1.05);
      el('rect', { x: sx0, y: 284, width: swMax, height: 22, fill: '#121620', stroke: C.grid, rx: 3 }, svg);
      const segs = [
        { kb: m.kbQ, col: C.fwd, name: 'Q' },
        { kb: m.kbKV, col: C.bwd, name: 'K,V' },
        { kb: m.kbSP, col: C.act, name: 'S/P' },
        { kb: m.kbO, col: C.opt, name: 'O(FP32)' },
      ];
      let curX = sx0;
      segs.forEach(sg => {
        const sw = (sg.kb / maxKB) * swMax;
        el('rect', { x: curX, y: 284, width: Math.max(1, sw), height: 22, fill: sg.col, 'fill-opacity': 0.8 }, svg);
        if (sw >= 34) {
          svgText(svg, curX + sw / 2, 299, sg.name, { fill: '#000', 'font-size': 10, 'font-weight': '700', 'text-anchor': 'middle' });
        }
        curX += sw;
      });
      // SRAM budget vertical marker
      const capX = sx0 + (st.sramKB / maxKB) * swMax;
      el('line', { x1: capX, y1: 280, x2: capX, y2: 310, stroke: C.hi, 'stroke-width': 2, 'stroke-dasharray': '4,2' }, svg);
      addSub(svg, sx0, 324, 'Tiles: ', '', `Q=${m.kbQ.toFixed(0)} KB, K+V=${m.kbKV.toFixed(0)} KB, S/P=${m.kbSP.toFixed(0)} KB, O=${m.kbO.toFixed(0)} KB`, {
        fill: C.muted, 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace',
      });

      const activePct = ((m.activeBlocks / m.totalBlocks) * 100).toFixed(1);
      out.innerHTML = `
        <p><b>HBM Traffic (BF16, 1 head)</b></p>
        <p>Standard: <span class="c-bad">${fmtMB(m.stdMB)}</span></p>
        <p>FA-1 (outer <i>K,V</i>): <span class="c-r">${fmtMB(m.fa1MB)}</span> (${m.fa1OverFa2.toFixed(2)}× vs FA-2)</p>
        <p>FA-2 (outer <i>Q</i>): <span class="c-n">${fmtMB(m.fa2MB)}</span> (<span class="c-n">${m.stdOverFa2.toFixed(2)}× less</span> than Standard)</p>
        <p><b>Active tile blocks</b>: ${m.activeBlocks.toLocaleString()} / ${m.totalBlocks.toLocaleString()} (${activePct}%; <i>T</i><sub>r</sub>=${m.Tr}, <i>T</i><sub>c</sub>=${m.Tc}).</p>
        <p><b>Peak HBM memory</b>: <span class="c-bad">${fmtMB(m.stdPeakMB)}</span> → <span class="c-t">${fmtMB(m.fa2PeakMB)}</span> (<span class="c-t">${m.peakReduction.toFixed(1)}× smaller</span>).</p>
        <p><b>On-chip tile budget (SRAM + <i>O</i> regs)</b>: <span class="${m.fitsSram ? 'c-n' : 'c-bad'}">${m.sramTotalKB.toFixed(1)} KB / ${st.sramKB} KB</span> (${m.fitsSram ? 'fits on H100 SM' : 'reduce tile sizes'}).</p>
      `;
    }

    nBtns.forEach(b => b.addEventListener('click', () => {
      st.N = Number(b.getAttribute('data-n'));
      setPressed(nBtns, st.N, 'data-n');
      render();
    }));
    dBtns.forEach(b => b.addEventListener('click', () => {
      st.d = Number(b.getAttribute('data-d'));
      setPressed(dBtns, st.d, 'data-d');
      render();
    }));
    cBtns.forEach(b => b.addEventListener('click', () => {
      st.causal = b.getAttribute('data-causal') === 'true';
      setPressed(cBtns, String(st.causal), 'data-causal');
      render();
    }));
    inBr.addEventListener('input', () => { st.Br = Number(inBr.value); render(); });
    inBc.addEventListener('input', () => { st.Bc = Number(inBc.value); render(); });
    inSram.addEventListener('input', () => { st.sramKB = Number(inSram.value); render(); });

    render();
  }

  if (typeof document !== 'undefined') {
    initRooflineLab();
    initFlashLab();
  }
})();
