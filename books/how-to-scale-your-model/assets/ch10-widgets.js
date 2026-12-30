/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 10:
 *   1. #w-sharding-hlo       : Interactive Mesh + PartitionSpec Sharding & HLO Collective Predictor
 *   2. #w-collective-overlap : Interactive Blocking jax.jit vs Overlapped shard_map Timeline Simulator
 * Reads verified hardware specs from window.CH10 (assets/ch10-data.js).
 */
(function () {
  'use strict';
  const D = window.CH10;
  if (!D) return;

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const fx = (v, d = 2) => Number(v).toFixed(d);

  function el(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    if (text != null) node.textContent = String(text);
    return node;
  }

  function addSubText(parent, x, y, parts, attrs) {
    const t = el('text', Object.assign({ x, y, 'font-family': 'Inter, sans-serif', 'font-size': 12.5, fill: '#e6eaf2' }, attrs || {}));
    parts.forEach(p => {
      if (typeof p === 'string') {
        t.appendChild(document.createTextNode(p));
      } else {
        const ts = el('tspan', {
          dy: p.sub ? 3 : p.sup ? -4 : 0,
          'font-size': (p.sub || p.sup) ? 9.5 : (attrs && attrs['font-size']) || 12.5,
          fill: p.fill || (attrs && attrs.fill) || '#e6eaf2',
          'font-weight': p.bold ? '600' : 'normal',
        }, p.text);
        t.appendChild(ts);
        if (p.sub || p.sup) {
          t.appendChild(el('tspan', { dy: p.sub ? -3 : 4 }, ''));
        }
      }
    });
    parent.appendChild(t);
    return t;
  }

  function fmtUs(sec) {
    const us = sec * 1e6;
    if (us >= 1000) return `${(us / 1000).toFixed(2)} ms`;
    if (us >= 10) return `${us.toFixed(1)} µs`;
    return `${us.toFixed(2)} µs`;
  }

  function fmtBytes(b) {
    if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
    if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
    return `${Math.round(b)} B`;
  }

  // ==================================================================
  // Widget 1: Interactive Mesh + PartitionSpec Sharding & HLO Predictor
  // ==================================================================
  function initShardingHlo() {
    const root = document.getElementById('w-sharding-hlo');
    if (!root) return;

    const state = {
      nx: 2, ny: 2,
      B: 8, Ddim: 2048, Fdim: 8192,
      inB: 'X', inD: 'Y',
      wD: 'Y', wF: 'None',
      outB: 'X', outF: 'None',
      preset: 'book_1011',
    };

    const PRESETS = {
      book_1011: { nx: 2, ny: 2, B: 8, Ddim: 2048, Fdim: 8192, inB: 'X', inD: 'Y', wD: 'Y', wF: 'None', outB: 'X', outF: 'None' },
      book_1012: { nx: 2, ny: 4, B: 1024, Ddim: 2048, Fdim: 8192, inB: 'X', inD: 'Y', wD: 'None', wF: 'Y', outB: 'X', outF: 'Y' },
      megatron_down: { nx: 2, ny: 4, B: 1024, Ddim: 8192, Fdim: 2048, inB: 'X', inD: 'Y', wD: 'Y', wF: 'None', outB: 'X', outF: 'Y' },
      fsdp_up: { nx: 4, ny: 2, B: 512, Ddim: 2048, Fdim: 8192, inB: 'X', inD: 'None', wD: 'X', wF: 'Y', outB: 'X', outF: 'Y' },
      zero_comm: { nx: 4, ny: 2, B: 512, Ddim: 2048, Fdim: 8192, inB: 'X', inD: 'None', wD: 'None', wF: 'Y', outB: 'X', outF: 'Y' },
      p120_slip: { nx: 2, ny: 2, B: 8, Ddim: 2048, Fdim: 8192, inB: 'X', inD: 'Y', wD: 'X', wF: 'None', outB: 'X', outF: 'None' },
    };

    const meshBtns = root.querySelectorAll('[data-mesh]');
    const presetBtns = root.querySelectorAll('[data-preset]');
    const selInB = root.querySelector('#w-sh-inb');
    const selInD = root.querySelector('#w-sh-ind');
    const selWD = root.querySelector('#w-sh-wd');
    const selWF = root.querySelector('#w-sh-wf');
    const selOutB = root.querySelector('#w-sh-outb');
    const selOutF = root.querySelector('#w-sh-outf');
    const svg = root.querySelector('#w-sh-svg');
    const readout = root.querySelector('#w-sh-readout');

    function axisDiv(spec) {
      if (spec === 'X') return state.nx;
      if (spec === 'Y') return state.ny;
      return 1;
    }

    function specText(a, b) {
      const f = v => (v === 'None' ? 'None' : `'${v}'`);
      return `P(${f(a)}, ${f(b)})`;
    }

    function predictHlo() {
      const errors = [];
      if (state.inB !== 'None' && state.inB === state.inD) errors.push(`In duplicates axis ${state.inB}`);
      if (state.wD !== 'None' && state.wD === state.wF) errors.push(`W duplicates axis ${state.wD}`);
      if (state.outB !== 'None' && state.outB === state.outF) errors.push(`Out duplicates axis ${state.outB}`);
      if (errors.length > 0) {
        return { valid: false, errors };
      }

      const bpe = 2; // bf16
      const ops = [];
      let totalBytes = 0;

      // Track the actual sharding axes of In and W entering %dot.
      let dotInB = state.inB;
      let dotInD = state.inD;
      let dotWD = state.wD;
      let dotWF = state.wF;

      // Step 1: Resolve contracting dimension D (dotInD vs dotWD).
      let unreducedAxis = null;
      if (dotInD === 'None' && dotWD === 'None') {
        // Case 1: neither contracting dim sharded -> zero contracting comm.
      } else if (dotInD !== 'None' && dotWD === 'None') {
        // Case 2a: In contracting dim sharded -> AllGather In along dotInD.
        const axSize = axisDiv(dotInD);
        const bytes = ((axSize - 1) / axSize) * (state.B / axisDiv(dotInB)) * state.Ddim * bpe;
        ops.push({
          kind: 'all-gather', axis: dotInD, target: 'In', color: '#ff862f',
          hlo: `%ag_in = bf16[${state.B / axisDiv(dotInB)},${state.Ddim}] all-gather(%In), dims={1}, axis=${dotInD}`,
          bytes,
        });
        totalBytes += bytes;
        dotInD = 'None';
      } else if (dotInD === 'None' && dotWD !== 'None') {
        // Case 2b: W contracting dim sharded -> AllGather W along dotWD (FSDP weight gather).
        const axSize = axisDiv(dotWD);
        const bytes = ((axSize - 1) / axSize) * state.Ddim * (state.Fdim / axisDiv(dotWF)) * bpe;
        ops.push({
          kind: 'all-gather', axis: dotWD, target: 'W', color: '#9a72ac',
          hlo: `%ag_w = bf16[${state.Ddim},${state.Fdim / axisDiv(dotWF)}] all-gather(%W), dims={0}, axis=${dotWD}`,
          bytes,
        });
        totalBytes += bytes;
        dotWD = 'None';
      } else if (dotInD === dotWD) {
        // Case 3: Both contracting dims sharded on same axis -> local dot yields {U_axis}.
        unreducedAxis = dotInD;
      } else {
        // Mismatched contracting axes (e.g. book p. 120 slip: In[B_X, D_Y] @ W[D_X, F]).
        if (state.nx === state.ny && dotWF === 'None') {
          const bytes = (state.Ddim / axisDiv(dotWD)) * state.Fdim * bpe;
          ops.push({
            kind: 'collective-permute', axis: `${dotWD}->${dotInD}`, target: 'W', color: '#fc6255',
            hlo: `%cp_w = bf16[${state.Ddim / axisDiv(dotWD)},${state.Fdim}] collective-permute(%W)  # reshard D_${dotWD} to D_${dotInD}`,
            bytes,
          });
          totalBytes += bytes;
          dotWD = dotInD;
          unreducedAxis = dotInD;
        } else {
          const axW = axisDiv(dotWD);
          const bytesW = ((axW - 1) / axW) * state.Ddim * (state.Fdim / axisDiv(dotWF)) * bpe;
          ops.push({
            kind: 'all-gather', axis: dotWD, target: 'W', color: '#fc6255',
            hlo: `%ag_w = bf16[${state.Ddim},${state.Fdim / axisDiv(dotWF)}] all-gather(%W), dims={0}, axis=${dotWD}`,
            bytes: bytesW,
          });
          totalBytes += bytesW;
          dotWD = 'None';
          const axIn = axisDiv(dotInD);
          const bytesIn = ((axIn - 1) / axIn) * (state.B / axisDiv(dotInB)) * state.Ddim * bpe;
          ops.push({
            kind: 'all-gather', axis: dotInD, target: 'In', color: '#ff862f',
            hlo: `%ag_in = bf16[${state.B / axisDiv(dotInB)},${state.Ddim}] all-gather(%In), dims={1}, axis=${dotInD}`,
            bytes: bytesIn,
          });
          totalBytes += bytesIn;
          dotInD = 'None';
        }
      }

      // Step 2: Resolve same-axis non-contracting conflict BEFORE %dot (dotInB === dotWF !== 'None').
      // A single %dot output cannot shard both B and F on the same mesh axis (e.g. In[B_X,D] @ W[D,F_X]).
      if (dotInB !== 'None' && dotInB === dotWF) {
        const ax = dotInB;
        const axSize = axisDiv(ax);
        // Prefer keeping whichever operand matches out_shardings; otherwise gather the smaller operand.
        const gatherW = (state.outB === ax) || (state.outF !== ax && state.Ddim * state.Fdim <= state.B * state.Ddim);
        if (gatherW) {
          const bytes = ((axSize - 1) / axSize) * (state.Ddim / axisDiv(dotWD)) * state.Fdim * bpe;
          ops.push({
            kind: 'collective-permute + all-gather', axis: ax, target: 'W', color: '#fc6255',
            hlo: `%ag_w = bf16[${state.Ddim / axisDiv(dotWD)},${state.Fdim}] all-gather(%W), dims={1}, axis=${ax}  # pre-dot conflict`,
            bytes,
          });
          totalBytes += bytes;
          dotWF = 'None';
        } else {
          const bytes = ((axSize - 1) / axSize) * state.B * (state.Ddim / axisDiv(dotInD)) * bpe;
          ops.push({
            kind: 'collective-permute + all-gather', axis: ax, target: 'In', color: '#fc6255',
            hlo: `%ag_in = bf16[${state.B},${state.Ddim / axisDiv(dotInD)}] all-gather(%In), dims={0}, axis=${ax}  # pre-dot conflict`,
            bytes,
          });
          totalBytes += bytes;
          dotInB = 'None';
        }
      }

      // Step 3: Pre-dot non-contracting axis swap when contracting dim is unsharded (e.g. In[B_X,D]@W[D,F]->Out[B_Y,F]).
      if (!unreducedAxis && dotInB !== 'None' && state.outB !== 'None' && dotInB !== state.outB && dotWF !== state.outB) {
        const fromSz = axisDiv(dotInB), toSz = axisDiv(state.outB);
        const bytes = (state.B / Math.min(fromSz, toSz)) * state.Ddim * bpe * ((Math.max(fromSz, toSz) - 1) / Math.max(fromSz, toSz));
        const kind = fromSz > toSz ? 'collective-permute + all-gather' : 'collective-permute';
        ops.push({
          kind, axis: `${dotInB}->${state.outB}`, target: 'In', color: '#ff862f',
          hlo: `%cp_in = bf16[${state.B / toSz},${state.Ddim}] ${kind}(%In)  # reshard B_${dotInB} to B_${state.outB}`,
          bytes,
        });
        totalBytes += bytes;
        dotInB = state.outB;
      }
      if (!unreducedAxis && dotWF !== 'None' && state.outF !== 'None' && dotWF !== state.outF && dotInB !== state.outF) {
        const fromSz = axisDiv(dotWF), toSz = axisDiv(state.outF);
        const bytes = state.Ddim * (state.Fdim / Math.min(fromSz, toSz)) * bpe * ((Math.max(fromSz, toSz) - 1) / Math.max(fromSz, toSz));
        const kind = fromSz > toSz ? 'collective-permute + all-gather' : 'collective-permute';
        ops.push({
          kind, axis: `${dotWF}->${state.outF}`, target: 'W', color: '#9a72ac',
          hlo: `%cp_w = bf16[${state.Ddim},${state.Fdim / toSz}] ${kind}(%W)  # reshard F_${dotWF} to F_${state.outF}`,
          bytes,
        });
        totalBytes += bytes;
        dotWF = state.outF;
      }

      // Exact local %dot shapes and per-chip FLOPs (divides ONLY by axes actually sharding %dot).
      const dotLocalB = state.B / axisDiv(dotInB);
      const dotLocalD = state.Ddim / axisDiv(dotInD);
      const dotLocalF = state.Fdim / axisDiv(dotWF);
      const flopsChip = 2 * dotLocalB * dotLocalD * dotLocalF;
      const shardedDenom = axisDiv(dotInB) * axisDiv(dotInD) * axisDiv(dotWF);

      // Step 4: Resolve unreduced {U_axis} from %dot according to requested out_shardings.
      const localOutB = state.B / axisDiv(state.outB);
      const localOutF = state.Fdim / axisDiv(state.outF);
      let curOutB = dotInB;
      let curOutF = dotWF;

      if (unreducedAxis) {
        const axSize = axisDiv(unreducedAxis);
        if (state.outF === unreducedAxis && curOutF === 'None') {
          const bytes = ((axSize - 1) / axSize) * dotLocalB * state.Fdim * bpe;
          ops.push({
            kind: 'reduce-scatter', axis: unreducedAxis, target: 'Out', color: '#5cd0b3',
            hlo: `%rs = bf16[${dotLocalB},${localOutF}] reduce-scatter(%dot), dims={1}, axis=${unreducedAxis}`,
            bytes,
          });
          totalBytes += bytes;
          curOutF = unreducedAxis;
        } else if (state.outB === unreducedAxis && curOutB === 'None') {
          const bytes = ((axSize - 1) / axSize) * state.B * dotLocalF * bpe;
          ops.push({
            kind: 'reduce-scatter', axis: unreducedAxis, target: 'Out', color: '#5cd0b3',
            hlo: `%rs = bf16[${localOutB},${dotLocalF}] reduce-scatter(%dot), dims={0}, axis=${unreducedAxis}`,
            bytes,
          });
          totalBytes += bytes;
          curOutB = unreducedAxis;
        } else {
          const bytes = 2 * ((axSize - 1) / axSize) * dotLocalB * dotLocalF * bpe;
          ops.push({
            kind: 'all-reduce', axis: unreducedAxis, target: 'Out', color: '#ff862f',
            hlo: `%ar = bf16[${dotLocalB},${dotLocalF}] all-reduce(%dot), axis=${unreducedAxis}`,
            bytes,
          });
          totalBytes += bytes;
        }
      }

      // Step 5: Any remaining post-dot output resharding on B or F.
      if (curOutB !== state.outB) {
        if (curOutB !== 'None' && state.outB === 'None') {
          const axSize = axisDiv(curOutB);
          const bytes = ((axSize - 1) / axSize) * state.B * (state.Fdim / axisDiv(curOutF)) * bpe;
          ops.push({
            kind: 'all-gather', axis: curOutB, target: 'Out', color: '#58c4dd',
            hlo: `%ag_out = bf16[${state.B},${state.Fdim / axisDiv(curOutF)}] all-gather(%out), dims={0}, axis=${curOutB}`,
            bytes,
          });
          totalBytes += bytes;
        } else if (curOutB !== 'None' && state.outB !== 'None') {
          const fromSz = axisDiv(curOutB), toSz = axisDiv(state.outB);
          const bytes = (state.B / Math.min(fromSz, toSz)) * (state.Fdim / axisDiv(curOutF)) * bpe * ((Math.max(fromSz, toSz) - 1) / Math.max(fromSz, toSz));
          ops.push({
            kind: 'collective-permute', axis: `${curOutB}->${state.outB}`, target: 'Out', color: '#58c4dd',
            hlo: `%cp_out = bf16[${localOutB},${state.Fdim / axisDiv(curOutF)}] collective-permute(%out)  # reshard B_${curOutB} to B_${state.outB}`,
            bytes,
          });
          totalBytes += bytes;
        }
        curOutB = state.outB;
      }
      if (curOutF !== state.outF) {
        if (curOutF !== 'None' && state.outF === 'None') {
          const axSize = axisDiv(curOutF);
          const bytes = ((axSize - 1) / axSize) * localOutB * state.Fdim * bpe;
          ops.push({
            kind: 'all-gather', axis: curOutF, target: 'Out', color: '#58c4dd',
            hlo: `%ag_out = bf16[${localOutB},${state.Fdim}] all-gather(%out), dims={1}, axis=${curOutF}`,
            bytes,
          });
          totalBytes += bytes;
        } else if (curOutF !== 'None' && state.outF !== 'None') {
          const fromSz = axisDiv(curOutF), toSz = axisDiv(state.outF);
          const bytes = localOutB * (state.Fdim / Math.min(fromSz, toSz)) * bpe * ((Math.max(fromSz, toSz) - 1) / Math.max(fromSz, toSz));
          ops.push({
            kind: 'collective-permute', axis: `${curOutF}->${state.outF}`, target: 'Out', color: '#58c4dd',
            hlo: `%cp_out = bf16[${localOutB},${localOutF}] collective-permute(%out)  # reshard F_${curOutF} to F_${state.outF}`,
            bytes,
          });
          totalBytes += bytes;
        }
        curOutF = state.outF;
      }

      const inLocal = [state.B / axisDiv(state.inB), state.Ddim / axisDiv(state.inD)];
      const wLocal = [state.Ddim / axisDiv(state.wD), state.Fdim / axisDiv(state.wF)];
      const outLocal = [localOutB, localOutF];
      return { valid: true, ops, totalBytes, inLocal, wLocal, outLocal, unreducedAxis, flopsChip, shardedDenom };
    }

    function drawMiniGrid(parent, x, y, w, h, rSpec, cSpec, titleParts, localTxt, accent, contractSide) {
      const rows = rSpec === 'None' ? 1 : axisDiv(rSpec);
      const cols = cSpec === 'None' ? 1 : axisDiv(cSpec);
      const dispR = Math.min(rows, 4), dispC = Math.min(cols, 4);
      const gap = 3;
      const cw = (w - gap * (dispC - 1)) / dispC;
      const ch = (h - gap * (dispR - 1)) / dispR;

      parent.appendChild(el('rect', {
        x: x - 5, y: y - 5, width: w + 10, height: h + 10, rx: 6,
        fill: '#0e1118', stroke: '#2c3347', 'stroke-width': 1.2,
        'stroke-dasharray': rows === 1 && cols === 1 ? '4 3' : 'none',
      }));
      addSubText(parent, x + w / 2, y - 13, titleParts, { 'text-anchor': 'middle', fill: accent, 'font-weight': '600', 'font-size': 13 });

      for (let r = 0; r < dispR; r++) {
        for (let c = 0; c < dispC; c++) {
          const fillCol = rSpec === 'X' || cSpec === 'X' ? (cSpec === 'Y' || rSpec === 'Y' ? '#f0c850' : '#5cd0b3')
            : (rSpec === 'Y' || cSpec === 'Y' ? '#f0c850' : accent);
          parent.appendChild(el('rect', {
            x: x + c * (cw + gap), y: y + r * (ch + gap), width: cw, height: ch, rx: 3,
            fill: fillCol, 'fill-opacity': 0.22, stroke: fillCol, 'stroke-width': 1.3,
          }));
        }
      }
      if (contractSide === 'right') {
        parent.appendChild(el('line', { x1: x + w + 6, y1: y - 4, x2: x + w + 6, y2: y + h + 4, stroke: '#fc6255', 'stroke-width': 3 }));
      } else if (contractSide === 'top') {
        parent.appendChild(el('line', { x1: x - 4, y1: y - 6, x2: x + w + 4, y2: y - 6, stroke: '#fc6255', 'stroke-width': 3 }));
      }
      parent.appendChild(el('text', {
        x: x + w / 2, y: y + h + 21, 'text-anchor': 'middle',
        'font-family': 'JetBrains Mono, monospace', 'font-size': 11, fill: '#b8c0d4',
      }, localTxt));
    }

    function render() {
      meshBtns.forEach(b => {
        const on = b.dataset.mesh === `${state.nx}x${state.ny}`;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      presetBtns.forEach(b => {
        const on = b.dataset.preset === state.preset;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      selInB.value = state.inB;
      selInD.value = state.inD;
      selWD.value = state.wD;
      selWF.value = state.wF;
      selOutB.value = state.outB;
      selOutF.value = state.outF;

      const res = predictHlo();
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute('viewBox', '0 0 860 332');

      svg.appendChild(el('rect', { x: 0, y: 0, width: 860, height: 332, rx: 8, fill: '#0b0d12' }));

      if (!res.valid) {
        svg.appendChild(el('rect', { x: 24, y: 40, width: 812, height: 240, rx: 8, fill: '#1a1114', stroke: '#fc6255', 'stroke-width': 1.8 }));
        svg.appendChild(el('text', { x: 430, y: 144, 'text-anchor': 'middle', 'font-size': 16, fill: '#fc6255', 'font-weight': '600' }, 'Invalid PartitionSpec: a mesh axis cannot shard two dimensions of the same array'));
        svg.appendChild(el('text', { x: 430, y: 176, 'text-anchor': 'middle', 'font-size': 13, fill: '#e6eaf2', 'font-family': 'JetBrains Mono, monospace' }, res.errors.join(' · ')));
        readout.innerHTML = `<p><b>Invalid sharding:</b> ${res.errors.join('; ')}. Choose distinct mesh axes for each tensor's rows and columns.</p>`;
        return;
      }

      const fmtDim = (sym, ax) => (ax === 'None' ? [sym] : [sym, { text: ax, sub: true }]);
      drawMiniGrid(svg, 36, 48, 138, 96, state.inB, state.inD,
        ['In[', ...fmtDim('B', state.inB), ', ', ...fmtDim('D', state.inD), ']'],
        `[${res.inLocal[0]}, ${res.inLocal[1]}]`, '#58c4dd', 'right');

      svg.appendChild(el('text', { x: 200, y: 102, 'text-anchor': 'middle', 'font-size': 22, fill: '#fc6255', 'font-weight': '600' }, '·'));

      drawMiniGrid(svg, 224, 48, 138, 96, state.wD, state.wF,
        ['W[', ...fmtDim('D', state.wD), ', ', ...fmtDim('F', state.wF), ']'],
        `[${res.wLocal[0]}, ${res.wLocal[1]}]`, '#9a72ac', 'top');

      svg.appendChild(el('line', { x1: 378, y1: 96, x2: 434, y2: 96, stroke: '#9aa3b8', 'stroke-width': 2 }));
      svg.appendChild(el('polygon', { points: '434,96 426,91 426,101', fill: '#9aa3b8' }));
      svg.appendChild(el('text', { x: 406, y: 84, 'text-anchor': 'middle', 'font-size': 11, fill: '#83c167', 'font-family': 'JetBrains Mono, monospace' }, 'dot'));

      const outAccent = res.ops.length === 0 ? '#83c167' : '#ff862f';
      drawMiniGrid(svg, 448, 48, 138, 96, state.outB, state.outF,
        ['Out[', ...fmtDim('B', state.outB), ', ', ...fmtDim('F', state.outF), ']'],
        `[${res.outLocal[0]}, ${res.outLocal[1]}]`, outAccent, null);

      // Right card: Collective summary badge
      svg.appendChild(el('rect', {
        x: 610, y: 34, width: 228, height: 128, rx: 7,
        fill: '#111520', stroke: res.ops.length === 0 ? '#83c167' : '#ff862f', 'stroke-width': 1.5,
      }));
      svg.appendChild(el('text', { x: 724, y: 55, 'text-anchor': 'middle', 'font-size': 12, fill: '#b8c0d4', 'font-weight': '600' }, `Mesh ${state.nx}×${state.ny} (dot sharded ${res.shardedDenom}×)`));
      const sumTitle = res.ops.length === 0 ? '0 Collectives' : res.ops.map(o => o.kind).join(' + ');
      const titleFontSz = sumTitle.length > 26 ? 11 : sumTitle.length > 18 ? 12.5 : 14;
      svg.appendChild(el('text', { x: 724, y: 86, 'text-anchor': 'middle', 'font-size': titleFontSz, fill: res.ops.length === 0 ? '#83c167' : '#ff862f', 'font-weight': '600', 'font-family': 'JetBrains Mono, monospace' }, sumTitle));
      svg.appendChild(el('text', { x: 724, y: 114, 'text-anchor': 'middle', 'font-size': 12, fill: '#e6eaf2', 'font-family': 'JetBrains Mono, monospace' }, `ICI / chip: ${fmtBytes(res.totalBytes)}`));
      svg.appendChild(el('text', { x: 724, y: 138, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#83c167', 'font-family': 'JetBrains Mono, monospace' }, `Math / chip: ${(res.flopsChip / 1e9).toFixed(2)} GFLOPs`));

      // Bottom panel: Predicted XLA HLO trace
      svg.appendChild(el('rect', { x: 24, y: 184, width: 814, height: 130, rx: 7, fill: '#10131c', stroke: '#262d3f', 'stroke-width': 1.3 }));
      svg.appendChild(el('text', { x: 40, y: 206, 'font-size': 12.5, fill: '#f0c850', 'font-weight': '600' }, 'Collectives inserted by the hand rule, written as HLO (bf16)'));

      if (res.ops.length === 0) {
        svg.appendChild(el('text', { x: 40, y: 238, 'font-family': 'JetBrains Mono, monospace', 'font-size': 12, fill: '#83c167' },
          `%dot = bf16[${res.outLocal[0]},${res.outLocal[1]}] dot(%In, %W)   # Pure local compute, 0 ICI collectives`));
        svg.appendChild(el('text', { x: 40, y: 266, 'font-size': 12, fill: '#b8c0d4' },
          `Neither contracting dim is sharded; dot executes across ${res.shardedDenom} unique shard(s) (replicated ${(state.nx * state.ny) / res.shardedDenom}×).`));
      } else {
        res.ops.slice(0, 3).forEach((op, idx) => {
          svg.appendChild(el('text', {
            x: 40, y: 232 + idx * 23, 'font-family': 'JetBrains Mono, monospace',
            'font-size': 11, fill: op.color,
          }, op.hlo));
        });
        svg.appendChild(el('text', {
          x: 40, y: 232 + Math.min(res.ops.length, 3) * 23 + 4, 'font-family': 'JetBrains Mono, monospace',
          'font-size': 11, fill: '#83c167',
        }, `ROOT %out = bf16[${res.outLocal[0]},${res.outLocal[1]}]   # ICI traffic: ${fmtBytes(res.totalBytes)}/chip | dot sharded ${res.shardedDenom}×`));
      }

      const v5p = D.tpu_specs.tpu_v5p;
      const tMath = res.flopsChip / v5p.bf16_flops;
      const tComm = res.totalBytes / v5p.ici_bidi;
      const ratioTxt = res.totalBytes > 0 ? ` (v5p <i>T</i><sub>math</sub> = ${fmtUs(tMath)}, <i>T</i><sub>comm</sub> = ${fmtUs(tComm)} at the wrapped-axis rate)` : ` (v5p <i>T</i><sub>math</sub> = ${fmtUs(tMath)}, zero ICI overhead)`;
      readout.innerHTML = `<p><b>Hand rule:</b> <code>In</code> ${specText(state.inB, state.inD)} &middot; <code>W</code> ${specText(state.wD, state.wF)} &rarr; <code>Out</code> ${specText(state.outB, state.outF)} on a ${state.nx}&times;${state.ny} mesh (matmul sharded ${res.shardedDenom}&times;) inserts <b>${sumTitle}</b>, moving <b>${fmtBytes(res.totalBytes)}</b> per chip${ratioTxt}.</p>`;
    }

    meshBtns.forEach(b => b.addEventListener('click', () => {
      const [nx, ny] = b.dataset.mesh.split('x').map(Number);
      state.nx = nx; state.ny = ny; state.preset = '';
      render();
    }));
    presetBtns.forEach(b => b.addEventListener('click', () => {
      const pr = PRESETS[b.dataset.preset];
      if (!pr) return;
      Object.assign(state, pr, { preset: b.dataset.preset });
      render();
    }));
    [[selInB, 'inB'], [selInD, 'inD'], [selWD, 'wD'], [selWF, 'wF'], [selOutB, 'outB'], [selOutF, 'outF']].forEach(([sel, key]) => {
      sel.addEventListener('change', () => { state[key] = sel.value; state.preset = ''; render(); });
    });
    render();
  }

  // ==================================================================
  // Widget 2: Blocking jax.jit vs Overlapped shard_map Timeline Simulator
  // ==================================================================
  function initCollectiveOverlap() {
    const root = document.getElementById('w-collective-overlap');
    if (!root) return;

    const state = {
      chip: 'tpu_v5p',
      kind: 'mlp_block',
      Y: 8,
      B_local: 512,
      Ddim: 8192,
      Fdim: 28672,
      bpe: 2,
      preset: 'llama_y8',
    };

    const PRESETS = {
      book_p122: { chip: 'tpu_v5e', kind: 'allgather', Y: 4, B_local: 512, Ddim: 2048, Fdim: 8192, bpe: 2 },
      llama_y8: { chip: 'tpu_v5p', kind: 'mlp_block', Y: 8, B_local: 512, Ddim: 8192, Fdim: 28672, bpe: 2 },
      llama_y16: { chip: 'tpu_v5p', kind: 'mlp_block', Y: 16, B_local: 512, Ddim: 8192, Fdim: 28672, bpe: 2 },
      v6e_ar: { chip: 'tpu_v6e', kind: 'allreduce', Y: 4, B_local: 512, Ddim: 4096, Fdim: 16384, bpe: 2 },
    };

    const chipBtns = root.querySelectorAll('[data-chip]');
    const kindBtns = root.querySelectorAll('[data-kind]');
    const presetBtns = root.querySelectorAll('[data-preset]');
    const dtypeBtns = root.querySelectorAll('[data-bpe]');
    const selY = root.querySelector('#w-co-y');
    const slB = root.querySelector('#w-co-b');
    const outB = root.querySelector('#w-co-b-out');
    const slD = root.querySelector('#w-co-d');
    const outD = root.querySelector('#w-co-d-out');
    const slF = root.querySelector('#w-co-f');
    const outF = root.querySelector('#w-co-f-out');
    const svg = root.querySelector('#w-co-svg');
    const readout = root.querySelector('#w-co-readout');

    function evalModel(kind, hw, B_local, Ddim, Fdim, Y, bpe) {
      // Exact Chapter 2 hardware table (book p. 19): int8 (1 B) runs at 2x bf16 FLOPs/s on v5e, v5p, v6e.
      const C = bpe === 1 ? hw.bf16_flops * 2.0 : hw.bf16_flops;
      const W1 = hw.ici_1way, W2 = hw.ici_bidi;
      if (kind === 'mlp_block') {
        const ag = evalModel('allgather', hw, B_local, Ddim, Fdim, Y, bpe);
        const rs = evalModel('reducescatter', hw, B_local, Ddim, Fdim, Y, bpe);
        return {
          t_floor: ag.t_floor + rs.t_floor,
          t_comm_bidi: ag.t_comm_bidi + rs.t_comm_bidi,
          t_comm_uni: ag.t_comm_uni + rs.t_comm_uni,
          t_jit: ag.t_jit + rs.t_jit,
          t_uni: ag.t_uni + rs.t_uni,
          t_bidi: ag.t_bidi + rs.t_bidi,
          t_ag_uni: 0, t_ag_bidi: 0,
          chunk_math: ag.chunk_math * 2,
          chunk_comm_uni: ag.chunk_comm_uni * 2,
          chunk_comm_bidi: ag.chunk_comm_bidi * 2,
          alpha_bidi: (bpe / 2) * (C / W2),
          alpha_uni: (bpe / 2) * (C / W1),
        };
      }
      const flops = 2 * B_local * Ddim * Fdim / Y;
      const t_floor = flops / C;
      const chunk_math = t_floor / Y;
      const ringFrac = (Y - 1) / Y;
      if (kind === 'allreduce') {
        const rsBytes = ringFrac * B_local * Fdim * bpe;
        const t_ag_uni = rsBytes / W1;
        const t_ag_bidi = rsBytes / W2;
        const t_comm_uni = 2 * t_ag_uni;
        const t_comm_bidi = 2 * t_ag_bidi;
        const chunk_comm_uni = (B_local * (Fdim / Y) * bpe) / W1;
        const chunk_comm_bidi = (B_local * (Fdim / Y) * bpe) / W2;
        const t_jit = t_floor + t_comm_bidi;
        const t_uni = chunk_math + (Y - 1) * Math.max(chunk_math, chunk_comm_uni) + t_ag_uni;
        const t_bidi = chunk_math + (Y - 1) * Math.max(chunk_math, chunk_comm_bidi) + t_ag_bidi;
        return {
          t_floor, t_comm_bidi, t_comm_uni, t_jit, t_uni, t_bidi,
          t_ag_uni, t_ag_bidi, chunk_math, chunk_comm_uni, chunk_comm_bidi,
          alpha_bidi: (bpe / 2) * (C / W2),
          alpha_uni: (bpe / 2) * (C / W1),
        };
      }
      const bytes = ringFrac * B_local * Ddim * bpe;
      const t_comm_uni = bytes / W1;
      const t_comm_bidi = bytes / W2;
      const chunk_comm_uni = (B_local * (Ddim / Y) * bpe) / W1;
      const chunk_comm_bidi = (B_local * (Ddim / Y) * bpe) / W2;
      const t_jit = t_floor + t_comm_bidi;
      const t_uni = chunk_math + (Y - 1) * Math.max(chunk_math, chunk_comm_uni);
      const t_bidi = chunk_math + (Y - 1) * Math.max(chunk_math, chunk_comm_bidi);
      return {
        t_floor, t_comm_bidi, t_comm_uni, t_jit, t_uni, t_bidi,
        t_ag_uni: 0, t_ag_bidi: 0, chunk_math, chunk_comm_uni, chunk_comm_bidi,
        alpha_bidi: (bpe / 2) * (C / W2),
        alpha_uni: (bpe / 2) * (C / W1),
      };
    }

    function render() {
      chipBtns.forEach(b => {
        const on = b.dataset.chip === state.chip;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      kindBtns.forEach(b => {
        const on = b.dataset.kind === state.kind;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      dtypeBtns.forEach(b => {
        const on = Number(b.dataset.bpe) === state.bpe;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      presetBtns.forEach(b => {
        const on = b.dataset.preset === state.preset;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      selY.value = String(state.Y);
      slB.value = String(state.B_local);
      outB.textContent = String(state.B_local);
      slD.value = String(state.Ddim);
      outD.textContent = String(state.Ddim);
      slF.value = String(state.Fdim);
      outF.textContent = String(state.Fdim);

      // Both link directions help only on an axis with wraparound (v5p: multiple of 4; v5e, v6e: 16).
      const spec = D.tpu_specs[state.chip];
      const wraps = state.Y % spec.wrap_multiple === 0;
      const hw = wraps ? spec : Object.assign({}, spec, { ici_bidi: spec.ici_1way });
      const m = evalModel(state.kind, hw, state.B_local, state.Ddim, state.Fdim, state.Y, state.bpe);
      const maxT = Math.max(m.t_jit, m.t_uni, m.t_bidi, m.t_floor) * 1.14;

      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute('viewBox', '0 0 860 356');
      svg.appendChild(el('rect', { x: 0, y: 0, width: 860, height: 356, rx: 8, fill: '#0b0d12' }));

      const x0 = 166, wBar = 656;
      const toX = t => x0 + (t / maxT) * wBar;

      // Grid lines
      for (let i = 0; i <= 5; i++) {
        const tv = (maxT * i) / 5;
        const gx = toX(tv);
        svg.appendChild(el('line', { x1: gx, y1: 30, x2: gx, y2: 268, stroke: '#1c202c', 'stroke-width': 1 }));
        svg.appendChild(el('text', { x: gx, y: 284, 'text-anchor': 'middle', 'font-family': 'JetBrains Mono, monospace', 'font-size': 11, fill: '#8892a8' }, fmtUs(tv)));
      }
      // Compute floor vertical marker
      const xFloor = toX(m.t_floor);
      svg.appendChild(el('line', { x1: xFloor, y1: 24, x2: xFloor, y2: 268, stroke: '#83c167', 'stroke-width': 1.5, 'stroke-dasharray': '4 4' }));

      const rows = [
        { label: '1. Blocking jax.jit', t: m.t_jit, col: '#fc6255', mode: 'jit' },
        { label: '2. Uni shard_map', t: m.t_uni, col: '#ff862f', mode: 'uni' },
        { label: '3. Bidi shard_map', t: m.t_bidi, col: '#58c4dd', mode: 'bidi' },
        { label: '4. Compute floor', t: m.t_floor, col: '#83c167', mode: 'floor' },
      ];

      rows.forEach((row, idx) => {
        const ry = 36 + idx * 58;
        svg.appendChild(el('text', { x: 154, y: ry + 18, 'text-anchor': 'end', 'font-size': 12.5, fill: row.col, 'font-weight': '600' }, row.label));
        svg.appendChild(el('text', { x: 154, y: ry + 36, 'text-anchor': 'end', 'font-family': 'JetBrains Mono, monospace', 'font-size': 11.5, fill: '#b8c0d4' }, fmtUs(row.t)));
        svg.appendChild(el('rect', { x: x0, y: ry, width: wBar, height: 46, rx: 5, fill: '#11141e', stroke: '#252b3b', 'stroke-width': 1 }));

        if (row.mode === 'jit') {
          const wC = Math.max(2, toX(m.t_comm_bidi) - x0);
          const wM = Math.max(2, toX(m.t_floor) - x0);
          svg.appendChild(el('rect', { x: x0 + 1, y: ry + 4, width: wC, height: 18, rx: 3, fill: '#fc6255', 'fill-opacity': 0.35, stroke: '#fc6255' }));
          // Visible idle MXU stall region during blocking ICI
          svg.appendChild(el('rect', { x: x0 + 1, y: ry + 24, width: wC, height: 18, rx: 3, fill: '#2a1d24', 'fill-opacity': 0.55, stroke: '#5c3c4c', 'stroke-dasharray': '3 2' }));
          svg.appendChild(el('rect', { x: x0 + 1 + wC, y: ry + 24, width: wM, height: 18, rx: 3, fill: '#83c167', 'fill-opacity': 0.35, stroke: '#83c167' }));
          if (wC > 62) svg.appendChild(el('text', { x: x0 + wC / 2, y: ry + 17, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#fff', 'font-family': 'JetBrains Mono, monospace' }, 'blocking ICI'));
          if (wC > 54) svg.appendChild(el('text', { x: x0 + wC / 2, y: ry + 37, 'text-anchor': 'middle', 'font-size': 10, fill: '#c699ad', 'font-family': 'JetBrains Mono, monospace' }, 'MXU idle'));
          if (wM > 55) svg.appendChild(el('text', { x: x0 + wC + wM / 2, y: ry + 37, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#fff', 'font-family': 'JetBrains Mono, monospace' }, 'MXU math'));
        } else if (row.mode === 'floor') {
          const wM = Math.max(2, toX(m.t_floor) - x0);
          svg.appendChild(el('rect', { x: x0 + 1, y: ry + 24, width: wM, height: 18, rx: 3, fill: '#83c167', 'fill-opacity': 0.35, stroke: '#83c167' }));
          svg.appendChild(el('text', { x: x0 + wM / 2, y: ry + 37, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#fff', 'font-family': 'JetBrains Mono, monospace' }, `MXU ideal (${fmtUs(m.t_floor)})`));
        } else {
          // Draw exact proportional chunk math and ICI bars (no stretched green bars during stalls or idle AG).
          const isBidi = row.mode === 'bidi';
          const chunkComm = isBidi ? m.chunk_comm_bidi : m.chunk_comm_uni;
          const agTail = isBidi ? m.t_ag_bidi : m.t_ag_uni;
          const slotT = Math.max(m.chunk_math, chunkComm);
          const nDraw = Math.min(state.Y, 8);
          const scaleChunks = state.Y / nDraw; // group pairs when Y=16 so bars stay legible
          let tCur = 0;

          for (let k = 0; k < nDraw; k++) {
            const isFirst = k === 0;
            const cMath = m.chunk_math * scaleChunks;
            const cComm = isFirst ? (chunkComm * (scaleChunks - 1)) : (chunkComm * scaleChunks);
            const cSlot = isFirst
              ? (m.chunk_math + Math.max(0, scaleChunks - 1) * slotT)
              : (slotT * scaleChunks);
            const sx = toX(tCur);
            const mathW = Math.max(1.5, toX(tCur + cMath) - sx - 1);
            const slotW = Math.max(2, toX(tCur + cSlot) - sx - 1);

            // Green MXU bar sized ONLY to actual compute time cMath
            svg.appendChild(el('rect', { x: sx + 1, y: ry + 24, width: mathW, height: 18, rx: 2, fill: '#83c167', 'fill-opacity': 0.38, stroke: '#83c167', 'stroke-width': 1 }));
            // Visible idle stall gap inside the slot when ICI takes longer than math
            if (slotW - mathW > 3) {
              svg.appendChild(el('rect', { x: sx + 1 + mathW + 1, y: ry + 24, width: slotW - mathW - 2, height: 18, rx: 2, fill: '#2a1d24', 'fill-opacity': 0.55, stroke: '#5c3c4c', 'stroke-width': 0.8, 'stroke-dasharray': '2 2' }));
            }
            // Top ICI ppermute bar sized to actual communication time cComm
            if (cComm > 0) {
              const commW = Math.max(1.5, toX(tCur + cComm) - sx - 1);
              svg.appendChild(el('rect', { x: sx + 1, y: ry + 4, width: commW, height: 18, rx: 2, fill: row.col, 'fill-opacity': 0.36, stroke: row.col, 'stroke-width': 1 }));
            }
            tCur += cSlot;
          }

          // For AllReduce Phase 2 (exposed AllGather): ICI bar ONLY on top, idle MXU below!
          if (agTail > 0) {
            const ax = toX(tCur);
            const aw = Math.max(2, toX(tCur + agTail) - ax - 1);
            svg.appendChild(el('rect', { x: ax + 1, y: ry + 4, width: aw, height: 18, rx: 2, fill: row.col, 'fill-opacity': 0.42, stroke: row.col, 'stroke-width': 1.2 }));
            svg.appendChild(el('rect', { x: ax + 1, y: ry + 24, width: aw, height: 18, rx: 2, fill: '#2a1d24', 'fill-opacity': 0.6, stroke: '#5c3c4c', 'stroke-dasharray': '3 2' }));
            if (aw > 66) {
              svg.appendChild(el('text', { x: ax + aw / 2, y: ry + 17, 'text-anchor': 'middle', 'font-size': 10, fill: '#fff', 'font-family': 'JetBrains Mono, monospace' }, 'Phase 2 AG'));
              svg.appendChild(el('text', { x: ax + aw / 2, y: ry + 37, 'text-anchor': 'middle', 'font-size': 10, fill: '#c699ad', 'font-family': 'JetBrains Mono, monospace' }, 'MXU idle'));
            }
            tCur += agTail;
          }

          const utilPct = (m.t_floor / row.t) * 100;
          const endX = toX(row.t);
          const lblX = endX + 66 <= x0 + wBar ? endX + 8 : endX - 6;
          const lblAnchor = endX + 66 <= x0 + wBar ? 'start' : 'end';
          svg.appendChild(el('text', {
            x: lblX, y: ry + 28, 'text-anchor': lblAnchor,
            'font-family': 'JetBrains Mono, monospace', 'font-size': 11, fill: row.col, 'font-weight': '600',
          }, `${utilPct.toFixed(0)}% MXU`));
        }
      });

      // Bottom summary card: D/Y governs AllReduce Phase 1 overlap; F/Y governs AG / RS / MLP overlap.
      const isAR = state.kind === 'allreduce';
      const critDimName = isAR ? 'D/Y' : 'F/Y';
      const critVal = (isAR ? state.Ddim : state.Fdim) / state.Y;
      const threshCrit = m.alpha_bidi;
      const threshUni = m.alpha_uni;
      const regime = isAR
        ? (critVal >= threshUni ? 'Phase 1 fully overlapped; Phase 2 AG exposed'
          : critVal >= threshCrit ? 'Phase 1 bidi overlapped; uni + Phase 2 ICI-bound'
          : (wraps ? 'Both phases ICI-bound (bidi up to 2x faster)' : 'Open axis: bidi gains nothing; both phases ICI-bound'))
        : critVal >= threshUni ? 'Both uni & bidi fully overlapped'
        : critVal >= threshCrit ? 'Bidi fully overlapped; uni ICI-bound'
        : (wraps ? 'Both ICI-bound (bidi up to 2x faster)' : 'Open axis: bidi gains nothing; ICI-bound');
      const regCol = critVal >= threshCrit && !isAR ? '#83c167' : '#f0c850';

      svg.appendChild(el('rect', { x: 24, y: 298, width: 814, height: 44, rx: 6, fill: '#111520', stroke: regCol, 'stroke-width': 1.3 }));
      addSubText(svg, 40, 325, [
        `${critDimName} = `, { text: String(Math.round(critVal)), bold: true, fill: '#fff' },
        '   vs   ', 'α', { text: 'bidi', sub: true, fill: '#f0c850' }, ' = ', { text: String(Math.round(threshCrit)), bold: true, fill: '#f0c850' },
        '   |   ', 'α', { text: 'uni', sub: true, fill: '#fc6255' }, ' = ', { text: String(Math.round(threshUni)), bold: true, fill: '#fc6255' },
        '   ·   ', { text: regime, bold: true, fill: regCol },
      ], { 'font-size': 12 });

      const spBidiJit = m.t_jit / m.t_bidi;
      const spBidiUni = m.t_uni / m.t_bidi;
      const spUniJit = m.t_jit / m.t_uni;
      const dtypeLabel = state.bpe === 2 ? 'bf16' : 'int8';
      readout.innerHTML = `<p><b>${hw.name} (${dtypeLabel}, Y=${state.Y}, B/X=${state.B_local}, D=${state.Ddim}, F=${state.Fdim}):</b> Overlap parameter <b>${critDimName} = ${Math.round(critVal)}</b> vs &alpha;<sub>bidi</sub> = ${Math.round(threshCrit)}. Blocking <code>jax.jit</code> = <b>${fmtUs(m.t_jit)}</b>, unidirectional <code>shard_map</code> = <b>${fmtUs(m.t_uni)}</b> (${fx(spUniJit, 2)}&times; vs jit), bidirectional <code>shard_map</code> = <b>${fmtUs(m.t_bidi)}</b> (<b>${fx(spBidiJit, 2)}&times;</b> vs jit, <b>${fx(spBidiUni, 2)}&times;</b> vs uni), compute floor = <b>${fmtUs(m.t_floor)}</b>. ${wraps ? 'This axis closes into a ring, so both link directions count.' : `A ${state.Y}-chip line on this TPU has no wraparound, so every plan runs at the one-way rate.`}</p>`;
    }

    chipBtns.forEach(b => b.addEventListener('click', () => { state.chip = b.dataset.chip; state.preset = ''; render(); }));
    kindBtns.forEach(b => b.addEventListener('click', () => { state.kind = b.dataset.kind; state.preset = ''; render(); }));
    dtypeBtns.forEach(b => b.addEventListener('click', () => { state.bpe = Number(b.dataset.bpe); state.preset = ''; render(); }));
    presetBtns.forEach(b => b.addEventListener('click', () => {
      const pr = PRESETS[b.dataset.preset];
      if (!pr) return;
      Object.assign(state, pr, { preset: b.dataset.preset });
      render();
    }));
    selY.addEventListener('change', () => { state.Y = Number(selY.value); state.preset = ''; render(); });
    slB.addEventListener('input', () => { state.B_local = Number(slB.value); state.preset = ''; render(); });
    slD.addEventListener('input', () => { state.Ddim = Number(slD.value); state.preset = ''; render(); });
    slF.addEventListener('input', () => { state.Fdim = Number(slF.value); state.preset = ''; render(); });

    render();
  }

  initShardingHlo();
  initCollectiveOverlap();
})();
