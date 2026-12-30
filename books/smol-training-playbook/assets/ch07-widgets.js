/* Interactive SVG widgets for Smol Playbook Chapter 7 (pp. 129-143).
 * Widget 1: #w-sft-packing (BFD sequence packing, block-diagonal mask, user-turn mask fraction).
 * Widget 2: #w-fsdp-loss-bug (DP/FSDP uneven-rank reduction bias & BF16 stagnation / SFT LR sweep).
 * Every colored SVG <text> sets inline style="fill: ..." to beat companion.css:218.
 */
(function () {
  'use strict';
  const D = window.CH07;
  const NS = 'http://www.w3.org/2000/svg';

  const COL = {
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
    white: '#ECEFF4',
    muted: '#9AA5B4',
    dim: '#4B5563',
    panel: '#11151d',
    bg: '#0b0d12',
    line: '#262f3e',
  };
  const DOC_COLS = [COL.loss, COL.cand, COL.base, COL.lr, COL.data, COL.pref, COL.ok, '#7aa2f7', '#e0af68', '#9ece6a'];

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function svgText(parent, x, y, text, opts = {}) {
    const fill = opts.fill || COL.muted;
    const attrs = {
      x, y,
      'font-size': opts.size ?? 11.5,
      'font-family': opts.mono ? 'var(--mono)' : 'var(--sans)',
      'text-anchor': opts.anchor || 'start',
      'dominant-baseline': opts.baseline || 'middle',
      style: `fill: ${fill}; font-weight: ${opts.bold ? 600 : 400};`,
    };
    const t = el('text', attrs, text);
    parent.appendChild(t);
    return t;
  }

  function bfdPack(lengths, maxLen) {
    const items = lengths.map((len, id) => ({ id, len }))
      .sort((a, b) => (b.len - a.len) || (a.id - b.id));
    const bins = [];
    const rem = [];
    for (const item of items) {
      if (item.len > maxLen) {
        // Clamp oversized doc into chunked segments so slider never fails on small cap
        let left = item.len;
        while (left > 0) {
          const take = Math.min(left, maxLen);
          bins.push([{ id: item.id, len: take }]);
          rem.push(maxLen - take);
          left -= take;
        }
        continue;
      }
      let bestI = -1, bestLeft = maxLen + 1;
      for (let i = 0; i < rem.length; i++) {
        if (item.len <= rem[i] && (rem[i] - item.len) < bestLeft) {
          bestI = i;
          bestLeft = rem[i] - item.len;
        }
      }
      if (bestI === -1) {
        bins.push([item]);
        rem.push(maxLen - item.len);
      } else {
        bins[bestI].push(item);
        rem[bestI] -= item.len;
      }
    }
    return bins;
  }

  function bf16UlpInfo(val) {
    const av = Math.abs(val);
    const exp = Math.floor(Math.log2(av));
    const ulpUp = Math.pow(2, exp - 7);
    const isPow2 = Math.abs(av - Math.pow(2, exp)) === 0;
    const ulpDown = isPow2 ? Math.pow(2, exp - 8) : ulpUp;
    return { exp, ulpUp, ulpDown, halfUp: ulpUp / 2, halfDown: ulpDown / 2 };
  }

  // Round finite positive/negative JS double to IEEE-754 BF16 via Float32 intermediate (matches PyTorch)
  function toBf16(x) {
    const buf = new ArrayBuffer(4);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    f32[0] = x;
    const bits = u32[0];
    const roundingBias = 0x7FFF + ((bits >>> 16) & 1);
    u32[0] = (bits + roundingBias) & 0xFFFF0000;
    return f32[0];
  }

  // Expose pure helpers for Node parity verification
  window.CH07_WIDGET_MATH = { bfdPack, bf16UlpInfo, toBf16 };

  // ================================================================== Widget 1: #w-sft-packing
  function initPackingWidget() {
    const root = document.getElementById('w-sft-packing');
    if (!root) return;

    const presets = D.widget1Presets;
    const ebsVals = [8, 16, 32, 64, 128];
    const state = {
      presetKey: 'balanced',
      packing: true,
      blockDiag: true,
      maskUser: true,
      cap: presets.balanced.max_len,
      ebsIdx: 2, // 32
      asstPct: 70,
    };

    const head = document.createElement('div');
    head.className = 'head';
    head.innerHTML = '<div><span class="tag">Explore · Widget 1</span><h3>Sequence Packing, Block-Diagonal Mask &amp; Loss Mask Explorer</h3></div>'
      + '<div class="btn-row" role="group" aria-label="Dataset preset">'
      + '<button type="button" id="wp-pre-balanced" class="on" aria-pressed="true">Balanced</button>'
      + '<button type="button" id="wp-pre-longtail" aria-pressed="false">Long-tail SFT</button>'
      + '<button type="button" id="wp-pre-smol32k" aria-pressed="false">Smol-style mix</button>'
      + '</div>';
    root.appendChild(head);

    const ctrls = document.createElement('div');
    ctrls.className = 'controls';
    ctrls.innerHTML =
      '<div class="btn-row" role="group" aria-label="Feature toggles">'
      + '<button type="button" id="wp-tog-pack" class="on" aria-pressed="true">Packing: On</button>'
      + '<button type="button" id="wp-tog-block" class="on" aria-pressed="true">Block-diag mask: On</button>'
      + '<button type="button" id="wp-tog-mask" class="on" aria-pressed="true">Mask user turns: On</button>'
      + '</div>'
      + '<div class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); width: 100%;">'
      + '<label for="wp-cap"><span>Context cap <i>L</i>: <b id="wp-cap-v">16</b></span><input id="wp-cap" type="range" min="12" max="32" step="2" value="16"></label>'
      + '<label for="wp-ebs"><span>SmolLM3 EBS: <b id="wp-ebs-v">32</b></span><input id="wp-ebs" type="range" min="0" max="4" step="1" value="2"></label>'
      + '<label for="wp-asst"><span>Assistant share: <b id="wp-asst-v">70%</b></span><input id="wp-asst" type="range" min="20" max="90" step="5" value="70"></label>'
      + '</div>';
    root.appendChild(ctrls);

    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 920 336', width: '100%', role: 'img', 'aria-label': 'Packed vs unpacked sequence layout and causal attention mask' });
    svg.style.minWidth = '640px';
    scroll.appendChild(svg);
    root.appendChild(scroll);

    const readout = document.createElement('div');
    readout.className = 'readout';
    root.appendChild(readout);

    function syncButtons() {
      ['balanced', 'longtail', 'smol32k'].forEach(k => {
        const b = document.getElementById(`wp-pre-${k}`);
        const on = state.presetKey === k;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', String(on));
      });
      const tP = document.getElementById('wp-tog-pack');
      tP.classList.toggle('on', state.packing);
      tP.setAttribute('aria-pressed', String(state.packing));
      tP.textContent = state.packing ? 'Packing: On' : 'Packing: Off';

      const tB = document.getElementById('wp-tog-block');
      tB.classList.toggle('on', state.blockDiag);
      tB.setAttribute('aria-pressed', String(state.blockDiag));
      tB.textContent = state.blockDiag ? 'Block-diag mask: On' : 'Block-diag mask: Off';

      const tM = document.getElementById('wp-tog-mask');
      tM.classList.toggle('on', state.maskUser);
      tM.setAttribute('aria-pressed', String(state.maskUser));
      tM.textContent = state.maskUser ? 'Mask user turns: On' : 'Mask user turns: Off';
    }

    function render() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      const pr = presets[state.presetKey];
      const lengths = pr.lengths;
      const cap = state.cap;
      const bins = state.packing
        ? bfdPack(lengths, cap)
        : lengths.flatMap((len, id) => {
            const rows = [];
            let rem = len;
            while (rem > 0) {
              const take = Math.min(rem, cap);
              rows.push([{ id, len: take }]);
              rem -= take;
            }
            return rows;
          });
      const totalTok = lengths.reduce((a, b) => a + b, 0);
      const totalSlots = bins.length * cap;
      const padSlots = totalSlots - totalTok;
      const padPct = (100 * padSlots) / totalSlots;
      const unpackedBins = lengths.reduce((acc, len) => acc + Math.ceil(len / cap), 0);
      const speedup = (unpackedBins * cap) / totalSlots;
      let brightTokCount = 0;

      // Pick the row with most docs for attention matrix visualization
      let focusIdx = 0;
      let bestDocs = 0;
      bins.forEach((b, i) => {
        if (b.length > bestDocs) { bestDocs = b.length; focusIdx = i; }
      });
      const focusBin = bins[focusIdx];
      const tokDocs = [];
      focusBin.forEach(item => {
        for (let k = 0; k < item.len; k++) tokDocs.push(item.id);
      });
      while (tokDocs.length < cap) tokDocs.push(-1);

      // Left Panel: Batch layout
      svg.appendChild(el('rect', { x: 10, y: 12, width: 536, height: 312, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      svgText(svg, 24, 30, `${pr.name}: ${bins.length} rows × ${cap} = ${totalSlots} slots (${padPct.toFixed(1)}% pad)`, { fill: COL.white, size: 12.5, bold: true });
      const rowAreaH = 266;
      const rowH = Math.min(24, Math.max(11, Math.floor((rowAreaH - (bins.length - 1) * 4) / Math.max(1, bins.length))));
      const rowGap = Math.min(6, Math.max(2, Math.floor((rowAreaH - bins.length * rowH) / Math.max(1, bins.length))));
      const slotW = 472 / cap;
      bins.forEach((b, r) => {
        const ry = 48 + r * (rowH + rowGap);
        if (r === focusIdx) {
          svg.appendChild(el('rect', { x: 42, y: ry - 2, width: 478, height: rowH + 4, rx: 4, fill: 'rgba(244,211,69,0.08)', stroke: COL.hi, 'stroke-width': 1.2 }));
        }
        svgText(svg, 36, ry + rowH / 2, `r${r}`, { fill: r === focusIdx ? COL.hi : COL.muted, size: 10, mono: true, anchor: 'end' });
        let cur = 0;
        b.forEach(item => {
          const col = DOC_COLS[item.id % DOC_COLS.length];
          const userLen = state.maskUser ? Math.max(1, Math.round(item.len * (1 - state.asstPct / 100))) : 0;
          const clampedUser = Math.min(item.len - 1, userLen);
          for (let k = 0; k < item.len; k++) {
            const sx = 45 + (cur + k) * slotW;
            const isUserMasked = state.maskUser && k < clampedUser;
            if (!isUserMasked) brightTokCount++;
            svg.appendChild(el('rect', {
              x: sx + 0.5, y: ry + 0.5, width: Math.max(1.5, slotW - 1.2), height: rowH - 1, rx: 2,
              fill: col, 'fill-opacity': isUserMasked ? 0.25 : 0.85,
              stroke: isUserMasked ? col : 'none', 'stroke-width': isUserMasked ? 0.8 : 0,
            }));
          }
          cur += item.len;
        });
        // Pad slots
        for (let k = cur; k < cap; k++) {
          const sx = 45 + k * slotW;
          svg.appendChild(el('rect', {
            x: sx + 0.5, y: ry + 0.5, width: Math.max(1.5, slotW - 1.2), height: rowH - 1, rx: 2,
            fill: '#181e28', stroke: COL.dim, 'stroke-width': 0.7,
          }));
        }
      });
      svgText(svg, 24, 310, state.maskUser ? 'Faded = masked user prefix (loss 0); bright = supervised assistant.' : 'All non-pad tokens carry loss (user + assistant unmasked).', { fill: COL.muted, size: 10.5 });
      const gradTok = brightTokCount;
      const gradUtilPct = (100 * gradTok) / totalSlots;

      // Right Panel: Block-diagonal causal mask for focus row
      svg.appendChild(el('rect', { x: 562, y: 12, width: 348, height: 312, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      let leakCount = 0;
      const matSide = 212;
      const cell = matSide / cap;
      const mx = 630, my = 48;
      for (let q = 0; q < cap; q++) {
        for (let k = 0; k < cap; k++) {
          const isPad = tokDocs[q] === -1 || tokDocs[k] === -1;
          const causal = q >= k;
          const sameDoc = tokDocs[q] === tokDocs[k] && !isPad;
          let fill = '#131822';
          if (!isPad && causal) {
            if (sameDoc) {
              fill = DOC_COLS[tokDocs[q] % DOC_COLS.length];
            } else if (!state.blockDiag) {
              fill = COL.spike;
              leakCount++;
            } else {
              fill = '#1b2824';
            }
          }
          svg.appendChild(el('rect', {
            x: mx + k * cell, y: my + q * cell, width: Math.max(1, cell - 0.6), height: Math.max(1, cell - 0.6),
            fill, 'fill-opacity': isPad ? 0.35 : 0.9,
          }));
        }
      }
      svg.appendChild(el('rect', { x: mx, y: my, width: matSide, height: matSide, fill: 'none', stroke: leakCount > 0 ? COL.spike : COL.ok, 'stroke-width': 1.4 }));
      svgText(svg, 736, 30, `Row r${focusIdx} mask (${focusBin.length} doc${focusBin.length > 1 ? 's' : ''})`, { fill: leakCount > 0 ? COL.spike : COL.cand, size: 12.2, bold: true, anchor: 'middle' });
      svgText(svg, 594, my + matSide / 2, 'query q', { fill: COL.muted, size: 10, anchor: 'middle' });
      svgText(svg, 736, my + matSide + 18, 'key k (pad cols dimmed)', { fill: COL.muted, size: 10.2, anchor: 'middle' });
      svgText(svg, 736, 304, leakCount > 0 ? `${leakCount} cross-doc leak cells active` : '0 cross-doc leak cells (isolated)', { fill: leakCount > 0 ? COL.spike : COL.ok, size: 11.2, bold: true, anchor: 'middle' });

      // Pull exact SmolLM3 p.135/p.136 empirical numbers at selected EBS
      const ebs = ebsVals[state.ebsIdx];
      const ebsPos = state.ebsIdx + 1; // index inside D.packingRuntime (index 0 is NoPack 128)
      const rtPack = D.packingRuntime.runtime_min[ebsPos];
      const tokM = D.packingRuntime.tokens_M[ebsPos];
      const avgScore = D.packingAvgVsEbs.packing[state.ebsIdx];
      const refScore = D.packingAvgVsEbs.no_packing_ref;

      const leakHtml = leakCount > 0
        ? `<span style="color:${COL.spike};font-weight:600">${leakCount} cross-doc leaks</span>`
        : `<span style="color:${COL.ok};font-weight:600">0 leaks</span>`;
      const qDelta = avgScore - refScore;
      readout.innerHTML =
        `<p><b>Active batch:</b> <b>${totalTok}</b> tokens (<b>${brightTokCount}</b> supervised) in <b>${bins.length}</b> row${bins.length > 1 ? 's' : ''} `
        + `(${padPct.toFixed(1)}% pad, <b>${speedup.toFixed(2)}×</b> slot reduction vs unpacked, `
        + `effective supervised density <b>${gradUtilPct.toFixed(1)}%</b>, ${leakHtml}). `
        + `<b>SmolLM3 reference at EBS = ${ebs}:</b> packed runtime <b>${rtPack.toFixed(1)} min</b> `
        + `(vs 117.4 min unpacked), <b>${tokM.toFixed(2)}M</b> tok/batch, `
        + `avg /no_think score <b>${avgScore.toFixed(1)}%</b> (${qDelta >= 0 ? '+' : ''}${qDelta.toFixed(1)} pp vs 30.1% no-packing).</p>`;
    }

    ['balanced', 'longtail', 'smol32k'].forEach(k => {
      document.getElementById(`wp-pre-${k}`).addEventListener('click', () => {
        state.presetKey = k;
        const maxDoc = Math.max(...presets[k].lengths);
        state.cap = Math.max(presets[k].max_len, maxDoc);
        document.getElementById('wp-cap').value = String(state.cap);
        document.getElementById('wp-cap-v').textContent = String(state.cap);
        syncButtons();
        render();
      });
    });
    document.getElementById('wp-tog-pack').addEventListener('click', () => { state.packing = !state.packing; syncButtons(); render(); });
    document.getElementById('wp-tog-block').addEventListener('click', () => { state.blockDiag = !state.blockDiag; syncButtons(); render(); });
    document.getElementById('wp-tog-mask').addEventListener('click', () => { state.maskUser = !state.maskUser; syncButtons(); render(); });
    document.getElementById('wp-cap').addEventListener('input', e => {
      state.cap = Number(e.target.value);
      document.getElementById('wp-cap-v').textContent = String(state.cap);
      render();
    });
    document.getElementById('wp-ebs').addEventListener('input', e => {
      state.ebsIdx = Number(e.target.value);
      document.getElementById('wp-ebs-v').textContent = String(ebsVals[state.ebsIdx]);
      render();
    });
    document.getElementById('wp-asst').addEventListener('input', e => {
      state.asstPct = Number(e.target.value);
      document.getElementById('wp-asst-v').textContent = `${state.asstPct}%`;
      render();
    });

    syncButtons();
    render();
  }

  // ================================================================== Widget 2: #w-fsdp-loss-bug
  function initDistBugWidget() {
    const root = document.getElementById('w-fsdp-loss-bug');
    if (!root) return;

    const wChoices = [0.125, 0.25, 0.5, 1.0, 4.0]; // avoids Self-Check 3's exact w = 2.0
    const state = {
      tab: 'rank', // 'rank' | 'bf16'
      n0: 20,
      n1: 180,
      g0: 2.0,
      g1: 1.0,
      wIdx: 3, // 1.0
      logLr: -4.7, // ~2e-5
      gMag: 1.0,
    };

    const head = document.createElement('div');
    head.className = 'head';
    head.innerHTML = '<div><span class="tag">Explore · Widget 2</span><h3>Distributed Gradient Bias &amp; BF16 Stagnation Explorer</h3></div>'
      + '<div class="btn-row" role="group" aria-label="Explorer mode">'
      + '<button type="button" id="wb-tab-rank" class="on" aria-pressed="true">Rank Reduction Bias</button>'
      + '<button type="button" id="wb-tab-bf16" aria-pressed="false">BF16 Stagnation &amp; LR Sweep</button>'
      + '</div>';
    root.appendChild(head);

    const ctrlsRank = document.createElement('div');
    ctrlsRank.className = 'controls';
    ctrlsRank.id = 'wb-ctrl-rank';
    ctrlsRank.innerHTML =
      '<div class="btn-row" role="group" aria-label="Rank presets">'
      + '<button type="button" id="wb-pre-bal" aria-pressed="false">Balanced (100/100)</button>'
      + '<button type="button" id="wb-pre-cot" class="on" aria-pressed="true">Chat vs CoT (20/180)</button>'
      + '<button type="button" id="wb-pre-ext" aria-pressed="false">Extreme (10/190)</button>'
      + '</div>'
      + '<div class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); width: 100%;">'
      + '<label for="wb-n0"><span>Rank 0 tokens <i>N</i><sub>0</sub>: <b id="wb-n0-v">20</b></span><input id="wb-n0" type="range" min="10" max="200" step="10" value="20"></label>'
      + '<label for="wb-n1"><span>Rank 1 tokens <i>N</i><sub>1</sub>: <b id="wb-n1-v">180</b></span><input id="wb-n1" type="range" min="10" max="300" step="10" value="180"></label>'
      + '<label for="wb-g0"><span>Rank 0 grad <i>g</i><sub>0</sub>: <b id="wb-g0-v">2.0</b></span><input id="wb-g0" type="range" min="0.5" max="4.0" step="0.25" value="2.0"></label>'
      + '<label for="wb-g1"><span>Rank 1 grad <i>g</i><sub>1</sub>: <b id="wb-g1-v">1.0</b></span><input id="wb-g1" type="range" min="0.5" max="4.0" step="0.25" value="1.0"></label>'
      + '</div>';
    root.appendChild(ctrlsRank);

    const ctrlsBf16 = document.createElement('div');
    ctrlsBf16.className = 'controls';
    ctrlsBf16.id = 'wb-ctrl-bf16';
    ctrlsBf16.style.display = 'none';
    ctrlsBf16.innerHTML =
      '<div class="ctrl-grid" style="grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); width: 100%;">'
      + '<label for="wb-w"><span>Weight |<i>w</i>|: <b id="wb-w-v">1.0</b></span><input id="wb-w" type="range" min="0" max="4" step="1" value="3"></label>'
      + '<label for="wb-lr"><span>Learning rate <i>η</i>: <b id="wb-lr-v">2.0e-5</b></span><input id="wb-lr" type="range" min="-6.0" max="-2.0" step="0.1" value="-4.7"></label>'
      + '<label for="wb-gm"><span>Grad magnitude |<i>g</i>|: <b id="wb-gm-v">1.0</b></span><input id="wb-gm" type="range" min="0.5" max="20.0" step="0.5" value="1.0"></label>'
      + '</div>';
    root.appendChild(ctrlsBf16);

    const scroll = document.createElement('div');
    scroll.className = 'scroll';
    const svg = el('svg', { viewBox: '0 0 920 314', width: '100%', role: 'img', 'aria-label': 'Distributed reduction bias and BF16 rounding interactive diagram' });
    svg.style.minWidth = '640px';
    scroll.appendChild(svg);
    root.appendChild(scroll);

    const readout = document.createElement('div');
    readout.className = 'readout';
    root.appendChild(readout);

    function setTab(tab) {
      state.tab = tab;
      document.getElementById('wb-tab-rank').classList.toggle('on', tab === 'rank');
      document.getElementById('wb-tab-rank').setAttribute('aria-pressed', String(tab === 'rank'));
      document.getElementById('wb-tab-bf16').classList.toggle('on', tab === 'bf16');
      document.getElementById('wb-tab-bf16').setAttribute('aria-pressed', String(tab === 'bf16'));
      ctrlsRank.style.display = tab === 'rank' ? '' : 'none';
      ctrlsBf16.style.display = tab === 'bf16' ? '' : 'none';
      render();
    }

    function renderRank() {
      const { n0, n1, g0, g1 } = state;
      const tot = n0 + n1;
      const exact = (n0 * g0 + n1 * g1) / tot;
      const naive = 0.5 * (g0 + g1);
      const biasPct = (100 * (naive - exact)) / exact;
      const r0Scale = tot / (2 * n0);
      const r1Scale = tot / (2 * n1);
      const ampRatio = n1 >= n0 ? n1 / n0 : n0 / n1;
      const fixS0 = (2 * n0) / tot;
      const fixS1 = (2 * n1) / tot;

      // Left Panel: Token bars & gradient comparison
      svg.appendChild(el('rect', { x: 10, y: 12, width: 444, height: 290, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      svgText(svg, 26, 32, 'Active supervised token split (2 ranks)', { fill: COL.white, size: 12.5, bold: true });
      const barMaxW = 368;
      const w0 = (n0 / tot) * barMaxW, w1 = (n1 / tot) * barMaxW;
      svg.appendChild(el('rect', { x: 26, y: 54, width: Math.max(4, w0), height: 28, rx: 4, fill: COL.spike, 'fill-opacity': 0.85 }));
      svg.appendChild(el('rect', { x: 26 + w0 + 2, y: 54, width: Math.max(4, w1), height: 28, rx: 4, fill: COL.cand, 'fill-opacity': 0.85 }));
      svgText(svg, 26, 98, `Rank 0: ${n0} tok (${((100 * n0) / tot).toFixed(1)}%)`, { fill: COL.spike, size: 11, mono: true });
      svgText(svg, 434, 98, `Rank 1: ${n1} tok (${((100 * n1) / tot).toFixed(1)}%)`, { fill: COL.cand, size: 11, mono: true, anchor: 'end' });

      svgText(svg, 26, 134, 'Reduced gradient (exact vs buggy DDP)', { fill: COL.white, size: 12.2, bold: true });
      const gMax = Math.max(exact, naive, 4.0) * 1.15;
      const gxW = 310;
      svg.appendChild(el('rect', { x: 26, y: 152, width: (exact / gMax) * gxW, height: 26, rx: 4, fill: COL.ok, 'fill-opacity': 0.86 }));
      svgText(svg, 34 + (exact / gMax) * gxW, 165, `${exact.toFixed(3)} exact`, { fill: COL.ok, size: 11.5, mono: true, bold: true });

      svg.appendChild(el('rect', { x: 26, y: 192, width: (naive / gMax) * gxW, height: 26, rx: 4, fill: Math.abs(biasPct) < 1 ? COL.ok : COL.spike, 'fill-opacity': 0.86 }));
      svgText(svg, 34 + (naive / gMax) * gxW, 205, `${naive.toFixed(3)} (${biasPct >= 0 ? '+' : ''}${biasPct.toFixed(1)}%)`, { fill: Math.abs(biasPct) < 1 ? COL.ok : COL.spike, size: 11.5, mono: true, bold: true });

      svgText(svg, 26, 250, `DDP fix weights: s₀ = ${fixS0.toFixed(3)}, s₁ = ${fixS1.toFixed(3)}`, { fill: COL.cand, size: 11.5, mono: true });
      svgText(svg, 26, 272, 'Check: 0.5·(s₀·g₀ + s₁·g₁) = exact token-averaged gradient.', { fill: COL.muted, size: 10.6 });

      // Right Panel: Per-token weight amplification bars
      svg.appendChild(el('rect', { x: 468, y: 12, width: 442, height: 290, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      svgText(svg, 486, 32, 'Per-token weight vs exact = 1.00×', { fill: COL.white, size: 12.5, bold: true });
      const plotX = 526, plotY = 58, plotW = 350, plotH = 196;
      const yMax = Math.max(2.0, Math.ceil(Math.max(r0Scale, r1Scale) * 1.15));
      const py = v => plotY + plotH - (v / yMax) * plotH;
      svg.appendChild(el('line', { x1: plotX, y1: py(1), x2: plotX + plotW, y2: py(1), stroke: COL.ok, 'stroke-width': 1.6, 'stroke-dasharray': '5 4' }));
      svgText(svg, plotX - 8, py(1), '1.0×', { fill: COL.ok, size: 10.5, mono: true, anchor: 'end' });
      svg.appendChild(el('line', { x1: plotX, y1: plotY + plotH, x2: plotX + plotW, y2: plotY + plotH, stroke: COL.dim, 'stroke-width': 1.2 }));

      // Helper placing bar value labels cleanly clear of the 1.0x dashed line
      const barLabel = (cx, val, col) => {
        const yRaw = py(val) - 12;
        const ySafe = Math.abs(yRaw - py(1)) < 16 ? Math.min(yRaw, py(1) - 16) : yRaw;
        svg.appendChild(el('rect', { x: cx - 26, y: ySafe - 9, width: 52, height: 18, rx: 4, fill: COL.panel }));
        svgText(svg, cx, ySafe, `${val.toFixed(2)}×`, { fill: col, size: 12, mono: true, bold: true, anchor: 'middle' });
      };

      // Rank 0 bar
      const bW = 74;
      const c0 = r0Scale > 1.05 ? COL.spike : (r0Scale < 0.95 ? COL.base : COL.ok);
      const c1 = r1Scale > 1.05 ? COL.spike : (r1Scale < 0.95 ? COL.base : COL.ok);
      svg.appendChild(el('rect', { x: plotX + 58, y: py(r0Scale), width: bW, height: Math.max(1, py(0) - py(r0Scale)), rx: 4, fill: c0, 'fill-opacity': 0.85 }));
      barLabel(plotX + 58 + bW / 2, r0Scale, c0);
      svgText(svg, plotX + 58 + bW / 2, plotY + plotH + 16, 'Rank 0 tok', { fill: COL.muted, size: 11, anchor: 'middle' });

      // Rank 1 bar
      svg.appendChild(el('rect', { x: plotX + 218, y: py(r1Scale), width: bW, height: Math.max(1, py(0) - py(r1Scale)), rx: 4, fill: c1, 'fill-opacity': 0.85 }));
      barLabel(plotX + 218 + bW / 2, r1Scale, c1);
      svgText(svg, plotX + 218 + bW / 2, plotY + plotH + 16, 'Rank 1 tok', { fill: COL.muted, size: 11, anchor: 'middle' });

      svgText(svg, 690, 290, ampRatio > 1.01 ? `Max token weight skew: ${ampRatio.toFixed(2)}×` : 'Balanced ranks: zero skew (1.00×)', { fill: ampRatio > 1.01 ? COL.hi : COL.ok, size: 11.2, bold: true, anchor: 'middle' });

      const weightMsg = n0 === n1
        ? 'Both ranks hold equal supervised tokens (1.00× equal per-token gradient weight). '
        : `Each ${n0 < n1 ? 'Rank 0' : 'Rank 1'} token carries <b>${ampRatio.toFixed(2)}×</b> the gradient weight of the longer rank. `;
      readout.innerHTML =
        `<p><b>Companion DP/FSDP check (2 ranks):</b> exact token-weighted gradient = <b>${exact.toFixed(4)}</b>, `
        + `naive mean-of-means = <b>${naive.toFixed(4)}</b> (relative bias <b>${biasPct >= 0 ? '+' : ''}${biasPct.toFixed(2)}%</b>). `
        + weightMsg
        + `Fix: sum loss locally and divide by global active tokens (${tot}), or multiply DDP rank loss by s<sub>0</sub>=${fixS0.toFixed(3)}, s<sub>1</sub>=${fixS1.toFixed(3)}.</p>`;
    }

    function renderBf16() {
      const w = wChoices[state.wIdx];
      const lr = Math.pow(10, state.logLr);
      const gm = state.gMag;
      const dw = lr * gm;
      const info = bf16UlpInfo(w);
      const wDown = toBf16(w - dw);
      const wUp = toBf16(w + dw);
      const movesDown = wDown !== w;
      const movesUp = wUp !== w;

      // Left Panel: BF16 representable grid around w
      svg.appendChild(el('rect', { x: 10, y: 12, width: 472, height: 290, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      svgText(svg, 26, 32, `BF16 grid at w = ${w} (e = ${info.exp})`, { fill: COL.white, size: 12.5, bold: true });
      const xMin = w - 1.35 * info.ulpDown;
      const xMax = w + 1.35 * info.ulpUp;
      const XN = v => 38 + ((v - xMin) / (xMax - xMin)) * 416;
      const ly = 134;
      // Deadzone
      const dzL = XN(w - info.halfDown), dzR = XN(w + info.halfUp);
      svg.appendChild(el('rect', { x: dzL, y: ly - 32, width: dzR - dzL, height: 60, rx: 4, fill: COL.spike, 'fill-opacity': 0.14, stroke: COL.spike, 'stroke-width': 1.2 }));
      svgText(svg, (dzL + dzR) / 2, ly - 46, 'Rounds back to w', { fill: COL.spike, size: 10.8, bold: true, anchor: 'middle' });
      svg.appendChild(el('line', { x1: 30, y1: ly, x2: 462, y2: ly, stroke: COL.muted, 'stroke-width': 1.6 }));

      const pts = [
        [w - info.ulpDown, COL.cand, 'w − ULP⁻'],
        [w, COL.hi, `w = ${w}`],
        [w + info.ulpUp, COL.lr, 'w + ULP⁺'],
      ];
      pts.forEach(([val, col, lbl]) => {
        const px = XN(val);
        svg.appendChild(el('line', { x1: px, y1: ly - 15, x2: px, y2: ly + 15, stroke: col, 'stroke-width': val === w ? 2.6 : 1.8 }));
        svg.appendChild(el('circle', { cx: px, cy: ly, r: val === w ? 5.5 : 4, fill: col }));
        svgText(svg, px, ly + 44, lbl, { fill: col, size: 10, mono: true, anchor: 'middle' });
      });

      // Down & Up trial positions (clamped inside view)
      const tryD = XN(Math.max(xMin, w - dw));
      const tryU = XN(Math.min(xMax, w + dw));
      svg.appendChild(el('line', { x1: XN(w), y1: ly - 14, x2: tryD, y2: ly - 14, stroke: movesDown ? COL.ok : COL.spike, 'stroke-width': 2.6 }));
      svg.appendChild(el('circle', { cx: tryD, cy: ly - 14, r: 4, fill: movesDown ? COL.ok : COL.spike }));
      svg.appendChild(el('line', { x1: XN(w), y1: ly + 14, x2: tryU, y2: ly + 14, stroke: movesUp ? COL.ok : COL.spike, 'stroke-width': 2.6 }));
      svg.appendChild(el('circle', { cx: tryU, cy: ly + 14, r: 4, fill: movesUp ? COL.ok : COL.spike }));

      svgText(svg, 26, 206, `Down step w − Δw = ${(w - dw).toFixed(6)} → BF16: ${wDown}`, { fill: movesDown ? COL.ok : COL.spike, size: 11, mono: true });
      svgText(svg, 26, 226, `Up   step w + Δw = ${(w + dw).toFixed(6)} → BF16: ${wUp}`, { fill: movesUp ? COL.ok : COL.spike, size: 11, mono: true });
      svgText(svg, 26, 254, `Half-ULP⁻ = ${info.halfDown.toExponential(3)}, Half-ULP⁺ = ${info.halfUp.toExponential(3)}`, { fill: COL.muted, size: 10.5, mono: true });
      svgText(svg, 26, 276, `Δw = η·|g| = ${dw.toExponential(3)} (${(dw / info.halfDown).toFixed(2)}× of Half-ULP⁻)`, { fill: COL.hi, size: 10.8, mono: true });

      // Right Panel: Digitized p. 137 LR sweep curve + live cursor
      svg.appendChild(el('rect', { x: 496, y: 12, width: 414, height: 290, rx: 8, fill: COL.panel, stroke: COL.line, 'stroke-width': 1.2 }));
      svgText(svg, 514, 32, 'SmolLM3 LR sweep (p. 137) + active η', { fill: COL.white, size: 12.2, bold: true });
      const px = 548, py0 = 60, pw = 336, ph = 186;
      const lrX = v => px + ((Math.log10(v) - (-6)) / 4) * pw; // 1e-6 .. 1e-2
      const scY = v => py0 + ph - ((v - 20) / 22) * ph;
      [20, 25, 30, 35, 40].forEach(yv => {
        svg.appendChild(el('line', { x1: px, y1: scY(yv), x2: px + pw, y2: scY(yv), stroke: '#1d222c', 'stroke-width': 1 }));
        svgText(svg, px - 8, scY(yv), `${yv}%`, { fill: COL.muted, size: 10, mono: true, anchor: 'end' });
      });
      [1e-6, 1e-5, 1e-4, 1e-3, 1e-2].forEach(lv => {
        const lx = lrX(lv);
        svg.appendChild(el('line', { x1: lx, y1: py0 + ph, x2: lx, y2: py0 + ph + 4, stroke: COL.muted, 'stroke-width': 1 }));
        svgText(svg, lx, py0 + ph + 16, lv.toExponential(0).replace('+0', '').replace('e', 'e'), { fill: COL.muted, size: 9.8, mono: true, anchor: 'middle' });
      });
      const lrData = D.lrSweep;
      const mkPath = arr => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${lrX(lrData.lr_vals[i]).toFixed(1)},${scY(v).toFixed(1)}`).join(' ');
      svg.appendChild(el('path', { d: mkPath(lrData.think), fill: 'none', stroke: COL.loss, 'stroke-width': 2.2 }));
      svg.appendChild(el('path', { d: mkPath(lrData.no_think), fill: 'none', stroke: COL.base, 'stroke-width': 2.2 }));
      lrData.lr_vals.forEach((lv, i) => {
        svg.appendChild(el('circle', { cx: lrX(lv), cy: scY(lrData.think[i]), r: 3.4, fill: COL.loss }));
        svg.appendChild(el('circle', { cx: lrX(lv), cy: scY(lrData.no_think[i]), r: 3.4, fill: COL.base }));
      });
      // Active cursor
      const cx = lrX(lr);
      svg.appendChild(el('line', { x1: cx, y1: py0, x2: cx, y2: py0 + ph, stroke: COL.hi, 'stroke-width': 1.6, 'stroke-dasharray': '4 3' }));
      svgText(svg, 716, 286, 'Orange = /think, Blue = /no_think (range ends at 1e-4)', { fill: COL.muted, size: 10.2, anchor: 'middle' });

      const status = (movesDown && movesUp) ? 'Moves both ways' : (movesDown ? 'Asymmetric: moves down, stalls up' : 'Stalled in BF16 (FP32 master required)');
      readout.innerHTML =
        `<p><b>p. 141 BF16 test at |<i>w</i>| = ${w}, <i>η</i> = ${lr.toExponential(2)}, |<i>g</i>| = ${gm.toFixed(1)}:</b> `
        + `displacement Δ<i>w</i> = <b>${dw.toExponential(3)}</b>. Status: <b style="color:${movesDown && movesUp ? COL.ok : (movesDown ? COL.hi : COL.spike)}">${status}</b>. `
        + `With Adam-sized steps the best SFT rates on p. 137 (3e-6 to 1e-5) also round away at every weight shown here.</p>`;
    }

    function render() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      if (state.tab === 'rank') renderRank(); else renderBf16();
    }

    document.getElementById('wb-tab-rank').addEventListener('click', () => setTab('rank'));
    document.getElementById('wb-tab-bf16').addEventListener('click', () => setTab('bf16'));

    const setRankPre = (id, n0, n1, g0, g1) => {
      ['wb-pre-bal', 'wb-pre-cot', 'wb-pre-ext'].forEach(pid => {
        const b = document.getElementById(pid);
        b.classList.toggle('on', pid === id);
        b.setAttribute('aria-pressed', String(pid === id));
      });
      state.n0 = n0; state.n1 = n1; state.g0 = g0; state.g1 = g1;
      document.getElementById('wb-n0').value = String(n0);
      document.getElementById('wb-n0-v').textContent = String(n0);
      document.getElementById('wb-n1').value = String(n1);
      document.getElementById('wb-n1-v').textContent = String(n1);
      document.getElementById('wb-g0').value = String(g0);
      document.getElementById('wb-g0-v').textContent = g0.toFixed(2);
      document.getElementById('wb-g1').value = String(g1);
      document.getElementById('wb-g1-v').textContent = g1.toFixed(2);
      render();
    };
    document.getElementById('wb-pre-bal').addEventListener('click', () => setRankPre('wb-pre-bal', 100, 100, 2.0, 1.0));
    document.getElementById('wb-pre-cot').addEventListener('click', () => setRankPre('wb-pre-cot', 20, 180, 2.0, 1.0));
    document.getElementById('wb-pre-ext').addEventListener('click', () => setRankPre('wb-pre-ext', 10, 190, 2.5, 1.0));

    document.getElementById('wb-n0').addEventListener('input', e => { state.n0 = Number(e.target.value); document.getElementById('wb-n0-v').textContent = String(state.n0); render(); });
    document.getElementById('wb-n1').addEventListener('input', e => { state.n1 = Number(e.target.value); document.getElementById('wb-n1-v').textContent = String(state.n1); render(); });
    document.getElementById('wb-g0').addEventListener('input', e => { state.g0 = Number(e.target.value); document.getElementById('wb-g0-v').textContent = state.g0.toFixed(2); render(); });
    document.getElementById('wb-g1').addEventListener('input', e => { state.g1 = Number(e.target.value); document.getElementById('wb-g1-v').textContent = state.g1.toFixed(2); render(); });

    document.getElementById('wb-w').addEventListener('input', e => {
      state.wIdx = Number(e.target.value);
      document.getElementById('wb-w-v').textContent = String(wChoices[state.wIdx]);
      render();
    });
    document.getElementById('wb-lr').addEventListener('input', e => {
      state.logLr = Number(e.target.value);
      document.getElementById('wb-lr-v').textContent = Math.pow(10, state.logLr).toExponential(1);
      render();
    });
    document.getElementById('wb-gm').addEventListener('input', e => {
      state.gMag = Number(e.target.value);
      document.getElementById('wb-gm-v').textContent = state.gMag.toFixed(1);
      render();
    });

    const initTab = (typeof location !== 'undefined' && new URLSearchParams(location.search).get('tab') === '1') ? 'bf16' : 'rank';
    setTab(initTab);
  }

  initPackingWidget();
  initDistBugWidget();
})();
