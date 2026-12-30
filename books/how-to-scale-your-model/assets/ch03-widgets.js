/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 3.
 * Reads deterministic hardware tables and ring simulation data from window.CH03 (assets/ch03-data.js).
 */
(function () {
  'use strict';
  const D = window.CH03;
  if (!D) return;

  const fx = (v, d = 2) => Number(v).toFixed(d);
  const fmtBytes = b => {
    if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
    if (b >= 1e3) return `${(b / 1e3).toFixed(1)} kB`;
    return `${Math.round(b)} B`;
  };
  const fmtUs = us => {
    if (us >= 1e3) return `${(us / 1e3).toFixed(2)} ms`;
    if (us >= 10) return `${us.toFixed(1)} µs`;
    if (us >= 1) return `${us.toFixed(2)} µs`;
    return `${(us * 1e3).toFixed(1)} ns`;
  };

  // ==================================================================
  // Widget 1: Sharded Matrix Multiplication 4-Case Interactive Lab
  // ==================================================================
  function initMatmulLab() {
    const root = document.getElementById('w-matmul-lab');
    if (!root) return;

    const iVals = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
    const jVals = [512, 1024, 2048, 4096, 8192, 16384, 32768];
    const kVals = [512, 1024, 2048, 4096, 8192, 16384, 32768];
    const meshPresets = {
      '1x1': { X: 1, Y: 1, label: '1×1 (1 chip)' },
      '2x2': { X: 2, Y: 2, label: '2×2 (4 chips)' },
      '4x4': { X: 4, Y: 4, label: '4×4 (16 chips)' },
      '16x16': { X: 16, Y: 16, label: '16×16 (256 chips)' },
    };

    const state = {
      aI: 'X', aJ: 'None', bJ: 'None', bK: 'Y',
      chip: 'tpu_v5e', meshKey: '4x4', wrap: false,
      I: 2048, J: 8192, K: 32768,
    };

    const presetBtns = root.querySelectorAll('[data-preset]');
    const chipBtns = root.querySelectorAll('[data-chip]');
    const meshBtns = root.querySelectorAll('[data-mesh]');
    const selAI = root.querySelector('#w-mm-ai');
    const selAJ = root.querySelector('#w-mm-aj');
    const selBJ = root.querySelector('#w-mm-bj');
    const selBK = root.querySelector('#w-mm-bk');
    const chkWrap = root.querySelector('#w-mm-wrap');
    const slI = root.querySelector('#w-mm-i');
    const outI = root.querySelector('#w-mm-i-out');
    const slJ = root.querySelector('#w-mm-j');
    const outJ = root.querySelector('#w-mm-j-out');
    const slK = root.querySelector('#w-mm-k');
    const outK = root.querySelector('#w-mm-k-out');
    const svg = root.querySelector('#w-mm-svg');
    const readout = root.querySelector('#w-mm-readout');

    function sync() {
      selAI.value = state.aI;
      selAJ.value = state.aJ;
      selBJ.value = state.bJ;
      selBK.value = state.bK;
      chkWrap.checked = state.wrap;
      slI.min = 0; slI.max = iVals.length - 1; slI.value = Math.max(0, iVals.indexOf(state.I));
      outI.textContent = String(state.I);
      slJ.min = 0; slJ.max = jVals.length - 1; slJ.value = Math.max(0, jVals.indexOf(state.J));
      outJ.textContent = String(state.J);
      slK.min = 0; slK.max = kVals.length - 1; slK.value = Math.max(0, kVals.indexOf(state.K));
      outK.textContent = String(state.K);
      chipBtns.forEach(b => {
        const on = b.dataset.chip === state.chip;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      meshBtns.forEach(b => {
        const on = b.dataset.mesh === state.meshKey;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }

    function axisSize(ax, mesh) {
      if (ax === 'X') return mesh.X;
      if (ax === 'Y') return mesh.Y;
      return 1;
    }

    function commTimeUs(volBytes, axDim, hw, wrap) {
      if (axDim <= 1 || volBytes <= 0) return { bwUs: 0, latUs: 0, totalUs: 0 };
      const tHop = hw.t_hop_us;
      if (wrap) {
        const bwUs = (volBytes / hw.ici_bidi) * 1e6;
        const latUs = (axDim / 2) * tHop;
        return { bwUs, latUs, totalUs: Math.max(bwUs, latUs) };
      }
      // Non-wraparound 1D line: (axDim - 1) hops of (vol / axDim) over unidirectional W_1way
      const bwUs = (((axDim - 1) * (volBytes / axDim)) / hw.ici_1way) * 1e6;
      const latUs = (axDim - 1) * tHop;
      return { bwUs, latUs, totalUs: Math.max(bwUs, latUs) };
    }

    function analyze() {
      const hw = D.hardware[state.chip];
      const mesh = meshPresets[state.meshKey];
      const { aI, aJ, bJ, bK, I, J, K: Kv } = state;

      // Check forbidden input shardings first
      if (aI !== 'None' && aI === aJ) {
        return { invalid: true, msg: `Input A[I_${aI}, J_${aJ}] is forbidden because mesh axis ${aI} is spent twice on A.` };
      }
      if (bJ !== 'None' && bJ === bK) {
        return { invalid: true, msg: `Input B[J_${bJ}, K_${bK}] is forbidden because mesh axis ${bJ} is spent twice on B.` };
      }

      const dAI = axisSize(aI, mesh);
      const dAJ = axisSize(aJ, mesh);
      const dBJ = axisSize(bJ, mesh);
      const dBK = axisSize(bK, mesh);

      const hasContractA = aJ !== 'None' && dAJ > 1;
      const hasContractB = bJ !== 'None' && dBJ > 1;

      let caseId = 1;
      let caseTitle = 'Case 1: No contracting sharding';
      let collective = 'None (zero ICI communication)';
      let outI = aI, outK = bK;
      let commBytes = 0;
      let commAxDim = 1;
      let commMult = 1;
      let flopsDiv = dAI * dBK;
      let note = 'Both operands already hold the full contracting axis J locally. Local dot products directly produce the sharded output.';

      if (hasContractA && hasContractB && aJ === bJ) {
        // Case 3: matching contracting sharding
        caseId = 3;
        caseTitle = 'Case 3: Both inputs sharded on contracting J';
        // Check if non-contracting conflict also exists (Case 3 + Case 4 combined)
        if (aI !== 'None' && aI === bK && dAI > 1) {
          const volA = (2 * I * J) / dAJ;
          const volB = (2 * J * Kv) / dBJ;
          const gatherA = volA <= volB;
          const agVol = gatherA ? volA : volB;
          const gatherTag = gatherA ? `AllGather_${aI}(A)` : `AllGather_${bK}(B)`;
          const outIComb = gatherA ? 'None' : aI;
          const outKComb = gatherA ? bK : 'None';
          const flopsDivComb = gatherA ? (dAJ * dBK) : (dAI * dAJ);
          const arVol = (2 * I * Kv) / dAI;
          const tAG = commTimeUs(agVol, dAI, hw, state.wrap);
          const tAR = commTimeUs(arVol, dAJ, hw, state.wrap);
          const tMathUs = (2 * I * J * Kv / flopsDivComb) / hw.bf16_flops * 1e6;
          return {
            invalid: false, caseId: 3, caseTitle: 'Case 3 + Case 4 combined',
            collective: `${gatherTag} + AllReduce_${aJ}(C)`,
            outI: outIComb, outK: outKComb, hw, mesh,
            tMathUs, tCommUs: tAG.totalUs + 2 * tAR.totalUs,
            tCommDetail: `AG ${fmtUs(tAG.totalUs)} + AR ${fmtUs(2 * tAR.totalUs)}`,
            commBytes: agVol + 2 * arVol,
            dAI, dAJ, dBJ, dBK,
            note: `Both contracting sharding (${aJ}) and a non-contracting collision (${aI}) are present. ${gatherTag} moves ${fmtBytes(agVol)} (vs ${fmtBytes(gatherA ? volB : volA)} for the other input) before local dot and AllReduce_${aJ}.`,
          };
        }
        collective = `AllReduce_${aJ}(C{U_${aJ}})`;
        commBytes = (2 * I * Kv) / (dAI * dBK);
        commAxDim = dAJ;
        commMult = 2;
        flopsDiv = dAI * dBK * dAJ;
        note = `Local dot produces partial sum C{U_${aJ}}. AllReduce_${aJ} sums across ${dAJ} chips (2× AllGather cost); ReduceScatter_${aJ} halves this if sharded output is accepted.`;
      } else if (hasContractA || hasContractB) {
        // Case 2: one input sharded on contracting J (or mismatched contracting axes)
        caseId = 2;
        caseTitle = 'Case 2: Contracting J sharded on one input (or mismatched)';
        if (hasContractA && !hasContractB) {
          // If aI == bK we also have Case 4 conflict; pick gathering A or note it
          const volA = (2 * I * J) / dAI;
          collective = `AllGather_${aJ}(A)`;
          commBytes = volA;
          commAxDim = dAJ;
          flopsDiv = dAI * dBK;
          if (aI !== 'None' && aI === bK && dAI > 1) {
            outI = 'None';
            collective = `AllGather_${aJ}(A) + AllGather_${aI}(A)`;
            commBytes = (2 * I * J);
            flopsDiv = dBK;
            note = `Gather contracting ${aJ} and resolve non-contracting ${aI} conflict on A before local multiply.`;
          } else {
            note = `AllGather_${aJ}(A) reassembles contracting J (slice volume ${fmtBytes(volA)}) before local dot.`;
          }
        } else if (!hasContractA && hasContractB) {
          const volB = (2 * J * Kv) / dBK;
          collective = `AllGather_${bJ}(B)`;
          commBytes = volB;
          commAxDim = dBJ;
          flopsDiv = dAI * dBK;
          if (aI !== 'None' && aI === bK && dAI > 1) {
            outK = 'None';
            collective = `AllGather_${bJ}(B) + AllGather_${bK}(B)`;
            commBytes = 2 * J * Kv;
            flopsDiv = dAI;
            note = `Gather contracting ${bJ} and resolve non-contracting ${bK} conflict on B before local multiply.`;
          } else {
            note = `AllGather_${bJ}(B) reassembles contracting J (slice volume ${fmtBytes(volB)}, standard FSDP pattern when ${bJ} = ${aI}).`;
          }
        } else {
          // Both sharded on DIFFERENT contracting axes (e.g. J_X on A, J_Y on B)
          const volA = (2 * I * J) / dAI;
          const volB = (2 * J * Kv) / dBK;
          if (volA <= volB) {
            collective = `AllGather_${aJ}(A) then AllGather_${bJ}(B)`;
            commBytes = volA + volB;
            commAxDim = Math.max(dAJ, dBJ);
          } else {
            collective = `AllGather_${bJ}(B) then AllGather_${aJ}(A)`;
            commBytes = volA + volB;
            commAxDim = Math.max(dAJ, dBJ);
          }
          flopsDiv = dAI * dBK;
          note = `Mismatched contracting axes (${aJ} vs ${bJ}) require gathering at least one contracting axis before local blocks align.`;
        }
      } else if (aI !== 'None' && aI === bK && dAI > 1) {
        // Case 4: non-contracting axis conflict
        caseId = 4;
        caseTitle = 'Case 4: Non-contracting axis conflict';
        const volA = 2 * I * J;
        const volB = 2 * J * Kv;
        if (volA <= volB) {
          collective = `AllGather_${aI}(A) -> C[I, K_${bK}]`;
          outI = 'None';
          commBytes = volA;
          flopsDiv = dBK;
          note = `C[I_${aI}, K_${bK}] is forbidden (only diagonal blocks exist). Gathering A moves ${fmtBytes(volA)} vs ${fmtBytes(volB)} for B.`;
        } else {
          collective = `AllGather_${bK}(B) -> C[I_${aI}, K]`;
          outK = 'None';
          commBytes = volB;
          flopsDiv = dAI;
          note = `C[I_${aI}, K_${bK}] is forbidden (only diagonal blocks exist). Gathering B moves ${fmtBytes(volB)} vs ${fmtBytes(volA)} for A.`;
        }
        commAxDim = dAI;
      }

      const tMathUs = (2 * I * J * Kv / Math.max(1, flopsDiv)) / hw.bf16_flops * 1e6;
      const tc = commTimeUs(commBytes, commAxDim, hw, state.wrap);
      const tCommUs = tc.totalUs * commMult;

      return {
        invalid: false, caseId, caseTitle, collective, outI, outK, hw, mesh,
        tMathUs, tCommUs, tCommDetail: `${fmtBytes(commBytes * commMult)} eff.`,
        commBytes: commBytes * commMult, note,
        dAI, dAJ, dBJ, dBK,
      };
    }

    function drawMiniGrid(x, y, w, h, rN, cN, col, title, sub, contractSide) {
      const gap = 3;
      const cw = (w - gap * (cN - 1)) / cN;
      const ch = (h - gap * (rN - 1)) / rN;
      let out = `<rect x="${x - 5}" y="${y - 5}" width="${w + 10}" height="${h + 10}" rx="6" fill="none" stroke="#303647" stroke-width="1.3"/>`;
      for (let r = 0; r < rN; r++) {
        for (let c = 0; c < cN; c++) {
          const bx = x + c * (cw + gap), by = y + r * (ch + gap);
          out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" rx="3" fill="${col}" fill-opacity="0.24" stroke="${col}" stroke-width="1.4"/>`;
        }
      }
      if (contractSide === 'right') {
        out += `<line x1="${x + w + 6}" y1="${y - 4}" x2="${x + w + 6}" y2="${y + h + 4}" stroke="#FC6255" stroke-width="3.2"/>`;
      } else if (contractSide === 'left') {
        out += `<line x1="${x - 6}" y1="${y - 4}" x2="${x - 6}" y2="${y + h + 4}" stroke="#FC6255" stroke-width="3.2"/>`;
      }
      out += `<text x="${x + w / 2}" y="${y - 14}" text-anchor="middle" style="fill:${col};font-size:13px;font-weight:600;font-family:var(--mono)">${title}</text>`;
      out += `<text x="${x + w / 2}" y="${y + h + 20}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--mono)">${sub}</text>`;
      return out;
    }

    function render() {
      const res = analyze();
      const W = 580, H = 248;

      if (res.invalid) {
        svg.innerHTML = `
          <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
          <rect x="28" y="64" width="${W - 56}" height="120" rx="8" fill="#FC6255" fill-opacity="0.12" stroke="#FC6255" stroke-width="2"/>
          <text x="${W / 2}" y="114" text-anchor="middle" style="fill:#FC6255;font-size:15px;font-weight:600;font-family:var(--sans)">Forbidden sharding</text>
          <text x="${W / 2}" y="144" text-anchor="middle" style="fill:#e2e6ef;font-size:12.5px;font-family:var(--sans)">${res.msg}</text>
        `;
        readout.innerHTML = `<p><b class="c-bad">Invalid sharding:</b> ${res.msg} Choose distinct mesh axes (or None) for the two dimensions of each input tensor.</p>`;
        return;
      }

      const mesh = res.mesh;
      const fmtTag = (dim, ax) => (ax === 'None' || axisSize(ax, mesh) === 1 ? dim : `${dim}_${ax}`);
      const aLbl = `A[${fmtTag('I', state.aI)}, ${fmtTag('J', state.aJ)}]`;
      const bLbl = `B[${fmtTag('J', state.bJ)}, ${fmtTag('K', state.bK)}]`;
      const cLbl = `C[${fmtTag('I', res.outI)}, ${fmtTag('K', res.outK)}]`;

      const rA = Math.min(4, res.dAI), cA = Math.min(4, res.dAJ);
      const rB = Math.min(4, res.dBJ), cB = Math.min(4, res.dBK);
      const rC = Math.min(4, axisSize(res.outI, mesh)), cC = Math.min(4, axisSize(res.outK, mesh));

      const compBound = res.tMathUs >= res.tCommUs;
      const barMax = Math.max(res.tMathUs, res.tCommUs, 1e-6);
      const wMath = Math.max(6, (res.tMathUs / barMax) * 190);
      const wComm = res.tCommUs > 0 ? Math.max(6, (res.tCommUs / barMax) * 190) : 0;

      const caseColors = { 1: '#83C167', 2: '#FF862F', 3: '#FFFF00', 4: '#FC6255' };
      const cCol = caseColors[res.caseId] || '#58C4DD';

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        <text x="16" y="22" style="fill:${cCol};font-size:13px;font-weight:600;font-family:var(--sans)">${res.caseTitle}</text>
        <text x="${W - 16}" y="22" text-anchor="end" style="fill:#9aa2b1;font-size:11.5px;font-family:var(--mono)">${res.hw.name} · ${mesh.label} · ${state.wrap ? 'torus ring' : 'no-wrap line'}</text>

        ${drawMiniGrid(26, 56, 118, 92, rA, cA, '#58C4DD', aLbl, `(${Math.round(state.I / res.dAI)}, ${Math.round(state.J / res.dAJ)})`, 'right')}
        <text x="166" y="108" text-anchor="middle" style="fill:#FC6255;font-size:20px;font-weight:600;font-family:var(--serif)">·</text>
        ${drawMiniGrid(188, 56, 118, 92, rB, cB, '#C55F73', bLbl, `(${Math.round(state.J / res.dBJ)}, ${Math.round(state.K / res.dBK)})`, 'left')}

        <line x1="320" y1="102" x2="416" y2="102" stroke="${res.tCommUs > 0 ? '#FF862F' : '#83C167'}" stroke-width="2.4"/>
        <polygon points="424,102 414,97 414,107" fill="${res.tCommUs > 0 ? '#FF862F' : '#83C167'}"/>
        <text x="370" y="92" text-anchor="middle" style="fill:${res.tCommUs > 0 ? '#FF862F' : '#83C167'};font-size:10.5px;font-weight:600;font-family:var(--mono)">${res.tCommUs > 0 ? res.collective.split(' ')[0] : '0 comms'}</text>

        ${drawMiniGrid(436, 56, 118, 92, rC, cC, '#83C167', cLbl, `(${Math.round(state.I / axisSize(res.outI, mesh))}, ${Math.round(state.K / axisSize(res.outK, mesh))})`, null)}

        <line x1="16" y1="184" x2="${W - 16}" y2="184" stroke="#1e2230" stroke-width="1"/>
        <text x="20" y="206" style="fill:#83C167;font-size:11.5px;font-weight:600;font-family:var(--mono)">T_math</text>
        <rect x="86" y="195" width="${wMath.toFixed(1)}" height="14" rx="3" fill="#83C167" fill-opacity="0.45" stroke="#83C167"/>
        <text x="${(92 + wMath).toFixed(1)}" y="206" style="fill:#e2e6ef;font-size:11px;font-family:var(--mono)">${fmtUs(res.tMathUs)}</text>

        <text x="20" y="230" style="fill:#FC6255;font-size:11.5px;font-weight:600;font-family:var(--mono)">T_comms</text>
        ${wComm > 0 ? `<rect x="86" y="219" width="${wComm.toFixed(1)}" height="14" rx="3" fill="#FC6255" fill-opacity="0.45" stroke="#FC6255"/>` : ''}
        <text x="${(92 + wComm).toFixed(1)}" y="230" style="fill:#e2e6ef;font-size:11px;font-family:var(--mono)">${res.tCommUs > 0 ? fmtUs(res.tCommUs) : '0.0 µs'}</text>

        <rect x="372" y="194" width="190" height="40" rx="6" fill="${compBound ? '#83C167' : '#FC6255'}" fill-opacity="0.14" stroke="${compBound ? '#83C167' : '#FC6255'}"/>
        <text x="467" y="211" text-anchor="middle" style="fill:${compBound ? '#83C167' : '#FC6255'};font-size:12px;font-weight:600;font-family:var(--sans)">${compBound ? 'Compute-bound' : 'ICI comms-bound'}</text>
        <text x="467" y="227" text-anchor="middle" style="fill:#cbd2e0;font-size:11px;font-family:var(--mono)">T_lower = ${fmtUs(Math.max(res.tMathUs, res.tCommUs))}</text>
      `;

      readout.innerHTML = `<p><b>Collective:</b> <code>${res.collective}</code>. <b>Math time:</b> <span class="c-n">${fmtUs(res.tMathUs)}</span>. <b>ICI comms time:</b> <span class="c-bad">${fmtUs(res.tCommUs)}</span> (${res.tCommDetail}). <b>Lower bound:</b> <b>${fmtUs(Math.max(res.tMathUs, res.tCommUs))}</b> (${compBound ? '<span class="c-n">compute-bound</span>' : '<span class="c-bad">communication-bound</span>'}). ${res.note}</p>`;
    }

    const presets = {
      case1: { aI: 'X', aJ: 'None', bJ: 'None', bK: 'Y' },
      case2: { aI: 'X', aJ: 'None', bJ: 'X', bK: 'Y' },
      case3: { aI: 'X', aJ: 'Y', bJ: 'Y', bK: 'None' },
      case4: { aI: 'X', aJ: 'None', bJ: 'None', bK: 'X' },
    };

    presetBtns.forEach(b => b.addEventListener('click', () => {
      Object.assign(state, presets[b.dataset.preset]);
      presetBtns.forEach(x => {
        const on = x === b;
        x.classList.toggle('on', on);
        x.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      sync(); render();
    }));
    chipBtns.forEach(b => b.addEventListener('click', () => {
      state.chip = b.dataset.chip;
      if (state.chip === 'tpu_v4p' || state.chip === 'tpu_v5p') state.wrap = state.meshKey !== '1x1';
      else state.wrap = state.meshKey === '16x16';
      sync(); render();
    }));
    meshBtns.forEach(b => b.addEventListener('click', () => {
      state.meshKey = b.dataset.mesh;
      if (state.chip === 'tpu_v4p' || state.chip === 'tpu_v5p') state.wrap = state.meshKey !== '1x1';
      else state.wrap = state.meshKey === '16x16';
      sync(); render();
    }));
    [selAI, selAJ, selBJ, selBK].forEach(sel => sel.addEventListener('change', () => {
      state.aI = selAI.value; state.aJ = selAJ.value;
      state.bJ = selBJ.value; state.bK = selBK.value;
      presetBtns.forEach(x => {
        x.classList.remove('on');
        x.setAttribute('aria-pressed', 'false');
      });
      render();
    }));
    chkWrap.addEventListener('change', () => { state.wrap = chkWrap.checked; render(); });
    slI.addEventListener('input', () => { state.I = iVals[+slI.value]; outI.textContent = String(state.I); render(); });
    slJ.addEventListener('input', () => { state.J = jVals[+slJ.value]; outJ.textContent = String(state.J); render(); });
    slK.addEventListener('input', () => { state.K = kVals[+slK.value]; outK.textContent = String(state.K); render(); });

    sync(); render();
  }

  // ==================================================================
  // Widget 2: Torus Collective Cost & Ring-Efficiency Explorer
  // ==================================================================
  function initCollectiveCalc() {
    const root = document.getElementById('w-collective-calc');
    if (!root) return;

    const dVals = [1, 2, 3, 4, 6, 8, 12, 16];
    const vVals = [256, 2048, 16384, 65536, 262144, 1048576, 4194304, 16777216, 33554432, 134217728];

    const state = {
      op: 'all_gather',
      chip: 'tpu_v5e',
      axes: 1,
      D: 4,
      V: 33554432,
      wrap: true,
    };

    const opBtns = root.querySelectorAll('[data-op]');
    const chipBtns = root.querySelectorAll('[data-chip]');
    const axBtns = root.querySelectorAll('[data-axes]');
    const slD = root.querySelector('#w-cc-d');
    const outD = root.querySelector('#w-cc-d-out');
    const slV = root.querySelector('#w-cc-v');
    const outV = root.querySelector('#w-cc-v-out');
    const chkWrap = root.querySelector('#w-cc-wrap');
    const svg = root.querySelector('#w-cc-svg');
    const readout = root.querySelector('#w-cc-readout');

    function sync() {
      const hw = D.hardware[state.chip];
      const maxAx = hw.topology === '3D' ? 3 : 2;
      if (state.axes > maxAx) state.axes = maxAx;
      slD.min = 0; slD.max = dVals.length - 1; slD.value = Math.max(0, dVals.indexOf(state.D));
      outD.textContent = String(state.D);
      slV.min = 0; slV.max = vVals.length - 1; slV.value = Math.max(0, vVals.indexOf(state.V));
      outV.textContent = fmtBytes(state.V);
      chkWrap.checked = state.wrap;
      opBtns.forEach(b => {
        const on = b.dataset.op === state.op;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      chipBtns.forEach(b => {
        const on = b.dataset.chip === state.chip;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      axBtns.forEach(b => {
        const ax = +b.dataset.axes;
        const on = ax === state.axes;
        b.disabled = ax > maxAx;
        b.classList.toggle('on', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
    }

    function evalCollective(op, V, Dv, nAx, hw, wrap) {
      if (Dv <= 1) {
        return { asymUs: 0, exactUs: 0, latUs: 0, totalUs: 0, totalExactUs: 0, hops: 0 };
      }
      const mult = op === 'all_reduce' ? 2.0 : (op === 'all_to_all' ? 0.25 : 1.0);
      const tHop = hw.t_hop_us;
      // AllGather, ReduceScatter and AllReduce gain a factor nAx from extra axes. An AllToAll over all D^nAx chips
      // moves each block D/4 hops per axis over D^nAx times as many links, so its divisor is D^(nAx - 1).
      const bwEff = hw.ici_bidi * (op === 'all_to_all' ? Math.pow(Dv, nAx - 1) : nAx);
      const phaseMult = op === 'all_reduce' ? 2 : 1;

      // Wraparound bidirectional torus ring: integer max hop distance is floor(D / 2) per axis.
      const ringHops = phaseMult * nAx * Math.floor(Dv / 2);
      const asymRingUs = (mult * V / bwEff) * 1e6;
      const latRingUs = ringHops * tHop;

      // Exact discrete ring factor on D devices
      let exactFactor = (Dv - 1) / Dv;
      if (op === 'all_to_all') {
        exactFactor = Dv % 2 === 0 ? 1.0 : (Dv * Dv - 1) / (Dv * Dv);
      }

      if (wrap) {
        const exactUs = asymRingUs * exactFactor;
        return {
          asymUs: asymRingUs,
          exactUs,
          latUs: latRingUs,
          totalUs: Math.max(asymRingUs, latRingUs),
          totalExactUs: Math.max(exactUs, latRingUs),
          hops: ringHops,
        };
      }
      // Non-wraparound open line: integer max hop distance is (D - 1) per axis.
      // Open-line AllGather/RS/AR edge load is (D-1)/D on W_1way = 2*(D-1)/D over W_bidi.
      // Open-line AllToAll bisection cut is floor(D/2)*ceil(D/2)/D^2 on W_1way = 0.5*V/W_bidi (even D)
      // or 0.5*((D^2-1)/D^2)*V/W_bidi (odd D).
      const lineHops = phaseMult * nAx * (Dv - 1);
      let bwNoWrapUs;
      if (op === 'all_to_all') {
        const cutFrac = (Math.floor(Dv / 2) * Math.ceil(Dv / 2)) / (Dv * Dv);
        bwNoWrapUs = ((2.0 * cutFrac * V) / bwEff) * 1e6;
      } else {
        const noWrapMult = 2.0 * ((Dv - 1) / Dv);
        bwNoWrapUs = (mult * noWrapMult * V / bwEff) * 1e6;
      }
      const latNoWrapUs = lineHops * tHop;
      return {
        asymUs: bwNoWrapUs,
        exactUs: bwNoWrapUs,
        latUs: latNoWrapUs,
        totalUs: Math.max(bwNoWrapUs, latNoWrapUs),
        totalExactUs: Math.max(bwNoWrapUs, latNoWrapUs),
        hops: lineHops,
      };
    }

    function render() {
      const hw = D.hardware[state.chip];
      const cur = evalCollective(state.op, state.V, state.D, state.axes, hw, state.wrap);
      const refWrap = evalCollective(state.op, state.V, state.D, state.axes, hw, true);

      const W = 580, H = 256;
      // Left plot: log-log T_comms vs V
      const p1 = { l: 54, r: 16, t: 30, b: 38, w: 286, h: 188 };
      const vMin = 256, vMax = 2.5e8, tMin = 0.5, tMax = 5e4;
      const X1 = v => p1.l + ((Math.log10(v) - Math.log10(vMin)) / (Math.log10(vMax) - Math.log10(vMin))) * p1.w;
      const Y1 = t => p1.t + p1.h - ((Math.log10(Math.max(tMin, Math.min(tMax, t))) - Math.log10(tMin)) / (Math.log10(tMax) - Math.log10(tMin))) * p1.h;

      const ptsCur = [], ptsWrap = [];
      for (let i = 0; i <= 48; i++) {
        const vv = Math.pow(10, Math.log10(vMin) + (i / 48) * (Math.log10(vMax) - Math.log10(vMin)));
        const r1 = evalCollective(state.op, vv, state.D, state.axes, hw, state.wrap);
        const r2 = evalCollective(state.op, vv, state.D, state.axes, hw, true);
        ptsCur.push(`${X1(vv).toFixed(1)},${Y1(Math.max(tMin, r1.totalUs)).toFixed(1)}`);
        ptsWrap.push(`${X1(vv).toFixed(1)},${Y1(Math.max(tMin, r2.totalUs)).toFixed(1)}`);
      }

      // Right plot: Exact AllGather / AllToAll speedup ratio vs ring size D
      const p2 = { l: 388, t: 30, w: 174, h: 188 };
      const X2 = d => p2.l + ((Math.log2(d) - 1) / (Math.log2(32) - 1)) * p2.w;
      const Y2 = r => p2.t + p2.h - (r / 4.4) * p2.h;

      const bidiLine = D.ring_scaling.filter(r => r.D >= 2).map(r => `${X2(r.D).toFixed(1)},${Y2(r.ratio_bidi_ag_over_a2a).toFixed(1)}`).join(' ');
      const uniLine = D.ring_scaling.filter(r => r.D >= 2).map(r => `${X2(r.D).toFixed(1)},${Y2(r.ratio_uni_ag_over_a2a).toFixed(1)}`).join(' ');

      const curRatio = state.D >= 2
        ? (state.D % 2 === 0 ? 4 * (state.D - 1) / state.D : 4 * state.D / (state.D + 1))
        : 1.0;

      const opLabels = {
        all_gather: 'AllGather', reduce_scatter: 'ReduceScatter',
        all_reduce: 'AllReduce', all_to_all: 'AllToAll',
      };
      const isLat = state.D > 1 && cur.latUs >= cur.asymUs;

      svg.innerHTML = `
        <rect x="0" y="0" width="${W}" height="${H}" fill="#0b0d12" rx="6"/>
        <text x="${p1.l + p1.w / 2}" y="18" text-anchor="middle" style="fill:#e2e6ef;font-size:12px;font-weight:600;font-family:var(--sans)">${opLabels[state.op]} time vs volume V (${hw.name})</text>
        ${[1, 10, 100, 1000, 10000].map(t => {
          const yy = Y1(t);
          return `<line x1="${p1.l}" y1="${yy.toFixed(1)}" x2="${p1.l + p1.w}" y2="${yy.toFixed(1)}" stroke="#1b1f2c"/>
                  <text x="${p1.l - 6}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" style="fill:#8b93a6;font-size:10px;font-family:var(--mono)">${t >= 1000 ? `${t / 1000}ms` : `${t}µs`}</text>`;
        }).join('')}
        ${[1e3, 1e5, 1e7].map(v => {
          const xx = X1(v);
          return `<line x1="${xx.toFixed(1)}" y1="${p1.t}" x2="${xx.toFixed(1)}" y2="${p1.t + p1.h}" stroke="#171b26"/>
                  <text x="${xx.toFixed(1)}" y="${p1.t + p1.h + 14}" text-anchor="middle" style="fill:#8b93a6;font-size:10px;font-family:var(--mono)">${fmtBytes(v)}</text>`;
        }).join('')}
        <line x1="${p1.l}" y1="${p1.t + p1.h}" x2="${p1.l + p1.w}" y2="${p1.t + p1.h}" stroke="#6c7486"/>
        <line x1="${p1.l}" y1="${p1.t}" x2="${p1.l}" y2="${p1.t + p1.h}" stroke="#6c7486"/>
        ${!state.wrap && state.D > 1 ? `<polyline points="${ptsWrap.join(' ')}" fill="none" stroke="#58C4DD" stroke-width="1.6" stroke-dasharray="4 3"/>` : ''}
        ${state.D > 1 ? `<polyline points="${ptsCur.join(' ')}" fill="none" stroke="${state.wrap ? '#FF862F' : '#FC6255'}" stroke-width="2.5"/>` : ''}
        ${state.D > 1 ? `
          <circle cx="${X1(state.V).toFixed(1)}" cy="${Y1(Math.max(tMin, cur.totalUs)).toFixed(1)}" r="5.5" fill="#FFFF00" stroke="#0b0d12" stroke-width="1.8"/>
          <text x="${(X1(state.V) > p1.l + 185 ? X1(state.V) - 8 : X1(state.V) + 8).toFixed(1)}" y="${(Y1(Math.max(tMin, cur.totalUs)) - 9).toFixed(1)}" text-anchor="${X1(state.V) > p1.l + 185 ? 'end' : 'start'}" style="fill:#FFFF00;font-size:11px;font-weight:600;font-family:var(--mono)">${fmtUs(cur.totalUs)}</text>
        ` : `<text x="${p1.l + p1.w / 2}" y="${p1.t + p1.h / 2}" text-anchor="middle" style="fill:#83C167;font-size:12px;font-family:var(--sans)">D = 1: zero communication</text>`}
        <text x="${p1.l + p1.w / 2}" y="${H - 6}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--sans)">Total tensor volume V (log scale)</text>

        <text x="${p2.l + p2.w / 2}" y="18" text-anchor="middle" style="fill:#e2e6ef;font-size:12px;font-weight:600;font-family:var(--sans)">AG / AllToAll ratio vs D</text>
        ${[1, 2, 3, 4].map(r => {
          const yy = Y2(r);
          return `<line x1="${p2.l}" y1="${yy.toFixed(1)}" x2="${p2.l + p2.w}" y2="${yy.toFixed(1)}" stroke="#1b1f2c"/>
                  <text x="${p2.l - 6}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" style="fill:#8b93a6;font-size:10px;font-family:var(--mono)">${r}×</text>`;
        }).join('')}
        ${[2, 4, 8, 16, 32].map(d => {
          const xx = X2(d);
          return `<text x="${xx.toFixed(1)}" y="${p2.t + p2.h + 14}" text-anchor="middle" style="fill:#8b93a6;font-size:10px;font-family:var(--mono)">${d}</text>`;
        }).join('')}
        <line x1="${p2.l}" y1="${p2.t + p2.h}" x2="${p2.l + p2.w}" y2="${p2.t + p2.h}" stroke="#6c7486"/>
        <line x1="${p2.l}" y1="${p2.t}" x2="${p2.l}" y2="${p2.t + p2.h}" stroke="#6c7486"/>
        <line x1="${p2.l}" y1="${Y2(4).toFixed(1)}" x2="${p2.l + p2.w}" y2="${Y2(4).toFixed(1)}" stroke="#83C167" stroke-dasharray="3 3" stroke-width="1"/>
        <polyline points="${uniLine}" fill="none" stroke="#F0AC5F" stroke-width="2"/>
        <polyline points="${bidiLine}" fill="none" stroke="#83C167" stroke-width="2.5"/>
        <text x="${p2.l + p2.w - 2}" y="${(Y2(2) - 6).toFixed(1)}" text-anchor="end" style="fill:#F0AC5F;font-size:10px;font-family:var(--sans)">uni: 2×</text>
        <text x="${p2.l + p2.w - 2}" y="${(Y2(3.75) + 12).toFixed(1)}" text-anchor="end" style="fill:#83C167;font-size:10px;font-family:var(--sans)">bidi: →4×</text>
        ${state.D >= 2 ? `<circle cx="${X2(state.D).toFixed(1)}" cy="${Y2(curRatio).toFixed(1)}" r="5" fill="#FFFF00" stroke="#0b0d12" stroke-width="1.6"/>` : ''}
        <text x="${p2.l + p2.w / 2}" y="${H - 6}" text-anchor="middle" style="fill:#9aa2b1;font-size:11px;font-family:var(--sans)">Ring axis size D</text>
      `;

      if (state.D === 1) {
        readout.innerHTML = `<p><b>Boundary case D = 1:</b> With only one chip on the collective axis, every collective is a local no-op (<b>0.0 µs</b>, 0 hops).</p>`;
        return;
      }

      const wrapNote = !state.wrap
        ? ` Without wraparound, bandwidth time is ${(cur.asymUs / Math.max(1e-9, refWrap.asymUs)).toFixed(2)}× slower than a full torus ring (${fmtUs(refWrap.totalUs)}).`
        : ` Exact finite-ring factor gives ${fmtUs(cur.totalExactUs)} (asymptotic formula: ${fmtUs(cur.totalUs)}).`;

      const shardBytes = state.V / Math.pow(state.D, state.axes);
      const hopLbl = `${cur.hops} ${cur.hops === 1 ? 'hop' : 'hops'}`;
      readout.innerHTML = `<p><b>${opLabels[state.op]}</b> on ${hw.name} (${state.axes} active ${state.axes === 1 ? 'axis' : 'axes'}, D = ${state.D}, ${state.wrap ? 'wraparound ring' : 'no-wraparound line'}): shard size ${fmtBytes(shardBytes)}, <b>${hopLbl}</b>, latency floor <span class="c-r">${fmtUs(cur.latUs)}</span>, bandwidth time <span class="c-h">${fmtUs(cur.asymUs)}</span>, predicted total <b>${fmtUs(cur.totalUs)}</b> (${isLat ? '<span class="c-bad">latency-bound</span>' : '<span class="c-n">bandwidth-bound</span>'}).${wrapNote} On one axis at D = ${state.D}, bidirectional AllToAll moves <b>${fx(curRatio, 2)}×</b> fewer bytes per link than AllGather.</p>`;
    }

    opBtns.forEach(b => b.addEventListener('click', () => { state.op = b.dataset.op; sync(); render(); }));
    chipBtns.forEach(b => b.addEventListener('click', () => { state.chip = b.dataset.chip; sync(); render(); }));
    axBtns.forEach(b => b.addEventListener('click', () => { state.axes = +b.dataset.axes; sync(); render(); }));
    slD.addEventListener('input', () => { state.D = dVals[+slD.value]; outD.textContent = String(state.D); render(); });
    slV.addEventListener('input', () => { state.V = vVals[+slV.value]; outV.textContent = fmtBytes(state.V); render(); });
    chkWrap.addEventListener('change', () => { state.wrap = chkWrap.checked; render(); });

    sync(); render();
  }

  initMatmulLab();
  initCollectiveCalc();
})();
