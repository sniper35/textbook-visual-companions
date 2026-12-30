/* Interactive SVG widgets for Austin et al., How to Scale Your Model, Chapter 4.
 * Reads verified architecture and Flash Attention data from window.CH04 (assets/ch04-data.js).
 */
(function () {
  'use strict';
  const D = window.CH04;
  if (!D) return;

  const fmtNum = v => {
    if (v >= 1e15) return `${(v / 1e15).toFixed(2)} P`;
    if (v >= 1e12) return `${(v / 1e12).toFixed(2)} T`;
    if (v >= 1e9) return `${(v / 1e9).toFixed(2)} B`;
    if (v >= 1e6) return `${(v / 1e6).toFixed(2)} M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(1)} K`;
    return String(Math.round(v));
  };

  const fmtBytes = b => {
    if (b >= 1e12) return `${(b / 1e12).toFixed(2)} TB`;
    if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
    if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
    if (b >= 1e3) return `${(b / 1e3).toFixed(1)} kB`;
    return `${Math.round(b)} B`;
  };

  const fmtBinaryBytes = b => {
    if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GiB`;
    if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MiB`;
    if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB`;
    return `${Math.round(b)} B`;
  };

  // =========================================================================
  // Widget 1: Transformer FLOPs, Parameters, and Memory Accounting Explorer
  // =========================================================================
  function initTransformerExplorer() {
    const root = document.getElementById('w-transformer-calc');
    if (!root) return;

    const presets = {
      llama3_8b: { L: 32, D: 4096, F: 14336, N: 32, K: 8, H: 128, V: 128256, T: 8192, E: 1, k: 1, gated: true, tied: false, kvInt8: false },
      llama3_70b: { L: 80, D: 8192, F: 28672, N: 64, K: 8, H: 128, V: 128256, T: 8192, E: 1, k: 1, gated: true, tied: false, kvInt8: false },
      gemma2_27b: { L: 46, D: 4608, F: 36864, N: 32, K: 16, H: 128, V: 256000, T: 8192, E: 1, k: 1, gated: true, tied: true, kvInt8: false },
      mixtral_8x7b: { L: 32, D: 4096, F: 14336, N: 32, K: 8, H: 128, V: 32000, T: 8192, E: 8, k: 2, gated: true, tied: false, kvInt8: false },
      mqa_long: { L: 64, D: 4096, F: 16384, N: 32, K: 1, H: 128, V: 32000, T: 65536, E: 1, k: 1, gated: true, tied: false, kvInt8: true },
    };

    const state = Object.assign({ preset: 'llama3_70b' }, presets.llama3_70b);

    const presetBtns = root.querySelectorAll('[data-preset]');
    const selL = root.querySelector('#w-tf-L');
    const selD = root.querySelector('#w-tf-D');
    const selF = root.querySelector('#w-tf-F');
    const selN = root.querySelector('#w-tf-N');
    const selK = root.querySelector('#w-tf-K');
    const selT = root.querySelector('#w-tf-T');
    const selE = root.querySelector('#w-tf-E');
    const selk = root.querySelector('#w-tf-k');
    const chkGated = root.querySelector('#w-tf-gated');
    const chkKvInt8 = root.querySelector('#w-tf-kvint8');
    const svg = root.querySelector('#w-tf-svg');
    const readout = root.querySelector('#w-tf-readout');

    function sync() {
      // Guard boundary conditions: K <= N, k <= E, T >= 1, K >= 1, E >= 1
      // Preserve explicit preset H (e.g. Gemma-2-27B has D=4608, N=32, H=128 with N*H != D)
      state.K = Math.max(1, Math.min(state.N, state.K));
      state.k = Math.max(1, Math.min(state.E, state.k));
      state.T = Math.max(1, state.T);

      selL.value = String(state.L);
      selD.value = String(state.D);
      selF.value = String(state.F);
      selN.value = String(state.N);
      selK.value = String(state.K);
      selT.value = String(state.T);
      selE.value = String(state.E);
      selk.value = String(state.k);
      chkGated.checked = state.gated;
      chkKvInt8.checked = state.kvInt8;
      presetBtns.forEach(b => b.classList.toggle('on', b.dataset.preset === state.preset));
    }

    function compute() {
      const { L, D: dim, F, N, K, H, V, T, E, k, gated, tied, kvInt8 } = state;
      const mlpMats = gated ? 3 : 2;
      const mlpTotalLayer = E * mlpMats * dim * F;
      const mlpActiveLayer = k * mlpMats * dim * F;
      const routerLayer = E > 1 ? dim * E : 0;
      const attnLayer = 2 * dim * H * (N + K);
      const normLayer = 2 * dim;
      const vocabParams = (tied ? 1 : 2) * dim * V;

      const mlpTotal = L * (mlpTotalLayer + routerLayer);
      const attnTotal = L * attnLayer;
      const otherTotal = vocabParams + L * normLayer + dim;
      const totalParams = mlpTotal + attnTotal + otherTotal;
      const activeParams = L * (mlpActiveLayer + routerLayer + attnLayer + normLayer) + dim + vocabParams;

      // Training FLOPs per sequence (B = 1, length T)
      const mlpFlops = 6 * T * L * (mlpActiveLayer + routerLayer);
      const qkvoFlops = 6 * T * L * attnLayer;
      const attnDpFlops = 12 * L * T * T * N * H;
      const unembedFlops = 6 * T * dim * V;
      const totalFlops = mlpFlops + qkvoFlops + attnDpFlops + unembedFlops;
      const activeNonEmb = activeParams - (tied ? 0 : dim * V);
      const rule6nt = 6 * T * activeNonEmb;

      const attnToMatmul = attnDpFlops / (mlpFlops + qkvoFlops);
      const tCrossExact = (mlpActiveLayer + routerLayer + attnLayer) / (2 * N * H);

      const kvElemBytes = kvInt8 ? 1 : 2;
      const kvBytesPerTok = 2 * L * K * H * kvElemBytes;
      const kvBytesSeq = kvBytesPerTok * T;
      const G = N / K;

      return {
        totalParams, activeParams, activeNonEmb, mlpTotal, attnTotal, otherTotal,
        mlpFlops, qkvoFlops, attnDpFlops, unembedFlops, totalFlops, rule6nt,
        attnToMatmul, tCrossExact, kvBytesPerTok, kvBytesSeq, G, H,
      };
    }

    function render() {
      sync();
      const r = compute();
      const { D: dim, T, E, k, K, N, kvInt8 } = state;

      // Build SVG (860 x 315): left stacked bars (x 20..415), right log-log crossover curve (x 445..840)
      const pMlp = (r.mlpTotal / r.totalParams) * 100;
      const pAttn = (r.attnTotal / r.totalParams) * 100;
      const pOth = (r.otherTotal / r.totalParams) * 100;

      const fMlp = (r.mlpFlops / r.totalFlops) * 100;
      const fQkvo = (r.qkvoFlops / r.totalFlops) * 100;
      const fAttn = (r.attnDpFlops / r.totalFlops) * 100;
      const fUnem = (r.unembedFlops / r.totalFlops) * 100;

      const bw = 370, x0 = 24;
      const barSeg = (x, y, w, h, fill, label, shortLabel) => {
        const shown = w >= 68 ? label : (w >= 34 && shortLabel ? shortLabel : '');
        const txt = shown ? `<text x="${x + w / 2}" y="${y + h / 2 + 4}" fill="#ffffff" font-size="11" font-weight="600" text-anchor="middle">${shown}</text>` : '';
        return `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(1, w).toFixed(1)}" height="${h}" rx="3" fill="${fill}" fill-opacity="0.82" stroke="${fill}" stroke-width="1"/>${txt}`;
      };

      const wPM = (pMlp / 100) * bw;
      const wPA = (pAttn / 100) * bw;
      const wPO = Math.max(0, bw - wPM - wPA);

      const wFM = (fMlp / 100) * bw;
      const wFQ = (fQkvo / 100) * bw;
      const wFA = (fAttn / 100) * bw;
      const wFU = Math.max(0, bw - wFM - wFQ - wFA);

      // Right plot: log-log Attention / Matmul FLOPs vs T in [1, 131072] (floor 1e-5 avoids kink at T=1)
      const px = 496, py = 46, pw = 336, ph = 206;
      const logMinX = Math.log10(1), logMaxX = Math.log10(131072);
      const logMinY = Math.log10(1e-5), logMaxY = Math.log10(10);
      const X = v => px + ((Math.log10(Math.max(1, v)) - logMinX) / (logMaxX - logMinX)) * pw;
      const Y = v => py + ph - ((Math.log10(Math.min(10, Math.max(1e-5, v))) - logMinY) / (logMaxY - logMinY)) * ph;

      const curvePts = [1, 4, 16, 64, 256, 1024, 4096, 8192, 16384, 32768, 65536, 131072]
        .map(tv => `${X(tv).toFixed(1)},${Y(tv / r.tCrossExact).toFixed(1)}`).join(' ');

      const xTicks = [1, 64, 1024, 8192, 65536];
      const yTicks = [1e-5, 1e-3, 1e-1, 1, 10];
      const fmtYTick = v => (v >= 1 ? `${v}×` : v === 0.1 ? '0.1' : v === 1e-3 ? '10⁻³' : '10⁻⁵');
      const gridSvg = [
        ...yTicks.map(v => `<line x1="${px}" y1="${Y(v).toFixed(1)}" x2="${px + pw}" y2="${Y(v).toFixed(1)}" stroke="#202534" stroke-width="1"/><text x="${px - 8}" y="${(Y(v) + 4).toFixed(1)}" fill="#8d96ad" font-size="11" text-anchor="end">${fmtYTick(v)}</text>`),
        ...xTicks.map(v => `<line x1="${X(v).toFixed(1)}" y1="${py}" x2="${X(v).toFixed(1)}" y2="${py + ph}" stroke="#1b202d" stroke-width="1"/><text x="${X(v).toFixed(1)}" y="${py + ph + 16}" fill="#8d96ad" font-size="11" text-anchor="middle">${v >= 1024 ? (v / 1024) + 'k' : v}</text>`),
      ].join('');

      const xCross = Math.min(px + pw, Math.max(px, X(r.tCrossExact)));
      const yParity = Y(1);
      const curX = X(T);
      const curY = Y(r.attnToMatmul);

      svg.innerHTML = `
        <rect x="8" y="8" width="406" height="296" rx="10" fill="#10131b" stroke="#252c3d" stroke-width="1.2"/>
        <text x="211" y="30" fill="#e6eaf2" font-size="13.5" font-weight="600" text-anchor="middle">Parameter &amp; Training FLOPs Composition</text>

        <text x="${x0}" y="60" fill="#c5ccdc" font-size="12" font-weight="600">Total Parameters: ${fmtNum(r.totalParams)} (${fmtNum(r.activeParams)} active)</text>
        ${barSeg(x0, 70, wPM, 34, '#b88aff', `MLP ${pMlp.toFixed(0)}%`, `${pMlp.toFixed(0)}%`)}
        ${barSeg(x0 + wPM, 70, wPA, 34, '#58c4dd', `Attn ${pAttn.toFixed(0)}%`, `${pAttn.toFixed(0)}%`)}
        ${barSeg(x0 + wPM + wPA, 70, wPO, 34, '#f0c44d', `Voc ${pOth.toFixed(0)}%`, `${pOth.toFixed(0)}%`)}

        <text x="${x0}" y="138" fill="#c5ccdc" font-size="12" font-weight="600">Training FLOPs / seq (T = ${T.toLocaleString()}): ${fmtNum(r.totalFlops)}FLOPs</text>
        ${barSeg(x0, 148, wFM, 34, '#b88aff', `MLP ${fMlp.toFixed(0)}%`, `${fMlp.toFixed(0)}%`)}
        ${barSeg(x0 + wFM, 148, wFQ, 34, '#58c4dd', `QKVO ${fQkvo.toFixed(0)}%`, `${fQkvo.toFixed(0)}%`)}
        ${barSeg(x0 + wFM + wFQ, 148, wFA, 34, '#fc6255', `Attn ${fAttn.toFixed(0)}%`, `${fAttn.toFixed(0)}%`)}
        ${barSeg(x0 + wFM + wFQ + wFA, 148, wFU, 34, '#f0c44d', `Unem`, `${fUnem.toFixed(0)}%`)}

        <g font-size="11.5" fill="#b4bdd0">
          <rect x="24" y="204" width="12" height="12" rx="2" fill="#b88aff"/><text x="42" y="214">MLP (${pMlp.toFixed(1)}% params, ${fMlp.toFixed(1)}% FLOPs)</text>
          <rect x="24" y="226" width="12" height="12" rx="2" fill="#58c4dd"/><text x="42" y="236">QKVO (${pAttn.toFixed(1)}% params, ${fQkvo.toFixed(1)}% FLOPs)</text>
          <rect x="24" y="248" width="12" height="12" rx="2" fill="#fc6255"/><text x="42" y="258">Dot-product Attn (0 params, ${fAttn.toFixed(1)}% FLOPs)</text>
          <rect x="24" y="270" width="12" height="12" rx="2" fill="#f0c44d"/><text x="42" y="280">Vocab &amp; Norm (${pOth.toFixed(1)}% params, ${fUnem.toFixed(1)}% FLOPs)</text>
        </g>

        <rect x="428" y="8" width="424" height="296" rx="10" fill="#10131b" stroke="#252c3d" stroke-width="1.2"/>
        <text x="640" y="30" fill="#e6eaf2" font-size="13.5" font-weight="600" text-anchor="middle">Attention / Matmul FLOPs Ratio vs Context T</text>
        ${gridSvg}
        <line x1="${px}" y1="${py + ph}" x2="${px + pw}" y2="${py + ph}" stroke="#5b647a" stroke-width="1.2"/>
        <line x1="${px}" y1="${py}" x2="${px}" y2="${py + ph}" stroke="#5b647a" stroke-width="1.2"/>
        <line x1="${px}" y1="${yParity.toFixed(1)}" x2="${px + pw}" y2="${yParity.toFixed(1)}" stroke="#f0c44d" stroke-width="1.4" stroke-dasharray="5,4"/>
        <text x="${px + 8}" y="${(yParity - 7).toFixed(1)}" fill="#f0c44d" font-size="11" font-weight="600">1.0× parity (T = ${Math.round(r.tCrossExact).toLocaleString()})</text>
        <line x1="${xCross.toFixed(1)}" y1="${yParity.toFixed(1)}" x2="${xCross.toFixed(1)}" y2="${py + ph}" stroke="#f0c44d" stroke-width="1.2" stroke-dasharray="3,3"/>
        <polyline points="${curvePts}" fill="none" stroke="#83c167" stroke-width="2.6"/>
        <circle cx="${curX.toFixed(1)}" cy="${curY.toFixed(1)}" r="6" fill="#ffff00" stroke="#0d0f14" stroke-width="1.6"/>
        <text x="${Math.min(px + pw - 8, curX + 10).toFixed(1)}" y="${Math.max(py + 16, curY - 10).toFixed(1)}" fill="#ffff00" font-size="11.5" font-weight="600" text-anchor="${curX > px + pw - 95 ? 'end' : 'start'}">T=${T >= 1024 ? (T / 1024) + 'k' : T}: ${(r.attnToMatmul * 100).toFixed(1)}%</text>
        <text x="${px + pw / 2}" y="${py + ph + 36}" fill="#b4bdd0" font-size="11.5" text-anchor="middle">Context length T (tokens, log scale)</text>
      `;

      const modeLabel = K === 1 ? 'MQA (K=1)' : (K === N ? 'MHA (K=N)' : `GQA (G=${r.G.toFixed(0)})`);
      const moeNote = E > 1 ? `MoE (${k} of ${E} experts active, ${(r.totalParams / r.activeParams).toFixed(2)}× capacity multiplier)` : 'Dense MLP (E=1)';
      const headNote = N * r.H !== dim ? ` (<i>N</i>&middot;<i>H</i> = ${(N * r.H).toLocaleString()} &ne; <i>D</i>)` : '';
      readout.innerHTML =
        `<p><b>Architecture:</b> ${moeNote}, ${modeLabel}, head dim <i>H</i> = ${r.H}${headNote}. Total weights: <b>${fmtNum(r.totalParams)}</b> (${fmtBytes(r.totalParams * 2)} in bf16); active weights per token: <b>${fmtNum(r.activeParams)}</b> (${fmtNum(r.activeNonEmb)} non-embedding matmul weights).</p>` +
        `<p><b>Training FLOPs at <i>T</i> = ${T.toLocaleString()}:</b> Exact = <b>${fmtNum(r.totalFlops)}FLOPs/seq</b> vs 6<i>N</i><sub>non-emb</sub><i>T</i> rule (excluding input embedding lookup) = <b>${fmtNum(r.rule6nt)}FLOPs/seq</b>. Dot-product attention is <b>${(r.attnToMatmul * 100).toFixed(2)}%</b> of per-layer matmul FLOPs; exact parity occurs at <b><i>T</i> = ${Math.round(r.tCrossExact).toLocaleString()}</b> (canonical 8<i>D</i> = ${(8 * dim).toLocaleString()}).</p>` +
        `<p><b>KV cache (${kvInt8 ? 'int8' : 'bf16'}):</b> <b>${fmtBinaryBytes(r.kvBytesPerTok)}/token</b>, totalling <b>${fmtBinaryBytes(r.kvBytesSeq)}</b> per sequence of length ${T.toLocaleString()}.</p>`;
    }

    presetBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.preset;
        if (presets[key]) {
          Object.assign(state, presets[key], { preset: key });
          render();
        }
      });
    });

    const onCustom = (fn) => () => { state.preset = 'custom'; fn(); render(); };
    selL.addEventListener('change', onCustom(() => { state.L = Number(selL.value); }));
    selD.addEventListener('change', onCustom(() => {
      state.D = Number(selD.value);
      state.H = Math.max(64, Math.round(state.D / state.N));
    }));
    selF.addEventListener('change', onCustom(() => { state.F = Number(selF.value); }));
    selN.addEventListener('change', onCustom(() => {
      state.N = Number(selN.value);
      state.H = Math.max(64, Math.round(state.D / state.N));
    }));
    selK.addEventListener('change', onCustom(() => { state.K = Number(selK.value); }));
    selT.addEventListener('change', onCustom(() => { state.T = Number(selT.value); }));
    selE.addEventListener('change', onCustom(() => { state.E = Number(selE.value); }));
    selk.addEventListener('change', onCustom(() => { state.k = Number(selk.value); }));
    chkGated.addEventListener('change', onCustom(() => { state.gated = chkGated.checked; }));
    chkKvInt8.addEventListener('change', onCustom(() => { state.kvInt8 = chkKvInt8.checked; }));

    render();
  }

  // =========================================================================
  // Widget 2: Flash Attention Online-Softmax Tiling & HBM I/O Calculator
  // =========================================================================
  function initFlashCalculator() {
    const root = document.getElementById('w-flash-calc');
    if (!root) return;

    const presets = {
      gpu_sram: { N: 8192, d: 128, M_kb: 256, causal: false, ver: 'fa2' },
      tpu_vmem: { N: 8192, d: 128, M_kb: 16384, causal: false, ver: 'fa2' },
      long_ctx: { N: 32768, d: 128, M_kb: 16384, causal: true, ver: 'fa2' },
      non_div: { N: 1000, d: 64, M_kb: 128, causal: true, ver: 'fa1' },
    };

    const state = Object.assign({ preset: 'tpu_vmem' }, presets.tpu_vmem);

    const presetBtns = root.querySelectorAll('[data-preset]');
    const verBtns = root.querySelectorAll('[data-ver]');
    const selN = root.querySelector('#w-fl-N');
    const seld = root.querySelector('#w-fl-d');
    const selM = root.querySelector('#w-fl-M');
    const chkCausal = root.querySelector('#w-fl-causal');
    const svg = root.querySelector('#w-fl-svg');
    const readout = root.querySelector('#w-fl-readout');

    function sync() {
      selN.value = String(state.N);
      seld.value = String(state.d);
      selM.value = String(state.M_kb);
      chkCausal.checked = state.causal;
      presetBtns.forEach(b => b.classList.toggle('on', b.dataset.preset === state.preset));
      verBtns.forEach(b => b.classList.toggle('on', b.dataset.ver === state.ver));
    }

    function calcFlash() {
      const N = Math.max(1, state.N);
      const d = state.d;
      const elemBytes = 2; // bf16
      const M_bytes = state.M_kb * 1024;
      const M_elems = Math.floor(M_bytes / elemBytes);
      const bMaxSq = Math.max(1, Math.floor((-4 * d + Math.sqrt(16 * d * d + 4 * M_elems)) / 2));

      // FA-1 (Algorithm 1: outer KV, maximize B_c)
      let bc1 = Math.min(N, Math.max(1, Math.floor(M_elems / (4 * d))));
      let br1 = Math.min(N, bc1, d);
      if ((2 * br1 + 2 * bc1) * d + br1 * bc1 > M_elems) {
        bc1 = Math.min(N, bMaxSq);
        br1 = Math.min(N, bMaxSq);
      }
      // FA-2 (outer Q, maximize B_r)
      let br2 = Math.min(N, Math.max(1, Math.floor(M_elems / (4 * d))));
      let bc2 = Math.min(N, br2, d);
      if ((2 * br2 + 2 * bc2) * d + br2 * bc2 > M_elems) {
        br2 = Math.min(N, bMaxSq);
        bc2 = Math.min(N, bMaxSq);
      }

      const activeFrac = (Br, Bc) => {
        const Tr = Math.ceil(N / Br);
        const Tc = Math.ceil(N / Bc);
        if (!state.causal) return { Tr, Tc, active: Tr * Tc, total: Tr * Tc, frac: 1.0 };
        let active = 0;
        for (let j = 0; j < Tc; j++) {
          const j0 = j * Bc;
          for (let i = 0; i < Tr; i++) {
            const i1 = Math.min((i + 1) * Br, N);
            if (j0 <= i1 - 1) active += 1;
          }
        }
        return { Tr, Tc, active, total: Tr * Tc, frac: active / (Tr * Tc) };
      };

      const g1 = activeFrac(br1, bc1);
      const g2 = activeFrac(br2, bc2);

      const stdUnfused = (4 * N * d + 4 * N * N) * elemBytes;
      const stdFused = (4 * N * d + 2 * N * N) * elemBytes;
      const fa1Bytes = (2 * N * d + 3 * g1.Tc * g1.frac * N * d) * elemBytes;
      const fa2Bytes = (2 * N * d + 2 * g2.Tr * g2.frac * N * d) * elemBytes;
      // Exact causal triangle has N(N+1)/2 active query-key pairs (2*N*(N+1)*d FLOPs; exact 4d at N=1)
      const flops = (state.causal ? 2 * N * (N + 1) : 4 * N * N) * d;

      const cur = state.ver === 'fa1'
        ? { Br: br1, Bc: bc1, Tr: g1.Tr, Tc: g1.Tc, active: g1.active, total: g1.total, bytes: fa1Bytes }
        : { Br: br2, Bc: bc2, Tr: g2.Tr, Tc: g2.Tc, active: g2.active, total: g2.total, bytes: fa2Bytes };
      const sramTileBytes = ((2 * cur.Br + 2 * cur.Bc) * d + cur.Br * cur.Bc) * elemBytes;

      return {
        N, d, M_bytes, stdUnfused, stdFused, fa1Bytes, fa2Bytes, flops,
        aiStd: flops / stdUnfused, aiFa1: flops / fa1Bytes, aiFa2: flops / fa2Bytes,
        cur, sramTileBytes,
      };
    }

    function render() {
      sync();
      const r = calcFlash();
      const { cur } = r;

      // Left panel: visual T_r x T_c tile grid (cap visual cells at 12x12 for crispness)
      const dispR = Math.min(12, cur.Tr);
      const dispC = Math.min(12, cur.Tc);
      const gx0 = 46, gy0 = 64, gSize = 200;
      const cw = gSize / dispC, ch = gSize / dispR;
      const tilesSvg = [];
      for (let i = 0; i < dispR; i++) {
        for (let j = 0; j < dispC; j++) {
          const masked = state.causal && (j / dispC > (i + 1) / dispR - 1e-6);
          const isHot = (i === Math.floor(dispR / 2) && j === Math.min(Math.floor(dispC / 2), i));
          const fill = masked ? '#181c26' : (isHot ? '#ffff00' : (state.ver === 'fa2' ? '#83c167' : '#ff862f'));
          const op = masked ? 0.45 : (isHot ? 0.78 : 0.32);
          tilesSvg.push(
            `<rect x="${(gx0 + j * cw + 1).toFixed(1)}" y="${(gy0 + i * ch + 1).toFixed(1)}" width="${Math.max(2, cw - 2).toFixed(1)}" height="${Math.max(2, ch - 2).toFixed(1)}" rx="2" fill="${fill}" fill-opacity="${op}" stroke="${masked ? '#272d3d' : fill}" stroke-width="0.9"/>`
          );
        }
      }

      // Right panel: HBM byte bars (log-normalized or linear bars)
      const bars = [
        { lbl: 'Standard (unfused)', b: r.stdUnfused, ai: r.aiStd, col: '#fc6255' },
        { lbl: 'Standard (fused sm)', b: r.stdFused, ai: r.flops / r.stdFused, col: '#e07a5f' },
        { lbl: 'FlashAttention-1', b: r.fa1Bytes, ai: r.aiFa1, col: '#ff862f' },
        { lbl: 'FlashAttention-2', b: r.fa2Bytes, ai: r.aiFa2, col: '#83c167' },
      ];
      const maxB = Math.max(...bars.map(x => x.b), 1);
      const bx0 = 564, bwMax = 216;
      const barsSvg = bars.map((it, idx) => {
        const yy = 66 + idx * 54;
        const w = Math.max(6, (it.b / maxB) * bwMax);
        const ridgeTag = it.ai >= 243 ? 'compute-bound' : 'HBM-bound';
        return `
          <text x="${bx0 - 10}" y="${yy + 14}" fill="#c5ccdc" font-size="11.5" font-weight="600" text-anchor="end">${it.lbl}</text>
          <rect x="${bx0}" y="${yy}" width="${w.toFixed(1)}" height="22" rx="4" fill="${it.col}" fill-opacity="0.45" stroke="${it.col}" stroke-width="1.3"/>
          <text x="${(bx0 + w + 7).toFixed(1)}" y="${yy + 15}" fill="${it.col}" font-size="11.5" font-weight="600">${fmtBytes(it.b)}</text>
          <text x="${bx0}" y="${yy + 36}" fill="#8d96ad" font-size="10.5">Intensity: ${it.ai.toFixed(1)} FLOPs/B (${ridgeTag} on v5e)</text>
        `;
      }).join('');

      const nonDiv = (r.N % cur.Br !== 0) || (r.N % cur.Bc !== 0);
      const blkK = cur.Tc === 1 ? '1 block' : `${cur.Tc} blocks`;
      const blkQ = cur.Tr === 1 ? '1 block' : `${cur.Tr} blocks`;
      const brEq = (val) => `B<tspan dy="3" font-size="9">r</tspan><tspan dy="-3">=${val}</tspan>`;
      const bcEq = (val) => `B<tspan dy="3" font-size="9">c</tspan><tspan dy="-3">=${val}</tspan>`;
      svg.innerHTML = `
        <rect x="8" y="8" width="388" height="296" rx="10" fill="#10131b" stroke="#252c3d" stroke-width="1.2"/>
        <text x="202" y="30" fill="#e6eaf2" font-size="13.5" font-weight="600" text-anchor="middle">Tiled Matrix (${cur.Tr} × ${cur.Tc} tiles, ${brEq(cur.Br)}, ${bcEq(cur.Bc)})</text>
        <text x="${gx0 + gSize / 2}" y="54" fill="#5cd0b3" font-size="11" text-anchor="middle">Keys K (${blkK}, ${bcEq(cur.Bc)})</text>
        <text x="24" y="${gy0 + gSize / 2}" fill="#58c4dd" font-size="11" text-anchor="middle" transform="rotate(-90 24 ${gy0 + gSize / 2})">Queries Q (${blkQ}, ${brEq(cur.Br)})</text>
        ${tilesSvg.join('')}
        <text x="266" y="96" fill="#c5ccdc" font-size="11.5" font-weight="600">Active tile</text>
        <text x="266" y="114" fill="#ffff00" font-size="11.5" font-weight="600">[${cur.Br} × ${cur.Bc}]</text>
        <text x="266" y="142" fill="#c5ccdc" font-size="11.5">SRAM used:</text>
        <text x="266" y="159" fill="#5cd0b3" font-size="11.5" font-weight="600">${fmtBinaryBytes(r.sramTileBytes)}</text>
        <text x="266" y="186" fill="#c5ccdc" font-size="11.5">Active tiles:</text>
        <text x="266" y="203" fill="#83c167" font-size="11.5" font-weight="600">${cur.active} / ${cur.total}</text>
        <text x="266" y="232" fill="${nonDiv ? '#f0c44d' : '#8d96ad'}" font-size="11">${nonDiv ? 'Tail tile clipped' : 'Exact divisor'}</text>
        <text x="202" y="286" fill="#8d96ad" font-size="11" text-anchor="middle">${state.causal ? 'Upper-right causal tiles skipped (0 HBM I/O)' : 'Full N×N score matrix never enters HBM'}</text>

        <rect x="410" y="8" width="442" height="296" rx="10" fill="#10131b" stroke="#252c3d" stroke-width="1.2"/>
        <text x="631" y="30" fill="#e6eaf2" font-size="13.5" font-weight="600" text-anchor="middle">HBM Read+Write Bytes (bf16) vs Arithmetic Intensity</text>
        ${barsSvg}
        <text x="631" y="290" fill="#f0c44d" font-size="11" text-anchor="middle">TPU v5e bf16 HBM ridge point: 243.2 FLOPs/byte</text>
      `;

      const red = r.stdUnfused / cur.bytes;
      const aiCur = r.flops / cur.bytes;
      readout.innerHTML =
        `<p><b>Active configuration (${state.ver === 'fa1' ? 'FlashAttention-1 outer KV' : 'FlashAttention-2 outer Q'}):</b> <i>N</i> = ${r.N.toLocaleString()}, <i>d</i> = ${r.d}, on-chip memory <i>M</i> = ${fmtBinaryBytes(r.M_bytes)}, causal = <b>${state.causal ? 'on' : 'off'}</b>. Tile sizes <i>B</i><sub><i>r</i></sub> = ${cur.Br}, <i>B</i><sub><i>c</i></sub> = ${cur.Bc} yield <b>${cur.Tr} &times; ${cur.Tc}</b> tiles (${cur.active} active${nonDiv ? ', with edge-tile clipping handled automatically' : ''}).</p>` +
        `<p><b>HBM traffic reduction:</b> Standard unfused attention moves <b>${fmtBytes(r.stdUnfused)}</b> across HBM (intensity ${r.aiStd.toFixed(1)} FLOPs/B); ${state.ver.toUpperCase()} moves <b>${fmtBytes(cur.bytes)}</b>, a <b>${red.toFixed(1)}&times;</b> I/O reduction that lifts arithmetic intensity to <b>${aiCur.toFixed(1)} FLOPs/B</b> (${aiCur >= 243.2 ? 'compute-bound' : 'bandwidth-bound'} on TPU v5e).</p>`;
    }

    presetBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.preset;
        if (presets[key]) {
          Object.assign(state, presets[key], { preset: key });
          render();
        }
      });
    });
    verBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        state.ver = btn.dataset.ver;
        state.preset = 'custom';
        render();
      });
    });
    const onCustom = (fn) => () => { state.preset = 'custom'; fn(); render(); };
    selN.addEventListener('change', onCustom(() => { state.N = Number(selN.value); }));
    seld.addEventListener('change', onCustom(() => { state.d = Number(seld.value); }));
    selM.addEventListener('change', onCustom(() => { state.M_kb = Number(selM.value); }));
    chkCausal.addEventListener('change', onCustom(() => { state.causal = chkCausal.checked; }));

    render();
  }

  // =========================================================================
  // Exercise 4.4 Folded Answer Chart (strictly inside <details class="answer">)
  // =========================================================================
  function initEx44Chart() {
    const svg = document.getElementById('w-ex44-chart');
    if (!svg || !D.exercises || !D.exercises.ex44) return;
    const rows = D.exercises.ex44.curve;
    const w = 620, h = 250;
    const px = 66, py = 30, pw = 524, ph = 166;
    const lx0 = Math.log10(64), lx1 = Math.log10(131072);
    const ly0 = Math.log10(0.001), ly1 = Math.log10(10);
    const X = v => px + ((Math.log10(v) - lx0) / (lx1 - lx0)) * pw;
    const Y = v => py + ph - ((Math.log10(Math.min(10, Math.max(0.001, v))) - ly0) / (ly1 - ly0)) * ph;

    const ptsMha = rows.map(r => `${X(r.T).toFixed(1)},${Y(r.ratio_mha_eff).toFixed(1)}`).join(' ');
    const ptsGqa = rows.map(r => `${X(r.T).toFixed(1)},${Y(r.ratio_gqa8_eff).toFixed(1)}`).join(' ');
    const ptsFlops = rows.map(r => `${X(r.T).toFixed(1)},${Y(r.ratio_flops_only).toFixed(1)}`).join(' ');

    const xTicks = [64, 256, 1024, 4096, 16384, 65536, 131072];
    const yTicks = [0.001, 0.01, 0.1, 1, 10];
    const grid = [
      ...yTicks.map(v => `<line x1="${px}" y1="${Y(v).toFixed(1)}" x2="${px + pw}" y2="${Y(v).toFixed(1)}" stroke="#202534" stroke-width="1"/><text x="${px - 8}" y="${(Y(v) + 4).toFixed(1)}" fill="#8d96ad" font-size="11" text-anchor="end">${v}×</text>`),
      ...xTicks.map(v => `<line x1="${X(v).toFixed(1)}" y1="${py}" x2="${X(v).toFixed(1)}" y2="${py + ph}" stroke="#1b202d" stroke-width="1"/><text x="${X(v).toFixed(1)}" y="${py + ph + 16}" fill="#8d96ad" font-size="10.5" text-anchor="middle">${v >= 1024 ? (v / 1024) + 'k' : v}</text>`),
    ].join('');

    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.innerHTML = `
      <rect x="2" y="2" width="${w - 4}" height="${h - 4}" rx="8" fill="#0f121a" stroke="#252c3d"/>
      <text x="${w / 2}" y="20" fill="#e6eaf2" font-size="12.5" font-weight="600" text-anchor="middle">Ex 4.4: Effective Attention / FFW Runtime Ratio on TPU v5e (D=4096, F=16384)</text>
      ${grid}
      <line x1="${px}" y1="${Y(1).toFixed(1)}" x2="${px + pw}" y2="${Y(1).toFixed(1)}" stroke="#f0c44d" stroke-width="1.2" stroke-dasharray="4,4"/>
      <polyline points="${ptsFlops}" fill="none" stroke="#8d96ad" stroke-width="1.8" stroke-dasharray="5,4"/>
      <polyline points="${ptsMha}" fill="none" stroke="#fc6255" stroke-width="2.4"/>
      <polyline points="${ptsGqa}" fill="none" stroke="#5cd0b3" stroke-width="2.4"/>
      <g font-size="11" font-weight="600">
        <line x1="${px + 10}" y1="${py + 14}" x2="${px + 28}" y2="${py + 14}" stroke="#fc6255" stroke-width="2.4"/><text x="${px + 34}" y="${py + 18}" fill="#fc6255">Roofline MHA (G=1, HBM floor at T &lt; 486)</text>
        <line x1="${px + 10}" y1="${py + 31}" x2="${px + 28}" y2="${py + 31}" stroke="#5cd0b3" stroke-width="2.4"/><text x="${px + 34}" y="${py + 35}" fill="#5cd0b3">Roofline GQA (G=8, HBM floor at T &lt; 274)</text>
        <line x1="${px + 10}" y1="${py + 48}" x2="${px + 28}" y2="${py + 48}" stroke="#8d96ad" stroke-width="1.8" stroke-dasharray="4,3"/><text x="${px + 34}" y="${py + 52}" fill="#8d96ad">FLOPs-only ratio T / (6D)</text>
      </g>
      <text x="${px + pw / 2}" y="${h - 10}" fill="#b4bdd0" font-size="11.5" text-anchor="middle">Context length T = S (tokens, log scale)</text>
    `;
  }

  initTransformerExplorer();
  initFlashCalculator();
  initEx44Chart();
})();
