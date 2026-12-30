/* Allal et al., The Smol Training Playbook (Hugging Face, Oct. 2025): Chapter 3 interactive SVG widgets.
 * #w-moe-el: MoE Efficiency Leverage, parameter/sparsity/granularity calculator, and load-balance explorer.
 * #w-tokenizer-hybrid: Linear vs softmax attention scaling AND vocab/embedding/fertility trade-off explorer.
 * Every colored SVG <text> sets inline style="fill: ..." to override engine/companion.css .widget svg text.
 * Zero dash-separated asides and zero exclamation marks.
 */
(function () {
  'use strict';
  const D = window.CH03;
  const C = {
    blue: '#58C4DD',
    teal: '#5CD0B3',
    gold: '#F0AC5F',
    orange: '#FF862F',
    red: '#FC6255',
    green: '#83C167',
    purple: '#9A72AC',
    yellow: '#F4D345',
    maroon: '#C55F73',
    fg: '#ece8dd',
    muted: '#a39f91',
    dim: '#6d6b63',
    grid: '#1d222c',
    panel: '#0b0d12',
    line: '#272b36',
  };

  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const fmtB = n => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : `${Math.round(n).toLocaleString('en-US')}`));
  const fmtMB = b => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(1)} MB`);
  const fmtSci = x => {
    if (!isFinite(x) || x <= 0) return '0';
    const e = Math.floor(Math.log10(x));
    const m = x / Math.pow(10, e);
    return `${m.toFixed(2)}×10^${e}`;
  };
  const fmtSciHtml = x => {
    if (!isFinite(x) || x <= 0) return '0';
    const e = Math.floor(Math.log10(x));
    const m = x / Math.pow(10, e);
    return `${m.toFixed(2)}×10<sup>${e}</sup>`;
  };

  function el(tag, attrs, html) {
    const node = document.createElement(tag);
    if (attrs) Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (html != null) node.innerHTML = html;
    return node;
  }

  // ------------------------------------------------------------------ Widget 1: #w-moe-el
  (function () {
    const host = document.getElementById('w-moe-el');
    if (!host || !D) return;

    const presets = {
      mixtral: { label: 'Mixtral-8×7B', nr: 8, k: 2, ns: 0, dm: 4096, de: 14336 },
      deepseek: { label: 'DeepSeek-V3', nr: 256, k: 8, ns: 1, dm: 7168, de: 2048 },
      kimi: { label: 'Kimi K2', nr: 384, k: 8, ns: 1, dm: 7168, de: 2048 },
      qwen_next: { label: 'Qwen3-Next', nr: 512, k: 10, ns: 1, dm: 2048, de: 512 },
      gpt_oss: { label: 'gpt-oss-20b', nr: 32, k: 4, ns: 0, dm: 2880, de: 2880 },
    };
    const lbModes = [
      { id: 'none', label: 'No balance' },
      { id: 'aux', label: 'Aux α=0.10' },
      { id: 'aux_heavy', label: 'Aux α=0.80' },
      { id: 'bias', label: 'Bias γ=0.04' },
    ];

    const state = {
      preset: 'deepseek',
      nr: 256, k: 8, ns: 1, dm: 7168, de: 2048,
      loss: 1.60,
      lbMode: 'bias',
    };

    const body = el('div', { class: 'w-auto-body' });

    // Preset bar
    const rowTop = el('div', { class: 'row', style: 'margin-bottom:10px' });
    const presetSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'MoE model preset' });
    const presetBtns = {};
    Object.entries(presets).forEach(([key, pr]) => {
      const b = el('button', { type: 'button', id: `w1-pre-${key}`, 'aria-pressed': key === state.preset ? 'true' : 'false' }, esc(pr.label));
      if (key === state.preset) b.classList.add('on');
      b.addEventListener('click', () => {
        state.preset = key;
        Object.assign(state, { nr: pr.nr, k: pr.k, ns: pr.ns, dm: pr.dm, de: pr.de });
        syncInputs();
        update();
      });
      presetBtns[key] = b;
      presetSeg.appendChild(b);
    });
    rowTop.appendChild(presetSeg);

    const lbSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Router load-balancing mode' });
    const lbBtns = {};
    lbModes.forEach(m => {
      const b = el('button', { type: 'button', id: `w1-lb-${m.id}`, 'aria-pressed': m.id === state.lbMode ? 'true' : 'false' }, esc(m.label));
      if (m.id === state.lbMode) b.classList.add('on');
      b.addEventListener('click', () => {
        state.lbMode = m.id;
        update();
      });
      lbBtns[m.id] = b;
      lbSeg.appendChild(b);
    });
    rowTop.appendChild(lbSeg);
    body.appendChild(rowTop);

    // Sliders
    const rowSl = el('div', { class: 'row' });
    const mkRange = (id, labelHtml, min, max, step, val) => {
      const wrap = el('label', { for: id });
      wrap.appendChild(el('span', null, labelHtml));
      const inp = el('input', { type: 'range', id, min: String(min), max: String(max), step: String(step), value: String(val) });
      const out = el('output', { id: `${id}-out` }, String(val));
      wrap.appendChild(inp);
      wrap.appendChild(out);
      rowSl.appendChild(wrap);
      return [inp, out];
    };
    const [rNr, oNr] = mkRange('w1-nr', '<i>N</i><sub>r</sub>', 8, 512, 8, state.nr);
    const [rK, oK] = mkRange('w1-k', 'top-<i>k</i>', 1, 16, 1, state.k);
    const [rNs, oNs] = mkRange('w1-ns', '<i>n</i><sub>s</sub>', 0, 2, 1, state.ns);
    const [rDe, oDe] = mkRange('w1-de', '<i>d</i><sub>exp</sub>', 512, 16384, 256, state.de);
    const [rLoss, oLoss] = mkRange('w1-loss', '<i>L</i>*', 1.15, 2.20, 0.05, state.loss.toFixed(2));
    body.appendChild(rowSl);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svgBox = el('div');
    scroll.appendChild(svgBox);
    const readout = el('div', { class: 'readout', id: 'w1-readout' });
    split.appendChild(scroll);
    split.appendChild(readout);
    body.appendChild(split);

    host.appendChild(body);

    const syncInputs = () => {
      rNr.value = state.nr;
      rK.value = state.k;
      rNs.value = state.ns;
      rDe.value = state.de;
      rLoss.value = state.loss;
    };

    const onSlider = () => {
      state.preset = 'custom';
      state.nr = parseInt(rNr.value, 10);
      state.k = Math.min(state.nr, parseInt(rK.value, 10));
      rK.value = state.k;
      state.ns = parseInt(rNs.value, 10);
      state.de = parseInt(rDe.value, 10);
      state.loss = parseFloat(rLoss.value);
      update();
    };
    [rNr, rK, rNs, rDe, rLoss].forEach(inp => inp.addEventListener('input', onSlider));

    function update() {
      oNr.textContent = String(state.nr);
      oK.textContent = String(state.k);
      oNs.textContent = String(state.ns);
      oDe.textContent = String(state.de);
      oLoss.textContent = state.loss.toFixed(2);

      Object.entries(presetBtns).forEach(([k, b]) => {
        const on = k === state.preset;
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
        b.classList.toggle('on', on);
      });
      Object.entries(lbBtns).forEach(([k, b]) => {
        const on = k === state.lbMode;
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
        b.classList.toggle('on', on);
      });

      const nTot = state.nr + state.ns;
      const nAct = state.k + state.ns;
      const sparsity = nTot / Math.max(1, nAct);
      const actRatio = nAct / Math.max(1, nTot);
      const gran2 = (2 * state.dm) / state.de;
      const perExp = 3 * state.dm * state.de;
      const routerP = state.dm * state.nr;
      const totP = routerP + nTot * perExp;
      const actP = routerP + nAct * perExp;
      const dense4xP = 3 * state.dm * (4 * state.dm);
      const actVsDense = actP / dense4xP;

      // Illustrative iso-loss curve from CH03.el_demo
      const elD = D.el_demo;
      const inv = (L, a) => Math.pow(a / Math.max(0.05, L - elD.l_inf), 1 / elD.alpha) * 1e20;
      const cDense = inv(state.loss, elD.a_dense);
      const cMoe = inv(state.loss, elD.a_moe);
      const elRatio = cDense / cMoe;

      // Load-balance simulation snapshot from CH03.load_balance
      const lbSnap = D.load_balance[state.lbMode];
      const lbColor = state.lbMode === 'none' ? C.red : (state.lbMode === 'bias' ? C.teal : (state.lbMode === 'aux_heavy' ? C.orange : C.gold));

      // Build dual-panel SVG (viewBox 680 x 300)
      const W = 680, H = 300;
      let parts = [];
      parts.push(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="MoE Efficiency Leverage scaling curve and 8-expert load balance bars">`);
      parts.push(`<rect x="0" y="0" width="${W}" height="${H}" rx="6" fill="${C.panel}" stroke="${C.line}"/>`);

      // Left chart: log-log EL scaling curve (x=54..332, y=42..246)
      const lx0 = 56, ly0 = 42, lw = 276, lh = 204;
      const lxc0 = 19, lxc1 = 26, yL0 = 1.0, yL1 = 2.6;
      const Xc = c => lx0 + ((Math.log10(c) - lxc0) / (lxc1 - lxc0)) * lw;
      const Yl = y => ly0 + lh - ((y - yL0) / (yL1 - yL0)) * lh;

      parts.push(`<text x="${lx0 + lw / 2}" y="24" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${C.fg}">Illustrative Iso-Loss Slice (p. 56)</text>`);
      [1.0, 1.4, 1.8, 2.2, 2.6].forEach(v => {
        const py = Yl(v);
        parts.push(`<line x1="${lx0}" y1="${py.toFixed(1)}" x2="${lx0 + lw}" y2="${py.toFixed(1)}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${lx0 - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10.5" style="fill:${C.dim}">${v.toFixed(1)}</text>`);
      });
      [19, 21, 23, 25].forEach(e => {
        const px = Xc(Math.pow(10, e));
        parts.push(`<line x1="${px.toFixed(1)}" y1="${ly0}" x2="${px.toFixed(1)}" y2="${ly0 + lh}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${px.toFixed(1)}" y="${ly0 + lh + 15}" text-anchor="middle" font-size="10.5" style="fill:${C.dim}">10<tspan baseline-shift="super" font-size="8">${e}</tspan></text>`);
      });
      parts.push(`<line x1="${lx0}" y1="${ly0 + lh}" x2="${lx0 + lw}" y2="${ly0 + lh}" stroke="${C.muted}"/>`);
      parts.push(`<line x1="${lx0}" y1="${ly0}" x2="${lx0}" y2="${ly0 + lh}" stroke="${C.muted}"/>`);

      const makePath = a => {
        const pts = [];
        for (let i = 0; i <= 50; i++) {
          const logC = lxc0 + ((lxc1 - lxc0) * i) / 50;
          const val = elD.l_inf + a * Math.pow(Math.pow(10, logC) / 1e20, -elD.alpha);
          if (val >= yL0 && val <= yL1) pts.push(`${Xc(Math.pow(10, logC)).toFixed(1)},${Yl(val).toFixed(1)}`);
        }
        return pts.join(' ');
      };
      parts.push(`<polyline fill="none" stroke="${C.blue}" stroke-width="2.2" points="${makePath(elD.a_dense)}"/>`);
      parts.push(`<polyline fill="none" stroke="${C.teal}" stroke-width="2.2" points="${makePath(elD.a_moe)}"/>`);

      const pyCut = Yl(Math.max(yL0, Math.min(yL1, state.loss)));
      const pxD = Math.max(lx0, Math.min(lx0 + lw, Xc(cDense)));
      const pxM = Math.max(lx0, Math.min(lx0 + lw, Xc(cMoe)));
      parts.push(`<line x1="${lx0}" y1="${pyCut.toFixed(1)}" x2="${lx0 + lw}" y2="${pyCut.toFixed(1)}" stroke="${C.yellow}" stroke-dasharray="4 3" stroke-width="1.4"/>`);
      parts.push(`<circle cx="${pxM.toFixed(1)}" cy="${pyCut.toFixed(1)}" r="4.5" fill="${C.panel}" stroke="${C.teal}" stroke-width="2"/>`);
      parts.push(`<circle cx="${pxD.toFixed(1)}" cy="${pyCut.toFixed(1)}" r="4.5" fill="${C.panel}" stroke="${C.blue}" stroke-width="2"/>`);
      const elX = (pxD + pxM) / 2;
      parts.push(`<rect x="${(elX - 36).toFixed(1)}" y="${(pyCut - 23).toFixed(1)}" width="72" height="17" rx="4" fill="#090b10" fill-opacity="0.92"/>`);
      parts.push(`<text x="${elX.toFixed(1)}" y="${(pyCut - 11).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" style="fill:${C.yellow}">EL = ${elRatio.toFixed(2)}×</text>`);
      parts.push(`<text x="${lx0 + lw / 2}" y="${H - 14}" text-anchor="middle" font-size="11" style="fill:${C.muted}">Compute C (FLOPs, log)</text>`);
      parts.push(`<text x="${lx0 + lw - 10}" y="${ly0 + 16}" text-anchor="end" font-size="10.5" style="fill:${C.blue}">Dense</text>`);
      parts.push(`<text x="${lx0 + lw - 10}" y="${ly0 + 30}" text-anchor="end" font-size="10.5" style="fill:${C.teal}">MoE</text>`);

      // Divider
      parts.push(`<line x1="356" y1="20" x2="356" y2="${H - 18}" stroke="${C.line}"/>`);

      // Right chart: 8-expert load-balance bar chart (x=404..660, y=42..246)
      const rx0 = 406, ry0 = 42, rw = 250, rh = 204;
      const yMaxF = 0.50;
      const Yf = v => ry0 + rh - (Math.min(v, yMaxF) / yMaxF) * rh;
      parts.push(`<text x="${rx0 + rw / 2}" y="24" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${lbColor}">8-Expert Load (${esc(lbModes.find(m => m.id === state.lbMode).label)})</text>`);
      [0, 0.125, 0.25, 0.375, 0.5].forEach(v => {
        const py = Yf(v);
        parts.push(`<line x1="${rx0}" y1="${py.toFixed(1)}" x2="${rx0 + rw}" y2="${py.toFixed(1)}" stroke="${v === 0.125 ? C.green : C.grid}" ${v === 0.125 ? 'stroke-dasharray="4 3"' : ''}/>`);
        parts.push(`<text x="${rx0 - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${v === 0.125 ? C.green : C.dim}">${(v * 100).toFixed(0)}%</text>`);
      });
      const bw = 22, gap = 9;
      lbSnap.final_f.forEach((fv, ei) => {
        const bx = rx0 + 6 + ei * (bw + gap);
        const by = Yf(fv);
        const bh = Math.max(2, Yf(0) - by);
        parts.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="3" fill="${lbColor}" fill-opacity="0.82"/>`);
        parts.push(`<text x="${(bx + bw / 2).toFixed(1)}" y="${ry0 + rh + 14}" text-anchor="middle" font-size="10" style="fill:${C.muted}">E${ei}</text>`);
        parts.push(`<text x="${(bx + bw / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" style="fill:${lbColor}">${(fv * 100).toFixed(0)}%</text>`);
      });
      parts.push(`<text x="${rx0 + rw / 2}" y="${H - 14}" text-anchor="middle" font-size="11" style="fill:${C.muted}">max/mean ${lbSnap.tail_max_ratio.toFixed(2)}× · H(p) = ${lbSnap.tail_gate_ent.toFixed(3)}</text>`);
      parts.push('</svg>');
      svgBox.innerHTML = parts.join('');

      readout.innerHTML = [
        `<div class="big">${sparsity.toFixed(2)}× <span style="font-size:0.95rem;color:${C.muted};font-family:var(--sans)">sparsity</span></div>`,
        `<p>Configuration: <strong>${esc(state.preset === 'custom' ? 'Custom' : presets[state.preset].label)}</strong> (<i>d</i><sub>model</sub> = ${state.dm}, <i>d</i><sub>expert</sub> = ${state.de}). Active ratio is ${(actRatio * 100).toFixed(1)}%.</p>`,
        '<dl>',
        `<dt>Granularity <i>G</i> (α=2)</dt><dd style="color:${C.teal}">${gran2.toFixed(2)}</dd>`,
        `<dt>Layer total params</dt><dd style="color:${C.maroon}">${fmtB(totP)}</dd>`,
        `<dt>Layer active params</dt><dd style="color:${C.blue}">${fmtB(actP)}</dd>`,
        `<dt>Active vs 4× dense</dt><dd style="color:${C.gold}">${(actVsDense * 100).toFixed(0)}%</dd>`,
        `<dt>EL @ <i>L</i>* = ${state.loss.toFixed(2)}</dt><dd style="color:${C.yellow}">${elRatio.toFixed(2)}× (${fmtSciHtml(cMoe)} vs ${fmtSciHtml(cDense)})</dd>`,
        `<dt>Router spec / H(p)</dt><dd style="color:${lbColor}">${(lbSnap.tail_spec * 100).toFixed(1)}% · ${lbSnap.tail_gate_ent.toFixed(3)} nats</dd>`,
        '</dl>',
        `<p style="font-size:12.5px">Load-balance bars show real tail frequencies from the 240-step NumPy simulation in <code>checks/ch03_checks.py</code>; EL curves use invented constants (p. 56 as drawn reads about 5× at L* = 1.6).</p>`,
      ].join('');
    }

    update();
  }());

  // ------------------------------------------------------------------ Widget 2: #w-tokenizer-hybrid
  (function () {
    const host = document.getElementById('w-tokenizer-hybrid');
    if (!host || !D) return;

    const state = {
      mode: 'attn',
      n: 4096,
      d: 64,
      hq: 16,
      g: 4,
      layers: 36,
      nBodyB: 2.8,
      h: 2048,
      tied: true,
      lang: 'Arabic',
    };

    const langs = ['English', 'Chinese', 'French', 'Spanish', 'Portuguese', 'Italian', 'Arabic'];
    const body = el('div', { class: 'w-auto-body' });

    // Mode switch
    const topRow = el('div', { class: 'row', style: 'margin-bottom:10px' });
    const modeSeg = el('div', { class: 'seg', role: 'group', 'aria-label': 'Explorer mode' });
    const bAttn = el('button', { type: 'button', id: 'w2-mode-attn', 'aria-pressed': 'true' }, 'Attention scaling');
    bAttn.classList.add('on');
    const bTok = el('button', { type: 'button', id: 'w2-mode-tok', 'aria-pressed': 'false' }, 'Tokenizer &amp; vocab');
    modeSeg.appendChild(bAttn);
    modeSeg.appendChild(bTok);
    topRow.appendChild(modeSeg);

    const tieWrap = el('div', { class: 'seg', id: 'w2-tie-wrap', role: 'group', 'aria-label': 'Embedding sharing', style: 'display:none' });
    const bTied = el('button', { type: 'button', id: 'w2-tied', 'aria-pressed': 'true' }, 'Tied (V·h)');
    bTied.classList.add('on');
    const bUntied = el('button', { type: 'button', id: 'w2-untied', 'aria-pressed': 'false' }, 'Untied (2V·h)');
    tieWrap.appendChild(bTied);
    tieWrap.appendChild(bUntied);
    topRow.appendChild(tieWrap);

    const langLabel = el('label', { id: 'w2-lang-wrap', for: 'w2-lang', style: 'display:none' });
    langLabel.appendChild(el('span', null, 'Language'));
    const langSel = el('select', { id: 'w2-lang' });
    langs.forEach(lg => langSel.appendChild(el('option', { value: lg }, lg)));
    langSel.value = state.lang;
    langLabel.appendChild(langSel);
    topRow.appendChild(langLabel);
    body.appendChild(topRow);

    // Controls rows
    const attnCtrl = el('div', { class: 'row', id: 'w2-attn-ctrl' });
    const tokCtrl = el('div', { class: 'row', id: 'w2-tok-ctrl', style: 'display:none' });
    const mkRange = (parent, id, labelHtml, min, max, step, val) => {
      const wrap = el('label', { for: id });
      wrap.appendChild(el('span', null, labelHtml));
      const inp = el('input', { type: 'range', id, min: String(min), max: String(max), step: String(step), value: String(val) });
      const out = el('output', { id: `${id}-out` }, String(val));
      wrap.appendChild(inp);
      wrap.appendChild(out);
      parent.appendChild(wrap);
      return [inp, out];
    };
    const [rNlog, oN] = mkRange(attnCtrl, 'w2-n', '<i>n</i> (seq)', 8, 16, 1, 12); // 2^8..2^16
    const [rD, oD] = mkRange(attnCtrl, 'w2-d', '<i>d</i> (head)', 32, 256, 32, state.d);
    const [rHq, oHq] = mkRange(attnCtrl, 'w2-hq', '<i>H</i><sub>q</sub>', 8, 64, 8, state.hq);
    const [rG, oG] = mkRange(attnCtrl, 'w2-g', '<i>g</i> (KV)', 1, 16, 1, state.g);
    const [rL, oL] = mkRange(attnCtrl, 'w2-l', '<i>L</i> (layers)', 8, 80, 4, state.layers);

    const [rBody, oBody] = mkRange(tokCtrl, 'w2-body', '<i>N</i><sub>body</sub> (B)', 0.5, 70, 0.5, state.nBodyB);
    const [rH, oH] = mkRange(tokCtrl, 'w2-h', '<i>h</i> (width)', 1024, 8192, 512, state.h);

    body.appendChild(attnCtrl);
    body.appendChild(tokCtrl);

    const split = el('div', { class: 'split' });
    const scroll = el('div', { class: 'scroll' });
    const svgBox = el('div');
    scroll.appendChild(svgBox);
    const readout = el('div', { class: 'readout', id: 'w2-readout' });
    split.appendChild(scroll);
    split.appendChild(readout);
    body.appendChild(split);
    host.appendChild(body);

    bAttn.addEventListener('click', () => { state.mode = 'attn'; update(); });
    bTok.addEventListener('click', () => { state.mode = 'tok'; update(); });
    bTied.addEventListener('click', () => { state.tied = true; update(); });
    bUntied.addEventListener('click', () => { state.tied = false; update(); });
    langSel.addEventListener('change', () => { state.lang = langSel.value; update(); });

    [rNlog, rD, rHq, rG, rL, rBody, rH].forEach(inp => {
      inp.addEventListener('input', () => {
        state.n = Math.pow(2, parseInt(rNlog.value, 10));
        state.d = parseInt(rD.value, 10);
        state.hq = parseInt(rHq.value, 10);
        state.g = Math.min(state.hq, parseInt(rG.value, 10));
        rG.max = String(state.hq);
        rG.value = String(state.g);
        state.layers = parseInt(rL.value, 10);
        state.nBodyB = parseFloat(rBody.value);
        state.h = parseInt(rH.value, 10);
        update();
      });
    });

    function renderAttn() {
      oN.textContent = state.n >= 1024 ? `${state.n / 1024}k` : String(state.n);
      oD.textContent = String(state.d);
      oHq.textContent = String(state.hq);
      oG.textContent = String(state.g);
      oL.textContent = String(state.layers);

      const flopsQ = 4 * state.n * state.n * state.d;
      const flopsL = 4 * state.n * state.d * state.d;
      const ratio = flopsQ / flopsL; // exact n / d
      const kvBytes = 2 * state.g * state.layers * state.d * state.n * 2; // BF16
      const stBytes = state.hq * state.layers * state.d * state.d * 2; // BF16 state per query head
      const nMem = (state.hq * state.d) / (2 * state.g);
      const memRatio = kvBytes / stBytes;

      const W = 680, H = 300;
      const x0 = 66, y0 = 40, w = 266, h = 204;
      const ln0 = 6, ln1 = 16; // 2^6=64 .. 2^16=65536
      const lf0 = 5, lf1 = 13; // 1e5 .. 1e13 FLOPs/head
      const Xn = n => x0 + ((Math.log2(n) - ln0) / (ln1 - ln0)) * w;
      const Yf = f => y0 + h - ((Math.log10(f) - lf0) / (lf1 - lf0)) * h;

      const parts = [];
      parts.push(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Linear vs softmax attention FLOPs and memory crossover">`);
      parts.push(`<rect x="0" y="0" width="${W}" height="${H}" rx="6" fill="${C.panel}" stroke="${C.line}"/>`);
      parts.push(`<text x="${x0 + w / 2}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill:${C.fg}">Per-head FLOPs (log-log)</text>`);
      [6, 8, 10, 12].forEach(e => {
        const py = Yf(Math.pow(10, e));
        parts.push(`<line x1="${x0}" y1="${py.toFixed(1)}" x2="${x0 + w}" y2="${py.toFixed(1)}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${x0 - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${C.dim}">10<tspan baseline-shift="super" font-size="7.5">${e}</tspan></text>`);
      });
      [64, 512, 4096, 32768].forEach(nv => {
        const px = Xn(nv);
        parts.push(`<line x1="${px.toFixed(1)}" y1="${y0}" x2="${px.toFixed(1)}" y2="${y0 + h}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${px.toFixed(1)}" y="${y0 + h + 14}" text-anchor="middle" font-size="10" style="fill:${C.dim}">${nv >= 1024 ? `${nv / 1024}k` : nv}</text>`);
      });
      parts.push(`<line x1="${x0}" y1="${y0 + h}" x2="${x0 + w}" y2="${y0 + h}" stroke="${C.muted}"/>`);
      parts.push(`<line x1="${x0}" y1="${y0}" x2="${x0}" y2="${y0 + h}" stroke="${C.muted}"/>`);

      const qPts = [], lPts = [];
      for (let e = ln0; e <= ln1; e += 0.5) {
        const nv = Math.pow(2, e);
        const fq = 4 * nv * nv * state.d;
        const fl = 4 * nv * state.d * state.d;
        if (fq >= 1e5 && fq <= 1e13) qPts.push(`${Xn(nv).toFixed(1)},${Yf(fq).toFixed(1)}`);
        if (fl >= 1e5 && fl <= 1e13) lPts.push(`${Xn(nv).toFixed(1)},${Yf(fl).toFixed(1)}`);
      }
      parts.push(`<polyline fill="none" stroke="${C.red}" stroke-width="2.2" points="${qPts.join(' ')}"/>`);
      parts.push(`<polyline fill="none" stroke="${C.teal}" stroke-width="2.2" points="${lPts.join(' ')}"/>`);
      // Crossover n = d
      const fxC = 4 * state.d * state.d * state.d;
      if (state.d >= 64) {
        parts.push(`<circle cx="${Xn(state.d).toFixed(1)}" cy="${Yf(fxC).toFixed(1)}" r="4.5" fill="${C.panel}" stroke="${C.yellow}" stroke-width="2"/>`);
      }
      const pxCur = Math.max(x0, Math.min(x0 + w, Xn(state.n)));
      parts.push(`<line x1="${pxCur.toFixed(1)}" y1="${y0}" x2="${pxCur.toFixed(1)}" y2="${y0 + h}" stroke="${C.yellow}" stroke-dasharray="4 3"/>`);
      parts.push(`<text x="${x0 + 10}" y="${y0 + 16}" font-size="10.5" style="fill:${C.red}">(QK<tspan baseline-shift="super" font-size="8">⊤</tspan>)V</text>`);
      parts.push(`<text x="${x0 + 68}" y="${y0 + 16}" font-size="10.5" style="fill:${C.teal}">Q(K<tspan baseline-shift="super" font-size="8">⊤</tspan>V)</text>`);
      parts.push(`<text x="${x0 + w / 2}" y="${H - 14}" text-anchor="middle" font-size="11" style="fill:${C.muted}">Sequence length n (crossover n = d = ${state.d})</text>`);

      // Right panel: BF16 KV-cache vs fixed d x d state bars (log scale)
      parts.push(`<line x1="356" y1="20" x2="356" y2="${H - 18}" stroke="${C.line}"/>`);
      const rx = 408, ry = 52, rw = 240;
      parts.push(`<text x="${rx + rw / 2 - 12}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill:${C.fg}">BF16 State Memory at n = ${oN.textContent}</text>`);
      const maxMem = Math.max(kvBytes, stBytes, 1e6) * 1.15;
      const logMax = Math.log10(maxMem), logMin = 6; // 1 MB base
      const bwFn = bytes => Math.max(8, ((Math.log10(Math.max(bytes, 1e6)) - logMin) / Math.max(0.5, logMax - logMin)) * rw);
      const wKV = bwFn(kvBytes), wSt = bwFn(stBytes);
      parts.push(`<text x="${rx}" y="${ry + 24}" font-size="11" style="fill:${C.maroon}">GQA KV-cache (g=${state.g}, L=${state.layers})</text>`);
      parts.push(`<rect x="${rx}" y="${ry + 32}" width="${wKV.toFixed(1)}" height="32" rx="4" fill="${C.maroon}" fill-opacity="0.85"/>`);
      parts.push(`<text x="${rx + 8}" y="${ry + 52}" font-size="11.5" font-weight="600" style="fill:#0b0d12">${fmtMB(kvBytes)}</text>`);

      parts.push(`<text x="${rx}" y="${ry + 104}" font-size="11" style="fill:${C.teal}">Linear state S<tspan baseline-shift="sub" font-size="8">t</tspan> (H<tspan baseline-shift="sub" font-size="8">q</tspan>=${state.hq}, d×d)</text>`);
      parts.push(`<rect x="${rx}" y="${ry + 112}" width="${wSt.toFixed(1)}" height="32" rx="4" fill="${C.teal}" fill-opacity="0.85"/>`);
      parts.push(`<text x="${rx + 8}" y="${ry + 132}" font-size="11.5" font-weight="600" style="fill:#0b0d12">${fmtMB(stBytes)}</text>`);

      parts.push(`<rect x="${rx}" y="${ry + 166}" width="${rw}" height="46" rx="5" fill="#10141d" stroke="${C.yellow}"/>`);
      parts.push(`<text x="${rx + rw / 2}" y="${ry + 185}" text-anchor="middle" font-size="11" style="fill:${C.yellow}">Memory crossover: n<tspan baseline-shift="sub" font-size="8">mem</tspan> = ${Math.round(nMem)} tokens</text>`);
      parts.push(`<text x="${rx + rw / 2}" y="${ry + 203}" text-anchor="middle" font-size="10.5" style="fill:${C.muted}">Log-scaled bar widths (1 MB floor)</text>`);
      parts.push('</svg>');
      svgBox.innerHTML = parts.join('');

      readout.innerHTML = [
        `<div class="big">${ratio.toFixed(1)}× <span style="font-size:0.95rem;color:${C.muted};font-family:var(--sans)">FLOP ratio</span></div>`,
        `<p>At <i>n</i> = ${state.n.toLocaleString('en-US')} and <i>d</i> = ${state.d}, <i>Q</i>(<i>K</i><sup>⊤</sup><i>V</i>) cuts per-head matmul FLOPs by <i>n</i> / <i>d</i> = <strong>${ratio.toFixed(1)}×</strong> (unmasked exact identity).</p>`,
        '<dl>',
        `<dt>(<i>QK</i><sup>⊤</sup>)<i>V</i> FLOPs</dt><dd style="color:${C.red}">${fmtSciHtml(flopsQ)}</dd>`,
        `<dt><i>Q</i>(<i>K</i><sup>⊤</sup><i>V</i>) FLOPs</dt><dd style="color:${C.teal}">${fmtSciHtml(flopsL)}</dd>`,
        `<dt>GQA KV-cache</dt><dd style="color:${C.maroon}">${fmtMB(kvBytes)}</dd>`,
        `<dt>Recurrent state <i>S</i><sub>t</sub></dt><dd style="color:${C.teal}">${fmtMB(stBytes)} (${memRatio.toFixed(1)}× smaller)</dd>`,
        `<dt><i>n</i><sub>mem</sub> crossover</dt><dd style="color:${C.yellow}">${Math.round(nMem)} tokens</dd>`,
        '</dl>',
        `<p style="font-size:12.5px">Causal linear attention tracks running state <i>S</i><sub>t</sub> = <i>G</i><sub>t</sub> ⊙ <i>S</i><sub>t-1</sub> + <i>v</i><sub>t</sub><i>k</i><sub>t</sub><sup>⊤</sup> per query head (no KV growth past <i>n</i><sub>mem</sub>).</p>`,
      ].join('');
    }

    function renderTok() {
      oBody.textContent = state.nBodyB.toFixed(1);
      oH.textContent = String(state.h);

      const p77 = D.tokenizer.p77_rows.filter(r => r.lang === state.lang);
      const mult = state.tied ? 1 : 2;
      const nBody = state.nBodyB * 1e9;
      const embPct = v => (100 * mult * v * state.h) / (nBody + mult * v * state.h);

      const W = 680, H = 300;
      const x0 = 60, y0 = 40, w = 270, h = 204;
      const v0 = 40000, v1 = 280000;
      const yMax = Math.max(30, Math.ceil(embPct(262144) / 10) * 10 + 5);
      const Xv = v => x0 + ((v - v0) / (v1 - v0)) * w;
      const Yp = p => y0 + h - (p / yMax) * h;

      const parts = [];
      parts.push(`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Vocabulary embedding share and multilingual fertility comparison">`);
      parts.push(`<rect x="0" y="0" width="${W}" height="${H}" rx="6" fill="${C.panel}" stroke="${C.line}"/>`);
      parts.push(`<text x="${x0 + w / 2}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill:${C.fg}">Embedding Share (${state.tied ? 'Tied' : 'Untied'}, ${state.nBodyB.toFixed(1)}B body)</text>`);
      for (let p = 0; p <= yMax; p += Math.max(10, Math.round(yMax / 4 / 5) * 5)) {
        const py = Yp(p);
        parts.push(`<line x1="${x0}" y1="${py.toFixed(1)}" x2="${x0 + w}" y2="${py.toFixed(1)}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${x0 - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${C.dim}">${p}%</text>`);
      }
      [50000, 128256, 200000, 262144].forEach(vv => {
        const px = Xv(vv);
        parts.push(`<line x1="${px.toFixed(1)}" y1="${y0}" x2="${px.toFixed(1)}" y2="${y0 + h}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${px.toFixed(1)}" y="${y0 + h + 14}" text-anchor="middle" font-size="10" style="fill:${C.dim}">${Math.round(vv / 1000)}k</text>`);
      });
      parts.push(`<line x1="${x0}" y1="${y0 + h}" x2="${x0 + w}" y2="${y0 + h}" stroke="${C.muted}"/>`);
      parts.push(`<line x1="${x0}" y1="${y0}" x2="${x0}" y2="${y0 + h}" stroke="${C.muted}"/>`);

      const curve = [];
      for (let vv = 50000; vv <= 270000; vv += 10000) curve.push(`${Xv(vv).toFixed(1)},${Yp(embPct(vv)).toFixed(1)}`);
      parts.push(`<polyline fill="none" stroke="${C.maroon}" stroke-width="2.4" points="${curve.join(' ')}"/>`);

      const tCols = { Llama3: C.teal, 'Mistral (S)': C.gold, Qwen3: C.blue, Gemma3: C.purple };
      p77.forEach(r => {
        const px = Xv(r.vocab), py = Yp(embPct(r.vocab));
        parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4.8" fill="${tCols[r.tokenizer]}" stroke="${C.panel}" stroke-width="1.2"/>`);
      });
      parts.push(`<text x="${x0 + w / 2}" y="${H - 14}" text-anchor="middle" font-size="11" style="fill:${C.muted}">Vocabulary size V (tokens)</text>`);

      // Right chart: p. 77 fertility bars for selected language
      parts.push(`<line x1="356" y1="20" x2="356" y2="${H - 18}" stroke="${C.line}"/>`);
      const rx = 406, ry = 40, rw = 248, rh = 204;
      const yf0 = 1.0, yf1 = 2.6;
      const Yf = v => ry + rh - ((v - yf0) / (yf1 - yf0)) * rh;
      parts.push(`<text x="${rx + rw / 2}" y="22" text-anchor="middle" font-size="12" font-weight="600" style="fill:${C.fg}">${esc(state.lang)} Fertility (p. 77, lower is better)</text>`);
      [1.0, 1.4, 1.8, 2.2, 2.6].forEach(v => {
        const py = Yf(v);
        parts.push(`<line x1="${rx}" y1="${py.toFixed(1)}" x2="${rx + rw}" y2="${py.toFixed(1)}" stroke="${C.grid}"/>`);
        parts.push(`<text x="${rx - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10" style="fill:${C.dim}">${v.toFixed(1)}</text>`);
      });
      parts.push(`<line x1="${rx}" y1="${ry + rh}" x2="${rx + rw}" y2="${ry + rh}" stroke="${C.muted}"/>`);
      const bw = 42, gap = 16;
      p77.forEach((r, i) => {
        const bx = rx + 12 + i * (bw + gap);
        const by = Yf(r.fertility);
        const bh = Math.max(3, Yf(1.0) - by);
        const col = tCols[r.tokenizer];
        parts.push(`<rect x="${bx}" y="${by.toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="3" fill="${col}" fill-opacity="0.86"/>`);
        parts.push(`<text x="${bx + bw / 2}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" style="fill:${col}">${r.fertility.toFixed(2)}</text>`);
        parts.push(`<text x="${bx + bw / 2}" y="${ry + rh + 14}" text-anchor="middle" font-size="9.8" style="fill:${C.muted}">${esc(r.tokenizer.replace(' (S)', ''))}</text>`);
      });
      parts.push(`<text x="${rx + rw / 2}" y="${H - 14}" text-anchor="middle" font-size="11" style="fill:${C.muted}">6ND cost below assumes 1T words</text>`);
      parts.push('</svg>');
      svgBox.innerHTML = parts.join('');

      const rowsHtml = p77.map(r => {
        const totN = nBody + mult * r.vocab * state.h;
        const pct = (100 * mult * r.vocab * state.h) / totN;
        const c1T = 6 * totN * (1e12 * r.fertility);
        return `<dt>${esc(r.tokenizer)}</dt><dd style="color:${tCols[r.tokenizer]}">${r.fertility.toFixed(2)} tok/w · ${pct.toFixed(1)}% emb · ${fmtSciHtml(c1T)}</dd>`;
      }).join('');
      const best = p77.reduce((a, b) => (a.fertility < b.fertility ? a : b));
      readout.innerHTML = [
        `<div class="big">${esc(best.tokenizer)} <span style="font-size:0.95rem;color:${C.muted};font-family:var(--sans)">lowest ${esc(state.lang)}</span></div>`,
        `<p>On ${esc(state.lang)} Wikipedia (p. 77), <strong>${esc(best.tokenizer)}</strong> achieves ${best.fertility.toFixed(2)} tokens/word (${(best.pcw * 100).toFixed(1)}% continued words). Larger vocab shrinks sequence length <i>D</i> while expanding embedding parameters.</p>`,
        `<dl>${rowsHtml}</dl>`,
        `<p style="font-size:12.5px">Embedding share shrinks as <i>N</i><sub>body</sub> grows: slide <i>N</i><sub>body</sub> toward 70B to see why large models afford 256k+ vocabularies easily.</p>`,
      ].join('');
    }

    function update() {
      const isAttn = state.mode === 'attn';
      bAttn.setAttribute('aria-pressed', isAttn ? 'true' : 'false');
      bAttn.classList.toggle('on', isAttn);
      bTok.setAttribute('aria-pressed', !isAttn ? 'true' : 'false');
      bTok.classList.toggle('on', !isAttn);

      bTied.setAttribute('aria-pressed', state.tied ? 'true' : 'false');
      bTied.classList.toggle('on', state.tied);
      bUntied.setAttribute('aria-pressed', !state.tied ? 'true' : 'false');
      bUntied.classList.toggle('on', !state.tied);

      attnCtrl.style.display = isAttn ? '' : 'none';
      tokCtrl.style.display = !isAttn ? '' : 'none';
      tieWrap.style.display = !isAttn ? '' : 'none';
      langLabel.style.display = !isAttn ? '' : 'none';

      if (isAttn) renderAttn();
      else renderTok();
    }

    update();
  }());
}());
