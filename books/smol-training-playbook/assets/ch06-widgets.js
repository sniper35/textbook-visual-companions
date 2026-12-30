/* Interactive SVG widgets for The Smol Training Playbook, Chapter 6.
 *   #w-decontam-eval  N-gram decontamination lab + unbiased pass@k and avg@k SE explorer (pp. 116-119)
 *   #w-chat-template  Hybrid /think vs /no_think chat-template, loss mask, and 6-bug detector (pp. 123-129)
 *
 * Exact mathematical parity with code/ch06_examples.py and window.CH06.
 * Every colored SVG <text> carries inline style="fill: ..." to override companion.css line 218.
 */
(function () {
  'use strict';

  const D = window.CH06;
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

  // Exact JS parity with code/ch06_examples.py
  function passAtKUnbiased(n, c, k) {
    if (n <= 0 || k <= 0 || k > n || c < 0 || c > n) return NaN;
    if (c === 0) return 0;
    if (n - c < k) return 1;
    let fail = 1;
    for (let i = 0; i < k; i++) fail *= (n - c - i) / (n - i);
    return 1 - fail;
  }

  function passAtKNaive(n, c, k) {
    if (n <= 0 || k <= 0 || k > n || c < 0 || c > n) return NaN;
    return 1 - Math.pow(1 - c / n, k);
  }

  function normalizeTokens(text, normalize) {
    if (!text) return [];
    let s = String(text);
    if (normalize) s = s.toLowerCase().replace(/[^\p{L}\p{N}_\s]+/gu, ' ');
    s = s.replace(/\s+/g, ' ').trim();
    return s ? s.split(' ') : [];
  }

  function ngramOverlap(benchText, trainText, n, normalize) {
    const bt = normalizeTokens(benchText, normalize);
    const tt = normalizeTokens(trainText, normalize);
    const bSet = new Set();
    const tSet = new Set();
    for (let i = 0; i <= bt.length - n; i++) bSet.add(bt.slice(i, i + n).join('\u0001'));
    for (let i = 0; i <= tt.length - n; i++) tSet.add(tt.slice(i, i + n).join('\u0001'));
    if (bSet.size === 0) return { bt, tt, shared: 0, benchN: 0, containment: 0, jaccard: 0, hitIdx: new Set(), tooShort: true };
    const hitSet = new Set();
    for (const g of bSet) if (tSet.has(g)) hitSet.add(g);
    const hitIdx = new Set();
    for (let i = 0; i <= bt.length - n; i++) {
      const key = bt.slice(i, i + n).join('\u0001');
      if (hitSet.has(key)) for (let j = i; j < i + n; j++) hitIdx.add(j);
    }
    const union = bSet.size + tSet.size - hitSet.size;
    return {
      bt, tt,
      shared: hitSet.size,
      benchN: bSet.size,
      containment: hitSet.size / bSet.size,
      jaccard: union > 0 ? hitSet.size / union : 0,
      hitIdx,
      tooShort: false,
    };
  }

  function setBtnGroup(btns, activeVal) {
    btns.forEach(b => {
      const on = b.dataset.val === String(activeVal);
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  // ------------------------------------------------------------------ Widget 1: #w-decontam-eval
  (function () {
    const host = document.getElementById('w-decontam-eval');
    if (!host || !D) return;

    const state = {
      tab: 'decontam',
      n: 8,
      tau: 0.10,
      normalize: true,
      pairId: 'edited',
      pn: 16,
      pc: 2,
      pk: 8,
      N: 30,
      p: 0.50,
    };

    host.innerHTML = `
      <div class="widget-head">
        <span class="tag">Explore · Widget 1</span>
        <h3>N-gram Decontamination Lab and Unbiased pass@k / avg@k SE</h3>
      </div>
      <div class="controls">
        <div class="ctrl-row">
          <div class="btn-row" role="group" aria-label="Explorer mode">
            <button type="button" id="w1-tab-dec" data-val="decontam" class="on" aria-pressed="true">Decontamination Lab</button>
            <button type="button" id="w1-tab-pk" data-val="passk" aria-pressed="false">pass@k &amp; avg@k SE</button>
          </div>
        </div>
        <div id="w1-ctrl-dec" class="ctrl-grid" style="margin-top:10px;">
          <div style="display:flex;flex-wrap:wrap;gap:12px 20px;align-items:center;">
            <div>
              <span style="font-size:12px;color:var(--muted);margin-right:6px;">n-gram size:</span>
              <span class="btn-row" id="w1-n-grp" role="group" aria-label="n-gram size">
                ${D.decontam.nGrid.map(v => `<button type="button" id="w1-n-${v}" data-val="${v}" class="${v === 8 ? 'on' : ''}" aria-pressed="${v === 8}">${v}</button>`).join('')}
              </span>
            </div>
            <div>
              <span style="font-size:12px;color:var(--muted);margin-right:6px;">Normalize:</span>
              <span class="btn-row" id="w1-norm-grp" role="group" aria-label="Token normalization">
                <button type="button" id="w1-norm-1" data-val="1" class="on" aria-pressed="true">Lower + strip punct</button>
                <button type="button" id="w1-norm-0" data-val="0" aria-pressed="false">Raw tokens</button>
              </span>
            </div>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;">
            <label for="w1-tau" style="display:flex;align-items:center;gap:10px;min-width:260px;">
              <span>Threshold <i>τ</i>: <b id="w1-tau-val">0.10</b></span>
              <input id="w1-tau" type="range" min="0.05" max="1.00" step="0.05" value="0.10">
            </label>
            <div class="btn-row" id="w1-pair-grp" role="group" aria-label="Showcase pair">
              ${D.decontam.showcase.map(sp => `<button type="button" id="w1-pair-${sp.id}" data-val="${sp.id}" class="${sp.id === 'edited' ? 'on' : ''}" aria-pressed="${sp.id === 'edited'}">${esc(sp.label)}</button>`).join('')}
            </div>
          </div>
        </div>
        <div id="w1-ctrl-pk" class="ctrl-grid" style="margin-top:10px;display:none;">
          <div class="btn-row" id="w1-preset-grp" role="group" aria-label="Benchmark presets">
            <button type="button" id="w1-pre-aime" data-val="aime" aria-pressed="false">AIME25 (N=30, k=64)</button>
            <button type="button" id="w1-pre-lcb" data-val="lcb" aria-pressed="false">LCB v4 (N=100, k=16)</button>
            <button type="button" id="w1-pre-gpqa" data-val="gpqa" aria-pressed="false">GPQA-D (N=198, k=8)</button>
            <button type="button" id="w1-pre-if" data-val="ifeval" aria-pressed="false">IFEval (N=541, k=1)</button>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;">
            <label for="w1-pn" style="display:flex;align-items:center;gap:8px;min-width:190px;"><span>Pool <i>n</i>: <b id="w1-pn-val">16</b></span><input id="w1-pn" type="range" min="4" max="64" step="1" value="16"></label>
            <label for="w1-pc" style="display:flex;align-items:center;gap:8px;min-width:190px;"><span>Solves <i>c</i>: <b id="w1-pc-val">2</b></span><input id="w1-pc" type="range" min="0" max="16" step="1" value="2"></label>
            <label for="w1-pk" style="display:flex;align-items:center;gap:8px;min-width:190px;"><span>Draw <i>k</i>: <b id="w1-pk-val">8</b></span><input id="w1-pk" type="range" min="1" max="16" step="1" value="8"></label>
            <label for="w1-N" style="display:flex;align-items:center;gap:8px;min-width:210px;"><span>Prompts <i>N</i>: <b id="w1-N-val">30</b></span><input id="w1-N" type="range" min="10" max="550" step="1" value="30"></label>
            <label for="w1-p" style="display:flex;align-items:center;gap:8px;min-width:190px;"><span>Mean <i>p</i>: <b id="w1-p-val">0.50</b></span><input id="w1-p" type="range" min="0.05" max="0.95" step="0.05" value="0.50"></label>
          </div>
        </div>
      </div>
      <div class="scroll">
        <svg id="w1-svg" viewBox="0 0 880 320" style="width:100%;max-width:880px;display:block;margin:10px auto;background:${COL.bg};border-radius:8px;border:1px solid var(--line);" role="img" aria-label="Interactive decontamination and evaluation variance figure"></svg>
      </div>
      <div id="w1-tok-strip" style="margin:8px 0;padding:10px 12px;border-radius:6px;background:#0e1219;border:1px solid var(--line);font:12.5px/1.6 var(--mono);color:var(--muted);"></div>
      <div class="readout" id="w1-readout"><p></p></div>
    `;

    const svg = host.querySelector('#w1-svg');
    const strip = host.querySelector('#w1-tok-strip');
    const readout = host.querySelector('#w1-readout');
    const ctrlDec = host.querySelector('#w1-ctrl-dec');
    const ctrlPk = host.querySelector('#w1-ctrl-pk');
    const tabBtns = [host.querySelector('#w1-tab-dec'), host.querySelector('#w1-tab-pk')];
    const nBtns = Array.from(host.querySelectorAll('#w1-n-grp button'));
    const normBtns = Array.from(host.querySelectorAll('#w1-norm-grp button'));
    const pairBtns = Array.from(host.querySelectorAll('#w1-pair-grp button'));
    const preBtns = Array.from(host.querySelectorAll('#w1-preset-grp button'));

    function renderDecontam() {
      const curve = D.decontam.curves[String(state.n)];
      const row = curve.reduce((best, r) => Math.abs(r.tau - state.tau) < Math.abs(best.tau - state.tau) ? r : best, curve[0]);
      const pair = D.decontam.showcase.find(p => p.id === state.pairId) || D.decontam.showcase[0];
      const ov = ngramOverlap(pair.bench, pair.train, state.n, state.normalize);
      const flagged = !ov.tooShort && ov.containment >= state.tau;

      // Build SVG: left curve (edited recall & clean FP vs tau), right bars (out of 10 per class).
      const px = 62, py = 36, pw = 420, ph = 224;
      const X = v => px + ((v - 0.05) / 0.95) * pw;
      const Y = v => py + ph - v * ph;
      const editPath = curve.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.tau).toFixed(1)},${Y(r.tp_edit / 10).toFixed(1)}`).join(' ');
      const fpPath = curve.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.tau).toFixed(1)},${Y(r.fp_clean / 10).toFixed(1)}`).join(' ');
      const gridY = [0, 0.2, 0.4, 0.6, 0.8, 1.0].map(v =>
        `<line x1="${px}" y1="${Y(v)}" x2="${px + pw}" y2="${Y(v)}" stroke="${COL.grid}" stroke-width="1"/>` +
        `<text x="${px - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted};">${Math.round(v * 100)}%</text>`
      ).join('');
      const gridX = [0.1, 0.3, 0.5, 0.7, 0.9].map(v =>
        `<line x1="${X(v)}" y1="${py}" x2="${X(v)}" y2="${py + ph}" stroke="${COL.grid}" stroke-width="1"/>` +
        `<text x="${X(v)}" y="${py + ph + 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted};">${v.toFixed(1)}</text>`
      ).join('');

      const bars = [
        { lab: 'Exact leak', v: row.tp_exact, col: COL.ok },
        { lab: 'Edited leak', v: row.tp_edit, col: COL.lr },
        { lab: 'Paraphrase', v: row.tp_para, col: COL.pref },
        { lab: 'Clean FP', v: row.fp_clean, col: COL.spike },
      ];
      const barMarkup = bars.map((b, i) => {
        const by = 68 + i * 50;
        const bw = 188 * (b.v / 10);
        return `
          <text x="536" y="${by + 16}" font-size="12" style="fill:${COL.fg};">${esc(b.lab)}</text>
          <rect x="626" y="${by}" width="188" height="24" rx="4" fill="#181d26"/>
          <rect x="626" y="${by}" width="${bw.toFixed(1)}" height="24" rx="4" fill="${b.col}" fill-opacity="0.86"/>
          <text x="822" y="${by + 16}" font-size="12" font-weight="600" font-family="JetBrains Mono, monospace" style="fill:${b.col};">${b.v}/10</text>
        `;
      }).join('');

      svg.innerHTML = `
        <text x="${px + pw / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${COL.fg};">40-doc corpus curves (n = ${state.n}, normalized)</text>
        ${gridY}${gridX}
        <line x1="${px}" y1="${py + ph}" x2="${px + pw}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${px}" y1="${py}" x2="${px}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <path d="${editPath}" fill="none" stroke="${COL.lr}" stroke-width="2.6"/>
        <path d="${fpPath}" fill="none" stroke="${COL.spike}" stroke-width="2.2" stroke-dasharray="5 4"/>
        <line x1="${X(row.tau)}" y1="${py}" x2="${X(row.tau)}" y2="${py + ph}" stroke="${COL.hi}" stroke-width="1.8" stroke-dasharray="4 3"/>
        <circle cx="${X(row.tau)}" cy="${Y(row.tp_edit / 10)}" r="4.5" fill="${COL.lr}"/>
        <circle cx="${X(row.tau)}" cy="${Y(row.fp_clean / 10)}" r="4.5" fill="${COL.spike}"/>
        <text x="${px + pw / 2}" y="${py + ph + 38}" text-anchor="middle" font-size="12" style="fill:${COL.muted};">Containment threshold τ</text>
        <line x1="${px + 6}" y1="${py + 10}" x2="${px + 22}" y2="${py + 10}" stroke="${COL.lr}" stroke-width="2.4"/>
        <text x="${px + 26}" y="${py + 14}" font-size="11" style="fill:${COL.lr};">Edited recall</text>
        <line x1="${px + 106}" y1="${py + 10}" x2="${px + 122}" y2="${py + 10}" stroke="${COL.spike}" stroke-width="2.2" stroke-dasharray="4 3"/>
        <text x="${px + 126}" y="${py + 14}" font-size="11" style="fill:${COL.spike};">Clean FP</text>
        <rect x="518" y="34" width="346" height="254" rx="8" fill="${COL.panel}" stroke="#272e3a" stroke-width="1.2"/>
        <text x="691" y="54" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${COL.fg};">Flagged counts at τ = ${row.tau.toFixed(2)}</text>
        ${barMarkup}
        <text x="691" y="274" text-anchor="middle" font-size="11" style="fill:${COL.muted};">Synthetic 40-doc stand-in (normalized corpus)</text>
      `;

      // Live highlighted token strip for selected pair (supports both raw & normalized!)
      const toksHtml = ov.bt.map((tok, idx) => {
        const hit = ov.hitIdx.has(idx);
        const bg = hit ? 'rgba(252,98,85,0.28)' : 'transparent';
        const col = hit ? COL.spike : COL.fg;
        return `<span style="padding:1px 4px;border-radius:3px;background:${bg};color:${col};">${esc(tok)}</span>`;
      }).join(' ');
      strip.style.display = 'block';
      strip.innerHTML = `<div style="margin-bottom:4px;color:${COL.muted};">Benchmark prompt tokens (${esc(pair.label)}, ${state.normalize ? 'normalized' : 'raw'}): <b style="color:${flagged ? COL.spike : COL.ok};">${flagged ? 'Flagged' : 'Pass'}</b></div><div>${toksHtml}</div>`;

      const statusNote = !state.normalize
        ? 'Corpus curves above remain normalized; token highlight and containment below use raw unnormalized tokens.'
        : 'Corpus curves and token highlight both match checks/ch06_checks.py.';
      readout.innerHTML = `<p><b>${esc(pair.label)}</b> at <i>n</i> = ${state.n}, <i>τ</i> = ${state.tau.toFixed(2)}: shared <b>${ov.shared}/${ov.benchN}</b> <i>n</i>-grams, containment = <b>${(100 * ov.containment).toFixed(1)}%</b>, Jaccard = <b>${(100 * ov.jaccard).toFixed(1)}%</b>. On the 40-doc normalized corpus: exact ${row.tp_exact}/10, edited ${row.tp_edit}/10, paraphrase ${row.tp_para}/10, clean FP ${row.fp_clean}/10. ${statusNote}</p>`;
    }

    function renderPassK() {
      const n = state.pn, c = Math.min(state.pc, n), k = Math.min(state.pk, n);
      const px = 66, py = 36, pw = 450, ph = 224;
      const X = v => px + ((v - 1) / Math.max(1, n - 1)) * pw;
      const Y = v => py + ph - v * ph;

      let uPts = [], nPts = [];
      for (let i = 1; i <= n; i++) {
        uPts.push(`${i === 1 ? 'M' : 'L'}${X(i).toFixed(1)},${Y(passAtKUnbiased(n, c, i)).toFixed(1)}`);
        nPts.push(`${i === 1 ? 'M' : 'L'}${X(i).toFixed(1)},${Y(passAtKNaive(n, c, i)).toFixed(1)}`);
      }
      const uVal = passAtKUnbiased(n, c, k);
      const nVal = passAtKNaive(n, c, k);
      const gap = uVal - nVal;

      const se1 = Math.sqrt(state.p * (1 - state.p) / state.N);
      const sek = Math.sqrt(state.p * (1 - state.p) / (state.N * k));
      const ci95 = 1.96 * sek;

      const gridY = [0, 0.25, 0.5, 0.75, 1.0].map(v =>
        `<line x1="${px}" y1="${Y(v)}" x2="${px + pw}" y2="${Y(v)}" stroke="${COL.grid}" stroke-width="1"/>` +
        `<text x="${px - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted};">${v.toFixed(2)}</text>`
      ).join('');
      const xStep = Math.max(1, Math.round(n / 4));
      const xt = [1];
      for (let v = xStep; v < n; v += xStep) xt.push(v);
      if (xt[xt.length - 1] !== n) xt.push(n);
      const gridX = xt.map(v =>
        `<text x="${X(v)}" y="${py + ph + 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted};">${v}</text>`
      ).join('');

      const seMax = Math.max(0.10, se1 * 1.15);
      const bW = v => Math.min(200, (v / seMax) * 200);

      svg.innerHTML = `
        <text x="${px + pw / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${COL.fg};">Unbiased vs naive pass@k (n = ${n}, c = ${c})</text>
        ${gridY}${gridX}
        <line x1="${px}" y1="${py + ph}" x2="${px + pw}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <line x1="${px}" y1="${py}" x2="${px}" y2="${py + ph}" stroke="${COL.axis}" stroke-width="1.3"/>
        <path d="${uPts.join(' ')}" fill="none" stroke="${COL.cand}" stroke-width="2.6"/>
        <path d="${nPts.join(' ')}" fill="none" stroke="${COL.base}" stroke-width="2.2" stroke-dasharray="6 4"/>
        <line x1="${X(k)}" y1="${Y(uVal)}" x2="${X(k)}" y2="${Y(nVal)}" stroke="${COL.spike}" stroke-width="2.5"/>
        <circle cx="${X(k)}" cy="${Y(uVal)}" r="5" fill="${COL.cand}"/>
        <circle cx="${X(k)}" cy="${Y(nVal)}" r="5" fill="${COL.base}"/>
        <text x="${px + pw / 2}" y="${py + ph + 38}" text-anchor="middle" font-size="12" style="fill:${COL.muted};">Samples drawn k (without replacement)</text>
        <line x1="${px + 8}" y1="${py + 12}" x2="${px + 24}" y2="${py + 12}" stroke="${COL.cand}" stroke-width="2.6"/>
        <text x="${px + 28}" y="${py + 16}" font-size="11" style="fill:${COL.cand};">Unbiased</text>
        <line x1="${px + 86}" y1="${py + 12}" x2="${px + 102}" y2="${py + 12}" stroke="${COL.base}" stroke-width="2.2" stroke-dasharray="5 3"/>
        <text x="${px + 106}" y="${py + 16}" font-size="11" style="fill:${COL.base};">Naive plug-in</text>
        <rect x="546" y="34" width="318" height="254" rx="8" fill="${COL.panel}" stroke="#272e3a" stroke-width="1.2"/>
        <text x="705" y="56" text-anchor="middle" font-size="12.5" font-weight="600" style="fill:${COL.fg};">avg@k SE (N = ${state.N}, p = ${state.p.toFixed(2)})</text>
        <text x="566" y="96" font-size="11.5" style="fill:${COL.spike};">avg@1 within SE</text>
        <rect x="566" y="106" width="${bW(se1).toFixed(1)}" height="20" rx="4" fill="${COL.spike}" fill-opacity="0.82"/>
        <text x="${574 + bW(se1)}" y="121" font-size="11.5" font-family="JetBrains Mono, monospace" style="fill:${COL.spike};">${(100 * se1).toFixed(2)} pp</text>
        <text x="566" y="156" font-size="11.5" style="fill:${COL.cand};">avg@${k} within SE</text>
        <rect x="566" y="166" width="${Math.max(2, bW(sek)).toFixed(1)}" height="20" rx="4" fill="${COL.cand}" fill-opacity="0.85"/>
        <text x="${574 + Math.max(2, bW(sek))}" y="181" font-size="11.5" font-family="JetBrains Mono, monospace" style="fill:${COL.cand};">${(100 * sek).toFixed(2)} pp</text>
        <text x="566" y="216" font-size="11.5" style="fill:${COL.hi};">95% CI (within, k=${k})</text>
        <text x="566" y="238" font-size="13" font-weight="600" font-family="JetBrains Mono, monospace" style="fill:${COL.hi};">±${(100 * ci95).toFixed(2)} pp</text>
        <text x="566" y="266" font-size="11" style="fill:${COL.muted};">Between-prompt max SE = ${(100 * se1).toFixed(2)} pp</text>
      `;

      strip.style.display = 'none';
      readout.innerHTML = `<p>At <i>n</i> = ${n}, <i>c</i> = ${c}, <i>k</i> = ${k}: unbiased pass@${k} = <b>${uVal.toFixed(4)}</b>, naive = <b>${nVal.toFixed(4)}</b>, bias gap = <b>${gap >= 0 ? '+' : ''}${gap.toFixed(4)}</b>. On <i>N</i> = ${state.N} prompts at <i>p</i> = ${state.p.toFixed(2)}, conditional SE(avg@${k}) drops √${k} = ${Math.sqrt(k).toFixed(2)}× to <b>${(100 * sek).toFixed(2)} pp</b>, while fixed-<i>N</i> between-prompt variance does not shrink with <i>k</i>.</p>`;
    }

    function update() {
      if (state.tab === 'decontam') {
        ctrlDec.style.display = 'grid';
        ctrlPk.style.display = 'none';
        renderDecontam();
      } else {
        ctrlDec.style.display = 'none';
        ctrlPk.style.display = 'grid';
        renderPassK();
      }
    }

    tabBtns.forEach(b => b.addEventListener('click', () => {
      state.tab = b.dataset.val;
      setBtnGroup(tabBtns, state.tab);
      update();
    }));
    nBtns.forEach(b => b.addEventListener('click', () => {
      state.n = Number(b.dataset.val);
      setBtnGroup(nBtns, state.n);
      update();
    }));
    normBtns.forEach(b => b.addEventListener('click', () => {
      state.normalize = b.dataset.val === '1';
      setBtnGroup(normBtns, b.dataset.val);
      update();
    }));
    pairBtns.forEach(b => b.addEventListener('click', () => {
      state.pairId = b.dataset.val;
      setBtnGroup(pairBtns, state.pairId);
      update();
    }));
    host.querySelector('#w1-tau').addEventListener('input', e => {
      state.tau = Number(e.target.value);
      host.querySelector('#w1-tau-val').textContent = state.tau.toFixed(2);
      update();
    });

    const pnEl = host.querySelector('#w1-pn');
    const pcEl = host.querySelector('#w1-pc');
    const pkEl = host.querySelector('#w1-pk');
    const NEl = host.querySelector('#w1-N');
    const pEl = host.querySelector('#w1-p');

    function syncSliders() {
      pcEl.max = String(state.pn);
      pkEl.max = String(state.pn);
      if (state.pc > state.pn) state.pc = state.pn;
      if (state.pk > state.pn) state.pk = state.pn;
      pnEl.value = String(state.pn);
      pcEl.value = String(state.pc);
      pkEl.value = String(state.pk);
      NEl.value = String(state.N);
      pEl.value = String(state.p);
      host.querySelector('#w1-pn-val').textContent = String(state.pn);
      host.querySelector('#w1-pc-val').textContent = String(state.pc);
      host.querySelector('#w1-pk-val').textContent = String(state.pk);
      host.querySelector('#w1-N-val').textContent = String(state.N);
      host.querySelector('#w1-p-val').textContent = state.p.toFixed(2);
    }

    pnEl.addEventListener('input', e => { state.pn = Number(e.target.value); setBtnGroup(preBtns, ''); syncSliders(); update(); });
    pcEl.addEventListener('input', e => { state.pc = Number(e.target.value); setBtnGroup(preBtns, ''); syncSliders(); update(); });
    pkEl.addEventListener('input', e => { state.pk = Number(e.target.value); setBtnGroup(preBtns, ''); syncSliders(); update(); });
    NEl.addEventListener('input', e => { state.N = Number(e.target.value); setBtnGroup(preBtns, ''); syncSliders(); update(); });
    pEl.addEventListener('input', e => { state.p = Number(e.target.value); setBtnGroup(preBtns, ''); syncSliders(); update(); });

    const presets = {
      aime: { pn: 64, pc: 8, pk: 64, N: 30, p: 0.50 },
      lcb: { pn: 16, pc: 3, pk: 16, N: 100, p: 0.50 },
      gpqa: { pn: 8, pc: 2, pk: 8, N: 198, p: 0.50 },
      ifeval: { pn: 16, pc: 10, pk: 1, N: 541, p: 0.50 },
    };
    preBtns.forEach(b => b.addEventListener('click', () => {
      const pr = presets[b.dataset.val];
      if (!pr) return;
      Object.assign(state, pr);
      setBtnGroup(preBtns, b.dataset.val);
      syncSliders();
      update();
    }));

    syncSliders();
    update();
  })();

  // ------------------------------------------------------------------ Widget 2: #w-chat-template
  (function () {
    const host = document.getElementById('w-chat-template');
    if (!host || !D) return;

    const DEFAULT_SYS = D.chatDemo.defaultSystem;
    const PERSONA = 'You are a vampire technologist';
    const MSGS_1 = [
      { role: 'user', content: 'Set up my phone?' },
      { role: 'assistant', thinking: 'Check Wi-Fi, account sign-in, and backups first.', content: 'Of course, even as a vampire, setup can be tricky.' },
    ];
    const MSGS_3 = [
      { role: 'user', content: 'Compute 17 * 24 quickly.' },
      { role: 'assistant', thinking: '17 * 20 = 340 and 17 * 4 = 68. Sum = 408.', content: '17 times 24 equals 408.' },
      { role: 'user', content: 'Now subtract 59.' },
      { role: 'assistant', thinking: '408 - 60 = 348, add 1 back = 349.', content: '408 minus 59 equals 349.' },
      { role: 'user', content: 'Divide 349 by 5.' },
      { role: 'assistant', thinking: '5 * 69 = 345, remainder = 4.', content: 'Quotient 69 with remainder 4.' },
    ];

    const state = {
      thinking: true,
      turns: 3,
      stripPrior: false,
      customNone: false,
      bug: 'clean',
    };

    function buildRendered() {
      const msgs = state.turns === 1 ? MSGS_1 : MSGS_3;
      const modeTag = state.thinking ? '/think' : '/no_think';
      const inst = state.customNone ? DEFAULT_SYS : PERSONA;
      const spans = [];
      let bos = '';
      if (state.bug === 'dup_bos') {
        bos = '<|begin_of_text|><|begin_of_text|>';
        spans.push({ kind: 'bos', label: 'BOS×2', text: bos, mask: 0, col: COL.spike });
      }
      const sysTxt = `<|im_start|>system\n### Metadata\nReasoning Mode: ${modeTag}\n### Custom Instructions\n${inst}<|im_end|>`;
      spans.push({
        kind: 'system',
        label: state.customNone ? 'sys×' : 'sys',
        fullLabel: state.customNone ? 'System (custom_instructions dropped)' : 'System + Metadata + Mode',
        text: sysTxt,
        mask: 0,
        col: state.customNone ? COL.spike : COL.data,
      });

      msgs.forEach((m, i) => {
        const isLast = i === msgs.length - 1;
        const isTrailBug = state.bug === 'trailing_ws' && m.role === 'assistant' && i === 1;
        const roleHdr = isTrailBug
          ? `\n<|im_start|>assistant  \n`
          : `\n<|im_start|>${m.role}\n`;
        spans.push({
          kind: 'hdr',
          label: isTrailBug ? 'tag×' : 'tag',
          fullLabel: isTrailBug ? `${m.role} tag (trailing spaces)` : `${m.role} tag`,
          text: roleHdr,
          mask: 0,
          col: isTrailBug ? COL.spike : COL.muted,
        });
        if (m.role === 'assistant') {
          const keep = !state.stripPrior || isLast;
          const tIdx = Math.floor(i / 2) + 1;
          if (state.bug === 'empty_think' && state.thinking && isLast) {
            spans.push({ kind: 'think', label: '∅th', fullLabel: `Empty <think></think> T${tIdx}`, text: '<think>\n</think>\n', mask: 1, col: COL.spike });
          } else if (state.thinking && keep) {
            const unclosed = state.bug === 'unclosed_think' && isLast;
            const thTxt = unclosed
              ? `<think>\n${m.thinking}\n`
              : `<think>\n${m.thinking}\n</think>\n`;
            spans.push({
              kind: 'think',
              label: unclosed ? 'th×' : `th${tIdx}`,
              fullLabel: unclosed ? `Unclosed <think> T${tIdx}` : `<think> block T${tIdx}`,
              text: thTxt,
              mask: 1,
              col: unclosed ? COL.spike : COL.cand,
            });
          } else if (!state.thinking) {
            const unclosed = state.bug === 'unclosed_think' && isLast;
            spans.push({
              kind: 'empty_think',
              label: unclosed ? 'th×' : '∅th',
              fullLabel: unclosed ? 'Unclosed <think> in /no_think' : 'Empty <think></think> (/no_think)',
              text: unclosed ? '<think>\n' : '<think>\n</think>\n',
              mask: 1,
              col: unclosed ? COL.spike : COL.base,
            });
          }
          const endTok = (state.bug === 'missing_eos' && isLast) ? '' : '<|im_end|>';
          spans.push({ kind: 'asst', label: `A${tIdx}`, fullLabel: `Assistant answer T${tIdx}`, text: m.content, mask: 1, col: COL.ok });
          if (endTok) {
            spans.push({ kind: 'eos', label: 'eos', fullLabel: 'Assistant EOS (<|im_end|>)', text: endTok, mask: 1, col: COL.ok });
          }
        } else {
          const uIdx = Math.floor(i / 2) + 1;
          spans.push({ kind: 'user', label: `U${uIdx}`, fullLabel: `User message T${uIdx}`, text: m.content, mask: 0, col: COL.pref });
          spans.push({ kind: 'eos_u', label: 'end', fullLabel: 'User turn end (<|im_end|>)', text: '<|im_end|>', mask: 0, col: COL.muted });
        }
      });

      const rendered = spans.map(sp => sp.text).join('');
      // Exact parity with code/ch06_examples.py:lint_rendered_chat
      const issues = [];
      if (!rendered.includes('<|im_start|>system') || !rendered.includes(PERSONA)) issues.push('custom_instructions_dropped');
      if (rendered.startsWith('<|begin_of_text|><|begin_of_text|>')) issues.push('duplicate_bos');
      if (!rendered.replace(/\n+$/, '').endsWith('<|im_end|>')) issues.push('missing_eos');
      if (/<\|im_start\|>(system|user|assistant)[ \t]+\n/.test(rendered)) issues.push('trailing_role_whitespace');
      if (/<\|im_end\|>[ \t]+\n/.test(rendered)) issues.push('trailing_eos_whitespace');
      const opens = (rendered.match(/<think>/g) || []).length;
      const closes = (rendered.match(/<\/think>/g) || []).length;
      if (opens !== closes) issues.push('unclosed_think_tag');
      const blocks = [];
      const re = /<think>([\s\S]*?)<\/think>/g;
      let match;
      while ((match = re.exec(rendered)) !== null) blocks.push(match[1]);
      if (state.thinking) {
        if (blocks.some(b => b.trim() === '')) issues.push('empty_think_in_think_mode');
        if (blocks.length === 0) issues.push('missing_think_in_think_mode');
      } else {
        if (blocks.some(b => b.trim() !== '')) issues.push('nonempty_think_in_no_think_mode');
      }
      return { spans, rendered, issues };
    }

    host.innerHTML = `
      <div class="widget-head">
        <span class="tag">Explore · Widget 2</span>
        <h3>Hybrid Chat-Template Renderer, Loss Mask, and 6-Bug Linter</h3>
      </div>
      <div class="controls">
        <div style="display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;">
          <div>
            <span style="font-size:12px;color:var(--muted);margin-right:6px;">Mode:</span>
            <span class="btn-row" id="w2-mode-grp" role="group" aria-label="Reasoning mode">
              <button type="button" id="w2-m-think" data-val="1" class="on" aria-pressed="true">/think</button>
              <button type="button" id="w2-m-nothink" data-val="0" aria-pressed="false">/no_think</button>
            </span>
          </div>
          <div>
            <span style="font-size:12px;color:var(--muted);margin-right:6px;">Turns:</span>
            <span class="btn-row" id="w2-turn-grp" role="group" aria-label="Dialogue turns">
              <button type="button" id="w2-t-1" data-val="1" aria-pressed="false">1 turn</button>
              <button type="button" id="w2-t-3" data-val="3" class="on" aria-pressed="true">3 turns</button>
            </span>
          </div>
          <div>
            <span style="font-size:12px;color:var(--muted);margin-right:6px;">History:</span>
            <span class="btn-row" id="w2-hist-grp" role="group" aria-label="History stripping">
              <button type="button" id="w2-h-keep" data-val="0" class="on" aria-pressed="true">Retain &lt;think&gt;</button>
              <button type="button" id="w2-h-strip" data-val="1" aria-pressed="false">Strip prior &lt;think&gt;</button>
            </span>
          </div>
          <div>
            <span style="font-size:12px;color:var(--muted);margin-right:6px;">custom_instructions:</span>
            <span class="btn-row" id="w2-ci-grp" role="group" aria-label="Custom instructions">
              <button type="button" id="w2-ci-ok" data-val="0" class="on" aria-pressed="true">Vampire persona</button>
              <button type="button" id="w2-ci-none" data-val="1" aria-pressed="false">None (SmolLM3 bug)</button>
            </span>
          </div>
        </div>
        <div style="margin-top:8px;">
          <span style="font-size:12px;color:var(--muted);margin-right:6px;">Inject bug:</span>
          <span class="btn-row" id="w2-bug-grp" role="group" aria-label="Bug injector">
            <button type="button" id="w2-b-clean" data-val="clean" class="on" aria-pressed="true">Clean</button>
            <button type="button" id="w2-b-empty" data-val="empty_think" aria-pressed="false">Empty &lt;think&gt;</button>
            <button type="button" id="w2-b-bos" data-val="dup_bos" aria-pressed="false">Duplicate BOS</button>
            <button type="button" id="w2-b-eos" data-val="missing_eos" aria-pressed="false">Missing EOS</button>
            <button type="button" id="w2-b-ws" data-val="trailing_ws" aria-pressed="false">Trailing space</button>
            <button type="button" id="w2-b-unc" data-val="unclosed_think" aria-pressed="false">Unclosed &lt;think&gt;</button>
          </span>
        </div>
      </div>
      <div class="scroll">
        <svg id="w2-svg" viewBox="0 0 880 220" style="width:100%;max-width:880px;display:block;margin:10px auto;background:${COL.bg};border-radius:8px;border:1px solid var(--line);" role="img" aria-label="Interactive chat template span layout and loss mask"></svg>
      </div>
      <pre id="w2-pre" style="margin:8px 0;padding:10px 12px;border-radius:6px;background:#0e1219;border:1px solid var(--line);font:12px/1.5 var(--mono);color:var(--fg);white-space:pre-wrap;overflow-x:auto;"></pre>
      <div class="readout" id="w2-readout"><p></p></div>
    `;

    const svg = host.querySelector('#w2-svg');
    const pre = host.querySelector('#w2-pre');
    const readout = host.querySelector('#w2-readout');
    const modeBtns = Array.from(host.querySelectorAll('#w2-mode-grp button'));
    const turnBtns = Array.from(host.querySelectorAll('#w2-turn-grp button'));
    const histBtns = Array.from(host.querySelectorAll('#w2-hist-grp button'));
    const ciBtns = Array.from(host.querySelectorAll('#w2-ci-grp button'));
    const bugBtns = Array.from(host.querySelectorAll('#w2-bug-grp button'));

    function update() {
      const { spans, rendered, issues } = buildRendered();
      const totalChars = Math.max(1, rendered.length);
      const supChars = spans.filter(s => s.mask === 1).reduce((a, b) => a + b.text.length, 0);
      const supPct = (100 * supChars) / totalChars;

      // Also compute retained baseline chars for context savings readout.
      const saveKeep = state.stripPrior;
      state.stripPrior = false;
      const keepChars = buildRendered().rendered.length;
      state.stripPrior = true;
      const stripChars = buildRendered().rendered.length;
      state.stripPrior = saveKeep;
      const savedChars = keepChars - stripChars;

      // Render horizontal span strip + loss-mask bar on SVG (width 840 from x=20 to 860).
      let curX = 20;
      const barW = 840;
      const blocks = spans.map(sp => {
        const w = Math.max(4, (sp.text.length / totalChars) * barW);
        const x = curX;
        curX += w;
        const minW = Math.max(32, sp.label.length * 6.8 + 8);
        const showLbl = w >= minW;
        const tip = esc(sp.fullLabel || sp.label);
        return `
          <rect x="${x.toFixed(1)}" y="56" width="${Math.max(2, w - 1.5).toFixed(1)}" height="54" rx="4" fill="${sp.col}" fill-opacity="0.82"><title>${tip}</title></rect>
          ${showLbl ? `<text x="${(x + w / 2).toFixed(1)}" y="87" text-anchor="middle" font-size="10.2" font-weight="600" style="fill:#080b10;">${esc(sp.label)}</text>` : ''}
          <rect x="${x.toFixed(1)}" y="118" width="${Math.max(2, w - 1.5).toFixed(1)}" height="22" rx="3" fill="${sp.mask ? COL.ok : '#252a34'}"/>
          ${w >= 20 ? `<text x="${(x + w / 2).toFixed(1)}" y="133" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" style="fill:${sp.mask ? '#07140c' : COL.muted};">${sp.mask}</text>` : ''}
        `;
      }).join('');

      const badgeCol = issues.length === 0 ? COL.ok : COL.spike;
      const badgeTxt = issues.length === 0 ? 'Lint pass: 0 issues' : `Lint caught (${issues.length}): ${issues.join(', ')}`;

      svg.innerHTML = `
        <text x="20" y="28" font-size="12.5" font-weight="600" style="fill:${COL.fg};">Rendered character spans (${totalChars} chars; supervised loss = 1 share: ${supPct.toFixed(1)}%)</text>
        <text x="20" y="47" font-size="11" style="fill:${COL.muted};">Top: sys=system, tag=role hdr, th=think, ∅th=empty, A/U=turn, eos/end=close (hover for full) | Bottom: mask (1/0)</text>
        ${blocks}
        <rect x="20" y="158" width="840" height="40" rx="6" fill="${badgeCol}" fill-opacity="0.12" stroke="${badgeCol}" stroke-width="1.4"/>
        <text x="440" y="183" text-anchor="middle" font-size="12" font-weight="600" font-family="JetBrains Mono, monospace" style="fill:${badgeCol};">${esc(badgeTxt)}</text>
      `;

      pre.textContent = rendered;
      const stripMsg = state.thinking && state.turns === 3
        ? ` On this 3-turn /think example, stripping earlier &lt;think&gt; saves <b>${savedChars}</b> chars (${((100 * savedChars) / Math.max(1, keepChars)).toFixed(1)}%).`
        : '';
      readout.innerHTML = `<p>Mode: <b>${state.thinking ? '/think' : '/no_think'}</b>, turns: <b>${state.turns}</b>, history: <b>${state.stripPrior ? 'strip prior &lt;think&gt;' : 'retain all &lt;think&gt;'}</b>, supervised share: <b>${supPct.toFixed(1)}%</b> of chars. Status: <b style="color:${badgeCol};">${issues.length === 0 ? 'clean' : esc(issues.join(', '))}</b>.${stripMsg}</p>`;
    }

    modeBtns.forEach(b => b.addEventListener('click', () => { state.thinking = b.dataset.val === '1'; setBtnGroup(modeBtns, b.dataset.val); update(); }));
    turnBtns.forEach(b => b.addEventListener('click', () => { state.turns = Number(b.dataset.val); setBtnGroup(turnBtns, b.dataset.val); update(); }));
    histBtns.forEach(b => b.addEventListener('click', () => { state.stripPrior = b.dataset.val === '1'; setBtnGroup(histBtns, b.dataset.val); update(); }));
    ciBtns.forEach(b => b.addEventListener('click', () => { state.customNone = b.dataset.val === '1'; setBtnGroup(ciBtns, b.dataset.val); update(); }));
    bugBtns.forEach(b => b.addEventListener('click', () => { state.bug = b.dataset.val; setBtnGroup(bugBtns, b.dataset.val); update(); }));

    update();
  })();
})();
