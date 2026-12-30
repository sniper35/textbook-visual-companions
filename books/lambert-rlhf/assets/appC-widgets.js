/* Lambert, RLHF, Appendix C — interactive and measured figures. Data: window.APPC (assets/appC-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.APPC || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(cur); }; });
    return { get: () => cur, set: v => { cur = v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.v === v))); } };
  }
  // E[max of N standard normals], by quadrature (the same as selection_gain in code/appC_examples.py)
  const erf = x => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
  const eMaxCache = {};
  function eMax(N) {
    if (eMaxCache[N] != null) return eMaxCache[N];
    if (N <= 1) return (eMaxCache[N] = 0);
    let s = 0; const h = 0.004;
    for (let z = -8; z <= 8; z += h) { const pdf = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI), cdf = 0.5 * (1 + erf(z / Math.SQRT2)); s += z * N * pdf * Math.pow(cdf, N - 1) * h; }
    return (eMaxCache[N] = s);
  }

  // ------------------------------------------------------------------ Table 10, with its own noise and the binomial ceiling
  function table10() {
    const el = $('#w-table10'), E = D.ev; if (!el || !E) return;
    const rows = E.table10, cv = E.table_stat.cv14, c4 = E.table_stat.c4;
    const CAT = { 'High Variance': K.pink, 'Stable': K.gold, 'Very Stable': K.teal };
    body(el, `<div class="row"><div class="seg" role="group" aria-label="What to show" data-seg="mode"></div></div>
      <div class="single"><div class="scroll" id="t10-chart"></div></div>
      ${legend([{ color: K.pink, label: 'high variance' }, { color: K.gold, label: 'stable' }, { color: K.teal, label: 'very stable' }])}
      <p class="src" id="t10-note"></p>`);
    const mode = seg(el, 'mode', [['table', 'Table 10 as printed'], ['err', '± the table’s own noise'], ['ceil', 'against the binomial model']], () => draw(),
      new URLSearchParams(location.search).get('mode') || 'table');                      // ?mode=err|ceil, for checking
    function draw() {
      const m = mode.get(), W = 900, rh = 27, T = 30, H = T + rows.length * rh + 40, L = 206, xmax = 2.5, sx = v => L + Math.min(v, xmax) / xmax * 470;
      let g = '';
      for (const v of [0, 0.5, 1, 1.5, 2, 2.5]) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T - 6}" y2="${T + rows.length * rh}" stroke="#1d2029"/><text x="${sx(v)}" y="${T + rows.length * rh + 18}" text-anchor="middle">${v}</text>`;
      g += `<text x="${sx(1.25)}" y="${H - 4}" text-anchor="middle">standard deviation between runs (points)</text>`;
      if (m === 'ceil') g += `<text x="${L + 490}" y="${T - 12}" style="fill:#bbb">n × k · share of coin-flip prompts</text>`;
      rows.forEach((r, i) => {
        const y = T + i * rh, col = CAT[r.cat];
        g += `<text x="${L - 10}" y="${y + rh / 2 + 4}" text-anchor="end">${esc(r.bench)}</text>`;
        g += `<rect x="${L}" y="${y + 5}" width="${sx(r.sd) - L}" height="${rh - 10}" fill="${col}" opacity="0.75"/>`;
        g += `<text x="${(m === 'err' ? sx(r.sd * (1 + 2 * cv)) : sx(r.sd)) + 6}" y="${y + rh / 2 + 4}" style="fill:${col}">${r.sd.toFixed(2)}</text>`;
        if (m === 'err') {
          const lo = r.sd * (1 - 2 * cv), hi = r.sd * (1 + 2 * cv), yc = y + rh / 2;
          g += `<line x1="${sx(lo)}" x2="${sx(hi)}" y1="${yc}" y2="${yc}" stroke="#fff" stroke-width="1.6"/><line x1="${sx(lo)}" x2="${sx(lo)}" y1="${yc - 5}" y2="${yc + 5}" stroke="#fff"/><line x1="${sx(hi)}" x2="${sx(hi)}" y1="${yc - 5}" y2="${yc + 5}" stroke="#fff"/>`;
        }
        if (m === 'ceil') {
          if (r.ceiling != null) {
            const xc = sx(r.ceiling), yc = y + rh / 2;
            g += `<line x1="${xc}" x2="${xc}" y1="${y + 2}" y2="${y + rh - 2}" stroke="#ddd" stroke-width="2.5"/>`;
            if (r.ceiling > xmax) g += `<text x="${xc - 4}" y="${yc - 6}" text-anchor="end" style="fill:#ddd;font-size:12px">${r.ceiling.toFixed(1)} →</text>`;
            g += `<text x="${L + 490}" y="${yc + 4}" style="fill:#ddd">${r.n.toLocaleString('en-US')}${r.k > 1 ? ' × ' + r.k : ''} · ${(100 * r.coinflip_share).toFixed(1)}%</text>`;
          } else g += `<text x="${L + 490}" y="${y + rh / 2 + 4}" style="fill:#777">size ambiguous: not checked</text>`;
        }
      });
      $('#t10-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Table 10 standard deviations">${g}</svg>`;
      $('#t10-note', el).innerHTML = m === 'table'
        ? 'Each value is the standard deviation of 3 runs of a model, averaged over 14 models (Olmo 3; book p. 248). Colour is the book’s category.'
        : m === 'err'
          ? `White bars: ± two standard errors of the table’s own statistic. A 3-run standard deviation averages ${c4.toFixed(3)} of the true value and scatters by ${(100 * E.table_stat.sd_one).toFixed(0)}% around it; averaging 14 models leaves ±${(100 * cv).toFixed(0)}% (closed form, checked by a Monte Carlo of 200,000 tables). Neighbouring rows overlap, and so do the edges of the three groups. Overlapping bars are not a test; comparing two rows directly is: IFEval above ZebraLogic would reverse in ${(100 * E.flips['IFEval > ZebraLogic']).toFixed(1)}% of re-measured tables, ZebraLogic above AIME 24 in ${(100 * E.flips['ZebraLogic > AIME 24 (Avg@32)']).toFixed(0)}%.`
          : 'White ticks: 50/√(nk), the largest standard deviation sampling alone can produce with n prompts and k samples each. Every checked value is below its tick. The right column is the average p(1 − p) the value implies (after removing the 3-run bias), as a share of a coin flip’s 0.25. Sizes are the standard public ones; Olmo 3’s exact subsets are not in the book.';
    }
    draw();
  }

  // ------------------------------------------------------------------ the noise calculator
  function noise() {
    const el = $('#w-noise'), E = D.ev; if (!el || !E) return;
    const c4 = E.table_stat.c4, T = Object.fromEntries(E.table10.map(r => [r.bench, r]));
    const PRE = { aime: ['AIME 24 (Avg@32)', 30, 32], ifeval: ['IFEval', 541, 1], zebra: ['ZebraLogic', 1000, 1], mmlu: ['MMLU', 14042, 1], he: ['HumanEvalPlus', 164, 1] };
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Start from a benchmark of Table 10" data-seg="pre"></div></div>
      <div class="row">
        <label for="nz-n">prompts n <input id="nz-n" type="range" min="1" max="4.4" step="0.01" value="1.477"><output id="nz-n-out"></output></label>
        <label for="nz-k">samples per prompt k <input id="nz-k" type="range" min="0" max="6" step="1" value="5"><output id="nz-k-out"></output></label>
        <label for="nz-u">coin-flip share <input id="nz-u" type="range" min="0.001" max="1" step="0.001" value="0.14"><output id="nz-u-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="nz-chart"></div><div class="readout" id="nz-out"></div></div>`);
    const pre = seg(el, 'pre', Object.entries(PRE).map(([k, v]) => [k, v[0]]).concat([['custom', 'your own']]), v => { if (v !== 'custom') load(v); }, 'aime');
    const nIn = $('#nz-n', el), kIn = $('#nz-k', el), uIn = $('#nz-u', el);
    function load(key) {
      const [b, n, k] = PRE[key], r = T[b];
      nIn.value = Math.log10(n); kIn.value = Math.round(Math.log2(k)); uIn.value = Math.min(1, Math.max(0.001, r.coinflip_share)).toFixed(3);
      draw();
    }
    const sdOf = (n, k, u) => 50 * Math.sqrt(u / (n * k));
    function draw() {
      const n = Math.round(Math.pow(10, +nIn.value)), k = Math.pow(2, +kIn.value), u = +uIn.value;
      $('#nz-n-out', el).textContent = n.toLocaleString('en-US'); $('#nz-k-out', el).textContent = k; $('#nz-u-out', el).textContent = (100 * u).toFixed(1) + '%';
      const ks = [1, 2, 4, 8, 16, 32, 64], s1 = sdOf(n, 1, u), sk = sdOf(n, k, u);
      const top = Math.max(0.5, Math.ceil(s1 * 1.15 * 2) / 2), yt = []; const step = top > 4 ? 1 : top > 2 ? 0.5 : top > 1 ? 0.25 : 0.1;
      for (let v = 0; v <= top + 1e-9; v += step) yt.push(+v.toFixed(2));
      const key = pre.get(), b = key !== 'custom' ? T[PRE[key][0]] : null;
      const series = [{ pts: ks.map(x => [x, sdOf(n, x, u)]), color: K.pink, width: 2.4, points: true },
        { pts: [[k, sk]], color: K.yellow, points: true, width: 0.01 }];
      if (b && Math.abs(n - PRE[key][1]) < 1 && k === PRE[key][2]) series.push({ pts: [[k, b.sd / c4]], color: K.gold, points: true, width: 0.01, label: 'Table 10, 3-run bias removed', anchor: 'end', dx: -8, dy: 26 });
      $('#nz-chart', el).innerHTML = chart({ W: 620, H: 360, xlog: true, xr: [1, 64], xticks: ks, yr: [0, top], yticks: yt, xlabel: 'samples per prompt k (Avg@k)', ylabel: 'sd of one score (points)', series, aria: 'Standard deviation against samples per prompt' });
      const gap = 2 * Math.SQRT2 * sk, reruns = Math.ceil(Math.pow(s1 / 0.3, 2));
      $('#nz-out', el).innerHTML = `<div class="big">${sk.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">points, sd of one score</span></div><dl>
        <dt>Ceiling (every prompt a coin flip)</dt><dd>${sdOf(n, k, 1).toFixed(2)} points</dd>
        <dt>Two models, one run each</dt><dd>a gap under ${gap.toFixed(2)} points (2√2 sd) is not resolved by rerun noise alone</dd>
        <dt>Samples per prompt for sd ≤ 0.3</dt><dd>${reruns <= 1 ? 'already there with k = 1' : `k ≥ ${reruns.toLocaleString('en-US')}`}</dd>
        ${b ? `<dt>Table 10</dt><dd>${b.sd.toFixed(2)} printed, ${(b.sd / c4).toFixed(2)} without the 3-run bias</dd>` : ''}</dl>
        <p>“Coin-flip share” is the average <i>p</i>(1 − <i>p</i>) over prompts divided by 0.25: 100% if every prompt is a coin flip, 0% if every prompt is always or never solved. The presets use the share Table 10 implies. This is rerun noise only; a different draw of prompts adds much more (Section C.2, implementation example).</p>`;
    }
    [nIn, kIn, uIn].forEach(i => { i.oninput = () => { pre.set('custom'); draw(); }; });
    load('aime');
  }

  // ------------------------------------------------------------------ the winner's curse
  function curse() {
    const el = $('#w-curse'), T = D.toy; if (!el || !T) return;
    const tau0 = 100 * T.seeds.tau, B = T.curse.by_dev;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Presets" data-seg="pre"></div></div>
      <div class="row">
        <label for="cu-t">seed spread τ <input id="cu-t" type="range" min="0.05" max="3" step="0.01" value="${tau0.toFixed(2)}"><output id="cu-t-out"></output></label>
        <label for="cu-s">evaluation noise σ <input id="cu-s" type="range" min="0" max="5" step="0.01" value="${(100 * B[0].sigma_eff).toFixed(2)}"><output id="cu-s-out"></output></label>
        <label for="cu-n">runs N <input id="cu-n" type="range" min="1" max="20" step="1" value="5"><output id="cu-n-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="cu-chart"></div><div class="readout" id="cu-out"></div></div>
      ${legend([{ color: K.gold, label: 'lead you see on the evaluation' }, { color: K.blue, label: 'lead that is real' }, { color: K.rose, label: 'measured on the small run (N = 5)' }])}`);
    const tIn = $('#cu-t', el), sIn = $('#cu-s', el), nIn = $('#cu-n', el);
    const P = { d300: [tau0, 100 * B[0].sigma_eff, 0], d1200: [tau0, 100 * B[1].sigma_eff, 1], d4800: [tau0, 100 * B[2].sigma_eff, 2] };
    const pre = seg(el, 'pre', [['d300', 'small run, dev set 300'], ['d1200', 'dev set 1,200'], ['d4800', 'dev set 4,800'], ['custom', 'your own']], v => {
      if (P[v]) { tIn.value = P[v][0].toFixed(2); sIn.value = P[v][1].toFixed(2); nIn.value = 5; } draw();
    });
    function draw() {
      const tau = +tIn.value, sig = +sIn.value, N = +nIn.value, tot = Math.sqrt(tau * tau + sig * sig);
      $('#cu-t-out', el).textContent = tau.toFixed(2); $('#cu-s-out', el).textContent = sig.toFixed(2); $('#cu-n-out', el).textContent = N;
      const Ns = Array.from({ length: 20 }, (_, i) => i + 1);
      const seen = Ns.map(n => [n, eMax(n) * tot]), real = Ns.map(n => [n, eMax(n) * tau * tau / tot]);
      const top = Math.max(0.2, eMax(20) * tot * 1.1), yt = [], st = top > 6 ? 2 : top > 3 ? 1 : top > 1.2 ? 0.5 : top > 0.5 ? 0.2 : 0.1;
      for (let v = 0; v <= top + 1e-9; v += st) yt.push(+v.toFixed(2));
      const series = [{ pts: seen, color: K.gold, width: 2.4 }, { pts: real, color: K.blue, width: 2.4 },
        { pts: [[N, eMax(N) * tot], [N, eMax(N) * tau * tau / tot]], color: K.yellow, points: true, width: 0.01 }];
      const key = pre.get();
      if (P[key] && N === 5) { const c = B[P[key][2]]; series.push({ pts: [[5, 100 * c.obs], [5, 100 * c.true]], color: K.rose, points: true, width: 0.01 }); }
      $('#cu-chart', el).innerHTML = chart({ W: 620, H: 360, xr: [1, 20], xticks: [1, 5, 10, 15, 20], yr: [0, top], yticks: yt, xlabel: 'runs to choose from, N', ylabel: 'lead over the average run (points)', series, aria: 'Seen and real gain of choosing the best of N runs' });
      const share = tau * tau / (tau * tau + sig * sig);
      $('#cu-out', el).innerHTML = `<div class="big">${(100 * share).toFixed(0)}% <span style="font-size:0.5em;color:var(--muted)">of the lead is real</span></div><dl>
        <dt>Best of ${N}: seen</dt><dd>${(eMax(N) * tot).toFixed(2)} points</dd>
        <dt>Best of ${N}: real</dt><dd>${(eMax(N) * tau * tau / tot).toFixed(2)} points</dd>
        <dt>Evaluate each run k times</dt><dd>σ falls as 1/√k; σ = τ needs k = ${sig > tau ? Math.ceil((sig / tau) ** 2) : 1}</dd></dl>
        <p>${share < 0.25 ? 'Mostly luck: the evaluation is noisier than the runs are different. Evaluate more before choosing, or average the runs instead of choosing.' : share > 0.75 ? 'Mostly real: the runs differ by more than the evaluation wobbles, and choosing the best one pays.' : 'A mix: some of the lead is real, and the real part grows slowly with N.'}
        ${P[key] && N === 5 ? ` Rose dots: measured on the small run, ${(100 * B[P[key][2]].obs).toFixed(2)} seen and ${(100 * B[P[key][2]].true).toFixed(2)} real.` : ''}</p>`;
    }
    [tIn, sIn, nIn].forEach(i => { i.oninput = () => { pre.set('custom'); draw(); }; });
    draw();
  }

  // ------------------------------------------------------------------ merging: soup against single seeds
  function merge() {
    const el = $('#w-merge'), T = D.toy; if (!el || !T) return;
    const S = T.seeds.testB.map(v => 100 * v), M = T.merge, W = 900, H = 300, L = 260, R = 40, lo = 82.5, hi = 85.5;
    const sx = v => L + (v - lo) / (hi - lo) * (W - L - R);
    const rows = [
      { lab: `${S.length} seeds, one by one`, kind: 'seeds' },
      { lab: 'their average accuracy', v: 100 * M.mean, c: K.rose },
      { lab: 'best single seed (known only afterwards)', v: 100 * M.best, c: K.blue },
      { lab: 'soup: average of the first 5 seeds’ weights', v: 100 * M.soup5, c: K.rose, big: true },
      { lab: `soup: average of all ${S.length} seeds’ weights`, v: 100 * M.soup_all, c: K.rose, big: true },
      { lab: 'control: two runs from different starts', v: 100 * M.ctrl, c: K.red },
    ];
    let g = '';
    for (let v = 83; v <= 85.5; v += 0.5) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="14" y2="${H - 40}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - 22}" text-anchor="middle">${v.toFixed(1)}</text>`;
    g += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">task B accuracy on the 20,000-example test set (%)</text>`;
    rows.forEach((r, i) => {
      const y = 30 + i * 40;
      g += `<text x="${L - 12}" y="${y + 4}" text-anchor="end">${esc(r.lab)}</text>`;
      if (r.kind === 'seeds') S.forEach(v => { g += `<circle cx="${sx(v).toFixed(1)}" cy="${y}" r="4.5" fill="${K.blue}" opacity="0.7"/>`; });
      else {
        const x = Math.max(L + 4, sx(r.v));
        g += `<circle cx="${x}" cy="${y}" r="${r.big ? 8 : 6}" fill="${r.c}"/><text x="${x + 14}" y="${y + 4}" style="fill:${r.c}">${r.v.toFixed(2)}${r.v < lo ? ' (off the scale)' : ''}</text>`;
      }
    });
    body(el, `<div class="single"><div class="scroll"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Model soup against single seeds">${g}</svg></div></div>
      <p class="src">One run each, deterministic (<code>checks/appC_toy.py</code>). The stable evaluation, task A: ${(100 * M.soup_all_A).toFixed(2)}% for the 24-seed soup against ${(100 * T.seeds.testA.reduce((a, b) => a + b, 0) / T.seeds.testA.length).toFixed(2)}% for the seeds on average; ${(100 * M.ctrl_A).toFixed(1)}% for the control, whose two parts score ${(100 * M.ctrl_parts[0]).toFixed(2)}% and ${(100 * M.ctrl_parts[1]).toFixed(2)}% on task B alone.</p>`);
  }

  // ------------------------------------------------------------------ the selection table in C.3
  function curseTable() {
    const t = $('#t-curse'), T = D.toy; if (!t || !T) return;
    const p = v => (100 * v).toFixed(2);
    t.innerHTML = `<table class="data"><thead><tr><th>Dev set</th><th><i>σ</i></th><th>Seen</th><th>Real</th><th>Share</th><th>Formula</th></tr></thead><tbody>${
      T.curse.by_dev.map(c => `<tr><td>${c.n_dev.toLocaleString('en-US')}</td><td>${p(c.sigma_eff)}</td><td>${p(c.obs)}</td><td>${p(c.true)}</td><td>${(100 * c.share).toFixed(0)}%</td><td>${p(c.pred_obs)} · ${p(c.pred_true)} · ${(100 * c.share_pred).toFixed(0)}%</td></tr>`).join('')
    }</tbody></table><p class="src">Points of accuracy. <i>σ</i>: the noise between seeds (below). Seen and real: the chosen seed’s lead over the five on the dev set and on the test set. Formula: the closed form’s seen, real and share. Seed spread <i>τ</i> = ${p(T.seeds.tau)} (24 seeds, test set). Best of 5 seeds drawn at random from the 24; standard errors of the measured leads are below 0.004 points.</p>`;
  }

  function all() { table10(); noise(); curse(); merge(); curseTable(); }
  try { all(); } catch (e) { console.error('[appC widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
  })();
  Companion.applyOnly();
})();
