/* Lambert, RLHF, Chapter 10 — interactive and measured figures. Data: window.CH10 (assets/ch10-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH10 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', white: '#DDDDDD', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const pct = v => (100 * v).toFixed(1) + '%';
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const sig = z => 1 / (1 + Math.exp(-z));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${String(v) === String(cur)}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ the discount on a one-score completion (10.3)
  function discount() {
    const el = $('#w-discount'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="dc-g">γ <input id="dc-g" type="range" min="0.9" max="1" step="0.001" value="0.99"><output id="dc-g-out">0.990</output></label>
        <label for="dc-L">completion length L <input id="dc-L" type="range" min="10" max="500" step="10" value="100"><output id="dc-L-out">100</output></label>
      </div>
      <div class="split"><div class="scroll" id="dc-chart"></div><div class="readout" id="dc-out"></div></div>`);
    function draw() {
      const g = +$('#dc-g', el).value, L = +$('#dc-L', el).value;
      $('#dc-g-out', el).textContent = g.toFixed(3); $('#dc-L-out', el).textContent = L;
      const pts = []; for (let t = 1; t <= L; t++) pts.push([t, Math.pow(g, L - t)]);
      const half = g < 1 ? Math.log(0.5) / Math.log(g) : Infinity;
      $('#dc-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [1, L], yr: [0, 1.05], xticks: [1, Math.round(L / 4), Math.round(L / 2), Math.round(3 * L / 4), L], yticks: [0, 0.25, 0.5, 0.75, 1],
        xlabel: 'token t of the completion', ylabel: 'credit G_t / r', series: [{ pts, color: K.gold, width: 2.6 }], hlines: [{ y: 1, label: 'γ = 1: full credit everywhere', color: '#888', left: true }],
        aria: 'Share of the final score each token receives' }) + legend([{ color: K.gold, label: 'G_t = γ^(L − t) · r, with the score r on the last token only' }]);
      const g0 = Math.pow(g, L - 1);
      // Expected return from the first token is γ^(L−1) r; the length that maximises it for r > 0 is the shortest one.
      $('#dc-out', el).innerHTML = `<div class="big">${g0.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">of the score reaches token 1</span></div><dl>
        <dt>Half the credit is lost</dt><dd>${isFinite(half) ? `${Math.round(half)} tokens before the end` : 'never (γ = 1)'}</dd>
        <dt>Same answer, half as long</dt><dd>token 1 sees ${Math.pow(g, Math.max(0, L / 2 - 1)).toFixed(3)}</dd></dl>
        <p>${g < 1 ? 'With γ below 1 a positive score is worth more when it arrives sooner, so the objective itself prefers shorter completions, and a negative score prefers longer ones. Neither came from the raters.' : 'With γ = 1 every token of the completion is credited with the whole score, whatever the length. This is the RLHF setting.'}</p>`;
    }
    $('#dc-g', el).oninput = draw; $('#dc-L', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ inverse RL against Bradley-Terry (10.4)
  function irl() {
    const el = $('#w-irl'), C10 = D.C; if (!el || !C10) return;
    const ns = C10.rows.map(r => r.n);
    body(el, `
      <div class="row"><span>labels per run</span><div class="seg" role="group" aria-label="Number of labels" data-seg="n"></div></div>
      <div class="split"><div class="scroll" id="ir-chart"></div><div class="readout" id="ir-out"></div></div>
      <div class="single"><div class="scroll" id="ir-chart2"></div></div>
      ${legend([{ color: K.pink, label: 'demonstrations: r̂ = log(count + ½), centred' }, { color: K.gold, label: 'comparisons: Bradley–Terry, weak prior' }])}
      <p class="src">${C10.seeds.toLocaleString('en-US')} repetitions per point; true rewards 2.0, 1.5, …, −1.5; the person is Boltzmann-rational in both cases. Log: <code>data/ch10-preferences-2026-11-29.txt</code>, part C.</p>`);
    const n = seg(el, 'n', ns.map(v => [String(v), v.toLocaleString('en-US')]), draw, '100');
    function draw() {
      const R = C10.rows.find(r => String(r.n) === n());
      const top = Math.max(0.8, ...R.item_demo, ...R.item_pair);
      $('#ir-chart', el).innerHTML = chart({ W: 660, H: 340, xr: [0.6, 8.4], yr: [0, Math.ceil(top * 10) / 10], xticks: [1, 2, 3, 4, 5, 6, 7, 8], xfmt: v => 'y' + v,
        yticks: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2].filter(v => v <= top + 0.1), xlabel: 'completion, best (y1) to worst (y8)', ylabel: 'RMS error of its reward',
        series: [{ pts: R.item_demo.map((v, i) => [i + 1, v]), color: K.pink, width: 2.4, points: true }, { pts: R.item_pair.map((v, i) => [i + 1, v]), color: K.gold, width: 2.4, points: true }],
        aria: 'Error of the recovered reward for each completion' });
      $('#ir-out', el).innerHTML = `<div class="big">${R.n.toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">labels per run</span></div><dl>
        <dt>Mean RMS error</dt><dd>demonstrations ${R.rmse_demo.toFixed(3)}, comparisons ${R.rmse_pair.toFixed(3)}</dd>
        <dt>Demos − comparisons</dt><dd>${(R.diff >= 0 ? '+' : '−') + Math.abs(R.diff).toFixed(3)} ± ${R.diff_se.toFixed(3)} (paired over runs)</dd>
        <dt>Best completion ranked first</dt><dd>demonstrations ${pct(R.top_demo)}, comparisons ${pct(R.top_pair)}</dd></dl>
        <p>Demonstrations pile up on the good completions: they pin down the top and say little about the bottom. Comparisons spread the evidence evenly.</p>`;
    }
    $('#ir-chart2', el).innerHTML = chart({ W: 900, H: 300, xlog: true, xr: [25, 3200], xticks: ns, yr: [0, 0.8], yticks: [0, 0.2, 0.4, 0.6, 0.8], xlabel: 'labels (log scale)', ylabel: 'mean RMS error',
      series: [{ pts: C10.rows.map(r => [r.n, r.rmse_demo]), color: K.pink, width: 2.2, points: true }, { pts: C10.rows.map(r => [r.n, r.rmse_pair]), color: K.gold, width: 2.2, points: true }],
      aria: 'Overall error against the number of labels' });
    draw();
  }

  // ------------------------------------------------------------------ one reward for two groups (10.5)
  function pluralism() {
    const el = $('#w-pluralism'), B = D.B; if (!el || !B) return;
    body(el, `
      <div class="row"><label for="pl-rho">share of group 2, ρ <input id="pl-rho" type="range" min="0" max="${B.rows.length - 1}" step="1" value="3"><output id="pl-rho-out"></output></label></div>
      <div class="split"><div class="scroll" id="pl-arrows"></div><div class="readout" id="pl-out"></div></div>
      <div class="single"><div class="scroll" id="pl-chart"></div></div>
      ${legend([{ color: K.gold, label: 'one reward, all labels' }, { color: K.white, label: 'one reward, group 1 labels' }, { color: K.pink, label: 'one reward, group 2 labels' }, { color: K.teal, label: 'reward told the group' }, { color: K.grey, label: 'two random raters agree' }])}
      <p class="src">Expected agreement with a fresh label, on a million test pairs, for the infinite-data fit. Fits on ${B.n_labels.toLocaleString('en-US')} labels, repeated ${B.seeds} times, land within 0.002 of these; the group-aware gain is measured paired, with a standard error below 0.0003 at every ρ. Log: <code>data/ch10-preferences-2026-11-29.txt</code>, part B.</p>`);
    const rows = B.rows;
    $('#pl-chart', el).innerHTML = chart({ W: 900, H: 330, xr: [0, 0.5], xticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yr: [0.45, 0.9], yticks: [0.5, 0.6, 0.7, 0.8, 0.9], yfmt: v => Math.round(v * 100) + '%',
      xlabel: 'share of raters in group 2, ρ', ylabel: 'agreement with a fresh label',
      series: [['pool', K.gold], ['pool_maj', K.white], ['pool_min', K.pink], ['aware', K.teal], ['agree', K.grey]].map(([k, c]) => ({ pts: rows.map(r => [r.rho, r[k]]), color: c, width: 2.3, points: true, dash: k === 'agree' ? '5 4' : undefined })),
      aria: 'Accuracy of a single reward model against the share of a minority group' });
    function draw() {
      const R = rows[+$('#pl-rho', el).value];
      $('#pl-rho-out', el).textContent = R.rho.toFixed(1);
      const S = 80, O = [170, 170], arrow = (w, c, lab) => {
        const n = Math.hypot(w[0], w[1]) || 1, L = 120 * Math.min(1.2, n / 1.6), x = O[0] + L * w[0] / n, y = O[1] - L * w[1] / n;
        return `<line x1="${O[0]}" y1="${O[1]}" x2="${x}" y2="${y}" stroke="${c}" stroke-width="3" marker-end="url(#pl-m-${c.slice(1)})"/><text x="${x + 6}" y="${y + (w[1] < 0 ? 16 : -6)}" style="fill:${c}">${lab}</text>`;
      };
      const marker = c => `<marker id="pl-m-${c.slice(1)}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="${c}"/></marker>`;
      void S;
      $('#pl-arrows', el).innerHTML = `<svg viewBox="0 0 400 340" style="max-width:420px;display:block;margin:0 auto" role="img" aria-label="Weight directions of the two groups and of the pooled reward"><defs>${[K.white, K.pink, K.gold].map(marker).join('')}</defs>
        <line x1="20" y1="170" x2="380" y2="170" stroke="#555"/><line x1="170" y1="20" x2="170" y2="320" stroke="#555"/>
        <text x="380" y="190" text-anchor="end">helpfulness h</text><text x="176" y="30">concision c</text>
        ${arrow([1, 1], K.white, 'group 1: h + c')}${arrow([1, -1], K.pink, 'group 2: h − c')}${arrow(R.theta, K.gold, `one reward (${f2(R.theta[0])}, ${f2(R.theta[1])})`)}</svg>`;
      $('#pl-out', el).innerHTML = `<div class="big">${pct(R.pool)} <span style="font-size:0.5em;color:var(--muted)">one reward, all labels</span></div><dl>
        <dt>Group 1 (${Math.round(100 * (1 - R.rho))}%)</dt><dd>${pct(R.pool_maj)}</dd>
        <dt>Group 2 (${Math.round(100 * R.rho)}%)</dt><dd>${pct(R.pool_min)}${R.rho === 0 ? ' (if such raters arrived later)' : ''}</dd>
        <dt>Told the group</dt><dd>${pct(R.aware)} for both</dd>
        <dt>Two raters agree</dt><dd>${pct(R.agree)}</dd></dl>
        <p>${R.rho < 0.45 ? 'The single reward leans toward the majority; the minority’s labels look like noise to it.' : 'With equal groups the concision weights cancel. The reward keeps only what both agree on, helpfulness, and both groups lose.'}</p>`;
    }
    $('#pl-rho', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ aggregate a population of rankings (10.5)
  const PERMS = ['ABC', 'ACB', 'BAC', 'BCA', 'CAB', 'CBA'];
  function pairwise(groups) {
    const P = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], tot = groups.reduce((p, g) => p + g.w, 0) || 1;
    for (const g of groups) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (i !== j && g.rk.indexOf('ABC'[i]) < g.rk.indexOf('ABC'[j])) P[i][j] += g.w / tot;
    return P;
  }
  function btPooled(P) {
    // Newton on sum P_ij log sigma(r_i - r_j); a tiny ridge keeps it finite when an answer never wins or never loses.
    let r = [0, 0, 0];
    for (let it = 0; it < 200; it++) {
      const g = [0, 0, 0], H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (i !== j) { const p = sig(r[i] - r[j]); g[i] += P[i][j] - p; const w = p * (1 - p); H[i][i] -= w; H[i][j] += w; }
      for (let i = 0; i < 3; i++) { g[i] -= 1e-4 * r[i]; H[i][i] -= 1e-4; for (let j = 0; j < 3; j++) H[i][j] -= 1 / 3; }
      const st = Companion.ch10solve(H, g); r = r.map((v, i) => v - st[i]); const m = (r[0] + r[1] + r[2]) / 3; r = r.map(v => v - m);
      if (Math.max(...st.map(Math.abs)) < 1e-12) break;
    }
    return r;
  }
  function aggregate() {
    const el = $('#w-aggregate'); if (!el || !Companion.ch10solve) return;
    const PRESETS = { cycle: [['ABC', 1], ['BCA', 1], ['CAB', 1]], threetwo: [['ABC', 3], ['BCA', 2], ['CBA', 0]], close: [['ABC', 4], ['BCA', 3], ['CAB', 2]], unan: [['ABC', 1], ['ABC', 0], ['ABC', 0]] };
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Preset" data-seg="preset"></div></div>
      <div id="ag-groups"></div>
      <div class="split"><div class="scroll" id="ag-tri"></div><div class="readout" id="ag-out"></div></div>`);
    let groups = [];
    const build = () => {
      const pr = PRESETS[preset()]; groups = pr.map(([rk, w]) => ({ rk, w }));
      $('#ag-groups', el).innerHTML = groups.map((g, i) => `<div class="row" style="margin:6px 0">
        <label for="ag-rk${i}">group ${i + 1} ranks <select id="ag-rk${i}">${PERMS.map(p => `<option value="${p}"${p === g.rk ? ' selected' : ''}>${p.split('').join(' ≻ ')}</option>`).join('')}</select></label>
        <label for="ag-w${i}">weight <input id="ag-w${i}" type="range" min="0" max="10" step="1" value="${g.w}"><output id="ag-wo${i}">${g.w}</output></label></div>`).join('');
      groups.forEach((g, i) => {
        $(`#ag-rk${i}`, el).onchange = e => { g.rk = e.target.value; draw(); };
        $(`#ag-w${i}`, el).oninput = e => { g.w = +e.target.value; $(`#ag-wo${i}`, el).textContent = g.w; draw(); };
      });
      draw();
    };
    const preset = seg(el, 'preset', [['cycle', 'Condorcet cycle'], ['threetwo', '3 : 2, majority winner A'], ['close', '4 : 3 : 2'], ['unan', 'everyone agrees']], build);
    function draw() {
      const P = pairwise(groups), r = btPooled(P), borda = P.map(row => row[0] + row[1] + row[2]);
      const pos = [[200, 50], [330, 270], [70, 270]], N = 'ABC';
      let svg = '<defs><marker id="ag-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#DDDDDD"/></marker></defs>';
      const maj = [];
      for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) {
        const [w, l] = P[i][j] > P[j][i] + 1e-9 ? [i, j] : P[j][i] > P[i][j] + 1e-9 ? [j, i] : [null, null];
        const [x1, y1] = pos[i], [x2, y2] = pos[j];
        if (w === null) { svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#666" stroke-dasharray="4 4"/>`; }
        else {
          const [ax, ay] = pos[l], [bx, by] = pos[w], d = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / d, uy = (by - ay) / d;
          svg += `<line x1="${ax + ux * 36}" y1="${ay + uy * 36}" x2="${bx - ux * 38}" y2="${by - uy * 38}" stroke="#DDDDDD" stroke-width="2.5" marker-end="url(#ag-m)"/>`;
          maj.push([w, l]);
        }
      }
      pos.forEach(([x, y], i) => { svg += `<circle cx="${x}" cy="${y}" r="30" fill="none" stroke="#DDDDDD" stroke-width="2"/><text x="${x}" y="${y + 7}" text-anchor="middle" style="font-size:20px;fill:#fff">${N[i]}</text><text x="${x}" y="${y + (i ? 52 : -40)}" text-anchor="middle" style="fill:${K.gold}">r = ${f2(r[i])}</text>`; });
      $('#ag-tri', el).innerHTML = `<svg viewBox="0 0 400 340" style="max-width:380px;display:block;margin:0 auto" role="img" aria-label="Majority graph and fitted scores">${svg}</svg>`;
      const cyc = maj.length === 3 && (() => { const beats = new Set(maj.map(([w, l]) => w + '' + l)); return (beats.has('01') && beats.has('12') && beats.has('20')) || (beats.has('10') && beats.has('21') && beats.has('02')); })();
      const cw = [0, 1, 2].find(i => [0, 1, 2].every(j => j === i || P[i][j] > P[j][i] + 1e-9));
      const order = [0, 1, 2].sort((a, b) => r[b] - r[a]), bOrder = [0, 1, 2].sort((a, b) => borda[b] - borda[a]);
      const wrong = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) if (P[i][j] > 0.5 + 1e-9 && sig(r[i] - r[j]) < 0.5 - 1e-6) wrong.push(N[i] + ' ≻ ' + N[j]);
      const tied = Math.max(...r) - Math.min(...r) < 1e-6;
      const rows = [[0, 1], [1, 2], [0, 2]].map(([i, j]) => {
        const [a, c] = P[i][j] >= P[j][i] ? [i, j] : [j, i], m = sig(r[a] - r[c]), bad = P[a][c] > 0.5 + 1e-9 && m < 0.5 - 1e-6;
        return `<tr><td>${N[a]} ≻ ${N[c]}</td><td>${Math.round(100 * P[a][c])}%</td><td${bad ? ' style="color:#FC6255"' : ''}>${Math.round(100 * m)}%</td></tr>`;
      }).join('');
      $('#ag-out', el).innerHTML = `<div class="big">${tied ? 'all tied' : order.map((i, n) => (n ? (r[order[n - 1]] - r[i] < 1e-6 ? ' = ' : ' ≻ ') : '') + N[i]).join('')} <span style="font-size:0.5em;color:var(--muted)">reward-model order</span></div><dl>
        <dt>Borda (expected wins)</dt><dd>${bOrder.map(i => `${N[i]} ${borda[i].toFixed(2)}`).join(', ')}</dd>
        <dt>Majority</dt><dd>${cyc ? 'a cycle: no answer beats both others' : cw !== undefined ? `${N[cw]} beats each other answer` : 'no answer beats both others'}</dd>
        <dt>Majority pairs the model gets backwards</dt><dd>${wrong.length ? wrong.join(', ') : 'none'}</dd></dl>
        <div class="tablewrap"><table class="data"><thead><tr><th>Pair</th><th>Raters who agree</th><th>Model’s probability</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p>Arrows point to the majority’s choice. Scores are the Bradley–Terry fit to the pooled shares, every pair asked equally often; their order always matches the Borda count.</p>`;
    }
    build();
  }

  function all() { discount(); irl(); pluralism(); aggregate(); }
  try { all(); } catch (e) { console.error('[ch10 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();


  (function(){
    const fig = document.getElementById('w-ch10-passk');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const $ = (q, r=host) => r.querySelector(q);
    host.innerHTML = `
      <div class="controls">
        <label>Base Pass@1 <i>p</i> <input type="range" id="pk-p" min="0.02" max="0.80" step="0.02" value="0.18"> <span id="pk-pv">0.18</span></label>
        <label>Samples <i>k</i> <input type="range" id="pk-k" min="1" max="64" step="1" value="16"> <span id="pk-kv">16</span></label>
        <label>Avg tokens/trace <input type="range" id="pk-t" min="256" max="8192" step="256" value="2048"> <span id="pk-tv">2048</span></label>
      </div>
      <div class="readout" id="pk-out"></div>`;
    function upd(){
      const p = +$('#pk-p').value, k = +$('#pk-k').value, tok = +$('#pk-t').value;
      $('#pk-pv').textContent = p.toFixed(2); $('#pk-kv').textContent = k; $('#pk-tv').textContent = tok;
      const passk = 1 - Math.pow(1 - p, k);
      const expectedHits = k * p;
      const totTok = k * tok;
      $('#pk-out').innerHTML =
        `Exact oracle Pass@${k} = 1 − (1 − <i>p</i>)<sup><i>k</i></sup> = <b>${(100*passk).toFixed(1)}%</b> (gain +<b>${(100*(passk-p)).toFixed(1)} pp</b> over Pass@1)<br>` +
        `Expected verified traces = <b>${expectedHits.toFixed(2)}</b> · Inference compute = <b>${totTok.toLocaleString('en-US')}</b> generated tokens`;
    }
    host.querySelectorAll('input').forEach(i => i.addEventListener('input', upd));
    upd();
  })();
