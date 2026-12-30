/* Murphy RL overview, Chapter 7, Sections 7.5 to 7.8: interactive figures. Measured numbers come from ch07b-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH07B, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');

  // ------------------------------------------------------------------ plan in the four rooms, live
  (function rooms() {
    const el = $('#w-rooms'), R = D.rooms, C = R.cells, n = C.length, g = 0.9, id = {};
    C.forEach(([r, c], i) => { id[`${r},${c}`] = i; });
    const step = [[-1, 0], [1, 0], [0, -1], [0, 1]], next = C.map(([r, c], i) => step.map(([a, b]) => id[`${r + a},${c + b}`] ?? i));
    const halls = Object.values(R.halls).map(([r, c]) => id[`${r},${c}`]);
    let goal = id['9,8'];
    body(el, `<div class="row">
        <label for="wr-set">choices <select id="wr-set"><option value="A">moves</option><option value="H">hallway options</option><option value="AH" selected>moves and options</option></select></label>
        <label for="wr-v0">start from <select id="wr-v0"><option value="0">V = 0</option><option value="1">V = 1</option></select></label>
        <label for="wr-goal">goal <select id="wr-goal"><option value="9,8">room, near the south hallway</option><option value="6,8">east hallway</option><option value="9,5">south hallway</option><option value="10,10">lower right corner</option><option value="2,9">upper right room</option><option value="click" disabled>the cell you clicked</option></select></label>
        <label for="wr-k">sweeps <input id="wr-k" type="range" min="0" max="40" step="1" value="5"><output id="wr-k-out"></output></label>
      </div><div class="split"><div class="scroll" id="wr-map"></div><div class="readout" id="wr-out"></div></div>`);
    // models of the eight options for the current goal: reward and discounted chance to stop in each cell where it can stop
    let models = null;
    function build() {
      models = R.opts.map(o => {
        const inside = new Set(o.start.filter(i => !halls.includes(i) && i !== goal)), exits = new Set(), start = o.start.filter(i => i !== goal);
        start.forEach(i => next[i].forEach(j => { if (!inside.has(j)) exits.add(j); }));
        const T = [...exits].map(e => {
          let x = new Float64Array(n);
          for (let it = 0; it < 220; it++) { const y = new Float64Array(n); start.forEach(i => { let s = 0; next[i].forEach((j, b) => { s += (b === o.pi[i] ? 2 / 3 : 1 / 9) * (j === e ? 1 : inside.has(j) ? x[j] : 0); }); y[i] = g * s; }); x = y; }
          return [e, x];
        });
        return { start, T };
      });
    }
    function run(set, V0, sweeps) {
      let V = new Float64Array(n).fill(V0); V[goal] = 0; const hist = [V];
      for (let k = 0; k < sweeps; k++) {
        const N = new Float64Array(n).fill(-Infinity);   // entering the goal pays 1, not discounted in the step itself
        if (set !== 'H') for (let i = 0; i < n; i++) for (let a = 0; a < 4; a++) { let q = 0; next[i].forEach((j, b) => { q += (a === b ? 2 / 3 : 1 / 9) * (j === goal ? 1 : g * V[j]); }); N[i] = Math.max(N[i], q); }
        if (set !== 'A') models.forEach(m => m.start.forEach(i => { let q = 0; m.T.forEach(([e, x]) => { q += x[i] * (e === goal ? 1 / g : V[e]); }); N[i] = Math.max(N[i], q); }));
        N[goal] = 0; V = N; hist.push(V);
      }
      return hist;
    }
    const err = (a, b) => { let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
    function draw() {
      const set = $('#wr-set', el).value, V0 = +$('#wr-v0', el).value, k = +$('#wr-k', el).value; $('#wr-k-out', el).textContent = k;
      const h = run(set, V0, 300), lim = h[300], star = set === 'H' ? run('A', 0, 300)[300] : lim, first = h.findIndex(v => err(v, lim) < 0.01), cs = 34;
      let svg = '';
      for (let r = 0; r < 11; r++) for (let c = 0; c < 11; c++) { const i = id[`${r},${c}`], v = i == null ? 0 : h[k][i]; svg += `<rect x="${c * cs + 3}" y="${r * cs + 3}" width="${cs - 1}" height="${cs - 1}" ${i == null ? 'fill="#444"' : `data-i="${i}" fill="${K.val}" fill-opacity="${(0.05 + 0.8 * Math.sqrt(Math.max(0, v))).toFixed(3)}" stroke="${i === goal ? K.rew : '#2a2f3a'}" stroke-width="${i === goal ? 3 : 1}" style="cursor:pointer"`}/>`; }
      $('#wr-map', el).innerHTML = `<svg viewBox="0 0 380 380" style="max-width:420px" role="img" aria-label="Values in the four rooms">${svg}</svg>`;
      const far = goal === 0 ? id['10,10'] : 0, ratio = lim[far] / star[far];
      $('#wr-out', el).innerHTML = `<div class="big">${first} <span style="font-size:0.5em;color:var(--muted)">sweep${first === 1 ? "" : "s"} to an error of 0.01</span></div><dl><dt>Largest error now</dt><dd>${num(err(h[k], lim), 3)}</dd><dt>${far ? 'Lower right' : 'Upper left'} corner, now</dt><dd>${num(h[k][far], 4)}</dd><dt>There in the limit</dt><dd>${num(lim[far], 4)}</dd><dt>Best possible, V*</dt><dd>${num(star[far], 4)}</dd></dl><p>${set === 'H' ? (ratio > 0.99 ? 'The options alone keep at least 99 percent of the best value of this corner.' : `The options alone keep ${ratio < 0.01 ? 'less than 1' : Math.floor(100 * ratio)} percent of the best value of this corner. The error is measured from their own limit.`) : 'With the moves in the set, the limit is V*.'} Click a cell to move the goal.</p>`;
      el.querySelectorAll('rect[data-i]').forEach(q => { q.onclick = () => { goal = +q.dataset.i; $('#wr-goal', el).value = 'click'; build(); draw(); }; });
    }
    ['set', 'v0', 'k'].forEach(q => { $(`#wr-${q}`, el).oninput = draw; });
    $('#wr-goal', el).onchange = () => { goal = id[$('#wr-goal', el).value]; build(); draw(); };
    build(); draw();
  })();

  // ------------------------------------------------------------------ measured: labels against cost
  (function dagger() {
    const el = $('#w-dagger'), I = D.imitate, A = [['clone', 'cloning: the expert drives', K.model], ['dagger', 'DAgger: the learner drives', K.pol], ['noisy', 'the expert drives with a slipping hand', K.act]], N = I['1'].clone.m.length, lim = D.road['100'];
    body(el, `<div class="row"><label for="wd-n">labels <input id="wd-n" type="range" min="1" max="${N}" step="1" value="4"><output id="wd-n-out"></output></label></div><div class="split"><div class="scroll" id="wd-chart"></div><div class="readout" id="wd-out"></div></div>${legend(A.map(([, n, c]) => ({ label: n, color: c })))}`);
    function draw() {
      const i = +$('#wd-n', el).value - 1; $('#wd-n-out', el).textContent = 25 * (i + 1);
      const series = []; A.forEach(([k, , c]) => ['1', '2'].forEach(b => series.push({ pts: I[b][k].m.map((v, j) => [25 * (j + 1), v]), color: c, dash: b === '2' ? '6 5' : '' })));
      $('#wd-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 340, L: 46, xr: [0, 400], yr: [0, 9], xticks: [0, 100, 200, 300, 400], yticks: [0, 2, 4, 6, 8], xlabel: 'labels given by the expert', ylabel: 'steps off the road in 100', series, vlines: [{ x: 25 * (i + 1), color: K.hi }], hlines: [{ y: lim[1], color: '#aaa', label: 'all labelled', left: true }], aria: 'Cost against the number of labels' });
      $('#wd-out', el).innerHTML = `<dl>${A.map(([k, n]) => `<dt>${n}</dt><dd>${['1', '2'].map(b => `${num(I[b][k].m[i])} ± ${num(I[b][k].se[i])}`).join('<br>')}</dd>`).join('')}</dl><p>Two batches of 200 runs, solid and dashed, mean ± standard error. The cost of each learned policy is computed exactly; only the data are random. In each round the driver takes 25 steps and every state on the way gets a label.</p>`;
    }
    $('#wd-n', el).oninput = draw; draw();
  })();

  // ------------------------------------------------------------------ one state, all knobs
  (function state() {
    const el = $('#w-state');
    body(el, `<div class="row">
        <label for="ws-y">mean target of the rare move <input id="ws-y" type="range" min="0" max="1" step="0.05" value="0.7"><output id="ws-y-out"></output></label>
        <label for="ws-n">tries of the rare move <input id="ws-n" type="range" min="0" max="20" step="1" value="1"><output id="ws-n-out"></output></label>
        <label for="ws-a">α of the KL penalty and of CQL <input id="ws-a" type="range" min="-2" max="1" step="0.25" value="-1"><output id="ws-a-out"></output></label>
        <label for="ws-t">τ of IQL <input id="ws-t" type="range" min="0.5" max="0.99" step="0.01" value="0.9"><output id="ws-t-out"></output></label>
        <label for="ws-l">λ of the penalty for doubt <input id="ws-l" type="range" min="0" max="1" step="0.05" value="0.4"><output id="ws-l-out"></output></label>
      </div><div class="split"><div class="scroll" id="ws-map"></div><div class="readout" id="ws-out"></div></div>`);
    const soft = q => { const m = Math.max(...q), e = q.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };
    function cql(y, b, a) {        // Q_i = y_i - a/2 (mu_i / b_i - 1): find L = log sum exp Q by bisection, each Q_i by bisection inside
      const inner = L => y.map((v, i) => { let lo = v - 60 * a / b[i] - 2, hi = v + a; for (let k = 0; k < 80; k++) { const m = (lo + hi) / 2; if (m - v + a / 2 * (Math.exp(m - L) / b[i] - 1) > 0) hi = m; else lo = m; } return (lo + hi) / 2; });
      let lo = -80, hi = 80; for (let k = 0; k < 90; k++) { const L = (lo + hi) / 2, q = inner(L), m = Math.max(...q), z = m + Math.log(q.reduce((s, v) => s + Math.exp(v - m), 0)); if (z > L) lo = L; else hi = L; }
      return inner((lo + hi) / 2);
    }
    const expectile = (y, b, t) => { let lo = Math.min(...y), hi = Math.max(...y); for (let k = 0; k < 80; k++) { const v = (lo + hi) / 2, s = y.reduce((u, q, i) => u + b[i] * (q > v ? t : 1 - t) * (q - v), 0); if (s > 0) lo = v; else hi = v; } return (lo + hi) / 2; };
    function draw() {
      const y3 = +$('#ws-y', el).value, n3 = +$('#ws-n', el).value, a = 10 ** +$('#ws-a', el).value, t = +$('#ws-t', el).value, l = +$('#ws-l', el).value;
      $('#ws-y-out', el).textContent = y3.toFixed(2); $('#ws-n-out', el).textContent = n3; $('#ws-a-out', el).textContent = a < 0.1 ? a.toFixed(3) : a.toFixed(2); $('#ws-t-out', el).textContent = t.toFixed(2); $('#ws-l-out', el).textContent = l.toFixed(2);
      const N = [14, 5, ...(n3 ? [n3] : [])], y = [0.4, 0.5, ...(n3 ? [y3] : [])], tot = N.reduce((p, q) => p + q, 0), b = N.map(v => v / tot);
      const top = Math.max(...y), w = b.map((v, i) => v * Math.exp((y[i] - top) / a)), z = w.reduce((p, q) => p + q, 0), pi = w.map(v => v / z);
      const Q = cql(y, b, a), M = y.map((v, i) => v - l / Math.sqrt(N[i])), S = y.map((v, i) => (b[i] >= 0.1 ? v : -9)), v = expectile(y, b, t);
      const names = q => { const m = Math.max(...q); return q.map((x, i) => (x > m - 1e-6 ? `a<sub>${i + 1}</sub>` : '')).filter(Boolean).join(' or '); };
      const all = [...y, 0.9], X = q => 40 + 74 * q, Y = q => 210 - 180 * q; let svg = '';
      [0, 0.5, 1].forEach(q => { svg += `<line x1="40" x2="350" y1="${Y(q)}" y2="${Y(q)}" stroke="#2a2f3a"/><text x="32" y="${Y(q) + 5}" text-anchor="end" style="font-size:14px">${q}</text>`; });
      [0, 1, 2, 3].forEach(i => { const seen = i < 3 && (i < 2 || n3), val = i === 3 ? 0.9 : i === 2 ? y3 : y[i]; if (i === 3 || seen) svg += `<rect x="${X(i) + 12}" y="${Y(val)}" width="46" height="${210 - Y(val)}" fill="${i === 3 ? K.bad : K.val}" fill-opacity="${i === 3 ? 0.35 : 0.65}"/><text x="${X(i) + 35}" y="202" text-anchor="middle" style="font-size:14px;fill:#fff">${val.toFixed(2)}</text>`; svg += `<text x="${X(i) + 35}" y="230" text-anchor="middle" style="font-size:15px">a${'₁₂₃₄'[i]}</text><text x="${X(i) + 35}" y="250" text-anchor="middle" style="font-size:13.5px">${i === 3 ? 'guess' : `n = ${[14, 5, n3][i]}`}</text>`; });
      svg += `<line x1="40" x2="350" y1="${Y(v)}" y2="${Y(v)}" stroke="${K.hi}" stroke-width="2" stroke-dasharray="7 5"/><text x="352" y="${Y(v) + 5}" style="font-size:13.5px;fill:${K.hi}">IQL V</text>`;
      $('#ws-map', el).innerHTML = `<svg viewBox="0 0 400 262" style="max-width:460px" role="img" aria-label="Four moves with their values and counts">${svg}</svg>`;
      $('#ws-out', el).innerHTML = `<dl><dt>Q-learning on everything</dt><dd>${names([...y, ...(n3 ? [] : [-9]), 0.9])}, V ${num(Math.max(...all))}</dd><dt>Support: share of at least 10 %</dt><dd>${names(S)}, V ${num(Math.max(...S))}</dd><dt>KL penalty: probabilities</dt><dd>${pi.map(q => num(q)).join(', ')}</dd><dt>CQL: values</dt><dd>${Q.map(q => num(q)).join(', ')}<br>picks ${names(Q)}</dd><dt>IQL: V</dt><dd>${num(v)}</dd><dt>Penalty for doubt</dt><dd>${M.map(q => num(q)).join(', ')}<br>picks ${names(M)}</dd></dl><p>Lists run over the tried moves in order. The untried move a₄ counts only in the first row.</p>`;
    }
    ['y', 'n', 'a', 't', 'l'].forEach(k => { $(`#ws-${k}`, el).oninput = draw; }); draw();
  })();

  // ------------------------------------------------------------------ measured: offline methods on the river
  (function offline() {
    const el = $('#w-offline'), O = D.offline, M = [['supported', 'best within the data', '#fff'], ['mode', 'cloning, most frequent move', K.off], ['clone', 'cloning, observed shares', K.off], ['naive', 'offline Q-learning', K.bad], ['support', 'support constraint', K.val], ['kl', 'KL penalty', K.val], ['cql', 'CQL', K.val], ['iql', 'IQL', K.val], ['model', 'penalised model', K.val]];
    const desc = { careful: ['a near-expert', 30], detour: ['somebody who takes a long detour', 30], random: ['uniformly random moves', 100] };
    body(el, `<div class="row"><label for="wo-d">data from <select id="wo-d"><option value="careful">a near-expert</option><option value="detour">a long detour</option><option value="random" selected>random moves</option></select></label></div><div class="split"><div class="scroll" id="wo-chart"></div><div class="readout" id="wo-out"></div></div>`);
    function draw() {
      const k = $('#wo-d', el).value, Z = O[k], X = v => 208 + 200 * (v + 0.8) / 1.2; let svg = '';
      [-0.8, -0.4, 0, 0.4].forEach(v => { svg += `<line x1="${X(v)}" x2="${X(v)}" y1="6" y2="296" stroke="${v ? '#2a2f3a' : '#777'}"/><text x="${X(v)}" y="314" text-anchor="middle" style="font-size:13.5px">${num(v, 1)}</text>`; });
      svg += `<line x1="${X(D.river.vstar)}" x2="${X(D.river.vstar)}" y1="6" y2="296" stroke="${K.hi}" stroke-dasharray="5 4"/>`;
      M.forEach(([m, n, c], i) => { const y = 24 + 32 * i; svg += `<text x="198" y="${y + 5}" text-anchor="end" style="font-size:13.5px;fill:${c}">${n}</text>`; Z.rows[m].forEach((q, b) => { const yy = y - 5 + 10 * b; svg += `<line x1="${X(q[0] - q[1]).toFixed(1)}" x2="${X(q[0] + q[1]).toFixed(1)}" y1="${yy}" y2="${yy}" stroke="${c}" stroke-width="2"/><circle cx="${X(q[0]).toFixed(1)}" cy="${yy}" r="4" fill="${b ? '#000' : c}" stroke="${c}" stroke-width="1.8"/>`; }); });
      $('#wo-chart', el).innerHTML = `<svg viewBox="0 0 430 338" style="max-width:560px" role="img" aria-label="True value of each learned policy">${svg}<text x="308" y="333" text-anchor="middle" style="font-size:13.5px">true value at the start</text></svg>`;
      const f = q => `${num(q[0], 3)} ± ${num(q[1], 3)}`, e = { careful: 'Cloning the most frequent move is as good as anything here. No method beats it by more than the noise.', detour: 'Again the most frequent move is the baseline that no method, tuned by the true value, beats by more than 0.003. The data would support about 0.016 more.', random: 'Cloning fails: the data show no skill. Every method that uses the rewards is far better, IQL has the highest mean, and all stay clearly below what the data would support.' }[k];
      $('#wo-out', el).innerHTML = `<dl>${['mode', 'naive', 'cql', 'iql'].map(m => `<dt>${M.find(q => q[0] === m)[1]}</dt><dd>${Z.rows[m].map(f).join('<br>')}</dd>`).join('')}<dt>Offline Q-learning claims</dt><dd>${Z.claim.map(v => num(v, 2)).join(', ')}</dd></dl><p>${e}</p><p>Filled and hollow: two batches of 100 data sets, ${desc[k][1]} episodes each by ${desc[k][0]}. Bars: ± one standard error. Yellow line: V* = ${num(D.river.vstar)}. Each constrained method had six settings, tuned by the true value on other data sets.</p>`;
    }
    $('#wo-d', el).onchange = draw; draw();
  })();

  // ------------------------------------------------------------------ ask for a return
  (function luck() {
    const el = $('#w-luck');
    body(el, `<div class="row">
        <label for="wl-p">chance that the bet wins <input id="wl-p" type="range" min="0" max="1" step="0.05" value="0.2"><output id="wl-p-out"></output></label>
        <label for="wl-q">chance that “safe” pays 10 by luck <input id="wl-q" type="range" min="0" max="0.5" step="0.01" value="0"><output id="wl-q-out"></output></label>
        <label for="wl-b">share of bets in the data <input id="wl-b" type="range" min="0.01" max="0.99" step="0.01" value="0.5"><output id="wl-b-out"></output></label>
      </div><div class="readout" id="wl-out" style="margin-top:14px"></div>`);
    function draw() {
      const p = +$('#wl-p', el).value, q = +$('#wl-q', el).value, b = +$('#wl-b', el).value;
      $('#wl-p-out', el).textContent = p.toFixed(2); $('#wl-q-out', el).textContent = q.toFixed(2); $('#wl-b-out', el).textContent = b.toFixed(2);
      const vs = 5 * (1 - q) + 10 * q, vb = 10 * p, top = b * p + (1 - b) * q, P = top > 0 ? b * p / top : null, earn = P == null ? null : P * vb + (1 - P) * vs, best = Math.max(vs, vb), clone = b * vb + (1 - b) * vs;
      const msg = P == null ? 'Nothing in the data ever paid 10, so there is no return of 10 to ask for.' : Math.abs(vs - vb) < 1e-9 ? 'Both actions are worth the same. Every policy is optimal.' : best - earn < 0.005 ? 'Here the request picks the better action, to two decimals.' : earn < clone - 1e-9 ? 'Asking for the best return is worse than copying the data.' : 'Asking for the best return is no worse than copying the data and worse than the best action.';
      $('#wl-out', el).innerHTML = `<div class="big">${P == null ? 'no such trips' : num(earn)} <span style="font-size:0.5em;color:var(--muted)">${P == null ? '' : 'earned when asked for 10'}</span></div><dl><dt>Average pay: safe, bet</dt><dd>${num(vs)}, ${num(vb)}</dd><dt>P(bet | return 10)</dt><dd>${P == null ? 'undefined' : num(P)}</dd><dt>Copying the data earns</dt><dd>${num(clone)}</dd><dt>The better action earns</dt><dd>${num(best)}</dd></dl><p>${msg} Safe pays 5, or 10 by luck. The bet pays 10 or nothing.</p>`;
    }
    ['p', 'q', 'b'].forEach(k => { $(`#wl-${k}`, el).oninput = draw; }); draw();
  })();

  // ------------------------------------------------------------------ measured: from offline to online
  (function online() {
    const el = $('#w-online'), O = D.online, A = [['scratch', 'Q-learning from zeros', '#ddd'], ['naive', 'Q-learning from offline Q-learning', K.bad], ['cql', 'Q-learning from CQL', K.val], ['refit', 'CQL again on old and new data', K.pol], ['calql', 'Cal-QL again on old and new data', K.hi]];
    const last = O.marks.length - 1, B = [[1, '#9aa'], [3, K.pol], [4, K.val], [5, K.hi], [6, K.bad]].map(([i, c]) => ({ x: O.knobs.cql[i], c, m: O.sweep[i], mean: O.tune.cql[i] }));
    body(el, `<div class="row"><label for="wn-b">show <select id="wn-b"><option value="1">five methods, first 100 data sets</option><option value="2">five methods, second 100 data sets</option><option value="s">Q-learning from CQL, five step sizes</option></select></label></div><div class="split"><div class="scroll" id="wn-chart"></div><div class="readout" id="wn-out"></div></div><div id="wn-key"></div>`);
    function draw() {
      const v = $('#wn-b', el).value, sw = v === 's', Z = O.runs[v], pts = m => m.map((y, i) => [O.marks[i], y]);
      const L = sw ? B.map(b => ({ label: `step ${b.x}`, color: b.c, m: b.m, mean: num(b.mean, 3) })) : A.map(([k, n, c]) => ({ label: n, color: c, m: Z[k].m, mean: `${num(Z[k].mean[0], 3)} ± ${num(Z[k].mean[1], 3)}`, dash: k === 'calql' ? '7 6' : '' }));
      $('#wn-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 350, L: 56, xr: [0, 1600], yr: sw ? [0, 0.5] : [-0.8, 0.5], xticks: [0, 400, 800, 1200, 1600], yticks: sw ? [0, 0.1, 0.2, 0.3, 0.4] : [-0.8, -0.4, 0, 0.4], yfmt: y => num(y, 1), xlabel: 'online episodes', ylabel: 'true value of the greedy policy', hlines: [{ y: D.river.vstar, color: '#aaa', label: 'V*', left: true }], series: L.map(q => ({ pts: pts(q.m), color: q.color, points: true, dash: q.dash || '' })), aria: 'Value during online fine-tuning' });
      $('#wn-out', el).innerHTML = `<dl>${L.map(q => `<dt>${q.label}</dt><dd>${num(q.m[0])} → ${num(q.m[last])}<br><span style="color:var(--muted)">mean return ${q.mean}</span></dd>`).join('')}</dl><p>Value before and after 1,600 online episodes, and the mean return while learning, with 10 percent random moves. Measured at the dots. ${sw ? 'Averages over the 100 data sets used for tuning. Steps 0, 0.001 and 0.3 were run too and are not drawn.' : `Step sizes ${['scratch', 'naive', 'cql'].map(k => O.best[k]).join(', ')} and α ${O.best.refit}, ${O.best.calql}, in the order of the list, each the best of eight by mean return on other data sets.`}</p>`;
      $('#wn-key', el).innerHTML = legend(L.map(q => ({ label: q.label, color: q.color })));
    }
    $('#wn-b', el).onchange = draw; draw();
  })();
})();
