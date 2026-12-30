/* Murphy RL overview, Chapter 5, Section 5.3: interactive figures. Measured curves come from ch05b-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH05B, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const slider = (id, label, min, max, step, value) => `<label for="${id}"><span id="${id}-name">${label}</span> <input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output id="${id}-out"></output></label>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const clip = v => Math.min(1, Math.max(0, v));

  // ------------------------------------------------------------------ learning dynamics on a 2 by 2 zero-sum game
  (function learn() {
    const el = $('#w-learn');
    const G = { pennies: [[[1, -1], [-1, 1]], 0.5], biased: [[[2, -1], [-1, 1]], 0.4] };
    body(el, `<div class="row">
        <label for="wl-g">game <select id="wl-g"><option value="pennies">matching pennies</option><option value="biased">biased pennies, two heads pay 2</option></select></label>
        <label for="wl-r">rule <select id="wl-r"><option value="gradient">gradient ascent (5.44)</option><option value="wolf">win or learn fast</option><option value="magnet">magnetic mirror descent (5.64)</option></select></label>
        ${slider('wl-k', 'step size', 0.01, 0.3, 0.01, 0.05)}${slider('wl-s', 'strength', 0, 1, 0.05, 0.5)}
      </div><div class="split"><div class="scroll" id="wl-map"></div><div class="readout" id="wl-out"></div></div>${legend([{ label: 'policies of the moment, 400 updates', color: K.pol }, { label: 'average so far', color: '#fff' }, { label: 'Nash equilibrium', color: K.hi }])}`);
    const expl = (A, x, y) => { const r = A.map(q => q[0] * y + q[1] * (1 - y)), c = [0, 1].map(j => A[0][j] * x + A[1][j] * (1 - x)); return (Math.max(...r) - Math.min(...c)) / 2; };
    function run(A, e, rule, k, s) {
      let x = 0.8, y = 0.5; const path = [[x, y]], val = (a, b) => a * b * A[0][0] + a * (1 - b) * A[0][1] + (1 - a) * b * A[1][0] + (1 - a) * (1 - b) * A[1][1];
      const soft = (p, q, a) => { const L = (v, w) => (Math.log(Math.max(v, 1e-300)) + k * (a * Math.log(0.5) + w)) / (1 + a * k); const d = L(1 - p, q[1]) - L(p, q[0]); return 1 / (1 + Math.exp(d)); };
      for (let t = 0; t < 400; t++) {
        const q1 = A.map(r => r[0] * y + r[1] * (1 - y)), q2 = [0, 1].map(j => -(A[0][j] * x + A[1][j] * (1 - x)));
        if (rule === 'magnet') [x, y] = [soft(x, q1, s), soft(y, q2, s)];
        else { const u = val(x, y), w = rule === 'wolf', k1 = w && u > val(e, y) ? k * s : k, k2 = w && -u > -val(x, e) ? k * s : k; [x, y] = [clip(x + k1 * (q1[0] - q1[1])), clip(y + k2 * (q2[0] - q2[1]))]; }
        path.push([x, y]);
      }
      return path;
    }
    function draw() {
      const [A, e] = G[$('#wl-g', el).value], rule = $('#wl-r', el).value, k = +$('#wl-k', el).value, s = +$('#wl-s', el).value;
      $('#wl-k-out', el).textContent = k.toFixed(2); $('#wl-s', el).disabled = rule === 'gradient';
      $('#wl-s-name', el).textContent = rule === 'magnet' ? 'magnet α' : rule === 'wolf' ? 'step when winning ÷ step when losing' : 'strength'; $('#wl-s-out', el).textContent = rule === 'gradient' ? 'not used' : s.toFixed(2);
      const P = run(A, e, rule, k, s); let a = 0, b = 0; const M = P.map(([x, y], i) => { a += x; b += y; return [a / (i + 1), b / (i + 1)]; });
      const X = v => 50 + 320 * v, Y = v => 340 - 320 * v, line = (Q, c, w) => `<polyline points="${Q.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ')}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
      let svg = `<rect x="50" y="20" width="320" height="320" fill="none" stroke="#666"/>`;
      [0, 0.5, 1].forEach(v => { svg += `<text x="${X(v)}" y="360" text-anchor="middle">${v}</text><text x="42" y="${Y(v) + 5}" text-anchor="end">${v}</text>`; });
      const end = P[400], m = M[400];
      svg += line(P, K.pol, 1.4) + line(M, '#fff', 2.6) + `<circle cx="${X(e)}" cy="${Y(e)}" r="8" fill="none" stroke="${K.hi}" stroke-width="2.6"/><circle cx="${X(0.8)}" cy="${Y(0.5)}" r="4" fill="${K.pol}"/><circle cx="${X(end[0])}" cy="${Y(end[1])}" r="6" fill="${K.pol}" stroke="#000"/><circle cx="${X(m[0])}" cy="${Y(m[1])}" r="5" fill="#fff" stroke="#000"/>`;
      svg += `<text x="210" y="382" text-anchor="middle">P(heads), player 1</text><text transform="translate(14 180) rotate(-90)" text-anchor="middle">P(heads), player 2</text>`;
      $('#wl-map', el).innerHTML = `<svg viewBox="0 0 390 392" role="img" aria-label="Path of the two policies">${svg}</svg>`;
      const late = P.slice(301).map(q => expl(A, q[0], q[1])), lo = Math.min(...late), hi = Math.max(...late), still = Math.max(...P.slice(301).map(q => Math.hypot(q[0] - end[0], q[1] - end[1]))) < 1e-3;
      $('#wl-out', el).innerHTML = `<div class="big">${num(expl(A, ...end), 3)} <span style="font-size:0.5em;color:var(--muted)">exploitability after 400 updates</span></div><dl><dt>Average policies</dt><dd>${num(expl(A, ...m), 3)}</dd><dt>Range over the last 100 updates</dt><dd>${num(lo, 3)} to ${num(hi, 3)}</dd><dt>Policies at the end</dt><dd>${num(end[0])}, ${num(end[1])}</dd></dl><p>${still ? 'The policies have stopped moving, to three decimals.' : 'The policies are still moving.'} Both start at 0.8 and 0.5.</p>`;
    }
    ['k', 's'].forEach(i => { $(`#wl-${i}`, el).oninput = draw; }); ['g', 'r'].forEach(i => { $(`#wl-${i}`, el).onchange = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ sum and monotone mix on the penalty game
  (function mix() {
    const el = $('#w-mix'), N = [0, 1, 2], cells = N.flatMap(i => N.map(j => [i, j]));
    body(el, `<div class="row">${slider('wm-p', 'penalty p', 0, 20, 0.5, 12)}${slider('wm-x', 'chance x of A in the data, each agent', 0.05, 0.95, 0.01, 0.33)}</div><div class="split"><div class="scroll" id="wm-map"></div><div class="readout" id="wm-out"></div></div>`);
    // upper sets of the 3 by 3 grid, ranks increasing: row r holds the columns c >= s[r], with s falling
    const ups = []; for (let a = 0; a <= 3; a++) for (let b = 0; b <= a; b++) for (let c = 0; c <= b; c++) ups.push(cells.map(([i, j]) => j >= [a, b, c][i]));
    const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];   // orders[k][rank] = action
    const iso = (v, w) => cells.map((_, c) => {                                             // max over upper sets, min over lower sets, of the mean on their overlap
      let best = -Infinity;
      for (const U of ups) if (U[c]) { let low = Infinity; for (const V of ups) if (!V[c]) { let a = 0, b = 0; for (let d = 0; d < 9; d++) if (U[d] && !V[d]) { a += w[d] * v[d]; b += w[d]; } low = Math.min(low, a / b); } best = Math.max(best, low); }
      return best;
    });
    function fits(p, x) {
      const px = [x, (1 - x) / 2, (1 - x) / 2], M = N.map(i => N.map(j => (i || j ? (i && j ? 0 : -p) : 8)));
      const row = N.map(i => N.reduce((s, j) => s + px[j] * M[i][j], 0)), m = N.reduce((s, i) => s + px[i] * row[i], 0), add = N.map(i => N.map(j => row[i] + row[j] - m));
      const err = F => cells.reduce((s, [i, j]) => s + px[i] * px[j] * (F[i][j] - M[i][j]) ** 2, 0); let best = null;
      for (const r of orders) for (const c of orders) {
        const f = iso(cells.map(([i, j]) => M[r[i]][c[j]]), cells.map(([i, j]) => px[r[i]] * px[c[j]])), F = N.map(() => [0, 0, 0]); cells.forEach(([i, j], k) => { F[r[i]][c[j]] = f[k]; });
        const e = err(F); if (!best || e < best.e - 1e-9) best = { e, F, top: [r[2], c[2]] };
      }
      const s = row[0] > row[1] + 1e-9 ? 0 : 1;
      return { M, row, add, addErr: err(add), addTop: [s, s], mono: best };
    }
    function draw() {
      const p = +$('#wm-p', el).value, x = +$('#wm-x', el).value, f = fits(p, x); $('#wm-p-out', el).textContent = p; $('#wm-x-out', el).textContent = x.toFixed(2);
      const T = (title, v, x0, y0, color, hi) => { let s = `<text x="${x0 + 90}" y="${y0 - 26}" text-anchor="middle" style="fill:${color}">${title}</text>`; N.forEach(i => { s += `<text x="${x0 + 30 + 60 * i}" y="${y0 - 6}" text-anchor="middle">${'ABC'[i]}</text><text x="${x0 - 10}" y="${y0 + 26 + 40 * i}" text-anchor="end">${'ABC'[i]}</text>`; }); cells.forEach(([i, j]) => { const on = hi && hi[0] === i && hi[1] === j; s += `<rect x="${x0 + 60 * j + 1.5}" y="${y0 + 40 * i + 1.5}" width="57" height="37" fill="none" stroke="${on ? K.hi : '#444'}" stroke-width="${on ? 3 : 1}"/><text x="${x0 + 60 * j + 30}" y="${y0 + 40 * i + 26}" text-anchor="middle" style="fill:${color}">${num(v[i][j], Number.isInteger(v[i][j]) ? 0 : 1)}</text>`; }); return s; };
      $('#wm-map', el).innerHTML = `<svg viewBox="0 0 470 390" role="img" aria-label="Reward table, best sum and best monotone mix">${T('reward of the team', f.M, 145, 50, K.rew)}${T('best sum', f.add, 30, 250, K.val, f.addTop)}${T('best monotone mix', f.mono.F, 270, 250, K.val, f.mono.top)}</svg>`;
      const say = t => (t[0] === 0 && t[1] === 0 ? '(A, A), reward 8' : `(${'ABC'[t[0]]}, ${'ABC'[t[1]]}), reward ${num(f.M[t[0]][t[1]], Number.isInteger(f.M[t[0]][t[1]]) ? 0 : 1)}`), th = p / (8 + 2 * p);
      $('#wm-out', el).innerHTML = `<dl><dt>The sum chooses</dt><dd>${say(f.addTop)}</dd><dt>The best monotone mix chooses</dt><dd>${say(f.mono.top)}</dd><dt>Mean squared error: sum, monotone</dt><dd>${num(f.addErr, 1)}, ${num(f.mono.e, 1)}</dd><dt>An independent learner’s values of A, B</dt><dd>${num(f.row[0])}, ${num(f.row[1])}</dd></dl><p>The sum and the independent learner prefer A when x is above p/(8 + 2p) = ${th.toFixed(3)}. Yellow: the greedy joint action. Actions B and C are interchangeable, so of equally good choices one is shown. These are exact best fits. A trained network can end elsewhere, as Scene 7 shows.</p>`;
    }
    ['p', 'x'].forEach(k => { $(`#wm-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ variance of three baselines
  (function credit() {
    const el = $('#w-credit');
    body(el, `<div class="row">${slider('wc-n', 'agents', 1, 10, 1, 4)}${slider('wc-p', 'chance that an agent plays 1', 0.05, 0.95, 0.05, 0.5)}${slider('wc-c', 'extra reward for each pair of ones', -2, 2, 0.25, 0)}</div><div class="split"><div class="scroll" id="wc-chart"></div><div class="readout" id="wc-out"></div></div>`);
    const choose = (n, k) => { let v = 1; for (let i = 0; i < k; i++) v = v * (n - i) / (i + 1); return v; };
    function draw() {
      const n = +$('#wc-n', el).value, p = +$('#wc-p', el).value, c = +$('#wc-c', el).value, R = k => k + c * k * (k - 1) / 2, P = k => choose(n - 1, k) * p ** k * (1 - p) ** (n - 1 - k);
      $('#wc-n-out', el).textContent = n; $('#wc-p-out', el).textContent = p.toFixed(2); $('#wc-c-out', el).textContent = num(c);
      let V = 0; for (let k = 0; k < n; k++) V += P(k) * (p * R(k + 1) + (1 - p) * R(k));
      const res = [0, V, null].map(b => { let m = 0, s = 0; for (let k = 0; k < n; k++) { const base = b === null ? p * R(k + 1) + (1 - p) * R(k) : b; [[1, p, 1 - p], [0, 1 - p, -p]].forEach(([a, w, g]) => { const z = (R(k + a) - base) * g; m += P(k) * w * z; s += P(k) * w * z * z; }); } return [m, Math.max(0, 2 * (s - m * m))]; });
      const top = Math.max(...res.map(r => r[1]), 1e-9), X = v => 60 + 300 * v / top; let svg = `<line x1="60" x2="60" y1="14" y2="236" stroke="#888"/>`;
      [['none', '#bbb'], ['V', K.val], ['own', K.adv]].forEach(([l, col], i) => { const y = 24 + 72 * i, v = res[i][1]; svg += `<text x="52" y="${y + 29}" text-anchor="end" style="fill:${col}">${l}</text><rect x="60" y="${y}" width="${(X(v) - 60).toFixed(1)}" height="46" fill="${col}" fill-opacity="0.75"/><text x="${X(v) + 8}" y="${y + 29}" style="fill:${col}">${num(v, 3)}</text>`; });
      $('#wc-chart', el).innerHTML = `<svg viewBox="0 0 440 268" role="img" aria-label="Variance of the gradient sample with three baselines">${svg}<text x="210" y="260" text-anchor="middle">variance, summed over both logits</text></svg>`;
      const a = res[1][1], b = res[2][1], text = n === 1 ? 'With one agent the two baselines are the same number.' : Math.abs(a - b) < 1e-9 * (1 + a) ? 'V and the counterfactual baseline are equally good here.' : b < a ? 'The counterfactual baseline has the smaller variance here.' : 'The plain baseline V has the smaller variance here.';
      $('#wc-out', el).innerHTML = `<dl><dt>Mean gradient, logit of 1</dt><dd>${num(res[0][0], 3)}</dd><dt>No baseline</dt><dd>${num(res[0][1], 3)}</dd><dt>V = ${num(V)}</dt><dd>${num(a, 3)}</dd><dt>Counterfactual, “own”</dt><dd>${num(b, 3)}</dd></dl><p>${text} The bars are scaled to the longest one. Reward: the number of ones, plus the extra for each pair. The mean gradient is the same for all three.</p>`;
    }
    ['n', 'p', 'c'].forEach(k => { $(`#wc-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: five methods on Kuhn poker
  (function kuhn() {
    const el = $('#w-kuhn'), U = D.kuhn, lg = Math.log10;
    body(el, `<div class="row"><label for="wk-m">method <select id="wk-m"><option value="cfr">CFR, all six deals</option><option value="sampled">CFR, one sampled deal</option><option value="fixed">magnetic mirror descent, α = η = 0.2</option><option value="fall">magnetic mirror descent, α = 1/√k, η = 4/√k</option></select></label></div>
      <div class="split"><div class="scroll" id="wk-chart"></div><div class="readout" id="wk-out"></div></div>${legend([{ label: 'average policies', color: '#fff' }, { label: 'current policies', color: K.pol }])}`);
    const base = { W: narrow ? 440 : 660, H: 350, L: 62, yr: [-3, 0], yticks: [-3, -2, -1, 0], yfmt: v => ({ '-3': '0.001', '-2': '0.01', '-1': '0.1', 0: '1' }[v]), xr: [0, 4], xticks: [0, 1, 2, 3, 4], xfmt: v => (10 ** v).toLocaleString('en-US'), xlabel: 'iteration (logarithmic scale)', ylabel: 'exploitability (logarithmic scale)', aria: 'Exploitability on Kuhn poker' };
    const S = (rows, color, i = 1, o = {}) => Object.assign({ pts: rows.map(r => [lg(r[0]), lg(r[i])]), color }, o), last = r => r[r.length - 1], at = (r, k) => r.find(q => q[0] === k);
    function draw() {
      const m = $('#wk-m', el).value; let series, text; const big = (v, l) => `<div class="big">${v} <span style="font-size:0.5em;color:var(--muted)">${l}</span></div>`;
      if (m === 'cfr') { series = [S(U.cfrLast, K.pol), S(U.cfrAvg, '#fff')]; text = big(last(U.cfrAvg)[1].toFixed(4), 'average, iteration 10,000') + `<dl><dt>Average, iteration 1,000</dt><dd>${at(U.cfrAvg, 1000)[1].toFixed(4)}</dd><dt>Current, iteration 1,000</dt><dd>${at(U.cfrLast, 1000)[1].toFixed(3)}</dd><dt>Current, iteration 10,000</dt><dd>${last(U.cfrLast)[1].toFixed(3)}</dd></dl><p>One deterministic run, read at 60 iterations. Between these the current policies move too.</p>`; }
      else if (m === 'sampled') {
        series = ['0', '1'].flatMap(b => [S(U['sampled' + b], '#fff', 1, { dash: b === '1' ? '6 5' : '' }), S(U['sampled' + b], K.pol, 3, { dash: b === '1' ? '6 5' : '' })]);
        const f = (b, i) => `${last(U['sampled' + b])[i].toFixed(i === 1 ? 4 : 3)} ± ${last(U['sampled' + b])[i + 1].toFixed(i === 1 ? 4 : 3)}`;
        text = `<dl><dt>Average, iteration 3,000</dt><dd>${f('0', 1)}<br>${f('1', 1)}</dd><dt>Current, iteration 3,000</dt><dd>${f('0', 3)}<br>${f('1', 3)}</dd></dl><p>Two batches of 20 seeds, solid and dashed, mean ± standard error. An iteration walks one deal in place of six.</p>`;
      } else { const r = m === 'fixed' ? U.mmdFixed : U.mmdFall; series = [S(r, K.pol)]; text = big(last(r)[1].toFixed(4), 'last policy, iteration 10,000') + `<dl><dt>Last policy, iteration 100</dt><dd>${at(r, 100)[1].toFixed(4)}</dd><dt>Last policy, iteration 1,000</dt><dd>${at(r, 1000)[1].toFixed(4)}</dd><dt>CFR average, iteration 1,000</dt><dd>${at(U.cfrAvg, 1000)[1].toFixed(4)}</dd></dl><p>${m === 'fixed' ? 'One deterministic run. It stops at the agent quantal response equilibrium for α = 0.2, and the rest is the price of the magnet.' : 'One deterministic run. The two constants are the best of 24 pairs at iteration 1,000, and four of the 24 beat CFR there. CFR has no constants to tune.'} There is no average to compute.</p>`; }
      $('#wk-chart', el).innerHTML = chart(Object.assign({}, base, { series })); $('#wk-out', el).innerHTML = text;
    }
    $('#wk-m', el).onchange = draw; draw();
  })();
})();
