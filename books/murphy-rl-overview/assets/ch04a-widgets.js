/* Murphy RL overview, Chapter 4, Sections 4.1 to 4.3: interactive figures. Measured numbers come from ch04a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH04A, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;   // on a phone the charts are drawn narrower, so that their text stays readable
  const num = (v, k) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const th = n => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

  // ------------------------------------------------------------------ table or search
  (function pays() {
    const el = $('#w-switch');
    body(el, `<div class="row">
        <label for="wt-w">grid <select id="wt-w">${Object.keys(D.two).map(w => `<option value="${w}"${w === '21' ? ' selected' : ''}>${w} × ${w}</option>`).join('')}</select></label>
        <label for="wt-d">distance to the goal <input id="wt-d" type="range" min="1" max="10" step="1" value="8"><output id="wt-d-out"></output></label>
        <label for="wt-e">episodes with the same goal <input id="wt-e" type="range" min="1" max="100" step="1" value="10"><output id="wt-e-out"></output></label>
      </div><div class="split"><div class="scroll" id="wt-chart"></div><div class="readout" id="wt-out"></div></div>`);
    function draw() {
      const Z = D.two[$('#wt-w', el).value], ds = $('#wt-d', el);
      ds.max = Z.per.length; const d = +ds.value, e = +$('#wt-e', el).value;
      $('#wt-d-out', el).textContent = d; $('#wt-e-out', el).textContent = e;
      const per = Z.per[d - 1], sum = per.reduce((a, b) => a + b, 0), s = sum * e, top = Math.max(Z.back, s);
      const rows = [['one table, every question paid', Z.back, K.val], ['one table, answers stored', Z.store, K.val], ['a search at every move, every question paid', s, K.model], ['a search at every move, answers stored', per[0], K.model]];
      let svg = '';
      rows.forEach(([n, v, c], i) => { const y = 24 + 62 * i; svg += `<text x="10" y="${y}" style="font-size:15px;fill:${c}">${n}</text><rect x="10" y="${y + 9}" width="${(310 * v / top).toFixed(1)}" height="20" fill="${c}" fill-opacity="0.7"/><text x="${(18 + 310 * v / top).toFixed(1)}" y="${y + 24}" style="font-size:15px;fill:${c}">${th(v)}</text>`; });
      $('#wt-chart', el).innerHTML = `<svg viewBox="0 0 430 256" style="max-width:500px" role="img" aria-label="Model calls of the two kinds of planning, with and without stored answers">${svg}</svg>`;
      const eps = v => `${(v / sum).toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} episodes`;
      $('#wt-out', el).innerHTML = `<dl><dt>One episode by search, every question paid</dt><dd>${th(sum)}</dd><dt>Totals meet, every question paid</dt><dd>${eps(Z.back)}</dd><dt>Totals meet, only the table stores</dt><dd>${eps(Z.store)}</dd><dt>Longest wait before a move, search</dt><dd>${th(per[0])} calls</dd></dl><p>The goal is in the centre and the agent starts to the left of it. The table takes ${Z.sweeps} sweeps over ${th(Z.store)} pairs of cell and move. A search that stores its answers asks nothing new after its first move from this start.</p>`;
    }
    ['w', 'd', 'e'].forEach(k => { $(`#wt-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ depth against quality of the leaves, computed on the spot
  (function horizon() {
    const el = $('#w-horizon'), n = 10, g = 0.9, V0 = D.rhc.V0;
    body(el, `<div class="row">
        <label for="wh-d">depth d <input id="wh-d" type="range" min="1" max="14" step="1" value="3"><output id="wh-d-out"></output></label>
        <label for="wh-l">leaves <select id="wh-l"><option value="zero">zero</option><option value="random">V of the random policy</option><option value="star" selected>V* with errors</option></select></label>
        <label for="wh-e">size of the errors ε <input id="wh-e" type="range" min="0" max="2" step="0.05" value="0.6"><output id="wh-e-out"></output></label>
      </div><div class="split"><div class="scroll" id="wh-chart"></div><div class="readout" id="wh-out"></div></div>`);
    const Qs = V => Array.from({ length: n }, (_, s) => [0, 1].map(a => [[a, 0.9], [1 - a, 0.1]].reduce((t, [go, p]) => { const x = s + (go ? 1 : -1); return t + p * (x < 0 ? 1 : x >= n ? 4 : g * V[x]); }, 0)));
    let Vs = Array(n).fill(0); for (let i = 0; i < 2000; i++) Vs = Qs(Vs).map(q => Math.max(...q));
    function policy(leaf, d) {
      let V = leaf, Q; for (let i = 0; i < d; i++) { Q = Qs(V); V = Q.map(q => Math.max(...q)); }
      return Q.map(q => (Math.abs(q[0] - q[1]) < 1e-12 ? 0.5 : q[1] > q[0] ? 1 : 0));                  // probability of going right
    }
    const worth = pi => { let V = Array(n).fill(0); for (let i = 0; i < 3000; i++) { const Q = Qs(V); V = Q.map((q, s) => (1 - pi[s]) * q[0] + pi[s] * q[1]); } return V; };
    function draw() {
      const d = +$('#wh-d', el).value, kind = $('#wh-l', el).value, e = +$('#wh-e', el).value;
      $('#wh-d-out', el).textContent = d; $('#wh-e-out', el).textContent = kind === 'star' ? e.toFixed(2) : 'not used'; $('#wh-e', el).disabled = kind !== 'star';
      const leaf = kind === 'zero' ? Array(n).fill(0) : kind === 'random' ? V0 : Vs.map((v, i) => v + (i % 2 ? -e : e));
      const eps = Math.max(...leaf.map((v, i) => Math.abs(v - Vs[i]))), pi = policy(leaf, d), W = worth(pi), loss = Vs.map((v, i) => Math.max(0, v - W[i])), worst = Math.max(...loss), top = Math.max(1.7, worst), c = narrow ? 43 : 64;
      let svg = '';
      pi.forEach((q, i) => {
        const X = 4 + i * c, m = X + c / 2 - 2, col = q === 1 ? K.act : K.bad;
        svg += `<rect x="${X}" y="10" width="${c - 4}" height="44" fill="none" stroke="${q === 1 ? '#444' : K.bad}"/><text x="${m}" y="40" text-anchor="middle" style="font-size:24px;fill:${col}">${q === 1 ? '→' : q === 0 ? '←' : '?'}</text>`;
        svg += `<line x1="${X}" x2="${X + c - 4}" y1="230" y2="230" stroke="#666"/><rect x="${X + c * 0.18}" y="${(230 - 130 * loss[i] / top).toFixed(1)}" width="${c * 0.58}" height="${(130 * loss[i] / top).toFixed(1)}" fill="${K.bad}" fill-opacity="0.75"/><text x="${m}" y="${(222 - 130 * loss[i] / top).toFixed(1)}" text-anchor="middle" style="font-size:14px;fill:${K.bad}">${num(loss[i], 2)}</text><text x="${m}" y="250" text-anchor="middle" style="font-size:14px">${i + 1}</text>`;
      });
      $('#wh-chart', el).innerHTML = `<svg viewBox="0 0 ${n * c + 8} 276" role="img" aria-label="Policy and loss in the corridor">${svg}<text x="${n * c / 2}" y="82" text-anchor="middle" style="font-size:14px">value lost in each cell, against V*</text><text x="${n * c / 2}" y="271" text-anchor="middle" style="font-size:14px">cell</text></svg>`;
      const text = worst < 1e-9 ? 'The policy is optimal in every cell.' : 'Red cells do not act optimally; a question mark is a tie, decided by a coin.';
      $('#wh-out', el).innerHTML = `<div class="big">${num(worst, 3)} <span style="font-size:0.5em;color:var(--muted)">largest loss</span></div><dl><dt>Largest error at the leaves</dt><dd>${num(eps, 3)}</dd><dt>Bound 2γ<sup>d</sup>ε/(1 − γ)</dt><dd>${num(20 * g ** d * eps, 2)}</dd></dl><p>${text} Doors as in Scene 4: 1 on the left, 4 on the right.${kind === 'star' ? ' The errors are +ε in the odd cells and −ε in the even ones.' : ''}</p>`;
    }
    ['d', 'l', 'e'].forEach(k => { $(`#wh-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: planners for the cart
  (function mpc() {
    const el = $('#w-mpc'), M = D.mpc, NS = [50, 100, 200, 500, 1000, 2000];
    const sets = {
      tuned: [['shoot', 'random shooting', K.hi], ['cem', 'CEM', K.adv, 'elite share'], ['mppi', 'MPPI', K.pol, 'λ ='], ['smcend', 'SMC, V at the end only', K.model, 'η ='], ['smc', 'SMC, exact V at every move', K.off, 'η =']],
      reuse: [['cem|1', 'CEM, plan reused', K.adv], ['cem|0', 'CEM, fresh start', K.rew], ['mppi|1', 'MPPI, plan reused', K.pol], ['mppi|0', 'MPPI, fresh start', K.state]],
      lam: [['mppi0.3|1', 'MPPI, λ = 0.3', K.bad], ['mppi|1', 'MPPI, λ = 1', K.pol], ['mppi3|1', 'MPPI, λ = 3', K.act]]
    };
    body(el, `<div class="row"><label for="wm-s">compare <select id="wm-s"><option value="tuned">planners, each tuned</option><option value="reuse">reuse the last plan, or not</option><option value="lam">the temperature of MPPI</option></select></label>
        <label for="wm-n">plans per decision <input id="wm-n" type="range" min="0" max="5" step="1" value="2"><output id="wm-n-out"></output></label>
        <label for="wm-y">axis <select id="wm-y"><option value="6">0 to 6</option><option value="12">0 to 12</option><option value="3">0 to 3</option></select></label></div>
      <div class="split"><div class="scroll" id="wm-chart"></div><div class="readout" id="wm-out"></div></div><div id="wm-leg"></div>`);
    function draw() {
      const set = sets[$('#wm-s', el).value], i = +$('#wm-n', el).value, top = +$('#wm-y', el).value;
      $('#wm-n-out', el).textContent = th(NS[i]);
      const series = []; let cut = 0;
      set.forEach(([k, , c]) => { series.push({ pts: M[k].map(q => [q[0], q[1]]), color: c, points: true }); M[k].forEach(q => { cut += q[1] > top; series.push({ pts: [[q[0], q[1] - q[2]], [q[0], q[1] + q[2]]], color: c, width: 1.4 }); }); });
      $('#wm-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 350, L: 56, xlog: true, xr: [450, 22000], yr: [0, top], xticks: [500, 1000, 2000, 5000, 10000, 20000], yticks: top > 6 ? [0, 3, 6, 9, 12] : top > 3 ? [0, 2, 4, 6] : [0, 1, 2, 3], xfmt: v => (v >= 1000 ? `${v / 1000}k` : v), xlabel: 'model calls per decision (logarithmic scale)', ylabel: 'cost above the optimum', series, vlines: [{ x: 10 * NS[i], color: K.hi }], aria: 'Cost of the planners against model calls' });
      const best = Math.min(...set.filter(([k]) => k !== 'smc').map(([k]) => M[k][i][1])), tuned = $('#wm-s', el).value === 'tuned';
      const how = (k, w) => (tuned ? `<br><span style="color:var(--muted)">noise ${M[k][i][5]}${w ? `, ${w} ${M[k][i][6]}` : ''}</span>` : '');
      $('#wm-out', el).innerHTML = `<dl>${set.map(([k, n, , w]) => `<dt>${n}</dt><dd>${M[k][i][1].toFixed(M[k][i][2] < 0.01 ? 3 : 2)} ± ${M[k][i][2].toFixed(M[k][i][2] < 0.01 ? 3 : 2)}${M[k][i][1] === best ? ' ◂' : ''}${how(k, w)}</dd>`).join('')}</dl><p>Mean ± standard error of 200 runs at ${th(10 * NS[i])} calls per decision; ◂ marks the smallest mean${tuned ? ' of the first four' : ''}. An optimal controller pays 18.03 in total.${tuned ? ' Grey: the setting chosen among 45 on other seeds. The last row uses the exact value function after every move, which the others do not get.' : $('#wm-s', el).value === 'reuse' ? ' Fixed settings: noise 2, for MPPI λ = 1, for CEM the best tenth.' : ' Noise 2, last plan reused.'}${cut ? ` ${cut === 1 ? 'One point lies' : `${cut} points lie`} above the axis.` : ''}</p>`;
      $('#wm-leg', el).innerHTML = legend(set.map(([, n, c]) => ({ label: n, color: c })));
    }
    ['s', 'n', 'y'].forEach(k => { $(`#wm-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: how much planning, at which price
  (function price() {
    const el = $('#w-dyna'), R = D.dyna;
    body(el, `<div class="row"><label for="wy-p">price of a model call, in real steps <input id="wy-p" type="range" min="-5" max="1" step="0.25" value="-2"><output id="wy-p-out"></output></label></div>
      <div class="split"><div class="scroll" id="wy-chart"></div><div class="readout" id="wy-out"></div></div>${legend([{ label: 'real steps', color: K.state }, { label: 'price of the imagined steps', color: K.model }])}`);
    function draw() {
      const x = +$('#wy-p', el).value, pr = x <= -5 ? 0 : 10 ** x, tot = R.map(q => q[1] + pr * q[6]), best = tot.indexOf(Math.min(...tot)), top = 10000, X = v => 74 + 270 * Math.min(1, v / top);
      $('#wy-p-out', el).textContent = pr === 0 ? '0' : pr < 0.01 ? pr.toPrecision(1) : pr < 1 ? pr.toFixed(2) : pr.toFixed(1);
      let svg = '', cut = 0;
      R.forEach((q, i) => {
        const y = 14 + 42 * i, over = tot[i] > top; cut += over;
        svg += `<text x="64" y="${y + 18}" text-anchor="end" style="font-size:15px${i === best ? `;fill:${K.hi}` : ''}">N = ${q[0]}</text><rect x="74" y="${y}" width="${(X(q[1]) - 74).toFixed(1)}" height="26" fill="${K.state}" fill-opacity="0.75"/><rect x="${X(q[1]).toFixed(1)}" y="${y}" width="${(X(tot[i]) - X(q[1])).toFixed(1)}" height="26" fill="${K.model}" fill-opacity="0.75"/><text x="${(X(tot[i]) + 6).toFixed(1)}" y="${y + 18}" style="font-size:14px${i === best ? `;fill:${K.hi}` : ''}">${over ? '→ ' : ''}${th(tot[i])}</text>`;
      });
      $('#wy-chart', el).innerHTML = `<svg viewBox="0 0 430 296" style="max-width:500px" role="img" aria-label="Total price for each number of planning steps">${svg}<text x="209" y="286" text-anchor="middle" style="font-size:14px">total price, in real steps (axis 0 to 10,000)</text></svg>`;
      const close = R.filter((q, i) => i !== best && tot[i] - tot[best] < 2 * Math.hypot(q[2] * (1 + pr * q[0]), R[best][2] * (1 + pr * R[best][0]))).map(q => q[0]);
      $('#wy-out', el).innerHTML = `<div class="big">N = ${R[best][0]} <span style="font-size:0.5em;color:var(--muted)">has the smallest mean</span></div><dl><dt>Its real steps</dt><dd>${th(R[best][1])} ± ${th(R[best][2])}</dd><dt>Its model calls</dt><dd>${th(R[best][6])}</dd></dl><p>Until the greedy path is the shortest one; means of 200 runs. ${close.length ? `Within two standard errors of the difference: N = ${close.join(', ')}.` : 'No other N is within two standard errors.'}${cut ? ' An arrow marks a bar that is cut at the edge.' : ''}</p>`;
    }
    $('#wy-p', el).oninput = draw;
    draw();
  })();
})();
