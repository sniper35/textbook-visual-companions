/* Murphy RL overview, Sections 4.4 and 4.5: interactive and measured figures. Measured numbers come from ch04b-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH04B, K = RLFig.K, WHITE = '#dddddd';
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');

  // draw a chart as wide as its box, so that nothing hides behind a sideways scroll on a phone, and again when the box changes
  const width = (id, el) => { const w = $(id, el).clientWidth; return w && w < 560 && window.innerWidth < 900 ? Math.max(300, w) : 620; };
  const fit = (box, wide, make) => { const go = () => { const w = box.clientWidth; box.innerHTML = make(w && w < 560 ? Math.max(300, w) : wide); }; go(); let last = box.clientWidth; window.addEventListener('resize', () => { if (box.clientWidth !== last) { last = box.clientWidth; go(); } }); };

  // ------------------------------------------------------------------ the corridor for any quality of the signs (the same algorithm as code/ch04b_examples.py)
  const NAMES = [['OP+RP', 'observations and rewards'], ['ZP+RP', 'own next code and rewards'], ['VP', 'values Q*'], ['PP', 'best action'], ['RP', 'rewards'], ['OP', 'observations'], ['ZP', 'own next code']];
  function solve(q1, q2, leave) {
    const like = (g, w) => [...w].reduce((v, x, i) => v * (x === g ? [q1, q2][i] : 1 - [q1, q2][i]), 1), bel = w => like('L', w) / (like('L', w) + like('R', w)), rd = x => String(Math.round(x * 1e9) / 1e9 + 0);
    const steps = [0, 1, 2].map(t => (t === 0 ? ['L', 'R'] : ['LL', 'LR', 'RL', 'RR']).flatMap(w => [0, 1].map(c => {
      const b = bel(w);
      if (t === 0) { const pl = b * q2 + (1 - b) * (1 - q2); return { h: w + c, r: [0], go: [[`L${1 - c}`, pl, `${w}L${1 - c}`], [`R${1 - c}`, 1 - pl, `${w}R${1 - c}`]] }; }
      return { h: w + c, w, c, r: t === 2 ? [2 * b - 1, 1 - 2 * b, leave] : [0], go: [[String(1 - c), 1, t === 1 ? w + (1 - c) : null]] };
    })));
    const out = {};
    for (const [target] of NAMES) for (const rec of [false, true]) {
      let after = {}, qn = {};
      const codes = [];
      for (const t of [2, 1, 0]) {
        const ids = {}, now = {}, q = {};
        for (const x of steps[t]) {
          q[x.h] = x.r.map(v => v + x.go.reduce((a, [, p, h]) => a + (h ? p * Math.max(...qn[h]) : 0), 0));
          const obs = x.go.map(([o, p]) => o + ':' + rd(p)).join(), to = x.go.map(([o, , h]) => (t === 0 ? o[0] : '') + '>' + (h ? after[h] : '-')).join(), law = {}, rew = x.r.map(rd).join(), top = Math.max(...q[x.h]);
          x.go.forEach(([, p, h]) => { const z = h ? after[h] : '-'; law[z] = (law[z] || 0) + p; });
          const lw = Object.keys(law).sort().map(z => z + ':' + rd(law[z])).join();
          const key = { RP: rew, VP: q[x.h].map(rd).join(), PP: q[x.h].map(v => v > top - 1e-9).join(), OP: obs, 'OP+RP': obs + '|' + rew, ZP: lw, 'ZP+RP': lw + '|' + rew }[target] + (rec ? '|' + to : '');
          if (!(key in ids)) ids[key] = Object.keys(ids).length;
          now[x.h] = ids[key];
        }
        codes[t] = now; after = now; qn = q;
      }
      const group = {};
      for (const x of steps[2]) { const g = codes[1][x.w + (1 - x.c)] + '/' + x.c, p = 0.25 * (like('L', x.w) + like('R', x.w)); group[g] = group[g] || [0, 0, 0]; x.r.forEach((v, j) => { group[g][j] += p * v; }); }
      (out[target] = out[target] || {})[rec ? 'rec' : 'alone'] = { n: codes.map(c => new Set(Object.values(c)).size), v: Object.values(group).reduce((a, g) => a + Math.max(...g), 0) };
    }
    return out;
  }
  window.CH04B_SOLVE = solve;                                  // read by the browser test that compares it with the Python version
  (function targets() {
    const el = $('#w-targets');
    body(el, `<div class="row">
        <label for="wt-1">first sign right <input id="wt-1" type="range" min="0.5" max="0.95" step="0.05" value="0.8"><output id="wt-1-out"></output></label>
        <label for="wt-2">second sign right <input id="wt-2" type="range" min="0.5" max="0.95" step="0.05" value="0.6"><output id="wt-2-out"></output></label>
        <label for="wt-3">walking away pays <input id="wt-3" type="range" min="0" max="1" step="0.05" value="0.5"><output id="wt-3-out"></output></label>
      </div>
      <div class="tablewrap"><table class="data"><thead><tr><th>trained to predict</th><th>codes at time 0, 1, 2</th><th>carried, it earns</th><th>codes with (4.29)</th><th>carried, it earns</th></tr></thead><tbody id="wt-rows"></tbody></table></div><p id="wt-say"></p>`);
    function draw() {
      const [a, b, c] = ['#wt-1', '#wt-2', '#wt-3'].map(id => +$(id, el).value);
      ['#wt-1', '#wt-2', '#wt-3'].forEach((id, i) => { $(id + '-out', el).textContent = [a, b, c][i].toFixed(2); });
      const S = solve(a, b, c), best = S['OP+RP'].rec.v, full = x => x.v > best - 1e-9;
      $('#wt-rows', el).innerHTML = NAMES.map(([k, w]) => `<tr><td>${w} (${k})</td>${['alone', 'rec'].map(q => `<td>${S[k][q].n.join(', ')}</td><td style="color:${full(S[k][q]) ? K.val : K.bad}">${S[k][q].v.toFixed(3)}</td>`).join('')}</tr>`).join('');
      const lost = q => NAMES.filter(([k]) => !full(S[k][q])).map(([k]) => k).join(', ');
      $('#wt-say', el).innerHTML = `Best possible: ${best.toFixed(3)}. ` + (lost('alone') ? `Coarsest codes that lose something here: ${lost('alone')}. With (4.29) added: ${lost('rec') || 'none'}.` : 'At this setting no code loses anything, because the signs do not change what is worth doing.');
    }
    ['#wt-1', '#wt-2', '#wt-3'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: how fast must the predictor be?
  (function predictor() {
    const el = $('#w-predictor'), Z = D.collapse, both = k => Z.ratios.map((q, i) => [q, (Z.sweep[k][i][0] + Z.sweep[k][i][1]) / 2]);
    body(el, `<div class="scroll" id="wp-chart"></div>${legend([{ label: 'stop-gradient, 200 starts', color: K.val }, { label: 'slow copy (EMA) as the target, 200 starts', color: K.model }])}`);
    fit($('#wp-chart', el), 860, W => chart({ W, H: 340, xlog: true, xr: [0.03, 10], yr: [0, 100], xticks: Z.ratios, yticks: [0, 25, 50, 75, 100], xlabel: 'predictor step / encoder step (log scale)', ylabel: 'percent of runs collapsed',
      series: [{ pts: both('stop'), color: K.val, points: true }, { pts: both('ema'), color: K.model, points: true }], aria: 'Share of collapsed runs against the relative speed of the predictor' }));
  })();

  // ------------------------------------------------------------------ explore: how long a rollout?
  (function rollout() {
    const el = $('#w-rollout'), N = 12, g = 0.9, P = 0.6, V = D.compound.V, KM = 30;
    body(el, `<div class="row">
        <label for="wr-p">the model’s chance to advance (truth 0.60) <input id="wr-p" type="range" min="0.4" max="1" step="0.05" value="0.8"><output id="wr-p-out"></output></label>
        <label for="wr-d">noise of the critic <input id="wr-d" type="range" min="0" max="3" step="0.25" value="1"><output id="wr-d-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wr-chart"></div><div class="readout" id="wr-out"></div></div>`);
    function curves(ph, d) {
      let est = V.slice(), M = V.map((_, i) => V.map((__, j) => +(i === j)));
      const out = [], adv = f => i => ph * f(Math.min(i + 1, N - 1)) + (1 - ph) * f(i);
      for (let k = 0; k <= KM; k++) {
        const m = est.reduce((a, v, i) => a + (v - V[i]) ** 2, 0) / N, c = d * d * g ** (2 * k) * M.reduce((a, row) => a + row.reduce((b, x) => b + x * x, 0), 0) / N;
        out.push([Math.sqrt(m), Math.sqrt(c), Math.sqrt(m + c)]);
        const val = i => +(i === N - 1) + g * est[i], e2 = V.map((_, i) => adv(val)(i)), M2 = V.map((_, i) => V.map((__, j) => adv(q => M[q][j])(i)));
        est = e2; M = M2;
      }
      return out;
    }
    window.CH04B_CURVES = curves;
    function draw() {
      const ph = +$('#wr-p', el).value, d = +$('#wr-d', el).value, E = curves(ph, d), tot = E.map(q => q[2]), low = Math.min(...tot), k = tot.findIndex(v => v < low + 1e-9), exact = Math.abs(ph - P) < 1e-9;
      $('#wr-p-out', el).textContent = ph.toFixed(2); $('#wr-d-out', el).textContent = d.toFixed(2);
      const top = Math.max(0.5, Math.ceil(Math.max(...tot) * 2.1) / 2), col = j => E.map((q, i) => [i, q[j]]);
      $('#wr-chart', el).innerHTML = chart({ W: width('#wr-chart', el), H: 340, xr: [0, KM], yr: [0, top], xticks: [0, 5, 10, 15, 20, 25, 30], yticks: [0, top / 2, top], yfmt: v => v.toFixed(2), xlabel: 'model steps k before the critic takes over', ylabel: 'error of the value',
        series: [{ pts: col(0), color: K.model }, { pts: col(1), color: K.val }, { pts: col(2), color: WHITE, width: 3 }], vlines: [{ x: k, color: K.hi }], aria: 'Error of a k-step model rollout with a noisy critic' })
        + legend([{ label: 'from the model', color: K.model }, { label: 'from the critic', color: K.val }, { label: 'both', color: WHITE }, { label: 'best k', color: K.hi }]);
      const say = d === 0 && exact ? 'Model and critic are both exact, so every k gives the right value.' : d === 0 ? 'The critic is exact. Every model step can only add error, so use none.' : exact ? 'The model is exact. Longer rollouts always help, and the best k is the last one shown.' : k === KM ? 'Here the critic is the weaker part, and the longest rollout shown is the best.' : k === 0 ? 'Here the model is the weaker part. Do not use it.' : 'A short rollout is best: long enough to dilute the critic’s noise, short enough to keep the model’s error small.';
      $('#wr-out', el).innerHTML = `<div class="big">k = ${d === 0 && exact ? 'any' : k} <span style="font-size:0.5em;color:var(--muted)">best rollout, up to ${KM}</span></div><dl><dt>Error at the best k</dt><dd>${low.toFixed(3)}</dd><dt>Critic alone, k = 0</dt><dd>${tot[0].toFixed(3)}</dd><dt>k = ${KM}</dt><dd>${tot[KM].toFixed(3)}</dd></dl><p>${say}</p>`;
    }
    ['#wr-p', '#wr-d'].forEach(id => { $(id, el).oninput = draw; });
    window.addEventListener('resize', draw);
    draw();
  })();

  // ------------------------------------------------------------------ measured: exploration
  (function explore() {
    const el = $('#w-explore'), Z = D.explore, zip = y => Z.marks.map((m, i) => [m, y[i]]), rows = [['random', 'random moves', K.off], ['surprise', 'seeks surprise', K.bad], ['disagree', 'seeks disagreement', K.val]];
    body(el, `<div class="scroll" id="we-chart"></div>${legend(rows.map(([, n, c]) => ({ label: n, color: c })))}`);
    fit($('#we-chart', el), 860, W => chart({ W, H: 350, xlog: true, xr: [25, 800], yr: [0, 0.7], xticks: Z.marks, yticks: [0, 0.2, 0.4, 0.6], yfmt: v => v.toFixed(1), xlabel: 'steps in the world (logarithmic scale)', ylabel: 'mean error of the model',
      series: rows.map(([k, , c]) => ({ pts: zip(Z.pool[k].err), color: c, points: true })), aria: 'Error of the learned transition model for three exploration rules' }));
  })();

  // ------------------------------------------------------------------ measured: goal moves, wall appears
  (function reval() {
    const el = $('#w-reval'), Z = D.reval, rows = [['one-step model, solved again at each mark', K.model, 0], ['SR times the remembered rewards', K.state, 1], ['TD learning of V', K.adv, 2]];
    const zip = i => [[0, Z.v0]].concat(Z.marks.map((m, j) => [m / 1000, Z.err[i][j]]));
    body(el, `<div class="scroll" id="wv-chart"></div>${legend(rows.map(([n, c]) => ({ label: n, color: c })))}`);
    fit($('#wv-chart', el), 860, W => chart({ W, H: 360, xr: [0, 60], yr: [0, 0.9], xticks: [0, 10, 20, 30, 40, 50, 60], yticks: [0, 0.3, 0.6, 0.9], yfmt: v => v.toFixed(1), xlabel: 'thousands of moves', ylabel: 'error of V (root mean square)', vlines: [{ x: 20, color: K.rew }, { x: 40, color: K.bad }],
      series: [2, 1, 0].map(i => ({ pts: zip(i), color: rows[i][1], width: i === 1 ? 2.5 : 3 })), aria: 'Error of the value function while the goal moves and a wall appears' }));
  })();

  // ------------------------------------------------------------------ explore: GPI over all directions of the task vector
  (function gpi() {
    const el = $('#w-gpi'), Z = D.gpi, S = Z.sweep;
    body(el, `<div class="row"><label for="wg-a">direction of w (degrees) <input id="wg-a" type="range" min="0" max="355" step="5" value="45"><output id="wg-a-out"></output></label></div>
      <div class="split"><div class="scroll" id="wg-chart"></div><div id="wg-map"></div></div><div class="readout" id="wg-out"></div>`);
    const xy = c => [30 + (c % 5) * 60, 30 + Math.floor(c / 5) * 60], line = (r, c, w, dash) => (r.length > 1 ? `<polyline points="${r.map(q => xy(q).join()).join(' ')}" fill="none" stroke="${c}" stroke-width="${w}" ${dash ? `stroke-dasharray="${dash}"` : ''} stroke-linejoin="round"/>` : `<circle cx="30" cy="30" r="${w === 7 ? 17 : 12}" fill="none" stroke="${c}" stroke-width="3"/>`);
    function draw() {
      const i = +$('#wg-a', el).value / 5, a = i * Math.PI / 36, w = [Math.cos(a), Math.sin(a)], [old, g, b, rg, rb] = S[i], pts = f => S.map((q, j) => [5 * j, f(q)]);
      $('#wg-a-out', el).textContent = `${5 * i}°`;
      $('#wg-chart', el).innerHTML = chart({ W: width('#wg-chart', el), H: 360, xr: [0, 360], yr: [-2, 2.2], xticks: [0, 90, 180, 270, 360], yticks: [-2, -1, 0, 1, 2], xlabel: 'direction of w (0: apples, 90: milk)', ylabel: 'value from the start',
        series: [{ pts: pts(q => q[0][0]), color: K.act, dash: '6 5' }, { pts: pts(q => q[0][1]), color: K.state, dash: '6 5' }, { pts: pts(q => q[2]), color: K.hi, width: 5 }, { pts: pts(q => q[1]), color: K.pol, width: 2.6 }], vlines: [{ x: 5 * i, color: WHITE }], aria: 'Values of the old policies, of GPI and of the best policy for every direction of the task vector' })
        + legend([{ label: 'apple policy', color: K.act }, { label: 'milk policy', color: K.state }, { label: 'GPI', color: K.pol }, { label: 'best possible', color: K.hi }]);
      $('#wg-map', el).innerHTML = `<svg viewBox="0 0 300 300" style="width:100%;max-width:300px" role="img" aria-label="Routes of GPI and of the best policy">${Array.from({ length: 25 }, (_, c) => `<rect x="${xy(c)[0] - 28}" y="${xy(c)[1] - 28}" width="56" height="56" fill="none" stroke="#3a4050"/>`).join('')}${line(rb, K.hi, 7)}${line(rg, K.pol, 3)}${Z.items.map(([[r, c], k]) => (k === 0 ? `<circle cx="${c * 60 + 46}" cy="${r * 60 + 14}" r="8" fill="${K.rew}"/>` : `<rect x="${c * 60 + 40}" y="${r * 60 + 5}" width="11" height="18" fill="${K.state}"/>`)).join('')}<circle cx="30" cy="30" r="5" fill="${WHITE}"/></svg>`;
      const top = Math.max(...old), say = g > b - 1e-6 ? (g > top + 1e-6 ? 'GPI is better than both old policies here, and as good as the best.' : 'GPI is as good as the best here, and so is one of the old policies.') : g > top + 1e-6 ? 'GPI is better than both old policies and short of the best.' : 'GPI is only as good as the better old policy, and short of the best.';
      $('#wg-out', el).innerHTML = `<dl><dt>w</dt><dd>(${num(w[0])}, ${num(w[1])})</dd><dt>Old policies</dt><dd>${num(old[0], 3)} and ${num(old[1], 3)}</dd><dt>GPI</dt><dd>${num(g, 3)}</dd><dt>Best possible</dt><dd>${num(b, 3)}</dd></dl><p>${say}</p>`;
    }
    $('#wg-a', el).oninput = draw;
    window.addEventListener('resize', draw);
    draw();
  })();
})();
