/* Murphy RL overview, Sections 3.1 and 3.2: interactive and measured figures. Measured numbers come from ch03a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH03A, K = RLFig.K, WHITE = '#dddddd';
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');

  // draw a chart as wide as its box, so that nothing hides behind a sideways scroll on a phone, and again when the box changes
  const width = (id, el) => { const w = $(id, el).clientWidth; return w && w < 560 && window.innerWidth < 900 ? Math.max(300, w) : 620; };
  const fit = (box, wide, make) => { const go = () => { const w = box.clientWidth; box.innerHTML = make(w && w < 560 ? Math.max(300, w) : wide); }; go(); let last = box.clientWidth; window.addEventListener('resize', () => { if (box.clientWidth !== last) { last = box.clientWidth; go(); } }); };

  // ------------------------------------------------------------------ which baseline is best? one state, two actions, sure rewards
  (function baseline() {
    const el = $('#w-baseline');
    body(el, `<div class="row">
        <label for="wb-p">chance p of a₁ <input id="wb-p" type="range" min="0.05" max="0.95" step="0.05" value="0.5"><output id="wb-p-out"></output></label>
        <label for="wb-r1">reward of a₁ <input id="wb-r1" type="range" min="0" max="6" step="0.5" value="4"><output id="wb-r1-out"></output></label>
        <label for="wb-r0">reward of a₀ <input id="wb-r0" type="range" min="0" max="6" step="0.5" value="5"><output id="wb-r0-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wb-chart"></div><div class="readout" id="wb-out"></div></div>`);
    function draw() {
      const p = +$('#wb-p', el).value, r1 = +$('#wb-r1', el).value, r0 = +$('#wb-r0', el).value;
      $('#wb-p-out', el).textContent = p.toFixed(2); $('#wb-r1-out', el).textContent = r1.toFixed(1); $('#wb-r0-out', el).textContent = r0.toFixed(1);
      const V = p * r1 + (1 - p) * r0, best = (1 - p) * r1 + p * r0, va = b => p * (1 - p) * (b - best) ** 2, top = Math.max(1, Math.ceil(Math.max(va(0), va(6)) * 1.05));
      const pts = Array.from({ length: 121 }, (_, i) => [i / 20, va(i / 20)]), same = Math.abs(V - best) < 1e-9;
      $('#wb-chart', el).innerHTML = chart({ W: width('#wb-chart', el), H: 340, xr: [0, 6], yr: [0, top], xticks: [0, 1, 2, 3, 4, 5, 6], yticks: [0, top / 2, top], xlabel: 'baseline b', ylabel: 'variance of one sample',
        series: [{ pts, color: K.adv }], vlines: (same ? [] : [{ x: V, color: K.val }]).concat([{ x: best, color: K.hi }]), aria: 'Variance of the gradient estimate against the baseline' })
        + legend([{ label: 'variance', color: K.adv }, { label: same ? 'V, and the best baseline: the same here' : 'V, the mean reward', color: same ? K.hi : K.val }].concat(same ? [] : [{ label: 'best baseline b*', color: K.hi }]));
      const verdict = same ? 'Here V is the best baseline, and the estimate has no variance at all.' : va(V) > va(0) + 1e-12 ? 'Here V is a worse baseline than none.' : va(V) < va(0) - 1e-12 ? 'Here V helps, and b* would remove the variance completely.' : 'Here V does as well as no baseline.';
      $('#wb-out', el).innerHTML = `<dl><dt>Exact slope, p(1 − p)(r₁ − r₀)</dt><dd>${num(p * (1 - p) * (r1 - r0), 3)}</dd><dt>No baseline</dt><dd>variance ${num(va(0), 3)}</dd>
        <dt>b = V = ${num(V)}</dt><dd>variance ${num(va(V), 3)}</dd><dt>b* = ${num(best)}</dt><dd>variance ${num(va(best), 3)}</dd></dl><p>${verdict}</p>`;
    }
    ['#wb-p', '#wb-r1', '#wb-r0'].forEach(id => { $(id, el).oninput = draw; });
    window.addEventListener('resize', draw);
    draw();
  })();

  // ------------------------------------------------------------------ measured: learning curves of Algorithms 3, 4 and 5
  (function learning() {
    const el = $('#w-learn'), L = D.learn, zip = y => L.marks.map((m, i) => [m, y[i]]);
    const rows = [['plain', 'REINFORCE', K.rew], ['baseline', 'with learned baseline', K.val], ['a2c', 'A2C', K.adv]];
    body(el, `<div class="scroll" id="wl-chart"></div>${legend(rows.map(([k, n, c]) => ({ label: `${n}: η<sub>θ</sub> = ${L[k].lr}${L[k].lrw ? `, η<sub>w</sub> = ${L[k].lrw}` : ''}`, color: c })))}`);
    fit($('#wl-chart', el), 860, W => chart({ W, H: 380, xlog: true, xr: [1, 3000], yr: [4.6, 6], xticks: L.marks, yticks: [4.6, 5, 5.4, 5.8], xlabel: 'episodes (logarithmic scale)', ylabel: 'exact J of the stochastic policy',
      hlines: [{ y: 5.96, label: 'best possible 5.96', color: WHITE, left: true }], series: rows.map(([k, , c]) => ({ pts: zip(L[k].J), color: c, points: true })), aria: 'Learning curves of three policy gradient methods' }));
  })();

  // ------------------------------------------------------------------ measured: critic faster or slower than the actor
  (function twoScales() {
    const el = $('#w-two'), T = D.two, pm = (v, e, d) => `${v.toFixed(d)} <small>(${e.toFixed(3)})</small>`;
    body(el, `<div class="tablewrap"><table class="data"><thead><tr><th>η<sub>w</sub> / η<sub>θ</sub></th><th>J, 100 episodes</th><th>critic error</th><th>J, 1,000 episodes</th><th>critic error</th></tr></thead><tbody>${
      T.ratios.map((q, i) => `<tr><td>${q}</td><td>${pm(T.J[i][1], T.se[i][1], 3)}</td><td>${pm(T.err[i][1], T.errse[i][1], 2)}</td><td>${pm(T.J[i][3], T.se[i][3], 3)}</td><td>${pm(T.err[i][3], T.errse[i][3], 2)}</td></tr>`).join('')}</tbody></table></div>`);
  })();

  // ------------------------------------------------------------------ explore: exact bias and variance of GAE for any critic
  (function dial() {
    const el = $('#w-dial'), rows = D.mdp.rows, g = D.mdp.grad, GAMMA = 0.8;
    body(el, `<div class="row">
        <label for="wd-1">critic at s₁ (truth 3) <input id="wd-1" type="range" min="0" max="6" step="0.25" value="2"><output id="wd-1-out"></output></label>
        <label for="wd-2">critic at s₂ (truth 2.5) <input id="wd-2" type="range" min="0" max="6" step="0.25" value="4"><output id="wd-2-out"></output></label>
        <label for="wd-l">λ <input id="wd-l" type="range" min="0" max="1" step="0.05" value="0"><output id="wd-l-out"></output></label>
        <label for="wd-n">episodes N <input id="wd-n" type="range" min="0" max="4" step="1" value="2"><output id="wd-n-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wd-chart"></div><div class="readout" id="wd-out"></div></div>`);
    function exact(w, lam) {                                 // mean and total variance over the fourteen trajectories
      const mean = [0, 0, 0], sq = [0, 0, 0];
      let P = 0;
      for (const row of rows) {
        const x = [0, 0, 0];
        let A = 0;
        for (let t = row.path.length - 1; t >= 0; t--) {
          const [s, a] = row.path[t], next = t + 1 < row.path.length ? w[row.path[t + 1][0]] : 0;
          A = row.rew[t] + GAMMA * next - w[s] + GAMMA * lam * A;
          x[s] = GAMMA ** t * A * (a - 0.5);
        }
        P += row.p;
        x.forEach((v, i) => { mean[i] += row.p * v; sq[i] += row.p * v * v; });
      }
      return { mean: mean.map(v => v / P), var: sq.reduce((q, v, i) => q + v / P - (mean[i] / P) ** 2, 0) };
    }
    function draw() {
      const w = [4.7, +$('#wd-1', el).value, +$('#wd-2', el).value], lam = +$('#wd-l', el).value, N = [1, 10, 100, 1000, 10000][+$('#wd-n', el).value];
      $('#wd-1-out', el).textContent = w[1].toFixed(2); $('#wd-2-out', el).textContent = w[2].toFixed(2); $('#wd-l-out', el).textContent = lam.toFixed(2); $('#wd-n-out', el).textContent = N.toLocaleString('en-US');
      const parts = l => { const e = exact(w, l), b = e.mean.reduce((q, v, i) => q + (v - g[i]) ** 2, 0); return { b, v: e.var / N, m: e.mean }; };
      const ls = Array.from({ length: 101 }, (_, i) => i / 100), all = ls.map(parts), tot = all.map(q => q.b + q.v), j = tot.indexOf(Math.min(...tot)), now = parts(lam);
      const raw = Math.max(...tot) * 1.08, unit = 10 ** Math.floor(Math.log10(raw)), top = Math.ceil(raw / unit) * unit, dg = Math.max(2, 1 - Math.floor(Math.log10(top)));
      $('#wd-chart', el).innerHTML = chart({ W: width('#wd-chart', el), H: 350, L: 74, xr: [0, 1], yr: [0, top], xticks: [0, 0.25, 0.5, 0.75, 1], yticks: [0, top / 2, top], yfmt: v => v.toFixed(dg), xlabel: 'λ', ylabel: 'squared error',
        series: [{ pts: ls.map((l, i) => [l, all[i].b]), color: K.bad }, { pts: ls.map((l, i) => [l, all[i].v]), color: K.state }, { pts: ls.map((l, i) => [l, tot[i]]), color: WHITE, width: 3 }], vlines: [{ x: lam, color: K.hi }], aria: 'Bias, variance and their sum against lambda' })
        + legend([{ label: 'squared bias', color: K.bad }, { label: 'variance / N', color: K.state }, { label: 'sum', color: WHITE }, { label: 'your λ', color: K.hi }]);
      $('#wd-out', el).innerHTML = `<div class="big">${Math.sqrt(now.b + now.v).toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">typical error at your λ</span></div>
        <dl><dt>Mean of the estimate</dt><dd>(${now.m.map(v => num(v, 3)).join(', ')})</dd><dt>Exact gradient</dt><dd>(−0.290, −0.200, 0.140)</dd><dt>Length of the bias</dt><dd>${num(Math.sqrt(now.b), 3)}</dd><dt>Best λ for this critic and N</dt><dd>${ls[j].toFixed(2)}, error ${Math.sqrt(tot[j]).toFixed(3)}</dd></dl>
        <p>The length of the gradient is 0.379. ${now.m[0] >= 0.0005 ? 'With this critic and λ the estimate even has the wrong sign for θ₀.' : ''} The critic’s value for s₀ stays at the true 4.7.</p>`;
    }
    ['#wd-1', '#wd-2', '#wd-l', '#wd-n'].forEach(id => { $(id, el).oninput = draw; });
    window.addEventListener('resize', draw);
    draw();
  })();

  // ------------------------------------------------------------------ measured: how often DDPG and TD3 end up bad
  (function td3() {
    const el = $('#w-td3'), T = D.td3, share = k => T.marks.map((m, i) => [m, 100 * T[k].bad[i] / T[k].n]);
    body(el, `<div class="scroll" id="wt-chart"></div>${legend([{ label: `DDPG, ${T.ddpg.n} runs`, color: K.off }, { label: `TD3, ${T.td3.n} runs`, color: K.val }])}`);
    fit($('#wt-chart', el), 860, W => chart({ W, H: 360, xlog: true, xr: [100, 3000], yr: [0, 100], xticks: T.marks, yticks: [0, 25, 50, 75, 100], xlabel: 'environment steps (logarithmic scale)', ylabel: 'percent of runs with a loss above 1',
      series: [{ pts: share('ddpg'), color: K.off, points: true }, { pts: share('td3'), color: K.val, points: true }], aria: 'Share of DDPG and TD3 runs with a loss above 1 against environment steps' }));
  })();
})();
