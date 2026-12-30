/* Murphy RL overview, Chapter 2 (first half): interactive figures. Measured curves come from ch02a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH02A, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;   // on a phone the charts are drawn narrower, so that their text stays readable
  const zip = (x, y) => x.map((v, i) => [v, y[i]]);

  // ------------------------------------------------------------------ Q* on the column for any discount and slip
  (function discount() {
    const el = $('#w-gamma');
    body(el, `<div class="row">
        <label for="wg-g">γ <input id="wg-g" type="range" min="0" max="1" step="0.01" value="0.9"><output id="wg-g-out"></output></label>
        <label for="wg-p">chance of a slip <input id="wg-p" type="range" min="0" max="0.4" step="0.05" value="0"><output id="wg-p-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wg-table"></div><div class="readout" id="wg-out"></div></div>`);
    function solve(g, p) {                                   // value iteration from V = 0; V[0] and V[4] are the exits
      let V = [0, 0, 0, 0, 0], Q = [];
      const step = (s, to) => (to === 4 ? 1 : 0) + g * V[to];
      for (let k = 0; k < 3000; k++) {
        Q = [1, 2, 3].map(s => [(1 - p) * step(s, s - 1) + p * step(s, s + 1), (1 - p) * step(s, s + 1) + p * step(s, s - 1)]);
        V = [0, ...Q.map(q => Math.max(...q)), 0];
      }
      return Q;
    }
    function draw() {
      const g = +$('#wg-g', el).value, p = +$('#wg-p', el).value, Q = solve(g, p);
      $('#wg-g-out', el).textContent = g.toFixed(2); $('#wg-p-out', el).textContent = p.toFixed(2);
      const act = Q.map(([u, d]) => (Math.abs(u - d) < 1e-9 ? 'either' : d > u ? 'down' : 'up'));
      const show = v => (v > 0 && v < 0.0005 ? '&lt; 0.001' : v.toFixed(3));
      let svg = '<text x="190" y="24" text-anchor="middle" style="font-size:14px">up</text><text x="330" y="24" text-anchor="middle" style="font-size:14px">down</text>';
      Q.forEach((q, i) => {
        svg += `<text x="70" y="${72 + 70 * i}" text-anchor="middle" style="fill:${K.state};font-size:16px">s${i + 1}</text>`;
        q.forEach((v, a) => {
          const best = act[i] === 'either' || (act[i] === 'down') === (a === 1), x = 125 + 140 * a, y = 36 + 70 * i;
          svg += `<rect x="${x}" y="${y}" width="130" height="62" rx="4" fill="${K.val}" fill-opacity="${0.05 + 0.45 * v}" stroke="${best ? K.act : '#444'}" stroke-width="${best ? 2.5 : 1}"/><text x="${x + 65}" y="${y + 37}" text-anchor="middle" style="fill:#fff;font-size:17px">${show(v)}</text>`;
        });
      });
      $('#wg-table', el).innerHTML = `<svg viewBox="0 0 420 262" role="img" aria-label="Optimal Q-values of the column">${svg}</svg>`;
      const ties = act.filter(a => a === 'either').length;
      const text = g === 0 ? 'Only the immediate reward counts. Where neither move can pay at once, the agent has no preference.'
        : g === 1 && p === 0 ? 'All moves that can still reach the star tie at 1. The table no longer says which way is shorter.'
          : g === 1 ? 'With slips, a value at γ = 1 is the chance of ever reaching the star. The far exit is now a real danger, so the ties are gone.'
            : ties ? 'Some moves tie.' : 'Down is strictly better in every cell.';
      $('#wg-out', el).innerHTML = `<dl><dt>Greedy in s1</dt><dd>${act[0]}</dd><dt>Greedy in s2</dt><dd>${act[1]}</dd><dt>Greedy in s3</dt><dd>${act[2]}</dd></dl><p>${text} Orange frames mark the greedy moves.</p>`;
    }
    $('#wg-g', el).oninput = draw; $('#wg-p', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ measured: how many evaluation sweeps per improvement
  (function mixing() {
    const el = $('#w-mpi'), rows = D.mpi.filter(q => q[0] <= 50);
    body(el, `<div class="row"><label for="wm-m">sweeps per improvement, m <input id="wm-m" type="range" min="0" max="${rows.length - 1}" step="1" value="0"><output id="wm-m-out"></output></label></div>
      <div class="split"><div class="scroll" id="wm-chart"></div><div class="readout" id="wm-out"></div></div>`);
    const least = Math.min(...rows.map(q => q[2]));
    function draw() {
      const [m, imp, look] = rows[+$('#wm-m', el).value];
      $('#wm-m-out', el).textContent = m;
      $('#wm-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 340, L: 70, xlog: true, xr: [1, 50], yr: [0, 2500], xticks: [1, 2, 5, 10, 20, 50], yticks: [0, 500, 1000, 1500, 2000, 2500], xlabel: 'm (logarithmic scale)', ylabel: 'one-action lookaheads',
        series: [{ pts: rows.map(q => [q[0], q[2]]), color: K.val, points: true }], vlines: [{ x: m, color: K.hi }], aria: 'Work against the number of evaluation sweeps' });
      $('#wm-out', el).innerHTML = `<div class="big">${look.toLocaleString('en-US')} <span style="font-size:0.5em;color:var(--muted)">lookaheads</span></div>
        <dl><dt>Improvements</dt><dd>${imp}</dd><dt>Sweeps</dt><dd>${imp * m}</dd></dl>
        <p>${m === 1 ? 'm = 1 is value iteration: every sweep takes a new maximum over all four actions.' : look === least ? 'The least work on this grid.' : m >= 15 ? 'Three improvements are enough here. The extra sweeps polish values of policies that are about to be replaced.' : 'Between the two methods: fewer maximisations than value iteration, shorter evaluations than policy iteration.'}</p>`;
    }
    $('#wm-m', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ measured: MC against TD(0)
  (function learning() {
    const el = $('#w-learn'), M = D.learn, last = M.lrs.length - 1;
    const pick = i => M.mean[i].reduce((b, r, j) => (r[r.length - 1] < M.mean[i][b][r.length - 1] ? j : b), 0);
    body(el, `<div class="row">
        <label for="wl-mc">step size of Monte Carlo <input id="wl-mc" type="range" min="0" max="${last}" step="1" value="${pick(0)}"><output id="wl-mc-out"></output></label>
        <label for="wl-td">step size of TD(0) <input id="wl-td" type="range" min="0" max="${last}" step="1" value="${pick(1)}"><output id="wl-td-out"></output></label>
      </div><div class="split"><div class="scroll" id="wl-chart"></div><div class="readout" id="wl-out"></div></div>${legend([{ label: 'Monte Carlo', color: K.rew }, { label: 'TD(0)', color: K.adv }])}`);
    function draw() {
      const j = [+$('#wl-mc', el).value, +$('#wl-td', el).value], n = M.marks.length - 1, k10 = M.marks.indexOf(10);
      $('#wl-mc-out', el).textContent = M.lrs[j[0]]; $('#wl-td-out', el).textContent = M.lrs[j[1]];
      $('#wl-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 360, xr: [0, 100], yr: [0, 0.3], xticks: [0, 20, 40, 60, 80, 100], yticks: [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3], xlabel: 'walks seen', ylabel: 'RMS error over the 9 cells',
        series: [{ pts: zip(M.marks, M.mean[0][j[0]]), color: K.rew, points: true }, { pts: zip(M.marks, M.mean[1][j[1]]), color: K.adv, points: true }], aria: 'Learning curves of Monte Carlo and TD(0)' });
      const cell = (i, k) => `${M.mean[i][j[i]][k].toFixed(4)} ± ${M.se[i][j[i]][k].toFixed(4)}`;
      $('#wl-out', el).innerHTML = `<dl><dt>MC, 10 walks</dt><dd>${cell(0, k10)}</dd><dt>TD(0), 10 walks</dt><dd>${cell(1, k10)}</dd><dt>MC, 100 walks</dt><dd>${cell(0, n)}</dd><dt>TD(0), 100 walks</dt><dd>${cell(1, n)}</dd></dl>
        <p>Mean over ${M.seeds} seeds ± standard error. The sliders start at the step size with the least error after 100 walks, chosen for each method on these same seeds. A large step learns fast and then keeps jumping; a very small one is still far from the truth after 100 walks.</p>`;
    }
    $('#wl-mc', el).oninput = draw; $('#wl-td', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ the weights of the lambda-return
  (function weights() {
    const el = $('#w-weights');
    body(el, `<div class="row">
        <label for="ww-l">λ <input id="ww-l" type="range" min="0" max="1" step="0.05" value="0.8"><output id="ww-l-out"></output></label>
        <label for="ww-t">steps left in the episode, T − t <input id="ww-t" type="range" min="1" max="20" step="1" value="10"><output id="ww-t-out"></output></label>
      </div><div class="split"><div class="scroll" id="ww-chart"></div><div class="readout" id="ww-out"></div></div>`);
    function draw() {
      const lam = +$('#ww-l', el).value, T = +$('#ww-t', el).value;
      $('#ww-l-out', el).textContent = lam.toFixed(2); $('#ww-t-out', el).textContent = T;
      const w = Array.from({ length: T }, (_, i) => (i === T - 1 ? lam ** i : (1 - lam) * lam ** i));   // 0 ** 0 is 1, as (2.24) needs
      const X0 = 56, X1 = narrow ? 430 : 626, bw = (X1 - X0) / T, H = 240, Y0 = 280;
      let svg = '';
      for (const v of [0, 0.25, 0.5, 0.75, 1]) svg += `<line x1="${X0}" x2="${X1}" y1="${Y0 - H * v}" y2="${Y0 - H * v}" stroke="${v ? '#1d2029' : '#888'}"/><text x="${X0 - 8}" y="${Y0 - H * v + 4}" text-anchor="end">${v}</text>`;
      w.forEach((v, i) => {
        const full = i === T - 1, x = X0 + bw * i + bw * 0.15;
        svg += `<rect x="${x}" y="${Y0 - H * v}" width="${bw * 0.7}" height="${H * v}" fill="${full ? K.rew : K.off}" opacity="0.8"/>`;
        if (T <= 10 || i % 2 === 1) svg += `<text x="${x + bw * 0.35}" y="${Y0 + 18}" text-anchor="middle">${i + 1}</text>`;
        if (T <= 10 && v > 0) svg += `<text x="${x + bw * 0.35}" y="${Y0 - H * v - 6}" text-anchor="middle" style="fill:#fff">${v < 0.0005 ? '~0' : v.toFixed(v < 0.01 ? 3 : 2)}</text>`;
      });
      svg += `<text x="${(X0 + X1) / 2}" y="322" text-anchor="middle">n, the number of real rewards used</text>`;
      $('#ww-chart', el).innerHTML = `<svg viewBox="0 0 ${X1 + 14} 332" role="img" aria-label="Weights of the n-step returns">${svg}</svg>`;
      const mean = w.reduce((a, v, i) => a + v * (i + 1), 0), full = w[T - 1];
      const pct = q => (q > 0 && q < 0.0005 ? 'below 0.001' : q.toFixed(3));
      $('#ww-out', el).innerHTML = `<dl><dt>Weight on the full return</dt><dd>${pct(full)}</dd><dt>Weight on estimates V</dt><dd>${pct(1 - full < 1e-12 ? 0 : 1 - full)}</dd><dt>Average n</dt><dd>${mean.toFixed(2)}</dd></dl>
        <p>${T === 1 ? 'With one step left there is only one return, whatever λ is.' : lam === 0 ? 'λ = 0 is TD(0): one reward, then the estimate.' : lam === 1 ? 'λ = 1 is Monte Carlo: no estimate is used.' : `In an endless task the average n would be 1/(1 − λ) = ${(1 / (1 - lam)).toFixed(1)}.`} The gold bar is the full return, which takes all the weight that is left at the end of the episode.</p>`;
    }
    $('#ww-l', el).oninput = draw; $('#ww-t', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ measured: which lambda learns fastest
  (function lambdaSweep() {
    const el = $('#w-lam'), M = D.lam, at = lr => M.mean.map(r => r[M.lrs.indexOf(lr)]), best = M.mean.map(r => Math.min(...r));
    const S = [[0.1, '#f0f0f0', 0.2, 'start', 0, -10], [0.3, '#b0b0b0', 0, 'start', 8, -8], [0.5, '#8a8a8a', 0.95, 'end', -12, 0]];   // greys: the colours have meanings
    body(el, `<div class="scroll" id="wx-chart"></div>${legend([{ label: 'best step size for each λ, chosen by this same average', color: K.hi }])}`);
    $('#wx-chart', el).innerHTML = chart({ W: narrow ? 440 : 860, H: 380, xr: [0, 1], yr: [0, 0.4], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: [0, 0.1, 0.2, 0.3, 0.4], xlabel: 'λ', ylabel: 'RMS error, mean over 10 walks',
      series: [...S.map(([lr, color, x, anchor, dx, dy]) => ({ pts: zip(M.lams, at(lr)), color, points: true, label: `step size ${lr}`, labelAt: [x, at(lr)[M.lams.indexOf(x)]], anchor, dx, dy })), { pts: zip(M.lams, best), color: K.hi, points: true, width: 3 }], aria: 'Error of online TD(lambda) against lambda' });
  })();
})();
