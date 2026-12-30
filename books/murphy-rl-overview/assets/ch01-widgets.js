/* Murphy RL overview, Chapter 1: interactive figures. Measured curves come from ch01-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH01, K = RLFig.K, WHITE = '#dddddd';
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;

  // ------------------------------------------------------------------ the discount factor as a horizon and as a choice
  (function discount() {
    const el = $('#w-gamma');
    body(el, `<div class="row">
        <label for="wg-gamma">γ <input id="wg-gamma" type="range" min="0" max="0.995" step="0.005" value="0.9"><output id="wg-gamma-out"></output></label>
        <label for="wg-late">size of the late reward <input id="wg-late" type="range" min="1" max="5" step="0.25" value="2"><output id="wg-late-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wg-chart"></div><div class="readout" id="wg-out"></div></div>`);
    const SOON = 5, LATE = 20;                               // steps until the small reward of 1 and until the late one
    function draw() {
      const g = +$('#wg-gamma', el).value, size = +$('#wg-late', el).value;
      $('#wg-gamma-out', el).textContent = g.toFixed(3);
      $('#wg-late-out', el).textContent = size.toFixed(2);
      const pts = Array.from({ length: 61 }, (_, t) => [t, t === 0 ? 1 : g ** t]);
      const soon = g ** SOON, late = size * g ** LATE, horizon = 1 / (1 - g), tie = (1 / size) ** (1 / (LATE - SOON));
      const show = v => (v === 0 ? '0' : v < 0.001 ? v.toExponential(1) : v.toFixed(3));
      $('#wg-chart', el).innerHTML = chart({ W: 660, H: 340, xr: [0, 60], yr: [0, 1], xticks: [0, 10, 20, 30, 40, 50, 60], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'steps until the reward', ylabel: 'weight γᵗ today',
        series: [{ pts, color: K.hi }], vlines: horizon <= 60 ? [{ x: horizon, color: WHITE }] : [], aria: 'Weight of a reward against its delay' });
      const verdict = soon === late ? 'a tie' : soon > late ? 'the small reward soon' : 'the large reward later';
      $('#wg-out', el).innerHTML = `<div class="big">${horizon < 9.995 ? horizon.toFixed(2) : horizon.toFixed(0)} <span style="font-size:0.5em;color:var(--muted)">steps of horizon, 1/(1 − γ)</span></div>
        <dl><dt>1 in ${SOON} steps</dt><dd>${show(soon)} today</dd><dt>${size.toFixed(2)} in ${LATE} steps</dt><dd>${show(late)} today</dd><dt>The agent takes</dt><dd>${verdict}</dd></dl>
        <p>${size > 1 ? `The preference turns over at γ = ${tie.toFixed(3)}.` : 'Equal sizes: the earlier reward wins for every γ below 1.'}
        ${g === 0 ? 'At γ = 0 only the reward of the current step counts, and both offers are worth nothing.' : horizon <= 60 ? 'The dashed line marks the horizon.' : 'The horizon lies beyond the right edge of the chart.'}</p>`;
    }
    $('#wg-gamma', el).oninput = draw;
    $('#wg-late', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ epsilon-greedy and Boltzmann side by side
  (function policies() {
    const el = $('#w-policy');
    body(el, `<div class="row">
        <label for="wp-r">estimate of action 2 <input id="wp-r" type="range" min="0" max="6" step="0.1" value="2.8"><output id="wp-r-out"></output></label>
        <label for="wp-eps">ϵ <input id="wp-eps" type="range" min="0" max="1" step="0.05" value="0.1"><output id="wp-eps-out"></output></label>
        <label for="wp-tau">τ <input id="wp-tau" type="range" min="0.1" max="10" step="0.1" value="1"><output id="wp-tau-out"></output></label>
      </div>
      <div class="split"><div id="wp-chart" style="display:flex;flex-wrap:wrap;gap:12px"></div><div class="readout" id="wp-out"></div></div>`);
    function draw() {
      const est = [1, +$('#wp-r', el).value, 3], eps = +$('#wp-eps', el).value, tau = +$('#wp-tau', el).value, top = Math.max(...est);
      $('#wp-r-out', el).textContent = est[1].toFixed(1); $('#wp-eps-out', el).textContent = eps.toFixed(2); $('#wp-tau-out', el).textContent = tau.toFixed(1);
      const best = est.map(v => Math.abs(v - top) < 1e-9), ties = best.filter(Boolean).length;
      const greedy = best.map(b => eps / 3 + (b ? (1 - eps) / ties : 0));
      const e = est.map(v => Math.exp((v - top) / tau)), sum = e.reduce((a, b) => a + b, 0), soft = e.map(v => v / sum);
      const entropy = q => q.reduce((h, v) => h - (v > 0 ? v * Math.log2(v) : 0), 0);
      const bars = (q, x0, color, name) => `<text x="${x0 + 135}" y="24" text-anchor="middle" style="fill:${color};font-size:14px">${name}</text>` + q.map((v, i) => {
        const x = x0 + 90 * i, h = 200 * v;
        return `<rect x="${x + 20}" y="${260 - h}" width="50" height="${h}" fill="${color}" opacity="0.75"/><text x="${x + 45}" y="${252 - h}" text-anchor="middle" style="fill:#fff;font-size:13px">${v < 0.0005 && v > 0 ? '&lt; 0.001' : v.toFixed(3)}</text><text x="${x + 45}" y="280" text-anchor="middle" style="font-size:13px">action ${i + 1}</text><text x="${x + 45}" y="298" text-anchor="middle" style="font-size:13px">estimate ${est[i].toFixed(1)}</text>`;
      }).join('') + `<line x1="${x0}" x2="${x0 + 270}" y1="260" y2="260" stroke="#888"/>`;
      $('#wp-chart', el).innerHTML = [[greedy, K.act, 'ϵ-greedy'], [soft, K.pol, 'Boltzmann']].map(([q, color, name]) =>
        `<svg viewBox="0 0 310 310" style="flex:1 1 260px;min-width:0;max-width:340px" role="img" aria-label="Action probabilities, ${name}">${bars(q, 20, color, name)}</svg>`).join('');
      const mean = q => q.reduce((a, v, i) => a + v * est[i], 0);
      $('#wp-out', el).innerHTML = `<dl><dt>Expected estimate, ϵ-greedy</dt><dd>${mean(greedy).toFixed(3)}</dd><dt>Expected estimate, Boltzmann</dt><dd>${mean(soft).toFixed(3)}</dd>
        <dt>Entropy, ϵ-greedy</dt><dd>${entropy(greedy).toFixed(2)} bits</dd><dt>Entropy, Boltzmann</dt><dd>${entropy(soft).toFixed(2)} bits</dd></dl>
        <p>Move the estimate of action 2 past 3.0, the estimate of action 3. ϵ-greedy swaps the two at once and Boltzmann passes through equality. ${ties > 1 ? 'Right now they tie, and we let ϵ-greedy split its greedy share evenly.' : ''} Three equally likely actions have 1.58 bits, the most possible.</p>`;
    }
    ['#wp-r', '#wp-eps', '#wp-tau'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: how many transitions each family needs
  (function families() {
    const el = $('#w-families'), M = D.families, zip = (x, y) => x.map((v, i) => [v, y[i]]);
    body(el, `<div class="scroll" id="wf-chart"></div>${legend([{ label: 'model-based: count, then plan', color: K.model }, { label: `Q-learning, step size ${M.qLr}`, color: K.val }, { label: `REINFORCE, step size ${M.rfLr}`, color: K.pol }])}`);
    $('#wf-chart', el).innerHTML = chart({ W: 860, H: 400, xlog: true, xr: [10, 3000], yr: [0, 4], xticks: [10, 30, 100, 300, 1000, 3000], yticks: [0, 1, 2, 3, 4], xlabel: 'transitions seen (logarithmic scale)', ylabel: 'exact V(s0) of the learned policy',
      hlines: [{ y: M.vstar, label: `optimal policy ${M.vstar.toFixed(2)}`, color: WHITE, left: true }, { y: M.uniform, label: `random actions ${M.uniform.toFixed(2)}`, color: '#aaaaaa' }],
      series: [{ pts: zip(M.marks, M.mb), color: K.model, points: true }, { pts: zip(M.marks, M.q), color: K.val, points: true }, { pts: zip(M.marksR, M.rf), color: K.pol, points: true }], aria: 'Value of the learned policy against the number of transitions' });
  })();
})();
