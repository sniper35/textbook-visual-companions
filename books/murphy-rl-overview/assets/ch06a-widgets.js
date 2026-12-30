/* Murphy RL overview, Chapter 6, Sections 6.1 and 6.2: interactive figures. Measured curves come from ch06a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH06A, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');

  // ------------------------------------------------------------------ any group of four
  (function group() {
    const el = $('#w-group'), start = [1, 0, 0, 0.5];
    body(el, `<div class="row">${start.map((v, i) => `<label for="wg-${i}">reward ${i + 1} <input id="wg-${i}" type="range" min="0" max="1" step="0.05" value="${v}"><output id="wg-${i}-out"></output></label>`).join('')}
        <label for="wg-v">critic’s value V <input id="wg-v" type="range" min="0" max="1" step="0.05" value="0.2"><output id="wg-v-out"></output></label></div>
      <div class="tablewrap" id="wg-table"></div><p id="wg-text"></p>`);
    function draw() {
      const R = start.map((_, i) => { const v = +$(`#wg-${i}`, el).value; $(`#wg-${i}-out`, el).textContent = v.toFixed(2); return v; }), V = +$('#wg-v', el).value;
      $('#wg-v-out', el).textContent = V.toFixed(2);
      const J = 4, S = R.reduce((a, b) => a + b, 0), mu = S / J, sd = Math.sqrt(R.reduce((a, b) => a + (b - mu) ** 2, 0) / J), equal = sd < 1e-9;
      const rows = [['REINFORCE', R], ['critic', R.map(r => r - V)], ['Dr. GRPO', R.map(r => r - mu)], ['RLOO', R.map(r => r - (S - r) / (J - 1))], ['GRPO', R.map(r => (equal ? 0 : (r - mu) / sd))]];
      $('#wg-table', el).innerHTML = `<table class="data"><thead><tr><th>Method</th>${R.map((_, i) => `<th>${i + 1}</th>`).join('')}<th>Sum</th></tr></thead><tbody>${rows.map(([n, a]) => `<tr><td>${n}</td>${a.map(v => `<td style="color:${Math.abs(v) < 0.005 ? 'inherit' : K.adv}">${num(v)}</td>`).join('')}<td>${num(a.reduce((x, y) => x + y, 0))}</td></tr>`).join('')}</tbody></table>`;
      $('#wg-text', el).innerHTML = equal ? 'All four rewards are equal. The three group methods give no update, whatever the common reward is.' : `Group mean ${num(mu)}, standard deviation ${num(sd, 3)} (divisor 4). GRPO multiplies the advantages of Dr. GRPO by ${num(1 / sd)}, RLOO multiplies them by 1.33. ${sd < 0.1 ? 'The rewards are almost equal, and GRPO blows the small differences up to the usual size.' : ''}`;
    }
    [...start.map((_, i) => `#wg-${i}`), '#wg-v'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ weight of a prompt
  (function weight() {
    const el = $('#w-weight'), SIZES = [2, 3, 4, 8, 16, 32, 64];
    body(el, `<div class="row"><label for="ww-j">group size J <input id="ww-j" type="range" min="0" max="6" step="1" value="3"><output id="ww-j-out"></output></label>
        <label for="ww-a">prompt 1: p <input id="ww-a" type="range" min="0.01" max="0.99" step="0.01" value="0.5"><output id="ww-a-out"></output></label>
        <label for="ww-b">prompt 2: p <input id="ww-b" type="range" min="0.01" max="0.99" step="0.01" value="0.05"><output id="ww-b-out"></output></label></div>
      <div class="split"><div class="scroll" id="ww-chart"></div><div class="readout" id="ww-out"></div></div>${legend([{ label: 'GRPO, σ with divisor J', color: K.adv }, { label: 'RLOO', color: K.val }])}`);
    const w = (p, J) => { let b = (1 - p) ** J, s = 0; for (let k = 0; k <= J; k++) { s += b * Math.sqrt(k / J * (1 - k / J)); b *= (J - k) / (k + 1) * p / (1 - p); } return s / (p * (1 - p)); };
    function draw() {
      const J = SIZES[+$('#ww-j', el).value], a = +$('#ww-a', el).value, b = +$('#ww-b', el).value;
      $('#ww-j-out', el).textContent = J; $('#ww-a-out', el).textContent = a.toFixed(2); $('#ww-b-out', el).textContent = b.toFixed(2);
      const pts = []; for (let i = 1; i <= 99; i++) pts.push([i / 100, w(i / 100, J)]);
      const wa = w(a, J), wb = w(b, J), sil = p => p ** J + (1 - p) ** J, ratio = Math.max(wa, wb) / Math.min(wa, wb);
      $('#ww-chart', el).innerHTML = chart({ W: narrow ? 440 : 620, H: 330, L: 52, xr: [0, 1], yr: [0, 8], xticks: [0, 0.25, 0.5, 0.75, 1], yticks: [0, 2, 4, 6, 8], xlabel: 'p, chance of a right response', ylabel: 'factor in front of ∇p', aria: 'Weight of a prompt under GRPO and RLOO',
        series: [{ pts: [[0, 1], [1, 1]], color: K.val }, { pts, color: K.adv }, { pts: [[a, wa]], color: '#fff', points: true }, { pts: [[b, wb]], color: '#fff', points: true }] });
      $('#ww-out', el).innerHTML = `<dl><dt>Factor, prompt 1</dt><dd>${num(wa)}</dd><dt>Factor, prompt 2</dt><dd>${num(wb)}</dd><dt>Silent groups, prompt 1</dt><dd>${num(sil(a))}</dd><dt>Silent groups, prompt 2</dt><dd>${num(sil(b))}</dd></dl><p>${ratio < 1.005 ? 'GRPO gives these two prompts the same factor. Between them it differs from RLOO only in the step size.' : `Compared with RLOO, GRPO favours prompt ${wa > wb ? 1 : 2} by a factor of ${num(ratio)}.`} ${J <= 3 ? `With J = ${J} the standard deviation of a group is either 0 or one fixed number, so the factor cannot depend on p.` : ''}</p>`;
    }
    ['j', 'a', 'b'].forEach(k => { $(`#ww-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: the tuned comparison
  (function train() {
    const el = $('#w-train'), T = D.train;
    const NAME = a => ({ reinforce: a.shift ? 'REINFORCE, rewards + 1' : 'REINFORCE', critic: 'learned critic', rloo: 'RLOO', grpo: 'GRPO' }[a.how]), COL = a => ({ reinforce: a.shift ? K.bad : K.rew, critic: K.val, rloo: K.state, grpo: K.adv }[a.how]);
    body(el, `<div class="row"><label for="wt-m">passes over each batch <select id="wt-m"><option value="1">1</option><option value="4">4, with the clip</option><option value="clean">1, verifier without errors</option></select></label>
        <label for="wt-v">show <select id="wt-v"><option value="curve">learning curves, first test batch</option><option value="tune">tuning: final result against the step size</option></select></label></div>
      <div class="scroll" id="wt-chart"></div>${legend(T.parts['1'].arms.map(a => ({ label: NAME(a), color: COL(a) })))}<div class="tablewrap" id="wt-table"></div><p id="wt-text"></p>`);
    function draw() {
      const v = $('#wt-v', el).value, A = T.parts[$('#wt-m', el).value].arms, last = T.lrs[T.lrs.length - 1], base = { W: narrow ? 440 : 900, H: 340, L: 58, yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: x => x.toFixed(2), ylabel: 'mean P(right) over the six prompts' };
      $('#wt-chart', el).innerHTML = v === 'curve'
        ? chart({ ...base, xr: [0, 60], xticks: [0, 15, 30, 45, 60], xlabel: 'batches of 24 responses', aria: 'Learning curves', series: A.map(a => ({ pts: a.tests[0].mean.map((y, i) => [3 * i, y]), color: COL(a) })) })
        : chart({ ...base, xr: [-4, 4], xticks: [-4, -2, 0, 2, 4], xfmt: x => (x < 0 ? `1/${2 ** -x}` : String(2 ** x)), xlabel: 'step size (logarithmic scale)', aria: 'Tuning curves', series: A.map(a => ({ pts: a.tune.map((y, i) => [Math.log2(T.lrs[i]), y]), color: COL(a) })) });
      const pm = t => `${t.end[0].toFixed(3)} ± ${t.end[1] < 0.0005 ? 'under 0.001' : t.end[1].toFixed(3)}`;
      $('#wt-table', el).innerHTML = `<table class="data"><thead><tr><th>Advantage</th><th>Step size</th><th>End, seeds 1</th><th>End, seeds 2</th><th>Runs with a failed prompt</th></tr></thead><tbody>${A.map(a => `<tr><td style="color:${COL(a)}">${NAME(a)}</td><td>${a.lr.toFixed(2)}${a.lr === last ? ', the largest tried' : ''}</td><td>${pm(a.tests[0])}</td><td>${pm(a.tests[1])}</td><td>${a.tests.map(t => `${Math.round(100 * t.stuck)} %`).join(', ')}</td></tr>`).join('')}</tbody></table>`;
      $('#wt-text', el).textContent = 'Means of 1,000 runs ± standard error, for two separate batches of seeds. A prompt counts as failed if the policy ends below one half on it. Runs with the same seed share their random numbers.';
    }
    ['m', 'v'].forEach(k => { $(`#wt-${k}`, el).onchange = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: over-optimisation
  (function over() {
    const el = $('#w-over'), O = D.over;
    body(el, `<div class="row"><label for="wo-f">the reward model sees <select id="wo-f"><option value="counts">how many 1s and 2s</option><option value="distance">also |sum − 9|</option></select></label>
        <label for="wo-n">comparisons <select id="wo-n"><option>50</option><option selected>300</option><option>3000</option></select></label>
        <label for="wo-b">β <input id="wo-b" type="range" min="0" max="39" step="1" value="23"><output id="wo-b-out"></output></label></div>
      <div class="split"><div class="scroll" id="wo-chart"></div><div class="readout" id="wo-out"></div></div>${legend([{ label: 'proxy (0 = its mean under the reference), tilted policy', color: K.model }, { label: 'gold, tilted policy', color: K.rew }, { label: 'gold, best of N', color: '#bbb' }])}`);
    function draw() {
      const o = O[$('#wo-f', el).value + $('#wo-n', el).value], i = +$('#wo-b', el).value, b = O.betas[i], zip = (a, c) => a.map((x, k) => [x, c[k]]);
      $('#wo-b-out', el).textContent = b < 1 ? b.toFixed(2) : b.toFixed(1);
      $('#wo-chart', el).innerHTML = chart({ W: narrow ? 440 : 640, H: 360, L: 52, xr: [0, 7], yr: [-6, 7], xticks: [0, 1, 2, 3, 4, 5, 6, 7], yticks: [-6, -4, -2, 0, 2, 4, 6], xlabel: 'KL from the reference', ylabel: 'mean score', aria: 'Proxy and gold score against KL',
        series: [{ pts: zip(o.kl, o.proxy), color: K.model }, { pts: zip(o.kl, o.gold), color: K.rew }, { pts: zip(o.bkl, o.bgold), color: '#bbb', points: true, dash: '4 4' }, { pts: [[o.kl[i], o.proxy[i]]], color: '#fff', points: true }, { pts: [[o.kl[i], o.gold[i]]], color: '#fff', points: true }] });
      const top = Math.max(...o.gold), last = o.gold[o.gold.length - 1], falls = top - last > 0.05;
      $('#wo-out', el).innerHTML = `<dl><dt>KL</dt><dd>${num(o.kl[i])}</dd><dt>Proxy</dt><dd>${num(o.proxy[i])}</dd><dt>Gold</dt><dd>${num(o.gold[i])} ± ${o.se[i].toFixed(2)}</dd><dt>Highest gold, at β = ${num(O.betas[o.peak])}</dt><dd>${num(top)}</dd><dt>Gold at β = 0.05</dt><dd>${num(last)}</dd></dl><p>${falls ? `Past the peak the gold score falls by ${num(top - last)} while the proxy still rises.` : 'With this reward model the gold score does not fall by more than 0.05 from its highest value.'} Means of 200 reward models, each fitted with a ridge penalty of 1.</p>`;
    }
    ['f', 'n'].forEach(k => { $(`#wo-${k}`, el).onchange = draw; }); $('#wo-b', el).oninput = draw;
    draw();
  })();
})();
