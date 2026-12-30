/* Murphy RL overview, Chapter 3, Sections 3.3 to 3.5: interactive figures. All of them compute exactly in the page. */
(function () {
  'use strict';
  const { chart } = Companion;
  const K = RLFig.K, solve = window.LOOP03.solve;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 3) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const slider = (id, label, min, max, step, value) => `<label for="${id}">${label} <input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output id="${id}-out"></output></label>`;
  const big = v => (v >= 1e6 ? `${(v / 1e6).toPrecision(3)} million` : v >= 1000 ? Math.round(v).toLocaleString('en-US') : v >= 10 ? v.toFixed(1) : v.toFixed(3));

  // ------------------------------------------------------------------ the lower bound for any two shared policies
  (function bound() {
    const el = $('#w-bound');
    body(el, `<div class="row">${slider('wb-old', 'old x', 0.05, 0.95, 0.01, 0.5)}${slider('wb-new', 'new x', 0, 1, 0.005, 0.6)}${slider('wb-g', 'γ', 0.1, 0.99, 0.01, 0.9)}</div>
      <div class="split"><div class="scroll" id="wb-chart"></div><div class="readout" id="wb-out"></div></div>${legend([{ label: 'true change of J', color: K.rew }, { label: 'surrogate L / (1 − γ)', color: K.adv }, { label: 'lower bound (3.85), cut off below the chart', color: '#ffffff' }])}`);
    function parts(a, b, g) {
      const o = solve(a, a, g), m = [0, 1].map(s => (1 - b) * o.adv[s][0] + b * o.adv[s][1]);
      const sur = (o.p[0] * m[0] + o.p[1] * m[1]) / (1 - g), tv = (o.p[0] + o.p[1]) * Math.abs(b - a);
      return { gain: solve(b, b, g).V[0] - o.V[0], sur, pen: 2 * g * Math.max(...m.map(Math.abs)) / (1 - g) ** 2 * tv };
    }
    function draw() {
      const a = +$('#wb-old', el).value, b = +$('#wb-new', el).value, g = +$('#wb-g', el).value, q = parts(a, b, g);
      $('#wb-old-out', el).textContent = a.toFixed(2); $('#wb-new-out', el).textContent = b.toFixed(3); $('#wb-g-out', el).textContent = g.toFixed(2);
      const xs = Array.from({ length: 401 }, (_, i) => i / 400), all = xs.map(x => parts(a, x, g));
      const top = Math.max(...all.map(r => Math.max(Math.abs(r.gain), Math.abs(r.sur)))), e = 10 ** Math.floor(Math.log10(top)), m = [1, 2, 5, 10].map(v => v * e).find(v => v >= top * 0.999);
      const cut = f => xs.map((x, i) => [x, Math.max(-1.5 * m, f(all[i]))]);
      const dec = m >= 4 ? 0 : m >= 1 ? 1 : m >= 0.1 ? 2 : 3;
      $('#wb-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 360, L: 66, xr: [0, 1], yr: [-m, m], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: [-m, -m / 2, 0, m / 2, m], yfmt: v => num(v, dec === 0 && m / 2 % 1 ? 1 : dec), xlabel: 'x of the new policy', ylabel: 'change of J',
        series: [{ pts: cut(r => r.sur - r.pen), color: '#ffffff' }, { pts: cut(r => r.sur), color: K.adv }, { pts: cut(r => r.gain), color: K.rew, width: 3 }], vlines: [{ x: b, color: K.hi }], hlines: [{ y: 0 }], aria: 'True change, surrogate and lower bound against the new policy' });
      const low = q.sur - q.pen, text = Math.abs(a - b) < 1e-9 ? 'The two policies are the same, so everything is 0.'
        : low > 0 ? 'The bound is positive: this step is certified to improve.' : q.gain > 0 ? 'The step improves the policy, and the bound cannot certify it.' : 'The step makes the policy worse. The bound is negative, as it must be.';
      $('#wb-out', el).innerHTML = `<dl><dt>True change</dt><dd>${num(q.gain, 4)}</dd><dt>Surrogate</dt><dd>${num(q.sur, 4)}</dd><dt>Penalty</dt><dd>${num(q.pen, 4)}</dd><dt>Lower bound</dt><dd>${num(+q.sur.toFixed(4) - +q.pen.toFixed(4), 4)}</dd></dl><p>${text}${q.gain < -1e-9 && q.sur > 1e-9 ? ' The surrogate alone would have recommended it.' : ''}</p>`;
    }
    el.querySelectorAll('input').forEach(i => { i.oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ one sample under the clip
  (function clip() {
    const el = $('#w-clip');
    body(el, `<div class="row">${slider('wc-a', 'advantage', -1, 1, 0.1, -0.5)}${slider('wc-r', 'ratio', 0, 2, 0.01, 1.4)}${slider('wc-e', 'ϵ', 0.05, 0.5, 0.05, 0.2)}</div>
      <div class="split"><div class="scroll" id="wc-chart"></div><div class="readout" id="wc-out"></div></div>${legend([{ label: 'ratio × advantage', color: K.adv }, { label: 'the clipped term (3.93)', color: K.pol }])}`);
    function draw() {
      const A = +$('#wc-a', el).value, r = +$('#wc-r', el).value, e = +$('#wc-e', el).value;
      $('#wc-a-out', el).textContent = num(A, 1); $('#wc-r-out', el).textContent = r.toFixed(2); $('#wc-e-out', el).textContent = e.toFixed(2);
      const term = q => Math.min(q * A, Math.max(1 - e, Math.min(1 + e, q)) * A), xs = [0, 1 - e, 1, 1 + e, 2];
      $('#wc-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 340, xr: [0, 2], yr: [-2, 2], xticks: [0, 0.5, 1, 1.5, 2], yticks: [-2, -1, 0, 1, 2], yfmt: v => num(v, 0), xlabel: 'ratio, new probability / old probability', ylabel: 'term of this sample',
        series: [{ pts: [[0, 0], [2, 2 * A]], color: K.adv, dash: '6 5' }, { pts: xs.map(q => [q, term(q)]), color: K.pol, width: 3 }, { pts: [[r, term(r)]], color: K.hi, points: true }], vlines: [{ x: 1 - e, color: '#888' }, { x: 1 + e, color: '#888' }], hlines: [{ y: 0 }], aria: 'The clipped term against the ratio' });
      const edge = (A > 0 && Math.abs(r - 1 - e) < 1e-9) || (A < 0 && Math.abs(r - 1 + e) < 1e-9), dead = (A > 0 && r > 1 + e) || (A < 0 && r < 1 - e);
      const inside = r >= 1 - e - 1e-9 && r <= 1 + e + 1e-9;
      const text = A === 0 ? 'With no advantage the sample has nothing to say, at any ratio.' : edge ? 'Exactly at the corner. The slope is the advantage on one side and 0 on the other.'
        : dead ? 'The sample has moved in the direction it wanted by more than ϵ. Its gradient is zero. Other samples can still move it.'
          : inside ? 'Inside the band. The clip has no effect, and the slope is the full advantage.' : 'Outside the band on the wrong side. The slope is still the full advantage and pulls the ratio back toward 1.';
      $('#wc-out', el).innerHTML = `<dl><dt>Term</dt><dd>${num(term(r), 3)}</dd><dt>Slope in the ratio</dt><dd>${edge ? 'corner' : dead || A === 0 ? '0' : num(A, 1)}</dd></dl><p>${text}</p>`;
    }
    el.querySelectorAll('input').forEach(i => { i.oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ exact variance for any target and horizon
  (function horizon() {
    const el = $('#w-horizon'), g = 0.9;
    body(el, `<div class="row">${slider('wh-c', 'target: chance of the right action', 0.5, 1, 0.01, 0.9)}${slider('wh-t', 'horizon T', 2, 40, 1, 10)}</div>
      <div class="split"><div class="scroll" id="wh-chart"></div><div class="readout" id="wh-out"></div></div>${legend([{ label: 'ordinary weights', color: K.off }, { label: 'per-decision weights', color: K.val }, { label: 'on-policy', color: K.pol }])}`);
    const next = [[1, 0], [2, 1], [0]], rew = [[0, 0], [0, 1], [0]];
    function run(c, n) {                                     // second moments by backward recursion, as in checks/ch03b_checks.py
      const pi = [[c, 1 - c], [1 - c, c], [1]], pb = [[0.5, 0.5], [0.5, 0.5], [1]], out = [];
      let a = [1, 1, 1], b = [0, 0, 0], q = [0, 0, 0], v = [0, 0, 0], z = [0, 0, 0], m = [0, 0, 0];
      const sum = (w, f) => [0, 1, 2].map(s => next[s].reduce((t, s2, i) => t + w[s][i] * f(rew[s][i], s2), 0));
      const w2 = pi.map((row, s) => row.map((x, i) => x * x / pb[s][i]));
      for (let t = 0; t < n; t++) {
        const Q = sum(w2, (r, s) => r * r * a[s] + 2 * g * r * b[s] + g * g * q[s]), Bb = sum(w2, (r, s) => r * a[s] + g * b[s]), Aa = sum(w2, (r, s) => a[s]);
        const Zz = sum(w2, (r, s) => r * r + 2 * g * r * v[s] + g * g * z[s]), Mm = sum(pi, (r, s) => r * r + 2 * g * r * v[s] + g * g * m[s]), Vv = sum(pi, (r, s) => r + g * v[s]);
        q = Q; b = Bb; a = Aa; z = Zz; m = Mm; v = Vv;
        out.push([t + 1, v[0], ...[q, z, m].map(y => { const d = y[0] - v[0] * v[0]; return d < 1e-9 * Math.max(1, y[0]) ? 0 : Math.sqrt(d); })]);
      }
      return out;
    }
    function draw() {
      const c = +$('#wh-c', el).value, T = +$('#wh-t', el).value, R = run(c, 40), row = R[T - 1];
      $('#wh-c-out', el).textContent = c.toFixed(2); $('#wh-t-out', el).textContent = T;
      const line = j => R.slice(1).filter(r => r[j] > 0).map(r => [r[0], Math.log10(r[j])]), hi = Math.max(2, Math.ceil(Math.log10(Math.max(...R.map(r => r[2])))));
      const yt = Array.from({ length: hi + 2 }, (_, i) => i - 1).filter(v => hi <= 5 || v % 2 === 0);
      $('#wh-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 360, L: 76, xr: [2, 40], yr: [-1, hi], xticks: [2, 10, 20, 30, 40], yticks: yt, yfmt: v => (v < 0 ? '0.1' : v < 6 ? (10 ** v).toLocaleString('en-US') : `1e${v}`), xlabel: 'horizon T', ylabel: 'standard deviation (log scale)',
        series: [{ pts: line(2), color: K.off }, { pts: line(3), color: K.val }, { pts: line(4), color: K.pol }], vlines: [{ x: T, color: K.hi }], aria: 'Standard deviation of one estimate against the horizon' });
      const need = j => (row[j] === 0 ? 1 : Math.max(1, Math.ceil(100 * (row[j] / row[1]) ** 2 - 1e-6)));
      $('#wh-out', el).innerHTML = `<dl><dt>J of the target</dt><dd>${row[1].toFixed(3)}</dd><dt>Ordinary</dt><dd>${big(row[2])}</dd><dt>Per decision</dt><dd>${big(row[3])}</dd><dt>On-policy</dt><dd>${big(row[4])}</dd></dl>
        <p>Trajectories for a standard error of 10 percent of J: ${need(2).toLocaleString('en-US')} ordinary, ${need(3).toLocaleString('en-US')} per decision, ${need(4).toLocaleString('en-US')} on-policy.</p><p>${c === 0.5 ? 'The target is the coin itself. All ratios are 1 and the three curves are one.' : `One choice multiplies the mean squared weight by ${(2 * (c * c + (1 - c) ** 2)).toFixed(2)}.`}${c === 1 ? ' The target makes no random choice, so its own returns do not vary and its curve is missing.' : ''}</p>`;
    }
    el.querySelectorAll('input').forEach(i => { i.oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ V-trace: any target, any caps
  (function vtrace() {
    const el = $('#w-vtrace'), g = 0.9;
    body(el, `<div class="row">${slider('wv-1', 'target: stay in s1', 0, 1, 0.05, 0.1)}${slider('wv-2', 'target: stay in s2', 0, 1, 0.05, 0.9)}${slider('wv-r', 'ρ̄', 0.05, 2, 0.05, 1)}${slider('wv-c', 'c̄', 0, 2, 0.05, 1)}</div>
      <div class="split"><div class="scroll" id="wv-chart"></div><div class="readout" id="wv-out"></div></div>${legend([{ label: 'V(s1) found by V-trace', color: K.hi }, { label: 'V(s1) of the target', color: K.pol }, { label: 'V(s1) of the coin, which made the data', color: K.off }])}`);
    const next = [[1, 0], [2, 1], [0]], rew = [[0, 0], [0, 1], [0]];
    function fixed(x1, x2, rb) {
      const cap = x => [Math.min(rb / 2, 1 - x), Math.min(rb / 2, x)], a = cap(x1), b = cap(x2);
      return [a[1] / (a[0] + a[1]), b[1] / (b[0] + b[1])];
    }
    function sweeps(x1, x2, rb, cb, goal) {
      const pi = [[1 - x1, x1], [1 - x2, x2], [1]], pb = [[0.5, 0.5], [0.5, 0.5], [1]];
      const rho = pi.map((r, s) => r.map((p, i) => Math.min(rb * pb[s][i], p))), c = pi.map((r, s) => r.map((p, i) => Math.min(cb * pb[s][i], p)));
      let v = [0, 0, 0], k = 0;
      const top = Math.max(...goal), off = () => Math.max(...v.map((x, i) => Math.abs(x - goal[i])));
      while (off() > 0.01 * top && k < 5000) {
        const d = [0, 1, 2].map(s => next[s].reduce((t, s2, i) => t + rho[s][i] * (rew[s][i] + g * v[s2] - v[s]), 0));
        let u = d.slice();
        for (let j = 0; j < 250; j++) u = [0, 1, 2].map(s => d[s] + g * next[s].reduce((t, s2, i) => t + c[s][i] * u[s2], 0));
        v = v.map((x, i) => x + u[i]); k++;
      }
      return k;
    }
    function draw() {
      const x1 = +$('#wv-1', el).value, x2 = +$('#wv-2', el).value, rb = +$('#wv-r', el).value, raw = +$('#wv-c', el).value, cb = Math.min(raw, rb);
      [['1', x1], ['2', x2], ['r', rb], ['c', raw]].forEach(([k, v]) => { $(`#wv-${k}-out`, el).textContent = v.toFixed(2); });
      const q = fixed(x1, x2, rb), v = solve(...q).V, t = solve(x1, x2).V[0], b = solve(0.5, 0.5).V[0], grid = Array.from({ length: 40 }, (_, i) => 0.05 * (i + 1));
      $('#wv-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 360, xr: [0, 2], yr: [0, 10], xticks: [0, 0.5, 1, 1.5, 2], yticks: [0, 2, 4, 6, 8, 10], xlabel: 'ρ̄', ylabel: 'V(s1)',
        series: [{ pts: [[0, t], [2, t]], color: K.pol, dash: '6 5' }, { pts: [[0, b], [2, b]], color: K.off, dash: '6 5' }, { pts: grid.map(r => [r, solve(...fixed(x1, x2, r)).V[0]]), color: K.hi, width: 3 }], vlines: [{ x: rb, color: K.hi }], aria: 'Value found by V-trace against the cap' });
      const none = v[0] < 1e-9 && Math.max(...v) < 1e-9, bias = v[0] - t;
      $('#wv-out', el).innerHTML = `<dl><dt>Policy evaluated</dt><dd>stay ${q[0].toFixed(3)}, ${q[1].toFixed(3)}</dd><dt>V(s1) found</dt><dd>${num(v[0])}</dd><dt>Target</dt><dd>${num(t)}</dd><dt>Bias</dt><dd>${num(+v[0].toFixed(3) - +t.toFixed(3))}</dd><dt>Sweeps to 1 %</dt><dd>${none ? 'none, V = 0' : sweeps(x1, x2, rb, cb, v)}</dd></dl>
        <p>${raw > rb ? `The theorem assumes c̄ ≤ ρ̄, so we use c̄ = ${cb.toFixed(2)}. ` : ''}${Math.abs(bias) < 5e-4 ? 'No bias in s1 with this cap.' : bias < 0 ? 'The value found is too low.' : 'The value found is too high: the policy in between is better than the target.'} Moving c̄ changes the number of expected sweeps, not the value found. With samples it also changes the noise.</p>`;
    }
    el.querySelectorAll('input').forEach(i => { i.oninput = draw; });
    draw();
  })();
})();
