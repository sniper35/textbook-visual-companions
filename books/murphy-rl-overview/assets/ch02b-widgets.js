/* Murphy RL overview, Chapter 2 (second half): interactive figures. Measured curves come from ch02b-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH02B, K = RLFig.K, WHITE = '#dddddd', GREY = '#9aa0aa';
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const fx = (v, d) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const slider = (id, label, min, max, step, value) => `<label for="${id}">${label} <input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output id="${id}-out"></output></label>`;

  // ------------------------------------------------------------------ the ledge, solved live
  (function ledge() {
    const el = $('#w-ledge'), R = 4, Cn = 6, start = 18, goal = 23, MV = [[-1, 0], [1, 0], [0, -1], [0, 1]];
    body(el, `<div class="row">${slider('wl-eps', 'ϵ', 0, 0.5, 0.01, 0.1)}${slider('wl-fall', 'cost of falling', 10, 60, 1, 30)}</div>
      <div class="split"><div id="wl-grid"></div><div class="readout" id="wl-out"></div></div>`);
    const drop = s => s > start && s < goal;
    const step = (s, a, fall) => {
      const r = Math.min(Math.max(Math.floor(s / Cn) + MV[a][0], 0), R - 1), c = Math.min(Math.max(s % Cn + MV[a][1], 0), Cn - 1), n = r * Cn + c;
      return drop(n) ? [n, -fall, true] : [n, -1, n === goal];
    };
    // Bellman iteration. pi = null: best epsilon-greedy policy; otherwise the value of following pi with slips.
    function solve(eps, fall, pi) {
      let Q = Array.from({ length: 24 }, () => [0, 0, 0, 0]);
      for (let k = 0; k < 6000; k++) {
        let d = 0;
        const V = Q.map((q, s) => (1 - eps) * (pi ? q[pi[s]] : Math.max(...q)) + eps * (q[0] + q[1] + q[2] + q[3]) / 4);
        const N = Q.map((q, s) => (drop(s) || s === goal ? q : q.map((old, a) => { const [n, r, end] = step(s, a, fall), v = r + (end ? 0 : V[n]); d = Math.max(d, Math.abs(v - old)); return v; })));
        Q = N;
        if (d < 1e-10) break;
      }
      return Q;
    }
    const greedy = Q => Q.map(q => { const m = Math.max(...q); return q.findIndex(v => v > m - 1e-9); });
    const value = (Q, pi, eps) => (1 - eps) * Q[start][pi[start]] + eps * Q[start].reduce((a, b) => a + b) / 4;
    function path(pi, fall) {
      const out = [start]; let s = start;
      for (let i = 0; i < 40; i++) { const [n, , end] = step(s, pi[s], fall); out.push(n); if (end) { if (n !== goal) out.fell = true; return out; } if (n === s) { out.stuck = true; return out; } s = n; }
      out.stuck = true;
      return out;
    }
    function draw() {
      const eps = +$('#wl-eps', el).value, fall = +$('#wl-fall', el).value;
      $('#wl-eps-out', el).textContent = eps.toFixed(2); $('#wl-fall-out', el).textContent = fall;
      const pStar = greedy(solve(0, fall)), soft = solve(eps, fall), pSoft = greedy(soft);
      const vStar = value(solve(eps, fall, pStar), pStar, eps), vSoft = value(soft, pSoft, eps);
      const c = 74, X = s => (s % Cn + 0.5) * c, Y = s => (Math.floor(s / Cn) + 0.5) * c, r1 = path(pStar, fall), r2 = path(pSoft, fall);
      let g = '';
      for (let s = 0; s < 24; s++) if (!drop(s)) g += `<rect x="${s % Cn * c + 1}" y="${Math.floor(s / Cn) * c + 1}" width="${c - 2}" height="${c - 2}" fill="none" stroke="#444b57"/>`;
      g += `<rect x="${c + 1}" y="${3 * c + 1}" width="${4 * c - 2}" height="${c - 2}" fill="${K.bad}" fill-opacity="0.28" stroke="#444b57"/>`;
      const line = (p, col, off, dash) => (p ? `<polyline points="${p.map(s => `${X(s) + off},${Y(s) + off}`).join(' ')}" fill="none" stroke="${col}" stroke-width="5" stroke-linejoin="round" ${dash ? 'stroke-dasharray="10 7"' : ''} opacity="0.8"/>` : '');
      g += line(r1, K.val, -6, false) + line(r2, K.hi, 6, true);
      for (let s = 0; s < 24; s++) if (!drop(s) && s !== goal) { const m = Math.max(...soft[s]), x = X(s) + 22, y = Y(s) - 22; MV.forEach(([dy, dx], a) => { if (soft[s][a] > m - 1e-9) g += `<line x1="${x - 9 * dx}" y1="${y - 9 * dy}" x2="${x + 9 * dx}" y2="${y + 9 * dy}" stroke="${K.act}" stroke-width="2"/><circle cx="${x + 9 * dx}" cy="${y + 9 * dy}" r="3.6" fill="${K.act}"/>`; }); }
      g += `<text x="${3 * c}" y="${3.5 * c + 5}" text-anchor="middle" style="fill:#fff;font-size:15px">the drop: −${fall}</text><text x="${X(start)}" y="${Y(start) + 30}" text-anchor="middle" style="fill:${K.state};font-size:14px">start</text><text x="${X(goal)}" y="${Y(goal) + 26}" text-anchor="middle" style="fill:${K.rew};font-size:14px">exit</text>`;
      $('#wl-grid', el).innerHTML = `<svg viewBox="0 0 ${Cn * c} ${R * c}" style="width:100%;max-width:520px" role="img" aria-label="Ledge with the two greedy paths">${g}</svg>` + legend([{ label: 'greedy path in Q*', color: K.val }, { label: 'greedy path in SARSA’s exact Q (dashed)', color: K.hi }, { label: 'its greedy move (dot = head; two if tied)', color: K.act }]);
      const same = r1.join() === r2.join(), diff = vSoft - vStar, moves = r => (r.fell ? 'steps off the edge' : r.stuck ? 'does not arrive' : r.length - 1);
      $('#wl-out', el).innerHTML = `<div class="big">${fx(diff, 2)} <span style="font-size:0.5em;color:var(--muted)">gained while exploring by counting the slips</span></div>
        <dl><dt>Moves on the Q* path</dt><dd>${moves(r1)}</dd><dt>Moves on SARSA’s path</dt><dd>${moves(r2)}</dd>
        <dt>Mean return with slips, Q* policy</dt><dd>${fx(vStar, 2)}</dd><dt>Mean return with slips, SARSA’s policy</dt><dd>${fx(vSoft, 2)}</dd></dl>
        <p>${eps === 0 ? 'Without exploration the two tables are the same.' : same ? 'The two paths from the start coincide. The policies can still differ in cells off the path.' : r2.fell ? 'With so many slips and so cheap a fall, the best plan on the way is to step off the edge at once.' : !r2.stuck ? 'The two paths differ.' : 'With so many slips the greedy move from some cell on the way is to push against a wall, and wait for a slip.'} All values are exact, computed as you move the sliders.</p>`;
    }
    ['#wl-eps', '#wl-fall'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ the one-weight example with its three dials
  (function triad() {
    const el = $('#w-triad');
    body(el, `<div class="row">${slider('wt-q', 'data leave B with probability', 0.05, 1, 0.01, 0.8)}${slider('wt-g', 'γ', 0, 1, 0.01, 0.99)}${slider('wt-c', 'feature of B, c', 0, 8, 0.1, 2)}</div>
      <div class="split"><div class="scroll" id="wt-chart"></div><div class="readout" id="wt-out"></div></div>`);
    const parts = (q, g, c) => { const dA = q / (1 + q), dB = 1 / (1 + q); return [dA * (g * c - 1), -dB * c * c * (1 - 0.9 * g), dA, dB]; };
    function draw() {
      const q = +$('#wt-q', el).value, g = +$('#wt-g', el).value, c = +$('#wt-c', el).value;
      $('#wt-q-out', el).textContent = q.toFixed(2); $('#wt-g-out', el).textContent = g.toFixed(2); $('#wt-c-out', el).textContent = c.toFixed(1);
      const [a, b, dA, dB] = parts(q, g, c), sum = a + b, over = 1 + 0.1 * sum <= -1;
      const pts = Array.from({ length: 96 }, (_, i) => { const x = 0.05 + 0.01 * i, v = parts(x, g, c); return [x, v[0] + v[1]]; });
      const lo = Math.min(-0.4, ...pts.map(p => p[1])), hi = Math.max(0.4, ...pts.map(p => p[1])), stepY = [0.1, 0.2, 0.5, 1, 2].find(u => (hi - lo) / u <= 7) || 5;
      const y0 = Math.floor(lo / stepY) * stepY, y1 = Math.ceil(hi / stepY) * stepY, ticks = [];
      for (let v = y0; v <= y1 + 1e-9; v += stepY) ticks.push(+v.toFixed(2));
      $('#wt-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [0, 1], yr: [y0, y1], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: ticks, xlabel: 'probability that the data leave B', ylabel: 'mean change of w, in units of η w',
        hlines: [{ y: 0, label: '', color: WHITE }], vlines: [{ x: 0.1, color: K.pol }], series: [{ pts, color: K.adv }, { pts: [[q, sum]], color: K.hi, points: true }], aria: 'Mean change of the weight against the behaviour policy' });
      $('#wt-out', el).innerHTML = `<div class="big" style="color:${sum > 1e-9 || over ? K.bad : K.state}">${sum > 1e-9 ? 'grows' : over ? 'overshoots' : sum < -1e-9 ? 'shrinks to 0' : 'does not change'}</div>
        <dl><dt>Updates from A : B</dt><dd>${dA.toFixed(2)} : ${dB.toFixed(2)}</dd><dt>From A: share · (γc − 1)</dt><dd>${fx(a, 3)}</dd><dt>From B: −share · c²(1 − 0.9 γ)</dt><dd>${fx(b, 3)}</dd><dt>Sum</dt><dd>${fx(sum, 3)}</dd><dt>Factor per update, η = 0.1</dt><dd>${(1 + 0.1 * sum).toFixed(4)}</dd></dl>
        <p>V(A) = w and V(B) = c w. The policy being evaluated leaves B with probability 0.1 (dashed line, on-policy data). ${over ? 'The direction is right, but at η = 0.1 each step jumps past 0 and lands further away. A smaller η would make w shrink.' : ''} ${q === 0.1 ? 'The data are on-policy now.' : q < 0.1 ? 'These data stay in B longer than the policy would.' : 'These data leave B sooner than the policy would.'} ${g * c <= 1 ? 'With γc ≤ 1 the updates from A do not push w up at all.' : ''}</p>`;
    }
    ['#wt-q', '#wt-g', '#wt-c'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: replay and frozen target on the maze
  (function dqn() {
    const el = $('#w-dqn'), M = D.dqn, COL = [K.hi, K.state, K.bad, GREY], NAME = ['replay and frozen target', 'frozen target only', 'replay only', 'neither'];
    const zip = v => M.marks.map((m, i) => [m, v[i]]), x = { xr: [0, 8000], xticks: [0, 2000, 4000, 6000, 8000], xlabel: 'environment steps = gradient steps' };
    const last = M.marks.length - 1;
    body(el, `<div style="display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr))"><div id="wd-val"></div><div id="wd-err"></div></div>${legend(NAME.map((label, i) => ({ label, color: COL[i] })))}
      <div class="tablewrap mid"><table class="data wd"><thead><tr><th>Variant</th><th>Value, 8,000 steps</th><th>Seeds, best policy</th><th>Seeds, Q above 1.5</th><th>Largest Q</th></tr></thead><tbody>
      ${NAME.map((n, i) => `<tr><td>${n}</td><td>${(100 * M.val[i][last]).toFixed(0)}% ± ${(100 * M.valSe[i][last]).toFixed(0)}</td><td>${M.solved[i]} of 20</td><td>${M.over[i]} of 20</td><td>${M.top[i] > 100 ? Math.round(M.top[i]).toLocaleString('en-US') : M.top[i].toFixed(M.top[i] < 10 ? 2 : 0)}</td></tr>`).join('')}</tbody></table></div>
      <p class="wd-note">Best policy: optimal from every cell at the end. Q above 1.5 and largest Q: over all cells and moves, looked at after every one of the 8,000 steps. The true values lie between 0 and 1.</p>`);
    $('#wd-val', el).innerHTML = chart({ W: 480, H: 320, ...x, yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], ylabel: 'exact value of the greedy policy / best', series: M.val.map((v, i) => ({ pts: zip(v), color: COL[i], points: true })), aria: 'Value of the learned policy for four variants' });
    const lg = v => Math.log10(v);
    $('#wd-err', el).innerHTML = chart({ W: 480, H: 320, ...x, yr: [-2.5, 1], yticks: [-2, -1, 0, 1], yfmt: v => String(10 ** v), ylabel: 'rms error against Q*, median (logarithmic)', series: M.rmsMed.map((v, i) => ({ pts: zip(v.map(lg)), color: COL[i], points: true })), aria: 'Root mean squared error, logarithmic scale' });
  })();

  // ------------------------------------------------------------------ freezing the target: how long
  (function freeze() {
    const el = $('#w-freeze');
    body(el, `<div class="row">${slider('wf-g', 'G', 1, 200, 1, 10)}${slider('wf-lr', 'η', 0.02, 0.4, 0.02, 0.1)}</div><div class="split"><div class="scroll" id="wf-chart"></div><div class="readout" id="wf-out"></div></div>`);
    const mul = (A, B) => [0, 1].map(i => [0, 1].map(j => A[i][0] * B[0][j] + A[i][1] * B[1][j]));
    const dA = 4 / 9, dB = 5 / 9, M = [[dA + 4 * dB, 2 * dB], [2 * dB, dB]], Nn = [[0.99 * (2 * dA + 3.6 * dB), 0.99 * (dA + 1.8 * dB)], [0.99 * 1.8 * dB, 0.99 * 0.9 * dB]];
    const det = M[0][0] * M[1][1] - M[0][1] * M[1][0], inv = [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]], B = mul(inv, Nn);
    const radius = A => { const t = A[0][0] + A[1][1], d = A[0][0] * A[1][1] - A[0][1] * A[1][0], q = t * t / 4 - d; return q >= 0 ? Math.max(Math.abs(t / 2 + Math.sqrt(q)), Math.abs(t / 2 - Math.sqrt(q))) : Math.sqrt(d); };
    function curve(lr) {
      const S = [[1 - lr * M[0][0], -lr * M[0][1]], [-lr * M[1][0], 1 - lr * M[1][1]]], IB = [[1 - B[0][0], -B[0][1]], [-B[1][0], 1 - B[1][1]]];
      let P = [[1, 0], [0, 1]]; const out = [];
      for (let g = 1; g <= 200; g++) { P = mul(P, S); const T = mul(P, IB); out.push([g, radius([[B[0][0] + T[0][0], B[0][1] + T[0][1]], [B[1][0] + T[1][0], B[1][1] + T[1][1]]])]); }
      return out;
    }
    function draw() {
      const g = +$('#wf-g', el).value, lr = +$('#wf-lr', el).value, c = curve(lr), f = c[g - 1][1], from = c.reduce((a, [G, v]) => (v >= 1 ? G + 1 : a), 1);
      $('#wf-g-out', el).textContent = g; $('#wf-lr-out', el).textContent = lr.toFixed(2);
      const top = Math.max(1.05, ...c.map(v => v[1]));
      $('#wf-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [0, 200], yr: [0.7, Math.ceil(top * 20) / 20], xticks: [0, 50, 100, 150, 200], yticks: [0.7, 0.8, 0.9, 1], xlabel: 'G, gradient steps per frozen copy', ylabel: 'factor per round (axis starts at 0.7)', hlines: [{ y: 1, label: '', color: WHITE }], series: [{ pts: c, color: K.off }, { pts: [c[g - 1]], color: K.hi, points: true }], aria: 'Growth factor per round' });
      const half = f < 1 ? Math.log(0.5) / Math.log(f) * g : null;
      $('#wf-out', el).innerHTML = `<div class="big" style="color:${f >= 1 ? K.bad : K.state}">${f.toFixed(4)} <span style="font-size:0.5em;color:var(--muted)">per round, in the long run</span></div>
        <dl><dt>Per gradient step</dt><dd>${(f ** (1 / g)).toFixed(5)}</dd><dt>Gradient steps to halve the error</dt><dd>${half ? Math.round(half).toLocaleString('en-US') : 'it grows'}</dd><dt>Stable from</dt><dd>${from === 1 ? 'G = 1, for this η' : `G = ${from}`}</dd></dl>
        <p>The two-weight model of Scene 10 with its off-policy data. G = 1 is plain bootstrapping. A smaller η needs a longer freeze, because the regression inside a round takes more steps to settle.</p>`;
    }
    ['#wf-g', '#wf-lr'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: LayerNorm and extrapolation
  (function norm() {
    const el = $('#w-norm'), M = D.norm, zip = v => M.radii.map((r, i) => [r, v[i]]);
    body(el, `<div class="scroll" id="wn-chart"></div>${legend([{ label: 'without LayerNorm', color: K.bad }, { label: 'with LayerNorm in both hidden layers', color: K.state }, { label: 'the true function ||x||', color: GREY }])}`);
    $('#wn-chart', el).innerHTML = chart({ W: 860, H: 340, xr: [0, 5], yr: [0, 5], xticks: [0, 0.5, 1, 2, 3, 4, 5], yticks: [0, 1, 2, 3, 4, 5], xlabel: 'distance from the origin; training data reach 0.5', ylabel: 'mean output on that circle', vlines: [{ x: 0.5, color: WHITE }],
      series: [{ pts: [[0, 0], [5, 5]], color: GREY, dash: '5 5' }, { pts: zip(M.plain.mean), color: K.bad, points: true }, { pts: zip(M.ln.mean), color: K.state, points: true }], aria: 'Extrapolation with and without LayerNorm' });
  })();

  // ------------------------------------------------------------------ single and double estimator, computed
  (function bias() {
    const el = $('#w-bias');
    body(el, `<div class="row">${slider('wb-k', 'actions', 2, 50, 1, 10)}${slider('wb-n', 'samples per action', 2, 100, 2, 20)}${slider('wb-d', 'lead of the best action', 0, 2, 0.05, 0)}</div><div class="split"><div class="scroll" id="wb-chart"></div><div class="readout" id="wb-out"></div></div>`);
    const cdf = z => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI), u = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - u : u; };
    const pdf = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
    // one action has mean d, the other k - 1 have mean 0; every sample has standard deviation 1
    function both(k, n, d) {
      const s1 = 1 / Math.sqrt(n), s2 = 1 / Math.sqrt(n / 2), m = 1500;
      let lo = -9 * s1, hi = d + 9 * s1, h = (hi - lo) / m, area = 0;
      for (let i = 0; i <= m; i++) { const x = lo + i * h; area += (i % m ? 1 : 0.5) * h * cdf((x - d) / s1) * cdf(x / s1) ** (k - 1); }
      const single = hi - area - d;
      lo = d - 9 * s2; hi = d + 9 * s2; h = (hi - lo) / m;
      let win = 0;
      for (let i = 0; i <= m; i++) { const x = lo + i * h; win += (i % m ? 1 : 0.5) * h * pdf((x - d) / s2) / s2 * cdf(x / s2) ** (k - 1); }
      return [single, d * win - d, win];
    }
    function draw() {
      const k = +$('#wb-k', el).value, n = +$('#wb-n', el).value, d = +$('#wb-d', el).value, [a, b, win] = both(k, n, d);
      $('#wb-k-out', el).textContent = k; $('#wb-n-out', el).textContent = n; $('#wb-d-out', el).textContent = d.toFixed(2);
      const xs = Array.from({ length: 41 }, (_, i) => i / 20), v = xs.map(x => both(k, n, x)), top = Math.max(0.2, Math.ceil(Math.max(...v.map(q => q[0])) * 5) / 5), bot = Math.min(-0.2, Math.floor(Math.min(...v.map(q => q[1])) * 5) / 5);
      const u = top - bot > 1.6 ? 0.4 : 0.2, ticks = []; for (let y = Math.ceil(bot / u) * u; y <= top + 1e-9; y += u) ticks.push(+y.toFixed(1));
      $('#wb-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [0, 2], yr: [bot, top], xticks: [0, 0.5, 1, 1.5, 2], yticks: ticks, xlabel: 'lead of the best action, in standard deviations', ylabel: 'error of the estimate', hlines: [{ y: 0, label: '', color: WHITE }], vlines: [{ x: d, color: K.hi }],
        series: [{ pts: xs.map((x, i) => [x, v[i][0]]), color: K.bad }, { pts: xs.map((x, i) => [x, v[i][1]]), color: K.state }], aria: 'Bias of the single and the double estimator' }) + legend([{ label: 'largest mean of all samples', color: K.bad }, { label: 'choose with one half, evaluate with the other', color: K.state }]);
      $('#wb-out', el).innerHTML = `<div class="big" style="color:${K.bad}">${a >= 0.0005 ? '+' : ''}${fx(a, 3)} <span style="font-size:0.5em;color:var(--muted)">bias of the maximum</span></div>
        <dl><dt>Bias of the double estimator</dt><dd>${fx(b, 3)}</dd><dt>Half the samples pick the best action</dt><dd>${d === 0 ? 'all are best' : (100 * win).toFixed(0) + '% of the time'}</dd><dt>Standard error of one mean</dt><dd>${(1 / Math.sqrt(n)).toFixed(3)}</dd></dl>
        <p>All other actions have equal values, and each sample has standard deviation 1. The maximum is never too low on average, and the double estimator is never too high. ${d === 0 ? 'With no lead the double estimator is exact.' : ''}</p>`;
    }
    ['#wb-k', '#wb-n', '#wb-d'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  })();
})();
