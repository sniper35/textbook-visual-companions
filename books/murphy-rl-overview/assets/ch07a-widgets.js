/* Murphy RL overview, Sections 7.1 to 7.4: interactive and measured figures. Measured numbers come from ch07a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH07A, K = RLFig.K, WHITE = '#dddddd', GREY = '#9aa0aa';
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const num = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
  const big = v => Math.round(v).toLocaleString('en-US');
  const slider = (id, label, min, max, step, value) => `<label for="${id}">${label} <input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output id="${id}-out"></output></label>`;
  const select = (id, label, items) => `<label for="${id}">${label} <select id="${id}">${items.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select></label>`;
  // draw a chart as wide as its box, and again when the box changes
  const fit = (box, wide, make) => { const go = () => { const w = box.clientWidth; box.innerHTML = make(w && w < 560 ? Math.max(300, w) : wide); }; go(); let last = box.clientWidth; window.addEventListener('resize', () => { if (box.clientWidth !== last) { last = box.clientWidth; go(); } }); return go; };

  const T = D.tune, key = f => `${f} ${+T[f].best.toPrecision(4)}`;
  const METHODS = [
    ['bayes-optimal', 'Bayes-optimal', WHITE], [key('ucb constant'), 'UCB, width c/√N, tuned', '#CAA3E8'], [key('ucb'), 'UCB, width c√(log t/N), tuned', K.state],
    [key('thompson'), 'Thompson, sharpened, tuned', '#83C167'], [key('epsilon/t'), 'ϵ-greedy, ϵ = c/t, tuned', K.act], ['greedy 0', 'greedy', K.bad],
    ['thompson 1', 'Thompson', K.pol], ['ucb 1.414', 'UCB1, c = √2', GREY]];

  // ------------------------------------------------------------------ one world at a time
  (function world() {
    const el = $('#w-world');
    body(el, `<div class="row">${slider('wo-a', 'success rate of arm 1', 0, 1, 0.05, 0.7)}${slider('wo-b', 'arm 2', 0, 1, 0.05, 0.3)}</div><div id="wo-bars"></div><p id="wo-text"></p>`);
    const draw = () => {
      const a = +$('#wo-a', el).value, b = +$('#wo-b', el).value, i = Math.round(a * 20), j = Math.round(b * 20);
      $('#wo-a-out', el).textContent = a.toFixed(2); $('#wo-b-out', el).textContent = b.toFixed(2);
      const v = METHODS.map(m => D.exact[m[0]].map[i][j]), W = Math.max(300, Math.min(700, $('#wo-bars', el).clientWidth || 700)), small = W < 520, lab = small ? 0 : 245, top = Math.max(1, ...v), h = small ? 42 : 28, room = W - lab - 62;
      const g = METHODS.map((m, k) => `<text x="${small ? 2 : lab - 8}" y="${k * h + (small ? 13 : 19)}" text-anchor="${small ? 'start' : 'end'}" style="fill:${WHITE};font-size:13.5px">${m[1]}</text><rect x="${lab + 1}" y="${k * h + (small ? 19 : 6)}" width="${v[k] / top * room}" height="${small ? 14 : 18}" fill="${m[2]}" opacity="0.8"/><text x="${lab + 8 + v[k] / top * room}" y="${k * h + (small ? 31 : 20)}" style="fill:${m[2]};font-size:13.5px">${num(v[k])}</text>`).join('');
      $('#wo-bars', el).innerHTML = `<svg viewBox="0 0 ${W} ${METHODS.length * h + 4}" style="width:100%;max-width:${W}px" role="img" aria-label="Exact regret of eight methods in the chosen world">${g}</svg>`;
      const order = v.map((x, k) => [x, k]).sort((x, y) => x[0] - y[0]), best = order.filter(o => o[0] < order[0][0] + 0.0005);
      $('#wo-text', el).innerHTML = i === j ? 'The two arms are equal, so no pull is wrong and every regret is 0.' : `Exact expected regret after 100 pulls. Least in this world: ${best.map(o => METHODS[o[1]][1]).join(' and ')}, ${num(order[0][0])}. Always pulling the worse arm would cost ${num(100 * Math.abs(a - b), 0)}. The bars are rescaled for each world.`;
    };
    ['wo-a', 'wo-b'].forEach(id => $('#' + id, el).addEventListener('input', draw));
    window.addEventListener('resize', draw);
    draw();
  })();

  // ------------------------------------------------------------------ tuning curves
  (function tune() {
    const el = $('#w-tune'), best = D.exact['bayes-optimal'].bayes[2];
    const S = [['ucb constant', 'UCB, c/√N', '#CAA3E8'], ['ucb', 'UCB, c√(log t/N)', K.state], ['thompson', 'Thompson, sharpened by c', '#83C167'], ['epsilon/t', 'ϵ-greedy, ϵ = c/t', K.act], ['epsilon', 'ϵ-greedy, constant ϵ = c', K.adv]];
    body(el, `<div class="single"><div id="tu-chart"></div>${legend([...S.map(([, label, color]) => ({ label, color })), { label: 'Bayes-optimal (dashed)', color: WHITE }])}<p>Dials whose regret is above 6 are left out.</p></div>`);
    fit($('#tu-chart', el), 760, W => chart({ W, H: 380, L: 48, xr: [0.002, 16], xlog: true, yr: [0, 6], xticks: W < 500 ? [0.01, 0.1, 1, 10] : [0.002, 0.01, 0.1, 1, 10], xfmt: String, yticks: [0, 1, 2, 3, 4, 5, 6], xlabel: 'dial c (logarithmic scale)', ylabel: 'exact Bayesian regret, T = 100',
      hlines: [{ y: best, color: WHITE, label: num(best), left: true }], series: S.map(([f, , color]) => ({ pts: T[f].dial.map((d, i) => [d, T[f].regret[i]]).filter(q => q[1] <= 6.2), color, points: true })), aria: 'Exact Bayesian regret against the dial of five families' }));
  })();

  // ------------------------------------------------------------------ long runs
  (function growth() {
    const el = $('#w-growth'), Gd = D.growth, M = Gd.marks;
    const S = METHODS.slice(1).concat([['epsilon 0.1', 'ϵ-greedy, ϵ = 0.1', K.adv]]);
    body(el, `<div class="row">${select('gr-T', 'horizon', [['100', '100'], ['1000', '1,000'], ['100000', '100,000']])}${select('gr-x', 'horizontal axis', [['log', 'logarithmic'], ['lin', 'linear']])}${select('gr-q', 'show', [['mean', 'mean of 1,000 runs'], ['median', 'median run']])}</div>
      <div class="single"><div id="gr-chart"></div>${legend(S.map(([, label, color]) => ({ label, color })))}</div><p id="gr-text"></p>`);
    $('#gr-T', el).value = '100000';
    const make = W => {
      const top = +$('#gr-T', el).value, lx = $('#gr-x', el).value === 'log', q = $('#gr-q', el).value, cap = { 100: 5, 1000: 40, 100000: q === 'mean' ? 200 : 200 }[top];
      const n = M.filter(m => m <= top).length, X = m => (lx ? Math.log10(m) : m);
      const xt = lx ? [0, 1, 2, 3, 4, 5].filter(e => 10 ** e <= top) : [0, 0.25, 0.5, 0.75, 1].map(f => f * top);
      return chart({ W, H: 400, L: 54, R: 34, xr: [0, X(top)], yr: [0, cap], xticks: W < 500 && !lx ? xt.filter((_, i) => i % 2 === 0) : xt, xfmt: v => big(lx ? 10 ** v : v), yticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map(f => +(f * cap).toFixed(1)), xlabel: `pulls (${lx ? 'logarithmic' : 'linear'} scale)`, ylabel: 'cumulative regret', series: S.map(([id, , color]) => ({ pts: M.slice(0, n).map((m, i) => [X(m), Gd[id][q][i]]), color, width: 2.4 })), aria: 'Cumulative regret of eight methods over time' });
    };
    const redraw = fit($('#gr-chart', el), 760, make);
    const text = () => {
      const top = +$('#gr-T', el).value, q = $('#gr-q', el).value, i = M.indexOf(top), cap = { 100: 5, 1000: 40, 100000: 200 }[top];
      const v = S.map(([id, label]) => [Gd[id][q][i], label]).sort((a, b) => a[0] - b[0]), out = v.filter(x => x[0] > cap);
      $('#gr-text', el).innerHTML = `After ${big(top)} pulls (${q}): ${v.map(([x, l]) => `${l}: ${x < 10 ? num(x, 1) : big(x)}`).join('; ')}.${out.length ? ` ${out.length === 1 ? 'One curve leaves' : ['', '', 'Two', 'Three', 'Four', 'Five', 'Six'][out.length] + ' curves leave'} the chart at the top.` : ''}`;
    };
    ['gr-T', 'gr-x', 'gr-q'].forEach(id => $('#' + id, el).addEventListener('change', () => { redraw(); text(); }));
    text();
  })();

  // ------------------------------------------------------------------ Figure 7.1 again
  (function context() {
    const el = $('#w-context'), Q = D.context, c = Q.c[1];
    body(el, `<div class="single"><div id="co-chart"></div>${legend([{ label: 'median of 400 runs', color: K.adv }, { label: '10 and 90 percent of the runs', color: '#8a5583' }, { label: 'one run, seed 0', color: K.state }, { label: `c√k with the median fitted c = ${num(c)} (dashed)`, color: K.act }])}</div>`);
    fit($('#co-chart', el), 720, W => chart({ W, H: 360, L: 50, xr: [0, 4], yr: [0, 70], xticks: [0, 1, 2, 3, 4], yticks: [0, 10, 20, 30, 40, 50, 60, 70], xlabel: 'time t (500 steps in all)', ylabel: 'cumulative regret',
      series: [[Q.q[0], '#8a5583', 1.6], [Q.q[2], '#8a5583', 1.6], [Q.q[1], K.adv, 3], [Q.one, K.state, 1.8]].map(([y, color, width]) => ({ t: Q.t, y, color, width })).concat([{ pts: Q.t.map((t, i) => [t, c * Math.sqrt(1 + 5 * i)]), color: K.act, width: 2.2, dash: '7 5' }]), aria: 'Regret of Thompson sampling on the contextual bandit of Figure 7.1' }));
  })();

  // ------------------------------------------------------------------ the deep sea
  (function sea() {
    const el = $('#w-sea'), S = D.sea, A = [['epsilon-greedy', 'random buttons (best ϵ = 1)', K.act], ['bonus on the choice', 'bonus on the choice', K.state], ['posterior sampling', 'posterior sampling', '#CAA3E8'], ['bonus in the reward', 'bonus in the reward', K.pol]];
    body(el, `<div class="single"><div id="se-chart"></div>${legend([...A.map(([, label, color]) => ({ label, color })), { label: '2^N (dashed)', color: GREY }])}</div>`);
    const lg = Math.log10;
    fit($('#se-chart', el), 720, W => chart({ W, H: 380, L: 62, xr: [3, 25], yr: [0, 4], xticks: [4, 8, 12, 16, 20, 24], yticks: [0, 1, 2, 3, 4], yfmt: v => big(10 ** v), xlabel: 'rows N', ylabel: 'mean dives until the prize (log scale)',
      series: A.flatMap(([id, , color]) => ['mean', 'mean2'].map((m, b) => ({ pts: S[id].N.map((n, i) => [n, lg(S[id][m][i])]), color, points: true, width: b ? 1.4 : 2.4, opacity: b ? 0.6 : 1 }))).concat([{ pts: [[3, lg(8)], [13.2, lg(2 ** 13.2)]], color: GREY, dash: '6 5', width: 1.6 }]), aria: 'Dives needed against the number of rows' }));
  })();

  // ------------------------------------------------------------------ mean of N quantiles
  (function quantiles() {
    const el = $('#w-quant'), Q = D.roads.quant;
    body(el, `<div class="row">${slider('qu-n', 'number of quantiles N', 1, 40, 1, 4)}</div><div class="single"><div id="qu-chart"></div></div><p id="qu-text"></p>`);
    const make = W => { const n = +$('#qu-n', el).value; return chart({ W, H: 320, L: 46, xr: [0, 41], yr: [0, 5.5], xticks: [1, 10, 20, 30, 40], yticks: [0, 1, 2, 3, 4, 5], xlabel: 'number of quantiles N', ylabel: 'mean of the N quantiles', vlines: [{ x: n, color: '#F4D345' }],
      hlines: [{ y: 3.2, color: K.rew, }, { y: 3, color: GREY }], series: [{ pts: Q.map(r => [r[0], r[1]]), color: K.val, points: true, width: 1.2 }], aria: 'Mean of the quantiles of the bridge against their number' }); };
    const redraw = fit($('#qu-chart', el), 720, make);
    const text = () => { const n = +$('#qu-n', el).value, [, b, r] = Q[n - 1], low = Math.round((5 - b) / 9 * n); $('#qu-n-out', el).textContent = n; $('#qu-text', el).innerHTML = `With N = ${n}, ${low} of the ${n} quantile${n === 1 ? '' : 's'} ${low === 1 ? 'is' : 'are'} at −4 and the bridge looks like ${num(b)} (its exact mean, 3.2, is the gold line). The road looks like ${num(r)} (grey line). ${Math.abs(b - r) < 5e-4 ? 'The two tie.' : `The agent takes the ${b > r ? 'bridge, the better way' : 'road, the worse way'}.`}`; };
    $('#qu-n', el).addEventListener('input', () => { redraw(); text(); });
    text();
  })();

  // ------------------------------------------------------------------ Figure 7.3: encodings, computed live (same formulas as code/ch07a_examples.py)
  (function encode() {
    const el = $('#w-encode'), Z = [-2, -1, 0, 1, 2];
    body(el, `<div class="row">${slider('en-y', 'target y', -2, 2, 0.05, 0.3)}${slider('en-s', 'width σ of HL-Gauss', 0.1, 1.5, 0.05, 0.75)}</div><div id="en-bars"></div><p id="en-text"></p>`);
    const erf = x => { let s = x, t = x; if (Math.abs(x) > 5) return Math.sign(x); for (let n = 1; n < 120; n++) { t *= -x * x / n; s += t / (2 * n + 1); } return 2 / Math.sqrt(Math.PI) * s; };
    const near = y => { const p = [0, 0, 0, 0, 0]; let b = 0; Z.forEach((z, i) => { if (Math.abs(z - y) < Math.abs(Z[b] - y) - 1e-9) b = i; }); p[b] = 1; return p; };
    const two = y => { const l = Math.min(3, Math.floor(y + 2 + 1e-9)), f = y + 2 - l, p = [0, 0, 0, 0, 0]; p[l] = 1 - f; p[l + 1] = f; return p; };
    const hl = (y, s) => { const F = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5].map(e => erf((e - y) / (s * Math.SQRT2))), t = F[5] - F[0]; return Z.map((_, i) => (F[i + 1] - F[i]) / t); };
    const mean = p => p.reduce((a, q, i) => a + q * Z[i], 0);
    const draw = () => {
      const y = +$('#en-y', el).value, s = +$('#en-s', el).value;
      $('#en-y-out', el).textContent = num(y); $('#en-s-out', el).textContent = num(s);
      const P = [['nearest atom', near(y), K.bad], ['two-hot', two(y), K.val], ['HL-Gauss', hl(y, s), K.state]];
      const W = $('#en-bars', el).clientWidth || 760, small = W < 560, w = 240, n = small ? 1 : 3;
      const g = P.map(([label, p, color], k) => {
        const ox = small ? 20 : k * 260 + 10, oy = small ? k * 190 : 0, X = z => ox + (z + 2.5) / 5 * w;
        return `<text x="${ox + w / 2}" y="${oy + 16}" text-anchor="middle" style="fill:${WHITE};font-size:15px">${label}: mean ${num(mean(p), 3)}</text><line x1="${ox}" x2="${ox + w}" y1="${oy + 150}" y2="${oy + 150}" stroke="#666"/>` +
          p.map((q, i) => `<rect x="${X(Z[i]) - 18}" y="${oy + 150 - q * 105}" width="36" height="${q * 105}" fill="${color}" opacity="0.8"/><text x="${X(Z[i])}" y="${oy + 145 - q * 105}" text-anchor="middle" style="fill:${color};font-size:13px">${num(q)}</text><text x="${X(Z[i])}" y="${oy + 175}" text-anchor="middle" style="fill:${GREY};font-size:13px">${num(Z[i], 0)}</text>`).join('') +
          `<path d="M${X(y)} ${oy + 151} l-5 9 h10 z" fill="${K.hi}"/>`;
      }).join('');
      $('#en-bars', el).innerHTML = `<svg viewBox="0 0 ${n * 260 + 20} ${small ? 575 : 184}" style="width:100%;max-width:${small ? 300 : n * 260 + 20}px" role="img" aria-label="Three encodings of a number">${g}</svg>`;
      const err = mean(hl(y, s)) - y;
      let round = -y;                                       // the error that would be left with bins without end
      for (let z = -12; z <= 12; z++) round += z * (erf((z + 0.5 - y) / (s * Math.SQRT2)) - erf((z - 0.5 - y) / (s * Math.SQRT2))) / 2;
      $('#en-text', el).innerHTML = `The yellow mark is y = ${num(y)}. Error of the decoded mean: nearest atom ${num(mean(near(y)) - y, 3)}, two-hot 0 for every y in the range, HL-Gauss ${num(err, 3)}. ${Math.abs(err) < 0.02 ? 'Here the Gaussian encoding gives the target back almost exactly.' : Math.abs(round) > Math.abs(err - round) ? 'A Gaussian this narrow falls mostly into one bin and behaves like rounding.' : 'The Gaussian reaches past the last bin and is cut there, which pulls the mean inwards.'}`;
    };
    ['en-y', 'en-s'].forEach(id => $('#' + id, el).addEventListener('input', draw));
    window.addEventListener('resize', draw);
    draw();
  })();

  // ------------------------------------------------------------------ random network distillation
  (function rnd() {
    const el = $('#w-rnd'), Q = D.rnd, col = [GREY, K.adv, K.model, K.pol];
    body(el, `<div class="single"><div id="rn-chart"></div>${legend(Q.marks.map((m, i) => ({ label: m ? `after ${big(m)} training steps` : 'before training', color: col[i] })))}</div>`);
    fit($('#rn-chart', el), 720, W => chart({ W, H: 340, L: 48, xr: [0, 1], yr: [0, 1.2], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2], xfmt: v => num(v, 1), yfmt: v => num(v, 1), xlabel: 'state', ylabel: 'squared prediction error', vlines: [{ x: 0.4, color: '#F4D345', label: W < 500 ? 'visited up to here' : 'visited: all states left of this line' }],
      series: Q.marks.map((m, i) => ({ t: Q.x, y: Q.mean[i], color: col[i], width: 2.6 })), aria: 'Prediction error of the trained network along a line of states' }));
  })();
})();
