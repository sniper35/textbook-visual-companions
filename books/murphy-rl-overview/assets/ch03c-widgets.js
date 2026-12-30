/* Murphy RL overview, Chapter 3, Section 3.6: interactive figures. Measured curves come from ch03c-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH03C, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;   // on a phone the charts are drawn narrower, so that their text stays readable
  const pr = v => (v > 0 && v < 0.0005 ? '&lt; 0.001' : v < 1 && v > 0.9995 ? '&gt; 0.999' : v.toFixed(3));
  const num = (v, k) => v.toFixed(k).replace('-', '−');

  // ------------------------------------------------------------------ the lottery with any numbers
  (function lottery() {
    const el = $('#w-lottery');
    body(el, `<div class="row">
        <label for="wl-p">chance to win <input id="wl-p" type="range" min="0" max="1" step="0.01" value="0.1"><output id="wl-p-out"></output></label>
        <label for="wl-z">prize <input id="wl-z" type="range" min="0" max="10" step="0.5" value="5"><output id="wl-z-out"></output></label>
        <label for="wl-e">temperature η <input id="wl-e" type="range" min="0.2" max="10" step="0.1" value="1"><output id="wl-e-out"></output></label>
      </div><div class="split"><div class="scroll" id="wl-chart"></div><div class="readout" id="wl-out"></div></div>`);
    function draw() {
      const p = +$('#wl-p', el).value, z = +$('#wl-z', el).value, h = +$('#wl-e', el).value;
      $('#wl-p-out', el).textContent = p.toFixed(2); $('#wl-z-out', el).textContent = z.toFixed(1); $('#wl-e-out', el).textContent = h.toFixed(1);
      const m = Math.max(1, z), a = p * Math.exp((z - m) / h), b = (1 - p) * Math.exp(-m / h), w = Math.exp((1 - m) / h);   // scaled by exp(-m / h)
      const post = (a + b) / (a + b + w), dice = a / (a + b), q = 1 / (1 + Math.exp((1 - p * z) / h)), rew = t => t * p * z + 1 - t;
      const rows = [['posterior: ticket', post, '#fff'], ['posterior: win, if ticket', dice, K.bad], ['true chance to win', p, K.model], ['variational policy: ticket', q, K.pol]];
      let svg = '';
      rows.forEach(([n, v, c], i) => { const y = 30 + 62 * i; svg += `<text x="10" y="${y}" style="font-size:15px;fill:${c}">${n}</text><rect x="10" y="${y + 9}" width="${Math.max(0, 330 * v).toFixed(1)}" height="20" fill="${c}" fill-opacity="0.7"/><rect x="10" y="${y + 9}" width="330" height="20" fill="none" stroke="#444"/><text x="352" y="${y + 25}" style="font-size:15px;fill:${c}">${pr(v)}</text>`; });
      $('#wl-chart', el).innerHTML = `<svg viewBox="0 0 430 260" role="img" aria-label="Posterior and variational probabilities in the lottery">${svg}</svg>`;
      const better = Math.abs(p * z - 1) < 1e-9 ? 'either' : p * z > 1 ? 'ticket' : 'work', sure = p === 0 || p === 1;
      const text = sure ? 'Without chance there is nothing to be optimistic about: posterior and variational policy agree.'
        : z === 0 ? 'Winning and losing pay the same, so the posterior leaves the dice alone and both answers agree.'
          : `The posterior believes in a win more than it should, and gives the ticket ${post - q < 0.0005 ? 'hardly any more' : 'more'} probability than the variational policy does${post > 0.5 && better === 'work' ? '. Here it prefers the ticket although work is better' : ''}.`;
      $('#wl-out', el).innerHTML = `<dl><dt>Mean reward, ticket</dt><dd>${(p * z).toFixed(2)}</dd><dt>Mean reward, work</dt><dd>1.00</dd><dt>Better action</dt><dd>${better}</dd><dt>Real reward, posterior</dt><dd>${rew(post).toFixed(3)}</dd><dt>Real reward, variational</dt><dd>${rew(q).toFixed(3)}</dd></dl><p>${text}</p>`;
    }
    ['p', 'z', 'e'].forEach(k => { $(`#wl-${k}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ E step: temperature, KL and effective sample size
  (function estep() {
    const el = $('#w-estep'), M = D.mpo, top = Math.max(...M.q);
    body(el, `<div class="row"><label for="we-h">temperature η <input id="we-h" type="range" min="-4" max="6" step="0.05" value="-0.55"><output id="we-h-out"></output></label></div>
      <div class="split"><div class="scroll" id="we-chart"></div><div class="readout" id="we-out"></div></div>${legend([{ label: 'normalised weights of the 8 samples', color: K.off }, { label: 'weighted fit, density', color: K.pol }, { label: 'exact E step, density', color: '#fff' }])}`);
    const g = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI)), xs = Array.from({ length: 281 }, (_, i) => -3.5 + 0.025 * i);
    function draw() {
      const h = 2 ** +$('#we-h', el).value;
      $('#we-h-out', el).textContent = h < 1 ? h.toFixed(2) : h.toFixed(1);
      let w = M.q.map(q => Math.exp((q - top) / h)); const z = w.reduce((a, b) => a + b); w = w.map(v => v / z);
      const ess = 1 / w.reduce((a, v) => a + v * v, 0), kl = w.reduce((a, v) => a + (v > 0 ? v * Math.log(8 * v) : 0), 0);
      const mu = w.reduce((a, v, i) => a + v * M.a[i], 0), sd = Math.sqrt(w.reduce((a, v, i) => a + v * (M.a[i] - mu) ** 2, 0)), em = 2 / (1 + h), es = Math.sqrt(h / (1 + h));
      const series = M.a.map((a, i) => ({ pts: [[a, 0], [a, w[i]]], color: K.off, width: 6 }));
      series.push({ pts: xs.map(x => [x, g(x, em, es)]), color: '#fff', dash: '6 5' });
      if (sd > 0.01) series.push({ pts: xs.map(x => [x, g(x, mu, sd)]), color: K.pol });
      $('#we-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 330, L: 56, xr: [-3.5, 3.5], yr: [0, 1.6], xticks: [-3, -2, -1, 0, 1, 2, 3], yticks: [0, 0.5, 1, 1.5], xfmt: v => String(v).replace('-', '−'), xlabel: 'action', ylabel: 'weight, or density', series, aria: 'Weights and fitted policy' });
      const text = ess < 1.5 ? 'One sample has nearly all the weight. The fit is that sample, and its variance says nothing about the true q.' : ess > 7.9 ? 'All samples count about equally. The E step is very small, and what moves the fit is the noise of eight samples.' : 'Several samples share the weight.';
      $('#we-out', el).innerHTML = `<div class="big">${ess.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">of 8 effective samples</span></div><dl><dt>KL from equal weights</dt><dd>${kl.toFixed(3)}</dd><dt>Fit: mean, sd</dt><dd>${num(mu, 2)}, ${sd < 0.005 ? '&lt; 0.01' : sd.toFixed(2)}</dd><dt>Exact at this η: mean, sd</dt><dd>${em.toFixed(2)}, ${es.toFixed(2)}</dd></dl><p>${text}${sd <= 0.01 ? ' Its density is too narrow to draw.' : g(mu, mu, sd) > 1.6 || g(em, em, es) > 1.6 ? ' A density is cut at the top of the frame.' : ''}</p>`;
    }
    $('#we-h', el).oninput = draw;
    draw();
  })();

  // ------------------------------------------------------------------ the grid at any temperature
  (function grid() {
    const el = $('#w-grid'), G = D.grid, S = G.sol, ROWS = ['...+', '.#.-', '....'], DIR = [[0, -1], [0, 1], [-1, 0], [1, 0]];
    body(el, `<div class="row">
        <label for="wg-a">temperature α <input id="wg-a" type="range" min="0" max="${S.length - 1}" step="1" value="${S.findIndex(q => q.alpha === 0.07)}"><output id="wg-a-out"></output></label>
        <label for="wg-f">bonus <select id="wg-f"><option value="ent">entropy</option><option value="kl">minus KL to uniform</option></select></label>
      </div><div class="split"><div class="scroll" id="wg-map"></div><div class="readout" id="wg-out"></div></div>`);
    function draw() {
      const q = S[+$('#wg-a', el).value], form = $('#wg-f', el).value, r = q[form], c = 104;
      $('#wg-a-out', el).textContent = q.alpha;
      let svg = '';
      ROWS.forEach((row, y) => [...row].forEach((ch, x) => {
        const X = 4 + x * c, Y = 4 + y * c, cx = X + c / 2, cy = Y + c / 2 + 8;
        if (ch === '#') { svg += `<rect x="${X}" y="${Y}" width="${c - 4}" height="${c - 4}" fill="#444"/>`; return; }
        svg += `<rect x="${X}" y="${Y}" width="${c - 4}" height="${c - 4}" fill="none" stroke="#444"/>`;
        if (ch !== '.') { svg += `<text x="${cx}" y="${cy}" text-anchor="middle" style="font-size:20px;fill:${ch === '+' ? K.rew : K.bad}">${ch === '+' ? '+1' : '−1'}</text>`; return; }
        const i = G.cells.findIndex(v => v[0] === y && v[1] === x);
        svg += `<text x="${cx}" y="${Y + 17}" text-anchor="middle" style="font-size:14px;fill:${K.val}">${num(Math.abs(r.V[i]) < 0.005 ? 0 : r.V[i], 2)}</text>`;
        DIR.forEach(([dx, dy], a) => { const l = r.pi[i][a] * 32; if (l > 1) svg += `<line x1="${cx}" y1="${cy}" x2="${(cx + dx * l).toFixed(1)}" y2="${(cy + dy * l).toFixed(1)}" stroke="${K.pol}" stroke-width="5" stroke-linecap="round"/>`; });
        svg += `<circle cx="${cx}" cy="${cy}" r="3.5" fill="#fff"/>`;
      }));
      $('#wg-map', el).innerHTML = `<svg viewBox="0 0 420 316" role="img" aria-label="Soft-optimal policy on the grid">${svg}</svg>`;
      const text = r.over < 0.5 ? 'Most episodes are still running after 50 moves: the agent stays alive to collect entropy.' : r.ent < 0.02 ? 'Practically greedy.' : r.ent > 0.98 ? 'Close to uniform in every cell.' : 'Between greedy and uniform.';
      $('#wg-out', el).innerHTML = `<dl><dt>Mean reward from the lower left</dt><dd>${num(r.ret, 3)}</dd><dt>Over within 50 moves</dt><dd>${(100 * r.over).toFixed(1)}%</dd><dt>Entropy / log 4, mean over cells</dt><dd>${r.ent.toFixed(3)}</dd></dl><p>${text} The bars show the probability of each move, the green numbers the soft value.</p>`;
    }
    $('#wg-a', el).oninput = draw; $('#wg-f', el).onchange = draw;
    draw();
  })();

  // ------------------------------------------------------------------ measured: one critic against two
  (function sac() {
    const el = $('#w-sac'), S = D.sac;
    body(el, `<div class="row"><label for="ws-m">show <select id="ws-m"><option value="bias">error of the critics</option><option value="gap">loss of the policy</option></select></label>
        <label for="ws-t">after step <input id="ws-t" type="range" min="2" max="${S.marks.length - 1}" step="1" value="3"><output id="ws-t-out"></output></label></div>
      <div class="split"><div class="scroll" id="ws-chart"></div><div class="readout" id="ws-out"></div></div>${legend([{ label: 'two critics', color: K.val }, { label: 'one critic', color: K.bad }])}`);
    function draw() {
      const key = $('#ws-m', el).value, i = +$('#ws-t', el).value, e = key === 'gap' ? 'gse' : 'bse', bias = key === 'bias';
      $('#ws-t-out', el).textContent = S.marks[i];
      const series = [];
      [['2', K.val], ['1', K.bad]].forEach(([n, c]) => {
        const r = S.runs[n], pts = S.marks.map((m, j) => [m, r[key][j], r[e][j]]).filter(q => q[0] >= 500);
        series.push({ pts: pts.map(q => [q[0], q[1]]), color: c, points: true });
        pts.forEach(q => series.push({ pts: [[q[0], q[1] - q[2]], [q[0], q[1] + q[2]]], color: c, width: 1.4 }));
      });
      $('#ws-chart', el).innerHTML = chart({ W: narrow ? 440 : 660, H: 340, L: 66, xr: [400, 4100], yr: bias ? [-0.1, 0.6] : [0, 0.4], xticks: [500, 1000, 2000, 3000, 4000], yticks: bias ? [0, 0.2, 0.4, 0.6] : [0, 0.1, 0.2, 0.3, 0.4], xlabel: 'environment steps', ylabel: bias ? 'critic minus truth' : 'V* − V of the policy',
        series, hlines: bias ? [{ y: 0, color: '#aaa' }] : [{ y: S.best, color: '#fff', label: 'best squashed Gaussian', left: true }], vlines: [{ x: S.marks[i], color: K.hi }], aria: 'Training curves with one and two critics' });
      const left = ['2', '1'].map(n => `${S.runs[n][key][0].toFixed(2)} and ${S.runs[n][key][1].toFixed(2)} with ${n === '2' ? 'two critics' : 'one critic'}`).join(', ');
      const f = n => `${num(S.runs[n][key][i], 3)} ± ${S.runs[n][e][i].toFixed(3)}`;
      $('#ws-out', el).innerHTML = `<dl><dt>Two critics</dt><dd>${f('2')}</dd><dt>One critic</dt><dd>${f('1')}</dd></dl><p>${bias ? 'Mean critic minus exact soft Q-value of the current policy, averaged over 101 states and the policy’s actions.' : 'Soft value lost against V*, averaged over 101 states.'} Mean ± standard error over 20 seeds. Steps 0 and 250 are left out, since they lie far above the axis: ${left}.</p>`;
    }
    $('#ws-m', el).onchange = draw; $('#ws-t', el).oninput = draw;
    draw();
  })();
})();
