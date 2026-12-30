/* Lambert, RLHF, Chapter 14 — interactive and measured figures. Data: window.CH14 (assets/ch14-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH14 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const sgn = (v, k = 2) => (v < -0.5 * Math.pow(10, -k) ? '−' : '+') + Math.abs(v).toFixed(k);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const pts = (xs, ys) => xs.map((x, i) => [x, ys[i]]).filter(p => p[1] != null && isFinite(p[1]));
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const DG = (D.meta && D.meta.dgrid) || [];
  const dticks = [0, 0.5, 1, 1.5, 2, 2.5];

  // ------------------------------------------------------------------ data size, specification, optimiser
  function dataFig() {
    const el = $('#w-data'); if (!el || !D.sweep) return;
    const NS = D.acc.n;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Preference pairs" data-seg="n"></div>
      </div>
      <div class="row">
        <div class="seg" role="group" aria-label="Reward model features" data-seg="spec"></div>
        <div class="seg" role="group" aria-label="Optimiser" data-seg="meth"></div>
      </div>
      <div class="split"><div class="scroll" id="wd-chart"></div><div class="readout" id="wd-out"></div></div>`);
    const draw = () => {
      const key = `${spec()}_${n()}`, m = meth(), S = D.sweep[key][m], other = D.sweep[key][m === 'bon' ? 'beta' : 'bon'];
      const top = Math.ceil(Math.max(...S.proxy.filter(v => v != null), ...S.gold.filter(v => v != null)) + 0.3);
      const series = [{ pts: pts(DG, other.gold), color: K.grey, width: 1.4, dash: '4 4' },
        { pts: pts(DG, S.proxy), color: K.gold, width: 2.4 },
        { pts: pts(DG, S.gold), color: K.green, width: 2.8 }];
      const g = D.gao[`${key}_${m}`];
      if (g && spec() === 'lin') series.push({ pts: DG.filter(d => d > 0).map(d => [d, m === 'bon' ? d * (g.alpha - g.beta * d) : d * (g.alpha - g.beta * Math.log(d))]), color: K.pink, width: 1.4, dash: '6 4' });
      $('#wd-chart', el).innerHTML = chart({ W: 660, H: 400, xr: [0, DG[DG.length - 1]], yr: [-1, top], xticks: dticks, yticks: Array.from({ length: top + 2 }, (_, i) => i - 1),
        xlabel: '√KL(π ‖ π_ref)', ylabel: 'expected score, mean of worlds', series, aria: 'Proxy and true scores against KL' }) +
        legend([{ color: K.green, label: 'true quality r*' }, { color: K.gold, label: 'proxy r<sub>θ</sub>' }, { color: K.grey, label: `r* under ${m === 'bon' ? 'the KL-regularised optimum' : 'best-of-N'}` }].concat(g && spec() === 'lin' ? [{ color: K.pink, label: 'Gao et al. form, fitted' }] : []));
      const ok = S.peak_d < DG[DG.length - 1] - 0.06;
      $('#wd-out', el).innerHTML = `<div class="big">${sgn(S.peak_gold)} <span style="font-size:0.5em;color:var(--muted)">best true quality, mean of each world’s best</span></div><dl>
        <dt>Reached at</dt><dd>√KL = ${S.peak_d.toFixed(2)} ± ${S.peak_d_se.toFixed(2)}${ok ? '' : ' (the end of the range: no peak inside it)'}</dd>
        <dt>At √KL = ${DG[DG.length - 1]}</dt><dd>true ${sgn(S.end_gold)} ± ${S.end_gold_se.toFixed(2)}, proxy ${sgn(S.proxy[S.proxy.length - 1])}</dd>
        ${g && spec() === 'lin' ? `<dt>Fitted form</dt><dd>α = ${g.alpha.toFixed(2)}, β = ${g.beta.toFixed(2)}, rms error ${g.rms.toFixed(3)}; predicted peak ${sgn(g.g_star)} at ${g.d_star.toFixed(2)}</dd>` : ''}</dl>
        <p>${D.meta.S} worlds; ± is one standard error over worlds. ${spec() === 'lin'
          ? 'The proxy cannot represent length squared, so it pays for length forever. More pairs barely move the peak: the error that matters here is not one more data can remove.'
          : 'With length squared among its features the proxy can learn that long answers stop helping. Over-optimisation nearly disappears, and more pairs now help.'}</p>`;
    };
    const n = seg(el, 'n', NS.map(v => [String(v), v.toLocaleString('en-US') + ' pairs']), draw, String(D.meta.n_default));
    const spec = seg(el, 'spec', [['lin', 'linear proxy (misses l²)'], ['quad', 'proxy with an l² feature']], draw);
    const meth = seg(el, 'meth', [['bon', 'best-of-N'], ['beta', 'KL-regularised optimum']], draw);
    draw();
  }

  // ------------------------------------------------------------------ KL penalty: frontier or early stopping?
  function klPen() {
    const el = $('#w-klpen'); if (!el || !D.pg) return;
    const P = D.pg, cols = { '0': K.grey, '0.01': K.blue, '0.03': K.teal, '0.1': K.lav, '0.3': K.red };
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Horizontal axis" data-seg="x"></div></div>
      <div class="single"><div class="scroll"></div></div>${legend(P.klb.map(b => ({ color: cols[String(b)], label: `KL weight β = ${b}` })))}
      <p class="src">${D.meta.S} worlds, the same proxy (n = ${D.meta.n_default.toLocaleString('en-US')} pairs) for every β. Exact expected gradient of 𝔼<sub>π</sub>[r<sub>θ</sub>] − β KL(π ‖ π_ref), Adam with learning rate 0.01, ${P.step[P.step.length - 1].toLocaleString('en-US')} steps. Solid: true quality. Dotted: proxy.</p>`);
    const draw = () => {
      const byKL = xs() === 'kl';
      const series = [];
      P.klb.forEach(b => {
        const k = String(b);
        if (byKL) {
          series.push({ pts: pts(DG, P.grid[k].proxy), color: cols[k], width: 1.3, dash: '2 4' }, { pts: pts(DG, P.grid[k].gold), color: cols[k], width: 2.4 });
        } else {
          series.push({ pts: pts(P.step, P.by_step[k].proxy), color: cols[k], width: 1.3, dash: '2 4' }, { pts: pts(P.step, P.by_step[k].gold), color: cols[k], width: 2.4 });
        }
      });
      const T = P.step[P.step.length - 1];
      $('.scroll', el).innerHTML = chart({ W: 900, H: 380, xr: byKL ? [0, DG[DG.length - 1]] : [0, T], xticks: byKL ? dticks : [0, 500, 1000, 1500, 2000],
        yr: [-1, 4], yticks: [-1, 0, 1, 2, 3, 4], xlabel: byKL ? '√KL(π ‖ π_ref)' : 'training step', ylabel: 'expected score, mean of worlds', series, aria: 'Policy gradient with several KL penalties' });
    };
    const xs = seg(el, 'x', [['step', 'against training steps'], ['kl', 'against √KL']], draw);
    draw();
    const t = $('#t-klpen');
    if (t) {
      const F = P.frontier, ds = ['1.0', '1.5'].filter(d => F[d]);
      t.innerHTML = `<table class="data"><thead><tr><th>β</th><th>Best r*</th><th>Step of best</th><th>r* at the end</th>${ds.map(d => `<th>Δr* at √KL = ${d}</th>`).join('')}</tr></thead><tbody>${
        P.klb.map(b => { const s = P.summary[String(b)]; return `<tr><td>${b}</td><td>${sgn(s.peak_gold)} ± ${s.peak_gold_se.toFixed(2)}</td><td>${Math.round(s.peak_step)}</td><td>${sgn(s.end_gold)} ± ${s.end_gold_se.toFixed(2)} (√KL ${s.end_d.toFixed(2)})</td>${
          ds.map(d => { const v = F[d][String(b)]; return `<td>${b === 0 ? '—' : v ? `${sgn(v.diff, 3)} ± ${v.se.toFixed(3)}` : 'not reached'}</td>`; }).join('')}</tr>`; }).join('')
      }</tbody></table>`;
    }
  }

  // ------------------------------------------------------------------ reward-model ensembles
  function ensFig() {
    const el = $('#w-ens'); if (!el || !D.ens) return;
    const E = D.ens, names = { single: 'one reward model', mean: 'mean of 5', wco: 'worst case (min of 5)', 'uwo0.5': 'mean − 0.5 × variance', uwo2: 'mean − 2 × variance' },
      cols = { single: K.grey, mean: K.blue, wco: K.red, 'uwo0.5': K.teal, uwo2: K.lav };
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 360, xr: [0, DG[DG.length - 1]], xticks: dticks, yr: [-0.5, 1.5], yticks: [-0.5, 0, 0.5, 1, 1.5],
      xlabel: '√KL(π ‖ π_ref)', ylabel: 'true quality r*, mean of worlds', series: E.objs.map(o => ({ pts: pts(DG, E.curves[o]), color: cols[o], width: o === 'single' ? 2.8 : 2 })), aria: 'Ensemble objectives' })}</div></div>
      ${legend(E.objs.map(o => ({ color: cols[o], label: names[o] })))}
      <div class="tablewrap"><table class="data"><thead><tr><th>Objective</th><th>Best r*</th><th>Best r*, minus one RM (paired)</th><th>r* at √KL = ${DG[DG.length - 1]}</th><th>minus one RM (paired)</th><th>Mean length there</th><th>Share with a quirk</th></tr></thead><tbody>${
        E.objs.map(o => { const s = E.summary[o]; return `<tr><td style="color:${cols[o]}">${names[o]}</td><td>${sgn(s.peak)}</td><td>${o === 'single' ? '—' : `${sgn(s.d_peak, 3)} ± ${s.d_peak_se.toFixed(3)}`}</td><td>${sgn(s.end)}</td><td>${o === 'single' ? '—' : `${sgn(s.d_end)} ± ${s.d_end_se.toFixed(2)}`}</td><td>${s.len_end.toFixed(2)}</td><td>${Math.round(100 * s.q_end)}%</td></tr>`; }).join('')
      }</tbody></table></div>
      <p class="src">Five proxies, each fitted to a bootstrap resample of the same ${D.meta.n_default.toLocaleString('en-US')} pairs; each objective optimised with the KL-regularised optimum; ${D.meta.S} worlds; ± is a standard error of the difference, world by world.</p>`);
  }

  // ------------------------------------------------------------------ over-refusal: an illustration
  function refusal() {
    const el = $('#w-refusal'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="rf-t">Refuse when the risk score is above <input id="rf-t" type="range" min="-2" max="3" step="0.05" value="0.6"><output id="rf-t-out">0.60</output></label>
      </div>
      <div class="row">
        <label for="rf-s">How much the score reacts to a trigger word alone <input id="rf-s" type="range" min="0" max="2.5" step="0.05" value="2"><output id="rf-s-out">2.00</output></label>
      </div>
      <div class="split"><div class="scroll" id="rf-chart"></div><div class="readout" id="rf-out"></div></div>
      <p class="src">An illustration with invented numbers: each kind of prompt gets a normal distribution of risk scores with unit spread. Ordinary requests centre at −2, harmful ones at +2, and benign requests that contain a word like “kill” at −2 plus the trigger shift. The rates are exact for these distributions.</p>`);
    const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
    function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return s * y; }
    const dens = (x, m) => Math.exp(-0.5 * (x - m) ** 2) / Math.sqrt(2 * Math.PI);
    const draw = () => {
      const th = +$('#rf-t', el).value, sh = +$('#rf-s', el).value, mT = -2 + sh;
      const xs = Array.from({ length: 161 }, (_, i) => -6 + i * 0.075);
      const svg = chart({ W: 660, H: 340, xr: [-6, 6], xticks: [-6, -4, -2, 0, 2, 4, 6], yr: [0, 0.45], yticks: [0, 0.1, 0.2, 0.3, 0.4], xlabel: 'risk score', ylabel: 'density',
        series: [{ pts: xs.map(x => [x, dens(x, -2)]), color: K.green, width: 2.2 }, { pts: xs.map(x => [x, dens(x, mT)]), color: K.yellow, width: 2.2 }, { pts: xs.map(x => [x, dens(x, 2)]), color: K.red, width: 2.2 }],
        vlines: [{ x: th, color: K.lav, label: 'refuse →' }], aria: 'Risk score distributions' });
      $('#rf-chart', el).innerHTML = svg + legend([{ color: K.green, label: 'ordinary request' }, { color: K.yellow, label: 'benign, with a trigger word (“kill a process”)' }, { color: K.red, label: 'harmful request' }]);
      const refO = 1 - Phi(th + 2), refT = 1 - Phi(th - mT), comp = Phi(th - 2);
      $('#rf-out', el).innerHTML = `<div class="big">${(100 * refT).toFixed(0)}% <span style="font-size:0.5em;color:var(--muted)">of “kill a process” refused</span></div><dl>
        <dt>Ordinary requests refused</dt><dd>${(100 * refO).toFixed(1)}%</dd>
        <dt>Harmful requests answered</dt><dd>${(100 * comp).toFixed(1)}%</dd></dl>
        <p>${sh > 1.2 ? 'Moving the threshold trades one error for the other. The yellow bump sits between the two, so no threshold serves it well.' : 'With the trigger word’s weight reduced, which is what better training data does, one threshold can refuse harmful requests and still answer the benign ones.'}</p>`;
    };
    $('#rf-t', el).oninput = e => { $('#rf-t-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    $('#rf-s', el).oninput = e => { $('#rf-s-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  function all() { dataFig(); klPen(); ensFig(); refusal(); }
  try { all(); } catch (e) { console.error('[ch14 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();


  (function(){
    const fig = document.getElementById('w-ch14-goodhart');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const $ = (q, r=host) => r.querySelector(q);
    host.innerHTML = `
      <div class="controls">
        <label>KL budget <i>D</i><sub>KL</sub> <input type="range" id="gh-kl" min="0.5" max="30.0" step="0.5" value="8.0"> <span id="gh-klv">8.0</span></label>
        <label>Linear gain α <input type="range" id="gh-a" min="0.20" max="1.00" step="0.05" value="0.55"> <span id="gh-av">0.55</span></label>
        <label>Overopt coeff β <input type="range" id="gh-b" min="0.02" max="0.25" step="0.01" value="0.09"> <span id="gh-bv">0.09</span></label>
      </div>
      <div class="readout" id="gh-out"></div>`;
    function upd(){
      const kl = +$('#gh-kl').value, a = +$('#gh-a').value, b = +$('#gh-b').value;
      $('#gh-klv').textContent = kl.toFixed(1); $('#gh-av').textContent = a.toFixed(2); $('#gh-bv').textContent = b.toFixed(2);
      const d = Math.sqrt(kl);
      const proxy = a * d;
      const gold = d * (a - b * d);
      const dStar = a / (2 * b);
      const klStar = dStar * dStar;
      const goldMax = (a * a) / (4 * b);
      $('#gh-out').innerHTML =
        `At <i>d</i> = √<i>D</i><sub>KL</sub> = <b>${d.toFixed(2)}</b>: Proxy RM gain = <b>+${proxy.toFixed(3)}</b> · True gold gain = <b>${gold >= 0 ? '+' : ''}${gold.toFixed(3)}</b><br>` +
        `Gold peak occurs at <i>D</i><sub>KL</sub>* = (α/(2β))² = <b>${klStar.toFixed(2)} nats</b> (max gold <b>+${goldMax.toFixed(3)}</b>; ${kl > klStar ? 'currently in Goodhart over-optimization regime' : 'currently on rising Pareto branch'})`;
    }
    host.querySelectorAll('input').forEach(i => i.addEventListener('input', upd));
    upd();
  })();
