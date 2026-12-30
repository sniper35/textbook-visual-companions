/* Lambert, RLHF, Chapter 8 — interactive figures and measured charts. Data: window.CH08 (assets/ch08-data.js,
 * written by checks/ch08_build_data.py from data/ch08-toy.json and data/ch08-box-results.json). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH08 || {};
  const T = D.toy || {}, BX = D.box || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', white: '#e8e8e8' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 30, L: 58 } : null);
  const f = (v, d = 2) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const fs = (v, d = 2) => (v > 0.5 * Math.pow(10, -d) ? '+' : '') + f(v, d);
  const sig = z => 1 / (1 + Math.exp(-z));
  const nlsig = z => (z > -30 ? Math.log1p(Math.exp(-z)) : -z);
  const range = (a, b, n) => Array.from({ length: n + 1 }, (_, i) => a + (b - a) * i / n);
  const niceStep = span => { const p = Math.pow(10, Math.floor(Math.log10(span / 4))), m = span / 4 / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; };
  // A row of .bars with two thin bars (two distributions over the same completion), widths in percent.
  const twoBars = (label, w1, c1, w2, c2, text) => `<div class="b" style="grid-template-columns:5.5em 1fr 8em"><span>${label}</span>` +
    `<span style="height:auto;padding:2px 0"><i style="width:${w1.toFixed(1)}%;height:7px;background:${c1}"></i><i style="width:${w2.toFixed(1)}%;height:7px;background:${c2};margin-top:3px"></i></span><span>${text}</span></div>`;
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ the loss and its gradient weight (8.1.1)
  function lossWidget() {
    const el = $('#w-loss'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="wl-c">chosen shift <input id="wl-c" type="range" min="-10" max="10" step="0.1" value="0.5"><output id="wl-c-o"></output></label>
        <label for="wl-r">rejected shift <input id="wl-r" type="range" min="-10" max="10" step="0.1" value="-1"><output id="wl-r-o"></output></label>
        <label for="wl-b">β <input id="wl-b" type="range" min="-2" max="0" step="0.05" value="-1"><output id="wl-b-o"></output></label>
      </div>
      <div class="split"><div class="scroll" id="wl-chart"></div><div class="readout" id="wl-out"></div></div>`);
    const draw = () => {
      const c = +$('#wl-c', el).value, r = +$('#wl-r', el).value, beta = Math.pow(10, +$('#wl-b', el).value), z = beta * (c - r);
      $('#wl-c-o', el).textContent = fs(c, 1); $('#wl-r-o', el).textContent = fs(r, 1); $('#wl-b-o', el).textContent = beta.toPrecision(2);
      const zs = range(-6, 6, 120);
      const zc = Math.max(-6, Math.min(6, z));
      $('#wl-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-6, 6], yr: [0, 3], xticks: [-6, -4, -2, 0, 2, 4, 6], yticks: [0, 0.5, 1, 1.5, 2, 2.5, 3],
        xlabel: 'z = β × (chosen shift − rejected shift)', ylabel: 'loss, weight',
        series: [{ pts: zs.map(v => [v, nlsig(v)]), color: K.white, width: 2.4 }, { pts: zs.map(v => [v, sig(-v)]), color: K.orange, width: 2.2, dash: '6 4' },
          { pts: [[zc, nlsig(zc)]], color: K.yellow, points: true, width: 0 }, { pts: [[zc, sig(-zc)]], color: K.orange, points: true, width: 0 }],
        hlines: [{ y: Math.log(2), label: 'log 2', color: '#777', left: true }], vlines: [{ x: zc, label: 'this pair', color: K.yellow }], aria: 'DPO loss and gradient weight against z' }) +
        legend([{ color: K.white, label: 'loss −log σ(z)' }, { color: K.orange, label: 'gradient weight w = σ(−z)' }]);
      $('#wl-out', el).innerHTML = `<div class="big">${nlsig(z).toFixed(4)} <span style="font-size:0.5em;color:var(--muted)">loss for this pair</span></div><dl>
        <dt>Implicit rewards</dt><dd><span class="c-n">${fs(beta * c, 3)}</span> chosen, <span class="c-bad">${fs(beta * r, 3)}</span> rejected</dd>
        <dt>Margin</dt><dd>${fs(beta * (c - r), 3)} (counted as ${beta * (c - r) > 0 ? 'correct' : 'wrong'} in “accuracy”)</dd>
        <dt>Weight w (eq. 96)</dt><dd>${sig(-z).toFixed(4)}</dd>
        <dt>Push on log π(y<sub>c</sub>)</dt><dd>+β w = ${(beta * sig(-z)).toFixed(4)} per unit of learning rate</dd>
        <dt>Push on log π(y<sub>r</sub>)</dt><dd>−β w = ${f(-beta * sig(-z), 4)}</dd></dl>
        <p>${z < 0 ? 'The policy has moved the wrong way relative to the reference, so the weight is above ½ and this pair gets a large share of the update.'
          : z > 3 ? 'This pair is already well separated. Its weight is small but never zero: DPO keeps widening every margin, a little.'
          : 'Move both shifts down together: the loss does not change. Only the difference of the shifts enters the loss.'}</p>`;
    };
    ['#wl-c', '#wl-r', '#wl-b'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ the optimal policy against β (8.1.2.1)
  const REF = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05], R = [0.2, 1.0, -0.5, 1.6, 0.4, 2.2];
  function betaWidget() {
    const el = $('#w-beta'); if (!el) return;
    body(el, `
      <div class="row"><label for="wb-b">β <input id="wb-b" type="range" min="-1.3" max="1.3" step="0.02" value="0"><output id="wb-b-o"></output></label></div>
      <div class="split"><div id="wb-bars"></div><div class="readout" id="wb-out"></div></div>`);
    const draw = () => {
      const beta = Math.pow(10, +$('#wb-b', el).value);
      $('#wb-b-o', el).textContent = beta < 1 ? beta.toFixed(2) : beta.toFixed(1);
      const lw = REF.map((p, i) => Math.log(p) + R[i] / beta), m = Math.max(...lw), w = lw.map(v => Math.exp(v - m)), s = w.reduce((a, b) => a + b, 0), ps = w.map(v => v / s);
      const logZ = m + Math.log(s), kl = ps.reduce((a, p, i) => a + (p > 0 ? p * Math.log(p / REF[i]) : 0), 0), er = ps.reduce((a, p, i) => a + p * R[i], 0);
      const eref = REF.reduce((a, p, i) => a + p * R[i], 0);
      $('#wb-bars', el).innerHTML = `<div class="bars">${REF.map((p, i) => twoBars(`y<sub>${i + 1}</sub> · r ${f(R[i], 1)}`, 100 * p, K.teal, 100 * ps[i], K.blue, `${p.toFixed(2)} → ${ps[i].toFixed(3)}`)).join('')}</div>` +
        legend([{ color: K.teal, label: 'π_ref' }, { color: K.blue, label: 'π* at this β' }]);
      $('#wb-out', el).innerHTML = `<div class="big">${(beta * logZ).toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">best objective, β log Z</span></div><dl>
        <dt>Expected reward under π*</dt><dd>${er.toFixed(3)} (π_ref: ${eref.toFixed(3)}, best single answer: 2.2)</dd>
        <dt>KL(π* ‖ π_ref)</dt><dd>${kl.toFixed(3)} nats</dd>
        <dt>Check</dt><dd>E[r] − β KL = ${(er - beta * kl).toFixed(3)}</dd></dl>
        <p>${beta < 0.2 ? 'Small β: the KL penalty is cheap and π* piles onto the highest-reward completion.' : beta > 5 ? 'Large β: moving away from the reference is expensive and π* stays close to π_ref.' : 'In between, π* tilts the reference toward reward without abandoning any completion.'} β is the one knob, and DPO fixes it for the whole run (Section 8.3).</p>`;
    };
    $('#wb-b', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ DPO on sampled pairs recovers pi* (toy B)
  function recoverWidget() {
    const el = $('#w-recover'), B = T.recover; if (!el || !B) return;
    const ex = T.example, final = B.traj[B.traj.length - 1];
    const lg = v => Math.log10(v);
    const pts = B.sizes.map(n => [lg(n), lg(B.kl[n].mean)]), lo = B.sizes.map(n => [lg(n), lg(Math.max(1e-4, B.kl[n].mean - B.kl[n].se))]), hi = B.sizes.map(n => [lg(n), lg(B.kl[n].mean + B.kl[n].se)]);
    const med = B.sizes.map(n => [lg(n), lg(B.kl[n].median)]);
    const p10 = v => '10' + String(v).replace('-', '⁻').replace('1', '¹').replace('2', '²').replace('3', '³').replace('0', '⁰');
    body(el, `<div class="split"><div class="scroll">${chart({ W: 620, H: 360, xr: [1.3, 3.7], yr: [-3.5, 0.5], xticks: [lg(30), 2, lg(300), 3, lg(3000)], xfmt: v => String(Math.round(Math.pow(10, v))),
      yticks: [-3, -2, -1, 0], yfmt: v => (v === 0 ? '1' : p10(v)), xlabel: 'labelled pairs (log scale)', ylabel: 'KL(π* ‖ π_DPO), log scale',
      series: [{ pts, color: K.blue, width: 2.4, points: true }, { pts: med, color: K.blue, width: 1.2, dash: '4 4' }, { pts: lo, color: K.blue, width: 0.8, opacity: 0.5 }, { pts: hi, color: K.blue, width: 0.8, opacity: 0.5 }],
      aria: 'KL from the optimum against the number of preference pairs' })}${legend([{ color: K.blue, label: `mean over ${B.seeds} seeds (thin lines: ± s.e.)` }, { color: K.blue, label: 'median (dashed)' }])}</div>
      <div><div class="bars">${ex.pistar.map((p, i) => twoBars(`y<sub>${i + 1}</sub>`, 250 * p, K.blue, 250 * final[i], K.yellow, `${p.toFixed(3)} · ${final[i].toFixed(3)}`)).join('')}</div>
      ${legend([{ color: K.blue, label: 'π* (eq. 110)' }, { color: K.yellow, label: 'DPO fitted on 1,000 pairs' }])}</div></div>
      <p class="src">Six completions, π_ref and r as in Scene 2, β = 1. Pairs drawn uniformly, each labelled by Bradley-Terry on r; DPO fitted by full-batch gradient descent on a table of log-probabilities. ${B.seeds} seeds per size. <code>checks/ch08_toy.py</code>, part B.</p>`);
  }

  // ------------------------------------------------------------------ the variant losses (8.2)
  function variantsWidget() {
    const el = $('#w-variants'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="wv-b">β <input id="wv-b" type="range" min="-2" max="0" step="0.05" value="-1"><output id="wv-b-o"></output></label>
        <label for="wv-e">cDPO ε <input id="wv-e" type="range" min="0.01" max="0.4" step="0.01" value="0.1"><output id="wv-e-o"></output></label>
        <div class="seg" role="group" aria-label="What to plot" data-seg="what"></div>
      </div>
      <div class="split"><div class="scroll" id="wv-chart"></div><div class="readout" id="wv-out"></div></div>`);
    const what = seg(el, 'what', [['loss', 'Loss'], ['grad', 'Push on the margin']], () => draw());
    function draw() {
      const beta = Math.pow(10, +$('#wv-b', el).value), eps = +$('#wv-e', el).value;
      $('#wv-b-o', el).textContent = beta.toPrecision(2); $('#wv-e-o', el).textContent = eps.toFixed(2);
      const H = Math.max(40, 2.4 / beta), hs = range(-H / 4, H, 240), target = 1 / (2 * beta), hstar = Math.log((1 - eps) / eps) / beta;
      const L = {
        dpo: h => nlsig(beta * h), cdpo: h => (1 - eps) * nlsig(beta * h) + eps * nlsig(-beta * h), ipo: h => (h - target) ** 2,
      };
      const G = { dpo: h => beta * sig(-beta * h), cdpo: h => beta * ((1 - eps) * sig(-beta * h) - eps * sig(beta * h)), ipo: h => -2 * (h - target) };
      const g = what() === 'grad';
      const ipoScale = g ? beta / 2 : beta * beta;                 // drawn on a comparable scale; see the readout
      const S = [{ k: 'dpo', c: K.blue, lab: 'DPO' }, { k: 'cdpo', c: K.teal, lab: `cDPO, ε = ${eps.toFixed(2)}` }, { k: 'ipo', c: K.lav, lab: 'IPO (scaled)' }];
      const fn = (k, h) => (g ? G[k](h) : L[k](h)) * (k === 'ipo' ? ipoScale : 1);
      const ys = S.flatMap(s => hs.map(h => fn(s.k, h))), ymax = g ? beta * 1.05 : 1.6, ymin = g ? -beta * 0.6 : 0;
      const yt = g ? [-beta / 2, 0, beta / 2, beta].map(v => +v.toPrecision(2)) : [0, 0.4, 0.8, 1.2, 1.6];
      void ys;
      $('#wv-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-H / 4, H], yr: [ymin, ymax], xticks: [0, H / 4, H / 2, 3 * H / 4, H].map(v => +v.toPrecision(2)), yticks: yt,
        xlabel: 'h = log-ratio gap, chosen minus rejected (nats)', ylabel: g ? 'push on the margin, −dL/dh' : 'loss',
        series: S.map(s => ({ pts: hs.map(h => [h, fn(s.k, h)]), color: s.c, width: 2.4 })),
        hlines: g ? [{ y: 0, color: '#777' }] : [], vlines: [{ x: target, label: 'IPO target 1/(2β)', color: K.lav }, ...(hstar < H ? [{ x: hstar, label: 'cDPO stops', color: K.teal }] : [])],
        aria: 'DPO, cDPO and IPO losses against the log-ratio gap' }) + legend(S.map(s => ({ color: s.c, label: s.lab })));
      $('#wv-out', el).innerHTML = `<dl>
        <dt>DPO</dt><dd>${g ? 'pushes every margin up, by less and less, and never stops' : 'falls toward 0 as the gap grows; no finite gap minimises it'}</dd>
        <dt>cDPO</dt><dd>${g ? 'pushes up below' : 'is lowest at'} h* = log((1−ε)/ε)/β = ${hstar.toFixed(1)} nats${g ? ', and back down above it' : ''}</dd>
        <dt>IPO</dt><dd>squared distance to the target 1/(2β) = ${target.toFixed(1)} nats. Drawn ×${ipoScale.toPrecision(2)} so the curves share an axis: IPO’s raw loss is not on DPO’s scale (book p. 124).</dd></dl>
        <p>Lower β means larger target gaps for both regularised variants. With β = 0.1, IPO aims for a 5-nat gap between the summed log-ratios, and cDPO with ε = 0.1 for 22.</p>`;
    }
    ['#wv-b', '#wv-e'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ Figure 30 measured on a real model (box)
  const RUNNAMES = { f32_ex2_dpo_norm_s42: 'DPO-norm (per token)', f32_ex2_dpo_s42: 'DPO', f32_ex2_ipo_s42: 'IPO', f32_ex4_samples6000_s42: 'DPO, 6,000 pairs', ex2_dpo_s42: 'DPO, bf16 weights as configured' };
  function fig30() {
    const el = $('#w-fig30'), runs = BX.runs; if (!el || !runs) return;
    const keys = Object.keys(RUNNAMES).filter(k => runs[k]);
    if (!keys.length) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Run" data-seg="run"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.green, label: 'chosen: change in log-probability' }, { color: K.red, label: 'rejected: change in log-probability' }, { color: K.white, label: 'margin (difference of the two)' }])}<p class="src" id="f30-src"></p>`);
    const which = seg(el, 'run', keys.map(k => [k, RUNNAMES[k]]), () => draw());
    function draw() {
      const r = runs[which()], b = r.config.beta, L = r.log;
      const per = ['dpo_norm', 'simpo'].includes(r.config.loss) ? ' per token' : '';
      const C1 = L.map(x => [x.step, x.chosen_rewards / b]), R1 = L.map(x => [x.step, x.rejected_rewards / b]), M1 = L.map(x => [x.step, x.margins / b]);
      const all = [...C1, ...R1, ...M1].map(p => p[1]), step = niceStep(Math.max(...all, 0) - Math.min(...all, 0));
      const lo = Math.floor(Math.min(0, ...all) / step) * step, hi = Math.ceil(Math.max(0, ...all) / step) * step, yt = [];
      for (let v = lo; v <= hi + 1e-9; v += step) yt.push(+v.toPrecision(3));
      const last = L[L.length - 1].step;
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 360 }, cw(el), { xr: [0, last], xticks: [0, Math.round(last / 4), Math.round(last / 2), Math.round(3 * last / 4), last], yr: [lo, hi], yticks: yt,
        xlabel: 'optimizer step', ylabel: `log π_θ − log π_ref${per} (nats)`, series: [{ pts: C1, color: K.green }, { pts: R1, color: K.red }, { pts: M1, color: K.white, width: 1.6 }],
        hlines: [{ y: 0, color: '#777' }], aria: 'Chosen and rejected log-probability shifts during DPO training' }));
      const h = r.heldout;
      $('#f30-src', el).innerHTML = `Logged on training batches (the trainer’s <code>chosen_rewards</code> and <code>rejected_rewards</code> divided by β = ${b}, averaged over each optimizer step). ${r.config.model_name.split('/')[1]} with ${r.config.bf16 === false ? 'float32' : 'bfloat16'} weights, ${r.config.max_samples.toLocaleString('en-US')} UltraFeedback pairs, lr ${r.config.learning_rate.toExponential(0)}. On 400 held-out pairs, scored in float32 after training: chosen ${fs(h.d_chosen, 1)} nats, rejected ${fs(h.d_rejected, 1)} nats, accuracy ${(100 * h.acc).toFixed(1)}%. <code>checks/ch08_box_runs.py</code>.`;
    }
    draw();
  }

  // ------------------------------------------------------------------ offline against online (toy C)
  function onlineWidget() {
    const el = $('#w-online'), O = T.online; if (!el || !O) return;
    const n = O.per_seed.off.length, pts = O.per_seed.off.map((v, i) => [v, O.per_seed.on[i]]);
    const mx = Math.ceil(Math.max(...pts.flat()) * 5) / 5;
    body(el, `<div class="split"><div class="scroll">${chart({ W: 560, H: 380, xr: [0, mx], yr: [0, mx], xticks: range(0, mx, 4).map(v => +v.toFixed(2)), yticks: range(0, mx, 4).map(v => +v.toFixed(2)),
      xlabel: 'offline: shortfall from the optimum J* − J', ylabel: 'online: shortfall J* − J',
      series: [{ pts: [[0, 0], [mx, mx]], color: '#666', width: 1, dash: '4 4' }, { pts, color: K.pink, points: true, opacity: 0 }], aria: 'Offline against online shortfall, one dot per problem' })}</div>
      <div class="readout"><div class="big">${f(O.paired_off_minus_on.mean, 3)} ± ${O.paired_off_minus_on.se.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">offline minus online shortfall</span></div><dl>
        <dt>Online closer to the optimum</dt><dd>on ${O.paired_off_minus_on.online_better} of ${n} problems (dots below the diagonal)</dd>
        <dt>Shortfall, mean ± s.e.</dt><dd>π_ref ${O.ref.shortfall.toFixed(3)} ± ${O.ref.se.toFixed(3)}; offline ${O.off.shortfall.toFixed(3)} ± ${O.off.se.toFixed(3)}; online ${O.on.shortfall.toFixed(3)} ± ${O.on.se.toFixed(3)}</dd>
        <dt>Expected reward</dt><dd>offline ${O.R.off.toFixed(3)}, online ${O.R.on.toFixed(3)}, π* ${O.R.star.toFixed(3)}</dd>
        <dt>KL to π_ref</dt><dd>offline ${O.KL.off.toFixed(2)}, online ${O.KL.on.toFixed(2)}, π* ${O.KL.star.toFixed(2)}</dd></dl></div></div>
      <p class="src">${n} random problems, ${O.setup.K} completions each, β = ${O.setup.beta}, ${O.setup.budget} labelled pairs per method. Offline: all pairs drawn from π_ref. Online: ${O.setup.rounds} rounds drawn from the current policy, refitted on all labels so far. Same problems for both methods. <code>checks/ch08_toy.py</code>, part C.</p>`);
  }

  // ------------------------------------------------------------------ exercise answers (box runs)
  function curves(id, keys, metric, o = {}) {
    const el = $(id), runs = BX.runs; if (!el || !runs) return;
    const ks = keys.filter(k => runs[k]); if (!ks.length) return;
    const cols = [K.blue, K.teal, K.lav, K.orange, K.gold, K.pink];
    const ser = ks.map((k, i) => ({ pts: runs[k].log.map(x => [x.step, (o.map || (v => v))(x[metric], runs[k])]), color: o.colors ? o.colors[i] : cols[i], width: 2 }));
    const all = ser.flatMap(s => s.pts.map(p => p[1])), last = Math.max(...ser.flatMap(s => s.pts.map(p => p[0])));
    const yr = o.yr || [Math.min(...all), Math.max(...all)];
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 340 }, cw(el), { xr: [0, last], xticks: [0, Math.round(last / 2), last], yr, yticks: o.yticks || [yr[0], (yr[0] + yr[1]) / 2, yr[1]].map(v => +v.toPrecision(2)),
      yfmt: o.yfmt, xlabel: 'optimizer step', ylabel: o.ylabel || metric, series: ser, hlines: o.hlines || [], aria: o.aria || metric }))}</div></div>${legend(ks.map((k, i) => ({ color: o.colors ? o.colors[i] : cols[i], label: o.names ? o.names[i] : k })))}${o.note ? `<p class="src">${o.note}</p>` : ''}`);
  }
  function table(id, keys, cols) {
    const el = $(id), runs = BX.runs; if (!el || !runs) return;
    const ks = keys.filter(k => runs[k[0]]);
    el.innerHTML = `<table class="data"><thead><tr><th>Run</th>${cols.map(c => `<th>${c[0]}</th>`).join('')}</tr></thead><tbody>${ks.map(([k, name]) => `<tr><td>${name}</td>${cols.map(c => `<td>${c[1](runs[k])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  }
  const pc = v => (100 * v).toFixed(1) + '%';
  const pm = (v, s, d = 1) => `${fs(v, d)} ± ${s.toFixed(d)}`;
  const HELD = [
    ['Held-out accuracy', r => `${pc(r.heldout.acc)} ± ${(100 * r.heldout.acc_se).toFixed(1)}`],
    ['Δ log π, chosen', r => pm(r.heldout.d_chosen, r.heldout.d_chosen_se)],
    ['Δ log π, rejected', r => pm(r.heldout.d_rejected, r.heldout.d_rejected_se)],
  ];
  const GEN = [
    ['Sample length (tokens)', r => `${r.gen.before.tokens.toFixed(0)} → ${r.gen.after.tokens.toFixed(0)}`],
    ['Hit the 256 cap', r => `${pc(r.gen.before.capped)} → ${pc(r.gen.after.capped)}`],
    ['Repeated 4-grams', r => `${pc(r.gen.before.rep4)} → ${pc(r.gen.after.rep4)}`],
  ];
  function samples(id, key) {
    const el = $(id), r = BX.runs && BX.runs[key]; if (!el || !r) return;
    const esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
    el.innerHTML = r.gen.examples.map(e => `<div class="note box"><span class="tag">Prompt</span><p>${esc(e.prompt)}</p><p><b>Before:</b> ${esc(e.before)}</p><p><b>After:</b> ${esc(e.after)}</p></div>`).join('');
  }
  // Held-out accuracy of several runs as bars around 50%, with ± 1 s.e. in the label.
  function accBars(id, groups) {
    const el = $(id), runs = BX.runs; if (!el || !runs) return;
    const rows = groups.flatMap(([g, items]) => items.filter(([k]) => runs[k]).map(([k, name]) => ({ g, name, h: runs[k].heldout })));
    if (!rows.length) return;
    const lo = 0.3, hi = 0.8, w = v => (100 * (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)).toFixed(1);
    body(el, `<div class="bars" style="margin-top:12px">${rows.map(r => `<div class="b" style="grid-template-columns:13em 1fr 8.5em"><span>${r.name}</span><span><i style="width:${w(r.h.acc)}%;background:${r.g === 'loss' ? K.lav : K.gold}"></i></span><span>${pc(r.h.acc)} ± ${(100 * r.h.acc_se).toFixed(1)}</span></div>`).join('')}</div>
      ${legend([{ color: K.lav, label: 'same data, different loss' }, { color: K.gold, label: 'same loss (DPO), different data' }])}<p class="src">Bars start at 30% and end at 80%; chance is 50%. Accuracy on the 400 held-out UltraFeedback pairs: the share whose chosen completion gained more log-probability than the rejected one during training, in float32.</p>`);
  }
  function exercises() {
    const F = 'SmolLM2-135M-Instruct, float32 (<code>bf16: false</code>)', B = 'SmolLM2-360M-Instruct, bf16 as configured';
    curves('#c-ex1', ['ex1_dpo_default_s42', 'ex1_dpo_default_s43', 'ex1_dpo_default_s44', 'f32_ex1_dpo_default_s42'], 'margins', { names: ['bf16, run 1', 'bf16, run 2', 'bf16, run 3', 'float32 135M'], colors: [K.blue, K.teal, K.lav, K.gold],
      ylabel: 'margins (logged)', hlines: [{ y: 0, color: '#777' }],
      note: `The book’s command <code>--loss dpo --max_samples 1000</code>: lr 5e-7, β 0.1, 63 optimizer steps of 16 pairs. Blue, teal, lavender: ${B}. Gold: ${F}.` });
    table('#t-ex1', [['ex1_dpo_default_s42', 'bf16 360M, run 1'], ['ex1_dpo_default_s43', 'bf16 360M, run 2'], ['ex1_dpo_default_s44', 'bf16 360M, run 3'], ['f32_ex1_dpo_default_s42', 'float32 135M']],
      [['Logged accuracy, last 10 steps', r => pc(r.tail.accuracy)], ['Logged margin, last 10 steps', r => f(r.tail.margins, 4)], ...HELD, ['Weights that changed', r => pc(r.changed_fraction)]]);
    const ex1b = $('#c-ex1b'), rr = BX.runs && BX.runs.f32_ex2_dpo_s42;
    if (ex1b && rr) {
      const L = rr.log, b = rr.config.beta;
      const vals = L.flatMap(x => [x.chosen_rewards, x.rejected_rewards, x.margins]), st = niceStep(Math.max(...vals) - Math.min(...vals));
      const y0 = Math.floor(Math.min(0, ...vals) / st) * st, y1 = Math.ceil(Math.max(0, ...vals) / st) * st, yt = [];
      for (let v = y0; v <= y1 + 1e-9; v += st) yt.push(+v.toPrecision(3));
      body(ex1b, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 340 }, cw(ex1b), { xr: [0, L.length], xticks: [0, Math.round(L.length / 2), L.length],
        yr: [y0, y1], yticks: yt,
        xlabel: 'optimizer step', ylabel: 'implicit reward (logged)', series: [{ pts: L.map(x => [x.step, x.chosen_rewards]), color: K.green }, { pts: L.map(x => [x.step, x.rejected_rewards]), color: K.red }, { pts: L.map(x => [x.step, x.margins]), color: K.white, width: 1.6 }],
        hlines: [{ y: 0, color: '#777' }], aria: 'chosen_rewards, rejected_rewards and margins of a float32 DPO run' }))}</div></div>
        ${legend([{ color: K.green, label: 'chosen_rewards' }, { color: K.red, label: 'rejected_rewards' }, { color: K.white, label: 'margins' }])}<p class="src">${F}, dpo.yaml reduced: lr 5e-6, β ${b}, 2,000 pairs, 63 steps of 32. The y-axis is β × log-ratio, as logged.</p>`);
    }
    curves('#c-ex2', ['f32_ex2_dpo_s42', 'f32_ex2_ipo_s42', 'f32_ex2_dpo_norm_s42'], 'accuracy', { names: ['DPO', 'IPO', 'DPO-norm'], colors: [K.blue, K.lav, K.teal], ylabel: 'logged accuracy', yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: v => Math.round(100 * v) + '%',
      note: `Per optimizer step, on that step’s 32 training pairs. Seed 42. ${F}.` });
    table('#t-ex2', [['f32_ex2_dpo_s42', 'DPO, seed 42'], ['f32_ex2_dpo_s43', 'DPO, seed 43'], ['f32_ex2_ipo_s42', 'IPO, seed 42'], ['f32_ex2_ipo_s43', 'IPO, seed 43'], ['f32_ex2_dpo_norm_s42', 'DPO-norm, seed 42'], ['f32_ex2_dpo_norm_s43', 'DPO-norm, seed 43'], ['ex2_dpo_s42', 'DPO, bf16 360M (as configured)']],
      [['Logged accuracy, last 10 steps', r => pc(r.tail.accuracy)], ['Logged margin, last 10 steps', r => f(r.tail.margins, 3)], ['Last loss', r => r.last.loss.toFixed(3)], ...HELD]);
    table('#t-ex3', [['f32_ex3_simpo_s42', 'SimPO, lr 8e-7 (config)'], ['f32_ex3_simpo_lr5e-6_s42', 'SimPO, lr 5e-6'], ['f32_ex3_orpo_s42', 'ORPO, lr 1e-6 (config)'], ['f32_ex3_orpo_lr5e-6_s42', 'ORPO, lr 5e-6'], ['f32_ex2_dpo_s42', 'DPO, lr 5e-6 (for comparison)']],
      [...GEN, ...HELD.slice(0, 1), ['Δ log π per token, chosen', r => fs(r.heldout.d_chosen_tok, 3)], ['Δ log π per token, rejected', r => fs(r.heldout.d_rejected_tok, 3)]]);
    samples('#s-ex3', SAMPLE_RUN);
    table('#t-ex4', [['f32_ex4_samples500_s42', '500 pairs'], ['f32_ex2_dpo_s42', '2,000 pairs (baseline)'], ['f32_ex4_samples6000_s42', '6,000 pairs'], ['f32_ex4_len256_s42', 'max_length 256'], ['f32_ex4_len1024_s42', 'max_length 1024'], ['f32_ex4_hh_s42', 'Anthropic HH, 2,000 pairs']],
      [['Optimizer steps', r => r.log.length], ...HELD]);
    accBars('#c-ex4', [['loss', [['f32_ex2_dpo_s42', 'DPO'], ['f32_ex2_ipo_s42', 'IPO'], ['f32_ex2_dpo_norm_s42', 'DPO-norm'], ['f32_ex3_simpo_lr5e-6_s42', 'SimPO, lr 5e-6'], ['f32_ex3_orpo_lr5e-6_s42', 'ORPO, lr 5e-6']]],
      ['data', [['f32_ex4_samples500_s42', '500 pairs'], ['f32_ex2_dpo_s42', '2,000 pairs'], ['f32_ex4_samples6000_s42', '6,000 pairs'], ['f32_ex4_len256_s42', 'max_length 256'], ['f32_ex4_len1024_s42', 'max_length 1024'], ['f32_ex4_hh_s42', 'Anthropic HH']]]]);
  }
  const SAMPLE_RUN = 'f32_ex3_simpo_lr5e-6_s42';

  // ------------------------------------------------------------------ numbers quoted in the prose (from the box)
  function quoted() {
    const M = BX.memory || [], t = $('#t-memory');
    if (t && M.length) {
      const groups = {};
      M.forEach(m => { const k = `${m.model}|${m.max_length}|${m.batch}`; (groups[k] = groups[k] || {})[m.cached ? 'c' : 'r'] = m; });
      const rows = Object.values(groups).filter(g => g.r && g.c);
      t.innerHTML = `<table class="data"><thead><tr><th>Model</th><th>Tokens × batch</th><th>Peak, reference loaded</th><th>Peak, reference cached</th><th>Saving</th><th>Accounting predicts</th></tr></thead><tbody>${rows.map(g => {
        const P = g.r.params, pred = 2 * P / (10 * P);
        return `<tr><td>${g.r.model.split('/')[1]} (${(P / 1e6).toFixed(0)}M)</td><td>${g.r.max_length} × ${g.r.batch}</td><td>${g.r.peak_gb.toFixed(2)} GB</td><td>${g.c.peak_gb.toFixed(2)} GB</td><td>${(100 * (1 - g.c.peak_gb / g.r.peak_gb)).toFixed(0)}%</td><td>${(100 * pred).toFixed(0)}% before activations</td></tr>`;
      }).join('')}</tbody></table>`;
      const sv = rows.map(g => 100 * (1 - g.c.peak_gb / g.r.peak_gb));
      const m = $('#mem-measured');
      if (m && sv.length) m.textContent = `Measured with the trainer’s own train_step and three batches each, caching saved ${Math.min(...sv).toFixed(0)}% to ${Math.max(...sv).toFixed(0)}% of peak memory, far from half.`;
    }
    const r1 = BX.runs && BX.runs.ex1_dpo_default_s42, b = r1 && r1.bf16;
    if (b && b.mean_abs) {
      const e = $('#bf16-measured');
      if (e) e.textContent = `On 800 held-out UltraFeedback completions (mean length ${b.mean_tokens.toFixed(0)} tokens) the rounded sums differ from float32 sums by ${b.mean_abs.toFixed(2)} nats on average and by up to ${b.max_abs.toFixed(1)}; ${(100 * b.share_over_half).toFixed(0)}% are off by more than half a nat. Times β = 0.1 that is a typical error of ${(0.1 * b.mean_abs).toFixed(3)} in each implicit reward.`;
    }
  }

  function all() { quoted(); lossWidget(); betaWidget(); recoverWidget(); variantsWidget(); fig30(); onlineWidget(); exercises(); }
  try { all(); } catch (e) { console.error('[ch08 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
