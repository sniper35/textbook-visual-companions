/* Lambert, RLHF, Chapter 9 — interactive and measured figures. Data: window.CH09 (assets/ch09-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH09 || {};
  const S = D.sel || {}, B = D.box || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : {});
  const pct = v => (100 * v).toFixed(0) + '%';
  const pct1 = v => (100 * v).toFixed(1) + '%';
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  // e_N = E[max of N standard normals], from the check script (N = 1..64), with a numerical fallback.
  const eN = N => (S.eN ? S.eN[N - 1] : (() => { let a = 0; for (let z = -9; z <= 9; z += 0.002) { const ph = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI); a += N * z * ph * Math.pow(Phi(z), N - 1) * 0.002; } return a; })());
  function Phi(z) { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp(-z * z / 2), p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; }

  // ------------------------------------------------------------------ RSO: rejection sampling from pi* ~ pi_ref exp(r / beta)
  function rso() {
    const el = $('#w-rso'); if (!el) return;
    body(el, `<div class="row"><label for="rso-b">β <input id="rso-b" type="range" min="-3" max="1.6" step="0.01" value="0"><output id="rso-b-out"></output></label></div>
      <div class="split"><div class="scroll" id="rso-chart"></div><div class="readout" id="rso-out"></div></div>`);
    // Twelve completions of one prompt, sorted by reward; pi_ref puts most mass on mediocre ones.
    const r = [-1.6, -1.1, -0.7, -0.4, -0.2, 0, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0];
    const w0 = [3, 5, 9, 14, 16, 15, 12, 9, 7, 5, 3, 2], z0 = w0.reduce((a, b) => a + b, 0), pref = w0.map(v => v / z0);
    function draw() {
      const beta = Math.pow(10, +$('#rso-b', el).value);
      $('#rso-b-out', el).textContent = beta < 0.1 ? beta.toFixed(3) : beta.toFixed(2);
      const rmax = Math.max(...r), acc = r.map(v => Math.exp((v - rmax) / beta));
      const un = pref.map((p, i) => p * Math.exp((r[i] - rmax) / beta)), Z = un.reduce((a, b) => a + b, 0), pstar = un.map(v => v / Z);
      const rate = Z, Er0 = pref.reduce((a, p, i) => a + p * r[i], 0), Er = pstar.reduce((a, p, i) => a + p * r[i], 0);
      const KL = pstar.reduce((a, p, i) => a + (p > 0 ? p * Math.log(p / pref[i]) : 0), 0);
      const W = 640, H = 330, L = 50, Bm = 50, T = 20, bw = (W - L - 20) / 12, top = 0.62, sy = v => H - Bm - v / top * (H - T - Bm);
      let g = '';
      for (const v of [0, 0.2, 0.4, 0.6]) g += `<line x1="${L}" x2="${W - 10}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
      r.forEach((v, i) => {
        const x = L + i * bw + 4;
        g += `<rect x="${x}" y="${sy(pref[i])}" width="${bw / 2 - 4}" height="${sy(0) - sy(pref[i])}" fill="${K.teal}" opacity="0.75"/>`;
        g += `<rect x="${x + bw / 2 - 2}" y="${sy(Math.min(top, pstar[i]))}" width="${bw / 2 - 4}" height="${sy(0) - sy(Math.min(top, pstar[i]))}" fill="${K.gold}"/>`;
        g += `<text x="${x + bw / 2 - 3}" y="${H - Bm + 16}" text-anchor="middle">${v.toFixed(1).replace('-', '−')}</text>`;
        g += `<circle cx="${x + bw / 2 - 3}" cy="${H - Bm + 32}" r="${2 + 5 * acc[i]}" fill="${K.green}"/>`;
      });
      g += `<text x="${(L + W) / 2}" y="${H - 2}" text-anchor="middle">reward r(y) of each of 12 completions · green dot: chance a draw of it is accepted</text>`;
      g += `<text transform="translate(14 ${(T + H - Bm) / 2}) rotate(-90)" text-anchor="middle">probability</text>`;
      $('#rso-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reference policy and the KL-regularised optimum">${g}</svg>` +
        legend([{ color: K.teal, label: 'π_ref: what the model samples' }, { color: K.gold, label: 'π* ∝ π_ref · exp(r/β): the target' }]);
      $('#rso-out', el).innerHTML = `<div class="big">${(100 * rate).toFixed(rate < 0.01 ? 2 : 1)}% <span style="font-size:0.5em;color:var(--muted)">of draws accepted</span></div><dl>
        <dt>Draws per kept sample</dt><dd>${(1 / rate).toFixed(1)}</dd>
        <dt>Mean reward</dt><dd>π_ref ${Er0.toFixed(2).replace('-', '−')} → π* ${Er.toFixed(2).replace('-', '−')} (best ${rmax.toFixed(1)})</dd>
        <dt>KL(π* ‖ π_ref)</dt><dd>${KL.toFixed(2)} nats</dd></dl>
        <p>A draw <i>y</i> from π_ref is kept with probability exp((r(y) − r<sub>max</sub>)/β). ${beta > 3 ? 'With a large β almost everything is kept and π* is close to π_ref: the KL leash is tight.' : beta < 0.15 ? 'With a small β only the best completion survives, and almost every draw is wasted: this is best-of-N in the limit, at a ruinous acceptance rate.' : 'Lower β buys more reward and moves further from π_ref, and the acceptance rate falls fast.'}</p>`;
    }
    $('#rso-b', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ how many completions per prompt (9.2)
  function choice() {
    const el = $('#w-choice'); if (!el) return;
    body(el, `<div class="row"><label for="ch-n">N <input id="ch-n" type="range" min="1" max="64" step="1" value="8"><output id="ch-n-out">8</output></label>
      <label for="ch-r">ρ <input id="ch-r" type="range" min="0" max="1" step="0.05" value="0.6"><output id="ch-r-out">0.60</output></label></div>
      <div class="split"><div class="scroll" id="ch-chart"></div><div class="readout" id="ch-out"></div></div>`);
    function draw() {
      const N = +$('#ch-n', el).value, rho = +$('#ch-r', el).value;
      $('#ch-n-out', el).textContent = N; $('#ch-r-out', el).textContent = rho.toFixed(2);
      const ns = Array.from({ length: 64 }, (_, i) => i + 1);
      const svg = chart({ W: 660, H: 380, xlog: true, xr: [1, 64], xticks: [1, 2, 4, 8, 16, 32, 64], yr: [0, 2.5], yticks: [0, 0.5, 1, 1.5, 2, 2.5], xlabel: 'completions per prompt N (log scale)', ylabel: 'gain of the kept completion, in SDs',
        series: [{ pts: ns.map(n => [n, eN(n)]), color: K.gold, width: 2.4, dash: '6 4' }, { pts: ns.map(n => [n, rho * eN(n)]), color: K.green, width: 2.6 },
          { pts: [[N, rho * eN(N)]], color: K.yellow, points: true, width: 0 }],
        vlines: [{ x: N, label: 'N = ' + N, color: K.yellow }], aria: 'Expected quality of the kept completion against N' });
      $('#ch-chart', el).innerHTML = svg + legend([{ color: K.gold, label: 'reward of the kept completion, e_N' }, { color: K.green, label: 'true quality of the kept completion, ρ·e_N' }]);
      const next = N < 64 ? rho * (eN(Math.min(64, 2 * N)) - eN(N)) : 0;
      $('#ch-out', el).innerHTML = `<div class="big">+${(rho * eN(N)).toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">SD of true quality</span></div><dl>
        <dt>Reward of kept</dt><dd>+${eN(N).toFixed(2)} SD (what the reward model sees)</dd>
        <dt>Doubling N</dt><dd>${N < 64 ? `adds ${next.toFixed(2)} SD of quality, for twice the generation and scoring` : '—'}</dd>
        <dt>Sampling cost</dt><dd>${N} completions per prompt, 1 kept (${pct1(1 / N)})</dd></dl>
        <p>A model: each completion has a true quality and a reward score, both standard normal, with correlation ρ between them. Keeping the top score of <i>N</i> raises the expected score by e<sub>N</sub>, the expected maximum of <i>N</i> normals, and the true quality by ρ·e<sub>N</sub>, exactly (checked by simulation in <code>checks/ch09_selection.py</code>). The gain grows like √(2 ln <i>N</i>): each doubling buys less. ${rho === 0 ? 'At ρ = 0 the reward model knows nothing and selection buys nothing.' : ''}</p>`;
    }
    $('#ch-n', el).oninput = draw; $('#ch-r', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ best-of-N at inference (9.3)
  function bon() {
    const el = $('#w-bon'); if (!el) return;
    body(el, `<div class="row"><label for="bon-n">N <input id="bon-n" type="range" min="1" max="64" step="1" value="4"><output id="bon-n-out">4</output></label></div>
      <div class="split"><div class="scroll" id="bon-chart"></div><div class="readout" id="bon-out"></div></div>`);
    function draw() {
      const N = +$('#bon-n', el).value; $('#bon-n-out', el).textContent = N;
      const xs = []; for (let x = -4; x <= 4.5; x += 0.05) xs.push(x);
      const phi = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
      const base = xs.map(x => [x, phi(x)]), best = xs.map(x => [x, N * phi(x) * Math.pow(Phi(x), N - 1)]);
      const top = Math.max(0.45, ...best.map(p => p[1])) * 1.08;
      const kl = Math.log(N) - (N - 1) / N;
      $('#bon-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [-4, 4.5], xticks: [-4, -2, 0, 2, 4], yr: [0, top], yticks: [0, 0.25, 0.5, 0.75, 1].filter(v => v <= top), xlabel: 'reward of the returned completion (in SDs of the base policy’s rewards)', ylabel: 'density',
        series: [{ pts: base, color: K.teal, width: 2.4 }, { pts: best, color: K.blue, width: 2.6 }], vlines: [{ x: eN(N), label: 'mean ' + eN(N).toFixed(2), color: K.blue }], aria: 'Reward distribution of best-of-N' }) +
        legend([{ color: K.teal, label: 'one sample from the base policy' }, { color: K.blue, label: `best of ${N} samples` }]);
      $('#bon-out', el).innerHTML = `<div class="big">${kl.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">nats, KL(best-of-N ‖ base)</span></div><dl>
        <dt>Mean reward</dt><dd>+${eN(N).toFixed(2)} SD over one sample</dd>
        <dt>Beats one base sample</dt><dd>${pct(N / (N + 1))} of the time, N/(N+1)</dd>
        <dt>Cost</dt><dd>${N} generations and ${N} reward-model calls per answer</dd></dl>
        <p>Best-of-N leaves the weights alone, yet it is a different policy, and its distance from the base can be measured. The common formula log <i>N</i> − (<i>N</i> − 1)/<i>N</i> grows only like log <i>N</i>, while the mean reward grows like √(2 ln <i>N</i>). It is exact when no two completions tie; for a policy with few distinct outputs it is an upper bound (see the note below).</p>`;
    }
    $('#bon-n', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ toy rejection-sampling rounds (measured)
  function toy() {
    const el = $('#w-toy'), T = S.toy; if (!el || !T) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Reward model quality" data-seg="rho"></div><div class="seg" role="group" aria-label="Completions per prompt" data-seg="n"></div></div>
      <div class="single"><div class="scroll"></div></div><div id="toy-leg"></div><p class="src">Mean of 8 seeds, 2,000 prompts with 32 possible answers each; one SFT step per round. Log: <code>data/ch09-selection-2026-11-29.txt</code>, part 6.</p>`);
    const draw = () => {
      const rho = rhoSel(), N = nSel(), a = T[`top_${rho}_${N}`], b = T[`random_${rho}_8`], pts = v => v.mean.map((y, i) => [i, y]);
      $('.scroll', el).innerHTML = chart({ W: 900, H: 340, xr: [0, 8], xticks: [0, 1, 2, 3, 4, 5, 6, 7, 8], yr: [-0.1, 1.5], yticks: [0, 0.5, 1, 1.5], xlabel: 'round of rejection sampling', ylabel: 'mean true quality of the policy',
        series: [{ pts: pts(a), color: K.blue, width: 2.6, points: true }, { pts: pts(b), color: K.grey, width: 2, dash: '6 4', points: true }], aria: 'Toy rejection sampling rounds' });
      $('#toy-leg', el).innerHTML = legend([{ color: K.blue, label: `keep the top reward of N = ${N}: ${a.mean[8].toFixed(2)} after 8 rounds` }, { color: K.grey, label: `keep a random one of 8 (control): ${b.mean[8].toFixed(2)}` }]);
    };
    const rhoSel = seg(el, 'rho', [['0.6', 'ρ = 0.6'], ['0.9', 'ρ = 0.9'], ['0.3', 'ρ = 0.3'], ['0.0', 'ρ = 0 (useless RM)']].map(([v, l]) => [v === '0.0' ? '0.0' : v, l]), () => draw());
    const nSel = seg(el, 'n', [['8', 'N = 8'], ['32', 'N = 32'], ['2', 'N = 2']], () => draw());
    draw();
  }

  // ------------------------------------------------------------------ box runs: exercise figures
  // Exercise 1: reward-model scores of correct and wrong completions.
  function ex1() {
    const el = $('#c-ex1'), R = B.r06; if (!el || !R) return;
    const lo = R.hist.lo, w = R.hist.w, toPts = h => h.map((c, i) => [lo + (i + 0.5) * w, c]);
    const top = Math.max(...R.hist.ok, ...R.hist.bad);
    body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 340 }, cw(el), { xr: [lo, lo + w * R.hist.ok.length], xticks: R.hist.ticks, yr: [0, top * 1.1], yticks: [], xlabel: 'reward-model score', ylabel: 'completions',
      series: [{ pts: toPts(R.hist.ok), color: K.green, width: 2.4 }, { pts: toPts(R.hist.bad), color: K.red, width: 2.4 }], aria: 'Reward scores of correct and wrong completions' }))}</div></div>
      ${legend([{ color: K.green, label: `correct final answer (${R.n_ok.toLocaleString('en-US')})` }, { color: K.red, label: `wrong (${R.n_bad.toLocaleString('en-US')})` }])}`);
  }
  // Exercise 3: how often the kept completion is correct, against N.
  function ex3() {
    const el = $('#c-ex3'), C = B.curves; if (!el || !C) return;
    const ns = C.N, line = (key, color, dash) => ({ pts: ns.map((n, i) => [n, C[key][i]]), color, width: 2.4, dash, points: true });
    body(el, `${C.top_06_t1 ? '<div class="row"><div class="seg" role="group" aria-label="Which runs" data-seg="view"></div></div>' : ''}<div class="single"><div class="scroll"></div></div><div class="leg"></div>`);
    const draw = () => {
      const v = view ? view() : 'n';
      const ser = v === 'n' ? [line('oracle_06', K.teal), line('top_06', K.blue), line('random_06', K.grey, '6 4')]
        : [line('oracle_06_200', K.teal, '3 3'), line('top_06_200', K.blue, '3 3'), line('oracle_06_t1', K.teal), line('top_06_t1', K.pink)];
      const leg = v === 'n' ? [{ color: K.teal, label: 'oracle: any of the N correct (pass@N)' }, { color: K.blue, label: 'top reward-model score of N' }, { color: K.grey, label: 'a random one of N' }]
        : [{ color: K.teal, label: 'pass@N: dotted T = 0.8, solid T = 1.0' }, { color: K.blue, label: 'top score of N, T = 0.8 (dotted)' }, { color: K.pink, label: 'top score of N, T = 1.0' }];
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 360 }, cw(el), { xlog: true, xr: [1, 8], xticks: [1, 2, 4, 8], yr: [0.5, 1], yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], yfmt: pct, xlabel: 'completions per prompt N (every subset of the 8 sampled)', ylabel: 'kept completion is correct',
        series: ser, aria: 'Correctness of the kept completion against N' }));
      $('.leg', el).innerHTML = legend(leg);
    };
    const view = C.top_06_t1 ? seg(el, 'view', [['n', '500 prompts, T = 0.8'], ['t', 'first 200 prompts: T = 0.8 against 1.0']], draw) : null;
    draw();
  }
  // Exercise 4: the two policy sizes at the selection stage.
  function ex4() {
    const el = $('#c-ex4'), A = B.r06, Z = B.r17; if (!el || !A || !Z) return;
    const rows = [['a random completion is correct', 'acc'], ['the top-scored completion is correct', 'top1'], ['some completion of 8 is correct (pass@8)', 'pass8'], ['prompts where selection can matter', 'decidable']];
    const bar = (v, c) => `<span><i style="width:${(100 * v).toFixed(1)}%;background:${c}"></i></span><span>${pct1(v)}</span>`;
    body(el, `<div class="bars" style="margin-top:12px">${rows.map(([lab, k]) => `<div class="b" style="grid-template-columns: 15em 1fr 4.5em"><span>${lab}</span>${bar(A[k], K.blue)}</div><div class="b" style="grid-template-columns: 15em 1fr 4.5em"><span></span>${bar(Z[k], K.lav)}</div>`).join('')}</div>
      ${legend([{ color: K.blue, label: 'Qwen3-0.6B' }, { color: K.lav, label: 'Qwen3-1.7B' }])}`);
  }

  function all() { rso(); choice(); bon(); toy(); ex1(); ex3(); ex4(); }
  try { all(); } catch (e) { console.error('[ch09 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
