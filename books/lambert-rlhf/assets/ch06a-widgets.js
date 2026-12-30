/* Lambert, RLHF, Chapter 6 sections 6.1-6.2 — interactive and measured figures. Data: window.CH06A (assets/ch06a-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH06A || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', white: '#dddddd' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const sg = (v, d = 3) => (v > 0.5 * 10 ** -d ? '+' : v < -0.5 * 10 ** -d ? '−' : '') + Math.abs(v).toFixed(d);
  const nm = (v, d = 3) => (v < -0.5 * 10 ** -d ? '−' : '') + Math.abs(v).toFixed(d);
  const range = n => Array.from({ length: n }, (_, i) => i);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const soft = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };

  // ------------------------------------------------------------------ a baseline moves the variance, not the mean (6.2.2)
  function baseline() {
    const el = $('#w-baseline'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="bl-b">baseline <i>b</i> <input id="bl-b" type="range" min="-1" max="5" step="0.05" value="0"><output id="bl-b-out">0.00</output></label>
        <div class="seg" role="group" aria-label="Reward offset" data-seg="shift"></div>
      </div>
      <div class="split"><div class="scroll" id="bl-chart"></div><div class="readout" id="bl-out"></div></div>`);
    const R0 = [1.0, 0.3, 0.0, 0.5], pi = soft([0.6, 0.1, -0.2, -0.9]), n = 4;
    const shift = seg(el, 'shift', [['0', 'rewards as given'], ['3', 'every reward + 3']], () => draw());
    // One sample a ~ pi gives g = (R(a) - b)(e_a - pi), the update for the four logits.
    const stats = (R, b) => {
      const mean = range(n).map(j => range(n).reduce((s, a) => s + pi[a] * (R[a] - b) * ((a === j ? 1 : 0) - pi[j]), 0));
      const m2 = range(n).reduce((s, a) => s + pi[a] * (R[a] - b) ** 2 * range(n).reduce((q, j) => q + ((a === j ? 1 : 0) - pi[j]) ** 2, 0), 0);
      return { mean, v: m2 - mean.reduce((s, x) => s + x * x, 0) };
    };
    function draw() {
      const c = +shift(), R = R0.map(r => r + c), b = +$('#bl-b', el).value;
      const w = range(n).map(a => pi[a] * range(n).reduce((q, j) => q + ((a === j ? 1 : 0) - pi[j]) ** 2, 0));
      const bstar = range(n).reduce((s, a) => s + w[a] * R[a], 0) / w.reduce((s, x) => s + x, 0);
      const rbar = range(n).reduce((s, a) => s + pi[a] * R[a], 0);
      const pts = []; for (let x = -1; x <= 5.0001; x += 0.05) pts.push([x, stats(R, x).v]);
      // y range: three times the variance with no baseline, so the dip near the mean reward stays visible
      const v0 = stats(R, 0).v, raw = 3 * v0, mag = 10 ** Math.floor(Math.log10(raw)), top = Math.ceil(raw / mag) * mag;
      const yt = []; for (let i = 0; i <= 4; i++) yt.push(+(top * i / 4).toPrecision(3));
      $('#bl-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-1, 5], yr: [0, top], xticks: [-1, 0, 1, 2, 3, 4, 5], yticks: yt, xlabel: 'baseline b', ylabel: 'total variance of one sample',
        series: [{ pts, color: K.rose, width: 2.6 }], vlines: [{ x: b, label: 'your b', color: K.yellow }, { x: rbar, label: 'mean reward', color: K.gold }],
        aria: 'Variance of the policy-gradient estimate as a function of the baseline' }) +
        legend([{ color: K.rose, label: 'variance of (R − b)(e_a − π), exact' }, { color: K.gold, label: 'mean reward under π' }, { color: K.yellow, label: 'your baseline' }]);
      const st = stats(R, b), s0 = stats(R, 0);
      $('#bl-out', el).innerHTML = `<div class="big">${st.v.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">variance at b = ${b.toFixed(2)}</span></div><dl>
        <dt>Expected update (four logits)</dt><dd>[${st.mean.map(x => sg(x)).join(', ')}]</dd>
        <dt>Same with b = 0</dt><dd>[${s0.mean.map(x => sg(x)).join(', ')}]</dd>
        <dt>Mean reward</dt><dd>${rbar.toFixed(3)}</dd>
        <dt>Lowest variance at</dt><dd>b* = ${bstar.toFixed(3)} (variance ${stats(R, bstar).v.toFixed(3)})</dd></dl>
        <p>One prompt, four answers with rewards ${R.map(r => r.toFixed(1)).join(', ')} and probabilities ${pi.map(p => p.toFixed(2)).join(', ')}. Every number is an exact sum over the four answers. Move <i>b</i>: the expected update does not change in any digit, only the variance does. ${c ? 'With every reward 3 higher and no baseline, every answer looks like good news and the variance at b = 0 is large; a baseline near the mean reward removes the shift entirely.' : 'The best constant is close to the mean reward but not equal to it: it weights each reward by how large that answer’s gradient is.'}</p>`;
    }
    $('#bl-b', el).oninput = e => { $('#bl-b-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ Figure 23 as a tool (6.2.6)
  function clip() {
    const el = $('#w-clip'); if (!el) return;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Sign of the advantage" data-seg="sign"></div>
        <label for="cl-eps">ε <input id="cl-eps" type="range" min="0.05" max="0.4" step="0.01" value="0.2"><output id="cl-eps-out">0.20</output></label>
        <label for="cl-rho">ratio ρ <input id="cl-rho" type="range" min="0.4" max="1.7" step="0.01" value="1.35"><output id="cl-rho-out">1.35</output></label>
      </div>
      <div class="split"><div class="scroll" id="cl-chart"></div><div class="readout" id="cl-out"></div></div>`);
    const sign = seg(el, 'sign', [['1', 'A > 0 (A = +1)'], ['-1', 'A < 0 (A = −1)']], () => draw());
    function draw() {
      const A = +sign(), eps = +$('#cl-eps', el).value, rho = +$('#cl-rho', el).value, lo = 1 - eps, hi = 1 + eps, eh = eps + 0.08;
      const cl = r => Math.min(hi, Math.max(lo, r));
      const obj = r => Math.min(r * A, cl(r) * A);
      const flows = r => !((A > 0 && r > hi) || (A < 0 && r < lo));
      const xs = []; for (let r = 0.4; r <= 1.7001; r += 0.005) xs.push(r);
      const vl = [{ x: lo, label: '1 − ε', color: K.lav }, { x: hi, label: '1 + ε', color: K.lav }, { x: rho, label: 'ρ', color: K.yellow }];
      const yr1 = A > 0 ? [0.2, 1.8] : [-1.8, -0.2];
      const c1 = chart({ W: 660, H: 250, B: 40, xr: [0.4, 1.7], yr: yr1, xticks: [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6], yticks: A > 0 ? [0.4, 0.8, 1.2, 1.6] : [-1.6, -1.2, -0.8, -0.4], xlabel: 'ratio ρ (new probability / old probability)', ylabel: 'objective J',
        series: [{ pts: xs.map(r => [r, r * A]), color: K.grey, width: 1.4, dash: '5 4' }, { pts: xs.map(r => [r, obj(r)]), color: K.orange, width: 3 }], vlines: vl, aria: 'PPO objective against the ratio' });
      // weight on grad log pi: d/dθ of the per-token objective = w * grad log pi
      const ppoW = r => (flows(r) ? A * r : 0), cispoW = r => A * Math.min(1 + eh, Math.max(1 - eps, r));
      const c2 = chart({ W: 660, H: 250, B: 40, xr: [0.4, 1.7], yr: [-1.8, 1.8], xticks: [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6], yticks: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], xlabel: 'ratio ρ', ylabel: 'weight on ∇ log π',
        series: [{ pts: xs.map(r => [r, A]), color: K.grey, width: 1.4, dash: '2 4' }, { pts: xs.map(r => [r, cispoW(r)]), color: K.white, width: 2, dash: '7 4' }, { pts: xs.map(r => [r, ppoW(r)]), color: K.orange, width: 3 }],
        vlines: vl, aria: 'Gradient weight of PPO and CISPO against the ratio' });
      $('#cl-chart', el).innerHTML = c1 + legend([{ color: K.orange, label: 'clipped objective min(ρA, clip(ρ)A)' }, { color: K.grey, label: 'unclipped ρA' }]) + c2 +
        legend([{ color: K.orange, label: 'PPO / GRPO: ρA, or 0 where clipped' }, { color: K.white, label: `CISPO: clip(ρ, 1 − ε, 1 + ε + 0.08)·A, never 0` }, { color: K.grey, label: 'REINFORCE: A (on-policy, no ratio)' }]);
      const region = rho < lo ? 1 : rho <= hi ? 2 : 3;
      const interp = region === 1 ? 'the action is less likely under the new policy than under the old' : region === 2 ? 'the action is about as likely as under the old policy' : 'the action is more likely under the new policy than under the old';
      const clippedTerm = region === 1 ? '(1 − ε)A' : region === 2 ? 'ρA' : '(1 + ε)A';
      const objTerm = flows(rho) ? 'ρA' : clippedTerm;
      const what = flows(rho) ? `normal policy-gradient update: ${A > 0 ? 'increase' : 'decrease'} the likelihood of the action` : `no update: the action is already ${A > 0 ? 'more' : 'less'} likely under the new policy, so the term is flat`;
      $('#cl-out', el).innerHTML = `<div class="big">${flows(rho) ? 'gradient flows' : 'gradient 0'}</div><dl>
        <dt>Case</dt><dd>${A > 0 ? 'A &gt; 0' : 'A &lt; 0'}, ${region === 1 ? 'ρ &lt; 1 − ε' : region === 2 ? '1 − ε ≤ ρ ≤ 1 + ε' : '1 + ε &lt; ρ'}</dd>
        <dt>Interpretation</dt><dd>${interp}</dd>
        <dt>Unclipped term</dt><dd>ρA = ${sg(rho * A)}</dd>
        <dt>Clipped term</dt><dd>${clippedTerm} = ${sg(cl(rho) * A)}</dd>
        <dt>Objective (the min)</dt><dd>${objTerm} = ${sg(obj(rho))}</dd>
        <dt>Gradient</dt><dd>${flows(rho) ? `∇(ρA) = ρA ∇ log π, weight ${sg(rho * A)}` : '0'}</dd>
        <dt>CISPO weight</dt><dd>${sg(cispoW(rho))} (never 0)</dd></dl>
        <p>What happens: ${what}. This is the book’s list for this case (pp. 69–70). The flat parts are exactly where the policy has already moved the action the way the advantage wants, past the edge of the trust region.</p>`;
    }
    $('#cl-eps', el).oninput = e => { $('#cl-eps-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    $('#cl-rho', el).oninput = e => { $('#cl-rho-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ GRPO's per-prompt weight (6.2.8)
  function grpo() {
    const el = $('#w-grpo'); if (!el || !D.weights) return;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Group size" data-seg="G"></div>
        <label for="gw-p">P(correct) for the prompt <input id="gw-p" type="range" min="0.01" max="0.99" step="0.01" value="0.1"><output id="gw-p-out">0.10</output></label>
      </div>
      <div class="split"><div class="scroll" id="gw-chart"></div><div class="readout" id="gw-out"></div></div>`);
    const Gsel = seg(el, 'G', [['8', 'G = 8'], ['4', 'G = 4'], ['16', 'G = 16']], () => draw());
    const advs = (k, G) => {           // advantages of a right and a wrong answer when k of G are right
      const m = k / G, sd = Math.sqrt(k * (G - k) / (G * (G - 1)));
      return { grpo: sd > 0 ? [(1 - m) / sd, -m / sd] : [0, 0], dr: [1 - m, -m], rloo: [1 - (k - 1) / (G - 1), -k / (G - 1)] };
    };
    function draw() {
      const G = +Gsel(), W = D.weights.w[String(G)], ps = D.weights.p, p = +$('#gw-p', el).value;
      const at = key => { const i = ps.findIndex(x => Math.abs(x - p) < 1e-9); return i >= 0 ? W[key][i] : NaN; };
      const top = Math.ceil(Math.max(...W.grpo) + 0.2);
      const yt = []; for (let v = 0; v <= top; v += top > 4 ? 1 : 0.5) yt.push(v);
      $('#gw-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [0, 1], yr: [0, top], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yticks: yt, xlabel: 'the prompt’s chance of a correct answer', ylabel: 'expected update ÷ true gradient',
        series: [{ pts: ps.map((x, i) => [x, W.rloo[i]]), color: K.rose, width: 2.6 }, { pts: ps.map((x, i) => [x, W.dr_grpo[i]]), color: K.lav, width: 2.2, dash: '7 4' }, { pts: ps.map((x, i) => [x, W.grpo[i]]), color: K.orange, width: 2.8 }],
        vlines: [{ x: p, label: 'p', color: K.yellow }], aria: 'Per-prompt weight of three advantage estimators' }) +
        legend([{ color: K.rose, label: 'RLOO: exactly 1, unbiased' }, { color: K.lav, label: 'Dr. GRPO: (G − 1)/G everywhere' }, { color: K.orange, label: 'GRPO: depends on the prompt' }]);
      const k = Math.min(G - 1, Math.max(1, Math.round(p * G))), a = advs(k, G);
      $('#gw-out', el).innerHTML = `<div class="big">${at('grpo').toFixed(2)}× <span style="font-size:0.5em;color:var(--muted)">GRPO’s push on this prompt</span></div><dl>
        <dt>RLOO</dt><dd>${at('rloo').toFixed(3)}×</dd><dt>Dr. GRPO</dt><dd>${at('dr_grpo').toFixed(3)}×</dd>
        <dt>Typical group: ${k} of ${G} right</dt><dd>right answer: GRPO ${sg(a.grpo[0], 2)}, Dr. GRPO ${sg(a.dr[0], 2)}, RLOO ${sg(a.rloo[0], 2)}<br>wrong answer: GRPO ${sg(a.grpo[1], 2)}, Dr. GRPO ${sg(a.dr[1], 2)}, RLOO ${sg(a.rloo[1], 2)}</dd>
        <dt>All-equal groups</dt><dd>${(100 * (p ** G + (1 - p) ** G)).toFixed(1)}% of the time: no signal</dd></dl>
        <p>The curve is the expected update for one prompt with 0/1 rewards, divided by the true gradient of that prompt’s success rate, summed exactly over the number of right answers in the group (<code>checks/ch06a_pg.py</code>, part I; a Monte Carlo run of 200,000 groups at G = 8, p = 0.1 gives ${D.weights.mc_check[0].toFixed(3)} against the exact ${D.weights.mc_check[1].toFixed(3)}). RLOO is unbiased for every prompt. GRPO pushes every prompt harder, and pushes prompts near 0% or 100% hardest.</p>`;
    }
    $('#gw-p', el).oninput = e => { $('#gw-p-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ measured: cosine with the true gradient (6.2.11)
  function cosine() {
    const el = $('#w-cos'); if (!el || !D.cosine) return;
    const C = D.cosine;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Batch" data-seg="batch"></div></div>
      <div class="split"><div class="scroll" id="cs-chart"></div><div class="readout" id="cs-out"></div></div>`);
    const batch = seg(el, 'batch', [['scores', 'reward-model scores'], ['verifier', 'verifier, 0/1']], () => draw());
    const S = [['none', 'no baseline (R itself)', K.grey, null], ['rloo', 'RLOO', K.rose, null], ['dr_grpo', 'Dr. GRPO', K.lav, '7 5'], ['grpo', 'GRPO', K.orange, null]];
    function draw() {
      const B = C.batches[batch()];
      $('#cs-chart', el).innerHTML = chart({ W: 660, H: 380, xlog: true, xr: [2, 64], xticks: C.G, xfmt: v => String(v), yr: [0.2, 1], yticks: [0.2, 0.4, 0.6, 0.8, 1], xlabel: 'G, completions per prompt (log scale)', ylabel: 'mean cosine with the true gradient',
        series: S.map(([k, , col, dash]) => ({ pts: C.G.map((g, i) => [g, B.cos[k][i]]), color: col, width: k === 'dr_grpo' ? 2 : 2.6, dash, points: k !== 'dr_grpo' })), aria: 'Cosine between the batch update and the exact gradient' }) +
        legend(S.map(([, label, color]) => ({ color, label })));
      const i8 = C.G.indexOf(8), pr = B.paired[i8];
      $('#cs-out', el).innerHTML = `<div class="big">${B.cos.rloo[i8].toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">RLOO at G = 8</span></div><dl>
        <dt>At G = 8</dt><dd>no baseline ${B.cos.none[i8].toFixed(3)}, Dr. GRPO ${B.cos.dr_grpo[i8].toFixed(3)}, GRPO ${B.cos.grpo[i8].toFixed(3)}</dd>
        <dt>Paired, G = 8</dt><dd>RLOO − none ${sg(pr.rloo_minus_none)} ± ${pr.se2.toFixed(3)}<br>GRPO − RLOO ${sg(pr.grpo_minus_rloo, 4)} ± ${pr.se.toFixed(4)}</dd>
        <dt>All-equal groups</dt><dd>${C.G.map((g, i) => `G=${g}: ${(100 * B.zero_frac[i]).toFixed(0)}%`).join(', ')}</dd>
        <dt>Relative MSE, no baseline / RLOO</dt><dd>${C.G.map((g, i) => `G=${g}: ${B.rel_mse.none[i].toFixed(2)} / ${B.rel_mse.rloo[i].toFixed(2)}`).join('<br>')}</dd></dl>
        <p>${C.draws.toLocaleString('en-US')} batches per point, 16 prompts × 8 answers each, the same draws for all four estimators. ${batch() === 'scores' ? `Rewards are fixed scores in [0, 1] (batch mean ${B.mean_reward.toFixed(2)}); without a baseline every answer looks like good news.` : 'Three of eight answers are correct; prompts range from 3% to 97% success.'} Dr. GRPO lies exactly on RLOO.</p>`;
    }
    draw();
  }

  function all() { baseline(); clip(); grpo(); cosine(); }
  try { all(); } catch (e) { console.error('[ch06a widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
