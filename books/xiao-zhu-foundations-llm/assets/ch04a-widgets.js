/* Xiao & Zhu, Chapter 4 Sections 4.1-4.3 — interactive figures and measured charts. Data: window.CH04A (assets/ch04a-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH04A || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i${i.dash ? ' style="background:repeating-linear-gradient(90deg,currentColor 0 5px,transparent 5px 9px)"' : ''}></i>${i.label}</span>`).join('')}</p>`;
  const m = v => (v < 0 ? '−' : '') + Math.abs(v);
  const fx = (v, n = 2) => (v < -0.5 * 10 ** -n ? '−' : '') + Math.abs(v).toFixed(n);
  const sup = n => String(n).replace(/-/g, '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
  const sci = v => { if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); return `${(v / 10 ** e).toFixed(1)} × 10${sup(e)}`; };
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ numbers in the prose, from the data file
  function fillNumbers() {
    document.querySelectorAll('[data-d]').forEach(sp => {
      let v = D;
      for (const k of sp.dataset.d.split('/')) { if (v == null) break; v = v[k]; }
      if (typeof v !== 'number') { console.error('[ch04a] no data for', sp.dataset.d); return; }
      const f = sp.dataset.f;
      sp.textContent = f === 'pct1' ? (100 * v).toFixed(1) + '%' : f === 'sci' ? sci(v) : f === 'neg2' ? fx(-v) : f === '6' ? fx(v, 6) : f === '2' ? fx(v) : String(v);
    });
  }

  // ------------------------------------------------------------------ variance of the estimators (block B)
  function variance() {
    const el = $('#w-variance'); if (!el || !D.pg) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Reward" data-seg="case"></div></div>
      <div class="split"><div class="scroll" id="var-chart"></div><div class="readout" id="var-out"></div></div>
      <p class="src">Exact enumeration over all 27 responses of a 3-token, length-3 token MDP whose policy conditions on the whole prefix (13 states × 3 logits, random). Rewards are drawn around +2. <code>checks/ch04a_identities.py</code> block B; log <code>data/ch04a-identities-2026-11-29.txt</code>.</p>`);
    const NAMES = [['R', 'whole return R(τ)', '(4.24)'], ['R_minus_b', 'R(τ) − b, b = J', '(4.25)'], ['to_go', 'reward-to-go', '(4.26)'], ['to_go_minus_V', 'reward-to-go − V(s_t)', '(4.27)'], ['td', 'TD error with true V', '(4.31)']];
    const which = seg(el, 'case', [['dense', 'dense rewards: every token rewarded'], ['sparse', 'sparse rewards: only the last token, as in RLHF']], draw);
    function draw() {
      const c = which(), v = D.pg[c], base = v.R, W = 640, rowH = 54, L = 210, H = NAMES.length * rowH + 40, sx = x => L + x * (W - L - 70);
      let g = `<line x1="${L}" x2="${L}" y1="10" y2="${H - 26}" stroke="#555"/>`;
      [0, 0.25, 0.5, 0.75, 1].forEach(x => { g += `<line x1="${sx(x)}" x2="${sx(x)}" y1="10" y2="${H - 26}" stroke="#1d2029"/><text x="${sx(x)}" y="${H - 8}" text-anchor="middle">${x}</text>`; });
      NAMES.forEach(([k, label, eq], i) => {
        const y = 18 + i * rowH, f = v[k] / base;
        g += `<text x="${L - 10}" y="${y + 14}" text-anchor="end" style="fill:#ddd">${label}</text><text x="${L - 10}" y="${y + 31}" text-anchor="end">${eq}</text>`;
        g += `<rect x="${L}" y="${y + 4}" width="${Math.max(1.5, sx(f) - L)}" height="26" fill="${k === 'R' ? K.grey : K.gold}" opacity="0.8"/>`;
        g += `<text x="${sx(f) + 6}" y="${y + 22}" style="fill:#ddd">${f.toFixed(3)}</text>`;
      });
      $('#var-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Variance of five policy-gradient estimators">${g}</svg><p class="src" style="text-align:center">variance as a fraction of plain REINFORCE’s</p>`;
      $('#var-out', el).innerHTML = `<div class="big">${(v.R / v.td).toFixed(0)}× <span style="font-size:0.5em;color:var(--muted)">less variance with the TD error</span></div><dl>
        ${NAMES.map(([k, label]) => `<dt>${label}</dt><dd>${v[k].toFixed(3)}</dd>`).join('')}
        <dt>largest |mean − ∇J|</dt><dd>${sci(D.pg_bias)}</dd></dl>
        <p>${c === 'dense' ? 'With every token rewarded, dropping past rewards (reward-to-go) removes about half the variance, and a baseline removes far more, because the rewards average about +2.' : 'With one reward at the end, the reward-to-go of every token is the whole return: the third bar (reward-to-go) is exactly as long as the first. A baseline helps (even a constant one); dropping past rewards does not.'} The variance is the trace of the covariance of one sample’s gradient; a batch of <i>n</i> samples divides it by <i>n</i>.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ E1: four weightings, trained
  function e1() {
    const el = $('#w-e1'); if (!el || !D.e1) return;
    const C4 = [['R', 'return R (4.24)', K.grey], ['R+5', 'return R + 5', K.red], ['R-b', 'R + 5 − batch mean (4.25)', K.gold], ['td', 'TD error from a value model, R + 5 (4.31)', K.teal]];
    const n = D.e1.R.mean.length;
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 360, xr: [0, n], xticks: [0, 10, 20, 30, 40], yr: [-0.2, 1.6], yticks: [0, 0.4, 0.8, 1.2, 1.6], xlabel: 'batches of 256 responses', ylabel: 'reward-model score',
      series: C4.map(([k, , c]) => ({ pts: D.e1[k].mean.map((v, i) => [i, v]), color: c, width: 2.4 })), aria: 'Reward-model score during training, four weightings' })}</div></div>
      ${legend(C4.map(([, l, c]) => ({ color: c, label: l })))}
      <p class="src">Toy pipeline of Section 4.3.3, β = 0, one Adam step (lr 2 × 10⁻³) per batch, mean of 5 seeds. All runs start from the same SFT model; “+ 5” adds a constant the Bradley–Terry reward model cannot detect. The grey curve lies under the gold one. <code>checks/ch04a_rlhf.py</code> E1.</p>`);
    const t = $('#t-e1');
    if (t && D.e1_paired) {
      const P = D.e1_paired;
      t.innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>Weighting</th><th>Mean score, 40 batches</th><th>Paired difference</th><th>against</th></tr></thead><tbody>
        <tr><td>return R + 5</td><td>${fx(D.e1['R+5'].end[0])} ± ${fx(D.e1['R+5'].end[1], 3)}</td><td>—</td><td></td></tr>
        <tr><td>return R</td><td>${fx(D.e1.R.end[0])} ± ${fx(D.e1.R.end[1], 3)}</td><td>+${fx(P['R - R+5'][0])} ± ${fx(P['R - R+5'][1])}</td><td>R + 5</td></tr>
        <tr><td>R + 5 − batch mean</td><td>${fx(D.e1['R-b'].end[0])} ± ${fx(D.e1['R-b'].end[1], 3)}</td><td>+${fx(P['R-b - R+5'][0])} ± ${fx(P['R-b - R+5'][1])}</td><td>R + 5</td></tr>
        <tr><td>TD error, value model</td><td>${fx(D.e1.td.end[0])} ± ${fx(D.e1.td.end[1], 3)}</td><td>${fx(P['td - R-b'][0])} ± ${fx(P['td - R-b'][1])}</td><td>batch mean</td></tr>
      </tbody></table></div>
      <p class="src">± is the standard error over 5 seeds; the paired column compares runs that share a seed, prompts and starting model.</p>
      <p>The constant 5 slows learning by about half: same expected gradient, more noise. Subtracting the batch mean removes it completely, and comes within ${fx(P['R-b - R'][0], 3)} ± ${fx(P['R-b - R'][1], 3)} of the run without the offset (the reward model was already centred on the SFT policy, which is itself a baseline). The value model did <em>worse</em> than the batch mean here, by ${fx(-P['td - R-b'][0])} ± ${fx(P['td - R-b'][1])}. The enumeration above says the TD error with the <em>true</em> <i>V</i> has the lowest variance; a learned critic, warmed up on the SFT policy and lagging behind a policy that changes every batch, gives biased advantages: a likely reason, not one isolated here. Critic-free methods (Since the book) avoid that cost altogether.</p>`;
    }
  }

  // ------------------------------------------------------------------ Bradley-Terry explorer
  function bt() {
    const el = $('#w-bt'); if (!el) return;
    body(el, `<div class="row">
        <label for="bt-a"><span>r(x, y<sub>a</sub>)</span> <input id="bt-a" type="range" min="-4" max="4" step="0.1" value="1.3"><output id="bt-a-o"></output></label>
        <label for="bt-b"><span>r(x, y<sub>b</sub>)</span> <input id="bt-b" type="range" min="-4" max="4" step="0.1" value="-0.4"><output id="bt-b-o"></output></label>
        <button type="button" class="btn" id="bt-shift">Add 7 to both</button></div>
      <div class="split"><div class="scroll" id="bt-chart"></div><div class="readout" id="bt-out"></div></div>
      ${legend([{ color: K.gold, label: 'Pr(y<sub>a</sub> ≻ y<sub>b</sub>) = Sigmoid(r<sub>a</sub> − r<sub>b</sub>)' }, { color: K.red, label: 'loss −log Pr, when people preferred y<sub>a</sub>' }])}`);
    let shift = 0;
    const sig = d => 1 / (1 + Math.exp(-d));
    function draw() {
      const a = +$('#bt-a', el).value, b = +$('#bt-b', el).value, d = a - b, p = sig(d), L = -Math.log(p);
      $('#bt-a-o', el).textContent = fx(a + shift, 1); $('#bt-b-o', el).textContent = fx(b + shift, 1);
      const xs = Array.from({ length: 161 }, (_, i) => -8 + i / 10);
      $('#bt-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [-8, 8], yr: [0, 4], xticks: [-8, -4, 0, 4, 8], yticks: [0, 1, 2, 3, 4], xlabel: 'r<tspan baseline-shift="sub" font-size="9">a</tspan> − r<tspan baseline-shift="sub" font-size="9">b</tspan>', ylabel: 'probability or loss', xfmt: m, aria: 'Bradley–Terry probability and loss',
        series: [{ pts: xs.map(x => [x, sig(x)]), color: K.gold, width: 2.6 }, { pts: xs.map(x => [x, -Math.log(sig(x))]), color: K.red, width: 2.2 }, { pts: [[d, p], [d, p]], color: K.yellow, points: true, width: 0 }, { pts: [[d, L], [d, L]], color: K.yellow, points: true, width: 0 }],
        vlines: [{ x: d, label: `Δ = ${fx(d)}`, color: K.yellow }] });
      $('#bt-out', el).innerHTML = `<div class="big">${p.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">probability that y<sub>a</sub> is preferred</span></div><dl>
        <dt>scores</dt><dd>${fx(a + shift)} and ${fx(b + shift)}${shift ? ' (shifted by +7)' : ''}</dd>
        <dt>difference Δ</dt><dd>${fx(d)}</dd>
        <dt>loss −log p</dt><dd>${L.toFixed(3)}${L > 4 ? ' (off top of plot)' : ''}</dd>
        <dt>∂loss/∂r<sub>a</sub>, ∂loss/∂r<sub>b</sub></dt><dd>${fx(-(1 - p), 3)}, +${(1 - p).toFixed(3)}</dd></dl>
        <p>${shift ? 'Both scores moved by 7 and nothing else did. The data constrain differences only, so a reward model’s zero is arbitrary.' : d < 0 ? 'The model currently prefers the response people rejected. The loss is large and the gradient close to its maximum of 1 per pair.' : 'A pair the model already ranks confidently teaches it little: the gradient is 1 − p.'}</p>`;
    }
    ['#bt-a', '#bt-b'].forEach(id => { $(id, el).oninput = draw; });
    $('#bt-shift', el).onclick = () => { shift = shift ? 0 : 7; $('#bt-shift', el).textContent = shift ? 'Remove the shift' : 'Add 7 to both'; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ importance sampling (block C)
  function is() {
    const el = $('#w-is'); if (!el || !D.is) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div>
      <div class="split"><div class="scroll" id="is-chart"></div><div class="readout" id="is-out"></div></div>
      <p class="src">Exact computation on the 27-response MDP: the policy moves along a fixed random direction away from the sampling policy, and each quantity is summed over all responses. <code>checks/ch04a_identities.py</code> block C.</p>`);
    const c = D.is, kmax = Math.ceil(c[c.length - 1].kl * 10) / 10;
    const which = seg(el, 'm', [['ess', 'effective sample size'], ['w', 'largest weight'], ['var', 'variance of one sample']], draw);
    function draw() {
      const k = which(), last = c[c.length - 1];
      const o = k === 'ess' ? { yr: [0, 1], yticks: [0, 0.25, 0.5, 0.75, 1], ylabel: 'ESS per sample', series: [{ pts: c.map(q => [q.kl, q.ess]), color: K.gold, width: 2.6, points: true }] }
        : k === 'w' ? { yr: [0, 25], yticks: [0, 5, 10, 15, 20, 25], ylabel: 'largest ratio Pr<tspan baseline-shift="sub" font-size="9">θ</tspan> / Pr<tspan baseline-shift="sub" font-size="9">ref</tspan>', series: [{ pts: c.map(q => [q.kl, q.max_w]), color: K.red, width: 2.6, points: true }] }
          : { yr: [0, 4.5], yticks: [0, 1, 2, 3, 4], ylabel: 'variance of one estimate of J', series: [{ pts: c.map(q => [q.kl, q.var_on]), color: K.teal, width: 2.4, points: true }, { pts: c.map(q => [q.kl, q.var_is]), color: K.red, width: 2.4, points: true }] };
      $('#is-chart', el).innerHTML = chart(Object.assign({ W: 620, H: 340, xr: [0, kmax], xticks: [0, 0.3, 0.6, 0.9, 1.2].filter(x => x <= kmax), xlabel: 'KL(π<tspan baseline-shift="sub" font-size="9">θ</tspan> ‖ π<tspan baseline-shift="sub" font-size="9">ref</tspan>) of the whole response', aria: 'Importance sampling quality against KL' }, o)) +
        (k === 'var' ? legend([{ color: K.teal, label: 'fresh sample from π_θ' }, { color: K.red, label: 'reused sample from π_ref, reweighted (4.47)' }]) : '');
      $('#is-out', el).innerHTML = `<div class="big">${last.ess.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">effective samples per sample, at KL ${last.kl.toFixed(2)}</span></div><dl>
        <dt>at KL 0.24</dt><dd>ESS ${c[5].ess.toFixed(2)}, largest weight ${c[5].max_w.toFixed(1)}</dd>
        <dt>at KL ${last.kl.toFixed(2)}</dt><dd>ESS ${last.ess.toFixed(2)}, largest weight ${last.max_w.toFixed(1)}</dd>
        <dt>variance, reused / fresh</dt><dd>${(c[5].var_is / c[5].var_on).toFixed(1)}× at KL 0.24, ${(last.var_is / last.var_on).toFixed(1)}× at ${last.kl.toFixed(2)}</dd></dl>
        <p>The reweighted estimate stays unbiased, but its variance grows quickly as the policy moves: by a KL of 1.2, one reused sample is worth a quarter of a fresh one, and the largest weight has passed 20. That is the reason for clipping the ratio and for refreshing the sampling policy every batch.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ the clipped objective (block D)
  function clip() {
    const el = $('#w-clip'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Sign of the advantage" data-seg="a"></div>
        <label for="cl-e">ε <input id="cl-e" type="range" min="0.05" max="0.4" step="0.01" value="0.2"><output id="cl-e-o"></output></label>
        <label for="cl-r">ratio <input id="cl-r" type="range" min="0.3" max="1.8" step="0.01" value="0.65"><output id="cl-r-o"></output></label></div>
      <div class="split"><div class="scroll" id="cl-chart"></div><div class="readout" id="cl-out"></div></div>
      ${legend([{ color: K.teal, label: 'PPO: min(r·A, clip(r)·A)' }, { color: K.red, label: 'as printed (4.50): min(r, clip(r))·A', dash: true }, { color: K.grey, label: 'unclipped r·A' }])}
      <p class="src">One token’s contribution to the objective being maximised, against its ratio r = π<sub>θ</sub>/π<sub>old</sub>, for |A| = 1. Flat means no gradient. The same two functions are tabulated in <code>checks/ch04a_identities.py</code> block D.</p>`);
    const sgnA = seg(el, 'a', [['-1', 'advantage A < 0'], ['1', 'advantage A > 0']], draw);
    const cl = (r, e) => Math.min(Math.max(r, 1 - e), 1 + e);
    function draw() {
      const A = +sgnA(), e = +$('#cl-e', el).value, r = +$('#cl-r', el).value;
      $('#cl-e-o', el).textContent = e.toFixed(2); $('#cl-r-o', el).textContent = r.toFixed(2);
      const ppo = q => Math.min(q * A, cl(q, e) * A), book = q => Math.min(q, cl(q, e)) * A;
      const xs = Array.from({ length: 171 }, (_, i) => 0.2 + i / 100);
      const slope = f => (f(r + 1e-4) - f(r - 1e-4)) / 2e-4;
      $('#cl-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [0.2, 1.9], yr: A > 0 ? [0, 2] : [-2, 0], xticks: [0.2, 0.6, 1, 1.4, 1.8], yticks: A > 0 ? [0, 0.5, 1, 1.5, 2] : [-2, -1.5, -1, -0.5, 0], xlabel: 'ratio r', ylabel: 'objective', yfmt: m, aria: 'Clipped objective',
        series: [{ pts: xs.map(q => [q, q * A]), color: K.grey, width: 1.2 }, { pts: xs.map(q => [q, ppo(q)]), color: K.teal, width: 3 }, { pts: xs.map(q => [q, book(q)]), color: K.red, width: 2.4, dash: '7 5' }],
        vlines: [{ x: 1 - e, label: '1 − ε', color: '#777' }, { x: 1 + e, label: '1 + ε', color: '#777' }, { x: r, label: '', color: K.yellow }] });
      const sp = slope(ppo), sb = slope(book), valSame = Math.abs(ppo(r) - book(r)) < 1e-9, atEdge = A < 0 && (Math.abs(r - (1 - e)) < 1e-9 || Math.abs(r - (1 + e)) < 1e-9), same = valSame && Math.abs(sp - sb) < 1e-6;
      const why = A > 0 ? 'For a good token the two rules are the same function: the ratio may rise to 1 + ε and no further, and falling ratios are always corrected.'
        : atEdge ? 'At the edge of the band the two values agree, while the one-sided slopes part.'
          : r < 1 - e ? 'This bad token’s probability has already fallen below 1 − ε. PPO stops pushing it; the printed rule keeps pushing it down, without limit.'
            : r > 1 + e ? 'This bad token became <em>more</em> likely than when it was sampled. PPO keeps pulling it back; the printed rule has gone flat and lets it stay.'
              : 'Inside the band the two rules agree. Move the ratio outside [1 − ε, 1 + ε] to see them part.';
      $('#cl-out', el).innerHTML = `<div class="big" style="color:${same ? 'var(--fg)' : 'var(--red)'}">${same ? 'agree' : 'disagree'}</div><dl>
        <dt>PPO value, slope</dt><dd>${fx(ppo(r), 3)}, ${fx(sp, 2)}${Math.abs(sp) < 1e-6 ? ' (no gradient)' : ''}</dd>
        <dt>printed value, slope</dt><dd>${fx(book(r), 3)}, ${fx(sb, 2)}${Math.abs(sb) < 1e-6 ? ' (no gradient)' : ''}</dd></dl><p>${why}</p>`;
    }
    ['#cl-e', '#cl-r'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ the toy pipeline (E2-E4)
  function rlhf() {
    const el = $('#w-rlhf'); if (!el || !D.e2) return;
    const betas = [['0.0', 'β = 0', K.red], ['0.05', 'β = 0.05', K.orange], ['0.1', 'β = 0.1', K.gold], ['0.2', 'β = 0.2', K.green], ['0.5', 'β = 0.5', K.blue]];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div>
        <label><input type="checkbox" id="rl-e3"> the penalty as a loss term (4.56), β = 0.05</label></div>
      <div class="split"><div class="scroll" id="rl-chart"></div><div class="readout" id="rl-out"></div></div><div id="rl-leg"></div>
      <p class="src">Mean of 5 seeds; every run starts from the same SFT model and uses the same reward model. PPO with the clip of Schulman et al., ε = 0.2, 4 epochs of 4 minibatches per batch of 256, Adam lr 10⁻⁴, TD advantages from a value model, penalty per token in the reward. “True reward” is the hidden scorer that labelled the preferences; the policy never sees it. <code>checks/ch04a_rlhf.py</code> E2–E4, about three minutes on a laptop CPU.</p>`);
    const which = seg(el, 'm', [['true', 'true reward'], ['proxy', 'reward-model score'], ['kl', 'KL from the reference'], ['front', 'true reward against KL'], ['e4', 'clip: printed vs PPO']], draw);
    const it = i => 2 * i;
    function draw() {
      const k = which(), e3Box = $('#rl-e3', el);
      e3Box.disabled = k === 'e4';
      const e3 = k !== 'e4' && e3Box.checked;
      const sft = D.setup.sft_R;
      let o, leg;
      if (k === 'e4') {
        const E = D.e4;
        o = { xr: [0, 200], xticks: [0, 50, 100, 150, 200], yr: [0, 3], yticks: [0, 1, 2, 3], xlabel: 'batch', ylabel: 'true reward',
          series: [{ pts: E.ppo.true.map((v, i) => [it(i), v]), color: K.teal, width: 2.4 }, { pts: E.book.true.map((v, i) => [it(i), v]), color: K.red, width: 2.4, dash: '7 5' }],
          hlines: [{ y: sft, label: `SFT model ${sft.toFixed(2)}`, color: '#888' }] };
        leg = legend([{ color: K.teal, label: 'PPO clip' }, { color: K.red, label: 'clip as printed (4.50)', dash: true }]) + '<p class="src">β = 0.05, 8 epochs per batch and lr 10⁻³, so that clipping is active.</p>';
      } else if (k === 'front') {
        o = { xr: [0, 7], xticks: [0, 1, 2, 3, 4, 5, 6, 7], yr: [0.5, 3], yticks: [1, 1.5, 2, 2.5, 3], xlabel: 'KL(π<tspan baseline-shift="sub" font-size="9">θ</tspan> ‖ π<tspan baseline-shift="sub" font-size="9">ref</tspan>), nats per response', ylabel: 'true reward',
          series: betas.map(([b, , c]) => ({ pts: D.e2[b].kl.map((x, i) => [x, D.e2[b].true[i]]), color: c, width: 2.2 })).concat(e3 ? [{ pts: D.e3.kl.map((x, i) => [x, D.e3.true[i]]), color: K.pink, width: 2, dash: '5 4' }] : []),
          hlines: [{ y: sft, label: `SFT model ${sft.toFixed(2)}`, color: '#888' }] };
      } else {
        const ax = { true: { yr: [0.5, 3], yticks: [1, 1.5, 2, 2.5, 3], ylabel: 'true reward' }, proxy: { yr: [-0.2, 1.8], yticks: [0, 0.5, 1, 1.5], ylabel: 'reward-model score' }, kl: { yr: [0, 7], yticks: [0, 1, 2, 3, 4, 5, 6, 7], ylabel: 'KL from reference, nats' } }[k];
        o = Object.assign({ xr: [0, 200], xticks: [0, 50, 100, 150, 200], xlabel: 'batch',
          series: betas.map(([b, , c]) => ({ pts: D.e2[b][k].map((v, i) => [it(i), v]), color: c, width: 2.2 })).concat(e3 ? [{ pts: D.e3[k].map((v, i) => [it(i), v]), color: K.pink, width: 2, dash: '5 4' }] : []),
          hlines: k === 'true' ? [{ y: sft, label: `SFT model ${sft.toFixed(2)}`, color: '#888' }, { y: 5, label: '', color: '#444' }] : [] }, ax);
      }
      if (!leg) leg = legend(betas.map(([, l, c]) => ({ color: c, label: l })).concat(e3 ? [{ color: K.pink, label: 'penalty as a loss term, β = 0.05', dash: true }] : []));
      $('#rl-chart', el).innerHTML = chart(Object.assign({ W: 620, H: 360, aria: 'Toy RLHF training curves' }, o));
      $('#rl-leg', el).innerHTML = leg;
      const rows = betas.map(([b, l]) => { const E = D.e2[b].end; return `<tr><td>${l}</td><td>${fx(E.proxy[0])}</td><td>${fx(E.true[0])} ± ${fx(E.true[1], 2)}</td><td>${fx(E.kl[0])}</td></tr>`; }).join('') +
        `<tr><td>loss term, 0.05</td><td>${fx(D.e3.end.proxy[0])}</td><td>${fx(D.e3.end.true[0])} ± ${fx(D.e3.end.true[1], 2)}</td><td>${fx(D.e3.end.kl[0])}</td></tr>`;
      $('#rl-out', el).innerHTML = `<div class="big">${fx(D.e2['0.2'].end.true[0])} <span style="font-size:0.5em;color:var(--muted)">best true reward at the end, β = 0.2 (SFT: ${sft.toFixed(2)}, best possible: 5)</span></div>
        <div class="tablewrap"><table class="data"><thead><tr><th>last 20 batches</th><th>RM</th><th>true</th><th>KL</th></tr></thead><tbody>${rows}</tbody></table></div>
        <p>${k === 'proxy' ? 'The score the policy is trained on rises for every β, highest with no penalty.' : k === 'kl' ? 'The penalty in the reward holds the policy closer to the reference; the dashed loss-term version (tick the box) tracks β = 0.' : k === 'front' ? 'All runs trace one curve: true reward rises with the first nats of KL, peaks, and falls as the policy exploits the reward model. β sets where on the curve a run stops.' : k === 'e4' ? 'With aggressive updates, the printed clip drifts further and ends lower (see the note below).' : `With no penalty the true reward peaks at ${fx(D.e2['0.0'].peak[0])} after ${D.e2['0.0'].peak[1]} batches and ends at ${fx(D.e2['0.0'].end.true[0])}, below the SFT model.`}</p>`;
    }
    $('#rl-e3', el).onchange = draw;
    draw();
  }

  function all() { fillNumbers(); variance(); e1(); bt(); is(); clip(); rlhf(); }
  try { all(); } catch (e) { console.error('[ch04a widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
  })();
  Companion.applyOnly();
})();
