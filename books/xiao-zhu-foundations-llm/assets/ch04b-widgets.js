/* Xiao & Zhu, Sections 4.4-4.5 — interactive and measured figures. Data: window.CH04B (assets/ch04b-data.js),
 * written by checks/ch04b_data.py from checks/ch04b_identities.py (laptop) and checks/ch04b_box.py (the box). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH04B || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', goldE: '#C78D46', red: '#FC6255', rose: '#ECABC1', lav: '#CAA3E8', yellow: '#F4D345' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i${i.dash ? ' style="background:repeating-linear-gradient(90deg,currentColor 0 5px,transparent 5px 8px)"' : ''}></i>${i.label}</span>`).join('')}</p>`;
  const pct = v => (100 * v).toFixed(0) + '%';
  const sgn = (v, d) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${l}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  // Standard normal density and CDF on a grid, for best-of-N.
  const GRID = (() => { const xs = [], dx = 0.004; for (let x = -9; x <= 9; x += dx) xs.push(x); const phi = xs.map(x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)); let c = 0; const Phi = phi.map(p => (c += p * dx)); return { xs, phi, Phi, dx }; })();
  const emax = n => GRID.xs.reduce((a, x, i) => a + n * x * GRID.phi[i] * Math.pow(GRID.Phi[i], n - 1), 0) * GRID.dx;

  // ------------------------------------------------------------------ pointwise against pairwise (4.4.1.1)
  function pointPair() {
    const el = $('#w-pointpair'), B = D.B; if (!el || !B) return;
    const xs = B.spreads, r = B.res;
    const P = xs.map(s => [s, r[s.toFixed(1)].pointwise]), Q = xs.map(s => [s, r[s.toFixed(1)].pairwise]);
    body(el, `<div class="split"><div class="scroll">${chart({ W: 620, H: 360, xr: [0, 4], yr: [0.8, 1], xticks: [0, 0.5, 1, 2, 4], yticks: [0.8, 0.85, 0.9, 0.95, 1], yfmt: pct,
      xlabel: 'spread of annotator offsets (standard deviation)', ylabel: 'held-out ranking accuracy', aria: 'Pointwise against pairwise supervision',
      series: [{ pts: P, color: K.gold, points: true, width: 2.2 }, { pts: Q, color: K.teal, points: true, width: 2.2 }] })}
      ${legend([{ color: K.gold, label: 'pointwise: regress on ratings (4.62)' }, { color: K.teal, label: 'pairwise: Bradley–Terry on comparisons' }])}</div>
      <div class="readout"><dl>${xs.map(s => { const v = r[s.toFixed(1)]; return `<dt>offset sd ${s}</dt><dd>${(100 * v.diff >= 0 ? '+' : '−') + Math.abs(100 * v.diff).toFixed(1)} ± ${(100 * v.diff_se).toFixed(1)} points</dd>`; }).join('')}</dl>
      <p>Pairwise minus pointwise accuracy, paired over the same ${B.seeds} random problems (± one standard error). Each method gets ${B.labels} labels from ${B.annotators} annotators who rate on their own scale and offset. A comparison by one annotator cancels that annotator’s offset; a rating keeps it.</p></div></div>
      <p class="src">checks/ch04b_identities.py, part B: linear reward on ${B.dim} features, ratings = scale × true reward + offset + noise. Log: data/ch04b-identities-2026-11-29.txt.</p>`);
  }

  // ------------------------------------------------------------------ the centring term of (4.63)
  function centre() {
    const el = $('#w-centre'), Cc = D.C; if (!el || !Cc) return;
    body(el, `<div class="row"><label for="ce-eta">η <input id="ce-eta" type="range" min="0" max="0.3" step="0.01" value="0.1"><output id="ce-eta-out">0.10</output></label>
      <div class="seg" role="group" aria-label="Sign of the term" data-seg="sign"></div></div>
      <div class="split"><div class="scroll" id="ce-chart"></div><div class="readout" id="ce-out"></div></div>`);
    const sign = seg(el, 'sign', [['+', '+ η (r_a + r_b)²: pulls toward 0'], ['-', '− η (r_a + r_b)²: sign as printed']], draw);
    function draw() {
      const eta = +$('#ce-eta', el).value, sg = sign() === '+' ? 1 : -1, ra = Cc.ra, rb = Cc.rb;
      const cs = []; for (let c = -4; c <= 4.0001; c += 0.05) cs.push(c);
      const Lp = c => -Math.log(1 / (1 + Math.exp(-(ra - rb))));
      const L = c => Lp(c) + sg * eta * Math.pow(ra + rb + 2 * c, 2);
      const ys = cs.map(L), lo = Math.min(-2, Math.floor(Math.min(...ys))), hi = Math.max(3, Math.ceil(Math.max(...ys)));
      $('#ce-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [-4, 4], yr: [lo, hi], xticks: [-4, -2, 0, 2, 4], yticks: [lo, 0, hi], xlabel: 'shift c added to both rewards', ylabel: 'loss',
        series: [{ pts: cs.map(c => [c, Lp(c)]), color: K.grey, width: 2 }, { pts: cs.map(c => [c, L(c)]), color: sg > 0 ? K.teal : K.red, width: 2.6 }], aria: 'Loss against a common shift' })
        + legend([{ color: K.grey, label: 'Bradley–Terry alone: flat' }, { color: sg > 0 ? K.teal : K.red, label: 'with the squared-sum term' }]);
      const cmin = -(ra + rb) / 2;
      $('#ce-out', el).innerHTML = `<dl><dt>pair</dt><dd>r_a = ${ra}, r_b = ${rb}</dd><dt>Bradley–Terry loss</dt><dd>${Lp(0).toFixed(4)} for every c</dd>
        <dt>${sg > 0 ? 'minimum' : 'minimum'}</dt><dd>${eta === 0 ? 'none: every c is as good' : sg > 0 ? `at c = ${sgn(cmin, 2)}, where r_a + r_b = 0` : 'none: the loss falls without bound as |c| grows'}</dd></dl>
        <p>The pairwise loss sees only r_a − r_b, so a constant added to every reward is invisible to it: the reward model is <i>underdetermined</i>. The squared sum, added with a plus sign, pins the pair’s rewards around 0. With the minus sign of the printed (4.63), training would push rewards off to infinity.</p>`;
    }
    $('#ce-eta', el).oninput = e => { $('#ce-eta-out', el).textContent = (+e.target.value).toFixed(2); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ Goodhart toy (4.4.1.4, (4.72))
  function goodhart() {
    const el = $('#w-goodhart'), G = D.G; if (!el || !G) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Error of the proxy" data-seg="err"></div>
      <div class="seg" role="group" aria-label="Show" data-seg="show"></div></div>
      <div class="split"><div class="scroll" id="gh-chart"></div><div class="readout" id="gh-out"></div></div>
      <p class="src">checks/ch04b_identities.py, part G: ${G.trials.toLocaleString('en-US')} trials per point; true reward of each candidate N(0, 1); proxy = true + error. Standard errors are below 0.02 everywhere. Log: data/ch04b-identities-2026-11-29.txt.</p>`);
    const err = seg(el, 'err', [['t', 'heavy-tailed error'], ['t_shared', 'heavy-tailed, half shared by all K'], ['gauss', 'Gaussian error']], draw);
    const show = seg(el, 'show', [['true', 'true reward of the pick'], ['proxy', 'and the proxy’s score']], draw);
    function draw() {
      const e = err(), k1 = G.cases[e === 't_shared' ? 't_k1_shared' : e + '_k1'], k4 = G.cases[e === 't_shared' ? 't_k4_shared' : e + '_k4'];
      const pts = a => G.N.map((n, i) => [n, a[i]]);
      const withProxy = show() === 'proxy';
      const top = withProxy ? (e === 'gauss' ? 6 : 10) : 4;
      const ser = [{ pts: pts(G.oracle), color: K.grey, width: 1.6, dash: '5 4' }, { pts: pts(k1.true), color: K.gold, width: 2.4, points: true }, { pts: pts(k4.true), color: K.teal, width: 2.4, points: true }];
      if (withProxy) ser.push({ pts: pts(k1.proxy), color: K.gold, width: 1.4, dash: '2 3' }, { pts: pts(k4.proxy), color: K.teal, width: 1.4, dash: '2 3' });
      $('#gh-chart', el).innerHTML = chart({ W: 640, H: 380, xlog: true, xr: [1, 4096], yr: [0, top], xticks: [1, 4, 16, 64, 256, 1024, 4096], yticks: withProxy ? [0, top / 2, top] : [0, 1, 2, 3, 4],
        xlabel: 'N, candidates per prompt (log scale)', ylabel: 'reward of the kept candidate', series: ser, aria: 'Best-of-N against a proxy reward' })
        + legend([{ color: K.grey, label: 'pick by the true reward', dash: true }, { color: K.gold, label: 'one proxy (K = 1)' }, { color: K.teal, label: 'average of K = 4 proxies (4.72)' }].concat(withProxy ? [{ color: K.grey, label: 'dotted: the proxy’s own score of the pick', dash: true }] : []));
      const pk = a => { let i = 0; a.forEach((v, j) => { if (v > a[i]) i = j; }); return i; };
      const p1 = pk(k1.true), p4 = pk(k4.true), end = G.N.length - 1;
      $('#gh-out', el).innerHTML = `<dl><dt>K = 1</dt><dd>${e === 'gauss' ? `still rising at N = 4096: ${k1.true[end].toFixed(2)}` : `peaks at N = ${G.N[p1]} (${k1.true[p1].toFixed(2)}), ${k1.true[end].toFixed(2)} at N = 4096`}</dd>
        <dt>K = 4</dt><dd>${e === 'gauss' ? `still rising at N = 4096: ${k4.true[end].toFixed(2)}` : `peaks at N = ${G.N[p4]} (${k4.true[p4].toFixed(2)}), ${k4.true[end].toFixed(2)} at N = 4096`}</dd>
        <dt>proxy at N = 4096</dt><dd>${k1.proxy[end].toFixed(1)} (K = 1)${withProxy && e !== 'gauss' ? '; off top of plot (axis stops at 10)' : ''}</dd></dl>
        <p>${e === 'gauss' ? 'With Gaussian error the pick keeps improving: the selected proxy score is part signal, part noise, in a fixed ratio. Averaging four proxies halves the error’s spread and moves the curve up. No overoptimization appears in this case.'
          : e === 't' ? 'With heavy-tailed error the largest proxy scores among many candidates are mostly error: past N ≈ 16 the search finds flukes, and the true reward of the pick falls while the proxy score soars. That is Goodhart’s law in one picture. Averaging four independent proxies delays and raises the peak; it does not remove it.'
          : 'Here each model’s error is √0.5·own + √0.5·shared (squared weights sum to 1, preserving the Student-t(2) tail scale, as when reward models share half their error). Because Student-t(2) is not stable, combining two draws slightly widens the bulk and shifts the K = 1 peak from 0.91 to 0.85; averaging four models cannot remove the shared half, so the K = 1→4 gain is smaller (0.85 to 1.00, vs 0.91 to 1.32 independent; Eisenstein et al., 2023, found the same with real ensembles).'}</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ pi* as beta moves ((4.76))
  const BETAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5, 10];
  function betaFig() {
    const el = $('#w-beta'), E = D.E; if (!el || !E) return;
    body(el, `<div class="row"><label for="be-b">β <input id="be-b" type="range" min="0" max="15" step="1" value="7"><output id="be-b-out">0.5</output></label></div>
      <div class="split"><div id="be-bars"></div><div class="readout" id="be-out"></div></div>`);
    function draw() {
      const beta = BETAS[+$('#be-b', el).value];
      $('#be-b-out', el).textContent = String(beta);
      const logits = E.pi_ref.map((p, k) => Math.log(p) + E.r[k] / beta), ps = softmax(logits);
      const Z = E.pi_ref.reduce((a, p, k) => a + p * Math.exp(E.r[k] / beta), 0);
      const kl = ps.reduce((a, p, k) => a + (p > 0 ? p * Math.log(p / E.pi_ref[k]) : 0), 0);
      const er = ps.reduce((a, p, k) => a + p * E.r[k], 0), er0 = E.pi_ref.reduce((a, p, k) => a + p * E.r[k], 0);
      $('#be-bars', el).innerHTML = '<div class="bars">' + E.r.map((rv, k) => `
        <div class="b"><span>y${k + 1} · r ${sgn(rv, 1)}</span><span><i style="width:${(100 * E.pi_ref[k]).toFixed(1)}%;background:${K.rose}"></i></span><span>${E.pi_ref[k].toFixed(3)}</span></div>
        <div class="b"><span></span><span><i style="width:${(100 * ps[k]).toFixed(1)}%;background:${K.teal}"></i></span><span>${ps[k].toFixed(3)}</span></div>`).join('') + '</div>'
        + legend([{ color: K.rose, label: 'π_ref' }, { color: K.teal, label: 'π* at this β' }]);
      $('#be-out', el).innerHTML = `<div class="big">${er.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">expected reward under π*</span></div><dl>
        <dt>under π_ref</dt><dd>${sgn(er0, 2)}</dd><dt>KL(π* ‖ π_ref)</dt><dd>${kl.toFixed(3)} nats</dd><dt>log Z(x)</dt><dd>${Math.log(Z).toFixed(3)}</dd></dl>
        <p>β is the price of moving away from the reference model. Small β: π* puts nearly everything on the highest reward, y4, however unlikely the reference model found it. Large β: π* stays close to π_ref. At β = 0.5 these are the bars of Scene 6.</p>`;
    }
    $('#be-b', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ DPO from finite data
  function dpoData() {
    const el = $('#w-dpodata'), E = D.E; if (!el || !E) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div></div>
      <div class="split"><div class="scroll" id="dd-chart"></div><div class="readout" id="dd-out"></div></div>
      <p class="src">checks/ch04b_identities.py, part E: six outputs, β = ${E.beta}; pairs drawn uniformly among the 15 unordered pairs, labels from Bradley–Terry on the true rewards; DPO fitted to convergence with L-BFGS, ${E.seeds} seeds per size. Log: data/ch04b-identities-2026-11-29.txt.</p>`);
    const view = seg(el, 'view', [['kl', 'KL(π* ‖ π_DPO) against data size'], ['fit', 'one fit from 100 pairs']], draw);
    function draw() {
      const F = E.finite, Ms = E.Ms, o = $('#dd-out', el);
      if (view() === 'kl') {
        const mean = Ms.map(m => [m, Math.log10(F[String(m)].kl_mean)]), med = Ms.map(m => [m, Math.log10(F[String(m)].kl_median)]);
        $('#dd-chart', el).innerHTML = chart({ W: 620, H: 360, xlog: true, xr: [25, 6400], yr: [-3, 1.5], xticks: Ms, yticks: [-3, -2, -1, 0, 1], yfmt: v => (v >= 0 ? String(Math.pow(10, v)) : '10⁻' + '⁰¹²³'[-v]),
          xlabel: 'preference pairs (log scale)', ylabel: 'KL(π* ‖ π_DPO), nats (log scale)', series: [{ pts: mean, color: K.red, points: true, width: 2.2 }, { pts: med, color: K.teal, points: true, width: 2.2 }], aria: 'DPO from finite data' })
          + legend([{ color: K.red, label: 'mean over seeds' }, { color: K.teal, label: 'median over seeds' }]);
        o.innerHTML = `<dl>${Ms.map(m => `<dt>${m.toLocaleString('en-US')} pairs</dt><dd>mean ${F[String(m)].kl_mean.toFixed(3)} ± ${F[String(m)].kl_se.toFixed(4)}, median ${F[String(m)].kl_median.toFixed(3)}</dd>`).join('')}</dl>
          <p>With every pair and infinitely many labels, DPO’s optimum is π* exactly (residual ${E.res.pop.toExponential(0)} in the checks). From samples it converges at the usual statistical rate, about 1/M. With 25 pairs some pairs are never seen or always won, DPO sends their log-ratios toward infinity, and the mean is dominated by those runs.</p>`;
      } else {
        $('#dd-chart', el).innerHTML = '<div class="bars">' + E.pi_star.map((p, k) => `
          <div class="b"><span>y${k + 1} π*</span><span><i style="width:${(100 * p).toFixed(1)}%;background:${K.teal}"></i></span><span>${p.toFixed(3)}</span></div>
          <div class="b"><span>π_DPO</span><span><i style="width:${(100 * E.pi_dpo_100[k]).toFixed(1)}%;background:${K.red}"></i></span><span>${E.pi_dpo_100[k].toFixed(3)}</span></div>`).join('') + '</div>';
        o.innerHTML = `<p>One run with 100 pairs. In this sample y1 happened to win its comparisons more often than its reward predicts, and DPO, with nothing but the β·log-ratio to hold it back, gives it ${(100 * E.pi_dpo_100[0]).toFixed(0)}% of the probability against π*’s ${(100 * E.pi_star[0]).toFixed(0)}%. The best output, y4, gets ${(100 * E.pi_dpo_100[3]).toFixed(0)}% instead of ${(100 * E.pi_star[3]).toFixed(0)}%. This is an offline method fitting a small fixed dataset: more data, or the regularised variants of “Since the book”, are the remedies.</p>`;
      }
    }
    draw();
  }

  // ------------------------------------------------------------------ LLM judges, measured (4.4.3)
  function judges() {
    const el = $('#w-judges'), B = D.box; if (!el || !B) return;
    const names = B.meta.judges, short = n => n.replace('Qwen/', '').replace('-Instruct', '');
    const row = (lab, v, col) => `<div class="b"><span>${lab}</span><span><i style="width:${(100 * v).toFixed(1)}%;background:${col}"></i></span><span>${(100 * v).toFixed(1)}%</span></div>`;
    body(el, `<div class="split"><div>${names.map(n => { const h = B.hh_judges[n]; return `<p style="margin:10px 0 6px;font-family:var(--sans);font-size:14px;color:#ECABC1"><b>${short(n)}</b></p><div class="bars">
      ${row('shown 1st', h.agree_chosen_first, K.gold)}${row('shown 2nd', h.agree_chosen_second, K.gold)}${row('averaged', h.agree_avg_orders, K.teal)}${row('consistent', h.consistent, K.grey)}</div>`; }).join('')}
      <p style="margin:12px 0 6px;font-family:var(--sans);font-size:14px;color:${K.gold}"><b>Skywork-Reward-V2-Qwen3-1.7B</b> (reward model)</p><div class="bars">${row('agrees', B.rm.accuracy, K.gold)}</div></div>
      <div class="readout"><p><b>Agreement with the human label</b> on 200 single-turn pairs from Anthropic’s hh-rlhf (helpful-base, test split): with the human-preferred reply shown 1st, shown 2nd, and with the judge’s probabilities for the two orders averaged. <b>Consistent</b> is the share of pairs where the judge picks the same reply in both orders.</p>
      <p>Averaging both orders gives ${names.map(n => (100 * B.hh_judges[n].agree_avg_orders).toFixed(1) + '%').join(', ')} agreement across the three sizes (the 0.5B→3B jump is +8.5 points; adjacent steps are near one ~3-point single-proportion standard error), while consistency across orders is only ${names.map(n => (100 * B.hh_judges[n].consistent).toFixed(0) + '%').join(', ')}. The trained reward model reaches ${(100 * B.rm.accuracy).toFixed(1)}% (+5.5 points over the 3B judge, under 2 unpaired standard errors; per-pair outputs were not saved for a paired test). Each hh-rlhf label is one crowdworker’s choice and the labels are noisy, so no judge could reach 100%; what the chart compares is the judges with each other.</p></div></div>
      <p class="src">checks/ch04b_box.py on one RTX 5080, ${B.meta.date}; judge prompt in the book’s format (p. 197); label probability from the next-token logits of “A” and “B”. Log: data/ch04b-box-2026-11-29.txt.</p>`);
  }

  // ------------------------------------------------------------------ best-of-N, explore
  function bonFig() {
    const el = $('#w-bon'); if (!el) return;
    body(el, `<div class="row"><label for="bn-n">N <input id="bn-n" type="range" min="0" max="10" step="1" value="4"><output id="bn-n-out">16</output></label></div>
      <div class="split"><div class="scroll" id="bn-chart"></div><div class="readout" id="bn-out"></div></div>`);
    function draw() {
      const n = Math.pow(2, +$('#bn-n', el).value); $('#bn-n-out', el).textContent = n;
      const pts0 = [], pts1 = [];
      for (let i = 0; i < GRID.xs.length; i += 25) { const x = GRID.xs[i]; if (x < -4 || x > 5) continue; pts0.push([x, GRID.phi[i]]); pts1.push([x, n * GRID.phi[i] * Math.pow(GRID.Phi[i], n - 1)]); }
      const top = Math.max(0.5, Math.ceil(Math.max(...pts1.map(p => p[1])) * 10) / 10), m = emax(n);
      $('#bn-chart', el).innerHTML = chart({ W: 620, H: 340, xr: [-4, 5], yr: [0, top], xticks: [-4, -2, 0, 2, 4], yticks: [0, top / 2, top].map(v => +v.toFixed(2)), xlabel: 'reward, in standard deviations of the policy’s rewards', ylabel: 'density',
        series: [{ pts: pts0, color: K.teal, width: 2 }, { pts: pts1, color: K.yellow, width: 2.6 }], vlines: [{ x: m, label: 'mean ' + m.toFixed(2), color: K.yellow }], aria: 'Reward distribution of best-of-N' })
        + legend([{ color: K.teal, label: 'policy π: one sample' }, { color: K.yellow, label: `best of N = ${n}` }]);
      const kl = Math.log(n) - (n - 1) / n;
      $('#bn-out', el).innerHTML = `<div class="big">+${m.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">σ, expected gain in reward</span></div><dl>
        <dt>KL(BoN ‖ π)</dt><dd>log N − (N − 1)/N = ${kl.toFixed(3)} nats</dd><dt>beats one sample of π</dt><dd>N/(N + 1) = ${(100 * n / (n + 1)).toFixed(1)}% of the time</dd><dt>cost</dt><dd>N generations and N reward-model calls per prompt</dd></dl>
        <p>If the reward of one sample is normal, the best of N is the largest of N normal draws, with density N·φ·Φ<sup>N−1</sup>. The gain grows like √(2 ln N): each doubling of N buys less. The KL from the policy grows like log N, which is how best-of-N is compared with RLHF policies at equal distance from π (Gao et al., 2023).</p>`;
    }
    $('#bn-n', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ best-of-N with real models
  function bonReal() {
    const el = $('#w-bonreal'), B = D.box && D.box.bon; if (!el || !B) return;
    const pred = B.n.map(n => [n, B.reward[0] + B.within_prompt_sd * emax(n)]);
    body(el, `<div class="split"><div class="scroll">${chart({ W: 620, H: 360, xr: [1, 16], yr: [-9, -3], xticks: [1, 2, 4, 8, 12, 16], yticks: [-9, -8, -7, -6, -5, -4, -3], xlabel: 'N, samples per prompt', ylabel: 'reward-model score of the kept reply',
      series: [{ pts: pred, color: K.grey, width: 1.6, dash: '5 4' }, { pts: B.n.map((n, i) => [n, B.reward[i]]), color: K.yellow, points: true, width: 2.4 }], aria: 'Best-of-N on a real policy and reward model' })}
      ${legend([{ color: K.yellow, label: 'measured' }, { color: K.grey, label: 'normal prediction: mean + sd × E[max of N normals]', dash: true }])}</div>
      <div class="readout"><div class="big">+${B.gain16.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">± ${B.gain16_se.toFixed(2)}, from N = 1 to 16</span></div><dl>
      <dt>N = 1</dt><dd>${sgn(B.reward[0], 2)}</dd><dt>N = 4</dt><dd>${sgn(B.reward[3], 2)}  (KL ≤ ${B.kl_bound[3].toFixed(2)})</dd><dt>N = 16</dt><dd>${sgn(B.reward[15], 2)}  (KL ≤ ${B.kl_bound[15].toFixed(2)})</dd>
      <dt>sd within a prompt</dt><dd>${B.within_prompt_sd.toFixed(2)}</dd></dl>
      <p>${B.prompts} single-turn prompts from hh-rlhf, ${B.samples} replies each from Qwen2.5-0.5B-Instruct at temperature 1 (at most 160 new tokens), scored by Skywork-Reward-V2-Qwen3-1.7B. The curve for each N uses every N-subset of the ${B.samples} samples (an unbiased estimate). The measured gain beats the normal prediction a little; a likely reason is that the scores have a longer upper tail than a normal, which I did not test. Whether the kept replies are better to a human was not measured.</p></div></div>
      <p class="src">checks/ch04b_box.py, part B. Log: data/ch04b-box-2026-11-29.txt.</p>`);
  }

  try { pointPair(); centre(); goodhart(); betaFig(); dpoData(); judges(); bonFig(); bonReal(); } catch (e) { console.error('[ch04b widgets]', e); }
  Companion.applyOnly();
})();
