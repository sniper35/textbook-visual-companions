/* Lambert, RLHF, Chapter 3 — interactive and measured figures. Data: window.CH03 (assets/ch03-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH03 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const range = n => Array.from({ length: n }, (_, i) => i);
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const bx = $(`[data-seg="${name}"]`, el);
    bx.innerHTML = options.map(([v, lab]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${lab}</button>`).join('');
    bx.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; bx.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ the thermostat MDP, exactly as in code/ch03_examples.py
  const TEMPS = range(31).map(i => 55 + i), NS = 31, TSTEPS = 30;
  const RS = TEMPS.map(v => (Math.abs(v - 70) <= 2 ? 1 : 0));
  const D0 = TEMPS.map(v => (v >= 60 && v <= 80 ? 1 / 21 : 0));
  const clampI = v => Math.max(0, Math.min(NS - 1, v - 55));
  function moves(a, heat) { return a ? [[heat, 0.6], [heat - 1, 0.4]] : [[-1, 0.7], [0, 0.3]]; }
  function pushForward(d, pOn, heat) {           // pOn: array over states
    const n = new Array(NS).fill(0);
    for (let i = 0; i < NS; i++) {
      if (!d[i]) continue;
      for (const a of [0, 1]) {
        const pa = a ? pOn[i] : 1 - pOn[i]; if (!pa) continue;
        for (const [dv, pm] of moves(a, heat)) n[clampI(TEMPS[i] + dv)] += d[i] * pa * pm;
      }
    }
    return n;
  }
  function evaluate(pOnAt, heat) {               // pOnAt(t) -> array over states (time-dependent allowed)
    let d = D0.slice(), ret = 0;
    for (let t = 0; t < TSTEPS; t++) { ret += d.reduce((a, p, i) => a + p * RS[i], 0); d = pushForward(d, pOnAt(t), heat); }
    return ret;
  }
  function dp(heat) {                            // finite-horizon optimal: policy per time step, and its value
    let V = new Array(NS).fill(0); const pol = [];
    for (let k = 0; k < TSTEPS; k++) {
      const nv = [], act = [];
      for (let i = 0; i < NS; i++) {
        const q = [0, 1].map(a => RS[i] + moves(a, heat).reduce((s, [dv, pm]) => s + pm * V[clampI(TEMPS[i] + dv)], 0));
        act.push(q[1] > q[0] + 1e-12 ? 1 : 0); nv.push(Math.max(q[0], q[1]));
      }
      V = nv; pol.unshift(act);
    }
    return { pol, value: D0.reduce((a, p, i) => a + p * V[i], 0) };
  }

  function thermo() {
    const el = $('#w-thermo'); if (!el) return;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Heater strength" data-seg="heat"></div>
        <div class="seg" role="group" aria-label="Policy" data-seg="pol"></div>
        <label for="th-c">heater on below <input id="th-c" type="range" min="62" max="76" step="1" value="70"><output id="th-c-out">70 °F</output></label>
      </div>
      <div class="split"><div class="scroll" id="th-chart"></div><div class="readout" id="th-out"></div></div>`);
    const heat = seg(el, 'heat', [['2', 'heater +2/+1 °F'], ['3', '+3/+2'], ['4', '+4/+3']], draw);
    const pol = seg(el, 'pol', [['thr', 'threshold'], ['rand', 'random'], ['opt', 'optimal']], draw);
    function draw() {
      const h = +heat(), c = +$('#th-c', el).value, kind = pol();
      $('#th-c-out', el).textContent = c + ' °F';
      $('#th-c', el).disabled = kind !== 'thr';
      const O = dp(h);
      const pAt = kind === 'rand' ? () => TEMPS.map(() => 0.5) : kind === 'opt' ? t => O.pol[t] : () => TEMPS.map(v => (v < c ? 1 : 0));
      const val = evaluate(pAt, h), eq3 = evaluate(() => TEMPS.map(v => (v < 70 ? 1 : 0)), h);
      // Four sample episodes, the same random numbers for every setting.
      const g = rng(31), starts = [61, 66, 74, 79], series = [];
      const cols = [K.blue, K.lav, K.rose, K.teal];
      starts.forEach((s0, k) => {
        let v = s0; const pts = [[0, v]];
        for (let t = 0; t < TSTEPS; t++) {
          const u1 = g.u(), u2 = g.u(), pon = pAt(t)[clampI(v)];
          const a = u1 < pon ? 1 : 0, mv = moves(a, h);
          v = Math.max(55, Math.min(85, v + (u2 < mv[0][1] ? mv[0][0] : mv[1][0])));
          pts.push([t + 1, v]);
        }
        series.push({ pts, color: cols[k], width: 2 });
      });
      $('#th-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [0, 30], yr: [56, 84], xticks: [0, 5, 10, 15, 20, 25, 30], yticks: [60, 65, 68, 70, 72, 75, 80], xlabel: 'step t', ylabel: 'temperature (°F)',
        hlines: [{ y: 68, color: K.gold }, { y: 72, color: K.gold }], series, aria: 'Four thermostat episodes' }) +
        `<p class="src">Dashed gold lines: the reward band, 68–72 °F. Four episodes from 61, 66, 74 and 79 °F under the chosen policy and heater; the random numbers are fixed, so only your settings change the traces.</p>`;
      const onTo = O.pol[0].reduce((m, a, i) => (a ? TEMPS[i] : m), null);
      const py = D.thermostat && D.thermostat[String(h)];
      $('#th-out', el).innerHTML = `<div class="big">${val.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">expected return, out of 30</span></div><dl>
        <dt>Eq. (3), on below 70</dt><dd>${eq3.toFixed(2)}</dd>
        <dt>Optimal policy</dt><dd>${O.value.toFixed(2)} · at t = 0: heater on up to ${onTo} °F (ties go to off)</dd>
        <dt>Random policy</dt><dd>${evaluate(() => TEMPS.map(() => 0.5), h).toFixed(2)}</dd>
        ${py ? `<dt>Python check</dt><dd>eq. (3) ${py.eq3.toFixed(2)} · optimal ${py.optimal.toFixed(2)} · random ${py.random.toFixed(2)}</dd>` : ''}</dl>
        <p>Expected returns are exact: the page pushes the whole distribution of temperatures forward 30 steps, no sampling. ${
          Math.abs(eq3 - O.value) < 0.005 ? 'With this heater eq. (3) is optimal.' : `With this heater eq. (3) is <b>not</b> optimal: it overshoots past 72 °F, and switching off one degree earlier gains ${(O.value - eq3).toFixed(2)} reward per episode. This is the book’s caveat about eq. (3), measured.`}</p>`;
    }
    $('#th-c', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ REINFORCE learning the thermostat (measured)
  function reinforce() {
    const el = $('#w-reinforce'), R = D.reinforce; if (!el || !R) return;
    const T = D.thermostat['2'];
    const mean = R.iter.map((x, i) => [x, R.mean[i]]), up = R.iter.map((x, i) => [x, R.mean[i] + 2 * R.se[i]]), dn = R.iter.map((x, i) => [x, R.mean[i] - 2 * R.se[i]]);
    const pon = R.temps.map((t, i) => [t, R.p_on[i]]).filter(p => p[0] >= 60 && p[0] <= 80);
    const step = []; for (let t = 60; t <= 80; t++) step.push([t, t < 70 ? 1 : 0]);
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="v"></div></div><div class="single"><div class="scroll"></div></div><div class="lg"></div>
      <p class="src">REINFORCE with a per-step batch-mean baseline, one logit per temperature, 32 episodes per update, learning rate 0.1, 5 seeds. Band: ±2 standard errors across seeds. Log: <code>data/ch03-training-2026-11-29.txt</code>.</p>`);
    const v = seg(el, 'v', [['curve', 'Return while learning'], ['policy', 'Learned P(on | s)']], draw);
    function draw() {
      if (v() === 'curve') {
        $('.scroll', el).innerHTML = chart({ W: 900, H: 360, xr: [0, 300], yr: [0, 30], xticks: [0, 50, 100, 150, 200, 250, 300], yticks: [0, 5, 10, 15, 20, 25, 30], xlabel: 'policy updates', ylabel: 'return per episode (sampled)',
          hlines: [{ y: T.optimal, label: `optimal ${T.optimal.toFixed(2)}`, color: K.green }, { y: T.random, label: `coin-flip policy ${T.random.toFixed(2)}`, color: K.grey }],
          series: [{ pts: up, color: K.blue, width: 1, opacity: 0.4 }, { pts: dn, color: K.blue, width: 1, opacity: 0.4 }, { pts: mean, color: K.blue, width: 2.4 }], aria: 'REINFORCE learning curve on the thermostat' });
        $('.lg', el).innerHTML = legend([{ color: K.blue, label: 'mean of 5 seeds' }, { color: K.green, label: 'optimal (dynamic programming)' }, { color: K.grey, label: 'random policy' }]);
      } else {
        $('.scroll', el).innerHTML = chart({ W: 900, H: 360, xr: [60, 80], yr: [0, 1], xticks: [60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'room temperature s (°F)', ylabel: 'P(heater on | s)',
          series: [{ pts: step, color: K.grey, width: 1.6, dash: '6 4' }, { pts: pon, color: K.blue, width: 2.4, points: true }], aria: 'Learned policy against eq. (3)' });
        $('.lg', el).innerHTML = legend([{ color: K.blue, label: 'learned after 300 updates (mean of 5 seeds)' }, { color: K.grey, label: 'eq. (3): on below 70 °F' }]);
      }
    }
    draw();
  }

  // ------------------------------------------------------------------ CartPole
  function cartpole() {
    const el = $('#w-cartpole'), M = window.CH03_CP; if (!el || !M) return;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Policy" data-seg="cp"></div>
        <label for="cp-k">weight k on θ_dot <input id="cp-k" type="range" min="0" max="1" step="0.01" value="0.5"><output id="cp-k-out">0.50</output></label>
        <button type="button" class="btn" id="cp-new">Another start</button>
      </div>
      <div class="split"><div class="scroll" id="cp-chart"></div><div class="readout" id="cp-out"></div></div>`);
    let seed = 1;
    const kind = seg(el, 'cp', [['rule', 'a = F·sign(θ + k·θ_dot)'], ['rand', 'random pushes']], draw);
    const start = g => range(4).map(() => -0.05 + 0.1 * g.u());
    function policy(k, g) { return kind() === 'rand' ? () => (g.u() < 0.5 ? 10 : -10) : st => (st[2] + k * st[3] > 0 ? 10 : -10); }
    function draw() {
      const k = +$('#cp-k', el).value; $('#cp-k-out', el).textContent = k.toFixed(2);
      $('#cp-k', el).disabled = kind() === 'rand';
      const g = rng(seed * 7919), run = M.cpRun(start(g), policy(k, g), 500), n = run.length - 1;
      const deg = v => v * 180 / Math.PI;
      $('#cp-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [0, Math.max(50, Math.min(500, Math.ceil(n / 50) * 50))], yr: [-15, 15], xticks: n > 100 ? [0, 100, 200, 300, 400, 500] : [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].filter(v => v <= Math.max(50, Math.ceil(n / 50) * 50)),
        yticks: [-12, -6, 0, 6, 12], xlabel: 'step', ylabel: 'pole angle θ (°)', hlines: [{ y: 12, color: K.red, label: 'fails at ±12°' }, { y: -12, color: K.red }],
        series: [{ pts: run.map((s, i) => [i, deg(s[2])]), color: K.blue, width: 2 }, { pts: run.map((s, i) => [i, s[0] / 2.4 * 12]), color: K.grey, width: 1.4, dash: '5 4' }], aria: 'Pole angle over one episode' }) +
        legend([{ color: K.blue, label: 'pole angle θ' }, { color: K.grey, label: 'cart position x, scaled so ±2.4 m sits on ±12' }]);
      // 200 fresh starts for the average, computed here.
      const g2 = rng(4242); let tot = 0, full = 0;
      for (let e = 0; e < 200; e++) { const r = M.cpRun(start(g2), policy(k, g2), 500); tot += r.length - 1; if (r.length - 1 >= 500) full++; }
      const P = D.cartpole || {};
      $('#cp-out', el).innerHTML = `<div class="big">${n} <span style="font-size:0.5em;color:var(--muted)">steps in this episode${n < 500 ? `; return ${n - 1}` : '; return 500'}</span></div><dl>
        <dt>This policy, 200 starts</dt><dd>${(tot / 200).toFixed(1)} steps per episode on average; ${Math.round(full / 2)}% reach the cap of 500</dd>
        ${P.random ? `<dt>Python, 500 starts</dt><dd>random ${P.random.mean.toFixed(1)} ± ${P.random.se.toFixed(1)} · k = 0: ${P.lean.mean.toFixed(1)} ± ${P.lean.se.toFixed(1)} · k = 0.5: ${P.lean_spin.mean.toFixed(0)}</dd>` : ''}</dl>
        <p>${kind() === 'rand' ? 'Random pushes keep the pole up for about a second.' : k === 0 ? 'k = 0 pushes toward the lean and nothing else. The pole swings back past upright with growing speed, and falls in about 40 steps.' : 'Some weight on the angular velocity damps the swing. Try small k: between 0.01 and 0.03 the policy goes from always failing to never failing. Near k = 1 it fails again, now by running the cart off the track (19 of 200 starts in the Python sweep): the rule ignores x.'}</p>`;
    }
    $('#cp-k', el).oninput = draw;
    $('#cp-new', el).onclick = () => { seed++; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ eq. (11): beta and a suspicious reward
  function klWidget() {
    const el = $('#w-kl'), base = D.kl; if (!el || !base) return;
    body(el, `
      <div class="row">
        <label for="kl-b">β <input id="kl-b" type="range" min="-3.5" max="3" step="any" value="-0.6931472"><output id="kl-b-out"></output></label>
        <label for="kl-r">reward of a₅ <input id="kl-r" type="range" min="0" max="4" step="0.1" value="2"><output id="kl-r-out"></output></label>
      </div>
      <div class="split"><div class="scroll" id="kl-chart"></div><div class="readout" id="kl-out"></div></div>`);
    const ref = base.pi_ref;
    function draw() {
      const b = Math.exp(+$('#kl-b', el).value), r5 = +$('#kl-r', el).value, r = base.r.slice(0, 4).concat([r5]);
      $('#kl-b-out', el).textContent = b < 1 ? b.toFixed(3) : b.toFixed(2); $('#kl-r-out', el).textContent = r5.toFixed(1);
      const opt = bb => { const lg = ref.map((p, i) => Math.log(p) + r[i] / bb), m = Math.max(...lg), e = lg.map(v => Math.exp(v - m)), z = e.reduce((a, c) => a + c, 0); return e.map(v => v / z); };
      const st = pi => ({ er: pi.reduce((a, p, i) => a + p * r[i], 0), kl: pi.reduce((a, p, i) => a + (p > 1e-300 ? p * Math.log(p / ref[i]) : 0), 0) });
      const pi = opt(b), q = st(pi), logZ = Math.log(ref.reduce((a, p, i) => a + p * Math.exp(r[i] / b), 0));
      const fr = range(81).map(i => Math.exp(-3.5 + i * 6.5 / 80)).map(bb => { const s = st(opt(bb)); return [s.kl, s.er]; }).sort((x, y) => x[0] - y[0]);
      const xmax = Math.max(0.5, Math.ceil(fr[fr.length - 1][0] * 2) / 2), ymax = Math.max(...r) + 0.2;
      const bars = `<div class="bars" style="margin:6px 0 12px">${range(5).map(i => `<div class="b"><span>a${'₁₂₃₄₅'[i]} · r = ${r[i].toFixed(1)}</span><span><i style="width:${(100 * ref[i]).toFixed(1)}%;background:${K.teal};opacity:0.55;height:6px;display:block"></i><i style="width:${(100 * pi[i]).toFixed(1)}%;background:${K.blue};display:block;margin-top:2px"></i></span><span>${pi[i].toFixed(3)}</span></div>`).join('')}</div>`;
      $('#kl-chart', el).innerHTML = bars + legend([{ color: K.teal, label: 'π_ref' }, { color: K.blue, label: 'π* for this β' }]) +
        chart({ W: 660, H: 300, xr: [0, xmax], yr: [0, ymax], xticks: range(Math.round(xmax * 2) + 1).map(i => i / 2), yticks: range(Math.floor(ymax * 2) + 1).map(i => i / 2), xlabel: 'KL(π* ‖ π_ref), nats', ylabel: 'expected reward',
          series: [{ pts: fr, color: K.lav, width: 2 }, { pts: [[q.kl, q.er]], color: K.yellow, points: true, width: 0 }], aria: 'Reward against KL as β varies' });
      $('#kl-out', el).innerHTML = `<div class="big">${q.er.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">expected reward under π*</span></div><dl>
        <dt>KL to π_ref</dt><dd>${q.kl.toFixed(3)} nats</dd>
        <dt>Objective (11)</dt><dd>${(q.er - b * q.kl).toFixed(4)}</dd>
        <dt>β · log Z</dt><dd>${(b * logZ).toFixed(4)}</dd>
        <dt>Mass on a₅</dt><dd>${(100 * pi[4]).toFixed(1)}%  (π_ref: 5%)</dd></dl>
        <p>π*(a) ∝ π_ref(a)·exp(r(a)/β). The last two numbers agree for every setting: at the optimum, eq. (11) equals β log Z, the identity Chapter 8 builds DPO on. Raise the reward of the rare a₅ and watch how small β must be before the policy bets everything on it.</p>`;
    }
    $('#kl-b', el).oninput = draw; $('#kl-r', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ recipes side by side
  const KIND = { base: K.grey, sft: K.blue, pref: K.green, rm: K.gold, rl: K.gold, distil: K.teal, final: K.green };
  const RECIPES = {
    instructgpt: { name: 'InstructGPT', year: '2022', page: 'pp. 27–28, fig. 8', depth: '3 stages, once', breadth: 'one model',
      stages: [['base', 'GPT-3 base', ''], ['sft', 'SFT', '~10K human demonstrations'], ['rm', 'Reward model', '33K prompts with ranked completions'], ['rl', 'PPO', '31K prompts, against the RM'], ['final', 'InstructGPT', '']],
      note: 'The book rounds the reward-model and RL prompt sets to ~100K and gives the paper’s 33K and 31K in brackets. The recipe of the first ChatGPT.' },
    tulu3: { name: 'Tülu 3', year: '2024', page: 'p. 29, figs. 9–10', depth: '3 stages', breadth: 'one model',
      stages: [['base', 'Llama 3.1 base', ''], ['sft', 'SFT', '~1M examples, mostly synthetic'], ['pref', 'DPO', '~1M on-policy preference pairs'], ['rl', 'RLVR', '~10K prompts, verifiable rewards'], ['final', 'Tülu 3', '']],
      note: 'Fully open: data, code and checkpoints. Also applied to OLMo 2 and SmolLM. The small RLVR stage is the precursor of reasoning-model training.' },
    r1: { name: 'DeepSeek R1', year: '2025', page: 'pp. 29–30, fig. 11', depth: '4 stages', breadth: 'one model',
      stages: [['base', 'DeepSeek-V3-Base', ''], ['sft', 'Cold start', 'long chain-of-thought SFT'], ['rl', 'RLVR', 'reasoning prompts, until convergence'], ['sft', 'Rejection sampling → SFT', '~800K: ¾ reasoning, ¼ general'], ['rl', 'Mixed RL', 'rule-based + preference rewards'], ['final', 'DeepSeek R1', '']],
      note: 'Mirrored by Qwen 3 (32B dense and 235B MoE) and Xiaomi MiMo 7B. Per fig. 11, the 800K SFT is applied to DeepSeek-V3-Base again, not to the RL checkpoint.' },
    mimo: { name: 'MiMo-V2-Flash', year: '2026', page: 'pp. 30–31, fig. 12', depth: 'SFT → experts → MOPD', breadth: 'N experts (not reported)',
      stages: [['base', 'Base', ''], ['sft', 'General SFT', 'shared'], ['rl', 'Domain teachers', 'each: more SFT + extensive RL'], ['distil', 'MOPD', 'student samples, each teacher scores its domain'], ['final', 'Final model', '']],
      note: 'The first technical report to document modern multi-teacher on-policy distillation; the team later wrote a standalone paper on it.' },
    nemotron: { name: 'Nemotron 3 Ultra', year: '2026', page: 'pp. 30–31', depth: 'two MOPD phases', breadth: 'more than ten experts',
      stages: [['base', 'Base', ''], ['sft', 'SFT', ''], ['rl', 'Experts', 'more than ten'], ['distil', 'MOPD 1', ''], ['distil', 'MOPD 2', 'a second phase across experts'], ['final', 'Final', '']],
      note: 'Largely the MiMo recipe, with two consecutive MOPD phases. Kimi K3 uses nine experts and DeepSeek V4 more than ten (p. 31).' },
    glm5: { name: 'GLM-5', year: '2026', page: 'p. 31, fig. 13', depth: '3 RL stages, then distillation', breadth: 'one line of models',
      stages: [['base', 'Base model', 'after pre- and mid-training'], ['sft', 'Overall SFT', ''], ['rl', 'Reasoning RL', ''], ['rl', 'Agentic RL', ''], ['rl', 'General RL', ''], ['distil', 'On-policy cross-stage distillation', 'logits from each stage'], ['final', 'GLM-5', '']],
      note: 'Uses on-policy distillation, but after a sequential three-stage RL process: the book’s example that recipes vary more as the toolkit grows.' },
  };
  function recipes() {
    const el = $('#w-recipes'); if (!el) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Recipe" data-seg="rc" style="flex-wrap:wrap"></div></div><div id="rc-out"></div>`);
    const pick = seg(el, 'rc', Object.entries(RECIPES).map(([k, v]) => [k, v.name]), draw);
    function draw() {
      const R = RECIPES[pick()];
      const cards = R.stages.map(([kind, title, sub]) => `<div style="flex:1 1 120px;min-width:110px;border:2px solid ${KIND[kind]};border-radius:10px;padding:8px 10px;background:color-mix(in srgb, ${KIND[kind]} 12%, transparent)">
        <div style="font-family:var(--sans);font-weight:600;color:#fff;font-size:14px">${title}</div>${sub ? `<div style="font-family:var(--sans);font-size:12.5px;color:var(--muted);margin-top:4px">${sub}</div>` : ''}</div>`).join('<div aria-hidden="true" style="align-self:center;color:var(--dim);font-size:18px">→</div>');
      $('#rc-out', el).innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;margin:12px 0">${cards}</div>
        <div class="readout" style="margin-top:6px"><dl><dt>Recipe</dt><dd>${R.name}, ${R.year} · book ${R.page}</dd><dt>Depth</dt><dd>${R.depth}</dd><dt>Breadth</dt><dd>${R.breadth}</dd></dl><p>${R.note}</p></div>` +
        legend([{ color: KIND.sft, label: 'supervised fine-tuning' }, { color: KIND.pref, label: 'preference tuning' }, { color: KIND.rl, label: 'reward model or RL' }, { color: KIND.distil, label: 'distillation from teachers' }]);
    }
    draw();
  }

  function all() { thermo(); reinforce(); cartpole(); klWidget(); recipes(); }
  try { all(); } catch (e) { console.error('[ch03 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
