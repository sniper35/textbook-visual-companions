/* Lambert, RLHF, Chapter 15 — interactive and measured figures. Data: window.CH15 (assets/ch15-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH15 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', white: '#e8e8e8' };
  const fx = (v, d = 2) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const barsHTML = (rows, lw = '7em') => `<div class="bars">${rows.map(r => `<div class="b" style="grid-template-columns:minmax(0,${lw}) 1fr 4.5em"><span style="color:${r.color};line-height:1.25">${r.label}</span><span><i style="width:${Math.max(0, Math.min(100, 100 * r.frac)).toFixed(1)}%;background:${r.color}"></i></span><span>${r.text}</span></div>`).join('')}</div>`;

  // ------------------------------------------------------------------ 15.1.2 measured: the KL estimators
  function estimators() {
    const el = $('#w-est'), S = D.listing_seq, E = D.estimators; if (!el || !S || !E) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div></div>
      <div class="split"><div class="scroll" id="est-chart"></div><div class="readout" id="est-out"></div></div>`);
    const view = seg(el, 'view', [['hist', 'One sequence: what each estimate scatters'], ['sweep', 'One token: spread against distance']], () => draw());
    function draw() {
      const o = $('#est-out', el);
      if (view() === 'hist') {
        const ed = S.edges, step = (h, col) => {
          const pts = []; h.forEach((v, i) => { pts.push([ed[i], v], [ed[i + 1], v]); }); return { pts, color: col, width: 2 };
        };
        const top = Math.max(...S.hist.kfull, ...S.hist.k3, ...S.hist.k1);
        $('#est-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-4, 8], yr: [0, Math.ceil(top * 20) / 20], xticks: [-4, -2, 0, 2, 4, 6, 8], yticks: [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3].filter(v => v <= top + 0.05),
          xlabel: 'estimate of KL(policy ‖ reference) from one sampled sequence', ylabel: 'fraction of sequences',
          series: [step(S.hist.k1, K.orange), step(S.hist.k3, K.lav), step(S.hist.kfull, K.teal)], vlines: [{ x: S.exact, label: 'exact ' + S.exact.toFixed(3), color: K.white }], aria: 'Histograms of three KL estimates' }) +
          legend([{ color: K.orange, label: 'kl_approx (k1)' }, { color: K.lav, label: 'k3, per token' }, { color: K.teal, label: 'kl_full, per sequence' }]);
        const e = S.est;
        o.innerHTML = `<div class="big">${e['k1 = kl_approx'].sd.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">spread of kl_approx per sequence</span></div><dl>
          <dt>exact KL</dt><dd>${S.exact.toFixed(4)} (dynamic programming)</dd>
          <dt>kl_approx</dt><dd>mean ${e['k1 = kl_approx'].mean.toFixed(4)}, sd ${e['k1 = kl_approx'].sd.toFixed(3)}, ${(100 * e['k1 = kl_approx'].neg).toFixed(1)}% negative</dd>
          <dt>k3</dt><dd>mean ${e.k3.mean.toFixed(4)}, sd ${e.k3.sd.toFixed(3)}, never negative</dd>
          <dt>kl_full</dt><dd>mean ${e.kl_full.mean.toFixed(4)}, sd ${e.kl_full.sd.toFixed(3)}</dd>
          <dt>k2</dt><dd>mean ${e.k2.mean.toFixed(4)}: biased upward</dd></dl>
          <p>${S.n.toLocaleString('en-US')} sequences of ${S.L} tokens from two bigram models over ${S.V} tokens. All three unbiased estimates average to the exact KL; they differ in how far one sequence can be from it. Bins are 0.2 wide; ${(100 * S.clipped.k1).toFixed(2)}% of kl_approx values fall outside the plotted range and are drawn in the end bins.</p>`;
      } else {
        const pts = k => E.map(r => [r.kl, r[k].sd]);
        $('#est-chart', el).innerHTML = chart({ W: 660, H: 380, xlog: true, xr: [0.001, 4], xticks: [0.001, 0.004, 0.016, 0.0625, 0.25, 1, 4], xfmt: v => String(+v.toPrecision(2)),
          yr: [0, 8], yticks: [0, 1, 2, 4, 6, 8], xlabel: 'true KL (log scale)', ylabel: 'standard deviation ÷ true KL',
          series: [{ pts: pts('k1'), color: K.orange, points: true }, { pts: pts('k2'), color: K.grey, points: true }, { pts: pts('k3'), color: K.lav, points: true },
            { pts: E.map(r => [r.kl, r.k2.bias]), color: K.grey, dash: '5 4', points: true }], hlines: [{ y: 1, label: 'spread = KL', color: '#666' }], aria: 'Relative spread of k1, k2, k3' }) +
          legend([{ color: K.orange, label: 'k1 = log(p/q)' }, { color: K.grey, label: 'k2 = ½ (log r)²; dashed: its bias ÷ KL' }, { color: K.lav, label: 'k3 = (r − 1) − log r' }]);
        const near = E[1], far = E[E.length - 1];
        o.innerHTML = `<div class="big">${near.k1.sd.toFixed(0)}× <span style="font-size:0.5em;color:var(--muted)">k1’s spread at KL = ${near.kl.toFixed(4)}</span></div><dl>
          <dt>KL ${near.kl.toFixed(4)}</dt><dd>sd/KL: k1 ${near.k1.sd.toFixed(1)}, k3 ${near.k3.sd.toFixed(2)}</dd>
          <dt>KL ${far.kl.toFixed(2)}</dt><dd>sd/KL: k1 ${far.k1.sd.toFixed(2)}, k3 ${far.k3.sd.toFixed(2)}</dd>
          <dt>k2 bias</dt><dd>${(100 * near.k2.bias).toFixed(1)}% at KL ${near.kl.toFixed(4)}, ${(100 * far.k2.bias).toFixed(0)}% at ${far.kl.toFixed(2)}</dd></dl>
          <p>Exact, by summing over the 50 outcomes; r = q/p. Close to the reference, k1 is very noisy and k3 is nearly free of noise. Far from it the order reverses: k3’s spread grows quickly because r can be huge. k2 is low-noise but biased.</p>`;
      }
    }
    draw();
  }

  // ------------------------------------------------------------------ 15.3.2.2 explore: the tilted optimum
  function tilt() {
    const el = $('#w-tilt'), G = D.tilt; if (!el || !G) return;
    const BETAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5];
    body(el, `<div class="row"><label for="tilt-b">β <input id="tilt-b" type="range" min="0" max="${BETAS.length - 1}" step="1" value="${BETAS.indexOf(G.beta)}"><output id="tilt-b-out"></output></label></div>
      <div class="split"><div id="tilt-bars"></div><div class="readout" id="tilt-out"></div></div>`);
    function draw() {
      const b = BETAS[+$('#tilt-b', el).value];
      $('#tilt-b-out', el).textContent = b < 0.1 ? b.toFixed(3) : b.toFixed(2);
      const w = G.pi_ref.map((p, i) => p * Math.exp(G.r[i] / b)), Z = w.reduce((a, v) => a + v, 0), ps = w.map(v => v / Z);
      const Er = ps.reduce((a, p, i) => a + p * G.r[i], 0), KL = ps.reduce((a, p, i) => a + p * Math.log(p / G.pi_ref[i]), 0);
      const rows = [];
      G.pi_ref.forEach((p, i) => {
        rows.push({ label: `y${i + 1} · r ${fx(G.r[i], 1)}`, color: K.teal, frac: p / 0.6, text: p.toFixed(3) });
        rows.push({ label: '', color: K.white, frac: ps[i] / 0.6, text: ps[i].toFixed(3) });
      });
      $('#tilt-bars', el).innerHTML = barsHTML(rows, '7.5em') + legend([{ color: K.teal, label: 'π<sub>ref</sub>' }, { color: K.white, label: 'π<sub>*</sub> = π<sub>ref</sub> · exp(r/β) / Z' }]);
      $('#tilt-out', el).innerHTML = `<div class="big">${Er.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">expected reward under π<sub>*</sub></span></div><dl>
        <dt>KL(π<sub>*</sub> ‖ π<sub>ref</sub>)</dt><dd>${KL.toFixed(4)}</dd><dt>Z(x)</dt><dd>${Z.toPrecision(5)}</dd>
        <dt>J = E[r] − β KL</dt><dd>${(Er - b * KL).toFixed(4)} = β log Z = ${(b * Math.log(Z)).toFixed(4)}</dd>
        <dt>reference</dt><dd>E[r] ${G.pi_ref.reduce((a, p, i) => a + p * G.r[i], 0).toFixed(3)}, best single answer 1.000</dd></dl>
        <p>${b > 2 ? 'Large β: the penalty dominates and π* stays close to the reference.' : b < 0.1 ? 'Small β: the penalty barely counts, π* piles onto the highest-reward completion and the KL approaches log(1/0.06) = 2.81.' : 'Move β: small values chase the reward, large values stay with the reference. The KL term is what keeps every completion alive.'}</p>`;
    }
    $('#tilt-b', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ 15.3.2 explore: mode covering and mode seeking
  function cover() {
    const el = $('#w-cover'); if (!el) return;
    body(el, `<div class="row"><label for="cv-d">distance between the modes <input id="cv-d" type="range" min="0" max="6" step="0.1" value="4"><output id="cv-d-out"></output></label>
      <label for="cv-w">weight of the left mode <input id="cv-w" type="range" min="0.1" max="0.9" step="0.05" value="0.5"><output id="cv-w-out"></output></label></div>
      <div class="split"><div class="scroll" id="cv-chart"></div><div class="readout" id="cv-out"></div></div>`);
    const N = 401, xs = Array.from({ length: N }, (_, i) => -8 + 16 * i / (N - 1)), dx = 16 / (N - 1);
    const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
    function fit(p, dir) {
      let best = [Infinity, 0, 1];
      for (let m = -5; m <= 5.0001; m += 0.1) for (let k = 0; k < 60; k++) {
        const s = Math.exp(Math.log(0.2) + k * (Math.log(5) - Math.log(0.2)) / 59);
        let z = 0; const q = xs.map(x => { const v = npdf(x, m, s); z += v * dx; return v; });
        let kl = 0;
        for (let i = 0; i < N; i++) { const qi = q[i] / z + 1e-300, pi = p[i] + 1e-300; kl += qi * Math.log(qi / pi) * dx; }
        if (kl < best[0] - 1e-9) best = [kl, m, s];
      }
      for (let r = 0; r < 3; r++) {                           // local refinement around the best grid point
        const [, m0, s0] = best, hm = 0.1 / Math.pow(4, r), hs = 1.06 ** (1 / Math.pow(4, r));
        for (let a = -4; a <= 4; a++) for (let b = -4; b <= 4; b++) {
          const m = m0 + a * hm / 4, sd = s0 * Math.pow(hs, b / 4);
          let z = 0; const q = xs.map(x => { const v = npdf(x, m, sd); z += v * dx; return v; });
          let kl = 0; for (let i = 0; i < N; i++) { const qi = q[i] / z + 1e-300, pi = p[i] + 1e-300; kl += qi * Math.log(qi / pi) * dx; }
          if (kl < best[0] - 1e-12) best = [kl, m, sd];
        }
      }
      return best;
    }
    function draw() {
      const d = +$('#cv-d', el).value, w = +$('#cv-w', el).value;
      $('#cv-d-out', el).textContent = d.toFixed(1); $('#cv-w-out', el).textContent = w.toFixed(2);
      let z = 0; const p = xs.map(x => { const v = w * npdf(x, -d / 2, 0.7) + (1 - w) * npdf(x, d / 2, 0.7); z += v * dx; return v; }).map(v => v / z);
      // forward KL to a Gaussian is solved by matching mean and variance; reverse KL by a grid search, refined
      let mu = 0, v2 = 0; p.forEach((pi, i) => { mu += pi * xs[i] * dx; }); p.forEach((pi, i) => { v2 += pi * (xs[i] - mu) ** 2 * dx; });
      const fk = (m, s) => { let z = 0; const q = xs.map(x => { const v = npdf(x, m, s); z += v * dx; return v; }); let kl = 0; for (let i = 0; i < N; i++) { const pi = p[i] + 1e-300, qi = q[i] / z + 1e-300; kl += pi * Math.log(pi / qi) * dx; } return kl; };
      const F = [fk(mu, Math.sqrt(v2)), mu, Math.sqrt(v2)], R = fit(p, 'rev');
      const g = (m, s) => xs.map(x => [x, npdf(x, m, s)]);
      const top = Math.max(...p, npdf(0, 0, R[2])) * 1.1;
      $('#cv-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [-8, 8], yr: [0, top], xticks: [-6, -3, 0, 3, 6], yticks: [0, +(top / 2).toFixed(2), +top.toFixed(2)], xlabel: 'y', ylabel: 'density',
        series: [{ pts: xs.map((x, i) => [x, p[i]]), color: K.white, width: 2, dash: '6 5' }, { pts: g(F[1], F[2]), color: K.red, width: 2.6 }, { pts: g(R[1], R[2]), color: K.blue, width: 2.6 }], aria: 'Best single Gaussian under each KL direction' }) +
        legend([{ color: K.white, label: 'target π<sub>*</sub> (two modes)' }, { color: K.red, label: 'min KL(π<sub>*</sub> ‖ π<sub>θ</sub>): forward, as SFT' }, { color: K.blue, label: 'min KL(π<sub>θ</sub> ‖ π<sub>*</sub>): reverse, as RL' }]);
      $('#cv-out', el).innerHTML = `<div class="big">${F[2].toFixed(2)} vs ${R[2].toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">width of each fit</span></div><dl>
        <dt>forward fit</dt><dd>mean ${fx(F[1], 2)}, sd ${F[2].toFixed(2)}, KL ${F[0].toFixed(3)}</dd>
        <dt>reverse fit</dt><dd>mean ${fx(R[1], 2)}, sd ${R[2].toFixed(2)}, KL ${R[0].toFixed(3)}</dd></dl>
        <p>${d >= 2.5 ? 'Forward KL covers both modes with one wide bell and puts its peak where the target has almost nothing. Reverse KL picks one mode and fits it closely, ignoring the other.' : 'With the modes close together they merge into one bump and the two fits agree. Pull them apart to see the directions disagree.'}
        The forward fit is exact (it matches the target’s mean and variance); the reverse fit searches a grid of means and widths and refines the best one. With equal weights either mode is an equally good reverse fit.</p>`;
    }
    $('#cv-d', el).oninput = draw; $('#cv-w', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ 15.3.2 measured: Figure 46 re-run, curves and variants
  function fig46() {
    const el = $('#w-fig46'), F = D.fig46; if (!el || !F) return;
    const R = F.runs, S = F.summary;
    const it = arr => arr.map((v, i) => [2 * i + 1, v]);
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Measure" data-seg="m"></div></div><div class="single"><div class="scroll" id="f46-chart"></div></div>
      ${legend([{ color: K.red, label: 'forward KL, lr 0.15' }, { color: K.rose, label: 'forward KL, lr 0.01' }, { color: K.blue, label: 'reverse KL (REINFORCE), lr 0.01' }])}
      <p class="src">Curves: the first seed of each run (the one Scene 9 shows). Table: 10 seeds; “± ” is a standard error where the seeds differ. Overlap is the paper’s measure, the area under the smaller of the policy’s component and the target’s component, as a fraction of the target’s.</p>
      <div class="tablewrap"><table class="data"><thead><tr><th>Run (10 seeds each)</th><th>Old mode, it. 200</th><th>New mode, it. 200</th><th>Old mode when new first reaches 0.9 (median)</th></tr></thead><tbody>
      ${[['fwd_hi', 'forward KL, lr 0.15 (paper)'], ['fwd_lo', 'forward KL, lr 0.01 (paper)'], ['pg', 'reverse KL, lr 0.01 (paper)'], ['fwd_hi_replay', 'forward KL, lr 0.15, 75% of samples from the old mode'],
        ['fwd_hi_noslow', 'forward KL, lr 0.15, old component not slowed'], ['pg_noslow', 'reverse KL, lr 0.01, old component not slowed']].map(([k, n]) => {
        const v = S[k]; return `<tr><td>${n}</td><td>${fx(v.drop, 3)}${v.drop_se > 0.0005 ? ' ± ' + v.drop_se.toFixed(3) : ''}</td><td>+${v.gain.toFixed(3)}</td><td>${v.drop90_med == null ? 'never reaches 0.9' : fx(v.drop90_med, 3) + ' at it. ' + v.it90 + (v.collapsed ? `; ${v.collapsed}/10 collapsed` : '')}</td></tr>`;
      }).join('')}</tbody></table></div>`);
    const m = seg(el, 'm', [['drop', 'Old mode: change in overlap'], ['gain', 'New mode: gain in overlap']], () => draw());
    function draw() {
      const k = m();
      $('#f46-chart', el).innerHTML = chart(Object.assign({ W: 900, H: 340 }, cw(el), { xr: [0, 200], xticks: [0, 50, 100, 150, 200], xlabel: 'iteration', ylabel: k === 'drop' ? 'change in old-mode overlap' : 'gain in new-mode overlap',
        yr: k === 'drop' ? [-0.3, 0.02] : [0, 1], yticks: k === 'drop' ? [-0.3, -0.2, -0.1, 0] : [0, 0.25, 0.5, 0.75, 0.9, 1],
        series: [{ pts: it(R.fwd_hi[k]), color: K.red }, { pts: it(R.fwd_lo[k]), color: K.rose }, { pts: it(R.pg[k]), color: K.blue }],
        hlines: k === 'gain' ? [{ y: 0.9, label: 'the paper’s stopping point', color: '#777', left: true }] : [], aria: 'Figure 46 re-run: overlap curves' }));
    }
    draw();
  }

  // ------------------------------------------------------------------ 15.3.3 measured: RL's Razor analogue
  function razor() {
    const el = $('#w-razor'), Z = D.razor; if (!el || !Z) return;
    const tr = Z.traj, cols = { sft: K.red, rl: K.blue, oracle: K.green };
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="v"></div></div>
      <div class="split"><div class="scroll" id="rz-chart"></div><div class="readout" id="rz-out"></div></div>
      ${legend([{ color: K.red, label: 'SFT on one annotator’s answer per input' }, { color: K.blue, label: 'RL (REINFORCE, 8 samples per input)' }, { color: K.green, label: 'SFT on the KL-minimal answers (oracle)' }])}`);
    const v = seg(el, 'v', [['front', 'Old task against new task (Fig. 47, right)'], ['fkl', 'Forgetting against KL(π₀ ‖ π)'], ['rkl', 'Forgetting against KL(π ‖ π₀)']], () => draw());
    function draw() {
      const k = v(), base = tr.sft[0][3];
      let o;
      if (k === 'front') o = { xr: [0.25, 1], yr: [0, 0.9], xticks: [0.25, 0.5, 0.75, 1], yticks: [0, 0.2, 0.4, 0.6, 0.8], xlabel: 'new-task success', ylabel: 'old-task accuracy',
        series: Object.keys(cols).map(m => ({ pts: tr[m].map(r => [r[0], r[3]]), color: cols[m], points: true })), vlines: [{ x: Z.level, label: 'matched at ' + Z.level, color: '#777' }] };
      else {
        const c = k === 'fkl' ? 1 : 2, mx = Math.max(...Object.keys(cols).flatMap(m => tr[m].map(r => r[c])));
        o = { xr: [0, Math.ceil(mx)], yr: [0, 0.6], xticks: Array.from({ length: Math.ceil(mx) + 1 }, (_, i) => i), yticks: [0, 0.2, 0.4, 0.6],
          xlabel: k === 'fkl' ? 'KL(π₀ ‖ π) on new-task inputs (the paper’s measure)' : 'KL(π ‖ π₀) on new-task inputs', ylabel: 'forgetting: drop in old-task accuracy',
          series: Object.keys(cols).map(m => ({ pts: tr[m].map(r => [r[c], base - r[3]]), color: cols[m], points: true, width: 1.2 })) };
      }
      $('#rz-chart', el).innerHTML = chart(Object.assign({ W: 660, H: 380, aria: 'RL’s Razor analogue' }, o));
      const s = Z.summary;
      $('#rz-out', el).innerHTML = `<div class="big">+${Z.rl_minus_sft.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">old-task accuracy, RL minus SFT, at equal new-task success</span></div><dl>
        <dt>at success ${Z.level}</dt><dd>SFT ${s.sft.old.toFixed(3)} ± ${s.sft.old_se.toFixed(3)}<br>RL ${s.rl.old.toFixed(3)} ± ${s.rl.old_se.toFixed(3)}<br>oracle SFT ${s.oracle.old.toFixed(3)} ± ${s.oracle.old_se.toFixed(3)}</dd>
        <dt>paired over ${Z.n} tasks</dt><dd>RL − SFT ${fx(Z.rl_minus_sft, 3)} ± ${Z.rl_minus_sft_se.toFixed(3)}<br>oracle − RL ${fx(Z.oracle_minus_rl, 3)} ± ${Z.oracle_minus_rl_se.toFixed(3)}</dd>
        <dt>R², quadratic</dt><dd>KL(π₀‖π) ${Z.r2_fwd.toFixed(2)}; KL(π‖π₀) ${Z.r2_rev.toFixed(2)}</dd></dl>
        <p>${k === 'front' ? 'Each dot is a checkpoint, every 10 updates, for the first of the task pairs. Moving right, every method learns the new task; the height says how much of the old task survives.' : (k === 'fkl' ? 'If KL alone set forgetting, the three methods would fall on one curve. In this direction RL drifts further from the base than SFT and still forgets less.' : 'In this direction SFT moves furthest and forgets most, but oracle SFT stays closer than RL and still forgets more, so the methods do not share one curve here either.')}</p>`;
    }
    draw();
  }

  function all() { estimators(); tilt(); cover(); fig46(); razor(); }
  try { all(); } catch (e) { console.error('[ch15 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
