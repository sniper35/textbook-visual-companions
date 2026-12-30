/* Lambert RLHF, Chapter 12 — interactive and measured figures. Data: window.CH12 (assets/ch12-data.js, written by checks/ch12_distill.py). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH12 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1', white: '#DDDDDD' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  const pct = v => Math.round(v * 100) + '%';
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = sum(e); return e.map(v => v / s); };
  const kl = (p, q) => sum(p.map((v, i) => (v > 0 ? v * (Math.log(v) - Math.log(Math.max(q[i], 1e-300))) : 0)));
  const ent = p => -sum(p.map(v => (v > 0 ? v * Math.log(v) : 0)));
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  // A small SVG bar chart over categories: groups of bars per category.
  function barsSVG(o) {
    const W = o.W || 660, H = o.H || 300, L = 46, R = 12, T = 14, B = 40, n = o.cats.length, gw = (W - L - R) / n, k = o.series.length;
    const bw = Math.min(26, (gw - 8) / k), sy = v => H - B - v / o.ymax * (H - T - B);
    let g = '';
    for (const v of o.yticks) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 6}" y="${sy(v) + 4}" text-anchor="end">${o.yfmt ? o.yfmt(v) : v}</text>`;
    o.cats.forEach((c, i) => {
      const x0 = L + i * gw + (gw - k * bw) / 2;
      o.series.forEach((s, j) => { if (s.line) return; const v = s.vals[i]; g += `<rect x="${(x0 + j * bw).toFixed(1)}" y="${sy(v).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${(H - B - sy(v)).toFixed(1)}" fill="${s.color}" fill-opacity="${s.fill ?? 0.7}"/>`; });
      g += `<text x="${(L + i * gw + gw / 2).toFixed(1)}" y="${H - B + 17}" text-anchor="middle">${c}</text>`;
    });
    o.series.filter(s => s.line).forEach(s => {
      const pts = s.vals.map((v, i) => `${(L + i * gw + gw / 2).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
      g += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.4" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    });
    if (o.xlabel) g += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${o.xlabel}</text>`;
    if (o.ylabel) g += `<text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria || 'Bar chart'}">${g}</svg>`;
  }

  // ------------------------------------------------------------------ 12.1 model collapse
  function collapse() {
    const el = $('#w-collapse'), M = D.C; if (!el || !M) return;
    body(el, `<div class="row">
        <label for="mc-lam">Real data in each generation’s mix <input id="mc-lam" type="range" min="0" max="1" step="0.05" value="0.25"><output id="mc-lam-out">25%</output></label>
        <div class="seg" role="group" aria-label="Samples per generation" data-seg="n"></div></div>
      <div class="split"><div class="scroll" id="mc-chart"></div><div class="readout" id="mc-out"></div></div>`);
    const V = M.V, G = M.G;
    const real = Array.from({ length: V }, (_, i) => Math.pow(i + 1, -1.1)), Z = sum(real); for (let i = 0; i < V; i++) real[i] /= Z;
    const N = seg(el, 'n', [['5000', '5,000 samples per generation'], ['1000', '1,000'], ['20000', '20,000']], () => run());
    let mine = null, job = 0;
    function draw() {
      const ser = [['0.0', K.red, '0% real'], ['0.1', K.gold, '10%'], ['0.5', K.green, '50%']].map(([k, c]) => ({ pts: M.mix[k].surviving.map((v, i) => [i, v]), color: c, width: 1.5 }));
      if (mine) ser.push({ pts: mine.surv.map((v, i) => [i, v]), color: K.yellow, width: 2.8 });
      $('#mc-chart', el).innerHTML = chart(Object.assign({ W: 660, H: 380, xr: [0, G], yr: [0, 1000], xticks: [0, 5, 10, 15, 20, 25, 30], yticks: [0, 200, 400, 600, 800, 1000],
        xlabel: 'generation', ylabel: 'facts with any probability left', series: ser, aria: 'Facts surviving across generations' }, cw(el))) +
        legend([{ color: K.red, label: '0% real (measured, 30 seeds)' }, { color: K.gold, label: '10% real' }, { color: K.green, label: '50% real' }, { color: K.yellow, label: 'your setting (one run)' }]);
      const lam = +$('#mc-lam', el).value;
      $('#mc-out', el).innerHTML = mine ? `<div class="big">${mine.surv[G]} <span style="font-size:0.5em;color:var(--muted)">facts left after ${G} generations</span></div><dl>
        <dt>Real data</dt><dd>${pct(lam)} of each generation’s training mix</dd>
        <dt>Samples</dt><dd>${(+N()).toLocaleString('en-US')} per generation</dd>
        <dt>Entropy</dt><dd>${mine.H[0].toFixed(2)} → ${mine.H[G].toFixed(2)} nats</dd></dl>
        <p>A fact that is not sampled in one generation gets probability 0 and only real data can bring it back. More samples per generation slow the loss; real data in the mix sets a floor under it.</p>` : '<p>Running…</p>';
    }
    function run() {
      const id = ++job, lam = +$('#mc-lam', el).value, n = +N(), g = rng(4242);
      let m = real.slice(); const surv = [], H = [];
      for (let gen = 0; gen <= G; gen++) {
        surv.push(m.filter(v => v > 0).length); H.push(ent(m));
        const mix = m.map((v, i) => (1 - lam) * v + lam * real[i]), cdf = []; let c = 0; for (const v of mix) { c += v; cdf.push(c); }
        const cnt = new Float64Array(V);
        for (let k = 0; k < n; k++) { const u = g.u() * c; let lo = 0, hi = V - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; } cnt[lo]++; }
        m = Array.from(cnt, v => v / n);
      }
      if (id !== job) return;
      mine = { surv, H }; draw();
    }
    $('#mc-lam', el).oninput = e => { $('#mc-lam-out', el).textContent = pct(+e.target.value); setTimeout(run, 0); };
    draw(); setTimeout(run, 0);
  }

  // ------------------------------------------------------------------ 12.2 temperature
  function temp() {
    const el = $('#w-temp'), B = D.B; if (!el || !B) return;
    body(el, `<div class="row"><label for="tp-t">Temperature τ <input id="tp-t" type="range" min="-2" max="3" step="0.05" value="0"><output id="tp-t-out">1.00</output></label></div>
      <div class="split"><div id="tp-bars"></div><div class="readout" id="tp-out"></div></div>`);
    const draw = () => {
      const tau = Math.pow(2, +$('#tp-t', el).value), q = softmax(B.logits.map(v => v / tau));
      $('#tp-t-out', el).textContent = tau.toFixed(2);
      $('#tp-bars', el).innerHTML = `<div class="bars">${B.words.map((w, i) => `<div class="b"><span>${w}</span><span><i style="width:${(100 * q[i]).toFixed(1)}%;background:${K.teal}"></i></span><span>${q[i].toFixed(3)}</span></div>`).join('')}</div>
        <p class="src">Teacher logits ${B.logits.map(v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(1)).join(', ')} for the next token after “The capital of France is”. Illustrative numbers.</p>`;
      const H = ent(q), r = Math.exp((B.logits[1] - B.logits[5]) / tau);
      $('#tp-out', el).innerHTML = `<div class="big">${H.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">nats of entropy (max ${Math.log(6).toFixed(2)})</span></div><dl>
        <dt>p(Lyon) / p(banana)</dt><dd>e<sup>(3.2 + 2.0)/τ</sup> = ${r < 1000 ? r.toFixed(1) : r.toExponential(1)}</dd>
        <dt>Order of the classes</dt><dd>never changes: τ only rescales the gaps</dd></dl>
        <p>${tau <= 1 ? 'At low temperature the soft label is close to one-hot: the wrong answers get almost no probability, so their ranking barely reaches the loss.' : 'At higher temperature the wrong answers get visible probability, and the student is trained on how much more plausible Lyon is than banana.'} As τ grows without limit every answer tends to 1/6 and the information is lost again.</p>`;
    };
    $('#tp-t', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ 12.3.2 exposure-bias chain
  function chain() {
    const el = $('#w-chain'); if (!el) return;
    body(el, `<div class="row">
        <label for="ch-e">Slip rate ε <input id="ch-e" type="range" min="-4" max="-1" step="0.1" value="-3"><output id="ch-e-out">0.001</output></label>
        <label for="ch-r">Chance of recovering per step, with on-policy training <input id="ch-r" type="range" min="0.05" max="1" step="0.05" value="1"><output id="ch-r-out">1.00</output></label></div>
      <div class="split"><div class="scroll" id="ch-chart"></div><div class="readout" id="ch-out"></div></div>`);
    const cost = (eps, L, rec) => { let off = 0, tot = 0; const out = []; for (let t = 1; t <= L; t++) { off = off * (1 - rec) + (1 - off) * eps; tot += off; out.push(tot); } return out; };
    const draw = () => {
      const eps = Math.pow(10, +$('#ch-e', el).value), rec = +$('#ch-r', el).value * (1 - eps), Lmax = 10000;
      $('#ch-e-out', el).textContent = eps < 0.01 ? eps.toFixed(4) : eps.toFixed(3);
      $('#ch-r-out', el).textContent = (+$('#ch-r', el).value).toFixed(2);
      const bc = cost(eps, Lmax, 0), dg = cost(eps, Lmax, rec);
      const Ls = []; for (let e = 0; e <= 4.001; e += 0.05) Ls.push(Math.round(Math.pow(10, e)));
      const lg = v => Math.log10(Math.max(v, 1e-6));
      const ser = [{ pts: Ls.map(L => [lg(L), lg(bc[L - 1])]), color: K.grey, width: 2.4 }, { pts: Ls.map(L => [lg(L), lg(dg[L - 1])]), color: K.blue, width: 2.4 },
        { pts: Ls.map(L => [lg(L), lg(eps * L * L / 2)]), color: K.grey, width: 1, dash: '4 4' }, { pts: Ls.map(L => [lg(L), lg(eps * L)]), color: K.blue, width: 1, dash: '4 4' }];
      const lab = v => (v >= 0 ? String(Math.round(Math.pow(10, v))).replace(/\B(?=(\d{3})+(?!\d))/g, ',') : '10' + String(v).replace('-', '⁻').replace('1', '¹').replace('2', '²').replace('3', '³').replace('4', '⁴').replace('5', '⁵'));
      $('#ch-chart', el).innerHTML = chart(Object.assign({ W: 660, H: 380, xr: [0, 4], yr: [-5, 4], xticks: [0, 1, 2, 3, 4], yticks: [-4, -2, 0, 2, 4], xfmt: lab, yfmt: lab,
        xlabel: 'sequence length L (log scale)', ylabel: 'expected off-path steps (log scale)', series: ser, aria: 'Expected off-path steps against length' }, cw(el))) +
        legend([{ color: K.grey, label: 'never recovers (offline KD)' }, { color: K.blue, label: 'recovers (on-policy)' }, { color: K.white, label: 'dashed: εL²/2 and εL' }]);
      const at = L => [bc[L - 1], dg[L - 1]];
      const [b1, d1] = at(1000);
      $('#ch-out', el).innerHTML = `<div class="big">${(b1 / d1).toFixed(0)}× <span style="font-size:0.5em;color:var(--muted)">more off-path steps at L = 1,000</span></div><dl>
        <dt>Never recovering</dt><dd>${b1.toFixed(2)} (εL²/2 = ${(eps * 1e6 / 2).toFixed(1)})</dd>
        <dt>Recovering</dt><dd>${d1.toFixed(3)} (εL = ${(eps * 1000).toFixed(2)})</dd></dl>
        <p>Two states: on the teacher’s path or off it. On it, the student slips with probability ε. Off it, an offline-trained student has never seen the state and stays off (the worst case behind eq. 148); an on-policy-trained one gets back with the chance you set. The grey curve bends over once εL is near 1: by then almost every sequence has slipped, and the cost can grow no faster than L.</p>`;
    };
    $('#ch-e', el).oninput = draw; $('#ch-r', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ 12.3.2 forward against reverse KL
  function klfit() {
    const el = $('#w-kl'); if (!el) return;
    body(el, `<div class="row">
        <label for="kl-sep">Distance between the teacher’s two bumps <input id="kl-sep" type="range" min="2" max="30" step="1" value="19"><output id="kl-sep-out">19</output></label>
        <label for="kl-w">Weight of the left bump <input id="kl-w" type="range" min="0.2" max="0.8" step="0.05" value="0.6"><output id="kl-w-out">0.60</output></label></div>
      <div class="split"><div class="scroll" id="kl-chart"></div><div class="readout" id="kl-out"></div></div>`);
    const V = 40, xs = Array.from({ length: V }, (_, i) => i);
    const bump = (mu, sd) => softmax(xs.map(x => -0.5 * ((x - mu) / sd) ** 2));
    const sds = Array.from({ length: 70 }, (_, i) => Math.exp(Math.log(0.6) + i * (Math.log(25) - Math.log(0.6)) / 69));
    const cache = {};
    function fit(teacher) {
      let bf = [1e9], br = [1e9];
      for (let mu = 0; mu <= V - 1 + 1e-9; mu += 0.25) for (const sd of sds) {
        const key = mu + '|' + sd, st = cache[key] || (cache[key] = bump(mu, sd));
        const f = kl(teacher, st), r = kl(st, teacher);
        if (f < bf[0]) bf = [f, mu, sd, st]; if (r < br[0]) br = [r, mu, sd, st];
      }
      return { fwd: bf, rev: br };
    }
    const draw = () => {
      const sep = +$('#kl-sep', el).value, w = +$('#kl-w', el).value;
      $('#kl-sep-out', el).textContent = sep; $('#kl-w-out', el).textContent = w.toFixed(2);
      const m1 = 19.5 - sep / 2, m2 = 19.5 + sep / 2, a = bump(m1, 3), b = bump(m2, 3), teacher = a.map((v, i) => w * v + (1 - w) * b[i]);
      const F = fit(teacher), ymax = Math.max(...teacher, ...F.fwd[3], ...F.rev[3]) * 1.15;
      const steps = arr => { const p = []; arr.forEach((v, i) => { p.push([i - 0.5, v], [i + 0.5, v]); }); return p; };
      $('#kl-chart', el).innerHTML = chart(Object.assign({ W: 660, H: 360, xr: [-0.5, V - 0.5], yr: [0, ymax], xticks: [0, 10, 20, 30, 39], yticks: [0, +(ymax / 2).toFixed(2), +(ymax * 0.9).toFixed(2)],
        xlabel: 'token id', ylabel: 'probability', aria: 'Teacher and two fitted students',
        series: [{ pts: steps(teacher), color: K.teal, width: 2.2 }, { pts: steps(F.fwd[3]), color: K.white, width: 2, dash: '6 4' }, { pts: steps(F.rev[3]), color: K.blue, width: 2.6 }] }, cw(el))) +
        legend([{ color: K.teal, label: 'teacher' }, { color: K.white, label: 'student fitted by forward KL (offline KD)' }, { color: K.blue, label: 'student fitted by reverse KL (OPD)' }]);
      const lo = Math.round(Math.min(m1, m2) + 6), hi = Math.round(Math.max(m1, m2) - 6), mass = p => (hi >= lo ? sum(p.slice(Math.max(0, lo), hi + 1)) : 0);
      $('#kl-out', el).innerHTML = `<dl><dt>Forward KL fit</dt><dd>centre ${F.fwd[1].toFixed(1)}, width ${F.fwd[2].toFixed(1)}</dd>
        <dt>Reverse KL fit</dt><dd>centre ${F.rev[1].toFixed(1)}, width ${F.rev[2].toFixed(1)}</dd>
        ${hi >= lo ? `<dt>Mass between the bumps (${lo}–${hi})</dt><dd>teacher ${mass(teacher).toFixed(3)} · forward ${mass(F.fwd[3]).toFixed(3)} · reverse ${mass(F.rev[3]).toFixed(3)}</dd>` : ''}</dl>
        <p>The student is one bump; the teacher is two. The forward KL, 𝔼<sub>teacher</sub>[log teacher − log student], is huge wherever the teacher has mass and the student has none, so its student stretches over both bumps and puts mass in the valley where the teacher has almost none: the book’s “overestimate low-probability regions”. The reverse KL is paid only where the student has mass, so its student sits on one bump. Move the bumps together and the two fits agree.</p>`;
    };
    $('#kl-sep', el).oninput = draw; $('#kl-w', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ 12.3.2 measured: bigram student, second-order teacher
  function bigram() {
    const el = $('#w-bigram'), F = D.F; if (!el || !F) return;
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 340, xr: [0, 64], yr: [0, 1], xticks: [1, 8, 16, 24, 32, 48, 64], yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct,
      xlabel: 'sequence length L', ylabel: 'P(no forbidden token in L)', aria: 'Clean sequences against length',
      series: [{ pts: F.lens.map((L, i) => [L, F.clean_vs_L.teacher[i]]), color: K.teal, width: 2, points: true }, { pts: F.lens.map((L, i) => [L, F.clean_vs_L.opd[i]]), color: K.blue, width: 2.4, points: true },
        { pts: F.lens.map((L, i) => [L, F.clean_vs_L.offline_kd[i]]), color: K.white, width: 2, dash: '6 4', points: true }] })}</div></div>
      ${legend([{ color: K.teal, label: 'teacher (second order)' }, { color: K.blue, label: 'bigram student by on-policy distillation' }, { color: K.white, label: 'bigram student by offline KD' }])}
      <p class="src">Six tokens; the teacher never repeats either of the last two tokens (their probability is cut by e⁻⁸). Exact dynamic programming over the last two tokens; no sampling. OPD is iterated ${F.opd_iters} times, damped by one half; the last iteration changes no probability by more than ${F.opd_last_delta.toExponential(0)}.</p>`);
    const tg = $('#t-grid'), Gd = F.grid;
    if (tg && Gd) tg.innerHTML = [['forward KL', 'off_fwd', 'on_fwd'], ['reverse KL', 'off_rev', 'on_rev']].map(([n, a, b]) =>
      `<tr><td>${n}</td>${[a, b].map(k => `<td>${(100 * Gd[k].err_per_token).toFixed(1)}% · ${(100 * Gd[k].p_clean).toFixed(1)}%</td>`).join('')}</tr>`).join('');
    const tb = $('#t-bigram');
    if (tb) tb.innerHTML = [['offline KD (eq. 145)', F.offline_kd], ['on-policy distillation (eq. 149)', F.opd]].map(([n, e]) =>
      `<tr><td>${n}</td><td>${(100 * e.err_per_token).toFixed(1)}%</td><td>${(100 * e.p_clean).toFixed(1)}%</td><td>${e.teacher_logp.toFixed(2)}</td><td>${e.student_logp_teacher.toFixed(2)}</td><td>${e.entropy.toFixed(2)}</td></tr>`).join('') +
      `<tr><td>teacher</td><td>${(100 * F.teacher.err_per_token).toFixed(2)}%</td><td>${(100 * F.teacher.p_clean).toFixed(1)}%</td><td>n/a</td><td>n/a</td><td>${F.teacher.entropy.toFixed(2)}</td></tr>`;
  }

  // ------------------------------------------------------------------ 12.3.3 multi-teacher OPD
  function mopd() {
    const el = $('#w-mopd'); if (!el) return;
    body(el, `<div class="row"><label for="mo-w">Weight on the maths teacher, w₁(s) <input id="mo-w" type="range" min="0" max="1" step="0.05" value="0.5"><output id="mo-w-out">0.50</output></label></div>
      <div class="split"><div class="scroll" id="mo-bars"></div><div class="readout" id="mo-out"></div></div>`);
    const toks = ['=', '42', 'def', 'return', 'x', 'so', 'the', '∴'];
    const t1 = softmax([2.2, 1.8, -3.5, -2.5, 1.0, 1.4, 0.8, 1.2]);   // a maths teacher: rules out code tokens
    const t2 = softmax([0.4, 0.2, 2.2, 1.9, 1.6, -3.0, 0.4, -3.0]);   // a code teacher: rules out "so" and "∴"
    const draw = () => {
      const w = +$('#mo-w', el).value; $('#mo-w-out', el).textContent = w.toFixed(2);
      const geo = softmax(t1.map((v, i) => w * Math.log(v) + (1 - w) * Math.log(t2[i]))), ari = t1.map((v, i) => w * v + (1 - w) * t2[i]);
      const obj = p => w * kl(p, t1) + (1 - w) * kl(p, t2);
      $('#mo-bars', el).innerHTML = barsSVG({ W: 560, H: 300, cats: toks, ymax: 0.6, yticks: [0, 0.2, 0.4, 0.6], ylabel: 'probability', aria: 'Two teachers and the student optimum',
        series: [{ vals: t1, color: K.teal, fill: 0.85 }, { vals: t2, color: K.teal, fill: 0.35 }, { vals: geo, color: K.blue, fill: 0.9 }, { vals: ari, color: K.white, line: true, dash: '5 4' }] }) +
        legend([{ color: K.teal, label: 'maths teacher (solid)' }, { color: '#2e6b5c', label: 'code teacher (faint)' }, { color: K.blue, label: 'student optimum: geometric mean' }, { color: K.white, label: 'arithmetic mixture' }]);
      $('#mo-out', el).innerHTML = `<dl><dt>Σ w<sub>k</sub> KL(student ‖ teacher<sub>k</sub>)</dt><dd>${obj(geo).toFixed(3)} at the geometric mean · ${obj(ari).toFixed(3)} at the arithmetic mixture</dd>
        <dt>Student’s mass on “def” + “return”</dt><dd>${(geo[2] + geo[3]).toFixed(3)} (mixture ${(ari[2] + ari[3]).toFixed(3)})</dd></dl>
        <p>Eq. (151) is minimised by <i>p</i> ∝ Π<sub>k</sub> π<sub>T<sub>k</sub></sub><sup>w<sub>k</sub></sup>. A token that one well-weighted teacher rules out stays ruled out for the student, even if the other teacher likes it; an arithmetic mixture would keep it. That is why MOPD sets the weights per prompt: on a maths prompt the code teacher’s vetoes should not count.</p>`;
    };
    $('#mo-w', el).oninput = draw; draw();
  }

  // ------------------------------------------------------------------ 12.4.1 measured: human against AI labels
  function hvai() {
    const el = $('#w-hvai'), I = D.I; if (!el || !I) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Horizontal axis" data-seg="x"></div></div><div class="single"><div class="scroll"></div></div>
      ${legend([{ color: K.pink, label: 'human labels: 25% flipped, no bias' }, { color: K.teal, label: 'AI labels: consistent, half-weight on length' }, { color: K.grey, label: `limit predicted for the AI-trained model: ${I.predicted_ai_limit.toFixed(3)}` }])}
      <p class="src">Accuracy = share of 50,000 held-out pairs the fitted reward model ranks by true quality. Mean of ${I.seeds} seeds; the standard error is under 0.01 from 100 labels on. Prices from p. 160: $1 a human label, $0.01 an AI label.</p>`);
    const xa = seg(el, 'x', [['n', 'by number of labels'], ['usd', 'by money spent']], () => draw());
    const draw = () => {
      const usd = xa() === 'usd', f = name => I.N.map((n, i) => [Math.log10(usd ? n * I.cost[name] : n), I[name][i]]);
      const ticks = usd ? [-1, 0, 1, 2, 3, 4] : [1, 2, 3, 4], fmt = v => (usd ? '$' + (v < 0 ? '0.1' : Math.pow(10, v).toLocaleString('en-US')) : Math.pow(10, v).toLocaleString('en-US'));
      $('.scroll', el).innerHTML = chart({ W: 900, H: 360, xr: usd ? [-1, 4.4] : [1, 4.4], yr: [0.7, 1], xticks: ticks, yticks: [0.7, 0.8, 0.9, 1], xfmt: fmt, yfmt: pct,
        xlabel: usd ? 'dollars spent on labels (log scale)' : 'labels (log scale)', ylabel: 'pairs ranked correctly', aria: 'Reward-model accuracy against labels',
        series: [{ pts: f('human'), color: K.pink, width: 2.4, points: true }, { pts: f('ai'), color: K.teal, width: 2.4, points: true }], hlines: [{ y: I.predicted_ai_limit, color: '#888', label: '1 − arctan(0.5)/π', left: true }] });
    };
    draw();
  }

  // ------------------------------------------------------------------ 12.4.2 measured: a judge asked k times
  function judge() {
    const el = $('#w-judge'), J = D.J; if (!el || !J) return;
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 320, xr: [0, 33], yr: [0.7, 1], xticks: J.ks, yticks: [0.7, 0.8, 0.9, 1], yfmt: pct, xlabel: 'calls to the judge per pair, k',
      ylabel: 'pairs judged correctly', aria: 'Judge accuracy against calls',
      series: [{ pts: J.ks.map((k, i) => [k, J.same_order[i]]), color: K.red, width: 2.4, points: true }, { pts: J.ks.map((k, i) => [k, J.both_orders[i]]), color: K.green, width: 2.4, points: true }] })}</div></div>
      ${legend([{ color: K.red, label: 'k calls, always the same order: majority vote' }, { color: K.green, label: 'half the calls in each order' }])}
      <p class="src">k calls in all; with both orders, k/2 in each. One call: ${(100 * J.same_order[0]).toFixed(1)}% either way. At k = ${J.ks.at(-1)}: ${(100 * J.same_order.at(-1)).toFixed(1)}% in one order, ${(100 * J.both_orders.at(-1)).toFixed(1)}% with both orders. The one-order curve flattens because its votes all share the position bias.</p>`);
  }

  // ------------------------------------------------------------------ exercises: the GPU runs
  function ex1() {
    const el = $('#c-ex1'), Bx = D.box && D.box.train; if (!el) return;
    if (!Bx || !Bx.steps || !Bx.steps.length) { body(el, '<p>The training run had not produced a log when this page was built.</p>'); return; }
    const st = Bx.steps, xs = st.map((_, i) => i), n = st.length;
    const smooth = (a, k = 5) => a.map((_, i) => { const lo = Math.max(0, i - k + 1), w = a.slice(lo, i + 1); return sum(w) / w.length; });
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Metric" data-seg="m"></div></div><div class="single"><div class="scroll"></div></div><p class="src" id="ex1-src"></p>`);
    const m = seg(el, 'm', [['reward', 'reward'], ['skipped', 'skipped'], ['loss', 'loss'], ['grad_norm', 'grad_norm']], () => draw());
    const draw = () => {
      const key = m(), y = st.map(r => r[key]), sm = smooth(y), mx = Math.max(...y) * 1.1 || 1, mag = Math.pow(10, Math.floor(Math.log10(mx))), top = key === 'reward' ? 1 : Math.ceil(mx / mag) * mag;
      const col = { reward: K.gold, skipped: K.pink, loss: K.lav, grad_norm: K.grey }[key];
      const yt = [0, top / 4, top / 2, 3 * top / 4, top].map(v => +v.toPrecision(3));
      $('.scroll', el).innerHTML = chart(Object.assign({ W: 900, H: 340, xr: [0, n - 1], yr: [0, top], xticks: [0, Math.round(n / 4), Math.round(n / 2), Math.round(3 * n / 4), n - 1], yticks: yt,
        xlabel: 'optimizer step', ylabel: key, aria: 'SDPO training curve',
        series: [{ pts: xs.map(i => [i, y[i]]), color: col, width: 1, opacity: 0.5, points: true }, { pts: xs.map(i => [i, sm[i]]), color: col, width: 2.6 }] }, cw(el)));
      $('#ex1-src', el).textContent = `Dots: each step; line: mean of the last 5 steps. ${n} steps of ${Bx.config.prompts_per_step} prompts × ${Bx.config.num_rollouts} rollouts, ${Bx.config.model_name}, lr ${Bx.config.lr.toExponential(0)}, kl_top_k ${Bx.config.kl_top_k}. Wall time ${(st[n - 1].wall_s / 3600).toFixed(1)} h on one RTX 5080.`;
    };
    draw();
  }
  function ex2() {
    const P = D.box && D.box.probe, el = $('#c-ex2a');
    if (el && P && P.groups) {
      const cs = P.groups.map(g => g.scores.filter(v => v >= 1).length), N = P.config.n, ns = [1, 2, 4, 8, 12, 16];
      const comb = (a, b) => { if (b < 0 || b > a) return 0; let r = 1; for (let i = 1; i <= b; i++) r = r * (a - b + i) / i; return r; };
      const skip = n => sum(cs.map(c => comb(N - c, n) / comb(N, n))) / cs.length;
      const zero = cs.filter(c => c === 0).length / cs.length;
      const T = D.box.train;
      const accepted = T && T.groups ? T.groups.filter(g => g.step < 10) : [];
      const meas = accepted.length ? accepted.filter(g => !g.scores.some(v => v >= 1)).length / accepted.length : null;
      body(el, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 320, xr: [0, 16], yr: [0, 1], xticks: ns, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: pct, xlabel: 'num_rollouts n',
        ylabel: 'P(prompt skipped)', aria: 'Skip probability against rollouts', hlines: [{ y: zero, color: '#888' }],
        series: [{ pts: ns.map(n => [n, Math.pow(1 - sum(cs) / (cs.length * N), n)]), color: K.grey, width: 1.8, dash: '6 4' }, { pts: ns.map(n => [n, skip(n)]), color: K.pink, width: 2.4, points: true }].concat(meas != null ? [{ pts: [[8, meas]], color: K.yellow, width: 1, points: true }] : []) }, cw(el)))}</div></div>
        ${legend([{ color: K.pink, label: 'from the 16-rollout probe: chance that n of the 16 contain no exact answer' }, { color: K.grey, label: '(1 − mean p)ⁿ: the same average rate for every prompt' }, { color: '#888', label: `horizontal floor: prompts never solved in 16 tries (${pct(zero)})` }].concat(meas != null ? [{ color: K.yellow, label: `training run, first 10 steps, n = 8: ${pct(meas)}` }] : []))}`);
      window.CH12_EX2 = { skip: ns.map(n => [n, skip(n)]), zero, meas, polled: accepted.length, mean_rate: sum(cs) / (cs.length * N) };
    }
    const Q = D.box && D.box.topk, el2 = $('#c-ex2b');
    if (el2 && Q && Q.rows && Q.rows.length) {
      const ks = Q.config.ks, n = Q.rows.length, avg = (key, f) => ks.map(k => sum(Q.rows.map(r => f(r[key][String(k)], r))) / n);
      const cos = avg('k', r => r.cos), ratio = avg('k', (r, row) => r.loss / row.full.loss);
      const cos32 = avg('k32', r => r.cos), ratio32 = avg('k32', (r, row) => r.loss / row.full.loss);
      const mean = f => sum(Q.rows.map(f)) / n;
      const medRange = arr => {
        const a = arr.slice().sort((x, y) => x - y), m = a.length, med = m % 2 ? a[(m - 1) / 2] : (a[m / 2 - 1] + a[m / 2]) / 2;
        return `${med.toFixed(2)} <span style="color:var(--dim)">[${a[0].toFixed(2)}–${a[m - 1].toFixed(2)}]</span>`;
      };
      body(el2, `<div class="single"><div class="scroll">${chart(Object.assign({ W: 900, H: 320, xlog: true, xr: [1, 1000], yr: [0, 1.4], xticks: ks, yticks: [0, 0.25, 0.5, 0.75, 1, 1.25], xlabel: 'kl_top_k (log scale)',
        ylabel: 'against the exact KL', aria: 'Top-k KL against exact', hlines: [{ y: 1, color: '#666' }],
        series: [{ pts: ks.map((k, i) => [k, cos32[i]]), color: K.lav, width: 2.4, points: true }, { pts: ks.map((k, i) => [k, ratio32[i]]), color: K.lav, width: 1.6, dash: '6 4', points: true },
          { pts: ks.map((k, i) => [k, cos[i]]), color: K.red, width: 2.4, points: true }, { pts: ks.map((k, i) => [k, ratio[i]]), color: K.red, width: 1.6, dash: '6 4', points: true }] }, cw(el2)))}</div></div>
        ${legend([{ color: K.lav, label: 'top-k in float32: gradient cosine (solid), loss ratio (dashed)' }, { color: K.red, label: 'the repository’s loss.py, bfloat16: the same two' }])}
        <div class="tablewrap"><table class="data"><thead><tr><th>kl_top_k</th>${ks.map(k => `<th>${k}</th>`).join('')}<th>exact</th></tr></thead><tbody>
        <tr><td>float32: loss ÷ exact</td>${ratio32.map(v => `<td>${v.toFixed(3)}</td>`).join('')}<td>1</td></tr>
        <tr><td>float32: gradient cosine</td>${cos32.map(v => `<td>${v.toFixed(4)}</td>`).join('')}<td>1</td></tr>
        <tr><td>bfloat16 (repository): loss ÷ exact</td>${ratio.map(v => `<td>${v.toFixed(3)}</td>`).join('')}<td>1</td></tr>
        <tr><td>bfloat16 (repository): gradient cosine</td>${cos.map(v => `<td>${v.toFixed(3)}</td>`).join('')}<td>1</td></tr>
        <tr><td>seconds, fwd + bwd: median [range]</td>${ks.map(k => `<td>${medRange(Q.rows.map(r => r.k[String(k)].s))}</td>`).join('')}<td>${medRange(Q.rows.map(r => r.full.s))}</td></tr>
        <tr><td>peak GPU memory, GB (repository)</td>${avg('k', r => r.gb).map(v => `<td>${v.toFixed(2)}</td>`).join('')}<td>${mean(r => r.full.gb).toFixed(2)}</td></tr>
        </tbody></table></div>
        <p class="src">${n} SDPO batches of 4 rollouts (${Q.rows.map(r => r.tokens).join(', ')} completion tokens) from untrained Qwen3-0.6B; every variant is computed on the same rollouts and the same weights. “Exact” is the reverse KL over all 151,936 tokens in float32. Times are noisy: the card was shared.</p>`);
      window.CH12_EX2B = { ks, cos, ratio, cos32, ratio32 };
    }
  }

  function all() { collapse(); temp(); chain(); klfit(); bigram(); mopd(); hvai(); judge(); ex1(); ex2(); }
  try { all(); } catch (e) { console.error('[ch12 widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
