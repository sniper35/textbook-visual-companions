/* Xiao & Zhu, Sections 2.1-2.2 — interactive and measured figures. Data: window.CH02A (assets/ch02a-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH02A || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i${i.dash ? ' style="background:repeating-linear-gradient(90deg,currentColor 0 5px,transparent 5px 9px)"' : ''}></i>${i.label}</span>`).join('')}</p>`;
  const cw = el => (el.closest('details') ? { W: 560, H: 320, R: 34, L: 56 } : null);
  const big = n => (n >= 1e9 ? (n / 1e9).toFixed(n >= 1e11 ? 0 : n >= 1e10 ? 1 : 2) + 'B' : (n / 1e6).toFixed(0) + 'M');
  const sup = e => '10' + String(e).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'['0123456789'.indexOf(c)] || (c === '-' ? '⁻' : c)).join('');
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }

  // ------------------------------------------------------------------ Table 2.2 recomputed
  function table22() {
    const el = $('#w-table22'), T = D.numbers && D.numbers.table22; if (!el || !T) return;
    const rows = T.map(r => {
      const diff = r.kv !== r.book_kv;
      return `<tr><td>${r.name}</td><td>${r.L}</td><td>${r.d.toLocaleString('en-US')}</td><td${diff ? ' class="bad"' : ''}>${r.q}/${r.book_kv}</td><td>${r.q}/${r.kv}</td>
        <td>${big(r.params)}</td><td${diff ? ' class="bad"' : ''}>${diff ? big(r.params_book) : '='}</td><td>${(r.kv_bytes_per_token / 1024).toFixed(0)} KiB</td></tr>`;
    }).join('');
    body(el, `<div class="tablewrap" style="margin-top:12px"><table class="data"><thead><tr><th>Model</th><th><i>L</i></th><th><i>d</i></th><th>heads, book</th><th>heads, config</th><th>params, config</th><th>params, book’s heads</th><th>KV cache / token</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="src">Heads are query/key-value. Parameters: all weight matrices and embeddings from each config.json (tied input and output embeddings counted once), norms and biases left out, which changes no row by more than 0.1%. “=” means the book’s heads give the same count. KV cache per token: 2 × <i>L</i> × KV heads × head width × 2 bytes (bfloat16), the memory a served model needs for every token of context; Section 2.3 is about shrinking it. <code>checks/ch02a_numbers.py</code>, part 1; configs cached in <code>data/ch02a-configs.json</code>. DeepSeek-V3 is left out: its MoE and latent attention need more than this formula.</p>`);
  }

  // ------------------------------------------------------------------ training curve (2.1.2)
  function trainloss() {
    const el = $('#w-trainloss'), N = D.norm; if (!el || !N) return;
    const runs = N.runs.filter(r => r.layers === 3 && r.norm === 'pre' && r.lr === 0.003);
    const H1 = D.scaling ? D.scaling.unigram : 3.184;
    const ser = runs.map((r, i) => ({ pts: [[0, Math.log(96)]].concat(r.curve), color: i ? K.blue : K.teal, width: 2.2, points: true }));
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 340, xr: [0, 500], xticks: [0, 100, 200, 300, 400, 500], yr: [1.8, 4.8], yticks: [2, 2.5, 3, 3.5, 4, 4.5], xlabel: 'training steps (32 sequences of 64 characters each)', ylabel: 'held-out loss (nats per character)',
      series: ser, hlines: [{ y: Math.log(96), label: 'uniform over 96 symbols: log 96 = 4.56', color: '#777' }, { y: H1, label: `letter frequencies only: ${H1.toFixed(2)}`, color: K.gold }], aria: 'Held-out loss of a tiny character model' })}</div></div>
      ${legend([{ color: K.teal, label: 'seed 0' }, { color: K.blue, label: 'seed 1' }])}
      <p class="src">Pre-norm, <i>L</i> = 3, <i>d</i> = 32, 4 heads, 46k parameters, AdamW at 3 × 10⁻³, trained on the first 90% of the book’s text (580,184 characters) and evaluated on the last 10%. Step 0 is drawn at log 96, the loss of a uniform guess. After 500 steps the two seeds reach ${runs.map(r => r.final.toFixed(3)).join(' and ')}: below the ${H1.toFixed(2)} that knowing only how often each character occurs would give, so the model has learned something about which characters follow which. <code>checks/ch02a_train.py norm</code>.</p>`);
  }

  // ------------------------------------------------------------------ ranking loss explorer (2.1.4)
  function rank() {
    const el = $('#w-rank'); if (!el) return;
    const order = [1, 4, 2, 3], R = { 1: 1.2, 4: 0.7, 2: 0.1, 3: -0.5 };
    body(el, `<div class="split"><div id="rk-in">${order.map(k => `<div class="row" style="margin:8px 0"><label for="rk-${k}">score R(x, y${"₀₁₂₃₄"[k]}) <input id="rk-${k}" type="range" min="-3" max="3" step="0.1" value="${R[k]}"><output id="rk-o${k}"></output></label></div>`).join('')}
      <div class="row"><button type="button" class="btn" id="rk-rev">Reverse the scores</button><button type="button" class="btn" id="rk-eq">All equal</button><button type="button" class="btn" id="rk-reset">Reset</button></div></div>
      <div class="readout" id="rk-out"></div></div>`);
    const draw = () => {
      order.forEach(k => { $(`#rk-o${k}`, el).textContent = R[k].toFixed(1); $(`#rk-${k}`, el).value = R[k]; });
      const pairs = []; order.forEach((a, i) => order.slice(i + 1).forEach(b => pairs.push([a, b])));
      const ls = pairs.map(([a, b]) => Math.log1p(Math.exp(-(R[a] - R[b]))));
      const mean = ls.reduce((p, v) => p + v, 0) / ls.length, rev = pairs.filter(([a, b]) => R[a] < R[b]).length, tied = pairs.filter(([a, b]) => R[a] === R[b]).length, bad = rev + tied;
      const mx = Math.max(3.5, ...ls);
      $('#rk-out', el).innerHTML = `<div class="big">${mean.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">mean loss over 6 pairs</span></div>
        <div class="bars">${pairs.map(([a, b], i) => `<div class="b"><span>y${a} ≻ y${b}</span><span><i style="width:${(100 * ls[i] / mx).toFixed(1)}%;background:${R[a] > R[b] ? K.red : K.yellow}"></i></span><span>${ls[i].toFixed(3)}</span></div>`).join('')}</div>
        <p>${bad ? `${[rev ? `${rev} reversed` : '', tied ? `${tied} tied` : ''].filter(Boolean).join(', ')} of the 6 pairs (yellow). ` : 'Every pair is strictly in the right order. '}Each bar is −log Sigmoid(<i>R</i><sub>better</sub> − <i>R</i><sub>worse</sub>): log 2 = 0.693 for a tie, near 0 for a wide correct gap, and growing about linearly with a wrong gap. Only differences matter: adding the same number to every score changes nothing.</p>`;
    };
    order.forEach(k => { $(`#rk-${k}`, el).oninput = e => { R[k] = +e.target.value; draw(); }; });
    $('#rk-rev', el).onclick = () => { const v = order.map(k => R[k]).reverse(); order.forEach((k, i) => { R[k] = v[i]; }); draw(); };
    $('#rk-eq', el).onclick = () => { order.forEach(k => { R[k] = 0; }); draw(); };
    $('#rk-reset', el).onclick = () => { Object.assign(R, { 1: 1.2, 4: 0.7, 2: 0.1, 3: -0.5 }); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ Table 2.3 to scale
  function tokens() {
    const el = $('#w-tokens'); if (!el) return;
    const book = [['GPT-3 175B (trained on)', 0.3e12], ['Falcon-180B', 3.5e12], ['LLaMA-65B (book: LLaMA2-65B)', 1.4e12], ['PaLM 540B (book: 450B)', 0.78e12], ['Gemma-7B', 6e12]];
    const later = [['Llama 3.1 405B, 2024', 15.6e12], ['DeepSeek-V3, 2024', 14.8e12], ['Qwen2.5, 2024', 18e12], ['Qwen3, 2025', 36e12]];
    const lo = 1e11, hi = 4e13, w = v => (100 * Math.log10(v / lo) / Math.log10(hi / lo)).toFixed(1);
    const row = ([n, v], c) => `<div class="b" style="grid-template-columns:15em 1fr 4.5em"><span>${n}</span><span><i style="width:${w(v)}%;background:${c}"></i></span><span>${v >= 1e12 ? (v / 1e12).toFixed(v < 1e13 ? 2 : 1) + 'T' : (v / 1e9).toFixed(0) + 'B'}</span></div>`;
    body(el, `<div class="bars" style="margin-top:14px">${book.map(r => row(r, K.blue)).join('')}<div style="height:8px"></div>${later.map(r => row(r, K.grey)).join('')}</div>
      <p class="src">Training tokens. Bar length is on a log scale from 0.1T to 40T. Blue: the rows of Table 2.3, with the two names corrected (see the note) and GPT-3’s tokens trained rather than its dataset size. Grey: later models, from their reports (Dubey et al., 2024; DeepSeek-AI, 2024; Qwen Team, 2024 and 2025).</p>`);
  }

  // ------------------------------------------------------------------ norm placement experiment
  function normtrain() {
    const el = $('#w-normtrain'), N = D.norm; if (!el || !N) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Depth" data-seg="depth"></div><div class="seg" role="group" aria-label="Learning rate" data-seg="lr"></div></div>
      <div class="single"><div class="scroll" id="nt-chart"></div></div>${legend([{ color: K.red, label: 'post-norm (2.4)' }, { color: K.teal, label: 'pre-norm, F(LNorm(x)) + x' }, { color: K.lav, label: '(2.5) as printed, LNorm(F(x)) + x' }])}
      <p class="src">Held-out loss every 50 steps, two seeds per setting (solid and dashed). The gold line is the loss of a model that knows only how often each character occurs. <code>checks/ch02a_train.py norm</code>.</p>`);
    const H1 = D.scaling ? D.scaling.unigram : 3.184;
    const depth = seg(el, 'depth', [['12', '12 blocks'], ['3', '3 blocks']], draw), lr = seg(el, 'lr', [['0.01', 'lr 10⁻²'], ['0.003', 'lr 3 × 10⁻³'], ['0.001', 'lr 10⁻³']], draw);
    function draw() {
      const col = { post: K.red, pre: K.teal, printed: K.lav };
      const ser = N.runs.filter(r => r.layers === +depth() && Math.abs(r.lr - +lr()) < 1e-9).map(r => ({ pts: r.curve, color: col[r.norm], width: 2.2, dash: r.seed ? '6 4' : null }));
      $('#nt-chart', el).innerHTML = chart({ W: 900, H: 360, xr: [0, 500], xticks: [0, 100, 200, 300, 400, 500], yr: [1.8, 3.6], yticks: [2, 2.4, 2.8, 3.2, 3.6], xlabel: 'training steps', ylabel: 'held-out loss',
        series: ser, hlines: [{ y: H1, color: K.gold }], aria: "Held-out loss for three norm placements" });
    }
    draw();
    const t = $('#t-normtrain');
    if (t) {
      const S = N.summary, cell = k => { const [m, h] = S[k]; return `${m.toFixed(4)} ± ${h.toFixed(4)}`; };
      const lrs = [['1e-03', '10⁻³'], ['3e-03', '3 × 10⁻³'], ['1e-02', '10⁻²']];
      t.innerHTML = `<table class="data"><thead><tr><th>blocks, lr</th><th>post-norm (2.4)</th><th>pre-norm</th><th>(2.5) printed</th></tr></thead><tbody>${
        [3, 12].flatMap(L => lrs.map(([k, lab]) => {
          const vals = ['post', 'pre', 'printed'].map(n => S[`L${L}_${k}_${n}`][0]), best = Math.min(...vals);
          return `<tr><td>${L}, ${lab}</td>${['post', 'pre', 'printed'].map((n, i) => `<td${vals[i] === best ? ' style="color:#fff;font-weight:600"' : vals[i] > H1 - 0.05 ? ' class="bad"' : ''}>${cell(`L${L}_${k}_${n}`)}</td>`).join('')}</tr>`;
        })).join('')}</tbody></table>`;
    }
  }

  // ------------------------------------------------------------------ activation functions
  function act() {
    const el = $('#w-act'); if (!el) return;
    body(el, `<div class="row"><label for="ac-c">Swish slope c <input id="ac-c" type="range" min="0.2" max="6" step="0.1" value="1"><output id="ac-c-out">1.0</output></label>
      <label for="ac-g">gate z₂ = hW₂ <input id="ac-g" type="range" min="-2" max="2" step="0.1" value="1"><output id="ac-g-out">1.0</output></label></div>
      <div class="split"><div class="scroll" id="ac-chart"></div><div class="readout" id="ac-out"></div></div>`);
    const erf = x => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
    const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2)), swish = (x, c) => x / (1 + Math.exp(-c * x)), relu = x => Math.max(0, x);
    const draw = () => {
      const c = +$('#ac-c', el).value, g = +$('#ac-g', el).value, xs = Array.from({ length: 161 }, (_, i) => -4 + i * 0.05);
      $('#ac-chart', el).innerHTML = chart({ W: 620, H: 380, xr: [-4, 4], yr: [-2, 4], xticks: [-4, -2, 0, 2, 4], yticks: [-2, -1, 0, 1, 2, 3, 4], xlabel: 'input z = hW₁ (one entry)', ylabel: 'output',
        series: [{ pts: xs.map(x => [x, relu(x)]), color: K.grey, width: 2 }, { pts: xs.map(x => [x, gelu(x)]), color: K.teal, width: 2.4 }, { pts: xs.map(x => [x, swish(x, c)]), color: K.blue, width: 2.4 },
          { pts: xs.map(x => [x, swish(x, c) * g]), color: K.yellow, width: 2.4, dash: '6 4' }], aria: 'Activation functions' }) +
        legend([{ color: K.grey, label: 'ReLU (2.26)' }, { color: K.teal, label: 'GeLU (2.27)' }, { color: K.blue, label: `Swish, c = ${c.toFixed(1)}` }, { color: K.yellow, label: `SwiGLU: Swish(z) × z₂, z₂ = ${g.toFixed(1)}`, dash: true }]);
      $('#ac-out', el).innerHTML = `<dl><dt>at z = −1</dt><dd>ReLU 0 · GeLU ${gelu(-1).toFixed(3)} · Swish ${swish(-1, c).toFixed(3)}</dd><dt>at z = 2</dt><dd>ReLU 2 · GeLU ${gelu(2).toFixed(3)} · Swish ${swish(2, c).toFixed(3)}</dd></dl>
        <p>GeLU and Swish are smooth and let small negative inputs through with a small negative output. As <i>c</i> grows, Swish turns into ReLU; at <i>c</i> = 1.7 it is close to GeLU. The dashed curve is one entry of a gated unit (2.30): the Swish of one projection times a second projection <i>z</i><sub>2</sub> of the same input. Because <i>z</i><sub>2</sub> depends on the input too, the unit can scale, switch off, or flip the sign of its response, which a single activation cannot. Curves past [−2, 4] are clipped at the frame.</p>`;
      $('#ac-c-out', el).textContent = c.toFixed(1); $('#ac-g-out', el).textContent = g.toFixed(1);
    };
    $('#ac-c', el).oninput = draw; $('#ac-g', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ pipeline explorer
  function pipe() {
    const el = $('#w-pipe'); if (!el) return;
    body(el, `<div class="row"><label for="pp-l">stages <i>L</i> <input id="pp-l" type="range" min="2" max="8" step="1" value="4"><output id="pp-l-out">4</output></label>
      <label for="pp-k">micro-batches <i>k</i> <input id="pp-k" type="range" min="1" max="32" step="1" value="3"><output id="pp-k-out">3</output></label></div>
      <div class="split"><div class="scroll" id="pp-chart"></div><div class="readout" id="pp-out"></div></div>`);
    const draw = () => {
      const L = +$('#pp-l', el).value, k = +$('#pp-k', el).value, T = 2 * (k + L - 1);
      const W = 640, rowH = Math.min(34, 260 / L), sw = (W - 70) / T, H = L * (rowH + 4) + 30;
      let g = '';
      for (let w = 0; w < L; w++) {
        const y = 4 + (L - 1 - w) * (rowH + 4);
        g += `<text x="60" y="${y + rowH / 2 + 4}" text-anchor="end">w${w + 1}</text><rect x="66" y="${y}" width="${T * sw}" height="${rowH}" fill="#0d0f14"/>`;
        for (let j = 0; j < k; j++) {
          g += `<rect x="${66 + (w + j) * sw + 0.5}" y="${y + 1}" width="${Math.max(0.5, sw - 1)}" height="${rowH - 2}" fill="${K.lav}" opacity="0.75"/>`;
          g += `<rect x="${66 + (T - 1 - w - (k - 1) + j) * sw + 0.5}" y="${y + 1}" width="${Math.max(0.5, sw - 1)}" height="${rowH - 2}" fill="${K.red}" opacity="0.75"/>`;
        }
      }
      g += `<text x="${66 + T * sw}" y="${H - 6}" text-anchor="end">time: ${T} slots</text>`;
      $('#pp-chart', el).innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Pipeline schedule">${g}</svg>`;
      const frac = (L - 1) / (k + L - 1);
      $('#pp-out', el).innerHTML = `<div class="big">${(100 * frac).toFixed(1)}% <span style="font-size:0.5em;color:var(--muted)">of worker time idle</span></div>
        <dl><dt>bubble</dt><dd>(L − 1)/(k + L − 1) = ${L - 1}/${k + L - 1}</dd><dt>time</dt><dd>${T} slots for ${k} micro-batch${k > 1 ? 'es' : ''}; without pipelining ${2 * L * k}</dd></dl>
        <p>Lavender: forward pass of one micro-batch through one stage; red: its backward pass. All forwards run before any backward, as in the book’s picture (the GPipe schedule; Huang et al., 2019). More micro-batches shrink the bubble, but each one is smaller and keeps a GPU less busy.</p>`;
      $('#pp-l-out', el).textContent = L; $('#pp-k-out', el).textContent = k;
    };
    $('#pp-l', el).oninput = draw; $('#pp-k', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ measured scaling curve
  function scaling() {
    const el = $('#w-scaling'), S = D.scaling; if (!el || !S) return;
    const col = { small: K.blue, large: K.teal }, ser = [];
    const xs = Array.from({ length: 60 }, (_, i) => 10 ** (Math.log10(S.models.small.fit_from) + i * (Math.log10(6e5) - Math.log10(S.models.small.fit_from)) / 59));
    for (const [name, m] of Object.entries(S.models)) {
      ser.push({ pts: S.D.map((d, i) => [d, m.loss[i]]), color: col[name], width: 0.01, points: true });
      ser.push({ pts: xs.map(x => [x, m.fit.a * x ** m.fit.b + m.fit.e]), color: col[name], width: 2, dash: '6 4' });
    }
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 380, xlog: true, xr: [700, 8e5], xticks: [1e3, 1e4, 1e5, 1e6].filter(v => v <= 8e5), xfmt: v => sup(Math.round(Math.log10(v))), yr: [1.2, 3.4], yticks: [1.2, 1.6, 2, 2.4, 2.8, 3.2],
      xlabel: 'training characters D (log scale)', ylabel: 'best held-out loss', series: ser, hlines: [{ y: S.unigram, label: `letter frequencies only: ${S.unigram.toFixed(2)}`, color: K.gold }], aria: 'Held-out loss against training-set size' })}</div></div>
      ${legend(Object.entries(S.models).map(([n, m]) => ({ color: col[n], label: `${n}: d = ${m.cfg.d}, ${m.cfg.layers} blocks, ${(m.params / 1000).toFixed(0)}k parameters` })).concat([{ color: K.grey, label: '(2.37) fitted to D ≥ 10⁴', dash: true }]))}
      <p class="src">Each point is one run on the first D characters of the book’s text, stopped when the held-out loss had not improved for four evaluations (6,000 steps at most), and its best held-out loss. <code>checks/ch02a_train.py scaling</code>; log <code>data/ch02a-scaling-2026-11-29.txt</code>.</p>`);
  }

  // ------------------------------------------------------------------ Chinchilla at fixed compute
  function chin() {
    const el = $('#w-chin'), P = D.numbers && D.numbers.scaling; if (!el || !P) return;
    body(el, `<div class="row"><label for="ch-c">compute <i>C</i> = 10^<input id="ch-c" type="range" min="19" max="26" step="0.01" value="23.76"><output id="ch-c-out"></output> FLOPs</label></div>
      <div class="split"><div class="scroll" id="ch-chart"></div><div class="readout" id="ch-out"></div></div><div class="tablewrap" id="ch-tab" style="margin-top:14px"></div>`);
    const L = (p, N, Dd) => p.E + p.A / N ** p.alpha + p.B / Dd ** p.beta;
    const opt = (p, C) => { const a = p.alpha, b = p.beta, G = (a * p.A / (b * p.B)) ** (1 / (a + b)), N = G * (C / 6) ** (b / (a + b)); return [N, C / (6 * N)]; };
    const draw = () => {
      const lc = +$('#ch-c', el).value, C = 10 ** lc, Ns = Array.from({ length: 121 }, (_, i) => 10 ** (lc / 2 - 5.5 + i * 0.05)).filter(N => N > 1e6);
      const sets = [['chinchilla', '(2.39) as printed', K.green], ['besiroglu', 'Besiroglu et al. refit', K.rose]];
      const ser = sets.map(([k, , c]) => ({ pts: Ns.map(N => [N, L(P[k], N, C / (6 * N))]), color: c, width: 2.4 }));
      const opts = sets.map(([k]) => opt(P[k], C)), ys = ser.flatMap(s => s.pts.map(p => p[1])), ymin = Math.min(...ys), y0 = Math.floor(ymin * 10) / 10, y1 = y0 + 1.2;
      const xt = []; for (let e = Math.ceil(Math.log10(Ns[0])); e <= Math.log10(Ns.at(-1)); e++) xt.push(10 ** e);
      $('#ch-chart', el).innerHTML = chart({ W: 620, H: 380, xlog: true, xr: [Ns[0], Ns.at(-1)], xticks: xt, xfmt: v => sup(Math.round(Math.log10(v))), yr: [y0, y1], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2].map(v => +(y0 + v).toFixed(1)),
        xlabel: 'parameters N (log scale), with D = C / 6N', ylabel: 'predicted loss', series: ser,
        vlines: opts.map((o, i) => ({ x: o[0], color: sets[i][2], label: i ? '' : 'optimum' })), aria: 'Loss along a fixed-compute curve' }) +
        legend(sets.map(s => ({ color: s[2], label: s[1] })));
      $("#ch-c-out", el).textContent = lc.toFixed(2);
      $('#ch-out', el).innerHTML = `<dl>${sets.map(([k, n], i) => `<dt style="color:${sets[i][2]}">${n}</dt><dd>N = ${big(opts[i][0])}, D = ${(opts[i][1] / 1e12).toFixed(2)}T<br>${(opts[i][1] / opts[i][0]).toFixed(1)} tokens per parameter · loss ${L(P[k], opts[i][0], opts[i][1]).toFixed(3)}</dd>`).join('')}</dl>
        <p>Each curve is the loss along one budget: left, a small model on many tokens; right, a big model on few. Both fits agree that a minimum exists and that it moves right as <i>C</i> grows. They disagree on where: the printed constants want ever more tokens per parameter as compute grows, the refit stays near 20. The slider starts at Chinchilla’s budget, 5.76 × 10²³. The vertical axis shows the lowest 1.2 nats above the minimum; higher tails are clipped at the top edge.</p>`;
    };
    $('#ch-c', el).oninput = draw;
    draw();
    const T = (D.numbers.table22 || []).filter(r => r.tokens);
    $('#ch-tab', el).innerHTML = `<table class="data"><thead><tr><th>Model (Table 2.2)</th><th>N</th><th>tokens D</th><th>D / N</th><th>(2.39) loss</th></tr></thead><tbody>${T.map(r => `<tr><td>${r.name}</td><td>${big(r.params)}</td><td>${(r.tokens / 1e12).toFixed(2)}T</td><td>${r.tpp < 10 ? r.tpp.toFixed(1) : r.tpp.toFixed(0)}</td><td>${r.chin_loss.toFixed(3)}</td></tr>`).join('')}</tbody></table>
      <p class="src">Training tokens from each model’s paper; Mistral and GPT-1/2 did not publish theirs. The (2.39) loss is in Chinchilla’s units (nats per token of MassiveText) and is not comparable across tokenisers; read it as a ranking within the law, not as each model’s real loss.</p>`;
  }

  // ------------------------------------------------------------------ small tables
  function tables() {
    const f = D.numbers && D.numbers.fp16, t = $('#t-fp16');
    if (t && f) t.innerHTML = `<table class="data"><thead><tr><th>How the 4,096 values are added</th><th>Result</th><th>Error</th></tr></thead><tbody>${Object.entries(f.sums).map(([k, v]) => `<tr><td>${k}</td><td>${v.toFixed(6)}</td><td>${(v - f.exact).toExponential(1)}</td></tr>`).join('')}<tr><td>exact (float64)</td><td>${f.exact.toFixed(6)}</td><td>n/a</td></tr></tbody></table>`;
    const c = D.numbers && D.numbers.current, u = $('#t-current');
    if (u && c) u.innerHTML = `<table class="data"><thead><tr><th>Model</th><th>released</th><th><i>L</i></th><th><i>d</i></th><th>heads</th><th>|𝒱|</th><th>experts</th><th>FFN</th></tr></thead><tbody>${c.map(r => `<tr><td>${r.name}</td><td>${r.date}</td><td>${r.L}</td><td>${r.d.toLocaleString('en-US')}</td><td>${r.q}/${r.mla ? r.q + ' (MLA)' : r.kv}</td><td>${r.V.toLocaleString('en-US')}</td><td>${r.experts ? `${r.experts}, ${r.active} active` : 'dense'}</td><td>${/gelu/.test(r.act_fn) ? 'GeGLU' : 'SwiGLU'}</td></tr>`).join('')}</tbody></table>`;
  }

  function all() { table22(); trainloss(); rank(); tokens(); normtrain(); act(); pipe(); scaling(); chin(); tables(); }
  try { all(); } catch (e) { console.error('[ch02a widgets]', e); }
  (function () {
    const q = new URLSearchParams(location.search), t = q.get('only') && document.getElementById(q.get('only'));
    if (t && t.closest('details')) t.closest('details').open = true;
    if (q.get('open') === 'all') document.querySelectorAll('details.answer').forEach(d => { d.open = true; });
  })();
  Companion.applyOnly();
})();
