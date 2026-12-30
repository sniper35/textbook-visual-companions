/* Xiao & Zhu, Sections 2.3-2.4 — interactive and measured figures. Data: window.CH02B (assets/ch02b-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH02B || {};
  const ID = D.id || {}, EX = D.extrap;
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const big = v => Math.round(v).toLocaleString('en-US');
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    const paint = () => { box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join(''); box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; paint(); onchange(); }; }); };
    paint();
    return () => cur;
  }

  // ------------------------------------------------------------------ KV-cache calculator (Section 2.3.4)
  function kv() {
    const el = $('#w-kv'); if (!el || !ID.kv) return;
    const P = ID.kv;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Model" data-seg="model"></div></div>
      <div class="row" style="margin-top:12px">
        <label for="kv-g"><span>key-value heads n<sub>g</sub></span> <input id="kv-g" type="range" min="0" max="6" step="1" value="3"><output id="kv-g-out"></output></label>
        <label for="kv-m"><span>context <i>m</i></span> <input id="kv-m" type="range" min="10" max="20" step="1" value="17"><output id="kv-m-out"></output></label>
        <label for="kv-b">batch <input id="kv-b" type="range" min="0" max="6" step="1" value="0"><output id="kv-b-out"></output></label>
      </div>
      <div class="row" style="margin-top:12px"><div class="seg" role="group" aria-label="Number format" data-seg="dtype"></div><div class="seg" role="group" aria-label="Attention span" data-seg="span"></div></div>
      <div class="split"><div id="kv-bars"></div><div class="readout" id="kv-out"></div></div>`);
    let model = P[2];
    const heads = () => { const out = []; for (let g = 1; g <= model.tau; g *= 2) out.push(g); return out; };
    const pick = seg(el, 'model', P.map((p, i) => [String(i), p.name.replace(/ \(.*\)/, '')]), () => { model = P[+pick()]; const hs = heads(); const gi = hs.indexOf(model.nkv); $('#kv-g', el).max = String(hs.length - 1); $('#kv-g', el).value = String(gi); draw(); }, '2');
    const dtype = seg(el, 'dtype', [['2', 'bf16 (2 bytes)'], ['1', 'fp8 (1 byte)'], ['0.5', '4-bit']], () => draw());
    const span = seg(el, 'span', [['full', 'full attention'], ['win', 'window of 4,096']], () => draw());
    const gib = (ng, m) => 2 * model.L * ng * model.dh * m * (+dtype()) * (2 ** +$('#kv-b', el).value) / 2 ** 30;
    function draw() {
      const hs = heads(), ng = hs[Math.min(hs.length - 1, +$('#kv-g', el).value)], m0 = 2 ** +$('#kv-m', el).value, m = span() === 'win' ? Math.min(m0, 4096) : m0, B = 2 ** +$('#kv-b', el).value;
      $('#kv-g-out', el).textContent = ng + (ng === model.tau ? ' (MHA)' : ng === 1 ? ' (MQA)' : ' (GQA)');
      $('#kv-m-out', el).textContent = m0 >= 1048576 ? '1M' : (m0 / 1024) + 'K';
      $('#kv-b-out', el).textContent = String(B);
      const rows = [[`multi-head, n_g = ${model.tau}`, model.tau, K.grey], [`your setting, n_g = ${ng}`, ng, K.orange], ['multi-query, n_g = 1', 1, K.grey]];
      const top = gib(model.tau, m);
      $('#kv-bars', el).innerHTML = `<div style="display:grid;gap:10px;font-family:var(--sans);font-size:13px">${rows.map(([name, g, c]) => {
        const v = gib(g, m);
        return `<div><div style="display:flex;justify-content:space-between;color:var(--muted)"><span>${name.replace('n_g', 'n<sub>g</sub>')}</span><span style="font-family:var(--mono);color:#fff">${v < 10 ? v.toFixed(2) : v.toFixed(1)} GiB</span></div>
          <div style="height:16px;background:#14171f;border-radius:3px;overflow:hidden;margin-top:4px"><i style="display:block;height:100%;width:${(100 * v / top).toFixed(1)}%;background:${c};opacity:${g === ng ? 0.9 : 0.5}"></i></div></div>`;
      }).join('')}</div>
      <p class="src">2 × <i>L</i> × <i>n<sub>g</sub></i> × <i>d<sub>h</sub></i> × <i>m</i> × bytes × batch. ${model.name}: <i>L</i> = ${model.L}, <i>τ</i> = ${model.tau} query heads, <i>d<sub>h</sub></i> = ${model.dh}; the released model has <i>n<sub>g</sub></i> = ${model.nkv}${model.window ? ` and a sliding window of ${big(model.window)}` : ''}.</p>`;
      const per = 2 * model.L * ng * model.dh * (+dtype());
      $('#kv-out', el).innerHTML = `<div class="big">${gib(ng, m).toFixed(gib(ng, m) < 10 ? 2 : 1)} <span style="font-size:0.5em;color:var(--muted)">GiB of keys and values</span></div><dl>
        <dt>Per token</dt><dd>${big(per / 1024)} KiB (${big(per / (+dtype()))} numbers)</dd>
        <dt>Tokens held</dt><dd>${big(m)}${span() === 'win' && m0 > 4096 ? ` of ${big(m0)}: the window caps the cache` : ''} × ${B} sequence${B > 1 ? 's' : ''}</dd>
        <dt>Against MHA</dt><dd>${(model.tau / ng).toFixed(0)}× smaller</dd></dl>
        <p>The cache grows with context and with batch; the weights do not. At long context and large batch the cache, not the model, is what fills a GPU, which is why the shared heads of GQA, the window of Mistral 7B, and quantised caches all exist. The book’s <i>O</i>(<i>L</i> · <i>n<sub>g</sub></i> · <i>d<sub>h</sub></i> · <i>m</i>) leaves out the factor 2 for keys and values and the bytes per number.</p>`;
    }
    ['#kv-g', '#kv-m', '#kv-b'].forEach(id => { $(id, el).oninput = draw; });
    const hs = heads(); $('#kv-g', el).max = String(hs.length - 1); $('#kv-g', el).value = String(hs.indexOf(model.nkv));
    draw();
  }

  // ------------------------------------------------------------------ T5 buckets (Section 2.3.5.1, Fig. 2.10)
  function buckets() {
    const el = $('#w-buckets'); if (!el) return;
    body(el, `
      <div class="row">
        <label for="bk-n"><span><i>n</i><sub>b</sub></span> <input id="bk-n" type="range" min="3" max="64" step="1" value="32"><output id="bk-n-out"></output></label>
        <label for="bk-d"><span>dist<sub>max</sub></span> <input id="bk-d" type="range" min="3" max="12" step="0.5" value="10"><output id="bk-d-out"></output></label>
        <label for="bk-o">an offset i − j <input id="bk-o" type="number" min="0" max="100000" value="100"></label>
      </div>
      <div class="row" style="margin-top:12px"><div class="seg" role="group" aria-label="Reading of (n_b + 1)/2" data-seg="rule"></div></div>
      <div class="split"><div class="scroll" id="bk-chart"></div><div class="readout" id="bk-out"></div></div>
      <div id="bk-chips" style="display:flex;flex-wrap:wrap;gap:4px;margin-top:14px;font-family:var(--mono);font-size:11.5px"></div>`);
    const rule = seg(el, 'rule', [['floor', '(<i>n</i><sub>b</sub> + 1)/2 rounded down in both places'], ['fig', 'down for the exact buckets, up for the factor (as Fig. 2.10 is drawn)']], () => draw());
    function draw() {
      const nb = +$('#bk-n', el).value, dmax = Math.round(2 ** +$('#bk-d', el).value), o = Math.max(0, Math.round(+$('#bk-o', el).value || 0));
      $('#bk-n-out', el).textContent = nb; $('#bk-d-out', el).textContent = big(dmax);
      const half = Math.floor((nb + 1) / 2), mult = rule() === 'fig' ? Math.ceil((nb + 1) / 2) : half;
      const b = x => (x < half ? x : dmax <= half ? nb : Math.min(nb, half + Math.floor((Math.log(x) - Math.log(half)) / (Math.log(dmax) - Math.log(half)) * mult)));
      const hi = Math.max(4 * dmax, 64), R = {};
      for (let x = 0; x <= hi; x++) { const k = b(x); if (!R[k]) R[k] = [x, x]; else R[k][1] = x; }
      const keys = Object.keys(R).map(Number).sort((a, c) => a - c);
      const pts = []; for (let x = 1; x <= hi; x = Math.max(x + 1, Math.round(x * 1.02))) pts.push([x, b(x)]);
      const ox = Math.max(1, Math.min(hi, o));
      $('#bk-chart', el).innerHTML = chart({ W: 620, H: 342, T: 40, R: 24, xlog: true, xr: [1, hi], xticks: [1, 4, 16, 64, 256, 1024, 4096, 16384].filter(v => v <= hi), yr: [0, nb + 1], yticks: [0, half, nb].filter((v, i, a) => a.indexOf(v) === i),
        xlabel: 'offset i − j (log scale)', ylabel: 'bucket b(i − j)', series: [{ pts, color: K.teal, width: 2.2 }], vlines: [{ x: ox, label: `offset ${big(o)}` }, { x: dmax, label: 'dist_max', color: K.grey }], aria: 'T5 bucket of each offset' });
      const bkTexts = Array.from($('#bk-chart', el).querySelectorAll('text'));
      const dmaxEl = bkTexts.find(t => t.textContent === 'dist_max');
      if (dmaxEl) {
        dmaxEl.setAttribute('y', '30');
        if (Math.log2(Math.max(1, dmax)) / Math.log2(hi) > 0.78) { dmaxEl.setAttribute('x', String(+dmaxEl.getAttribute('x') - 10)); dmaxEl.setAttribute('text-anchor', 'end'); }
      }
      const labEl = bkTexts.find(t => t.textContent === `offset ${big(o)}`);
      if (labEl) {
        labEl.setAttribute('y', '14');
        if (Math.log2(ox) / Math.log2(hi) > 0.72) { labEl.setAttribute('x', String(+labEl.getAttribute('x') - 10)); labEl.setAttribute('text-anchor', 'end'); }
      }
      const empty = range(nb + 1).filter(k => !R[k]);
      const odd = nb % 2 === 1;
      $('#bk-out', el).innerHTML = `<div class="big">bucket ${b(o)} <span style="font-size:0.5em;color:var(--muted)">for offset ${big(o)}</span></div><dl>
        <dt>Shares it with</dt><dd>offsets ${big(R[b(o)][0])}–${b(o) === nb ? '∞' : big(R[b(o)][1])}</dd>
        <dt>One-offset buckets</dt><dd>0 … ${half - 1}</dd>
        <dt>Last bucket from</dt><dd>offset ${big(R[nb] ? R[nb][0] : NaN)}</dd>
        ${empty.length ? `<dt>Never used</dt><dd>bucket${empty.length > 1 ? 's' : ''} ${empty.slice(0, 6).join(', ')}${empty.length > 6 ? ', …' : ''}</dd>` : ''}</dl>
        <p>${dmax <= half ? `dist<sub>max</sub> = ${big(dmax)} is not above the ${half} exact buckets, so the log formula has no room (it would give negative buckets); here every offset from ${half} on is put in the last bucket. Raise dist<sub>max</sub> or lower <i>n<sub>b</sub></i>. ` : ''}${odd ? `(<i>n<sub>b</sub></i> + 1)/2 = ${half} exactly, so the two readings agree. With <i>n<sub>b</sub></i> = 31 and dist<sub>max</sub> = 128 this is the bucketing in T5’s own code (32 buckets, numbered 0–31).` : `(<i>n<sub>b</sub></i> + 1)/2 = ${(nb + 1) / 2} is not a whole number, so (2.79) as printed does not give whole buckets; the two buttons are the two ways to round it. At <i>n<sub>b</sub></i> = 32, dist<sub>max</sub> = 1,024, the second reproduces every boundary printed in Fig. 2.10 (16–20, 21–26, 27–33, 802–∞).`}${empty.length ? ' When dist<sub>max</sub> is small, some logarithmic buckets are skipped: the floor jumps over them.' : ''}</p>`;
      $('#bk-chips', el).innerHTML = keys.map(k => `<span style="border:1px solid ${k < half ? '#5a4a4a' : '#2f5a50'};border-radius:4px;padding:2px 6px;color:${k === b(o) ? '#F4D345' : 'var(--muted)'}">${k}: ${R[k][0] === R[k][1] ? R[k][0] : `${big(R[k][0])}–${k === nb ? '∞' : big(R[k][1])}`}</span>`).join('');
    }
    const range = n => Array.from({ length: n }, (_, i) => i);
    ['#bk-n', '#bk-d', '#bk-o'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ RoPE periods, interpolation and base scaling (2.95)-(2.104)
  function rope() {
    const el = $('#w-rope'); if (!el) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Method" data-seg="meth"></div></div>
      <div class="row" style="margin-top:12px">
        <label for="rp-s"><span>extension <i>m</i> / <i>m</i><sub>l</sub></span> <input id="rp-s" type="range" min="0" max="5" step="1" value="2"><output id="rp-s-out"></output></label>
        <label for="rp-k">pair k <input id="rp-k" type="range" min="1" max="64" step="1" value="40"><output id="rp-k-out"></output></label>
        <div class="seg" role="group" aria-label="Base" data-seg="base"></div>
      </div>
      <div class="split"><div class="scroll" id="rp-chart"></div><div class="readout" id="rp-out"></div></div>
      <div class="single"><div class="scroll" id="rp-wave"></div></div>`);
    const d = 128, ml = 4096;
    const meth = seg(el, 'meth', [['none', 'no change'], ['pi', 'linear interpolation (2.100)'], ['ntk', 'base scaling (2.102)']], () => draw(), 'pi');
    const base = seg(el, 'base', [['10000', 'b = 10,000'], ['500000', 'b = 500,000']], () => draw());
    function draw() {
      const s = 2 ** +$('#rp-s', el).value, k = +$('#rp-k', el).value, b = +base(), m = s * ml, mt = meth();
      $('#rp-s-out', el).textContent = s + '×'; $('#rp-k-out', el).textContent = k;
      const lam = s ** (d / (d - 2));
      const theta = kk => b ** (-2 * (kk - 1) / d);
      const theta2 = kk => (mt === 'pi' ? theta(kk) / s : mt === 'ntk' ? (lam * b) ** (-2 * (kk - 1) / d) : theta(kk));
      const P = kk => 2 * Math.PI / theta(kk), P2 = kk => 2 * Math.PI / theta2(kk);
      const lg = Math.log10;
      const ks = Array.from({ length: d / 2 }, (_, i) => i + 1);
      const ymax = Math.ceil(lg(P2(d / 2)) + 0.3);
      $('#rp-chart', el).innerHTML = chart({ W: 620, H: 346, T: 26, R: 20, xr: [1, 64], xticks: [1, 16, 32, 48, 64], yr: [0, ymax], yticks: Array.from({ length: ymax + 1 }, (_, i) => i), yfmt: v => (v === 0 ? '1' : '10' + String(v).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('')),
        xlabel: 'pair k (fast → slow)', ylabel: 'period in positions', aria: 'Period of each RoPE pair',
        series: [{ pts: ks.map(kk => [kk, lg(P(kk))]), color: K.grey, width: 2 }, { pts: ks.map(kk => [kk, lg(P2(kk))]), color: mt === 'none' ? K.grey : K.teal, width: 2.4 }],
        hlines: [{ y: lg(ml), label: 'trained length mₗ = 4,096', color: K.yellow, left: true }, ...(s > 1 ? [{ y: lg(m), label: `new length m = ${big(m)}`, color: K.red, left: true }] : [])],
        vlines: [{ x: k, label: `k = ${k}`, color: K.blue }] }) + legend([{ color: K.grey, label: 'as trained' }, { color: K.teal, label: 'after the change' }]);
      const rpTexts = Array.from($('#rp-chart', el).querySelectorAll('text'));
      const rpLab = rpTexts.find(t => t.textContent === `k = ${k}`);
      if (rpLab) {
        rpLab.setAttribute('y', '16');
        if (k >= 52) { rpLab.setAttribute('x', String(+rpLab.getAttribute('x') - 10)); rpLab.setAttribute('text-anchor', 'end'); }
      }
      if (s === 2) {
        const mlH = rpTexts.find(t => t.textContent === 'trained length mₗ = 4,096');
        if (mlH) mlH.setAttribute('y', String(+mlH.getAttribute('y') + 16));
      }
      const st = P2(k) / P(k), longP = ks.filter(kk => P(kk) > ml).length;
      $('#rp-out', el).innerHTML = `<div class="big">×${st.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">period of pair ${k}</span></div><dl>
        <dt>Angle per position</dt><dd>${theta(k).toPrecision(3)} → ${theta2(k).toPrecision(3)} rad</dd>
        <dt>Stretch, pair 1 / 32 / 64</dt><dd>${[1, 32, 64].map(kk => (P2(kk) / P(kk)).toFixed(2)).join(' / ')}</dd>
        ${mt === 'ntk' ? `<dt>λ</dt><dd>(${s})<sup>${d}/${d - 2}</sup> = ${lam.toFixed(4)}</dd>` : ''}
        <dt>Pairs slower than m<sub>l</sub></dt><dd>${longP} of ${d / 2}: they never complete a cycle in training</dd></dl>
        <p>${mt === 'pi' ? 'Linear interpolation stretches every pair by the same factor. The fast pairs, which tell neighbours apart, lose resolution: two adjacent tokens now differ by a fraction of the angle the model learned.' : mt === 'ntk' ? 'Base scaling leaves the fastest pair alone and stretches the slowest by exactly m / m<sub>l</sub>, with a geometric ramp between. Local resolution is kept; only pairs that were already slow are squeezed.' : 'Unchanged: positions beyond m<sub>l</sub> give the slow pairs angles they never had in training. That is extrapolation.'} <i>d</i> = ${d}, <i>m<sub>l</sub></i> = 4,096.</p>`;
      // the wave of pair k over the long sequence
      const N = 700, pts1 = [], pts2 = [];
      for (let i = 0; i <= N; i++) { const p = m * i / N; pts1.push([p, Math.cos(p * theta(k))]); pts2.push([p, Math.cos(p * theta2(k))]); }
      $('#rp-wave', el).innerHTML = chart({ W: 900, H: 230, T: 26, R: 28, xr: [0, m], xticks: [0, ml, ...(s > 1 ? [m] : [])], xfmt: v => big(v), yr: [-1.1, 1.1], yticks: [-1, 0, 1], xlabel: 'position i', ylabel: `cos(i θ${String(k).split('').map(c => '₀₁₂₃₄₅₆₇₈₉'[+c]).join('')})`, aria: 'One RoPE coordinate over the positions',
        series: [{ pts: pts1, color: K.grey, width: 1.2, opacity: 0.7 }, { pts: pts2, color: mt === 'none' ? K.grey : K.teal, width: 1.8 }], vlines: [{ x: ml, label: 'mₗ', color: K.yellow }] })
        + `<p class="src">Pair ${k} over the new length: grey as trained (only the part left of m<sub>l</sub> was seen in training), teal after the change. ${k <= 3 ? 'For a fast pair the curve is a dense blur at this scale; that is the point: it cycles many times inside the training range.' : ''}</p>`;
      const waveTexts = Array.from($('#rp-wave', el).querySelectorAll('text'));
      const mlLab = waveTexts.find(t => t.textContent === 'mₗ');
      if (mlLab) {
        mlLab.setAttribute('y', '16');
        if (s === 1) { mlLab.setAttribute('x', String(+mlLab.getAttribute('x') - 10)); mlLab.setAttribute('text-anchor', 'end'); }
      }
      if (s > 1) {
        const lastTick = waveTexts.find(t => t.textContent === big(m));
        if (lastTick) lastTick.setAttribute('text-anchor', 'end');
      }
    }
    ['#rp-s', '#rp-k'].forEach(id => { $(id, el).oninput = draw; });
    draw();
  }

  // ------------------------------------------------------------------ measured: extrapolation of positional schemes
  function extrap() {
    const el = $('#w-extrap'); if (!el || !EX) return;
    const S = [['alibi', 'ALiBi', K.red], ['t5', 'T5 buckets', K.teal], ['rope_pi_ft', 'RoPE + interpolation, fine-tuned at 256', K.green], ['rope_ntk', 'RoPE + base scaling', K.pink],
      ['rope', 'RoPE', K.blue], ['rope_pi', 'RoPE + interpolation, no training', K.lav], ['nope', 'no positional signal', K.grey], ['sinusoid', 'sinusoidal', K.gold], ['learned', 'learned absolute', '#777']];
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Which positions" data-seg="which"></div></div><div class="single"><div class="scroll" id="ex-chart"></div></div>${legend(S.filter(s => s[0] !== 'learned').map(s => ({ color: s[2], label: s[1] })))}
      <p class="src">Each point is the mean over ${EX.meta.seeds.length} seeds (separately trained models) of the cross-entropy in nats per character on held-out windows; the bars are ± one standard error over seeds. ${EX.meta.layers} layers, <i>d</i> = ${EX.meta.d}, ${EX.meta.heads} heads, ${big(EX.meta.steps)} steps of ${EX.meta.batch} windows of ${EX.meta.ml} characters; corpus ${EX.meta.files} files of the Python ${EX.meta.python} standard library (${big(EX.meta.chars)} characters, last 10% held out). Learned absolute positions have no vector beyond position 63 and appear only at 64.</p>`);
    const which = seg(el, 'which', [['far', 'loss on positions 64 and beyond'], ['all', 'loss over the whole window']], () => draw());
    function draw() {
      const w = which(), src = w === 'far' ? EX.far : EX.loss, lens = EX.lens.filter(n => w === 'all' || n > EX.meta.ml);
      const ser = [];
      S.forEach(([k, , c]) => {
        const pts = lens.map(n => [n, src[k][String(n)]]).filter(p => p[1]).map(p => [p[0], p[1][0]]);
        if (pts.length) ser.push({ pts, color: c, width: 2.2, points: true });
        lens.forEach(n => { const v = src[k][String(n)]; if (v && v[1] > 0.004) ser.push({ pts: [[n, v[0] - v[1]], [n, v[0] + v[1]]], color: c, width: 1.2 }); });
      });
      $('#ex-chart', el).innerHTML = chart({ W: 900, H: 380, xlog: true, xr: [w === 'far' ? 112 : 56, 1180], xticks: lens, yr: [1.5, 3.8], yticks: [1.5, 2, 2.5, 3, 3.5], xlabel: 'evaluation window (characters); trained on 64', ylabel: 'loss, nats per character', series: ser,
        aria: 'Loss against evaluation length for nine positional schemes' });
    }
    draw();
    const t = $('#t-extrap');
    if (t) {
      const cell = v => (v ? `${v[0].toFixed(3)} <span style="color:var(--dim)">± ${v[1].toFixed(3)}</span>` : '—');
      t.innerHTML = `<table class="data"><thead><tr><th>Scheme (whole window)</th>${EX.lens.map(n => `<th>${n}</th>`).join('')}</tr></thead><tbody>${S.map(([k, name]) => `<tr><td>${name}</td>${EX.lens.map(n => `<td>${cell(EX.loss[k][String(n)])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    }
  }

  try { kv(); } catch (e) { console.error('[ch02b kv]', e); }
  try { buckets(); } catch (e) { console.error('[ch02b buckets]', e); }
  try { rope(); } catch (e) { console.error('[ch02b rope]', e); }
  try { extrap(); } catch (e) { console.error('[ch02b extrap]', e); }
  Companion.applyOnly();
})();
