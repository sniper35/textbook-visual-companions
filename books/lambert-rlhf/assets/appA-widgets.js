/* Lambert, RLHF, Appendix A — interactive and measured figures. Data: window.APPA (assets/appA-data.js). */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.APPA || {};
  const M = D.models || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fx = (v, d) => (v < -0.5 * Math.pow(10, -d) ? '−' : '') + Math.abs(v).toFixed(d);
  const tok = s => (s.trim() === '' ? '␣' : s.replace(/^ /, '␣').replace(/\\n/g, '↵'));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  function seg(el, name, options, onchange, first) {
    let cur = first ?? options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  const chipCss = 'display:inline-block;margin:2px;padding:3px 7px;border-radius:5px;font-family:var(--mono);font-size:13px;cursor:pointer;border:1px solid #2a2f3a;background:#14171f;color:#ddd';
  const hbars = rows => `<div class="bars">${rows.map(r => `<div class="b"><span style="color:${r.lc || 'inherit'}">${esc(r.label)}</span><span><i style="width:${Math.max(0.4, 100 * r.v).toFixed(1)}%;background:${r.color}"></i></span><span>${r.text}</span></div>`).join('')}</div>`;

  // ------------------------------------------------------------------ what the model expected at each position
  function tokens() {
    const el = $('#w-tokens'), F = M.factor; if (!el || !F) return;
    body(el, `<p class="src" style="margin-top:6px">Qwen3-0.6B-Base, one forward pass. Each chip is a token of the sentence (␣ marks a leading space); its colour is the probability the model gave it.</p>
      <div id="tk-chips" style="margin:8px 0 4px;line-height:2.2"></div>
      <div class="split"><div id="tk-top"></div><div class="readout" id="tk-out"></div></div>`);
    const chips = $('#tk-chips', el);
    chips.innerHTML = `<span style="${chipCss};cursor:default;color:#777">${esc(tok(F.first))}</span>` + F.rows.map((r, j) => {
      const a = (0.15 + 0.85 * r.p).toFixed(2);
      return `<button type="button" id="tk-${j}" data-j="${j}" style="${chipCss};background:rgba(88,196,221,${a});color:${r.p > 0.5 ? '#04222b' : '#eee'}">${esc(tok(r.tok))}</button>`;
    }).join('');
    const pick = j => {
      const r = F.rows[j], ctx = [F.first].concat(F.rows.slice(0, j).map(x => x.tok)).join('');
      chips.querySelectorAll('button').forEach(b => { b.style.outline = +b.dataset.j === j ? '2px solid #F4D345' : 'none'; });
      const top = r.top.map(([t, p]) => ({ label: tok(t), v: p, color: t === r.tok ? K.yellow : K.blue, lc: t === r.tok ? K.yellow : undefined, text: p.toFixed(3) }));
      if (!r.top.some(([t]) => t === r.tok)) top.push({ label: tok(r.tok), v: r.p, color: K.yellow, lc: K.yellow, text: r.p < 0.001 ? r.p.toExponential(1) : r.p.toFixed(3) });
      $('#tk-top', el).innerHTML = `<p style="margin:0 0 8px;color:var(--muted);font-family:var(--sans);font-size:14px">After “${esc(ctx)}”, the five most likely next tokens${r.rank > 5 ? ', and the true one' : ''}:</p>` + hbars(top);
      $('#tk-out', el).innerHTML = `<div class="big">${r.p < 0.001 ? r.p.toExponential(1) : r.p.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">P(“${esc(tok(r.tok))}” | before)</span></div><dl>
        <dt>log-probability</dt><dd>${fx(r.logp, 3)}</dd><dt>rank</dt><dd>${r.rank.toLocaleString('en-US')} of 151,936</dd>
        <dt>whole sentence</dt><dd>log P = ${fx(F.logp_total, 2)}, NLL ${F.nll_mean.toFixed(3)} per token, perplexity ${F.ppl.toFixed(2)}</dd></dl>`;
    };
    chips.querySelectorAll('button').forEach(b => { b.onclick = () => pick(+b.dataset.j); });
    pick(F.rows.findIndex(r => r.tok.trim() === 'Paris'));
  }

  // ------------------------------------------------------------------ KL between a policy and its reference
  function klExplore() {
    const el = $('#w-kl'); if (!el) return;
    const words = ['sure', 'yes', 'okay', 'no', 'maybe'], lq = [2.0, 1.0, 0.5, 0.0, -1.0];
    const sm = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
    const Q = sm(lq), logQ = Q.map(Math.log);
    body(el, `<div class="row">
        <label for="kl-tau">Sharpen ↔ flatten (temperature) <input id="kl-tau" type="range" min="0.2" max="3" step="0.05" value="1"><output id="kl-tau-out">1.00</output></label>
        <label for="kl-push">Push one token <input id="kl-push" type="range" min="-6" max="6" step="0.1" value="2"><output id="kl-push-out">2.0</output></label>
        <div class="seg" role="group" aria-label="Token to push" data-seg="tok"></div>
        <button type="button" class="btn" id="kl-reset">Reset</button></div>
      <div class="split"><div class="scroll" id="kl-svg"></div><div class="readout" id="kl-out"></div></div>`);
    const which = seg(el, 'tok', words.map((w, i) => [String(i), w]), () => draw(), '3');
    function draw() {
      const tau = +$('#kl-tau', el).value, d = +$('#kl-push', el).value, k = +which();
      const P = sm(logQ.map((v, i) => (v + (i === k ? d : 0)) / tau)), logP = P.map(Math.log);
      const terms = P.map((p, i) => p * (logP[i] - logQ[i])), kl = terms.reduce((a, b) => a + b, 0);
      const rkl = Q.reduce((a, q, i) => a + q * (logQ[i] - logP[i]), 0), H = -P.reduce((a, p, i) => a + p * logP[i], 0);
      const W = 560, Hh = 360, x0 = 60, cw = (W - x0 - 10) / 5, y0 = 200, u = 220, ty = 300, tu = 70;
      let g = `<line x1="${x0}" x2="${W - 10}" y1="${y0}" y2="${y0}" stroke="#555"/><line x1="${x0}" x2="${W - 10}" y1="${ty}" y2="${ty}" stroke="#555"/>`;
      g += `<text x="${x0 - 8}" y="${y0 - u * 0.5}" text-anchor="end">0.5</text><line x1="${x0}" x2="${W - 10}" y1="${y0 - u * 0.5}" y2="${y0 - u * 0.5}" stroke="#1d2029"/>`;
      g += `<text x="6" y="${ty - 40}" style="fill:${K.lav}">P log P/Q</text>`;
      words.forEach((w, i) => {
        const cx = x0 + (i + 0.5) * cw;
        g += `<rect x="${cx - 30}" y="${y0 - u * P[i]}" width="28" height="${u * P[i]}" fill="${K.blue}" opacity="0.8"/><rect x="${cx + 2}" y="${y0 - u * Q[i]}" width="28" height="${u * Q[i]}" fill="${K.teal}" opacity="0.8"/>`;
        g += `<text x="${cx - 16}" y="${y0 - u * P[i] - 5}" text-anchor="middle" style="fill:${K.blue};font-size:11px">${P[i].toFixed(2)}</text><text x="${cx + 16}" y="${y0 - u * Q[i] - 5}" text-anchor="middle" style="fill:${K.teal};font-size:11px">${Q[i].toFixed(2)}</text>`;
        g += `<text x="${cx}" y="${y0 + 18}" text-anchor="middle" style="${i === k ? `fill:${K.yellow}` : ''}">${w}</text>`;
        const h = Math.max(-60, Math.min(60, tu * terms[i]));
        g += `<rect x="${cx - 18}" y="${h >= 0 ? ty - h : ty}" width="36" height="${Math.abs(h) || 0.5}" fill="${K.lav}" opacity="0.85"/><text x="${cx}" y="${h >= 0 ? ty - h - 5 : ty - h + 13}" text-anchor="middle" style="fill:${K.lav};font-size:11px">${fx(terms[i], 3)}</text>`;
      });
      $('#kl-svg', el).innerHTML = `<svg viewBox="0 0 ${W} ${Hh}" role="img" aria-label="Policy and reference distributions with the KL terms">${g}</svg>` +
        legend([{ color: K.blue, label: 'policy P' }, { color: K.teal, label: 'reference Q (fixed)' }, { color: K.lav, label: 'term P log P/Q (clipped at ±0.86)' }]);
      const big = P.map((p, i) => [p / Q[i], i]).sort((a, b) => b[0] - a[0])[0];
      $('#kl-out', el).innerHTML = `<div class="big">${kl.toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">KL(P ‖ Q), nats</span></div><dl>
        <dt>the other order</dt><dd>KL(Q ‖ P) = ${rkl.toFixed(3)}</dd><dt>entropy of P</dt><dd>${H.toFixed(3)} (Q: ${(-Q.reduce((a, q) => a + q * Math.log(q), 0)).toFixed(3)})</dd>
        <dt>largest ratio P/Q</dt><dd>${big[0].toFixed(2)} on “${words[big[1]]}”</dd></dl>
        <p>${kl < 1e-9 ? 'P equals Q: every term is zero.' : tau < 0.6 ? 'Sharpening piles P onto the reference’s favourite. Most terms go negative and one large positive term pays for them all.' : Math.abs(d) > 3 && d < 0 ? 'Pushing a token toward zero costs little in KL(P‖Q), because P(x) multiplies the log ratio. The other order, KL(Q‖P), grows fast: Q still puts mass where P has almost none.' : Math.abs(d) > 3 ? 'Moving mass onto a token the reference finds unlikely is what KL(P‖Q) charges most for.' : 'The two orders give different numbers for the same pair of distributions. The total is never negative, even when some terms are.'}</p>`;
    }
    const rs = () => { $('#kl-tau-out', el).textContent = (+$('#kl-tau', el).value).toFixed(2); $('#kl-push-out', el).textContent = (+$('#kl-push', el).value).toFixed(1); draw(); };
    $('#kl-tau', el).oninput = rs; $('#kl-push', el).oninput = rs;
    $('#kl-reset', el).onclick = () => { $('#kl-tau', el).value = 1; $('#kl-push', el).value = 0; rs(); };
    draw();
  }

  // ------------------------------------------------------------------ measured KL of a post-trained model from its base
  function klReal() {
    const el = $('#w-klreal'), Kd = M.kl; if (!el || !Kd) return;
    const S = Kd.sample0, n = S.tokens.length;
    body(el, `<p class="src" style="margin-top:6px">Prompt: “${esc(Kd.prompt)}” Completion 1 of ${Kd.n_samples}, sampled from ${esc(Kd.policy)} at temperature 1 (${n} tokens). At each token: the exact KL over the whole vocabulary, and the one-sample <i>k</i><sub>1</sub> estimate from the token that was drawn.</p>
      <div class="row"><div class="seg" role="group" aria-label="Range" data-seg="zoom"></div></div>
      <div class="single"><div class="scroll" id="kr-chart"></div></div>
      ${legend([{ color: K.lav, label: 'exact KL(π ‖ π<sub>ref</sub>) at the token' }, { color: K.pink, label: 'k₁ = log π − log π<sub>ref</sub> of the drawn token' }])}
      <div id="kr-strip" style="margin-top:10px;line-height:2.1"></div><p class="src" id="kr-sum"></p>`);
    const zoom = seg(el, 'zoom', [['zoom', 'Zoom: −3 to 4 nats'], ['all', 'All of it']], () => draw());
    function draw() {
      const z = zoom() === 'zoom';
      const ex = S.exact.map((v, i) => [i + 1, v]), k1 = S.k1.map((v, i) => [i + 1, v]);
      $('#kr-chart', el).innerHTML = chart({ W: 900, H: 340, xr: [0, n + 1], yr: z ? [-3, 4] : [-3, 27], xticks: [1, 10, 20, 30, n].filter((v, i, a) => a.indexOf(v) === i), yticks: z ? [-3, -2, -1, 0, 1, 2, 3, 4] : [0, 5, 10, 15, 20, 25],
        xlabel: 'token of the completion', ylabel: 'nats', aria: 'Per-token KL along one completion',
        hlines: [{ y: 0, color: '#666' }],
        series: [{ pts: ex, color: K.lav, width: 2, points: true }, { pts: k1, color: K.pink, width: 0.01, points: true }] });
    }
    const mx = Math.max(...S.exact);
    $('#kr-strip', el).innerHTML = S.tokens.map((t, i) => `<span title="token ${i + 1}: exact KL ${S.exact[i].toFixed(3)}, k1 ${fx(S.k1[i], 3)}" style="${chipCss};cursor:default;background:rgba(202,163,232,${(0.08 + 0.92 * Math.min(1, S.exact[i] / 3)).toFixed(2)});color:${S.exact[i] > 1.6 ? '#1a1020' : '#eee'}">${esc(tok(t))}</span>`).join('');
    const top2 = S.exact.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 2), tot = S.exact.reduce((a, b) => a + b, 0);
    $('#kr-sum', el).innerHTML = `Chip shade: exact KL at that token (full colour at 3 nats or more; hover for values). This completion: exact sum ${tot.toFixed(1)} nats, of which “${esc(tok(S.tokens[top2[0][1]]))}” carries ${top2[0][0].toFixed(1)} and “${esc(tok(S.tokens[top2[1][1]]))}” ${top2[1][0].toFixed(1)}; <i>k</i><sub>1</sub> sum ${S.k1.reduce((a, b) => a + b, 0).toFixed(1)}; ${S.k1.filter(v => v < 0).length} of the ${n} <i>k</i><sub>1</sub> values are negative. Largest exact value ${mx.toFixed(1)}. Log: <code>data/appA-models-2026-11-29.txt</code>.`;
    draw();
  }

  // ------------------------------------------------------------------ discounting a final reward
  function gamma() {
    const el = $('#w-gamma'); if (!el) return;
    body(el, `<div class="row">
        <label for="gm-g">Discount γ <input id="gm-g" type="range" min="0.9" max="1" step="0.001" value="0.99"><output id="gm-g-out">0.990</output></label>
        <label for="gm-T">Completion length <input id="gm-T" type="range" min="10" max="500" step="10" value="100"><output id="gm-T-out">100</output></label>
        <label for="gm-c">KL charge per token <input id="gm-c" type="range" min="0" max="0.01" step="0.0005" value="0"><output id="gm-c-out">0</output></label></div>
      <div class="split"><div class="scroll" id="gm-chart"></div><div class="readout" id="gm-out"></div></div>`);
    function draw() {
      const g = +$('#gm-g', el).value, T = +$('#gm-T', el).value, c = +$('#gm-c', el).value;
      const r = Array.from({ length: T }, (_, t) => -c + (t === T - 1 ? 1 : 0));
      const G = Array(T).fill(0), G1 = Array(T).fill(0);
      let run = 0, run1 = 0;
      for (let t = T - 1; t >= 0; t--) { run = r[t] + g * run; run1 = r[t] + run1; G[t] = run; G1[t] = run1; }
      const lo = Math.min(0, ...G, ...G1), yr = [Math.floor(lo * 4) / 4, 1.05];
      const yt = []; for (let v = yr[0]; v <= 1.0001; v += 0.25) yt.push(+v.toFixed(2));
      $('#gm-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [1, T], yr, xticks: [1, Math.round(T / 4), Math.round(T / 2), Math.round(3 * T / 4), T], yticks: yt,
        xlabel: 'token t of the completion', ylabel: 'return Gₜ from token t', aria: 'Discounted return along a completion',
        series: [{ pts: G1.map((v, i) => [i + 1, v]), color: K.grey, width: 1.6, dash: '5 4' }, { pts: G.map((v, i) => [i + 1, v]), color: K.gold, width: 2.6 }] }) +
        legend([{ color: K.gold, label: `γ = ${g.toFixed(3)}` }, { color: K.grey, label: 'γ = 1, the RLHF default' }]);
      const half = g < 1 ? Math.log(0.5) / Math.log(g) : Infinity;
      $('#gm-out', el).innerHTML = `<div class="big">${fx(G[0], 3)} <span style="font-size:0.5em;color:var(--muted)">G<sub>1</sub>, what the first token is credited with</span></div><dl>
        <dt>weight of the final reward at token 1</dt><dd>γ<sup>${T - 1}</sup> = ${Math.pow(g, T - 1).toFixed(4)}</dd>
        <dt>half-life of the discount</dt><dd>${isFinite(half) ? half.toFixed(0) + ' tokens' : 'none: γ = 1'}</dd>
        <dt>with γ = 1</dt><dd>G<sub>1</sub> = ${fx(G1[0], 3)}${c ? ` = 1 − ${T} × ${c}` : ''}</dd></dl>
        <p>${g < 1 && T > 2 * half ? 'The final reward has all but vanished by the first token, so the start of a long answer barely learns from how the answer turned out. This is why language-model RLHF uses γ = 1.' : c > 0 ? 'A KL charge on every token makes the return fall with each token still to come, so earlier tokens carry more of the penalty.' : 'The reward arrives once, on the last token. With γ = 1 every token of the completion is credited with all of it.'}</p>`;
    }
    const upd = () => { $('#gm-g-out', el).textContent = (+$('#gm-g', el).value).toFixed(3); $('#gm-T-out', el).textContent = $('#gm-T', el).value; $('#gm-c-out', el).textContent = (+$('#gm-c', el).value).toString(); draw(); };
    ['#gm-g', '#gm-T', '#gm-c'].forEach(id => { $(id, el).oninput = upd; });
    draw();
  }

  // ------------------------------------------------------------------ distillation losses on one paragraph
  function kd() {
    const el = $('#w-kd'), Kd = M.kd; if (!el || !Kd) return;
    const n = Kd.tokens.length, pts = a => a.map((v, i) => [i + 1, v]);
    body(el, `<p class="src" style="margin-top:6px">Text: “${esc(Kd.text)}” (${n} predicted tokens). Both models are run on the same tokens; the student is ${esc(Kd.student)}, the teacher ${esc(Kd.teacher)}.</p>
      <div class="split"><div class="scroll" id="kd-chart"></div><div class="readout" id="kd-out"></div></div><div id="kd-strip" style="margin-top:8px;line-height:2.1"></div>`);
    const ymax = Math.ceil(Math.max(...Kd.nll, ...Kd.kd));
    const yt = []; for (let v = 0; v <= ymax; v += ymax > 12 ? 4 : 2) yt.push(v);
    $('#kd-chart', el).innerHTML = chart({ W: 660, H: 360, xr: [1, n], yr: [0, ymax], xticks: [1, 10, 20, 30, n], yticks: yt, xlabel: 'token of the paragraph', ylabel: 'nats', aria: 'Per-token distillation losses',
      series: [{ pts: pts(Kd.nll), color: K.blue, width: 1.6, points: true }, { pts: pts(Kd.kd), color: K.lav, width: 2.2 }, { pts: pts(Kd.ent), color: K.teal, width: 1.6, dash: '5 4' }] }) +
      legend([{ color: K.blue, label: 'NLL: −log P<sub>θ</sub>(data token)' }, { color: K.lav, label: 'KD loss, eq. 172' }, { color: K.teal, label: 'teacher entropy H(P<sub>φ</sub>)' }]);
    const m = Kd.mean;
    $('#kd-out', el).innerHTML = `<div class="big">${m.kd.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">KD loss per token</span></div><dl>
      <dt>student NLL</dt><dd>${m.nll.toFixed(3)}</dd><dt>teacher’s own NLL</dt><dd>${Kd.teacher_nll.toFixed(3)}</dd>
      <dt>teacher entropy</dt><dd>${m.ent.toFixed(3)}</dd><dt>KL(teacher ‖ student)</dt><dd>${m.kl.toFixed(3)} = ${m.kd.toFixed(3)} − ${m.ent.toFixed(3)}</dd>
      <dt>largest |KD − H − KL|</dt><dd>${Kd.residual.toExponential(1)}</dd></dl>
      <p>The gap between the lavender and teal curves is the KL, the part of the loss the student can still remove. Where the teacher is unsure (high entropy) the KD loss is high for any student.</p>`;
    $('#kd-strip', el).innerHTML = Kd.tokens.map((t, i) => `<span title="token ${i + 1}: NLL ${Kd.nll[i].toFixed(2)}, KD ${Kd.kd[i].toFixed(2)}, H ${Kd.ent[i].toFixed(2)}, KL ${Kd.kl[i].toFixed(2)}" style="${chipCss};cursor:default">${esc(tok(t))}</span>`).join('');
  }

  // ------------------------------------------------------------------ in-context learning
  function icl() {
    const el = $('#w-icl'), I = M.icl; if (!el || !I) return;
    const [a, b] = I.example, shots = I.shots.map(([x, y]) => `Q: What is ${x} + ${y}?\nA: ${x + y}\n`).join('\n');
    const pre = t => `<pre class="listing" style="margin:6px 0;font-size:12.5px">${esc(t)}</pre>`;
    body(el, `<div class="split" style="margin-top:8px"><div><p style="margin:0;color:var(--muted);font-family:var(--sans);font-size:13px">Zero-shot prompt</p>${pre(`Q: What is ${a} + ${b}?\nA:`)}
        <p style="margin:8px 0 0;color:var(--muted);font-family:var(--sans);font-size:13px">Three-shot prompt (in-context learning)</p>${pre(`${shots}\nQ: What is ${a} + ${b}?\nA:`)}
        <p style="margin:8px 0 0;color:var(--muted);font-family:var(--sans);font-size:13px">Chain-of-thought prompt (shown for comparison, not measured)</p>${pre(`Q: What is ${a} + ${b}?\nA: Let's think step by step.`)}</div>
      <div class="readout" id="icl-out"></div></div>
      <div class="single"><div class="scroll" id="icl-chart"></div></div>
      ${legend([{ color: K.grey, label: 'zero-shot' }, { color: K.blue, label: 'three-shot' }])}
      <p class="src">P(the correct answer, “ ${a + b}” and the like) for each of ${I.n} questions, sorted by the zero-shot value. The answer is scored as a sequence of tokens: a space, then one token per digit, multiplied as in eq. 167. ${esc(I.model)}, the same questions in both conditions. Log: <code>data/appA-models-2026-11-29.txt</code>.</p>`);
    const order = I.zero_logp.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]).map(([, i]) => i);
    $('#icl-chart', el).innerHTML = chart({ W: 900, H: 300, xr: [0, I.n + 1], yr: [0, 1], xticks: [1, 10, 20, 30, I.n], yticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'question, sorted by zero-shot probability', ylabel: 'P(correct answer)', aria: 'Answer probability with and without examples',
      series: [{ pts: order.map((i, k) => [k + 1, Math.exp(I.zero_logp[i])]), color: K.grey, width: 1.2, points: true }, { pts: order.map((i, k) => [k + 1, Math.exp(I.few_logp[i])]), color: K.blue, width: 1.2, points: true }] });
    const z = I.zero, f = I.few, d = I.diff;
    $('#icl-out', el).innerHTML = `<div class="big">${z.mean_p.toFixed(2)} → ${f.mean_p.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">mean P(correct answer)</span></div><dl>
      <dt>mean log P, zero-shot</dt><dd>${fx(z.mean_logp, 3)} ± ${z.se.toFixed(3)}</dd><dt>mean log P, three-shot</dt><dd>${fx(f.mean_logp, 3)} ± ${f.se.toFixed(3)}</dd>
      <dt>paired difference</dt><dd>+${d.mean.toFixed(3)} ± ${d.se.toFixed(3)}; higher on ${d.n_better} of ${I.n}</dd>
      <dt>greedy answer exactly right</dt><dd>${Math.round(100 * z.greedy_acc)}% → ${Math.round(100 * f.greedy_acc)}%</dd>
      <dt>first token (the space)</dt><dd>log P ${fx(I.zero_first, 3)} → ${fx(I.few_first, 3)}</dd><dt>the digits</dt><dd>log P ${fx(I.zero_rest, 3)} → ${fx(I.few_rest, 3)}</dd></dl>
      <p>Without examples the model’s top answer is already right ${Math.round(100 * z.greedy_acc)}% of the time, but it spreads probability over other continuations, part of it on how to format the answer. Three examples settle the format and the arithmetic together.</p>`;
  }

  function all() { tokens(); klExplore(); klReal(); gamma(); kd(); icl(); }
  try { all(); } catch (e) { console.error('[appA widgets]', e); }
  Companion.applyOnly();
})();
