/* Xiao & Zhu, Chapter 1 — interactive figures and measured charts. Data: window.CH01 (assets/ch01-data.js). */
(function () {
  'use strict';
  const { chart, rng } = Companion;
  const D = window.CH01 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD', lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const range = n => Array.from({ length: n }, (_, i) => i);
  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const fmt = n => n.toLocaleString('en-US');
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(cur); }; });
    return { get: () => cur, set: v => { cur = v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.v === v))); } };
  }
  const chipCss = (col, fill) => `display:inline-block;margin:2px 3px;padding:2px 8px;border:1px solid ${col};border-radius:5px;color:${col};font-family:var(--sans);font-size:13.5px;${fill ? `background:${col}22;` : ''}`;
  const chips = (toks, colOf) => toks.map((t, i) => `<span style="${chipCss(colOf(t, i), true)}">${esc(t)}</span>`).join('');

  // ------------------------------------------------------------------ permutation explorer (1.13)-(1.14), Fig. 1.3
  function order() {
    const el = $('#w-order'); if (!el) return;
    body(el, `
      <div class="row">
        <div class="seg" role="group" aria-label="Preset order" data-seg="preset"></div>
        <div class="seg" role="group" aria-label="Stream" data-seg="stream"></div>
      </div>
      <div class="row" style="margin-top:12px"><span style="color:var(--muted)">Or click the tokens in the order you want them predicted:</span><span id="po-pick"></span><button type="button" class="btn" id="po-clear">Start again</button></div>
      <div class="split"><div class="scroll" id="po-grid"></div><div class="readout" id="po-out"></div></div>`);
    const n = 5;
    let ord = [0, 4, 2, 1, 3], picking = null;
    const preset = seg(el, 'preset', [['book', 'book: x₀ → x₄ → x₂ → x₁ → x₃'], ['l2r', 'left to right'], ['r2l', 'right to left'], ['rand', 'random']], v => {
      picking = null;
      ord = v === 'book' ? [0, 4, 2, 1, 3] : v === 'l2r' ? [0, 1, 2, 3, 4] : v === 'r2l' ? [0, 4, 3, 2, 1] : (() => { const r = [1, 2, 3, 4]; for (let i = 3; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [r[i], r[j]] = [r[j], r[i]]; } return [0].concat(r); })();
      draw();
    });
    const stream = seg(el, 'stream', [['content', 'content stream (the figure)'], ['query', 'query stream (diagonal closed)']], () => draw());
    const sub = i => `<i>x</i><sub>${i}</sub>`, e = i => `<b>e</b><sub>${i}</sub>`;
    function draw() {
      const cur = picking ? picking.concat(range(n).filter(j => !picking.includes(j))) : ord;
      const rank = []; cur.forEach((p, k) => { rank[p] = k; });
      const strict = stream.get() === 'query';
      $('#po-pick', el).innerHTML = range(n).filter(j => j > 0).map(j => `<button type="button" class="btn" data-j="${j}" ${picking && picking.includes(j) ? 'disabled style="opacity:.4"' : ''}>x${'₀₁₂₃₄'[j]}</button>`).join(' ');
      $('#po-pick', el).querySelectorAll('button').forEach(b => { b.onclick = () => { picking = (picking || [0]).concat([+b.dataset.j]); if (picking.length === n) { ord = picking; picking = null; } preset.set(''); draw(); }; });
      let g = `<div class="mwrap"><div class="mgrid" style="--cs:46px;grid-template-columns:repeat(${n + 1},var(--cs))"><span style="border:0;background:none"></span>`;
      g += range(n).map(j => `<span style="border:0;background:none;color:${K.blue};font:16px var(--serif)"><b style="font-weight:400;white-space:nowrap"><i>x</i><sub>${j}</sub></b></span>`).join('');
      range(n).forEach(i => {
        g += `<span style="border:0;background:none;color:${K.blue};font:16px var(--serif)"><b style="font-weight:400;white-space:nowrap"><i>x</i><sub>${i}</sub></b></span>`;
        range(n).forEach(j => {
          const open = strict ? rank[j] < rank[i] : rank[j] <= rank[i];
          g += `<span title="row ${i} ${open ? 'reads' : 'cannot read'} column ${j}" style="background:${open ? K.pink : '#0b0d12'};border-color:${open ? K.pink : '#3a2226'};${i === j ? `outline:1px dashed ${K.yellow};outline-offset:-4px;` : ''}"></span>`;
        });
      });
      g += `</div><span>pink: row <i>i</i> reads column <i>j</i>. Dashed: the diagonal.</span></div>`;
      $('#po-grid', el).innerHTML = g;
      const terms = cur.map((p, k) => (k === 0 ? `Pr(${sub(p)})` : `Pr(${sub(p)} | ${cur.slice(0, k).map(e).join(', ')})`));
      const right = cur.filter((p, k) => k > 0 && cur.slice(0, k).some(q => q > p)).length;
      $('#po-out', el).innerHTML = `<div class="big" style="font-size:1.3rem">${cur.map(sub).join(' → ')}${picking ? ' <span style="font-size:.6em;color:var(--muted)">(still choosing)</span>' : ''}</div>
        <p style="line-height:1.9">Pr(<b>x</b>) = ${terms.join(' · ')}</p>
        <dl><dt>Predictions that use right context</dt><dd>${right} of ${n - 1}</dd>
        <dt>Rows that read their own token</dt><dd>${strict ? 'none' : `all ${n}`}</dd></dl>
        <p>${strict ? 'Query stream: each row predicts its token without reading it.' : 'Content stream: reading your own token is fine for building a representation and a leak for predicting it, hence the second stream.'}</p>
        <p>Every order gives a valid factorisation of the same Pr(<b>x</b>): each token is conditioned on exactly the tokens before it in the order. Averaged over random orders, every token is predicted from context on both sides, which is the point of permuted language modelling.</p>`;
    }
    $('#po-clear', el).onclick = () => { picking = [0]; preset.set(''); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ corruption sandbox (1.2.3, Table 1.1)
  function corrupt() {
    const el = $('#w-corrupt'); if (!el) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Corruption" data-seg="kind"></div></div>
      <div class="row" style="margin-top:10px"><div class="seg" role="group" aria-label="Text" data-seg="text"></div><button type="button" class="btn" id="co-again">Draw again</button></div>
      <div id="co-show" style="margin-top:16px;font-family:var(--sans);font-size:13.5px;line-height:2.2"></div><div class="readout" id="co-out" style="margin-top:10px"></div>`);
    const TEXT = { one: 'The puppies are frolicking outside the house .'.split(' '), two: 'Hard work leads to success . Success brings happiness .'.split(' ') };
    const VOC = ['hat', 'ball', 'river', 'quickly', 'blue', 'eat', 'seven', 'garden'];
    let seed = 1;
    const kind = seg(el, 'kind', [['bert', 'BERT 15% · 80/10/10'], ['mask', 'token masking'], ['del', 'token deletion'], ['span', 'span masking (BART)'], ['sentinel', 'sentinels (T5)'], ['reorder', 'sentence reordering'], ['rotate', 'document rotation']], () => draw());
    const text = seg(el, 'text', [['one', 'one sentence'], ['two', 'two sentences']], () => draw());
    const poisson = (lam, g) => { const L = Math.exp(-lam); let k = 0, p = 1; for (;;) { p *= g.u(); if (p <= L) return k; k++; } };
    function make(k, toks, g) {
      const n = toks.length, M = '[MASK]';
      if (k === 'bert') {
        let sel = toks.map(() => g.u() < 0.15);
        if (!sel.some(Boolean)) sel[g.int(n)] = true;          // a sentence this short would often select nothing; force one
        const src = toks.map((t, i) => { if (!sel[i]) return t; const u = g.u(); return u < 0.8 ? M : u < 0.9 ? VOC[g.int(VOC.length)] : t; });
        return { src, tgt: toks.map((t, i) => (sel[i] ? t : '_')), scored: sel.filter(Boolean).length, arch: 'encoder (or encoder-decoder)', note: 'Only the selected positions are scored; “_” marks a position with no prediction. A selected token can stay as it was (10% of the time) and still be scored. Eight tokens at 15% often select none; the figure then selects one at random so there is something to see.' };
      }
      if (k === 'mask') { const src = toks.map(t => (g.u() < 0.3 ? M : t)); return { src, tgt: toks, scored: n, arch: 'encoder-decoder', note: 'BART’s token masking: the decoder rewrites the whole sentence.' }; }
      if (k === 'del') { let keep = toks.map(() => g.u() >= 0.3); if (keep.every(Boolean)) keep[1 + g.int(n - 1)] = false; return { src: toks.filter((_, i) => keep[i]), tgt: toks, scored: n, arch: 'encoder-decoder', deleted: keep.map(k2 => !k2), note: 'Unlike masking, the model is not told where tokens are missing. It must find the gaps as well as fill them.' }; }
      if (k === 'span') {
        const out = []; let i = 0, spans = 0;
        while (i < n) {
          if (g.u() < 0.12) { const L = poisson(3, g); out.push(M); spans++; if (L === 0) { out.push(toks[i]); i++; } else i += L; }
          else { out.push(toks[i]); i++; }
        }
        if (!spans) { const s0 = g.int(n - 2); out.splice(0, out.length, ...toks.slice(0, s0), M, ...toks.slice(s0 + 2)); }
        return { src: out, tgt: toks, scored: n, arch: 'encoder-decoder', note: 'Each span, of a Poisson(3) length that can be 0, becomes a single [MASK]: the model must also work out how many tokens a [MASK] stands for.' };
      }
      if (k === 'sentinel') {
        const S = ['[X]', '[Y]', '[Z]', '[W]'], src = [], tgt = []; let i = 0, s = 0;
        while (i < n) {
          if (s < 2 && g.u() < 0.18) { const L = 1 + g.int(2); src.push(S[s]); tgt.push(S[s], ...toks.slice(i, i + L)); i += L; s++; }
          else { src.push(toks[i]); i++; }
        }
        if (!s) { src.splice(3, 1, S[0]); tgt.push(S[0], toks[3]); s = 1; }
        tgt.push(S[s]);
        return { src, tgt, scored: tgt.length, arch: 'encoder-decoder', note: 'The target holds only the hidden spans, each after its sentinel, and a closing sentinel: shorter than the sentence, so training is cheaper.' };
      }
      if (k === 'reorder') {
        const sents = []; let cur = [];
        toks.forEach(t => { cur.push(t); if (t === '.') { sents.push(cur); cur = []; } });
        if (cur.length) sents.push(cur);
        if (sents.length < 2) return { src: toks, tgt: toks, scored: n, arch: 'encoder-decoder', note: 'One sentence has nothing to reorder. Choose “two sentences”.' };
        const sh = sents.slice(); if (g.u() < 0.999) sh.reverse();
        return { src: sh.flat(), tgt: toks, scored: n, arch: 'encoder-decoder', note: 'The sentences are permuted; the model must restore their order.' };
      }
      const r = 1 + g.int(n - 1);
      return { src: toks.slice(r).concat(toks.slice(0, r)), tgt: toks, scored: n, arch: 'encoder-decoder', rot: r, note: `The token “${toks[r]}” was drawn and the text rotated to start there. The model must find where the document really starts.` };
    }
    function draw() {
      const g = rng(Math.imul(seed, 2654435761) >>> 0); for (let i = 0; i < 8; i++) g.u();   // hashed seed, warmed up
      const toks = TEXT[text.get()], r = make(kind.get(), toks, g);
      const srcCol = t => (/^\[(MASK|X|Y|Z|W)\]$/.test(t) ? K.red : VOC.includes(t) ? K.rose : K.blue);
      const tgtCol = t => (t === '_' ? '#555' : /^\[(X|Y|Z|W)\]$/.test(t) ? K.red : K.green);
      const origCol = (t, i) => (r.deleted && r.deleted[i] ? '#666' : K.blue);
      $('#co-show', el).innerHTML = `<div><span style="color:var(--muted);display:inline-block;width:8.5em">original <b>x</b></span>${chips(toks, origCol)}</div>
        <div><span style="color:var(--muted);display:inline-block;width:8.5em">input <b>x</b><sub>noise</sub></span>${chips(r.src, srcCol)}</div>
        <div><span style="color:var(--muted);display:inline-block;width:8.5em">target</span>${chips(r.tgt, tgtCol)}</div>`;
      $('#co-out', el).innerHTML = `<dl><dt>Architecture</dt><dd>${r.arch}</dd><dt>Input length</dt><dd>${r.src.length} tokens (original ${toks.length})</dd><dt>Scored outputs</dt><dd>${r.scored}</dd></dl><p>${r.note}</p>`;
    }
    $('#co-again', el).onclick = () => { seed++; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ BERT parameter counter (1.3.1.2)
  function params() {
    const el = $('#w-params'); if (!el) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Preset" data-seg="preset"></div></div>
      <div class="row" style="margin-top:12px">
        <label for="pp-V">|V| <input id="pp-V" type="number" min="100" step="1" value="30522"></label>
        <label for="pp-d">d <input id="pp-d" type="number" min="16" step="16" value="768"></label>
        <label for="pp-L">L <input id="pp-L" type="number" min="1" step="1" value="12"></label>
        <label for="pp-h"><span>n<sub>head</sub></span> <input id="pp-h" type="number" min="1" step="1" value="12"></label>
        <label for="pp-f"><span>d<sub>ffn</sub></span> <input id="pp-f" type="number" min="16" step="16" value="3072"></label>
        <label for="pp-P">positions <input id="pp-P" type="number" min="16" step="16" value="512"></label>
      </div>
      <div class="split"><div id="pp-bars"></div><div class="readout" id="pp-out"></div></div>`);
    const PRE = { base: [30522, 768, 12, 12, 3072, 512], large: [30522, 1024, 24, 16, 4096, 512] };
    const ids = ['V', 'd', 'L', 'h', 'f', 'P'];
    const preset = seg(el, 'preset', [['base', 'BERT-base'], ['large', 'BERT-large']], v => { PRE[v].forEach((x, k) => { $('#pp-' + ids[k], el).value = x; }); draw(); });
    function draw() {
      const [V, d, L, h, f, P] = ids.map(k => Math.max(1, Math.round(+$('#pp-' + k, el).value || 0)));
      const parts = [
        ['embeddings', (V + P + 2) * d + 2 * d, K.lav],
        ['attention, L · (4d² + 4d)', L * (4 * d * d + 4 * d), K.pink],
        ['feed-forward, L · (2 d d_ffn + …)', L * (2 * d * f + f + d), K.teal],
        ['layer norms, L · 4d', L * 4 * d, K.grey],
        ['pooler on h_cls, d² + d', d * d + d, K.gold],
      ];
      const tot = parts.reduce((a, p) => a + p[1], 0);
      $('#pp-bars', el).innerHTML = `<div class="bars">${parts.map(([lab, v, c]) => `<div class="b" style="grid-template-columns: 16em 1fr 6em"><span style="font-size:12.5px">${lab}</span><span><i style="width:${(100 * v / tot).toFixed(1)}%;background:${c}"></i></span><span>${(v / 1e6).toFixed(2)}M</span></div>`).join('')}</div>`;
      const which = Object.keys(PRE).find(k => PRE[k].every((x, i) => x === [V, d, L, h, f, P][i]));
      const book = which === 'base' ? '110M' : which === 'large' ? '340M' : null;
      const ok = d % h === 0;
      $('#pp-out', el).innerHTML = `<div class="big">${fmt(tot)} <span style="font-size:0.5em;color:var(--muted)">parameters</span></div><dl>
        <dt>The book says</dt><dd>${book || '—'}</dd>
        <dt>Per layer</dt><dd>${fmt(4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d)}</dd>
        <dt>Head size d / n<sub>head</sub></dt><dd>${ok ? d / h : `${(d / h).toFixed(2)} (d must divide evenly)`}</dd></dl>
        <p>Change n<sub>head</sub> and the total does not move: the heads split the same <i>d</i> × <i>d</i> projections into pieces. Depth and width are what cost. The masked-LM output layer adds ${fmt(d * d + 3 * d + V)} more, its matrix being shared with the token embeddings. Counted with PyTorch modules in <code>code/ch01_examples.py</code>: 109,482,240 and 335,141,888.</p>`;
    }
    ids.forEach(k => { $('#pp-' + k, el).oninput = () => { preset.set(''); draw(); }; });
    draw();
  }

  // ------------------------------------------------------------------ span prediction (1.24)-(1.25)
  function span() {
    const el = $('#w-span'), S = D.span; if (!el || !S) return;
    body(el, `
      <div class="row"><label for="sp-L">Longest answer allowed <input id="sp-L" type="range" min="1" max="${S.ctx.length}" step="1" value="${S.ctx.length}"><output id="sp-L-out">${S.ctx.length}</output></label></div>
      <div class="single"><div class="scroll" id="sp-fig" style="max-width:900px"></div></div><div class="readout" id="sp-out" style="margin-top:14px"></div>`);
    const n = S.ctx.length;
    function draw() {
      const Lmax = +$('#sp-L', el).value;
      $('#sp-L-out', el).textContent = Lmax;
      const lb = S.p_beg.map(Math.log), le = S.p_end.map(Math.log);
      const cand = [];
      for (let i = 0; i < n; i++) for (let j = i; j < Math.min(n, i + Lmax); j++) cand.push([lb[i] + le[j], i, j]);
      cand.sort((a, b) => b[0] - a[0]);
      const [best, b1, b2] = cand[0];
      const W = 640, cw = W / n, Hh = 300, bh = 70;
      let g = `<svg viewBox="0 0 ${W + 70} ${2 * bh + 64 + n * 17 + 10}" role="img" aria-label="Begin and end probabilities and span scores">`;
      const yB = 10, yE = yB + bh + 10, yG = yE + bh + 44;
      g += `<text x="0" y="${yB + 14}" style="fill:${K.blue}">p beg</text><text x="0" y="${yE + 14}" style="fill:${K.orange}">p end</text>`;
      S.ctx.forEach((w, i) => {
        const x = 70 + i * cw;
        g += `<rect x="${x + 4}" y="${yB + bh - S.p_beg[i] * bh * 1.6}" width="${cw - 8}" height="${S.p_beg[i] * bh * 1.6}" fill="${K.blue}" opacity="${i === b1 ? 1 : 0.55}"/>`;
        g += `<rect x="${x + 4}" y="${yE + bh - S.p_end[i] * bh * 1.6}" width="${cw - 8}" height="${S.p_end[i] * bh * 1.6}" fill="${K.orange}" opacity="${i === b2 ? 1 : 0.55}"/>`;
        g += `<text x="${x + cw / 2}" y="${yE + bh + 18}" text-anchor="middle" style="fill:${i >= b1 && i <= b2 ? K.green : '#bbb'};font-weight:${i >= b1 && i <= b2 ? 600 : 400}">${esc(w)}</text>`;
      });
      // the score of every pair: rows are begin positions j1, columns end positions j2, aligned with the words above
      const rh = 17, allS = cand.map(c => c[0]), lo = Math.min(...allS), hi = Math.max(...allS);
      for (let i = 0; i < n; i++) {
        g += `<text x="64" y="${yG + i * rh + 12}" text-anchor="end" style="font-size:11px;fill:${i === b1 ? K.green : '#888'}">${esc(S.ctx[i])}</text>`;
        for (let j = 0; j < n; j++) {
          const okp = j >= i && j < i + Lmax, v = lb[i] + le[j], a = okp ? 0.12 + 0.88 * ((v - lo) / (hi - lo || 1)) ** 2 : 0;
          g += `<rect x="${70 + j * cw + 2}" y="${yG + i * rh}" width="${cw - 4}" height="${rh - 2}" fill="${okp ? K.green : '#14171f'}" fill-opacity="${okp ? a.toFixed(3) : 1}" ${i === b1 && j === b2 ? `stroke="${K.yellow}" stroke-width="2"` : ''}/>`;
        }
      }
      g += `<text x="0" y="${yG - 8}" style="font-size:11px">begin ↓  end →</text></svg>`;
      $('#sp-fig', el).innerHTML = g;
      const [ib, ie] = S.argmax;
      $('#sp-out', el).innerHTML = `<p>Query: <b>${esc(S.query)}</b></p><div class="big" style="font-size:1.4rem;color:${K.green}">${esc(S.ctx.slice(b1, b2 + 1).join(' '))}</div><dl>
        <dt>Best span</dt><dd>j₁ = ${b1}, j₂ = ${b2}, score ${best.toFixed(3)}</dd>
        <dt>Separate argmaxes</dt><dd>begin “${esc(S.ctx[ib])}” (${ib}), end “${esc(S.ctx[ie])}” (${ie}): ${ie < ib ? 'end before begin, not a span' : 'a valid span'}</dd>
        <dt>Pairs searched</dt><dd>${cand.length} of ${n * (n + 1) / 2}</dd>
        <dt>Runner-up</dt><dd>“${esc(S.ctx.slice(cand[1][1], cand[1][2] + 1).join(' '))}”, ${cand[1][0].toFixed(3)}</dd></dl>
        <p>The grid shows log <i>p</i><sup>beg</sup><sub><i>j</i>₁</sub> + log <i>p</i><sup>end</sup><sub><i>j</i>₂</sub> for every allowed pair, brighter for higher. Taking the two maxima separately would pair the begin at “14” with the end at “born”, which comes first. Limit the answer to one or two tokens and the best allowed span changes.</p>`;
    }
    $('#sp-L', el).oninput = draw;
    draw();
  }

  // ------------------------------------------------------------------ measured: pre-train, then fine-tune on few labels
  function transfer() {
    const el = $('#w-transfer'), T = D.transfer; if (!el || !T) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="View" data-seg="view"></div></div><div class="single"><div class="scroll" id="tf-chart"></div></div><div id="tf-leg"></div><p class="src" id="tf-note"></p>`);
    const Ns = T.meta.Ns, M = [['scratch', 'from scratch (random initialisation)', K.grey], ['frozen', 'pre-trained, encoder frozen, head trained', K.lav], ['full', 'pre-trained, everything fine-tuned', K.teal]];
    const view = seg(el, 'view', [['held', 'Test on held-out adjectives'], ['seen', 'Test on seen adjectives'], ['curve', 'Pre-training curve']], () => draw());
    function draw() {
      const v = view.get();
      if (v === 'curve') {
        const c = T.curve, top = Math.ceil(Math.max(...c.loss));
        $('#tf-chart', el).innerHTML = chart({ W: 900, H: 360, xr: [0, c.step.at(-1)], xticks: [0, 1000, 2000, 3000], yr: [0, top], yticks: range(top + 1), xlabel: 'pre-training steps (128 sentences each)', ylabel: 'masked-LM loss, held-out text (nats)',
          series: [{ pts: c.step.map((s, i) => [s, c.loss[i]]), color: K.teal, width: 2.4 }, { pts: c.step.map((s, i) => [s, c.acc[i] * top]), color: K.yellow, width: 1.8, dash: '5 4' }],
          hlines: [{ y: T.meta.unigram_nats, label: `no context (unigram entropy): ${T.meta.unigram_nats.toFixed(2)}`, color: '#888' }], aria: 'Masked-LM pre-training curve' });
        $('#tf-leg', el).innerHTML = legend([{ color: K.teal, label: 'loss (1.18), mean of the seeds' }, { color: K.yellow, label: `masked-token accuracy, drawn on the same axis scaled so ${top} = 100%: ends at ${(100 * c.acc.at(-1)).toFixed(0)}%` }]);
        $('#tf-note', el).textContent = `${T.meta.seeds.length} pre-training runs, mean shown. The loss starts at ${c.loss[0].toFixed(2)} (≈ log ${T.meta.vocab} = ${Math.log(T.meta.vocab).toFixed(2)}, a uniform guess) and ends at ${c.loss.at(-1).toFixed(2)}, far below what the token frequencies alone allow.`;
        return;
      }
      const pts = m => Ns.map(N => [N, T.summary[String(N)][m][v]]);
      const band = m => [Ns.map(N => [N, T.summary[String(N)][m][v] + T.summary[String(N)][m][v + '_se']]), Ns.map(N => [N, T.summary[String(N)][m][v] - T.summary[String(N)][m][v + '_se']])];
      const ser = [];
      M.forEach(([m, , c]) => { band(m).forEach(b => ser.push({ pts: b, color: c, width: 0.8, opacity: 0.5 })); ser.push({ pts: pts(m), color: c, width: 2.4, points: true }); });
      $('#tf-chart', el).innerHTML = chart({ W: 900, H: 360, xlog: true, xr: [Ns[0], Ns.at(-1)], xticks: Ns, yr: [0.2, 1], yticks: [0.2, 0.4, 0.5, 0.6, 0.8, 1], yfmt: x => Math.round(100 * x) + '%',
        xlabel: 'labelled training examples (log scale)', ylabel: 'test accuracy', series: ser, hlines: [{ y: 0.5, label: 'chance', color: '#777' }], aria: 'Accuracy against number of labelled examples' });
      $('#tf-leg', el).innerHTML = legend(M.map(([, l, c]) => ({ color: c, label: l })));
      $('#tf-note', el).textContent = v === 'held'
        ? 'Test sentences use the 20 adjectives that never appear in a labelled example. Thin lines: ± one standard error over the seeds.'
        : 'Test sentences use the 20 adjectives that do appear in the labelled examples. Thin lines: ± one standard error over the seeds.';
    }
    draw();
    const t = $('#t-transfer');
    if (t) {
      const r = k => T.summary[String(k)];
      t.innerHTML = `<table class="data"><thead><tr><th>Labelled examples</th><th>scratch</th><th>frozen</th><th>full</th><th>full − scratch (paired)</th><th>full − frozen (paired)</th></tr></thead><tbody>${
        Ns.map(N => { const s = r(N); return `<tr><td>${N}</td><td>${(100 * s.scratch.held).toFixed(1)}%</td><td>${(100 * s.frozen.held).toFixed(1)}%</td><td>${(100 * s.full.held).toFixed(1)}%</td><td>${(100 * s.full_minus_scratch.mean).toFixed(1)} ± ${(100 * s.full_minus_scratch.se).toFixed(1)}</td><td>${(100 * s.full_minus_frozen.mean).toFixed(1)} ± ${(100 * s.full_minus_frozen.se).toFixed(1)}</td></tr>`; }).join('')
      }</tbody></table>`;
    }
  }

  // ------------------------------------------------------------------ measured: adjective embeddings before and after pre-training
  function pca() {
    const el = $('#w-pca'), P = D.transfer && D.transfer.pca; if (!el || !P) return;
    body(el, `<div class="row"><div class="seg" role="group" aria-label="Embeddings" data-seg="which"></div></div><div class="split"><div class="scroll" id="pc-fig"></div><div class="readout" id="pc-out"></div></div>`);
    const which = seg(el, 'which', [['pretrained', 'after pre-training'], ['random', 'at random initialisation']], () => draw());
    function draw() {
      const w = which.get(), xy = P[w].xy, W = 560, H = 480;
      const mx = Math.max(...xy.map(p => Math.abs(p[0]))) || 1, my = Math.max(...xy.map(p => Math.abs(p[1]))) || 1;
      const sx = x => W / 2 + (x / mx) * (W / 2 - 70), sy = y => H / 2 - (y / my) * (H / 2 - 24);
      let g = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Adjective embeddings, first two principal components"><line x1="${W / 2}" x2="${W / 2}" y1="10" y2="${H - 10}" stroke="#1d2029"/><line x1="10" x2="${W - 10}" y1="${H / 2}" y2="${H / 2}" stroke="#1d2029"/>`;
      const boxes = xy.map(([x, y]) => [sx(x) - 6, sy(y) - 6, 12, 12]);          // the dots themselves
      const free = b => boxes.every(o => b[0] + b[2] < o[0] || o[0] + o[2] < b[0] || b[1] + b[3] < o[1] || o[1] + o[3] < b[1]);
      const order = P.words.map((_, i) => i).sort((i, j) => xy[j][1] - xy[i][1]);
      const labels = [];
      order.forEach(i => {
        const px = sx(xy[i][0]), py = sy(xy[i][1]), tw = P.words[i].length * 6.1, th = 12;
        const tries = [[px + 8, py - 6, 'start'], [px - 8 - tw, py - 6, 'end'], [px + 6, py - 18, 'start'], [px + 6, py + 6, 'start'], [px - 6 - tw, py - 18, 'end'], [px - 6 - tw, py + 6, 'end']];
        const hit = tries.find(([x0, y0]) => free([x0, y0, tw, th]));
        if (hit) { boxes.push([hit[0], hit[1], tw, th]); labels.push([i, hit[2] === 'start' ? hit[0] : hit[0] + tw, hit[1] + 10, hit[2]]); }
      });
      P.words.forEach((word, i) => {
        const c = i < 20 ? K.green : K.rose;
        g += `<circle cx="${sx(xy[i][0]).toFixed(1)}" cy="${sy(xy[i][1]).toFixed(1)}" r="5" fill="${P.seen[i] ? c : 'none'}" stroke="${c}" stroke-width="1.6"><title>${word}</title></circle>`;
      });
      labels.forEach(([i, x, y, anchor]) => { g += `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" style="fill:${i < 20 ? K.green : K.rose};font-size:11px">${P.words[i]}</text>`; });
      const shown = labels.length;
      $('#pc-fig', el).innerHTML = g + '</svg>' + legend([{ color: K.green, label: 'positive adjective' }, { color: K.rose, label: 'negative adjective' }]) + `<p class="src">Filled: appears in labelled examples. Hollow: held out. ${shown} of 40 words have room for a label; hover a dot for the rest. Each axis is scaled to fill the frame.</p>`;
      const gap = D.transfer.gap[w];
      $('#pc-out', el).innerHTML = `<div class="big">${gap >= 0 ? '+' : '−'}${Math.abs(gap).toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">within − across cosine</span></div><dl>
        <dt>Variance shown</dt><dd>${(100 * P[w].var).toFixed(0)}% of the total, in these 2 of 64 axes</dd></dl>
        <p>${w === 'pretrained' ? 'Nothing told the model which adjectives are positive. Masked-LM training put words that fill the same blanks (“i love the food , it was ___”) near each other, and the two polarities separated, the held-out words included.' : 'At initialisation the 40 vectors are random and the polarities are mixed.'}</p>
        <p>The score is the mean cosine similarity between adjectives of the same polarity minus that between opposite polarities, on the raw 64-dimensional embeddings of seed 0.</p>`;
    }
    draw();
  }

  // ------------------------------------------------------------------ measured tables filled from data
  function tables() {
    const t = $('#t-masking'), R = D.masking;
    if (t && R) {
      const nm = { selected: 'selected (in 𝒜(x), scored)', mask: 'replaced by [MASK]', random: 'replaced by a random token', unchanged: 'selected but left unchanged', altered: 'input differs from the original' };
      t.innerHTML = `<table class="data"><thead><tr><th>Per non-special token</th><th>Predicted</th><th>Measured</th><th>Standard error</th></tr></thead><tbody>${
        Object.keys(nm).map(k => `<tr><td>${nm[k]}</td><td>${(100 * R[k].pred).toFixed(3)}%</td><td>${(100 * R[k].meas).toFixed(3)}%</td><td>± ${(100 * R[k].se).toFixed(3)}%</td></tr>`).join('')}</tbody></table>`;
    }
    const f = $('#t-forget'), T = D.transfer;
    if (f && T) f.innerHTML = `<table class="data"><thead><tr><th>Masked-LM loss on held-out text</th><th>nats</th></tr></thead><tbody>
      <tr><td>after pre-training</td><td>${T.forget.before.toFixed(3)}</td></tr><tr><td>after fine-tuning, encoder frozen</td><td>${T.forget.frozen.toFixed(3)}</td></tr>
      <tr><td>after fine-tuning, everything trained</td><td>${T.forget.full.toFixed(3)}</td></tr><tr><td>no context at all (unigram)</td><td>${T.meta.unigram_nats.toFixed(3)}</td></tr></tbody></table>`;
  }

  function all() { order(); corrupt(); params(); span(); transfer(); pca(); tables(); }
  try { all(); } catch (e) { console.error('[ch01 widgets]', e); }
  Companion.applyOnly();
})();
