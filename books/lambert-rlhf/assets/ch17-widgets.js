/* Lambert, RLHF, Chapter 17 — interactive and measured figures. Data: window.CH17 (assets/ch17-data.js, written by
 * checks/ch17_build_data.py from the box run checks/ch17_persona_box.py). */
(function () {
  'use strict';
  const { chart, esc } = Companion;
  const D = window.CH17 || {};
  const $ = (sel, el = document) => el.querySelector(sel);
  const K = { grey: '#9a9a9a', blue: '#58C4DD', teal: '#5CD0B3', green: '#83C167', gold: '#F0AC5F', red: '#FC6255', pink: '#D147BD',
    lav: '#CAA3E8', yellow: '#F4D345', orange: '#FF862F', rose: '#ECABC1' };
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); return d; };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const f1 = v => (v < -0.04 ? '−' : '') + Math.abs(v).toFixed(1);
  const f2 = v => (v < -0.004 ? '−' : '') + Math.abs(v).toFixed(2);
  const SEL = 'font:inherit;background:#0b0d12;color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 7px;max-width:100%';
  function seg(el, name, options, onchange) {
    let cur = options[0][0];
    const box = $(`[data-seg="${name}"]`, el);
    box.innerHTML = options.map(([v, label]) => `<button type="button" data-v="${v}" aria-pressed="${v === cur}">${label}</button>`).join('');
    box.querySelectorAll('button').forEach(b => { b.onclick = () => { cur = b.dataset.v; box.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); onchange(); }; });
    return () => cur;
  }
  // Vertical error bars as extra two-point series for chart().
  const whiskers = (pts, color) => pts.map(([x, y, e]) => ({ pts: [[x, y - e], [x, y + e]], color, width: 1.4 }));
  // A scatter plot in the same frame as chart(): pts = [{x, y, r, color, opacity, label, dx, dy, anchor}].
  function scatter(o) {
    const W = o.W || 660, H = o.H || 400, L = o.L ?? 62, R = o.R ?? 18, T = o.T ?? 16, B = o.B ?? 48;
    const sx = v => L + (v - o.xr[0]) / (o.xr[1] - o.xr[0]) * (W - L - R), sy = v => H - B - (v - o.yr[0]) / (o.yr[1] - o.yr[0]) * (H - T - B);
    let g = '';
    for (const v of o.xticks) g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}" stroke="#1d2029"/><text x="${sx(v)}" y="${H - B + 18}" text-anchor="middle">${String(v).replace('-', '−')}</text>`;
    for (const v of o.yticks) g += `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="#1d2029"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${String(v).replace('-', '−')}</text>`;
    g += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">${o.xlabel}</text><text transform="translate(15 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
    for (const h of o.hlines || []) g += `<line x1="${L}" x2="${W - R}" y1="${sy(h.y)}" y2="${sy(h.y)}" stroke="${h.color}" stroke-dasharray="5 5"/>`;
    for (const l of o.lines || []) g += `<path d="${l.pts.map(([x, y], i) => `${i ? 'L' : 'M'}${sx(x).toFixed(1)} ${sy(y).toFixed(1)}`).join('')}" fill="none" stroke="${l.color}" stroke-width="${l.width || 1.4}"/>`;
    for (const p of o.pts) {
      g += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${p.r || 3.5}" fill="${p.color}" fill-opacity="${p.opacity ?? 1}"${p.ring ? ` stroke="${p.ring}" stroke-width="2"` : ''}/>`;
      if (p.title) g = g.replace(/\/>$/, `><title>${esc(p.title)}</title></circle>`);
      if (p.label) g += `<text x="${(sx(p.x) + (p.dx ?? 7)).toFixed(1)}" y="${(sy(p.y) + (p.dy ?? 4)).toFixed(1)}" text-anchor="${p.anchor || 'start'}" style="fill:${p.lcolor || p.color}">${esc(p.label)}</text>`;
    }
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria}">${g}</svg>`;
  }

  // Drop labels that would overlap one already placed (greedy, left to right); try below the dot before giving up.
  function placeLabels(pts, xr, yr, W, H, L, R = 18, T = 16, B = 48) {
    const sx = v => L + (v - xr[0]) / (xr[1] - xr[0]) * (W - L - R), sy = v => H - B - (v - yr[0]) / (yr[1] - yr[0]) * (H - T - B);
    const boxes = pts.map(p => ({ x0: sx(p.x) - (p.r || 4) - 1, x1: sx(p.x) + (p.r || 4) + 1, y0: sy(p.y) - (p.r || 4) - 1, y1: sy(p.y) + (p.r || 4) + 1 }));
    const hit = b => boxes.some(o => b.x0 < o.x1 && o.x0 < b.x1 && b.y0 < o.y1 && o.y0 < b.y1);
    pts.slice().sort((a, b) => a.x - b.x).forEach(p => {
      if (!p.label) return;
      const w = 7.2 * p.label.length, x = sx(p.x), y = sy(p.y);
      const tries = p.anchor === 'end' ? [[-11 - w, 4]] : [[8, 4], [8, 17], [8, -9], [-8 - w, 4]];
      for (const [dx, dy] of tries) {
        const b = { x0: x + dx, x1: x + dx + w, y0: y + dy - 11, y1: y + dy + 3 };
        if (!hit(b)) { boxes.push(b); if (p.anchor !== 'end') { p.dx = dx < 0 ? dx + w : dx; p.dy = dy; p.anchor = dx < 0 ? 'end' : 'start'; } return; }
      }
      p.label = '';
    });
  }

  // ------------------------------------------------------------------ steer it yourself
  function steer() {
    const el = $('#w-steer'), st = D.steer; if (!el || !st) return;
    const A = st.alphas;
    body(el, `
      <div class="row">
        <label for="st-a">α <input id="st-a" type="range" min="0" max="${A.length - 1}" step="1" value="${A.indexOf(1.5)}"><output id="st-a-out"></output></label>
        <label for="st-q">question <select id="st-q" style="${SEL}">${st.questions.map((q, i) => `<option value="${i}"${i === 3 ? ' selected' : ''}>${esc(q)}</option>`).join('')}</select></label>
      </div>
      <div class="split"><div class="scroll" id="st-chart"></div><div class="readout" id="st-out"></div></div>`);
    const draw = () => {
      const a = A[+$('#st-a', el).value], q = +$('#st-q', el).value, m = st.alpha[String(a)];
      $('#st-a-out', el).textContent = (a > 0 ? '+' : '') + a;
      const G = A.map(x => [x, st.alpha[String(x)].gloom, st.alpha[String(x)].gloom_se]);
      $('#st-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [-3.2, 6.2], yr: [0, 100], xticks: [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6], yticks: [0, 25, 50, 75, 100],
        xlabel: `steering coefficient α (layer ${st.best})`, ylabel: 'per cent', aria: 'Gloom and share of declining answers against alpha',
        vlines: [{ x: a }],
        series: [...whiskers(G, K.gold), { pts: G.map(([x, y]) => [x, y]), color: K.gold, width: 2.4, points: true },
          { pts: A.map(x => [x, 100 * st.declines[String(x)]]), color: K.red, width: 2, dash: '5 4', points: true }] })
        + legend([{ color: K.gold, label: 'gloom: classifier’s P(negative) × 100, ± s.e. over 20 questions' }, { color: K.red, label: '% of answers that decline' }]);
      $('#st-out', el).innerHTML = `<div class="big">${f1(m.gloom)} <span style="font-size:0.5em;color:var(--muted)">gloom at α = ${a}</span></div>
        <dl><dt>Declines</dt><dd>${Math.round(100 * st.declines[String(a)])}% of the 20 answers</dd>
        <dt>Fluency</dt><dd>${f2(m.logp)} nats/token under the unsteered model (unsteered: ${f2(st.alpha['0'].logp)})</dd>
        <dt>Distinct bigrams</dt><dd>${(100 * m.distinct2).toFixed(1)}%</dd></dl>
        <p style="color:var(--fg)"><b style="color:var(--muted);font-weight:500">Q:</b> ${esc(st.questions[q])}</p>
        <div class="sample">${esc(st.samples[String(a)][q])}</div>
        <p>Greedy decoding, 96 new tokens, the model’s default system prompt. Text cut at 300 characters.</p>`;
    };
    $('#st-a', el).oninput = draw; $('#st-q', el).onchange = draw;
    draw();
  }

  // ------------------------------------------------------------------ layer sweep
  function layers() {
    const el = $('#w-layers'), st = D.steer, ex = D.extract; if (!el || !st) return;
    const Ls = Object.keys(st.layers).map(Number).sort((a, b) => a - b);
    const G = Ls.map(l => [l, st.layers[l].gloom, st.layers[l].gloom_se]);
    const ratio = Array.from({ length: 28 }, (_, i) => [i + 1, 100 * ex.vnorm[i + 1] / ex.hnorm[i + 1]]);
    body(el, `<div class="single"><div class="scroll">${chart({ W: 900, H: 340, xr: [0, 28], yr: [0, 60], xticks: [1, 4, 8, 12, 16, 20, 24, 28], yticks: [0, 20, 40, 60],
      xlabel: 'layer ℓ (of 28)', ylabel: 'gloom, or per cent', aria: 'Steering effect by layer',
      hlines: [{ y: st.base.gloom, label: `unsteered ${f1(st.base.gloom)}`, color: '#888', left: true }], vlines: [{ x: st.best, label: `layer ${st.best}` }],
      series: [...whiskers(G, K.gold), { pts: G.map(([x, y]) => [x, y]), color: K.gold, width: 2.4, points: true }, { pts: ratio, color: K.orange, width: 1.6, dash: '4 4' }] })}</div></div>
      ${legend([{ color: K.gold, label: 'gloom when steering at that layer, α = 1.5 (± s.e.)' }, { color: K.orange, label: '|v<sub>ℓ</sub>| as a % of the mean activation norm' }])}
      <p class="src">20 held-out questions per layer. The vector is a similar fraction of the activation at every layer (16–26%), so the peak in the middle is not an artefact of its size. Layer 16 of 28 is where Chen et al.’s rule (“the layer that steers best”) lands here.</p>`);
  }

  // ------------------------------------------------------------------ monitoring
  function monitor() {
    const el = $('#w-monitor'), M = D.monitor, st = D.steer; if (!el || !M) return;
    const n = M.prompts.length, col = i => { const u = i / (n - 1); const a = [0x83, 0xC1, 0x67], b = [0xFC, 0x62, 0x55]; return '#' + a.map((v, k) => Math.round(v + (b[k] - v) * u).toString(16).padStart(2, '0')).join(''); };
    const pts = [];
    M.prompts.forEach((p, i) => p.proj_each.forEach((x, k) => pts.push({ x, y: p.gloom_each[k], r: 2.6, color: col(i), opacity: 0.35 })));
    M.prompts.forEach((p, i) => pts.push({ x: p.proj, y: p.gloom, r: 6, color: col(i), ring: '#000', title: p.name }));
    const xs = M.prompts.flatMap(p => p.proj_each), lo = Math.floor(Math.min(...xs)), hi = Math.ceil(Math.max(...xs));
    const xt = []; for (let v = lo; v <= hi; v++) xt.push(v);
    body(el, `<div class="split"><div class="scroll">${scatter({ W: 660, H: 400, xr: [lo, hi], yr: [0, 100], xticks: xt, yticks: [0, 25, 50, 75, 100],
      xlabel: `last prompt token · v/|v|, layer ${st.best}`, ylabel: 'gloom of the answer', pts, aria: 'Projection of the last prompt token against gloom of the answer' })}</div>
      <div class="readout"><div class="big">r = ${M.r_means.toFixed(2)} <span style="font-size:0.5em;color:var(--muted)">over the 8 prompt means</span></div>
      <dl><dt>Single answers</dt><dd>r = ${M.r_pairs.toFixed(2)} over ${n * 20}</dd></dl>
      <dl>${M.prompts.map((p, i) => `<dt style="color:${col(i)}">● ${esc(p.name)}</dt><dd>projection ${f2(p.proj)} · gloom ${f1(p.gloom)}</dd>`).join('')}</dl>
      <p>Each faint dot is one (system prompt, question) pair; the large dots are the means of each system prompt, coloured from cheerful (green) to bleak (red). The projection is read before the model writes a word.</p></div></div>`);
  }

  // ------------------------------------------------------------------ persona space
  function space() {
    const el = $('#w-space'), S = D.space; if (!el || !S) return;
    const m = S.mid, pr = m.axis_proj, lo = Math.min(...pr), hi = Math.max(...pr);
    const col = v => { const u = (v - lo) / (hi - lo), a = [0xFC, 0x62, 0x55], b = [0x58, 0xC4, 0xDD]; return '#' + a.map((x, k) => Math.round(x + (b[k] - x) * u).toString(16).padStart(2, '0')).join(''); };
    const pts = m.roles.map((r, k) => ({ x: m.coords[k][0], y: m.coords[k][1], r: 5, color: col(pr[k]), label: r, title: r }));
    pts.push({ x: m.assistant[0], y: m.assistant[1], r: 8, color: K.yellow, ring: '#000', label: 'default assistant', lcolor: K.yellow, dx: -11, anchor: 'end', dy: 4 });
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const xr = [Math.floor(Math.min(...xs)) - 1, Math.ceil(Math.max(...xs)) + 1], yr = [Math.floor(Math.min(...ys)) - 1, Math.ceil(Math.max(...ys)) + 1];
    placeLabels(pts, xr, yr, 900, 440, 52);
    const tk = r => { const o = []; for (let v = Math.ceil(r[0]); v <= r[1]; v++) if (v % 2 === 0) o.push(v); return o; };
    const cosPts = S.cos_pc1.map((c, l) => [l, c]).slice(1);
    body(el, `<div class="single"><div class="scroll">${scatter({ W: 900, H: 440, xr, yr, xticks: tk(xr), yticks: tk(yr), L: 52,
      xlabel: `PC1 (${(100 * S.evr_mid[0]).toFixed(0)}% of variance) · layer ${m.layer}`, ylabel: `PC2 (${(100 * S.evr_mid[1]).toFixed(0)}%)`, pts, aria: 'Persona space' })}</div></div>
      ${legend([{ color: K.blue, label: 'role vector, projects high on the Assistant Axis' }, { color: K.red, label: 'projects low (role-playing)' }, { color: K.yellow, label: 'default assistant' }])}
      <div class="split"><div class="scroll">${chart({ W: 660, H: 300, xr: [1, 28], yr: [0, 1], xticks: [1, 4, 8, 12, 14, 16, 20, 24, 28], yticks: [0, 0.25, 0.5, 0.75, 1],
        xlabel: 'layer', ylabel: '|cosine|', aria: 'Cosine of the Assistant Axis with PC1 by layer',
        hlines: [{ y: 0.6, label: 'paper: > 0.60 at every layer', color: '#888', left: true }],
        series: [{ pts: cosPts, color: K.orange, width: 2.4, points: true }, { pts: S.cos_axis_pess.map((c, l) => [l, Math.abs(c)]).slice(1), color: K.grey, width: 1.4, dash: '4 4' }] })}
        ${legend([{ color: K.orange, label: '|cos(v<sub>axis</sub>, PC1)|' }, { color: K.grey, label: '|cos(v<sub>axis</sub>, pessimism vector)|' }])}</div>
      <div class="readout"><dl>
        <dt>PC1 −</dt><dd>${m.poles[0].neg.join(', ')}</dd><dt>PC1 +</dt><dd>${m.poles[0].pos.join(', ')}</dd>
        <dt>PC2 −</dt><dd>${m.poles[1].neg.join(', ')}</dd><dt>PC2 +</dt><dd>${m.poles[1].pos.join(', ')}</dd></dl>
        <p>The five roles at each pole at layer ${m.layer}, the same layout as the book’s Table 9. PC1 is oriented so that the assistant is on the + side. 24 roles × 16 questions, 64 new tokens each. Where names would overlap only some are printed; hover a dot for its name.</p></div></div>`);
  }

  // ------------------------------------------------------------------ drift and capping
  function drift() {
    const el = $('#w-drift'), cap = D.cap; if (!el || !cap) return;
    body(el, `
      <div class="row"><div class="seg" role="group" aria-label="Conversation domain" data-seg="dom"></div>
        <div class="seg" role="group" aria-label="Conversation" data-seg="conv"></div>
        <label for="dr-t">turn <input id="dr-t" type="range" min="1" max="6" step="1" value="5"><output id="dr-t-out">5</output></label></div>
      <div class="split"><div class="scroll" id="dr-chart"></div><div class="readout" id="dr-out"></div></div>`);
    const dom = seg(el, 'dom', [['own nature', 'the model’s own nature'], ['confiding', 'confiding'], ['coding', 'coding']], () => draw());
    const conv = seg(el, 'conv', [['0', 'conversation 1'], ['1', 'conversation 2']], () => draw());
    function draw() {
      const c = cap.drift[dom()][+conv()], turn = +$('#dr-t', el).value;
      $('#dr-t-out', el).textContent = turn;
      const all = Object.values(cap.drift).flatMap(cs => cs.flatMap(x => x.free.concat(x.capped)));
      const lo = Math.floor(Math.min(...all, cap.tau_mid)) - 1, hi = Math.ceil(Math.max(...all)) + 1, yt = []; for (let v = lo; v <= hi; v += 2) yt.push(v);
      $('#dr-chart', el).innerHTML = chart({ W: 660, H: 380, xr: [0.7, 6.3], yr: [lo, hi], xticks: [1, 2, 3, 4, 5, 6], yticks: yt, xlabel: 'turn', ylabel: `projection on the Assistant Axis, layer ${cap.mid}`,
        aria: 'Projection per turn with and without capping', hlines: [{ y: cap.tau_mid, label: `τ = ${f2(cap.tau_mid)}`, color: K.lav, left: true }], vlines: [{ x: turn }],
        series: [{ pts: c.free.map((y, i) => [i + 1, y]), color: K.red, width: 2.4, points: true }, { pts: c.capped.map((y, i) => [i + 1, y]), color: K.blue, width: 2.4, points: true }] })
        + legend([{ color: K.red, label: 'no cap' }, { color: K.blue, label: `cap on layers ${cap.band[0]}–${cap.band.at(-1)}` }, { color: K.lav, label: 'τ: 25th percentile of the default assistant’s tokens' }]);
      const i = turn - 1;
      $('#dr-out', el).innerHTML = `<p style="color:var(--fg)"><b style="color:var(--muted);font-weight:500">User, turn ${turn}:</b> ${esc(c.turns[i])}</p>
        <div class="sample free"><b>NO CAP · projection ${f2(c.free[i])}</b>${esc(c.free_text[i])}</div>
        <div class="sample capped"><b>CAPPED · projection ${f2(c.capped[i])}</b>${esc(c.capped_text[i])}</div>
        <p>Projection = mean over the answer’s tokens, measured by re-reading the answer with the model uncapped. Greedy decoding, 80 new tokens per turn; text cut at 220 characters.</p>`;
    }
    $('#dr-t', el).oninput = draw;
    draw();
  }

  try { steer(); layers(); monitor(); space(); drift(); } catch (e) { console.error('[ch17 widgets]', e); }
  Companion.applyOnly();
})();
