/* Murphy RL overview, Sections 6.3 and 6.4: interactive figures. Measured values come from ch06b-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH06B, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');
  const NAMES = { none: 'nothing wrong', nomask: 'mask missing', nocentre: 'not centred', both: 'neither mask nor centring', shift: 'shifted by one', stale: 'log q ten updates old', oldsampler: 'sampler never refreshed' };

  // ------------------------------------------------------------------ the hand batch, any number of steps, any clip range
  (function batch() {
    const el = $('#w-batch'), S = D.hand.steps, rows = D.hand.rows;
    const tok = rows.flatMap((r, i) => [...r.act].map(c => ({ c, turn: i, adv: r.adv })));
    body(el, `<div class="row"><label for="wb-k">updates on this batch <input id="wb-k" type="range" min="0" max="5" step="1" value="1"><output id="wb-k-out"></output></label>
      <label for="wb-e">clip range ε <input id="wb-e" type="range" min="0.05" max="0.5" step="0.05" value="0.2"><output id="wb-e-out"></output></label></div>
      <div class="split"><div class="tablewrap" id="wb-t"></div><div class="readout" id="wb-out"></div></div>`);
    function draw() {
      const k = +$('#wb-k', el).value, e = +$('#wb-e', el).value, st = S[k];
      $('#wb-k-out', el).textContent = k; $('#wb-e-out', el).textContent = e.toFixed(2);
      let out = 0, silent = 0, loss = 0, lossC = 0;
      const html = tok.map((t, i) => {
        const w = st.w[i], clipped = Math.min(Math.max(w, 1 - e), 1 + e), isOut = Math.abs(w - 1) > e + 1e-9, quiet = isOut && clipped * t.adv < w * t.adv;
        out += isOut; silent += quiet; loss -= w * t.adv / rows.length; lossC -= Math.min(w * t.adv, clipped * t.adv) / rows.length;
        return `<tr><td>${t.turn + 1}</td><td style="font-family:var(--mono)">${t.c}</td><td>${num(t.adv)}</td><td>${num(st.d[i])}</td><td style="color:${isOut ? K.bad : 'inherit'}">${num(w)}</td><td>${quiet ? 'none' : 'yes'}</td></tr>`;
      }).join('');
      $('#wb-t', el).innerHTML = `<table class="data"><thead><tr><th>turn</th><th>token</th><th>Adv</th><th>d</th><th>ratio</th><th>pull if clipped</th></tr></thead><tbody>${html}</tbody></table>`;
      const quiet = k === 0 ? 'Learner and sampler are equal. Nothing is clipped, and the clipped loss is the plain one.' : silent ? `${silent} token${silent > 1 ? 's have' : ' has'} moved far enough in the direction of the advantage and get${silent > 1 ? '' : 's'} no more pull from the clipped loss.` : 'No token has moved far enough to lose its pull.';
      const moved = out - silent ? ` ${out - silent} ratio${out - silent > 1 ? 's' : ''} outside the range moved against the advantage and keep${out - silent > 1 ? '' : 's'} the full pull.` : '';
      $('#wb-out', el).innerHTML = `<div class="big">${num(st.kl2, 3)} <span style="font-size:0.5em;color:var(--muted)">k₂ per token</span></div><dl><dt>k₁</dt><dd>${num(st.kl1, 3)}</dd><dt>Effective sample</dt><dd>${num(10 * st.ess, 1)} of 10 tokens</dd><dt>Outside the range</dt><dd>${out} of 10</dd><dt>Loss (6.61)</dt><dd>${num(loss, 2)}</dd><dt>Clipped loss (6.62)</dt><dd>${num(lossC, 2)}</dd></dl><p>${quiet}${moved} The updates were made with the plain loss.</p>`;
    }
    ['k', 'e'].forEach(i => { $(`#wb-${i}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ the exact optimum for other sizes of the game
  (function tree() {
    const el = $('#w-tree');
    body(el, `<div class="row"><label for="wt-n">numbers n <input id="wt-n" type="range" min="2" max="50" step="1" value="10"><output id="wt-n-out"></output></label>
      <label for="wt-t">turns T <input id="wt-t" type="range" min="1" max="8" step="1" value="4"><output id="wt-t-out"></output></label>
      <label for="wt-g">discount γ <input id="wt-g" type="range" min="0.5" max="1" step="0.05" value="0.9"><output id="wt-g-out"></output></label></div>
      <div class="split"><div class="scroll" id="wt-c"></div><div class="readout" id="wt-out"></div></div>`);
    function solve(n, T, g) {      // V[t][m]: best value with m numbers in a row left at turn t; the place of the interval does not matter
      const V = [], close = m => { let b = 0; for (let k = 0; k < m; k++) { let s = 0; for (let j = 0; j < m; j++) s += 1 - Math.abs(k - j) / (n - 1); b = Math.max(b, s / m); } return b; };
      V[T] = Array.from({ length: n + 1 }, (_, m) => (m ? close(m) : 0));
      for (let t = T - 1; t >= 1; t--) V[t] = Array.from({ length: n + 1 }, (_, m) => { let b = 0; for (let k = 0; k < m; k++) b = Math.max(b, (1 + g * (k * V[t + 1][k] + (m - 1 - k) * V[t + 1][m - 1 - k])) / m); return b; });
      const first = Array.from({ length: n }, (_, k) => { if (T === 1) { let s = 0; for (let j = 0; j < n; j++) s += 1 - Math.abs(k - j) / (n - 1); return s / n; } return (1 + g * (k * V[2][k] + (n - 1 - k) * V[2][n - 1 - k])) / n; });
      return first;
    }
    const fewest = n => { let tot = 0, l = 1, left = n; while (left) { const k = Math.min(left, 2 ** (l - 1)); tot += k * l; left -= k; l++; } return tot / n; };
    function draw() {
      const n = +$('#wt-n', el).value, T = +$('#wt-t', el).value, g = +$('#wt-g', el).value;
      $('#wt-n-out', el).textContent = n; $('#wt-t-out', el).textContent = T; $('#wt-g-out', el).textContent = g.toFixed(2);
      const f = solve(n, T, g), top = Math.max(...f), best = f.map((v, i) => (v > top - 1e-9 ? i + 1 : 0)).filter(Boolean);
      const wd = narrow ? 380 : 580, X = i => 60 + (i + 0.5) * wd / n, Y = v => 300 - 270 * v, bw = Math.max(3, wd / n * 0.7);
      let svg = [0, 0.25, 0.5, 0.75, 1].map(v => `<line x1="55" x2="${wd + 65}" y1="${Y(v)}" y2="${Y(v)}" stroke="#1d2029"/><text x="48" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join('');
      svg += f.map((v, i) => `<rect x="${X(i) - bw / 2}" y="${Y(v)}" width="${bw}" height="${300 - Y(v)}" fill="${v > top - 1e-9 ? K.rew : '#6b7280'}" fill-opacity="0.8"/>`).join('');
      const tick = n <= 12 ? 1 : n <= 25 ? 2 : 5; for (let i = 1; i <= n; i++) if (i === 1 || i % tick === 0) svg += `<text x="${X(i - 1)}" y="318" text-anchor="middle">${i}</text>`;
      svg += `<text x="${60 + wd / 2}" y="342" text-anchor="middle">first guess</text><text transform="translate(14 165) rotate(-90)" text-anchor="middle">best discounted return</text>`;
      $('#wt-c', el).innerHTML = `<svg viewBox="0 0 ${wd + 80} 350" role="img" aria-label="Best return for each first guess">${svg}</svg>`;
      const need = Math.ceil(Math.log2(n + 1) - 1e-9), runs = best.length === 1 ? String(best[0]) : `${best[0]} to ${best[best.length - 1]}`, contiguous = best[best.length - 1] - best[0] + 1 === best.length;
      $('#wt-out', el).innerHTML = `<div class="big">${num(top, 4)} <span style="font-size:0.5em;color:var(--muted)">best return</span></div><dl><dt>Optimal first guesses</dt><dd>${contiguous ? runs : best.join(', ')}</dd><dt>Fewest expected turns, no limit</dt><dd>${num(fewest(n), 3)}</dd><dt>log₂ n</dt><dd>${num(Math.log2(n), 3)}</dd><dt>Turns to be sure of a win</dt><dd>${need}</dd></dl><p>${T >= need ? 'There are enough turns to find every number.' : 'There are too few turns to find every number, so the reward for a close last guess matters.'} ${n < 4 ? 'For so small an n the logarithm is below the exact number.' : n === 4 ? 'At n = 4 the logarithm is exact.' : 'The logarithm is above the exact number.'}</p>`;
    }
    ['n', 't', 'g'].forEach(i => { $(`#wt-${i}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: value against step size, for all variants
  (function tune() {
    const el = $('#w-tune'), COL = { none: K.val, nomask: K.pol, nocentre: K.adv, both: K.bad, shift: '#c9ccd6', stale: K.off, oldsampler: K.act };
    const tag = v => String(+(1000 * v).toFixed(3));
    const cell = f => { const own = D.final[`final:${f}`], n = x => `${num(x[0], 3)} <span style="color:var(--muted)">± ${num(x[1], 3)}</span>`; return `<tr><td style="color:${COL[f]}">${NAMES[f]}</td><td>${1000 * own.lr}</td><td>${n(own.A.J)}</td><td>${n(own.B.J)}</td><td>${num(own.A.found[0] * 100, 0)}, ${num(own.B.found[0] * 100, 0)}</td></tr>`; };
    const ids = Object.keys(NAMES);
    body(el, `<div class="single"><div class="scroll">${chart({ W: narrow ? 520 : 860, H: 380, xlog: true, xr: [D.grid[0], 0.016], yr: [-0.15, 0.9], xticks: D.grid, yticks: [0, 0.2, 0.4, 0.6, 0.8], xfmt: tag, xlabel: 'step size × 1000 (logarithmic scale)', ylabel: 'exact discounted return', hlines: [{ y: D.opt.J, color: '#fff', label: 'best possible 0.823', left: true }, { y: D.base.J, color: '#888' }], series: ids.map(f => ({ pts: D.tuning[f].map(r => [r[0], r[1]]), color: COL[f], points: true })), aria: 'Discounted return against step size for seven variants' })}</div>${legend(ids.map(f => ({ label: NAMES[f], color: COL[f] })))}<p class="legend">Dashed grey: the base model, 0.468. Each point is the mean of the ten tuning runs.</p></div>
      <div class="tablewrap" style="margin-top:14px"><table class="data"><thead><tr><th>variant</th><th>best step × 1000</th><th>return, batch A</th><th>return, batch B</th><th>% won, A and B</th></tr></thead><tbody>${ids.map(cell).join('')}</tbody></table></div>`);
  })();

  // ------------------------------------------------------------------ measured: the log of each fault
  (function curves() {
    const el = $('#w-curves');
    const M = { ret: ['reward per game', -0.2, 1, [0, 0.25, 0.5, 0.75, 1]], 'before.kl2': ['k₂ before the update, inside the loss', 0, null], 'before.kl1': ['k₁ before the update, inside the loss', null, null], 'after.kl2': ['k₂ after the update', 0, null], 'before.ess': ['effective sample before the update, share', 0, 1, [0, 0.25, 0.5, 0.75, 1]], trained: ['tokens trained per action token', 0, 3.5, [0, 1, 2, 3]], entropy: ['entropy per token of the sampler', 0, 1.5, [0, 0.5, 1, 1.5]], turns: ['turns per game', 0, 4, [0, 1, 2, 3, 4]], tokens: ['action tokens per game', 0, 9, [0, 3, 6, 9]] };
    const ids = Object.keys(NAMES).filter(k => k !== 'none');
    body(el, `<div class="row"><label for="wc-f">fault <select id="wc-f">${ids.map(k => `<option value="${k}"${k === 'stale' ? ' selected' : ''}>${NAMES[k]}</option>`).join('')}</select></label>
      <label for="wc-m">quantity in the log <select id="wc-m">${Object.keys(M).map(k => `<option value="${k}"${k === 'before.kl1' ? ' selected' : ''}>${M[k][0]}</option>`).join('')}</select></label></div>
      <div class="single"><div class="scroll" id="wc-c"></div><div id="wc-l"></div><div class="readout" id="wc-out" style="margin-top:12px"></div></div>`);
    const nice = v => { const p = 10 ** Math.floor(Math.log10(v)); return [1, 2, 5, 10].map(m => m * p).find(x => x >= v - 1e-12); };
    function draw() {
      const f = $('#wc-f', el).value, m = $('#wc-m', el).value, [name, lo0, hi0, t0] = M[m];
      const pts = k => D.curves[k][m].map((q, i) => (q[0] === null ? null : [i + 1, q[0], q[1]])).filter(Boolean), A = pts('none'), B = pts(f);
      let lo = lo0, hi = hi0, ticks = t0;
      if (!ticks) {
        const all = A.concat(B).map(q => q[1]), mx = Math.max(...all, 0), mn = lo0 === 0 ? 0 : Math.min(...all, 0), top = nice(Math.max(mx, -mn, 1e-3));
        hi = mx > 1e-6 || mn === 0 ? top : 0; lo = mn < -1e-6 ? -top : 0; if (hi === lo) { hi = 0.001; lo = -0.001; } ticks = [lo, lo / 2, 0, hi / 2, hi].filter((v, i, a) => a.indexOf(v) === i);
      }
      const dec = ticks.reduce((d, v) => Math.max(d, (String(+v.toFixed(6)).split('.')[1] || '').length), 0);
      $('#wc-c', el).innerHTML = chart({ W: narrow ? 520 : 860, H: 340, L: 70, xr: [0, 150], yr: [lo, hi], xticks: [0, 25, 50, 75, 100, 125, 150], yticks: ticks, yfmt: v => num(v, dec), xlabel: 'update', ylabel: name, series: [{ pts: A, color: K.val }, { pts: B, color: K.act }], aria: `${name} for correct code and ${NAMES[f]}` });
      $('#wc-l', el).innerHTML = legend([{ label: 'nothing wrong', color: K.val }, { label: NAMES[f], color: K.act }]);
      const at = (P, i) => { const q = P.find(x => x[0] === i); return q ? (Math.abs(q[1]) < 1e-6 ? '0 up to rounding' : `${num(q[1], Math.abs(q[1]) < 0.1 ? 4 : 2)} ± ${num(q[2], q[2] < 0.01 ? 4 : 2)}`) : 'no value'; };
      const nr = [1, 20, 150].map(i => `<tr><td>${i}</td><td>${at(A, i)}</td><td>${at(B, i)}</td></tr>`).join('');
      $('#wc-out', el).innerHTML = `<div class="tablewrap"><table class="data"><thead><tr><th>update</th><th>nothing wrong</th><th>${NAMES[f]}</th></tr></thead><tbody>${nr}</tbody></table></div><p>Mean of 20 runs with standard error, same seeds and step size 0.004.${m === 'before.kl1' || m === 'before.kl2' ? ' Green lies at 0 all the way: the learner equals the sampler.' : ''}${f === 'oldsampler' && ['ret', 'entropy', 'turns', 'tokens'].includes(m) ? ' With this fault all games are played by the base model, so the orange curve says nothing about the learner.' : ''}</p>`;
    }
    ['f', 'm'].forEach(i => { $(`#wc-${i}`, el).onchange = draw; });
    draw();
  })();
})();
