/* Murphy RL overview, Chapter 5, Sections 5.1 and 5.2: interactive figures. Measured curves come from ch05a-data.js. */
(function () {
  'use strict';
  const { chart } = Companion;
  const D = window.CH05A, K = RLFig.K;
  const $ = (sel, el = document) => el.querySelector(sel);
  const body = (el, html) => { const d = document.createElement('div'); d.innerHTML = html; el.appendChild(d); };
  const legend = items => `<p class="legend">${items.map(i => `<span style="color:${i.color}"><i></i>${i.label}</span>`).join('')}</p>`;
  const narrow = document.documentElement.clientWidth < 700;
  const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace('-', '−');

  // ------------------------------------------------------------------ any pair of policies in five games
  (function pair() {
    const el = $('#w-pair');
    const G = {
      chicken: ['Chicken', ['Stay', 'Leave'], ['Stay', 'Leave'], [[0, 7], [2, 6]], [[0, 2], [7, 6]]],
      sexes: ['Battle of the sexes', ['Opera', 'Football'], ['Opera', 'Football'], [[2, 0], [0, 1]], [[1, 0], [0, 2]]],
      dilemma: ['Prisoner’s dilemma', ['Cooperate', 'Defect'], ['Cooperate', 'Defect'], [[-1, -5], [0, -3]], [[-1, 0], [-5, -3]]],
      epsilon: ['Equation (5.24)', ['A', 'B'], ['C', 'D'], [[100, 0], [1, 1]], [[100, 0], [2, 1]]],
      pennies: ['Matching pennies', ['Heads', 'Tails'], ['Heads', 'Tails'], [[1, -1], [-1, 1]], [[-1, 1], [1, -1]]],
    };
    body(el, `<div class="row">
        <label for="wp-g">game <select id="wp-g">${Object.keys(G).map(k => `<option value="${k}">${G[k][0]}</option>`).join('')}</select></label>
        <label for="wp-p"><span id="wp-pn"></span> <input id="wp-p" type="range" min="0" max="60" step="1" value="30"><output id="wp-p-out"></output></label>
        <label for="wp-q"><span id="wp-qn"></span> <input id="wp-q" type="range" min="0" max="60" step="1" value="30"><output id="wp-q-out"></output></label>
      </div><div class="split"><div class="scroll" id="wp-map"></div><div class="readout" id="wp-out"></div></div>`);
    const evalAt = (A, B, p, q) => {
      const a = A.map(r => r[0] * q + r[1] * (1 - q)), b = [0, 1].map(j => B[0][j] * p + B[1][j] * (1 - p));
      const u1 = p * a[0] + (1 - p) * a[1], u2 = q * b[0] + (1 - q) * b[1];
      return { a, b, u1, u2, d1: Math.max(...a) - u1, d2: Math.max(...b) - u2 };
    };
    function draw() {
      const [, R, Q, A, B] = G[$('#wp-g', el).value], p = +$('#wp-p', el).value / 60, q = +$('#wp-q', el).value / 60;
      $('#wp-pn', el).textContent = `player 1: P(${R[0]})`; $('#wp-qn', el).textContent = `player 2: P(${Q[0]})`;
      $('#wp-p-out', el).textContent = p.toFixed(2); $('#wp-q-out', el).textContent = q.toFixed(2);
      const n = 30, c = 11, x0 = 50, y0 = 12; let top = 0; const cells = [];
      for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) { const r = evalAt(A, B, i / n, j / n), v = r.d1 + r.d2; top = Math.max(top, v); cells.push([i, j, v]); }
      let svg = cells.map(([i, j, v]) => `<rect x="${x0 + i * c}" y="${y0 + (n - j) * c}" width="${c}" height="${c}" fill="${K.adv}" fill-opacity="${(0.85 * Math.sqrt(v / top)).toFixed(3)}"/>`).join('');
      const S = (n + 1) * c;
      svg += `<rect x="${x0}" y="${y0}" width="${S}" height="${S}" fill="none" stroke="#666"/><circle cx="${x0 + c / 2 + p * n * c}" cy="${y0 + c / 2 + (1 - q) * n * c}" r="7" fill="#fff" stroke="#000"/>`;
      [0, 1].forEach(v => { svg += `<text x="${x0 + c / 2 + v * n * c}" y="${y0 + S + 18}" text-anchor="middle">${v}</text><text x="${x0 - 10}" y="${y0 + c / 2 + (1 - v) * n * c + 5}" text-anchor="end">${v}</text>`; });
      svg += `<text x="${x0 + S / 2}" y="${y0 + S + 20}" text-anchor="middle">P(${R[0]}), player 1</text><text transform="translate(18 ${y0 + S / 2}) rotate(-90)" text-anchor="middle">P(${Q[0]}), player 2</text>`;
      $('#wp-map', el).innerHTML = `<svg viewBox="0 0 410 385" role="img" aria-label="NashConv over all pairs of policies">${svg}</svg>`;
      const r = evalAt(A, B, p, q), nc = r.d1 + r.d2, eps = Math.max(r.d1, r.d2);
      const text = eps < 1e-9 ? 'No player can gain alone: a Nash equilibrium.' : `Not a Nash equilibrium. The largest gain is ${num(eps, eps < 0.01 ? 4 : 2)}, and an ε-equilibrium has to allow for that much. ${r.d1 < 1e-9 ? 'Only player 2 can gain.' : r.d2 < 1e-9 ? 'Only player 1 can gain.' : 'Both can gain.'}`;
      const row = (name, v, u, d) => `<dt>${name}: values of the two actions</dt><dd>${num(v[0])}, ${num(v[1])}</dd><dt>${name}: return, gain</dt><dd>${num(u)}, ${num(d)}</dd>`;
      $('#wp-out', el).innerHTML = `<div class="big">${num(nc)} <span style="font-size:0.5em;color:var(--muted)">NashConv</span></div><dl>${row('Player 1', r.a, r.u1, r.d1)}${row('Player 2', r.b, r.u2, r.d2)}</dl><p>${text} In the map dark means a small NashConv. The shade follows its square root.</p>`;
    }
    ['p', 'q'].forEach(k => { $(`#wp-${k}`, el).oninput = draw; }); $('#wp-g', el).onchange = draw;
    draw();
  })();

  // ------------------------------------------------------------------ your own referee for Chicken
  (function referee() {
    const el = $('#w-referee'), N = ['stay, stay', 'stay, leave', 'leave, stay', 'leave, leave'], A = [0, 7, 2, 6], B = [0, 2, 7, 6], start = [0, 3, 3, 3];
    body(el, `<div class="row">${N.map((n, i) => `<label for="wr-${i}">${n} <input id="wr-${i}" type="range" min="0" max="12" step="1" value="${start[i]}"><output id="wr-${i}-out"></output></label>`).join('')}</div>
      <div class="split"><div class="scroll" id="wr-map"></div><div class="readout" id="wr-out"></div></div>`);
    function draw() {
      const w = N.map((_, i) => +$(`#wr-${i}`, el).value), z = w.reduce((a, b) => a + b, 0);
      N.forEach((_, i) => { $(`#wr-${i}-out`, el).textContent = z ? (w[i] / z).toFixed(2) : '0'; });
      if (!z) { $('#wr-map', el).innerHTML = ''; $('#wr-out', el).innerHTML = '<p>All four weights are 0. Give at least one cell some weight.</p>'; return; }
      const [ss, sl, ls, ll] = w.map(v => v / z), u1 = ss * A[0] + sl * A[1] + ls * A[2] + ll * A[3], u2 = ss * B[0] + sl * B[1] + ls * B[2] + ll * B[3];
      // told S: other stays with ss, leaves with sl; told L: ls and ll. Value of an action given what was told (player 2 by symmetry)
      const val = (a, b) => (a + b > 0 ? [7 * b / (a + b), (2 * a + 6 * b) / (a + b)] : null);   // [stay, leave]
      const cases = [['Player 1 told “stay”', val(ss, sl), 0], ['Player 1 told “leave”', val(ls, ll), 1], ['Player 2 told “stay”', val(ss, ls), 0], ['Player 2 told “leave”', val(sl, ll), 1]];
      let ok = true;
      const rows = cases.map(([n, v, a]) => {
        if (!v) return `<dt>${n}</dt><dd>never happens</dd>`;
        const g = v[1 - a] - v[a]; if (g > 1e-9) ok = false;
        return `<dt>${n}: obey, disobey</dt><dd style="color:${g > 1e-9 ? K.bad : 'inherit'}">${num(v[a])}, ${num(v[1 - a])}</dd>`;
      }).join('');
      const X = v => 46 + 42 * v, Y = v => 356 - 42 * v;
      let svg = '';
      [0, 2, 4, 6, 8].forEach(v => { svg += `<line x1="${X(v)}" x2="${X(v)}" y1="${Y(8)}" y2="${Y(0)}" stroke="#2a2f3a"/><line x1="${X(0)}" x2="${X(8)}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2a2f3a"/><text x="${X(v)}" y="${Y(0) + 18}" text-anchor="middle">${v}</text><text x="${X(0) - 8}" y="${Y(v) + 5}" text-anchor="end">${v}</text>`; });
      svg += `<polygon points="${D.ceChicken.map(([a, b]) => `${X(a)},${Y(b)}`).join(' ')}" fill="${K.state}" fill-opacity="0.2" stroke="${K.state}"/>`;
      [[7, 2], [2, 7], [14 / 3, 14 / 3]].forEach(([a, b]) => { svg += `<circle cx="${X(a)}" cy="${Y(b)}" r="7" fill="none" stroke="${K.hi}" stroke-width="2.4"/>`; });
      svg += `<circle cx="${X(u1)}" cy="${Y(u2)}" r="6" fill="${ok ? '#fff' : K.bad}"/><text x="${X(4)}" y="394" text-anchor="middle">return of player 1</text><text transform="translate(14 ${Y(4)}) rotate(-90)" text-anchor="middle">return of player 2</text>`;
      $('#wr-map', el).innerHTML = `<svg viewBox="0 0 400 400" role="img" aria-label="Returns of the referee and the set of correlated equilibria">${svg}</svg>`;
      const inside = (() => { const c = D.ceChicken, s = c.map((a, i) => { const b = c[(i + 1) % c.length]; return (b[0] - a[0]) * (u2 - a[1]) - (b[1] - a[1]) * (u1 - a[0]); }); return s.every(v => v <= 1e-6) || s.every(v => v >= -1e-6); })();
      $('#wr-out', el).innerHTML = `<div class="big" style="color:${ok ? '#fff' : K.bad}">${ok ? 'obeyed' : 'not obeyed'}</div><dl><dt>Returns if both obey</dt><dd>${num(u1)}, ${num(u2)}</dd>${rows}</dl><p>${ok ? 'A correlated equilibrium.' : inside ? 'Not a correlated equilibrium. The point lies in the blue region: another referee gives the same returns and is obeyed.' : 'Not a correlated equilibrium, and no other referee could reach these returns and be obeyed.'}</p>`;
    }
    N.forEach((_, i) => { $(`#wr-${i}`, el).oninput = draw; });
    draw();
  })();

  // ------------------------------------------------------------------ measured: average against current policies
  (function regret() {
    const el = $('#w-regret');
    body(el, `<div class="row"><label for="wg-m">rule <select id="wg-m"><option value="rm">regret matching, expected rewards</option><option value="hedge">exponential weights, rate 0.1</option><option value="sampled">regret matching, sampled actions</option></select></label></div>
      <div class="split"><div class="scroll" id="wg-chart"></div><div class="readout" id="wg-out"></div></div>${legend([{ label: 'average policies', color: '#fff' }, { label: 'policies of the current round', color: K.pol }])}`);
    const base = { W: narrow ? 440 : 660, H: 350, L: 62, yr: [-2, 1], yticks: [-2, -1, 0], yfmt: v => ({ '-2': '0.01', '-1': '0.1', 0: '1' }[v]), xr: [0, 4], xticks: [0, 1, 2, 3, 4], xfmt: v => String(10 ** v), xlabel: 'round (logarithmic scale)', ylabel: 'NashConv (logarithmic scale)', aria: 'NashConv of average and current policies' };
    const lg = Math.log10;
    function draw() {
      const m = $('#wg-m', el).value; let series, text;
      if (m !== 'sampled') {
        const R = D[m], n = R.marks.length - 1;
        series = [['last', K.pol], ['avg', '#fff']].map(([k, c]) => ({ pts: R.marks.map((t, i) => [lg(t), lg(R[k][i])]), color: c }));
        text = `<div class="big">${R.avg[n].toFixed(3)} <span style="font-size:0.5em;color:var(--muted)">average policies, round ${R.marks[n].toLocaleString('en-US')}</span></div><dl><dt>Policies of that round</dt><dd>${R.last[n].toFixed(2)}</dd></dl><p>${m === 'rm' ? 'One deterministic run. After round 1,000 the current policy of each player is at a corner in about half of the rounds and on its way between corners in the others.' : 'One deterministic run, started close to the equilibrium. The rate is constant. The average came close and then stopped improving. The current policies drifted outwards.'}</p>`;
      } else {
        series = [];
        ['0', '1'].forEach(b => { const s = D.sampled[b], T = [100, 1000, 10000]; [[2, 3, K.pol], [0, 1, '#fff']].forEach(([i, e, c]) => { series.push({ pts: T.map(t => [lg(t), lg(s[t][i])]), color: c, points: true, dash: b === '1' ? '6 5' : '' }); T.forEach(t => series.push({ pts: [[lg(t), lg(s[t][i] - s[t][e])], [lg(t), lg(s[t][i] + s[t][e])]], color: c, width: 1.4 })); }); });
        const f = (b, i) => `${D.sampled[b]['10000'][i].toFixed(3)} ± ${D.sampled[b]['10000'][i + 1].toFixed(3)}`;
        text = `<dl><dt>Average policies, round 10,000</dt><dd>${f('0', 0)}<br>${f('1', 0)}</dd><dt>Policies of that round</dt><dd>${f('0', 2)}<br>${f('1', 2)}</dd></dl><p>Both players see only the actions that were drawn, and know the matrix. Two batches of 40 seeds, solid and dashed, mean ± standard error, read after 100, 1,000 and 10,000 rounds.</p>`;
      }
      $('#wg-chart', el).innerHTML = chart(Object.assign({}, base, { series }));
      $('#wg-out', el).innerHTML = text;
    }
    $('#wg-m', el).onchange = draw;
    draw();
  })();

  // ------------------------------------------------------------------ Shapley values of any three-player team
  (function team() {
    const el = $('#w-team'), S = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC'], start = [6, 3, 0, 6, 12, 9, 12];
    body(el, `<div class="row">${S.map((n, i) => `<label for="wt-${n}">v(${n}) <input id="wt-${n}" type="range" min="0" max="20" step="1" value="${start[i]}"><output id="wt-${n}-out"></output></label>`).join('')}</div><div class="split"><div class="scroll" id="wt-chart"></div><div class="readout" id="wt-out"></div></div>`);
    const P = ['ABC', 'ACB', 'BAC', 'BCA', 'CAB', 'CBA'];
    function draw() {
      const v = { '': 0 }; S.forEach(n => { v[n] = +$(`#wt-${n}`, el).value; $(`#wt-${n}-out`, el).textContent = v[n]; });
      const phi = { A: 0, B: 0, C: 0 };
      P.forEach(o => { let t = ''; [...o].forEach(i => { const u = [...t + i].sort().join(''); phi[i] += (v[u] - v[t]) / 6; t = u; }); });
      const loo = { A: v.ABC - v.BC, B: v.ABC - v.AC, C: v.ABC - v.AB }, all = [...Object.values(phi), ...Object.values(loo), 0], hi = Math.max(...all, 1), lo = Math.min(...all, 0), X = u => 60 + (u - lo) / (hi - lo) * 280;
      let svg = '';
      ['A', 'B', 'C'].forEach((i, k) => { const y = 20 + 92 * k; svg += `<text x="22" y="${y + 38}" text-anchor="middle" style="font-size:18px;fill:${K.act}">${i}</text>`;
        [[phi[i], K.val, 0], [loo[i], K.bad, 32]].forEach(([u, c, dy]) => { svg += `<rect x="${Math.min(X(0), X(u)).toFixed(1)}" y="${y + dy}" width="${Math.abs(X(u) - X(0)).toFixed(1)}" height="24" fill="${c}" fill-opacity="0.75"/><text x="${Math.max(X(0), X(u)) + 8}" y="${y + dy + 18}" style="font-size:15px;fill:${c}">${num(u)}</text>`; }); });
      svg += `<line x1="${X(0)}" x2="${X(0)}" y1="12" y2="272" stroke="#888"/>`;
      $('#wt-chart', el).innerHTML = `<svg viewBox="0 0 410 284" role="img" aria-label="Shapley values and leave-one-out credits">${svg}</svg>`;
      const sl = loo.A + loo.B + loo.C;
      $('#wt-out', el).innerHTML = `<dl><dt style="color:${K.val}">Shapley values, sum</dt><dd>${num(phi.A + phi.B + phi.C)}</dd><dt style="color:${K.bad}">Leave one out, sum</dt><dd>${num(sl)}</dd><dt>v(ABC)</dt><dd>${v.ABC}</dd></dl><p>The Shapley values always add up to v(ABC). Leaving one out ${sl === v.ABC ? 'does so here as well.' : sl < v.ABC ? 'gives away less here.' : 'gives away more here.'}${Math.min(...Object.values(phi)) < -1e-9 ? ' A negative credit: that player lowers the value on average.' : ''}</p>`;
    }
    S.forEach(n => { $(`#wt-${n}`, el).oninput = draw; });
    draw();
  })();
})();
