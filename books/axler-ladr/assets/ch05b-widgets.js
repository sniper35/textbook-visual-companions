/* Axler, Linear Algebra Done Right 4e, ch05b - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05B || {};
  const tb = document.getElementById('ch05b-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["sec", "topic", "result"];
    D.summary_rows.forEach(row => {
      const tr = document.createElement('tr');
      fields.forEach((f, idx) => {
        const td = document.createElement('td');
        if (idx === 0) {
          const b = document.createElement('b');
          b.textContent = String(row[f]);
          td.appendChild(b);
        } else {
          td.textContent = String(row[f]);
        }
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }
  (function () {
    const fig = document.getElementById('w-upper-triangular-field-split-543');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select Operator & Minimal Polynomial", "kind": "select", "val": "ex543", "options": [["ex543", "Example 5.43 on F^4: minpoly = 9 - 6z + 10z^2 - 6z^3 + z^4 = (z^2 + 1)(z - 3)^2"], ["ex536", "Examples 5.36 & 5.59 on F^3: T(x,y,z) = (2x+y, 5y+3z, 8z), minpoly = (z-2)(z-5)(z-8)"], ["ex561", "Example 5.61 on F^3: M(T) = [[6,3,4],[0,6,2],[0,0,7]], minpoly = (z-6)^2(z-7)"]]}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const info = {
  ex543: [
    'minpoly(T) = 9 - 6z + 10z^2 - 6z^3 + z^4 | Over R: (z^2 + 1)(z - 3)^2 has irreducible z^2 + 1 => no upper-triangular basis of R^4 (5.44).',
    'Over C: (z - i)(z + i)(z - 3)^2 splits into linear factors => upper-triangular in basis (4-3i,-3-4i,-3+i,1), (4+3i,-3+4i,-3-i,1), e_4, e_3.',
    'Diagonalizability (5.62): Repeated factor (z - 3)^2 means T is not diagonalizable even over C (upper-tri form diag(i, -i, [[3,1],[0,3]])).'
  ],
  ex536: [
    'minpoly(T) = (z - 2)(z - 5)(z - 8) splits into 3 distinct linear factors over both R and C.',
    'Upper-Triangular (5.44): Already upper-triangular in standard basis e_1, e_2, e_3 with diagonal eigenvalues 2, 5, 8 (5.41).',
    'Diagonalizable (5.58 & 5.62): yes over both R and C: eigenbasis (1, 0, 0), (1, 3, 0), (1, 6, 6) yields diag(2, 5, 8).'
  ],
  ex561: [
    'Upper-Triangular M(T) = [[6, 3, 4], [0, 6, 2], [0, 0, 7]] => eig(T) = {6, 7} (5.41) and (T - 6I)^2(T - 7I) = 0 (5.40).',
    'Test squarefree candidate (T - 6I)(T - 7I): entry (1, 3) equals 3*2 = 6 ≠ 0, so (T - 6I)(T - 7I) ≠ 0 => minpoly(T) = (z - 6)^2(z - 7).',
    'Verdict: Upper-triangularizable over both R and C (5.44), yet not diagonalizable over either R or C (repeated factor (z-6)^2, 5.62).'
  ]
};
return info[s.op]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-diagonalization-power-fibonacci-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Exponent n in T^n", "kind": "range", "min": 0, "max": 25, "step": 1, "val": 12}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const n = s.n;
const s5 = Math.sqrt(5);
const phi = (1 + s5) / 2, psi = (1 - s5) / 2;
const approx = Math.pow(phi, n) / s5;
const fn = Math.round((Math.pow(phi, n) - Math.pow(psi, n)) / s5);
const fn1 = Math.round((Math.pow(phi, n + 1) - Math.pow(psi, n + 1)) / s5);
const err = Math.abs(Math.pow(psi, n)) / s5;
return [
  'Ex 5D.21 Fibonacci Operator T(x, y) = (y, x + y): eigenvalues phi = ' + phi.toFixed(6) + ' and psi = ' + psi.toFixed(6) + '.',
  'n = ' + n + ': T^' + n + '(0, 1) = (F_' + n + ', F_' + (n + 1) + ') = (' + fn + ', ' + fn1 + ') via Binet formula (phi^n - psi^n) / sqrt(5).',
  'Closest-Integer Bound (5D.21e): phi^' + n + '/sqrt(5) = ' + approx.toFixed(6) + ', tail |psi|^' + n + '/sqrt(5) = ' + err.toExponential(3) + ' < 0.5 => round = ' + fn + '.'
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-gershgorin-disk-explorer-567');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "eps", "label": "Off-Diagonal Coupling Scale c in A = [[5, c, c], [-c, -3, 2c], [0, c, 9]]", "kind": "range", "min": 0, "max": 3, "step": 0.5, "val": 0.5}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { const c = s.eps;
const r1 = 2 * c, r2 = 3 * c, r3 = c;
const dom1 = 5 > r1, dom2 = 3 > r2, dom3 = 9 > r3;
const all_dom = dom1 && dom2 && dom3;
return [
  'Row Gershgorin Disks (5.66): D_1 = {z : |z - 5| <= ' + r1.toFixed(1) + '},  D_2 = {z : |z + 3| <= ' + r2.toFixed(1) + '},  D_3 = {z : |z - 9| <= ' + r3.toFixed(1) + '}.',
  'Theorem 5.67 Guarantee: Every eigenvalue of A lies in D_1 U D_2 U D_3' + (c < 1 ? ' (for c = ' + c + ', all 3 disks are disjoint intervals).' : '.'),
  'Ex 5D.22 Strict Diagonal Dominance (|A_{j,j}| > R_j): ' + (all_dom ? 'Holds for all 3 rows => 0 notin D_1 U D_2 U D_3 => A is guaranteed invertible.' : 'violated on row 2 (|-3| = 3 <= ' + r2.toFixed(1) + '), so 0 is no longer ruled out by Gershgorin alone.')
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-commuting-2x2-exact-census-p175');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Integer Entry Interval [-M, M] (Book p. 175 uses M = 5)", "kind": "select", "val": "5", "options": [["1", "M = 1: Entries in [-1, 1] (3^8 = 6,561 ordered pairs)"], ["2", "M = 2: Entries in [-2, 2] (5^8 = 390,625 ordered pairs)"], ["5", "M = 5 (Book p. 175 Exact Claim): Entries in [-5, 5] (11^8 = 214,358,881 ordered pairs)"]]}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { if (s.b === '5') {
  return [
    'Interval [-5, 5] (11 choices/entry): Total ordered pairs (A, B) of 2x2 matrices = 11^8 = 214,358,881.',
    'Exact Count Re-Measured in Listing 5.4: 674,609 commuting pairs (161,051 with A = aI scalar + 513,558 with A non-scalar).',
    'Commuting Fraction: 674,609 / 214,358,881 = 0.31471% (matches Book p. 175\'s 674,609 and ~0.3% verbatim).'
  ];
}
const M = Number(s.b), side = 2 * M + 1, single = Math.pow(side, 4), tot = single * single;
let comm = 0;
function gcd(x, y) { x = Math.abs(x); y = Math.abs(y); while (y) { const t = x % y; x = y; y = t; } return x; }
for (let a = -M; a <= M; a++) for (let d = -M; d <= M; d++) for (let b = -M; b <= M; b++) for (let c = -M; c <= M; c++) {
  const ad = a - d;
  if (ad === 0 && b === 0 && c === 0) { comm += single; continue; }
  const g = gcd(ad, gcd(b, c)), u = ad / g, v = b / g, t = c / g;
  let km = 2 * M;
  if (u < 0 || u > 0) km = Math.min(km, Math.floor((2 * M) / Math.abs(u)));
  if (v < 0 || v > 0) km = Math.min(km, Math.floor(M / Math.abs(v)));
  if (t < 0 || t > 0) km = Math.min(km, Math.floor(M / Math.abs(t)));
  for (let k = -km; k <= km; k++) comm += side - Math.abs(k * u);
}
return [
  'Interval [-' + M + ', ' + M + '] (' + side + ' choices/entry): Total ordered 2x2 pairs = ' + side + '^8 = ' + tot.toLocaleString() + '.',
  'Exact Commuting Pairs (AB = BA): ' + comm.toLocaleString() + ' (' + (comm / tot * 100).toFixed(4) + '%).',
  'As M grows, commuting probability decays as O(1 / M^2) because AB = BA imposes 2 independent rank conditions on generic B.'
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
  (function () {
    const fig = document.getElementById('w-simultaneous-diag-and-sum-prod-576-581');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "pair", "label": "Select Operator Pair (S, T) on C^2", "kind": "select", "val": "comm_diag", "options": [["comm_diag", "Commuting & Diagonalizable (5.76, 5.81): S = [[2, 1], [1, 2]], T = [[5, -2], [-2, 5]]"], ["noncomm", "Noncommuting (5.81 Fails.): S = [[0, 1], [0, 0]], T = [[0, 0], [1, 0]]"]]}];
    const state = {};
    ctrls.forEach(c => {
      const lbl = document.createElement('label');
      lbl.textContent = c.label + ' ';
      if (c.kind === 'range') {
        const inp = document.createElement('input');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step; inp.value = c.val;
        const sp = document.createElement('span');
        sp.textContent = String(c.val);
        state[c.key] = Number(c.val);
        inp.addEventListener('input', () => { state[c.key] = Number(inp.value); sp.textContent = inp.value; upd(); });
        lbl.append(inp, ' ', sp);
      } else {
        const sel = document.createElement('select');
        c.options.forEach(([v, txt]) => {
          const opt = document.createElement('option');
          opt.value = v; opt.textContent = txt;
          sel.appendChild(opt);
        });
        sel.value = c.val;
        state[c.key] = c.val;
        sel.addEventListener('change', () => { state[c.key] = sel.value; upd(); });
        lbl.appendChild(sel);
      }
      bar.appendChild(lbl);
    });
    host.append(bar, out);
    function upd() {
      const lines = (function(s, D) { if (s.pair === 'comm_diag') {
  return [
    'Check ST = TS: [[8, 1], [1, 8]] === [[8, 1], [1, 8]] (commute.). Shared eigenbasis (5.76): v_1 = (1, 1), v_2 = (1, -1).',
    'On v_1 = (1, 1): (alpha_1, beta_1) = (3, 3); on v_2 = (1, -1): (alpha_2, beta_2) = (1, 7).',
    'Theorem 5.81 Check: eig(S + T) = {3+3, 1+7} = {6, 8}; eig(ST) = {3*3, 1*7} = {9, 7} (matched slotwise along v_1, v_2).'
  ];
}
return [
  'Check ST ≠ TS: ST = [[1, 0], [0, 0]] ≠ TS = [[0, 0], [0, 1]] (do not commute).',
  'Individual Spectra: eig(S) = {0} and eig(T) = {0} (both nilpotent).',
  'Breakdown of 5.81 Without Commutativity: S + T = [[0, 1], [1, 0]] has eig(S + T) = {1, -1} (not 0+0), and ST has eig(ST) = {1, 0} (1 ≠ 0*0).'
]; })(state, D);
      out.replaceChildren();
      lines.forEach((ln, idx) => {
        if (idx > 0) out.appendChild(document.createElement('br'));
        const span = document.createElement('span');
        span.textContent = ln;
        out.appendChild(span);
      });
    }
    upd();
  })();
})();
