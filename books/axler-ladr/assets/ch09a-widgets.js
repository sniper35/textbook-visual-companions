/* Axler, Linear Algebra Done Right 4e, ch09a - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09A || {};
  const tb = document.getElementById('ch09a-summary-tbody');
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
    const fig = document.getElementById('w-congruence-vs-similarity-explorer-907-908');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Basis-Change Experiment", "kind": "select", "val": "ex908", "options": [["ex908", "Book Example 9.8 on P_2(R): beta(p, q) = p(2) q'(3) (A = C^t B C vs C^{-1} B C)"], ["scale2", "Non-Orthogonal Scaling C = diag(3, 1) on Symmetric B = [[2, 1], [1, 2]] (Preserves Symmetry, Scales Diagonal)"]]}];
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
      const lines = (function(s, D) { if (s.mode === 'ex908') {
  return [
    'Book Ex 9.8 on P_2(R): B = M(beta, (1,x,x^2)) = [[0,1,6],[0,2,12],[0,4,24]],  C = M(I, (1,x-2,(x-3)^2), (1,x,x^2)) = [[1,-2,9],[0,1,-6],[0,0,1]].',
    'Theorem 9.7 Congruence C^t B C = [[0, 1, 0], [0, 0, 0], [0, 1, 0]] === A = M(beta, (1, x-2, (x-3)^2)) (residual 0.00e+0).',
    'Contrast Operator Similarity C^{-1} B C = [[0, -29, 174], [0, -22, 132], [0, 4, -24]] ≠ A (using C^{-1} instead of C^t gives the wrong matrix).'
  ];
}
return [
  'Symmetric Form B = [[2, 1], [1, 2]] under Non-Orthogonal Basis Change C = [[3, 0], [0, 1]] (C^t = C ≠ C^{-1}):',
  'Congruence A = C^t B C = [[18, 3], [3, 2]] remains symmetric (Theorem 9.12b: symmetry is invariant in all bases), while trace/eigs change.',
  'Under Non-Symmetric Shear C = [[1, 2], [0, 1]], C^{-1} B C = [[-0, -1], [1, 4]]? Check [[1,-2],[0,1]][[2,1],[1,2]][[1,2],[0,1]] = [[0,-3],[1,4]] loses symmetry, whereas C^t B C = [[2,5],[5,14]] stays symmetric.'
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
    const fig = document.getElementById('w-quadratic-polarization-and-axes-919-923');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c12", "label": "Upper-Right Entry beta_{1,2} in M(beta) = [[3, beta_{1,2}], [beta_{2,1}, 3]]", "kind": "range", "min": -6, "max": 6, "step": 2, "val": -6}, {"key": "c21", "label": "Lower-Left Entry beta_{2,1} in M(beta)", "kind": "range", "min": -6, "max": 6, "step": 2, "val": 2}];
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
      const lines = (function(s, D) { // M(beta) = [[3, c12], [c21, 3]] => q(x1, x2) = 3 x1^2 + (c12 + c21) x1 x2 + 3 x2^2
// Unique symmetric M(rho) = [[3, s], [s, 3]] where s = (c12 + c21)/2; alternating M(alpha) = [[0, a], [-a, 0]], a = (c12 - c21)/2
const symOff = 0.5 * (s.c12 + s.c21);
const altOff = 0.5 * (s.c12 - s.c21);
const lam1 = 3 + symOff, lam2 = 3 - symOff;
return [
  'Input M(beta) = [[3, ' + s.c12 + '], [' + s.c21 + ', 3]]  =>  9.17 Split: M(rho) = [[3, ' + symOff + '], [' + symOff + ', 3]] (sym) + M(alpha) = [[0, ' + altOff + '], [' + (-altOff) + ', 0]] (alt, q_alpha === 0).',
  'Quadratic Form (9.18, 9.21): q(x_1, x_2) = 3 x_1^2 + (' + (s.c12 + s.c21) + ') x_1 x_2 + 3 x_2^2 = q_rho(x_1, x_2) (depends only on symmetric average ' + symOff + ').',
  'Theorem 9.23(b) Real ONB e_1 = (1,1)/rt2, e_2 = (1,-1)/rt2: q(y_1 e_1 + y_2 e_2) = ' + lam1 + ' y_1^2 + (' + lam2 + ') y_2^2 (zero cross terms).'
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
    const fig = document.getElementById('w-sym-alt-dimension-and-decomposition-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Ambient Dimension n = dim V (1 <= n <= 6)", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 4}, {"key": "m", "label": "Multilinear Slot Count m in V^{(m)} and V^{(m)}_{alt} (1 <= m <= 7)", "kind": "range", "min": 1, "max": 7, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const n = s.n, m = s.m;
const sym2 = n * (n + 1) / 2, alt2 = n * (n - 1) / 2;
const powNM = Math.pow(n, m);
function comb(a, b) {
  if (b < 0 || b > a) return 0;
  let r = 1;
  for (let i = 1; i <= b; i++) r = r * (a - i + 1) / i;
  return Math.round(r);
}
const altM = comb(n, m);
const tag = (m > n ? '0 (Theorem 9.29: m > dim V forces every m-tuple dependent)' : (m === n ? '1 (Theorem 9.37: 1D top alternating line -> defines det T)' : altM + ' = C(' + n + ', ' + m + ')'));
return [
  'Bilinear Split (9.5, 9.17 & Ex 9A.8) at n = ' + n + ': dim V^{(2)} = ' + (n*n) + ' = dim V^{(2)}_{sym} (' + sym2 + ') + dim V^{(2)}_{alt} (' + alt2 + ').',
  'm-Linear Space (Ex 9B.1) at (n = ' + n + ', m = ' + m + '): dim V^{(' + m + ')} = n^m = ' + powNM.toLocaleString() + '.',
  'Alternating m-Linear Space V^{(' + m + ')}_{alt}: dim = ' + tag + '.'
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
    const fig = document.getElementById('w-permutation-inversion-and-swap-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "perm", "label": "Select Permutation (j_1, .., j_m) in perm m", "kind": "select", "val": "p23451", "options": [["p1234", "Identity (1, 2, 3, 4) in perm 4 (Book Ex 9.33 Bullet 1)"], ["p2134", "Single Swap (2, 1, 3, 4) in perm 4 (Book Ex 9.33 Bullet 2)"], ["p2341", "4-Cycle (2, 3, 4, 1) in perm 4 (Book Ex 9.33 Bullet 3, m = 4)"], ["p23451", "5-Cycle (2, 3, 4, 5, 1) in perm 5 (Book Ex 9.31 & 9.33 Bullet 3, m = 5)"], ["p4321", "Full Reversal (4, 3, 2, 1) in perm 4 (All 6 Pairs Inverted)"]]}];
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
      const lines = (function(s, D) { const lists = {
  p1234: [1, 2, 3, 4],
  p2134: [2, 1, 3, 4],
  p2341: [2, 3, 4, 1],
  p23451: [2, 3, 4, 5, 1],
  p4321: [4, 3, 2, 1]
};
const p = lists[s.perm];
const m = p.length;
const invs = [];
for (let k = 1; k <= m; k++) {
  for (let l = k + 1; l <= m; l++) {
    if (p.indexOf(k) > p.indexOf(l)) invs.push('(' + k + ',' + l + ')');
  }
}
const N = invs.length;
const sgn = (N % 2 === 0 ? '+1' : '-1');
// Swap first and last entry to verify 9.34:
const ps = p.slice();
const tmp = ps[0]; ps[0] = ps[m - 1]; ps[m - 1] = tmp;
let Ns = 0;
for (let k = 1; k <= m; k++) for (let l = k + 1; l <= m; l++) if (ps.indexOf(k) > ps.indexOf(l)) Ns++;
const sgns = (Ns % 2 === 0 ? '+1' : '-1');
return [
  'Permutation (' + p.join(', ') + ') in perm ' + m + ': Inverted pairs (k < l with k after l) = ' + (N === 0 ? 'none' : invs.join(', ')) + '  =>  N = ' + N + ', sign = (-1)^' + N + ' = ' + sgn + '.',
  'Prop 9.34 Swap Check (swap slot 1 & slot ' + m + ' -> (' + ps.join(', ') + ')): new inversion count N\' = ' + Ns + ' (delta N = ' + (Ns - N) + ', odd) => sign flips to ' + sgns + '.',
  'Thm 9.35 Action on alpha in V^{(' + m + ')}_{alt}: alpha(v_' + p.join(', v_') + ') = (' + sgn + ') alpha(v_1, .., v_' + m + ').'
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
    const fig = document.getElementById('w-3d-alternating-form-and-dependence-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c3", "label": "Third Vector Offset delta in v_3 = 2 v_1 - v_2 + delta * e_3 (delta = 0 Makes v_1, v_2, v_3 Linearly Dependent)", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { // v1 = (2, 1, -3), v2 = (-1, 4, 2), v3 = 2*v1 - v2 + delta * (0,0,1) = (5, -2, -8 + delta)
const B = [[2, -1, 5], [1, 4, -2], [-3, 2, -8 + s.c3]];
const perms = [
  [[1,2,3], 1], [[2,1,3], -1], [[3,2,1], -1],
  [[1,3,2], -1], [[3,1,2], 1], [[2,3,1], 1]
];
let total = 0;
const terms = perms.map(([p, sg]) => {
  const prod = B[p[0]-1][0] * B[p[1]-1][1] * B[p[2]-1][2];
  total += sg * prod;
  return (sg > 0 ? '+' : '-') + '(' + prod + ')';
});
return [
  'Input Vectors on R^3: v_1 = (2, 1, -3),  v_2 = (-1, 4, 2),  v_3 = 2 v_1 - v_2 + (' + s.c3 + ') e_3 = (5, -2, ' + (-8 + s.c3) + ').',
  'Thm 9.36 Six-Permutation Sum (alpha(e_1,e_2,e_3) = 1): ' + terms.join(' ') + ' = ' + total + ' (= 9 * delta = ' + (9 * s.c3) + ').',
  'Thm 9.28 & 9.39 Verdict: alpha(v_1, v_2, v_3) = ' + total + (total === 0 ? ' === 0  <=>  (v_1, v_2, v_3) is linearly dependent.' : ' ≠ 0  <=>  (v_1, v_2, v_3) is linearly independent (basis of R^3).')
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
