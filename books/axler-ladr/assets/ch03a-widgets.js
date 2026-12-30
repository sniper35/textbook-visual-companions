/* Axler, Linear Algebra Done Right 4e, ch03a - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03A || {};
  const tb = document.getElementById('ch03a-summary-tbody');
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
    const fig = document.getElementById('w-linear-map-basis-interpolator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Section 3A Experiment", "kind": "select", "val": "lemma34", "options": [["lemma34", "3.4 Linear Map Lemma: Unique T : R^2 -> R^2 From Basis v_1=(1,2), v_2=(3,5)"], ["comm39", "3.9 Noncommutativity on P(R): Compare (TD)(x^k) vs (DT)(x^k)"]]}, {"key": "p1", "label": "Input x (or Polynomial Power k)", "kind": "range", "min": 0, "max": 5, "step": 1, "val": 3}, {"key": "p2", "label": "Input y (for 3.4)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { if (s.mode === 'comm39') {
  const k = s.p1;
  const td = (k === 0) ? '0' : (k + ' * x^' + (k + 1));
  const dt = (k + 2) + ' * x^' + (k + 1);
  return [
    'Test Monomial p(x) = x^' + k + ' under D(p) = p\'(x) and (Tp)(x) = x^2 p(x):',
    '((TD)p)(x) = x^2 * (x^' + k + ')\' = ' + td + '   vs   ((DT)p)(x) = (x^' + (k + 2) + ')\' = ' + dt + '.',
    'Commutator ((DT - TD)p)(x) = 2 * x^' + (k + 1) + ' = 2x * p(x) ≠ 0 -> TD ≠ DT in L(P(R)).'
  ];
}
const x = s.p1, y = s.p2;
const c1 = -5 * x + 3 * y, c2 = 2 * x - y;
const out1 = c1 * 4 + c2 * (-1), out2 = c1 * 1 + c2 * 3;
return [
  'Prescribed on Basis v_1=(1,2), v_2=(3,5) of R^2: T(v_1) = w_1 = (4, 1) and T(v_2) = w_2 = (-1, 3).',
  'Step 1 (Unique Coords 2.28): (' + x + ', ' + y + ') = (' + c1 + ')*(1,2) + (' + c2 + ')*(3,5).',
  'Step 2 (Unique Image 3.4): T(' + x + ', ' + y + ') = (' + c1 + ')*(4,1) + (' + c2 + ')*(-1,3) = (' + out1 + ', ' + out2 + ').'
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
    const fig = document.getElementById('w-fundamental-theorem-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "map", "label": "Select Canonical Linear Map T : V -> W", "kind": "select", "val": "a_3x5", "options": [["a_3x5", "Listing 3.1 Map T : F^5 -> F^3 (dim null = 3, dim range = 2)"], ["diff_55", "Example 3.20a: Differentiation D : P_5(R) -> P_5(R) (dim 6 -> dim 6)"], ["diff_54", "Example 3.20b: Differentiation S : P_5(R) -> P_4(R) (dim 6 -> dim 5)"], ["ex323", "Example 3.23: T : F^4 -> F^3 With sqrt(7), pi, 97 Entries"], ["mult_x2", "Restriction T : P_3(R) -> P_5(R) Given by (Tp)(x) = x^2 p(x)"]]}];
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
      const lines = (function(s, D) { const m = {
  a_3x5: [
    'Domain V = F^5 (dim 5), Codomain W = F^3 (dim 3) | Exact RREF pivots in columns 1 and 3.',
    'dim null T = 3 (not injective, 3.22 forces >= 5 - 3 = 2) | dim range T = 2 < 3 (not surjective).',
    'Fundamental Theorem Check (3.21): dim null T + dim range T = 3 + 2 = 5 === dim F^5.'
  ],
  diff_55: [
    'Domain V = P_5(R) (dim 6), Codomain W = P_5(R) (dim 6) | null D = span(1) (dim 1), range D = P_4(R) (dim 5).',
    'Injective? No (null D ≠ {0}) | Surjective? No (x^5 not in range D = P_4(R)).',
    'Fundamental Theorem Check (3.21): 1 + 5 = 6 === dim P_5(R).'
  ],
  diff_54: [
    'Domain V = P_5(R) (dim 6), Codomain W = P_4(R) (dim 5) | null S = span(1) (dim 1), range S = P_4(R) (dim 5).',
    'Injective? No (dim 6 > dim 5, 3.22) | Surjective? Yes (range S === P_4(R) === W).',
    'Demonstrates Example 3.20: shrinking target W from P_5(R) to P_4(R) flips surjectivity from false to true.'
  ],
  ex323: [
    'Domain V = F^4 (dim 4) -> Codomain W = F^3 (dim 3) (full rank 3 => dim null T = 1).',
    'Zero-Calculation Deduction (3.22): dim null T = 4 - dim range T >= 4 - 3 = 1 > 0 -> never injective.',
    'Even irrational entries sqrt(7) and pi cannot rescue injectivity when dim V > dim W.'
  ],
  mult_x2: [
    'Domain V = P_3(R) (dim 4) -> Codomain W = P_5(R) (dim 6) | null T = {0} (dim 0), range T = span(x^2,x^3,x^4,x^5) (dim 4).',
    'Injective? Yes (null T = {0}, 3.15) | Surjective? No (dim 4 < dim 6, 3.24; misses 1 and x).',
    'Fundamental Theorem Check (3.21): 0 + 4 = 4 === dim P_3(R).'
  ]
};
return m[s.map]; })(state, D);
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
    const fig = document.getElementById('w-linear-systems-shape-analyzer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "m", "label": "Number of Equations m (= dim W = dim F^m)", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 4}, {"key": "n", "label": "Number of Variables n (= dim V = dim F^n)", "kind": "range", "min": 1, "max": 8, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { const m = s.m, n = s.n;
const min_null = Math.max(0, n - m);
const max_rk = Math.min(m, n);
return [
  'Associated Linear Map T : F^' + n + ' -> F^' + m + ' (M(T) is ' + m + '-by-' + n + ') | Rank r satisfies 0 <= r <= ' + max_rk + ', dim null T = ' + n + ' - r >= ' + min_null + '.',
  n > m ? 'Homogeneous System Ax = 0 (Theorem 3.26, n = ' + n + ' > m = ' + m + '): guaranteed nonzero solutions (dim null T >= ' + (n - m) + ', T cannot be injective by 3.22).' : 'Homogeneous System Ax = 0 (n <= m): Unique trivial solution x = 0 is possible (precisely when rank = ' + n + ').',
  m > n ? 'Inhomogeneous System Ax = c (Theorem 3.28, m = ' + m + ' > n = ' + n + '): guaranteed inconsistent for some c in F^' + m + ' (T cannot be surjective by 3.24).' : 'Inhomogeneous System Ax = c (m <= n): Solvable for every c in F^' + m + ' is possible (precisely when rank = ' + m + ').'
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
    const fig = document.getElementById('w-matrix-of-map-composition-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "demo", "label": "Select Matrix Representation / Product Demo", "kind": "select", "val": "diff_bases", "options": [["diff_bases", "3.33 vs 3C.4: D : P_3(R) -> P_2(R) in Standard Bases vs Scaled Shifted Bases"], ["ex342", "Example 3.42: (3x2) * (2x4) -> (3x4) Row-Column & Column-Combination Views"], ["comp_poly", "3.43 Verification: S(q) = q(x+1) After D(p) = p' on P_2(R)"]]}];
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
      const lines = (function(s, D) { const d = {
  diff_bases: [
    'Example 3.33 (Standard Bases 1,x,x^2,x^3 & 1,x,x^2): M(D) = [[0,1,0,0], [0,0,2,0], [0,0,0,3]] (3 nonzero entries = dim range D).',
    'Exercise 3C.4 (Domain Basis x, x^2/2, x^3/3, 1 & Target Basis 1, x, x^2): D(x)=1, D(x^2/2)=x, D(x^3/3)=x^2, D(1)=0.',
    'New Matrix M(D) = [[1,0,0,0], [0,1,0,0], [0,0,1,0]] (illustrates canonical rank-r diagonal form of Exercise 3C.5).'
  ],
  ex342: [
    'A = [[1,2],[3,4],[5,6]] (3x2), B = [[6,5,4,3],[2,1,0,-1]] (2x4) -> AB = [[10,7,4,1],[26,19,12,5],[42,31,20,9]] (3x4).',
    'Entry View (3.46) at (j=2, k=1): A_{2,.} B_{.,1} = [3, 4] * [6, 2]^t = 18 + 8 = 26.',
    'Column-Combination View (3.48 & 3.50) at k=2: (AB)_{.,2} = 5*[1,3,5]^t + 1*[2,4,6]^t = [7, 19, 31]^t.'
  ],
  comp_poly: [
    'On P_2(R) (basis 1, x, x^2): M(D) = [[0,1,0],[0,0,2],[0,0,0]], M(S) = [[1,1,1],[0,1,2],[0,0,1]].',
    'Product M(S)*M(D) = [[0,1,2],[0,0,2],[0,0,0]] === M(SD) (check: SD(x^2) = S(2x) = 2x + 2 -> col 3 is [2, 2, 0]^t).',
    'Note SD === DS here because translation commutes with differentiation, unlike multiplication by x^2 (3.9).'
  ]
};
return d[s.demo]; })(state, D);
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
    const fig = document.getElementById('w-cr-factorization-rank-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mat", "label": "Select Matrix A for A = CR Decomposition", "kind": "select", "val": "list31", "options": [["list31", "Listing 3.2 Matrix (3x5, Rank 2): [[1,3,2,0,4],[2,6,5,1,9],[3,9,7,1,13]]"], ["ex353", "Example 3.53 Matrix (2x4, Rank 2): [[4,7,1,8],[3,5,2,9]]"], ["rk1", "Exercise 3C.16 Outer Product (3x4, Rank 1): c = (2,-1,3)^t, d = (1,4,-2,5)"]]}];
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
  list31: [
    'Pivot Columns of A (2.30 scan): col 1 and col 3 -> C (3x2) = [[1, 2], [2, 5], [3, 7]].',
    'Expansion Weights R (2x5) = [[1, 3, 0, -2, 2], [0, 0, 1, 1, 1]] -> Check C * R === A exactly.',
    'Theorem 3.57: Every row of A is a combination of the 2 rows of R, and every col of A combines the 2 cols of C => col rank = row rank = 2.'
  ],
  ex353: [
    'First 2 columns (4,3)^t and (7,5)^t are non-collinear in F^{2,1} -> C (2x2) = [[4, 7], [3, 5]] (col rank c = 2).',
    'Unique weights R (2x4) = [[1, 0, 9, -23], [0, 1, -5, 14]] (check: 9*(4,3) - 5*(7,5) = (1,2); -23*(4,3) + 14*(7,5) = (8,9)).',
    'Both rows of A in F^{1,4} are non-collinear -> row rank = 2 === column rank.'
  ],
  rk1: [
    'A (3x4) = [[2,8,-4,10], [-1,-4,2,-5], [3,12,-6,15]] has every column proportional to C (3x1) = [2, -1, 3]^t.',
    'Factorization A = C * R with C = [2, -1, 3]^t (3x1) and R = [1, 4, -2, 5] (1x4) -> A_{j,k} = c_j * d_k.',
    'Illustrates Exercise 3C.16: A ≠ 0 has rank 1 iff A_{j,k} = c_j d_k (c in F^m, d in F^n).'
  ]
};
return info[s.mat]; })(state, D);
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
