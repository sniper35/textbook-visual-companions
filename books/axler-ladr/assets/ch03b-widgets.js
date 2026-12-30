/* Axler, Linear Algebra Done Right 4e, ch03b - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03B || {};
  const tb = document.getElementById('ch03b-summary-tbody');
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
    const fig = document.getElementById('w-equal-dim-ode-solver-365');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select Degree-Preserving Operator T : P_2(R) -> P_2(R)", "kind": "select", "val": "ex367", "options": [["ex367", "Example 3.67: Tp = ((x^2 + 5x + 7) p)''"], ["ex3d20", "Exercise 3D.20: Tp = (x^2 + x) p'' + 2x p' + p(3)"]]}, {"key": "q0", "label": "Target Constant q_0", "kind": "range", "min": -4, "max": 6, "step": 2, "val": 2}, {"key": "q2", "label": "Target Quadratic Coeff q_2", "kind": "range", "min": -6, "max": 12, "step": 6, "val": 12}];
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
      const lines = (function(s, D) { const q0 = s.q0, q2 = s.q2;
if (s.op === 'ex367') {
  const p2 = q2 / 12;
  const p1 = (-30 * p2) / 6;
  const p0 = (q0 - 10 * p1 - 14 * p2) / 2;
  return [
    'Matrix M(T) on basis (1, x, x^2) of P_2(R): [[2, 10, 14], [0, 6, 30], [0, 0, 12]] (upper-triangular, null T = {0}).',
    'By Theorem 3.65 (dim P_2(R) = 3 < inf), T injective => T automatically surjective & invertible.',
    'Unique solution to ((x^2 + 5x + 7)p)\'\' = ' + q0 + ' + ' + q2 + 'x^2:  p(x) = ' + p0.toFixed(2) + ' + (' + p1.toFixed(2) + ')x + (' + p2.toFixed(2) + ')x^2.'
  ];
}
const p2 = q2 / 6;
const p1 = (-2 * p2) / 2;
const p0 = q0 - (3 * p1 + 9 * p2);
return [
  'Matrix M(T) on (1, x, x^2): [[1, 3, 9], [0, 2, 2], [0, 0, 6]] (lead coeff k(k+1) > 0 for k>=1 and T(1)=1 => null T = {0}).',
  'Theorem 3.65 proves surjectivity onto P_m(R) for every m >= 0 without integrating factor guesswork.',
  'Unique solution to (x^2+x)p\'\' + 2xp\' + p(3) = ' + q0 + ' + ' + q2 + 'x^2:  p(x) = ' + p0.toFixed(2) + ' + (' + p1.toFixed(2) + ')x + (' + p2.toFixed(2) + ')x^2.'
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
    const fig = document.getElementById('w-change-of-basis-similarity-384');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b11", "label": "Standard Matrix Entry B_{1,1}", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 2}, {"key": "b12", "label": "Standard Matrix Entry B_{1,2}", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 1}, {"key": "b22", "label": "Standard Matrix Entry B_{2,2} (with B_{2,1}=3)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const b11 = s.b11, b12 = s.b12, b21 = 3, b22 = s.b22;
const bc11 = 4*b11 + 2*b12, bc12 = 5*b11 + 3*b12;
const bc21 = 4*b21 + 2*b22, bc22 = 5*b21 + 3*b22;
const a11 = 1.5*bc11 - 2.5*bc21, a12 = 1.5*bc12 - 2.5*bc22;
const a21 = -bc11 + 2*bc21, a22 = -bc12 + 2*bc22;
return [
  'Bases (Ex 3.83): u = ((4,2), (5,3)), standard v = ((1,0), (0,1)) -> C = M(I,u,v) = [[4,5],[2,3]], C^{-1} = [[1.5,-2.5],[-1,2]].',
  'Standard Matrix B = M(T, v) = [[' + b11 + ', ' + b12 + '], [3, ' + b22 + ']]  =>  New Matrix A = C^{-1} B C = [[' + a11 + ', ' + a12 + '], [' + a21 + ', ' + a22 + ']].',
  'Invariant Check: trace(B) = ' + (b11 + b22) + ' === trace(A) = ' + (a11 + a22) + ';  Tu_1 = (' + bc11 + ', ' + bc21 + ') = (' + a11 + ')*(4,2) + (' + a21 + ')*(5,3).'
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
    const fig = document.getElementById('w-quotient-coset-and-induced-map');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "vx", "label": "Vector v_1 (in R^2)", "kind": "range", "min": -5, "max": 20, "step": 1, "val": 17}, {"key": "vy", "label": "Vector v_2 (in R^2)", "kind": "range", "min": -5, "max": 25, "step": 1, "val": 20}, {"key": "shift", "label": "Test Second Vector w = v + t*(1, 2) + delta*(1, 0): delta", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const vx = s.vx, vy = s.vy, d = s.shift;
const wx = vx - 3 + d, wy = vy - 6;
const tv = 2 * vx - vy, tw = 2 * wx - wy;
return [
  'Subspace U = {(x, 2x) : x in R} = null T where T(x, y) = 2x - y : R^2 -> R (dim R^2/U = 2 - 1 = 1 by 3.105).',
  'Compare v = (' + vx + ', ' + vy + ') and w = (' + wx + ', ' + wy + '): difference v - w = (' + (3 - d) + ', 6) ' + (d === 0 ? 'Lies in U => v + U === w + U (identical slope-2 line).' : 'Not in U => (v + U) cap (w + U) = empty (disjoint parallel lines, 3.101).'),
  'Induced Isomorphism T~ : R^2/(null T) -> R (3.107): T~(v + U) = ' + tv + ' and T~(w + U) = ' + tw + ' (equal iff v + U === w + U).'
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
    const fig = document.getElementById('w-annihilator-dual-null-range-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dimv", "label": "Domain Dimension n = dim V (= dim V')", "kind": "range", "min": 1, "max": 7, "step": 1, "val": 5}, {"key": "dimw", "label": "Codomain Dimension m = dim W (= dim W')", "kind": "range", "min": 1, "max": 7, "step": 1, "val": 3}, {"key": "rk", "label": "Desired Rank r = dim range T (capped at min(m, n))", "kind": "range", "min": 0, "max": 7, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const n = s.dimv, m = s.dimw, r = Math.min(s.rk, Math.min(m, n));
const null_t = n - r;
const null_tp = m - r;
return [
  'Primal T : V (dim ' + n + ') -> W (dim ' + m + '), M(T) is ' + m + 'x' + n + ' | dim null T = ' + null_t + ', dim range T = ' + r + ' (inj? ' + (null_t === 0 ? 'Yes' : 'No') + ', surj? ' + (r === m ? 'Yes' : 'No') + ').',
  'Dual T\' : W\' (dim ' + m + ') -> V\' (dim ' + n + '), M(T\') = M(T)^t is ' + n + 'x' + m + ' | dim null T\' = dim(range T)^0 = ' + null_tp + ' (= ' + null_t + ' + ' + m + ' - ' + n + ', 3.128b).',
  'Duality Flips (3.129-3.131): dim range T\' = dim(null T)^0 = ' + n + ' - ' + null_t + ' = ' + r + ' === dim range T | T\' inj? ' + (null_tp === 0 ? 'Yes (<=> T surj)' : 'No') + ' | T\' surj? ' + (r === n ? 'Yes (<=> T inj)' : 'No') + '.'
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
    const fig = document.getElementById('w-solve-vs-inv-conditioning-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Hilbert Matrix Order n (H_{j,k} = 1 / (j + k - 1))", "kind": "select", "val": "8", "options": [["4", "n = 4: Mild Ill-Conditioning (kappa_2 \u2248 1.55e4)"], ["8", "n = 8 (Listing 3.3): Severe Ill-Conditioning (kappa_2 \u2248 1.53e10)"], ["12", "n = 12: Near float64 Singularity Horizon (kappa_2 \u2248 1.71e16 > 1/eps)"]]}];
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
      const lines = (function(s, D) { const tbl = {
  '4': [
    'Order n = 4 Hilbert Matrix H_4: 2-norm condition number kappa_2(H_4) = 1.55e+04 (loses ~4 of 16 decimal digits).',
    'Direct LU solve(H_4, b) flops = (2/3)n^3 ≈ 43 vs explicit inv(H_4) @ b flops = 2n^3 = 128 (3x slower).',
    'Both recover x_true = [1,1,1,1]^t to ~1e-13 relative error at n = 4, but backward residual ||H x_inv - b|| is larger.'
  ],
  '8': [
    'Order n = 8 Hilbert Matrix H_8 (verified in Listing 3.3): kappa_2(H_8) = 1.53e+10 (loses ~10 decimal digits in float64).',
    'Perturbation bound: ||delta x|| / ||x|| <= kappa(A) * (||delta b|| / ||b|| + ||delta A|| / ||A||).',
    'Rule for Section 3D in code: T^{-1} b is mathematical notation; never write inv(A) @ b: use np.linalg.solve(A, b).'
  ],
  '12': [
    'Order n = 12 Hilbert Matrix H_12: kappa_2(H_12) ≈ 1.71e+16 exceeds 1 / eps_mach (float64 eps ≈ 2.22e-16).',
    'Even though H_12 is algebraically invertible over Q (3.65), rounding perturbations make H_12 numerically singular in float64.',
    'Remedies: reformulate in orthogonal polynomial bases (Chapter 6 Legendre basis makes M(T) diagonal) or use exact Fraction.'
  ]
};
return tbl[s.n]; })(state, D);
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
