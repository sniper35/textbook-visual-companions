/* Axler, Linear Algebra Done Right 4e, ch05a - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05A || {};
  const tb = document.getElementById('ch05a-summary-tbody');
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
    const fig = document.getElementById('w-field-dependent-eigen-explorer-59');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Top-Right Entry c in T(w, z) = (c*z, w) on F^2", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { const c = s.c;
if (c < 0) {
  const im = Math.sqrt(-c).toFixed(3);
  return [
    'Operator T(w, z) = (' + c + 'z, w) | Minimal Polynomial (Ex 5B.11): p(z) = z^2 - (' + c + ') = z^2 + ' + (-c) + '.',
    'Over F = R (Ex 5.9a / Ex 5A.5): z^2 + ' + (-c) + ' has no real zeros => zero real eigenvalues and zero 1D T-invariant subspaces.',
    'Over F = C (Ex 5.9b): Two distinct eigenvalues lambda = +' + im + 'i (eigenvector (' + im + 'i, 1)) and lambda = -' + im + 'i (eigenvector (-' + im + 'i, 1)).'
  ];
}
if (c === 0) {
  return [
    'Nilpotent Shift T(w, z) = (0, w) | Minimal Polynomial: p(z) = z^2 (constant term 0 => noninvertible, 5.32).',
    'Over both R and C: Single eigenvalue lambda = 0 with 1D eigenspace null T = {(0, z) : z in F} (eigenvectors (0, z), z ≠ 0).',
    'Notice deg minpoly = 2 while T has only 1 distinct eigenvalue (lambda = 0 repeated twice in 5.27b).'
  ];
}
const r = Math.sqrt(c).toFixed(3);
return [
  'Reflection/Hyperbolic Swap T(w, z) = (' + c + 'z, w) (Ex 5A.6 when c = 1) | Minimal Polynomial: z^2 - ' + c + ' = (z - ' + r + ')(z + ' + r + ').',
  'Over both R and C: Two distinct real eigenvalues lambda_1 = +' + r + ' and lambda_2 = -' + r + '.',
  'Independent Eigenvectors (5.11): v_1 = (' + r + ', 1) and v_2 = (-' + r + ', 1) span two invariant lines whose direct sum is F^2.'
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
    const fig = document.getElementById('w-operator-polynomial-horner-lab-514');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a0", "label": "Constant Term a_0 (becomes a_0 * I) in p(z) = a_0 + a_1 z + z^2", "kind": "range", "min": -6, "max": 6, "step": 1, "val": -2}, {"key": "a1", "label": "Linear Coefficient a_1", "kind": "range", "min": -5, "max": 5, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { const a0 = s.a0, a1 = s.a1;
const d1 = a0 + a1 * 1 + 1;
const d2 = a0 + a1 * 2 + 4;
const d3 = a0 + a1 * 3 + 9;
const nul = [d1 === 0 ? 'e_1' : null, d2 === 0 ? 'e_2' : null, d3 === 0 ? 'e_3' : null].filter(Boolean);
const rng = [d1 === 0 ? null : 'e_1', d2 === 0 ? null : 'e_2', d3 === 0 ? null : 'e_3'].filter(Boolean);
return [
  'Test Operator T(x_1, x_2, x_3) = (x_1, 2x_2, 3x_3) on F^3 (Ex 5A.42) | p(T) = (' + a0 + ')I + (' + a1 + ')T + T^2.',
  'Diagonal Entries p(1), p(2), p(3) of M(p(T)): [' + d1 + ', ' + d2 + ', ' + d3 + '] (note constant ' + a0 + ' multiplies I, never added as bare scalar).',
  'T-Invariant Subspaces (5.18): null p(T) = ' + (nul.length ? 'span(' + nul.join(', ') + ')' : '{0}') + '  |  range p(T) = ' + (rng.length ? 'span(' + rng.join(', ') + ')' : '{0}') + '.'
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
    const fig = document.getElementById('w-krylov-525-monte-carlo-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Verified Section 5B Computation", "kind": "select", "val": "p145", "options": [["p145", "Book p. 145 Benchmark: 4x4 Random Integer Matrices With v = e_1 in 5.25"], ["ex526", "Examples 5.26 & 5.28: 5x5 Companion Matrix With minpoly 3 - 6z + z^5"], ["trap", "When Shortcut 5.25 Needs Fallback: deg minpoly < dim V or Unlucky v"]]}];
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
      const lines = (function(s, D) { if (s.case_id === 'p145') {
  return [
    'Equation 5.25 solves one 4x4 linear system [e_1, A e_1, A^2 e_1, A^3 e_1] c = -A^4 e_1 instead of 16 matrix-entry equations.',
    'Re-measured in Listing 5.1: integer entries in [-10, 10] (100,000 trials) -> 99.833% unique solution (Book p. 145: > 99.8%).',
    'Integer entries in [-100, 100] (200,000 trials) -> > 99.999% unique solution (matches Book p. 145 verbatim).'
  ];
}
if (s.case_id === 'ex526') {
  return [
    'Ex 5.26 on F^5: Te_1 = e_2, T^2 e_1 = e_3, T^3 e_1 = e_4, T^4 e_1 = e_5, T^5 e_1 = -3e_1 + 6e_2 => minpoly(T) = 3 - 6z + z^5.',
    'Ex 5.28 Eigenvalues (= zeros of 3 - 6z + z^5 by 5.27a, unsolvable in radicals): [-1.6709, 0.5055, 1.4016, -0.1181 +- 1.5875i].',
    'Rounded to 2 decimals: [-1.67, 0.51, 1.40, -0.12 + 1.59i, -0.12 - 1.59i] (matches Book p. 147; p(0) = 3 ≠ 0 => T invertible, 5.32).'
  ];
}
return [
  'Why 5.25 can lack a unique solution (~0.17% in [-10, 10]): (1) deg minpoly(A) < 4 (e.g. A = 2I has minpoly z - 2), or',
  '(2) v = e_1 lies in a proper A-invariant subspace (e.g. diag(1, 2, 3, 4) has e_1 = Ae_1, span(e_1) of dim 1 < 4).',
  'Exact Fallback (Listing 5.2): solve c_0 I + .. + c_{m-1} A^{m-1} = -A^m in n^2 equations for m = 1, 2, .. until consistent.'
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
    const fig = document.getElementById('w-minpoly-divisibility-invertibility-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select Canonical Operator Family", "kind": "select", "val": "ones4", "options": [["ones4", "Ex 5B.3: 4x4 All-Ones Matrix J_4 on F^4 (rank 1 => deg <= 2 by Ex 5B.21)"], ["diag4", "Ex 5B.12: Diagonal T(x_1, .., x_4) = (x_1, 2x_2, 3x_3, 4x_4) on F^4"], ["rot1", "Ex 5B.8: Counterclockwise 1-Degree Rotation on R^2 (T^180 = -I)"], ["ex5b14", "Ex 5B.14: T With minpoly 4 + 5z - 6z^2 - 7z^3 + 2z^4 + z^5 -> minpoly(T^{-1})"]]}];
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
  ones4: [
    'All-Ones Operator J_4 on F^4: J_4^2 = 4 J_4 => J_4^2 - 4 J_4 = 0, and J_4 ≠ cI => minpoly(J_4) = z(z - 4) = z^2 - 4z (deg 2 <= 1 + rank 1, Ex 5B.21).',
    'Zeros = Eigenvalues (5.27a): lambda = 0 (3D hyperplane x_1+x_2+x_3+x_4 = 0) and lambda = 4 (1D line span(1,1,1,1)).',
    'Constant term p(0) = 0 => J_4 is not invertible (5.32).'
  ],
  diag4: [
    'Diagonal Operator diag(1, 2, 3, 4): eigenvalues {1, 2, 3, 4} must all be zeros of minpoly (5.27a) and deg <= 4 (5.22).',
    'Unique Monic Minimal Polynomial: p(z) = (z - 1)(z - 2)(z - 3)(z - 4) = 24 - 50z + 35z^2 - 10z^3 + z^4.',
    'Constant term p(0) = 24 ≠ 0 => T invertible (5.32), with T^{-1} = (50I - 35T + 10T^2 - T^3) / 24 in span(I, T, T^2, T^3) (Ex 5B.22).'
  ],
  rot1: [
    '1-Degree Rotation on R^2: M(T) = [[cos 1 deg, -sin 1 deg], [sin 1 deg, cos 1 deg]] satisfies T^180 + I = 0 (q(z) = z^180 + 1 annihilates T).',
    'Trap Warning (Book p. 151): deg minpoly(T) <= dim R^2 = 2 (5.22). By Ex 5B.11, minpoly(T) = z^2 - 2(cos 1 deg)z + 1.',
    'By Theorem 5.29, z^2 - 2(cos 1 deg)z + 1 divides z^180 + 1 in P(R); constant term 1 ≠ 0 => T^{-1} = 2(cos 1 deg)I - T.'
  ],
  ex5b14: [
    'Given minpoly(T) = 4 + 5z - 6z^2 - 7z^3 + 2z^4 + z^5: p(0) = 4 ≠ 0 so T is invertible (5.32).',
    'Multiply 4I + 5T - 6T^2 - 7T^3 + 2T^4 + T^5 = 0 by (1/4)(T^{-1})^5: (1/4)I + (1/2)T^{-1} - (7/4)T^{-2} - (3/2)T^{-3} + (5/4)T^{-4} + (T^{-1})^5 = 0.',
    'Symmetry guarantees minimality (deg = 5): minpoly(T^{-1}) = 1/4 + (1/2)z - (7/4)z^2 - (3/2)z^3 + (5/4)z^4 + z^5.'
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
    const fig = document.getElementById('w-odd-dim-real-quadratic-peeler-534');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Number of Irreducible 2D Rotation Blocks k in R^{2k+1} (dim V = 2k + 1)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}, {"key": "lam", "label": "Hidden Real Eigenvalue lambda on Remaining 1D Line", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const k = s.k, n = 2 * k + 1, lam = s.lam;
return [
  'Odd-Dimensional Real Space V = R^' + n + ': T combines ' + k + ' irreducible 2D block(s) satisfying T^2 + I = 0 (b=0, c=1, b^2 < 4c) plus a coupled real mode.',
  'Lemma 5.33 Parity: dim null(T^2 + I) = ' + (2 * k) + ' (Even, built from ' + k + ' disjoint 2D cyclic planes span(w_j, Tw_j)).',
  'Theorem 5.34 Step: dim range(T^2 + I) = ' + n + ' - ' + (2 * k) + ' = 1 (odd < ' + n + ', T-invariant by 5.18) -> exposes real eigenvalue lambda = ' + lam + '.'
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
