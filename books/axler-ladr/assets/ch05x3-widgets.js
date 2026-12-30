/* Axler, Linear Algebra Done Right 4e, ch05x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X3 || {};
  const tb = document.getElementById('ch05x3-summary-tbody');
  if (tb && Array.isArray(D.summary_rows)) {
    const fields = ["ex", "topic", "result"];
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
    const fig = document.getElementById('w-5a35-5a36-differential-eig-independence');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "fam", "label": "Select Function Family in R^R", "kind": "select", "val": "exp", "options": [["exp", "5A.35: e^{lambda_1 x}, .., e^{lambda_n x} (Distinct Real lambda_1, .., lambda_n)"], ["cos", "5A.36: cos(lambda_1 x), .., cos(lambda_n x) (Distinct Positive lambda_1, .., lambda_n > 0)"]]}];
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
      const lines = (function(s, D) { if (s.fam === 'exp') {
  return [
    'Finite-Dimensional Span V = span(e^{lambda_1 x}, .., e^{lambda_n x}) <= R^R | Operator D in L(V): Df = f\'.',
    'Invariance & Eigenpairs: D(e^{lambda_k x}) = lambda_k e^{lambda_k x} in V, with e^{lambda_k * 0} = 1 ≠ 0.',
    'Payoff: Distinct real lambda_1, .., lambda_n => Theorem 5.11 proves linear independence in 4 lines without Wronskians.'
  ];
}
return [
  'Finite-Dimensional Span V = span(cos(lambda_1 x), .., cos(lambda_n x)) <= R^R | Operator T in L(V): Tf = f\'\' (second derivative).',
  'Why lambda_k > 0 is required: cos(-c x) = cos(c x) would repeat if +-c were allowed; for 0 < lambda_j ≠ lambda_k, eigenvalues -lambda_j^2 ≠ -lambda_k^2 are distinct.',
  'Payoff: Each cos(lambda_k x) ≠ 0 (equals 1 at x = 0) and T(cos(lambda_k x)) = -lambda_k^2 cos(lambda_k x) => independent by Theorem 5.11.'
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
    const fig = document.getElementById('w-5a38-5a39-quotient-hyperplane-duality');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Operator on R^2 or R^3", "kind": "select", "val": "rot2", "options": [["rot2", "R^2 90-Degree Rotation T(x, y) = (-y, x) (dim V - 1 = 1)"], ["rot3", "R^3 z-Axis Rotation T(x, y, z) = (-y, x, 2z) (dim V - 1 = 2)"]]}];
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
      const lines = (function(s, D) { if (s.ex === 'rot2') {
  return [
    'On R^2 (dim V = 2, dim V - 1 = 1): T(x, y) = (-y, x) has zero real eigenvalues (Ex 5.9a).',
    'Ex 5A.39 Match: T has zero 1-dimensional (dim V - 1 = 1) invariant subspaces in R^2.',
    'Both sides of Ex 5A.39 are false simultaneously.'
  ];
}
return [
  'On R^3 (dim V = 3, dim V - 1 = 2): T(x, y, z) = (-y, x, 2z) has unique real eigenvalue lambda = 2 (and T\' has dual eigenvector phi(x,y,z) = z).',
  'Ex 5A.39 Hyperplane: U = null phi = {(x, y, 0) : x, y in R} has dim U = 2 = dim V - 1 and is T-invariant (T(x,y,0) = (-y,x,0) in U).',
  'Ex 5A.38 Quotient Check: Even though T|_U has no real eigenvalues, quotient T/U on 1D R^3/U acts as (T/U)((0,0,z)+U) = 2((0,0,z)+U) with eigenvalue 2.'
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
    const fig = document.getElementById('w-5a42-lagrange-projector-subspace-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "x1", "label": "Seed Vector Entry x_1 in U", "kind": "range", "min": -2, "max": 3, "step": 1, "val": 2}, {"key": "x2", "label": "Seed Vector Entry x_2 in U", "kind": "range", "min": -2, "max": 3, "step": 1, "val": 0}, {"key": "x3", "label": "Seed Vector Entry x_3 in U", "kind": "range", "min": -2, "max": 3, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { const v = [s.x1, s.x2, s.x3];
const supp = [];
if (v[0] < 0 || v[0] > 0) supp.push('e_1 (via p_1(T) = (T-2I)(T-3I)/2)');
if (v[1] < 0 || v[1] > 0) supp.push('e_2 (via p_2(T) = -(T-I)(T-3I))');
if (v[2] < 0 || v[2] > 0) supp.push('e_3 (via p_3(T) = (T-I)(T-2I)/2)');
const basis = [v[0]===0?null:'e_1', v[1]===0?null:'e_2', v[2]===0?null:'e_3'].filter(Boolean);
return [
  'Seed Vector x = (' + v.join(', ') + ') in F^3 under T(x_1, x_2, x_3) = (x_1, 2x_2, 3x_3) (total 2^3 = 8 invariant subspaces of F^3).',
  'Lagrange Coordinate Extraction (Ex 5A.41-42): ' + (supp.length ? supp.join(' | ') : 'all coordinates 0 -> {0}'),
  'Smallest T-Invariant Subspace Containing x: ' + (basis.length ? 'U_J = span(' + basis.join(', ') + ') (dim ' + basis.length + ')' : 'U_empty = {0} (dim 0)') + '.'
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
