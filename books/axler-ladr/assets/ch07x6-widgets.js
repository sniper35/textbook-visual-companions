/* Axler, Linear Algebra Done Right 4e, ch07x6 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X6 || {};
  const tb = document.getElementById('ch07x6-summary-tbody');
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
    const fig = document.getElementById('w-7c2-7c4-poisson-vs-entrywise-positive-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mat", "label": "Select Symmetric Matrix Family", "kind": "select", "val": "poisson4", "options": [["poisson4", "Ex 7C.2: 4x4 Tridiagonal [2,-1,0,0; -1,2,-1,0; ..] -> Negative Off-Diagonals, Yet Positive & Invertible"], ["ones4", "Ex 7C.3: 4x4 All-Ones Matrix J_4 -> Positive (Not Invertible: eigs 4, 0, 0, 0)"], ["trap4", "Ex 7C.4: 4x4 All-Positive Entries (A_{1,2}=A_{2,1}=3, rest 1) -> not a Positive Operator (<Av,v> = -4 < 0)"]]}];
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
  poisson4: [
    'Ex 7C.2 Matrix: M(T) = [[2,-1,0,0],[-1,2,-1,0],[0,-1,2,-1],[0,0,-1,2]] (contains six negative -1 entries).',
    'Sum-of-Squares Form: <Tz, z> = |z_1|^2 + |z_1 - z_2|^2 + |z_2 - z_3|^2 + |z_3 - z_4|^2 + |z_4|^2 >= 0 (strictly > 0 for z ≠ 0).',
    'Measured Eigenvalues: 0.3820, 1.3820, 2.6180, 3.6180 (all > 0 => positive and invertible).' 
  ],
  ones4: [
    'Ex 7C.3 All-Ones Matrix: J_4 has 1 in all 16 positions; J_4^* = J_4 (self-adjoint).',
    'Quadratic Form: <J_4 z, z> = |z_1 + z_2 + z_3 + z_4|^2 >= 0 for all z in F^4 => J_4 is a positive operator.',
    'Eigenvalues: {4, 0, 0, 0} (e_1 = (1,1,1,1)/2 has eig 4; 3D hyperplane z_1+z_2+z_3+z_4=0 is null J_4).' 
  ],
  trap4: [
    'Ex 7C.4 Counterexample: A_{1,2} = A_{2,1} = 3 and all other 14 entries equal +1 (every entry > 0, A = A^*).',
    'Test v = (1, -1, 0, 0): Av = (-2, 2, 0, 0) = -2 v, so <Av, v> = -4 < 0 (eigenvalue -2 < 0).',
    'Key Lesson: Positivity of T is a spectral/quadratic-form property (<Tv,v> >= 0), completely distinct from entrywise A_{j,k} > 0.'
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
  (function () {
    const fig = document.getElementById('w-7c7-tikhonov-regularization-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "eps", "label": "Regularization Weight eps in S = eps * I Added to Rank-1 Positive T = [[1, 1], [1, 1]]", "kind": "range", "min": 0.0, "max": 2.0, "step": 0.25, "val": 0.5}];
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
      const lines = (function(s, D) { const eps = s.eps;
// T = [[1, 1], [1, 1]] has eigenvalues 2 and 0 (positive, not invertible).
// S + T = [[1 + eps, 1], [1, 1 + eps]] has eigenvalues 2 + eps and eps.
const l1 = 2 + eps, l2 = eps;
const det = l1 * l2;
return [
  'Singular Positive T = [[1, 1], [1, 1]] (eigs 2, 0) + S = ' + eps.toFixed(2) + ' * I  =>  S + T = [[' + (1+eps).toFixed(2) + ', 1.00], [1.00, ' + (1+eps).toFixed(2) + ']].',
  'Eigenvalues of S + T: lam_1 = ' + l1.toFixed(2) + ',  lam_2 = ' + l2.toFixed(2) + '  |  Min Rayleigh Quotient min_{||v||=1} <(S+T)v,v> = ' + l2.toFixed(2) + '.',
  eps > 0 ? 'Ex 7C.7 Confirmed: Because S = ' + eps.toFixed(2) + ' I is invertible positive and T is positive, S + T is strictly positive & invertible (cond = ' + (l1/l2).toFixed(2) + ').' : 'At eps = 0, S = 0 is not invertible, and null(S + T) = span((1, -1)) ≠ {0}.'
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
    const fig = document.getElementById('w-7c13-spectral-shift-loewner-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Scalar Shift alpha in R Compared Against Eigenvalues {-15, 9, 27} of Ex 7.30", "kind": "range", "min": -21, "max": 33, "step": 3, "val": -15}];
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
      const lines = (function(s, D) { const a = s.alpha;
const eigs = [-15, 9, 27];
const sub_eigs = eigs.map(l => l - a);
const sup_eigs = eigs.map(l => a - l);
const pos_sub = a <= -15;
const pos_sup = a >= 27;
return [
  'Ex 7.30 Self-Adjoint T has eigenvalues {-15, 9, 27}  |  Shift alpha = ' + a + '.',
  'Ex 7C.13(a) T - alpha I has eigs [' + sub_eigs.join(', ') + '] => ' + (pos_sub ? 'All >= 0: T - (' + a + ')I is positive (alpha <= min eig -15).' : 'Has negative eig ' + sub_eigs[0] + ' < 0: T - (' + a + ')I is not positive.'),
  'Ex 7C.13(b) alpha I - T has eigs [' + sup_eigs.join(', ') + '] => ' + (pos_sup ? 'All >= 0: ' + a + 'I - T is positive (alpha >= max eig 27).' : 'Has negative eig ' + sup_eigs[2] + ' < 0: ' + a + 'I - T is not positive.')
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
