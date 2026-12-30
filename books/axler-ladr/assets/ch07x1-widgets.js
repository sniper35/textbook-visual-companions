/* Axler, Linear Algebra Done Right 4e, ch07x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X1 || {};
  const tb = document.getElementById('ch07x1-summary-tbody');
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
    const fig = document.getElementById('w-7a1-shift-and-adjoint-calculator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "z1", "label": "First Component z_1 of z = (z_1, 2, -1, 4)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 3}, {"key": "w4", "label": "Fourth Component w_4 of w = (5, -2, 1, w_4)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const z = [s.z1, 2, -1, 4], w = [5, -2, 1, s.w4];
const tz = [0, z[0], z[1], z[2]];
const tsw = [w[1], w[2], w[3], 0];
const lhs = tz.reduce((a,x,i)=>a+x*w[i], 0);
const rhs = z.reduce((a,x,i)=>a+x*tsw[i], 0);
const n_tz = Math.sqrt(tz.reduce((a,x)=>a+x*x, 0));
const n_tsz = Math.sqrt(z[1]*z[1] + z[2]*z[2] + z[3]*z[3]);
return [
  'Right Shift T(z) = (0, ' + z[0] + ', ' + z[1] + ', ' + z[2] + ')  |  Left Shift T^*(w) = (' + w[1] + ', ' + w[2] + ', ' + w[3] + ', 0).',
  'Adjoint Identity (7.1): <Tz, w> = ' + lhs + ' === <z, T^* w> = ' + rhs + '  |  null T = span(e_4), null T^* = span(e_1) = (range T)^perp.',
  'Normality Check (7.20): ||Tz|| = ' + n_tz.toFixed(4) + ' vs ||T^* z|| = ' + n_tsz.toFixed(4) + ' (T^* T = P_{span(e_1,e_2,e_3)} ≠ P_{span(e_2,e_3,e_4)} = T T^*).' 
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
    const fig = document.getElementById('w-7a5-frobenius-onb-invariance-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Rotate Domain R^3 ONB Angle alpha (deg)", "kind": "range", "min": 0, "max": 90, "step": 15, "val": 30}, {"key": "beta", "label": "Rotate Codomain R^2 ONB Angle beta (deg)", "kind": "range", "min": 0, "max": 90, "step": 15, "val": 45}];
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
      const lines = (function(s, D) { // Example 7.2 map T: R^3 -> R^2, A = [[0, 1, 3], [2, 0, 0]]
const A = [[0, 1, 3], [2, 0, 0]];
const a = s.alpha * Math.PI / 180, b = s.beta * Math.PI / 180;
const E = [
  [Math.cos(a), -Math.sin(a), 0],
  [Math.sin(a), Math.cos(a), 0],
  [0, 0, 1]
]; // cols are ONB e_1, e_2, e_3
const F = [
  [Math.cos(b), -Math.sin(b)],
  [Math.sin(b), Math.cos(b)]
]; // cols are ONB f_1, f_2
function mul(M, v) { return M.map(row => row.reduce((acc, c, j) => acc + c * v[j], 0)); }
const te_norms2 = [0, 1, 2].map(k => { const ek = [E[0][k], E[1][k], E[2][k]]; const y = mul(A, ek); return y[0]*y[0] + y[1]*y[1]; });
const AT = [[0, 2], [1, 0], [3, 0]];
const tsf_norms2 = [0, 1].map(j => { const fj = [F[0][j], F[1][j]]; const x = mul(AT, fj); return x[0]*x[0] + x[1]*x[1] + x[2]*x[2]; });
const sL = te_norms2.reduce((p,q)=>p+q, 0), sR = tsf_norms2.reduce((p,q)=>p+q, 0);
return [
  'Ex 7.2 Map T(x_1,x_2,x_3) = (x_2 + 3x_3, 2x_1): individual ||Te_k||^2 = [' + te_norms2.map(x=>x.toFixed(3)).join(', ') + '] vary with alpha = ' + s.alpha + ' deg.',
  'Adjoint T^*(y_1,y_2) = (2y_2, y_1, 3y_1): individual ||T^* f_j||^2 = [' + tsf_norms2.map(x=>x.toFixed(3)).join(', ') + '] vary with beta = ' + s.beta + ' deg.',
  'Ex 7A.5 & 7A.7 Invariants: sum ||Te_k||^2 = ' + sL.toFixed(6) + ' === sum ||T^* f_j||^2 = ' + sR.toFixed(6) + ' (= 14); dim range T = dim range T^* = 2.'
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
    const fig = document.getElementById('w-7a11-rotation-real-vs-complex-spectrum');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Inspection Mode", "kind": "select", "val": "rot_r", "options": [["rot_r", "Ex 7A.11 on R^2: S(w, z) = (-z, w) -> Normal, <Sv, v> = 0 Always, Empty Eigenvalue Set"], ["rot_c", "Ex 7A.11 on C^2: S(w, z) = (-z, w) -> Eigenvalues +i and -i, <S(i,1),(i,1)> = 2i (Not Real)"], ["prod_comm", "Ex 7A.9 Commuting Self-Adjoint Pair: A = diag(2, 5), B = diag(3, -1) -> AB Self-Adjoint"], ["prod_noncomm", "Ex 7A.9 Non-Commuting Self-Adjoint Pair: A = [[1,0],[0,2]], B = [[0,1],[1,0]] -> AB ≠ (AB)^*"]]}];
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
      const lines = (function(s, D) { const out = {
  rot_r: [
    'On R^2: S(w, z) = (-z, w), S^*(w, z) = (z, -w) = -S(w, z); SS^* = S^*S = I (normal, not self-adjoint).',
    'Quadratic Form: <S(w, z), (w, z)> = -zw + wz = 0 for all (w, z) in R^2 (showing 7.13 & 7.14 fail when F = R).',
    'Eigenvalue Equation (-z, w) = lam(w, z) => (lam^2 + 1)z = 0 has no real root: eig(S) = empty set over R.'
  ],
  rot_c: [
    'On C^2: Same formula S(w, z) = (-z, w), same adjoint S^*(w, z) = (z, -w), still normal and not self-adjoint.',
    'Now at v = (i, 1), <S(i, 1), (i, 1)> = <(-1, i), (i, 1)> = -(-i) + i = 2i ∉ R (consistent with 7.13 & 7.14 over C).',
    'Eigenvalues Over C: lam^2 + 1 = 0 => lam = i (eigvec (i, 1)) and lam = -i (eigvec (-i, 1), orthogonal by 7.22).'
  ],
  prod_comm: [
    'Commuting Self-Adjoint Pair: A = [[2,0],[0,5]] and B = [[3,0],[0,-1]] satisfy AB = BA = [[6,0],[0,-5]].',
    '(AB)^* = B^* A^* = BA = AB, confirming Ex 7A.9: product of commuting self-adjoint operators is self-adjoint.',
    'Preview of Simultaneous Spectral Theorem (7B.16-17): commuting self-adjoint operators share an ONB of eigenvectors.'
  ],
  prod_noncomm: [
    'Non-Commuting Self-Adjoint Pair: A = [[1,0],[0,2]] (A^*=A) and B = [[0,1],[1,0]] (B^*=B).',
    'Product AB = [[0, 1], [2, 0]], whereas (AB)^* = B^* A^* = BA = [[0, 2], [1, 0]] ≠ AB.',
    'Confirms Ex 7A.9: even though A and B are both self-adjoint, AB is not self-adjoint because AB ≠ BA.'
  ]
};
return out[s.mode]; })(state, D);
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
