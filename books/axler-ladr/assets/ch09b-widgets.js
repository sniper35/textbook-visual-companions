/* Axler, Linear Algebra Done Right 4e, ch09b - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09B || {};
  const tb = document.getElementById('ch09b-summary-tbody');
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
    const fig = document.getElementById('w-elimination-vs-leibniz-determinant-lab-9c');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Matrix Dimension n for Cost Comparison n! vs (2/3)n^3 (Book p. 356 Notes 10! > 3e6, 100! ~ 10^{158})", "kind": "range", "min": 2, "max": 20, "step": 2, "val": 10}, {"key": "sh", "label": "Row-Addition Multiplier c in B = [[1, c], [0, 1]] * [[3, 2], [1, 4]] (9.57e: Leaves det Unchanged)", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { let fact = 1;
for (let k = 2; k <= s.n; k++) fact *= k;
const elimOps = Math.round((2 / 3) * s.n * s.n * s.n);
// A = [[3, 2], [1, 4]] (det = 10), B = [[3 + c, 2 + 4c], [1, 4]] (det = 4(3+c) - (2+4c) = 10)
const b00 = 3 + s.sh, b01 = 2 + 4 * s.sh, b10 = 1, b11 = 4;
const m00 = b00*b00 + b10*b10, m01 = b00*b01 + b10*b11, m11 = b01*b01 + b11*b11;
const tr = m00 + m11, det2 = m00*m11 - m01*m01;
const disc = Math.sqrt(Math.max(0, tr*tr - 4*det2));
const s1 = Math.sqrt(0.5*(tr + disc)), s2 = Math.sqrt(0.5*(tr - disc));
return [
  'Complexity at n = ' + s.n + ': Formula 9.46 sums n! = ' + fact.toExponential(3) + ' permutation terms vs 9.57 Gaussian elimination ~' + elimOps.toLocaleString() + ' ops.',
  '9.57(e) Row Operation Check: adding ' + s.sh + '*(row 2) to row 1 of [[3,2],[1,4]] gives B = [[' + b00 + ', ' + b01 + '], [1, 4]] with det B = ' + (b00*b11 - b10*b01) + ' === 10.',
  'Thm 9.60 Singular-Value Check on B: s_1 = ' + s1.toFixed(4) + ', s_2 = ' + s2.toFixed(4) + '  =>  s_1 * s_2 = ' + (s1 * s2).toFixed(4) + ' === |det B| = 10.0000.'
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
    const fig = document.getElementById('w-hadamard-volume-and-orthogonality-lab-966');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Angle theta (deg) Between Edges v_1 = (3, 0) and v_2 = (4 cos theta, 4 sin theta) in R^2", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 60}];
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
      const lines = (function(s, D) { const r = s.deg * Math.PI / 180;
const v1x = 3, v1y = 0;
const v2x = 4 * Math.cos(r), v2y = 4 * Math.sin(r);
const detA = v1x * v2y - v1y * v2x;
const bound = 3 * 4;
return [
  'Edges v_1 = (3, 0) (||v_1|| = 3) and v_2 = (' + v2x.toFixed(3) + ', ' + v2y.toFixed(3) + ') (||v_2|| = 4) at angle theta = ' + s.deg + ' deg.',
  'Thm 9.61 & 9.66 Hadamard Bound: Area |det A| = ' + Math.abs(detA).toFixed(4) + ' <= ||v_1|| ||v_2|| = ' + bound.toFixed(4) + ' (' + (s.deg === 90 ? 'Equality: columns are orthogonal (Ex 9C.18).' : 'strict inequality since columns are not orthogonal).'),
  'Ex 9C.20 Sharpness on 4x4 Walsh-Hadamard H_4 (entries +-1, c = 1): |det H_4| = ' + ((D.det_data && D.det_data.hadamard_H4_det) || 16) + ' === 1^4 * 4^{4/2} = 16 (vs 4! = 24).' 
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
    const fig = document.getElementById('w-vandermonde-newton-factorization-lab-967');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b3", "label": "Node beta_3 in (beta_1, beta_2, beta_3, beta_4) = (-2, 1, beta_3, 5) (Colliding With 1 or 5 Collapses det V to 0)", "kind": "range", "min": -2, "max": 6, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const b = [-2, 1, s.b3, 5];
const pairs = [];
let prod = 1;
for (let j = 0; j < 4; j++) {
  for (let k = j + 1; k < 4; k++) {
    const diff = b[k] - b[j];
    prod *= diff;
    pairs.push('(' + b[k] + '-(' + b[j] + '))=' + diff);
  }
}
const diagC = [1, b[1]-b[0], (b[2]-b[0])*(b[2]-b[1]), (b[3]-b[0])*(b[3]-b[1])*(b[3]-b[2])];
return [
  'Nodes (beta_1, beta_2, beta_3, beta_4) = (' + b.join(', ') + ')  =>  6 Pairwise Differences: ' + pairs.join(', ') + '.',
  'Proof of 9.67 Lower-Triangular C = AB Diagonal: [' + diagC.join(', ') + ']  =>  det V = prod diag(C) = ' + prod + '.',
  prod === 0 ? 'Node Collision Detected: det V = 0 <=> evaluation map S : P_3(F) -> F^4 is not injective (duplicate sample point).' : 'Distinct Nodes: det V = ' + prod + ' ≠ 0 <=> unique degree-<=3 interpolating polynomial exists for any 4 values.'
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
    const fig = document.getElementById('w-pure-vs-entangled-tensor-rank-lab-9d');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c2", "label": "Weight alpha_2 in T = e_1 (x) f_1 + alpha_2 (e_2 (x) f_2) + alpha_3 (e_3 (x) f_3) in F^3 (x) F^3", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 1}, {"key": "c3", "label": "Weight alpha_3 on e_3 (x) f_3", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const r = 1 + (s.c2 > 0 ? 1 : 0) + (s.c3 > 0 ? 1 : 0);
return [
  'Tensor T = 1*(e_1 (x) f_1) + ' + s.c2 + '*(e_2 (x) f_2) + ' + s.c3 + '*(e_3 (x) f_3) <-> 3x3 Matrix diag(1, ' + s.c2 + ', ' + s.c3 + ') of Rank ' + r + '.',
  r === 1 ? 'Rank 1 (Ex 9D.5): T is a pure tensor v (x) w = e_1 (x) f_1.' : (r === 2 ? 'Rank 2 (Ex 9D.4 & 9D.6): T is not a pure tensor v (x) w (proving {v (x) w} is not a subspace), and lies in {v_1(x)w_1 + v_2(x)w_2}.' : 'Rank 3 (Ex 9D.7): T cannot even be written as a sum of 2 pure tensors v_1(x)w_1 + v_2(x)w_2 (requires 3 terms).'),
  'Thm 9.82 Norm Check (ONBs e_j, f_k): ||T|| = sqrt(1^2 + ' + s.c2 + '^2 + ' + s.c3 + '^2) = ' + Math.sqrt(1 + s.c2*s.c2 + s.c3*s.c3).toFixed(4) + '.'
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
    const fig = document.getElementById('w-kronecker-operator-and-inner-product-lab-9d');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "lam", "label": "Second Eigenvalue lambda of S = diag(2, lambda) on F^2 Tensor T = [[1, 2], [0, 3]] on F^2 (lambda = 0 Makes S & S (x) T Singular)", "kind": "range", "min": -2, "max": 3, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { // S = diag(2, lam) (det S = 2*lam), T = [[1, 2], [0, 3]] (det T = 3)
// S (x) T on F^2 (x) F^2 (dim 4) is block diagonal diag(2*T, lam*T), det(S (x) T) = (det(2T))*(det(lam*T)) = (4*3)*(lam^2 * 3) = 36 * lam^2 = (det S)^2 (det T)^2
const l = s.lam;
const detS = 2 * l, detT = 3;
const detST = (detS * detS) * (detT * detT);
return [
  'Operators S = diag(2, ' + l + ') in L(F^2) and T = [[1, 2], [0, 3]] in L(F^2)  =>  S (x) T in L(F^2 (x) F^2) (4D tensor space).',
  'Ex 9D.10 Invertibility: S invertible (' + (Math.abs(l) > 1e-12 ? 'Yes' : 'No, S e_2 = 0') + ') & T invertible (yes)  <=>  S (x) T invertible (' + (Math.abs(l) > 1e-12 ? 'Yes, (S(x)T)^{-1} = S^{-1}(x)T^{-1}, det = ' + detST : 'No, (S(x)T)(e_2 (x) f_1) = 0') + ').',
  'Ex 9D.11 Adjoint in Standard ONB: M((S (x) T)^*) = diag(2 [[1,0],[2,3]], ' + l + ' [[1,0],[2,3]]) === M(S^* (x) T^*).'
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
