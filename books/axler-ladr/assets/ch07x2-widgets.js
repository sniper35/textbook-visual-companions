/* Axler, Linear Algebra Done Right 4e, ch07x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X2 || {};
  const tb = document.getElementById('ch07x2-summary-tbody');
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
    const fig = document.getElementById('w-7a12-7a16-symmetric-skew-decomposition-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Upper-Right Entry t_{12} in T = [[2, t_{12}], [3, 5]]", "kind": "range", "min": -5, "max": 5, "step": 1, "val": -3}];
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
      const lines = (function(s, D) { const t12 = s.b;
// T = [[2, t12], [3, 5]]
const a12 = 0.5 * (t12 + 3), b12 = 0.5 * (t12 - 3);
// Commutator AB - BA:
// A = [[2, a12], [a12, 5]], B = [[0, b12], [-b12, 0]]
// AB = [[-a12*b12, 2*b12], [-5*b12, a12*b12]], BA = [[a12*b12, 5*b12], [-2*b12, -a12*b12]]
const c00 = -2 * a12 * b12, c01 = -3 * b12, c10 = -3 * b12, c11 = 2 * a12 * b12;
const normal = (Math.abs(c00) + Math.abs(c01) + Math.abs(c10) + Math.abs(c11)) < 1e-12;
return [
  'T = [[2, ' + t12 + '], [3, 5]] = A + B with Self-Adjoint A = [[2, ' + a12.toFixed(1) + '], [' + a12.toFixed(1) + ', 5]] (A^*=A) and Skew B = [[0, ' + b12.toFixed(1) + '], [' + (-b12).toFixed(1) + ', 0]] (B^*=-B).',
  'Ex 7A.13 & 7A.16: On R^2 (n = 2), dim E(1, A) = n(n+1)/2 = 3 (symmetric), dim E(-1, A) = n(n-1)/2 = 1 (skew), 3 + 1 = 4 = dim L(R^2).',
  'Ex 7A.12 Commutator AB - BA = [[' + c00.toFixed(1) + ', ' + c01.toFixed(1) + '], [' + c10.toFixed(1) + ', ' + c11.toFixed(1) + ']] => ' + (normal ? 'AB = BA, so T is normal (only at t_{12}=3 here since t_{11} ≠ t_{22}).' : 'AB ≠ BA, so T is not normal.')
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
    const fig = document.getElementById('w-7a18-normal-sum-failure-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "alpha", "label": "Weight alpha in Sum N(alpha) = [[0, -1], [1, 0]] + alpha * [[0, 1], [1, 0]]", "kind": "range", "min": -2.0, "max": 2.0, "step": 0.5, "val": 1.0}];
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
// N = [[0, a - 1], [a + 1, 0]]
// N N^* = diag((a-1)^2, (a+1)^2); N^* N = diag((a+1)^2, (a-1)^2)
// Equal iff (a-1)^2 === (a+1)^2 <=> 4a === 0 <=> a === 0!
const d1 = (a - 1) * (a - 1), d2 = (a + 1) * (a + 1);
const isNorm = Math.abs(a) < 1e-12;
return [
  'S = [[0,-1],[1,0]] (normal) and T = [[0,1],[1,0]] (self-adjoint => normal) | N = S + (' + a.toFixed(1) + ')T = [[0, ' + (a-1).toFixed(1) + '], [' + (a+1).toFixed(1) + ', 0]].',
  'Compare N N^* = diag(' + d1.toFixed(2) + ', ' + d2.toFixed(2) + ')  vs  N^* N = diag(' + d2.toFixed(2) + ', ' + d1.toFixed(2) + ').',
  'Verdict: ' + (isNorm ? 'alpha = 0 => N = S is normal.' : 'alpha ≠ 0 => N N^* ≠ N^* N (at alpha = 1, N = [[0,0],[2,0]] is nonzero nilpotent), proving normal operators are not closed under addition.')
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
    const fig = document.getElementById('w-7a19-7a21-hyponormal-and-nilpotent-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Operator Phenomenon", "kind": "select", "val": "fin_shift", "options": [["fin_shift", "Ex 7A.19 on Finite-Dim F^4: Right Shift Has sum(||Te_k||^2 - ||T^* e_k||^2) = 0, So Deficits Must Balance"], ["inf_shift", "Ex 7A.19 Infinite-Dim Note: Right Shift on l^2(N) Has ||T^* v|| <= ||Tv|| = ||v|| Yet Is not Normal"], ["diff_p8", "Ex 7A.21 Differentiation D on P_8(R): null D cap range D = span(1) ≠ {0} Blocks Normality in every Inner Product"]]}];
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
      const lines = (function(s, D) { const msg = {
  fin_shift: [
    'On finite-dim F^4, Right Shift T has ||Te_k||^2 = [1, 1, 1, 0] (sum = 3) and ||T^* e_k||^2 = [0, 1, 1, 1] (sum = 3, matching Ex 7A.5).',
    'Because the finite sums must match, having ||Te_1|| > ||T^* e_1|| (1 > 0) forces ||Te_4|| < ||T^* e_4|| (0 < 1) at the right boundary.',
    'Therefore no non-normal operator on finite-dim V can maintain ||T^* v|| <= ||Tv|| everywhere (proving Ex 7A.19).' 
  ],
  inf_shift: [
    'On infinite-dim l^2(N), Right Shift T(z_1, z_2, ..) = (0, z_1, z_2, ..) is an isometry: ||Tz||^2 = sum_{k>=1} |z_k|^2 = ||z||^2.',
    'Its adjoint Left Shift T^*(z_1, z_2, ..) = (z_2, z_3, ..) satisfies ||T^* z||^2 = sum_{k>=2} |z_k|^2 <= ||z||^2 = ||Tz||^2 for every z.',
    'Yet ||T^* e_1|| = 0 < 1 = ||Te_1||: infinite sum 1 + 1 + .. = inf absorbs the 1-unit drop without a right boundary.'
  ],
  diff_p8: [
    'On P_8(R) (dim 9), D(p) = p\' has null D = span(1) (dim 1) and range D = P_7(R) (dim 8).',
    'Crucial overlap: 1 lies in null D and 1 = D(x) lies in range D (indeed null D subseteq range D).',
    'If any inner product made D normal, Theorem 7.21(c) would force P_8(R) = null D (+) range D (zero intersection), impossible.'
  ]
};
return msg[s.case_id]; })(state, D);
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
