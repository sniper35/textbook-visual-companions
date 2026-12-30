/* Axler, Linear Algebra Done Right 4e, ch09x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH09X3 || {};
  const tb = document.getElementById('ch09x3-summary-tbody');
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
    const fig = document.getElementById('w-9c4-unitary-singular-value-squeeze-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "s1", "label": "Singular Value s_1 (= ||S||) on 3D Operator With s = (s_1, s_2, s_3)", "kind": "range", "min": 0.5, "max": 2.0, "step": 0.5, "val": 1.0}, {"key": "s2", "label": "Singular Value s_2 (0 < s_2 <= s_1)", "kind": "range", "min": 0.5, "max": 2.0, "step": 0.5, "val": 1.0}, {"key": "s3", "label": "Singular Value s_3 (0 < s_3 <= s_2)", "kind": "range", "min": 0.25, "max": 1.0, "step": 0.25, "val": 1.0}];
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
      const lines = (function(s, D) { const arr = [s.s1, s.s2, s.s3].sort((a, b) => b - a);
const normS = arr[0];
const detAbs = arr[0] * arr[1] * arr[2];
const isU = (Math.abs(normS - 1) < 1e-12 && Math.abs(detAbs - 1) < 1e-12);
return [
  'Sorted Singular Values (s_1, s_2, s_3) = (' + arr.map(v=>v.toFixed(2)).join(', ') + ')  =>  ||S|| = s_1 = ' + normS.toFixed(2) + ',  |det S| = s_1 s_2 s_3 = ' + detAbs.toFixed(4) + '.',
  isU ? 'Ex 9C.4 both Hold (||S|| = 1 and |det S| = 1)  =>  1 >= s_2 >= s_3 > 0 with 1*s_2*s_3 = 1 forces s_1 = s_2 = s_3 = 1  =>  S is unitary.' : (Math.abs(detAbs - 1) < 1e-12 ? 'Trap: |det S| = 1 holds (volume-preserving), yet ||S|| = ' + normS.toFixed(2) + ' > 1 so S stretches & compresses (not unitary).' : (Math.abs(normS - 1) < 1e-12 ? 'Trap: ||S|| = 1 holds (contraction), yet |det S| = ' + detAbs.toFixed(4) + ' < 1 so S shrinks volume (not unitary).' : 'Neither ||S|| = 1 nor |det S| = 1 holds -> S is not unitary.')),
  'Mechanism (7.69 + 7.88a + 9.60): ||S|| = 1 caps all s_k <= 1, so s_1 … s_n = 1 can hold only when every s_k = 1.'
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
    const fig = document.getElementById('w-9c7-inverse-characteristic-poly-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "z", "label": "Test Nonzero Evaluation Point z in F (Verify q(z) === z^3 p(1/z) / p(0))", "kind": "range", "min": 0.5, "max": 4.0, "step": 0.5, "val": 2.0}];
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
      const lines = (function(s, D) { // Use T with eigenvalues 1, 2, 4: p(z) = (z - 1)(z - 2)(z - 4) = z^3 - 7z^2 + 14z - 8 (p(0) = -8)
// T^{-1} has eigenvalues 1, 1/2, 1/4: q(z) = (z - 1)(z - 0.5)(z - 0.25) = z^3 - 1.75 z^2 + 0.875 z - 0.125
const z = s.z;
const p = x => ((x - 1) * (x - 2) * (x - 4));
const q = x => ((x - 1) * (x - 0.5) * (x - 0.25));
const p0 = p(0); // -8
const lhs = q(z);
const rhs = Math.pow(z, 3) * p(1 / z) / p0;
return [
  'Invertible T on F^3 with p(z) = det(zI - T) = z^3 - 7z^2 + 14z - 8 (p(0) = det(-T) = -8 ≠ 0).',
  'Reciprocal Reversal (1/p(0)) z^3 p(1/z) = (-1/8)(1 - 7z + 14z^2 - 8z^3) = z^3 - (7/4)z^2 + (7/8)z - 1/8 = q(z).',
  'Pointwise Check at z = ' + z.toFixed(2) + ': q(' + z.toFixed(2) + ') = ' + lhs.toFixed(6) + '  ===  z^3 p(1/z) / p(0) = ' + rhs.toFixed(6) + '.'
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
    const fig = document.getElementById('w-9c8-9c11-real-det-sign-and-sqrt-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Real Operator T in L(R^n)", "kind": "select", "val": "ex9c8", "options": [["ex9c8", "Ex 9C.8: Eigenvalue-Free T = [[1, -2], [3, 1]] on R^2 -> Forced det T = 7 > 0"], ["ex9c9", "Ex 9C.9: Even dim = 2 With det T = -5 < 0 (T = [[1, 2], [3, 1]]) -> >= 2 Real Eigenvalues"], ["ex9c10", "Ex 9C.10: Odd dim = 3 (Any Real 3x3 Matrix) -> Odd-Degree det(zI - T) Crosses 0"], ["ex9c11", "Ex 9C.11: T = diag(-2, -3) on R^2 -> det T = +6 > 0, Yet no Real Square Root"]]}];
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
      const lines = (function(s, D) { const rows = {
  ex9c8: [
    'T = [[1, -2], [3, 1]] on R^2: p(z) = det(zI - T) = z^2 - 2z + 7 = (z - 1)^2 + 6 > 0 has no real zeros (no real eigenvalues).',
    'Ex 9C.8 Verified: T_C eigenvalues are 1 + i*sqrt(6) and 1 - i*sqrt(6), so det T = |1 + i*sqrt(6)|^2 = 1 + 6 = 7 > 0.',
    'In any even dimension 2m, non-real complexified eigenvalues pair up with equal multiplicity (Ex 8B.23b), forcing det T = prod |lam_k|^2 > 0.'
  ],
  ex9c9: [
    'T = [[1, 2], [3, 1]] on R^2 (even dim = 2): det T = 1 - 6 = -5 < 0.',
    'Characteristic polynomial p(z) = z^2 - 2z - 5 satisfies p(0) = det T = -5 < 0 while lim_{z->+-inf} p(z) = +inf.',
    'Ex 9C.9 Verified: IVT guarantees a negative eigenvalue 1 - sqrt(6) = -1.4495 < 0 and a positive eigenvalue 1 + sqrt(6) = +3.4495 > 0.'
  ],
  ex9c10: [
    'Odd Dimension n = 2k + 1 on R^n: p(z) = det(zI - T) = z^{2k+1} - (tr T)z^{2k} + … - det T.',
    'As z -> -infinity, p(z) -> -infinity; as z -> +infinity, p(z) -> +infinity.',
    'Ex 9C.10 Verified: Continuity + IVT produces lambda in R with det(lambda I - T) = 0 <=> lambda is a real eigenvalue (9.51, zero minimal-poly machinery needed).'
  ],
  ex9c11: [
    'T(x, y) = (-2x, -3y) on R^2: F = R and det T = (-2)(-3) = +6 > 0.',
    'If R^2 = T, then RT = R^3 = TR forces R to preserve the 1D eigenspace E(-2, T) = span(e_1), so Re_1 = a e_1 => a^2 = -2 (impossible in R).',
    'Ex 9C.11 Verified: det T > 0 is not sufficient for a real square root (negative real eigenvalues must have even multiplicity to pair into 2x2 rotation-scale blocks).' 
  ]
};
return rows[s.case_id]; })(state, D);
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
