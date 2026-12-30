/* Axler, Linear Algebra Done Right 4e, ch02x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02X3 || {};
  const tb = document.getElementById('ch02x3-summary-tbody');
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
    const fig = document.getElementById('w-2b3-2b4-complement-builder');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prob", "label": "Subspace System", "kind": "select", "val": "2b3", "options": [["2b3", "2B.3 in R^5: U = {x_1 = 3x_2 and x_3 = 7x_4}, W = {(a, 0, b, 0, 0)}"], ["2b4", "2B.4 in C^5: U = {6z_1 = z_2 and z_3 + 2z_4 + 3z_5 = 0}, W = {(0, a, b, 0, 0)}"]]}, {"key": "s1", "label": "Sample Coordinate 1 (x_1 or z_1)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 4}, {"key": "s2", "label": "Sample Coordinate 2 (x_2 or z_2)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const c1 = s.s1, c2 = s.s2;
if (s.prob === '2b3') {
  const x3 = 5, x4 = 1, x5 = -2;
  const u = [3 * c2, c2, 7 * x4, x4, x5];
  const w = [c1 - 3 * c2, 0, x3 - 7 * x4, 0, 0];
  return [
    'Test Vector v in R^5: (' + c1 + ', ' + c2 + ', 5, 1, -2).',
    'Unique U-part (in span((3,1,0,0,0),(0,0,7,1,0),(0,0,0,0,1))): u = (' + u.join(', ') + ') [check x_1=3x_2, x_3=7x_4].',
    'Unique W-part (in span(e_1, e_3)): w = (' + w.join(', ') + ') -> u + w === v and U cap W === {0}.'
  ];
}
const z3 = 2, z4 = 1, z5 = -1;
const u = [c1, 6 * c1, -2 * z4 - 3 * z5, z4, z5];
const w = [0, c2 - 6 * c1, z3 - (-2 * z4 - 3 * z5), 0, 0];
return [
  'Test Vector v in C^5: (' + c1 + ', ' + c2 + ', 2, 1, -1).',
  'Unique U-part (in span((1,6,0,0,0),(0,0,-2,1,0),(0,0,-3,0,1))): u = (' + u.join(', ') + ') [check 6z_1=z_2, z_3+2z_4+3z_5=0].',
  'Unique W-part (in span(e_2, e_3)): w = (' + w.join(', ') + ') -> u + w === v and U cap W === {0}.'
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
    const fig = document.getElementById('w-2b6-2b8-counterexample-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "trap", "label": "Select Misconception to Refute", "kind": "select", "val": "2b6", "options": [["2b6", "2B.6 Fallacy: 'A basis of P_3(F) must contain a polynomial of degree 2'"], ["2b8", "2B.8 Fallacy: 'Basis vectors of V lying inside U automatically span U'"]]}, {"key": "a2", "label": "Target Coefficient a_2 (of z^2 or e_3+e_4)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const a = s.a2;
if (s.trap === '2b6') {
  return [
    'Counterexample Basis of P_3(F): p_0 = 1 (deg 0), p_1 = z (deg 1), p_2 = z^3 + z^2 (deg 3), p_3 = z^3 (deg 3).',
    'None of p_0, p_1, p_2, p_3 has degree 2, yet top-degree cancellation p_2 - p_3 = z^2 synthesizes degree 2.',
    'Unique Expansion of 1 + 2z + (' + a + ')z^2 + 5z^3: 1*p_0 + 2*p_1 + (' + a + ')*p_2 + (' + (5 - a) + ')*p_3.'
  ];
}
return [
  'Counterexample in V = F^4 (standard basis e_1, e_2, e_3, e_4): let U = span(e_1, e_2, e_3 + e_4).',
  'Check 2B.8 Hypotheses: e_1 in U, e_2 in U, e_3 = (0,0,1,0) not in U (1 ≠ 0), e_4 = (0,0,0,1) not in U (0 ≠ 1).',
  'Failure of Conclusion: u = (0, 0, ' + a + ', ' + a + ') lies in U, yet for a ≠ 0 it does not lie in span(e_1, e_2) = {(x, y, 0, 0)}.'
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
    const fig = document.getElementById('w-2b10-2b11-basis-concat-complexif');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "topic", "label": "Select Structural Theorem", "kind": "select", "val": "2b11", "options": [["2b1", "2B.1: Spaces With Exactly One Basis (Over R/C vs Finite Field F_2)"], ["2b10", "2B.10: Basis Concatenation Across V = U (+) W (Previewing dim(U(+)W) = dim U + dim W)"], ["2b11", "2B.11: Real Basis v_1.v_n of V Remains a Complex Basis of V_C"]]}];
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
      const lines = (function(s, D) { const t = {
  '2b1': [
    'Under Axler\'s standing rule F in {R, C}: only the zero vector space {0} has a unique basis, namely the empty list ().',
    'Proof for V ≠ {0}: Inf-dim V has 0 bases; fin-dim V ≠ {0} has a basis v_1.v_n (n >= 1, v_1 ≠ 0), and 2v_1, v_2.v_n is a 2nd distinct basis.',
    'Bonus General-Field Note: Over F_2 = {0, 1}, the only nonzero scalar is 1, so 1-dim F_2^1 = {0, v_1} also has unique basis (v_1) (for dim >= 2, (v_1, v_2) ≠ (v_2, v_1)).'
  ],
  '2b10': [
    'Given V = U (+) W, basis u_1.u_m of U, and basis w_1.w_n of W: concatenate B = (u_1.u_m, w_1.w_n) of length m + n.',
    'Every v in V decomposes uniquely as u + w (1.41), and u, w decompose uniquely on u_1.u_m and w_1.w_n (2.28).',
    'Hence every v in V has a unique expansion sum a_j u_j + sum b_k w_k -> B is a basis of V (2.28).'
  ],
  '2b11': [
    'Identify v_k in V with v_k + i*0 in V_C. For complex scalars c_k = a_k + i*b_k (a_k, b_k in R):',
    'sum (a_k + i b_k)(v_k + i 0) = (sum a_k v_k) + i*(sum b_k v_k) by Definition of V_C (Exercise 1B.8).',
    'Matching u + i*w equates real part u = sum a_k v_k and imaginary part w = sum b_k v_k -> unique (a_k, b_k) by 2.28 on V.'
  ]
};
return t[s.topic]; })(state, D);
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
