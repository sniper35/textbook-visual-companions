/* Axler, Linear Algebra Done Right 4e, ch05x6 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X6 || {};
  const tb = document.getElementById('ch05x6-summary-tbody');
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
    const fig = document.getElementById('w-5c2-5c3-upper-triangular-algebra-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a1", "label": "A_{1,1} (nonzero)", "kind": "select", "val": "2", "options": [["2", "A_{1,1} = 2"], ["-4", "A_{1,1} = -4"], ["5", "A_{1,1} = 5"]]}, {"key": "a12", "label": "Superdiagonal Entry A_{1,2}", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 3}, {"key": "b1", "label": "B_{1,1} (with A_{2,2}=4, B=[[B_{1,1}, -2], [0, 3]])", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { const a11 = Number(s.a1), a12 = s.a12, a22 = 4, b11 = s.b1, b12 = -2, b22 = 3;
const ab12 = a11 * b12 + a12 * b22;
const inv12 = -a12 / (a11 * a22);
return [
  'A = [[' + a11 + ', ' + a12 + '], [0, 4]] and B = [[' + b11 + ', -2], [0, 3]]:',
  'Ex 5C.2 Sum & Product: A + B = [[' + (a11 + b11) + ', ' + (a12 - 2) + '], [0, 7]] (diag ' + (a11+b11) + ', 7) | A B = [[' + (a11*b11) + ', ' + ab12 + '], [0, 12]] (diag ' + (a11*b11) + ', 12).',
  'Ex 5C.3 Inverse A^{-1}: [[1/' + a11 + ', ' + inv12.toFixed(4) + '], [0, 1/4]] (stays upper-triangular with diagonal 1/A_{1,1} = ' + (1/a11).toFixed(4) + ', 1/A_{2,2} = 0.2500).'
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
    const fig = document.getElementById('w-5c7-5c8-local-minpoly-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "vec", "label": "Choose Vector v in F^4 for Ex 5.43 Operator (minpoly = (z^2 + 1)(z - 3)^2)", "kind": "select", "val": "rot", "options": [["rot", "v = (0, 0, 1, 0) = e_3: Lies in E(3, T) -> deg p_v = 1"], ["jord", "v = (0, 0, 0, 1) = e_4: Generalized 3-vector -> deg p_v = 2"], ["full", "v = (1, 0, 0, 1) = e_1 + e_4: Excites Both Blocks -> deg p_v = 4"]]}];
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
  rot: [
    'Vector v = e_3 = (0, 0, 1, 0): Te_3 = 3e_3, so (T - 3I)v = 0 and v ≠ 0.',
    'Local Minimal Polynomial (5C.7a): p_v(z) = z - 3 (degree 1).',
    'Divisibility Check (5C.7b): (z - 3) divides minpoly(T) = (z^2 + 1)(z - 3)^2.'
  ],
  jord: [
    'Vector v = e_4 = (0, 0, 0, 1): Te_4 = e_3 + 3e_4 => (T - 3I)e_4 = e_3 ≠ 0, and (T - 3I)^2 e_4 = 0.',
    'Local Minimal Polynomial (5C.7a): p_v(z) = (z - 3)^2 (degree 2).',
    'Divisibility Check (5C.7b): (z - 3)^2 divides minpoly(T) = (z^2 + 1)(z - 3)^2.'
  ],
  full: [
    'Vector v = e_1 + e_4 = (1, 0, 0, 1): Te_1 = e_2 + 2e_3 couples the z^2 + 1 block with the (z - 3)^2 block.',
    'Local Minimal Polynomial (5C.7a): p_v(z) = (z^2 + 1)(z - 3)^2 === minpoly(T) (degree 4).',
    'Analog of Ex 5C.8: Any v ≠ 0 with (T^2 + 2T + 2I)v = 0 forces p_v | (z^2 + 2z + 2), injecting nonreal roots -1 +- i into minpoly(T).'
  ]
};
return d[s.vec]; })(state, D);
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
    const fig = document.getElementById('w-5c10-5c14-flag-reversal-and-splicing');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "view", "label": "Select Structural Construction", "kind": "select", "val": "lower", "options": [["lower", "5C.10-5C.11: Reversing Upper-Triangular Basis u_1, .., u_n to Lower-Triangular v_k = u_{n+1-k}"], ["splice", "5C.12-5C.13: Two-Way Equivalence T Upper-Tri <=> T|_U and T/U Upper-Tri"], ["dual", "5C.14: Dual Equivalence T Upper-Tri on V <=> T' Upper-Tri on V'"]]}];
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
  lower: [
    'Upper-Triangular Flag (5.39): span(u_1) <= span(u_1, u_2) <= .. <= span(u_1, .., u_n) are all T-invariant.',
    'Reverse Basis Order: set v_1 = u_n, v_2 = u_{n-1}, .., v_n = u_1.',
    'Suffix Flag (5C.10): span(v_k, .., v_n) = span(u_1, .., u_{n+1-k}) is T-invariant for all k => M(T, v) is lower-triangular.'
  ],
  splice: [
    'Why Upper-Triangularity Lifts From (T|_U, T/U) to T (5C.13): minpoly(T) divides minpoly(T|_U) * minpoly(T/U) (Ex 5B.25b).',
    'Product of degree-1 factors * product of degree-1 factors is still a product of degree-1 factors (repeats allowed in 5.44.).',
    'Contrast Ex 5D.19: Diagonalizability requires distinct factors (5.62), which fails when (z - c) * (z - c) creates (z - c)^2.'
  ],
  dual: [
    'Minimal-Polynomial Proof (5C.14): minpoly(T\') === minpoly(T) (Ex 5B.28), so 5.44 gives equivalence immediately.',
    'Matrix Proof: M(T, v) = A upper-triangular => M(T\', phi) = A^t lower-triangular (3.132) => reverse dual basis phi_n, .., phi_1 is upper-triangular.',
    'Holds over both R and C without any extra hypotheses.'
  ]
};
return info[s.view]; })(state, D);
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
