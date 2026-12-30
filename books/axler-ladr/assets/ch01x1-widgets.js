/* Axler, Linear Algebra Done Right 4e, ch01x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH01X1 || {};
  const tb = document.getElementById('ch01x1-summary-tbody');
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
    const fig = document.getElementById('w-1a6-1a8-inverse-roots-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "prob", "label": "Select Complex Field Exercise", "kind": "select", "val": "1a8", "options": [["1a5_6", "1A.5 & 1A.6: Unique Additive & Multiplicative Inverses of alpha = a + bi"], ["1a7", "1A.7: Step-by-Step Cube Verification of omega = (-1 + sqrt(3)i) / 2"], ["1a8", "1A.8: Exact Derivation of Both Square Roots of i"]]}, {"key": "a", "label": "Real Part a (for 1A.5-1A.6)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}, {"key": "b", "label": "Imaginary Part b (for 1A.5-1A.6)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -2}];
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
      const lines = (function(s, D) { if (s.prob === '1a7') {
  return [
    '1A.7 Target: omega = -1/2 + (sqrt(3)/2) i.',
    'Step 1 (Square): omega^2 = (-1/2)^2 - (sqrt(3)/2)^2 + 2(-1/2)(sqrt(3)/2) i = -1/2 - (sqrt(3)/2) i (complex conjugate of omega).',
    'Step 2 (Cube): omega^3 = omega^2 * omega = (-1/2)^2 - (-(sqrt(3)/2)^2 * (-1)).. = 1/4 + 3/4 + 0i = 1 (verified exact).'
  ];
}
if (s.prob === '1a8') {
  return [
    '1A.8 System for (c + di)^2 = i (c, d in R): Re -> c^2 - d^2 = 0; Im -> 2cd = 1.',
    'From 2cd = 1 > 0, c and d have equal sign, so c^2 = d^2 forces d = c -> 2c^2 = 1 -> c = +/- sqrt(2)/2.',
    'Both Roots: z_1 = sqrt(2)/2 + (sqrt(2)/2)i and z_2 = -sqrt(2)/2 - (sqrt(2)/2)i (squaring either gives (1/2 - 1/2) + 2(1/2)i = i).'
  ];
}
const n2 = s.a * s.a + s.b * s.b;
return [
  '1A.5 Unique Additive Inverse of alpha = ' + s.a + ' + (' + s.b + ')i: beta_add = ' + (-s.a) + ' + (' + (-s.b) + ')i (alpha + beta_add = 0).',
  n2 === 0 ? '1A.6 Multiplicative Inverse: alpha = 0 is excluded by hypothesis alpha ≠ 0.' : '1A.6 Unique Multiplicative Inverse: beta_mul = (' + s.a + '/' + n2 + ') + (' + (-s.b) + '/' + n2 + ')i.',
  'Uniqueness Law: Any second inverse beta\' satisfies beta\' = beta\' * (alpha * beta) = (beta\' * alpha) * beta = 1 * beta = beta.'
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
    const fig = document.getElementById('w-1a9-1a10-coordinate-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c3_im", "label": "1A.10 Right-Hand 3rd Coordinate Imaginary Part (-32 + k*i; Book has k = -9)", "kind": "select", "val": "-9", "options": [["-9", "Book 1A.10 Target: -32 - 9i (Inconsistent -> No lambda)"], ["9", "Modified Consistent Target: -32 + 9i (Consistent with lambda = 3 + 2i)"]]}];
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
      const lines = (function(s, D) { const k = Number(s.c3_im);
const ok = (k === 9);
return [
  '1A.9 R^4 Solution: (4, -3, 1, 7) + 2x = (5, 9, -6, 8) => 2x = (1, 12, -7, 1) => x = (1/2, 6, -7/2, 1/2).',
  '1A.10 C^3 Ratios: Slot 1 gives (12 - 5i)/(2 - 3i) = 3 + 2i; Slot 2 gives (7 + 22i)/(5 + 4i) = 3 + 2i.',
  '1A.10 Slot 3 Test: (3 + 2i)(-6 + 7i) = -32 + 9i vs RHS (-32 + (' + k + ')i) -> ' + (ok ? 'Matches (lambda = 3 + 2i works).' : 'Mismatch (-32 + 9i ≠ -32 - 9i, proving no lambda in C exists).')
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
    const fig = document.getElementById('w-1a11-1a15-fn-axiom-verifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Exercise Proof Structure", "kind": "select", "val": "1a14", "options": [["1a11", "1A.11: (x + y) + z = x + (y + z) in F^n"], ["1a12", "1A.12: (ab)x = a(bx) in F^n"], ["1a13", "1A.13: 1x = x in F^n"], ["1a14", "1A.14: lambda(x + y) = lambda x + lambda y in F^n"], ["1a15", "1A.15: (a + b)x = ax + bx in F^n"]]}];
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
      const lines = (function(s, D) { const p = {
  '1a11': [
    'LHS: (x + y) + z = ((x_1 + y_1, .., x_n + y_n)) + (z_1, .., z_n) = ((x_1 + y_1) + z_1, .., (x_n + y_n) + z_n) by Def 1.13.',
    'Bridge in F: For each k = 1.n, (x_k + y_k) + z_k = x_k + (y_k + z_k) by associativity of addition in F (1.3).',
    'RHS: (x_1 + (y_1 + z_1), .., x_n + (y_n + z_n)) = (x_1, .., x_n) + (y_1 + z_1, .., y_n + z_n) = x + (y + z).'
  ],
  '1a12': [
    'LHS: (ab)x = ((ab)x_1, .., (ab)x_n) by Definition 1.18 of scalar multiplication in F^n.',
    'Bridge in F: For each k = 1.n, (ab)x_k = a(b x_k) by associativity of multiplication in F (1.3).',
    'RHS: (a(b x_1), .., a(b x_n)) = a(b x_1, .., b x_n) = a(bx) by Definition 1.18 applied twice.'
  ],
  '1a13': [
    'LHS: 1x = 1(x_1, .., x_n) = (1 * x_1, .., 1 * x_n) by Definition 1.18.',
    'Bridge in F: For each k = 1.n, 1 * x_k = x_k by the multiplicative identity property of 1 in F (1.3).',
    'RHS: (x_1, .., x_n) = x, establishing 1x = x for every list x in F^n.'
  ],
  '1a14': [
    'LHS: lambda(x + y) = lambda(x_1 + y_1, .., x_n + y_n) = (lambda(x_1 + y_1), .., lambda(x_n + y_n)) by Defs 1.13 & 1.18.',
    'Bridge in F: For each k = 1.n, lambda(x_k + y_k) = lambda x_k + lambda y_k by distributivity in F (1.3).',
    'RHS: (lambda x_1 + lambda y_1, ..) = (lambda x_1, ..) + (lambda y_1, ..) = lambda x + lambda y.'
  ],
  '1a15': [
    'LHS: (a + b)x = ((a + b)x_1, .., (a + b)x_n) by Definition 1.18.',
    'Bridge in F: For each k = 1.n, (a + b)x_k = a x_k + b x_k by distributivity & commutativity in F (1.3).',
    'RHS: (a x_1 + b x_1, .., a x_n + b x_n) = (a x_1, .., a x_n) + (b x_1, .., b x_n) = ax + bx.'
  ]
};
return p[s.ex]; })(state, D);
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
