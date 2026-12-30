/* Axler, Linear Algebra Done Right 4e, ch01 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH01 || {};
  const tb = document.getElementById('ch01-summary-tbody');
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
    const fig = document.getElementById('w-complex-field-arithmetic');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Re(alpha) = a", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 2}, {"key": "b", "label": "Im(alpha) = b", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 3}, {"key": "beta_sel", "label": "Multiplier beta", "kind": "select", "val": "4_5", "options": [["4_5", "beta = 4 + 5i (Example 1.2)"], ["inv", "beta = 1 / alpha (Multiplicative Inverse 1.5)"], ["omega", "1A.7 & 1A.8 Roots: omega = (-1+sqrt(3)i)/2 & sqrt(i)"]]}];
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
      const lines = (function(s, D) { if (s.beta_sel === 'omega') {
  return [
    'Exercise 1A.7 Cube Root of 1: omega = (-1 + sqrt(3)i)/2 -> omega^2 = (-1 - sqrt(3)i)/2 -> omega^3 = (1 - (-3))/4 = 1.',
    'Exercise 1A.8 Square Roots of i: Solve (c + di)^2 = (c^2 - d^2) + 2cd i = 0 + 1i -> c = d = +/- 1/sqrt(2).',
    'Two Distinct Square Roots of i: +(sqrt(2)/2 + (sqrt(2)/2)i) and -(sqrt(2)/2 + (sqrt(2)/2)i).'
  ];
}
const a = s.a, b = s.b, n2 = a * a + b * b;
if (s.beta_sel === 'inv') {
  if (n2 === 0) return ['alpha = 0 + 0i has no multiplicative inverse (0 * beta = 0 for all beta in C).', 'Additive inverse -alpha = 0 + 0i exists uniquely.', 'Pick a ≠ 0 or b ≠ 0 to compute 1 / (a + bi).'];
  return [
    'alpha = ' + a + ' + (' + b + ')i with a^2 + b^2 = ' + n2 + ' > 0.',
    'Unique Multiplicative Inverse 1/alpha = (a - bi)/(a^2 + b^2) = (' + a + '/' + n2 + ') + (' + (-b) + '/' + n2 + ')i.',
    'Verification: (' + a + ' + ' + b + 'i) * ((' + a + ' - ' + b + 'i)/' + n2 + ') = (' + (a*a) + ' + ' + (b*b) + ')/' + n2 + ' + 0i = 1.'
  ];
}
const c = 4, d = 5;
const re = a * c - b * d, im = a * d + b * c;
return [
  'alpha = ' + a + ' + (' + b + ')i, beta = 4 + 5i.',
  'Product alpha * beta = (ac - bd) + (ad + bc)i = (' + (a*c) + ' - ' + (b*d) + ') + (' + (a*d) + ' + ' + (b*c) + ')i = ' + re + ' + (' + im + ')i.',
  'Additive Inverse -alpha = ' + (-a) + ' + (' + (-b) + ')i (Example 1.2 check at a=2, b=3: -7 + 22i).'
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
    const fig = document.getElementById('w-lists-vs-sets-fn-solver');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Inspect List Equality or F^n Equation", "kind": "select", "val": "ex1a10", "options": [["lists", "Example 1.9: Ordered Lists vs Unordered Sets"], ["ex1a9", "Exercise 1A.9: Solve (4, -3, 1, 7) + 2x = (5, 9, -6, 8) in R^4"], ["ex1a10", "Exercise 1A.10: Test lambda*(2-3i, 5+4i, -6+7i) = (12-5i, 7+22i, -32-9i)"], ["float_field", "Since the Book: IEEE-754 Float64 Non-Associativity Witness"]]}];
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
      const lines = (function(s, D) { const m = {
  lists: [
    'Order Test: List (3, 5) ≠ List (5, 3) (differ in 1st & 2nd coordinates), whereas Set {3, 5} === Set {5, 3}.',
    'Length & Repetition Test: List (4, 4) (length 2) ≠ List (4, 4, 4) (length 3), whereas {4, 4} === {4, 4, 4} === {4}.',
    'Infinite Sequence Warning: (x_1, x_2, ..) lives in F^inf (1.23) and is not a list (lists must have finite length n >= 0).'
  ],
  ex1a9: [
    'Coordinatewise isolation in R^4: 2x = (5, 9, -6, 8) - (4, -3, 1, 7) = (1, 12, -7, 1).',
    'Multiply by scalar 1/2: x = (1/2, 6, -7/2, 1/2) in R^4.',
    'Check: (4 + 2*(1/2), -3 + 2*6, 1 + 2*(-7/2), 7 + 2*(1/2)) = (5, 9, -6, 8) (exact match).'
  ],
  ex1a10: [
    'Coordinate 1 requires lambda = (12 - 5i)/(2 - 3i) = (12 - 5i)(2 + 3i)/13 = (39 + 26i)/13 = 3 + 2i.',
    'Coordinate 2 agrees: (3 + 2i)(5 + 4i) = (15 - 8) + (12 + 10)i = 7 + 22i.',
    'Coordinate 3 contradiction: (3 + 2i)(-6 + 7i) = (-18 - 14) + (21 - 12)i = -32 + 9i ≠ -32 - 9i -> no such lambda exists.'
  ],
  float_field: [
    'In exact R: (1 + 10^-16) + (-1) === 1 + (10^-16 + (-1)) === 10^-16.',
    'In IEEE-754 float64: (1.0 + 1e-16) rounds to 1.0, so (1.0 + 1e-16) - 1.0 evaluates to 0.0.',
    'Whereas 1.0 + (1e-16 - 1.0) evaluates to 1.110223e-16 -> floating-point numbers do not form a field.'
  ]
};
return m[s.mode]; })(state, D);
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
    const fig = document.getElementById('w-axiom-failure-detector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "candidate", "label": "Candidate Set & Operations Over R or C", "kind": "select", "val": "ext_reals", "options": [["fn_fs", "Standard F^n, F^inf & Function Space F^S (1.23-1.25)"], ["empty", "Exercise 1B.4: The Empty Set {} with Empty Operations"], ["ext_reals", "Exercise 1B.6: Extended Reals R U {+inf, -inf}"], ["zero_scale", "Trivial Scaling Trap: u + v usual on R^2, but lambda * v = (0, 0)"], ["complexif", "Exercise 1B.8: Complexification V_C = V x V of Real Space V"]]}];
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
  fn_fs: [
    'Verdict: valid vector space over F (all 6 axiom groups in 1.20 hold).',
    'Additive identity: 0 = (0,..,0) in F^n, all-zeros sequence in F^inf, constant function 0(x) = 0 in F^S.',
    'Generalizes further to V^S (functions from nonempty S into any vector space V, Exercise 1B.7).'
  ],
  empty: [
    'Verdict: not A vector space: fails only one axiom in Definition 1.20: Additive Identity.',
    'Why: Every universal "for all u, v in V" axiom holds vacuously when V is empty.',
    'Only "there exists an element 0 in V" is existential and evaluates to false on the empty set.'
  ],
  ext_reals: [
    'Verdict: not A vector space over R (fails both Associativity of Addition and Distributivity).',
    'Associativity Counterexample: (1 + inf) + (-inf) = inf + (-inf) = 0, whereas 1 + (inf + (-inf)) = 1 + 0 = 1.',
    'Distributivity Counterexample: (-1 + 2) * inf = 1 * inf = inf, whereas (-1)*inf + 2*inf = (-inf) + inf = 0.'
  ],
  zero_scale: [
    'Verdict: not A vector space: fails only Multiplicative Identity (1 * v = v).',
    'Commutativity, associativity, 0, -v, (ab)v = 0 = a(bv), and both distributive laws 0 = 0 + 0 all pass.',
    'Demonstrates why 1 * v = v cannot be omitted from Definition 1.20.'
  ],
  complexif: [
    'Verdict: valid complex vector space V_C over C (generalizing C^n = R^n + i R^n).',
    'Operations: (u_1 + i v_1) + (u_2 + i v_2) = (u_1 + u_2) + i(v_1 + v_2); (a + bi)(u + iv) = (au - bv) + i(av + bu).',
    'Additive identity is 0 + i0; multiplicative identity (1 + 0i)(u + iv) = 1u - 0v + i(1v + 0u) = u + iv.'
  ]
};
return d[s.candidate]; })(state, D);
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
    const fig = document.getElementById('w-subspace-criterion-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "subset", "label": "Candidate Subset U of Ambient Vector Space V", "kind": "select", "val": "cubic_c3", "options": [["hyper_b0", "1.35(a) with b = 0: {(x_1,x_2,x_3,x_4) in F^4 : x_3 = 5 x_4}"], ["hyper_b4", "1C.1(b) Affine Shift: {(x_1,x_2,x_3) in F^3 : x_1 + 2x_2 + 3x_3 = 4}"], ["cone_xyz", "1C.1(c) Coordinate-Plane Union: {(x_1,x_2,x_3) in F^3 : x_1 x_2 x_3 = 0}"], ["r2_in_c2", "1C.5 Field Mismatch: R^2 inside Complex Vector Space C^2 (F = C)"], ["cubic_c3", "1C.6(a) vs (b): {(a, b, c) : a^3 = b^3} in R^3 vs in C^3"]]}];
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
  hyper_b0: [
    'Check 1 (0 in U): 0 = 5*0 -> (0,0,0,0) in U (pass).',
    'Checks 2 & 3 (+ and *F): u_3=5u_4 & w_3=5w_4 -> u_3+w_3 = 5(u_4+w_4) and a*u_3 = 5(a*u_4) (pass).',
    'Verdict: subspace of F^4 (1.35a & 1C.4 show b = 0 is both necessary and sufficient).'
  ],
  hyper_b4: [
    'Check 1 (0 in U): 0 + 2(0) + 3(0) = 0 ≠ 4 -> (0, 0, 0) is not in U (fails immediately).',
    'Also fails addition (4 + 4 = 8 ≠ 4) and scalar multiplication (0 * u -> 0 ≠ 4).',
    'Verdict: not A subspace of F^3 (it is a shifted affine translate, Chapter 3E).'
  ],
  cone_xyz: [
    'Check 1 (0 in U): 0*0*0 = 0 (pass) | Check 3 (scalar mult): (a x_1)(a x_2)(a x_3) = a^3(0) = 0 (pass).',
    'Check 2 (addition): u = (1, 1, 0) in U and w = (0, 0, 1) in U, yet u + w = (1, 1, 1) has 1*1*1 = 1 ≠ 0 (fail).',
    'Verdict: not A subspace of F^3 (illustrates Exercise 1C.8: scalar-closed cone failing addition).'
  ],
  r2_in_c2: [
    'Checks 1 & 2: (0, 0) in R^2 and real pairs add to real pairs (pass).',
    'Check 3 (scalar mult over F = C): Take scalar a = i in C and u = (1, 0) in R^2 -> i*(1, 0) = (i, 0) not in R^2 (fail).',
    'Verdict: not A subspace of the complex vector space C^2 (even though R^2 is a real subspace when F = R).'
  ],
  cubic_c3: [
    'Over F = R (1C.6a): t -> t^3 is strictly increasing bijection on R, so a^3 = b^3 <=> a = b -> subspace of R^3.',
    'Over F = C (1C.6b): Let omega = (-1 + sqrt(3)i)/2 (omega^3 = 1). Both (1, 1, 0) and (1, omega, 0) lie in U.',
    'Yet sum (2, 1 + omega, 0) has 2^3 = 8 while (1 + omega)^3 = -1 ≠ 8 -> not A subspace of C^3.'
  ]
};
return info[s.subset]; })(state, D);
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
    const fig = document.getElementById('w-direct-sum-decomposer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case", "label": "Subspace Decomposition Scenario", "kind": "select", "val": "ex144", "options": [["ex138", "Example 1.38 (F^4): U={(x,x,y,y)} + W={(x,x,x,y)} (Non-Direct)"], ["ex142", "Example 1.42 (F^3): U={(x,y,0)} (+) W={(0,0,z)} (Direct Sum)"], ["ex144", "Example 1.44 (F^3): 3-Subspace Pairwise-{0} Trap V_1 + V_2 + V_3"], ["ex1c24", "Exercise 1C.24 (R^R): Even & Odd Functions R^R = V_e (+) V_o"]]}];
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
      const lines = (function(s, D) { const c = {
  ex138: [
    'Sum Description: U + W = {(x, x, y, z) in F^4} via (x,x,y,z) = (x,x,y,y) + (0,0,0,z-y).',
    'Intersection Test (1.46): U cap W = {(t, t, t, t) : t in F} ≠ {0} (e.g. (1,1,1,1) + (-1,-1,-1,-1) = 0).',
    'Verdict: not a direct sum (to get F^4 = U (+) W in 1C.20, choose complement W_comp = {(a, 0, b, 0)}).'
  ],
  ex142: [
    'Span Check: Every (x, y, z) in F^3 decomposes as (x, y, 0) + (0, 0, z) with (x,y,0) in U and (0,0,z) in W.',
    'Two-Subspace Test (1.46): v in U cap W forces last coord = 0 and first two coords = 0 -> v = (0,0,0).',
    'Verdict: direct sum F^3 = U (+) W (every vector has a unique decomposition).'
  ],
  ex144: [
    'Subspaces: V_1 = {(x,y,0)}, V_2 = {(0,0,z)}, V_3 = {(0,y,y)} -> pairwise V_1 cap V_2 = V_1 cap V_3 = V_2 cap V_3 = {0}.',
    'Zero Test (1.45) fails: (0, 1, 0) + (0, 0, 1) + (0, -1, -1) = (0, 0, 0) with nonzero vectors in V_1, V_2, V_3.',
    'Verdict: not a direct sum: proves Theorem 1.46 applies only to m = 2 subspaces, never m >= 3.'
  ],
  ex1c24: [
    'Existence (Sum): Any f in R^R splits as f(x) = f_e(x) + f_o(x) with f_e(x) = (f(x)+f(-x))/2 in V_e and f_o(x) = (f(x)-f(-x))/2 in V_o.',
    'Uniqueness (1.46): If g in V_e cap V_o, then g(-x) = g(x) and g(-x) = -g(x) -> 2 g(x) = 0 -> g(x) = 0 for all x in R.',
    'Verdict: direct sum R^R = V_e (+) V_o (relies on 1 + 1 = 2 ≠ 0 so division by 2 is valid).'
  ]
};
return c[s.case]; })(state, D);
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
