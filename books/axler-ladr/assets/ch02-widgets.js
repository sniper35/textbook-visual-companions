/* Axler, Linear Algebra Done Right 4e, ch02 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH02 || {};
  const tb = document.getElementById('ch02-summary-tbody');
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
    const fig = document.getElementById('w-span-ldl-inspector');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case", "label": "Select Section 2A Diagnostic", "kind": "select", "val": "ex221", "options": [["ex23", "Example 2.3/2.5: Test (17, -4, b_3) in span((2, 1, -3), (1, -2, 4))"], ["ex2a5", "Exercise 2A.5: Parameter t in (3, 1, 4), (2, -3, 5), (5, 9, t)"], ["ex218", "Example 2.18 / 2A.6: Parameter c in (2, 3, 1), (1, -1, 2), (7, 3, c)"], ["ex221", "Example 2.21: Smallest k in LDL for (1,2,3), (6,5,4), (15,16,17), (8,9,7)"]]}, {"key": "param", "label": "Third-Coordinate Parameter (b_3 / t / c)", "kind": "range", "min": 0, "max": 10, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const p = s.param;
if (s.case === 'ex23') {
  const hit = (p === 2);
  return [
    'Coords 1 & 2 force unique weights: 2a_1 + a_2 = 17, a_1 - 2a_2 = -4 => a_1 = 6, a_2 = 5.',
    'Coord 3 predicted by span: 6*(-3) + 5*(4) = -18 + 20 = 2 vs slider b_3 = ' + p + '.',
    hit ? 'Verdict: in span: (17, -4, 2) = 6*(2, 1, -3) + 5*(1, -2, 4).' : 'Verdict: not in span: 3rd slot residual is ' + (p - 2) + ' ≠ 0.'
  ];
}
if (s.case === 'ex2a5') {
  const hit = (p === 2);
  return [
    'Solve a_1*(3, 1) + a_2*(2, -3) = (5, 9) => 3a_1 + 2a_2 = 5, a_1 - 3a_2 = 9 => a_1 = 3, a_2 = -2.',
    'Required 3rd coordinate for dependence: t = 3*(4) + (-2)*(5) = 12 - 10 = 2 (slider t = ' + p + ').',
    hit ? 'Verdict at t = 2: linearly dependent via 3*(3,1,4) - 2*(2,-3,5) - 1*(5,9,2) = (0,0,0).' : 'Verdict at t = ' + p + ': linearly independent in R^3 (basis of R^3 by 2.38).'
  ];
}
if (s.case === 'ex218') {
  const hit = (p === 8);
  return [
    'Solve a_1*(2, 3) + a_2*(1, -1) = (7, 3) => 2a_1 + a_2 = 7, 3a_1 - a_2 = 3 => a_1 = 2, a_2 = 3.',
    'Required 3rd coordinate for dependence: c = 2*(1) + 3*(2) = 8 (slider c = ' + p + ').',
    hit ? 'Verdict at c = 8: linearly dependent via 2*(2,3,1) + 3*(1,-1,2) - 1*(7,3,8) = (0,0,0).' : 'Verdict at c = ' + p + ': linearly independent in F^3.'
  ];
}
return [
  'k = 1 test: v_1 = (1, 2, 3) ≠ (0, 0, 0) -> v_1 not in span(()) = {0}.',
  'k = 2 test: v_2 = (6, 5, 4) is not a scalar multiple of (1, 2, 3) (ratios 6, 5/2, 4/3 disagree).',
  'k = 3 hit (smallest k): v_3 = (15, 16, 17) = 3*(1, 2, 3) + 2*(6, 5, 4) in span(v_1, v_2); dropping v_3 preserves span.'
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
    const fig = document.getElementById('w-steinitz-exchange-stepper');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "step", "label": "Exchange Step k (Inserting u_1=(1,2), u_2=(3,5) Into Spanning w_1=(1,0), w_2=(2,0), w_3=(0,1) of F^2)", "kind": "range", "min": 0, "max": 2, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const st = [
  [
    'Initial State (Step 0): Independent list U = [(1,2), (3,5)] (m = 2); Spanning list B_0 = [w_1=(1,0), w_2=(2,0), w_3=(0,1)] (n = 3).',
    'Goal of Theorem 2.22: Insert u_1, then u_2 into B while ejecting one w per step so length stays n = 3 and B still spans F^2.',
    'Advance slider to Step 1 to prepend u_1 = (1, 2) and invoke the Linear Dependence Lemma (2.19).'
  ],
  [
    'Step 1: Prepend u_1=(1,2) -> [(1,2), (1,0), (2,0), (0,1)] (length 4, dependent). First redundant vector is w_2 = (2,0) = 2*w_1.',
    'The Linear Dependence Lemma only promises some w in the span of the vectors before it: w_2=(2,0) lies in span(u_1, w_1), and so does w_3=(0,1) = (u_1 - w_1)/2. We remove the first one, w_2.',
    'Eject w_2=(2,0) -> New length-3 spanning list B_1 = [u_1=(1,2), w_1=(1,0), w_3=(0,1)].'
  ],
  [
    'Step 2: Insert u_2=(3,5) right after u_1 -> [u_1=(1,2), u_2=(3,5), w_1=(1,0), w_3=(0,1)] (length 4, dependent).',
    'Because u_1, u_2 is independent, neither u_1 nor u_2 lies in preceding span; w_1 = -5*u_1 + 2*u_2 lies in span(u_1, u_2).',
    'Eject w_1 -> B_2 = [u_1=(1,2), u_2=(3,5), w_3=(0,1)] (length 3, spans F^2). All m = 2 u\'s inserted => m = 2 <= n = 3.'
  ]
];
return st[s.step]; })(state, D);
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
    const fig = document.getElementById('w-basis-reduction-extension-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "workflow", "label": "Constructive Section 2B Procedure", "kind": "select", "val": "ex2b3", "options": [["red230", "Theorem 2.30 Reduction: (1,2), (3,6), (4,7), (5,9) in F^2"], ["ext232", "Theorem 2.32 Extension: (2,3,4), (9,6,8) + e_1, e_2, e_3 in F^3"], ["ex2b3", "Exercise 2B.3 (R^5): U = {x_1 = 3x_2, x_3 = 7x_4} -> Basis + R^5 = U (+) W"], ["ex2b4", "Exercise 2B.4 (C^5): U = {6z_1 = z_2, z_3+2z_4+3z_5 = 0} -> Basis + C^5 = U (+) W"]]}];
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
      const lines = (function(s, D) { const w = {
  red230: [
    'Scan: v_1=(1,2) ≠ 0 [keep]; v_2=(3,6) = 3*v_1 [drop]; v_3=(4,7) not multiple of v_1 [keep]; v_4=(5,9) = v_1 + v_3 [drop].',
    'Output Basis of F^2: (1, 2), (4, 7) (length 2 = dim F^2).',
    'Computational note: Exact Q arithmetic drops (3,6) & (5,9) cleanly; in float64 use SVD/RRQR tolerance.'
  ],
  ext232: [
    'Concatenate u_1=(2,3,4), u_2=(9,6,8), e_1=(1,0,0), e_2=(0,1,0), e_3=(0,0,1) and run Theorem 2.30.',
    'Notice e_1 = -0.4*u_1 + 0.2*u_2 lies in span(u_1, u_2) [drop e_1]; e_2=(0,1,0) is outside span(u_1,u_2) [keep e_2]; then [drop e_3].',
    'Extended Basis of F^3: (2, 3, 4), (9, 6, 8), (0, 1, 0) (matches Book p. 41 verbatim).'
  ],
  ex2b3: [
    '(a) Free parameters (x_2, x_4, x_5) give Basis of U: u_1=(3,1,0,0,0), u_2=(0,0,7,1,0), u_3=(0,0,0,0,1) (dim U = 3).',
    '(b) Append e_1.e_5 and reduce via 2.30 -> Extended Basis of R^5: u_1, u_2, u_3, e_1=(1,0,0,0,0), e_3=(0,0,1,0,0).',
    '(c) Direct-Sum Complement (2.33): W = span(e_1, e_3) = {(a, 0, b, 0, 0) : a, b in R} satisfies R^5 = U (+) W.'
  ],
  ex2b4: [
    '(a) Free parameters (z_1, z_4, z_5) with z_3 = -2z_4 - 3z_5 give Basis of U: u_1=(1,6,0,0,0), u_2=(0,0,-2,1,0), u_3=(0,0,-3,0,1).',
    '(b) Append e_1.e_5 and reduce via 2.30 -> Extended Basis of C^5: u_1, u_2, u_3, e_1=(1,0,0,0,0), e_3=(0,0,1,0,0).',
    '(c) Direct-Sum Complement (2.33): W = span(e_1, e_3) = {(a, 0, b, 0, 0) : a, b in C} satisfies C^5 = U (+) W.'
  ]
};
return w[s.workflow]; })(state, D);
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
    const fig = document.getElementById('w-polynomial-subspace-dim-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "sub", "label": "Select Polynomial Subspace U", "kind": "select", "val": "ex2c6", "options": [["ex241", "Example 2.41 in P_3(R): U = {p in P_3(R) : p'(5) = 0}"], ["ex2c3", "Exercise 2C.3 in P_4(F): U = {p in P_4(F) : p(6) = 0}"], ["ex2c4", "Exercise 2C.4 in P_4(R): U = {p in P_4(R) : p''(6) = 0}"], ["ex2c5", "Exercise 2C.5 in P_4(F): U = {p in P_4(F) : p(2) = p(5)}"], ["ex2c6", "Exercise 2C.6 in P_4(F): U = {p in P_4(F) : p(2) = p(5) = p(6)}"], ["ex2c7", "Exercise 2C.7 in P_4(R): U = {p in P_4(R) : int_{-1}^1 p = 0}"]]}];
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
  ex241: [
    'Ambient dim P_3(R) = 4 | Basis of U (dim 3): 1, (x - 5)^2, (x - 5)^3.',
    'Dimension squeeze: 3 independent polynomials in U, while x not in U (since (x)\'(5) = 1 ≠ 0) forces dim U = 3 by 2.37 & 2.39.',
    'Direct-Sum Complement W: span(x - 5) (or span(x)) -> P_3(R) = U (+) W.'
  ],
  ex2c3: [
    'Ambient dim P_4(F) = 5 | Taylor shift around z = 6 gives Basis of U (dim 4): z - 6, (z - 6)^2, (z - 6)^3, (z - 6)^4.',
    'Extension to P_4(F): adjoin constant polynomial 1 (since 1(6) = 1 ≠ 0).',
    'Complement W = span(1) (constant polynomials): every p(z) = [p(z) - p(6)] + p(6) splits into U (+) W.'
  ],
  ex2c4: [
    'Ambient dim P_4(R) = 5 | Basis of U (dim 4): 1, x - 6, (x - 6)^3, (x - 6)^4 (all have 2nd derivative 0 at x = 6).',
    'Extension to P_4(R): adjoin (x - 6)^2 (whose 2nd derivative at 6 is 2 ≠ 0).',
    'Complement W = span((x - 6)^2) -> P_4(R) = U (+) W.'
  ],
  ex2c5: [
    'Ambient dim P_4(F) = 5 | Basis of U (dim 4): 1, (z - 2)(z - 5), z(z - 2)(z - 5), z^2(z - 2)(z - 5) (degrees 0, 2, 3, 4).',
    'Extension to P_4(F): adjoin z (since 2 ≠ 5 => z not in U).',
    'Complement W = span(z) -> P_4(F) = U (+) W.'
  ],
  ex2c6: [
    'Ambient dim P_4(F) = 5 | Two independent conditions p(2)=p(5) and p(2)=p(6) cut dim U down to 3.',
    'Basis of U (dim 3): 1, (z - 2)(z - 5)(z - 6), z(z - 2)(z - 5)(z - 6) (degrees 0, 3, 4).',
    'Extend by z, z^2 -> Complement W = span(z, z^2) (dim W = 2; check U cap W = {0} via root count on az + bz^2 = c).'
  ],
  ex2c7: [
    'Ambient dim P_4(R) = 5 | Odd powers vanish on [-1, 1] and even powers shift by mean: Basis of U (dim 4) is x, x^3, x^2 - 1/3, x^4 - 1/5.',
    'Extension to P_4(R): adjoin 1 (since int_{-1}^1 1 dx = 2 ≠ 0).',
    'Complement W = span(1) -> every p splits as (p - (1/2) int_{-1}^1 p) + (1/2) int_{-1}^1 p in U (+) W.'
  ]
};
return d[s.sub]; })(state, D);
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
    const fig = document.getElementById('w-grassmann-sum-intersection-calc');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "dim_v", "label": "Ambient dim V", "kind": "range", "min": 2, "max": 12, "step": 1, "val": 6}, {"key": "dim_u", "label": "dim U", "kind": "range", "min": 0, "max": 10, "step": 1, "val": 4}, {"key": "dim_w", "label": "dim W", "kind": "range", "min": 0, "max": 10, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const n = s.dim_v, du = Math.min(s.dim_u, n), dw = Math.min(s.dim_w, n);
const min_cap = Math.max(0, du + dw - n);
const max_cap = Math.min(du, dw);
const min_sum = Math.max(du, dw);
const max_sum = Math.min(n, du + dw);
return [
  'Clamped Subspaces in dim V = ' + n + ': dim U = ' + du + ', dim W = ' + dw + ' (by 2.37, dim U, dim W <= dim V).',
  'Grassmann Identity (2.43): dim(U cap W) = dim U + dim W - dim(U + W) = ' + (du + dw) + ' - dim(U + W).',
  'Guaranteed Bounds: ' + min_cap + ' <= dim(U cap W) <= ' + max_cap + '  and  ' + min_sum + ' <= dim(U + W) <= ' + max_sum + (min_cap >= 2 ? ' (=> U cap W contains >= 2 non-collinear vectors, as in 2C.11 at n=6, du=dw=4).' : (min_cap === 1 ? ' (=> U cap W ≠ {0} guaranteed, as in 2C.13 at n=9, du=dw=5).' : ' (direct sum U (+) W is possible when dim(U cap W) = 0).'))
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
