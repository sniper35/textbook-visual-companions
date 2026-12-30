/* Axler, Linear Algebra Done Right 4e, ch08x5 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH08X5 || {};
  const tb = document.getElementById('ch08x5-summary-tbody');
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
    const fig = document.getElementById('w-8c1-8c4-operator-root-feasibility-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "op", "label": "Select Operator Root Problem", "kind": "select", "val": "ex8c1", "options": [["ex8c1", "Ex 8C.1: Non-Invertible Shift T(z_1, z_2, z_3) = (z_2, z_3, 0) on C^3 -> Square Root?"], ["ex8c3", "Ex 8C.3: Invertible Defective J_3(8) on C^3 -> Cube Root R^3 = J_3(8)?"], ["ex8c4_odd", "Ex 8C.4 (Odd dim = 3): -I on R^3 -> Real Square Root R^2 = -I?"], ["ex8c4_even", "Ex 8C.4 (Even dim = 4): -I on R^4 -> Real Square Root R^2 = -I?"]]}];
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
  ex8c1: [
    'Verdict: no square root exists in L(C^3) (showing invertibility in Theorem 8.41 is indispensable).',
    'Proof Check: T^2 e_3 = e_1 ≠ 0 and T^3 = 0. If R^2 = T, then R^6 = T^3 = 0 => R is nilpotent on 3D space C^3.',
    'By Theorem 8.16, R^3 = 0 => T^2 = R^4 = 0, contradicting T^2 ≠ 0 (by contrast, J_2(0) (+) [0] on C^3 does have a square root J_3(0)).'
  ],
  ex8c3: [
    'Verdict: cube root exists for every invertible operator on complex V (Ex 8C.3).',
    'Factor J_3(8) = 8(I + N) where N = J_3(0)/8 (N^3 = 0); Maclaurin (1 + x)^{1/3} = 1 + x/3 - x^2/9 truncates at N^2.',
    'Exact Cube Root: R = 2(I + N/3 - N^2/9) = [[2, 1/12, -1/288], [0, 2, 1/12], [0, 0, 2]]  =>  R^3 === [[8, 1, 0], [0, 8, 1], [0, 0, 8]].'
  ],
  ex8c4_odd: [
    'Verdict: no real square root of -I exists when dim_R V = 3 is odd (Ex 8C.4).',
    'Proof via Ex 8B.23(c)-(d) (or 5.33): any R in L(R^3) on odd-dimensional R^3 must have a real eigenvalue lambda in R (Rv = lambda v, v ≠ 0).',
    'Then -v = R^2 v = lambda^2 v => lambda^2 = -1, impossible for lambda in R.'
  ],
  ex8c4_even: [
    'Verdict: real square root of -I exists whenever dim_R V = 2m is even (Ex 8C.4).',
    'Explicit Block Construction on R^4: R(x_1, x_2, x_3, x_4) = (-x_2, x_1, -x_4, x_3) = diag([[0,-1],[1,0]], [[0,-1],[1,0]]).',
    'Check: R^2(x_1, x_2, x_3, x_4) = R(-x_2, x_1, -x_4, x_3) = (-x_1, -x_2, -x_3, -x_4) = -I(x_1, x_2, x_3, x_4).'
  ]
};
return out[s.op]; })(state, D);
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
    const fig = document.getElementById('w-8c5-8c8-8c10-jordan-matrix-transformer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "lam", "label": "Eigenvalue lambda on 4x4 Jordan Block A = J_4(lambda)", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const l = s.lam;
const l2 = l * l, twoL = 2 * l;
return [
  'Jordan Basis B = (v_1, v_2, v_3, v_4): M(T, B) = [[ ' + l + ', 1, 0, 0 ], [ 0, ' + l + ', 1, 0 ], [ 0, 0, ' + l + ', 1 ], [ 0, 0, 0, ' + l + ' ]].',
  'Ex 8C.8 Square M(T^2, B) = [[ ' + l2 + ', ' + twoL + ', 1, 0 ], [ 0, ' + l2 + ', ' + twoL + ', 1 ], [ 0, 0, ' + l2 + ', ' + twoL + ' ], [ 0, 0, 0, ' + l2 + ' ]] (diag lam^2, 1st superdiag 2*lam, 2nd superdiag 1).',
  'Ex 8C.10 Reversed Basis B_rev = (v_4, v_3, v_2, v_1): M(T, B_rev) = [[ ' + l + ', 0, 0, 0 ], [ 1, ' + l + ', 0, 0 ], [ 0, 1, ' + l + ', 0 ], [ 0, 0, 1, ' + l + ' ]] (lower-tri, 1s on subdiagonal).'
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
    const fig = document.getElementById('w-8c13-8c14-cycle-nullspace-and-indecomp-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "cyc", "label": "Select Cycle Partition (m_1+1, .., m_n+1) on C^5 at Eigenvalue lambda", "kind": "select", "val": "single5", "options": [["single5", "Single Cycle (5): m_1 = 4 -> 1 Block, min poly = (z - lambda)^5 (indecomposable, Ex 8C.14)"], ["pair32", "Two Cycles (3, 2): m_1 = 2, m_2 = 1 -> 2 Blocks, min poly = (z - lambda)^3 (Splits C^3 (+) C^2)"], ["triple221", "Three Cycles (2, 2, 1): m_1 = 1, m_2 = 1, m_3 = 0 -> 3 Blocks, min poly = (z - lambda)^2"]]}];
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
      const lines = (function(s, D) { const cfg = {
  single5: { m: [4], sizes: [5] },
  pair32: { m: [2, 1], sizes: [3, 2] },
  triple221: { m: [1, 1, 0], sizes: [2, 2, 1] }
}[s.cyc];
const maxM = Math.max.apply(null, cfg.m);
const nBlocks = cfg.m.length;
const term = cfg.m.map((mk, i) => (mk === 0 ? 'v_' + (i+1) : 'N^' + mk + ' v_' + (i+1))).join(', ');
return [
  'Ex 8C.9 Nilpotent Shift N = T - lambda I Cycle Lengths (m_k + 1) = [' + cfg.sizes.join(', ') + '] (superdiagonal 1-string lengths m_k = [' + cfg.m.join(', ') + ']).',
  'Ex 8C.7 Minimal Poly of N: z^' + (maxM + 1) + ' (so min poly of T is (z - lambda)^' + (maxM + 1) + ')  |  Ex 8C.13 Basis of null N: (' + term + '), so # blocks = dim null(T - lambda I) = ' + nBlocks + '.',
  'Ex 8C.14 Indecomposable? ' + (maxM + 1 === 5 ? 'Yes: min poly has degree 5 = dim C^5, so no split C^5 = U_1 (+) U_2 into nonzero T-invariant subspaces exists.' : 'No: splits directly into ' + nBlocks + ' nonzero T-invariant cycle subspaces of dimensions [' + cfg.sizes.join(', ') + '].')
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
