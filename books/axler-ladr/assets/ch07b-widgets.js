/* Axler, Linear Algebra Done Right 4e, ch07b - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07B || {};
  const tb = document.getElementById('ch07b-summary-tbody');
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
    const fig = document.getElementById('w-qr-and-cholesky-3x3-explorer-760-763');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b1", "label": "RHS b_1 in Ax = (b_1, 5, 5)", "kind": "range", "min": -3, "max": 7, "step": 1, "val": 4}, {"key": "b3", "label": "RHS b_3 in Ax = (b_1, 5, b_3)", "kind": "range", "min": -5, "max": 9, "step": 2, "val": 5}];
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
      const lines = (function(s, D) { // Ex 7.60: A = [[1, 2, 1], [0, 1, -4], [0, 3, 2]], rt10 = sqrt(10)
const rt10 = Math.sqrt(10);
const b = [s.b1, 5, s.b3];
// Q^T b: e1=(1,0,0), e2=(0,1,3)/rt10, e3=(0,-3,1)/rt10
const qtb = [b[0], (b[1] + 3*b[2])/rt10, (-3*b[1] + b[2])/rt10];
// Solve Rx = qtb where R = [[1, 2, 1], [0, rt10, rt10/5], [0, 0, 7*rt10/5]]:
const x3 = qtb[2] / (7 * rt10 / 5);
const x2 = (qtb[1] - (rt10 / 5) * x3) / rt10;
const x1 = qtb[0] - 2 * x2 - x3;
// Residual check:
const ax = [x1 + 2*x2 + x3, x2 - 4*x3, 3*x2 + 2*x3];
const err = Math.hypot(ax[0]-b[0], ax[1]-b[1], ax[2]-b[2]);
return [
  'Ex 7.60 Unique QR & Cholesky R: diag(R) = (1, sqrt(10), 7*sqrt(10)/5) = (1.0000, 3.1623, 4.4272) > 0; B = A^t A = [[1,2,1],[2,14,2],[1,2,21]] = R^t R.',
  'Transformed RHS Q^* b = (' + qtb.map(v=>v.toFixed(4)).join(', ') + ')  =>  Back-Substitution Solution x = (' + [x1,x2,x3].map(v=>v.toFixed(4)).join(', ') + ').',
  'Verification ||Ax - b|| = ' + err.toExponential(2) + ' (zero Gaussian elimination multipliers needed).'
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
    const fig = document.getElementById('w-svd-4d-3d-and-pinv-explorer-767-779');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "w1", "label": "Target w_1 in w = (w_1, w_2, w_3) in F^3", "kind": "range", "min": -10, "max": 10, "step": 5, "val": -5}, {"key": "w2", "label": "Unreachable Middle Component w_2 in (range T)^perp", "kind": "range", "min": -4, "max": 4, "step": 2, "val": 2}, {"key": "w3", "label": "Target w_3", "kind": "range", "min": -4, "max": 6, "step": 2, "val": 4}];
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
      const lines = (function(s, D) { // Ex 7.79: s_1 = 5, e_1 = (0,0,0,1), f_1 = (-1,0,0); s_2 = sqrt(2), e_2 = (1,1,0,0)/sqrt(2), f_2 = (0,0,1)
const w = [s.w1, s.w2, s.w3];
const wf1 = -w[0]; // <w, (-1,0,0)>
const wf2 = w[2];  // <w, (0,0,1)>
// T^* w = 5 * wf1 * e_1 + sqrt(2) * wf2 * e_2 = (wf2, wf2, 0, 5*wf1) = (w3, w3, 0, -5*w1)
const tsw = [wf2, wf2, 0, 5 * wf1];
// T^dagger w = (wf1 / 5) * e_1 + (wf2 / sqrt(2)) * e_2 = (w3/2, w3/2, 0, -w1/5)
const tdw = [wf2 / 2, wf2 / 2, 0, wf1 / 5];
const t_tdw = [-5 * tdw[3], 0, tdw[0] + tdw[1]];
return [
  'SVD (7.79): Tv = 5<v, e_1>f_1 + sqrt(2)<v, e_2>f_2 with e_1=(0,0,0,1), f_1=(-1,0,0), e_2=(1,1,0,0)/rt2, f_2=(0,0,1) (s_3=s_4=0).',
  'Adjoint (7.77) T^*(' + w.join(', ') + ') = 5(' + wf1 + ')e_1 + rt2(' + wf2 + ')e_2 = (' + tsw.join(', ') + ').',
  'Pseudoinverse (7.78) T^dagger w = (' + wf1 + '/5)e_1 + (' + wf2 + '/rt2)e_2 = (' + tdw.map(x=>x.toFixed(2)).join(', ') + '), giving T(T^dagger w) = (' + t_tdw.map(x=>x.toFixed(1)).join(', ') + ') = P_{range T}w.'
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
    const fig = document.getElementById('w-low-rank-storage-and-eckart-young-780-792');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Retained Rank k (1 <= k <= 4) on Book Example 7.90 5x5 Matrix A_{j,k} = 1/(j^2 + k)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}, {"key": "N", "label": "Compare Storage Ratio k(2N + k) / N^2 on Large N x N Matrix of Same Rank k", "kind": "range", "min": 100, "max": 2000, "step": 100, "val": 1000}];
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
      const lines = (function(s, D) { const sv = (D.svd_data && D.svd_data.ex790_sv) || [0.8109454, 0.08144853, 0.004276733, 0.0001063045, 9.636745e-7];
const k = s.k, N = s.N;
const err = sv[k];
const rel = err / sv[0];
const raw = N * N, comp = k * (N + k + N);
const pct = (100 * comp / raw).toFixed(2);
return [
  'Book Ex 7.90 (5x5 A_{j,k} = 1/(j^2+k)) Singular Values: [' + sv.map(x=>x.toExponential(2)).join(', ') + '].',
  'Eckart-Young Theorem 7.92 at Rank k = ' + k + ': min_{rank(S)<=' + k + '} ||A - S|| = ||A - A_' + k + '|| = s_' + (k+1) + ' = ' + err.toExponential(4) + ' (' + (100*rel).toFixed(4) + '% of ||A||).',
  'Theorem 7.80 Storage on ' + N + 'x' + N + ' Matrix at Rank k = ' + k + ': B,D,C store ' + comp.toLocaleString() + ' entries vs ' + raw.toLocaleString() + ' (' + pct + '% of dense size).' 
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
    const fig = document.getElementById('w-ex790-conditioning-and-operator-norm-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "bench", "label": "Select Book Example 7.90 / Section 7E Benchmark", "kind": "select", "val": "inv_j2k", "options": [["inv_j2k", "Book Ex 7.90 Bullet 4: 5x5 Matrix A_{j,k} = 1/(j^2 + k) on R^5 (||T|| = 0.8109, ||T^{-1}|| = 1.038e6)"], ["all_ones", "Book Ex 7.90 Bullet 2: n x n All-1s Matrix J_n on F^n (||J_n|| = n, s = (n, 0, .., 0))"], ["diff_p2", "Exercise 7E.6: Differentiation D on (P_2(R), int_0^1 pq) (s = (2*sqrt(15), 2*sqrt(3), 0), ||D|| = 7.7460)"]]}];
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
  inv_j2k: [
    'Re-Measured 5x5 Matrix A_{j,k} = 1/(j^2 + k) (Book p. 283): s_1 = 0.810945 (~0.8) and s_5 = 9.636745e-7 (~10^{-6}).',
    'Operator Norm (7.88a): ||T|| = ||T^*|| = s_1 = 0.810945  |  Inverse Norm (Ex 7E.10): ||T^{-1}|| = 1 / s_5 = 1,037,694.8 (~10^6).',
    'Condition Number ||T|| ||T^{-1}|| = s_1 / s_5 = 8.415e5: minuscule 10^{-6} RHS noise can amplify by 10^6 in T^{-1}b.'
  ],
  all_ones: [
    'All-1s Matrix J_n on F^n: self-adjoint positive (Ex 7C.3) with J_n(1,.,1) = n(1,.,1) and dim(null J_n) = n - 1.',
    'Eigenvalues & Singular Values (Ex 7E.7): s_1 = n,  s_2 = .. = s_n = 0.',
    'Operator Norm (7.88a): ||J_n|| = s_1 = n, while Frobenius norm (Ex 7E.11a) = sqrt(sum ||J_n e_k||^2) = sqrt(n * n) = n (matches Ex 7F.18b since rank = 1).'
  ],
  diff_p2: [
    'Differentiation D(p) = p\' on P_2(R) with <p, q> = int_0^1 pq: use Example 6.34 ONB e_1 = 1, e_2 = sqrt(3)(2x-1), e_3 = sqrt(5)(6x^2-6x+1).',
    'In this ONB: De_1 = 0, De_2 = 2*sqrt(3) e_1, De_3 = 2*sqrt(15) e_2 => M(D^* D) = diag(0, 12, 60).',
    'Exact Singular Values (Ex 7E.6): s_1 = 2*sqrt(15) = 7.745967 (= ||D||),  s_2 = 2*sqrt(3) = 3.464102,  s_3 = 0.'
  ]
};
return rows[s.bench]; })(state, D);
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
    const fig = document.getElementById('w-polar-ellipsoid-and-volume-2d-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "sh", "label": "Shear Parameter k in 2x2 Matrix T = [[1, k], [0, 2]] on R^2", "kind": "range", "min": 0.0, "max": 3.0, "step": 0.5, "val": 1.5}];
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
      const lines = (function(s, D) { const k = s.sh;
// T = [[1, k], [0, 2]] => T^t T = [[1, k], [k, k^2 + 4]]
// tr = k^2 + 5, det = 4 => s_1 * s_2 = 2 ALWAYS. s_1^2 + s_2^2 = k^2 + 5
const tr = k * k + 5;
const disc = Math.sqrt(Math.max(tr * tr - 16, 0));
const s1 = Math.sqrt(0.5 * (tr + disc)), s2 = Math.sqrt(0.5 * (tr - disc));
const distU = Math.max(Math.abs(s1 - 1), Math.abs(s2 - 1));
return [
  'Invertible T = [[1, ' + k.toFixed(1) + '], [0, 2]] on R^2: eigenvalues are {1, 2} for every k, while singular values vary: s_1 = ' + s1.toFixed(4) + ' (= ||T||),  s_2 = ' + s2.toFixed(4) + '.',
  'Ellipsoid & Volume (7.99 & 7.111): T maps unit disk B onto ellipse with semi-axes ' + s1.toFixed(3) + ' and ' + s2.toFixed(3) + '; area scale s_1 * s_2 = ' + (s1 * s2).toFixed(4) + ' === 2.0000 (independent of shear k).',
  'Polar & Closest Unitary (7.93 & Ex 7F.27): T = S sqrt(T^* T) where unitary S achieves min_{E unitary} ||T - E|| = max(|s_1-1|, |s_2-1|) = ' + distU.toFixed(4) + '.'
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
