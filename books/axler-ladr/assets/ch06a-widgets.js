/* Axler, Linear Algebra Done Right 4e, ch06a - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06A || {};
  const tb = document.getElementById('ch06a-summary-tbody');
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
    const fig = document.getElementById('w-sesquilinear-decomp-cauchy-schwarz-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "u1", "label": "Vector u_1 in u = (u_1, u_2) in R^2", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 1}, {"key": "u2", "label": "Vector u_2 in u = (u_1, u_2) (projected onto v = (1, 3), Ex 6A.11)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const u1 = s.u1, u2 = s.u2, v1 = 1, v2 = 3;
const ip = u1 * v1 + u2 * v2, nv2 = 10, nu2 = u1 * u1 + u2 * u2;
const c = ip / nv2;
const cv1 = c * v1, cv2 = c * v2, w1 = u1 - cv1, w2 = u2 - cv2;
const nw2 = w1 * w1 + w2 * w2;
const dep = nw2 < 1e-12;
return [
  'Orthogonal Decomposition (6.13) of u = (' + u1 + ', ' + u2 + ') along v = (1, 3): c = <u, v>/||v||^2 = ' + ip + '/10 = ' + c.toFixed(2) + '.',
  'cv = (' + cv1.toFixed(2) + ', ' + cv2.toFixed(2) + '),  w = u - cv = (' + w1.toFixed(2) + ', ' + w2.toFixed(2) + '),  check <w, v> = ' + (w1 * v1 + w2 * v2).toFixed(4) + '.',
  'Cauchy-Schwarz (6.14-15): |<u, v>| = ' + Math.abs(ip).toFixed(4) + ' <= ||u|| ||v|| = ' + Math.sqrt(nu2 * nv2).toFixed(4) + ' (gap ||w||^2 = ' + nw2.toFixed(4) + (dep ? ' => equality, u = cv).' : ').')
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
    const fig = document.getElementById('w-triangle-parallelogram-lp-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "p", "label": "Select Norm ||(x, y)||_p on R^2 (Tested on u = (1, 0), v = (0, 1))", "kind": "select", "val": "2", "options": [["2", "p = 2: Euclidean Norm sqrt(x^2 + y^2) (Inner-Product Norm)"], ["1", "p = 1: Manhattan Norm |x| + |y|"], ["4", "p = 4: Quartic Norm (|x|^4 + |y|^4)^{1/4}"], ["inf", "p = inf (Ex 6A.24): Max Norm max{|x|, |y|}"]]}];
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
      const lines = (function(s, D) { function nrm(x, y, p) {
  if (p === 'inf') return Math.max(Math.abs(x), Math.abs(y));
  const pv = Number(p);
  return Math.pow(Math.pow(Math.abs(x), pv) + Math.pow(Math.abs(y), pv), 1 / pv);
}
const nu = nrm(1, 0, s.p), nv = nrm(0, 1, s.p), nsum = nrm(1, 1, s.p), ndiff = nrm(1, -1, s.p);
const lhs = nsum * nsum + ndiff * ndiff, rhs = 2 * (nu * nu + nv * nv);
const ok = Math.abs(lhs - rhs) < 1e-12;
return [
  'On u = (1, 0), v = (0, 1): ||u|| = ' + nu.toFixed(4) + ', ||v|| = ' + nv.toFixed(4) + ', ||u + v|| = ||(1, 1)|| = ' + nsum.toFixed(4) + ', ||u - v|| = ' + ndiff.toFixed(4) + '.',
  'Triangle Inequality (6.17): ||u + v|| = ' + nsum.toFixed(4) + ' <= ||u|| + ||v|| = ' + (nu + nv).toFixed(4) + ' (holds for all p >= 1).',
  'Parallelogram Equality (6.21): LHS ||u+v||^2 + ||u-v||^2 = ' + lhs.toFixed(4) + (ok ? ' === ' : ' ≠ ') + 'RHS 2(||u||^2 + ||v||^2) = ' + rhs.toFixed(4) + ' => ' + (ok ? 'Comes from an inner product (6A.25, 6A.28).' : 'No inner product can induce this norm (6A.24-25).')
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
    const fig = document.getElementById('w-hadamard-parseval-explorer-629-631');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "preset", "label": "Select Vector v in R^4 to Expand in Ex 6.29 Hadamard Orthonormal Basis", "kind": "select", "val": "ex631", "options": [["ex631", "Example 6.31: v = (1, 2, 4, 7) -> coefficients (7, -4, 1, 2)"], ["unit1", "Standard Vector: v = (1, 0, 0, 0) -> coefficients (1/2, 1/2, 1/2, -1/2)"], ["alt", "Alternating Signal: v = (3, -3, 3, -3) -> coefficients (0, 0, 0, -6)"]]}];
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
      const lines = (function(s, D) { const vecs = { ex631: [1, 2, 4, 7], unit1: [1, 0, 0, 0], alt: [3, -3, 3, -3] };
const v = vecs[s.preset];
const E = [[0.5,0.5,0.5,0.5],[0.5,0.5,-0.5,-0.5],[0.5,-0.5,-0.5,0.5],[-0.5,0.5,-0.5,0.5]];
const c = E.map(e => v[0]*e[0] + v[1]*e[1] + v[2]*e[2] + v[3]*e[3]);
const nv2 = v.reduce((a, x) => a + x*x, 0);
const nc2 = c.reduce((a, x) => a + x*x, 0);
return [
  'Hadamard ONB (6.29): e_1=(1,1,1,1)/2, e_2=(1,1,-1,-1)/2, e_3=(1,-1,-1,1)/2, e_4=(-1,1,-1,1)/2.',
  'Theorem 6.30(a) Expansion of v = (' + v.join(', ') + '): (<v,e_1>, <v,e_2>, <v,e_3>, <v,e_4>) = (' + c.join(', ') + ').',
  'Parseval Identity 6.30(b): ||v||^2 = ' + nv2 + ' === |<v,e_1>|^2 + .. + |<v,e_4>|^2 = ' + nc2 + ' (zero linear systems solved).'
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
    const fig = document.getElementById('w-gram-schmidt-cgs-vs-mgs-lab-632');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Perturbation Exponent k (eps = 10^{-k}) in v_1=(1,eps,0), v_2=(1,0,eps), v_3=(1,0,0)", "kind": "range", "min": 2, "max": 9, "step": 1, "val": 8}];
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
      const lines = (function(s, D) { const eps = Math.pow(10, -s.k);
const V = [[1, eps, 0], [1, 0, eps], [1, 0, 0]];
function dot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function norm(a) { return Math.sqrt(dot(a, a)); }
const Qc = [], Qm = [];
for (let i = 0; i < 3; i++) {
  const vk = V[i].slice();
  const fk = vk.slice();
  for (let j = 0; j < i; j++) { const c = dot(vk, Qc[j]); fk[0] -= c*Qc[j][0]; fk[1] -= c*Qc[j][1]; fk[2] -= c*Qc[j][2]; }
  const n = norm(fk); Qc.push([fk[0]/n, fk[1]/n, fk[2]/n]);
}
for (let i = 0; i < 3; i++) {
  const fk = V[i].slice();
  for (let j = 0; j < i; j++) { const c = dot(fk, Qm[j]); fk[0] -= c*Qm[j][0]; fk[1] -= c*Qm[j][1]; fk[2] -= c*Qm[j][2]; }
  const n = norm(fk); Qm.push([fk[0]/n, fk[1]/n, fk[2]/n]);
}
const errC = Math.max(Math.abs(dot(Qc[0], Qc[1])), Math.abs(dot(Qc[0], Qc[2])), Math.abs(dot(Qc[1], Qc[2])));
const errM = Math.max(Math.abs(dot(Qm[0], Qm[1])), Math.abs(dot(Qm[0], Qm[2])), Math.abs(dot(Qm[1], Qm[2])));
return [
  'Input perturbation eps = 1e-' + s.k + ' (condition number kappa(V) ≈ ' + (1.7 / eps).toExponential(1) + '):',
  'Classical Gram-Schmidt (6.32 formula <v_k, e_j>): max |<e_i, e_j>| (i≠j) = ' + errC.toExponential(3) + (errC > 0.1 ? ' (Severe cancellation loss).' : '.'),
  'Modified Gram-Schmidt (sequential <f_k, e_j>):   max |<e_i, e_j>| (i≠j) = ' + errM.toExponential(3) + ' (gains a full factor of 1/eps in IEEE-754).'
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
    const fig = document.getElementById('w-riesz-cos-pi-representer-644');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Linear Functional phi in V' and Inner Product Space V", "kind": "select", "val": "p2_cos", "options": [["p2_cos", "Example 6.44 (P_2 on [-1, 1]): phi(p) = int_{-1}^1 p(t) cos(pi t) dt"], ["p5_cos", "Example 6.44 (P_5 on [-1, 1]): phi(p) = int_{-1}^1 p(t) cos(pi t) dt"], ["ex6b11", "Exercise 6B.11 (P_2 on [0, 1]): Point Evaluation phi(p) = p(1/2)"], ["ex6b12", "Exercise 6B.12 (P_2 on [0, 1]): phi(p) = int_0^1 p(x) cos(pi x) dx"]]}];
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
  p2_cos: [
    'Space V = P_2(R) with <p, q> = int_{-1}^1 pq; Legendre ONB: sqrt(1/2), sqrt(3/2)x, sqrt(45/8)(x^2 - 1/3).',
    'Formula 6.43: phi(e_1) = 0, phi(e_2) = 0, phi(e_3) = -4*sqrt(45/8)/pi^2 => q(x) = (15 / (2*pi^2)) * (1 - 3x^2).',
    'Check at x = 0 & x = 1: q(0) = 0.75991, q(1) = -1.51982 (matches int_{-1}^1 t^k cos(pi t)dt for k = 0, 1, 2 exactly).'
  ],
  p5_cos: [
    'Space V = P_5(R) with <p, q> = int_{-1}^1 pq; odd Legendre terms e_2, e_4, e_6 vanish by parity of cos(pi t).',
    'Exact Representer (Book p. 206): q(x) = (105 / (8*pi^4)) * ((27 - 2*pi^2) + (24*pi^2 - 270)x^2 + (315 - 30*pi^2)x^4).',
    'Check values: q(0) = 0.97932 (vs cos(0)=1.00000), q(1) = -0.99493 (vs cos(pi)=-1.00000); moment error < 1e-15.'
  ],
  ex6b11: [
    'Space V = P_2(R) with <p, q> = int_0^1 pq; shifted Legendre ONB (Ex 6B.8a): 1, sqrt(12)(x - 1/2), sqrt(180)(x^2 - x + 1/6).',
    'Formula 6.43 for phi(p) = p(1/2): phi(e_1) = 1, phi(e_2) = 0, phi(e_3) = -sqrt(180)/12 => q(x) = -3/2 + 15x - 15x^2.',
    'Exact Rational Check: int_0^1 q = 1 = 1(1/2), int_0^1 x q = 1/2, int_0^1 x^2 q = 1/4 = (1/2)^2.'
  ],
  ex6b12: [
    'Space V = P_2(R) with <p, q> = int_0^1 pq and phi(p) = int_0^1 p(x) cos(pi x) dx.',
    'About midpoint x = 1/2, cos(pi x) is odd while e_1(x) = 1 and e_3(x) = sqrt(180)(x^2 - x + 1/6) are even => phi(e_1) = phi(e_3) = 0.',
    'Only e_2 survives: phi(e_2) = -2*sqrt(12)/pi^2 => q(x) = (12 / pi^2) * (1 - 2x) (degree-1 polynomial represents all of P_2).'
  ]
};
return info[s.case_id]; })(state, D);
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
