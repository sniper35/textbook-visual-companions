/* Axler, Linear Algebra Done Right 4e, ch07x12 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X12 || {};
  const tb = document.getElementById('ch07x12-summary-tbody');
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
    const fig = document.getElementById('w-7f3-7f4-max-stretch-orthogonality-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "off", "label": "Angle Offset delta (deg) of v Away From Max-Stretch Right Singular Vector e_1 (delta = 0 Attains ||Tv|| = ||T||)", "kind": "range", "min": -45, "max": 45, "step": 5, "val": 0}];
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
      const lines = (function(s, D) { // T = [[3, 2], [0, 1]]: T^* T = [[9, 6], [6, 5]]
const tr = 14, det = 9, disc = Math.sqrt(tr*tr - 4*det);
const l1 = 0.5 * (tr + disc); // s_1^2
const s1 = Math.sqrt(l1);
// Eigenvector of T^* T for l1: (9 - l1)x + 6y = 0 => (6, l1 - 9)
const th0 = Math.atan2(l1 - 9, 6);
const th = th0 + s.off * Math.PI / 180;
const v = [Math.cos(th), Math.sin(th)];
const u = [-Math.sin(th), Math.cos(th)]; // <u, v> = 0
const tv = [3*v[0] + 2*v[1], v[1]];
const tu = [3*u[0] + 2*u[1], u[1]];
const n_tv = Math.hypot(tv[0], tv[1]);
const ip_tutv = tu[0]*tv[0] + tu[1]*tv[1];
return [
  'Operator T = [[3, 2], [0, 1]]: ||T|| = s_1 = ' + s1.toFixed(6) + ' (max-stretch direction th_0 = ' + (th0*180/Math.PI).toFixed(2) + ' deg).',
  'At offset delta = ' + s.off + ' deg: ||v|| = 1, <u, v> = 0, and ||Tv|| = ' + n_tv.toFixed(6) + (s.off === 0 ? ' === ||T|| (Ex 7F.3 max stretch).' : ' < ||T||.'),
  'Image Inner Product <Tu, Tv> = ' + ip_tutv.toFixed(6) + (s.off === 0 ? ' === 0 (Ex 7F.4: T preserves orthogonality to max-stretch vectors).' : ' ≠ 0 (fails away from E(s_1^2, T^*T)).')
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
    const fig = document.getElementById('w-7f8-7f10-invertibility-radius-and-svd-perturbation');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "sn", "label": "Smallest Singular Value s_2 of S = diag(4, s_2) on F^2 (s_2 > 0 Invertible; s_2 = 0 Singular)", "kind": "range", "min": 0, "max": 3, "step": 0.5, "val": 1.0}, {"key": "eps", "label": "Target Perturbation Budget eps (> 0)", "kind": "range", "min": 0.2, "max": 2.0, "step": 0.2, "val": 0.6}];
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
      const lines = (function(s, D) { const sn = s.sn, eps = s.eps;
if (sn > 0) {
  return [
    'S = diag(4, ' + sn.toFixed(1) + ') is invertible with ||S^{-1}|| = 1/s_2 = ' + (1/sn).toFixed(4) + ' and Ex 7F.8(b) open ball radius r = 1/||S^{-1}|| = ' + sn.toFixed(2) + '.',
    'Every T with ||S - T|| < ' + sn.toFixed(2) + ' is guaranteed invertible; the closest singular operator T_0 = diag(4, 0) sits right on the boundary ||S - T_0|| = ' + sn.toFixed(2) + '.',
    'Ex 7F.9 Perturbation S_eps = diag(4 + eps/2, ' + sn.toFixed(1) + ' + eps/2) gives invertible S_eps at distance ||S - S_eps|| = ' + (eps/2).toFixed(2) + ' < ' + eps.toFixed(1) + '.'
  ];
}
return [
  'T = diag(4, 0) is singular (s_2 = 0) on F^2 (dim V = 2 > 1).',
  'Ex 7F.9 (Invertible Density): S_inv = diag(4 + ' + (eps/2).toFixed(2) + ', ' + (eps/2).toFixed(2) + ') is invertible with 0 < ||T - S_inv|| = ' + (eps/2).toFixed(2) + ' < ' + eps.toFixed(1) + '.',
  'Ex 7F.10 (Singular Non-Isolation): S_sing = diag(4 + ' + (eps/2).toFixed(2) + ', 0) is still singular with 0 < ||T - S_sing|| = ' + (eps/2).toFixed(2) + ' < ' + eps.toFixed(1) + '.'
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
    const fig = document.getElementById('w-7f11-schur-diagonalizable-density-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Perturbation Scale 10^{-k} (eps = 2 * 10^{-k})", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const d = Math.pow(10, -s.k);
// Add diag(d, -d, i*d): distinct diagonal entries 2+d, 2-d, 2+i*d; norm = d < eps = 2d
const cond_hint = Math.pow(1 / d, 2);
return [
  'Defective T = [[2, 1, 0], [0, 2, 1], [0, 0, 2]] on C^3 (already Schur upper-triangular in std ONB; dim E(2, T) = 1, not diagonalizable).',
  'Perturb diagonal by D = diag(+10^{-' + s.k + '}, -10^{-' + s.k + '}, i*10^{-' + s.k + '}): ||T - (T + D)|| = ||D|| = 10^{-' + s.k + '} in (0, 2*10^{-' + s.k + '}).',
  'S = T + D is upper-triangular with 3 distinct eigenvalues {2 + ' + d + ', 2 - ' + d + ', 2 + ' + d + 'i} => diagonalizable by Theorem 5.58 (eigenvector angle ~ 10^{-' + s.k + '}).'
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
