/* Axler, Linear Algebra Done Right 4e, ch07x13 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X13 || {};
  const tb = document.getElementById('ch07x13-summary-tbody');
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
    const fig = document.getElementById('w-7f13-positive-norm-sandwich-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Top Eigenvalue ||S|| = a of Positive S = diag(a, 1)", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 4}, {"key": "b", "label": "Top Eigenvalue ||T|| = b of Positive T = Q diag(b, 0) Q^t", "kind": "range", "min": 1, "max": 6, "step": 1, "val": 3}, {"key": "deg", "label": "Eigenbasis Rotation Angle theta (deg) Between S and T", "kind": "range", "min": 0, "max": 90, "step": 15, "val": 45}];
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
      const lines = (function(s, D) { const a = s.a, b = s.b, r = s.deg * Math.PI / 180;
const c = Math.cos(r), sn = Math.sin(r);
// S = [[a, 0], [0, 1]], T = [[b c^2, b c sn], [b c sn, b sn^2]]
function norm2_sym(m00, m01, m11) {
  const tr = m00 + m11, det = m00*m11 - m01*m01;
  const disc = Math.sqrt(Math.max(0, tr*tr - 4*det));
  return Math.max(Math.abs(0.5*(tr + disc)), Math.abs(0.5*(tr - disc)));
}
const nDiff = norm2_sym(a - b*c*c, -b*c*sn, 1 - b*sn*sn);
const nMax = Math.max(a, b);
const nSum = norm2_sym(a + b*c*c, b*c*sn, 1 + b*sn*sn);
return [
  'Positive S = diag(' + a + ', 1) (||S|| = ' + a + '),  Positive T at theta = ' + s.deg + ' deg (||T|| = ' + b + ')  =>  max{||S||, ||T||} = ' + nMax.toFixed(4) + '.',
  'Ex 7F.13 Sandwich: ||S - T|| = ' + nDiff.toFixed(4) + '  <=  max{||S||, ||T||} = ' + nMax.toFixed(4) + '  <=  ||S + T|| = ' + nSum.toFixed(4) + '.',
  'Contrast Generic Triangle Bound ||S|| + ||T|| = ' + (a + b) + ': positivity cuts the difference upper bound in half to max{||S||, ||T||}.'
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
    const fig = document.getElementById('w-7f14-projection-gap-dimension-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "pair", "label": "Subspace Dimension Configuration in R^3", "kind": "select", "val": "same", "options": [["same", "Same Dimension (dim U = 1, dim W = 1): Two Lines Separated by Angle theta"], ["diff", "Mismatched Dimensions (dim U = 2 Plane, dim W = 1 Line Tilted by Angle theta)"]]}, {"key": "deg", "label": "Angle theta (deg) Between Subspaces", "kind": "range", "min": 0, "max": 90, "step": 10, "val": 35}];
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
      const lines = (function(s, D) { const r = s.deg * Math.PI / 180;
if (s.pair === 'same') {
  const gap = Math.sin(r);
  return [
    'dim U = dim W = 1 (U = span(e_1), W = span((cos th)e_1 + (sin th)e_2)):',
    '||P_U - P_W|| = sin(' + s.deg + ' deg) = ' + gap.toFixed(4) + (s.deg < 90 ? ' < 1 (compatible with dim U === dim W = 1).' : ' = 1 (orthogonal lines).'),
    'Whenever theta < 90 deg, ||P_U - P_W|| < 1 certifies dim U === dim W by Exercise 7F.14.'
  ];
}
return [
  'dim U = 2 (xy-plane) vs dim W = 1 (line tilted by ' + s.deg + ' deg): dim U + dim W^perp = 2 + 2 = 4 > 3 = dim R^3.',
  'Thus U cap W^perp always contains a unit vector u (e.g. orthogonal to W inside the xy-plane), giving (P_U - P_W)u = u - 0 = u.',
  'Result: ||P_U - P_W|| = 1.0000 >= 1 for every tilt angle theta, confirming ||P_U - P_W|| < 1 => dim U === dim W.'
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
    const fig = document.getElementById('w-7f22-courant-fischer-minmax-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "k", "label": "Subspace Dimension k = dim U in F^4 (n = 4, Singular Values s_1 = 9, s_2 = 6, s_3 = 4, s_4 = 1)", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const svs = [9, 6, 4, 1];
const n = 4, k = s.k;
const idx = n - k; // 0-indexed for s_{n-k+1}
const target = svs[idx];
const u0 = ['e_1','e_2','e_3','e_4'].slice(idx).join(', ');
const x_sub = ['e_1','e_2','e_3','e_4'].slice(0, idx + 1).join(', ');
return [
  'For n = 4, k = ' + k + ': index n - k + 1 = ' + (n - k + 1) + '  =>  min_{dim U = ' + k + '} ||T|_U|| = s_' + (n - k + 1) + ' = ' + target + '.',
  'Minimizing Subspace U_0 = span(' + u0 + ') (dim ' + k + ') achieves ||T|_{U_0}|| = ' + target + ' cleanly.',
  'Lower-Bound Trap X = span(' + x_sub + ') (dim ' + (n - k + 1) + '): every dim-' + k + ' subspace U satisfies dim(U cap X) >= 1, forcing ||T|_U|| >= ' + target + '.'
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
