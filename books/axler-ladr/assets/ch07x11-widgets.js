/* Axler, Linear Algebra Done Right 4e, ch07x11 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X11 || {};
  const tb = document.getElementById('ch07x11-summary-tbody');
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
    const fig = document.getElementById('w-7e10-7e11-inverse-and-frobenius-trace-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "s1", "label": "Singular Value / Positive Eigenvalue s_1 (> 0)", "kind": "range", "min": 2, "max": 8, "step": 1, "val": 5}, {"key": "s2", "label": "Singular Value / Positive Eigenvalue s_2 (> 0)", "kind": "range", "min": 1, "max": 5, "step": 1, "val": 2}, {"key": "deg", "label": "Test ONB Rotation Angle theta (deg) in R^2", "kind": "range", "min": 0, "max": 90, "step": 15, "val": 30}];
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
      const lines = (function(s, D) { const hi = Math.max(s.s1, s.s2), lo = Math.min(s.s1, s.s2);
const r = s.deg * Math.PI / 180;
const c = Math.cos(r), sn = Math.sin(r);
// Positive operator T = diag(hi, lo), ONB v1 = (c, sn), v2 = (-sn, c)
const tv1_sq = (hi * c) * (hi * c) + (lo * sn) * (lo * sn);
const tv2_sq = (hi * sn) * (hi * sn) + (lo * c) * (lo * c);
const ip1 = hi * c * c + lo * sn * sn;
const ip2 = hi * sn * sn + lo * c * c;
return [
  'Ex 7E.10: T = diag(' + hi + ', ' + lo + ') has SVs (' + hi + ', ' + lo + ')  =>  T^{-1} has sorted SVs (1/' + lo + ', 1/' + hi + ') = (' + (1/lo).toFixed(4) + ', ' + (1/hi).toFixed(4) + ').',
  'Ex 7E.11(a) at ONB theta = ' + s.deg + ' deg: ||Tv_1||^2 + ||Tv_2||^2 = ' + tv1_sq.toFixed(4) + ' + ' + tv2_sq.toFixed(4) + ' = ' + (tv1_sq + tv2_sq).toFixed(4) + ' === s_1^2 + s_2^2 = ' + (hi*hi + lo*lo) + '.',
  'Ex 7E.11(b) Positive Trace: <Tv_1, v_1> + <Tv_2, v_2> = ' + ip1.toFixed(4) + ' + ' + ip2.toFixed(4) + ' = ' + (ip1 + ip2).toFixed(4) + ' === s_1 + s_2 = ' + (hi + lo) + '.'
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
    const fig = document.getElementById('w-7e12-7e15-nonnormal-square-and-eig-sandwich');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Upper-Triangular Shear Entry b in T = [[3, b], [0, 2]] (b = 0 Is Normal; b > 0 Is Non-Normal)", "kind": "range", "min": 0, "max": 8, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const b = s.b;
// T = [[3, b], [0, 2]]: T^* T = [[9, 3b], [3b, b^2 + 4]]
const tr1 = 13 + b*b, det1 = 36;
const disc1 = Math.sqrt(Math.max(0, tr1*tr1 - 4*det1));
const s1 = Math.sqrt(0.5 * (tr1 + disc1)), s2 = Math.sqrt(0.5 * (tr1 - disc1));
// T^2 = [[9, 5b], [0, 4]]: (T^2)^* T^2 has trace 81 + 16 + 25b^2 = 97 + 25b^2, det = 36^2 = 1296
const tr2 = 97 + 25*b*b, det2 = 1296;
const disc2 = Math.sqrt(Math.max(0, tr2*tr2 - 4*det2));
const q1 = Math.sqrt(0.5 * (tr2 + disc2)), q2 = Math.sqrt(0.5 * (tr2 - disc2));
return [
  'T = [[3, ' + b + '], [0, 2]] (' + (b === 0 ? 'Normal: b = 0' : 'Non-normal: b = ' + b) + '): eigenvalues lam_1 = 3, lam_2 = 2.',
  'Ex 7E.15 Sandwich: s_1 = ' + s1.toFixed(4) + ' >= |lam_1| = 3 >= |lam_2| = 2 >= s_2 = ' + s2.toFixed(4) + ' (gap widens as shear b grows).',
  'Ex 7E.12 Square Test: sv(T)^2 = (' + (s1*s1).toFixed(4) + ', ' + (s2*s2).toFixed(4) + ') vs sv(T^2) = (' + q1.toFixed(4) + ', ' + q2.toFixed(4) + ') -> ' + (b === 0 ? 'Equal (normal).' : 'Not equal (non-normal cancellation).')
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
    const fig = document.getElementById('w-7e16-7e17-pseudoinverse-adjoint-verifier');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "case_id", "label": "Select Rank-Deficient Operator / Linear Map T", "kind": "select", "val": "rect", "options": [["rect", "Rectangular Rank-1 Map T : R^3 -> R^2, M(T) = [[3, 0, 4], [0, 0, 0]] (s_1 = 5)"], ["sa", "Singular Self-Adjoint Operator T in L(R^3), M(T) = diag(4, -2, 0)"], ["non_sa", "Singular Non-Self-Adjoint Operator T in L(R^2), M(T) = [[0, 5], [0, 0]]"]]}];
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
      const lines = (function(s, D) { const cases = {
  rect: [
    'M(T) = [[3, 0, 4], [0, 0, 0]] (rank 1, s_1 = 5, e_1 = (3/5, 0, 4/5), f_1 = (1, 0)):',
    'M(T^dagger) = [[3/25, 0], [0, 0], [4/25, 0]]  =>  M((T^dagger)^*) = [[3/25, 0, 4/25], [0, 0, 0]].',
    'M(T^*) = [[3, 0], [0, 0], [4, 0]]  =>  M((T^*)^dagger) = [[3/25, 0, 4/25], [0, 0, 0]] === M((T^dagger)^*).'
  ],
  sa: [
    'Self-Adjoint M(T) = diag(4, -2, 0) (T = T^*, singular since null T = span(e_3)):',
    'M(T^dagger) = diag(1/4, -1/2, 0), which satisfies (T^dagger)^* = T^dagger (Ex 7E.17: self-adjointness preserved).',
    'Conversely (T^dagger)^dagger = diag(4, -2, 0) = T (Ex 6C.23), confirming T = T^* <=> T^dagger = (T^dagger)^*.'
  ],
  non_sa: [
    'Non-Self-Adjoint M(T) = [[0, 5], [0, 0]]: M(T^dagger) = [[0, 0], [1/5, 0]] (not self-adjoint, matching Ex 7E.17).',
    'Yet M((T^dagger)^*) = [[0, 1/5], [0, 0]] and M((T^*)^dagger) = ([[0, 0], [5, 0]])^dagger = [[0, 1/5], [0, 0]].',
    'Ex 7E.16 holds unconditionally for every linear map T in L(V, W).' 
  ]
};
return cases[s.case_id]; })(state, D);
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
