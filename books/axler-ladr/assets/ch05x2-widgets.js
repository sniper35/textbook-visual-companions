/* Axler, Linear Algebra Done Right 4e, ch05x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X2 || {};
  const tb = document.getElementById('ch05x2-summary-tbody');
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
    const fig = document.getElementById('w-5a16-max-entry-eigenvalue-bound');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Entry A_{1,1}", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 3}, {"key": "b", "label": "Off-Diagonal Entries A_{1,2} = A_{2,1}", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 4}, {"key": "d", "label": "Entry A_{2,2}", "kind": "range", "min": -5, "max": 5, "step": 1, "val": -1}];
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
      const lines = (function(s, D) { const a = s.a, b = s.b, d = s.d;
const m = Math.max(Math.abs(a), Math.abs(b), Math.abs(d));
const bound = 2 * m;
const tr = a + d, disc = Math.sqrt((a - d)*(a - d) + 4*b*b);
const l1 = (tr + disc) / 2, l2 = (tr - disc) / 2;
const max_eig = Math.max(Math.abs(l1), Math.abs(l2));
return [
  'Matrix A = [[' + a + ', ' + b + '], [' + b + ', ' + d + ']] (n = 2) | max_{j,k} |A_{j,k}| = ' + m + '  =>  Ex 5A.16 Bound: n * max = ' + bound.toFixed(4) + '.',
  'Exact Eigenvalues: lambda_1 = ' + l1.toFixed(4) + ', lambda_2 = ' + l2.toFixed(4) + '  =>  max |lambda| = ' + max_eig.toFixed(4) + ' <= ' + bound.toFixed(4) + '.',
  'Tightness Check: When A = [[c, c], [c, c]] (all entries equal), lambda_max = 2c === 2 * max |A_{j,k}| (bound is sharp).'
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
    const fig = document.getElementById('w-5a19-5a23-shift-vs-findim-commutation');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mode", "label": "Select Operator Comparison", "kind": "select", "val": "findim", "options": [["findim", "5A.23 Finite-Dim V: Why eig(ST) === eig(TS) (Including lambda = 0)"], ["infshift", "5A.19-5A.20 Infinite-Dim F^inf: Forward T & Backward S Break eig(ST) = eig(TS) at 0"]]}];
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
      const lines = (function(s, D) { if (s.mode === 'findim') {
  return [
    'Case 1 (lambda ≠ 0): (ST)v = lambda v (v ≠ 0) forces Tv ≠ 0 and (TS)(Tv) = T(STv) = lambda(Tv) (works in any dimension).',
    'Case 2 (lambda = 0 on fin-dim V): 0 in eig(ST) <=> ST noninvertible (5.7) <=> S or T noninvertible (3D.11) <=> TS noninvertible <=> 0 in eig(TS).',
    'Caution (previewing Ex 5B.7a): Even though eig(ST) === eig(TS), minpoly(ST) and minpoly(TS) can differ in power of z.'
  ];
}
return [
  'Forward Shift T(z_1,z_2,..) = (0,z_1,z_2,..) has eig(T) = empty (5A.19) | Backward Shift S(z_1,z_2,..) = (z_2,z_3,..) has eig(S) = F (5A.20).',
  'Compose on F^inf: S T = I (so eig(ST) = {1}, 0 is not an eigenvalue of ST).',
  'Reverse order: (TS)(z_1, z_2, ..) = (0, z_2, ..) kills (1, 0, 0, ..), so eig(TS) = {0, 1} ≠ eig(ST): finite dimension in 5A.23 is indispensable.'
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
    const fig = document.getElementById('w-5a28-5a29-rank-cap-and-resolvent');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "mu", "label": "Shift Scalar mu in (T - mu I)x = (-4, 5, sqrt(7)) on R^3 (Ex 5A.29 uses mu = 9)", "kind": "range", "min": -5, "max": 10, "step": 1, "val": 9}];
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
      const lines = (function(s, D) { const mu = s.mu;
const sq7 = Math.sqrt(7);
if (mu === -4 || mu === 5) {
  return [
    'Selected Shift mu = ' + mu + ' is one of the 3 distinct eigenvalues {-4, 5, sqrt(7)} of T on R^3.',
    'By Theorem 5.7, T - (' + mu + ')I is not surjective and not invertible, so (T - ' + mu + 'I)x = b fails for b outside range(T - ' + mu + 'I).',
    'Ex 5A.28 Rank Note: Because T has 3 nonzero eigenvalues {-4, 5, sqrt(7)}, all 3 independent eigenvectors lie in range T => dim range T = 3.'
  ];
}
return [
  'T in L(R^3) has 3 distinct eigenvalues {-4, 5, ' + sq7.toFixed(4) + '} = dim R^3 => no other scalar can be an eigenvalue (5.12).',
  'Since mu = ' + mu + ' notin {-4, 5, sqrt(7)}, Theorem 5.7 guarantees T - (' + mu + ')I is invertible (both injective and surjective).',
  'In diagonal eigenbasis: unique solution coords are [-4/(-4 - ' + mu + '), 5/(5 - ' + mu + '), sqrt(7)/(sqrt(7) - ' + mu + ')] = [' + (-4/(-4-mu)).toFixed(3) + ', ' + (5/(5-mu)).toFixed(3) + ', ' + (sq7/(sq7-mu)).toFixed(3) + '].'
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
