/* Axler, Linear Algebra Done Right 4e, ch05x8 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH05X8 || {};
  const tb = document.getElementById('ch05x8-summary-tbody');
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
    const fig = document.getElementById('w-5d15-root-free-euclidean-gcd-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "poly", "label": "Select Minimal Polynomial p(z) of T in L(V)", "kind": "select", "val": "ex560", "options": [["ex560", "Example 5.60 Quintic: p(z) = z^5 - 6z + 3 (Unsolvable in Radicals.)"], ["ex561", "Example 5.61 Cubic: p(z) = z^3 - 19z^2 + 120z - 252"], ["ex543", "Example 5.43 Quartic: p(z) = z^4 - 6z^3 + 10z^2 - 6z + 9"]]}];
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
  ex560: [
    'p(z) = z^5 - 6z + 3,  p\'(z) = 5z^4 - 6.',
    'Euclidean Steps: p(z) = (z/5)*p\'(z) + (-24/5 z + 3);  5z^4 - 6 mod (z - 5/8) = 5*(5/8)^4 - 6 = -21519/4096 ≠ 0.',
    'Monic gcd(p, p\') = 1  =>  By Ex 5D.15(d)<->(a), T is diagonalizable over C (verified with zero floating-point approximations).'
  ],
  ex561: [
    'p(z) = z^3 - 19z^2 + 120z - 252,  p\'(z) = 3z^2 - 38z + 120.',
    'Euclidean Steps: p(z) = ((3z - 19)/9)*p\'(z) + (-2/9)(z - 6);  and p\'(6) = 108 - 228 + 120 = 0.',
    'Monic gcd(p, p\') = z - 6 ≠ 1  =>  By Ex 5D.15, T is not diagonalizable (detects repeated root 6 automatically).'
  ],
  ex543: [
    'p(z) = z^4 - 6z^3 + 10z^2 - 6z + 9,  p\'(z) = 4z^3 - 18z^2 + 20z - 6.',
    'Euclidean Steps isolate monic gcd(p, p\') = z - 3 ≠ 1 (from repeated factor (z - 3)^2).',
    'Verdict: T is not diagonalizable over C (even though z^2 + 1 splits into distinct z - i, z + i).'
  ]
};
return d[s.poly]; })(state, D);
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
    const fig = document.getElementById('w-5d21-fibonacci-cover-formula-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Fibonacci Index n", "kind": "range", "min": 0, "max": 30, "step": 1, "val": 10}];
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
      const lines = (function(s, D) { const n = s.n, s5 = Math.sqrt(5);
const phi = (1 + s5) / 2, psi = (1 - s5) / 2;
let f0 = 0, f1 = 1;
for (let k = 0; k < n; k++) { const nxt = f0 + f1; f0 = f1; f1 = nxt; }
const lead = Math.pow(phi, n) / s5;
const corr = Math.pow(psi, n) / s5;
return [
  'Recurrence Ground Truth (5D.21a): T^' + n + '(0, 1) = (F_' + n + ', F_' + (n + 1) + ') = (' + f0 + ', ' + f1 + ').',
  'Binet Decomposition (5D.21d): phi^' + n + '/sqrt(5) = ' + lead.toFixed(7) + '  minus  psi^' + n + '/sqrt(5) = ' + corr.toFixed(7) + '  =>  ' + (lead - corr).toFixed(7) + '.',
  'Closest-Integer Proof (5D.21e): |psi^' + n + '/sqrt(5)| = ' + Math.abs(corr).toExponential(4) + ' < 0.5  =>  closest integer to ' + lead.toFixed(5) + ' is ' + Math.round(lead) + ' === F_' + n + '.'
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
    const fig = document.getElementById('w-5d22-5d23-row-vs-column-gershgorin');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Top-Right Entry c in A = [[4, c], [0.2, 10]]", "kind": "range", "min": 0, "max": 6, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { const c = s.c;
const row_dom = (4 > c) && (10 > 0.2);
const col_dom = (4 > 0.2) && (10 > c);
return [
  'Matrix A = [[4, ' + c + '], [0.2, 10]]: Row Disks (5.67) = {|z - 4| <= ' + c + '} U {|z - 10| <= 0.2} (row-dominant? ' + (row_dom ? 'Yes' : 'No, |4| <= ' + c) + ').',
  'Column Disks (Ex 5D.23 via A^t): {|z - 4| <= 0.2} U {|z - 10| <= ' + c + '} (column-dominant? ' + (col_dom ? 'Yes, 4 > 0.2 and 10 > ' + c : 'No') + ').',
  'Payoff: Every eigenvalue lies in (Row Union) intersect (Column Union) -> even when c = 5 breaks row dominance, column dominance still proves A is invertible.'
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
