/* Axler, Linear Algebra Done Right 4e, ch04 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH04 || {};
  const tb = document.getElementById('ch04-summary-tbody');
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
    const fig = document.getElementById('w-complex-triangle-reverse-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "wr", "label": "Re(w)", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 3}, {"key": "wi", "label": "Im(w)", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 2}, {"key": "zr", "label": "Re(z) (with Im(z) = -3)", "kind": "range", "min": -5, "max": 5, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const wr = s.wr, wi = s.wi, zr = s.zr, zi = -3;
const nw = Math.hypot(wr, wi), nz = Math.hypot(zr, zi);
const nsum = Math.hypot(wr + zr, wi + zi), ndiff = Math.hypot(wr - zr, wi - zi);
return [
  'w = ' + wr + (wi >= 0 ? ' + ' + wi : ' - ' + (-wi)) + 'i (conj(w) = ' + wr + (wi >= 0 ? ' - ' + wi : ' + ' + (-wi)) + 'i, |w| = ' + nw.toFixed(4) + ') | z = ' + zr + ' - 3i (|z| = ' + nz.toFixed(4) + ').',
  'Triangle Inequality (4.4): |w + z| = ' + nsum.toFixed(4) + '  <=  |w| + |z| = ' + (nw + nz).toFixed(4) + ' (slack = ' + (nw + nz - nsum).toFixed(4) + ').',
  'Reverse Triangle Inequality (Ex 4.2): ||w| - |z|| = ' + Math.abs(nw - nz).toFixed(4) + '  <=  |w - z| = ' + ndiff.toFixed(4) + '.'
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
    const fig = document.getElementById('w-division-algorithm-409-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "p4", "label": "Quartic Coeff a_4 in p(z) = 5 - 2z + 3z^2 + a_3 z^3 + a_4 z^4", "kind": "range", "min": 1, "max": 4, "step": 1, "val": 1}, {"key": "p3", "label": "Cubic Coeff a_3", "kind": "range", "min": -4, "max": 4, "step": 1, "val": -2}, {"key": "c0", "label": "Divisor Constant c in s(z) = c + z^2 (deg s = 2)", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const a0 = 5, a1 = -2, a2 = 3, a3 = s.p3, a4 = s.p4, c = s.c0;
const q2 = a4;
const q1 = a3;
const q0 = a2 - c * q2;
const r1 = a1 - c * q1;
const r0 = a0 - c * q0;
return [
  'Basis 4.10 of P_4(R) (dim 5) for divisor s(z) = ' + c + ' + z^2:  [1,  z,  s(z),  z*s(z),  z^2*s(z)] (strictly increasing degrees 0, 1, 2, 3, 4).',
  'Unique Quotient q(z) = ' + q0 + ' + (' + q1 + ')z + (' + q2 + ')z^2   and   Unique Remainder r(z) = ' + r0 + ' + (' + r1 + ')z  (deg r <= 1 < 2 = deg s).',
  'Coset View (Exercise 4.13): In quotient space P(R) / {s*q}, coset p + U equals (' + r0 + ') * (1 + U) + (' + r1 + ') * (z + U).'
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
    const fig = document.getElementById('w-quintic-p126-and-wilkinson-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "exp", "label": "Select Rootfinding Experiment", "kind": "select", "val": "p126", "options": [["p126", "Book p. 126 Quintic: p(x) = x^5 - 5x^4 - 6x^3 + 17x^2 + 4x - 7"], ["wilk12", "Listing 4.2 Conditioning: Degree-12 Wilkinson Polynomial prod_{k=1}^{12} (x - k)"]]}];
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
      const lines = (function(s, D) { if (s.exp === 'p126') {
  return [
    'Book p. 126 Quintic p(x) = x^5 - 5x^4 - 6x^3 + 17x^2 + 4x - 7 (unsolvable in radicals by Abel-Ruffini):',
    'Re-measured float64 companion-matrix eigenvalues: [-1.872782, -0.737226, 0.624418, 1.472889, 5.512702].',
    'Rounded to 2 decimals: [-1.87, -0.74, 0.62, 1.47, 5.51]: matches Book p. 126 verbatim (Vieta sum = 5.000000, prod = 7.000000).'
  ];
}
return [
  'Monomial expansion of w_12(x) = (x - 1)(x - 2)..(x - 12): exact zeros are 1, 2, .., 12.',
  'Perturb only the x^11 coefficient by +1e-7: largest root shift is 0.013826 (> 138,000x amplification).',
  'Moral for Chapters 5-8: Never compute eigenvalues by expanding a characteristic polynomial into monomials: QR computes eigenvalues directly from matrices.'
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
    const fig = document.getElementById('w-real-quadratic-factorizer-416');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Quadratic Coefficient b in p(x) = (x - 2)(x^2 + bx + c)", "kind": "range", "min": -6, "max": 6, "step": 1, "val": -2}, {"key": "c", "label": "Quadratic Constant c", "kind": "range", "min": -3, "max": 10, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { const b = s.b, c = s.c;
const disc = b * b - 4 * c;
if (disc < 0) {
  const re = (-b / 2).toFixed(2), im = (Math.sqrt(-disc) / 2).toFixed(3);
  return [
    'Discriminant b^2 - 4c = ' + disc + ' < 0 (b^2 < 4c): x^2 + (' + b + ')x + (' + c + ') is irreducible over R (4.15).',
    'Theorem 4.16 Unique R-Factorization: p(x) = (x - 2)(x^2 + (' + b + ')x + (' + c + ')) [m = 1 real zero, M = 1 quadratic; deg = 3 odd => >=1 real zero, Ex 4.9].',
    'Theorem 4.13 Unique C-Factorization: (x - 2)(x - (' + re + ' + ' + im + 'i))(x - (' + re + ' - ' + im + 'i)) [conjugate pair 4.14].'
  ];
}
const d = Math.sqrt(disc);
const r1 = ((-b - d) / 2).toFixed(3), r2 = ((-b + d) / 2).toFixed(3);
return [
  'Discriminant b^2 - 4c = ' + disc + ' >= 0 (b^2 >= 4c): quadratic splits over R by completing the square (4.15).',
  'Theorem 4.16 Unique R-Factorization (M = 0 quadratics, m = 3 linear factors): p(x) = (x - 2)(x - ' + r1 + ')(x - ' + r2 + ').',
  'Matches Theorem 4.13 over C because all three complex zeros {2, ' + r1 + ', ' + r2 + '} lie on the real axis.'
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
    const fig = document.getElementById('w-lagrange-bezout-linear-alg-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "tool", "label": "Select Linear-Algebra Polynomial Proof", "kind": "select", "val": "bezout", "options": [["bezout", "Exercise 4.14: Bezout Identity rp + sq = 1 for p(z) = z^2 + 1, q(z) = z^2 - z - 2"], ["interp", "Exercise 4.7: Unique Interpolation in P_m(F) at m + 1 Distinct Points"]]}];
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
      const lines = (function(s, D) { if (s.tool === 'bezout') {
  return [
    'Coprime p(z) = z^2 + 1 (zeros +-i) and q(z) = z^2 - z - 2 (zeros 2, -1) | Map T : P_1(C) x P_1(C) -> P_3(C), T(r, s) = r*p + s*q.',
    'Equal dims: dim(P_1 x P_1) = 2 + 2 = 4 === dim P_3(C); null T = {(0, 0)} => T is surjective by Theorem 3.65.',
    'Exact Rational Preimage of 1 (verified in ch04_checks.py): r(z) = (4 - z)/10 and s(z) = (-3 + z)/10 satisfy r(z)p(z) + s(z)q(z) === 1.'
  ];
}
return [
  'Evaluation Map T : P_m(F) -> F^{m+1}, T(p) = (p(z_1), .., p(z_{m+1})) at distinct nodes z_1, .., z_{m+1}.',
  'Injectivity: p in null T => p has m + 1 zeros while deg p <= m => p = 0 by Theorem 4.8.',
  'Equal dims: dim P_m(F) = m + 1 === dim F^{m+1} => Theorem 3.65 proves T is invertible (existence + uniqueness in 4 lines).'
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
