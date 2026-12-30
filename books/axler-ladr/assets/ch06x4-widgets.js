/* Axler, Linear Algebra Done Right 4e, ch06x4 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X4 || {};
  const tb = document.getElementById('ch06x4-summary-tbody');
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
    const fig = document.getElementById('w-6b4-6b5-fourier-bessel-approximator');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "fn", "label": "Select Continuous Function f in C[-pi, pi]", "kind": "select", "val": "parab", "options": [["parab", "f(x) = x^2 on [-pi, pi] (Even: a_0 = 2*pi^{3/2}/3, a_k = (-1)^k * 4*sqrt(pi)/k^2)"], ["tent", "f(x) = |x| on [-pi, pi] (Even: a_0 = pi^{3/2}, odd a_k = -4/(sqrt(pi)*k^2))"]]}, {"key": "N", "label": "Harmonic Cutoff N", "kind": "range", "min": 1, "max": 12, "step": 1, "val": 4}];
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
      const lines = (function(s, D) { const pi = Math.PI, N = s.N;
let energy = 0, partial = 0;
if (s.fn === 'parab') {
  energy = 2 * Math.pow(pi, 5) / 5;
  const a0 = 2 * Math.pow(pi, 1.5) / 3;
  partial = 0.5 * a0 * a0;
  for (let k = 1; k <= N; k++) { const ak = 4 * Math.sqrt(pi) / (k * k); partial += ak * ak; }
} else {
  energy = 2 * Math.pow(pi, 3) / 3;
  const a0 = Math.pow(pi, 1.5);
  partial = 0.5 * a0 * a0;
  for (let k = 1; k <= N; k++) if (k % 2 === 1) { const ak = -4 / (Math.sqrt(pi) * k * k); partial += ak * ak; }
}
const pct = (partial / energy) * 100;
return [
  'Total L^2 Norm Squared int_{-pi}^pi f(x)^2 dx = ' + energy.toFixed(6) + ' (100% energy).',
  'Ex 6B.5 Partial Bessel Sum at N = ' + N + ' (2N + 1 = ' + (2*N + 1) + ' orthonormal functions): ' + partial.toFixed(6) + ' (' + pct.toFixed(4) + '%).',
  'Residual ||w_N||^2 = ' + (energy - partial).toFixed(6) + ' >= 0 (monotone convergence to 0 as N -> inf by Fourier completeness).'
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
    const fig = document.getElementById('w-6b6-perturbation-radius-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "n", "label": "Dimension n = dim V", "kind": "range", "min": 2, "max": 9, "step": 1, "val": 4}, {"key": "r", "label": "Perturbation Ratio r = ||e_k - v_k|| / (1 / sqrt(n)) (Sharp Collapse at r = 1.0)", "kind": "range", "min": 0.2, "max": 1.2, "step": 0.1, "val": 1.0}];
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
      const lines = (function(s, D) { const n = s.n, r = s.r;
const thresh = 1 / Math.sqrt(n);
const dist = r * thresh;
const sum_norm = Math.abs(1 - r) * Math.sqrt(n);
const collapse = Math.abs(r - 1.0) < 1e-12;
return [
  'Dimension n = ' + n + ': Sharp stability threshold 1/sqrt(' + n + ') = ' + thresh.toFixed(4) + '; current ||e_k - v_k|| = ' + dist.toFixed(4) + ' (r = ' + r.toFixed(1) + ').',
  'Perturbed Vectors v_k = e_k - (' + r.toFixed(1) + '/' + n + ')(e_1 + .. + e_' + n + '): ||v_1 + .. + v_' + n + '|| = ' + sum_norm.toFixed(4) + '.',
  'Verdict (6B.6): ' + (r < 0.999 ? 'r < 1 => ||e_k - v_k|| < 1/sqrt(n), so 6B.6(a) guarantees v_1, .., v_n is a basis.' : (collapse ? 'r = 1.0 (6B.6b Counterexample): ||e_k - v_k|| === 1/sqrt(n) and v_1 + .. + v_n === 0 (dependent).' : 'r > 1 => outside 1/sqrt(n) stability ball.'))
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
    const fig = document.getElementById('w-6b8-6b12-shifted-legendre-riesz-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "p", "label": "Test Polynomial p(x) = a_0 + a_1 x + a_2 x^2: Choose Quadratic Coefficient a_2 (with a_0=1, a_1=-2)", "kind": "range", "min": -4, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const a0 = 1, a1 = -2, a2 = s.p;
// Ex 6B.11: p(1/2) = a0 + a1/2 + a2/4; check int_0^1 p(x)(-3/2 + 15x - 15x^2) dx
const p_half = a0 + 0.5 * a1 + 0.25 * a2;
// int_0^1 1*q11 = 1, int_0^1 x*q11 = 1/2, int_0^1 x^2*q11 = 1/4
const ip_q11 = a0 * 1 + a1 * 0.5 + a2 * 0.25;
// Ex 6B.12: int_0^1 (a0 + a1 x + a2 x^2) cos(pi x) dx = a0*0 + a1*(-2/pi^2) + a2*(-2/pi^2)
const phi12 = (a1 + a2) * (-2 / (Math.PI * Math.PI));
// int_0^1 (a0 + a1 x + a2 x^2) * (12/pi^2)(1 - 2x) dx = (12/pi^2)*(a0*0 + a1*(-1/6) + a2*(-1/6))
const ip_q12 = (12 / (Math.PI * Math.PI)) * (a1 * (-1/6) + a2 * (-1/6));
return [
  'Test Polynomial p(x) = 1 - 2x + (' + a2 + ')x^2 in P_2(R) on [0, 1]:',
  'Ex 6B.11 (q(x) = -3/2 + 15x - 15x^2): p(1/2) = ' + p_half.toFixed(6) + ' === int_0^1 p(x) q(x) dx = ' + ip_q11.toFixed(6) + '.',
  'Ex 6B.12 (q(x) = (12/pi^2)(1 - 2x)): int_0^1 p(x) cos(pi x) dx = ' + phi12.toFixed(6) + ' === int_0^1 p(x) q(x) dx = ' + ip_q12.toFixed(6) + '.'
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
