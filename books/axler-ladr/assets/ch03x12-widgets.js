/* Axler, Linear Algebra Done Right 4e, ch03x12 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X12 || {};
  const tb = document.getElementById('ch03x12-summary-tbody');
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
    const fig = document.getElementById('w-3f3-3f6-separation-kernel-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c", "label": "Scalar Multiplier c in beta = c * phi + delta * psi_extra", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 3}, {"key": "delta", "label": "Perturbation delta on e_2 (0 => null phi <= null beta; \u2260 0 => violates inclusion)", "kind": "range", "min": -2, "max": 2, "step": 1, "val": 0}];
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
      const lines = (function(s, D) { const c = s.c, d = s.delta;
return [
  'Fix phi(x, y, z) = x - 2y + z on R^3 -> null phi = span(u_1=(2,1,0), u_2=(-1,0,1)), and anchor v_0 = (1,0,0) has phi(v_0) = 1 (3F.3).',
  'Test functional beta(x, y, z) = ' + c + '*(x - 2y + z) + (' + d + ')*y = ' + c + 'x + (' + (-2*c + d) + ')y + ' + c + 'z.',
  d === 0 ? 'On null phi: beta(u_1) = 0 and beta(u_2) = 0 (null phi <= null beta) <-> beta === ' + c + ' * phi (Exercise 3F.6 confirmed).' : 'At u_1 = (2, 1, 0) in null phi: beta(u_1) = ' + d + ' ≠ 0 -> null phi not <= null beta because beta is not a scalar multiple of phi.'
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
    const fig = document.getElementById('w-3f9-3f10-taylor-dual-basis-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Expansion Center a (a = 0 for 3F.9, a = 5 for 3F.10)", "kind": "select", "val": "5", "options": [["0", "a = 0 (Exercise 3F.9): Monomial Basis 1, x, x^2, x^3"], ["5", "a = 5 (Exercise 3F.10): Shifted Basis 1, x - 5, (x - 5)^2, (x - 5)^3"]]}, {"key": "c3", "label": "Cubic Coefficient in p(x) = 2 - 3x + x^2 + c_3 * x^3", "kind": "range", "min": -2, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const a = Number(s.a), c3 = s.c3;
const p0 = 2 - 3*a + a*a + c3*a*a*a;
const p1 = -3 + 2*a + 3*c3*a*a;
const p2 = (2 + 6*c3*a) / 2;
const p3 = (6*c3) / 6;
if (a === 0) {
  return [
    'Test Polynomial p(x) = 2 - 3x + x^2 + (' + c3 + ')x^3 in P_3(R) | Basis: 1, x, x^2, x^3.',
    'Dual Basis Evaluations phi_k(p) = p^(k)(0) / k!: phi_0=' + p0 + ', phi_1=' + p1 + ', phi_2=' + p2 + ', phi_3=' + p3 + '.',
    'Theorem 3.114 Reconstruction: p(x) = ' + p0 + '*1 + (' + p1 + ')*x + (' + p2 + ')*x^2 + (' + p3 + ')*x^3.'
  ];
}
return [
  'Test Polynomial p(x) = 2 - 3x + x^2 + (' + c3 + ')x^3 in P_3(R) | Shifted Basis: 1, (x-5), (x-5)^2, (x-5)^3.',
  'Dual Basis Evaluations phi_k(p) = p^(k)(5) / k!: phi_0=' + p0 + ', phi_1=' + p1 + ', phi_2=' + p2 + ', phi_3=' + p3 + '.',
  'Theorem 3.114 Reconstruction: p(x) = ' + p0 + ' + (' + p1 + ')(x-5) + (' + p2 + ')(x-5)^2 + (' + p3 + ')(x-5)^3 (exact identity).'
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
    const fig = document.getElementById('w-3f8-3f11-primal-dual-expansion');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "vx", "label": "Vector Coordinate v_x (with v_y = 2)", "kind": "range", "min": -4, "max": 6, "step": 1, "val": 3}, {"key": "px", "label": "Functional Weight a in psi(x, y) = a*x + 5*y", "kind": "range", "min": -3, "max": 5, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const vx = s.vx, vy = 2, a = s.px, b = 5;
const phi1_v = 1.5*vx - 2.5*vy, phi2_v = -vx + 2*vy;
const psi_v1 = a*4 + b*2, psi_v2 = a*5 + b*3;
const direct = a*vx + b*vy;
const paired = psi_v1 * phi1_v + psi_v2 * phi2_v;
return [
  'Basis v_1=(4,2), v_2=(5,3) (Ex 3.83): dual basis phi_1(x,y) = 1.5x - 2.5y = ' + phi1_v + ', phi_2(x,y) = -x + 2y = ' + phi2_v + '.',
  'Primal Expansion (3.114 & 3F.8): (' + vx + ', 2) = (' + phi1_v + ')*(4,2) + (' + phi2_v + ')*(5,3).',
  'Dual Expansion (3F.11): psi = ' + psi_v1 + '*phi_1 + ' + psi_v2 + '*phi_2 -> psi(v) = ' + paired + ' === ' + direct + '.'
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
