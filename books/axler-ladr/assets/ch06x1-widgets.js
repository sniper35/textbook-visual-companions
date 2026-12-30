/* Axler, Linear Algebra Done Right 4e, ch06x1 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X1 || {};
  const tb = document.getElementById('ch06x1-summary-tbody');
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
    const fig = document.getElementById('w-6a6-6a11-variational-orthogonality-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "u2", "label": "Choose u = (3, u_2) Relative to v = (1, 3) (Orthogonal at u_2 = -1)", "kind": "range", "min": -3, "max": 3, "step": 1, "val": -1}, {"key": "a", "label": "Scalar Step a in u + av", "kind": "range", "min": -1.5, "max": 1.5, "step": 0.1, "val": -0.3}];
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
      const lines = (function(s, D) { const u1 = 3, u2 = s.u2, v1 = 1, v2 = 3, a = s.a;
const ip = u1 * v1 + u2 * v2;
const nu = Math.sqrt(u1 * u1 + u2 * u2);
const nua = Math.sqrt((u1 + a * v1) * (u1 + a * v1) + (u2 + a * v2) * (u2 + a * v2));
const astar = -ip / 10;
const nmin = Math.sqrt((u1 + astar * v1) * (u1 + astar * v1) + (u2 + astar * v2) * (u2 + astar * v2));
return [
  'u = (3, ' + u2 + '), v = (1, 3): <u, v> = ' + ip + ', ||u|| = ' + nu.toFixed(4) + ', current ||u + (' + a.toFixed(1) + ')v|| = ' + nua.toFixed(4) + '.',
  'Optimal Test Scalar from Proof of 6A.6: a* = -<u, v>/||v||^2 = ' + astar.toFixed(2) + ' gives min_a ||u + av|| = ' + nmin.toFixed(4) + '.',
  'Verdict (6A.6): ' + (ip === 0 ? '<u, v> = 0 => a* = 0, so ||u|| <= ||u + av|| holds for every a in F.' : '<u, v> ≠ 0 => at a* = ' + astar.toFixed(2) + ', ||u + a*v|| = ' + nmin.toFixed(4) + ' < ||u|| = ' + nu.toFixed(4) + ' (violates ||u|| <= ||u + av||).')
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
    const fig = document.getElementById('w-6a8-6a10-unit-ball-inequality-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ru", "label": "Norm ||u|| in [0, 1]", "kind": "range", "min": 0, "max": 1, "step": 0.1, "val": 0.6}, {"key": "rv", "label": "Norm ||v|| in [0, 1]", "kind": "range", "min": 0, "max": 1, "step": 0.1, "val": 0.8}, {"key": "ang", "label": "Angle theta Between u and v (degrees)", "kind": "range", "min": 0, "max": 180, "step": 15, "val": 30}];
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
      const lines = (function(s, D) { const ru = s.ru, rv = s.rv, th = s.ang * Math.PI / 180;
const ip_abs = ru * rv * Math.abs(Math.cos(th));
const lhs = Math.sqrt(Math.max(0, 1 - ru * ru)) * Math.sqrt(Math.max(0, 1 - rv * rv));
const mid = 1 - ru * rv;
const rhs = 1 - ip_abs;
return [
  'Parameters: ||u|| = ' + ru.toFixed(1) + ', ||v|| = ' + rv.toFixed(1) + ', theta = ' + s.ang + ' deg => |<u, v>| = ' + ip_abs.toFixed(4) + '.',
  'Two-Step Chain in Proof of 6A.10: LHS sqrt(1-||u||^2)sqrt(1-||v||^2) = ' + lhs.toFixed(4) + ' <= 1 - ||u||||v|| = ' + mid.toFixed(4) + ' <= RHS 1 - |<u, v>| = ' + rhs.toFixed(4) + '.',
  'Slack RHS - LHS = ' + (rhs - lhs).toFixed(4) + ' >= 0 (vanishes iff ||u|| = ||v|| and u, v are collinear).'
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
    const fig = document.getElementById('w-6a12-reciprocal-sum-minimizer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Positive Number a (with c = 2, d = 2)", "kind": "range", "min": 0.5, "max": 5, "step": 0.5, "val": 2}, {"key": "b", "label": "Positive Number b", "kind": "range", "min": 0.5, "max": 5, "step": 0.5, "val": 2}];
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
      const lines = (function(s, D) { const a = s.a, b = s.b, c = 2, d = 2;
const sum1 = a + b + c + d;
const sum2 = 1/a + 1/b + 1/c + 1/d;
const prod = sum1 * sum2;
const eq = Math.abs(a - 2) < 1e-12 && Math.abs(b - 2) < 1e-12;
return [
  '(a, b, c, d) = (' + a.toFixed(1) + ', ' + b.toFixed(1) + ', 2.0, 2.0): (a+b+c+d) = ' + sum1.toFixed(2) + ',  (1/a+1/b+1/c+1/d) = ' + sum2.toFixed(4) + '.',
  'Product (a+b+c+d)(1/a+1/b+1/c+1/d) = ' + prod.toFixed(4) + ' >= 16.0000 (Cauchy-Schwarz on u=(sqrt(a).sqrt(d)), v=(1/sqrt(a).1/sqrt(d))).',
  'Equality Status (6A.12b): ' + (eq ? 'Equality achieved (16.0000) because a = b = c = d = 2.' : 'Strict inequality (> 16) because (a, b, c, d) are not all equal.')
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
