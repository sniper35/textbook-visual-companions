/* Axler, Linear Algebra Done Right 4e, ch06x6 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH06X6 || {};
  const tb = document.getElementById('ch06x6-summary-tbody');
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
    const fig = document.getElementById('w-6c3-r4-subspace-complement-onb');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "vec", "label": "Test Decomposition v = P_U v + P_{U^perp} v on R^4 Vector", "kind": "select", "val": "gen", "options": [["gen", "General Vector v = (1, 1, 1, 1) -> Nonzero in Both U and U^perp"], ["in_u", "Generator u_2 = (-5, 4, 3, 2) -> Lies Purely in U (P_{U^perp} v = 0)"], ["in_perp", "Normal Vector n_1 = (1, 0, 1, 1) -> Lies Purely in U^perp (P_U v = 0)"]]}];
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
      const lines = (function(s, D) { const vecs = { gen: [1,1,1,1], in_u: [-5,4,3,2], in_perp: [1,0,1,1] };
const v = vecs[s.vec];
const e1 = [1,2,3,-4].map(x => x / Math.sqrt(30));
const e2 = [-77,56,39,38].map(x => x / Math.sqrt(12030));
const f1 = [1,0,1,1].map(x => x / Math.sqrt(3));
const f2 = [13,27,-17,4].map(x => x / Math.sqrt(1203));
function dot(a,b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]; }
const c1 = dot(v,e1), c2 = dot(v,e2), d1 = dot(v,f1), d2 = dot(v,f2);
const pu = [0,1,2,3].map(i => c1*e1[i] + c2*e2[i]);
const pw = [0,1,2,3].map(i => d1*f1[i] + d2*f2[i]);
return [
  'ONB of U: e_1 = (1,2,3,-4)/sqrt(30), e_2 = (-77,56,39,38)/sqrt(12030) | ONB of U^perp: f_1 = (1,0,1,1)/sqrt(3), f_2 = (13,27,-17,4)/sqrt(1203).',
  'For v = (' + v.join(', ') + '): P_U v = (' + pu.map(x=>x.toFixed(3)).join(', ') + '),  P_{U^perp} v = (' + pw.map(x=>x.toFixed(3)).join(', ') + ').',
  'Ex 6C.5 Check (P_U v + P_{U^perp} v === v): (' + [0,1,2,3].map(i=>(pu[i]+pw[i]).toFixed(3)).join(', ') + '),  <P_U v, P_{U^perp} v> = ' + dot(pu,pw).toExponential(2) + '.'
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
    const fig = document.getElementById('w-6c9-6c10-oblique-vs-orthogonal-idempotent');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "sh", "label": "Shear Parameter s in Idempotent P = [[1, s], [0, 0]] on R^2", "kind": "range", "min": -2.0, "max": 2.0, "step": 0.5, "val": 1.0}];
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
      const lines = (function(s, D) { const sh = s.sh;
// P(x, y) = (x + sh*y, 0): P^2(x, y) = P(x + sh*y, 0) = (x + sh*y, 0) = P(x, y) ALWAYS.
// range P = span((1, 0)); null P = span((-sh, 1)); <range, null> = -sh
// Max of ||P(x, y)|| / ||(x, y)|| is sqrt(1 + sh^2) achieved at (1, sh)/sqrt(1+sh^2).
const op_norm = Math.sqrt(1 + sh * sh);
const orth = Math.abs(sh) < 1e-12;
return [
  'Operator P(x, y) = (x + (' + sh.toFixed(1) + ')y, 0): P^2 = P holds for every s; range P = span((1, 0)), null P = span((' + (-sh).toFixed(1) + ', 1)).',
  'Ex 6C.9 Orthogonality Test: <(1, 0), (' + (-sh).toFixed(1) + ', 1)> = ' + (-sh).toFixed(2) + ' | Ex 6C.10 Max Gain sup_{||v||=1} ||Pv|| = sqrt(1 + s^2) = ' + op_norm.toFixed(4) + '.',
  'Verdict: ' + (orth ? 's = 0 => null P perp range P and ||Pv|| <= ||v|| => P = P_{span(e_1)} is an orthogonal projection.' : 's ≠ 0 => oblique idempotent: violates null P perp range P (6C.9) And violates ||Pv|| <= ||v|| at v = (1, ' + sh.toFixed(1) + ') (6C.10).')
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
    const fig = document.getElementById('w-6c11-6c12-invariant-vs-reducing-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "b", "label": "Upper-Right Entry b in T = [[2, b], [c, 5]] (with U = span(e_1), P_U = diag(1, 0))", "kind": "range", "min": -2, "max": 2, "step": 1, "val": 2}, {"key": "c", "label": "Lower-Left Entry c in T = [[2, b], [c, 5]]", "kind": "range", "min": -2, "max": 2, "step": 1, "val": 0}];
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
// P_U = [[1,0],[0,0]]: P_U T P_U = [[2, 0], [0, 0]], T P_U = [[2, 0], [c, 0]], P_U T = [[2, b], [0, 0]]
const u_inv = (c === 0);
const both_inv = (b === 0 && c === 0);
return [
  'T = [[2, ' + b + '], [' + c + ', 5]], U = span(e_1), U^perp = span(e_2): P_U T P_U = [[2,0],[0,0]], T P_U = [[2,0],[' + c + ',0]], P_U T = [[2,' + b + '],[0,0]].',
  'Ex 6C.11 (P_U T P_U === T P_U <=> c = 0): ' + (u_inv ? 'Holds (U = span(e_1) is T-invariant).' : 'Fails (Te_1 = (2, ' + c + ') escapes U).'),
  'Ex 6C.12 (P_U T === T P_U <=> b = 0 & c = 0): ' + (both_inv ? 'Holds (both U and U^perp are T-invariant => T is block-diagonal).' : (u_inv ? 'Fails because b = ' + b + ' ≠ 0 makes Te_2 = (' + b + ', 5) escape U^perp.' : 'Fails.'))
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
