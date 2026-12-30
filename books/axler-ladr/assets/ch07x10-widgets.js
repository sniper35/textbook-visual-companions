/* Axler, Linear Algebra Done Right 4e, ch07x10 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH07X10 || {};
  const tb = document.getElementById('ch07x10-summary-tbody');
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
    const fig = document.getElementById('w-7e2-7e4-unit-sphere-stretch-interval-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "deg", "label": "Unit Vector Angle theta (deg) in v = (cos theta, sin theta) (0 deg Hits s_2 = 1; 90 deg Hits s_1 = 4)", "kind": "range", "min": 0, "max": 90, "step": 5, "val": 30}];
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
const x = Math.cos(r), y = Math.sin(r);
// T(x, y) = (-4y, x), ||T(x, y)|| = sqrt(16 sin^2 + cos^2)
const tv = [-4 * y, x];
const n_tv = Math.hypot(tv[0], tv[1]);
return [
  'Ex 7E.5 Operator T(x, y) = (-4y, x) on C^2: singular values s_1 = 4 (e_1 = (0,1) -> f_1 = (-1,0)) and s_2 = 1 (e_2 = (1,0) -> f_2 = (0,1)).',
  'Unit Vector v(' + s.deg + ' deg) = (' + x.toFixed(4) + ', ' + y.toFixed(4) + ')  =>  Tv = (' + tv[0].toFixed(4) + ', ' + tv[1].toFixed(4) + '),  ||Tv|| = ' + n_tv.toFixed(4) + ' in [1, 4].',
  'Ex 7E.2 Schmidt Pairs: T(0,1) = 4(-1,0) & T^*(-1,0) = 4(0,1) (s_1 = 4);  T(1,0) = 1(0,1) & T^*(0,1) = 1(1,0) (s_2 = 1).' 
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
    const fig = document.getElementById('w-7e6-legendre-differentiation-svd-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c1", "label": "Constant Mode Weight c_1 on e_1(x) = 1 (Singular Value 0)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 0}, {"key": "c2", "label": "Linear Mode Weight c_2 on e_2(x) = sqrt(3)(2x - 1) (Singular Value 2*sqrt(3) = 3.4641)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 1}, {"key": "c3", "label": "Quadratic Mode Weight c_3 on e_3(x) = sqrt(5)(6x^2 - 6x + 1) (Singular Value 2*sqrt(15) = 7.7460)", "kind": "range", "min": 0, "max": 3, "step": 1, "val": 2}];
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
      const lines = (function(s, D) { const c1 = s.c1, c2 = s.c2, c3 = s.c3;
const np2 = c1*c1 + c2*c2 + c3*c3;
if (np2 === 0) {
  return [
    'Choose at least one nonzero Legendre weight (c_1, c_2, c_3) to evaluate ||Dp|| / ||p||.',
    'Exact SVD of D on (P_2(R), int_0^1 pq): D(p) = 2*sqrt(15) <p, e_3> e_2 + 2*sqrt(3) <p, e_2> e_1.',
    'Exact Singular Values: s_1 = 2*sqrt(15) = 7.745967,  s_2 = 2*sqrt(3) = 3.464102,  s_3 = 0.'
  ];
}
// Dp = c2 * (2*sqrt(3)) * e_1 + c3 * (2*sqrt(15)) * e_2
const ndp2 = 12 * c2 * c2 + 60 * c3 * c3;
const ratio = Math.sqrt(ndp2 / np2);
return [
  'p = ' + c1 + ' e_1 + ' + c2 + ' e_2 + ' + c3 + ' e_3  =>  ||p||_{L^2[0,1]} = ' + Math.sqrt(np2).toFixed(4) + '.',
  'Dp = ' + (2*Math.sqrt(3)*c2).toFixed(4) + ' e_1 + ' + (2*Math.sqrt(15)*c3).toFixed(4) + ' e_2  =>  ||Dp||_{L^2[0,1]} = ' + Math.sqrt(ndp2).toFixed(4) + '.',
  'Gain Ratio ||Dp|| / ||p|| = ' + ratio.toFixed(6) + ' in [s_3, s_1] = [0.000000, ' + (2*Math.sqrt(15)).toFixed(6) + '] (hits 2*rt15 when c_1=c_2=0).' 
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
    const fig = document.getElementById('w-7e8-7e9-converse-svd-and-adjoint-symmetry');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "shape", "label": "Select Rectangular Linear Map T : V -> W", "kind": "select", "val": "wide", "options": [["wide", "Wide Map (Book Ex 7.79, F^4 -> F^3, Rank 2): T Has 4 SVs (5, rt2, 0, 0) vs T^* Has 3 SVs (5, rt2, 0)"], ["tall", "Tall Isometry S : F^2 -> F^4 (Rank 2): S Has 2 SVs (1, 1) vs S^* Has 4 SVs (1, 1, 0, 0)"], ["square", "Square Map T : F^3 -> F^3 (Rank 2): Both T and T^* Have Identical Full Lists (s_1, s_2, 0)"]]}];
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
      const lines = (function(s, D) { const tbl = {
  wide: [
    'T : F^4 -> F^3 (dim V = 4, dim W = 3, rank m = 2): full SV list of T has length dim V = 4 -> (5, sqrt(2), 0, 0).',
    'Adjoint T^* : F^3 -> F^4 (domain W has dim 3): full SV list of T^* has length dim W = 3 -> (5, sqrt(2), 0).',
    'Ex 7E.9 Key Precision: Full lists differ in trailing zeros when dim V ≠ dim W, yet positive singular values (5, sqrt(2)) are identical.'
  ],
  tall: [
    'Tall Isometry S : F^2 -> F^4 (S^* S = I_{F^2}): full SV list of S has length 2 -> (1, 1) (all 1s by 7.69).',
    'Adjoint S^* : F^4 -> F^2 (not injective since dim 4 > 2): full SV list of S^* has length 4 -> (1, 1, 0, 0).',
    'Again, positive singular values of S and S^* match identically: (1, 1).' 
  ],
  square: [
    'When dim V === dim W = 3 (e.g. operators T in L(V), previewing Ex 7F.29b):',
    'Both T and T^* have SV lists of the same length 3 and the same positive singular values (s_1, s_2).',
    'Padding both to length 3 forces their full singular value lists (s_1, s_2, 0) to coincide.'
  ]
};
return tbl[s.shape]; })(state, D);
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
