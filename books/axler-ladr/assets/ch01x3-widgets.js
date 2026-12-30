/* Axler, Linear Algebra Done Right 4e, ch01x3 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH01X3 || {};
  const tb = document.getElementById('ch01x3-summary-tbody');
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
    const fig = document.getElementById('w-1c1-1c6-subspace-verdict-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "item", "label": "Select Exercise Subset to Audit via Result 1.34", "kind": "select", "val": "1c6b", "options": [["1c1a", "1C.1(a) & (d): {x_1 + 2x_2 + 3x_3 = 0} and {x_1 = 5x_3} in F^3"], ["1c1bc", "1C.1(b) & (c): {x_1 + 2x_2 + 3x_3 = 4} and {x_1 x_2 x_3 = 0} in F^3"], ["1c3_4", "1C.3 & 1C.4: {f'(-1) = 3f(2)} and {int_0^1 f = b}"], ["1c5", "1C.5: Real Plane R^2 Inside Complex Space C^2"], ["1c6b", "1C.6(a) vs 1C.6(b): {(a, b, c) : a^3 = b^3} Over R^3 vs Over C^3"]]}];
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
      const lines = (function(s, D) { const out = {
  '1c1a': [
    '1C.1(a) {x_1 + 2x_2 + 3x_3 = 0}: 0+0+0=0 (0 in U); (u_1+w_1)+2(u_2+w_2)+3(u_3+w_3)=0+0=0; a(u_1+2u_2+3u_3)=0 -> subspace.',
    '1C.1(d) {x_1 = 5x_3}: 0 = 5*0 (0 in U); u_1+w_1 = 5(u_3+w_3); a*u_1 = 5(a*u_3) -> subspace.',
    'Both are homogeneous linear equations through the origin in F^3.'
  ],
  '1c1bc': [
    '1C.1(b) {x_1 + 2x_2 + 3x_3 = 4}: Plugging (0,0,0) gives 0 ≠ 4 -> fails 0 in U -> not a subspace.',
    '1C.1(c) {x_1 x_2 x_3 = 0}: Passes 0 in U and scalar mult, but (1,1,0) + (0,0,1) = (1,1,1) has product 1 ≠ 0 -> not a subspace.',
    'Shows degree-3 polynomial zero sets (unions of planes) fail additive closure.'
  ],
  '1c3_4': [
    '1C.3 {f diffble on (-4,4) : f\'(-1) = 3f(2)}: 0\'(-1)=0=3*0(2); (f+g)\'(-1)=3(f+g)(2); (af)\'(-1)=3(af)(2) -> subspace of R^(-4,4).',
    '1C.4 {f in C[0,1] : int_0^1 f = b}: If subspace, 0 in U forces b = int_0^1 0 dx = 0.',
    'When b = 0, integral linearity int_0^1 (f+g) = 0 and int_0^1 (af) = a*0 = 0 confirms U is a subspace iff b === 0.'
  ],
  '1c5': [
    'Ambient space is C^2 over scalar field F = C.',
    'R^2 contains (0,0) and is closed under addition, yet fails complex scalar multiplication:',
    'For scalar i in C and vector (1, 0) in R^2, i*(1, 0) = (i, 0) is not in R^2 -> not a subspace of C^2.'
  ],
  '1c6b': [
    '1C.6(a) in R^3: Real map t -> t^3 is bijective, so a^3 = b^3 <=> a = b -> plane {(a, a, c)} is a subspace of R^3.',
    '1C.6(b) in C^3: Let omega = (-1 + sqrt(3)i)/2 (omega^3 = 1). Vectors u = (1, 1, 0) and w = (1, omega, 0) both satisfy a^3 = b^3.',
    'Their sum u + w = (2, 1 + omega, 0) has a^3 = 8 whereas b^3 = (1 + omega)^3 = -1 ≠ 8 -> not a subspace of C^3.'
  ]
};
return out[s.item]; })(state, D);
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
    const fig = document.getElementById('w-1c7-1c9-counterexample-builder');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Non-Subspace Construction", "kind": "select", "val": "1c9", "options": [["1c7", "1C.7: Nonempty Additive Subgroup U = Z^2 subseteq R^2"], ["1c8", "1C.8: Scalar-Closed Cone U = {(x, y) in R^2 : x y = 0}"], ["1c9", "1C.9: Sum of Periodic Functions cos(2*pi*x) + cos(2*pi*sqrt(2)*x)"]]}];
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
      const lines = (function(s, D) { const w = {
  '1c7': [
    'Construction: U = Z^2 = {(m, n) : m, n in Z} (or Q^2) inside real vector space R^2.',
    'Passes Hypotheses: Nonempty ((0,0) in Z^2), closed under addition, and closed under additive inverses (-m, -n) in Z^2.',
    'Fails Subspace Test: Take scalar a = 1/2 (or sqrt(2)) in R and u = (1, 0) in Z^2 -> a*u = (1/2, 0) is not in Z^2.'
  ],
  '1c8': [
    'Construction: U = {(x, y) in R^2: x*y = 0} (the union of the x-axis and y-axis in R^2).',
    'Passes Scalar Closure: For any a in R and (x, y) in U, (ax)(ay) = a^2(xy) = a^2 * 0 = 0 -> a*(x,y) in U (and (0,0) in U).',
    'Fails Additive Closure: (1, 0) in U and (0, 1) in U, yet (1, 0) + (0, 1) = (1, 1) has 1*1 = 1 ≠ 0 -> not a subspace.'
  ],
  '1c9': [
    'Choose f(x) = cos(2*pi*x) (period 1 > 0) and g(x) = cos(2*pi*sqrt(2)*x) (period 1/sqrt(2) > 0), both periodic in R^R.',
    'Consider h(x) = f(x) + g(x): notice h(0) = 1 + 1 = 2, and h(p) = 2 requires cos(2*pi*p) = 1 and cos(2*pi*sqrt(2)*p) = 1.',
    'That forces p = m in Z and sqrt(2)*p = n in Z; if p > 0 then sqrt(2) = n/m in Q (contradiction) -> h has no period p > 0.'
  ]
};
return w[s.ex]; })(state, D);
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
    const fig = document.getElementById('w-1c10-1c12-intersection-union-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "rel", "label": "Relative Geometry of Subspaces U_1 and U_2", "kind": "select", "val": "transverse", "options": [["transverse", "Two Distinct Lines Through Origin in R^2: U_1 = {(x,0)}, U_2 = {(0,y)}"], ["nested", "Nested Subspaces in R^3: U_1 = line {(x,0,0)} subseteq U_2 = plane {(x,y,0)}"]]}];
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
      const lines = (function(s, D) { if (s.rel === 'nested') {
  return [
    '1C.10-11 Intersection: U_1 cap U_2 = U_1 = {(x, 0, 0)} (always a subspace).',
    '1C.12 Union: Because U_1 subseteq U_2, U_1 cup U_2 = U_2 = {(x, y, 0)}, which is a subspace.',
    'Confirms the (<=) direction of Exercise 1C.12: containment makes U_1 cup U_2 collapse to the larger subspace.'
  ];
}
return [
  '1C.10-11 Intersection: U_1 cap U_2 = {(0, 0)} (trivial zero subspace, always a subspace).',
  '1C.12 Union Contrapositive Witness: Pick u = (1, 0) in U_1 \\ U_2 and w = (0, 1) in U_2 \\ U_1.',
  'Sum Escape: u + w = (1, 1) lies in neither U_1 nor U_2 -> U_1 cup U_2 fails additive closure and is not a subspace.'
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
