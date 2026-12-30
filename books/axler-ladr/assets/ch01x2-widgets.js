/* Axler, Linear Algebra Done Right 4e, ch01x2 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH01X2 || {};
  const tb = document.getElementById('ch01x2-summary-tbody');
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
    const fig = document.getElementById('w-1b1-1b5-axiom-deduction-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "ex", "label": "Select Section 1B Proof or Logical Puzzle", "kind": "select", "val": "1b5", "options": [["1b1", "1B.1: Double Additive Inverse -(-v) = v"], ["1b2", "1B.2: Zero-Product Dichotomy (av = 0 => a = 0 or v = 0)"], ["1b3", "1B.3: Unique Solution x = (1/3)(w - v) to v + 3x = w"], ["1b4", "1B.4: Why the Empty Set Fails Only One Requirement of 1.20"], ["1b5", "1B.5: Replacing Additive-Inverse Axiom With 0v = 0"]]}];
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
      const lines = (function(s, D) { const t = {
  '1b1': [
    'By Definition 1.20 & Notation 1.28, (-v) is the unique element satisfying v + (-v) = 0.',
    'By commutativity, (-v) + v = 0 as well, which means v satisfies the defining equation of the additive inverse of (-v).',
    'By uniqueness of additive inverses (Result 1.27), the additive inverse -(-v) of (-v) must equal v.'
  ],
  '1b2': [
    'Case 1: If a === 0 in F, the disjunction "a = 0 or v = 0" is already true.',
    'Case 2: If a ≠ 0 in F, multiply av = 0 by scalar reciprocal 1/a in F: (1/a)(av) = (1/a)0.',
    'Left side = ((1/a)a)v = 1v = v (associativity + unit axiom 1.20); Right side = 0 (Result 1.31: scalar * 0_V = 0_V) -> v = 0.'
  ],
  '1b3': [
    'Existence: Since 3 ≠ 0 in F in {R, C}, set x = (1/3)(w - v); then v + 3x = v + (3*(1/3))(w - v) = v + (w - v) = w.',
    'Uniqueness: Suppose v + 3x = w and v + 3y = w; adding -v on the left of each gives 3x = w - v and 3y = w - v.',
    'Scaling both by 1/3 gives x = 1x = ((1/3)*3)x = (1/3)(w - v) = y -> x is unique.'
  ],
  '1b4': [
    'Every universally quantified statement "For all u, v in V, P(u,v)" is vacuously true when V = {} (no counterexample exists in {}).',
    'That includes commutativity, both associativities, additive inverse ("For every v in V.."), 1v = v, and both distributivities.',
    'Only "Additive identity: There exists an element 0 in V.." asserts existence unconditionally, so {} fails only Additive Identity.'
  ],
  '1b5': [
    'Direction 1 (Original 1.20 => New): Result 1.30 proved 0v = 0 for all v in any vector space satisfying 1.20.',
    'Direction 2 (New => Original 1.20): Assuming 0v = 0 + remaining axioms (1v = v & (a+b)v = av + bv), test w = (-1)v:',
    'v + (-1)v = 1v + (-1)v = (1 + (-1))v = 0v = 0 -> every v has an additive inverse w = (-1)v, so both definitions define the exact same spaces.'
  ]
};
return t[s.ex]; })(state, D);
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
    const fig = document.getElementById('w-1b6-extended-reals-tester');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "test", "label": "Test Vector-Space Axiom on R U {+inf, -inf}", "kind": "select", "val": "assoc", "options": [["assoc", "Associativity Failure: (t + inf) + (-inf) vs t + (inf + (-inf))"], ["dist_s", "Scalar Distributivity Failure: (a + b)*inf vs a*inf + b*inf"], ["passes", "Axioms That Actually Pass (0, Inverses, Commutativity, 1*v = v)"]]}, {"key": "t_val", "label": "Finite Real Offset t ≠ 0 (for Associativity Test)", "kind": "range", "min": 1, "max": 9, "step": 1, "val": 5}];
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
      const lines = (function(s, D) { if (s.test === 'assoc') {
  return [
    'Test Triple in R U {inf, -inf}: u = ' + s.t_val + ', v = +inf, w = -inf.',
    'Left Grouping: (' + s.t_val + ' + inf) + (-inf) = inf + (-inf) = 0.',
    'Right Grouping: ' + s.t_val + ' + (inf + (-inf)) = ' + s.t_val + ' + 0 = ' + s.t_val + ' ≠ 0 -> associativity fails (not a vector space).'
  ];
}
if (s.test === 'dist_s') {
  return [
    'Test Scalars a = -1, b = 2 in R with vector v = +inf:',
    'Left Side (a + b)v: (-1 + 2) * inf = 1 * inf = +inf.',
    'Right Side av + bv: (-1)*inf + 2*inf = (-inf) + (+inf) = 0 ≠ +inf -> distributivity fails.'
  ];
}
return [
  'Deceptive Passes on R U {inf, -inf}: 0 is an additive identity (0 + inf = inf, 0 + (-inf) = -inf).',
  'Every element has an additive inverse (-t for t in R, -inf for +inf since inf + (-inf) = 0), and 1 * (+/-inf) = +/-inf.',
  'Moral: Checking 0, inverses, and 1v = v is not enough when + and * are newly defined: associativity and distributivity are essential.'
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
    const fig = document.getElementById('w-1b8-complexification-explorer');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "a", "label": "Scalar Re(lambda) = a", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 2}, {"key": "b", "label": "Scalar Im(lambda) = b", "kind": "range", "min": -3, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const u = [3, -1], v = [1, 4];
const reU = [s.a * u[0] - s.b * v[0], s.a * u[1] - s.b * v[1]];
const imV = [s.a * v[0] + s.b * u[0], s.a * v[1] + s.b * u[1]];
return [
  'Sample Vector in V_C (with V = R^2): u + iv = (3, -1) + i(1, 4) | Complex Scalar: a + bi = ' + s.a + ' + (' + s.b + ')i.',
  '1B.8 Action (a + bi)(u + iv) = (au - bv) + i(av + bu) = (' + reU[0] + ', ' + reU[1] + ') + i(' + imV[0] + ', ' + imV[1] + ').',
  'Notice i * (u + iv) = (-v) + iu (squaring i twice gives i*(i(u+iv)) = -u - iv = (-1)(u+iv), verifying (i*i)w = (-1)w).'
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
