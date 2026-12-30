/* Axler, Linear Algebra Done Right 4e, ch03x7 - interactive & measured widgets. */
(function () {
  'use strict';
  const D = window.CH03X7 || {};
  const tb = document.getElementById('ch03x7-summary-tbody');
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
    const fig = document.getElementById('w-3c10-3c12-artin-associativity-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "view", "label": "Select Matrix Algebra Principle", "kind": "select", "val": "artin", "options": [["noncomm", "3C.10: Noncommutativity AB ≠ BA on 2x2 Matrices"], ["dist", "3C.11: Operator-Driven vs Entrywise Proof of A(B + C) = AB + AC"], ["artin", "3C.12: Emil Artin's 4-Line Matrix-Free Proof of (AB)C = A(BC)"]]}];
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
      const lines = (function(s, D) { const v = {
  noncomm: [
    'Choose A = [[0, 1], [0, 0]] and B = [[0, 0], [1, 0]] in F^{2,2}.',
    'Product AB = [[1, 0], [0, 0]], whereas Reverse Product BA = [[0, 0], [0, 1]].',
    'Since 1 ≠ 0 in F, AB ≠ BA (mirrors Exercise 3A.16\'s rank-1 basis-swap operators).'
  ],
  dist: [
    'Size compatibility: A(B + C) requires B, C both n-by-p (so B+C is n-by-p) and A size m-by-n.',
    'Then AB is m-by-p and AC is m-by-p -> AB + AC is defined and m-by-p.',
    'Operator proof: M(R)(M(S)+M(T)) = M(R)M(S+T) = M(R(S+T)) = M(RS+RT) = M(RS)+M(RT) = AB + AC (3.8, 3.35, 3.43).'
  ],
  artin: [
    'Size compatibility: (AB)C defined => A is m-by-n, B is n-by-p, C is p-by-q => BC is n-by-q => A(BC) is m-by-q.',
    'Throw matrices out: Associate standard linear maps T in L(F^q, F^p), S in L(F^p, F^n), R in L(F^n, F^m) with M(R)=A, M(S)=B, M(T)=C.',
    'Chain via 3.43 & 3.8: (AB)C = M(RS)M(T) = M((RS)T) = M(R(ST)) = M(R)M(ST) = A(BC): zero index juggling.'
  ]
};
return v[s.view]; })(state, D);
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
    const fig = document.getElementById('w-3c15-3c16-transpose-outer-lab');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "c1", "label": "Outer-Product Column Entry c_1", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 2}, {"key": "d2", "label": "Outer-Product Row Entry d_2", "kind": "range", "min": -3, "max": 4, "step": 1, "val": 3}];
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
      const lines = (function(s, D) { const c1 = s.c1, d2 = s.d2;
const c = [c1, -1, 4], d = [1, d2];
const r0 = [c[0]*d[0], c[0]*d[1]], r1 = [c[1]*d[0], c[1]*d[1]], r2 = [c[2]*d[0], c[2]*d[1]];
return [
  '3C.16 Outer Product C (3x1) = [' + c.join(', ') + ']^t, R (1x2) = [' + d.join(', ') + '] -> A = C*R = [[' + r0.join(',') + '], [' + r1.join(',') + '], [' + r2.join(',') + ']].',
  'Since C ≠ 0 and R ≠ 0, A ≠ 0 and every column of A is d_k * C -> rank(A) === 1.',
  '3C.15 Transpose Check: A^t = (CR)^t = R^t C^t = [[' + [r0[0],r1[0],r2[0]].join(',') + '], [' + [r0[1],r1[1],r2[1]].join(',') + ']] (2x3, rank 1).'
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
    const fig = document.getElementById('w-3c17-five-way-equivalence-checker');
    if (!fig) return;
    const host = fig.querySelector('.w-auto-body');
    const bar = document.createElement('div');
    bar.className = 'controls';
    const out = document.createElement('div');
    out.className = 'readout';
    const ctrls = [{"key": "t33", "label": "Bottom-Right Entry A_{3,3} in A = [[1, 2, 3], [0, 1, 2], [0, 0, A_{3,3}]]", "kind": "range", "min": -2, "max": 3, "step": 1, "val": 1}];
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
      const lines = (function(s, D) { const a = s.t33;
const ok = (a < 0 || a > 0);
const rk = ok ? 3 : 2;
return [
  'Matrix M(T) = [[1, 2, 3], [0, 1, 2], [0, 0, ' + a + ']] on 3-dimensional V: rank M(T) = ' + rk + ', dim null T = ' + (3 - rk) + '.',
  ok ? 'All five hold: (a) T injective [true] | (b) cols indep in F^{3,1} [true] | (c) cols span F^{3,1} [true] | (d) rows span F^{1,3} [true] | (e) rows indep in F^{1,3} [true].' : 'All five fail together at A_{3,3} = 0: (a) T not injective (col 3 = 1*col 1 + 2*col 2 => u_1 + 2u_2 - u_3 in null T).',
  ok ? 'Mechanism: (a) <=> rk=n (3.15, 3.21) <=> (b) <=> (c) (2.38, 2.42 in F^{n,1}) <=> row rk=n (3.57) <=> (d) <=> (e) (2.42, 2.38 in F^{1,n}).' : 'And row 3 is [0, 0, 0], so (b) cols dep, (c) cols miss e_3, (d) rows miss F^{1,3}, (e) rows dep.'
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
