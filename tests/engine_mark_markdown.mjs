// Regression tests for:
// 1. t.mark() followed by a short movement or code highlight must not truncate step tEnd before that action finishes;
//    a trailing t.mark() with nothing after it still collapses tEnd to the mark.
// 2. captionMarkdown sets backtick code spans aside before **bold**, leaves postfix exercise marks ("2.150**-2.152**")
//    literal, and refreshes step-button tooltips on DOMContentLoaded after book.js loads.
// Run: node tests/engine_mark_markdown.mjs   (also run by tests/test_engine.py)
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

function makeEl() {
  const classes = new Set();
  const obj = {
    id: '',
    style: {},
    dataset: {},
    children: [],
    _html: '',
    textContent: '',
    title: '',
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); this.textContent = this._html.replace(/<[^>]+>/g, ''); },
    classList: {
      add(c) { classes.add(c); },
      toggle(c, on) { if (on) classes.add(c); else classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    appendChild(child) { this.children.push(child); return child; },
    append(...xs) { this.children.push(...xs); },
    setAttribute() {},
    removeAttribute() {},
    addEventListener() {},
  };
  return new Proxy(obj, {
    get(o, k) {
      if (k in o) return o[k];
      if (k === 'querySelector') return () => makeEl();
      if (k === 'querySelectorAll') return () => [];
      if (k === 'getContext') return () => new Proxy({}, { get: () => () => ({ width: 0 }) });
      if (k === 'clientWidth' || k === 'width') return 0;
      return () => {};
    },
    set(o, k, v) { o[k] = v; return true; },
  });
}

const docListeners = {};
const window = {
  devicePixelRatio: 1,
  matchMedia: () => ({ matches: true }),
  ResizeObserver: class { observe() {} },
  location: { search: '' },
  document: {
    querySelector: () => makeEl(),
    createElement: () => makeEl(),
    getElementById: () => null,
    addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
  },
  performance: { now: () => 0 },
  requestAnimationFrame: () => 0,
  addEventListener: () => {},
  URLSearchParams,
};
window.window = window;

const src = readFileSync((process.env.ENGINE_DIR || fileURLToPath(new URL('../engine', import.meta.url))) + '/scene.js', 'utf8');
vm.runInNewContext(src, Object.assign(Object.create(window), window));
const { Scene } = window.Companion;

let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log('FAIL ' + msg); } else console.log('ok   ' + msg); };

// ---- 1. t.mark() followed by short tween or code highlight ----
const host1 = makeEl(); host1.id = 's-mark';
const s1 = new Scene(host1, { code: { title: 'Test', lines: [['1', 'a = 1'], ['2', 'b = 2']] } });
const a = s1.cell({ x: 0, y: 0, w: 10, h: 10, opacity: 0 });
const b = s1.cell({ x: 20, y: 0, w: 10, h: 10, opacity: 0 });

s1.step('move after mark', t => {
  t.fadeIn(a);                        // 0.0 -> 0.5
  t.mark(0.2);                        // mark at 0.5, t -> 0.7
  t.to(b, { opacity: 1 }, { dur: 0.4 }); // 0.7 -> 1.1 (1.1 - 0.5 = 0.6 < 0.75)
});
s1.step('hl after mark', { hl: ['1'] }, t => {
  t.fadeIn(a, { dur: 0.3 });
  t.mark();                           // gap 0.4 < 0.75
  t.hl(['2']);
});
s1.step('trailing mark', t => {
  t.set(a, { x: 50 });
  t.mark();
});
s1.done();

s1.T = s1.steps[0].tEnd;
check(s1.steps[0].tEnd >= 1.1 - 1e-6, `step 0 tEnd reaches end of movement after mark (got ${s1.steps[0].tEnd.toFixed(3)})`);
check(Math.abs(s1._value(b, 'opacity') - 1) < 1e-6, `cell b finishes fading in at step 0 tEnd (opacity=${s1._value(b, 'opacity')})`);

s1.goStep(1);
const line2On = s1.codeLines.find(li => li.dataset.n === '2').classList.contains('on');
check(line2On, `step 1 tEnd reaches code highlight scheduled after mark (tEnd=${s1.steps[1].tEnd.toFixed(3)})`);

check(Math.abs(s1.steps[2].tEnd - s1.steps[2].t0) < 1e-6, `step 2 trailing mark still collapses tEnd to t0 (${s1.steps[2].tEnd.toFixed(3)} vs ${s1.steps[2].t0.toFixed(3)})`);

// ---- 2. captionMarkdown: code spans, stars in code, exercise marks, and tooltips ----
const host2 = makeEl(); host2.id = 's-md';
const s2 = new Scene(host2);
s2.step('Use **pointer `T*` value** and `/* a ** b */`.', () => {});
s2.step('See Exercises 2.150**-2.152** and 2.153**.', () => {});
s2.done();

// book.js loads after scene scripts and sets BOOK.captionMarkdown before DOMContentLoaded
window.BOOK = { captionMarkdown: true };
for (const fn of (docListeners.DOMContentLoaded || [])) fn();

const cap0 = s2.caption.innerHTML;
check(cap0.includes('<b>pointer <code>T*</code> value</b>'), `bold wrapping code with * renders cleanly (got: ${cap0})`);
check(cap0.includes('<code>/* a ** b */</code>') && !cap0.includes('<b> b </b>'), `** inside backticks stays literal (got: ${cap0})`);
const tip0 = s2.stepBtns[0].title;
check(tip0 === 'Use pointer T* value and /* a ** b */.', `step-button tooltip refreshed after BOOK.captionMarkdown loads (got: ${tip0})`);

s2.goStep(1);
const cap1 = s2.caption.innerHTML;
check(!cap1.includes('<b>') && cap1.includes('2.150**-2.152**'), `postfix exercise double-stars stay literal (got: ${cap1})`);

if (failures) { console.log(`${failures} failed`); process.exit(1); }
console.log('all passed');
