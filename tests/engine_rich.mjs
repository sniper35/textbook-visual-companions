// Canvas rich text: a combining accent stays in its letter's run (so x̂ is drawn as one glyph cluster),
// and sub/superscript braces nest (e^{it_{k}} draws t's subscript one level further down). Mono text takes
// the same markup and leaves every other string, code included, exactly as written.
// Run: node tests/engine_rich.mjs   (also run by tests/test_engine.py)
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const window = {
  devicePixelRatio: 1, matchMedia: () => ({ matches: true }), ResizeObserver: class { observe() {} },
  location: { search: '' }, document: { querySelector: () => null, createElement: () => ({}), getElementById: () => null },
  performance: { now: () => 0 }, requestAnimationFrame: () => 0, addEventListener: () => {}, URLSearchParams,
};
window.window = window;
const src = readFileSync((process.env.ENGINE_DIR || fileURLToPath(new URL('../engine', import.meta.url))) + '/scene.js', 'utf8');
vm.runInNewContext(src, Object.assign(Object.create(window), window));
const { drawRich } = window.Companion;

function draw(str, o = {}) {
  const calls = [];
  // each character is half its font size wide, as in a monospace face
  const measure = s => [...s].length * parseFloat(ctx.font.match(/([\d.]+)px/)[1]) / 2;
  const ctx = { font: '', measureText: s => ({ width: measure(s) }), fillText: (s, x, y) => calls.push({ s, x, y, w: measure(s), font: ctx.font }) };
  calls.width = drawRich(ctx, str, 0, 0, Object.assign({ size: 20, font: 'math', align: 'left' }, o));
  return calls;
}

let failures = 0;
const check = (cond, msg) => { if (!cond) { failures++; console.log('FAIL ' + msg); } else console.log('ok   ' + msg); };

let c = draw('x̂ + 1');
check(c[0].s === 'x̂' && c[0].font.startsWith('italic'), 'a combining hat is drawn in its letter\'s italic run');
c = draw('S̃_{1}');
check(c[0].s === 'S̃', 'a combining tilde stays with its letter before a subscript');

c = draw('e^{it_{k}}');
const t = c.find(r => r.s === 'it'), k = c.find(r => r.s === 'k');
check(t && k && !c.some(r => r.s.includes('{') || r.s.includes('}')), 'nested braces leave no stray brace');
check(t && k && k.y > t.y, 'the inner subscript sits below its superscript base');
check(t && k && parseFloat(k.font.match(/([\d.]+)px/)[1]) < parseFloat(t.font.match(/([\d.]+)px/)[1]), 'the inner level is smaller');

c = draw('M_{0,1} x^{2}');
check(c.map(r => r.s).join('|') === 'M|0,1| |x|2', 'flat sub and superscripts are unchanged');
const sub = c[1], sup = c[4];
check(Math.abs(sub.y - 20 * 0.24) < 1e-9 && Math.abs(sup.y + 20 * 0.36) < 1e-9, 'flat offsets are unchanged');

c = draw('Sets C\u0303 and K', { font: 'sans' });
const acc = c.find(r => r.s === 'C\u0303');
check(acc && acc.font.includes('STIX') && !acc.font.startsWith('italic'), 'in sans text an accented letter is drawn upright in the serif face');
check(c.filter(r => r !== acc).every(r => r.font.includes('Inter')), 'the rest of a sans label keeps the sans face');
c = draw('C\u0302 + x\u0304', { font: 'sans' });
check(c[0].s.startsWith('\u0108') && c[0].font.includes('Inter'), 'a letter with a precomposed form is composed and stays sans');

// Mono text parses the same markup, and any mono string without it is still one untouched run.
const near = (a, b) => Math.abs(a - b) < 1e-9;
c = draw('10^{-2}', { font: 'mono' });
check(c.map(r => r.s).join('|') === '10|-2', 'mono text draws a superscript without its markup');
check(c.every(r => r.font.includes('JetBrains Mono') && !r.font.includes('italic')), 'both mono runs keep the upright mono face');
check(c.length === 2 && c[0].y === 0 && near(c[1].y, -20 * 0.36) && c[1].font.startsWith(`${20 * 0.66}px`), 'a mono superscript is raised and smaller');
c = draw('\u03b2_{j} = 0.5', { font: 'mono', bold: true });
check(c.map(r => r.s).join('|') === '\u03b2|j| = 0.5' && near(c[1].y, 20 * 0.24), 'a mono subscript is lowered and the text after it returns to the baseline');
check(c.every(r => r.font.startsWith('600 ')), 'bold mono runs are all bold');
for (const [align, left] of [['left', 0], ['center', -0.5], ['right', -1]]) {
  c = draw('10^{-2} s', { font: 'mono', align });
  const w = 2 * 10 + 2 * 6.6 + 2 * 10;
  check(near(c.width, w) && near(c[0].x, left * w) && c.every((r, i) => !i || near(r.x, c[i - 1].x + c[i - 1].w)),
    `${align}-aligned mono text is placed by its drawn width, not by the width of its markup`);
}
for (const code of ['a[i]_b ^ c', 'x_1^2 = {y}', 'if (m_{', 'f(x^{2', '__init__(self, {k: v})', 'x\u0302 + C\u0303', '  two  spaces ']) {
  c = draw(code, { font: 'mono' });
  check(c.length === 1 && c[0].s === code && c[0].y === 0 && c[0].font.startsWith('20px'), `mono text without closed markup stays one literal run: ${code}`);
}

if (failures) { console.log(`${failures} failed`); process.exit(1); }
console.log('all passed');
