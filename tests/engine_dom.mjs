// A stand-in for the browser, enough to run engine/scene.js under Node. The canvas records what is drawn on it.
// ENGINE_DIR selects another copy of the engine, to see
// that a new test fails there first.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const dir = process.env.ENGINE_DIR || fileURLToPath(new URL('../engine', import.meta.url));

export class CanvasRenderingContext2D {
  constructor() { this.log = []; this.stack = []; this.alpha = 1; this.m = [1, 0, 0, 1, 0, 0]; this.font = '10px x'; this.fillStyle = '#000000'; }
  get globalAlpha() { return this.alpha; }
  set globalAlpha(v) { if (v >= 0 && v <= 1) this.alpha = v; }        // the browser ignores other values
  save() { this.stack.push([this.alpha, this.font, this.fillStyle, this.m]); }
  restore() { [this.alpha, this.font, this.fillStyle, this.m] = this.stack.pop(); }
  measureText(s) { return { width: String(s).length * 0.5 * parseFloat(/([\d.]+)px/.exec(this.font)[1]) }; }
  setTransform(...m) { this.m = m; }
  _mul([a, b, c, d, e, f]) { const m = this.m; this.m = [m[0] * a + m[2] * b, m[1] * a + m[3] * b, m[0] * c + m[2] * d, m[1] * c + m[3] * d, m[0] * e + m[2] * f + m[4], m[1] * e + m[3] * f + m[5]]; }
  translate(x, y) { this._mul([1, 0, 0, 1, x, y]); }
  scale(x, y) { this._mul([x, 0, 0, y, 0, 0]); }
  rotate(t) { const c = Math.cos(t), s = Math.sin(t); this._mul([c, s, -s, c, 0, 0]); }
  getTransform() { const [a, b, c, d, e, f] = this.m; return { a, b, c, d, e, f }; }
  fillText(s, x, y) { this.log.push({ kind: 'text', s: String(s), x, y, X: this.m[0] * x + this.m[2] * y + this.m[4], Y: this.m[1] * x + this.m[3] * y + this.m[5], a: this.alpha, font: this.font }); }
  fillRect(x, y, w, h) { this.log.push({ kind: 'rect', x, y, w, h, a: this.alpha }); }
  fill() { this.log.push({ kind: 'fill', a: this.alpha }); }
  stroke() { this.log.push({ kind: 'stroke', a: this.alpha }); }
}
for (const k of ['beginPath', 'closePath', 'moveTo', 'lineTo', 'arcTo', 'arc', 'rect', 'setLineDash', 'clip'])
  CanvasRenderingContext2D.prototype[k] = function () {};

const element = () => new Proxy({ style: {}, dataset: {}, children: [], classList: { add() {}, toggle() {} } }, {
  get(o, k, self) {
    if (k in o) return o[k];
    if (k === 'querySelector') return () => element();
    if (k === 'querySelectorAll') return () => [];
    if (k === 'getContext') return () => { if (!o.ctx) { o.ctx = new CanvasRenderingContext2D(); o.ctx.canvas = self; } return o.ctx; };
    if (k === 'width') return 960;
    if (k === 'clientWidth') return 0;
    return () => {};
  },
  set(o, k, v) { o[k] = v; return true; },
});

export const fonts = { ready: Promise.resolve(), on: {}, addEventListener(k, f) { (this.on[k] = this.on[k] || []).push(f); } };

export function load() {
  const window = {
    devicePixelRatio: 1, matchMedia: () => ({ matches: true }), ResizeObserver: class { observe() {} }, CanvasRenderingContext2D,
    location: { search: '' }, performance: { now: () => 0 }, requestAnimationFrame: () => 0, addEventListener() {}, URLSearchParams, console,
    document: { querySelector: element, createElement: element, getElementById: () => null, fonts, readyState: 'loading' },
  };
  window.window = window;
  vm.runInNewContext(readFileSync(path.join(dir, 'scene.js'), 'utf8'), Object.assign(Object.create(window), window));
  return { Companion: window.Companion, scene: o => new window.Companion.Scene(element(), o) };
}

// Everything drawn at time t, in order.
export const drawn = (s, t) => { s.T = t; s.ctx.log.length = 0; s.render(); return s.ctx.log.slice(1); };   // without the background
// What stays on the canvas at time t: the engine may draw a frame more than once.
export const shown = (s, t) => { const l = drawn(s, t); return l.slice(l.map(q => q.kind === 'rect' && q.w === s.W && q.h === s.H).lastIndexOf(true) + 1); };

let failures = 0;
export const check = (cond, msg) => { if (!cond) failures++; console.log((cond ? 'ok   ' : 'FAIL ') + msg); };
export const near = (a, b, e = 1e-6) => Math.abs(a - b) < e;
export const finish = () => { console.log(failures ? `${failures} failed` : 'all passed'); process.exit(failures ? 1 : 0); };
