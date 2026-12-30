// node books/xiao-zhu-foundations-llm/checks/ch05b_simcheck.js books/xiao-zhu-foundations-llm
// Check that the page's JavaScript simulator (ch05b-widgets.js) reproduces the Python numbers of the example workload.
const fs = require('fs'), vm = require('vm');
const dir = process.argv[2];
const ctx = { window: {}, document: { querySelector: () => null, querySelectorAll: () => [], getElementById: () => null }, location: { search: '' }, console,
  Companion: { chart: () => '', rng: () => ({ u: Math.random, n: Math.random, int: k => 0 }), applyOnly: () => {} }, URLSearchParams };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(dir + '/assets/ch05b-data.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync(dir + '/assets/ch05b-widgets.js', 'utf8'), ctx);
const D = ctx.CH05B, S = ctx.CH05B_SIM, W = D.sched.example;
let worst = 0;
for (const pol of ['request', 'continuous', 'chunked']) {
  const reqs = W.workload.map(([a, p, o], i) => ({ rid: i, arrive: a, prompt: p, out: o }));
  S.serve(reqs, pol, W.max_seqs, W.chunk, D.cost.abc);
  const m = S.metrics(reqs), ref = W.metrics[pol];
  for (const k of Object.keys(ref)) {
    const rel = Math.abs(m[k] - ref[k]) / Math.max(1e-12, Math.abs(ref[k]));
    worst = Math.max(worst, rel);
    console.log(pol.padEnd(11), k.padEnd(10), m[k].toPrecision(10), ref[k].toPrecision(10), rel.toExponential(1));
  }
}
console.log('largest relative difference', worst.toExponential(2));
process.exit(worst < 1e-9 ? 0 : 1);
