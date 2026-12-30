/* Rigollet, High-Dimensional Statistics (2015), Chapter 1, sub-Gaussian random variables: scenes.
 * Data: window.CH01 (assets/ch01-data.js, written by checks/ch01_subgauss.py). Drawing helpers: assets/fig.js (HdsFig).
 * One layer per scene whose prop st is the step index; captions are built from the data. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = HdsFig, K = F.K, D = window.CH01;
  const { seg, dot, tx, fade, layer, axes, polyline, fn, band, hist, legend, facts, vec, W, G, R, Bt, fx, sciC, sciH, lerp, clamp, Phi, phi } = F;
  const go = (t, L, k, dur = 0.9, extra) => t.to(L, Object.assign({ st: k }, extra || {}), { dur });
  const sf = x => 1 - Phi(x);
  const pct = (v, d = 2) => fx(100 * v, d) + '%';
  const logTicks = (a, b) => { const out = []; for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) out.push(Math.pow(10, e)); return out; };
  const fyLog = v => { const e = Math.round(Math.log10(v)); return e === 0 ? '1' : `10^{${F.minus(String(e))}}`; };
  // One item leaves in the first half of the move to step k (away), its successor arrives in the second half (arrive).
  const away = (p, k) => 1 - R(p, k - 1, k - 0.5), arrive = (p, k) => R(p, k - 0.5, k);
  // F.legend and F.facts with an opacity per row, so a row fades in with its curve: rows [[alpha, item, row index], ..]
  const keyF = (ctx, x, y, rows, o = {}) => rows.forEach(([a, it, at], i) => fade(ctx, a, () => legend(ctx, x, y + (at ?? i) * (o.lh ?? 22), [it], o)));
  function factsF(ctx, x, y, w, rows, o = {}) {
    const lh = o.lh ?? 23, size = o.size ?? 14, top = o.title ? 34 : 14;
    facts(ctx, x, y, w, [], o);
    rows.forEach(([a, it, at], i) => fade(ctx, a, () => {
      const yy = y + top + (at ?? i) * lh + lh / 2 - 4;
      tx(ctx, it[0], x + 12, yy, { size, color: C.GREY_B, align: 'left' });
      tx(ctx, it[1], x + w - 12, yy, { size, color: it[2] || C.WHITE, align: 'right' });
    }));
  }
  // A disc outline or fill on stage
  function disc(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.fill) { ctx.globalAlpha *= o.alpha ?? 0.15; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.alpha ?? 0.15; }
    if (o.stroke !== false) { ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  }

  // ================================================================== Scene 1: Figure 1.1
  function sceneFig11() {
    const s = new Scene('#s-fig11');
    const P = axes({ x: 80, y: 50, w: 560, h: 380, xr: [-4, 4], yr: [0, 0.45], xt: [-3, -2, -1, 0, 1, 2, 3], yt: [0, 0.1, 0.2, 0.3, 0.4], xlab: '(x − µ)/σ', ylab: 'density p(x)', fx: v => v === 0 ? 'µ' : `${F.minus(String(v))}σ`, fy: v => fx(v, 1) });
    const Wn = D.fig11.within;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const ks = [1, 2, 3];
      ks.forEach((k, i) => fade(ctx, i === 0 ? 1 : G(p, i), () => band(ctx, P, () => 0, phi, K.noise, { a: -k, b: k, alpha: 0.16 + 0.04 * (2 - i) })));
      fade(ctx, G(p, 3), () => {
        band(ctx, P, () => 0, x => phi(x), K.err, { a: 3, b: 4, alpha: 0.9 });
        band(ctx, P, () => 0, x => phi(x), K.err, { a: -4, b: -3, alpha: 0.9 });
        // magnified tail: 50 times the density beyond 3 sigma
        fn(ctx, P, x => 50 * phi(x), K.err, { a: 3, b: 4, width: 2, dash: [5, 4] });
        tx(ctx, '50 × p(x) beyond 3σ', P.X(3.95), P.Y(0.27), { size: 13.5, color: K.err, align: 'right' });
      });
      fn(ctx, P, phi, K.noise, { width: 3 });
      ks.forEach((k, i) => fade(ctx, G(p, i), () => {
        const y = P.Y(0.06 + 0.115 * (2 - i) + 0.03);
        seg(ctx, P.X(-k), y, P.X(k), y, C.GREY_B, { width: 1.4 });
        seg(ctx, P.X(-k), y - 5, P.X(-k), y + 5, C.GREY_B, { width: 1.4 }); seg(ctx, P.X(k), y - 5, P.X(k), y + 5, C.GREY_B, { width: 1.4 });
        tx(ctx, `${pct(Wn[i])}`, P.X(0), y - 12, { size: 15, color: C.WHITE, bold: true });
      }));
      const items = [[1, ['within 1σ', pct(Wn[0], 3), K.noise]], [G(p, 1), ['within 2σ', pct(Wn[1], 3), K.noise]],
        [G(p, 2), ['within 3σ', pct(Wn[2], 3), K.noise]], [G(p, 3), ['beyond 3σ', pct(1 - Wn[2], 3), K.err]]];
      factsF(ctx, 680, 70, 250, items, { title: 'ℙ(|X − µ| ≤ kσ)', h: 140 });
      keyF(ctx, 690, 250, [[1, ['density of N(µ, σ^{2})', K.noise]], [1, ['mass in the band', K.noise, 'box']], [G(p, 3), ['the two tails', K.err, 'box']]], { lh: 26 });
    }, { st: 0 });
    s.step(`Figure 1.1 of the notes, redrawn from the normal distribution function. A <span class="c-pi">Gaussian</span> puts ${pct(Wn[0])} of its mass within one standard deviation of its mean.`, t => { t.mark(); });
    s.step(`Within two standard deviations: ${pct(Wn[1])}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Within three: ${pct(Wn[2])}, the "almost bounded support" of the notes, ℙ(|<i>X</i> − µ| ≤ 3σ) ≃ 0.997.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`What is left, <span class="c-bad">${pct(1 - Wn[2])} in the two tails</span>, is invisible at this scale; the dashed curve magnifies the right tail fifty times. The tails vanish faster than any exponential, and Proposition 1.1 says how fast.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 2: Mills inequality
  function sceneMills() {
    const s = new Scene('#s-mills');
    const M = D.mills, r2 = M.rows.find(r => r.t === 2), r1 = M.rows.find(r => r.t === 1), r4 = M.rows.find(r => r.t === 4);
    const P = axes({ x: 70, y: 60, w: 380, h: 330, xr: [0, 4], yr: [0, 0.45], xt: [0, 1, 2, 3, 4], yt: [0, 0.2, 0.4], xlab: 'x', ylab: 'integrand', fy: v => fx(v, 1) });
    const Q = axes({ x: 580, y: 60, w: 340, h: 330, xr: [0.25, 5], yr: [1e-7, 1], logy: true, xt: [1, 2, 3, 4, 5], yt: logTicks(1e-7, 1).filter((v, i) => i % 2 === 1 || v === 1), xlab: 'deviation t', ylab: 'tail probability', fy: fyLog, ylabDx: 52 });
    const t0 = 2;
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      band(ctx, P, () => 0, phi, K.err, { a: t0, b: 4, alpha: 0.55 });
      fade(ctx, G(p, 1), () => {
        band(ctx, P, phi, x => x / t0 * phi(x), K.bound, { a: t0, b: 4, alpha: 0.35 });
        fn(ctx, P, x => x / t0 * phi(x), K.bound, { a: t0, b: 4, width: 2.4, dash: [6, 4] });
        tx(ctx, '(x/t) φ(x)', P.X(2.95), P.Y(0.09), { size: 14, color: K.bound, align: 'left', font: 'math' });
      });
      fn(ctx, P, phi, K.noise, { width: 3 });
      seg(ctx, P.X(t0), P.y + 20, P.X(t0), P.y + P.h, K.dial, { width: 2, dash: [5, 4] });
      tx(ctx, 't = 2', P.X(t0) + 6, P.y + 28, { size: 14, color: K.dial, align: 'left' });
      tx(ctx, 'φ(x)', P.X(0.85), P.Y(0.36), { size: 15, color: K.noise, font: 'math' });
      tx(ctx, `red area ℙ(Z > 2) = ${fx(r2.exact, 5)}`, P.x + P.w, P.y - 26, { size: 14, color: K.err, align: 'right' });
      fade(ctx, G(p, 1), () => tx(ctx, `gold adds up to φ(2)/2 = ${fx(r2.bound, 5)}`, P.x + P.w, P.y - 6, { size: 14, color: K.bound, align: 'right' }));
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        fn(ctx, Q, sf, K.err, { width: 2.8, u: R(p, 1, 2) });
      });
      fade(ctx, G(p, 3), () => {
        fn(ctx, Q, x => phi(x) / x, K.bound, { width: 2.4, dash: [7, 4], a: 0.25 });
        [r1, r2, M.rows.find(r => r.t === 3), r4].forEach(r => {
          dot(ctx, Q.X(r.t), Q.Y(r.exact), K.err, 4);
          tx(ctx, `×${fx(r.ratio, 3)}`, Q.X(r.t) - 8, Q.Y(r.exact) + 14, { size: 13, color: K.bound, align: 'right' });
        });
      });
      fade(ctx, G(p, 4), () => {
        fn(ctx, Q, x => 2 * sf(x), K.err, { width: 1.8, dash: [2, 3] });
        fn(ctx, Q, x => Math.sqrt(2 / Math.PI) * Math.exp(-x * x / 2) / x, K.bound, { width: 1.8, dash: [2, 3], a: 0.25 });
      });
      keyF(ctx, 600, 450, [[G(p, 2), ['exact ℙ(Z > t)', K.err]], [G(p, 3), ['Mills bound φ(t)/t', K.bound, [7, 4]]], [G(p, 4), ['two-sided versions', C.GREY_B, [2, 3]]]], { lh: 24 });
    }, { st: 0 });
    s.step(`The proof for σ = 1: the tail ℙ(<i>Z</i> &gt; <i>t</i>) is the <span class="c-bad">area under the Gaussian density φ</span> to the right of <span class="c-u"><i>t</i> = 2</span>, here ${fx(r2.exact, 5)}. It has no closed form.`, t => { t.mark(); });
    s.step(`On [<i>t</i>, ∞) the factor <i>x</i>/<i>t</i> is at least 1, so multiplying by it can only add area. The <span class="c-r">new integrand</span> (<i>x</i>/<i>t</i>)φ(<i>x</i>) is −(1/<i>t</i>) times the derivative of φ, so its integral is exactly φ(<i>t</i>)/<i>t</i> = ${fx(r2.bound, 5)}.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`On a log scale the <span class="c-bad">exact tail</span> bends down ever faster: it falls by about e<sup>−<i>t</i>²/2</sup>, from ${fx(r1.exact, 4)} at <i>t</i> = 1 to ${sciH(r4.exact, 2)} at <i>t</i> = 4.`, t => { go(t, L, 2, 1.3); t.then(); t.mark(); });
    s.step(`The <span class="c-r">Mills bound</span> φ(<i>t</i>)/<i>t</i> overshoots by the printed factors: ${fx(r1.ratio, 3)} at <i>t</i> = 1, ${fx(r4.ratio, 3)} at <i>t</i> = 4. It is useless near 0, where it blows up, and close to exact in the far tail, where the ratio tends to 1.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`By symmetry the left tail has the same bound, and a union bound gives ℙ(|<i>Z</i>| &gt; <i>t</i>) ≤ √(2/π) e<sup>−<i>t</i>²/2</sup>/<i>t</i>, the dotted pair: ${fx(M.two_sided_t2, 4)} against the exact ${fx(M.two_sided_exact_t2, 4)} at <i>t</i> = 2.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 3: the Gaussian MGF
  function sceneMgf() {
    const s = new Scene('#s-mgf');
    const Mg = D.mgf.rows;
    const P = axes({ x: 70, y: 60, w: 470, h: 340, xr: [-4, 5], yr: [0, 1.3], xt: [-4, -2, 0, 2, 4], yt: [0, 0.4, 0.8, 1.2], xlab: 'z', ylab: 'integrand', fy: v => fx(v, 1) });
    const Q = axes({ x: 660, y: 60, w: 260, h: 340, xr: [0, 1.8], yr: [0.8, 5.2], xt: [0, 0.5, 1, 1.5], yt: [1, 2, 3, 4, 5], xlab: 'MGF parameter s', ylab: 'M(s) = 𝔼 e^{sZ}', fx: v => fx(v, 1), ylabDx: 40 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      const sv = p.s;
      band(ctx, P, () => 0, phi, K.noise, { alpha: 0.18 });
      fn(ctx, P, phi, K.noise, { width: 2.6 });

      fade(ctx, G(p, 1), () => {
        const g = z => Math.exp(sv * z) * phi(z);
        band(ctx, P, () => 0, g, K.dial, { alpha: 0.22 });
        fn(ctx, P, g, K.dial, { width: 2.8 });
        tx(ctx, `e^{sz}φ(z), s = ${fx(sv, 2)}`, P.X(sv) + 14, P.Y(Math.exp(sv * sv / 2) * phi(0)) - 14, { size: 14, color: K.dial, align: 'left', font: 'math' });
      });
      fade(ctx, G(p, 2), () => {
        fn(ctx, P, z => phi(z - sv), C.GREY_B, { width: 1.8, dash: [6, 4] });
        seg(ctx, P.X(sv), P.Y(0), P.X(sv), P.Y(Math.exp(sv * sv / 2) * phi(0)), K.bound, { width: 2, dash: [3, 3] });

      });
      keyF(ctx, 80, 470, [[1, ['φ(z), area 1', K.noise]], [G(p, 1), ['e^{sz}φ(z), area M(s)', K.dial]], [G(p, 2), ['φ(z − s), area 1', C.GREY_B, [6, 4]]]], { lh: 22, size: 13.5 });
      fade(ctx, G(p, 1), () => tx(ctx, `area = e^{s²/2} = ${fx(Math.exp(sv * sv / 2), 4)}`, P.x + P.w, P.y - 18, { size: 15, color: K.bound, align: 'right' }));
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        fn(ctx, Q, x => Math.exp(x * x / 2), K.bound, { width: 2.6 });
        Mg.forEach((r, i) => fade(ctx, G(p, i + 1), () => dot(ctx, Q.X(r.s), Q.Y(r.mc), K.err, 5)));
        dot(ctx, Q.X(sv), Q.Y(Math.exp(sv * sv / 2)), K.dial, 6, { hollow: true, width: 2 });
      });
    }, { st: 0, s: 0.5 });
    const m = s_ => Mg.find(r => r.s === s_);
    s.step(`The standard Gaussian density φ. Its moment generating function <i>M</i>(<i>s</i>) = 𝔼 e<sup><i>sZ</i></sup> is the area under e<sup><i>sz</i></sup>φ(<i>z</i>), the density tilted towards large <i>z</i>.`, t => { t.mark(); });
    s.step(`At <span class="c-u"><i>s</i> = 0.5</span> the <span class="c-u">tilted curve</span> has area e<sup>1/8</sup> = ${fx(m(0.5).exact, 4)}; two million Monte Carlo draws give ${fx(m(0.5).mc, 4)} ± ${fx(m(0.5).se, 4)} (the <span class="c-bad">red dot</span> on the right).`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Completing the square, <i>sz</i> − <i>z</i>²/2 = −(<i>z</i> − <i>s</i>)²/2 + <i>s</i>²/2: the tilted curve is the <span style="color:#bbb">dashed bell</span> φ(<i>z</i> − <i>s</i>) stretched by e<sup><i>s</i>²/2</sup>. At <span class="c-u"><i>s</i> = 1</span> the area is ${fx(m(1).exact, 4)}, measured ${fx(m(1).mc, 4)} ± ${fx(m(1).se, 4)}.`, t => { go(t, L, 2, 1.1, { s: 1 }); t.then(); t.mark(); });
    s.step(`At <span class="c-u"><i>s</i> = 1.5</span>: ${fx(m(1.5).exact, 4)}, measured ${fx(m(1.5).mc, 4)} ± ${fx(m(1.5).se, 4)}. The three dots sit on the <span class="c-r">curve e<sup><i>s</i>²/2</sup></span>; for <i>X</i> ∼ N(µ, σ²) it becomes exp(<i>s</i>µ + σ²<i>s</i>²/2), the template for Definition 1.2.`, t => { go(t, L, 3, 1.1, { s: 1.5 }); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 4: Figure 1.2
  function sceneFig12() {
    const s = new Scene('#s-fig12');
    const Fg = D.fig12, dl = Fg.delta.map(d => 100 * d);
    const pk = Fg.pick, p5 = pk['0.05'], p20 = pk['0.2'], p02 = pk['0.002'];
    const P = axes({ x: 80, y: 50, w: 520, h: 380, xr: [0, 20], yr: [2, 8], xt: [0, 5, 10, 15, 20], yt: [2, 3, 4, 5, 6, 7, 8], xlab: 'δ in %', ylab: 'width (σ = 1, n = 1)' });
    const Q = axes({ x: 700, y: 280, w: 220, h: 150, xr: [0, 20], yr: [1, 1.8], xt: [0, 10, 20], yt: [1, 1.4, 1.8], xlab: 'δ in %', ylab: 'ratio', fy: v => fx(v, 1), ylabDx: 40 });
    const pts = k => dl.map((x, i) => [x, Fg[k][i]]);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, pts('exact'), K.err, { width: 2.6, dash: [7, 5] });
      fade(ctx, G(p, 1), () => polyline(ctx, P, pts('eq11'), K.bound, { width: 3, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => polyline(ctx, P, pts('fig'), C.WHITE, { width: 2.2, dash: [2, 4], u: R(p, 1, 2) }));
      [[5, p5], [20, p20]].forEach(([x, q]) => {
        dot(ctx, P.X(x), P.Y(q.exact), K.err, 4.5);
        fade(ctx, G(p, 1), () => dot(ctx, P.X(x), P.Y(q.eq11), K.bound, 4.5));
        fade(ctx, G(p, 2), () => dot(ctx, P.X(x), P.Y(q.fig), C.WHITE, 4.5));
      });
      fade(ctx, G(p, 1), () => tx(ctx, `(1.1): 2√(2 log(2/δ))`, P.X(10), P.Y(5.6), { size: 14.5, color: K.bound, align: 'left' }));
      tx(ctx, 'exact: 2 z_{1−δ/2}', P.X(10), P.Y(2.75), { size: 14.5, color: K.err, align: 'left' });
      fade(ctx, G(p, 2), () => tx(ctx, `dotted: 2√(2 log(1/δ)), the curve the figure draws`, P.X(5), P.Y(7.2), { size: 14, color: C.WHITE, align: 'left' }));
      const items = [[1, ['δ = 5%: exact', fx(p5.exact, 3), K.err]], [G(p, 1), ['δ = 5%: (1.1)', fx(p5.eq11, 3), K.bound]],
        [G(p, 2), ['δ = 20%: figure curve', fx(p20.fig, 3), C.WHITE]], [G(p, 3), ['coverage of (1.1), δ = 5%', pct(p5.cover11), K.err]]];
      factsF(ctx, 640, 60, 290, items, { title: 'widths', h: 140 });
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        polyline(ctx, Q, dl.map((x, i) => [x, Fg.eq11[i] / Fg.exact[i]]), K.bound, { width: 2.4, u: R(p, 3, 4) });
        tx(ctx, '(1.1) / exact', Q.x + Q.w, Q.y - 12, { size: 14, color: K.bound, align: 'right' });
      });
    }, { st: 0 });
    s.step(`Figure 1.2, recomputed with <code>scipy.stats.norm.ppf</code> in place of R. The <span class="c-bad">red dashed curve</span> is the exact width 2<i>z</i><sub>1−δ/2</sub> of a Gaussian interval with σ = 1 and <i>n</i> = 1: ${fx(p02.exact, 3)} at δ = 0.2% and ${fx(p20.exact, 3)} at 20%, as in the figure.`, t => { t.mark(); });
    s.step(`The <span class="c-r">width of (1.1)</span>, 2√(2 log(2/δ)), is always larger: ${fx(p5.eq11, 3)} against ${fx(p5.exact, 3)} at <span class="c-u">δ</span> = 5%, and ${fx(p20.eq11, 3)} at 20%.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`The figure's solid curve ends between 3.5 and 4 at 20%, below (1.1). The curve 2√(2 log(1/δ)), which drops the factor 2 of the union bound, ends at ${fx(p20.fig, 3)} and fits the figure; see the note below the scene.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`A wider interval covers more often than asked. At <span class="c-u">δ</span> = 5% the exact coverage of (1.1) is ${pct(p5.cover11)}; ${Fg.cov_reps.toLocaleString('en-US')} simulated samples of <i>n</i> = ${Fg.cov_n} gave ${pct(Fg.cov_mc)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The price is the ratio of widths, ${fx(p5.eq11 / p5.exact, 3)} at 5%, rising as δ grows. In exchange (1.1) uses only the tail bound of Lemma 1.3, so it holds for every sub-Gaussian law with the same variance proxy, not only the Gaussian.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 5: Chernoff
  function sceneChernoff() {
    const s = new Scene('#s-chernoff');
    const Ch = D.chernoff, T = Ch.tg;
    const P = axes({ x: 70, y: 60, w: 380, h: 330, xr: [0, 4], yr: [0, 1.1], xt: [0, 1, 2, 3, 4], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'MGF parameter s', ylab: 'Markov bound', fy: v => fx(v, 2) });
    const Q = axes({ x: 590, y: 60, w: 330, h: 330, xr: [0, 4], yr: [1e-4, 1], logy: true, xt: [0, 1, 2, 3, 4], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 'deviation t', ylab: 'ℙ(X > t)', fy: fyLog, ylabDx: 52 });
    const bnd = sv => Math.exp(sv * sv / 2 - 2 * sv);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fn(ctx, P, bnd, K.bound, { width: 2.8 });
      const sv = p.s;
      seg(ctx, P.X(sv), P.Y(0), P.X(sv), P.Y(bnd(sv)), K.dial, { width: 2, dash: [5, 4] });
      dot(ctx, P.X(sv), P.Y(bnd(sv)), K.dial, 6);
      tx(ctx, `s = ${fx(sv, 2)}: bound ${fx(bnd(sv), 4)}`, P.X(2), P.Y(0.62), { size: 14.5, color: K.dial });
      tx(ctx, 'e^{s²/2 − 2s} for t = 2, σ = 1', P.x + P.w, P.y - 18, { size: 14, color: K.bound, align: 'right', font: 'math' });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.x, P.Y(Ch.gauss), P.x + P.w, P.Y(Ch.gauss), K.err, { width: 2, dash: [6, 4] });
        tx(ctx, `exact ℙ(Z > 2) = ${fx(Ch.gauss, 4)}`, P.x + P.w - 4, P.Y(Ch.gauss) - 12, { size: 13.5, color: K.err, align: 'right' });
      });
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        polyline(ctx, Q, T.map((x, i) => [x, Ch.tails.env[i]]), K.bound, { width: 2.8 });
        polyline(ctx, Q, T.map((x, i) => [x, Math.max(1e-9, Ch.tails.gauss[i])]), K.err, { width: 2.6 });
        dot(ctx, Q.X(2), Q.Y(Ch.bound), K.dial, 5.5);
      });
      fade(ctx, G(p, 3), () => {
        const r3 = Math.sqrt(3), uni = [];                       // (√3 − t)/(2√3), followed down to the floor of the axis
        for (let i = 0; i <= 80; i++) { const v = 0.5 * Math.pow(2e-4, i / 80); uni.push([r3 - 2 * r3 * v, v]); }
        polyline(ctx, Q, uni, K.err, { width: 2.2, dash: [7, 4] });
        polyline(ctx, Q, [[0, 0.5], [0.999, 0.5]], K.err, { width: 2.2, dash: [2, 3] });
        seg(ctx, Q.X(1), Q.Y(0.5), Q.X(1), Q.y + Q.h, K.err, { width: 1.4, dash: [2, 3] });
      });
      fade(ctx, G(p, 4), () => fn(ctx, Q, x => 2 * Math.exp(-x * x / 2), K.bound, { width: 2.4, dash: [2, 4], a: Math.sqrt(2 * Math.log(2)) }));
      keyF(ctx, 600, 446, [[G(p, 2), ['envelope e^{−t²/2}', K.bound]], [G(p, 2), ['N(0, 1)', K.err]], [G(p, 3), ['uniform on [−√3, √3]', K.err, [7, 4]]],
        [G(p, 3), ['Rademacher ±1', K.err, [2, 3]]], [G(p, 4), ['2e^{−t²/2}, for ℙ(|X| > t)', K.bound, [2, 4]]]], { lh: 20, size: 13 });
    }, { st: 0, s: 0.5 });
    s.step(`Lemma 1.3 for σ = 1 at <span class="c-u"><i>t</i> = 2</span>. Markov's inequality on e<sup><i>sX</i></sup> gives, for every <span class="c-u"><i>s</i></span> &gt; 0, ℙ(<i>X</i> &gt; 2) ≤ 𝔼e<sup><i>sX</i></sup>e<sup>−2<i>s</i></sup> ≤ <span class="c-r">e<sup><i>s</i>²/2 − 2<i>s</i></sup></span>. At <i>s</i> = 0.5 that is ${fx(bnd(0.5), 4)}.`, t => { t.mark(); });
    s.step(`Every <i>s</i> gives a valid bound, so take the best. The exponent <i>s</i>²/2 − 2<i>s</i> is smallest at <i>s</i> = <i>t</i>/σ² = ${Ch.sstar}, where the bound is e<sup>−2</sup> = ${fx(Ch.bound, 4)}. The <span class="c-bad">exact Gaussian tail</span> is ${fx(Ch.gauss, 4)}: the bound loses a factor ${fx(Ch.bound / Ch.gauss, 1)} but has the right exponent.`, t => { t.to(L, { st: 1, s: Ch.sstar }, { dur: 1.4 }); t.then(); t.mark(); });
    s.step(`Doing this at every <i>t</i> draws the <span class="c-r">envelope e<sup>−<i>t</i>²/(2σ²)</sup></span> of (1.3). On a log scale it is a parabola, and the <span class="c-bad">Gaussian tail</span> runs below it at every <i>t</i>.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`The envelope holds for the whole class. A uniform law on [−√3, √3] and a Rademacher sign also have variance 1, and the check verifies their MGFs sinh(√3<i>s</i>)/(√3<i>s</i>) and cosh <i>s</i> stay below e<sup><i>s</i>²/2</sup>, so both are subG(1). Their <span class="c-bad">tails</span>, which stop at √3 and at 1, stay under the same parabola.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`The second half of (1.3) is the same argument for −<i>X</i>, which needs (1.2) at negative <i>s</i>. Together: ℙ(|<i>X</i>| &gt; <i>t</i>) ≤ 2e<sup>−<i>t</i>²/(2σ²)</sup>, the hypothesis of the next two lemmas. The <span class="c-r">dotted curve</span> is that two-sided bound; it says nothing until it drops below 1 at <i>t</i> = √(2 log 2) = ${fx(Math.sqrt(2 * Math.log(2)), 3)}.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 6: moments and back
  function sceneMoments() {
    const s = new Scene('#s-moments');
    const Mo = D.moments;
    const P = axes({ x: 70, y: 60, w: 380, h: 330, xr: [0, 12.5], yr: [0, 6], xt: [1, 2, 4, 6, 8, 10, 12], yt: [0, 1, 2, 3, 4, 5, 6], xlab: 'moment order k', ylab: '(𝔼|X|^{k})^{1/k} / σ' });
    const Q = axes({ x: 590, y: 60, w: 330, h: 330, xr: [0, 2.5], yr: [0, 4.4], xt: [0, 0.5, 1, 1.5, 2, 2.5], yt: [0, 1, 2, 3, 4], xlab: 'MGF parameter s', ylab: 'log 𝔼 e^{sW} / s^{2}', fx: v => fx(v, 1), ylabDx: 40 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      Mo.k.forEach((k, i) => {
        dot(ctx, P.X(k), P.Y(Mo.gauss[i]), K.noise, 4.5);
        dot(ctx, P.X(k), P.Y(Mo.uni[i]), C.GREY_B, 3.2, { hollow: true });
      });
      fade(ctx, G(p, 1), () => Mo.k.forEach((k, i) => {
        seg(ctx, P.X(k), P.Y(Mo.gauss[i]), P.X(k), P.Y(Mo.lemma[i]), K.bound, { width: 1.2, dash: [2, 3] });
        dot(ctx, P.X(k), P.Y(Mo.lemma[i]), K.bound, 5);
      }));
      fade(ctx, G(p, 2), () => fn(ctx, P, k => Math.exp(1 / Math.E) * Math.sqrt(k), K.bound, { width: 2.2, dash: [7, 4], a: 2, b: 12.5 }));
      keyF(ctx, 80, 450, [[1, ['Gaussian N(0, σ^{2}), exact', K.noise, 'dot']], [1, ['uniform on [−√3σ, √3σ]', C.GREY_B, 'dot']], [G(p, 1), ['Lemma 1.4: ((2σ^{2})^{k/2} k Γ(k/2))^{1/k}', K.bound, 'dot']]], { lh: 22, size: 13 });
      fade(ctx, G(p, 2), () => tx(ctx, 'σ e^{1/e} √k', P.X(9.2), P.Y(5.3), { size: 14.5, color: K.bound, font: 'math' }));
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        seg(ctx, Q.x, Q.Y(4), Q.x + Q.w, Q.Y(4), K.bound, { width: 2.4 });
        tx(ctx, 'Lemma 1.5: 4', Q.x + Q.w - 4, Q.Y(4) - 12, { size: 13.5, color: K.bound, align: 'right' });
        seg(ctx, Q.x, Q.Y(0.5), Q.x + Q.w, Q.Y(0.5), K.noise, { width: 2, dash: [6, 4] });
        tx(ctx, 'Gaussian: 1/2', Q.x + Q.w - 4, Q.Y(0.5) - 12, { size: 13.5, color: K.noise, align: 'right' });
        polyline(ctx, Q, Mo.sgrid.map((x, i) => [x, Mo.cgrid[i]]), K.err, { width: 2.8, u: R(p, 2, 3) });
      });
      fade(ctx, G(p, 4), () => {
        const i = Mo.cgrid.indexOf(Math.max(...Mo.cgrid));
        dot(ctx, Q.X(Mo.sgrid[i]), Q.Y(Mo.cgrid[i]), K.focus, 6);
        tx(ctx, `s → 0: ${fx(Mo.clim, 3)}`, Q.X(Mo.sgrid[i]) + 10, Q.Y(Mo.cgrid[i]) - 14, { size: 14, color: K.focus, align: 'left' });
      });
      fade(ctx, G(p, 3), () => legend(ctx, 600, 450, [['the worst tail W', K.err]], { lh: 22, size: 13 }));
    }, { st: 0 });
    s.step(`The moment norms (𝔼|<i>X</i>|<sup><i>k</i></sup>)<sup>1/<i>k</i></sup> of a <span class="c-pi">Gaussian</span> grow like √<i>k</i>: ${fx(Mo.gauss[0], 3)}, ${fx(Mo.gauss[1], 3)}, ${fx(Mo.gauss[2], 3)}, … for σ = 1. A uniform law with the same variance stays bounded, since its support is.`, t => { t.mark(); });
    s.step(`Lemma 1.4 bounds the moments of any <i>X</i> with ℙ(|<i>X</i>| &gt; <i>t</i>) ≤ 2e<sup>−<i>t</i>²/(2σ²)</sup> by the <span class="c-r">gold dots</span>. At <i>k</i> = 1 the bound is σ√(2π) = ${fx(Mo.lemma[0], 3)}σ against the Gaussian's ${fx(Mo.gauss[0], 3)}σ, a factor ${fx(Mo.gap[0], 2)}; at <i>k</i> = 12 the factor is ${fx(Mo.gap[11], 2)}, and it tends to 1 as <i>k</i> grows.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Its simpler form <span class="c-r">σe<sup>1/<i>e</i></sup>√<i>k</i></span> for <i>k</i> ≥ 2 keeps the shape: sub-Gaussian means moments growing no faster than √<i>k</i>.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Lemma 1.5 goes back: tails like (1.3) give 𝔼e<sup><i>sX</i></sup> ≤ e<sup>4σ²<i>s</i>²</sup>. Test it on the hardest case, the symmetric <i>W</i> with ℙ(|<i>W</i>| &gt; <i>t</i>) = min(1, 2e<sup>−<i>t</i>²/2</sup>). The <span class="c-bad">red curve</span> is log 𝔼e<sup><i>sW</i></sup>/<i>s</i>², computed by quadrature: it stays under <span class="c-r">4</span> but well above the <span class="c-pi">Gaussian's 1/2</span>.`, t => { go(t, L, 3, 1.3); t.then(); t.mark(); });
    s.step(`The curve is largest as <i>s</i> → 0, where it tends to ${fx(Mo.clim, 3)}, var(<i>W</i>)/2 = 1 + log 2. So <i>W</i> is subG(${fx(2 * Mo.clim, 3)}) and no smaller proxy works, since a proxy is at least the variance. Tails like a subG(1) law's still cost a proxy of ${fx(2 * Mo.clim, 3)}: tails and MGFs agree only "up to constants", and the lemma also needs 𝔼<i>X</i> = 0 (note below).`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 7: sums
  function sceneSums() {
    const s = new Scene('#s-sums');
    const Su = D.sums, E = Su.edges, Hh = Su.hist;
    const P = axes({ x: 70, y: 110, w: 400, h: 280, xr: [-4, 4], yr: [0, 0.5], xt: [-4, -2, 0, 2, 4], yt: [0, 0.2, 0.4], xlab: 'S = Σ a_{i}ε_{i}', ylab: 'density', fy: v => fx(v, 1) });
    const Q = axes({ x: 600, y: 60, w: 320, h: 300, xr: [0, 3.2], yr: [1e-4, 1], logy: true, xt: [0, 1, 2, 3], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 't', ylab: 'ℙ(S > t)', fy: fyLog, ylabDx: 52 });
    const L = layer(s, (ctx, p) => {
      // weights strip
      const bx = 80, by = 48, bw = 380, bh = 44, mx = Math.max(...Su.a);
      Su.a.forEach((v, i) => { const w = bw / Su.a.length; ctx.save(); ctx.fillStyle = K.design; ctx.globalAlpha = 0.75; ctx.fillRect(bx + i * w + 2, by + bh - bh * v / mx, w - 4, bh * v / mx); ctx.restore(); });
      tx(ctx, `weights a_{i} ∝ i, i = 1, …, ${Su.n}, |a|_{2} = 1`, bx, by - 14, { size: 13.5, color: C.GREY_B, align: 'left' });
      P.draw(ctx);
      hist(ctx, P, E, Hh, K.err, { alpha: 0.6 });
      fade(ctx, G(p, 1), () => fn(ctx, P, phi, K.noise, { width: 2.6, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        fn(ctx, Q, x => Math.exp(-x * x / 2), K.bound, { width: 2.6 });
        fn(ctx, Q, sf, K.noise, { width: 1.8, dash: [6, 4] });
        Su.rows.forEach(r => dot(ctx, Q.X(r.t), Q.Y(r.mc), K.err, 5));
      });
      fade(ctx, G(p, 3), () => {
        const rows = Su.avg.filter(a => a.t === 0.4);
        facts(ctx, 70, 445, 400, rows.map(a => [`n = ${a.n}: ℙ(X̄ > 0.4)`, `${sciC(a.exact, 1)} ≤ ${sciC(a.bound, 1)}`, K.err]), { lh: 22, size: 13.5, h: 84 });
      });
      fade(ctx, G(p, 2), () => legend(ctx, 610, 430, [['bound e^{−t²/(2σ²|a|²)}, σ²|a|² = 1', K.bound], ['Gaussian tail', K.noise, [6, 4]], ['measured', K.err, 'dot']], { lh: 22, size: 13 }));
    }, { st: 0 });
    const r2 = Su.rows.find(r => r.t === 2), r3 = Su.rows.find(r => r.t === 3);
    s.step(`Twenty independent Rademacher signs ε<sub><i>i</i></sub>, each subG(1), weighted by <i>a<sub>i</sub></i> ∝ <i>i</i> with |<i>a</i>|<sub>2</sub> = 1. The <span class="c-bad">histogram</span> is <i>S</i> = Σ<i>a<sub>i</sub></i>ε<sub><i>i</i></sub> over ${Su.reps.toLocaleString('en-US')} draws.`, t => { t.mark(); });
    s.step(`For Gaussian ε<sub><i>i</i></sub>, <i>S</i> would be exactly N(0, |<i>a</i>|²<sub>2</sub>) = <span class="c-pi">N(0, 1)</span>. For signs it is not Gaussian, but Theorem 1.6 says it is still subG(1): the MGF of a sum of independent terms is the product of their MGFs, and the exponents σ²<i>s</i>²<i>a<sub>i</sub></i>²/2 add up to σ²<i>s</i>²/2.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`Corollary 1.7: ℙ(<i>S</i> &gt; <i>t</i>) ≤ <span class="c-r">e<sup>−<i>t</i>²/2</sup></span>. The <span class="c-bad">measured tail</span> is ${fx(r2.mc, 4)} at <i>t</i> = 2 against ${fx(r2.bound, 4)}, and ${sciH(r3.mc, 2)} at <i>t</i> = 3 against ${sciH(r3.bound, 2)}. Far out it even falls below the <span class="c-pi">Gaussian tail</span> of the same variance (${sciH(sf(3), 2)} at <i>t</i> = 3): bounded signs run out sooner. Up to about <i>t</i> = 2 the two are nearly level, and the measured one is the larger at <i>t</i> = 1.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`With <i>a<sub>i</sub></i> = 1/<i>n</i>, |<i>a</i>|²<sub>2</sub> = 1/<i>n</i> and ℙ(<i>X̄</i> &gt; <i>t</i>) ≤ e<sup>−<i>nt</i>²/2</sup>. For averages of fair signs the exact binomial tails sit under it for every <i>n</i>, and both fall exponentially in <i>n</i>.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 8: Hoeffding
  function sceneHoeff() {
    const s = new Scene('#s-hoeff');
    const Ho = D.hoeff, S = Ho.s;
    const P = axes({ x: 70, y: 50, w: 380, h: 220, xr: [-8, 8], yr: [0, 8], xt: [-8, -4, 0, 4, 8], yt: [0, 2, 4, 6, 8], xlab: '', ylab: 'ψ(s)' });
    const V = axes({ x: 70, y: 330, w: 380, h: 110, xr: [-8, 8], yr: [0, 0.3], xt: [-8, -4, 0, 4, 8], yt: [0, 0.25], xlab: 'MGF parameter s', ylab: 'ψ″(s)', fy: v => fx(v, 2) });
    const Q = axes({ x: 590, y: 60, w: 330, h: 330, xr: [0.03, 0.22], yr: [1e-10, 1], logy: true, xt: [0.05, 0.1, 0.15, 0.2], yt: [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1], xlab: 'deviation t', ylab: 'ℙ(X̄ − 0.1 > t)', fx: v => fx(v, 2), fy: fyLog, ylabDx: 52 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fn(ctx, P, x => x * x / 8, K.bound, { width: 2.6 });
      polyline(ctx, P, S.map((x, i) => [x, Ho.psi[i]]), K.noise, { width: 2.8 });
      tx(ctx, 's^{2}(b − a)^{2}/8', P.X(-3.5), P.Y(7), { size: 14, color: K.bound, align: 'left', font: 'math' });
      tx(ctx, 'ψ(s) = log 𝔼 e^{sX}', P.X(4.5), P.Y(5.6), { size: 14, color: K.noise, align: 'right', font: 'math' });
      fade(ctx, G(p, 1), () => {
        V.draw(ctx);
        seg(ctx, V.x, V.Y(0.25), V.x + V.w, V.Y(0.25), K.bound, { width: 2, dash: [6, 4] });
        polyline(ctx, V, S.map((x, i) => [x, Ho.var[i]]), K.noise, { width: 2.6 });
        dot(ctx, V.X(Ho.s_half), V.Y(0.25), K.focus, 5.5);
      });
      fade(ctx, G(p, 2), () => {
        Q.draw(ctx);
        Ho.rows.forEach(r => dot(ctx, Q.X(r.t), Q.Y(r.exact), K.err, 5.5));
      });
      fade(ctx, G(p, 3), () => fn(ctx, Q, x => Math.exp(-2 * Ho.n * x * x), K.bound, { width: 2.6 }));
      fade(ctx, G(p, 4), () => fn(ctx, Q, x => Math.exp(-Ho.n * x * x / (2 * Ho.pb * (1 - Ho.pb))), K.noise, { width: 2, dash: [6, 4] }));
      keyF(ctx, 600, 458, [[G(p, 2), ['exact binomial tail', K.err, 'dot']], [G(p, 3), ['Hoeffding e^{−2nt²}', K.bound]], [G(p, 4), ['e^{−nt²/(2p(1−p))}, true variance', K.noise, [6, 4]]]], { lh: 22, size: 13 });
    }, { st: 0 });
    const r1 = Ho.rows.find(r => r.t === 0.1), r2 = Ho.rows.find(r => r.t === 0.2);
    s.step(`Hoeffding's lemma on a centred coin: <i>X</i> = 1 − <i>p</i> with probability <i>p</i> = ${Ho.p} and −<i>p</i> otherwise, so [<i>a</i>, <i>b</i>] = [−0.2, 0.8]. Its <span class="c-pi">log-MGF ψ</span> stays under the <span class="c-r">parabola <i>s</i>²(<i>b</i> − <i>a</i>)²/8</span> on the whole line.`, t => { t.mark(); });
    s.step(`Why: ψ″(<i>s</i>) is the variance of <i>X</i> under the law tilted by e<sup><i>sX</i></sup>, and a law on an interval of length 1 has variance at most 1/4. The tilt makes the coin fair at <i>s</i> = log 4 = ${fx(Ho.s_half, 3)}, where the <span class="c-a">variance reaches 1/4</span>. Integrating ψ″ ≤ 1/4 twice from ψ(0) = ψ′(0) = 0 gives the parabola.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`Theorem 1.9 for the mean of <i>n</i> = ${Ho.n} Bernoulli(${Ho.pb}) draws in [0, 1]. The <span class="c-bad">exact binomial tails</span>: ${sciH(r1.exact, 2)} at <i>t</i> = 0.1 and ${sciH(r2.exact, 2)} at <i>t</i> = 0.2.`, t => { go(t, L, 2, 1.2); t.then(); t.mark(); });
    s.step(`<span class="c-r">Hoeffding's bound</span> e<sup>−2<i>nt</i>²</sup> is valid but far off: ${fx(r1.hoeff, 4)} at <i>t</i> = 0.1 and ${sciH(r2.hoeff, 2)} at <i>t</i> = 0.2. It uses the range, as if the data had variance 1/4, while the true variance is ${fx(Ho.pb * (1 - Ho.pb), 2)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`A Gaussian-type tail with the <span class="c-pi">true variance</span> is much closer to the exact one, though not a bound. A bound that sees the variance must be told it: the classical Bernstein inequality takes the variance and the range (from memory, not checked), while Theorem 1.13 below works with a single parameter λ.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 9: sub-exponential
  function sceneSubexp() {
    const s = new Scene('#s-subexp');
    const Se = D.subexp;
    const P = axes({ x: 70, y: 60, w: 360, h: 330, xr: [0, 10], yr: [1e-10, 1], logy: true, xt: [0, 2, 4, 6, 8, 10], yt: [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1], xlab: 't', ylab: 'ℙ(|X| > t)', fy: fyLog, ylabDx: 52 });
    const Q = axes({ x: 570, y: 60, w: 350, h: 330, xr: [-1, 1], yr: [0.9, 4], xt: [-1, -0.5, 0, 0.5, 1], yt: [1, 2, 3, 4], xlab: 'MGF parameter s', ylab: '𝔼 e^{sX}', fx: v => fx(v, 1), ylabDx: 40 });
    const lapM = x => 1 / (1 - x * x), chiM = x => Math.exp(-x) / Math.sqrt(1 - 2 * x);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      fn(ctx, P, x => Math.exp(-x), K.noise, { width: 2.8 });
      fn(ctx, P, x => 2 * sf(x), C.GREY_B, { width: 2, dash: [6, 4] });
      tx(ctx, 'Laplace: e^{−t}', P.X(6.2), P.Y(3e-5), { size: 14, color: K.noise, align: 'left' });
      tx(ctx, 'N(0, 1): 2(1 − Φ(t))', P.X(5.9), P.Y(1e-7), { size: 14, color: C.GREY_B, align: 'left' });
      fade(ctx, G(p, 1), () => {
        Q.draw(ctx);
        const wch = away(p, 4);
        fade(ctx, wch, () => {
          fn(ctx, Q, lapM, K.noise, { width: 2.8, a: -0.95, b: 0.95 });
          [-1, 1].forEach(v => seg(ctx, Q.X(v), Q.y, Q.X(v), Q.y + Q.h, K.err, { width: 1.4, dash: [3, 3] }));
          tx(ctx, '1/(1 − s^{2})', Q.X(0.44), Q.Y(3.6), { size: 14, color: K.noise, align: 'right', font: 'math' });
        });
        fade(ctx, Math.min(G(p, 2), away(p, 3)), () => {
          band(ctx, Q, () => 0.9, () => 4, K.dial, { a: -0.5, b: 0.5, alpha: 0.1 });
          fn(ctx, Q, x => Math.exp(2 * x * x), K.bound, { width: 2.4, a: -0.5, b: 0.5 });
          tx(ctx, 'e^{2s²} on |s| < 1/2', Q.X(0), Q.Y(1.9), { size: 14, color: K.bound, font: 'math' });
        });
        fade(ctx, Math.min(arrive(p, 3), away(p, 4)), () => {
          const lm = Se.lam_lap;
          fn(ctx, Q, x => Math.exp(x * x * lm * lm / 2), K.bound, { width: 2.2, dash: [7, 4], a: -1 / lm, b: 1 / lm });
          [-1, 1].forEach(v => seg(ctx, Q.X(v / lm), Q.y + Q.h - 40, Q.X(v / lm), Q.y + Q.h, K.dial, { width: 2 }));
        });
        fade(ctx, arrive(p, 4), () => {
          fn(ctx, Q, chiM, K.noise, { width: 2.8, a: -1, b: 0.49, n: 800 });
          const lm = Se.lam_chi;
          fn(ctx, Q, x => Math.exp(x * x * lm * lm / 2), K.bound, { width: 2.2, dash: [7, 4], a: -1 / lm, b: 1 / lm });
          band(ctx, Q, () => 0.9, () => 4, K.bound, { a: -1 / 16, b: 1 / 16, alpha: 0.45 });
          seg(ctx, Q.X(0.5), Q.y, Q.X(0.5), Q.y + Q.h, K.err, { width: 1.4, dash: [3, 3] });
          tx(ctx, 'e^{−s}/√(1 − 2s)', Q.X(-0.95), Q.Y(1.95), { size: 14, color: K.noise, align: 'left', font: 'math' });
          tx(ctx, 'Lemma 1.12 window |s| ≤ 1/16', Q.X(0.4), Q.y - 14, { size: 13.5, color: K.bound, align: 'right' });
        });
        keyF(ctx, 580, 450, [[away(p, 4), ['Laplace MGF 1/(1 − s²)', K.noise], 0], [arrive(p, 4), ['MGF of X² − 1, X ∼ N(0, 1)', K.noise], 0],
          [Math.min(G(p, 2), away(p, 3)), ['e^{2s²}, the notes', K.bound], 1], [arrive(p, 3), ['e^{s²λ²/2} on |s| ≤ 1/λ, smallest λ', K.bound, [7, 4]], 1]], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    s.step(`A <span class="c-pi">Laplace variable</span> has ℙ(|<i>X</i>| &gt; <i>t</i>) = e<sup>−<i>t</i></sup>, a straight line on a log scale, while the Gaussian tail is a parabola that drops away. No variance proxy makes e<sup>−<i>t</i></sup> ≤ e<sup>−<i>t</i>²/(2σ²)</sup> for all <i>t</i>: Laplace is not sub-Gaussian.`, t => { t.mark(); });
    s.step(`The MGF shows it too: 𝔼e<sup><i>sX</i></sup> = <span class="c-pi">1/(1 − <i>s</i>²)</span> exists only for |<i>s</i>| &lt; 1 and blows up at the edge, while a sub-Gaussian MGF is finite everywhere.`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`Near 0 it is still under a Gaussian MGF: 1/(1 − <i>s</i>²) ≤ <span class="c-r">e<sup>2<i>s</i>²</sup></span> on the <span class="c-u">window</span> |<i>s</i>| &lt; 1/2, as the notes state. Lemma 1.10 gives every centred <i>X</i> with ℙ(|<i>X</i>| &gt; <i>t</i>) ≤ 2e<sup>−2<i>t</i>/λ</sup> such a local bound, and Definition 1.11 turns the local bound into the class subE. The step costs a factor 2: that tail makes <i>X</i> subE(2λ), not subE(λ).`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`How small can λ be for Laplace? The check finds the smallest λ with 1/(1 − <i>s</i>²) ≤ e<sup><i>s</i>²λ²/2</sup> on |<i>s</i>| ≤ 1/λ by bisection: λ = ${fx(Se.lam_lap, 4)}, which is 1/√(1 − e<sup>−1/2</sup>) exactly, because the constraint binds at the window's edge <i>s</i> = 1/λ.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.step(`Lemma 1.12: a centred square of a subG(σ²) variable is subE(16σ²). For <i>X</i> ∼ N(0, 1), <i>Z</i> = <i>X</i>² − 1 has MGF <span class="c-pi">e<sup>−<i>s</i></sup>/√(1 − 2<i>s</i>)</span> (Problem 1.2), and the smallest valid λ is ${fx(Se.lam_chi, 3)}. The lemma's 16 is valid, with a window |<i>s</i>| ≤ 1/16 much narrower than needed.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 10: Bernstein
  function sceneBern() {
    const s = new Scene('#s-bern');
    const B = D.bern, T = B.t;
    const P = axes({ x: 90, y: 50, w: 560, h: 390, xr: [0, 7], yr: [1e-26, 1], logy: true, xt: [0, 1, 2, 3, 4, 5, 6, 7], yt: [1e-24, 1e-18, 1e-12, 1e-6, 1], xlab: 'deviation t', ylab: 'ℙ(X̄ > t), n = 10 Laplace(1)', fy: fyLog, ylabDx: 56 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, T.map((x, i) => [x, B.exact[i]]), K.err, { width: 3 });
      dot(ctx, P.X(1), P.Y(B.mc1), K.focus, 5.5);
      fade(ctx, G(p, 1), () => {
        polyline(ctx, P, T.map((x, i) => [x, B.bound[i]]), K.bound, { width: 2.8, u: R(p, 0, 1) });
        seg(ctx, P.X(B.lam), P.y, P.X(B.lam), P.y + P.h, K.dial, { width: 2, dash: [5, 4] });
        tx(ctx, 't = λ = 2', P.X(B.lam) + 6, P.y + 14, { size: 14, color: K.dial, align: 'left' });
      });
      fade(ctx, G(p, 2), () => polyline(ctx, P, T.map((x, i) => [x, Math.max(1e-30, B.gauss[i])]), K.noise, { width: 2.2, dash: [6, 4] }));
      fade(ctx, G(p, 3), () => {
        fn(ctx, P, x => Math.exp(-B.n * x * x / (2 * B.lam * B.lam)), K.bound, { width: 1.8, dash: [2, 4], a: B.lam });
        [B.t4.exact, B.t4.bern, B.t4.gauss].forEach((v, i) => dot(ctx, P.X(4), P.Y(v), [K.err, K.bound, K.noise][i], 5.5));
        dot(ctx, P.X(B.cross), P.Y(Math.exp(-B.n * B.cross * B.cross / (2 * B.lam * B.lam))), K.focus, 7, { hollow: true, width: 2 });
      });
      const items = [[1, ['ℙ(X̄ > 1) exact', sciC(B.ex1, 3), K.err]], [1, ['Monte Carlo', sciC(B.mc1, 3), K.focus]],
        [G(p, 3), ['t = 4: exact', sciC(B.t4.exact, 2), K.err]], [G(p, 3), ['t = 4: Bernstein', sciC(B.t4.bern, 2), K.bound]], [G(p, 3), ['t = 4: Gaussian', sciC(B.t4.gauss, 2), K.noise]]];
      factsF(ctx, 690, 60, 250, items, { title: 'n = 10, λ = 2', h: 170 });
      keyF(ctx, 700, 270, [[1, ['exact (Gamma difference)', K.err]], [G(p, 1), ['Bernstein bound', K.bound]], [G(p, 2), ['e^{−nt²/(2 var)}, var = 2', K.noise, [6, 4]]],
        [G(p, 3), ['e^{−nt²/(2λ²)} continued', K.bound, [2, 4]]]], { lh: 24, size: 13 });
    }, { st: 0 });
    s.step(`The mean of <i>n</i> = ${B.n} independent Laplace(1) variables. A sum of Laplace variables is a difference of two Gamma(<i>n</i>, 1) variables, so its <span class="c-bad">tail</span> is computed by quadrature at every <i>t</i> shown and agrees with a finite sum; ${B.reps.toLocaleString('en-US')} simulated means confirm it at <i>t</i> = 1 (the <span class="c-a">yellow dot</span>).`, t => { t.mark(); });
    s.step(`Laplace(1) is subE(2), so Theorem 1.13 gives <span class="c-r">exp[−(<i>n</i>/2)(<i>t</i>²/4 ∧ <i>t</i>/2)]</span>: a parabola for <i>t</i> ≤ <span class="c-u">λ</span>, where the Chernoff parameter <i>s</i> = <i>t</i>/λ² is allowed, and a straight line after, where <i>s</i> is stuck at the edge 1/λ.`, t => { go(t, L, 1, 1.3); t.then(); t.mark(); });
    s.step(`Would a Gaussian tail with the true variance 2 do? It is the <span class="c-pi">dashed parabola</span>, and past <i>t</i> = ${fx(B.cross_g, 2)} it runs below the exact tail: large deviations of a Laplace mean are far more likely than a Gaussian with its variance predicts.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`At <i>t</i> = 4: exact ${sciH(B.t4.exact, 2)}, Bernstein ${sciH(B.t4.bern, 2)}, Gaussian ${sciH(B.t4.gauss, 2)}. The Gaussian guess is too small by more than six orders of magnitude. Bernstein's line is loose here, but some line is needed: the <span class="c-r">dotted parabola</span> of the first regime, continued past λ, falls below the exact tail at <i>t</i> = ${fx(B.cross, 2)} (the <span class="c-a">ring</span>).`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 11: Gaussian maxima
  function sceneMax() {
    const s = new Scene('#s-max');
    const Mx = D.max, N = Mx.N;
    const P = axes({ x: 80, y: 50, w: 470, h: 360, xr: [2, Math.pow(2, 20)], yr: [0, 6], logx: true, xt: [2, 16, 128, 1024, 8192, 65536, 1048576], yt: [0, 1, 2, 3, 4, 5, 6], xlab: 'N, log scale', ylab: 'expected maximum (σ = 1)', fx: v => v >= 65536 ? `2^{${Math.round(Math.log2(v))}}` : String(v) });
    const Q = axes({ x: 680, y: 60, w: 240, h: 250, xr: [2, 5], yr: [1e-4, 1], logy: true, xt: [2, 3, 4, 5], yt: [1e-4, 1e-3, 1e-2, 0.1, 1], xlab: 't', ylab: 'ℙ(max > t), N = 100', fy: fyLog, ylabDx: 52 });
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      polyline(ctx, P, N.map((n, i) => [n, Mx.emax[i]]), K.err, { width: 3, u: R(p, -1, 0) + 1 });
      fade(ctx, G(p, 1), () => polyline(ctx, P, N.map((n, i) => [n, Mx.b1[i]]), K.bound, { width: 2.6, u: R(p, 0, 1) }));
      fade(ctx, G(p, 2), () => {
        polyline(ctx, P, N.map((n, i) => [n, Mx.emaxabs[i]]), K.err, { width: 2.2, dash: [6, 4] });
        polyline(ctx, P, N.map((n, i) => [n, Mx.b2[i]]), K.bound, { width: 2, dash: [6, 4] });
      });
      fade(ctx, G(p, 3), () => {
        dot(ctx, P.X(Mx.N11), P.Y(Mx.mc_ind), K.focus, 6);
        dot(ctx, P.X(Mx.N11), P.Y(Mx.mc_rho), K.est, 6);
        tx(ctx, `ρ = ${Mx.rho}`, P.X(Mx.N11) + 10, P.Y(Mx.mc_rho) + 14, { size: 14, color: K.est, align: 'left' });
        seg(ctx, P.x, P.Y(0) - 2, P.x + P.w, P.Y(0) - 2, K.est, { width: 3, dash: [3, 4] });
        tx(ctx, 'all X_{i} equal: 𝔼 max = 𝔼X = 0', P.x + P.w - 4, P.Y(0) - 14, { size: 13.5, color: K.est, align: 'right' });
      });
      keyF(ctx, 90, 470, [[1, ['𝔼 max X_{i}, exact', K.err]], [G(p, 1), ['σ√(2 log N)', K.bound]]], { lh: 24, size: 13.5 });
      fade(ctx, G(p, 2), () => legend(ctx, 330, 470, [['𝔼 max |X_{i}|', K.err, [6, 4]], ['σ√(2 log 2N)', K.bound, [6, 4]]], { lh: 24, size: 13.5 }));
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        polyline(ctx, Q, Mx.tm.map((x, i) => [x, Mx.tail_ex[i]]), K.err, { width: 2.6 });
        polyline(ctx, Q, Mx.tm.map((x, i) => [x, Mx.tail_b[i]]), K.bound, { width: 2.4 });
        legend(ctx, 690, 380, [['exact 1 − Φ(t)^{100}', K.err], ['union bound min(1, N e^{−t²/2})', K.bound]], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    const i1k = N.indexOf(1024), last = N.length - 1;
    s.step(`The expected maximum of <i>N</i> independent standard Gaussians, computed exactly as ∫<i>x</i> d(Φ(<i>x</i>)<sup><i>N</i></sup>) for <span class="c-n"><i>N</i></span> = 2 to 2<sup>20</sup>. It starts at 1/√π = ${fx(Mx.emax[0], 4)} and grows, slowly.`, t => { t.mark(); });
    s.step(`Theorem 1.14 bounds it by <span class="c-r">σ√(2 log <i>N</i>)</span>, without independence. At <i>N</i> = 1024: ${fx(Mx.emax[i1k], 4)} against ${fx(Mx.b1[i1k], 4)}. At 2<sup>20</sup> the ratio is ${fx(Mx.emax[last] / Mx.b1[last], 3)}: the bound has the right leading term, and the difference closes only like log log <i>N</i>/√(log <i>N</i>).`, t => { go(t, L, 1, 1.2); t.then(); t.mark(); });
    s.step(`For absolute values the set doubles, with <i>X</i><sub><i>N</i>+<i>i</i></sub> = −<i>X<sub>i</sub></i>, and the bound becomes <span class="c-r">σ√(2 log 2<i>N</i>)</span> (dashed).`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Dependence can move the maximum either way, below the same bound. ${Mx.reps.toLocaleString('en-US')} simulated maxima of 1024 independent Gaussians average <span class="c-a">${fx(Mx.mc_ind, 4)} ± ${fx(Mx.se_ind, 4)}</span>, on the exact curve. With <span class="c-q">pairwise correlation ρ = ${Mx.rho}</span> the mean drops to ${fx(Mx.mc_rho, 4)} = √(1 − ρ) × ${fx(Mx.emax[i1k], 4)} within error, and if all <i>X<sub>i</sub></i> are one variable the maximum is that variable, with mean 0. Opposite signs raise it: for <i>N</i> = 2, <i>X</i><sub>2</sub> = −<i>X</i><sub>1</sub> gives ${fx(Mx.anti, 4)} against ${fx(Mx.emax[0], 4)} for independent ones, under the bound ${fx(Mx.b1[0], 4)}.`, t => { go(t, L, 3); t.then(); t.mark(); });
    const i4 = Mx.tm.findIndex(v => Math.abs(v - 4) < 1e-9), m4 = D.mills.rows.find(r => r.t === 4);
    s.step(`The tail half of the theorem is a union bound, ℙ(max <i>X<sub>i</sub></i> &gt; <i>t</i>) ≤ <i>N</i>e<sup>−<i>t</i>²/(2σ²)</sup>. For 100 independent Gaussians at <i>t</i> = 4 the exact tail 1 − Φ(4)<sup>100</sup> = ${sciH(Mx.tail_ex[i4], 3)} is ${fx(Mx.tail_b[i4] / Mx.tail_ex[i4], 1)} times below the bound. Almost none of that is the union: 100 × ℙ(<i>Z</i> &gt; 4) = ${sciH(100 * m4.exact, 3)}. It is the Chernoff loss in each term, seen at <i>t</i> = 2 in Scene 5 and larger here.`, t => { go(t, L, 4); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 12: polytope, l1 ball
  function scenePoly() {
    const s = new Scene('#s-poly');
    const Po = D.poly, c = Po.c, rows = Po.rows;
    const cx = 260, cy = 260, R0 = 150;
    const Q = axes({ x: 620, y: 70, w: 300, h: 320, xr: [1.5, 15000], yr: [0, 5], logx: true, xt: [2, 10, 100, 1000, 10000], yt: [0, 1, 2, 3, 4, 5], xlab: 'dimension d', ylab: '𝔼 max over ℬ_{1} = 𝔼|X|_{∞}', ylabDx: 40 });
    const V = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    const cn = Math.hypot(c[0], c[1]), cu = [c[0] / cn, c[1] / cn];
    const vb = V[Po.vbest], hmax = c[0] * vb[0] + c[1] * vb[1];
    const lab = [(66 * cu[0] - 6) / R0, (66 * cu[1] + 14) / R0];   // the label c; no point of the cloud is drawn under it
    const rnd = F.rand(7), cloud = [];
    while (cloud.length < 140) { const x = 2 * rnd() - 1, y = 2 * rnd() - 1; if (Math.abs(x) + Math.abs(y) <= 1 && Math.hypot(x - lab[0], y - lab[1]) > 0.09) cloud.push([x, y]); }
    const L = layer(s, (ctx, p) => {
      // l1 ball
      ctx.save(); ctx.beginPath(); V.forEach((v, i) => { const X = cx + R0 * v[0], Y = cy - R0 * v[1]; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.closePath();
      ctx.globalAlpha = 0.35; ctx.fillStyle = K.setFill; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = K.setLine; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
      seg(ctx, cx - 156, cy, cx + 156, cy, C.GREY_D, { width: 1 }); seg(ctx, cx, cy - 156, cx, cy + 156, C.GREY_D, { width: 1 });
      tx(ctx, 'ℬ_{1} = {|x_{1}| + |x_{2}| ≤ 1}', cx, cy + R0 + 40, { size: 14.5, color: K.setLine });
      vec(ctx, cx, cy, cx + 120 * cu[0], cy - 120 * cu[1], K.dial, { width: 2.6 });
      tx(ctx, 'c', cx + R0 * lab[0], cy - R0 * lab[1], { size: 16, color: K.dial, font: 'math' });
      // level line c^T x = h
      const h = lerp(0, hmax, R(p, 0, 1));
      const px = cx + R0 * h / cn * cu[0], py = cy - R0 * h / cn * cu[1], dx = -cu[1], dy = cu[0];
      seg(ctx, px - 205 * dx, py + 205 * dy, px + 205 * dx, py - 205 * dy, K.bound, { width: 2.2, dash: [6, 4] });
      tx(ctx, `c^{⊤}x = ${fx(h, 2)}`, px + 188 * dx + 10, py - 188 * dy, { size: 14, color: K.bound, align: 'left' });
      fade(ctx, arrive(p, 1), () => dot(ctx, cx + R0 * vb[0], cy - R0 * vb[1], K.focus, 7));
      fade(ctx, G(p, 2), () => {
        cloud.slice(0, Math.round(cloud.length * R(p, 1, 2))).forEach(q => dot(ctx, cx + R0 * q[0], cy - R0 * q[1], C.GREY_B, 2));
        V.forEach(v => tx(ctx, fx(c[0] * v[0] + c[1] * v[1], 2), cx + (R0 + 26) * v[0], cy - (R0 + 18) * v[1], { size: 14, color: v === vb ? K.focus : C.GREY_A }));
      });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        const pts = []; for (let e = Math.log10(1.5); e <= Math.log10(15000) + 1e-9; e += 0.02) pts.push([Math.pow(10, e), Math.sqrt(2 * Math.log(2 * Math.pow(10, e)))]);
        polyline(ctx, Q, pts, K.bound, { width: 2.6 });
        rows.forEach(r => dot(ctx, Q.X(r.d), Q.Y(r.exact), K.err, 5));
        legend(ctx, 630, 450, [['𝔼|X|_{∞}, X ∼ N(0, I_{d})', K.err, 'dot'], ['√(2 log 2d), Theorem 1.16', K.bound]], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    const last = rows[rows.length - 1];
    s.step(`Lemma 1.15 in the plane. A <span class="c-u">direction <i>c</i></span> and the ℓ<sub>1</sub> ball; the <span class="c-r">dashed level line</span> <i>c</i><sup>⊤</sup><i>x</i> = 0 passes through the centre.`, t => { t.mark(); });
    s.step(`Push the level up until it leaves the ball. The last point it touches is a <span class="c-a">vertex</span>, at height ${fx(hmax, 2)}: the maximum of a linear form over a polytope is attained at a vertex.`, t => { go(t, L, 1, 1.6); t.then(); t.mark(); });
    s.step(`The reason is convexity: every point of the ball is a convex combination of the four vertices, so its value is an average of the four printed vertex values and cannot beat the largest. The check confirms it on a cloud of 200,000 random points of the ball.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`In ℝ<sup><i>d</i></sup> the ℓ<sub>1</sub> ball has 2<i>d</i> vertices ±<i>e<sub>j</sub></i>, so max<sub>θ∈ℬ<sub>1</sub></sub> θ<sup>⊤</sup><i>X</i> = |<i>X</i>|<sub>∞</sub> and Theorem 1.16 gives <span class="c-r">√(2 log 2<i>d</i>)</span> for σ = 1. At <i>d</i> = ${last.d.toLocaleString('en-US')} the exact mean is ${fx(last.exact, 3)} against ${fx(last.bound, 3)}: a whole ball in ten thousand dimensions costs about four standard deviations.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 13: nets of the disk, the l2 ball
  function sceneNet() {
    const s = new Scene('#s-net');
    const Nt = D.net, nets = Nt.nets;
    const cx = 250, cy = 265, R0 = 150;
    const Q = axes({ x: 640, y: 70, w: 280, h: 320, xr: [1, 1024], yr: [0.5, 200], logx: true, logy: true, xt: [1, 4, 16, 64, 256, 1024], yt: [1, 10, 100], xlab: 'dimension d', ylab: '𝔼 max over ℬ_{2} = 𝔼|X|_{2}', ylabDx: 40 });
    const netB = e => fx(nets[e].bound, 2);
    // The first round(u·count) points of a net, with their discs of radius ε (opacity big) and ε/2 (opacity half)
    const placed = (eps, u) => Math.round(nets[eps].count * clamp(u));
    const drawNet = (ctx, eps, u, big, half) => {
      const m = placed(eps, u), at = nets[eps].pts.slice(0, m).map(q => [cx + R0 * q[0], cy - R0 * q[1]]);
      fade(ctx, big, () => at.forEach(([x, y]) => disc(ctx, x, y, R0 * eps, K.dial, { fill: true, alpha: 0.05, width: 0.8 })));
      fade(ctx, half, () => at.forEach(([x, y]) => disc(ctx, x, y, R0 * eps / 2, K.size, { fill: true, alpha: 0.25, width: 1.2 })));
      at.forEach(([x, y]) => dot(ctx, x, y, K.size, 3.6));
    };
    const L = layer(s, (ctx, p) => {
      disc(ctx, cx, cy, R0, K.setLine, { fill: true, alpha: 0.12, width: 2 });
      tx(ctx, 'the unit disk ℬ_{2} of the plane', cx, 16, { size: 14, color: K.setLine });
      // [ε, opacity, share of the points placed]: a net fades out before the next one is built
      const show = [['0.6', 1 - R(p, 0, 0.25), 1], ['0.4', Math.min(R(p, 0.25, 0.3), 1 - R(p, 2, 2.25)), R(p, 0.3, 1)], ['0.25', R(p, 2.25, 2.3), R(p, 2.3, 3)]];
      fade(ctx, show[0][1], () => drawNet(ctx, '0.6', 1, 1, 0));
      fade(ctx, show[1][1], () => {
        drawNet(ctx, '0.4', show[1][2], 1 - R(p, 1, 1.5), R(p, 1.5, 2));
        fade(ctx, R(p, 1.5, 2), () => {
          disc(ctx, cx, cy, R0 * 1.2, K.bound, { width: 2, dash: [6, 4] });
          tx(ctx, '(1 + ε/2)ℬ_{2}', cx + R0 * 0.85, cy - R0 * 0.98, { size: 14, color: K.bound, align: 'left' });
        });
      });
      fade(ctx, show[2][1], () => drawNet(ctx, '0.25', show[2][2], 1, 0));
      facts(ctx, 436, 386, 184, [], { title: 'greedy net', h: 138 });
      show.forEach(([e, a, u]) => factsF(ctx, 436, 386, 184, [[a, ['ε', e, K.dial]], [a, ['points', String(placed(e, u)), K.size]],
        [a, ['(1 + 2/ε)^{2}', fx(nets[e].vol, 1), K.bound]], [a, ['(3/ε)^{2}', netB(e), K.bound]]], { title: 'greedy net', h: 138, lh: 24, size: 13.5 }));
      fade(ctx, G(p, 4), () => {
        Q.draw(ctx);
        const g = []; for (let e = 0; e <= Math.log10(1024) + 1e-9; e += 0.02) g.push(Math.pow(10, e));
        polyline(ctx, Q, g.map(d => [d, 4 * Math.sqrt(d)]), K.bound, { width: 2.6 });
        polyline(ctx, Q, g.map(d => [d, Math.sqrt(d)]), C.GREY_B, { width: 1.6, dash: [5, 4] });
        Nt.l2.forEach(r => dot(ctx, Q.X(r.d), Q.Y(r.mean), K.err, 5));
        legend(ctx, 650, 450, [['𝔼|X|_{2}, X ∼ N(0, I_{d})', K.err, 'dot'], ['4σ√d, Theorem 1.19', K.bound], ['σ√d', C.GREY_B, [5, 4]]], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    const n4 = nets['0.4'], n25 = nets['0.25'], last = Nt.l2[Nt.l2.length - 1];
    s.step(`An ε-net of the disk for <span class="c-u">ε</span> = 0.6: every point of ℬ<sub>2</sub> lies in one of the <span class="c-u">lavender discs</span> of radius ε around the ${nets['0.6'].count} <span class="c-n">net points</span>.`, t => { t.mark(); });
    s.step(`The proof of Lemma 1.18 builds a net greedily: start at 0, then add any point farther than ε from all chosen ones, until none is left. For ε = 0.4, it stops at ${n4.count} points; the check finds the point of the disk farthest from them at distance ${fx(n4.far, 3)}, so they do form a net.`, t => { go(t, L, 1, 2.2); t.then(); t.mark(); });
    s.step(`The chosen points are more than ε apart, so <span class="c-n">discs of radius ε/2</span> around them are disjoint, and all of them fit in the <span class="c-r">dashed disc</span> (1 + ε/2)ℬ<sub>2</sub>. Comparing areas: ${n4.count} ≤ (1 + 2/ε)² = ${fx(n4.vol, 1)} ≤ (3/ε)² = ${fx(n4.bound, 2)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`A finer net costs more, at a rate ε<sup>−<i>d</i></sup> with <i>d</i> = 2 here: ε = 0.25 takes ${n25.count} points, under ${fx(n25.vol, 0)} and ${fx(n25.bound, 0)}. In <i>d</i> dimensions the lemma gives a 1/2-net of at most 6<sup><i>d</i></sup> points, a count exponential in <i>d</i>.`, t => { go(t, L, 3, 1.6); t.then(); t.mark(); });
    s.step(`Theorem 1.19 pays log 6<sup><i>d</i></sup> ∝ <i>d</i> for the net and a factor 2 for the rest of the ball. For a Gaussian <i>X</i> the maximum over ℬ<sub>2</sub> is |<i>X</i>|<sub>2</sub>, whose exact mean at <i>d</i> = ${last.d} is ${fx(last.mean, 3)} against <span class="c-r">4√<i>d</i></span> = ${fx(last.bound, 0)}: the rate √<i>d</i> is right, and for this law the constant 4 is about four times too large.`, t => { go(t, L, 4, 1.2); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 14: Problem 1.7
  function scenePack() {
    const s = new Scene('#s-pack');
    const Pk = D.prob.p17, Kp = Pk.K, e = Pk.eps0, St = Pk.sets;
    const x0 = 150, y0 = 445, Sz = 340;
    const X = v => x0 + Sz * v[0], Y = v => y0 - Sz * v[1];
    const L = layer(s, (ctx, p) => {
      ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2; ctx.strokeRect(x0, y0 - Sz, Sz, Sz); ctx.restore();
      tx(ctx, 'K: 13 points in the unit square', x0 + Sz / 2, y0 + 22, { size: 14, color: C.GREY_B });
      fade(ctx, W(p, 1), () => St.C_eps.forEach(i => disc(ctx, X(Kp[i]), Y(Kp[i]), Sz * e, K.dial, { fill: true, alpha: 0.12 })));
      fade(ctx, W(p, 2), () => St.P_2eps.forEach(i => disc(ctx, X(Kp[i]), Y(Kp[i]), Sz * e, K.size, { fill: true, alpha: 0.2 })));
      fade(ctx, W(p, 3), () => St.C_2eps.forEach(i => disc(ctx, X(Kp[i]), Y(Kp[i]), Sz * 2 * e, K.est, { fill: true, alpha: 0.08 })));
      Kp.forEach(q => dot(ctx, X(q), Y(q), C.WHITE, 4.5));
      [[1, St.C_eps, K.dial], [2, St.P_2eps, K.size], [3, St.C_2eps, K.est]].forEach(([k, set, col]) =>
        fade(ctx, W(p, k), () => set.forEach(i => dot(ctx, X(Kp[i]), Y(Kp[i]), col, 6.5))));
      const ex = Pk.ex;
      const items = [[1, ['ε', fx(e, 2), K.dial]], [G(p, 1), ['C(ε), smallest ε-net', String(ex.C_eps), K.dial]],
        [G(p, 2), ['P(2ε), largest 2ε-packing', String(ex.P_2eps), K.size]], [G(p, 3), ['C(2ε), smallest 2ε-net', String(ex.C_2eps), K.est]]];
      factsF(ctx, 580, 80, 340, items, { title: 'exhaustive search over 8191 subsets', h: 140 });
      fade(ctx, G(p, 3), () => tx(ctx, `${ex.C_2eps} ≤ ${ex.P_2eps} ≤ ${ex.C_eps}`, 750, 270, { size: 22, color: C.WHITE, bold: true }));
    }, { st: 0 });
    const ex = Pk.ex;
    s.step(`A finite set <i>K</i> of 13 random points in the unit square, with the Euclidean distance. For a finite set every covering and packing number can be found by checking all subsets.`, t => { t.mark(); });
    s.step(`A smallest <span class="c-u">ε-net</span> for ε = ${e}: ${ex.C_eps} points of <i>K</i> whose discs of radius ε cover all 13. No 7 points do.`, t => { go(t, L, 1); t.then(); t.mark(); });
    s.step(`A largest <span class="c-n">2ε-packing</span>: ${ex.P_2eps} points pairwise more than 2ε apart. No seven points of <i>K</i> are pairwise that far apart.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`A smallest <span class="c-q">2ε-net</span>: ${ex.C_2eps} points. Here ${ex.C_2eps} ≤ ${ex.P_2eps} ≤ ${ex.C_eps}, as Problem 1.7 claims; over ${Pk.cases} sets and scales the check found no exception and both inequalities tight in some cases.`, t => { go(t, L, 3); t.then(); t.mark(); });
    s.done();
  }

  // ================================================================== Scene 15: Problem 1.8
  function sceneMom() {
    const s = new Scene('#s-mom');
    const M = D.prob.p18, gm = M.one_means;
    const P = axes({ x: 70, y: 70, w: 380, h: 320, xr: [-1.2, 1.2], yr: [0, 41], xt: [-1, -0.5, 0, 0.5, 1], yt: [], xlab: 'group mean X̄_{g}', fx: v => fx(v, 1) });
    const Q = axes({ x: 560, y: 70, w: 360, h: 320, xr: [-0.4, 0.8], yr: [0, Math.max(...M.hist_mom, ...M.hist_mean) * 1.08], xt: [-0.4, 0, 0.4, 0.8], yt: [], xlab: 'estimate − µ, 100,000 samples', fx: v => fx(v, 1) });
    const order = gm.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const L = layer(s, (ctx, p) => {
      P.draw(ctx);
      seg(ctx, P.X(0), P.y, P.X(0), P.y + P.h, K.truth, { width: 2.2 });
      tx(ctx, 'µ = 0', P.X(0), P.y - 12, { size: 14, color: K.truth });
      const sorted = R(p, 0, 1);
      gm.forEach((v, i) => {
        const rk = order.findIndex(o => o[1] === i);
        const yy = lerp(i + 1, rk + 1, sorted);
        dot(ctx, P.X(clamp(v, -1.18, 1.18)), P.Y(yy), K.obs, 4.2);
        if (v > M.thr) fade(ctx, G(p, 2), () => dot(ctx, P.X(clamp(v, -1.18, 1.18)), P.Y(yy), K.err, 4.2));
      });
      fade(ctx, G(p, 1), () => {
        seg(ctx, P.X(M.one_mom), P.y, P.X(M.one_mom), P.y + P.h, K.est, { width: 2.6 });
        seg(ctx, P.X(M.one_mean), P.y, P.X(M.one_mean), P.y + P.h, K.obs, { width: 1.6, dash: [5, 4] });
        tx(ctx, `median ${fx(M.one_mom, 3)}`, P.X(Math.min(M.one_mom, M.one_mean)) - 8, P.Y(38), { size: 13.5, color: K.est, align: 'right' });
        tx(ctx, `mean ${fx(M.one_mean, 3)}`, P.X(Math.max(M.one_mom, M.one_mean)) + 8, P.Y(3), { size: 13.5, color: K.obs, align: 'left' });
      });
      fade(ctx, G(p, 2), () => {
        seg(ctx, P.X(M.thr), P.y, P.X(M.thr), P.y + P.h, K.bound, { width: 2.2, dash: [6, 4] });
        tx(ctx, 'µ + 2σ/√k', P.X(M.thr) + 6, P.Y(20), { size: 13.5, color: K.bound, align: 'left' });
      });
      fade(ctx, G(p, 3), () => {
        Q.draw(ctx);
        const E = []; for (let i = 0; i <= 50; i++) E.push(-0.4 + 0.016 * i);
        hist(ctx, Q, E, M.hist_mean, K.obs, { alpha: 0.35 });
        hist(ctx, Q, E, M.hist_mom, K.est, { alpha: 0.55 });
        seg(ctx, Q.X(M.thr), Q.y, Q.X(M.thr), Q.y + Q.h, K.bound, { width: 2.4, dash: [6, 4] });
        tx(ctx, `4σ√(2 log(1/δ)/n) = ${fx(M.thr, 3)}`, Q.X(M.thr) - 6, Q.y + 14, { size: 13.5, color: K.bound, align: 'right' });
        seg(ctx, Q.X(M.q_mom), Q.y + 180, Q.X(M.q_mom), Q.y + Q.h, K.est, { width: 2 });
        seg(ctx, Q.X(M.q_mean), Q.y + 180, Q.X(M.q_mean), Q.y + Q.h, K.obs, { width: 2, dash: [5, 4] });
        tx(ctx, '(1 − δ) quantiles', Q.X(M.q_mom) + 8, Q.y + 176, { size: 13, color: C.GREY_A, align: 'left' });
        legend(ctx, 570, 450, [['median of means µ̂', K.est, 'box'], ['empirical mean X̄', K.obs, 'box']], { lh: 22, size: 13 });
      });
    }, { st: 0 });
    s.step(`One sample of <i>n</i> = ${M.n} draws from a Student <i>t</i> law with 3 degrees of freedom, σ² = 3, cut into <span class="c-n"><i>G</i> = ${M.G}</span> groups of <i>k</i> = ${M.k}. Each <span class="c-e">dot</span> is one group's mean <i>X̄<sub>g</sub></i>, at height <i>g</i>. The largest draw in absolute value is ${fx(M.one_max, 1)}.`, t => { t.mark(); });
    s.step(`Sort the group means. Their <span class="c-q">median</span> µ̂ is ${fx(M.one_mom, 4)}, the plain mean ${fx(M.one_mean, 4)}; both are near the true <span class="c-t">µ = 0</span> here. A median ignores how far out the extreme groups are, only on which side.`, t => { go(t, L, 1, 1.4); t.then(); t.mark(); });
    s.step(`Part 1 bounds the chance that one group mean exceeds <span class="c-r">µ + 2σ/√<i>k</i> = ${fx(M.thr, 4)}</span> by 1/4, by Chebyshev. Measured: ${fx(M.p_group, 4)}. For the median to cross the line, ${M.G / 2} groups must, and ℙ(Bin(${M.G}, 1/4) ≥ ${M.G / 2}) = ${sciH(M.p_bin, 2)}.`, t => { go(t, L, 2); t.then(); t.mark(); });
    s.step(`Over ${M.reps.toLocaleString('en-US')} samples µ̂ never crosses ${fx(M.thr, 4)}, the level Part 3 guarantees with probability 1 − δ = 1 − e<sup>−5</sup>. Its (1 − δ) quantile is ${fx(M.q_mom, 4)}, the mean's ${fx(M.q_mean, 4)}: on this law the bound's constant 4 is loose and both estimators behave well. The bars cover ±0.4; ${M.reps - M.hist_mean.reduce((a, b) => a + b, 0)} of the means and ${M.reps - M.hist_mom.reduce((a, b) => a + b, 0)} of the medians fall outside.`, t => { go(t, L, 3, 1.2); t.then(); t.mark(); });
    s.done();
  }

  [sceneFig11, sceneMills, sceneMgf, sceneFig12, sceneChernoff, sceneMoments, sceneSums, sceneHoeff, sceneSubexp, sceneBern, sceneMax, scenePoly, sceneNet, scenePack, sceneMom].forEach(fnc => {
    try { fnc(); } catch (e) { console.error(fnc.name, e); }
  });
  Companion.applyOnly();
}());
