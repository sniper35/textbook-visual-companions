/* Axler, Linear Algebra Done Right 4e, ch01x1 (exercises 1A) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain teal, scalar green, map gold, subspace purple,
  // eigenvalue pink, polynomial orange, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, bad: C.RED, hi: C.YELLOW, pk: C.PINK, po: C.ORANGE };

  // Opacity of page i when a numeric prop pg crossfades between pages 0, 1, 2, ...
  const pageA = (pg, i) => clamp(1 - Math.abs(pg - i));

  // Width of rich text without drawing it.
  function measure(ctx, str, o) {
    ctx.save(); ctx.globalAlpha = 0;
    const w = drawRich(ctx, str, 0, -100, Object.assign({ size: 15, font: 'math', align: 'left' }, o));
    ctx.restore();
    return w;
  }

  // One line made of coloured pieces: parts = [[text, colour], ...]; centred on cx unless o.align = 'left'.
  function rowc(ctx, parts, cx, y, o = {}) {
    const ws = parts.map(([s, , font]) => measure(ctx, s, font ? Object.assign({}, o, { font }) : o));
    const W = ws.reduce((a, b) => a + b, 0);
    let x = o.align === 'left' ? cx : cx - W / 2;
    parts.forEach(([s, col, font], i) => { tx(ctx, s, x, y, Object.assign({}, o, { align: 'left', color: col || C.GREY_A }, font ? { font } : {})); x += ws[i]; });
    return W;
  }

  // A row of boxed terms ("chips"), centred on cx; returns the centre x of each chip.
  function chips(ctx, terms, cx, y, o = {}) {
    const size = o.size ?? 15, pad = 10, gap = o.gap ?? 12, h = o.h ?? 30;
    const ws = terms.map(([s]) => measure(ctx, s, { size }) + 2 * pad);
    const W = ws.reduce((a, b) => a + b, 0) + gap * (terms.length - 1);
    let x = cx - W / 2;
    const cs = [];
    terms.forEach(([s, col], i) => {
      ctx.save();
      ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.rect(x, y - h / 2, ws[i], h); ctx.stroke();
      ctx.globalAlpha *= 0.14; ctx.fillStyle = col; ctx.fillRect(x, y - h / 2, ws[i], h);
      ctx.restore();
      tx(ctx, s, x + ws[i] / 2, y + 1, { size, color: col });
      cs.push(x + ws[i] / 2); x += ws[i] + gap;
    });
    return cs;
  }

  function arc(ctx, cx, cy, r, a0, a1, color, o = {}) {
    // angles in maths convention (counterclockwise from +x), stage y points down
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.arc(cx, cy, r, -a0, -a1, a1 > a0); ctx.stroke(); ctx.restore();
  }

  // ---------------------------------------------------------------- Scene 1: 1A.1-1A.4 laws of + and * on C
  (function () {
    if (!document.getElementById('s-1a1-1a4-complex-ring-laws')) return;
    const s = new Scene('#s-1a1-1a4-complex-ring-laws');
    F.title(s, 'Exercises 1A.1-1A.4: every law of + and · on C reduces to laws of R');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-1.2, 4.2], yr: [-0.8, 4.2], xlab: 'Re', ylab: 'Im', ticks: { x: [1, 2, 3, 4], y: [1, 2, 3, 4] } });
    // drawn instance: alpha = 2 + i, beta = 0.5 + 1.5i, lambda = 1 - 0.5i
    const al = [2, 1], be = [0.5, 1.5], la = [1, -0.5];
    const mul = (u, v) => [u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0]];
    const ab = mul(al, be), bl = mul(be, la), abl = mul(ab, la);           // (-0.5, 3.5), (1.25, 1.25), (1.25, 3.75)
    const lA = mul(la, al), lB = mul(la, be), lS = mul(la, [2.5, 2.5]);     // (2.5, 0), (1.25, 1.25), (3.75, 1.25)
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], at = v => [P.X(v[0]), P.Y(v[1])];
      tx(ctx, 'drawn with α = 2 + i,', P.X(4.15), P.Y(-0.4), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      tx(ctx, 'β = 0.5 + 1.5i, λ = 1 - 0.5i', P.X(4.15), P.Y(-0.64), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
      // the three numbers
      fade(ctx, 1 - 0.55 * p.dim, () => {
        vec(ctx, ...O, ...at(al), K.v); tx(ctx, 'α = a + bi', P.X(2) + 8, P.Y(1) - 4, { color: K.v, size: 15, align: 'left' });
        vec(ctx, ...O, ...at(be), K.w); tx(ctx, 'β = c + di', P.X(0.5) + 8, P.Y(1.5) - 6, { color: K.w, size: 15, align: 'left' });
        vec(ctx, ...O, ...at(la), K.s); tx(ctx, 'λ = e + fi', P.X(1), P.Y(-0.5) + 16, { color: K.s, size: 15 });
      });
      // 1A.1-1A.2: the parallelogram alpha + beta = beta + alpha
      fade(ctx, p.add, () => {
        vec(ctx, ...at(al), P.X(2.5), P.Y(2.5), K.w, { dash: [5, 4], width: 2 });
        vec(ctx, ...at(be), P.X(2.5), P.Y(2.5), K.v, { dash: [5, 4], width: 2 });
        vec(ctx, ...O, P.X(2.5), P.Y(2.5), K.hi, { u: p.addU });
        tx(ctx, 'α + β = β + α', P.X(2.5) + 8, P.Y(2.5) - 10, { color: K.hi, size: 15, align: 'left' });
        tx(ctx, '= (a + c) + (b + d)i', P.X(2.5) + 8, P.Y(2.5) + 10, { color: K.hi, size: 14, align: 'left' });
      });
      // 1A.3: (alpha beta) lambda and alpha (beta lambda) land on the same point
      fade(ctx, p.mul, () => {
        vec(ctx, ...O, ...at(ab), K.T, { width: 2.4 }); tx(ctx, 'αβ', P.X(ab[0]) - 8, P.Y(ab[1]) + 2, { color: K.T, size: 15, align: 'right' });
        vec(ctx, ...O, ...at(bl), K.T, { width: 2.4, dash: [6, 4] }); tx(ctx, 'βλ', P.X(bl[0]) + 10, P.Y(bl[1]) + 4, { color: K.T, size: 15, align: 'left' });
        dot(ctx, ...at(abl), K.hi, 6);
        tx(ctx, '(αβ)λ = α(βλ)', P.X(abl[0]) + 10, P.Y(abl[1]) - 12, { color: K.hi, size: 15, align: 'left' });
        tx(ctx, '= 1.25 + 3.75i', P.X(abl[0]) + 10, P.Y(abl[1]) + 8, { color: K.hi, size: 14, align: 'left' });
        fade(ctx, p.re, () => {
          seg(ctx, ...at(abl), P.X(abl[0]), P.Y(0), K.pk, { dash: [4, 4], width: 2 });
          dot(ctx, P.X(abl[0]), P.Y(0), K.pk, 5);
          tx(ctx, 'Re', P.X(abl[0]) + 6, P.Y(0) - 12, { color: K.pk, size: 15, font: 'sans', align: 'left' });
        });
        fade(ctx, p.im, () => {
          seg(ctx, ...at(abl), P.X(0), P.Y(abl[1]), K.pk, { dash: [4, 4], width: 2 });
          dot(ctx, P.X(0), P.Y(abl[1]), K.pk, 5);
          tx(ctx, 'Im', P.X(0.6), P.Y(abl[1]) - 12, { color: K.pk, size: 15, font: 'sans' });
        });
      });
      // 1A.4: multiplying by lambda carries the parallelogram to a parallelogram
      fade(ctx, p.dist, () => {
        seg(ctx, ...O, P.X(2.5), P.Y(2.5), K.hi, { dash: [3, 5], width: 1.5 });
        tx(ctx, 'α + β', P.X(2.5) + 6, P.Y(2.5) - 8, { color: K.hi, size: 14, align: 'left' });
        vec(ctx, ...O, ...at(lA), K.T, { u: p.distU }); tx(ctx, 'λα', P.X(lA[0]) - 10, P.Y(lA[1]) - 14, { color: K.T, size: 15, align: 'right' });
        vec(ctx, ...O, ...at(lB), K.T, { u: p.distU }); tx(ctx, 'λβ', P.X(lB[0]) - 8, P.Y(lB[1]) - 4, { color: K.T, size: 15, align: 'right' });
        vec(ctx, ...at(lA), ...at(lS), K.T, { dash: [5, 4], width: 2, u: p.distU });
        vec(ctx, ...at(lB), ...at(lS), K.T, { dash: [5, 4], width: 2, u: p.distU });
        vec(ctx, ...O, ...at(lS), K.hi, { u: p.distU });
        fade(ctx, (p.distU - 0.7) * 3.3, () => {
          tx(ctx, 'λ(α + β) = λα + λβ', P.X(lS[0]) - 6, P.Y(lS[1]) - 18, { color: K.hi, size: 15, align: 'center' });
        });
      });
      // right panel: the algebra, one page per law
      const x0 = 490, cx = 710;
      panel(ctx, x0, 56, 440, 410, { title: 'Expand with Definition 1.1, then use R', color: K.T });
      rowc(ctx, [['α = a + bi', K.v], [',   ', C.GREY_B], ['β = c + di', K.w], [',   ', C.GREY_B], ['λ = e + fi', K.s]], cx, 102, { size: 15 });
      tx(ctx, 'with a, b, c, d, e, f in R', cx, 126, { size: 13.5, font: 'sans', color: C.GREY_B });
      tx(ctx, '(a + bi)(c + di) = (ac - bd) + (ad + bc)i', cx, 154, { size: 15, color: C.GREY_A });
      seg(ctx, x0 + 30, 176, x0 + 410, 176, C.GREY_D, { width: 1 });
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, 'The same four moves prove every law:', cx, 206, { size: 14, font: 'sans', color: K.hi });
        ['1. write each side as x + yi', '2. expand each side with Definition 1.1', '3. compare real parts, then imaginary parts',
          '4. each comparison is a law of R (1.3)'].forEach((l, i) => tx(ctx, l, x0 + 60, 244 + i * 34, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' }));
        tx(ctx, 'i² = -1 is used only through Definition 1.1', cx, 400, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        tx(ctx, '1A.1: compare the two parts of α + β and β + α', cx, 204, { size: 13.5, font: 'sans', color: C.GREY_B });
        rowc(ctx, [['Re:  ', C.GREY_B], ['a', K.v], [' + ', C.GREY_A], ['c', K.w], ['  =  ', K.hi], ['c', K.w], [' + ', C.GREY_A], ['a', K.v]], cx, 236, { size: 16 });
        rowc(ctx, [['Im:  ', C.GREY_B], ['b', K.v], [' + ', C.GREY_A], ['d', K.w], ['  =  ', K.hi], ['d', K.w], [' + ', C.GREY_A], ['b', K.v]], cx, 266, { size: 16 });
        tx(ctx, 'commutativity of + in R, part by part', cx, 296, { size: 13.5, font: 'sans', color: K.hi });
        seg(ctx, x0 + 60, 318, x0 + 380, 318, C.GREY_D, { width: 1 });
        tx(ctx, '1A.2: (α + β) + λ and α + (β + λ)', cx, 342, { size: 13.5, font: 'sans', color: C.GREY_B });
        rowc(ctx, [['((a + c) + e)', C.GREY_A], [' + ', C.GREY_B], ['((b + d) + f)i', C.GREY_A]], cx, 372, { size: 15 });
        rowc(ctx, [['= ', K.hi], ['(a + (c + e))', C.GREY_A], [' + ', C.GREY_B], ['(b + (d + f))i', C.GREY_A]], cx, 402, { size: 15 });
        tx(ctx, 'associativity of + in R, part by part', cx, 432, { size: 13.5, font: 'sans', color: K.hi });
      });
      const T4 = { ace: K.v, bde: K.w, adf: K.T, bcf: K.pk, acf: K.v, bdf: K.w, ade: K.T, bce: K.pk };
      const match = (top, bot, yt, yb) => {
        const ct = chips(ctx, top.map(s => [s, T4[s.replace('-', '')]]), cx, yt);
        const cb = chips(ctx, bot.map(s => [s, T4[s.replace('-', '')]]), cx, yb);
        top.forEach((sT, i) => { const j = bot.indexOf(sT); seg(ctx, ct[i], yt + 16, cb[j], yb - 16, T4[sT.replace('-', '')], { width: 1.4, dash: [3, 3] }); });
      };
      fade(ctx, pageA(p.pg, 2), () => {
        tx(ctx, '1A.3, real parts', cx, 202, { size: 14, font: 'sans', color: K.pk });
        tx(ctx, 'Re (αβ)λ = (ac - bd)e - (ad + bc)f', cx, 230, { size: 15, color: C.GREY_A });
        match(['ace', '-bde', '-adf', '-bcf'], ['ace', '-adf', '-bcf', '-bde'], 266, 346);
        tx(ctx, 'Re α(βλ) = a(ce - df) - b(cf + de)', cx, 384, { size: 15, color: C.GREY_A });
        tx(ctx, 'the same four real terms, only reordered', cx, 422, { size: 13.5, font: 'sans', color: K.hi });
      });
      fade(ctx, pageA(p.pg, 3), () => {
        tx(ctx, '1A.3, imaginary parts', cx, 202, { size: 14, font: 'sans', color: K.pk });
        tx(ctx, 'Im (αβ)λ = (ac - bd)f + (ad + bc)e', cx, 230, { size: 15, color: C.GREY_A });
        match(['acf', '-bdf', 'ade', 'bce'], ['acf', 'ade', 'bce', '-bdf'], 266, 346);
        tx(ctx, 'Im α(βλ) = a(cf + de) + b(ce - df)', cx, 384, { size: 15, color: C.GREY_A });
        tx(ctx, 'both parts agree, so (αβ)λ = α(βλ)', cx, 422, { size: 13.5, font: 'sans', color: K.hi });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        tx(ctx, 'λ(α + β) = (e + fi)((a + c) + (b + d)i)', cx, 204, { size: 15, color: C.GREY_A });
        rowc(ctx, [['Re:  e(a + c) - f(b + d) = ', C.GREY_A], ['(ea - fb)', K.v], [' + ', C.GREY_A], ['(ec - fd)', K.w]], cx, 242, { size: 15 });
        rowc(ctx, [['Im:  e(b + d) + f(a + c) = ', C.GREY_A], ['(eb + fa)', K.v], [' + ', C.GREY_A], ['(ed + fc)', K.w]], cx, 274, { size: 15 });
        seg(ctx, x0 + 60, 298, x0 + 380, 298, C.GREY_D, { width: 1 });
        rowc(ctx, [['(ea - fb) + (eb + fa)i', K.v], [' = λα', K.T]], cx, 326, { size: 15 });
        rowc(ctx, [['(ec - fd) + (ed + fc)i', K.w], [' = λβ', K.T]], cx, 358, { size: 15 });
        rowc(ctx, [['so  ', K.hi, 'sans'], ['λ(α + β) = λα + λβ', K.hi]], cx, 400, { size: 16 });
        tx(ctx, 'real distributivity in each part', cx, 430, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
    }, { pg: 0, dim: 0, add: 0, addU: 0, mul: 0, re: 0, im: 0, dist: 0, distU: 0 });
    const n = F.note(s, 'Never assume i^{2} = −1 informally; expand strictly via Definition 1.1.');
    s.step('Proof template: write α = a + bi, β = c + di, λ = e + fi with a, …, f ∈ R', t => {
      F.say(t, n, 'Never assume i^{2} = −1 informally; expand strictly via Definition 1.1.');
    });
    s.step('1A.1 Commutativity of +: (a + c) + (b + d)i = (c + a) + (d + b)i by commutativity in R', t => {
      F.say(t, n, '1A.2 Associativity of +: ((a+c)+e) + ((b+d)+f)i = (a+(c+e)) + (b+(d+f))i.');
      t.to(L, { pg: 1, add: 1 }, { dur: 0.8 });
      t.then();
      t.to(L, { addU: 1 }, { dur: 1.0 });
    });
    s.step('1A.3 Associativity of *: ((ac − bd) + (ad + bc)i)(e + fi) has real part ace − bde − adf − bcf', t => {
      t.to(L, { pg: 2, add: 0, dim: 1, mul: 1, re: 1 }, { dur: 0.9 });
      F.say(t, n, 'And (a + bi)((ce − df) + (cf + de)i) expands to the exact same 4 real terms.');
    });
    s.step('1A.3 Imaginary parts: (ac − bd)f + (ad + bc)e = acf − bdf + ade + bce = a(cf + de) + b(ce − df)', t => {
      t.to(L, { pg: 3, re: 0.35, im: 1 }, { dur: 0.9 });
      F.say(t, n, 'Real distributivity & associativity confirm (α · β) · λ = α · (β · λ).');
    });
    s.step('1A.4 Distributivity: (e + fi)((a + c) + (b + d)i) splits cleanly via e(a+c) − f(b+d)', t => {
      F.say(t, n, 'Matching (ea − fb + ec − fd) + (eb + fa + ed + fc)i = λ·α + λ·β completes 1A.4.');
      t.to(L, { pg: 4, mul: 0, re: 0, im: 0, dim: 0.4, dist: 1 }, { dur: 0.8 });
      t.then();
      t.to(L, { distU: 1 }, { dur: 1.0 });
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 1A.5-1A.6 inverses
  (function () {
    if (!document.getElementById('s-1a5-1a6-complex-inverses')) return;
    const s = new Scene('#s-1a5-1a6-complex-inverses');
    F.title(s, 'Exercises 1A.5-1A.6: additive and multiplicative inverses in C exist and are unique');
    const P = plane({ x: 30, y: 56, w: 440, h: 410, xr: [-2.6, 2.6], yr: [-2.4, 2.4], xlab: 'Re', ylab: 'Im', ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] } });
    const L = F.layer(s, (ctx, p) => {
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      tx(ctx, 'drawn with α = 2 + i', P.X(-2.5), P.Y(2.25), { size: 13, font: 'sans', color: C.GREY_C, align: 'left' });
      // 1A.6: the circle a^2 + b^2 = 5 through alpha; only 0 has a^2 + b^2 = 0
      fade(ctx, p.mod, () => {
        ctx.save(); ctx.strokeStyle = K.s; ctx.lineWidth = 1.8; ctx.setLineDash([6, 5]);
        ctx.beginPath(); ctx.arc(...O, Math.sqrt(5) * P.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        seg(ctx, ...O, P.X(2), P.Y(0), K.s, { width: 3 }); seg(ctx, P.X(2), P.Y(0), P.X(2), P.Y(1), K.s, { width: 3 });
        fade(ctx, (p.mod - 0.5) * 2, () => {
          tx(ctx, 'a = 2', P.X(1.4), P.Y(0) + 15, { size: 14, color: K.s });
          tx(ctx, 'b = 1', P.X(2) + 8, P.Y(0.5), { size: 14, color: K.s, align: 'left' });
        });
        tx(ctx, 'a² + b² = 5 > 0', P.X(-1.0), P.Y(1.3), { size: 15, color: K.s });
        dot(ctx, ...O, K.bad, 7, { hollow: true });
        tx(ctx, 'a² + b² = 0 only at 0', P.X(-0.15), P.Y(-0.32), { size: 13.5, font: 'sans', color: K.bad, align: 'right' });
      });
      // alpha
      vec(ctx, ...O, P.X(2), P.Y(1), K.v); tx(ctx, 'α = a + bi', P.X(2) + 6, P.Y(1) - 14, { size: 15, color: K.v });
      // 1A.5: beta = -alpha, and alpha + beta = 0 tip to tail
      fade(ctx, p.add, () => {
        vec(ctx, ...O, P.X(-2), P.Y(-1), K.w);
        tx(ctx, 'β = -a - bi', P.X(-2), P.Y(-1) + 18, { size: 15, color: K.w });
        F.bow(ctx, P.X(2), P.Y(1) - 4, P.X(0.06), P.Y(0) - 8, K.w, { bend: 34, dash: [5, 4], width: 2, u: p.addU });
        tx(ctx, 'then add β', P.X(0.75), P.Y(1.15), { size: 13.5, font: 'sans', color: K.w });
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, 'α + β = 0', P.X(-0.1), P.Y(0.3), { size: 15, color: K.hi, align: 'right' });
      });
      // 1A.6: 1/alpha = (2 - i)/5 and alpha * (1/alpha) = 1
      fade(ctx, p.inv, () => {
        seg(ctx, P.X(2), P.Y(1), P.X(2), P.Y(-1), C.GREY_C, { dash: [3, 4], width: 1.3 });
        vec(ctx, ...O, P.X(2), P.Y(-1), C.GREY_B, { width: 1.8, head: 8, dash: [5, 4] });
        tx(ctx, 'a - bi', P.X(2) + 8, P.Y(-1) + 4, { size: 14, color: C.GREY_B, align: 'left' });
        vec(ctx, ...O, P.X(0.4), P.Y(-0.2), K.T, { width: 3.2, head: 9, u: p.invU });
        dot(ctx, P.X(0.4), P.Y(-0.2), K.T, 4.5);
        tx(ctx, 'β = (a - bi)/(a² + b²)', P.X(0.85), P.Y(-1.4), { size: 15, color: K.T });
        tx(ctx, '= 2/5 - (1/5)i', P.X(0.85), P.Y(-1.7), { size: 14, color: K.T });
        fade(ctx, (p.invU - 0.6) * 2.5, () => {
          dot(ctx, P.X(1), P.Y(0), K.hi, 6);
          tx(ctx, 'αβ = 1', P.X(1.05), P.Y(0.28), { size: 15, color: K.hi, align: 'left' });
        });
      });
      // a second candidate beta' lands on beta
      fade(ctx, p.uni, () => {
        ctx.save(); ctx.strokeStyle = K.pk; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(P.X(0.4), P.Y(-0.2), 12, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
        tx(ctx, "β' = β", P.X(0.4) - 4, P.Y(-0.2) + 26, { size: 15, color: K.pk, align: 'right' });
      });
      // the solution (c, d) of the 2 x 2 system
      fade(ctx, p.sys, () => {
        seg(ctx, P.X(0.4), P.Y(-0.2), P.X(0.4), P.Y(0), K.pk, { dash: [3, 3], width: 1.6 });
        seg(ctx, P.X(0.4), P.Y(-0.2), P.X(0), P.Y(-0.2), K.pk, { dash: [3, 3], width: 1.6 });
        tx(ctx, '(c, d) = (2/5, -1/5)', P.X(-0.15), P.Y(-1.35), { size: 15, color: K.pk, align: 'right' });
      });
      // right panel
      const x0 = 490, cx = 710;
      panel(ctx, x0, 56, 440, 410, { title: 'α = a + bi with a, b in R', color: K.v });
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, '1A.5 existence', cx, 104, { size: 14, font: 'sans', color: K.w, bold: true });
        rowc(ctx, [['(a + bi)', K.v], [' + ', C.GREY_A], ['((-a) + (-b)i)', K.w]], cx, 136, { size: 15 });
        tx(ctx, '= (a - a) + (b - b)i = 0 + 0i = 0', cx, 166, { size: 15, color: K.hi });
        seg(ctx, x0 + 60, 192, x0 + 380, 192, C.GREY_D, { width: 1 });
        tx(ctx, "1A.5 uniqueness: suppose α + β' = 0", cx, 220, { size: 14, font: 'sans', color: K.pk, bold: true });
        const ch = [["β'", "= β' + 0"], ['', "= β' + (α + β)"], ['', "= (β' + α) + β"], ['', '= 0 + β = β']];
        ch.forEach(([l, r], i) => { tx(ctx, l, x0 + 150, 256 + i * 34, { size: 16, color: K.pk, align: 'right' }); tx(ctx, r, x0 + 160, 256 + i * 34, { size: 16, color: C.GREY_A, align: 'left' }); });
        tx(ctx, 'uses only associativity and identity (1.3)', cx, 404, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        tx(ctx, '1A.6: why α ≠ 0 lets us divide', cx, 104, { size: 14, font: 'sans', color: K.s, bold: true });
        rowc(ctx, [['in R:  ', C.GREY_A, 'sans'], ['a² ≥ 0', C.GREY_A], ['  and  ', C.GREY_A, 'sans'], ['b² ≥ 0', C.GREY_A]], cx, 144, { size: 16 });
        rowc(ctx, [['α ≠ 0', C.GREY_A], ['  means  ', C.GREY_A, 'sans'], ['a ≠ 0', C.GREY_A], ['  or  ', C.GREY_A, 'sans'], ['b ≠ 0', C.GREY_A]], cx, 180, { size: 16 });
        rowc(ctx, [['so  ', K.s, 'sans'], ['a² + b² > 0', K.s]], cx, 216, { size: 17 });
        tx(ctx, 'and 1/(a² + b²) is a real number', cx, 250, { size: 14, font: 'sans', color: C.GREY_A });
        seg(ctx, x0 + 60, 276, x0 + 380, 276, C.GREY_D, { width: 1 });
        rowc(ctx, [['example:  ', K.s, 'sans'], ['2² + 1² = 5', K.s]], cx, 306, { size: 15 });
        tx(ctx, 'a² + b² is the squared distance from α to 0,', cx, 344, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'zero only at α = 0', cx, 366, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, pageA(p.pg, 2), () => {
        tx(ctx, '1A.6 candidate reciprocal', cx, 104, { size: 14, font: 'sans', color: K.T, bold: true });
        tx(ctx, 'β = a/(a² + b²) + (-b/(a² + b²))i', cx, 140, { size: 16, color: K.T });
        rowc(ctx, [['example:  ', K.T, 'sans'], ['β = 2/5 - (1/5)i', K.T]], cx, 172, { size: 15 });
        seg(ctx, x0 + 60, 196, x0 + 380, 196, C.GREY_D, { width: 1 });
        tx(ctx, 'Re(αβ) = (a·a - b·(-b))/(a² + b²)', cx, 228, { size: 15, color: C.GREY_A });
        tx(ctx, '= (a² + b²)/(a² + b²) = 1', cx, 256, { size: 15, color: K.hi });
        tx(ctx, 'Im(αβ) = (a·(-b) + b·a)/(a² + b²)', cx, 296, { size: 15, color: C.GREY_A });
        tx(ctx, '= (-ab + ba)/(a² + b²) = 0', cx, 324, { size: 15, color: K.hi });
        rowc(ctx, [['so  ', K.hi, 'sans'], ['αβ = 1 + 0i = 1', K.hi]], cx, 366, { size: 16 });
        rowc(ctx, [['check:  ', C.GREY_B, 'sans'], ['(2 + i)(2 - i)/5 = (4 + 1)/5 = 1', C.GREY_B]], cx, 404, { size: 14 });
      });
      fade(ctx, pageA(p.pg, 3), () => {
        tx(ctx, '1A.6 uniqueness', cx, 104, { size: 14, font: 'sans', color: K.pk, bold: true });
        rowc(ctx, [['suppose  ', C.GREY_B, 'sans'], ['αβ = 1', K.T], ['  and  ', C.GREY_B, 'sans'], ["αβ' = 1", K.pk]], cx, 140, { size: 16 });
        const ch = [["β'", "= β' · 1", ''], ['', "= β'(αβ)", 'αβ = 1'], ['', "= (β'α)β", 'associativity'], ['', '= 1 · β = β', "β'α = 1"]];
        ch.forEach(([l, r, why], i) => {
          const y = 190 + i * 40;
          tx(ctx, l, x0 + 110, y, { size: 17, color: K.pk, align: 'right' });
          tx(ctx, r, x0 + 122, y, { size: 17, color: C.GREY_A, align: 'left' });
          if (why) tx(ctx, why, x0 + 400, y, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        });
        tx(ctx, 'commutativity of · in C gives β\'α = αβ\' = 1', cx, 372, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'two reciprocals of α must coincide', cx, 404, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        tx(ctx, 'Same answer as a 2 x 2 real system', cx, 104, { size: 14, font: 'sans', color: K.pk, bold: true });
        rowc(ctx, [['(a + bi)(c + di) = 1', C.GREY_A], ['  means', C.GREY_A, 'sans']], cx, 136, { size: 15 });
        tx(ctx, 'ac - bd = 1,   bc + ad = 0', cx, 164, { size: 15, color: C.GREY_A });
        const M = (y, cells, rhs) => {
          F.matrix(ctx, x0 + 100, y, cells, { cw: 46, ch: 30, size: 16, color: () => K.v });
          F.matrix(ctx, x0 + 210, y, [['c'], ['d']], { cw: 36, ch: 30, size: 16, color: () => K.pk });
          tx(ctx, '=', x0 + 268, y + 30, { size: 18, color: C.GREY_A });
          F.matrix(ctx, x0 + 290, y, rhs, { cw: 36, ch: 30, size: 16, color: () => K.hi });
        };
        M(186, [['a', '-b'], ['b', 'a']], [['1'], ['0']]);
        tx(ctx, 'det = a² + b² > 0: exactly one solution', cx, 264, { size: 14, font: 'sans', color: K.s });
        M(290, [['2', '-1'], ['1', '2']], [['1'], ['0']]);
        rowc(ctx, [['det = 5, so  ', K.pk, 'sans'], ['(c, d) = (2/5, -1/5)', K.pk]], cx, 368, { size: 15 });
        rowc(ctx, [['in general  ', C.GREY_B, 'sans'], ['(c, d) = (a/(a² + b²), -b/(a² + b²))', C.GREY_B]], cx, 404, { size: 14 });
      });
    }, { pg: 0, add: 1, addU: 1, mod: 0, inv: 0, invU: 0, uni: 0, sys: 0 });
    const n = F.note(s, "1A.5 Uniqueness: if α + β′ = 0, then β′ = β′ + (α + β) = (β′ + α) + β = β.");
    s.step('1A.5 Existence: for α = a + bi, set β = (−a) + (−b)i → (a − a) + (b − b)i = 0 + 0i = 0', t => {
      t.set(L, { addU: 0 }); t.to(L, { addU: 1 }, { dur: 1.0 });
      F.say(t, n, "1A.5 Uniqueness: if α + β′ = 0, then β′ = β′ + (α + β) = (β′ + α) + β = β.");
    });
    s.step('1A.6 Why α ≠ 0 guarantees division: in R, squares satisfy a<sup>2</sup> ≥ 0 and b<sup>2</sup> ≥ 0', t => {
      t.to(L, { pg: 1, add: 0, mod: 1 }, { dur: 0.9 });
      F.say(t, n, 'Since a and b are not both 0, a^{2} + b^{2} > 0 strictly, so 1/(a^{2} + b^{2}) is a well-defined real number.');
    });
    s.step('1A.6 Candidate reciprocal: β = [a / (a<sup>2</sup> + b<sup>2</sup>)] + [−b / (a<sup>2</sup> + b<sup>2</sup>)] i', t => {
      F.say(t, n, 'Real part of α·β is (a^{2} + b^{2})/(a^{2} + b^{2}) = 1; imaginary part is (−ab + ba)/(a^{2} + b^{2}) = 0.');
      t.to(L, { pg: 2, mod: 0.25, inv: 1 }, { dur: 0.8 });
      t.then();
      t.to(L, { invU: 1 }, { dur: 1.0 });
    });
    s.step("1A.6 Algebraic uniqueness proof (using 1.3): suppose α·β = 1 and α·β′ = 1", t => {
      t.to(L, { pg: 3, uni: 1 }, { dur: 0.8 });
      F.say(t, n, "Then β′ = β′ · 1 = β′ · (α · β) = (β′ · α) · β = 1 · β = β.");
    });
    s.step('Alternative linear-system check: ac − bd = 1, bc + ad = 0 has determinant a<sup>2</sup> + b<sup>2</sup> &gt; 0', t => {
      t.to(L, { pg: 4, uni: 0, sys: 1 }, { dur: 0.8 });
      F.say(t, n, 'Yielding the unique real pair (c, d) = (a/(a^{2}+b^{2}), −b/(a^{2}+b^{2})).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 1A.7-1A.8 roots
  (function () {
    if (!document.getElementById('s-1a7-1a8-complex-roots')) return;
    const s = new Scene('#s-1a7-1a8-complex-roots');
    F.title(s, 'Exercises 1A.7-1A.8: a cube root of 1, and the two square roots of i');
    const r3 = Math.sqrt(3) / 2, r2 = Math.SQRT1_2;
    const P = plane({ x: 30, y: 56, w: 440, h: 320, xr: [-1.5, 1.5], yr: [-1.3, 1.3], xlab: 'Re', ylab: 'Im', ticks: { x: [-1, 1], y: [-1, 1] } });
    const Q = plane({ x: 490, y: 56, w: 440, h: 320, xr: [-1.6, 1.6], yr: [-1.3, 1.3], xlab: 'c', ylab: 'd', ticks: { x: [-1, 1], y: [-1, 1] } });
    const L = F.layer(s, (ctx, p) => {
      const ring = (Pl, col, a) => fade(ctx, a, () => { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.arc(Pl.X(0), Pl.Y(0), Pl.k, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); });
      // ---- left: 1A.7
      fade(ctx, 0.55 + 0.45 * p.L, () => {
        P.draw(ctx); ring(P, C.GREY_D, 1);
        const O = [P.X(0), P.Y(0)];
        dot(ctx, P.X(1), P.Y(0), C.GREY_A, 4);
        vec(ctx, ...O, P.X(-0.5), P.Y(r3), K.pk); tx(ctx, 'ω', P.X(-0.5) - 10, P.Y(r3) - 8, { size: 18, color: K.pk });
        arc(ctx, ...O, 22, 0, 2 * Math.PI / 3, K.pk); tx(ctx, '120°', P.X(0) + 18, P.Y(0) - 46, { size: 13.5, font: 'sans', color: K.pk, align: 'left' });
        fade(ctx, p.sq, () => {
          vec(ctx, ...O, P.X(-0.5), P.Y(-r3), K.T, { u: p.sqU }); tx(ctx, 'ω²', P.X(-0.5) - 12, P.Y(-r3) + 12, { size: 18, color: K.T });
          arc(ctx, ...O, 34, 0, 4 * Math.PI / 3 * p.sqU, K.T, { dash: [4, 3] });
          tx(ctx, '240°', P.X(0) - 40, P.Y(0) + 14, { size: 13.5, font: 'sans', color: K.T, align: 'right' });
        });
        fade(ctx, p.cu, () => {
          arc(ctx, ...O, 48, 0, 2 * Math.PI * p.cuU, K.hi, { dash: [4, 3] });
          vec(ctx, ...O, P.X(1), P.Y(0), K.hi, { u: p.cuU });
          tx(ctx, 'ω³ = 1', P.X(1) + 6, P.Y(0) - 16, { size: 17, color: K.hi });
          tx(ctx, '360°', P.X(0) + 52, P.Y(0) + 34, { size: 13.5, font: 'sans', color: K.hi, align: 'left' });
        });
        // text under the plane
        tx(ctx, 'ω = -1/2 + (√3/2)i,  |ω| = 1', 250, 396, { size: 15, color: K.pk });
        fade(ctx, p.sq, () => tx(ctx, 'ω² = (1/4 - 3/4) + 2(-1/2)(√3/2)i = -1/2 - (√3/2)i', 250, 424, { size: 14, color: K.T }));
        fade(ctx, p.cu, () => tx(ctx, 'ω²ω = (-1/2)² - ((√3/2)i)² = 1/4 + 3/4 = 1', 250, 452, { size: 14, color: K.hi }));
      });
      // ---- right: 1A.8 in the (c, d) plane, z = c + di
      fade(ctx, 0.55 + 0.45 * p.R, () => {
        Q.draw(ctx); ring(Q, C.GREY_D, 1);
        const O = [Q.X(0), Q.Y(0)];
        dot(ctx, Q.X(0), Q.Y(1), K.hi, 6); tx(ctx, 'target i', Q.X(0) - 10, Q.Y(1) - 14, { size: 15, color: K.hi, align: 'right' });
        fade(ctx, p.cond, () => {
          // c^2 = d^2: the lines d = c and d = -c
          seg(ctx, Q.X(-1.3), Q.Y(-1.3), Q.X(1.3), Q.Y(1.3), K.U, { width: 2.2 });
          fade(ctx, 1 - 0.75 * p.sign, () => seg(ctx, Q.X(-1.3), Q.Y(1.3), Q.X(1.3), Q.Y(-1.3), p.sign > 0.5 ? K.bad : K.U, { width: 2.2, dash: p.sign > 0.5 ? [6, 5] : [] }));
          tx(ctx, 'c² = d²', Q.X(1.3) + 4, Q.Y(1.3) + 2, { size: 15, color: K.U, align: 'left' });
          // 2cd = 1: the hyperbola d = 1/(2c)
          ctx.save(); ctx.strokeStyle = K.po; ctx.lineWidth = 2.4;
          for (const sg of [1, -1]) {
            ctx.beginPath();
            for (let i = 0; i <= 60; i++) { const c = sg * (0.385 + (1.6 - 0.385) * i / 60); const d = 1 / (2 * c); i ? ctx.lineTo(Q.X(c), Q.Y(d)) : ctx.moveTo(Q.X(c), Q.Y(d)); }
            ctx.stroke();
          }
          ctx.restore();
          tx(ctx, '2cd = 1', Q.X(1.14), Q.Y(0.24), { size: 15, color: K.po });
        });
        fade(ctx, p.sign, () => {
          tx(ctx, 'c = -d gives', Q.X(-1.05), Q.Y(0.34), { size: 13.5, font: 'sans', color: K.bad });
          tx(ctx, '2cd = -2c² < 0', Q.X(-1.05), Q.Y(0.15), { size: 13.5, font: 'sans', color: K.bad });
          for (const sg of [1, -1]) { dot(ctx, Q.X(sg * r2), Q.Y(sg * r2), K.hi, 6); }
          tx(ctx, '(√2/2, √2/2)', Q.X(r2) + 14, Q.Y(r2) + 1, { size: 14, color: K.hi, align: 'left' });
          tx(ctx, '(-√2/2, -√2/2)', Q.X(-r2) - 14, Q.Y(-r2) + 1, { size: 14, color: K.hi, align: 'right' });
        });
        fade(ctx, p.root, () => {
          vec(ctx, ...O, Q.X(r2), Q.Y(r2), K.v, { u: p.rootU });
          vec(ctx, ...O, Q.X(-r2), Q.Y(-r2), K.v, { u: p.rootU });
          arc(ctx, ...O, 26, 0, Math.PI / 4, K.v); tx(ctx, '45°', Q.X(0) + 32, Q.Y(0) - 8, { size: 13.5, font: 'sans', color: K.v, align: 'left' });
          arc(ctx, ...O, 40, 0, Math.PI / 2 * p.rootU, K.hi, { dash: [4, 3] });
          tx(ctx, '90°', Q.X(0) - 12, Q.Y(0) - 50, { size: 13.5, font: 'sans', color: K.hi, align: 'right' });
        });
        tx(ctx, 'z = c + di,  z² = (c² - d²) + (2cd)i', 710, 396, { size: 15, color: C.GREY_A });
        fade(ctx, p.cond, () => rowc(ctx, [['z² = i', K.U], ['  means  ', K.U, 'sans'], ['c² - d² = 0', K.U], ['  and  ', K.U, 'sans'], ['2cd = 1', K.U]], 710, 424, { size: 14 }));
        fade(ctx, p.root, () => rowc(ctx, [['(±(1 + i)/√2)² = (1 + 2i + i²)/2 = 2i/2 = i', K.v]], 710, 452, { size: 14 }));
      });
    }, { L: 1, R: 0, sq: 0, sqU: 0, cu: 0, cuU: 0, cond: 0, sign: 0, root: 0, rootU: 0 });
    const n = F.note(s, 'ω^{2} = (1/4 − 3/4) + (−√(3)/4 − √(3)/4) i = −1/2 − (√(3)/2) i.');
    s.step('1A.7 Step 1: square ω = −1/2 + (√(3)/2) i via Definition 1.1', t => {
      t.set(L, { sq: 1 }); t.to(L, { sqU: 1 }, { dur: 1.0 });
      F.say(t, n, 'ω^{2} = (1/4 − 3/4) + (−√(3)/4 − √(3)/4) i = −1/2 − (√(3)/2) i.');
    });
    s.step('1A.7 Step 2: multiply ω<sup>2</sup> by ω using difference of squares (−1/2)<sup>2</sup> − ((√(3)/2) i)<sup>2</sup>', t => {
      t.set(L, { cu: 1 }); t.to(L, { cuU: 1 }, { dur: 1.2 });
      F.say(t, n, 'ω^{3} = 1/4 − (3/4)(−1) + (√(3)/4 − √(3)/4) i = 4/4 + 0i = 1.');
    });
    s.step('1A.8 Setup: seek c, d ∈ R such that (c + di)<sup>2</sup> = (c<sup>2</sup> − d<sup>2</sup>) + (2cd)i = 0 + 1i', t => {
      t.to(L, { L: 0, R: 1, cond: 1 }, { dur: 0.9 });
      F.say(t, n, 'Equating real and imaginary parts gives c^{2} = d^{2} and 2cd = 1.');
    });
    s.step('1A.8 Sign deduction: 2cd = 1 &gt; 0 forces c and d to share the same nonzero sign → c = d', t => {
      t.to(L, { sign: 1 }, { dur: 0.9 });
      F.say(t, n, 'Substitute d = c into 2c^{2} = 1 → c^{2} = 1/2 → c = ± 1/√(2) = ± √(2)/2, with d = c.');
    });
    s.step('1A.8 Both roots verified: [±(1 + i)/√(2)]<sup>2</sup> = (1 + 2i + i<sup>2</sup>) / 2 = 2i / 2 = i', t => {
      t.set(L, { root: 1 }); t.to(L, { rootU: 1 }, { dur: 1.0 });
      F.say(t, n, 'Geometrically on the unit circle: angles π/4 and 5·π/4 double to π/2 (i).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 1A.9-1A.10 equations in F^n
  (function () {
    if (!document.getElementById('s-1a9-1a10-fn-equations')) return;
    const s = new Scene('#s-1a9-1a10-fn-equations');
    F.title(s, 'Exercises 1A.9-1A.10: solve slot by slot in R^{4}; one bad slot in C^{3} rules out every λ');
    const u = [4, -3, 1, 7], v = [5, 9, -6, 8], xs = ['1/2', '6', '-7/2', '1/2'], xv = [0.5, 6, -3.5, 0.5];
    const NX = val => 300 + (val + 8) * (610 / 18);   // number lines: -8 .. 10 on x = 300 .. 910
    // three complex planes for 1A.10, one per slot
    const PL = [
      plane({ x: 44, y: 118, w: 262, h: 234, xr: [-2, 14], yr: [-6, 4], step: 2, ticks: { x: [4, 8, 12], y: [-4, 2] } }),
      plane({ x: 354, y: 118, w: 262, h: 234, xr: [-5, 10], yr: [-5, 25], step: 5, ticks: { x: [5], y: [10] } }),
      plane({ x: 664, y: 118, w: 262, h: 234, xr: [-35, 5], yr: [-15, 15], step: 5, ticks: { x: [-30, -20, -10], y: [-10, 10] } })
    ];
    const Z = [[2, -3], [5, 4], [-6, 7]], W = [[12, -5], [7, 22], [-32, -9]], LZ = [[12, -5], [7, 22], [-32, 9]];
    const L = F.layer(s, (ctx, p) => {
      // ---- view A: 1A.9
      fade(ctx, 1 - p.view, () => {
        const y0 = 64;
        rowc(ctx, [['(4, -3, 1, 7) + 2x = (5, 9, -6, 8)', C.GREY_A], ['  in  ', C.GREY_A, 'sans'], ['R^{4}', C.GREY_A]], 480, y0 + 4, { size: 15 });
        const sy = 86;
        let x = slots(ctx, 70, sy, u.map(String), { color: K.v, cw: 44, ch: 34 });
        tx(ctx, '+  2 ·', x + 34, sy + 17, { size: 16, color: C.GREY_A });
        x = slots(ctx, x + 66, sy, p.sol > 0.5 ? xs : ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}'], { color: p.sol > 0.5 ? K.s : C.GREY_B, cw: 50, ch: 34, textColor: p.sol > 0.5 ? K.s : C.WHITE });
        tx(ctx, '=', x + 20, sy + 17, { size: 18, color: C.GREY_A });
        x = slots(ctx, x + 40, sy, v.map(String), { color: K.w, cw: 44, ch: 34 });
        fade(ctx, p.sol, () => tx(ctx, 'x = (1/2, 6, -7/2, 1/2)', x + 14, sy + 17, { size: 15, color: K.s, align: 'left' }));
        // four number lines, one per slot
        for (let k = 0; k < 4; k++) {
          const y = 176 + k * 76;
          tx(ctx, `slot ${k + 1}:`, 40, y, { size: 14, font: 'sans', color: C.GREY_B, align: 'left' });
          tx(ctx, `${u[k]} + 2x_{${k + 1}} = ${v[k]}`, 100, y, { size: 15, color: C.GREY_A, align: 'left' });
          fade(ctx, p.sol, () => tx(ctx, `x_{${k + 1}} = ${xs[k]}`, 100, y + 24, { size: 15, color: K.s, align: 'left' }));
          seg(ctx, NX(-8), y, NX(10), y, C.GREY_C, { width: 1.4 });
          for (let t = -8; t <= 10; t += 2) { seg(ctx, NX(t), y - 4, NX(t), y + 4, C.GREY_C, { width: 1.2 }); tx(ctx, String(t), NX(t), y + 16, { size: 12.5, font: 'sans', color: C.GREY_C }); }
          dot(ctx, NX(0), y, C.GREY_A, 3);
          dot(ctx, NX(u[k]), y, K.v, 6); dot(ctx, NX(v[k]), y, K.w, 6);
          vec(ctx, NX(u[k]), y - 14, NX(v[k]), y - 14, K.T, { width: 2.4, head: 8, u: p.arr });
          tx(ctx, `2x_{${k + 1}} = ${v[k] - u[k]}`, (NX(u[k]) + NX(v[k])) / 2, y - 28, { size: 13.5, color: K.T });
          fade(ctx, p.sol, () => {
            vec(ctx, NX(0), y + 30, NX(xv[k]), y + 30, K.s, { width: 2.2, head: 7 });
            dot(ctx, NX(xv[k]), y, K.s, 5);
          });
        }
      });
      // ---- view B: 1A.10
      fade(ctx, p.view, () => {
        tx(ctx, 'λ(2 - 3i, 5 + 4i, -6 + 7i) = (12 - 5i, 7 + 22i, -32 - 9i) ?', 480, 64, { size: 15, color: C.GREY_A });
        const em = [p.e1, p.e2, p.e3];
        for (let k = 0; k < 3; k++) {
          const P = PL[k], px = 34 + k * 310;
          fade(ctx, 0.5 + 0.5 * em[k], () => {
            panel(ctx, px, 82, 282, 384, { title: `slot ${k + 1}`, color: k === 2 && p.bad > 0.5 ? K.bad : C.GREY_D, titleColor: C.GREY_A });
            P.draw(ctx);
            const O = [P.X(0), P.Y(0)], at = q => [P.X(q[0]), P.Y(q[1])];
            vec(ctx, ...O, ...at(Z[k]), K.v, { width: 2.4, head: 8 });
            dot(ctx, ...at(W[k]), K.w, 6);
            const zl = ['2 - 3i', '5 + 4i', '-6 + 7i'][k], wl = ['12 - 5i', '7 + 22i', '-32 - 9i'][k];
            const zoff = [[6, 12, 'left'], [8, 4, 'left'], [-6, -10, 'right']][k];
            tx(ctx, zl, P.X(Z[k][0]) + zoff[0], P.Y(Z[k][1]) + zoff[1], { size: 14, color: K.v, align: zoff[2] });
            const woff = [[0, 18, 'center'], [-8, 0, 'right'], [6, 16, 'left']][k];
            tx(ctx, `target ${wl}`, P.X(W[k][0]) + woff[0], P.Y(W[k][1]) + woff[1], { size: 14, color: K.w, align: woff[2] });
            const a = [p.l1, p.l2, p.l3][k];
            fade(ctx, a > 0.01 ? 1 : 0, () => {
              vec(ctx, ...O, ...at(LZ[k]), K.T, { u: a, width: 2.6 });
              if (k < 2) fade(ctx, (a - 0.7) * 3.3, () => {
                const m = [LZ[k][0] / 2, LZ[k][1] / 2];
                tx(ctx, ['λ(2 - 3i)', 'λ(5 + 4i)'][k], P.X(m[0]) + [8, 10][k], P.Y(m[1]) + [-14, 4][k], { size: 14, color: K.T, align: 'left' });
              });
            });
          });
        }
        // slot 1: lambda itself
        fade(ctx, p.e1, () => {
          const P = PL[0];
          vec(ctx, P.X(0), P.Y(0), P.X(3), P.Y(2), K.s, { width: 2.4, head: 8 });
          tx(ctx, 'λ = 3 + 2i', P.X(3) - 4, P.Y(2) - 12, { size: 14, color: K.s });
          tx(ctx, 'λ = (12 - 5i)/(2 - 3i)', 175, 382, { size: 14, color: K.T });
          tx(ctx, '= (39 + 26i)/13 = 3 + 2i', 175, 406, { size: 14, color: K.T });
          tx(ctx, 'forced by slot 1', 175, 440, { size: 13.5, font: 'sans', color: K.s });
        });
        fade(ctx, p.e2, () => {
          tx(ctx, '(3 + 2i)(5 + 4i)', 485, 382, { size: 14, color: K.T });
          tx(ctx, '= (15 - 8) + (12 + 10)i = 7 + 22i', 485, 406, { size: 14, color: K.T });
          tx(ctx, 'slot 2 also matches', 485, 440, { size: 13.5, font: 'sans', color: K.w });
        });
        fade(ctx, p.e3, () => {
          tx(ctx, '(3 + 2i)(-6 + 7i)', 795, 382, { size: 14, color: K.T });
          tx(ctx, '= (-18 - 14) + (21 - 12)i = -32 + 9i', 795, 406, { size: 14, color: K.T });
        });
        fade(ctx, p.bad, () => {
          const P = PL[2];
          seg(ctx, P.X(-32), P.Y(9) + 6, P.X(-32), P.Y(-9) - 6, K.bad, { width: 3 });
          tx(ctx, 'λ(-6 + 7i) = -32 + 9i', P.X(-32) + 4, P.Y(9) - 14, { size: 14, color: K.T, align: 'left' });
          tx(ctx, '≠', P.X(-32) + 14, P.Y(0) - 12, { size: 20, color: K.bad });
          tx(ctx, '-32 + 9i ≠ -32 - 9i: no λ exists', 795, 440, { size: 13.5, font: 'sans', color: K.bad });
        });
      });
    }, { view: 0, arr: 1, sol: 0, e1: 0, e2: 0, e3: 0, l1: 0, l2: 0, l3: 0, bad: 0 });
    const n = F.note(s, '4 + 2x_{1} = 5, −3 + 2x_{2} = 9, 1 + 2x_{3} = −6, 7 + 2x_{4} = 8.');
    s.step('1A.9 Write x = (x<sub>1</sub>, x<sub>2</sub>, x<sub>3</sub>, x<sub>4</sub>) in R<sup>4</sup>; equality of length-4 lists equates each slot', t => {
      t.set(L, { arr: 0 }); t.to(L, { arr: 1 }, { dur: 1.0 });
      F.say(t, n, '4 + 2x_{1} = 5, −3 + 2x_{2} = 9, 1 + 2x_{3} = −6, 7 + 2x_{4} = 8.');
    });
    s.step('1A.9 Solve each scalar equation in R: 2x = (1, 12, −7, 1) → x = (1/2, 6, −7/2, 1/2)', t => {
      t.to(L, { sol: 1 }, { dur: 0.9 });
      F.say(t, n, 'Unique solution in R^{4} verified coordinate-by-coordinate.');
    });
    s.step('1A.10 Suppose λ ∈ C satisfies λ·(2-3i, 5+4i, −6+7i) = (12-5i, 7+22i, −32-9i)', t => {
      F.say(t, n, 'Slot 1 forces λ·(2 − 3i) = 12 − 5i → λ = (12 − 5i)(2 + 3i)/13 = (39 + 26i)/13 = 3 + 2i.');
      t.to(L, { view: 1, e1: 1 }, { dur: 0.9 });
      t.then();
      t.to(L, { l1: 1 }, { dur: 1.0 });
    });
    s.step('1A.10 Trap for hasty readers: Slot 2 also works with λ = 3 + 2i', t => {
      F.say(t, n, 'Because (3 + 2i)(5 + 4i) = (15 − 8) + (12 + 10)i = 7 + 22i.');
      t.to(L, { e2: 1 }, { dur: 0.6 });
      t.then();
      t.to(L, { l2: 1 }, { dur: 1.0 });
    });
    s.step('1A.10 Slot 3 breaks: (3 + 2i)(−6 + 7i) = (−18 − 14) + (21 − 12)i = −32 + 9i ≠ −32 − 9i', t => {
      F.say(t, n, 'Contradiction proves no complex number λ satisfies the vector equation.');
      t.to(L, { e3: 1 }, { dur: 0.6 });
      t.then();
      t.to(L, { l3: 1 }, { dur: 1.0 });
      t.then();
      t.to(L, { bad: 1 }, { dur: 0.6 });
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 1A.11-1A.15 laws of F^n
  (function () {
    if (!document.getElementById('s-1a11-1a15-fn-vector-laws')) return;
    const s = new Scene('#s-1a11-1a15-fn-vector-laws');
    F.title(s, 'Exercises 1A.11-1A.15: each vector-space law of F^{n} holds slot by slot');
    const P = plane({ x: 500, y: 56, w: 430, h: 410, xr: [-0.6, 5.6], yr: [-1, 4.2], xlab: 'x_{1}', ylab: 'x_{2}', ticks: { x: [1, 2, 3, 4, 5], y: [1, 2, 3, 4] } });
    const x = [2, 1], y = [0.5, 1.5], z = [1, -0.5];
    const add = (a, b) => [a[0] + b[0], a[1] + b[1]], sc = (c, a) => [c * a[0], c * a[1]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the slot machinery
      const x0 = 30, cx = 250;
      panel(ctx, x0, 56, 440, 410, { title: 'Slot view: x = (x_{1}, ..., x_{n})', color: K.v });
      const row3 = (y0, a, b, col) => slots(ctx, x0 + 24, y0, [a, '...', b], { color: col, cw: 126, ch: 36, gap: 8, size: 15, textColor: C.WHITE });
      const down = (y1, y2, label, col) => {
        for (const xx of [x0 + 24 + 63, x0 + 24 + 2 * 134 + 63]) vec(ctx, xx, y1, xx, y2, col, { width: 2, head: 7 });
        if (label) tx(ctx, label, cx, (y1 + y2) / 2, { size: 13.5, font: 'sans', color: col });
      };
      fade(ctx, pageA(p.pg, 0), () => {
        [['x', 'x_{1}', 'x_{n}', K.v], ['y', 'y_{1}', 'y_{n}', K.w], ['z', 'z_{1}', 'z_{n}', C.GREY_B]].forEach(([nm, a, b, col], i) => {
          tx(ctx, nm, x0 + 30, 118 + i * 52, { size: 17, color: col, align: 'right' });
          slots(ctx, x0 + 44, 100 + i * 52, [a, a.replace('1', '2'), '...', b], { color: col, cw: 80, ch: 36, gap: 10 });
        });
        tx(ctx, 'proof plan for every law:', cx, 268, { size: 14, font: 'sans', color: K.hi });
        tx(ctx, '1. expand into slots (Definitions 1.13, 1.18)', x0 + 40, 300, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, '2. use a field law 1.3 in slot k, for each k', x0 + 40, 332, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, '3. reassemble the list', x0 + 40, 364, { size: 14, font: 'sans', color: C.GREY_A, align: 'left' });
        tx(ctx, 'each slot is an equation in F', cx, 420, { size: 14, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        rowc(ctx, [['1A.11:  ', K.v, 'sans'], ['(x + y) + z', K.v]], cx, 100, { size: 15 });
        row3(118, '(x_{1} + y_{1}) + z_{1}', '(x_{n} + y_{n}) + z_{n}', K.v);
        down(160, 214, 'associativity in F', K.hi);
        row3(218, 'x_{1} + (y_{1} + z_{1})', 'x_{n} + (y_{n} + z_{n})', K.w);
        tx(ctx, 'x + (y + z)', cx, 278, { size: 15, color: K.w });
        tx(ctx, 'Definition 1.13 twice on each side,', cx, 330, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'then one field law per slot', cx, 354, { size: 14, font: 'sans', color: C.GREY_A });
        rowc(ctx, [['so  ', K.hi, 'sans'], ['(x + y) + z = x + (y + z)', K.hi]], cx, 404, { size: 16 });
      });
      fade(ctx, pageA(p.pg, 2), () => {
        rowc(ctx, [['1A.12:  ', K.s, 'sans'], ['(ab)x', K.s]], cx, 96, { size: 15 });
        row3(110, '(ab)x_{1}', '(ab)x_{n}', K.s);
        down(150, 190, 'associativity in F', K.hi);
        row3(194, 'a(bx_{1})', 'a(bx_{n})', K.s);
        tx(ctx, '= a(bx_{1}, ..., bx_{n}) = a(bx)', cx, 252, { size: 15, color: K.hi });
        seg(ctx, x0 + 40, 274, x0 + 400, 274, C.GREY_D, { width: 1 });
        rowc(ctx, [['1A.13:  ', K.v, 'sans'], ['1x', K.v]], cx, 298, { size: 15 });
        row3(312, '1·x_{1}', '1·x_{n}', K.v);
        down(352, 392, '1 is the identity in F', K.hi);
        row3(396, 'x_{1}', 'x_{n}', K.v);
        rowc(ctx, [['so  ', K.hi, 'sans'], ['1x = x', K.hi]], cx, 450, { size: 15 });
      });
      fade(ctx, pageA(p.pg, 3), () => {
        rowc(ctx, [['1A.14:  ', K.s, 'sans'], ['λ(x + y)', K.s]], cx, 100, { size: 15 });
        row3(118, 'λ(x_{1} + y_{1})', 'λ(x_{n} + y_{n})', K.s);
        down(160, 214, 'distributivity in F', K.hi);
        row3(218, 'λx_{1} + λy_{1}', 'λx_{n} + λy_{n}', K.s);
        tx(ctx, 'by Definition 1.13 this list splits as', cx, 286, { size: 14, font: 'sans', color: C.GREY_A });
        rowc(ctx, [['(λx_{1}, ..., λx_{n})', K.v], [' + ', C.GREY_A], ['(λy_{1}, ..., λy_{n})', K.w]], cx, 322, { size: 15 });
        rowc(ctx, [['so  ', K.hi, 'sans'], ['λ(x + y) = λx + λy', K.hi]], cx, 380, { size: 16 });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        rowc(ctx, [['1A.15:  ', K.s, 'sans'], ['(a + b)x', K.s]], cx, 100, { size: 15 });
        row3(118, '(a + b)x_{1}', '(a + b)x_{n}', K.s);
        down(160, 214, 'distributivity in F', K.hi);
        row3(218, 'ax_{1} + bx_{1}', 'ax_{n} + bx_{n}', K.s);
        rowc(ctx, [['= ', C.GREY_A], ['(ax_{1}, ..., ax_{n})', K.v], [' + ', C.GREY_A], ['(bx_{1}, ..., bx_{n})', K.v]], cx, 286, { size: 15 });
        rowc(ctx, [['so  ', K.hi, 'sans'], ['(a + b)x = ax + bx', K.hi]], cx, 340, { size: 16 });
        tx(ctx, 'with 1.14-1.17 (commutativity, 0, -x),', cx, 392, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'all the laws of 1.20 hold: F^{n} is a vector space', cx, 416, { size: 14, font: 'sans', color: C.GREY_A });
      });
      // ---- right: one instance in R^2
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], at = q => [P.X(q[0]), P.Y(q[1])];
      tx(ctx, 'an instance in R^{2}', P.X(5.5), P.Y(-0.8), { size: 13.5, font: 'sans', color: C.GREY_C, align: 'right' });
      const lab = (str, q, dx, dy, col, al = 'left') => tx(ctx, str, P.X(q[0]) + dx, P.Y(q[1]) + dy, { size: 14.5, color: col, align: al });
      fade(ctx, pageA(p.pg, 0), () => {
        vec(ctx, ...O, ...at(x), K.v); lab('x = (2, 1)', x, 8, 10, K.v);
        vec(ctx, ...O, ...at(y), K.w); lab('y = (0.5, 1.5)', y, -6, -10, K.w, 'right');
        vec(ctx, ...O, ...at(z), C.GREY_B); lab('z = (1, -0.5)', z, 8, 10, C.GREY_B);
      });
      fade(ctx, pageA(p.pg, 1), () => {
        const xy = add(x, y), yz = add(y, z), xyz = add(xy, z);
        vec(ctx, ...O, ...at(x), K.v); lab('x', x, 4, 14, K.v);
        vec(ctx, ...at(x), ...at(xy), K.w, { width: 2.4 }); vec(ctx, ...O, ...at(xy), K.v, { dash: [5, 4], width: 2 }); lab('x + y', xy, -8, -8, K.v, 'right');
        vec(ctx, ...at(xy), ...at(xyz), C.GREY_B, { width: 2.4 }); lab('z', [3, 2.25], 6, -12, C.GREY_B);
        vec(ctx, ...at(x), ...at(xyz), K.w, { dash: [5, 4], width: 2, u: p.u1 }); lab('y + z', [2.75, 1.5], 10, 10, K.w);
        dot(ctx, ...at(xyz), K.hi, 6);
        tx(ctx, '(x + y) + z = x + (y + z)', P.X(4.1), P.Y(0.75), { size: 14.5, color: K.hi });
        tx(ctx, '= (3.5, 2)', P.X(4.1), P.Y(0.48), { size: 14.5, color: K.hi });
      });
      fade(ctx, pageA(p.pg, 2), () => {
        const bx = sc(2, x), abx = sc(2.5, x);
        ctx.save(); ctx.globalAlpha *= 0.5; seg(ctx, ...O, ...at(bx), K.s, { width: 9 }); ctx.restore();
        vec(ctx, ...O, ...at(abx), K.T, { width: 3, u: p.u2 }); lab('a(bx) = (ab)x = (5, 2.5)', abx, -8, -18, K.T, 'right');
        dot(ctx, ...at(bx), K.s, 6); lab('bx = (4, 2)', bx, 8, 16, K.s);
        dot(ctx, ...at(x), K.v, 6); lab('x = 1x', x, -8, -14, K.v, 'right');
        tx(ctx, 'b = 2,  a = 1.25,  ab = 2.5', P.X(5.5), P.Y(4.0), { size: 14, color: K.s, align: 'right' });
      });
      fade(ctx, pageA(p.pg, 3), () => {
        const xy = add(x, y), lx = sc(1.5, x), ly = sc(1.5, y), lxy = sc(1.5, xy);
        ctx.save(); ctx.globalAlpha *= 0.45;
        vec(ctx, ...O, ...at(x), K.v, { width: 2 }); vec(ctx, ...O, ...at(y), K.w, { width: 2 });
        vec(ctx, ...O, ...at(xy), C.GREY_B, { width: 2, dash: [4, 4] });
        ctx.restore();
        lab('x + y', xy, 8, 6, C.GREY_B);
        vec(ctx, ...O, ...at(lx), K.v, { u: p.u3 }); lab('λx', lx, 8, 8, K.v);
        vec(ctx, ...O, ...at(ly), K.w, { u: p.u3 }); lab('λy', ly, -8, -6, K.w, 'right');
        vec(ctx, ...at(lx), ...at(lxy), K.w, { dash: [5, 4], width: 2, u: p.u3 });
        vec(ctx, ...at(ly), ...at(lxy), K.v, { dash: [5, 4], width: 2, u: p.u3 });
        vec(ctx, ...O, ...at(lxy), K.hi, { u: p.u3 }); lab('λ(x + y) = λx + λy', lxy, 8, -10, K.hi, 'right');
        tx(ctx, 'λ = 1.5', P.X(5.5), P.Y(-0.35), { size: 14, color: K.s, align: 'right' });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        const ax = sc(1, x), abx = sc(2.5, x);
        ctx.save(); ctx.globalAlpha *= 0.45; seg(ctx, ...O, ...at(abx), K.hi, { width: 10 }); ctx.restore();
        vec(ctx, ...O, ...at(ax), K.v, { width: 3 }); lab('ax = (2, 1)', ax, -8, -14, K.v, 'right');
        vec(ctx, ...at(ax), ...at(abx), K.w, { width: 3, u: p.u4 }); lab('bx = (3, 1.5)', [3.5, 1.75], 10, 14, K.w);
        dot(ctx, ...at(abx), K.hi, 6); lab('(a + b)x = ax + bx = (5, 2.5)', abx, -6, -20, K.hi, 'right');
        tx(ctx, 'a = 1,  b = 1.5', P.X(5.5), P.Y(4.0), { size: 14, color: K.s, align: 'right' });
      });
    }, { pg: 0, u1: 1, u2: 1, u3: 1, u4: 1 });
    const n = F.note(s, 'Apply Definitions 1.13 ⊕ & 1.18 (*), invoke field law 1.3 in each slot, then reassemble the list.');
    s.step('Uniform proof architecture for F<sup>n</sup>: expand vectors into length-n coordinate lists', t => {
      F.say(t, n, 'Apply Definitions 1.13 ⊕ & 1.18 (*), invoke field law 1.3 in each slot, then reassemble the list.');
    });
    s.step('1A.11: ((x<sub>1</sub>+y<sub>1</sub>)+z<sub>1</sub>, …) = (x<sub>1</sub>+(y<sub>1</sub>+z<sub>1</sub>), …) by scalar associativity in F', t => {
      F.say(t, n, 'Proving (x + y) + z = x + (y + z) for all x, y, z ∈ F^{n}.');
      t.set(L, { u1: 0 }); t.to(L, { pg: 1 }, { dur: 0.8 }); t.then(); t.to(L, { u1: 1 }, { dur: 0.9 });
    });
    s.step('1A.12: ((ab)x<sub>1</sub>, …, (ab)x<sub>n</sub>) = (a(bx<sub>1</sub>), …, a(bx<sub>n</sub>)) = a(bx<sub>1</sub>, …, bx<sub>n</sub>) = a(bx)', t => {
      F.say(t, n, '1A.13: 1x = (1·x_{1}, …, 1·x_{n}) = (x_{1}, …, x_{n}) = x by the multiplicative identity law in F.');
      t.set(L, { u2: 0 }); t.to(L, { pg: 2 }, { dur: 0.8 }); t.then(); t.to(L, { u2: 1 }, { dur: 0.9 });
    });
    s.step('1A.14 Vector-sum distributivity: λ(x<sub>1</sub>+y<sub>1</sub>, …) = (λ x<sub>1</sub> + λ y<sub>1</sub>, …)', t => {
      F.say(t, n, 'Splits by Definition 1.13 into (λ x_{1}, …) + (λ y_{1}, …) = λ x + λ y.');
      t.set(L, { u3: 0 }); t.to(L, { pg: 3 }, { dur: 0.8 }); t.then(); t.to(L, { u3: 1 }, { dur: 0.9 });
    });
    s.step('1A.15 Scalar-sum distributivity: ((a+b)x<sub>1</sub>, …) = (ax<sub>1</sub> + bx<sub>1</sub>, …) = ax + bx', t => {
      F.say(t, n, 'Together with 1.14-1.17, this completes the proof that F^{n} is a vector space over F.');
      t.set(L, { u4: 0 }); t.to(L, { pg: 4 }, { dur: 0.8 }); t.then(); t.to(L, { u4: 1 }, { dur: 0.9 });
    });
    s.done();
  })();
})();
