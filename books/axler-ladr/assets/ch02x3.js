/* Axler, Linear Algebra Done Right 4e, ch02x3 (Exercises 2B) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, slots, fade } = F;
  // Colour key of the book: vector blue, image teal, scalar green, subspace purple, map gold,
  // polynomial orange, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- helpers
  // A faint yellow band behind a highlighted row.
  const band = (ctx, x, y, w, h, a) => fade(ctx, a, () => {
    ctx.save(); ctx.globalAlpha *= 0.13; ctx.fillStyle = K.hi; ctx.fillRect(x, y, w, h); ctx.restore();
  });
  // A tinted rectangle (column or cell highlight).
  const tint = (ctx, x, y, w, h, col, a = 0.16) => {
    ctx.save(); ctx.globalAlpha *= a; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
  };
  // Oblique projection of R^3 onto the stage: x toward the viewer (down-left), y right, z up.
  const proj3 = (O, s, k = [-0.52, 0.4]) => (x, y, z) => [O[0] + s * (k[0] * x + y), O[1] + s * (k[1] * x - z)];
  const poly = (ctx, pts, col, o = {}) => {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.14; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.14;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  };
  // Three axes of a projected frame Q, from -n0 to n along each axis.
  const axes3 = (ctx, Q, n, n0 = 0.3, lab = ['x', 'y', 'z']) => {
    const ends = [[[-n0, 0, 0], [n, 0, 0]], [[0, -n0, 0], [0, n, 0]], [[0, 0, -n0], [0, 0, n]]];
    ends.forEach(([a, b], i) => {
      seg(ctx, ...Q(...a), ...Q(...b), C.GREY_C, { width: 1.2 });
      const e = Q(...b.map(v => v * 1.08));
      tx(ctx, lab[i], e[0] + (i === 0 ? -6 : i === 1 ? 6 : 0), e[1] + (i === 2 ? -6 : 6), { size: 13.5, color: C.GREY_B });
    });
  };
  // Parallelogram { s a + t b : s, t in [s0, s1] x [t0, t1] } through the origin of frame Q.
  const sheet = (ctx, Q, a, b, r, col, o) => {
    const P = (s, t) => Q(s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]);
    poly(ctx, [P(r[0], r[2]), P(r[1], r[2]), P(r[1], r[3]), P(r[0], r[3])], col, o);
  };
  // A line of text in several colours: ps = [[text, colour], ...]; returns its width.
  const parts = (ctx, ps, x, y, o = {}) => {
    const size = o.size ?? 15, font = o.font || 'math';
    let w = 0;
    ctx.save(); ctx.globalAlpha = 0;
    for (const [str, col] of ps) w += tx(ctx, str, x + w, y, { size, font, color: col, align: 'left' });
    ctx.restore();
    let cx = o.align === 'right' ? x - w : o.align === 'center' ? x - w / 2 : x;
    for (const [str, col] of ps) cx += tx(ctx, str, cx, y, { size, font, color: col, align: 'left' });
    return w;
  };
  // Markup for parts(): #...# marks a scalar (green), @...@ a highlighted term (yellow); the rest is `base`.
  const mk = (str, base = K.v) => {
    const out = []; let cur = '', col = base;
    for (const ch of str) {
      if (ch === '#' || ch === '@') {
        if (cur) out.push([cur, col]); cur = '';
        const c = ch === '#' ? K.s : K.hi;
        col = col === c ? base : c;
      } else cur += ch;
    }
    if (cur) out.push([cur, col]);
    return out;
  };
  const check = (ctx, x, y, col = K.s) => {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x - 2, y + 5); ctx.lineTo(x + 7, y - 6); ctx.stroke(); ctx.restore();
  };
  const cross = (ctx, x, y, col = K.bad) => {
    seg(ctx, x - 6, y - 6, x + 6, y + 6, col, { width: 2.6 }); seg(ctx, x - 6, y + 6, x + 6, y - 6, col, { width: 2.6 });
  };
  const sans = (ctx, str, x, y, col, o = {}) => tx(ctx, str, x, y, Object.assign({ size: 13.5, font: 'sans', color: col, align: 'left' }, o));
  const graph = (ctx, P, f, a, b, col, o = {}) => {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    for (let i = 0; i <= 160; i++) { const x = a + (b - a) * i / 160, X = P.X(x), Y = P.Y(f(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  };

  // ---------------------------------------------------------------- Scene 1: 2B.1 and 2B.2
  (function () {
    if (!document.getElementById('s-2b1-2b2-unique-and-ex227')) return;
    const s = new Scene('#s-2b1-2b2-unique-and-ex227');
    F.title(s, 'Exercises 2B.1-2B.2: which spaces have exactly one basis, and Example 2.27 checked');
    const Pm = plane({ x: 42, y: 318, w: 180, h: 140, xr: [-0.5, 3.3], yr: [-0.4, 1.9], ticks: {} });
    const D = plane({ x: 488, y: 286, w: 130, h: 178, xr: [-1, 5], yr: [-1, 14], grid: false, ticks: { x: [2, 4], y: [5, 10] } });
    const Qc = proj3([575, 170], 9), Qe = proj3([572, 186], 44), Qf = proj3([606, 318], 46);
    const ra = [1, 2, -4], rb = [7, -5, 6];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2B.1, counting bases
      panel(ctx, 30, 52, 422, 420, { title: '2B.1: how many bases does V have?', color: K.s });
      // row A: V = {0}
      band(ctx, 38, 76, 406, 112, p.a * (1 - Math.max(p.b, p.c1)) * 0.8);
      fade(ctx, 0.45 + 0.55 * p.a, () => {
        blob(ctx, 92, 132, 40, 30, K.U, { fillAlpha: 0.12 });
        dot(ctx, 92, 132, K.hi, 5); tx(ctx, '0', 104, 128, { size: 14, color: K.hi, align: 'left' });
        tx(ctx, 'V = {0}', 92, 176, { size: 15, color: K.U });
        const rows = [['( )', 'independent, span( ) = {0}', true], ['(0)', 'contains 0: dependent', false], ['(0, 0)', 'contains 0: dependent', false]];
        rows.forEach(([l, why, ok], i) => {
          const y = 100 + i * 26;
          tx(ctx, l, 186, y, { size: 15, color: K.v });
          sans(ctx, why, 232, y, ok ? K.s : K.bad);
          (ok ? check : cross)(ctx, 426, y, ok ? K.s : K.bad);
        });
        sans(ctx, 'exactly one basis: ( )', 232, 176, K.s, { bold: true });
      });
      seg(ctx, 44, 194, 438, 194, C.GREY_D, { width: 1 });
      // row B: infinite-dimensional V
      band(ctx, 38, 198, 406, 92, p.b * (1 - p.c1) * 0.8);
      fade(ctx, 0.4 + 0.6 * p.b, () => {
        sans(ctx, 'V infinite-dimensional, for example P(F):', 48, 214, C.GREY_A);
        slots(ctx, 52, 230, ['1', 'z', '...', 'z^{m}'], { color: K.p, cw: 44, ch: 30, size: 14.5 });
        tx(ctx, 'z^{m+1} ∉ span', 298, 245, { size: 15, color: K.bad });
        sans(ctx, 'no finite list spans V, so V has 0 bases', 48, 278, K.bad);
      });
      seg(ctx, 44, 296, 438, 296, C.GREY_D, { width: 1 });
      // row C: finite-dimensional V other than {0}
      band(ctx, 38, 300, 406, 166, p.c1 * (1 - p.k) * 0.8);
      fade(ctx, 0.4 + 0.6 * p.c1, () => {
        Pm.draw(ctx);
        const O = [Pm.X(0), Pm.Y(0)];
        fade(ctx, 0.3 + 0.7 * p.c2, () => {
          vec(ctx, ...O, Pm.X(2.8), Pm.Y(0.7), K.hi, { width: 3.2 });
          tx(ctx, '2v_{1}', Pm.X(2.8) - 2, Pm.Y(0.7) - 15, { size: 14.5, color: K.hi });
        });
        vec(ctx, ...O, Pm.X(1.4), Pm.Y(0.35), K.v, { width: 2.6 });
        tx(ctx, 'v_{1}', Pm.X(1.4), Pm.Y(0.35) + 16, { size: 14.5, color: K.v });
        vec(ctx, ...O, Pm.X(0.5), Pm.Y(1.5), K.v, { width: 2.6 });
        tx(ctx, 'v_{2}', Pm.X(0.5) + 8, Pm.Y(1.5) + 4, { size: 14.5, color: K.v, align: 'left' });
        sans(ctx, 'V ≠ {0}, dim V = n ≥ 1 (2.31):', 236, 318, C.GREY_A);
        tx(ctx, 'basis v_{1}, v_{2}, ..., v_{n}', 236, 342, { size: 15, color: K.v, align: 'left' });
        fade(ctx, 0.3 + 0.7 * p.c2, () => {
          tx(ctx, 'basis 2v_{1}, v_{2}, ..., v_{n}', 236, 366, { size: 15, color: K.hi, align: 'left' });
          sans(ctx, '2v₁ ≠ v₁ because v₁ ≠ 0, 2 ≠ 1', 236, 390, C.GREY_A);
          sans(ctx, 'so V has at least 2 bases', 236, 414, K.bad, { bold: true });
        });
        fade(ctx, p.c2, () => {
          sans(ctx, 'aside, over F₂: {0, v} has', 236, 440, C.GREY_C, { size: 13 });
          sans(ctx, 'exactly one basis, namely v', 236, 458, C.GREY_C, { size: 13 });
        });
      });

      // ---- right: 2B.2, Example 2.27
      fade(ctx, 0.5 + 0.5 * p.k, () => {
        panel(ctx, 468, 52, 462, 420, { title: '2B.2: Example 2.27 checked', color: K.v });
        seg(ctx, 480, 268, 918, 268, C.GREY_D, { width: 1 });
        // (c) and (d)
        fade(ctx, 1 - p.e, () => {
          axes3(ctx, Qc, 9, 3);
          sheet(ctx, Qc, ra, rb, [-1, 1, -1, 1], K.U, { fillAlpha: 0.2 });
          const O = Qc(0, 0, 0);
          vec(ctx, ...O, ...Qc(...ra), K.v, { width: 2.6 });
          vec(ctx, ...O, ...Qc(...rb), K.v, { width: 2.6 });
          tx(ctx, '(1, 2, -4)', Qc(...ra)[0] - 2, Qc(...ra)[1] + 18, { size: 13.5, color: K.v });
          tx(ctx, '(7, -5, 6)', Qc(...rb)[0] - 8, Qc(...rb)[1] - 14, { size: 13.5, color: K.v, align: 'left' });
          // (8, 34, 19) is orthogonal to both, so it is off the plane
          const nn = [8 / 39.76 * 9, 34 / 39.76 * 9, 19 / 39.76 * 9];
          vec(ctx, ...O, ...Qc(...nn), K.bad, { width: 2.2, dash: [5, 4] });
          sans(ctx, '(c) independent, but length 2 < 3,', 676, 98, C.GREY_A);
          sans(ctx, 'so it cannot span F³ (2.22):', 676, 120, C.GREY_A);
          sans(ctx, 'its span is one plane,', 676, 150, K.U);
          sans(ctx, 'the red direction is missed', 676, 172, K.bad);
          sans(ctx, 'not a basis of F³', 676, 204, K.bad, { bold: true });
          // (d) in F^2
          D.draw(ctx);
          const O2 = [D.X(0), D.Y(0)];
          vec(ctx, ...O2, D.X(1), D.Y(2), K.v, { width: 2.4, head: 8 });
          vec(ctx, ...O2, D.X(3), D.Y(5), K.v, { width: 2.4, head: 8 });
          vec(ctx, ...O2, D.X(4), D.Y(13), K.hi, { width: 2.6 });
          tx(ctx, '(1, 2)', D.X(0) - 6, D.Y(2) - 2, { size: 13, color: K.v, align: 'right' });
          tx(ctx, '(3, 5)', D.X(3) + 6, D.Y(5) + 6, { size: 13, color: K.v, align: 'left' });
          tx(ctx, '(4, 13)', D.X(4) + 6, D.Y(13), { size: 13, color: K.hi, align: 'left' });
          sans(ctx, '(d) spans F², but length 3 > 2,', 676, 300, C.GREY_A);
          sans(ctx, 'so it cannot be independent:', 676, 322, C.GREY_A);
          tx(ctx, '(4, 13) = 19(1, 2) - 5(3, 5)', 676, 356, { size: 15, color: K.hi, align: 'left' });
          sans(ctx, '19(1, 2) = (19, 38)', 676, 386, C.GREY_B);
          sans(ctx, '5(3, 5) = (15, 25)', 676, 406, C.GREY_B);
          sans(ctx, 'not a basis of F²', 676, 438, K.bad, { bold: true });
        });
        // (e) and (f)
        fade(ctx, p.e, () => {
          axes3(ctx, Qe, 1.9, 0.5);
          sheet(ctx, Qe, [1, 1, 0], [0, 0, 1], [-1.2, 1.6, -0.6, 1.8], K.U, { fillAlpha: 0.18 });
          const O = Qe(0, 0, 0), pE = Qe(1, 1, 1.5);
          seg(ctx, ...Qe(1, 1, 0), ...pE, K.s, { dash: [4, 4], width: 1.4 });
          seg(ctx, ...Qe(0, 0, 1.5), ...pE, K.s, { dash: [4, 4], width: 1.4 });
          vec(ctx, ...O, ...Qe(1, 1, 0), K.v, { width: 2.6 });
          vec(ctx, ...O, ...Qe(0, 0, 1), K.v, { width: 2.6 });
          vec(ctx, ...O, ...pE, K.hi, { width: 2.4 });
          tx(ctx, '(1, 1, 0)', Qe(1, 1, 0)[0] + 6, Qe(1, 1, 0)[1] + 12, { size: 13, color: K.v, align: 'left' });
          tx(ctx, '(0, 0, 1)', O[0] - 8, Qe(0, 0, 1)[1], { size: 13, color: K.v, align: 'right' });
          tx(ctx, '(1, 1, 1.5)', pE[0] + 6, pE[1] - 8, { size: 13, color: K.hi, align: 'left' });
          sans(ctx, '(e) the plane {(x, x, y)}:', 676, 98, K.U);
          tx(ctx, '(x, x, y) = x(1, 1, 0) + y(0, 0, 1)', 676, 126, { size: 14, color: K.v, align: 'left' });
          sans(ctx, 'with only one choice of x, y', 676, 152, C.GREY_A);
          sans(ctx, 'e.g. (1, 1, 1.5): x = 1, y = 1.5', 676, 176, K.hi);
          sans(ctx, 'a basis by 2.28', 676, 204, K.s, { bold: true });
          axes3(ctx, Qf, 0.95, 0.5);
          const b1 = [1, -1, 0], b2 = [1, 0, -1];
          sheet(ctx, Qf, b1, b2, [-0.7, 1.1, -0.3, 1.7], K.U, { fillAlpha: 0.18 });
          const O2 = Qf(0, 0, 0), pF = Qf(1, 0.5, -1.5);
          seg(ctx, ...Qf(-0.5, 0.5, 0), ...pF, K.s, { dash: [4, 4], width: 1.4 });
          seg(ctx, ...Qf(1.5, 0, -1.5), ...pF, K.s, { dash: [4, 4], width: 1.4 });
          vec(ctx, ...O2, ...Qf(...b1), K.v, { width: 2.6 });
          vec(ctx, ...O2, ...Qf(...b2), K.v, { width: 2.6 });
          vec(ctx, ...O2, ...pF, K.hi, { width: 2.4 });
          tx(ctx, '(1, -1, 0)', Qf(...b1)[0] - 6, Qf(...b1)[1] + 4, { size: 13, color: K.v, align: 'right' });
          tx(ctx, '(1, 0, -1)', Qf(...b2)[0] - 8, Qf(...b2)[1] + 4, { size: 13, color: K.v, align: 'right' });
          tx(ctx, '(1, 0.5, -1.5)', pF[0] + 8, pF[1] + 2, { size: 13, color: K.hi, align: 'left' });
          sans(ctx, '(f) the plane x + y + z = 0:', 676, 296, K.U);
          tx(ctx, '(x, y, -x-y) = (-y)(1, -1, 0)', 676, 324, { size: 14, color: K.v, align: 'left' });
          tx(ctx, '+ (x+y)(1, 0, -1)', 712, 346, { size: 14, color: K.v, align: 'left' });
          sans(ctx, 'e.g. x = 1, y = 0.5: coefficients', 676, 376, K.hi);
          sans(ctx, '-0.5 and 1.5, and no others', 676, 396, K.hi);
          sans(ctx, 'a basis by 2.28', 676, 430, K.s, { bold: true });
        });
      });
    }, { a: 1, b: 0, c1: 0, c2: 0, k: 0, e: 0 });
    const n = F.note(s, 'Any other list in {0} has length ≥ 1, so it contains 0 and is dependent; () is the only basis.');
    s.step('2B.1 Test V = {0}: empty list () is independent (2.15) and span(()) = {0} (2.4) → () is a basis', t => {
      t.set(L, { a: 0 }); t.to(L, { a: 1 }, { dur: 0.8 });
      F.say(t, n, 'Any other list in {0} has length ≥ 1, so it contains 0 and is dependent; () is the only basis.');
    });
    s.step('2B.1 Test infinite-dimensional V: no finite list spans V → V has zero bases (0 ≠ 1)', t => {
      t.to(L, { b: 1 }, { dur: 0.8 });
      t.then(0.2);
      t.to(L, { c1: 1 }, { dur: 0.8 });
      F.say(t, n, 'Test finite-dimensional V ≠ {0}: by 2.31, V has at least one basis v_{1}, …, v_{n} with n ≥ 1.');
    });
    s.step('2B.1 Since v<sub>1</sub> ≠ 0 and F ∈ {R, C} (2 ≠ 1), 2v<sub>1</sub> ≠ v<sub>1</sub> gives a second basis 2v<sub>1</sub>, v<sub>2</sub>, …, v<sub>n</sub>', t => {
      t.to(L, { c2: 1 }, { dur: 0.9 });
      F.say(t, n, '(Aside on general fields: over F_{2} = {0,1}, a 1D space {0, v} also has exactly one basis, namely v.)');
    });
    s.step('2B.2 Verify 2.27(c,d) failures: (1,2,−4),(7,−5,6) has length 2 &lt; 3 so cannot span F<sup>3</sup> (2.22)', t => {
      t.to(L, { k: 1 }, { dur: 0.8 });
      F.say(t, n, 'And (1,2),(3,5),(4,13) in F^{2} has length 3 > 2 so cannot be independent: (4,13) = 19(1,2) − 5(3,5).');
    });
    s.step('2B.2 Verify 2.27(e,f): (x,x,y) = x(1,1,0) + y(0,0,1) uniquely; (x,y,−x-y) = (−y)(1,−1,0) + (x+y)(1,0,−1)', t => {
      t.to(L, { e: 1 }, { dur: 1 });
      F.say(t, n, 'Check: (−y)(1,−1,0) + (x+y)(1,0,−1) = (x, y, −x-y), uniquely, so a basis by 2.28.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 2B.3 and 2B.4
  (function () {
    if (!document.getElementById('s-2b3-2b4-r5-c5-extensions')) return;
    const s = new Scene('#s-2b3-2b4-r5-c5-extensions');
    F.title(s, 'Exercises 2B.3-2B.4: a basis of U from its free slots, extended to all of R^5 and C^5');
    const SX = 172, CW = 74, GAP = 8, cx = i => SX + i * (CW + GAP);
    const SPACES = [
      {
        hdr: 'U = {x ∈ R^{5} : x_{1} = 3x_{2}, x_{3} = 7x_{4}}', F: 'R',
        u: [['3', '1', '0', '0', '0'], ['0', '0', '7', '1', '0'], ['0', '0', '0', '0', '1']],
        coef: ['x_{2}', 'x_{4}', 'x_{5}'], free: [1, 3, 4], e: [0, 2],
        v: ['3x_{2}', 'x_{2}', '7x_{4}', 'x_{4}', 'x_{5}'],
        sum: 'v = #x_{2}#u_{1} + #x_{4}#u_{2} + #x_{5}#u_{3}',
        dec1: 'x = #x_{2}#u_{1} + #x_{4}#u_{2} + #x_{5}#u_{3}', dec2: '+ #(x_{1} - 3x_{2})#e_{1} + #(x_{3} - 7x_{4})#e_{3}',
        add: 'add e_{1}, e_{3} at the solved slots 1, 3', alt: '',
        W: ['a', '0', 'b', '0', '0'], Wset: 'W = span(e_{1}, e_{3}) = {(a, 0, b, 0, 0)}',
        chk: 'in U forces a = 3·0 = 0, b = 7·0 = 0',
      },
      {
        hdr: 'U = {z ∈ C^{5} : 6z_{1} = z_{2}, z_{3} + 2z_{4} + 3z_{5} = 0}', F: 'C',
        u: [['1', '6', '0', '0', '0'], ['0', '0', '-2', '1', '0'], ['0', '0', '-3', '0', '1']],
        coef: ['z_{1}', 'z_{4}', 'z_{5}'], free: [0, 3, 4], e: [1, 2],
        v: ['z_{1}', '6z_{1}', '-2z_{4}-3z_{5}', 'z_{4}', 'z_{5}'],
        sum: 'v = #z_{1}#u_{1} + #z_{4}#u_{2} + #z_{5}#u_{3}',
        dec1: 'z = #z_{1}#u_{1} + #z_{4}#u_{2} + #z_{5}#u_{3} + #(z_{2} - 6z_{1})#e_{2}', dec2: '+ #(z_{3} + 2z_{4} + 3z_{5})#e_{3}',
        add: 'add e_{2}, e_{3} at the solved slots 2, 3', alt: '(e_{1}, e_{3} works too)',
        W: ['0', 'a', 'b', '0', '0'], Wset: 'W = span(e_{2}, e_{3}) = {(0, a, b, 0, 0)}',
        chk: 'in U forces a = 6·0 = 0, b = -2·0 - 3·0 = 0',
      },
    ];
    const side = (ctx, D, pe, pw) => {
      // left panel: the slot table
      tx(ctx, D.hdr, 315, 88, { size: 15.5, color: K.U });
      for (let i = 0; i < 5; i++) {
        const fr = D.free.includes(i);
        tint(ctx, cx(i), 121, CW, 136, fr ? K.s : K.U, fr ? 0.12 : 0.1);
        tx(ctx, String(i + 1), cx(i) + CW / 2, 112, { size: 13.5, font: 'sans', color: fr ? K.s : K.U, bold: true });
      }
      sans(ctx, 'slot', SX - 14, 112, C.GREY_C, { align: 'right' });
      D.u.forEach((row, r) => {
        const y = 126 + r * 46;
        tx(ctx, `u_{${r + 1}}`, SX - 14, y + 18, { size: 15.5, color: K.v, align: 'right' });
        slots(ctx, SX, y, row, { color: K.v, cw: CW, ch: 34, gap: GAP, textColor: i => (i === D.free[r] ? K.hi : C.WHITE) });
      });
      fade(ctx, pe, () => {
        D.e.forEach((j, r) => {
          const y = 280 + r * 46;
          tx(ctx, `e_{${j + 1}}`, SX - 14, y + 18, { size: 15.5, color: K.w, align: 'right' });
          slots(ctx, SX, y, ['0', '0', '0', '0', '0'].map((z, i) => (i === j ? '1' : '0')), { color: K.w, cw: CW, ch: 34, gap: GAP, textColor: i => (i === j ? K.hi : C.GREY_B) });
        });
      });
      seg(ctx, 46, 370, 584, 370, C.GREY_D, { width: 1 });
      tx(ctx, 'v', SX - 14, 400, { size: 15.5, color: K.v, align: 'right' });
      slots(ctx, SX, 382, D.v, { color: K.v, cw: CW, ch: 34, gap: GAP, size: 13.5, textColor: i => (D.free.includes(i) ? K.s : C.WHITE) });
      parts(ctx, mk(D.sum), 315, 446, { size: 16, align: 'center' });
      // right panel: bookkeeping
      sans(ctx, 'free slots (green) carry the', 630, 92, C.GREY_A);
      sans(ctx, 'coefficients, so dim U = 3', 630, 112, C.GREY_A);
      slots(ctx, 650, 126, D.coef.length ? ['1', '2', '3', '4', '5'] : [], {
        cw: 44, ch: 30, gap: 6, size: 14,
        color: i => (D.free.includes(i) ? K.s : K.U), fill: i => (D.free.includes(i) ? K.s : K.U), textColor: i => (D.free.includes(i) ? K.s : K.U),
      });
      fade(ctx, 1 - pe, () => {
        sans(ctx, 'read the free slots of v:', 630, 186, C.GREY_A);
        D.free.forEach((j, r) => tx(ctx, `slot ${j + 1} gives ${D.coef[r]}`, 646, 214 + r * 26, { size: 14.5, color: K.s, align: 'left' }));
        sans(ctx, 'the coefficients are forced,', 630, 304, C.GREY_A);
        sans(ctx, 'so u₁, u₂, u₃ is independent', 630, 326, C.GREY_A);
        sans(ctx, 'and spans U: a basis (2.28)', 630, 348, K.s);
      });
      fade(ctx, pe, () => {
        sans(ctx, D.add, 630, 182, K.w);
        if (D.alt) sans(ctx, D.alt, 630, 202, C.GREY_B);
        parts(ctx, mk(D.dec1), 630, 228, { size: 14 });
        parts(ctx, mk(D.dec2), 646, 252, { size: 14 });
        sans(ctx, 'unique for every vector: a basis', 630, 278, K.s);
      });
      fade(ctx, pw, () => {
        tx(ctx, D.Wset, 630, 310, { size: 14, color: K.w, align: 'left' });
        slots(ctx, 650, 326, D.W, { cw: 44, ch: 30, gap: 6, size: 14.5, color: K.w, textColor: i => (D.W[i] === '0' ? C.GREY_B : K.w) });
        sans(ctx, D.chk, 630, 376, C.GREY_A, { size: 13 });
        tx(ctx, `U ∩ W = {0},  ${D.F}^{5} = U ⊕ W`, 630, 404, { size: 15, color: K.hi, align: 'left' });
        sans(ctx, 'dimensions: 3 + 2 = 5', 630, 432, K.s);
      });
    };
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 570, 420, { color: K.U });
      panel(ctx, 616, 52, 314, 420, { color: K.w });
      fade(ctx, 1 - p.c, () => side(ctx, SPACES[0], p.e, p.w));
      fade(ctx, p.c, () => side(ctx, SPACES[1], p.e2, p.w2));
    }, { c: 0, e: 0, w: 0, e2: 0, w2: 0 });
    const n = F.note(s, 'Slots 2, 4, 5 read off (x_{2}, x_{4}, x_{5}) directly → unique representation, so u_{1}, u_{2}, u_{3} is a basis of U.');
    s.step('2B.3(a): Every v ∈ U writes uniquely as x<sub>2</sub>(3,1,0,0,0) + x<sub>4</sub>(0,0,7,1,0) + x<sub>5</sub>(0,0,0,0,1)', t => {
      F.say(t, n, 'Slots 2, 4, 5 read off (x_{2}, x_{4}, x_{5}) directly → unique representation, so u_{1}, u_{2}, u_{3} is a basis of U.');
    });
    s.step('2B.3(b): Adjoin e<sub>1</sub>=(1,0,0,0,0) and e<sub>3</sub>=(0,0,1,0,0) (the two constrained pivot slots)', t => {
      t.to(L, { e: 1 }, { dur: 0.9 });
      F.say(t, n, 'Unique decomposition of any (x_{1}, …, x_{5}): x_{2} u_{1} + x_{4} u_{2} + x_{5} u_{3} + (x_{1} − 3x_{2})e_{1} + (x_{3} − 7x_{4})e_{3}.');
    });
    s.step('2B.3(c): Set W = span(e<sub>1</sub>, e<sub>3</sub>) = {(a, 0, b, 0, 0) : a, b ∈ R}', t => {
      t.to(L, { w: 1 }, { dur: 0.9 });
      F.say(t, n, 'By proof of Theorem 2.33, R^{5} = U ⊕ W (check: (a,0,b,0,0) in U forces a = 3·0 = 0 and b = 7·0 = 0).');
    });
    s.step('2B.4(a): Solve 6z<sub>1</sub> = z<sub>2</sub> and z<sub>3</sub> = −2z<sub>4</sub> − 3z<sub>5</sub> in terms of free (z<sub>1</sub>, z<sub>4</sub>, z<sub>5</sub>) in C<sup>3</sup>', t => {
      t.to(L, { c: 1 }, { dur: 1.1 });
      F.say(t, n, 'v = z_{1}(1,6,0,0,0) + z_{4}(0,0,−2,1,0) + z_{5}(0,0,−3,0,1) uniquely (slots 1, 4, 5 give the coefficients).');
    });
    s.step('2B.4(b,c): Adjoin e<sub>2</sub>=(0,1,0,0,0) and e<sub>3</sub>=(0,0,1,0,0) (or e<sub>1</sub>, e<sub>3</sub>) to get a basis of C<sup>5</sup>', t => {
      t.to(L, { e2: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { w2: 1 }, { dur: 0.8 });
      F.say(t, n, 'With e_{2}, e_{3}: W = {(0, a, b, 0, 0) : a, b ∈ C} gives C^{5} = U ⊕ W, since U ∩ W = {0}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 2B.5 and 2B.6
  (function () {
    if (!document.getElementById('s-2b5-2b6-union-and-deg2-trap')) return;
    const s = new Scene('#s-2b5-2b6-union-and-deg2-trap');
    F.title(s, 'Exercises 2B.5-2B.6: a basis of U + W found inside U ∪ W, and a basis of P_3(F) with no degree 2');
    const Q = proj3([196, 272], 96);
    const G = plane({ x: 486, y: 82, w: 236, h: 214, xr: [-1.5, 1.5], yr: [-2.2, 3.2], equal: false, grid: false, ticks: { x: [-1, 1], y: [-2, 2] } });
    const fs = [[z => 1, 'p_{0} = 1', '0'], [z => z, 'p_{1} = z', '1'], [z => z * z * z + z * z, 'p_{2} = z^{3} + z^{2}', '3'], [z => z * z * z, 'p_{3} = z^{3}', '3']];
    const pc = [C.GREY_A, K.w, K.p, K.T];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2B.5 in R^3 with U = xy-plane, W = yz-plane
      fade(ctx, 0.55 + 0.45 * p.k5, () => {
        panel(ctx, 30, 52, 430, 420, { title: '2B.5: V = U + W, basis from U ∪ W', color: K.U });
        axes3(ctx, Q, 1.7, 0.3);
        poly(ctx, [Q(-0.2, -0.2, 0), Q(1.5, -0.2, 0), Q(1.5, 1.5, 0), Q(-0.2, 1.5, 0)], K.U, { fillAlpha: 0.16 });
        poly(ctx, [Q(0, -0.2, -0.2), Q(0, 1.5, -0.2), Q(0, 1.5, 1.6), Q(0, -0.2, 1.6)], K.w, { fillAlpha: 0.12 });
        tx(ctx, 'U', ...Q(1.5, 1.3, 0).map((v, i) => v + (i ? 16 : 0)), { size: 17, color: K.U });
        tx(ctx, 'W', ...Q(0, 1.35, 1.45), { size: 17, color: K.w });
        const O = Q(0, 0, 0);
        // v = u + w with u = (1, 0.5, 0) in U and w = (0, 0.5, 1.2) in W
        fade(ctx, p.v, () => {
          vec(ctx, ...O, ...Q(1, 0.5, 0), K.U, { width: 2.4, dash: [6, 4] });
          vec(ctx, ...Q(1, 0.5, 0), ...Q(1, 1, 1.2), K.w, { width: 2.4, dash: [6, 4] });
          vec(ctx, ...O, ...Q(1, 1, 1.2), K.hi, { width: 3 });
          tx(ctx, 'v = u + w', Q(1, 1, 1.2)[0], Q(1, 1, 1.2)[1] - 16, { size: 15, color: K.hi });
          tx(ctx, 'u', Q(0.5, 0.25, 0)[0] - 4, Q(0.5, 0.25, 0)[1] + 16, { size: 15, color: K.U });
          tx(ctx, 'w', Q(1, 0.75, 0.6)[0] + 12, Q(1, 0.75, 0.6)[1], { size: 15, color: K.w });
        });
        const vs = [[[1, 0, 0], 'u_{1}', K.v, [-14, 10]], [[0, 1, 0], 'u_{2}', K.v, [0, 16]], [[0, 1, 1], 'w_{1}', K.v, [12, -4]], [[0, 0, 1], 'w_{2}', K.v, [-14, 0]]];
        vs.forEach(([q, l, col, d], i) => {
          const dead = i === 3 ? p.trim : 0;
          fade(ctx, 1 - 0.6 * dead, () => {
            vec(ctx, ...O, ...Q(...q), dead > 0.5 ? K.bad : col, { width: 2.8 });
            tx(ctx, l, Q(...q)[0] + d[0], Q(...q)[1] + d[1], { size: 15, color: dead > 0.5 ? K.bad : col });
          });
        });
        // the list and its trimming
        tx(ctx, 'list', 120, 430, { size: 14, font: 'sans', color: C.GREY_B, align: 'right' });
        slots(ctx, 130, 414, ['u_{1}', 'u_{2}', 'w_{1}', 'w_{2}'], { cw: 50, ch: 32, gap: 6, color: i => (i < 2 ? K.U : K.w), textColor: i => (i === 3 && p.trim > 0.5 ? K.bad : C.WHITE) });
        fade(ctx, p.trim, () => {
          seg(ctx, 130 + 3 * 56 - 4, 450, 130 + 3 * 56 + 54, 410, K.bad, { width: 2.6 });
          sans(ctx, 'w₂ = w₁ - u₂ is redundant: drop it (2.30)', 245, 372, K.bad, { align: 'center' });
          sans(ctx, 'u₁, u₂, w₁ is a basis of V inside U ∪ W', 245, 394, K.s, { align: 'center' });
        });
        fade(ctx, 1 - p.trim, () => {
          sans(ctx, 'bases of U and of W, joined into one list,', 245, 372, C.GREY_A, { align: 'center' });
          sans(ctx, 'span U + W = V', 245, 394, C.GREY_A, { align: 'center' });
        });
      });

      // ---- right: 2B.6 in P_3(F)
      fade(ctx, 0.55 + 0.45 * p.k6, () => {
        panel(ctx, 476, 52, 454, 420, { title: '2B.6: no degree 2, still a basis of P₃(F)', color: K.p });
        G.draw(ctx);
        tx(ctx, 'z', G.x + G.w + 2, G.Y(0) - 12, { size: 14, color: C.GREY_B, align: 'right' });
        fade(ctx, 1 - 0.75 * p.diff, () => {
          fs.forEach(([f], i) => graph(ctx, G, f, -1.5, 1.5, pc[i], { width: 2.4 }));
        });
        fade(ctx, p.diff, () => {
          graph(ctx, G, fs[2][0], -1.5, 1.5, pc[2], { width: 2.4 });
          graph(ctx, G, fs[3][0], -1.5, 1.5, pc[3], { width: 2.4 });
          ctx.save(); ctx.beginPath(); ctx.rect(G.x, G.y, G.w, G.h); ctx.clip();
          for (let z = -1.4; z <= 1.41; z += 0.2) seg(ctx, G.X(z), G.Y(fs[3][0](z)), G.X(z), G.Y(fs[2][0](z)), K.hi, { width: 1.6 });
          ctx.restore();
          graph(ctx, G, z => z * z, -1.5, 1.5, K.hi, { width: 3 });
          tx(ctx, 'z^{2}', G.X(-1.3), G.Y(1.69) - 12, { size: 15, color: K.hi });
        });
        // degree list
        fs.forEach(([, l, d], i) => {
          const y = 100 + i * 30;
          tx(ctx, l, 738, y, { size: 14.5, color: pc[i], align: 'left' });
          sans(ctx, 'deg ' + d, 918, y, d === '3' ? C.GREY_B : C.GREY_A, { align: 'right' });
        });
        sans(ctx, 'degrees used:', 738, 226, C.GREY_A);
        slots(ctx, 742, 242, ['0', '1', '2', '3'], { cw: 38, ch: 28, gap: 6, size: 14, color: i => (i === 2 ? K.bad : K.p), textColor: i => (i === 2 ? K.bad : C.WHITE) });
        cross(ctx, 742 + 2 * 44 + 19, 256, K.bad);
        sans(ctx, 'none has degree 2', 738, 288, K.bad);
        seg(ctx, 488, 312, 918, 312, C.GREY_D, { width: 1 });
        // bottom: spanning (step 4) or independence (step 5)
        fade(ctx, p.diff * (1 - p.ind), () => {
          tx(ctx, 'p_{2} - p_{3} = (z^{3} + z^{2}) - z^{3} = z^{2}', 703, 340, { size: 16, color: K.hi });
          tx(ctx, 'a_{0} + a_{1}z + a_{2}z^{2} + a_{3}z^{3}', 703, 380, { size: 15.5, color: K.p });
          parts(ctx, mk('= #a_{0}#p_{0} + #a_{1}#p_{1} + #a_{2}#p_{2} + #(a_{3} - a_{2})#p_{3}', K.p), 703, 410, { size: 15.5, align: 'center' });
          sans(ctx, 'so p₀, p₁, p₂, p₃ spans P₃(F)', 703, 446, K.s, { align: 'center' });
        });
        fade(ctx, p.ind, () => {
          const mx = 560, my = 334;
          ['p_{0}', 'p_{1}', 'p_{2}', 'p_{3}'].forEach((l, c) => tx(ctx, l, mx + c * 38 + 19, my - 10, { size: 13.5, color: pc[c] }));
          ['1', 'z', 'z^{2}', 'z^{3}'].forEach((l, r) => tx(ctx, l, mx - 12, my + r * 27 + 14, { size: 14, color: K.p, align: 'right' }));
          F.matrix(ctx, mx, my, [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '1', '0'], ['0', '0', '1', '1']], {
            cw: 38, ch: 27, size: 15, color: (r, c) => (r === 3 && c === 2 ? K.hi : C.WHITE), bg: (r, c) => (r === 3 && c >= 2 ? K.hi : null),
          });
          const eq = [['c_{0} = 0', 1], ['c_{1} = 0', 2], ['c_{2} = 0', 3], ['c_{2} + c_{3} = 0 ⇒ c_{3} = 0', 4]];
          eq.forEach(([str, k], i) => fade(ctx, F.clamp(p.chain * 4 - i), () => tx(ctx, str, 736, my + i * 27 + 14, { size: 15, color: i === 3 ? K.hi : K.s, align: 'left' })));
          sans(ctx, 'coefficients of c₀p₀ + c₁p₁ + c₂p₂ + c₃p₃ = 0', 703, 456, C.GREY_A, { align: 'center', size: 13 });
        });
      });
    }, { k5: 1, v: 0, trim: 0, k6: 0, diff: 0, ind: 0, chain: 0 });
    const n = F.note(s, 'Pick basis u_{1}, …, u_{j} of U and basis w_{1}, …, w_{k} of W (2.31); every vector in V = U + W combines them.');
    s.step('2B.5 Step 1: V is finite-dimensional, so subspaces U and W are finite-dimensional (2.25)', t => {
      F.say(t, n, 'Pick basis u_{1}, …, u_{j} of U and basis w_{1}, …, w_{k} of W (2.31); every vector in V = U + W combines them.');
    });
    s.step('2B.5 Step 2: Any v ∈ V = U + W writes as u + w = (sum a<sub>r</sub> u<sub>r</sub>) + (sum b<sub>s</sub> w<sub>s</sub>)', t => {
      t.to(L, { v: 1 }, { dur: 0.9 });
      t.then(0.2);
      t.to(L, { trim: 1 }, { dur: 0.7 });
      F.say(t, n, 'So u_{1}, …, u_{j}, w_{1}, …, w_{k} spans V; Theorem 2.30 discards redundant entries → a basis of V inside U ∪ W.');
    });
    s.step('2B.6 Verdict: false. Consider p<sub>0</sub>(z)=1, p<sub>1</sub>(z)=z, p<sub>2</sub>(z)=z<sup>3</sup>+z<sup>2</sup>, p<sub>3</sub>(z)=z<sup>3</sup> in P<sub>3</sub>(F)', t => {
      t.to(L, { k5: 0, k6: 1 }, { dur: 0.8 });
      F.say(t, n, 'Check degrees: deg p_{0} = 0, deg p_{1} = 1, deg p_{2} = 3, deg p_{3} = 3 → none of them has degree 2.');
    });
    s.step('2B.6 Spanning proof: subtract p<sub>2</sub> − p<sub>3</sub> = (z<sup>3</sup> + z<sup>2</sup>) − z<sup>3</sup> = z<sup>2</sup>', t => {
      t.to(L, { diff: 1 }, { dur: 1 });
      F.say(t, n, 'Any a_{0} + a_{1} z + a_{2} z^{2} + a_{3} z^{3} = a_{0} p_{0} + a_{1} p_{1} + a_{2} p_{2} + (a_{3} − a_{2}) p_{3}.');
    });
    s.step('2B.6 Independence proof: c<sub>0</sub> + c<sub>1</sub> z + c<sub>2</sub> z<sup>2</sup> + (c<sub>2</sub> + c<sub>3</sub>) z<sup>3</sup> = 0 ⇒ c<sub>0</sub>=c<sub>1</sub>=c<sub>2</sub>=0 ⇒ c<sub>3</sub> = 0', t => {
      t.to(L, { ind: 1 }, { dur: 0.7 });
      t.to(L, { chain: 1 }, { dur: 1.4 });
      F.say(t, n, 'Thus 1, z, z^{3} + z^{2}, z^{3} is a genuine basis of P_{3}(F) containing no polynomial of degree 2.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 2B.7, 2B.8, 2B.9
  (function () {
    if (!document.getElementById('s-2b7-2b9-sum-transforms-and-2b8')) return;
    const s = new Scene('#s-2b7-2b9-sum-transforms-and-2b8');
    F.title(s, 'Exercises 2B.7-2B.9: adjacent sums, a counterexample in F^4, and prefix sums');
    const P = plane({ x: 506, y: 282, w: 176, h: 184, xr: [-0.45, 1.6], yr: [-0.45, 1.6], ticks: {} });
    const M7 = [['1', '0', '0', '0'], ['1', '1', '0', '0'], ['0', '1', '1', '0'], ['0', '0', '1', '1']];
    const M9 = [['1', '1', '1', '1'], ['0', '1', '1', '1'], ['0', '0', '1', '1'], ['0', '0', '0', '1']];
    const mat = (ctx, M, cl, rl, col) => {
      const mx = 106, my = 112;
      cl.forEach((l, c) => tx(ctx, l, mx + c * 42 + 21, my - 14, { size: 14.5, color: col }));
      rl.forEach((l, r) => tx(ctx, l, mx - 14, my + r * 34 + 17, { size: 14.5, color: K.v, align: 'right' }));
      F.matrix(ctx, mx, my, M, { cw: 42, ch: 34, size: 16, color: (r, c) => (M[r][c] === '1' ? K.hi : C.GREY_C) });
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the sum transforms
      fade(ctx, 0.55 + 0.45 * Math.max(p.k7, p.m9), () => {
        panel(ctx, 30, 52, 440, 420, { color: p.m9 > 0.5 ? K.s : K.v });
        fade(ctx, 1 - p.m9, () => {
          tx(ctx, '2B.7: columns are the u_{k} in v-coordinates', 250, 74, { size: 14.5, font: 'sans', color: K.v, bold: true });
          mat(ctx, M7, ['u_{1}', 'u_{2}', 'u_{3}', 'u_{4}'], ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'], K.T);
          ['u_{1} = v_{1} + v_{2}', 'u_{2} = v_{2} + v_{3}', 'u_{3} = v_{3} + v_{4}', 'u_{4} = v_{4}'].forEach((l, i) =>
            tx(ctx, l, 306, 129 + i * 34, { size: 15, color: K.T, align: 'left' }));
          seg(ctx, 44, 270, 456, 270, C.GREY_D, { width: 1 });
          // step 1: independence chain
          fade(ctx, 1 - p.sp, () => {
            sans(ctx, 'v-coordinates of a₁u₁ + a₂u₂ + a₃u₃ + a₄u₄:', 250, 290, C.GREY_A, { align: 'center' });
            slots(ctx, 70, 306, ['a_{1}', 'a_{1}+a_{2}', 'a_{2}+a_{3}', 'a_{3}+a_{4}'], { cw: 76, ch: 34, gap: 8, color: K.v, textColor: () => K.s });
            tx(ctx, '= 0', 418, 323, { size: 16, color: K.hi });
            const ch = ['a_{1} = 0', 'a_{2} = 0', 'a_{3} = 0', 'a_{4} = 0'];
            ch.forEach((l, i) => fade(ctx, F.clamp(p.chain * 4 - i), () => {
              tx(ctx, l, 92 + i * 96, 380, { size: 15.5, color: K.s });
              if (i) tx(ctx, '⇒', 44 + i * 96, 380, { size: 16, color: K.hi });
            }));
            fade(ctx, F.clamp(p.chain * 4 - 3), () => sans(ctx, 'read left to right: only the zero combination', 250, 418, K.s, { align: 'center' }));
            sans(ctx, 'v₁, ..., v₄ is a basis, so each coordinate must be 0', 250, 446, C.GREY_B, { align: 'center', size: 13 });
          });
          // step 2: back substitution
          fade(ctx, p.sp, () => {
            sans(ctx, 'solve from the bottom up:', 250, 292, C.GREY_A, { align: 'center' });
            const rows = ['v_{4} = u_{4}', 'v_{3} = u_{3} - u_{4}', 'v_{2} = u_{2} - u_{3} + u_{4}', 'v_{1} = u_{1} - u_{2} + u_{3} - u_{4}'];
            rows.forEach((l, i) => tx(ctx, l, 110, 324 + i * 32, { size: 16, color: i === 3 ? K.hi : K.v, align: 'left' }));
            sans(ctx, 'every vₖ, hence', 342, 356, C.GREY_A);
            sans(ctx, 'every vector of V,', 342, 376, C.GREY_A);
            sans(ctx, 'is in span(u₁, ..., u₄)', 342, 396, K.s);
          });
        });
        // 2B.9: prefix sums
        fade(ctx, p.m9, () => {
          tx(ctx, '2B.9: columns are the w_{k} in v-coordinates', 250, 74, { size: 14.5, font: 'sans', color: K.s, bold: true });
          mat(ctx, M9, ['w_{1}', 'w_{2}', 'w_{3}', 'w_{4}'], ['v_{1}', 'v_{2}', 'v_{3}', 'v_{4}'], K.s);
          tx(ctx, 'w_{k} = v_{1} + ... + v_{k}', 306, 146, { size: 15.5, color: K.s, align: 'left' });
          tx(ctx, 'v_{1} = w_{1}', 306, 186, { size: 15.5, color: K.v, align: 'left' });
          tx(ctx, 'v_{k} = w_{k} - w_{k-1}', 306, 214, { size: 15.5, color: K.v, align: 'left' });
          sans(ctx, '(drawn for m = 4)', 306, 246, C.GREY_C, { size: 13 });
          seg(ctx, 44, 270, 456, 270, C.GREY_D, { width: 1 });
          sans(ctx, '2A.3:  span(v₁, ..., vₘ) = span(w₁, ..., wₘ)', 60, 306, K.v);
          sans(ctx, '2A.14: v₁, ..., vₘ independent', 60, 340, K.v);
          sans(ctx, 'exactly when w₁, ..., wₘ is independent', 112, 362, K.v);
          sans(ctx, 'basis = spans V and independent, so', 60, 404, C.GREY_A);
          sans(ctx, 'v₁, ..., vₘ is a basis ⇔ w₁, ..., wₘ is a basis', 60, 430, K.hi, { bold: true });
        });
      });

      // ---- right: 2B.8 in F^4
      fade(ctx, 0.55 + 0.45 * p.k8, () => {
        panel(ctx, 486, 52, 444, 420, { title: '2B.8: v₁, v₂ ∈ U and v₃, v₄ ∉ U is not enough', color: K.bad });
        tx(ctx, 'U = {(x_{1}, x_{2}, t, t)} = span(e_{1}, e_{2}, e_{3} + e_{4})', 708, 92, { size: 14.5, color: K.U });
        const R = [['e_{1}', ['1', '0', '0', '0'], 1], ['e_{2}', ['0', '1', '0', '0'], 1], ['e_{3}', ['0', '0', '1', '0'], 0], ['e_{4}', ['0', '0', '0', '1'], 0], ['e_{3} + e_{4}', ['0', '0', '1', '1'], 2]];
        R.forEach(([l, vals, inU], i) => {
          const y = 108 + i * 32, a = i === 4 ? p.both : 1;
          fade(ctx, a, () => {
            tx(ctx, l, 596, y + 14, { size: 14.5, color: inU === 2 ? K.hi : K.v, align: 'right' });
            slots(ctx, 606, y, vals, { cw: 32, ch: 27, gap: 5, size: 14, color: inU === 2 ? K.hi : K.v });
            fade(ctx, p.k8, () => {
              const col = inU ? K.s : K.bad;
              (inU ? check : cross)(ctx, 768, y + 14, col);
              sans(ctx, inU ? 'in U' : 'not in U (x₃ ≠ x₄)', 782, y + 14, col, { size: 13 });
            });
          });
        });
        // the (x_3, x_4) coordinate plane
        P.draw(ctx);
        tx(ctx, 'x_{3}', P.x + P.w - 2, P.Y(0) + 16, { size: 14, color: C.GREY_B, align: 'right' });
        tx(ctx, 'x_{4}', P.X(0) + 8, P.y + 8, { size: 14, color: C.GREY_B, align: 'left' });
        ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
        seg(ctx, P.X(-0.45), P.Y(-0.45), P.X(1.6), P.Y(1.6), K.U, { width: 4 });
        ctx.restore();
        tx(ctx, 'U: x_{3} = x_{4}', P.X(1.55), P.Y(0.45), { size: 13.5, color: K.U, align: 'right' });
        const O = [P.X(0), P.Y(0)];
        vec(ctx, ...O, P.X(1), P.Y(0), K.bad, { width: 2.8 }); tx(ctx, 'e_{3}', P.X(1) + 2, P.Y(0) + 16, { size: 14, color: K.bad });
        vec(ctx, ...O, P.X(0), P.Y(1), K.bad, { width: 2.8 }); tx(ctx, 'e_{4}', P.X(0) - 8, P.Y(1), { size: 14, color: K.bad, align: 'right' });
        fade(ctx, p.both, () => {
          vec(ctx, ...O, P.X(1), P.Y(1), K.hi, { width: 3 });
          tx(ctx, '(0, 0, 1, 1)', P.X(1) + 6, P.Y(1) + 14, { size: 13.5, color: K.hi, align: 'left' });
          dot(ctx, ...O, K.hi, 5.5);
        });
        fade(ctx, p.both, () => {
          sans(ctx, 'span(e₁, e₂) = {(x₁, x₂, 0, 0)}', 700, 300, K.v);
          sans(ctx, 'meets this plane only at 0,', 700, 322, C.GREY_A);
          sans(ctx, 'so it misses (0, 0, 1, 1) ∈ U', 700, 344, K.hi);
          sans(ctx, 'e₁, e₂ is not a basis of U', 700, 380, K.bad, { bold: true });
          sans(ctx, '(dim U = 3)', 700, 404, C.GREY_B);
        });
        sans(ctx, 'drawn: the slice x₁ = x₂ = 0', 700, 442, C.GREY_C, { size: 13 });
      });
    }, { k7: 1, chain: 1, sp: 0, k8: 0, both: 0, m9: 0 });
    const n = F.note(s, 'Basis v_{1}, …, v_{4} forces a_{1} = 0 ⇒ a_{2} = 0 ⇒ a_{3} = 0 ⇒ a_{4} = 0.');
    s.step('2B.7 Independence: a<sub>1</sub> v<sub>1</sub> + (a<sub>1</sub>+a<sub>2</sub>)v<sub>2</sub> + (a<sub>2</sub>+a<sub>3</sub>)v<sub>3</sub> + (a<sub>3</sub>+a<sub>4</sub>)v<sub>4</sub> = 0', t => {
      t.set(L, { chain: 0 }); t.to(L, { chain: 1 }, { dur: 1.4 });
      F.say(t, n, 'Basis v_{1}, …, v_{4} forces a_{1} = 0 ⇒ a_{2} = 0 ⇒ a_{3} = 0 ⇒ a_{4} = 0.');
    });
    s.step('2B.7 Spanning: let u<sub>1</sub>=v<sub>1</sub>+v<sub>2</sub>, u<sub>2</sub>=v<sub>2</sub>+v<sub>3</sub>, u<sub>3</sub>=v<sub>3</sub>+v<sub>4</sub>, u<sub>4</sub>=v<sub>4</sub>', t => {
      t.to(L, { sp: 1 }, { dur: 0.9 });
      F.say(t, n, 'v_{4} = u_{4}, v_{3} = u_{3} − u_{4}, v_{2} = u_{2} − u_{3} + u_{4}, v_{1} = u_{1} − u_{2} + u_{3} − u_{4}.');
    });
    s.step('2B.8 Verdict: false. Take V = F<sup>4</sup> with standard basis e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>, e<sub>4</sub>', t => {
      t.to(L, { k7: 0, k8: 1 }, { dur: 0.9 });
      F.say(t, n, 'Define U = {(x_{1}, x_{2}, t, t) : x_{1}, x_{2}, t ∈ F} = span(e_{1}, e_{2}, e_{3} + e_{4}).');
    });
    s.step('2B.8 Check hypotheses: e<sub>1</sub>=(1,0,0,0) in U, e<sub>2</sub>=(0,1,0,0) in U, while e<sub>3</sub>=(0,0,1,0) and e<sub>4</sub>=(0,0,0,1) are not in U', t => {
      t.to(L, { both: 1 }, { dur: 0.9 });
      F.say(t, n, 'Yet span(e_{1}, e_{2}) = {(x_{1}, x_{2}, 0, 0)} misses (0, 0, 1, 1) in U → e_{1}, e_{2} is not a basis of U.');
    });
    s.step('2B.9 One-line synthesis: by 2A.3, span(v<sub>1</sub>, …, v<sub>m</sub>) = span(w<sub>1</sub>, …, w<sub>m</sub>) (so v spans V ⇔ w spans V)', t => {
      t.to(L, { k8: 0.3, m9: 1 }, { dur: 1 });
      F.say(t, n, 'And by 2A.14, v_{1}, …, v_{m} is independent ⇔ w_{1}, …, w_{m} is independent → w_{1}, …, w_{m} is a basis of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 2B.10 and 2B.11
  (function () {
    if (!document.getElementById('s-2b10-2b11-directsum-complexif')) return;
    const s = new Scene('#s-2b10-2b11-directsum-complexif');
    F.title(s, 'Exercises 2B.10-2B.11: bases across a direct sum, and a real basis as a basis of V_C');
    const Q = proj3([196, 318], 112);
    const Pr = plane({ x: 484, y: 92, w: 206, h: 196, xr: [-0.9, 3.1], yr: [-1.9, 1.9], ticks: {} });
    const Pi = plane({ x: 710, y: 92, w: 206, h: 196, xr: [-0.9, 3.1], yr: [-1.9, 1.9], ticks: {} });
    const v1 = [1, 0], v2 = [0.5, 1];
    const comb = (a, b) => [a * v1[0] + b * v2[0], a * v1[1] + b * v2[1]];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 2B.10 in R^3, U = xy-plane, W = span(w_1), w_1 = (0.5, 0.5, 1)
      fade(ctx, 0.55 + 0.45 * p.k10, () => {
        panel(ctx, 30, 52, 432, 420, { title: '2B.10: V = U ⊕ W', color: K.U });
        axes3(ctx, Q, 1.8, 0.3);
        poly(ctx, [Q(-0.3, -0.3, 0), Q(1.6, -0.3, 0), Q(1.6, 1.7, 0), Q(-0.3, 1.7, 0)], K.U, { fillAlpha: 0.16 });
        tx(ctx, 'U', ...Q(1.6, 1.55, 0).map((v, i) => v + (i ? 16 : 0)), { size: 17, color: K.U });
        const w1 = [0.5, 0.5, 1];
        seg(ctx, ...Q(-0.25, -0.25, -0.5), ...Q(0.8, 0.8, 1.6), K.w, { width: 3.4 });
        tx(ctx, 'W', ...Q(0.8, 0.8, 1.6).map((v, i) => v + (i ? -12 : 0)), { size: 17, color: K.w });
        const O = Q(0, 0, 0);
        // step 1: v = u + w with u = 1u_1 + 0.8u_2 and w = 1.2w_1
        fade(ctx, p.sp * (1 - p.ind), () => {
          const u = [1, 0.8, 0], w = [0.6, 0.6, 1.2], v = [1.6, 1.4, 1.2];
          seg(ctx, ...Q(1, 0, 0), ...Q(...u), K.s, { dash: [4, 4], width: 1.3 });
          seg(ctx, ...Q(0, 0.8, 0), ...Q(...u), K.s, { dash: [4, 4], width: 1.3 });
          vec(ctx, ...O, ...Q(...u), K.U, { width: 2.6 });
          vec(ctx, ...Q(...u), ...Q(...v), K.w, { width: 2.6 });
          vec(ctx, ...O, ...Q(...v), K.hi, { width: 3 });
          tx(ctx, 'u = 1u_{1} + 0.8u_{2}', Q(...u)[0] + 4, Q(...u)[1] + 18, { size: 14, color: K.U, align: 'left' });
          tx(ctx, 'w = 1.2w_{1}', Q(1.3, 1.1, 0.6)[0] + 10, Q(1.3, 1.1, 0.6)[1] - 10, { size: 14, color: K.w, align: 'left' });
          tx(ctx, 'v = u + w', Q(...v)[0] + 8, Q(...v)[1] - 8, { size: 15, color: K.hi, align: 'left' });
        });
        // step 2: a nonzero U-part could only be cancelled by a W-part equal to its negative
        fade(ctx, p.ind, () => {
          const x = [1, 1.2, 0];
          vec(ctx, ...O, ...Q(...x), K.U, { width: 2.6 });
          vec(ctx, ...O, ...Q(-1, -1.2, 0), K.bad, { width: 2.2, dash: [5, 4] });
          tx(ctx, 'x ∈ U', Q(...x)[0] + 8, Q(...x)[1] - 8, { size: 14, color: K.U, align: 'left' });
          tx(ctx, '-x ∉ W', Q(-1, -1.2, 0)[0] - 6, Q(-1, -1.2, 0)[1] - 8, { size: 14, color: K.bad, align: 'right' });
          dot(ctx, ...O, K.hi, 6);
          tx(ctx, 'U ∩ W = {0}', O[0] + 44, O[1] - 40, { size: 14.5, color: K.hi, align: 'left' });
        });
        vec(ctx, ...O, ...Q(1, 0, 0), K.v, { width: 2.8 }); tx(ctx, 'u_{1}', Q(1, 0, 0)[0] - 16, Q(1, 0, 0)[1] + 4, { size: 15, color: K.v });
        vec(ctx, ...O, ...Q(0, 1, 0), K.v, { width: 2.8 }); tx(ctx, 'u_{2}', Q(0, 1, 0)[0] + 2, Q(0, 1, 0)[1] + 16, { size: 15, color: K.v });
        vec(ctx, ...O, ...Q(...w1), K.v, { width: 2.8 }); tx(ctx, 'w_{1}', Q(...w1)[0] - 12, Q(...w1)[1] - 6, { size: 15, color: K.v, align: 'right' });
        // text under the picture
        fade(ctx, 1 - p.ind, () => {
          sans(ctx, 'u₁, ..., uₘ, w₁, ..., wₙ spans V:', 246, 434, C.GREY_A, { align: 'center' });
          sans(ctx, 'expand u and w in their bases', 246, 456, C.GREY_A, { align: 'center' });
        });
        fade(ctx, p.ind, () => {
          sans(ctx, 'a combination = 0 splits as x + y = 0, x ∈ U, y ∈ W;', 246, 434, C.GREY_A, { align: 'center', size: 13 });
          sans(ctx, 'by 1.45, x = y = 0, so every aⱼ and bₖ is 0', 246, 456, K.s, { align: 'center', size: 13 });
        });
      });

      // ---- right: 2B.11, V_C as pairs (u, w)
      fade(ctx, 0.55 + 0.45 * p.k11, () => {
        panel(ctx, 476, 52, 454, 420, { title: '2B.11: u + iw in V_C is a pair (u, w) in V × V', color: K.T });
        [[Pr, 'real part u ∈ V', K.v], [Pi, 'imaginary part w ∈ V', K.w]].forEach(([P, lab, col], j) => {
          P.draw(ctx);
          sans(ctx, lab, P.x + P.w / 2, P.y + P.h + 14, col, { align: 'center', size: 13 });
          const O = [P.X(0), P.Y(0)];
          // basis v_1, v_2 of the real space V, the same in both copies
          vec(ctx, ...O, P.X(v1[0]), P.Y(v1[1]), C.GREY_B, { width: 2 });
          vec(ctx, ...O, P.X(v2[0]), P.Y(v2[1]), C.GREY_B, { width: 2 });
          tx(ctx, 'v_{1}', P.X(1) - 6, P.Y(0) + 14, { size: 13.5, color: C.GREY_A });
          tx(ctx, 'v_{2}', P.X(0.5) - 10, P.Y(1) - 4, { size: 13.5, color: C.GREY_A, align: 'right' });
          // c_1 = 2 + i on v_1: 2v_1 real, 1v_1 imaginary
          const a1 = [2, 1][j], a2 = [1, -1.5][j];
          fade(ctx, p.one * (1 - p.sum), () => {
            vec(ctx, ...O, P.X(a1), P.Y(0), col, { width: 3 });
            tx(ctx, `${a1}v_{1}`, P.X(a1), P.Y(0) - 14, { size: 14, color: col });
          });
          fade(ctx, p.sum, () => {
            const A = comb(a1, 0), B = comb(a1, a2);
            vec(ctx, ...O, P.X(A[0]), P.Y(A[1]), col, { width: 2, dash: [5, 4] });
            vec(ctx, P.X(A[0]), P.Y(A[1]), P.X(B[0]), P.Y(B[1]), col, { width: 2, dash: [5, 4] });
            vec(ctx, ...O, P.X(B[0]), P.Y(B[1]), col, { width: 3.2 });
            const lab2 = j ? 'w = v_{1} - 1.5v_{2}' : 'u = 2v_{1} + v_{2}';
            tx(ctx, lab2, P.X(B[0]) + (j ? 8 : -4), P.Y(B[1]) + (j ? 4 : -14), { size: 13.5, color: col, align: j ? 'left' : 'center' });
          });
        });
        // formulas
        fade(ctx, 1 - p.sum, () => {
          tx(ctx, 'c_{k}(v_{k} + i0) = a_{k}v_{k} + i(b_{k}v_{k})', 703, 334, { size: 15.5, color: K.T });
          fade(ctx, p.one, () => {
            tx(ctx, 'c_{1} = 2 + i:  (2 + i)v_{1} = 2v_{1} + i(1v_{1})', 703, 366, { size: 15, color: K.s });
            sans(ctx, '(Exercise 1B.8 with u = v₁, w = 0)', 703, 394, C.GREY_B, { align: 'center' });
          });
        });
        fade(ctx, p.sum * (1 - p.uniq), () => {
          tx(ctx, 'c_{1} = 2 + i,   c_{2} = 1 - 1.5i', 703, 334, { size: 15.5, color: K.s });
          tx(ctx, 'c_{1}v_{1} + c_{2}v_{2} = (2v_{1} + v_{2}) + i(v_{1} - 1.5v_{2})', 703, 366, { size: 15, color: K.T });
          sans(ctx, 'real parts build u, imaginary parts build w', 703, 396, C.GREY_A, { align: 'center' });
        });
        fade(ctx, p.uniq, () => {
          const rows = [['k', 'c_{k}', 'a_{k}', 'b_{k}'], ['1', '2 + i', '2', '1'], ['2', '1 - 1.5i', '1', '-1.5']];
          const xs = [590, 660, 740, 810];
          rows.forEach((r, i) => r.forEach((c, j) => tx(ctx, c, xs[j], 324 + i * 24, { size: 14.5, color: i === 0 ? C.GREY_B : [C.GREY_A, K.s, K.v, K.w][j] })));
          seg(ctx, 570, 336, 836, 336, C.GREY_D, { width: 1 });
          sans(ctx, 'u and w fix the real aₖ and bₖ (2.28 in V),', 703, 394, C.GREY_A, { align: 'center' });
          sans(ctx, 'so each cₖ = aₖ + ibₖ is unique', 703, 414, C.GREY_A, { align: 'center' });
          tx(ctx, 'v_{1}, ..., v_{n} is a basis of V_{C} over C (2.28)', 703, 442, { size: 15, color: K.hi });
          tx(ctx, 'dim_{C} V_{C} = dim_{R} V = n', 703, 463, { size: 15, color: K.s });
        });
      });
    }, { k10: 1, sp: 1, ind: 0, k11: 0, one: 0, sum: 0, uniq: 0 });
    const n = F.note(s, 'Expanding u = sum a_{j} u_{j} and w = sum b_{k} w_{k} expresses v ∈ span(u_{1}, …, u_{m}, w_{1}, …, w_{n}).');
    s.step('2B.10 Spanning: every v ∈ V = U ⊕ W splits as u + w with u ∈ U, w ∈ W', t => {
      t.set(L, { sp: 0 }); t.to(L, { sp: 1 }, { dur: 1 });
      F.say(t, n, 'Expanding u = sum a_{j} u_{j} and w = sum b_{k} w_{k} expresses v ∈ span(u_{1}, …, u_{m}, w_{1}, …, w_{n}).');
    });
    s.step('2B.10 Independence: suppose (a<sub>1</sub> u<sub>1</sub> + ⋯ + a<sub>m</sub> u<sub>m</sub>) + (b<sub>1</sub> w<sub>1</sub> + ⋯ + b<sub>n</sub> w<sub>n</sub>) = 0', t => {
      t.to(L, { ind: 1 }, { dur: 0.9 });
      F.say(t, n, 'First bracket lies in U, second in W; by 1.45 (V = U ⊕ W), both brackets are 0, so all a_{j}, b_{k} = 0.');
    });
    s.step('2B.11 Recall Exercise 1B.8: elements of V<sub>C</sub> are formal pairs u + i w (u, w ∈ V), identified with pairs (u, w) in V × V', t => {
      t.to(L, { k10: 0, k11: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { one: 1 }, { dur: 0.8 });
      F.say(t, n, 'For scalars c_{k} = a_{k} + i b_{k} ∈ C (a_{k}, b_{k} ∈ R), c_{k}(v_{k} + i 0) = a_{k} v_{k} + i (b_{k} v_{k}).');
    });
    s.step('2B.11 Summing over k = 1, …, n: sum (a<sub>k</sub> + i b<sub>k</sub>) v<sub>k</sub> = (sum a<sub>k</sub> v<sub>k</sub>) + i (sum b<sub>k</sub> v<sub>k</sub>)', t => {
      t.to(L, { sum: 1 }, { dur: 1 });
      F.say(t, n, 'By Result 2.28 on real V, u = sum a_{k} v_{k} and w = sum b_{k} v_{k} determine the real a_{k} and b_{k} uniquely.');
    });
    s.step('2B.11 Therefore every u + i w ∈ V<sub>C</sub> has a unique complex representation sum c<sub>k</sub> v<sub>k</sub>', t => {
      t.to(L, { uniq: 1 }, { dur: 0.8 });
      F.say(t, n, 'By Result 2.28 on complex V_{C}, v_{1}, …, v_{n} is a basis of V_{C} over C.');
    });
    s.done();
  })();
})();
