/* Axler, Linear Algebra Done Right 4e, ch01x2 (Exercises 1B.1-1B.8) - animated scenes drawn with assets/fig.js. */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, fade, clamp } = F;
  // Colour key of the book: vector blue, codomain teal, scalar green, map gold, subspace purple,
  // eigenvalue pink, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, eig: C.PINK, bad: C.RED, hi: C.YELLOW };
  const sans = (o = {}) => Object.assign({ font: 'sans', size: 13.5 }, o);

  // Arc above (h > 0) or below (h < 0) a horizontal line at height y, from xa to xb, drawn to fraction u.
  function arc(ctx, xa, xb, y, h, color, u, o = {}) {
    if (u <= 0.001) return;
    const bend = xb > xa ? -h : h;
    bow(ctx, xa, y, xb, y, color, Object.assign({ bend, u, width: 2.2, head: 8 }, o));
  }
  // A short yellow ring round a point (a highlight).
  const ring = (ctx, x, y, r = 11) => dot(ctx, x, y, K.hi, r, { hollow: true });
  // Lines of text revealed one by one as k goes 0 -> 1.
  function reveal(ctx, k, rows, fn) {
    const n = rows.length;
    rows.forEach((r, i) => fade(ctx, clamp(k * n - i), () => fn(r, i)));
  }

  // ---------------------------------------------------------------- Scene 1: 1B.1-1B.3
  (function () {
    if (!document.getElementById('s-1b1-1b3-abstract-identities')) return;
    const s = new Scene('#s-1b1-1b3-abstract-identities');
    F.title(s, 'Exercises 1B.1-1B.3: three deductions that hold in every vector space V (pictured in the plane)');
    // panel 1: v = (2, 1), -v = (-2, -1)
    const P1 = plane({ x: 45, y: 92, w: 260, h: 200, xr: [-3, 3], yr: [-2, 2] });
    // panel 3: v = (1, 2), w = (4, -1), x = (w - v)/3 = (1, -1)
    const P3 = plane({ x: 652, y: 92, w: 266, h: 214, xr: [-0.6, 4.6], yr: [-1.6, 2.6] });
    // panel 2: the scalar line F (real part), t in [-3, 3]
    const SX = t => 480 + t * 38, SY = 140;
    const L = F.layer(s, (ctx, p) => {
      // ---- 1B.1
      fade(ctx, 0.55 + 0.45 * p.k1, () => {
        panel(ctx, 30, 56, 290, 410, { title: '1B.1: -(-v) = v', color: K.v });
        P1.draw(ctx);
        const O = [P1.X(0), P1.Y(0)];
        vec(ctx, ...O, P1.X(2), P1.Y(1), K.v); tx(ctx, 'v', P1.X(1.5), P1.Y(1.05) - 12, { color: K.v, size: 16 });
        vec(ctx, ...O, P1.X(-2), P1.Y(-1), K.bad); tx(ctx, '-v', P1.X(-2) - 6, P1.Y(-1) + 14, { color: K.bad, size: 16, align: 'right' });
        // (-v) + v: walk along -v, then along v, back to 0
        bow(ctx, P1.X(-2), P1.Y(-1), O[0], O[1], K.v, { bend: 26, u: p.a1, dash: [5, 4], width: 2.2, head: 9 });
        fade(ctx, p.a1, () => tx(ctx, '+ v', P1.X(-0.7), P1.Y(-1.3), { color: K.v, size: 14.5 }));
        fade(ctx, (p.a1 - 0.7) * 3.3, () => {
          dot(ctx, ...O, K.hi, 5);
          tx(ctx, '(-v) + v = 0', P1.X(-1.2), P1.Y(0.9), { color: K.hi, size: 14.5 });
          ring(ctx, P1.X(2), P1.Y(1));
          tx(ctx, '-(-v)', P1.X(2) - 2, P1.Y(1) + 22, { color: K.hi, size: 14.5 });
        });
        const y0 = 318;
        tx(ctx, '(-v) + v = v + (-v) = 0', 175, y0, { size: 15, color: C.GREY_A });
        tx(ctx, 'so v is an additive inverse of -v;', 175, y0 + 26, sans({ color: C.GREY_A }));
        tx(ctx, 'inverses are unique (1.27):', 175, y0 + 48, sans({ color: C.GREY_A }));
        tx(ctx, '-(-v) = v', 175, y0 + 76, { size: 17, color: K.hi });
        tx(ctx, 'or by 1.32: (-1)((-1)v)', 175, y0 + 106, sans({ color: C.GREY_B, size: 13 }));
        tx(ctx, '= ((-1)(-1))v = 1v = v', 175, y0 + 126, sans({ color: C.GREY_B, size: 13 }));
      });
      // ---- 1B.2
      fade(ctx, 0.55 + 0.45 * p.k2, () => {
        panel(ctx, 335, 56, 290, 410, { title: '1B.2: av = 0 forces a = 0 or v = 0', color: K.s });
        tx(ctx, 'scalars a in F', 480, 104, sans({ color: K.s }));
        seg(ctx, SX(-3.2), SY, SX(3.2), SY, C.GREY_B, { width: 1.5 });
        for (let t = -3; t <= 3; t++) { seg(ctx, SX(t), SY - 5, SX(t), SY + 5, C.GREY_C, { width: 1.2 }); tx(ctx, String(t), SX(t), SY + 17, sans({ size: 13, color: C.GREY_C })); }
        // case a = 0
        fade(ctx, 0.4 + 0.6 * p.case, () => {
          dot(ctx, SX(0), SY, K.hi, 6);
          tx(ctx, 'a = 0: done', SX(0), SY - 18, sans({ color: K.hi }));
        });
        // case a != 0, e.g. a = 2 with 1/a = 1/2
        fade(ctx, p.case, () => {
          dot(ctx, SX(2), SY, K.s, 6); dot(ctx, SX(0.5), SY, K.s, 5, { hollow: true });
          arc(ctx, SX(2), SX(0.5), SY + 26, -22, K.s, 1);
          tx(ctx, 'a = 2', SX(2) + 4, SY - 18, sans({ color: K.s }));
          tx(ctx, '1/a = 1/2', SX(1.25), SY + 58, sans({ color: K.s }));
          tx(ctx, 'every a ≠ 0 has an inverse 1/a in F', 480, 222, sans({ color: C.GREY_A, size: 13 }));
        });
        // the chain of equalities
        const rows = [
          ['v', '', K.v],
          ['= 1v', '1.20: 1v = v', K.v],
          ['= ((1/a)a)v', '(1/a)a = 1', K.s],
          ['= (1/a)(av)', '1.20: (bc)v = b(cv)', K.s],
          ['= (1/a)0', 'hypothesis av = 0', K.bad],
          ['= 0', '1.31: b0 = 0', K.hi]
        ];
        reveal(ctx, p.chain, rows, ([e, why, col], i) => {
          const y = 256 + i * 30;
          tx(ctx, e, 358, y, { size: 15, color: col, align: 'left' });
          if (why) tx(ctx, why, 606, y, sans({ size: 13, color: C.GREY_B, align: 'right' }));
        });
        fade(ctx, (p.chain - 0.85) * 6.6, () => tx(ctx, 'so v = 0 whenever a ≠ 0', 480, 446, sans({ color: K.hi, size: 14 })));
      });
      // ---- 1B.3
      fade(ctx, 0.55 + 0.45 * p.k3, () => {
        panel(ctx, 640, 56, 290, 410, { title: '1B.3: solve v + 3x = w', color: K.T });
        P3.draw(ctx);
        const O = [P3.X(0), P3.Y(0)];
        vec(ctx, ...O, P3.X(1), P3.Y(2), K.v); tx(ctx, 'v', P3.X(1) - 8, P3.Y(2) - 4, { color: K.v, size: 16, align: 'right' });
        vec(ctx, ...O, P3.X(4), P3.Y(-1), K.w); tx(ctx, 'w', P3.X(4) + 2, P3.Y(-1) + 18, { color: K.w, size: 16 });
        fade(ctx, p.ex, () => {
          seg(ctx, P3.X(1), P3.Y(2), P3.X(4), P3.Y(-1), C.GREY_C, { dash: [4, 4], width: 1.4 });
          vec(ctx, ...O, P3.X(1), P3.Y(-1), K.T, { width: 3 }); tx(ctx, 'x', P3.X(1) - 4, P3.Y(-1) + 16, { color: K.T, size: 16 });
          for (let j = 0; j < 3; j++) {
            const a = clamp(p.ex * 3 - j);
            vec(ctx, P3.X(1 + j), P3.Y(2 - j), P3.X(2 + j), P3.Y(1 - j), K.T, { u: a, width: 3 });
          }
          tx(ctx, 'x', P3.X(1.5) + 10, P3.Y(1.5) - 6, { color: K.T, size: 15, align: 'left' });
          tx(ctx, 'x', P3.X(2.5) + 10, P3.Y(0.5) - 6, { color: K.T, size: 15, align: 'left' });
          tx(ctx, 'x', P3.X(3.5) + 10, P3.Y(-0.5) - 6, { color: K.T, size: 15, align: 'left' });
        });
        fade(ctx, p.un, () => { ring(ctx, P3.X(1), P3.Y(-1), 9); tx(ctx, "x' = x", P3.X(1) + 14, P3.Y(-1) + 4, { color: K.hi, size: 14.5, align: 'left' }); });
        const y0 = 330;
        tx(ctx, 'v = (1, 2),  w = (4, -1)', 785, y0, { size: 14.5, color: C.GREY_A });
        fade(ctx, p.ex, () => {
          tx(ctx, 'x = (1/3)(w - v) = (1, -1)', 785, y0 + 28, { size: 14.5, color: K.T });
          tx(ctx, 'v + 3x = v + (w - v) = w', 785, y0 + 54, { size: 14.5, color: K.w });
        });
        fade(ctx, p.un, () => {
          tx(ctx, "v + 3x' = w  ⇒  3x' = w - v", 785, y0 + 86, { size: 14.5, color: C.GREY_A });
          tx(ctx, "⇒  x' = (1/3)(w - v) = x", 785, y0 + 112, { size: 14.5, color: K.hi });
        });
      });
    }, { k1: 1, k2: 0, k3: 0, a1: 1, case: 0, chain: 0, ex: 0, un: 0 });
    const n = F.note(s, 'By uniqueness of additive inverses (1.27), −(−v) = v (or via 1.32: −(−v) = (−1)((−1)v) = ((−1)(−1))v = 1v = v).');
    s.step('1B.1 Proof 1 (via 1.27): (−v) + v = v + (−v) = 0, so v is an additive inverse of (−v)', t => {
      t.set(L, { a1: 0 }); t.to(L, { a1: 1 }, { dur: 1.1 });
      F.say(t, n, 'By uniqueness of additive inverses (1.27), −(−v) = v (or via 1.32: −(−v) = (−1)((−1)v) = ((−1)(−1))v = 1v = v).');
    });
    s.step("1B.2 Case split on scalar a ∈ F: if a = 0, conclusion 'a = 0 or v = 0' already holds", t => {
      t.to(L, { k1: 0, k2: 1, case: 1 }, { dur: 0.9 });
      F.say(t, n, 'If a ≠ 0, field F supplies multiplicative inverse 1/a in F.');
    });
    s.step('1B.2 Multiply av = 0 by 1/a: v = 1v = ((1/a)a)v = (1/a)(av) = (1/a)0 = 0 (using 1.31)', t => {
      t.to(L, { chain: 1 }, { dur: 1.6 });
      F.say(t, n, 'Notice how 1.31 (scalar · 0_{V} = 0_{V}) and 1.20 (1v = v, (bc)v = b(cv)) do all the work here.');
    });
    s.step('1B.3 Existence: set x = (1/3)(w − v) in V (valid since 3 ≠ 0 in R or C)', t => {
      t.to(L, { k2: 0, k3: 1 }, { dur: 0.6 });
      t.to(L, { ex: 1 }, { dur: 1.4 });
      F.say(t, n, 'v + 3((1/3)(w − v)) = v + (3·(1/3))(w − v) = v + 1(w − v) = v + (−v + w) = w.');
    });
    s.step("1B.3 Uniqueness: if v + 3x′ = w, add −v to both sides → 3x′ = w − v", t => {
      t.to(L, { un: 1 }, { dur: 0.8 });
      F.say(t, n, "Multiply both sides by 1/3 → x′ = (1/3)(3x′) = (1/3)(w − v) = x.");
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 1B.4-1B.5
  (function () {
    if (!document.getElementById('s-1b4-1b5-axiom-logic')) return;
    const s = new Scene('#s-1b4-1b5-axiom-logic');
    F.title(s, 'Exercises 1B.4-1B.5: reading the quantifiers in Definition 1.20');
    const P = plane({ x: 492, y: 222, w: 200, h: 170, xr: [-2.6, 2.6], yr: [-1.8, 1.8] });
    const axioms = [
      ['commutativity', '∀u, v', 0],
      ['associativity', '∀u, v, w;  ∀a, b, v', 0],
      ['additive identity', '∃0 ∈ V', 1],
      ['additive inverse', '∀v ∃w', 0],
      ['multiplicative identity', '∀v', 0],
      ['distributive properties', '∀a, u, v;  ∀a, b, v', 0]
    ];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V = empty set
      fade(ctx, 0.55 + 0.45 * p.kL, () => {
        panel(ctx, 30, 56, 430, 410, { title: '1B.4: is V = ∅ a vector space?', color: K.bad });
        blob(ctx, 245, 132, 120, 40, C.GREY_B, { dash: [6, 5], fillAlpha: 0.04 });
        tx(ctx, 'V = ∅ has no elements at all', 245, 133, sans({ color: C.GREY_A }));
        axioms.forEach(([name, q, ex], i) => {
          const y = 206 + i * 42;
          if (ex) fade(ctx, p.fail, () => F.panel(ctx, 40, y - 17, 410, 34, { color: K.bad, fill: K.bad, fillAlpha: 0.12, radius: 6 }));
          tx(ctx, name, 50, y, sans({ align: 'left', color: C.GREY_A }));
          tx(ctx, q, 222, y, { size: 14.5, align: 'left', color: ex ? K.bad : K.v });
          if (!ex) fade(ctx, p.vac, () => tx(ctx, 'true (vacuous)', 444, y, sans({ align: 'right', color: K.s })));
          else fade(ctx, p.fail, () => tx(ctx, 'false', 444, y, sans({ align: 'right', color: K.bad, bold: true })));
        });
        fade(ctx, p.fail, () => tx(ctx, 'the one axiom that starts with "there exists"', 245, 452, sans({ color: K.bad, size: 13 })));
      });
      // ---- right: replacing the inverse axiom by 0v = 0
      fade(ctx, 0.55 + 0.45 * p.kR, () => {
        panel(ctx, 475, 56, 455, 410, { title: '1B.5: swap additive inverses for 0v = 0', color: K.v });
        panel(ctx, 492, 92, 178, 60, { color: K.v });
        tx(ctx, 'A: additive inverse', 581, 110, sans({ color: K.v }));
        tx(ctx, '∀v ∃w: v + w = 0', 581, 134, { size: 14, color: C.GREY_A });
        panel(ctx, 735, 92, 178, 60, { color: K.s });
        tx(ctx, 'B: zero scalar', 824, 110, sans({ color: K.s }));
        tx(ctx, '0v = 0,  ∀v ∈ V', 824, 134, { size: 14, color: C.GREY_A });
        fade(ctx, p.base, () => {
          panel(ctx, 532, 170, 340, 30, { color: C.GREY_C, dash: [4, 4], radius: 6 });
          tx(ctx, 'all other axioms of 1.20 assumed on both sides', 702, 185, sans({ size: 13, color: C.GREY_B }));
        });
        vec(ctx, 672, 108, 733, 108, K.v, { u: p.fw, width: 2.4, head: 9 });
        fade(ctx, p.fw, () => tx(ctx, '1.30', 702, 96, sans({ size: 13, color: K.v })));
        vec(ctx, 733, 138, 672, 138, K.s, { u: p.bw, width: 2.4, head: 9 });
        fade(ctx, p.bw, () => tx(ctx, '(-1)v', 702, 152, { size: 13, color: K.s }));
        // picture of v and w = (-1)v
        fade(ctx, p.pic, () => {
          P.draw(ctx);
          const O = [P.X(0), P.Y(0)];
          vec(ctx, ...O, P.X(2), P.Y(1), K.v); tx(ctx, 'v', P.X(2) + 6, P.Y(1) - 8, { size: 15, color: K.v, align: 'left' });
          vec(ctx, ...O, P.X(-2), P.Y(-1), K.w); tx(ctx, 'w = (-1)v', P.X(-2) + 4, P.Y(-1) + 20, { size: 14, color: K.w, align: 'left' });
          bow(ctx, P.X(2), P.Y(1), O[0], O[1], K.w, { bend: 24, dash: [5, 4], u: p.chain, width: 2.2, head: 9 });
          fade(ctx, (p.chain - 0.6) * 2.5, () => { dot(ctx, ...O, K.hi, 5); tx(ctx, 'v + w = 0', P.X(-0.2), P.Y(1.25), { size: 14, color: K.hi, align: 'right' }); });
        });
        fade(ctx, p.pic * (1 - p.chain), () => {
          tx(ctx, 'given any v,', 812, 262, sans({ color: C.GREY_A }));
          tx(ctx, 'w = (-1)v', 812, 288, { size: 15, color: K.w });
          tx(ctx, 'using only 1v = v,', 812, 322, sans({ color: C.GREY_B, size: 13 }));
          tx(ctx, '(a + b)v = av + bv', 812, 344, { size: 14, color: C.GREY_B });
          tx(ctx, 'and hypothesis B', 812, 366, sans({ color: C.GREY_B, size: 13 }));
        });
        const rows = [
          ['v + (-1)v', '', K.v],
          ['= 1v + (-1)v', '1v = v', C.GREY_A],
          ['= (1 + (-1))v', 'distributive', C.GREY_A],
          ['= 0v', '', K.s],
          ['= 0', 'by B', K.hi]
        ];
        reveal(ctx, p.chain, rows, ([e, why, col], i) => {
          const y = 238 + i * 30;
          tx(ctx, e, 712, y, { size: 14.5, color: col, align: 'left' });
          if (why) tx(ctx, why, 918, y, sans({ size: 13, color: C.GREY_B, align: 'right' }));
        });
        fade(ctx, (p.chain - 0.8) * 5, () => tx(ctx, 'so (-1)v is an additive inverse of v: A holds', 702, 432, sans({ color: K.hi, size: 14 })));
      });
    }, { kL: 1, kR: 0, vac: 1, fail: 0, base: 0, fw: 0, bw: 0, pic: 0, chain: 0 });
    const n = F.note(s, "Even 'For every v ∈ V, exists w…' begins with a universal 'for all v ∈ V', so all are vacuous for {}.");
    s.step("1B.4 Check quantifiers in 1.20: Commutativity, Associativity, 1v=v, Distributivity all begin with 'for all'", t => {
      t.set(L, { vac: 0 }); t.to(L, { vac: 1 }, { dur: 1 });
      F.say(t, n, "Even 'For every v ∈ V, exists w…' begins with a universal 'for all v ∈ V', so all are vacuous for {}.");
    });
    s.step('1B.4 Only one axiom begins with an unconditional existential quantifier:', t => {
      t.to(L, { fail: 1 }, { dur: 0.8 });
      F.say(t, n, "'Additive identity: There exists an element 0 ∈ V…' → false when V = {}.");
    });
    s.step("1B.5 'Condition A can be replaced by Condition B' requires proving A ⇔ B under the remaining axioms", t => {
      t.to(L, { kL: 0, kR: 1, base: 1 }, { dur: 0.7 });
      t.to(L, { fw: 1 }, { dur: 0.7, delay: 0.4 });
      F.say(t, n, 'Direction 1 (Original 1.20 ⇒ Modified): Result 1.30 already proved 0v = 0 for every v ∈ V.');
    });
    s.step('1B.5 Direction 2 (Modified ⇒ Original 1.20): assume 0v = 0 for all v, without assuming that additive inverses exist', t => {
      t.to(L, { bw: 1, pic: 1 }, { dur: 0.9 });
      F.say(t, n, 'Given any v ∈ V, choose w = (−1)v in V and use 1v = v plus scalar-sum distributivity.');
    });
    s.step('v + (−1)v = 1v + (−1)v = (1 + (−1))v = 0v = 0 (by the new hypothesis 0v = 0)', t => {
      t.to(L, { chain: 1 }, { dur: 1.5 });
      F.say(t, n, 'Thus w = (−1)v is an additive inverse of v, recovering full Definition 1.20.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 1B.6
  (function () {
    if (!document.getElementById('s-1b6-extended-reals-crash')) return;
    const s = new Scene('#s-1b6-extended-reals-crash');
    F.title(s, 'Exercise 1B.6: R ∪ {∞, -∞} passes some axioms and fails two');
    // a number line with two extra points: finite t in [-r, r] at scale k around cx, the infinities at cx -/+ e
    function nline(cx, y, k, r, e) {
      const X = t => (t === Infinity ? cx + e : t === -Infinity ? cx - e : cx + t * k);
      X.draw = (ctx, ticks) => {
        seg(ctx, cx - r * k, y, cx + r * k, y, C.GREY_B, { width: 1.6 });
        seg(ctx, cx + r * k + 6, y, cx + e - 9, y, C.GREY_C, { width: 1.4, dash: [2, 5] });
        seg(ctx, cx - r * k - 6, y, cx - e + 9, y, C.GREY_C, { width: 1.4, dash: [2, 5] });
        for (const t of ticks) { seg(ctx, X(t), y - 5, X(t), y + 5, C.GREY_C, { width: 1.2 }); tx(ctx, String(t), X(t), y + 17, sans({ size: 13, color: C.GREY_C })); }
        dot(ctx, X(Infinity), y, K.v, 7); dot(ctx, X(-Infinity), y, K.v, 7);
        tx(ctx, '∞', X(Infinity), y + 19, { size: 16, color: K.v }); tx(ctx, '-∞', X(-Infinity), y + 19, { size: 16, color: K.v });
      };
      return X;
    }
    const N = nline(480, 132, 62, 5, 400);
    const pw = 290, px = [30, 335, 640], my = 318;
    const M = px.map(x => nline(x + pw / 2, my, 42, 2.4, 131));
    const L = F.layer(s, (ctx, p) => {
      // ---- top band
      N.draw(ctx, [-4, -3, -2, -1, 0, 1, 2, 3, 4]);
      fade(ctx, p.t1, () => {
        arc(ctx, N(Infinity), N(0) + 6, 132, 58, K.T, 1);
        arc(ctx, N(-Infinity), N(0) - 6, 132, 58, K.T, 1);
        tx(ctx, '∞ + (-∞) = 0', 480, 66, { size: 15, color: K.T });
      });
      fade(ctx, p.pass, () => tx(ctx, 'checks that pass: 0 + v = v,  ∞ + (-∞) = 0,  1v = v,  u + v = v + u', 480, 184, sans({ color: K.s })));
      // absorption: finite t all land on ∞, and adding -∞ returns 0 whatever t was
      fade(ctx, p.ab, () => {
        [-3, -1, 0.5, 2, 4].forEach((t, i) => arc(ctx, N(t), N(Infinity) - 6, 132, 0.2 * (N(Infinity) - N(t)), K.T, clamp(p.abp * 2.2 - i * 0.2), { width: 1.8 }));
        tx(ctx, 't + ∞ = ∞ for every real t', 900, 70, sans({ color: K.T, align: 'right' }));
        arc(ctx, N(Infinity), N(0), 132, -44, K.bad, clamp(p.abp * 2 - 1));
        fade(ctx, (p.abp - 0.75) * 4, () => tx(ctx, 'then + (-∞) returns 0 whichever t went in', 60, 70, sans({ color: K.bad, align: 'left' })));
      });
      // ---- associativity
      fade(ctx, 0.55 + 0.45 * p.k1, () => {
        panel(ctx, px[0], 212, pw, 256, { title: 'Associativity: (u + v) + w', color: K.bad });
        tx(ctx, 'u = 1,  v = ∞,  w = -∞', px[0] + pw / 2, 256, { size: 14, color: C.GREY_A });
        const X = M[0];
        X.draw(ctx, [-2, -1, 0, 1, 2]);
        arc(ctx, X(1), X(Infinity) - 6, my, 26, K.T, clamp(p.as * 2));
        arc(ctx, X(Infinity), X(0), my, 46, K.T, clamp(p.as * 2 - 1));
        arc(ctx, X(Infinity), X(0), my, -40, K.w, clamp(p.as * 2));
        arc(ctx, X(0), X(1), my, -18, K.w, clamp(p.as * 2 - 1));
        fade(ctx, (p.as - 0.8) * 5, () => {
          ring(ctx, X(0), my); ring(ctx, X(1), my);
          tx(ctx, '(1 + ∞) + (-∞) = 0', px[0] + pw / 2, 396, { size: 14.5, color: K.T });
          tx(ctx, '1 + (∞ + (-∞)) = 1', px[0] + pw / 2, 420, { size: 14.5, color: K.w });
          tx(ctx, '0 ≠ 1: associativity fails', px[0] + pw / 2, 446, sans({ color: K.bad }));
        });
      });
      // ---- scalar-sum distributivity
      fade(ctx, 0.55 + 0.45 * p.k2, () => {
        panel(ctx, px[1], 212, pw, 256, { title: 'Distributivity: (a + b)v', color: K.bad });
        tx(ctx, 'a = -1,  b = 2,  v = ∞', px[1] + pw / 2, 256, { size: 14, color: C.GREY_A });
        const X = M[1];
        X.draw(ctx, [-2, -1, 0, 1, 2]);
        fade(ctx, p.ds, () => {
          ring(ctx, X(Infinity), my, 12);
          tx(ctx, '(-1 + 2)∞', X(Infinity) - 4, my - 22, { size: 14, color: K.T, align: 'right' });
        });
        arc(ctx, X(-Infinity), X(0) - 6, my, -34, K.w, clamp(p.ds * 2 - 0.4));
        arc(ctx, X(Infinity), X(0) + 6, my, -34, K.w, clamp(p.ds * 2 - 0.4));
        fade(ctx, (p.ds - 0.8) * 5, () => {
          ring(ctx, X(0), my);
          tx(ctx, '(-1 + 2)∞ = 1∞ = ∞', px[1] + pw / 2, 396, { size: 14.5, color: K.T });
          tx(ctx, '(-1)∞ + 2∞ = -∞ + ∞ = 0', px[1] + pw / 2, 420, { size: 14.5, color: K.w });
          tx(ctx, '∞ ≠ 0: distributivity fails', px[1] + pw / 2, 446, sans({ color: K.bad }));
        });
      });
      // ---- vector-sum distributivity
      fade(ctx, 0.55 + 0.45 * p.k3, () => {
        panel(ctx, px[2], 212, pw, 256, { title: 'Distributivity: a(u + v)', color: K.s });
        tx(ctx, 'a = 2,  u, v ∈ R ∪ {∞, -∞}', px[2] + pw / 2, 256, { size: 14, color: C.GREY_A });
        const X = M[2];
        X.draw(ctx, [-2, -1, 0, 1, 2]);
        arc(ctx, X(1), X(Infinity) - 6, my, 30, K.T, clamp(p.vs * 2));
        arc(ctx, X(2), X(Infinity) - 6, my, -26, K.w, clamp(p.vs * 2));
        fade(ctx, (p.vs - 0.6) * 2.5, () => {
          ring(ctx, X(Infinity), my, 12); ring(ctx, X(0), my);
          tx(ctx, '2(1 + ∞) = ∞ = 2 + ∞', px[2] + pw / 2, 396, { size: 14.5, color: K.s });
          tx(ctx, '2(∞ + (-∞)) = 0 = ∞ + (-∞)', px[2] + pw / 2, 420, { size: 14.5, color: K.s });
          tx(ctx, 'both sides agree in every case', px[2] + pw / 2, 446, sans({ color: K.s }));
        });
      });
    }, { t1: 1, pass: 1, ab: 0, abp: 0, k1: 0, k2: 0, k3: 0, as: 0, ds: 0, vs: 0 });
    const n = F.note(s, 'Making R U {∞, -∞} a tempting trap if one stops checking early.');
    s.step('1B.6 defines ∞ + (-∞) = 0 and 0 · (±∞) = 0 so 0, inverses, 1v = v, & commutativity all pass', t => {
      t.set(L, { t1: 0, pass: 0 }); t.to(L, { t1: 1 }, { dur: 0.8 }); t.to(L, { pass: 1 }, { dur: 0.6, delay: 0.5 });
      F.say(t, n, 'Making R U {∞, -∞} a tempting trap if one stops checking early.');
    });
    s.step('Failure 1 (Associativity of vector addition): test u = 1, v = ∞, w = -∞', t => {
      t.to(L, { t1: 0.25, k1: 1 }, { dur: 0.5 });
      t.to(L, { as: 1 }, { dur: 1.6 });
      F.say(t, n, '(1 + ∞) + (-∞) = ∞ + (-∞) = 0, whereas 1 + (∞ + (-∞)) = 1 + 0 = 1 ≠ 0.');
    });
    s.step('Why cancellation collapses: t + ∞ = ∞ absorbs every finite real t into one point', t => {
      t.to(L, { t1: 0, ab: 1 }, { dur: 0.4 }); t.to(L, { abp: 1 }, { dur: 1.8 });
      F.say(t, n, 'Adding -∞ cannot remember which finite t was swallowed earlier.');
    });
    s.step('Failure 2 (Scalar-sum distributivity (a + b)v = av + bv): test a = −1, b = 2, v = ∞', t => {
      t.to(L, { ab: 0.3, k1: 0, k2: 1 }, { dur: 0.5 });
      t.to(L, { ds: 1 }, { dur: 1.4 });
      F.say(t, n, '(−1 + 2)*∞ = 1*∞ = ∞, whereas (−1)*∞ + 2*∞ = (-∞) + ∞ = 0 ≠ ∞.');
    });
    s.step('Check 3 (Vector-sum distributivity a(u + v) = au + av): this law survives every case', t => {
      t.to(L, { k2: 0, k3: 1 }, { dur: 0.5 });
      t.to(L, { vs: 1 }, { dur: 1.3 });
      F.say(t, n, '2(1 + ∞) = ∞ = 2 + ∞ and 2(∞ + (-∞)) = 2·0 = 0 = ∞ + (-∞): both sides agree.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 1B.7
  (function () {
    if (!document.getElementById('s-1b7-vector-function-space')) return;
    const s = new Scene('#s-1b7-vector-function-space');
    F.title(s, 'Exercise 1B.7: V^{S}, the functions from a nonempty set S to V, with pointwise operations');
    const cx = [190, 480, 770];
    const P = cx.map(c => plane({ x: c - 125, y: 170, w: 250, h: 236, xr: [-3, 3], yr: [-3, 3] }));
    const f = [[2, 1], [-1, 2], [1.5, -1]], g = [[-0.5, 1.5], [2, 0.5], [0.5, 1.5]];
    const L = F.layer(s, (ctx, p) => {
      blob(ctx, 480, 100, 350, 34, K.v, { fillAlpha: 0.06 });
      tx(ctx, 'S', 112, 100, { size: 18, color: K.v });
      cx.forEach((c, i) => {
        dot(ctx, c, 100, K.v, 5); tx(ctx, `s_{${i + 1}}`, c + 16, 98, { size: 15, color: K.v, align: 'left' });
        vec(ctx, c, 110, c, 166, C.GREY_C, { width: 1.6, head: 8 });
        const Q = P[i], O = [Q.X(0), Q.Y(0)];
        F.panel(ctx, Q.x, Q.y, Q.w, Q.h, { color: C.GREY_D, radius: 4 });
        Q.draw(ctx);
        tx(ctx, `V at s_{${i + 1}}`, Q.x + 8, Q.y + 14, sans({ size: 13, color: C.GREY_B, align: 'left' }));
        const [fx, fy] = f[i], [gx, gy] = g[i];
        const fa = 1 - 0.6 * p.neg * (1 - p.comm);
        // f + g (step 2) and g + f (step 5) by the parallelogram
        fade(ctx, p.g, () => {
          vec(ctx, ...O, Q.X(gx), Q.Y(gy), K.w); tx(ctx, 'g', Q.X(gx) + (gx < 0 ? -8 : 8), Q.Y(gy) - 6, { size: 15, color: K.w, align: gx < 0 ? 'right' : 'left' });
          vec(ctx, Q.X(fx), Q.Y(fy), Q.X(fx + gx), Q.Y(fy + gy), K.w, { dash: [5, 4], u: p.sum, width: 2 });
          fade(ctx, p.comm, () => vec(ctx, Q.X(gx), Q.Y(gy), Q.X(fx + gx), Q.Y(fy + gy), K.v, { dash: [5, 4], width: 2 }));
          vec(ctx, ...O, Q.X(fx + gx), Q.Y(fy + gy), K.hi, { u: p.sum });
          const lo = [[0, -14, 'center'], [0, -14, 'center'], [-4, -16, 'right']][i];
          fade(ctx, p.sum, () => tx(ctx, 'f + g', Q.X(fx + gx) + lo[0], Q.Y(fy + gy) + lo[1], { size: 14, color: K.hi, align: lo[2] }));
        });
        fade(ctx, fa, () => { vec(ctx, ...O, Q.X(fx), Q.Y(fy), K.v); tx(ctx, 'f', Q.X(fx) + (fx < 0 ? -8 : 8), Q.Y(fy) + (fy < 0 ? 12 : 4), { size: 15, color: K.v, align: fx < 0 ? 'right' : 'left' }); });
        fade(ctx, p.zero, () => { dot(ctx, ...O, K.hi, 5.5); tx(ctx, '0_{V}', Q.X(0) - 8, Q.Y(0) + 16, { size: 14, color: K.hi, align: 'right' }); });
        fade(ctx, p.neg, () => {
          vec(ctx, ...O, Q.X(-fx), Q.Y(-fy), K.bad); tx(ctx, '-f', Q.X(-fx) + (fx > 0 ? -8 : 8), Q.Y(-fy) + (fy > 0 ? 14 : -8), { size: 15, color: K.bad, align: fx > 0 ? 'right' : 'left' });
          bow(ctx, Q.X(fx), Q.Y(fy), O[0], O[1], K.bad, { bend: 22, dash: [5, 4], width: 2, head: 8 });
        });
        fade(ctx, p.comm, () => tx(ctx, 'axioms of V hold here', c, Q.y + Q.h + 16, sans({ size: 13, color: K.s })));
      });
      const line = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 480, 454, { size: 15, color: col }));
      line(p.c0, 'f : S → V picks one vector f(s) in V for each s in S', K.v);
      line(p.c1, '(f + g)(s) = f(s) + g(s),     (af)(s) = a · f(s)', K.hi);
      line(p.c2, '0(s) = 0_{V} for every s, so (f + 0)(s) = f(s) + 0_{V} = f(s)', K.hi);
      line(p.c3, '(-f)(s) = -(f(s)), so (f + (-f))(s) = f(s) + (-f(s)) = 0_{V} = 0(s)', K.bad);
      line(p.c4, '(f + g)(s) = f(s) + g(s) = g(s) + f(s) = (g + f)(s) at every s', K.s);
    }, { g: 0, sum: 0, zero: 0, neg: 0, comm: 0, c0: 1, c1: 0, c2: 0, c3: 0, c4: 0 });
    const n = F.note(s, 'Examples: trajectories f : [0, T] → R^{3} in physics, or operator families s → T_{s} with values in L(W).');
    s.step('1B.7 Setup: S is any nonempty set and V is any vector space over F (extending 1.25, where V = F)', t => {
      F.say(t, n, 'Examples: trajectories f : [0, T] → R^{3} in physics, or operator families s → T_{s} with values in L(W).');
    });
    s.step('Define (f + g)(s) = f(s) + g(s) and (af)(s) = a · f(s) for all s ∈ S, f, g ∈ V<sup>S</sup>, a ∈ F', t => {
      t.to(L, { g: 1, c0: 0, c1: 1 }, { dur: 0.6 }); t.to(L, { sum: 1 }, { dur: 1, delay: 0.4 });
      F.say(t, n, "Right-hand sides use V's own addition and scalar multiplication, landing in V.");
    });
    s.step("Zero function 0 : S → V sends every s ∈ S to V's zero vector 0<sub>V</sub>", t => {
      t.to(L, { g: 0, zero: 1, c1: 0, c2: 1 }, { dur: 0.8 });
      F.say(t, n, '(f + 0)(s) = f(s) + 0_{V} = f(s) for all s ∈ S ⇒ f + 0 = f.');
    });
    s.step('Additive inverse (−f)(s) = −(f(s)): (f + (−f))(s) = f(s) + (−f(s)) = 0<sub>V</sub> = 0(s)', t => {
      t.to(L, { neg: 1, c2: 0, c3: 1 }, { dur: 0.9 });
      F.say(t, n, 'Unit law: (1f)(s) = 1 · f(s) = f(s) for all s ∈ S ⇒ 1f = f.');
    });
    s.step('Commutativity, both associativities, and both distributivities hold pointwise at each s ∈ S', t => {
      t.to(L, { neg: 0, zero: 0, g: 1, comm: 1, c3: 0, c4: 1 }, { dur: 1 });
      F.say(t, n, 'Two functions in V^{S} are equal iff their values agree at every s ∈ S, so each axiom of V lifts to V^{S}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 1B.8
  (function () {
    if (!document.getElementById('s-1b8-complexification-vc')) return;
    const s = new Scene('#s-1b8-complexification-vc');
    F.title(s, 'Exercise 1B.8: the complexification V_{C} = {u + iv : u, v ∈ V} of a real vector space V');
    const R = plane({ x: 45, y: 104, w: 255, h: 196, xr: [-2.5, 2.5], yr: [-1.5, 2.3] });
    const Pr = plane({ x: 340, y: 92, w: 280, h: 290, xr: [-2.5, 3.5], yr: [-2, 3.5] });
    const Pi = plane({ x: 650, y: 92, w: 280, h: 290, xr: [-2.5, 3.5], yr: [-2, 3.5] });
    // views: add (step 2), one (step 3), assoc (step 4), emb (step 5)
    const A = { u1: [2, 0.5], v1: [-1, 1], u2: [-0.5, 2], v2: [2, 1] };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: rotation by 90 degrees has no real eigenvalue
      fade(ctx, 0.55 + 0.45 * p.k0, () => {
        panel(ctx, 30, 56, 285, 410, { title: 'Why: rotation T(x, y) = (-y, x)', color: K.T });
        R.draw(ctx);
        const O = [R.X(0), R.Y(0)];
        seg(ctx, R.X(-2.5), R.Y(-1.25), R.X(2.5), R.Y(1.25), C.GREY_C, { dash: [4, 5], width: 1.3 });
        vec(ctx, ...O, R.X(2), R.Y(1), K.v); tx(ctx, 'u = (2, 1)', R.X(2) - 2, R.Y(1) + 18, { size: 14, color: K.v });
        vec(ctx, ...O, R.X(-1), R.Y(2), K.T, { u: p.rot }); tx(ctx, 'Tu = (-1, 2)', R.X(-1) - 4, R.Y(2) + 4, { size: 14, color: K.T, align: 'right' });
        ctx.save(); ctx.strokeStyle = K.T; ctx.lineWidth = 1.6; ctx.beginPath();
        ctx.arc(...O, 30, -Math.atan2(1, 2), -Math.atan2(1, 2) - p.rot * Math.PI / 2, true); ctx.stroke(); ctx.restore();
        tx(ctx, 'Tu is never on the line through u,', 172, 326, sans({ color: C.GREY_A, size: 13 }));
        tx(ctx, 'so Tu = λu has no real λ', 172, 346, sans({ color: C.GREY_A, size: 13 }));
        tx(ctx, 'over C: T(1, -i) = (i, 1) = i(1, -i)', 172, 384, sans({ size: 14, color: K.eig }));
        tx(ctx, 'eigenvalue i, eigenvector (1, -i)', 172, 408, sans({ color: K.eig, size: 13 }));
        tx(ctx, 'that vector lives in (R^{2})_{C} = C^{2}', 172, 436, sans({ color: C.GREY_B, size: 13 }));
      });
      // ---- right: the two slots of u + iv
      fade(ctx, 0.55 + 0.45 * p.k1, () => {
        panel(ctx, 330, 56, 300, 340, { title: 'real part u ∈ V', color: K.v });
        panel(ctx, 640, 56, 290, 340, { title: 'imaginary part v ∈ V', color: K.w });
        fade(ctx, p.emb, () => {
          ctx.save(); ctx.globalAlpha *= 0.09; ctx.fillStyle = K.s; ctx.fillRect(Pr.x, Pr.y, Pr.w, Pr.h); ctx.restore();
        });
        Pr.draw(ctx); Pi.draw(ctx);
        const Or = [Pr.X(0), Pr.Y(0)], Oi = [Pi.X(0), Pi.Y(0)];
        const arrow = (P, O, a, col, o = {}) => vec(ctx, ...O, P.X(a[0]), P.Y(a[1]), col, o);
        const lab = (P, a, str, col, dx = 8, dy = -8, al = 'left') => tx(ctx, str, P.X(a[0]) + dx, P.Y(a[1]) + dy, { size: 14, color: col, align: al });
        // view add
        fade(ctx, p.add, () => {
          const su = [A.u1[0] + A.u2[0], A.u1[1] + A.u2[1]], sv = [A.v1[0] + A.v2[0], A.v1[1] + A.v2[1]];
          arrow(Pr, Or, A.u1, K.v); lab(Pr, A.u1, 'u_{1}', K.v, 6, 14);
          arrow(Pr, Or, A.u2, K.w); lab(Pr, A.u2, 'u_{2}', K.w, -8, -4, 'right');
          arrow(Pi, Oi, A.v1, K.v); lab(Pi, A.v1, 'v_{1}', K.v, -8, -4, 'right');
          arrow(Pi, Oi, A.v2, K.w); lab(Pi, A.v2, 'v_{2}', K.w, 6, 14);
          vec(ctx, Pr.X(A.u1[0]), Pr.Y(A.u1[1]), Pr.X(su[0]), Pr.Y(su[1]), K.w, { dash: [5, 4], width: 2, u: p.sumAB });
          vec(ctx, Pi.X(A.v1[0]), Pi.Y(A.v1[1]), Pi.X(sv[0]), Pi.Y(sv[1]), K.w, { dash: [5, 4], width: 2, u: p.sumAB });
          arrow(Pr, Or, su, K.hi, { u: p.sumAB }); arrow(Pi, Oi, sv, K.hi, { u: p.sumAB });
          fade(ctx, p.sumAB, () => { lab(Pr, su, 'u_{1} + u_{2}', K.hi, 6, -6); lab(Pi, sv, 'v_{1} + v_{2}', K.hi, 6, -6); });
          fade(ctx, p.inv, () => {
            arrow(Pr, Or, [-A.u1[0], -A.u1[1]], K.bad, { dash: [5, 4], width: 2 }); lab(Pr, [-A.u1[0], -A.u1[1]], '-u_{1}', K.bad, -4, 16, 'center');
            arrow(Pi, Oi, [-A.v1[0], -A.v1[1]], K.bad, { dash: [5, 4], width: 2 }); lab(Pi, [-A.v1[0], -A.v1[1]], '-v_{1}', K.bad, 6, 12);
            dot(ctx, ...Or, K.hi, 5); dot(ctx, ...Oi, K.hi, 5);
          });
        });
        // view one: (1 + 0i)(u + iv) lands on u + iv
        fade(ctx, p.one, () => {
          const u = [2, 1], v = [-1, 1.5];
          arrow(Pr, Or, u, K.v, { width: 6, head: 13 }); arrow(Pi, Oi, v, K.v, { width: 6, head: 13 });
          arrow(Pr, Or, u, K.hi, { width: 2 }); arrow(Pi, Oi, v, K.hi, { width: 2 });
          lab(Pr, u, 'u  and  1u - 0v', K.hi, -8, -16, 'right');
          lab(Pi, v, 'v  and  1v + 0u', K.hi, -10, -12, 'center');
        });
        // view assoc: z = u + iv with u = (1, 0), v = (0, 1)
        fade(ctx, p.asc, () => {
          arrow(Pr, Or, [1, 0], K.v, { width: 2 }); lab(Pr, [1, 0], 'u', K.v, -4, -12, 'center');
          arrow(Pi, Oi, [0, 1], K.v, { width: 2 }); lab(Pi, [0, 1], 'v', K.v, -8, 0, 'right');
          arrow(Pr, Or, [2, 1], K.w, { dash: [5, 4], width: 2, u: p.mid }); arrow(Pi, Oi, [-1, 2], K.w, { dash: [5, 4], width: 2, u: p.mid });
          fade(ctx, p.mid, () => { lab(Pr, [2, 1], '2u + v', K.w, 6, -4); lab(Pi, [-1, 2], '2v - u', K.w, -8, -6, 'right'); });
          arrow(Pr, Or, [3, -1], K.hi, { u: p.fin }); arrow(Pi, Oi, [1, 3], K.hi, { u: p.fin });
          fade(ctx, p.fin, () => { lab(Pr, [3, -1], '3u - v', K.hi, -4, 18, 'center'); lab(Pi, [1, 3], 'u + 3v', K.hi, 8, 4); });
        });
        // view emb: V = {u + i0}
        fade(ctx, p.emb, () => {
          arrow(Pr, Or, [2, 1], K.s); lab(Pr, [2, 1], 'u', K.s, 6, -6);
          tx(ctx, 'all of V', Pr.X(2.4), Pr.Y(3), sans({ color: K.s }));
          dot(ctx, ...Oi, K.hi, 6); tx(ctx, 'v = 0 only', Pi.X(0) + 10, Pi.Y(0) - 14, sans({ color: K.hi, align: 'left' }));
        });
      });
      // ---- equations under the two planes
      const eq = (a, rows) => fade(ctx, a, () => rows.forEach(([str, col, sz, font], i) => tx(ctx, str, 630, 420 + i * 26, { size: sz || 14.5, color: col, font: font || 'math' })));
      eq(p.add * (1 - p.one), [
        ['(u_{1} + iv_{1}) + (u_{2} + iv_{2}) = (u_{1} + u_{2}) + i(v_{1} + v_{2})', K.hi],
        ['zero 0 + i0,   inverse of u + iv is (-u) + i(-v)', K.bad, 14, 'sans']
      ]);
      eq(p.one * (1 - p.asc), [
        ['(1 + 0i)(u + iv) = (1u - 0v) + i(1v + 0u) = u + iv', K.hi],
        ['rule: (a + bi)(u + iv) = (au - bv) + i(av + bu)', C.GREY_B, 14]
      ]);
      eq(p.asc * (1 - p.emb), [
        ['(2 - i)(u + iv) = (2u + v) + i(2v - u), then multiply by (1 + i)', K.w, 14, 'sans'],
        ['same as (3 + i)(u + iv) = (3u - v) + i(u + 3v), as (1 + i)(2 - i) = 3 + i', K.hi, 14, 'sans']
      ]);
      eq(p.emb, [
        ['α(z_{1} + z_{2}) = αz_{1} + αz_{2}  and  (α + β)z = αz + βz, by distributivity in V', K.s, 14, 'sans'],
        ['V sits inside V_{C} as the elements u + i0', K.s, 14, 'sans']
      ]);
    }, { k0: 1, k1: 0, rot: 1, add: 1, sumAB: 1, inv: 0, one: 0, asc: 0, mid: 0, fin: 0, emb: 0 });
    const n = F.note(s, 'Complexifying V to V_{C} = {u + iv : u, v ∈ V} lets us apply complex scalars and eigenvalues to real operators.');
    s.step('1B.8 Motivation: real operators (like 90-deg rotation in R<sup>2</sup>) can lack real eigenvalues', t => {
      t.set(L, { rot: 0 }); t.to(L, { rot: 1 }, { dur: 1.1 });
      F.say(t, n, 'Complexifying V to V_{C} = {u + iv : u, v ∈ V} lets us apply complex scalars and eigenvalues to real operators.');
    });
    s.step('Additive group axioms on V<sub>C</sub> = V × V follow componentwise from real space V', t => {
      t.to(L, { k0: 0, k1: 1 }, { dur: 0.5 });
      t.set(L, { sumAB: 0 }); t.to(L, { sumAB: 1 }, { dur: 1 }); t.to(L, { inv: 1 }, { dur: 0.6, delay: 0.9 });
      F.say(t, n, 'Zero vector is 0 + i0; additive inverse of u + iv is (−u) + i(−v).');
    });
    s.step('Multiplicative identity over C: (1 + 0i)(u + iv) = (1u − 0v) + i(1v + 0u) = u + iv', t => {
      t.to(L, { add: 0, one: 1 }, { dur: 0.8 });
      F.say(t, n, 'Uses 1u = u and 0v = 0 (Result 1.30) inside the real vector space V.');
    });
    s.step('Crucial check: Mixed scalar associativity ((a+bi)(c+di))(u+iv) = (a+bi)((c+di)(u+iv)):', t => {
      t.to(L, { one: 0, asc: 1 }, { dur: 0.6 });
      t.to(L, { mid: 1 }, { dur: 0.8, delay: 0.4 }); t.to(L, { fin: 1 }, { dur: 0.8, delay: 1.2 });
      F.say(t, n, 'Real: (ac-bd)u − (ad+bc)v = a(cu-dv) − b(cv+du); imaginary: (ac-bd)v + (ad+bc)u = a(cv+du) + b(cu-dv).');
    });
    s.step('Both complex distributive laws expand cleanly via real distributivity in V', t => {
      t.to(L, { asc: 0, emb: 1 }, { dur: 0.8 });
      F.say(t, n, 'Proving V_{C} is a full complex vector space containing V = {u + i0}.');
    });
    s.done();
  })();
})();
