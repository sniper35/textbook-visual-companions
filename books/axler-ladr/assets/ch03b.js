/* Axler, Linear Algebra Done Right 4e, ch03b - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp, lerp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, linear map gold, scalar/dim green,
  // subspace purple, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, f: C.MAROON, fa: C.MAROON_A, bad: C.RED, hi: C.YELLOW };

  // Opacity of the block that belongs to step i when the layer's step counter is st:
  // hidden before step i, full at step i, dimmed to 0.55 afterwards.
  const stA = (st, i) => clamp(st - i + 1) * (1 - 0.45 * clamp(st - i));

  // Clip drawing to a plane's box.
  function clipP(ctx, P, fn) { ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore(); }
  // The whole line through q with direction d in plane P (clipped to the box).
  function line(ctx, P, q, d, color, o = {}) {
    const t = 200;
    clipP(ctx, P, () => seg(ctx, P.X(q[0] - t * d[0]), P.Y(q[1] - t * d[1]), P.X(q[0] + t * d[0]), P.Y(q[1] + t * d[1]), color, o));
  }
  // An arrow between two data points of plane P.
  const pv = (ctx, P, a, b, color, o) => vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o);
  // Colour-coded text runs: parts = [[text, colour], ...], centred on x unless o.align says otherwise.
  function eqn(ctx, parts, x, y, o = {}) {
    const size = o.size ?? 15, font = o.font ?? 'math';
    ctx.save(); ctx.globalAlpha = 0;
    let w = 0;
    for (const [str] of parts) w += tx(ctx, str, 0, -50, { size, font, align: 'left' });
    ctx.restore();
    let cx = o.align === 'left' ? x : o.align === 'right' ? x - w : x - w / 2;
    for (const [str, col] of parts) cx += tx(ctx, str, cx, y, { size, font, align: 'left', color: col || C.GREY_A });
    return w;
  }
  // A filled bar with a label (dimension counts).
  function bar(ctx, x, y, w, h, color, label, o = {}) {
    if (w < 0.5) return;
    ctx.save(); ctx.globalAlpha *= o.alpha ?? 0.32; ctx.fillStyle = color; ctx.fillRect(x, y, w, h); ctx.restore();
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash(o.dash || []); ctx.strokeRect(x, y, w, h); ctx.restore();
    if (label && w > 24) tx(ctx, label, x + w / 2, y + h / 2 + 1, { size: o.size ?? 13.5, color: o.tc || C.WHITE, font: o.font || 'math' });
  }
  // A vertical column of boxed entries (a column matrix in F^{n,1}).
  function column(ctx, x, y, vals, o = {}) {
    const cw = o.cw ?? 40, ch = o.ch ?? 30;
    vals.forEach((v, i) => slots(ctx, x, y + i * ch, [v], {
      cw, ch: ch - 2, size: o.size ?? 15,
      color: o.color ? o.color(i) : C.GREY_B, textColor: o.textColor ? o.textColor(i) : C.WHITE, fill: o.fill ? o.fill(i) : undefined
    }));
  }
  // A small labelled node (for arrow diagrams).
  function node(ctx, x, y, label, color) {
    tx(ctx, label, x, y, { size: 16, color });
  }

  // ---------------------------------------------------------------- Scene 1: 3.59-3.68
  (function () {
    const id = 's-invertibility-equivalence-359-368';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3D (3.59-3.68): inverses, bijections, and the equal-dimension shortcut');
    const ys = [150, 204, 258], xV = 165, xW = 325;
    // slot layout for the infinite-dimensional panel
    const sx = i => 600 + i * 42, cw = 36, ch = 26;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: T and its inverse S between sets V and W
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 420, { title: 'T : V → W with an inverse S : W → V (3.59)', color: K.T });
        blob(ctx, 120, 204, 82, 112, K.v); blob(ctx, 370, 204, 82, 112, K.w);
        tx(ctx, 'V', 120, 330, { size: 17, color: K.v }); tx(ctx, 'W', 370, 330, { size: 17, color: K.w });
        ys.forEach((y, i) => {
          const hi = i === 2 && p.bij > 0.5;
          bow(ctx, xV + 8, y - 5, xW - 8, y - 5, K.T, { bend: -14, width: 2, head: 8 });
          bow(ctx, xW - 8, y + 5, xV + 8, y + 5, C.GOLD_E, { bend: -14, width: 1.8, dash: [5, 4], head: 8 });
          dot(ctx, xV, y, hi ? K.hi : K.v, 5); dot(ctx, xW, y, hi ? K.hi : K.w, 5);
        });
        tx(ctx, 'T', 245, 124, { size: 16, color: K.T });
        tx(ctx, 'S', 245, 290, { size: 16, color: C.GOLD_E });
        fade(ctx, 1 - p.bij, () => {
          ys.forEach((y, i) => {
            tx(ctx, 'v_{' + (i + 1) + '}', xV - 12, y, { size: 15, color: K.v, align: 'right' });
            tx(ctx, 'Tv_{' + (i + 1) + '}', xW + 12, y, { size: 15, color: K.w, align: 'left' });
          });
          eqn(ctx, [['ST', C.GOLD_E], [' = I_{V}', C.GREY_A], ['   and   ', C.GREY_B], ['TS', K.T], [' = I_{W}', C.GREY_A]], 245, 372, { size: 16 });
          eqn(ctx, [['S_{1}', K.v], [' = S_{1}(TS_{2}) = (S_{1}T)S_{2} = ', C.GREY_A], ['S_{2}', K.w]], 245, 402, { size: 16 });
          tx(ctx, 'two inverses of T must agree, so T^{-1} is unique', 245, 430, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        fade(ctx, p.bij, () => {
          const lv = ['Sw_{1}', 'Sw_{2}', 'Sw_{1} + Sw_{2}'], lw = ['w_{1}', 'w_{2}', 'w_{1} + w_{2}'];
          ys.forEach((y, i) => {
            tx(ctx, lv[i], xV - 12, y, { size: 14.5, color: i === 2 ? K.hi : K.v, align: 'right' });
            tx(ctx, lw[i], xW + 12, y, { size: 14.5, color: i === 2 ? K.hi : K.w, align: 'left' });
          });
          tx(ctx, '= S(w_{1} + w_{2})', 118, 282, { size: 14, color: K.hi });
          eqn(ctx, [['T(Sw_{1} + Sw_{2})', K.T], [' = w_{1} + w_{2} = ', C.GREY_A], ['T(S(w_{1} + w_{2}))', K.T]], 245, 372, { size: 15 });
          tx(ctx, 'T injective  ⇒  Sw_{1} + Sw_{2} = S(w_{1} + w_{2})', 245, 402, { size: 15, color: K.hi });
          tx(ctx, 'S(λw) = λSw the same way, so S is linear', 245, 430, { size: 13.5, font: 'sans', color: C.GREY_B });
        });
        tx(ctx, 'invertible  ⇔  injective and surjective (3.63)', 245, 456, { size: 14, font: 'sans', color: K.s });
      });
      // ---- right top: infinite-dimensional counterexamples
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 480, 52, 450, 222, { title: '3.64: infinite dimensions split the two halves', color: K.bad });
        // multiplication by x^2 on P(R)
        tx(ctx, 'p ∈ P(R)', 588, 88 + ch / 2, { size: 14.5, color: K.p, align: 'right' });
        tx(ctx, 'x^{2}p', 588, 128 + ch / 2, { size: 14.5, color: K.p, align: 'right' });
        slots(ctx, sx(0), 88, ['a_{0}', 'a_{1}', 'a_{2}', 'a_{3}'], { cw, ch, gap: 6, color: K.p, size: 14 });
        slots(ctx, sx(0), 128, ['0', '0', 'a_{0}', 'a_{1}'], { cw, ch, gap: 6, size: 14, color: i => (i === 0 && p.inf > 0.5 ? K.bad : K.p), textColor: i => (i < 2 ? C.GREY_C : C.WHITE) });
        tx(ctx, '…', 782, 88 + ch / 2, { size: 16 }); tx(ctx, '…', 782, 128 + ch / 2, { size: 16 });
        for (let i = 0; i < 2; i++) vec(ctx, sx(i) + cw / 2, 116, sx(i + 2) + cw / 2, 127, K.T, { width: 1.6, head: 6 });
        // backward shift on F^inf
        tx(ctx, 'x ∈ F^{∞}', 588, 176 + ch / 2, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'Bx', 588, 216 + ch / 2, { size: 14.5, color: K.v, align: 'right' });
        slots(ctx, sx(0), 176, ['1', '0', '0', '0'], { cw, ch, gap: 6, size: 14, color: i => (i === 0 && p.inf > 0.5 ? K.bad : K.v) });
        slots(ctx, sx(0), 216, ['0', '0', '0', '0'], { cw, ch, gap: 6, size: 14, color: () => (p.inf > 0.5 ? K.bad : K.v) });
        tx(ctx, '…', 782, 176 + ch / 2, { size: 16 }); tx(ctx, '…', 782, 216 + ch / 2, { size: 16 });
        for (let i = 0; i < 3; i++) vec(ctx, sx(i + 1) + cw / 2, 204, sx(i) + cw / 2, 215, K.T, { width: 1.6, head: 6 });
        fade(ctx, 0.35 + 0.65 * p.inf, () => {
          tx(ctx, 'injective,', 862, 96, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, '1 ∉ range', 862, 141, { size: 14, color: K.bad });
          tx(ctx, 'surjective,', 862, 184, { size: 13.5, font: 'sans', color: K.s });
          tx(ctx, 'null ≠ {0}', 862, 229, { size: 14, color: K.bad });
          tx(ctx, 'B(x_{1}, x_{2}, x_{3}, ..) = (x_{2}, x_{3}, ..)  kills (1, 0, 0, ..)', 705, 260, { size: 13.5, color: C.GREY_B });
        });
      });
      // ---- right bottom: dim V = dim W < inf
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 480, 284, 450, 188, { title: 'dim V = dim W = n < ∞ (3.65-3.68), here n = 5', color: K.s });
        const bx = 590, u = 60, k = 2 * (1 - p.inj);
        tx(ctx, 'dim V', bx - 10, 330, { size: 14, color: K.v, align: 'right' });
        bar(ctx, bx, 320, 5 * u, 20, K.v, '5');
        tx(ctx, 'by 3.21', bx - 10, 356, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        bar(ctx, bx, 346, k * u, 20, K.bad, 'null T');
        bar(ctx, bx + k * u, 346, (5 - k) * u, 20, K.w, 'range T');
        tx(ctx, 'dim W', bx - 10, 382, { size: 14, color: K.w, align: 'right' });
        bar(ctx, bx, 372, 5 * u, 20, K.w, '', { alpha: 0, dash: [4, 3] });
        bar(ctx, bx, 372, (5 - k) * u, 20, K.w, p.inj > 0.95 ? 'range T = W' : '');
        fade(ctx, 1 - p.pay, () => {
          fade(ctx, p.inj, () => tx(ctx, 'null T = {0}  ⇔  dim range T = 5 = dim W  ⇔  surjective', 705, 418, { size: 13.5, color: K.s }));
        });
        fade(ctx, p.pay, () => {
          tx(ctx, "Tp = ((x^{2}+5x+7)p)'' on P_{m}(R): Tp = 0 forces p = 0, so T is onto", 705, 414, { size: 13.5, color: K.p });
          tx(ctx, "q = 1:  p = 1/2 works, since ((x^{2}+5x+7)/2)'' = 1", 705, 437, { size: 13.5, color: K.p });
          tx(ctx, 'ST = I  ⇒  null T = {0}  ⇒  T invertible  ⇒  TS = I', 705, 460, { size: 14, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, bij: 0, inf: 0, inj: 0, pay: 0 });
    const n = F.note(s, 'Uniqueness (3.60): S_{1} = S_{1}(T S_{2}) = (S_{1} T) S_{2} = S_{2}.');
    s.step('3.59-3.61: S is the unique inverse T<sup>−1</sup> ∈ L(W, V) if ST = I<sub>V</sub> and TS = I<sub>W</sub>', t => {
      F.say(t, n, 'Uniqueness (3.60): S_{1} = S_{1}(T S_{2}) = (S_{1} T) S_{2} = S_{2}.');
    });
    s.step('3.63: Set-theoretic bijection T : V → W has an inverse S : W → V that is automatically linear', t => {
      t.to(L, { bij: 1 }, { dur: 1.0 });
      F.say(t, n, 'Because T(S w_{1} + S w_{2}) = w_{1} + w_{2} = T(S(w_{1} + w_{2})), injectivity of T gives S w_{1} + S w_{2} = S(w_{1} + w_{2}).');
    });
    s.step('3.64 Warning: on infinite-dimensional V → V, injectivity and surjectivity decouple completely', t => {
      t.to(L, { eA: 0, eB: 1, inf: 1 }, { dur: 1.0 });
      F.say(t, n, 'x^{2} * p misses 1 ∈ P(R); backward shift kills (1, 0, 0, …) in F^{∞}.');
    });
    s.step('3.65 Finite-dimensional magic (dim V = dim W &lt; ∞): dim V = dim null T + dim range T', t => {
      t.to(L, { eB: 0, eC: 1, inj: 1 }, { dur: 1.3 });
      F.say(t, n, 'dim null T = 0 ⇔ dim range T = dim V = dim W ⇔ range T = W (2.39).');
    });
    s.step("3.67-3.68 Payoffs: ((x<sup>2</sup>+5x+7)p)″ = q solved on P<sub>m</sub>(R) via null T = {0}; ST = I ⇔ TS = I", t => {
      t.to(L, { pay: 1 }, { dur: 1.0 });
      F.say(t, n, 'One-sided inverse ST = I forces T injective ⇒ T invertible (3.65) ⇒ S = T^{−1}, so TS = I.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3.69-3.78
  (function () {
    const id = 's-isomorphism-matrix-action-369-378';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3D (3.69-3.78): isomorphisms, dim L(V, W) = mn, and M(Tv) = M(T)M(v)');
    const MD = [['0', '1', '0', '0', '0'], ['0', '0', '2', '0', '0'], ['0', '0', '0', '3', '0'], ['0', '0', '0', '0', '4']];
    const Mv = ['2', '-7', '0', '5', '1'], MDv = ['-7', '0', '15', '4'];
    const L = F.layer(s, (ctx, p) => {
      // ---- top left: an isomorphism matches bases
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 30, 52, 430, 210, { title: 'Isomorphism: send a basis to a basis (3.69-3.70)', color: K.v });
        blob(ctx, 125, 148, 70, 54, K.v); blob(ctx, 365, 148, 70, 54, K.w);
        const lv = ['1', 'x', 'x^{2}'], lw = ['e_{1}', 'e_{2}', 'e_{3}'];
        lv.forEach((l, i) => {
          const y = 118 + i * 30;
          tx(ctx, l, 125, y, { size: 16, color: K.p });
          tx(ctx, lw[i], 365, y, { size: 16, color: K.w });
          vec(ctx, 150, y, 336, y, K.T, { width: 2, head: 8 });
        });
        tx(ctx, 'T', 243, 104, { size: 15, color: K.T });
        tx(ctx, 'V = P_{2}(R), dim 3', 125, 216, { size: 14, color: K.v });
        tx(ctx, 'W = R^{3}, dim 3', 365, 216, { size: 14, color: K.w });
        eqn(ctx, [['Σ c_{k}v_{k} ↦ Σ c_{k}w_{k}:  ', C.GREY_B], ['3 + 2x - x^{2}', K.p], ['  ↦  ', K.T], ['(3, 2, -1)', K.w]], 245, 243, { size: 15 });
      });
      // ---- bottom left: L(V, W) and F^{m,n}
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 30, 272, 430, 200, { title: 'M : L(V, W) → F^{m,n}, here n = dim V = 3, m = dim W = 2', color: K.T });
        const cells = [['A_{1,1}', 'A_{1,2}', 'A_{1,3}'], ['A_{2,1}', 'A_{2,2}', 'A_{2,3}']];
        ['M(Tv_{1})', 'M(Tv_{2})', 'M(Tv_{3})'].forEach((l, k) => tx(ctx, l, 70 + k * 64 + 32, 314, { size: 13.5, color: K.w }));
        matrix(ctx, 70, 328, cells, { cw: 64, ch: 32, size: 14.5, bg: (r, c) => (p.cnt * 6 > r * 3 + c + 0.5 ? K.s : null) });
        fade(ctx, p.cnt, () => {
          for (let r = 0; r < 2; r++) for (let c = 0; c < 3; c++) {
            const k = r * 3 + c;
            fade(ctx, clamp(p.cnt * 6 - k), () => tx(ctx, String(k + 1), 70 + c * 64 + 56, 328 + r * 32 + 9, { size: 13, font: 'sans', color: K.s }));
          }
        });
        tx(ctx, 'one free entry per', 365, 344, { size: 13.5, font: 'sans', color: C.GREY_B });
        tx(ctx, 'basis matrix', 365, 362, { size: 13.5, font: 'sans', color: C.GREY_B });
        fade(ctx, 0.4 + 0.6 * p.cnt, () => tx(ctx, 'dim = 2 · 3 = 6', 365, 386, { size: 15, color: K.s }));
        tx(ctx, 'M(T) = 0  ⇒  every Tv_{k} = 0  ⇒  T = 0   (injective)', 245, 422, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'any A gives Tv_{k} = Σ_{j} A_{j,k}w_{j} by 3.4   (surjective)', 245, 448, { size: 13.5, color: C.GREY_A });
      });
      // ---- right: the matrix of a vector and the commuting square, T = D on P_4(R)
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 480, 52, 450, 420, { title: 'D p = p\' : P_{4}(R) → P_{3}(R), standard bases', color: K.w });
        const xv = 540, xm = 618, xd = 834, yv = 176, ym = 191;
        tx(ctx, 'v ∈ P_{4}(R)', 560, 96, { size: 14, color: K.v });
        tx(ctx, 'Dv ∈ P_{3}(R)', 854, 96, { size: 14, color: K.w });
        tx(ctx, '2 - 7x + 5x^{3} + x^{4}', 560, 122, { size: 14.5, color: K.p });
        tx(ctx, '-7 + 15x^{2} + 4x^{3}', 854, 122, { size: 14.5, color: K.p });
        vec(ctx, 638, 122, 786, 122, K.T, { width: 2.2, head: 9 }); tx(ctx, 'D', 712, 108, { size: 15, color: K.T });
        vec(ctx, 560, 136, 560, 170, C.GREY_B, { width: 1.6, head: 7 }); tx(ctx, 'M', 572, 153, { size: 14, color: C.GREY_B, align: 'left' });
        vec(ctx, 854, 136, 854, 185, C.GREY_B, { width: 1.6, head: 7 }); tx(ctx, 'M', 866, 160, { size: 14, color: C.GREY_B, align: 'left' });
        const lit = j => clamp(p.mul * 4 - j);
        column(ctx, xv, yv, Mv, { cw: 40, ch: 30, color: i => (i >= 1 && lit(i - 1) > 0.5 ? K.hi : K.v), textColor: () => C.WHITE });
        matrix(ctx, xm, ym, MD, {
          cw: 30, ch: 30, size: 14.5, bracket: K.T,
          color: (r, c) => (MD[r][c] === '0' ? C.GREY_C : C.WHITE),
          bg: (r, c) => {
            if (p.rk > 0.5) return c === 0 ? K.bad : K.w;
            if (p.mul > 0 && c === r + 1 && lit(r) > 0.5) return K.hi;
            if (p.col > 0.5 && p.mul === 0 && c === 3) return K.hi;
            return null;
          }
        });
        vec(ctx, 584, 251, 612, 251, K.T, { width: 1.8, head: 7 });
        tx(ctx, '=', 800, 251, { size: 18, color: C.GREY_A });
        column(ctx, xd, ym, MDv, { cw: 40, ch: 30, color: i => (lit(i) > 0.5 ? K.hi : K.w) });
        tx(ctx, 'M(v) ∈ F^{5,1}', 560, 344, { size: 14, color: K.v });
        tx(ctx, 'M(D) ∈ F^{4,5}', 693, 344, { size: 14, color: K.T });
        tx(ctx, 'M(Dv) ∈ F^{4,1}', 854, 344, { size: 14, color: K.w });
        fade(ctx, stA(p.st, 3), () => tx(ctx, 'column 4 of M(D) is M(Dx^{3}) = M(3x^{2})', 705, 380, { size: 14, color: K.hi }));
        fade(ctx, stA(p.st, 4), () => tx(ctx, 'rows times M(v): 1(-7), 2(0), 3(5), 4(1) = -7, 0, 15, 4 = M(Dv)', 705, 406, { size: 14, color: K.hi }));
        fade(ctx, stA(p.st, 5), () => {
          tx(ctx, 'column 1 is 0, columns 2-5 are independent:', 705, 432, { size: 13.5, font: 'sans', color: K.w });
          tx(ctx, 'column rank M(D) = 4 = dim range D = dim P_{3}(R)', 705, 456, { size: 14, color: K.w });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, cnt: 0, col: 0, mul: 0, rk: 0, st: 1 });
    const n = F.note(s, 'Matching bases sum c_{k} v_{k} → sum c_{k} w_{k} proves V ≅ W iff dim V = dim W.');
    s.step('3.69-3.70: An isomorphism is an invertible linear map (structure-preserving relabeling)', t => {
      F.say(t, n, 'Matching bases sum c_{k} v_{k} → sum c_{k} w_{k} proves V ≅ W iff dim V = dim W.');
    });
    s.step('3.71-3.72: With fixed bases of V (dim n) and W (dim m), M : L(V, W) → F<sup>m,n</sup> is linear and injective', t => {
      t.to(L, { eA: 0, eB: 1, cnt: 1 }, { dur: 1.4 });
      F.say(t, n, 'Surjectivity comes straight from the Linear Map Lemma (3.4); hence dim L(V, W) = mn = (dim V)(dim W).');
    });
    s.step('3.73-3.75: M(v) packs basis coordinates b<sub>1</sub>, …, b<sub>n</sub> of v into an n-by-1 column matrix', t => {
      t.to(L, { eB: 0, eC: 1, col: 1, st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Ex 3.74: M(2 − 7x + 5x^{3} + x^{4}) in P_{4}(R) is [2, −7, 0, 5, 1]^{t}; col k of M(T) equals M(Tv_{k}).');
    });
    s.step('3.76 Commuting diagram: applying T ∈ V → W matches multiplying by M(T) in F<sup>n,1</sup> → F<sup>m,1</sup>', t => {
      t.to(L, { mul: 1, st: 4 }, { dur: 1.6 });
      F.say(t, n, 'M(Tv) = sum b_{k} M(Tv_{k}) = sum b_{k} M(T)_{.,k} = M(T) M(v) (via 3.50).');
    });
    s.step('3.78 Basis-invariance of column rank: M : W → F<sup>m,1</sup> maps range T = span(Tv<sub>k</sub>) onto the column span of M(T)', t => {
      t.to(L, { mul: 0, rk: 1, st: 5 }, { dur: 0.9 });
      F.say(t, n, 'Therefore column rank(M(T)) = dim range T is the same for every choice of bases of V and W.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3.79-3.86
  (function () {
    const id = 's-change-of-basis-formula-379-386';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3D (3.79-3.86): the transition matrix C = M(I, u, v) and A = C^{-1}BC on F^{2}');
    const P = plane({ x: 50, y: 92, w: 390, h: 190, xr: [-0.6, 10.6], yr: [-0.8, 3.8], ticks: { x: [4, 6, 8, 10], y: [2, 3] } });
    const u1 = [4, 2], u2 = [5, 3], Tu1 = [8, 2], Tu2 = [10, 3];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the two bases in the plane
      panel(ctx, 30, 52, 430, 420, { title: 'u = ((4, 2), (5, 3)) and v = standard basis of F^{2}', color: K.v });
      P.draw(ctx);
      const O = [0, 0];
      // C columns: u_k in v-coordinates
      fade(ctx, stA(p.st, 2), () => {
        pv(ctx, P, O, [4, 0], K.w, { width: 1.8, dash: [5, 4], head: 7 });
        pv(ctx, P, [4, 0], u1, K.w, { width: 1.8, dash: [5, 4], head: 7 });
        tx(ctx, '4e_{1}', P.X(3), P.Y(0) + 14, { size: 14, color: K.w });
        tx(ctx, '2e_{2}', P.X(4) + 6, P.Y(0.8), { size: 14, color: K.w, align: 'left' });
      });
      // C^{-1} column 1: e_1 = (3/2)u_1 - u_2
      fade(ctx, stA(p.st, 3) * (1 - clamp(p.st - 3)), () => {
        pv(ctx, P, O, [6, 3], K.v, { width: 1.8, dash: [5, 4], head: 7, u: clamp(p.inv * 2) });
        pv(ctx, P, [6, 3], [1, 0], K.v, { width: 1.8, dash: [5, 4], head: 7, u: clamp(p.inv * 2 - 1) });
        tx(ctx, '(3/2)u_{1}', P.X(6) + 4, P.Y(3) - 12, { size: 14, color: K.v, align: 'left' });
        tx(ctx, '-u_{2}', P.X(2.3), P.Y(0.4), { size: 14, color: K.v, align: 'left' });
      });
      // T(x, y) = (2x, y) moves u_k to Tu_k
      fade(ctx, p.tmap, () => {
        pv(ctx, P, O, Tu1, C.GOLD_E, { width: 2.4 });
        pv(ctx, P, O, Tu2, C.GOLD_E, { width: 2.4 });
        bow(ctx, P.X(4) + 4, P.Y(2) - 4, P.X(8) - 4, P.Y(2) - 4, K.T, { bend: -16, width: 1.8, head: 7, u: p.tmap });
        bow(ctx, P.X(5) + 4, P.Y(3) - 4, P.X(10) - 6, P.Y(3) - 4, K.T, { bend: -16, width: 1.8, head: 7, u: p.tmap });
        tx(ctx, 'Tu_{1}', P.X(8) + 4, P.Y(2) + 14, { size: 14, color: C.GOLD_E, align: 'left' });
        tx(ctx, 'Tu_{2}', P.X(10) - 2, P.Y(3) + 16, { size: 14, color: C.GOLD_E, align: 'right' });
        tx(ctx, p.back > 0.5 ? 'T, and T^{-1} dashed' : 'T', P.X(7.5), P.Y(3) - 24, { size: 14, color: K.T });
      });
      fade(ctx, p.back, () => {
        bow(ctx, P.X(8) - 4, P.Y(2) + 6, P.X(4) + 6, P.Y(2) + 6, C.GOLD_E, { bend: -16, width: 1.8, head: 7, dash: [5, 4] });
        bow(ctx, P.X(10) - 6, P.Y(3) + 6, P.X(5) + 6, P.Y(3) + 6, C.GOLD_E, { bend: -16, width: 1.8, head: 7, dash: [5, 4] });
      });
      pv(ctx, P, O, [1, 0], p.inv > 0.5 && p.st < 3.5 ? K.hi : K.w, { width: 2.6 });
      pv(ctx, P, O, [0, 1], K.w, { width: 2.6 });
      tx(ctx, 'e_{1}', P.X(1), P.Y(0) + 14, { size: 14, color: K.w });
      tx(ctx, 'e_{2}', P.X(0) - 6, P.Y(1), { size: 14, color: K.w, align: 'right' });
      pv(ctx, P, O, u1, K.v, { width: 2.8 }); pv(ctx, P, O, u2, K.v, { width: 2.8 });
      tx(ctx, 'u_{1}', P.X(4) + 2, P.Y(2) + 14, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'u_{2}', P.X(5) - 4, P.Y(3) - 12, { size: 15, color: K.v, align: 'right' });
      // narration lines under the plane
      fade(ctx, 1 - clamp(p.st - 1), () => {
        tx(ctx, 'M(I, v) = M(I, v, v): each e_{k} goes to itself,', 245, 330, { size: 14, color: C.GREY_A });
        tx(ctx, 'so column k is the k-th standard column', 245, 354, { size: 14, color: C.GREY_A });
      });
      fade(ctx, stA(p.st, 2), () => tx(ctx, 'u_{1} = 4e_{1} + 2e_{2},  u_{2} = 5e_{1} + 3e_{2}: the columns of C', 245, 316, { size: 14, color: K.w }));
      fade(ctx, stA(p.st, 3), () => tx(ctx, 'e_{1} = (3/2)u_{1} - u_{2}: column 1 of C^{-1}', 245, 342, { size: 14, color: K.v }));
      fade(ctx, stA(p.st, 4), () => {
        tx(ctx, 'T(x, y) = (2x, y):  Tu_{1} = (8, 2) = 7u_{1} - 4u_{2}', 245, 368, { size: 14, color: C.GOLD_E });
        tx(ctx, 'Tu_{2} = (10, 3) = (15/2)u_{1} - 4u_{2}', 245, 392, { size: 14, color: C.GOLD_E });
      });
      fade(ctx, stA(p.st, 5), () => tx(ctx, 'T^{-1}(x, y) = (x/2, y) carries Tu_{k} back to u_{k}', 245, 420, { size: 14, color: C.GOLD_E }));
      tx(ctx, 'blue: basis u,  teal: basis v', 245, 452, { size: 13.5, font: 'sans', color: C.GREY_B });

      // ---- right: the matrices
      panel(ctx, 480, 52, 450, 420, { title: 'Matrices of I and T in the bases u and v', color: K.T });
      const I2 = [['1', '0'], ['0', '1']];
      fade(ctx, Math.max(0.2, stA(p.st, 1)), () => {
        tx(ctx, 'M(I, v) =', 572, 110, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 580, 84, I2, { cw: 36, ch: 26, size: 15, color: (r, c) => (r === c ? K.hi : C.GREY_C) });
        tx(ctx, '3.81:  M(ST, u, w) =', 790, 98, { size: 14, color: C.GREY_A });
        eqn(ctx, [['M(S, v, w)', K.T], [' M(T, u, v)', C.GOLD_E]], 790, 122, { size: 14 });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 2)), () => {
        eqn(ctx, [['S = T = I:  ', C.GREY_B], ['M(I, v, u)', K.v], [' ', C.GREY_A], ['M(I, u, v)', K.w], [' = M(I, u, u) = I', C.GREY_A]], 705, 166, { size: 14.5 });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 3)), () => {
        tx(ctx, 'C = M(I, u, v) =', 640, 222, { size: 14.5, color: K.w, align: 'right' });
        matrix(ctx, 646, 196, [['4', '5'], ['2', '3']], { cw: 34, ch: 26, size: 15, bracket: K.w });
        tx(ctx, 'C^{-1} =', 786, 222, { size: 14.5, color: K.v, align: 'right' });
        matrix(ctx, 792, 196, [['3/2', '-5/2'], ['-1', '2']], { cw: 52, ch: 26, size: 15, bracket: K.v, color: (r, c) => (c === 0 && p.inv > 0.5 ? K.hi : C.WHITE) });
        tx(ctx, 'det C = 4 · 3 - 5 · 2 = 2,   C^{-1} = M(I, v, u)', 705, 268, { size: 14, color: C.GREY_A });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 4)), () => {
        eqn(ctx, [['A = ', C.GREY_A], ['M(I, v, u)', K.v], [' M(T, v, v) ', K.T], ['M(I, u, v)', K.w], [' = C^{-1}BC', C.GREY_A]], 705, 304, { size: 14.5 });
        tx(ctx, 'B =', 556, 344, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 562, 318, [['2', '0'], ['0', '1']], { cw: 34, ch: 26, size: 15, bracket: K.T });
        tx(ctx, 'A = C^{-1}BC =', 760, 344, { size: 15, color: C.GOLD_E, align: 'right' });
        matrix(ctx, 766, 318, [['7', '15/2'], ['-4', '-4']], { cw: 52, ch: 26, size: 15, bracket: C.GOLD_E });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 5)), () => {
        tx(ctx, 'M(T)M(T^{-1}) =', 612, 428, { size: 14.5, color: C.GREY_A, align: 'right' });
        matrix(ctx, 618, 402, [['2', '0'], ['0', '1']], { cw: 34, ch: 26, size: 15, bracket: K.T });
        matrix(ctx, 698, 402, [['1/2', '0'], ['0', '1']], { cw: 44, ch: 26, size: 15, bracket: C.GOLD_E });
        tx(ctx, '= I', 800, 428, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'v basis, T(x, y) = (2x, y)', 705, 388, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
    }, { st: 1, inv: 0, tmap: 0, back: 0 });
    const n = F.note(s, 'Explicit-basis product law (3.81): M(ST, u, w) = M(S, v, w) M(T, u, v) for bases u of U, v of V, w of W.');
    s.step('3.79-3.81: Shorthand M(T, v) = M(T, v, v) for operators T ∈ L(V); M(I, v) = I (ones on the diagonal)', t => {
      F.say(t, n, 'Explicit-basis product law (3.81): M(ST, u, w) = M(S, v, w) M(T, u, v) for bases u of U, v of V, w of W.');
    });
    s.step('3.82: Apply 3.81 to I ∘ I = I with bases u and v → M(I, v, u) M(I, u, v) = I', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'Column k of C = M(I, u, v) expands u_{k} in basis v_{1}, …, v_{n}.');
    });
    s.step('3.83 Concrete 2x2 check: u = ((4,2), (5,3)) and standard v = ((1,0), (0,1)) on F<sup>2</sup>', t => {
      t.to(L, { st: 3, inv: 1 }, { dur: 1.2 });
      F.say(t, n, 'C = [[4, 5], [2, 3]] has det 2, so M(I, v, u) = C^{−1} = [[3/2, −5/2], [−1, 2]].');
    });
    s.step('3.84 Change-of-basis chain: T = I ∘ T ∘ I from u → v → v → u', t => {
      t.to(L, { st: 4, tmap: 1 }, { dur: 1.2 });
      F.say(t, n, 'M(T, u, v) = M(T, v, v) M(I, u, v) = B C, then A = M(I, v, u) M(T, u, v) = C^{−1} B C.');
    });
    s.step('3.86 Matrix of inverse: I = M(I) = M(T T<sup>−1</sup>) = M(T) M(T<sup>−1</sup>) and M(T<sup>−1</sup>) M(T) = I', t => {
      t.to(L, { st: 5, back: 1 }, { dur: 1.0 });
      F.say(t, n, 'Uniqueness of the matrix inverse gives M(T^{−1}) = (M(T))^{−1}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3.87-3.94
  (function () {
    const id = 's-products-and-direct-sums-387-394';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3E (3.87-3.94): products of vector spaces and the direct-sum dimension test');
    const P = plane({ x: 500, y: 82, w: 410, h: 250, xr: [-3.5, 4.5], yr: [-2.5, 3.5], xlab: 'x', ylab: 'y' });
    // a nested pair ((a, b), (c, d, e)) drawn as two outer boxes holding slots
    function pair(ctx, x, y, a, b, o = {}) {
      const cw = o.cw ?? 34, ch = o.ch ?? 26, g = o.gap ?? 4, pad = 4, gap = o.sep ?? 14;
      const w1 = a.length * (cw + g) - g + 2 * pad, w2 = b.length * (cw + g) - g + 2 * pad;
      F.panel(ctx, x, y - pad, w1, ch + 2 * pad, { radius: 5, color: o.c1 || K.v, width: 1.3 });
      F.panel(ctx, x + w1 + gap, y - pad, w2, ch + 2 * pad, { radius: 5, color: o.c2 || K.w, width: 1.3 });
      slots(ctx, x + pad, y, a, { cw, ch, gap: g, size: o.size ?? 14, color: o.c1 || K.v, textColor: o.t1 });
      slots(ctx, x + w1 + gap + pad, y, b, { cw, ch, gap: g, size: o.size ?? 14, color: o.c2 || K.w, textColor: o.t2 });
      return x + w1 + gap + w2;
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: lists of vectors
      panel(ctx, 30, 52, 430, 420, { title: 'V_{1} × V_{2}: lists with one vector per slot', color: K.v });
      fade(ctx, 0.55 + 0.45 * stA(p.st, 1) / 1, () => {
        tx(ctx, 'slot 1 ∈ P_{5}(R)', 160, 92, { size: 14, color: K.p });
        tx(ctx, 'slot 2 ∈ R^{3}', 318, 92, { size: 14, color: K.v });
        const rows = [['', '5 - 6x + 4x^{2}', ['3', '8', '7']], ['+', 'x^{5} + 2x', ['1', '-1', '0']], ['=', '5 - 4x + 4x^{2} + x^{5}', ['4', '7', '7']]];
        rows.forEach(([op, poly, tri], i) => {
          const y = 104 + i * 34 + (i === 2 ? 6 : 0);
          tx(ctx, op, 62, y + 13, { size: 17, color: C.GREY_A });
          tx(ctx, '(', 76, y + 13, { size: 22, color: C.GREY_B });
          slots(ctx, 84, y, [poly], { cw: 152, ch: 26, size: 14, color: K.p, textColor: i === 2 ? K.hi : C.WHITE });
          tx(ctx, ',', 244, y + 18, { size: 18, color: C.GREY_B });
          slots(ctx, 254, y, tri, { cw: 32, ch: 26, gap: 4, size: 14, color: K.v, textColor: () => (i === 2 ? K.hi : C.WHITE) });
          tx(ctx, ')', 364, y + 13, { size: 22, color: C.GREY_B });
        });
        seg(ctx, 60, 172, 370, 172, C.GREY_C, { width: 1 });
        tx(ctx, 'zero (0, (0, 0, 0)),   λ(p, x) = (λp, λx)', 230, 224, { size: 14, color: K.s });
      });
      // R^2 x R^3 versus R^5
      fade(ctx, Math.max(0.2, stA(p.st, 2)), () => {
        tx(ctx, 'R^{2} × R^{3}', 138, 262, { size: 15, color: C.GREY_A, align: 'right' });
        pair(ctx, 150, 249, ['x_{1}', 'x_{2}'], ['x_{3}', 'x_{4}', 'x_{5}']);
        tx(ctx, 'a 2-list', 384, 262, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        fade(ctx, 0.2 * (1 - p.flat), () => slots(ctx, 165, 293, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', 'x_{5}'], { cw: 34, ch: 26, gap: 4, size: 14, color: C.GREY_B }));
        fade(ctx, Math.max(0.2, p.flat), () => {
          tx(ctx, 'R^{5}', 138, 306, { size: 15, color: C.GREY_A, align: 'right' });
          tx(ctx, 'a 5-list', 384, 306, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        });
        const from = [154, 192, 254, 292, 330], to = [165, 203, 241, 279, 317];
        from.forEach((fx, i) => {
          if (p.flat <= 0.01) return;
          const x = lerp(fx, to[i], p.flat), y = lerp(249, 293, p.flat);
          slots(ctx, x, y, ['x_{' + (i + 1) + '}'], { cw: 34, ch: 26, size: 14, color: C.GREY_B });
        });
      });
      // basis of R^2 x R^3
      fade(ctx, Math.max(0.2, stA(p.st, 3)), () => {
        for (let r = 0; r < 5; r++) {
          const a = ['0', '0'], b = ['0', '0', '0'];
          if (r < 2) a[r] = '1'; else b[r - 2] = '1';
          pair(ctx, 70, 340 + r * 25, a, b, { cw: 22, ch: 19, gap: 3, size: 13, sep: 10, t1: i => (a[i] === '1' ? K.hi : C.GREY_C), t2: i => (b[i] === '1' ? K.hi : C.GREY_C) });
        }
        seg(ctx, 228, 338, 236, 338, K.v); seg(ctx, 236, 338, 236, 382, K.v); seg(ctx, 228, 382, 236, 382, K.v);
        tx(ctx, 'basis of V_{1} in slot 1', 244, 360, { size: 13.5, color: K.v, align: 'left' });
        seg(ctx, 228, 388, 236, 388, K.w); seg(ctx, 236, 388, 236, 457, K.w); seg(ctx, 228, 457, 236, 457, K.w);
        tx(ctx, 'basis of V_{2} in slot 2', 244, 412, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'length 2 + 3 = 5', 244, 438, { size: 14, color: K.s, align: 'left' });
      });

      // ---- right: three lines in R^2 and the summation map
      panel(ctx, 480, 52, 450, 420, { title: 'Γ : V_{1} × V_{2} × V_{3} → V_{1} + V_{2} + V_{3} = R^{2}', color: K.T });
      fade(ctx, 0.55 + 0.45 * clamp(p.st - 3), () => {
        P.draw(ctx);
        line(ctx, P, [0, 0], [1, 0], K.U, { width: 2.2 });
        line(ctx, P, [0, 0], [1, 2], K.U, { width: 2.2 });
        line(ctx, P, [0, 0], [3, 2], K.U, { width: 2.2 });
        tx(ctx, 'V_{1}', P.X(4.3), P.Y(0) + 14, { size: 14.5, color: K.U, align: 'right' });
        tx(ctx, 'V_{2}', P.X(-1.1) + 10, P.Y(-2.2), { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'V_{3}', P.X(4.3), P.Y(2.87) - 12, { size: 14.5, color: K.U, align: 'right' });
        pv(ctx, P, [0, 0], [2, 0], K.v, { u: clamp(p.tri * 3), width: 3 });
        pv(ctx, P, [2, 0], [3, 2], K.v, { u: clamp(p.tri * 3 - 1), width: 3 });
        pv(ctx, P, [3, 2], [0, 0], K.v, { u: clamp(p.tri * 3 - 2), width: 3 });
        fade(ctx, clamp(p.tri * 3), () => tx(ctx, 'v_{1}', P.X(1), P.Y(0) + 15, { size: 15, color: K.v }));
        fade(ctx, clamp(p.tri * 3 - 1), () => tx(ctx, 'v_{2}', P.X(2.6) + 8, P.Y(1) + 4, { size: 15, color: K.v, align: 'left' }));
        fade(ctx, clamp(p.tri * 3 - 2), () => {
          tx(ctx, 'v_{3}', P.X(1.2), P.Y(1.35), { size: 15, color: K.v });
          dot(ctx, P.X(0), P.Y(0), K.bad, 6);
        });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 4)), () => {
        tx(ctx, 'Γ(v_{1}, v_{2}, v_{3}) = (2, 0) + (1, 2) + (-3, -2) = 0', 705, 352, { size: 14.5, color: K.bad });
        tx(ctx, 'Γ is onto by definition of the sum; this nonzero list lies in null Γ', 705, 376, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 5)), () => {
        const bx = 690, u = 70;
        tx(ctx, 'dim domain', bx - 10, 405, { size: 13.5, font: 'sans', color: K.v, align: 'right' });
        bar(ctx, bx, 396, u, 18, K.v, '1'); bar(ctx, bx + u, 396, u, 18, K.v, '1'); bar(ctx, bx + 2 * u, 396, u, 18, K.v, '1');
        tx(ctx, 'by 3.21', bx - 10, 429, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        bar(ctx, bx, 420, u, 18, K.bad, 'null Γ');
        bar(ctx, bx + u, 420, 2 * u, 18, K.w, 'dim R^{2} = 2');
        tx(ctx, '3 ≠ 2: not direct.   V_{1} + V_{2} alone: 1 + 1 = 2, so V_{1} ⊕ V_{2}', 705, 458, { size: 14, color: K.s });
      });
    }, { st: 1, flat: 0, tri: 0 });
    const n = F.note(s, 'Ex 3.88 in P_{5}(R) × R^{3} pairs a polynomial in slot 1 with a 3-tuple in slot 2.');
    s.step('3.87-3.89: V<sub>1</sub> × ⋯ × V<sub>m</sub> adds and scales slot-by-slot with zero (0, …, 0)', t => {
      F.say(t, n, 'Ex 3.88 in P_{5}(R) × R^{3} pairs a polynomial in slot 1 with a 3-tuple in slot 2.');
    });
    s.step('3.90 Type distinction: ((x<sub>1</sub>,x<sub>2</sub>), (x<sub>3</sub>,x<sub>4</sub>,x<sub>5</sub>)) in R<sup>2</sup> × R<sup>3</sup> is a 2-list, not a 5-list', t => {
      t.to(L, { st: 2 }, { dur: 0.6 });
      t.to(L, { flat: 1 }, { dur: 1.1 });
      F.say(t, n, 'Flattening ((x_{1},x_{2}),(x_{3},x_{4},x_{5})) → (x_{1},x_{2},x_{3},x_{4},x_{5}) is a natural isomorphism R^{2} × R^{3} → R^{5}.');
    });
    s.step('3.91-3.92: Put each basis vector of V<sub>k</sub> in slot k and 0 in all other slots', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Concatenating across k = 1, …, m gives a basis of length dim V_{1} + ⋯ + dim V_{m}.');
    });
    s.step('3.93 Summation map Γ : V<sub>1</sub> × ⋯ × V<sub>m</sub> → V<sub>1</sub> + ⋯ + V<sub>m</sub> is always surjective', t => {
      t.to(L, { st: 4 }, { dur: 0.7 });
      t.to(L, { tri: 1 }, { dur: 1.5 });
      F.say(t, n, 'null Γ = {(v_{1}, …, v_{m}) : v_{1}+…+v_{m} = 0} equals {0} iff V_{1}+…+V_{m} is a direct sum (1.45).');
    });
    s.step('3.94 Apply Rank-Nullity (3.21) to surjective Γ: Γ injective ⇔ dim domain = dim(V<sub>1</sub> + ⋯ + V<sub>m</sub>)', t => {
      t.to(L, { st: 5 }, { dur: 0.9 });
      F.say(t, n, 'Proves V_{1}+…+V_{m} is a direct sum iff dim(V_{1}+…+V_{m}) = dim V_{1} + ⋯ + dim V_{m}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3.95-3.105
  (function () {
    const id = 's-translates-quotient-space-395-3105';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3E (3.95-3.105): translates of U = {(x, 2x)} and the quotient space V/U');
    const P = plane({ x: 44, y: 84, w: 412, h: 378, xr: [-10, 20], yr: [-5, 22], step: 5, ticks: { x: [15], y: [5, 10, 15, 20] } });
    const d = [1, 2];
    // number line for V/U: the coset (x, y) + U is labelled by its x-intercept x - y/2
    const NX = c => 532 + (c + 10) * 12.4, NY = 436;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 440, 420, { title: 'V = R^{2}, U = {(x, 2x)}: cosets are slope-2 lines', color: K.U });
      P.draw(ctx);
      // the family V/U
      fade(ctx, 0.5 - 0.3 * clamp(p.st - 1), () => {
        for (const c of [-5, -2.5, 2.5, 5, 10, 12.5, 15]) line(ctx, P, [c, 0], d, C.BLUE_E, { width: 1.2 });
      });
      line(ctx, P, [0, 0], d, K.U, { width: 2.6 + 1.6 * p.zero });
      tx(ctx, p.zero > 0.5 ? 'U = 0 + U' : 'U', P.X(10.5) - 8, P.Y(21), { size: 15, color: K.U, align: 'right' });
      // v + U, with v = (17, 20)
      fade(ctx, 1 - 0.5 * clamp(p.st - 2), () => {
        line(ctx, P, [7, 0], d, K.v, { width: 2.6 });
        pv(ctx, P, [0, 0], [17, 20], K.v, { width: 2.4 });
        pv(ctx, P, [7, 0], [17, 20], K.U, { width: 1.8, dash: [6, 4], head: 8 });
        dot(ctx, P.X(17), P.Y(20), K.v, 5); dot(ctx, P.X(7), P.Y(0), K.v, 5);
        tx(ctx, '(17, 20)', P.X(17) - 8, P.Y(20) - 12, { size: 14, color: K.v, align: 'right' });
        tx(ctx, '(7, 0)', P.X(7) - 6, P.Y(0) + 13, { size: 14, color: K.v, align: 'right' });
        tx(ctx, '(10, 20) ∈ U', P.X(12) + 8, P.Y(10), { size: 14, color: K.U, align: 'left' });
      });
      // 3.101: a disjoint coset
      fade(ctx, stA(p.st, 2), () => {
        line(ctx, P, [10, 0], d, C.BLUE_E, { width: 2.4, dash: [8, 5] });
        dot(ctx, P.X(10), P.Y(0), C.BLUE_E, 5);
        tx(ctx, '(10, 0) + U', P.X(9.3), P.Y(-3.2), { size: 14, color: C.BLUE_E, align: 'left' });
      });
      // 3.102: sum of cosets with two choices of representatives
      fade(ctx, stA(p.st, 3), () => {
        line(ctx, P, [3, 0], d, K.v, { width: 1.8 }); line(ctx, P, [5, 0], d, K.v, { width: 1.8 });
        line(ctx, P, [8, 0], d, K.hi, { width: 2.2 });
        for (const q of [[3, 0], [4, 2], [5, 0], [6, 2]]) dot(ctx, P.X(q[0]), P.Y(q[1]), K.v, 4.5);
        for (const q of [[8, 0], [10, 4]]) dot(ctx, P.X(q[0]), P.Y(q[1]), K.hi, 5.5);
        tx(ctx, '(10, 4)', P.X(10) + 7, P.Y(4) + 4, { size: 13.5, color: K.hi, align: 'left' });
      });
      // 3.103: additive inverse
      fade(ctx, stA(p.st, 4), () => {
        line(ctx, P, [-7, 0], d, C.BLUE_D, { width: 2.2 });
        dot(ctx, P.X(-7), P.Y(0), C.BLUE_D, 5);
        tx(ctx, '(-7, 0) + U', P.X(-7) + 6, P.Y(0) + 14, { size: 14, color: C.BLUE_D, align: 'left' });
      });
      // 3.104: the quotient map slides each point along its coset to the x-axis
      fade(ctx, p.pi, () => {
        seg(ctx, P.X(-10), P.Y(0), P.X(20), P.Y(0), K.w, { width: 3 });
        for (const [a, b] of [[[17, 20], [7, 0]], [[4, 2], [3, 0]], [[6, 2], [5, 0]], [[10, 4], [8, 0]], [[-4, 6], [-7, 0]], [[5, 10], [0, 0]]]) {
          pv(ctx, P, a, b, K.T, { u: p.pi, width: 1.8, head: 7 });
        }
        tx(ctx, 'π', P.X(13.3), P.Y(14), { size: 16, color: K.T });
      });

      // ---- right: the algebra, and V/U as a line of cosets
      panel(ctx, 490, 52, 440, 420, { title: 'Coset arithmetic in V/U', color: K.v });
      fade(ctx, Math.max(0.2, stA(p.st, 1)), () => {
        tx(ctx, '(17, 20) + U = (7, 0) + U', 710, 92, { size: 15, color: K.v });
        tx(ctx, 'since (17, 20) - (7, 0) = (10, 20) ∈ U', 710, 116, { size: 14, color: C.GREY_A });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 2)), () => {
        tx(ctx, 'v + u_{1} = w + u_{2}  ⇒  v - w = u_{2} - u_{1} ∈ U', 710, 150, { size: 14, color: C.GREY_A });
        tx(ctx, '(17, 20) - (10, 0) = (7, 20) ∉ U: disjoint lines', 710, 174, { size: 14, color: C.BLUE_E });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 3)), () => {
        tx(ctx, '((3, 0) + U) + ((5, 0) + U) = (8, 0) + U', 710, 208, { size: 14, color: K.v });
        tx(ctx, 'other representatives: (4, 2) + (6, 2) = (10, 4)', 710, 232, { size: 14, color: C.GREY_A });
        tx(ctx, 'and (10, 4) - (8, 0) = (2, 4) ∈ U: the same coset', 710, 256, { size: 14, color: K.hi });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 4)), () => {
        tx(ctx, 'zero: 0 + U = U;   -((7, 0) + U) = (-7, 0) + U', 710, 290, { size: 14, color: C.BLUE_D });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 5)), () => {
        tx(ctx, 'π(v) = v + U,   null π = U', 710, 324, { size: 15, color: K.T });
        tx(ctx, 'dim V/U = dim V - dim U = 2 - 1 = 1', 710, 348, { size: 15, color: K.s });
      });
      // number line: coset ↦ x-intercept, a picture of V/U ≅ R
      tx(ctx, 'V/U, each coset at its x-intercept', 710, 394, { size: 13.5, font: 'sans', color: C.GREY_B });
      seg(ctx, NX(-10), NY, NX(20), NY, p.pi > 0.5 ? K.w : C.GREY_C, { width: 2 });
      for (const c of [-10, -5, 0, 5, 10, 15, 20]) { seg(ctx, NX(c), NY - 4, NX(c), NY + 4, C.GREY_C, { width: 1.2 }); }
      for (const c of [-5, 0, 5, 10, 15]) tx(ctx, String(c), NX(c), NY + 16, { size: 13, font: 'sans', color: C.GREY_C });
      const pts = [[7, K.v, 1], [10, C.BLUE_E, stA(p.st, 2)], [3, K.v, stA(p.st, 3)], [5, K.v, stA(p.st, 3)], [8, K.hi, stA(p.st, 3)], [-7, C.BLUE_D, stA(p.st, 4)], [0, K.U, 1]];
      for (const [c, col, a] of pts) fade(ctx, a, () => dot(ctx, NX(c), NY, col, 5.5));
      tx(ctx, '7', NX(7), NY - 14, { size: 13.5, color: K.v });
      tx(ctx, 'U', NX(0), NY - 14, { size: 13.5, color: K.U });
      fade(ctx, stA(p.st, 3), () => tx(ctx, '3 + 5 = 8', NX(4), NY - 30, { size: 13.5, color: K.hi }));
      fade(ctx, stA(p.st, 4), () => tx(ctx, '-7', NX(-7), NY - 14, { size: 13.5, color: C.BLUE_D }));
    }, { st: 1, zero: 0, pi: 0 });
    const n = F.note(s, 'Ex 3.96: U = {(x, 2x)} passes through (10, 20), so (17, 20) + U = (7, 0) + U, the slope-2 line through (7, 0).');
    s.step('3.95-3.100: v + U shifts subspace U by v; V/U is the set of all parallel translates of U', t => {
      F.say(t, n, 'Ex 3.96: U = {(x, 2x)} passes through (10, 20), so (17, 20) + U = (7, 0) + U, the slope-2 line through (7, 0).');
    });
    s.step('3.101 Equal-or-disjoint lemma: if v + u<sub>1</sub> = w + u<sub>2</sub> ∈ (v+U) ∩ (w+U), then v − w = u<sub>2</sub> − u<sub>1</sub> ∈ U', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'And v − w ∈ U implies v + u = w + ((v − w) + u) in w + U → v + U = w + U.');
    });
    s.step('3.102-3.103 Well-defined arithmetic on V/U: (v+U)+(w+U) = (v+w)+U and λ(v+U) = (λ v)+U', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'If v_{1}+U = v_{2}+U and w_{1}+U = w_{2}+U, subspace closure gives (v_{1}+w_{1})+U = (v_{2}+w_{2})+U.');
    });
    s.step('3.103 Identity and inverse in V/U: zero vector of V/U is the subspace 0 + U = U itself', t => {
      t.to(L, { st: 4, zero: 1 }, { dur: 0.9 });
      F.say(t, n, 'Additive inverse of coset v + U is (−v) + U.');
    });
    s.step('3.104-3.105 Quotient map π(v) = v + U is linear and surjective onto V/U with null π = U', t => {
      t.to(L, { st: 5, zero: 0 }, { dur: 0.6 });
      t.to(L, { pi: 1 }, { dur: 1.3 });
      F.say(t, n, 'Rank-Nullity (3.21) on π gives dim V = dim U + dim(V/U) ⇒ dim(V/U) = dim V − dim U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 3.106-3.107
  (function () {
    const id = 's-induced-map-first-iso-3106-3107';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3E (3.106-3.107): T = T~ ∘ π and V/(null T) ≅ range T, for T(x, y) = 2x - y');
    const P = plane({ x: 45, y: 86, w: 300, h: 300, xr: [-1.5, 4.5], yr: [-2, 5.5], xlab: 'x', ylab: 'y' });
    const cs = [-2, 0, 2, 4, 6], cy = c => 300 - 30 * c, qx = 500, rx = 790;
    const L = F.layer(s, (ctx, p) => {
      // ---- V = R^2 cut into fibers 2x - y = c
      panel(ctx, 30, 52, 330, 348, { title: 'V = R^{2}: fibers T^{-1}(c) are lines', color: K.v });
      P.draw(ctx);
      for (const c of cs) {
        const isN = c === 0, isH = c === 2;
        line(ctx, P, [c / 2, 0], [1, 2], isN ? K.bad : isH ? K.v : C.BLUE_E, { width: isN ? 2.4 + 1.2 * p.inj : isH ? 2.6 : 1.4 });
      }
      tx(ctx, 'null T', P.X(1.1) - 6, P.Y(-1.4), { size: 14, color: K.bad, align: 'right' });
      tx(ctx, 'T = 2', P.X(3.85) + 4, P.Y(5.1), { size: 14, color: K.v, align: 'left' });
      const u = [1, 0], v = [3, 4];
      pv(ctx, P, [0, 0], [2, 4], K.bad, { width: 2.6, head: 9 });
      tx(ctx, 'v - u = (2, 4) ∈ null T', P.X(1.2) - 8, P.Y(3.6), { size: 13.5, color: K.bad, align: 'right' });
      dot(ctx, P.X(u[0]), P.Y(u[1]), K.hi, 5.5); dot(ctx, P.X(v[0]), P.Y(v[1]), K.hi, 5.5);
      tx(ctx, 'u = (1, 0)', P.X(1) + 8, P.Y(0) + 14, { size: 14, color: K.hi, align: 'left' });
      tx(ctx, 'v = (3, 4)', P.X(3) - 8, P.Y(4) - 2, { size: 14, color: K.hi, align: 'right' });

      // ---- V/(null T): one point per fiber
      fade(ctx, 0.55 + 0.45 * clamp(p.st - 1), () => {
        panel(ctx, 370, 52, 250, 348, { title: 'V/(null T)', color: K.U });
        blob(ctx, qx, 222, 80, 140, K.U, { fillAlpha: 0.06 });
        for (const c of cs) {
          const col = c === 0 ? K.bad : c === 2 ? K.v : C.BLUE_E;
          seg(ctx, qx - 6, cy(c) + 12, qx + 6, cy(c) - 12, col, { width: c === 2 || c === 0 ? 3 : 2 });
        }
        tx(ctx, 'v + null T = u + null T', qx, cy(2) + 24, { size: 13.5, color: K.v });
        tx(ctx, '0 + null T', qx, cy(0) + 24, { size: 13.5, color: K.bad });
      });
      // ---- range T inside W = R
      fade(ctx, 0.55 + 0.45 * clamp(p.st - 1), () => {
        panel(ctx, 630, 52, 300, 348, { title: 'W = R = range T', color: K.w });
        seg(ctx, rx, 90, rx, 372, K.w, { width: 2.2 + 1.6 * p.onto });
        for (const c of cs) {
          seg(ctx, rx - 5, cy(c), rx + 5, cy(c), K.w, { width: 1.6 });
          tx(ctx, String(c), rx + 14, cy(c), { size: 14, color: c === 2 ? K.v : c === 0 ? K.bad : C.GREY_B, align: 'left' });
        }
      });
      // T~ arrows from cosets to values
      for (const c of cs) {
        const a = c === 2 ? p.fac : c === 0 ? Math.max(p.inj, p.onto) : p.onto;
        fade(ctx, a, () => vec(ctx, qx + 18, cy(c), rx - 10, cy(c), K.T, { width: c === 2 || c === 0 ? 2.4 : 1.6, head: 8, u: a }));
      }
      fade(ctx, Math.max(p.fac, p.onto), () => tx(ctx, 'T~', 650, cy(2) - 14, { size: 15, color: K.T }));
      // π arrows and the direct T arrow
      fade(ctx, p.fac, () => {
        bow(ctx, P.X(3) + 8, P.Y(4), qx - 12, cy(2) - 4, K.U, { bend: -26, width: 2, head: 8, u: p.fac });
        bow(ctx, P.X(1) + 8, P.Y(0), qx - 12, cy(2) + 4, K.U, { bend: 22, width: 2, head: 8, u: p.fac });
        tx(ctx, 'π', 360, 196, { size: 16, color: K.U });
        bow(ctx, P.X(3) + 6, P.Y(4) - 8, rx - 6, cy(2) - 10, K.T, { bend: -70, width: 2, head: 9, u: p.fac, dash: [7, 5] });
        tx(ctx, 'T', 520, 138, { size: 16, color: K.T });
      });
      fade(ctx, p.inj, () => tx(ctx, 'only null T ↦ 0', 708, cy(-1), { size: 14, color: K.bad }));
      // narration under the panels: the current step's statement, then the facts collected so far
      const only = i => clamp(1 - Math.abs(p.st - i));
      fade(ctx, only(1), () => tx(ctx, 'Tu = Tv = 2:  Tu = Tv  ⇔  T(u - v) = 0  ⇔  u - v ∈ null T  ⇔  u + null T = v + null T', 480, 424, { size: 14.5, color: C.GREY_A }));
      fade(ctx, only(2), () => tx(ctx, '(T~ ∘ π)(v) = T~(v + null T) = Tv = 2: either representative gives the same value', 480, 424, { size: 14.5, color: K.T }));
      fade(ctx, only(3), () => tx(ctx, 'T~(v + null T) = 0  ⇒  v ∈ null T  ⇒  v + null T = 0 + null T', 480, 424, { size: 15, color: K.bad }));
      fade(ctx, only(4), () => tx(ctx, 'range T~ = {Tv : v ∈ V} = range T: injective and onto range T, so V/(null T) ≅ range T', 480, 424, { size: 14.5, color: K.w }));
      fade(ctx, only(5), () => tx(ctx, 'no dimension count was used;  here dim V - dim null T = 2 - 1 = 1 = dim range T', 480, 424, { size: 14.5, color: K.s }));
      fade(ctx, clamp(p.st - 1), () => tx(ctx, 'T = T~ ∘ π', 330, 456, { size: 15, color: K.T }));
      fade(ctx, clamp(p.st - 2), () => tx(ctx, 'null T~ = {0 + null T}', 480, 456, { size: 15, color: K.bad }));
      fade(ctx, clamp(p.st - 3), () => tx(ctx, 'range T~ = range T', 640, 456, { size: 15, color: K.w }));
    }, { st: 1, fac: 0, inj: 0, onto: 0 });
    const n = F.note(s, 'Every fiber T^{−1}({Tv}) in V is a single coset v + null T ∈ V/(null T).');
    s.step('3.106 Why mod out null T? Two inputs u, v ∈ V have Tu = Tv iff u − v ∈ null T iff u + null T = v + null T', t => {
      F.say(t, n, 'Every fiber T^{−1}({Tv}) in V is a single coset v + null T ∈ V/(null T).');
    });
    s.step('3.106 Well-definedness of T̃(v + null T) = Tv: if u + null T = v + null T, then T(u − v) = 0, so Tu = Tv', t => {
      t.to(L, { st: 2, fac: 1 }, { dur: 1.3 });
      F.say(t, n, 'Factorization identity 3.107(a): (T̃ ∘ π)(v) = T̃(v + null T) = Tv, so T = T̃ ∘ π.');
    });
    s.step('3.107(b) Injectivity of T̃: suppose T̃(v + null T) = 0 in W', t => {
      t.to(L, { st: 3, inj: 1 }, { dur: 1.0 });
      F.say(t, n, 'Then Tv = 0 ⇒ v ∈ null T ⇒ v + null T = 0 + null T (by 3.101), so null T̃ = {0}.');
    });
    s.step('3.107(c)-(d) Surjectivity onto range T: range T̃ = {Tv : v ∈ V} = range T', t => {
      t.to(L, { st: 4, onto: 1 }, { dur: 1.2 });
      F.say(t, n, 'Viewing T̃ : V/(null T) → range T gives an injective & surjective linear map, an isomorphism.');
    });
    s.step('Notice: Theorem 3.107 holds even when V and W are infinite-dimensional', t => {
      t.to(L, { st: 5 }, { dur: 0.9 });
      F.say(t, n, 'When dim V < ∞, taking dimensions recovers dim V − dim null T = dim range T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 3.108-3.120
  (function () {
    const id = 's-dual-space-basis-map-3108-3120';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3F (3.108-3.120): functionals as level lines, the dual basis, and the dual map');
    const P = plane({ x: 50, y: 84, w: 390, h: 290, xr: [-1, 5.5], yr: [-1, 6], ticks: { x: [1, 2, 3, 4, 5], y: [1, 2, 3, 4, 5] } });
    // level lines a x + b y = c, clipped to the plane
    function levels(ctx, a, b, cs, color, o = {}) {
      for (const c of cs) {
        const q = Math.abs(b) > Math.abs(a) ? [0, c / b] : [c / a, 0];
        line(ctx, P, q, [b, -a], color, { width: o.width ?? 1.4, dash: o.dash });
      }
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: V = R^2 with functionals drawn as level lines
      panel(ctx, 30, 52, 430, 420, { title: 'V = R^{2}, v_{1} = (2, 1), v_{2} = (1, 2)', color: K.v });
      P.draw(ctx);
      const psiA = 1 - 0.85 * clamp(p.st - 1) * (1 - clamp(p.st - 2));
      fade(ctx, psiA, () => {
        levels(ctx, 1, 1, [1, 2, 4, 5, 6, 7, 8, 9, 10], K.f, { width: 1.3 });
        levels(ctx, 1, 1, [3], p.st > 2.5 ? K.hi : K.f, { width: 2.4 });
        tx(ctx, 'ψ = 1', P.X(-1) - 6, P.Y(2), { size: 13.5, color: K.f, align: 'right' });
        tx(ctx, 'ψ = 3', P.X(-1) - 6, P.Y(4), { size: 13.5, color: p.st > 2.5 ? K.hi : K.f, align: 'right' });
        tx(ctx, 'ψ = 5', P.X(-1) - 6, P.Y(6), { size: 13.5, color: K.f, align: 'right' });
      });
      fade(ctx, stA(p.st, 2) * (1 - clamp(p.st - 2)), () => {
        levels(ctx, 2, -1, [-3, 0, 3, 6, 9], K.f, { width: 1.8 });
        levels(ctx, -1, 2, [0, 3, 6, 9], K.fa, { width: 1.8 });
        tx(ctx, 'φ_{1} =', P.X(-1) - 6, P.Y(-1) + 13, { size: 13.5, color: K.f, align: 'right' });
        [0, 1, 2, 3].forEach(c => tx(ctx, String(c), P.X((3 * c - 1) / 2), P.Y(-1) + 13, { size: 13.5, color: K.f }));
        [0, 1, 2, 3].forEach(c => tx(ctx, 'φ_{2} = ' + c, P.X(-1) - 6, P.Y((3 * c - 1) / 2), { size: 13.5, color: K.fa, align: 'right' }));
        pv(ctx, P, [0, 0], [2, 1], K.v, { width: 2, dash: [5, 4], head: 7 });
        pv(ctx, P, [2, 1], [4, 5], K.v, { width: 2, dash: [5, 4], head: 7, u: p.walk });
        dot(ctx, P.X(4), P.Y(5), K.hi, 6);
        tx(ctx, 'v = (4, 5)', P.X(4) + 8, P.Y(5) - 10, { size: 14, color: K.hi, align: 'left' });
      });
      pv(ctx, P, [0, 0], [2, 1], K.v, { width: 3 }); pv(ctx, P, [0, 0], [1, 2], K.v, { width: 3 });
      tx(ctx, 'v_{1}', P.X(2) + 8, P.Y(1) + 8, { size: 15, color: K.v, align: 'left' });
      tx(ctx, 'v_{2}', P.X(1) - 8, P.Y(2) - 6, { size: 15, color: K.v, align: 'right' });
      fade(ctx, stA(p.st, 3), () => { dot(ctx, P.X(2), P.Y(1), K.hi, 5.5); dot(ctx, P.X(1), P.Y(2), K.hi, 5.5); });
      fade(ctx, stA(p.st, 1) * (1 - clamp(p.st - 1)), () => {
        tx(ctx, 'ψ(x, y) = x + y: a functional is a family of', 245, 400, { size: 14, color: K.f });
        tx(ctx, 'parallel level lines ψ = c', 245, 422, { size: 14, color: K.f });
        tx(ctx, 'two numbers ψ(e_{1}), ψ(e_{2}) fix it: dim V\' = 2', 245, 448, { size: 14, color: K.s });
      });
      fade(ctx, stA(p.st, 2) * (1 - clamp(p.st - 2)), () => {
        tx(ctx, 'φ_{1}(x, y) = (2x - y)/3,   φ_{2}(x, y) = (-x + 2y)/3', 245, 400, { size: 14, color: K.f });
        tx(ctx, 'φ_{1} = 0 along v_{2} and 1 at v_{1};  φ_{2} the other way', 245, 422, { size: 13.5, color: C.GREY_A });
        tx(ctx, 'φ_{1}(v) = 1, φ_{2}(v) = 2,  so v = 1v_{1} + 2v_{2}', 245, 448, { size: 14, color: K.hi });
      });
      fade(ctx, clamp(p.st - 2), () => {
        tx(ctx, 'ψ(v_{1}) = ψ(v_{2}) = 3: both lie on the line ψ = 3', 245, 400, { size: 14, color: K.hi });
        tx(ctx, 'so ψ = 3φ_{1} + 3φ_{2} = (6x - 3y - 3x + 6y)/3', 245, 424, { size: 14, color: K.f });
        tx(ctx, '= x + y, as it must', 245, 448, { size: 14, color: K.f });
      });

      // ---- right: examples, independence, dual maps
      panel(ctx, 480, 52, 450, 420, { title: 'V\' = L(V, F) and the dual map T\'', color: K.f });
      fade(ctx, Math.max(0.2, stA(p.st, 1)), () => {
        tx(ctx, 'Examples (3.109)', 705, 88, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'φ(x, y, z) = 4x - 5y + 2z:  φ(1, 1, 1) = 1', 705, 112, { size: 14, color: K.f });
        tx(ctx, "φ(p) = 3p''(5) + 7p(4):  φ(x^{2}) = 6 + 112 = 118", 705, 136, { size: 14, color: K.f });
        tx(ctx, 'φ(p) = ∫_{0}^{1} p:  φ(x^{2}) = 1/3', 705, 160, { size: 14, color: K.f });
        tx(ctx, 'dim V\' = (dim V)(dim F) = dim V', 705, 186, { size: 14, color: K.s });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 3)), () => {
        tx(ctx, '[φ_{j}(v_{k})] =', 598, 236, { size: 14.5, color: C.GREY_A, align: 'right' });
        matrix(ctx, 606, 210, [['1', '0'], ['0', '1']], { cw: 34, ch: 26, size: 15, color: (r, c) => (r === c ? K.hi : C.GREY_C) });
        tx(ctx, 'Σ a_{j}φ_{j} = 0 at v_{k}:', 800, 226, { size: 14, color: C.GREY_A });
        tx(ctx, 'a_{k} = 0 for each k', 800, 248, { size: 14, color: K.s });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 4)), () => {
        node(ctx, 540, 296, 'V', K.v); node(ctx, 680, 296, 'W', K.w); node(ctx, 820, 296, 'F', K.s);
        vec(ctx, 556, 296, 662, 296, K.T, { width: 2.2, head: 8 }); tx(ctx, 'T', 609, 282, { size: 15, color: K.T });
        vec(ctx, 696, 296, 802, 296, K.f, { width: 2.2, head: 8 }); tx(ctx, 'φ', 749, 282, { size: 15, color: K.f });
        bow(ctx, 548, 308, 812, 308, K.f, { bend: 30, width: 2, head: 8, dash: [6, 4], u: p.dual });
        tx(ctx, "T'(φ) = φ ∘ T", 680, 340, { size: 14.5, color: K.f });
        tx(ctx, "D'(p ↦ p(3)) = (p ↦ p'(3));  D'(∫_{0}^{1}) = (p ↦ p(1) - p(0))", 705, 368, { size: 13.5, color: K.f });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 5)), () => {
        node(ctx, 530, 404, 'U', K.v); node(ctx, 620, 404, 'V', K.v); node(ctx, 710, 404, 'W', K.w); node(ctx, 800, 404, 'F', K.s);
        vec(ctx, 544, 404, 604, 404, K.T, { width: 2, head: 7 }); tx(ctx, 'T', 574, 390, { size: 14, color: K.T });
        vec(ctx, 634, 404, 694, 404, C.GOLD_E, { width: 2, head: 7 }); tx(ctx, 'S', 664, 390, { size: 14, color: C.GOLD_E });
        vec(ctx, 724, 404, 784, 404, K.f, { width: 2, head: 7 }); tx(ctx, 'φ', 754, 390, { size: 14, color: K.f });
        tx(ctx, "S'(φ) = φ ∘ S ∈ V'", 868, 404, { size: 13.5, color: K.f });
        tx(ctx, "(ST)'(φ) = (φ ∘ S) ∘ T = T'(S'(φ)): pullbacks undo the order", 705, 444, { size: 14, color: K.hi });
      });
    }, { st: 1, walk: 0, dual: 0 });
    const n = F.note(s, 'Ex 3.109: φ(x,y,z)=4x-5y+2z on R^{3}; φ(p)=3p″(5)+7p(4) and ∫_{0}^{1} p are functionals on P(R).');
    s.step('3.108-3.111: Linear functionals map V into F; V′ = L(V, F) has dim V′ = (dim V)(dim F) = dim V', t => {
      F.say(t, n, 'Ex 3.109: φ(x,y,z)=4x-5y+2z on R^{3}; φ(p)=3p″(5)+7p(4) and ∫_{0}^{1} p are functionals on P(R).');
    });
    s.step('3.112-3.114: Dual basis φ<sub>1</sub>, …, φ<sub>n</sub> of v<sub>1</sub>, …, v<sub>n</sub> satisfies φ<sub>j</sub>(v<sub>k</sub>) = 1 (k=j), 0 (k≠j)', t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.to(L, { walk: 1 }, { dur: 0.9 });
      F.say(t, n, 'Applying φ_{j} to v = sum c_{k} v_{k} extracts c_{j} = φ_{j}(v) → v = sum φ_{k}(v) v_{k}.');
    });
    s.step('3.116: Evaluating sum a<sub>j</sub> φ<sub>j</sub> = 0 at v<sub>k</sub> gives a<sub>k</sub> = 0 → independent of length n = dim V, so a basis of the dual space', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'The same evaluation at each v_{k} expands any functional ψ ∈ V′ as ψ = sum ψ(v_{k}) φ_{k}.');
    });
    s.step('3.118-3.119: T ∈ L(V, W) pulls functionals back from W′ to V′ via T′(φ) = φ ∘ T', t => {
      t.to(L, { st: 4 }, { dur: 0.6 });
      t.to(L, { dual: 1 }, { dur: 1.0 });
      F.say(t, n, 'Ex 3.119 (Dp = p′): D′(eval_{3})(p) = p′(3); D′(∫_{0}^{1})(p) = ∫_{0}^{1} p′ = p(1) − p(0).');
    });
    s.step('3.120 Algebraic laws: (S+T)′ = S′+T′, (λ T)′ = λ T′, and (ST)′ = T′ S′', t => {
      t.to(L, { st: 5 }, { dur: 0.9 });
      F.say(t, n, 'Check reversal: (ST)′(φ) = φ ∘ (ST) = (φ ∘ S) ∘ T = T′(S′(φ)) = (T′S′)(φ).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 3.121-3.127
  (function () {
    const id = 's-annihilator-dimension-3121-3127';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3F (3.121-3.127): the annihilator U^{0} and dim U^{0} = dim V - dim U');
    const P = plane({ x: 50, y: 84, w: 390, h: 250, xr: [-3.5, 3.5], yr: [-2.5, 2.5] });
    function levels(ctx, a, b, cs, color, o = {}) {
      for (const c of cs) {
        const q = Math.abs(b) > Math.abs(a) ? [0, c / b] : [c / a, 0];
        line(ctx, P, q, [b, -a], color, { width: o.width ?? 1.4, dash: o.dash });
      }
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: R^2 with U a line; phi in U^0 has level lines parallel to U
      fade(ctx, 0.55 + 0.45 * (1 - clamp(p.st - 3)), () => {
        panel(ctx, 30, 52, 430, 420, { title: 'V = R^{2}, U = span((2, 1))', color: K.U });
        P.draw(ctx);
        levels(ctx, 1, 1, [-4, -3, -2, -1, 1, 2, 3, 4], C.GREY_C, { width: 1.2, dash: [4, 4] });
        levels(ctx, 1, -2, [-4, -3, -2, -1, 1, 2, 3, 4], K.f, { width: 1.5 });
        line(ctx, P, [0, 0], [2, 1], K.U, { width: 3.2 });
        tx(ctx, 'U', P.X(3.3), P.Y(1.65) - 12, { size: 15, color: K.U });
        eqn(ctx, [['φ(x, y) = x - 2y', K.f], ['      ', C.GREY_B], ['ψ(x, y) = x + y (dashed)', C.GREY_B]], 245, 356, { size: 14 });
        // restriction to U
        fade(ctx, p.res, () => {
          for (const t of [-1, 0, 1]) {
            dot(ctx, P.X(2 * t), P.Y(t), K.s, 5.5);
            tx(ctx, 'ψ = ' + (3 * t), P.X(2 * t) + 8, P.Y(t) + 16, { size: 13.5, color: K.s, align: 'left' });
          }
        });
        fade(ctx, stA(p.st, 1) * (1 - clamp(p.st - 1)), () => {
          tx(ctx, 'φ(2t, t) = 2t - 2t = 0: φ vanishes on U, φ ∈ U^{0}', 245, 380, { size: 14, color: K.f });
          tx(ctx, 'ψ(2, 1) = 3 ≠ 0, so ψ ∉ U^{0}', 245, 402, { size: 14, color: C.GREY_B });
          tx(ctx, "3.122(a): U = x^{2}P(R), p = x^{2}q has p'(0) = 0", 245, 428, { size: 14, color: K.p });
          tx(ctx, "so φ(p) = p'(0) lies in U^{0}", 245, 452, { size: 14, color: K.p });
        });
        fade(ctx, clamp(p.st - 1), () => {
          tx(ctx, "i'(ψ) = ψ ∘ i = ψ|_{U}:  ψ(2t, t) = 3t on U", 245, 380, { size: 14, color: K.s });
          tx(ctx, "i'(φ) = φ|_{U} = 0", 245, 402, { size: 14, color: K.f });
          fade(ctx, clamp(p.st - 2), () => {
            tx(ctx, "null i' = U^{0} = span(φ): the level lines parallel to U", 245, 428, { size: 14, color: K.bad });
            tx(ctx, "range i' = U': each a t on U extends, e.g. (a/3)ψ", 245, 452, { size: 14, color: K.fa });
          });
        });
      });
      // ---- right
      panel(ctx, 480, 52, 450, 420, { title: '3.122(b) and the inclusion dual i\' : V\' → U\'', color: K.f });
      fade(ctx, 0.55 + 0.45 * stA(p.st, 1), () => {
        tx(ctx, 'V = R^{5}, U = span(e_{1}, e_{2}): φ = c_{1}x_{1} + .. + c_{5}x_{5}', 705, 90, { size: 14, color: C.GREY_A });
        tx(ctx, 'φ(e_{1}) = c_{1}, φ(e_{2}) = c_{2}', 705, 112, { size: 14, color: C.GREY_A });
        slots(ctx, 600, 128, ['0', '0', 'c_{3}', 'c_{4}', 'c_{5}'], { cw: 40, ch: 28, gap: 6, size: 15, color: i => (i < 2 ? K.bad : K.f) });
        tx(ctx, 'U^{0} = span(φ_{3}, φ_{4}, φ_{5}), dim 3 = 5 - 2', 705, 180, { size: 14.5, color: K.f });
      });
      // V' --i'--> U'
      fade(ctx, Math.max(0.2, stA(p.st, 2)), () => {
        blob(ctx, 590, 262, 80, 46, K.f); blob(ctx, 830, 262, 64, 40, K.fa);
        tx(ctx, "V'", 590, 226, { size: 15, color: K.f }); tx(ctx, "U'", 830, 230, { size: 15, color: K.fa });
        bow(ctx, 670, 250, 764, 250, K.T, { bend: -16, width: 2.2, head: 8 });
        tx(ctx, "i' : φ ↦ φ|_{U}", 717, 222, { size: 14, color: K.T });
        fade(ctx, p.ker, () => {
          blob(ctx, 576, 272, 40, 22, K.bad, { fillAlpha: 0.22 });
          tx(ctx, 'U^{0}', 576, 272, { size: 14, color: K.bad });
          dot(ctx, 830, 280, K.bad, 5); tx(ctx, '0', 842, 280, { size: 14, color: K.bad, align: 'left' });
          bow(ctx, 612, 280, 822, 282, K.bad, { bend: 16, width: 1.8, head: 7, dash: [5, 4] });
          tx(ctx, 'onto (3A.13)', 830, 316, { size: 13.5, font: 'sans', color: K.fa });
        });
      });
      // rank-nullity for i'
      fade(ctx, Math.max(0.2, stA(p.st, 4)), () => {
        const bx = 640, u = 50;
        tx(ctx, "dim V'", bx - 10, 352, { size: 14, color: K.f, align: 'right' });
        bar(ctx, bx, 342, 5 * u, 20, K.f, '5');
        tx(ctx, "by 3.21", bx - 10, 378, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        bar(ctx, bx, 368, 3 * u, 20, K.bad, "null i' = U^{0}: 3");
        bar(ctx, bx + 3 * u, 368, 2 * u, 20, K.fa, "U': 2");
        tx(ctx, 'dim V = dim U^{0} + dim U   ⇒   dim U^{0} = dim V - dim U', 705, 408, { size: 14, color: K.s });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 5)), () => {
        tx(ctx, 'U = V:  dim U^{0} = 0,  only the zero functional', 705, 438, { size: 14, color: K.hi });
        tx(ctx, "U = {0}:  dim U^{0} = dim V', every functional", 705, 460, { size: 14, color: K.hi });
      });
    }, { st: 1, res: 0, ker: 0 });
    const n = F.note(s, 'Ex 3.122: if U = x^{2} P(R), then φ(p) = p′(0) lies in U^{0}, since every p ∈ U has p′(0) = 0.');
    s.step('3.121-3.124: U<sup>0</sup> collects all linear functionals in V′ that vanish identically on U', t => {
      F.say(t, n, 'Ex 3.122: if U = x^{2} P(R), then φ(p) = p′(0) lies in U^{0}, since every p ∈ U has p′(0) = 0.');
    });
    s.step('3.125 Slick coordinate-free proof via inclusion map i : U → V (i(u) = u)', t => {
      t.to(L, { st: 2, res: 1 }, { dur: 1.0 });
      F.say(t, n, 'Its dual i′ : V′ → U′ restricts every functional φ on V to i′(φ) = φ ∘ i = φ|_{U}.');
    });
    s.step('3.125 Kernel & Range of i′: φ|<sub>U</sub> = 0 iff φ ∈ U<sup>0</sup>, so null i′ = U<sup>0</sup>', t => {
      t.to(L, { st: 3, ker: 1 }, { dur: 1.0 });
      F.say(t, n, 'By Exercise 3A.13 every functional on U extends to V, so range i′ = U′ and has dimension dim U.');
    });
    s.step('3.125 Apply Rank-Nullity (3.21) to i′: dim V′ = dim null i′ + dim range i′', t => {
      t.to(L, { st: 4 }, { dur: 0.9 });
      F.say(t, n, 'Substitutes to dim V = dim U^{0} + dim U ⇒ dim U^{0} = dim V − dim U.');
    });
    s.step('3.127 Extremal consequences for subspaces U of finite-dimensional V', t => {
      t.to(L, { st: 5 }, { dur: 0.9 });
      F.say(t, n, 'dim U^{0} = 0 ⇔ dim U = dim V ⇔ U = V; dim U^{0} = dim V′ ⇔ dim U = 0 ⇔ U = {0}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 3.128-3.133
  (function () {
    const id = 's-dual-null-range-transpose-3128-3133';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 3F (3.128-3.133): null T\' = (range T)^{0}, range T\' = (null T)^{0}, M(T\') = M(T)^{t}');
    const P = plane({ x: 50, y: 84, w: 390, h: 250, xr: [-3, 3], yr: [-2, 4.2], xlab: 'w_{1}', ylab: 'w_{2}' });
    const A = [['1', '2', '0'], ['2', '4', '0']], At = [['1', '2'], ['2', '4'], ['0', '0']];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: W = R^2 with range T and psi(a, b) = 2a - b
      fade(ctx, 0.55 + 0.45 * (1 - clamp(p.st - 2)), () => {
        panel(ctx, 30, 52, 430, 420, { title: 'W = R^{2}: range T = span((1, 2))', color: K.w });
        P.draw(ctx);
        for (const c of [-6, -4, -2, 2, 4]) line(ctx, P, [c / 2, 0], [1, 2], K.f, { width: 1.3 });
        line(ctx, P, [0, 0], [1, 2], K.w, { width: 3.2 });
        pv(ctx, P, [0, 0], [1, 2], K.w, { width: 3 }); pv(ctx, P, [0, 0], [2, 4], K.w, { width: 2, dash: [6, 4] });
        tx(ctx, 'Te_{1} = (1, 2)', P.X(1) + 8, P.Y(2) + 6, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Te_{2} = (2, 4)', P.X(2) + 10, P.Y(4) + 4, { size: 14, color: K.w, align: 'left' });
        eqn(ctx, [['range T', K.w], ['  and level lines of  ', C.GREY_B], ['ψ(w) = 2w_{1} - w_{2}', K.f]], 245, 352, { size: 14 });
        tx(ctx, "T(x, y, z) = (x + 2y, 2x + 4y) : R^{3} → R^{2}", 245, 376, { size: 14, color: K.T });
        fade(ctx, stA(p.st, 1), () => {
          tx(ctx, 'ψ = 0 exactly on range T:  ψ ∈ (range T)^{0}', 245, 400, { size: 14, color: K.f });
          tx(ctx, "T'(ψ)(x, y, z) = 2(x + 2y) - (2x + 4y) = 0", 245, 424, { size: 14, color: K.bad });
          tx(ctx, "null T' = (range T)^{0} = span(ψ):  T not onto, T' not injective", 245, 450, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- right
      panel(ctx, 480, 52, 450, 420, { title: "T' : W' → V' and its matrix", color: K.f });
      fade(ctx, Math.max(0.2, stA(p.st, 2)), () => {
        const bx = 640, u = 70;
        tx(ctx, 'dim W\' = 2', bx - 10, 96, { size: 14, color: K.f, align: 'right' });
        bar(ctx, bx, 86, u, 20, K.bad, "null T'"); bar(ctx, bx + u, 86, u, 20, K.w, "range T'");
        tx(ctx, 'dim W = 2', bx - 10, 124, { size: 14, color: K.w, align: 'right' });
        bar(ctx, bx, 114, u, 20, K.w, 'range T'); bar(ctx, bx + u, 114, u, 20, C.GREY_C, '', { dash: [4, 3], alpha: 0 });
        tx(ctx, "dim range T' = 2 - (2 - 1) = 1 = dim range T", 705, 156, { size: 14, color: K.s });
      });
      fade(ctx, Math.max(0.2, stA(p.st, 3)), () => {
        tx(ctx, "T'(aψ_{1} + bψ_{2}) = (a + 2b)(x + 2y)", 705, 192, { size: 14.5, color: K.f });
        tx(ctx, 'x + 2y vanishes on null T = span((-2, 1, 0), (0, 0, 1))', 705, 216, { size: 13.5, color: K.bad });
        tx(ctx, "so range T' = span(x + 2y) = (null T)^{0}, both of dim 1", 705, 240, { size: 14, color: K.f });
      });
      // the matrices
      fade(ctx, 0.55 + 0.45 * clamp(p.st - 3), () => {
        tx(ctx, 'A = M(T)', 600, 276, { size: 14.5, color: K.T });
        tx(ctx, "C = M(T') = A^{t}", 800, 276, { size: 14.5, color: K.f });
        const hiA = (r, c) => (p.st > 3.5 && p.st < 4.5 && r === 0 && c === 1 ? K.hi : null);
        matrix(ctx, 552, 296, A, { cw: 34, ch: 30, size: 15, bracket: K.T, bg: (r, c) => (p.rk > 0.5 ? K.w : hiA(r, c)) });
        matrix(ctx, 766, 290, At, { cw: 34, ch: 30, size: 15, bracket: K.f, bg: (r, c) => (p.rk > 0.5 ? K.f : hiA(c, r)) });
        fade(ctx, stA(p.st, 4) * (1 - clamp(p.st - 4)), () => {
          bow(ctx, 640, 305, 794, 330, K.hi, { bend: -22, width: 1.8, head: 8, u: p.tr });
          tx(ctx, 'C_{k,j} = (ψ_{j} ∘ T)(v_{k}) = A_{j,k}', 705, 404, { size: 14.5, color: K.hi });
          tx(ctx, 'here C_{2,1} = A_{1,2} = 2', 705, 430, { size: 14, color: K.hi });
        });
        fade(ctx, stA(p.st, 5), () => {
          tx(ctx, 'columns of A: multiples of (1, 2)', 705, 404, { size: 14, color: K.w });
          tx(ctx, 'col rank A = 1 = col rank A^{t} = row rank A', 705, 430, { size: 14.5, color: K.hi });
        });
      });
    }, { st: 1, tr: 0, rk: 0 });
    const n = F.note(s, '3.129: T surjective ⇔ range T = W ⇔ (range T)^{0} = {0} (3.127a) ⇔ null T′ = {0} ⇔ T′ injective.');
    s.step('3.128(a) (valid in all dimensions): φ ∈ null T′ ⇔ φ ∘ T = 0 ⇔ φ(Tv) = 0 for all v ⇔ φ ∈ (range T)<sup>0</sup>', t => {
      F.say(t, n, '3.129: T surjective ⇔ range T = W ⇔ (range T)^{0} = {0} (3.127a) ⇔ null T′ = {0} ⇔ T′ injective.');
    });
    s.step('3.130(a): dim range T′ = dim W′ − dim(range T)<sup>0</sup> = dim W − (dim W − dim range T) = dim range T', t => {
      t.to(L, { st: 2 }, { dur: 0.9 });
      F.say(t, n, 'T and T′ always have the exact same rank.');
    });
    s.step('3.130(b)-3.131: range T′ ≤ (null T)<sup>0</sup> (since (ψ ∘ T)(v) = ψ(0) = 0 on null T) and both have dimension dim range T', t => {
      t.to(L, { st: 3 }, { dur: 0.9 });
      F.say(t, n, 'Hence T injective ⇔ null T = {0} ⇔ (null T)^{0} = V′ ⇔ range T′ = V′ ⇔ T′ surjective.');
    });
    s.step('3.132 Dual-basis matrix proof: let A = M(T) in (v, w) and C = M(T′) in dual bases (ψ, φ)', t => {
      t.to(L, { st: 4 }, { dur: 0.6 });
      t.to(L, { tr: 1 }, { dur: 0.9 });
      F.say(t, n, '(ψ_{j} ∘ T)(v_{k}) = Σ_{r} C_{r,j} φ_{r}(v_{k}) = C_{k,j}, and ψ_{j}(Σ_{r} A_{r,k} w_{r}) = A_{j,k}, so C = A^{t}.');
    });
    s.step('3.133 Second proof of equal ranks: col rank(A) = dim range T = dim range T′ = col rank(A<sup>t</sup>) = row rank(A)', t => {
      t.to(L, { st: 5, rk: 1 }, { dur: 0.9 });
      F.say(t, n, 'Bridges coordinate-free annihilators directly to matrix transposes.');
    });
    s.done();
  })();
})();
