/* Axler, Linear Algebra Done Right 4e, ch03a - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, lerp, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, linear map gold, scalar/dim green,
  // subspace purple, polynomial orange, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };

  // ---------------------------------------------------------------- helpers
  // Crossfade weight of view i while the view index k moves between views.
  const wt = (k, i) => clamp(1 - Math.abs(k - i));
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
  // Markup for parts(): #..# green, @..@ yellow, |..| red, %..% purple, ~..~ teal, $..$ gold, &..& blue,
  // ^^ toggles orange; the rest takes the base colour.
  const mk = (str, base) => {
    const out = [], map = { '#': K.s, '@': K.hi, '|': K.bad, '%': K.U, '~': K.w, '$': K.T, '&': K.v, '`': K.p };
    let cur = '', col = base;
    for (const ch of str) {
      if (map[ch]) {
        if (cur) out.push([cur, col]); cur = '';
        col = col === map[ch] ? base : map[ch];
      } else cur += ch;
    }
    if (cur) out.push([cur, col]);
    return out;
  };
  const eq = (ctx, str, x, y, o = {}) => parts(ctx, mk(str, o.base || C.GREY_A), x, y, o);
  // The graph of f on [a, b] in plane P, clipped to the plane's box, drawn up to fraction o.u.
  const curve = (ctx, P, f, a, b, col, o = {}) => {
    const u = o.u ?? 1;
    if (u <= 0.001) return;
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.4; ctx.lineJoin = 'round'; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    const e = a + (b - a) * u;
    for (let i = 0; i <= 200; i++) { const x = a + (e - a) * i / 200, X = P.X(x), Y = P.Y(f(x)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
    ctx.stroke(); ctx.restore();
  };
  // Shade between f and g over [a, b] in plane P.
  const shade = (ctx, P, f, g, a, b, col, alpha = 0.22) => {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) { const x = a + (b - a) * i / 120; if (i) ctx.lineTo(P.X(x), P.Y(f(x))); else ctx.moveTo(P.X(x), P.Y(f(x))); }
    for (let i = 120; i >= 0; i--) { const x = a + (b - a) * i / 120; ctx.lineTo(P.X(x), P.Y(g(x))); }
    ctx.closePath(); ctx.globalAlpha *= alpha; ctx.fillStyle = col; ctx.fill(); ctx.restore();
  };
  // The whole line through off with direction d, clipped to plane P.
  const lineThru = (ctx, P, d, col, o = {}) => {
    const off = o.off || [0, 0];
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(off[0] - 60 * d[0]), P.Y(off[1] - 60 * d[1]), P.X(off[0] + 60 * d[0]), P.Y(off[1] + 60 * d[1]), col, o);
    ctx.restore();
  };
  // Arrow from the origin of plane P to the point r.
  const pv = (ctx, P, r, col, o) => vec(ctx, P.X(0), P.Y(0), P.X(r[0]), P.Y(r[1]), col, o);
  // A translucent rectangle (highlight band).
  const band = (ctx, x, y, w, h, a, col = K.hi, al = 0.16) => fade(ctx, a, () => {
    ctx.save(); ctx.globalAlpha *= al; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
  });
  // An outline rectangle (to box a matrix entry, row or column).
  const box = (ctx, x, y, w, h, col, o = {}) => {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.rect(x, y, w, h); ctx.stroke(); ctx.restore();
  };
  // A labelled box standing for one vector of a list; o.strike draws a red cross over it.
  const vbox = (ctx, x, y, lab, col, o = {}) => {
    const w = o.w ?? 60, h = o.h ?? 40;
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.rect(x, y, w, h); ctx.stroke();
    ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = col; ctx.fillRect(x, y, w, h); ctx.restore();
    tx(ctx, lab, x + w / 2, y + h / 2 + 1, { size: o.size ?? 16, color: o.tc || col });
    if (o.strike) fade(ctx, o.strike, () => {
      seg(ctx, x + 4, y + 4, x + w - 4, y + h - 4, K.bad, { width: 3 });
      seg(ctx, x + w - 4, y + 4, x + 4, y + h - 4, K.bad, { width: 3 });
    });
  };
  const check = (ctx, x, y, col = K.s, r = 8) => {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(x - r, y); ctx.lineTo(x - r * 0.3, y + r * 0.7); ctx.lineTo(x + r, y - r * 0.8); ctx.stroke(); ctx.restore();
  };
  const cross = (ctx, x, y, r, col = K.bad) => {
    seg(ctx, x - r, y - r, x + r, y + r, col, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, col, { width: 3 });
  };

  // ---------------------------------------------------------------- Scene 1: 3.1-3.4
  (function () {
    if (!document.getElementById('s-linear-maps-and-lemma-34')) return;
    const s = new Scene('#s-linear-maps-and-lemma-34');
    F.title(s, 'Section 3A (3.1-3.4): what a linear map preserves, examples, and the Linear Map Lemma');
    // view 0: T(x, y) = (x - y, x + y) on R^2
    const T = r => [r[0] - r[1], r[0] + r[1]];
    const u = [2, 0], v = [0.5, 1.5], uv = [2.5, 1.5], nv = [-0.5, -1.5];
    const A = plane({ x: 46, y: 84, w: 380, h: 300, xr: [-1.5, 3.5], yr: [-2, 2.2], xlab: 'x', ylab: 'y' });
    const B = plane({ x: 540, y: 84, w: 380, h: 300, xr: [-2.5, 3.5], yr: [-2.5, 4.5], xlab: 'x', ylab: 'y' });
    // view 1: four examples from 3.3 with p(x) = 1 + x - x^2
    const p = x => 1 + x - x * x, dp = x => 1 - 2 * x, x2p = x => x * x * p(x);
    const E1 = plane({ x: 44, y: 84, w: 410, h: 150, xr: [-1.2, 2.2], yr: [-2.5, 2.5], equal: false, grid: false, xlab: 'x' });
    const E2 = plane({ x: 504, y: 84, w: 410, h: 150, xr: [-1.2, 2.2], yr: [-1, 2], equal: false, grid: false, xlab: 'x' });
    const E3 = plane({ x: 44, y: 296, w: 410, h: 150, xr: [-1.2, 2.2], yr: [-2.5, 2.5], equal: false, grid: false, xlab: 'x' });
    // view 2: the Linear Map Lemma with v_1, v_2 a basis of R^2 and arbitrary w_1, w_2
    const v1 = [2, 0.5], v2 = [0.5, 1.5], w1 = [1, 2], w2 = [2, -1], c = [1, 1.5];
    const cv = [c[0] * v1[0] + c[1] * v2[0], c[0] * v1[1] + c[1] * v2[1]];   // (2.75, 2.75)
    const cw = [c[0] * w1[0] + c[1] * w2[0], c[0] * w1[1] + c[1] * w2[1]];   // (4, 0.5)
    const G = plane({ x: 46, y: 84, w: 380, h: 300, xr: [-1, 3.6], yr: [-1, 3.3], grid: false, xlab: 'x', ylab: 'y' });
    const H = plane({ x: 540, y: 84, w: 380, h: 300, xr: [-1.2, 5], yr: [-2.2, 3], grid: false, xlab: 'x', ylab: 'y' });
    const lattice = (ctx, P, e1, e2, col) => {
      ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); ctx.restore();
      for (let i = -3; i <= 4; i++) {
        lineThru(ctx, P, e2, col, { off: [i * e1[0], i * e1[1]], width: 0.9, dash: [2, 5] });
        lineThru(ctx, P, e1, col, { off: [i * e2[0], i * e2[1]], width: 0.9, dash: [2, 5] });
      }
    };
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: additivity and homogeneity, drawn for one concrete T
      fade(ctx, wt(q.k, 0), () => {
        panel(ctx, 30, 56, 412, 344, { title: 'V = R^{2}', color: K.v });
        panel(ctx, 520, 56, 412, 344, { title: 'W = R^{2}', color: K.w });
        vec(ctx, 448, 228, 514, 228, K.T, { width: 3.2 });
        tx(ctx, 'T', 481, 210, { size: 18, color: K.T });
        A.draw(ctx); B.draw(ctx);
        const par = (P, a, b, col) => {
          seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(a[0] + b[0]), P.Y(a[1] + b[1]), col, { dash: [4, 4], width: 1.3 });
          seg(ctx, P.X(b[0]), P.Y(b[1]), P.X(a[0] + b[0]), P.Y(a[1] + b[1]), col, { dash: [4, 4], width: 1.3 });
        };
        par(A, u, v, C.GREY_C);
        pv(ctx, A, u, K.v); tx(ctx, 'u', A.X(2) + 4, A.Y(0) + 14, { color: K.v, size: 16 });
        pv(ctx, A, v, K.v); tx(ctx, 'v', A.X(0.5) - 12, A.Y(1.5) - 4, { color: K.v, size: 16 });
        pv(ctx, A, uv, K.hi, { width: 3 }); tx(ctx, 'u + v', A.X(2.5) + 8, A.Y(1.5) - 6, { color: K.hi, size: 15, align: 'left' });
        pv(ctx, A, nv, K.s); tx(ctx, 'λv  (λ = -1)', A.X(-0.5) + 10, A.Y(-1.5) + 4, { color: K.s, size: 14.5, align: 'left' });
        par(B, T(u), T(v), C.GREY_C);
        pv(ctx, B, T(u), K.w); tx(ctx, 'Tu', B.X(2) + 8, B.Y(2) + 4, { color: K.w, size: 16, align: 'left' });
        pv(ctx, B, T(v), K.w); tx(ctx, 'Tv', B.X(-1) - 8, B.Y(2), { color: K.w, size: 16, align: 'right' });
        pv(ctx, B, T(uv), K.hi, { width: 3 }); tx(ctx, 'T(u + v) = Tu + Tv', B.X(1) + 10, B.Y(4) + 2, { color: K.hi, size: 14.5, align: 'left' });
        pv(ctx, B, T(nv), K.s); tx(ctx, 'T(λv) = λ(Tv)', B.X(1) + 10, B.Y(-2) + 4, { color: K.s, size: 14.5, align: 'left' });
        eq(ctx, '&u& = (2, 0),  &v& = (0.5, 1.5),  @u + v@ = (2.5, 1.5)', 236, 418, { size: 14.5, align: 'center' });
        eq(ctx, '$T$(x, y) = (x - y, x + y):  ~Tu~ = (2, 2),  ~Tv~ = (-1, 2),  @T(u + v)@ = (1, 4)', 726, 418, { size: 14.5, align: 'center' });
        eq(ctx, 'Here V = W, so $T$ ∈ L(V, W) = L(V), the operators on V.   #T(λv)# = (1, -2) = #λ(Tv)#.', 480, 452, { size: 14.5, align: 'center' });
      });
      // ---- view 1: the examples of 3.3
      fade(ctx, wt(q.k, 1), () => {
        panel(ctx, 30, 56, 438, 196, { title: 'Dp = p′  (differentiation)', color: K.T });
        panel(ctx, 490, 56, 438, 196, { title: 'Tp = ∫_{0}^{1} p  (a map into R)', color: K.T });
        panel(ctx, 30, 268, 438, 196, { title: '(Tp)(x) = x^{2} p(x)', color: K.T });
        panel(ctx, 490, 268, 438, 196, { title: 'backward shift on F^{∞}, and p ↦ p ∘ q', color: K.T });
        E1.draw(ctx); E2.draw(ctx); E3.draw(ctx);
        curve(ctx, E1, p, -1.2, 2.2, K.p); curve(ctx, E1, dp, -1.2, 2.2, K.w, { u: q.ex });
        tx(ctx, 'p(x) = 1 + x - x^{2}', E1.X(1.05), E1.Y(1.95), { size: 14, color: K.p });
        fade(ctx, q.ex, () => tx(ctx, "p′(x) = 1 - 2x", E1.X(1.25), E1.Y(-1.0), { size: 14, color: K.w, align: 'left' }));
        shade(ctx, E2, p, () => 0, 0, q.ex, K.s, 0.3);
        curve(ctx, E2, p, -1.2, 2.2, K.p);
        tx(ctx, 'p', E2.X(1.85), E2.Y(0.7), { size: 15, color: K.p });
        fade(ctx, q.ex, () => tx(ctx, 'area = 1 + 1/2 - 1/3 = 7/6', E2.X(0.6), E2.Y(0.45), { size: 14, color: K.s }));
        curve(ctx, E3, p, -1.2, 2.2, K.p); curve(ctx, E3, x2p, -1.2, 2.2, K.w, { u: q.ex });
        tx(ctx, 'p', E3.X(-0.75), E3.Y(0.55), { size: 15, color: K.p });
        fade(ctx, q.ex, () => tx(ctx, 'x^{2} + x^{3} - x^{4}', E3.X(1.05), E3.Y(2.0), { size: 14, color: K.w, align: 'left' }));
        const sx = 520, sy = 304;
        slots(ctx, sx, sy, ['x_{1}', 'x_{2}', 'x_{3}', 'x_{4}', '. .'], { color: K.v, cw: 50, ch: 34 });
        slots(ctx, sx, sy + 70, ['x_{2}', 'x_{3}', 'x_{4}', '. .'], { color: K.w, cw: 50, ch: 34 });
        for (let i = 1; i < 4; i++) vec(ctx, sx + i * 56 + 25, sy + 36, sx + (i - 1) * 56 + 25, sy + 68, K.T, { width: 1.8, head: 7, u: q.ex });
        tx(ctx, 'x_{1} is dropped', sx + 296, sy + 18, { size: 14, color: C.GREY_B, align: 'left' });
        tx(ctx, 'T(x_{1}, x_{2}, . .)', sx + 296, sy + 88, { size: 14, color: K.w, align: 'left' });
        eq(ctx, '(p_{1} + p_{2}) ∘ q = p_{1} ∘ q + p_{2} ∘ q: linear in p', 709, 432, { size: 14, align: 'center', base: K.s });
        eq(ctx, 'q ∘ (2p) ≠ 2(q ∘ p) when q(x) = x^{2}: not linear', 709, 454, { size: 14, align: 'center', base: K.bad });
      });
      // ---- view 2: the Linear Map Lemma
      fade(ctx, wt(q.k, 2), () => {
        panel(ctx, 30, 56, 412, 344, { title: 'V: basis v_{1}, v_{2} (here n = 2)', color: K.v });
        panel(ctx, 520, 56, 412, 344, { title: 'W: any w_{1}, w_{2} you like', color: K.w });
        G.draw(ctx); H.draw(ctx);
        fade(ctx, 0.35 + 0.65 * q.def, () => { lattice(ctx, G, v1, v2, C.BLUE_E); lattice(ctx, H, w1, w2, C.TEAL_E); });
        const hv = q.chk > 0.5 ? K.hi : K.v, hw = q.chk > 0.5 ? K.hi : K.w;
        pv(ctx, G, v1, hv, { width: 3 }); tx(ctx, 'v_{1}', G.X(2) + 10, G.Y(0.5) + 10, { color: hv, size: 16, align: 'left' });
        pv(ctx, G, v2, hv, { width: 3 }); tx(ctx, 'v_{2}', G.X(0.5) - 10, G.Y(1.5) - 6, { color: hv, size: 16, align: 'right' });
        pv(ctx, H, w1, hw, { width: 3 }); tx(ctx, 'w_{1}', H.X(1) - 8, H.Y(2) - 6, { color: hw, size: 16, align: 'right' });
        pv(ctx, H, w2, hw, { width: 3 }); tx(ctx, 'w_{2}', H.X(2) + 8, H.Y(-1) + 6, { color: hw, size: 16, align: 'left' });
        // the definition: coordinates (1, 1.5) in V are reused in W
        fade(ctx, q.def, () => {
          vec(ctx, G.X(v1[0]), G.Y(v1[1]), G.X(cv[0]), G.Y(cv[1]), K.v, { dash: [5, 4], width: 2, head: 8, u: q.def });
          vec(ctx, H.X(w1[0]), H.Y(w1[1]), H.X(cw[0]), H.Y(cw[1]), K.w, { dash: [5, 4], width: 2, head: 8, u: q.def });
          dot(ctx, G.X(cv[0]), G.Y(cv[1]), K.v, 5); tx(ctx, 'v = v_{1} + 1.5v_{2}', G.X(cv[0]) - 10, G.Y(cv[1]) - 14, { color: K.v, size: 14.5, align: 'right' });
          dot(ctx, H.X(cw[0]), H.Y(cw[1]), q.uni > 0.5 ? K.hi : K.w, 6);
          tx(ctx, 'Tv = w_{1} + 1.5w_{2} = (4, 0.5)', H.X(cw[0]) + 30, H.Y(cw[1]) + 48, { color: q.uni > 0.5 ? K.hi : K.w, size: 14.5, align: 'right' });
        });
        vec(ctx, 448, 228, 514, 228, K.T, { width: 3.2 });
        tx(ctx, 'T', 481, 210, { size: 18, color: K.T });
        fade(ctx, q.uni, () => {
          vec(ctx, 448, 252, 514, 252, K.T, { width: 2.4, dash: [5, 4] });
          tx(ctx, 'S', 481, 270, { size: 17, color: K.T });
        });
        // the formula line under the planes
        fade(ctx, q.def * (1 - q.chk) * (1 - q.uni), () => {
          eq(ctx, '$T$(@c_{1}@v_{1} + @c_{2}@v_{2}) = @c_{1}@~w_{1}~ + @c_{2}@~w_{2}~', 480, 420, { size: 16, align: 'center', base: K.v });
          eq(ctx, 'coordinates (#c_{1}#, #c_{2}#) = (#1#, #1.5#) are unique (2.28), so this defines T at every v', 480, 452, { size: 14.5, align: 'center' });
        });
        fade(ctx, q.chk * (1 - q.uni), () => {
          eq(ctx, 'coordinates (#1#, #0#) give $T$v_{1} = ~w_{1}~;   coordinates (#0#, #1#) give $T$v_{2} = ~w_{2}~', 480, 420, { size: 15, align: 'center', base: K.v });
          eq(ctx, 'coordinates add and scale, so T(u + v) = Tu + Tv and T(λv) = λTv', 480, 452, { size: 14.5, align: 'center' });
        });
        fade(ctx, q.uni, () => {
          eq(ctx, '$S$v = #1#$S$v_{1} + #1.5#$S$v_{2} = #1#~w_{1}~ + #1.5#~w_{2}~ = @Tv@', 480, 420, { size: 16, align: 'center', base: K.v });
          eq(ctx, 'two linear maps that agree on a basis agree everywhere: S = T', 480, 452, { size: 14.5, align: 'center', base: K.hi });
        });
      });
    }, { k: 0, ex: 1, def: 0, chk: 0, uni: 0 });
    const n = F.note(s, 'Neither additivity alone (3A.9) nor homogeneity alone (3A.8) suffices.');
    s.step('3.1-3.2: T ∈ L(V, W) preserves vector addition and scalar multiplication; L(V) = L(V, V)', t => {
      F.say(t, n, 'Neither additivity alone (3A.9) nor homogeneity alone (3A.8) suffices.');
    });
    s.step("3.3 Calculus & sequence maps: Dp = p′, Tp = ∫<sub>0</sub><sup>1</sup> p, (Tp)(x) = x<sup>2</sup> p(x), backward shift", t => {
      t.set(L, { ex: 0 });
      t.to(L, { k: 1 }, { dur: 0.8 }); t.then();
      t.to(L, { ex: 1 }, { dur: 1.2 });
      F.say(t, n, 'Right composition (Tp)(x) = p(q(x)) is linear; left composition q(p(x)) is not linear in general.');
    });
    s.step('3.4 Linear Map Lemma (Existence): given basis v<sub>1</sub>, …, v<sub>n</sub> of V and any w<sub>1</sub>, …, w<sub>n</sub> ∈ W', t => {
      t.to(L, { k: 2 }, { dur: 0.8 }); t.then();
      t.to(L, { def: 1 }, { dur: 1.2 });
      F.say(t, n, 'Define T(c_{1} v_{1} + ⋯ + c_{n} v_{n}) = c_{1} w_{1} + ⋯ + c_{n} w_{n} (well-defined by uniqueness of coordinates, 2.28).');
    });
    s.step('3.4 Checking T v<sub>k</sub> = w<sub>k</sub> and linearity: setting c<sub>k</sub> = 1, others 0 gives T v<sub>k</sub> = w<sub>k</sub>', t => {
      t.to(L, { chk: 1 }, { dur: 0.9 });
      F.say(t, n, 'Coordinatewise distributivity in W verifies T(u + v) = Tu + Tv and T(λ v) = λ Tv.');
    });
    s.step('3.4 Uniqueness: any linear S with S v<sub>k</sub> = w<sub>k</sub> satisfies S(sum c<sub>k</sub> v<sub>k</sub>) = sum c<sub>k</sub> S v<sub>k</sub> = sum c<sub>k</sub> w<sub>k</sub> = T(sum c<sub>k</sub> v<sub>k</sub>)', t => {
      t.to(L, { uni: 1, chk: 0 }, { dur: 1.0 });
      F.say(t, n, 'So a linear map on finite-dimensional V is completely determined by the n outputs Tv_{1}, …, Tv_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3.5-3.9
  (function () {
    if (!document.getElementById('s-operator-algebra-noncomm-39')) return;
    const s = new Scene('#s-operator-algebra-noncomm-39');
    F.title(s, 'Section 3A (3.5-3.9): L(V, W) is a vector space, products are compositions, and TD ≠ DT');
    // view 0: S(x, y) = (x, -y), T(x, y) = (-y, x), v = (2, 1)
    const v = [2, 1], Sv = [2, -1], Tv = [-1, 2], STv = [1, 1], lT = [-1.5, 3];
    const A = plane({ x: 46, y: 84, w: 300, h: 300, xr: [-1, 3], yr: [-1.6, 2.4], xlab: 'x', ylab: 'y' });
    const B = plane({ x: 420, y: 84, w: 500, h: 300, xr: [-2.4, 3], yr: [-1.8, 3.6], xlab: 'x', ylab: 'y' });
    // view 2: p(x) = 1 + x;  TDp = x^2, DTp = 3x^2 + 2x
    const TDp = x => x * x, DTp = x => 3 * x * x + 2 * x;
    const Q = plane({ x: 560, y: 90, w: 350, h: 290, xr: [-1.5, 1.05], yr: [-0.6, 5.2], equal: false, grid: false, xlab: 'x', ticks: { x: [-1, 1], y: [2, 4] } });
    const loop = (ctx, x, y, col, lab) => {
      bow(ctx, x - 14, y, x + 14, y, col, { bend: 34, width: 2, head: 8 });
      tx(ctx, lab, x, y - 44, { size: 14.5, color: col });
    };
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: (S + T)v = Sv + Tv and (λT)v = λ(Tv)
      fade(ctx, wt(q.k, 0), () => {
        panel(ctx, 30, 56, 330, 344, { title: 'V = R^{2}', color: K.v });
        panel(ctx, 404, 56, 528, 344, { title: 'W = R^{2}: the values of S, T, S + T, λT, 0', color: K.w });
        A.draw(ctx); B.draw(ctx);
        vec(ctx, 364, 228, 400, 228, K.T, { width: 3 });
        pv(ctx, A, v, K.v, { width: 3 }); tx(ctx, 'v = (2, 1)', A.X(2) - 6, A.Y(1) - 18, { color: K.v, size: 15 });
        seg(ctx, B.X(Sv[0]), B.Y(Sv[1]), B.X(STv[0]), B.Y(STv[1]), C.GREY_C, { dash: [4, 4], width: 1.3 });
        seg(ctx, B.X(Tv[0]), B.Y(Tv[1]), B.X(STv[0]), B.Y(STv[1]), C.GREY_C, { dash: [4, 4], width: 1.3 });
        pv(ctx, B, Sv, K.w); tx(ctx, 'Sv = (2, -1)', B.X(2) + 8, B.Y(-1) + 4, { color: K.w, size: 14.5, align: 'left' });
        pv(ctx, B, Tv, K.w); tx(ctx, 'Tv = (-1, 2)', B.X(-1) - 8, B.Y(2) + 10, { color: K.w, size: 14.5, align: 'right' });
        pv(ctx, B, STv, K.T, { width: 3.2 }); tx(ctx, '(S + T)v = (1, 1)', B.X(1) + 10, B.Y(1) - 8, { color: K.T, size: 14.5, align: 'left' });
        seg(ctx, B.X(Tv[0]), B.Y(Tv[1]), B.X(lT[0]), B.Y(lT[1]), K.s, { width: 3 });
        dot(ctx, B.X(lT[0]), B.Y(lT[1]), K.s, 4);
        tx(ctx, '(1.5T)v = 1.5(Tv)', B.X(-1.5) - 8, B.Y(3) + 2, { color: K.s, size: 14.5, align: 'right' });
        dot(ctx, B.X(0), B.Y(0), K.hi, 5); tx(ctx, '0v = 0', B.X(0) - 8, B.Y(0) + 16, { color: K.hi, size: 14.5, align: 'right' });
        eq(ctx, '$S$(x, y) = (x, -y),   $T$(x, y) = (-y, x),   $(S + T)$(x, y) = (x - y, x + y)', 480, 420, { size: 15, align: 'center' });
        eq(ctx, 'sums and scalar multiples are again linear (3.5); the zero map is the additive identity of L(V, W)', 480, 452, { size: 14, align: 'center', font: 'sans' });
      });
      // ---- view 1: composition, associativity, identities
      fade(ctx, wt(q.k, 1), () => {
        fade(ctx, 0.55 + 0.45 * q.cmp, () => {
          const y = 175;
          blob(ctx, 165, y, 105, 58, K.v); tx(ctx, 'U', 92, y - 36, { size: 18, color: K.v });
          blob(ctx, 480, y, 105, 58, K.v); tx(ctx, 'V', 407, y - 36, { size: 18, color: K.v });
          blob(ctx, 795, y, 105, 58, K.w); tx(ctx, 'W', 722, y - 36, { size: 18, color: K.w });
          dot(ctx, 175, y, K.v, 5); tx(ctx, 'u', 175, y + 20, { size: 15, color: K.v });
          dot(ctx, 480, y, K.v, 5); tx(ctx, 'Tu', 480, y + 22, { size: 15, color: K.v });
          dot(ctx, 785, y, K.w, 5); tx(ctx, 'S(Tu)', 785, y + 22, { size: 15, color: K.w });
          bow(ctx, 183, y - 4, 472, y - 4, K.T, { bend: -26, width: 2.4, label: 'T ∈ L(U, V)' });
          bow(ctx, 488, y - 4, 777, y - 4, K.T, { bend: -26, width: 2.4, label: 'S ∈ L(V, W)' });
          bow(ctx, 175, y + 30, 785, y + 30, K.hi, { bend: 70, width: 2.4, dash: [7, 5], u: q.cmp });
          fade(ctx, q.cmp, () => tx(ctx, '(ST)(u) = S(Tu):  ST = S ∘ T ∈ L(U, W)', 480, 262, { size: 15.5, color: K.hi }));
          tx(ctx, 'the codomain of T must be the domain V of S', 40, 80, { size: 14, font: 'sans', color: C.GREY_B, align: 'left' });
        });
        fade(ctx, q.ass, () => {
          bow(ctx, 466, 119, 494, 119, K.T, { bend: -30, width: 2, head: 8 }); tx(ctx, 'I_{V}', 500, 98, { size: 15, color: K.T, align: 'left' });
          bow(ctx, 781, 119, 809, 119, K.T, { bend: -30, width: 2, head: 8 }); tx(ctx, 'I_{W}', 815, 98, { size: 15, color: K.T, align: 'left' });
          eq(ctx, '$S I_{V}$ = $I_{W} S$ = $S$', 650, 80, { size: 15.5, align: 'center' });
          const xs = [130, 360, 590, 820], y = 384;
          eq(ctx, '(T_{1}T_{2})T_{3} = T_{1}(T_{2}T_{3}): both send a to T_{1}(T_{2}(T_{3}a))', 480, 304, { size: 15, align: 'center', base: K.hi });
          ['a', 'b', 'c', 'd'].forEach((nm, i) => { dot(ctx, xs[i], y, C.GREY_A, 6); tx(ctx, nm, xs[i] + [-14, -14, 14, 0][i], y + [-12, -12, 22, 22][i], { size: 15, color: C.GREY_A }); });
          ['T_{3}', 'T_{2}', 'T_{1}'].forEach((nm, i) => { vec(ctx, xs[i] + 10, y, xs[i + 1] - 10, y, K.T, { width: 2.2, head: 8 }); tx(ctx, nm, (xs[i] + xs[i + 1]) / 2, y + 16, { size: 14.5, color: K.T }); });
          bow(ctx, xs[1] + 4, y - 8, xs[3] - 4, y - 8, K.hi, { bend: -56, width: 1.8, dash: [5, 4] });
          tx(ctx, 'T_{1}T_{2}', 760, y - 42, { size: 14.5, color: K.hi, align: 'left' });
          bow(ctx, xs[0] + 4, y + 8, xs[2] - 4, y + 8, K.hi, { bend: 56, width: 1.8, dash: [5, 4] });
          tx(ctx, 'T_{2}T_{3}', 200, y + 44, { size: 14.5, color: K.hi, align: 'right' });
          eq(ctx, '(S_{1} + S_{2})T = S_{1}T + S_{2}T,     S(T_{1} + T_{2}) = ST_{1} + ST_{2}', 480, 464, { size: 14.5, align: 'center' });
        });
      });
      // ---- view 2: TD versus DT on p(x) = 1 + x
      fade(ctx, wt(q.k, 2), () => {
        const bx = (x, y, lab, col, a = 1) => fade(ctx, a, () => vbox(ctx, x - 62, y - 20, lab, col, { w: 124, h: 40, size: 15 }));
        bx(110, 255, 'p = 1 + x', K.p);
        // top path: D then T
        fade(ctx, q.td, () => {
          vec(ctx, 150, 236, 214, 172, K.T, { width: 2.2, head: 8 }); tx(ctx, 'D', 168, 194, { size: 16, color: K.T });
          bx(276, 160, "p′ = 1", K.p);
          vec(ctx, 340, 160, 402, 160, K.T, { width: 2.2, head: 8 }); tx(ctx, 'T', 371, 144, { size: 16, color: K.T });
          bx(466, 160, 'x^{2}', K.w);
          tx(ctx, 'TDp = x^{2} p′(x)', 466, 116, { size: 15, color: K.w });
        });
        fade(ctx, q.dt, () => {
          vec(ctx, 150, 274, 214, 338, K.T, { width: 2.2, head: 8 }); tx(ctx, 'T', 168, 318, { size: 16, color: K.T });
          bx(276, 350, 'x^{2} + x^{3}', K.p);
          vec(ctx, 340, 350, 402, 350, K.T, { width: 2.2, head: 8 }); tx(ctx, 'D', 371, 334, { size: 16, color: K.T });
          bx(466, 350, '2x + 3x^{2}', K.hi);
          tx(ctx, 'DTp = (x^{2}p)′ = x^{2}p′ + 2xp', 400, 394, { size: 15, color: K.hi });
        });
        panel(ctx, 540, 60, 390, 340, { title: 'graphs on [-1.5, 1]', color: C.GREY_C });
        Q.draw(ctx);
        fade(ctx, q.dt, () => shade(ctx, Q, DTp, TDp, -1.5, 1.05, K.bad, 0.25));
        curve(ctx, Q, TDp, -1.5, 1.05, K.w, { u: q.td });
        curve(ctx, Q, DTp, -1.5, 1.05, K.hi, { u: q.dt });
        fade(ctx, q.td, () => tx(ctx, 'TDp', Q.X(-1.25), Q.Y(0.85), { size: 15, color: K.w }));
        fade(ctx, q.dt, () => {
          tx(ctx, 'DTp', Q.X(0.62), Q.Y(4.1), { size: 15, color: K.hi, align: 'right' });
          tx(ctx, 'gap = 2xp(x)', Q.X(0.78), Q.Y(1.5), { size: 13.5, color: K.bad, align: 'center' });
          eq(ctx, '|(DT - TD)p = 2x + 2x^{2} = 2x p(x)|', 735, 430, { size: 15, align: 'center' });
          eq(ctx, 'so DT ≠ TD on P(R)', 260, 430, { size: 15, align: 'center', base: K.bad });
        });
        fade(ctx, q.td * (1 - q.dt), () => eq(ctx, 'differentiate first, then multiply by x^{2}', 260, 430, { size: 15, align: 'center', font: 'sans' }));
      });
    }, { k: 0, cmp: 1, ass: 0, td: 1, dt: 0 });
    const n = F.note(s, 'L(V, W) is a vector space over F whose zero vector is the zero map 0v = 0.');
    s.step('3.5-3.6: Sum S + T and scalar multiple λ T of linear maps stay linear maps', t => {
      F.say(t, n, 'L(V, W) is a vector space over F whose zero vector is the zero map 0v = 0.');
    });
    s.step('3.7: When T : U → V and S : V → W, their product ST : U → W is composition S ∘ T', t => {
      t.set(L, { cmp: 0 });
      t.to(L, { k: 1 }, { dur: 0.8 }); t.then();
      t.to(L, { cmp: 1 }, { dur: 1.1 });
      F.say(t, n, 'Domain compatibility is mandatory: T must map into the domain V of S.');
    });
    s.step('3.8: Composition is associative ((T<sub>1</sub> T<sub>2</sub>)T<sub>3</sub> = T<sub>1</sub>(T<sub>2</sub> T<sub>3</sub>)) and distributes over addition.', t => {
      t.to(L, { ass: 1 }, { dur: 1.0 });
      F.say(t, n, 'Identity law TI_{V} = I_{W} T = T uses the respective identity maps on V and W.');
    });
    s.step("3.9 Noncommutativity on P(R): let Dp = p′ and (Tp)(x) = x<sup>2</sup> p(x)", t => {
      t.set(L, { td: 0 });
      t.to(L, { k: 2 }, { dur: 0.8 }); t.then();
      t.to(L, { td: 1 }, { dur: 1.1 });
      F.say(t, n, "First differentiate then multiply by x^{2}: ((TD)p)(x) = x^{2} p′(x).");
    });
    s.step("3.9 Reverse order triggers Leibniz product rule: ((DT)p)(x) = (x<sup>2</sup> p(x))′ = x<sup>2</sup> p′(x) + 2x p(x)", t => {
      t.to(L, { dt: 1 }, { dur: 1.2 });
      F.say(t, n, 'Commutator ((DT − TD)p)(x) = 2x p(x) ≠ 0 for p ≠ 0; in fact L(V) is noncommutative whenever dim V ≥ 2.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3.10 and the traps
  (function () {
    if (!document.getElementById('s-zero-to-zero-and-pitfalls-310')) return;
    const s = new Scene('#s-zero-to-zero-and-pitfalls-310');
    F.title(s, 'Section 3A (3.10 and p. 55): every linear map sends 0 to 0, and what that test can and cannot catch');
    const G = plane({ x: 500, y: 92, w: 410, h: 300, xr: [-3.2, 3.2], yr: [-1.8, 2.8], xlab: 'x', ylab: 'y', ticks: { x: [-2, 2], y: [1, 2] } });
    const g = t => 6 * t + t * t * t;            // second coordinate of T(t, t, t) with c = 1
    const H = plane({ x: 510, y: 92, w: 380, h: 300, xr: [-2.3, 2.75], yr: [-24, 24], equal: false, grid: false, xlab: 't', ticks: { x: [-2, -1, 1, 2], y: [-20, -10, 10, 20] } });
    const Z = plane({ x: 560, y: 92, w: 330, h: 290, xr: [-1.7, 1.7], yr: [-1.6, 1.6], xlab: 'Re', ylab: 'Im' });
    const L = F.layer(s, (ctx, q) => {
      // ---- left: the proof of 3.10 (always on the stage)
      fade(ctx, 0.55 + 0.45 * q.pf, () => {
        panel(ctx, 30, 56, 430, 210, { title: 'Theorem 3.10: T(0) = 0', color: K.s });
        eq(ctx, '~T(0_{V})~ = T(&0_{V}& + &0_{V}&)', 70, 108, { size: 17 });
        tx(ctx, '0 + 0 = 0 in V', 440, 108, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        eq(ctx, '= ~T(0_{V})~ + ~T(0_{V})~', 126, 142, { size: 17 });
        tx(ctx, 'additivity', 440, 142, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        eq(ctx, 'add -~T(0_{V})~ to both sides:   #0_{W}# = ~T(0_{V})~', 70, 182, { size: 16 });
        eq(ctx, 'or: T(0 · 0_{V}) = 0 · T(0_{V}) = 0_{W}  (homogeneity)', 70, 222, { size: 14.5, base: C.GREY_B });
      });
      // ---- left, lower: the worked numbers for each step
      panel(ctx, 30, 280, 430, 190, { color: C.GREY_D });
      fade(ctx, wt(q.k, 0), () => {
        fade(ctx, 1 - q.flt, () => {
          tx(ctx, 'the picture: T sends the origin of V', 245, 320, { size: 14.5, font: 'sans', color: C.GREY_A });
          tx(ctx, 'to the origin of W', 245, 344, { size: 14.5, font: 'sans', color: C.GREY_A });
          blob(ctx, 130, 410, 62, 40, K.v); blob(ctx, 360, 410, 62, 40, K.w);
          dot(ctx, 130, 410, K.v, 5); tx(ctx, '0_{V}', 130, 432, { size: 14.5, color: K.v });
          dot(ctx, 360, 410, K.w, 5); tx(ctx, '0_{W}', 360, 432, { size: 14.5, color: K.w });
          bow(ctx, 138, 402, 352, 402, K.T, { bend: -22, label: 'T' });
        });
        fade(ctx, q.flt, () => {
          eq(ctx, 'contrapositive: |f(0) ≠ 0| ⟹ f is not linear', 245, 322, { size: 16, align: 'center' });
          eq(ctx, 'f(x) = mx + b:  f(0) = |b|, linear only if b = 0', 245, 368, { size: 15, align: 'center' });
          eq(ctx, 'cos 0 = |1| ≠ 0, so cos is not linear', 245, 404, { size: 15, align: 'center' });
          eq(ctx, 'e.g. cos(0 + 0) = 1 ≠ 2 = cos 0 + cos 0', 245, 440, { size: 14.5, align: 'center', base: C.GREY_B });
        });
      });
      fade(ctx, wt(q.k, 1), () => {
        eq(ctx, 'T(x, y, z) = (2x - 4y + 3z, 6x + c xyz)', 245, 306, { size: 15.5, align: 'center' });
        tx(ctx, 'T(0, 0, 0) =', 176, 346, { size: 15, color: C.GREY_A, align: 'right' });
        slots(ctx, 188, 328, ['0', '0'], { color: K.s, cw: 46, ch: 34, textColor: K.s });
        check(ctx, 306, 345);
        tx(ctx, 'passes, for every c', 326, 346, { size: 14, font: 'sans', color: K.s, align: 'left' });
        fade(ctx, q.hom, () => {
          eq(ctx, 'T(1, 1, 1) = (1, 6 + c)', 60, 386, { size: 15, align: 'left' });
          eq(ctx, '2T(1, 1, 1) = (2, ~12 + 2c~)', 60, 416, { size: 15, align: 'left' });
          eq(ctx, 'T(2, 2, 2) = (2, @12 + 8c@)', 60, 446, { size: 15, align: 'left' });
          eq(ctx, 'equal iff |6c = 0|', 440, 432, { size: 15, align: 'right' });
        });
      });
      fade(ctx, wt(q.k, 2), () => {
        tx(ctx, '3A.8: f(x, y) = (x^{3} + y^{3})^{1/3} on R^{2}', 245, 306, { size: 15, color: C.GREY_A });
        eq(ctx, 'f(λ(x, y)) = λ f(x, y): #homogeneous#', 245, 338, { size: 14.5, align: 'center' });
        eq(ctx, 'f(1, 0) + f(0, 1) = 2,  f(1, 1) = 2^{1/3} ≈ 1.26', 245, 370, { size: 14.5, align: 'center' });
        eq(ctx, '|not additive|', 245, 398, { size: 14.5, align: 'center' });
        tx(ctx, 'so neither axiom of 3.1 implies the other', 245, 442, { size: 14.5, font: 'sans', color: K.hi });
      });
      // ---- right: graphs that fail at 0
      fade(ctx, wt(q.k, 0), () => {
        fade(ctx, 0.55 + 0.45 * q.flt, () => {
          panel(ctx, 484, 56, 446, 414, { title: 'graphs through (0, 0) or not', color: K.bad });
          G.draw(ctx);
          curve(ctx, G, x => 0.5 * x, -3.2, 3.2, K.s, { width: 2.6 });
          curve(ctx, G, x => 0.5 * x + 1, -3.2, 3.2, K.bad, { width: 2.6 });
          curve(ctx, G, Math.cos, -3.2, 3.2, C.MAROON_A, { width: 2.4, dash: [7, 4] });
          dot(ctx, G.X(0), G.Y(0), K.s, 6);
          dot(ctx, G.X(0), G.Y(1), K.bad, 7);
          tx(ctx, 'y = x/2: linear', G.X(3.1), G.Y(1.05), { size: 14.5, color: K.s, align: 'right' });
          tx(ctx, 'y = x/2 + 1', G.X(1.2), G.Y(2.35), { size: 14.5, color: K.bad, align: 'right' });
          tx(ctx, 'y = cos x', G.X(-3.0), G.Y(-1.35), { size: 14.5, color: C.MAROON_A, align: 'left' });
          fade(ctx, q.flt, () => tx(ctx, 'f(0) = 1 ≠ 0', G.X(-0.2), G.Y(1) - 20, { size: 14.5, color: K.bad, align: 'right' }));
          tx(ctx, 'both red graphs miss the origin: neither is linear', 707, 448, { size: 14, font: 'sans', color: C.GREY_A });
        });
      });
      // ---- right: T(0) = 0 is not enough (Exercise 3A.1 with c = 1)
      fade(ctx, wt(q.k, 1), () => {
        panel(ctx, 484, 56, 446, 414, { title: 'second coordinate of T(t, t, t) = 6t + c t^{3}, c = 1', color: K.T });
        H.draw(ctx);
        curve(ctx, H, g, -2.3, 2.75, K.w, { width: 2.8 });
        dot(ctx, H.X(0), H.Y(0), K.s, 6);
        tx(ctx, 'passes through 0', H.X(0.15), H.Y(-3), { size: 14, color: K.s, align: 'left' });
        tx(ctx, '6t + t^{3}', H.X(-1.9), H.Y(-21), { size: 14.5, color: K.w, align: 'left' });
        fade(ctx, q.hom, () => {
          curve(ctx, H, t => 7 * t, -2.3, 2.75, C.GREY_B, { width: 1.6, dash: [6, 5] });
          tx(ctx, 'dashed: λ · T(1, 1, 1), slope 7', H.X(0.3), H.Y(-12), { size: 13.5, color: C.GREY_B, align: 'left' });
          dot(ctx, H.X(1), H.Y(7), K.w, 5); tx(ctx, '(1, 7)', H.X(1) - 8, H.Y(7) - 12, { size: 14, color: K.w, align: 'right' });
          seg(ctx, H.X(2), H.Y(14), H.X(2), H.Y(20), K.bad, { width: 3 });
          dot(ctx, H.X(2), H.Y(14), C.GREY_A, 5); tx(ctx, '2T(1,1,1): 14', H.X(2) + 4, H.Y(10.5), { size: 13.5, color: C.GREY_A, align: 'left' });
          dot(ctx, H.X(2), H.Y(20), K.hi, 5); tx(ctx, 'T(2,2,2): 20', H.X(2) - 10, H.Y(22.5), { size: 14, color: K.hi, align: 'right' });
          tx(ctx, 'red gap: 20 - 14 = 6c = 6', H.X(2.7), H.Y(-6.5), { size: 14, color: K.bad, align: 'right' });
        });
      });
      // ---- right: conjugation is additive but not C-homogeneous (3A.9)
      fade(ctx, wt(q.k, 2), () => {
        panel(ctx, 484, 56, 446, 414, { title: '3A.9: z ↦ conj(z) on C', color: K.bad });
        Z.draw(ctx);
        pv(ctx, Z, [1, 0], K.v); tx(ctx, '1 = conj(1)', Z.X(1) + 6, Z.Y(0) + 16, { size: 14, color: K.v, align: 'left' });
        pv(ctx, Z, [0, 1], K.s, { width: 3.2 }); tx(ctx, 'i · conj(1) = i', Z.X(0) + 10, Z.Y(1) - 6, { size: 14.5, color: K.s, align: 'left' });
        pv(ctx, Z, [0, -1], K.bad, { width: 3.2 }); tx(ctx, 'conj(i · 1) = -i', Z.X(0) + 10, Z.Y(-1) + 6, { size: 14.5, color: K.bad, align: 'left' });
        seg(ctx, Z.X(0) - 30, Z.Y(1), Z.X(0) - 30, Z.Y(-1), C.GREY_C, { dash: [4, 4], width: 1.3 });
        tx(ctx, 'mirror in the real axis', Z.X(-0.15) - 30, Z.Y(0.35), { size: 13.5, font: 'sans', color: C.GREY_B, align: 'right' });
        eq(ctx, 'conj(z + w) = conj z + conj w: #additive#', 707, 420, { size: 14.5, align: 'center' });
        eq(ctx, 'conj(iz) ≠ i conj(z): |not C-homogeneous|', 707, 448, { size: 14.5, align: 'center' });
      });
    }, { k: 0, pf: 1, flt: 0, hom: 0 });
    const n = F.note(s, 'Adding −T(0_{V}) to both sides gives 0_{W} = T(0_{V}) (or use homogeneity T(0·0) = 0·T(0) = 0).');
    s.step('3.10 Proof using additivity alone: T(0<sub>V</sub>) = T(0<sub>V</sub> + 0<sub>V</sub>) = T(0<sub>V</sub>) + T(0<sub>V</sub>) in W', t => {
      F.say(t, n, 'Adding −T(0_{V}) to both sides gives 0_{W} = T(0_{V}) (or use homogeneity T(0·0) = 0·T(0) = 0).');
    });
    s.step('Instant contrapositive filter: if f(0) ≠ 0, f cannot be a linear map', t => {
      t.to(L, { flt: 1, pf: 0 }, { dur: 1.0 });
      F.say(t, n, 'Rules out f(x) = mx + b (b ≠ 0) and cos(x) (cos 0 = 1 ≠ 0) in one second.');
    });
    s.step('Warning: T(0) = 0 is necessary but far from sufficient for linearity', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'In 3A.1, T(x,y,z) = (2x-4y+3z, 6x + c xyz) satisfies T(0,0,0) = (0,0) even when c ≠ 0.');
    });
    s.step('Testing homogeneity catches degree-3 nonlinearity c xyz immediately', t => {
      t.to(L, { hom: 1 }, { dur: 1.1 });
      F.say(t, n, 'T(2,2,2) = (2, 12 + 8c) vs 2 T(1,1,1) = (2, 12 + 2c) → equal iff 6c = 0, that is, c = 0.');
    });
    s.step("Exercises 3A.8-3A.9 complete the independence of Definition 3.1's two axioms", t => {
      t.to(L, { k: 2 }, { dur: 1.0 });
      F.say(t, n, '(x^{3}+y^{3})^{1/3} is homogeneous but non-additive; z → conj(z) on C is additive but not C-homogeneous.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3.11-3.20
  (function () {
    if (!document.getElementById('s-null-range-injective-surjective')) return;
    const s = new Scene('#s-null-range-injective-surjective');
    F.title(s, 'Section 3B (3.11-3.20): null space, range, injectivity and surjectivity');
    // T(x, y) = (x - y, (x - y)/2): null T is the line y = x, range T is the line through (2, 1)
    const T = r => [r[0] - r[1], (r[0] - r[1]) / 2];
    const A = plane({ x: 46, y: 84, w: 380, h: 300, xr: [-2.2, 3.2], yr: [-2, 2.6], xlab: 'x', ylab: 'y' });
    const B = plane({ x: 540, y: 84, w: 380, h: 300, xr: [-2.6, 3.4], yr: [-2, 2.6], xlab: 'x', ylab: 'y' });
    const n1 = [1, 1], n2 = [0.6, 0.6], n12 = [1.6, 1.6], u = [2, 0.5], v = [1, -0.5];
    const r1 = [-1, 1], r2 = [2.5, 0.5];             // T r1 = (-2, -1), T r2 = (2, 1)
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: one concrete map on R^2
      fade(ctx, wt(q.k, 0), () => {
        panel(ctx, 30, 56, 412, 344, { title: 'V = R^{2}', color: K.v });
        panel(ctx, 520, 56, 412, 344, { title: 'W = R^{2}', color: K.w });
        vec(ctx, 448, 228, 514, 228, K.T, { width: 3.2 });
        tx(ctx, 'T', 481, 210, { size: 18, color: K.T });
        A.draw(ctx); B.draw(ctx);
        // null T: the line y = x
        fade(ctx, 0.45, () => lineThru(ctx, A, [1, 1], K.bad, { width: 9 }));
        lineThru(ctx, A, [1, 1], K.bad, { width: 1.6 });
        tx(ctx, 'null T: y = x', A.X(-2.1), A.Y(2.3), { size: 15, color: K.bad, align: 'left' });
        fade(ctx, 1 - Math.max(q.inj, q.rng), () => {
          pv(ctx, A, n12, C.WHITE, { width: 2.6 });
          pv(ctx, A, n1, K.T, { width: 3.2 }); pv(ctx, A, n2, K.hi, { width: 3.2 });
          tx(ctx, 'n_{1} + n_{2}', A.X(1.6) + 12, A.Y(1.6) + 6, { size: 14.5, color: C.WHITE, align: 'left' });
          tx(ctx, 'n_{1}', A.X(1) + 12, A.Y(1) + 8, { size: 14.5, color: K.T, align: 'left' });
          tx(ctx, 'n_{2}', A.X(0.6) - 8, A.Y(0.6) - 6, { size: 14.5, color: K.hi, align: 'right' });
          dot(ctx, B.X(0), B.Y(0), K.bad, 7);
          tx(ctx, 'T(n_{1}) = T(n_{2}) = T(n_{1} + n_{2}) = 0', B.X(0) + 12, B.Y(0) + 22, { size: 14, color: K.bad, align: 'left' });
        });
        // injectivity: fibres x - y = const are parallel to null T
        fade(ctx, q.inj * (1 - q.rng), () => {
          for (const cst of [-2, -1, 1, 1.5, 2]) lineThru(ctx, A, [1, 1], cst === 1.5 ? K.hi : C.GREY_D, { off: [cst, 0], width: cst === 1.5 ? 1.8 : 1, dash: [4, 5] });
          pv(ctx, A, u, K.v, { width: 3 }); tx(ctx, 'u', A.X(2) + 10, A.Y(0.5) + 4, { size: 16, color: K.v, align: 'left' });
          pv(ctx, A, v, K.v, { width: 3 }); tx(ctx, 'v', A.X(1) + 8, A.Y(-0.5) + 10, { size: 16, color: K.v, align: 'left' });
          vec(ctx, A.X(v[0]), A.Y(v[1]), A.X(u[0]), A.Y(u[1]), K.bad, { width: 2.6, head: 8, u: q.inj });
          tx(ctx, 'u - v = (1, 1)', A.X(2.1), A.Y(-0.45), { size: 14, color: K.bad, align: 'left' });
          pv(ctx, B, T(u), K.w, { width: 3.4 }); dot(ctx, B.X(1.5), B.Y(0.75), K.hi, 5);
          tx(ctx, 'Tu = Tv = (1.5, 0.75)', B.X(1.5) - 4, B.Y(0.75) - 18, { size: 14.5, color: K.hi, align: 'center' });
        });
        // range T: the line through (2, 1)
        fade(ctx, q.rng, () => {
          lineThru(ctx, B, [2, 1], K.w, { width: 3.4 });
          tx(ctx, 'range T', B.X(2.2) + 6, B.Y(1.1) - 14, { size: 15, color: K.w, align: 'left' });
          pv(ctx, A, r1, K.v); tx(ctx, 'v_{1}', A.X(-1) - 6, A.Y(1) - 6, { size: 15, color: K.v, align: 'right' });
          pv(ctx, A, r2, K.v); tx(ctx, 'v_{2}', A.X(2.5) + 6, A.Y(0.5) - 8, { size: 15, color: K.v, align: 'left' });
          pv(ctx, B, [-2, -1], K.w, { width: 3 }); tx(ctx, 'Tv_{1} = (-2, -1)', B.X(-2) + 4, B.Y(-1) + 20, { size: 14, color: K.w, align: 'left' });
          pv(ctx, B, [2, 1], K.hi, { width: 2.6 }); tx(ctx, 'Tv_{2} = (2, 1)', B.X(2) + 10, B.Y(1) + 16, { size: 14, color: K.hi, align: 'left' });
          dot(ctx, B.X(0), B.Y(0), K.s, 5);
          tx(ctx, 'every point off this line is missed: T is not surjective', 920, 114, { size: 13.5, font: 'sans', color: K.bad, align: 'right' });
        });
        fade(ctx, 1 - Math.max(q.inj, q.rng), () => {
          eq(ctx, '$T$(x, y) = (x - y, (x - y)/2):   |null T| = {(x, x)} contains 0 and is closed under + and scaling', 480, 420, { size: 14.5, align: 'center' });
          eq(ctx, 'so null T is a subspace of V (3.13)', 480, 452, { size: 14.5, align: 'center', base: K.bad });
        });
        fade(ctx, q.inj * (1 - q.rng), () => {
          eq(ctx, 'Tu = Tv  ⟺  T(u - v) = 0  ⟺  |u - v ∈ null T|', 480, 420, { size: 15.5, align: 'center' });
          eq(ctx, 'here null T ≠ {0}, so two different vectors share an image: T is not injective', 480, 452, { size: 14.5, align: 'center', base: C.GREY_B });
        });
        fade(ctx, q.rng, () => {
          eq(ctx, '~range T~ = {Tv : v ∈ V} contains 0 = T(0), and ~Tv_{1} + Tv_{2}~ = T(v_{1} + v_{2}), λTv = T(λv)', 480, 420, { size: 14.5, align: 'center' });
          eq(ctx, 'so range T is a subspace of W (3.18), here the line through (2, 1)', 480, 452, { size: 14.5, align: 'center', base: K.w });
        });
      });
      // ---- view 1: D on coefficient lists, with two codomains
      fade(ctx, wt(q.k, 1), () => {
        const cw = 92, gap = 14, x0 = 480 - (6 * cw + 5 * gap) / 2, y0 = 120, y1 = 300;
        const basis = ['1', 'x', 'x^{2}', 'x^{3}', 'x^{4}', 'x^{5}'];
        tx(ctx, 'P_{5}(R): p = a_{0} + a_{1}x + .. + a_{5}x^{5}', 480, 76, { size: 16, color: K.v });
        basis.forEach((b, i) => tx(ctx, b, x0 + i * (cw + gap) + cw / 2, y0 - 16, { size: 15, color: C.GREY_B }));
        slots(ctx, x0, y0, ['a_{0}', 'a_{1}', 'a_{2}', 'a_{3}', 'a_{4}', 'a_{5}'], { cw, ch: 40, gap, color: K.v, textColor: K.v });
        for (let k = 1; k <= 5; k++) {
          const xa = x0 + k * (cw + gap) + cw / 2, xb = x0 + (k - 1) * (cw + gap) + cw / 2;
          vec(ctx, xa, y0 + 44, xb, y1 - 6, K.T, { width: 2, head: 8 });
          tx(ctx, '× ' + k, (xa + xb) / 2 + 16, (y0 + y1) / 2 + 2, { size: 14.5, color: K.T, align: 'left' });
        }
        tx(ctx, 'D', x0 - 26, (y0 + y1) / 2 + 10, { size: 18, color: K.T });
        const out = ['a_{1}', '2a_{2}', '3a_{3}', '4a_{4}', '5a_{5}'];
        basis.forEach((b, i) => { if (i < 5 || q.cod > 0.01) fade(ctx, i < 5 ? 1 : q.cod, () => tx(ctx, b, x0 + i * (cw + gap) + cw / 2, y1 + 58, { size: 15, color: C.GREY_B })); });
        slots(ctx, x0, y1, out, { cw, ch: 40, gap, color: K.w, textColor: K.w });
        fade(ctx, q.cod, () => {
          slots(ctx, x0 + 5 * (cw + gap), y1, ['0'], { cw, ch: 40, gap, color: K.bad, textColor: K.bad, fill: K.bad });
          tx(ctx, 'no arrow', x0 + 5 * (cw + gap) + cw / 2, y1 - 16, { size: 14, color: K.bad });
        });
        fade(ctx, 1 - q.cod, () => {
          tx(ctx, 'codomain P_{4}(R): every slot is reached', 480, 392, { size: 15.5, font: 'sans', color: K.w });
          eq(ctx, 'given q = b_{0} + .. + b_{4}x^{4}, take a_{k} = b_{k-1}/k: Dp = q. So D is #surjective#.', 480, 424, { size: 14.5, align: 'center' });
          eq(ctx, 'The same antiderivative trick shows D : P(R) → P(R) is surjective.', 480, 452, { size: 14.5, align: 'center', base: C.GREY_B });
        });
        fade(ctx, q.cod, () => {
          tx(ctx, 'codomain P_{5}(R): the x^{5} slot is never reached', 480, 392, { size: 15.5, font: 'sans', color: K.bad });
          eq(ctx, '~range D~ = P_{4}(R) ≠ P_{5}(R):  x^{5} ∉ range D, so this D is |not surjective|', 480, 424, { size: 14.5, align: 'center' });
          eq(ctx, 'same formula, different declared codomain, different answer', 480, 452, { size: 14.5, align: 'center', base: C.GREY_B });
        });
      });
    }, { k: 0, inj: 0, rng: 0, cod: 0 });
    const n = F.note(s, 'Examples (3.12): null(D) = constants; null(x^{2} * .) = {0}; null(backward shift) = {(a, 0, 0, …)}.');
    s.step('3.11-3.13: null T contains 0 (since T(0)=0) and is closed under + and · F → subspace of V', t => {
      F.say(t, n, 'Examples (3.12): null(D) = constants; null(x^{2} * .) = {0}; null(backward shift) = {(a, 0, 0, …)}.');
    });
    s.step('3.14-3.15: Why linearity collapses global injectivity Tu=Tv⇒u=v to a point check at 0', t => {
      t.to(L, { inj: 1 }, { dur: 1.2 });
      F.say(t, n, 'Tu = Tv ⇔ T(u − v) = 0 ⇔ u − v ∈ null T; so u = v always holds iff null T = {0}.');
    });
    s.step('3.16-3.18: range T = {Tv : v ∈ V} is a subspace of target space W', t => {
      t.to(L, { rng: 1 }, { dur: 1.1 });
      F.say(t, n, '0 = T(0) in range T, Tv_{1} + Tv_{2} = T(v_{1} + v_{2}), and λ(Tv) = T(λ v).');
    });
    s.step('3.19-3.20: Surjectivity (range T = W) depends explicitly on the declared codomain W', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'D : P(R) → P(R) is surjective (integrate any polynomial), and so is D : P_{5}(R) → P_{4}(R).');
    });
    s.step('3.20 Contrast: the exact same formula D : P<sub>5</sub>(R) → P<sub>5</sub>(R) is not surjective', t => {
      t.to(L, { cod: 1 }, { dur: 1.0 });
      F.say(t, n, 'Because the derivative of a polynomial of degree ≤ 5 has degree ≤ 4, x^{5} is not in range D.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3.21
  (function () {
    if (!document.getElementById('s-fundamental-theorem-proof-321')) return;
    const s = new Scene('#s-fundamental-theorem-proof-321');
    F.title(s, 'Section 3B (3.21): the Fundamental Theorem of Linear Maps, dim V = dim null T + dim range T');
    const bw = 70, bh = 40, xs = [52, 130, 238, 316, 394], y0 = 112, y1 = 228;
    const L = F.layer(s, (ctx, q) => {
      // ---- left: the basis lists and their images (here m = 2, n = 3)
      tx(ctx, 'basis of null T (m = 2)', (xs[0] + xs[1] + bw) / 2, 84, { size: 14, font: 'sans', color: K.bad });
      vbox(ctx, xs[0], y0, 'u_{1}', K.bad, { w: bw, h: bh });
      vbox(ctx, xs[1], y0, 'u_{2}', K.bad, { w: bw, h: bh });
      fade(ctx, q.ext, () => {
        tx(ctx, 'extension to V (n = 3)', (xs[2] + xs[4] + bw) / 2, 84, { size: 14, font: 'sans', color: K.v });
        for (let j = 0; j < 3; j++) vbox(ctx, xs[2 + j], y0, `v_{${j + 1}}`, K.v, { w: bw, h: bh });
        seg(ctx, 219, y0 - 6, 219, y0 + bh + 6, C.GREY_C, { width: 1.5, dash: [3, 3] });
        tx(ctx, 'dim V = 2 + 3 = 5', 262, y0 + bh + 22, { size: 14.5, color: K.s });
      });
      fade(ctx, q.img, () => {
        for (let j = 0; j < 5; j++) vec(ctx, xs[j] + bw / 2, y0 + bh + (j > 1 ? 34 : 6), xs[j] + bw / 2, y1 - 6, K.T, { width: 2, head: 7, u: q.img });
        tx(ctx, 'T', 30, (y0 + y1 + bh) / 2, { size: 17, color: K.T });
        vbox(ctx, xs[0], y1, '0', K.bad, { w: bw, h: bh });
        vbox(ctx, xs[1], y1, '0', K.bad, { w: bw, h: bh });
        for (let j = 0; j < 3; j++) vbox(ctx, xs[2 + j], y1, `Tv_{${j + 1}}`, q.fin > 0.5 ? K.hi : K.w, { w: bw, h: bh });
        fade(ctx, q.fin, () => {
          seg(ctx, xs[2], y1 + bh + 10, xs[4] + bw, y1 + bh + 10, K.hi, { width: 2 });
          tx(ctx, 'a basis of range T: dim range T = 3', (xs[2] + xs[4] + bw) / 2, y1 + bh + 28, { size: 14.5, color: K.hi });
        });
      });
      // ---- right: V (finite-dimensional) and W (any vector space)
      blob(ctx, 625, 196, 92, 118, K.v);
      tx(ctx, 'V', 543, 104, { size: 18, color: K.v });
      tx(ctx, 'dim V < ∞', 625, 64, { size: 14, color: K.v });
      blob(ctx, 625, 250, 58, 36, K.bad, { fillAlpha: 0.22 });
      tx(ctx, 'null T', 625, 232, { size: 14.5, color: K.bad });
      dot(ctx, 625, 262, C.GREY_A, 4); tx(ctx, '0', 637, 266, { size: 14, color: C.GREY_A, align: 'left' });
      blob(ctx, 850, 196, 92, 118, K.w, { dash: [7, 5] });
      tx(ctx, 'W', 768, 104, { size: 18, color: K.w });
      tx(ctx, 'any W, even ∞-dim', 850, 64, { size: 14, color: K.w });
      fade(ctx, 0.4 + 0.6 * q.img, () => {
        blob(ctx, 850, 186, 60, 40, K.w, { fillAlpha: 0.22 });
        tx(ctx, 'range T', 850, 186, { size: 14.5, color: K.w });
      });
      bow(ctx, 700, 150, 776, 150, K.T, { bend: -24, label: 'T' });
      fade(ctx, q.ind * (1 - q.fin), () => {
        dot(ctx, 610, 150, K.v, 5);
        tx(ctx, 'c_{1}v_{1} + c_{2}v_{2} + c_{3}v_{3}', 612, 132, { size: 13.5, color: K.v });
        vec(ctx, 610, 156, 616, 240, K.bad, { width: 2.2, head: 8, dash: [5, 4], u: q.ind });
      });
      fade(ctx, q.fin, () => {
        dot(ctx, 625, 262, K.hi, 7);
        tx(ctx, 'the combination is 0', 625, 328, { size: 14, font: 'sans', color: K.hi });
      });
      // ---- bottom: the proof line by line
      const lines = [
        [['V is finite-dimensional, so its subspace null T is too (2.25)', K.v], ['choose a basis u_{1}, .., u_{m} of null T;  each Tu_{i} = 0', K.bad]],
        [['extend it to a basis u_{1}, .., u_{m}, v_{1}, .., v_{n} of V (2.32)', K.v], ['so dim V = m + n; the claim is that Tv_{1}, .., Tv_{n} is a basis of range T', K.s]],
        [['v = a_{1}u_{1} + a_{2}u_{2} + b_{1}v_{1} + b_{2}v_{2} + b_{3}v_{3}', K.v], ['Tv = a_{1}·0 + a_{2}·0 + b_{1}Tv_{1} + b_{2}Tv_{2} + b_{3}Tv_{3}: these Tv_{j} span range T', K.w]],
        [['c_{1}Tv_{1} + c_{2}Tv_{2} + c_{3}Tv_{3} = 0  ⟹  T(c_{1}v_{1} + c_{2}v_{2} + c_{3}v_{3}) = 0', K.w], ['so c_{1}v_{1} + c_{2}v_{2} + c_{3}v_{3} lies in null T', K.bad]],
        [['c_{1}v_{1} + c_{2}v_{2} + c_{3}v_{3} - d_{1}u_{1} - d_{2}u_{2} = 0 forces every c_{j} = d_{i} = 0', K.v], ['dim range T = n = 3 = 5 - 2 = dim V - dim null T', K.hi]]
      ];
      panel(ctx, 30, 340, 900, 132, { color: C.GREY_D });
      lines.forEach((ls, i) => fade(ctx, wt(q.k, i), () => {
        ls.forEach(([str, col], j) => tx(ctx, str, 480, 378 + j * 40, { size: 16, color: col }));
      }));
    }, { k: 0, ext: 0, img: 0, ind: 0, fin: 0 });
    const n = F.note(s, 'Since null T ≤ V, null T is finite-dimensional (2.25) with some basis u_{1}, …, u_{m}.');
    s.step('3.21 Hypothesis check: V is finite-dimensional, W can be any vector space (even infinite-dimensional)', t => {
      F.say(t, n, 'Since null T ≤ V, null T is finite-dimensional (2.25) with some basis u_{1}, …, u_{m}.');
    });
    s.step('Extend u<sub>1</sub>, …, u<sub>m</sub> via Theorem 2.32 to a basis u<sub>1</sub>, …, u<sub>m</sub>, v<sub>1</sub>, …, v<sub>n</sub> of V (so dim V = m + n)', t => {
      t.to(L, { k: 1, ext: 1 }, { dur: 1.0 });
      F.say(t, n, 'Goal: prove Tv_{1}, …, Tv_{n} is a basis of range T (so range T is finite-dimensional with dim n).');
    });
    s.step('Spanning range T: for any v = sum a<sub>i</sub> u<sub>i</sub> + sum b<sub>j</sub> v<sub>j</sub> in V, apply T', t => {
      t.to(L, { k: 2, img: 1 }, { dur: 1.2 });
      F.say(t, n, 'Tv = sum a_{i} (0) + sum b_{j} Tv_{j} = b_{1} Tv_{1} + ⋯ + b_{n} Tv_{n} → Tv_{1}, …, Tv_{n} spans range T.');
    });
    s.step('Linear independence of Tv<sub>1</sub>, …, Tv<sub>n</sub>: suppose c<sub>1</sub> Tv<sub>1</sub> + ⋯ + c<sub>n</sub> Tv<sub>n</sub> = 0', t => {
      t.to(L, { k: 3, ind: 1 }, { dur: 1.1 });
      F.say(t, n, 'By linearity T(c_{1} v_{1} + ⋯ + c_{n} v_{n}) = 0, so c_{1} v_{1} + ⋯ + c_{n} v_{n} lies in null T.');
    });
    s.step('Expand in basis of null T: c<sub>1</sub> v<sub>1</sub> + ⋯ + c<sub>n</sub> v<sub>n</sub> = d<sub>1</sub> u<sub>1</sub> + ⋯ + d<sub>m</sub> u<sub>m</sub>', t => {
      t.to(L, { k: 4, fin: 1 }, { dur: 1.1 });
      F.say(t, n, 'Independence of full V-basis u_{1}, …, u_{m}, v_{1}, …, v_{n} forces all c_{j} = 0 → dim range T = n = dim V − dim null T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 3.22-3.28
  (function () {
    if (!document.getElementById('s-dimension-barriers-systems-322-328')) return;
    const s = new Scene('#s-dimension-barriers-systems-322-328');
    F.title(s, 'Section 3B (3.22-3.28): dimension counts forbid injectivity or surjectivity, and what that says about systems');
    // Dimension columns: dim V cells split into null (red, bottom) and range (teal); dim W cells, range part teal.
    const cols = (ctx, nV, nW, labV, labW) => {
      const cw = 84, ch = 50, base = 410, xV = 96, xW = 290;
      const r = Math.min(nV, nW), nl = nV - r;
      for (let i = 0; i < nV; i++) {
        const y = base - (i + 1) * ch, isNull = i < nl;
        vbox(ctx, xV, y, isNull ? 'null' : 'range', isNull ? K.bad : K.w, { w: cw, h: ch - 6, size: 14.5 });
      }
      for (let i = 0; i < nW; i++) {
        const y = base - (i + 1) * ch, hit = i < r;
        if (hit) vbox(ctx, xW, y, 'range', K.w, { w: cw, h: ch - 6, size: 14.5 });
        else {
          box(ctx, xW, y, cw, ch - 6, K.bad, { dash: [5, 4], width: 1.8 });
          tx(ctx, 'missed', xW + cw / 2, y + ch / 2 - 2, { size: 14.5, color: K.bad });
        }
      }
      tx(ctx, labV, xV + cw / 2, base + 24, { size: 15, color: K.v });
      tx(ctx, labW, xW + cw / 2, base + 24, { size: 15, color: K.w });
      // range cells correspond one to one
      for (let i = 0; i < r; i++) {
        const yV = base - (nl + i + 1) * ch + ch / 2 - 3, yW = base - (i + 1) * ch + ch / 2 - 3;
        vec(ctx, xV + cw + 6, yV, xW - 6, yW, K.T, { width: 1.6, head: 7 });
      }
      tx(ctx, 'T', (xV + xW + cw) / 2, base - Math.max(nV, nW) * ch - 14, { size: 17, color: K.T });
    };
    const cfg = [[3, 2, 'dim V = 3', 'dim W = 2'], [4, 3, 'F^{4}', 'F^{3}'], [2, 3, 'dim V = 2', 'dim W = 3'], [3, 2, 'F^{3}: n = 3', 'F^{2}: m = 2'], [2, 3, 'F^{2}: n = 2', 'F^{3}: m = 3']];
    const L = F.layer(s, (ctx, q) => {
      panel(ctx, 30, 56, 420, 414, { title: 'dim V = dim null T + dim range T', color: K.s });
      cfg.forEach((c, i) => fade(ctx, wt(q.k, i), () => cols(ctx, ...c)));
      // ---- right panel, one view per step
      const RX = 690;
      fade(ctx, wt(q.k, 0), () => {
        panel(ctx, 470, 56, 460, 414, { title: '3.22: dim V > dim W', color: K.bad });
        eq(ctx, 'dim null T = dim V - ~dim range T~', RX, 120, { size: 17, align: 'center' });
        eq(ctx, '≥ dim V - dim W', RX + 40, 160, { size: 17, align: 'center' });
        eq(ctx, '= 3 - 2 = #1# > 0', RX + 40, 200, { size: 17, align: 'center' });
        tx(ctx, 'because range T ⊆ W, so dim range T ≤ dim W', RX, 250, { size: 14, font: 'sans', color: C.GREY_B });
        eq(ctx, '|null T ≠ {0}|  ⟹  T is not injective (3.15)', RX, 310, { size: 16, align: 'center' });
        tx(ctx, 'true for every linear map V → W,', RX, 370, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'not just for the ones you test', RX, 394, { size: 14.5, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, wt(q.k, 1), () => {
        panel(ctx, 470, 56, 460, 414, { title: 'Example 3.23: a map F^{4} → F^{3}', color: K.T });
        eq(ctx, 'T(z_{1}, z_{2}, z_{3}, z_{4}) = (√7 z_{1} + π z_{2} + z_{4},', RX, 104, { size: 15.5, align: 'center' });
        eq(ctx, '97z_{1} + 3z_{2} + 2z_{3},  z_{2} + 6z_{3} + 7z_{4})', RX + 30, 132, { size: 15.5, align: 'center' });
        matrix(ctx, RX - 110, 166, [['√7', 'π', '0', '1'], ['97', '3', '2', '0'], ['0', '1', '6', '7']], { cw: 55, ch: 40, size: 16, color: () => K.T });
        tx(ctx, '4 columns: dim F^{4} = 4', RX, 312, { size: 14.5, color: K.v });
        tx(ctx, '3 rows: dim F^{3} = 3', RX, 338, { size: 14.5, color: K.w });
        eq(ctx, 'dim null T ≥ 4 - 3 = #1#: |not injective|', RX, 384, { size: 16, align: 'center' });
        tx(ctx, 'no arithmetic with √7, π or 97 needed', RX, 420, { size: 14.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(q.k, 2), () => {
        panel(ctx, 470, 56, 460, 414, { title: '3.24: dim V < dim W', color: K.bad });
        eq(ctx, '~dim range T~ = dim V - dim null T', RX, 120, { size: 17, align: 'center' });
        eq(ctx, '≤ dim V = 2', RX + 40, 160, { size: 17, align: 'center' });
        eq(ctx, '< 3 = dim W', RX + 40, 200, { size: 17, align: 'center' });
        blob(ctx, RX, 310, 120, 62, K.w);
        tx(ctx, 'W', RX - 110, 260, { size: 16, color: K.w });
        blob(ctx, RX - 20, 310, 62, 30, K.w, { fillAlpha: 0.3 });
        tx(ctx, 'range T', RX - 20, 310, { size: 14.5, color: K.w });
        dot(ctx, RX + 74, 296, K.bad, 6); tx(ctx, 'w ∉ range T', RX + 74, 234, { size: 14.5, color: K.bad, align: 'center' });
        eq(ctx, '|range T ≠ W|  ⟹  T is not surjective', RX, 410, { size: 16, align: 'center' });
      });
      fade(ctx, wt(q.k, 3), () => {
        panel(ctx, 470, 56, 460, 414, { title: '3.26: 2 equations, 3 unknowns, Ax = 0', color: K.v });
        eq(ctx, 'x_{1} + 2x_{2} + 3x_{3} = 0', RX, 104, { size: 16, align: 'center' });
        eq(ctx, '4x_{1} + 5x_{2} + 6x_{3} = 0', RX, 132, { size: 16, align: 'center' });
        matrix(ctx, RX - 200, 170, [['1', '2', '3'], ['4', '5', '6']], { cw: 42, ch: 38, size: 16, color: () => K.T });
        matrix(ctx, RX - 60, 151, [['1'], ['-2'], ['1']], { cw: 42, ch: 38, size: 16, color: () => K.hi });
        tx(ctx, '=', RX + 14, 208, { size: 20, color: C.GREY_A });
        matrix(ctx, RX + 40, 170, [['0'], ['0']], { cw: 42, ch: 38, size: 16, color: () => K.s });
        eq(ctx, '1 - 4 + 3 = 0,   4 - 10 + 6 = 0', RX + 30, 292, { size: 15, align: 'center', base: C.GREY_B });
        eq(ctx, 'solutions of Ax = 0 = |null T| for T : F^{3} → F^{2}', RX, 336, { size: 15, align: 'center' });
        eq(ctx, 'n = 3 > 2 = m  ⟹  a nonzero solution exists', RX, 372, { size: 15, align: 'center', base: K.s });
        eq(ctx, 'here x = (1, -2, 1) and all its multiples', RX, 408, { size: 15, align: 'center', base: K.hi });
      });
      fade(ctx, wt(q.k, 4), () => {
        panel(ctx, 470, 56, 460, 414, { title: '3.28: 3 equations, 2 unknowns, Ax = c', color: K.v });
        matrix(ctx, RX - 190, 96, [['1', '0'], ['0', '1'], ['1', '1']], { cw: 42, ch: 36, size: 16, color: () => K.T });
        matrix(ctx, RX - 90, 114, [['x_{1}'], ['x_{2}']], { cw: 46, ch: 36, size: 16, color: () => K.v });
        tx(ctx, '=', RX - 10, 150, { size: 20, color: C.GREY_A });
        matrix(ctx, RX + 16, 96, [['0'], ['0'], ['1']], { cw: 42, ch: 36, size: 16, color: (r) => r === 2 ? K.bad : K.s });
        eq(ctx, 'x_{1} = 0,  x_{2} = 0,  but  x_{1} + x_{2} = |1|', RX, 238, { size: 16, align: 'center' });
        eq(ctx, '~range T~ = {(a, b, a + b)}: a plane in F^{3}', RX, 282, { size: 15, align: 'center' });
        eq(ctx, 'c = (0, 0, 1) is |not of that form|: no solution', RX, 316, { size: 15, align: 'center' });
        eq(ctx, 'solvable for every c  ⟺  T is surjective', RX, 364, { size: 15, align: 'center', base: K.s });
        eq(ctx, 'm = 3 > 2 = n  ⟹  range T ≠ F^{3} (3.24)', RX, 400, { size: 15, align: 'center', base: K.bad });
      });
    }, { k: 0 });
    const n = F.note(s, 'Hence null T ≠ {0}, so no linear map T : V → W is injective.');
    s.step('3.22: If dim V &gt; dim W, then dim null T = dim V − dim range T ≥ dim V − dim W &gt; 0', t => {
      F.say(t, n, 'Hence null T ≠ {0}, so no linear map T : V → W is injective.');
    });
    s.step('3.23 Zero-calculation payoff: T : F<sup>4</sup> → F<sup>3</sup> with √(7), π, 97 coefficients', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'Because dim F^{4} = 4 > 3 = dim F^{3}, T is guaranteed to be non-injective without any computation.');
    });
    s.step('3.24: If dim V &lt; dim W, then dim range T = dim V − dim null T ≤ dim V &lt; dim W', t => {
      t.to(L, { k: 2 }, { dur: 1.0 });
      F.say(t, n, 'Hence range T ≠ W, so no linear map T : V → W is surjective.');
    });
    s.step('3.25-3.26 Homogeneous m × n system (m equations, n variables): encode as T : F<sup>n</sup> → F<sup>m</sup>', t => {
      t.to(L, { k: 3 }, { dur: 1.0 });
      F.say(t, n, 'Solutions to Ax = 0 are literally null T; when n > m, 3.22 forces null T ≠ {0}, so nonzero solutions exist.');
    });
    s.step('3.27-3.28 Inhomogeneous m × n system Ax = c: solvable for all c ∈ F<sup>m</sup> iff T is surjective', t => {
      t.to(L, { k: 4 }, { dur: 1.0 });
      F.say(t, n, 'When m > n (more equations than unknowns), 3.24 proves range T ≠ F^{m} → some c gives no solution.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 3.29-3.40
  (function () {
    if (!document.getElementById('s-matrix-of-linear-map-331')) return;
    const s = new Scene('#s-matrix-of-linear-map-331');
    F.title(s, 'Section 3C (3.29-3.40): the matrix M(T), column k holds the coordinates of Tv_{k}');
    const MT = [['1', '3'], ['2', '5'], ['7', '9']];
    const gen = [['A_{1,1}', 'A_{1,2}'], ['A_{2,1}', 'A_{2,2}'], ['A_{3,1}', 'A_{3,2}']];
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: the shape rule, then Example 3.32
      fade(ctx, wt(q.k, 0), () => {
        const gx = 150, gy = 150, cw = 100, ch = 66;
        ['v_{1}', 'v_{2}'].forEach((b, c) => tx(ctx, b, gx + c * cw + cw / 2, gy - 22, { size: 17, color: K.v }));
        ['w_{1}', 'w_{2}', 'w_{3}'].forEach((b, r) => tx(ctx, b, gx - 30, gy + r * ch + ch / 2 + 1, { size: 17, color: K.w }));
        tx(ctx, 'basis of V across the top (n = 2 columns)', gx + cw, gy - 56, { size: 14, font: 'sans', color: K.v });
        tx(ctx, 'basis of W', gx - 84, gy + 1.5 * ch - 10, { size: 14, font: 'sans', color: K.w });
        tx(ctx, '(m = 3 rows)', gx - 84, gy + 1.5 * ch + 12, { size: 14, font: 'sans', color: K.w });
        const hc = q.num > 0.5 ? (q.col < 0.5 ? 0 : 1) : 0;
        band(ctx, gx + hc * cw + 4, gy + 2, cw - 8, 3 * ch - 4, q.num > 0.5 ? 1 : 0, K.hi, 0.14);
        band(ctx, gx + 4, gy + ch + 2, 2 * cw - 8, ch - 4, 1 - q.num, K.s, 0.12);
        fade(ctx, 1 - q.num, () => {
          matrix(ctx, gx, gy, gen, { cw, ch, size: 17, color: () => K.T });
          box(ctx, gx + 4, gy + ch + 4, cw - 8, ch - 8, K.hi);
          tx(ctx, 'row j = 2, column k = 1', gx + cw, gy + 3 * ch + 26, { size: 14.5, color: K.hi });
        });
        fade(ctx, q.num, () => matrix(ctx, gx, gy, MT, { cw, ch, size: 19, color: (r, c) => c === hc ? K.hi : K.T }));
        tx(ctx, 'M(T) is m-by-n = 3-by-2', gx + cw, gy + 3 * ch + 56, { size: 16, color: K.T });
        const RX = 690;
        fade(ctx, 1 - q.num, () => {
          panel(ctx, 470, 56, 460, 414, { title: 'Definition 3.31', color: K.T });
          eq(ctx, '&Tv_{k}& = $A_{1,k}$~w_{1}~ + $A_{2,k}$~w_{2}~ + $A_{3,k}$~w_{3}~', RX, 130, { size: 17, align: 'center' });
          tx(ctx, 'column k of M(T) lists these m scalars', RX, 172, { size: 14.5, font: 'sans', color: C.GREY_A });
          eq(ctx, 'A_{j,k}: row index j ∈ {1, .., m}', RX, 236, { size: 16, align: 'center', base: K.w });
          eq(ctx, 'column index k ∈ {1, .., n}', RX + 46, 266, { size: 16, align: 'center', base: K.v });
          eq(ctx, 'T : V → W with dim V = #n# and dim W = #m#', RX, 330, { size: 16, align: 'center' });
          eq(ctx, 'gives a #m#-by-#n# matrix in F^{m,n}', RX, 362, { size: 16, align: 'center' });
          tx(ctx, 'rows count the codomain, columns the domain', RX, 420, { size: 14.5, font: 'sans', color: K.hi });
        });
        fade(ctx, q.num, () => {
          panel(ctx, 470, 56, 460, 414, { title: 'Example 3.32 in the standard bases', color: K.T });
          eq(ctx, 'T(x, y) = (x + 3y, 2x + 5y, 7x + 9y)', RX, 106, { size: 16.5, align: 'center' });
          const one = (x0, lab, vals, on) => {
            tx(ctx, lab, x0 + 26, 150, { size: 15.5, color: on ? K.hi : K.v });
            vals.forEach((v, i) => vbox(ctx, x0, 172 + i * 46, v, on ? K.hi : K.w, { w: 52, h: 38, size: 16 }));
          };
          one(548, 'T(1, 0)', ['1', '2', '7'], hc === 0);
          one(758, 'T(0, 1)', ['3', '5', '9'], hc === 1);
          tx(ctx, '= column 1', 574, 336, { size: 15, color: hc === 0 ? K.hi : C.GREY_B });
          tx(ctx, '= column 2', 784, 336, { size: 15, color: hc === 1 ? K.hi : C.GREY_B });
          eq(ctx, 'Te_{1} = 1w_{1} + 2w_{2} + 7w_{3},  Te_{2} = 3w_{1} + 5w_{2} + 9w_{3}', RX, 392, { size: 15, align: 'center' });
          tx(ctx, 'read each output as a column, then stack the columns', RX, 432, { size: 14.5, font: 'sans', color: C.GREY_B });
        });
      });
      // ---- view 1: M(D) for D : P_3(R) -> P_2(R)
      fade(ctx, wt(q.k, 1), () => {
        const gx = 300, gy = 196, cw = 100, ch = 56;
        const top = ['1', 'x', 'x^{2}', 'x^{3}'], img = ['D1 = 0', 'Dx = 1', 'Dx^{2} = 2x', 'Dx^{3} = 3x^{2}'];
        top.forEach((b, c) => {
          tx(ctx, b, gx + c * cw + cw / 2, gy - 22, { size: 17, color: K.v });
          tx(ctx, img[c], gx + c * cw + cw / 2, gy - 62, { size: 15, color: K.p });
          vec(ctx, gx + c * cw + cw / 2, gy - 50, gx + c * cw + cw / 2, gy - 36, C.GREY_C, { width: 1.4, head: 6 });
        });
        ['1', 'x', 'x^{2}'].forEach((b, r) => tx(ctx, b, gx - 30, gy + r * ch + ch / 2 + 1, { size: 17, color: K.w }));
        const MD = [['0', '1', '0', '0'], ['0', '0', '2', '0'], ['0', '0', '0', '3']];
        matrix(ctx, gx, gy, MD, { cw, ch, size: 19, color: (r, c) => (c === r + 1 ? K.hi : C.GREY_C), bg: (r, c) => (c === r + 1 ? K.hi : null) });
        tx(ctx, 'domain P_{3}(R): basis 1, x, x^{2}, x^{3} (n = 4)', 480, 92, { size: 15, font: 'sans', color: K.v });
        tx(ctx, 'codomain P_{2}(R)', gx - 64, gy + ch + 18, { size: 15, font: 'sans', color: K.w, align: 'right' });
        tx(ctx, 'basis 1, x, x^{2} (m = 3)', gx - 64, gy + ch + 42, { size: 15, font: 'sans', color: K.w, align: 'right' });
        eq(ctx, 'M(D) is 3-by-4: the entries @1, 2, 3@ sit just above the diagonal', 480, 440, { size: 16, align: 'center' });
        eq(ctx, 'column 3: Dx^{2} = 2x = 0 · 1 + @2@ · x + 0 · x^{2}', 480, 404, { size: 15, align: 'center', base: C.GREY_B });
      });
      // ---- view 2: M(S + T) = M(S) + M(T), M(λT) = λM(T)
      fade(ctx, wt(q.k, 2), () => {
        const o = { cw: 44, ch: 40, size: 17 }, y = 150;
        const MS = [['2', '0'], ['1', '1'], ['0', '4']], SUM = [['3', '3'], ['3', '6'], ['7', '13']], TW = [['2', '6'], ['4', '10'], ['14', '18']];
        tx(ctx, 'M(S)', 155, y - 24, { size: 16, color: K.T }); matrix(ctx, 111, y, MS, Object.assign({ color: () => K.T }, o));
        tx(ctx, '+', 230, y + 60, { size: 22, color: C.GREY_A });
        tx(ctx, 'M(T)', 305, y - 24, { size: 16, color: K.T }); matrix(ctx, 261, y, MT, Object.assign({ color: () => K.T }, o));
        tx(ctx, '=', 380, y + 60, { size: 22, color: C.GREY_A });
        tx(ctx, 'M(S + T)', 455, y - 24, { size: 16, color: K.hi }); matrix(ctx, 411, y, SUM, Object.assign({ color: () => K.hi }, o));
        tx(ctx, '2 · M(T)', 680, y - 24, { size: 16, color: K.s }); matrix(ctx, 636, y, TW, Object.assign({ color: () => K.s }, o));
        tx(ctx, '= M(2T)', 790, y + 60, { size: 17, color: K.s, align: 'left' });
        eq(ctx, 'add entry by entry: (A + C)_{j,k} = A_{j,k} + C_{j,k},  scale every entry: (λA)_{j,k} = λA_{j,k}', 480, 330, { size: 15, align: 'center' });
        eq(ctx, 'S(x, y) = (2x, x + y, 4y)  and  (S + T)(x, y) = (3x + 3y, 3x + 6y, 7x + 13y)', 480, 370, { size: 15, align: 'center', base: C.GREY_B });
        tx(ctx, 'the same bases of V and W must be used for S, T, S + T and 2T', 480, 426, { size: 15, font: 'sans', color: K.hi });
      });
      // ---- view 3: the matrix units E^(j,k) form a basis of F^(3,2)
      fade(ctx, wt(q.k, 3), () => {
        const o = { cw: 30, ch: 28, size: 15 };
        let i = 0;
        for (let j = 0; j < 3; j++) for (let kk = 0; kk < 2; kk++) {
          const x = 110 + (i % 6) * 136, y = 132;
          const cells = [0, 1, 2].map(r => [0, 1].map(c => (r === j && c === kk ? '1' : '0')));
          tx(ctx, `E^{(${j + 1},${kk + 1})}`, x + 30, y - 26, { size: 16, color: K.s });
          matrix(ctx, x, y, cells, Object.assign({ color: (r, c) => (r === j && c === kk ? K.hi : C.GREY_C) }, o));
          i++;
        }
        tx(ctx, 'one matrix unit for each position (j, k): 3 · 2 = 6 of them', 480, 246, { size: 15.5, font: 'sans', color: K.s });
        matrix(ctx, 96, 272, MT, { cw: 34, ch: 28, size: 16, color: () => K.T });
        eq(ctx, '= #1#E^{(1,1)} + #3#E^{(1,2)} + #2#E^{(2,1)} + #5#E^{(2,2)} + #7#E^{(3,1)} + #9#E^{(3,2)}', 180, 314, { size: 16, align: 'left' });
        tx(ctx, 'every matrix is such a combination, and only one combination gives the zero matrix', 480, 392, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, 'so the E^{(j,k)} form a basis and dim F^{m,n} = #mn#;  here dim F^{3,2} = #6#', 480, 436, { size: 16, align: 'center' });
      });
    }, { k: 0, num: 0, col: 0 });
    const n = F.note(s, 'Watch shape order: T : V (dim n) → W (dim m) produces an m-by-n matrix (rows index the basis of W).');
    s.step('3.29-3.31: A<sub>j,k</sub> is 1-based (row j in 1, …, m, column k in 1, …, n); dim V = n, dim W = m ⇒ M(T) is m-by-n', t => {
      F.say(t, n, 'Watch shape order: T : V (dim n) → W (dim m) produces an m-by-n matrix (rows index the basis of W).');
    });
    s.step('3.31 Mnemonic: column k of M(T) lists the scalars needed to expand T(v<sub>k</sub>) in w<sub>1</sub>, …, w<sub>m</sub>', t => {
      t.to(L, { num: 1 }, { dur: 0.9 }); t.then(0.4);
      t.to(L, { col: 1 }, { dur: 0.4 });
      F.say(t, n, 'Ex 3.32: T(x,y)=(x+3y, 2x+5y, 7x+9y) maps e_{1}→(1,2,7) [col 1] and e_{2}→(3,5,9) [col 2].');
    });
    s.step('3.33 Polynomial differentiation D : P<sub>3</sub>(R) → P<sub>2</sub>(R) in standard bases (1,x,x<sup>2</sup>,x<sup>3</sup>) & (1,x,x<sup>2</sup>)', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'D(1)=0 [col 1 = 0], D(x)=1 [col 2 = e_{1}], D(x^{2})=2x [col 3 = 2e_{2}], D(x^{3})=3x^{2} [col 4 = 3e_{3}].');
    });
    s.step('3.34-3.38: Entrywise matrix + and scalar · make M(S+T) = M(S)+M(T) and M(λ T) = λ M(T)', t => {
      t.to(L, { k: 2 }, { dur: 1.0 });
      F.say(t, n, 'Provided the exact same bases of V and W are kept fixed across S, T, S+T, and λ T.');
    });
    s.step('3.39-3.40: Standard matrix units E<sup>(j,k)</sup> (1 in row j, col k, 0 elsewhere) form a basis of F<sup>m,n</sup>', t => {
      t.to(L, { k: 3 }, { dur: 1.0 });
      F.say(t, n, 'There are m · n such matrix units, proving dim F^{m,n} = mn.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 3.41-3.51
  (function () {
    if (!document.getElementById('s-matrix-product-four-views-343-351')) return;
    const s = new Scene('#s-matrix-product-four-views-343-351');
    F.title(s, 'Section 3C (3.41-3.51): M(ST) = M(S)M(T) forces row-times-column, and four ways to read AB');
    const A = [['1', '2'], ['3', '4'], ['5', '6']], B = [['6', '5', '4', '3'], ['2', '1', '0', '-1']];
    const AB = [['10', '7', '4', '1'], ['26', '19', '12', '5'], ['42', '31', '20', '9']];
    const cw = 46, ch = 34, ax = 210, bx = 336, px = 576, my = 96, by = my + ch / 2;
    // cell rectangles of the three matrices on the top row
    const cA = (r, c) => [ax + c * cw, my + r * ch], cB = (r, c) => [bx + c * cw, by + r * ch], cP = (r, c) => [px + c * cw, my + r * ch];
    const hl = (ctx, f, cells, a, col = K.hi) => cells.forEach(([r, c]) => { const [x, y] = f(r, c); band(ctx, x + 2, y + 2, cw - 4, ch - 4, a, col, 0.3); });
    const rowOf = (r, n) => Array.from({ length: n }, (_, c) => [r, c]), colOf = (c, m) => Array.from({ length: m }, (_, r) => [r, c]);
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: paths u_k -> v_r -> w_j weighted by B_{r,k} then A_{j,r}
      fade(ctx, wt(q.k, 0), () => {
        const X = [150, 470, 790], yu = [120, 190, 260, 330], yv = [175, 285], yw = [140, 230, 320];
        tx(ctx, 'U: u_{1}, .., u_{4}', X[0], 80, { size: 15, color: K.v });
        tx(ctx, 'V: v_{1}, v_{2}', X[1], 80, { size: 15, color: K.v });
        tx(ctx, 'W: w_{1}, w_{2}, w_{3}', X[2], 80, { size: 15, color: K.w });
        const on = (k, r) => k === 0, on2 = j => j === 1;
        for (let k = 0; k < 4; k++) for (let r = 0; r < 2; r++)
          seg(ctx, X[0] + 10, yu[k], X[1] - 10, yv[r], on(k, r) ? K.T : C.GREY_D, { width: on(k, r) ? 2.6 : 1.2 });
        for (let r = 0; r < 2; r++) for (let j = 0; j < 3; j++)
          seg(ctx, X[1] + 10, yv[r], X[2] - 10, yw[j], on2(j) ? K.T : C.GREY_D, { width: on2(j) ? 2.6 : 1.2 });
        yu.forEach((y, k) => { dot(ctx, X[0], y, K.v, 7); tx(ctx, `u_{${k + 1}}`, X[0] - 16, y + 1, { size: 15, color: k === 0 ? K.hi : K.v, align: 'right' }); });
        yv.forEach((y, r) => { dot(ctx, X[1], y, K.v, 7); tx(ctx, `v_{${r + 1}}`, X[1], y + 24, { size: 15, color: K.v }); });
        yw.forEach((y, j) => { dot(ctx, X[2], y, K.w, 7); tx(ctx, `w_{${j + 1}}`, X[2] + 16, y + 1, { size: 15, color: j === 1 ? K.hi : K.w, align: 'left' }); });
        // the weights on the highlighted paths
        tx(ctx, 'B_{1,1} = 6', 310, 126, { size: 14.5, color: K.T });
        tx(ctx, 'B_{2,1} = 2', 205, 170, { size: 14.5, color: K.T });
        tx(ctx, 'A_{2,1} = 3', 640, 180, { size: 14.5, color: K.T });
        tx(ctx, 'A_{2,2} = 4', 650, 280, { size: 14.5, color: K.T });
        tx(ctx, 'T', X[0] + 160, 330, { size: 18, color: K.T }); tx(ctx, 'S', X[1] + 160, 330, { size: 18, color: K.T });
        eq(ctx, '(ST)u_{1} = S(6v_{1} + 2v_{2}) = 6Sv_{1} + 2Sv_{2}', 480, 384, { size: 16, align: 'center', base: C.GREY_A });
        eq(ctx, 'coefficient of w_{2}: #6#·#3# + #2#·#4# = @26@ = B_{1,1}A_{2,1} + B_{2,1}A_{2,2} = Σ_{r} A_{2,r}B_{r,1}', 480, 420, { size: 16, align: 'center' });
        tx(ctx, 'sum over every path from u_{1} to w_{2}: one term per middle vector v_{r}', 480, 456, { size: 14.5, font: 'sans', color: C.GREY_B });
      });
      // ---- views 1-4: the product A B = AB on the top row
      fade(ctx, clamp(q.k), () => {
        tx(ctx, 'A = M(S)', ax + cw, my - 18, { size: 15, color: K.T });
        tx(ctx, 'B = M(T)', bx + 2 * cw, by - 18, { size: 15, color: K.T });
        tx(ctx, 'AB = M(ST)', px + 2 * cw, my - 18, { size: 15, color: K.hi });
        // highlights per view
        fade(ctx, wt(q.k, 1), () => { hl(ctx, cA, rowOf(1, 2), 1); hl(ctx, cB, colOf(0, 2), 1); hl(ctx, cP, [[1, 0]], 1); });
        fade(ctx, wt(q.k, 2), () => { hl(ctx, cA, rowOf(1, 2), 0.6, K.s); hl(ctx, cB, colOf(0, 2), 1); hl(ctx, cP, colOf(0, 3), 1); });
        fade(ctx, wt(q.k, 3), () => { hl(ctx, cA, colOf(0, 3), 1, K.v); hl(ctx, cA, colOf(1, 3), 1, K.w); hl(ctx, cB, colOf(1, 2), 1); hl(ctx, cP, colOf(1, 3), 1); });
        fade(ctx, wt(q.k, 4), () => { hl(ctx, cB, rowOf(0, 4), 1, K.v); hl(ctx, cB, rowOf(1, 4), 1, K.w); hl(ctx, cA, rowOf(1, 2), 1); hl(ctx, cP, rowOf(1, 4), 1); });
        matrix(ctx, ax, my, A, { cw, ch, size: 16, color: () => K.T });
        matrix(ctx, bx, by, B, { cw, ch, size: 16, color: () => K.T });
        tx(ctx, '=', px - 24, my + 1.5 * ch, { size: 22, color: C.GREY_A });
        matrix(ctx, px, my, AB, { cw, ch, size: 16, color: () => K.hi });
        tx(ctx, '3 × 2', ax + cw, my + 3 * ch + 20, { size: 15, color: C.GREY_B });
        tx(ctx, '2 × 4', bx + 2 * cw, my + 3 * ch + 20, { size: 15, color: C.GREY_B });
        tx(ctx, '3 × 4', px + 2 * cw, my + 3 * ch + 20, { size: 15, color: C.GREY_B });
      });
      const Y = 270;
      fade(ctx, wt(q.k, 1), () => {
        eq(ctx, '(m × #n#) times (#n# × p) gives m × p: inner sizes #2# = #2# must agree (dim V)', 480, Y, { size: 15.5, align: 'center' });
        eq(ctx, 'row 2 of A = (3, 4),   column 1 of B = (6, 2)', 480, Y + 50, { size: 16, align: 'center', base: K.T });
        eq(ctx, '(AB)_{2,1} = 3 · 6 + 4 · 2 = 18 + 8 = @26@', 480, Y + 96, { size: 18, align: 'center' });
        tx(ctx, 'the same 26 as the path count: 6 · 3 + 2 · 4', 480, Y + 142, { size: 14.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(q.k, 2), () => {
        eq(ctx, 'entry view:  (AB)_{j,k} = A_{j,·} B_{·,k}   (1-by-n times n-by-1)', 480, Y, { size: 16, align: 'center' });
        eq(ctx, 'column view:  (AB)_{·,k} = A B_{·,k}', 480, Y + 40, { size: 16, align: 'center' });
        matrix(ctx, 270, Y + 70, A, { cw: 40, ch: 30, size: 15, color: () => K.T });
        matrix(ctx, 370, Y + 85, [['6'], ['2']], { cw: 40, ch: 30, size: 15, color: () => K.hi });
        tx(ctx, '=', 440, Y + 116, { size: 20, color: C.GREY_A });
        matrix(ctx, 466, Y + 70, [['1·6 + 2·2'], ['3·6 + 4·2'], ['5·6 + 6·2']], { cw: 110, ch: 30, size: 15, color: () => C.GREY_A });
        tx(ctx, '=', 602, Y + 116, { size: 20, color: C.GREY_A });
        matrix(ctx, 628, Y + 70, [['10'], ['26'], ['42']], { cw: 46, ch: 30, size: 15, color: () => K.hi });
        tx(ctx, 'column 1 of AB', 651, Y + 182, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, wt(q.k, 3), () => {
        eq(ctx, 'Example 3.49:  A times the column (5, 1) is a combination of the columns of A', 480, Y, { size: 15.5, align: 'center' });
        const yy = Y + 40;
        tx(ctx, '5 ·', 230, yy + 46, { size: 18, color: K.s });
        matrix(ctx, 256, yy, [['1'], ['3'], ['5']], { cw: 40, ch: 31, size: 16, color: () => K.v });
        tx(ctx, '+  1 ·', 336, yy + 46, { size: 18, color: K.s });
        matrix(ctx, 372, yy, [['2'], ['4'], ['6']], { cw: 40, ch: 31, size: 16, color: () => K.w });
        tx(ctx, '=', 440, yy + 46, { size: 20, color: C.GREY_A });
        matrix(ctx, 466, yy, [['5 + 2'], ['15 + 4'], ['25 + 6']], { cw: 80, ch: 31, size: 16, color: () => C.GREY_A });
        tx(ctx, '=', 572, yy + 46, { size: 20, color: C.GREY_A });
        matrix(ctx, 598, yy, [['7'], ['19'], ['31']], { cw: 46, ch: 31, size: 16, color: () => K.hi });
        eq(ctx, 'Ab = b_{1}A_{·,1} + .. + b_{n}A_{·,n}: here it is column 2 of AB, since column 2 of B is (5, 1)', 480, Y + 168, { size: 14.5, align: 'center', base: C.GREY_B });
      });
      fade(ctx, wt(q.k, 4), () => {
        eq(ctx, 'columns of AB are combinations of the @columns of A@ (weights from B)', 480, Y, { size: 15.5, align: 'center' });
        eq(ctx, 'column 2 of AB = 5 · (1, 3, 5) + 1 · (2, 4, 6) = (7, 19, 31)', 480, Y + 32, { size: 15.5, align: 'center', base: K.T });
        eq(ctx, 'rows of AB are combinations of the @rows of B@ (weights from A)', 480, Y + 78, { size: 15.5, align: 'center' });
        eq(ctx, 'row 2 of AB = 3 · (6, 5, 4, 3) + 4 · (2, 1, 0, -1) = (26, 19, 12, 5)', 480, Y + 110, { size: 15.5, align: 'center', base: K.T });
        eq(ctx, 'for any C and R:  columns of CR ⊆ span(columns of C),  rows of CR ⊆ span(rows of R)', 480, Y + 160, { size: 15.5, align: 'center', base: K.hi });
      });
    }, { k: 0 });
    const n = F.note(s, 'Because pushing u_{k} → T u_{k} = Σ_{r} B_{r,k} v_{r} → S(T u_{k}) produces Σ_{j} (Σ_{r} A_{j,r} B_{r,k}) w_{j}.');
    s.step('3.41-3.43: Why is matrix multiplication row-by-column instead of entrywise?', t => {
      F.say(t, n, 'Because pushing u_{k} → T u_{k} = Σ_{r} B_{r,k} v_{r} → S(T u_{k}) produces Σ_{j} (Σ_{r} A_{j,r} B_{r,k}) w_{j}.');
    });
    s.step('3.42 Compatibility check: (m × n) times (n × p) → (m × p) (inner dimension n = dim V must match)', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'Ex 3.42: row 2 (3, 4) times col 1 (6, 2)^{t} gives (AB)_{2,1} = 3·6 + 4·2 = 26.');
    });
    s.step('3.44-3.48 Slice views: A<sub>j,.</sub> is 1-by-n row j; B<sub>.,k</sub> is n-by-1 col k', t => {
      t.to(L, { k: 2 }, { dur: 1.0 });
      F.say(t, n, '(AB)_{j,k} = A_{j,.} B_{.,k} (entry view) and (AB)_{.,k} = A B_{.,k} (A times column k of B).');
    });
    s.step('3.49-3.50 Column-combination view: for n-by-1 vector b, A b = b<sub>1</sub> A<sub>.,1</sub> + ⋯ + b<sub>n</sub> A<sub>.,n</sub>', t => {
      t.to(L, { k: 3 }, { dur: 1.0 });
      F.say(t, n, 'Ex 3.49: [[1,2],[3,4],[5,6]] * [5, 1]^{t} = 5*[1,3,5]^{t} + 1*[2,4,6]^{t} = [7, 19, 31]^{t}.');
    });
    s.step('3.51 Dual CR synthesis (combining 3.48/3.50 with row versions 3C.8/3C.9)', t => {
      t.to(L, { k: 4 }, { dur: 1.0 });
      F.say(t, n, 'Every column of CR lies in span(columns of C); every row of CR lies in span(rows of R).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: 3.52-3.58
  (function () {
    if (!document.getElementById('s-cr-factorization-equal-rank-356-357')) return;
    const s = new Scene('#s-cr-factorization-equal-rank-356-357');
    F.title(s, 'Section 3C (3.52-3.58): the factorization A = CR proves column rank = row rank');
    const A = [['4', '7', '1', '8'], ['3', '5', '2', '9']], Cm = [['4', '7'], ['3', '5']];
    const R = [['1', '0', '9', '23'], ['0', '1', '-5', '-12']], At = [['4', '3'], ['7', '5'], ['1', '2'], ['8', '9']];
    const cols = [[4, 3], [7, 5], [1, 2], [8, 9]];
    const P = plane({ x: 50, y: 92, w: 390, h: 320, xr: [-1, 9.5], yr: [-1, 9.8], xlab: 'x_{1}', ylab: 'x_{2}', ticks: { x: [2, 4, 6, 8], y: [2, 4, 6, 8] } });
    const cw = 50, ch = 38, ax = 170, cx = 450, rx = 580, my = 84;
    const cA = (r, c) => [ax + c * cw, my + r * ch], cC = (r, c) => [cx + c * cw, my + r * ch], cR = (r, c) => [rx + c * cw, my + r * ch];
    const hl = (ctx, f, cells, a, col = K.hi) => cells.forEach(([r, c]) => { const [x, y] = f(r, c); band(ctx, x + 2, y + 2, cw - 4, ch - 4, a, col, 0.3); });
    const L = F.layer(s, (ctx, q) => {
      // ---- view 0: column rank and row rank of the 2-by-4 matrix of Example 3.53
      fade(ctx, wt(q.k, 0), () => {
        panel(ctx, 30, 56, 430, 414, { title: 'columns of A in F^{2,1}: column rank 2', color: K.v });
        P.draw(ctx);
        const lab = ['(4, 3)', '(7, 5)', '(1, 2)', '(8, 9)'];
        const off = [[8, 16, 'left'], [10, 8, 'left'], [0, -14, 'center'], [10, 8, 'left']];
        cols.forEach((v, i) => { pv(ctx, P, v, i < 2 ? K.v : K.w, { width: 2.8 }); tx(ctx, lab[i], P.X(v[0]) + off[i][0], P.Y(v[1]) + off[i][1], { size: 14, color: i < 2 ? K.v : K.w, align: off[i][2] }); });
        tx(ctx, 'the four columns; (4, 3) and (7, 5) already span F^{2,1}', 245, 446, { size: 13.5, font: 'sans', color: C.GREY_A });
        panel(ctx, 490, 56, 440, 414, { title: 'rows of A in F^{1,4}: row rank 2', color: K.w });
        matrix(ctx, 610, 108, A, { cw, ch, size: 17, color: () => K.T });
        tx(ctx, 'A =', 596, 146, { size: 17, color: K.T, align: 'right' });
        tx(ctx, 'row 1', 560, 254, { size: 14.5, color: K.w, align: 'right' });
        slots(ctx, 576, 236, ['4', '7', '1', '8'], { cw: 52, ch: 36, color: K.w, textColor: K.w });
        tx(ctx, 'row 2', 560, 304, { size: 14.5, color: K.w, align: 'right' });
        slots(ctx, 576, 286, ['3', '5', '2', '9'], { cw: 52, ch: 36, color: K.w, textColor: K.w });
        tx(ctx, 'neither row is a multiple of the other', 710, 362, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '(4/3 ≠ 7/5), so they are independent', 710, 386, { size: 14.5, font: 'sans', color: C.GREY_A });
        eq(ctx, 'column rank #2# = row rank #2#, though they live in different spaces', 710, 432, { size: 14.5, align: 'center', base: K.hi });
      });
      // ---- views 1-4: A = CR on the top row
      fade(ctx, clamp(q.k), () => {
        fade(ctx, wt(q.k, 1), () => { hl(ctx, cA, [[0, 0], [1, 0], [0, 1], [1, 1]], 1, K.v); hl(ctx, cC, [[0, 0], [1, 0], [0, 1], [1, 1]], 1, K.v); });
        fade(ctx, wt(q.k, 2), () => { hl(ctx, cR, [[0, 2], [1, 2]], 1); hl(ctx, cA, [[0, 2], [1, 2]], 1); hl(ctx, cC, [[0, 0], [1, 0], [0, 1], [1, 1]], 0.7, K.v); });
        fade(ctx, wt(q.k, 3), () => { hl(ctx, cR, [[0, 0], [0, 1], [0, 2], [0, 3]], 1, K.v); hl(ctx, cR, [[1, 0], [1, 1], [1, 2], [1, 3]], 1, K.w); hl(ctx, cA, [[0, 0], [0, 1], [0, 2], [0, 3]], 1); hl(ctx, cC, [[0, 0], [0, 1]], 1, K.s); });
        tx(ctx, 'A (2 × 4)', ax + 2 * cw, my - 16, { size: 15, color: K.T });
        tx(ctx, 'C (2 × 2)', cx + cw, my - 16, { size: 15, color: K.v });
        tx(ctx, 'R (2 × 4)', rx + 2 * cw, my - 16, { size: 15, color: K.s });
        matrix(ctx, ax, my, A, { cw, ch, size: 17, color: () => K.T });
        tx(ctx, '=', cx - 24, my + ch, { size: 22, color: C.GREY_A });
        matrix(ctx, cx, my, Cm, { cw, ch, size: 17, color: () => K.v });
        matrix(ctx, rx, my, R, { cw, ch, size: 17, color: () => K.s });
        fade(ctx, wt(q.k, 1), () => {
          cross(ctx, ax + 2.5 * cw, my + 2 * ch + 18, 8); cross(ctx, ax + 3.5 * cw, my + 2 * ch + 18, 8);
          tx(ctx, 'keep', ax + cw, my + 2 * ch + 18, { size: 14.5, font: 'sans', color: K.v });
        });
      });
      const Y = 214;
      fade(ctx, wt(q.k, 1), () => {
        eq(ctx, 'go through the columns: keep a column unless it is in the span of the kept ones (2.30)', 480, Y, { size: 15, align: 'center' });
        eq(ctx, 'A_{·,3} = (1, 2) = #9#(4, 3) #- 5#(7, 5)      A_{·,4} = (8, 9) = #23#(4, 3) #- 12#(7, 5)', 480, Y + 44, { size: 15.5, align: 'center', base: K.w });
        eq(ctx, 'C = the c = 2 kept columns;  column k of R = the weights that rebuild A_{·,k}', 480, Y + 88, { size: 15.5, align: 'center', base: K.v });
        tx(ctx, 'column 1 of R is (1, 0), column 2 is (0, 1), column 3 is (9, -5), column 4 is (23, -12)', 480, Y + 130, { size: 14.5, font: 'sans', color: K.s });
        tx(ctx, 'c = column rank of A, so C is m-by-c and R is c-by-n', 480, Y + 170, { size: 14.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(q.k, 2), () => {
        eq(ctx, 'column 3 of CR = C · (column 3 of R), by 3.51(a)', 480, Y, { size: 16, align: 'center' });
        const yy = Y + 36;
        tx(ctx, '9 ·', 278, yy + 38, { size: 18, color: K.s });
        matrix(ctx, 302, yy, [['4'], ['3']], { cw: 40, ch: 38, size: 17, color: () => K.v });
        tx(ctx, '- 5 ·', 382, yy + 38, { size: 18, color: K.s });
        matrix(ctx, 418, yy, [['7'], ['5']], { cw: 40, ch: 38, size: 17, color: () => K.v });
        tx(ctx, '=', 484, yy + 38, { size: 20, color: C.GREY_A });
        matrix(ctx, 508, yy, [['36 - 35'], ['27 - 25']], { cw: 90, ch: 38, size: 17, color: () => C.GREY_A });
        tx(ctx, '=', 624, yy + 38, { size: 20, color: C.GREY_A });
        matrix(ctx, 648, yy, [['1'], ['2']], { cw: 40, ch: 38, size: 17, color: () => K.hi });
        tx(ctx, '= column 3 of A', 700, yy + 38, { size: 15, color: K.hi, align: 'left' });
        tx(ctx, 'every column of CR rebuilds the matching column of A, so CR = A', 480, Y + 150, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, 'A factors through inner dimension c = column rank 2, never less', 480, Y + 180, { size: 14.5, font: 'sans', color: C.GREY_B });
      });
      fade(ctx, wt(q.k, 3), () => {
        eq(ctx, 'by 3.51(b), each row of A = CR is a combination of the rows of R, with weights from C', 480, Y, { size: 15, align: 'center' });
        eq(ctx, 'row 1 of A = #4#(1, 0, 9, 23) + #7#(0, 1, -5, -12) = (4, 7, 36 - 35, 92 - 84) = @(4, 7, 1, 8)@', 480, Y + 46, { size: 15, align: 'center' });
        eq(ctx, 'row 2 of A = #3#(1, 0, 9, 23) + #5#(0, 1, -5, -12) = (3, 5, 27 - 25, 69 - 60) = (3, 5, 2, 9)', 480, Y + 82, { size: 15, align: 'center' });
        eq(ctx, 'span(rows of A) ⊆ span(rows of R), and R has only c = 2 rows', 480, Y + 132, { size: 15.5, align: 'center', base: K.w });
        eq(ctx, 'row rank(A) ≤ c = column rank(A)', 480, Y + 172, { size: 17, align: 'center', base: K.hi });
      });
      fade(ctx, wt(q.k, 4), () => {
        eq(ctx, 'A^{t} swaps rows and columns: (A^{t})_{k,j} = A_{j,k}', 480, Y, { size: 16, align: 'center' });
        tx(ctx, 'A^{t} =', 300, Y + 96, { size: 17, color: K.T, align: 'right' });
        matrix(ctx, 312, Y + 24, At, { cw: 44, ch: 36, size: 16, color: () => K.T });
        eq(ctx, 'columns of A^{t} = rows of A', 560, Y + 60, { size: 15, align: 'center', base: K.w });
        eq(ctx, 'rows of A^{t} = columns of A', 560, Y + 92, { size: 15, align: 'center', base: K.v });
        eq(ctx, 'Half 1 applied to A^{t}: row rank(A^{t}) ≤ col rank(A^{t})', 560, Y + 132, { size: 15, align: 'center' });
        eq(ctx, 'col rank(A) = row rank(A^{t}) ≤ col rank(A^{t}) = row rank(A)', 480, Y + 196, { size: 16.5, align: 'center', base: K.hi });
        eq(ctx, 'with Half 1: column rank = row rank = rank A (here #2#)', 480, Y + 232, { size: 15.5, align: 'center', base: K.s });
      });
    }, { k: 0 });
    const n = F.note(s, 'Ex 3.53: 2x4 matrix [[4,7,1,8],[3,5,2,9]] has col rank 2 (in F^{2,1}) and row rank 2 (in F^{1,4}).');
    s.step('3.52-3.53: col rank(A) = dim span(cols in F<sup>m,1</sup>); row rank(A) = dim span(rows in F<sup>1,n</sup>)', t => {
      F.say(t, n, 'Ex 3.53: 2x4 matrix [[4,7,1,8],[3,5,2,9]] has col rank 2 (in F^{2,1}) and row rank 2 (in F^{1,4}).');
    });
    s.step('3.56 Constructing A = CR (when col rank c ≥ 1): reduce A<sub>.,1</sub>, …, A<sub>.,n</sub> to a length-c basis of the column span (2.30)', t => {
      t.to(L, { k: 1 }, { dur: 1.0 });
      F.say(t, n, 'Pack those c basis columns into m-by-c matrix C; put expansion coeffs of column k into column k of R.');
    });
    s.step('3.56 Verification: by 3.51(a), col k of CR combines cols of C with weights R<sub>.,k</sub>, which reproduces A<sub>.,k</sub>', t => {
      t.to(L, { k: 2 }, { dur: 1.0 });
      F.say(t, n, 'Minimal-inner-dimension factorization: an m-by-n A factors through inner dimension c = col rank(A).');
    });
    s.step('3.57 Half 1: by 3.51(b), every row of A = CR is a linear combination of the c rows of R', t => {
      t.to(L, { k: 3 }, { dur: 1.0 });
      F.say(t, n, 'Therefore span(rows of A) ≤ span(rows of R), so row rank(A) ≤ c = column rank(A).');
    });
    s.step('3.57 Half 2: apply Half 1 to transpose A<sup>t</sup> ((A<sup>t</sup>)<sub>k,j</sub> = A<sub>j,k</sub>, swapping rows and columns)', t => {
      t.to(L, { k: 4 }, { dur: 1.0 });
      F.say(t, n, 'col rank(A) = row rank(A^{t}) ≤ col rank(A^{t}) = row rank(A) → column rank equals row rank.');
    });
    s.done();
  })();
})();
