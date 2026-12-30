/* Axler, Linear Algebra Done Right 4e, ch05x5 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, blob, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // Run fn clipped to the box (x, y, w, h).
  function clipBox(ctx, x, y, w, h, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); fn(); ctx.restore();
  }
  // The graph of f on [a, b] in plane P, clipped to P's box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    clipBox(ctx, P.x, P.y, P.w, P.h, () => {
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.6; ctx.setLineDash(o.dash || []);
      ctx.beginPath();
      const n = 240;
      for (let i = 0; i <= n; i++) {
        const x = a + (b - a) * i / n, y = clamp(f(x), -50, 50);
        if (i === 0) ctx.moveTo(P.X(x), P.Y(y)); else ctx.lineTo(P.X(x), P.Y(y));
      }
      ctx.stroke(); ctx.restore();
    });
  }
  // A ring around a point.
  function ring(ctx, x, y, r, color, w = 2.2) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  // A number line from x0 to x1 at height y for the values r0..r1; returns the value-to-x map.
  function numline(ctx, x0, x1, y, r0, r1, o = {}) {
    const X = v => x0 + (v - r0) / (r1 - r0) * (x1 - x0);
    seg(ctx, x0, y, x1, y, o.color || C.GREY_C, { width: 1.6 });
    for (let v = Math.ceil(r0); v <= r1; v++) {
      seg(ctx, X(v), y - 4, X(v), y + 4, o.color || C.GREY_C, { width: 1.3 });
      if (o.labels !== false) tx(ctx, String(v), X(v), y + 16, { size: 13, font: 'sans', color: C.GREY_C });
    }
    return X;
  }
  // A small rounded box around a centred label.
  function nodebox(ctx, cx, cy, w, h, str, color, o = {}) {
    panel(ctx, cx - w / 2, cy - h / 2, w, h, { color, fill: color, fillAlpha: o.fillAlpha ?? 0.12, radius: 7, width: o.width ?? 1.6 });
    tx(ctx, str, cx, cy + 1, { size: o.size ?? 14.5, color: o.text || C.WHITE });
  }
  // Oblique projection of (x, y, z) for the 3D sketches: x to the right, y into the page, z up.
  const proj = (o, x, y, z) => [o.cx + o.s * (x + 0.5 * y), o.cy - o.s * (0.55 * y + z)];

  // ---------------------------------------------------------------- Scene 1: 5B.16-5B.19
  (function () {
    if (!document.getElementById('s-5b16-5b19-companion-shift-dim-subalg')) return;
    const s = new Scene('#s-5b16-5b19-companion-shift-dim-subalg');
    F.title(s, 'Exercises 5B.16-5B.19: the companion matrix, the shifts T - λI and λT, and dim {q(T)}');
    // 5B.17-5B.18 example: p(z) = (z + 1)(z - 1)(z - 2) = z^3 - 2z^2 - z + 2, lambda = 2
    const pz = x => (x + 1) * (x - 1) * (x - 2);
    const PP = plane({ x: 446, y: 86, w: 478, h: 180, xr: [-4.5, 5.3], yr: [-2.2, 2.6], equal: false, grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the companion matrix for n = 4
      fade(ctx, 0.55 + 0.45 * p.eL, () => {
        panel(ctx, 20, 50, 392, 422, { title: '5B.16  companion matrix of a monic p, n = 4', color: K.T });
        tx(ctx, 'p(z) = a_{0} + a_{1}z + a_{2}z^{2} + a_{3}z^{3} + z^{4}', 216, 90, { size: 15, color: K.p });
        const mx = 132, my = 132, cw = 52, ch = 30;
        for (let c = 0; c < 4; c++) tx(ctx, 'Te_{' + (c + 1) + '}', mx + c * cw + cw / 2, my - 14, { size: 14, color: c === 3 ? K.p : K.w });
        tx(ctx, 'M(T) =', mx - 10, my + 61, { size: 15, color: K.T, align: 'right' });
        const cells = [0, 1, 2, 3].map(r => [0, 1, 2].map(c => (r === c + 1 ? '1' : '0')).concat(['-a_{' + r + '}']));
        matrix(ctx, mx, my, cells, {
          cw, ch, size: 15.5,
          color: (r, c) => (c === 3 ? K.p : (r === c + 1 ? C.WHITE : C.GREY_C)),
          bg: (r, c) => (c === 3 ? K.p : (r === c + 1 ? K.v : null))
        });
        for (let r = 0; r < 4; r++) tx(ctx, 'e_{' + (r + 1) + '}', mx + 4 * cw + 12, my + r * ch + ch / 2 + 1, { size: 14, color: K.v, align: 'left' });
        fade(ctx, p.c1 * (1 - p.ext), () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
          ctx.strokeRect(mx + 3 * cw + 2, my - 3, cw - 4, 4 * ch + 6); ctx.restore();
        });
        // the chain e_1 -> e_2 -> e_3 -> e_4 -> T^4 e_1
        const cy = 292, xs = [58, 132, 206, 280];
        xs.forEach((x, k) => {
          dot(ctx, x, cy, K.v, 6);
          tx(ctx, 'e_{' + (k + 1) + '}', x, cy + 20, { size: 14.5, color: K.v });
          if (p.ext > 0.02) fade(ctx, p.ext, () => ring(ctx, x, cy, 11, K.s));
        });
        const ends = xs.concat([342]);
        for (let k = 0; k < 4; k++) {
          bow(ctx, ends[k] + 8, cy - 6, ends[k + 1] - 8, cy - 6, K.T, { bend: -16, u: clamp(0.35 + 0.65 * p.c1 + 0.65 * p.ext) });
          tx(ctx, 'T', (ends[k] + ends[k + 1]) / 2, cy - 26, { size: 14, color: K.T });
        }
        tx(ctx, 'T^{4}e_{1}', 368, cy + 1, { size: 14.5, color: K.p });
        tx(ctx, 'e_{k} = T^{k-1}e_{1} for k = 1, .., 4', 216, 340, { size: 14, color: K.v });
        tx(ctx, 'T^{4}e_{1} = Te_{4} = -a_{0}e_{1} - a_{1}e_{2} - a_{2}e_{3} - a_{3}e_{4}', 216, 366, { size: 14, color: K.p });
        tx(ctx, 'so p(T)e_{1} = 0', 216, 390, { size: 14.5, color: K.p });
        fade(ctx, 0.2 + 0.8 * p.ext, () => {
          tx(ctx, 'p(T)e_{k} = T^{k-1}(p(T)e_{1}) = 0 for each k:  p(T) = 0', 216, 422, { size: 13.5, color: K.s });
          tx(ctx, 'r ≠ 0, deg r < 4  ⇒  r(T)e_{1} = c_{0}e_{1} + .. + c_{3}e_{4} ≠ 0', 216, 446, { size: 13.5, color: C.GREY_A });
        });
      });
      // ---- right top: zeros under T - 2I and 2T
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 424, 50, 516, 262, { title: '5B.17-5B.18  example p(z) = (z + 1)(z - 1)(z - 2),  λ = 2', color: K.p });
        const y0 = PP.Y(0);
        seg(ctx, PP.x, y0, PP.x + PP.w, y0, C.GREY_C, { width: 1.4 });
        for (let v = -4; v <= 5; v++) {
          seg(ctx, PP.X(v), y0 - 4, PP.X(v), y0 + 4, C.GREY_C, { width: 1.2 });
          tx(ctx, String(v), PP.X(v), y0 + 16, { size: 13, font: 'sans', color: C.GREY_C });
        }
        curve(ctx, PP, pz, -4.5, 5.3, K.p, { width: 2.6 });
        tx(ctx, 'p', PP.X(2.45) + 10, PP.Y(1.6), { size: 16, color: K.p, align: 'left' });
        [-1, 1, 2].forEach(r => dot(ctx, PP.X(r), y0, K.e, 6));
        fade(ctx, p.sh, () => {
          curve(ctx, PP, x => pz(x + 2), -4.5, 5.3, K.hi, { width: 2.2, dash: [7, 5] });
          tx(ctx, 'q', PP.X(0.45) + 8, PP.Y(1.6), { size: 16, color: K.hi, align: 'left' });
          [-1, 1, 2].forEach((r, i) => {
            const yy = y0 + 30 + 13 * i;
            vec(ctx, PP.X(r), yy, PP.X(r - 2), yy, K.hi, { width: 2, head: 8, u: p.sh });
            dot(ctx, PP.X(r - 2), y0, K.hi, 5);
          });
        });
        fade(ctx, p.sc, () => {
          curve(ctx, PP, x => pz(x / 2), -4.5, 5.3, K.hi, { width: 2.2, dash: [7, 5] });
          tx(ctx, 'q/8', PP.X(4.3) + 8, PP.Y(1.2), { size: 15, color: K.hi, align: 'left' });
          [-1, 1, 2].forEach((r, i) => {
            const yy = y0 + 30 + 13 * i;
            vec(ctx, PP.X(r), yy, PP.X(2 * r), yy, K.hi, { width: 2, head: 8, u: p.sc });
            dot(ctx, PP.X(2 * r), y0, K.hi, 5);
          });
        });
        const ln = (a, str, col) => fade(ctx, a, () => tx(ctx, str, 682, 292, { size: 14.5, color: col }));
        ln(1 - Math.max(p.sh, p.sc), 'zeros of p = minpoly(T):  eig(T) = {-1, 1, 2}', K.e);
        ln(p.sh, 'q(z) = p(z + 2):  zeros -3, -1, 0 = eig(T - 2I)', K.hi);
        ln(p.sc, 'q(z) = 8p(z/2), drawn as q/8:  zeros -2, 2, 4 = eig(2T)', K.hi);
      });
      // ---- right bottom: the algebra E
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 424, 324, 516, 148, { title: '5B.19  E = {q(T) : q ∈ P(F)},  m = deg minpoly(T)', color: K.s });
        const sy = 360;
        slots(ctx, 444, sy, ['I', 'T', 'T^{2}', '..', 'T^{m-1}'], { cw: 52, ch: 32, gap: 6, size: 14.5, color: K.s, fill: K.s });
        slots(ctx, 760, sy, ['T^{m}', 'T^{m+1}', '..'], { cw: 52, ch: 32, gap: 6, size: 14.5, color: C.GREY_C });
        fade(ctx, 0.3 + 0.7 * p.eB, () => {
          bow(ctx, 786, sy + 32, 700, sy + 32, K.p, { bend: 14, u: clamp(0.3 + 0.7 * p.eB) });
          bow(ctx, 844, sy + 32, 640, sy + 32, K.p, { bend: 20, u: clamp(0.3 + 0.7 * p.eB) });
        });
        tx(ctx, 'q(T) = r(T) with deg r < m (5B.13):  I, T, .., T^{m-1} span E', 682, 428, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.eB, () => tx(ctx, 'no nontrivial combination is 0 (deg < m), so dim E = m', 682, 452, { size: 14, font: 'sans', color: K.s, bold: true }));
      });
    }, { eL: 1, eR: 0, eB: 0, c1: 0, ext: 0, sh: 0, sc: 0 });
    const n = F.note(s, 'Column n reads T^{n} e_{1} = Te_{n} = −a_{0} e_{1} − a_{1} e_{2} − … − a_{n−1} e_{n}, so p(T)e_{1} = 0.');
    s.step('5B.16 Companion matrix on F<sup>n</sup>: standard basis satisfies e<sub>k</sub> = T<sup>k−1</sup>e<sub>1</sub> for k = 1, …, n', t => {
      t.to(L, { c1: 1 }, { dur: 1.2 });
      F.say(t, n, 'Column n reads T^{n} e_{1} = Te_{n} = −a_{0} e_{1} − a_{1} e_{2} − … − a_{n−1} e_{n}, so p(T)e_{1} = 0.');
    });
    s.step('5B.16 Extend to all F<sup>n</sup> & verify minimality: p(T)e<sub>k</sub> = p(T)T<sup>k−1</sup>e<sub>1</sub> = T<sup>k−1</sup>(p(T)e<sub>1</sub>) = 0, so p(T) = 0.', t => {
      t.to(L, { ext: 1 }, { dur: 1.1 });
      F.say(t, n, 'And if deg r < n, r(T)e_{1} = Σ_{j<n} c_{j} e_{j+1} = 0 forces all c_{j} = 0, so minpoly(T) = p.');
    });
    s.step('5B.17 Shift q(z) = p(z + λ) is monic of deg m = deg p, and q(T − λ I) = p((T − λ I) + λ I) = p(T) = 0.', t => {
      t.to(L, { eL: 0, eR: 1, sh: 1 }, { dur: 1.3 });
      F.say(t, n, 'If s(T − λ I) = 0, then s(z − λ) annihilates T, so deg s ≥ m → minpoly(T − λ I) = q.');
    });
    s.step('5B.18 Scale q(z) = λ<sup>m</sup> p(z/λ) (λ ≠ 0) is monic of deg m, and q(λ T) = λ<sup>m</sup> p(T) = 0.', t => {
      t.to(L, { sh: 0, sc: 1 }, { dur: 1.3 });
      F.say(t, n, 'If s(λ T) = 0 with deg s = d, then λ^{−d} s(λ z) kills T, so d ≥ m → minpoly(λ T) = q.');
    });
    s.step('5B.19 Basis of E = {q(T)} (m = deg minpoly(T) ≥ 1): Ex 5B.13 writes every q(T) = r(T) with deg r &lt; m, so I, T, …, T<sup>m−1</sup> spans E.', t => {
      t.to(L, { eR: 0, eB: 1 }, { dur: 1.1 });
      F.say(t, n, 'And Σ_{k=0}^{m−1} c_{k} T^{k} = 0 ⇒ deg < m ⇒ all c_{k} = 0 → a basis of E, so dim E = m.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5B.20, 5B.21, 5B.24
  (function () {
    if (!document.getElementById('s-5b20-5b21-5b24-multiplicity-rank-bounds')) return;
    const s = new Scene('#s-5b20-5b21-5b24-multiplicity-rank-bounds');
    F.title(s, 'Exercises 5B.20, 5B.21 and 5B.24: bounding exponents and the degree of minpoly(T)');
    const LP = plane({ x: 690, y: 110, w: 226, h: 226, xr: [0, 5.6], yr: [0, 5.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.20
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 20, 50, 330, 422, { title: '5B.20  eig(T) = {3, 5, 8},  dim V = 4', color: K.e });
        const X = numline(ctx, 44, 326, 98, 0, 10);
        [3, 5, 8].forEach(v => dot(ctx, X(v), 98, K.e, 6.5));
        slots(ctx, 34, 132, ['z - 3', 'z - 5', 'z - 8', 's(z)'], {
          cw: 66, ch: 34, gap: 6, size: 14.5,
          color: i => (i < 3 ? K.p : K.s), fill: i => (i < 3 ? K.p : K.s)
        });
        tx(ctx, 'p = minpoly(T) = (z - 3)(z - 5)(z - 8)s(z)', 185, 186, { size: 13.5, color: K.p });
        tx(ctx, 'deg p = 3 + deg s ≤ dim V = 4 (5.22)', 185, 210, { size: 14, color: K.s });
        fade(ctx, 0.3 + 0.7 * p.cases, () => {
          const x0 = 104, cw = 36, gp = 3, heads = ['z-3', 'z-3', 'z-5', 'z-5', 'z-8', 'z-8'];
          heads.forEach((h, i) => tx(ctx, h, x0 + i * (cw + gp) + cw / 2, 244, { size: 13, color: K.p }));
          const extra = [-1, 1, 3, 5], lab = ['s = 1', 's = z - 3', 's = z - 5', 's = z - 8'];
          extra.forEach((ex, r) => {
            const y = 258 + r * 28, a = clamp(p.cases * 4 - r);
            tx(ctx, lab[r], x0 - 8, y + 12, { size: 13.5, color: K.s, align: 'right' });
            for (let i = 0; i < 6; i++) {
              const used = i % 2 === 0 || i === ex;
              ctx.save(); ctx.strokeStyle = C.GREY_D; ctx.lineWidth = 1.2;
              ctx.strokeRect(x0 + i * (cw + gp), y, cw, 22); ctx.restore();
              if (used) fade(ctx, 0.25 + 0.75 * a, () => {
                ctx.save(); ctx.globalAlpha *= 0.55; ctx.fillStyle = i === ex ? K.s : K.p;
                ctx.fillRect(x0 + i * (cw + gp) + 2, y + 2, cw - 4, 18); ctx.restore();
              });
            }
          });
          tx(ctx, 'each p divides (z-3)^{2}(z-5)^{2}(z-8)^{2}', 185, 392, { size: 13.5, color: C.GREY_A });
          fade(ctx, p.cases, () => tx(ctx, '(T - 3I)^{2}(T - 5I)^{2}(T - 8I)^{2} = 0', 185, 420, { size: 14.5, color: K.hi }));
          fade(ctx, p.cases, () => tx(ctx, 'by 5.29: q(T) = 0 iff minpoly(T) divides q', 185, 446, { size: 13, font: 'sans', color: C.GREY_B }));
        });
      });
      // ---- middle: 5B.21
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 362, 50, 284, 422, { title: '5B.21  a rank bound for deg minpoly(T)', color: K.s });
        blob(ctx, 504, 196, 122, 100, K.v, { fillAlpha: 0.06 });
        tx(ctx, 'V', 410, 120, { size: 17, color: K.v, bold: true });
        blob(ctx, 536, 236, 68, 46, K.U, { fillAlpha: 0.08 + 0.14 * p.rU, width: 2 + 1.2 * p.rU });
        tx(ctx, 'U = range T', 536, 207, { size: 14, color: K.U });
        dot(ctx, 432, 150, K.v, 5.5); tx(ctx, 'v', 424, 140, { size: 15, color: K.v, align: 'right' });
        dot(ctx, 512, 248, K.w, 5.5); tx(ctx, 'Tv', 500, 252, { size: 14.5, color: K.w, align: 'right' });
        bow(ctx, 438, 156, 506, 242, K.T, { bend: 26, label: 'T', u: clamp(0.4 + 0.6 * Math.max(p.rU, p.kill)) });
        dot(ctx, 570, 258, C.WHITE, 4.5); tx(ctx, '0', 580, 260, { size: 14.5, color: C.WHITE, align: 'left' });
        fade(ctx, p.kill, () => {
          vec(ctx, 518, 250, 564, 257, K.p, { width: 2.4, head: 8, u: p.kill });
          tx(ctx, 'q(T)', 540, 272, { size: 13.5, color: K.p });
        });
        fade(ctx, 0.35 + 0.65 * p.rU, () => {
          tx(ctx, 'U is T-invariant (5.4), q = minpoly(T|_{U})', 504, 330, { size: 13.5, color: K.U });
          tx(ctx, 'deg q ≤ dim U = dim range T', 504, 354, { size: 13.5, color: K.s });
          tx(ctx, 'P(z) = zq(z),  deg P = deg q + 1', 504, 378, { size: 13.5, color: K.p });
        });
        fade(ctx, 0.2 + 0.8 * p.kill, () => {
          tx(ctx, 'P(T)v = q(T)(Tv) = q(T|_{U})(Tv) = 0', 504, 412, { size: 13.5, color: K.p });
          tx(ctx, 'deg minpoly(T) ≤ deg P ≤ 1 + dim range T', 504, 440, { size: 13.5, color: K.s, bold: true });
        });
      });
      // ---- right: 5B.24
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 658, 50, 282, 422, { title: '5B.24  eig(T) = {5, 6} over C', color: K.e });
        tx(ctx, 'minpoly(T) = (z - 5)^{j}(z - 6)^{k}', 799, 90, { size: 14.5, color: K.p });
        LP.draw(ctx);
        for (let v = 1; v <= 5; v++) {
          tx(ctx, String(v), LP.X(v), LP.Y(0) + 14, { size: 13, font: 'sans', color: C.GREY_C });
          tx(ctx, String(v), LP.X(0) - 8, LP.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        }
        tx(ctx, 'j', LP.X(5.6) + 8, LP.Y(0) - 2, { size: 15, color: K.e, align: 'left' });
        tx(ctx, 'k', LP.X(0), LP.Y(5.6) - 10, { size: 15, color: K.e });
        // the triangle j, k >= 1, j + k <= 5
        ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = K.s; ctx.beginPath();
        ctx.moveTo(LP.X(1), LP.Y(1)); ctx.lineTo(LP.X(4), LP.Y(1)); ctx.lineTo(LP.X(1), LP.Y(4)); ctx.closePath(); ctx.fill(); ctx.restore();
        seg(ctx, LP.X(0.3), LP.Y(4.7), LP.X(4.7), LP.Y(0.3), K.s, { width: 2, dash: [6, 4] });
        tx(ctx, 'j + k = n', LP.X(0.3) + 34, LP.Y(4.7) - 14, { size: 13.5, color: K.s });
        fade(ctx, p.lat, () => {
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
          ctx.strokeRect(LP.X(1) - 8, LP.Y(4) - 8, LP.X(4) - LP.X(1) + 16, LP.Y(1) - LP.Y(4) + 16); ctx.restore();
          tx(ctx, 'j, k ≤ n - 1', LP.X(4) + 4, LP.Y(4) - 24, { size: 13.5, color: K.hi, align: 'right' });
        });
        for (let j = 1; j <= 4; j++) for (let k = 1; j + k <= 5; k++) dot(ctx, LP.X(j), LP.Y(k), K.e, 5);
        tx(ctx, 'example n = dim V = 5:  j, k ≥ 1,  j + k ≤ n', 799, 370, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.25 + 0.75 * p.lat, () => {
          tx(ctx, 'j ≤ n - k ≤ n - 1,   k ≤ n - j ≤ n - 1', 799, 396, { size: 13.5, color: K.s });
          tx(ctx, 'p divides (z - 5)^{n-1}(z - 6)^{n-1}', 799, 422, { size: 13.5, color: K.p });
          tx(ctx, '(T - 5I)^{n-1}(T - 6I)^{n-1} = 0', 799, 448, { size: 14.5, color: K.hi });
        });
      });
    }, { eA: 1, eB: 0, eC: 0, cases: 0, rU: 0, kill: 0, lat: 0 });
    const n = F.note(s, 'By 5.22, 3 + deg s = deg p ≤ dim F^{4} = 4 ⇒ deg s ∈ {0, 1} and s is monic.');
    s.step('5B.20 Works over both R and C: by 5.27a, 3, 5, 8 are zeros of p = minpoly(T), so p(z) = (z − 3)(z − 5)(z − 8)s(z).', t => {
      F.say(t, n, 'By 5.22, 3 + deg s = deg p ≤ dim F^{4} = 4 ⇒ deg s ∈ {0, 1} and s is monic.');
    });
    s.step('5B.20 If deg s = 0, s = 1; if deg s = 1, s(z) = z − μ with μ ∈ F ⇒ μ is a zero of p, hence an eigenvalue, so μ ∈ {3, 5, 8}.', t => {
      t.to(L, { cases: 1 }, { dur: 1.6 });
      F.say(t, n, 'In all 4 cases, p(z) divides (z-3)^{2}(z-5)^{2}(z-8)^{2} → Theorem 5.29 gives (T-3I)^{2}(T-5I)^{2}(T-8I)^{2} = 0.');
    });
    s.step('5B.21 Let U = range T (T-invariant by 5.4) and let q = minpoly(T|<sub>U</sub>), so deg q ≤ dim range T.', t => {
      t.to(L, { eA: 0, eB: 1, rU: 1 }, { dur: 1.1 });
      F.say(t, n, 'Define monic polynomial P(z) = q(z) · z of degree deg q + 1 ≤ 1 + dim range T.');
    });
    s.step('5B.21 For every v ∈ V, Tv lies in U = range T, so P(T)v = q(T)(Tv) = q(T|<sub>U</sub>)(Tv) = 0', t => {
      t.to(L, { kill: 1 }, { dur: 1.1 });
      F.say(t, n, 'Thus P(T) = 0; by Theorem 5.29, deg minpoly(T) ≤ deg P ≤ 1 + dim range T.');
    });
    s.step('5B.24 Over C, 5.27b + eig(T) = {5, 6} gives minpoly(T)(z) = (z − 5)<sup>j</sup> (z − 6)<sup>k</sup> with j, k ≥ 1 and j + k ≤ n = dim V.', t => {
      t.to(L, { eB: 0, eC: 1, lat: 1 }, { dur: 1.2 });
      F.say(t, n, 'Then j ≤ n − k ≤ n − 1 and k ≤ n − j ≤ n − 1 → p divides (z − 5)^{n−1}(z − 6)^{n−1}, so 5.29 finishes.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5B.22-5B.23
  (function () {
    if (!document.getElementById('s-5b22-5b23-poly-inverse-cyclic-span')) return;
    const s = new Scene('#s-5b22-5b23-poly-inverse-cyclic-span');
    F.title(s, 'Exercises 5B.22-5B.23: I ∈ span(T, .., T^{n}) exactly when T is invertible, and Krylov spans are invariant');
    // 5B.22 example: T = diag(2, 3) on R^2; diagonal operators diag(a, b) drawn as points (a, b)
    const DP = plane({ x: 38, y: 82, w: 252, h: 372, xr: [-0.9, 4.6], yr: [-1.2, 9.8], equal: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.22
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 20, 50, 470, 422, { title: '5B.22  example T = diag(2, 3), n = 2, in the plane of diag(a, b)', color: K.T });
        DP.draw(ctx);
        for (let v = 1; v <= 4; v++) tx(ctx, String(v), DP.X(v), DP.Y(0) + 14, { size: 13, font: 'sans', color: C.GREY_C });
        for (let v = 2; v <= 8; v += 2) tx(ctx, String(v), DP.X(0) - 7, DP.Y(v), { size: 13, font: 'sans', color: C.GREY_C, align: 'right' });
        tx(ctx, 'a', DP.X(4.6) - 2, DP.Y(0) - 12, { size: 15, color: C.GREY_B, align: 'right' });
        tx(ctx, 'b', DP.X(0) + 10, DP.Y(9.8) + 8, { size: 15, color: C.GREY_B, align: 'left' });
        const o = [DP.X(0), DP.Y(0)];
        vec(ctx, ...o, DP.X(2), DP.Y(3), K.T, { width: 3 });
        tx(ctx, 'T', DP.X(2) + 9, DP.Y(3) - 2, { size: 16, color: K.T, align: 'left' });
        vec(ctx, ...o, DP.X(4), DP.Y(9), K.T, { width: 3 });
        tx(ctx, 'T^{2}', DP.X(4) - 8, DP.Y(9) - 6, { size: 16, color: K.T, align: 'right' });
        vec(ctx, ...o, DP.X(1), DP.Y(1), K.hi, { width: 3.2 });
        tx(ctx, 'I', DP.X(1) + 9, DP.Y(1) + 2, { size: 16, color: K.hi, align: 'left' });
        fade(ctx, p.comb, () => {
          vec(ctx, ...o, DP.X(5 / 3), DP.Y(2.5), K.s, { width: 2.2, dash: [6, 4], head: 9, u: p.comb });
          vec(ctx, DP.X(5 / 3), DP.Y(2.5), DP.X(1), DP.Y(1), K.s, { width: 2.2, dash: [6, 4], head: 9, u: clamp(2 * p.comb - 1) });
          tx(ctx, '(5/6)T', DP.X(5 / 6) - 10, DP.Y(1.25) - 6, { size: 14, color: K.s, align: 'right' });
          tx(ctx, '-(1/6)T^{2}', DP.X(1.33) + 12, DP.Y(1.75) + 8, { size: 14, color: K.s, align: 'left' });
        });
        fade(ctx, p.inv, () => {
          dot(ctx, DP.X(0.5), DP.Y(1 / 3), K.w, 5.5);
          tx(ctx, 'S', DP.X(0.5) + 4, DP.Y(1 / 3) + 17, { size: 15, color: K.w, align: 'left' });
        });
        const cx = 392;
        tx(ctx, 'minpoly(T) = (z - 2)(z - 3)', cx, 104, { size: 14, color: K.p });
        tx(ctx, '= 6 - 5z + z^{2}', cx, 128, { size: 14, color: K.p });
        tx(ctx, 'c_{0} = 6 ≠ 0  (5.32)', cx, 152, { size: 14, color: K.s });
        fade(ctx, 0.25 + 0.75 * p.comb, () => {
          tx(ctx, '6I - 5T + T^{2} = 0', cx, 196, { size: 14, color: K.p });
          tx(ctx, 'I = (5/6)T - (1/6)T^{2}', cx, 220, { size: 14, color: K.hi });
          tx(ctx, 'check: (5/6)2 - (1/6)4 = 1', cx, 246, { size: 13.5, color: C.GREY_B });
          tx(ctx, '(5/6)3 - (1/6)9 = 1', cx, 268, { size: 13.5, color: C.GREY_B });
        });
        fade(ctx, 0.25 + 0.75 * p.inv, () => {
          tx(ctx, 'a_{1} = 5/6,  a_{2} = -1/6', cx, 316, { size: 14, color: K.s });
          tx(ctx, 'S = a_{1}I + a_{2}T', cx, 340, { size: 14, color: K.w });
          tx(ctx, '= diag(1/2, 1/3)', cx, 364, { size: 14, color: K.w });
          tx(ctx, 'TS = ST = I', cx, 392, { size: 15, color: K.hi });
          tx(ctx, 'so S = T^{-1}', cx, 418, { size: 14, color: K.w });
        });
      });
      // ---- right: 5B.23
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 502, 50, 438, 422, { title: '5B.23  U = span(v, Tv, T^{2}v, T^{3}v),  n = 4', color: K.U });
        const xs = [590, 662, 734, 806, 896], sw = 60;
        panel(ctx, 552, 84, 296, 238, { color: K.U, fill: K.U, fillAlpha: 0.07, dash: [6, 4] });
        tx(ctx, 'U', 566, 98, { size: 16, color: K.U, bold: true });
        ['v', 'Tv', 'T^{2}v', 'T^{3}v', 'T^{4}v'].forEach((h, i) => tx(ctx, h, xs[i], 104, { size: 14.5, color: i < 4 ? K.U : C.GREY_B }));
        tx(ctx, 'u', 530, 135, { size: 16, color: K.v });
        xs.slice(0, 4).forEach((x, i) => slots(ctx, x - sw / 2, 118, ['b_{' + i + '}'], { cw: sw, ch: 34, color: K.v, size: 15 }));
        fade(ctx, 0.2 + 0.8 * p.sh, () => {
          tx(ctx, 'Tu', 530, 235, { size: 16, color: K.w });
          for (let i = 0; i < 4; i++) vec(ctx, xs[i], 156, xs[i + 1] - (i === 3 ? 10 : 0), 214, K.T, { width: 2, head: 8, u: p.sh });
          tx(ctx, 'T', 640, 186, { size: 15, color: K.T });
          xs.forEach((x, i) => {
            const out = i === 4, col = out ? (p.back > 0.5 ? K.hi : K.bad) : K.w;
            slots(ctx, x - sw / 2, 218, [i === 0 ? '0' : 'b_{' + (i - 1) + '}'], { cw: sw, ch: 34, color: col, size: 15 });
          });
        });
        fade(ctx, p.back, () => {
          bow(ctx, 896, 256, 760, 292, K.hi, { bend: -26, u: p.back });
          tx(ctx, 'T^{4}v ∈ U (5B.10)', 700, 300, { size: 14, color: K.hi });
          ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.strokeRect(554, 212, 292, 46); ctx.restore();
        });
        const ln = (a, y, str, col, sz) => fade(ctx, a, () => tx(ctx, str, 721, y, { size: sz || 13.5, color: col }));
        ln(1 - p.sh, 358, 'u = b_{0}v + b_{1}Tv + b_{2}T^{2}v + b_{3}T^{3}v', K.v);
        ln(1 - p.sh, 386, 'the coordinates of u in v, Tv, T^{2}v, T^{3}v', C.GREY_B);
        ln(p.sh * (1 - p.back), 358, 'Tu = b_{0}Tv + b_{1}T^{2}v + b_{2}T^{3}v + b_{3}T^{4}v', K.w);
        ln(p.sh * (1 - p.back), 386, 'T moves each coefficient one place right', C.GREY_B);
        ln(p.sh * (1 - p.back), 414, 'only the last term b_{3}T^{4}v leaves the list', K.bad);
        ln(p.back, 358, 'T^{4}v = d_{0}v + d_{1}Tv + d_{2}T^{2}v + d_{3}T^{3}v', K.hi);
        ln(p.back, 386, 'Tu is a sum of vectors in the subspace U', C.GREY_A);
        ln(p.back, 420, 'Tu ∈ U for every u ∈ U:  U is T-invariant', K.U, 15);
      });
    }, { eA: 1, eB: 0, comb: 0, inv: 0, sh: 0, back: 0 });
    const n = F.note(s, 'Let minpoly(T)(z) = c_{0} + c_{1} z + ⋯ + c_{m−1} z^{m−1} + z^{m} (1 ≤ m ≤ n), with c_{0} ≠ 0 by 5.32.');
    s.step('5B.22 (dim V = 0: I = 0 in span() = {0}, both true); for n = dim V ≥ 1, assume first T is invertible.', t => {
      F.say(t, n, 'Let minpoly(T)(z) = c_{0} + c_{1} z + ⋯ + c_{m−1} z^{m−1} + z^{m} (1 ≤ m ≤ n), with c_{0} ≠ 0 by 5.32.');
    });
    s.step('5B.22 Rearrange c<sub>0</sub> I + c<sub>1</sub> T + ⋯ + T<sup>m</sup> = 0 and divide by −c<sub>0</sub> ≠ 0:', t => {
      t.to(L, { comb: 1 }, { dur: 1.4 });
      F.say(t, n, 'I = (−c_{1}/c_{0})T − … − (c_{m−1}/c_{0})T^{m−1} − (1/c_{0})T^{m} in span(T, T^{2}, …, T^{n}).');
    });
    s.step('5B.22 Conversely, suppose I = a<sub>1</sub> T + a<sub>2</sub> T<sup>2</sup> + ⋯ + a<sub>n</sub> T<sup>n</sup> for some scalars a<sub>1</sub>, …, a<sub>n</sub> ∈ F', t => {
      t.to(L, { inv: 1 }, { dur: 1.1 });
      F.say(t, n, 'Define S = a_{1} I + a_{2} T + ⋯ + a_{n} T^{n−1} ∈ L(V); then TS = ST = I, so T is invertible.');
    });
    s.step('5B.23 Let n = dim V ≥ 1 and U = span(v, Tv, …, T<sup>n−1</sup>v); pick any u = Σ<sub>k=0</sub><sup>n−1</sup> b<sub>k</sub> T<sup>k</sup> v in U.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      F.say(t, n, 'Applying T gives Tu = b_{0} Tv + b_{1} T^{2} v + ⋯ + b_{n−2} T^{n−1}v + b_{n−1} T^{n} v.');
      t.to(L, { sh: 1 }, { dur: 1.2 });
    });
    s.step('5B.23 The first n − 1 terms lie in U directly, and by Exercise 5B.10 (with m = n ≥ n − 1), T<sup>n</sup> v lies in U as well.', t => {
      t.to(L, { back: 1 }, { dur: 1.2 });
      F.say(t, n, 'Because U is a subspace, Tu in U → span(v, Tv, …, T^{n−1}v) is invariant under T.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5B.25-5B.26
  (function () {
    if (!document.getElementById('s-5b25-5b26-restriction-quotient-sandwich')) return;
    const s = new Scene('#s-5b25-5b26-restriction-quotient-sandwich');
    F.title(s, 'Exercises 5B.25-5B.26: the restriction T|_{U} and the quotient T/U pin down minpoly(T) and eig(T)');
    // example: T(x, y) = (2x + y, 3y) on R^2, U = span(e_1), v = (1/2, 1)
    const QP = plane({ x: 36, y: 84, w: 330, h: 300, xr: [-1.6, 3.4], yr: [-0.8, 3.6], grid: true });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 5B.25
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 20, 50, 520, 422, { title: '5B.25  T(x, y) = (2x + y, 3y) on R^{2},  U = span(e_{1})', color: K.T });
        QP.draw(ctx);
        const P = (x, y) => [QP.X(x), QP.Y(y)], o = P(0, 0);
        clipBox(ctx, QP.x, QP.y, QP.w, QP.h, () => {
          seg(ctx, QP.x, QP.Y(0), QP.x + QP.w, QP.Y(0), K.U, { width: 5 });
          seg(ctx, QP.x, QP.Y(1), QP.x + QP.w, QP.Y(1), K.v, { width: 1.8, dash: [7, 5] });
          seg(ctx, QP.x, QP.Y(3), QP.x + QP.w, QP.Y(3), K.w, { width: 1.8, dash: [7, 5] });
        });
        tx(ctx, 'U', QP.X(3.25), QP.Y(0) + 16, { size: 16, color: K.U, bold: true });
        tx(ctx, 'v + U', QP.X(3.35), QP.Y(1) - 12, { size: 14, color: K.v, align: 'right' });
        tx(ctx, 'Tv + U', QP.X(3.35), QP.Y(3) + 16, { size: 14, color: K.w, align: 'right' });
        vec(ctx, ...o, ...P(0.5, 1), K.v, { width: 3 });
        tx(ctx, 'v', QP.X(0.5) - 8, QP.Y(1) - 8, { size: 15.5, color: K.v, align: 'right' });
        vec(ctx, ...o, ...P(2, 3), K.w, { width: 3 });
        tx(ctx, 'Tv', QP.X(2) + 8, QP.Y(3) - 10, { size: 15.5, color: K.w, align: 'left' });
        bow(ctx, QP.X(0.5) - 2, QP.Y(1) - 8, QP.X(2) - 10, QP.Y(3) + 2, K.T, { bend: -34 });
        tx(ctx, 'T', QP.X(0.75) - 4, QP.Y(2.4), { size: 15, color: K.T, align: 'right' });
        // the quotient V/U as a line of heights
        const qx = 404;
        seg(ctx, qx, QP.Y(-0.5), qx, QP.Y(3.5), C.GREY_B, { width: 1.6 });
        tx(ctx, 'V/U', qx, QP.Y(3.5) - 12, { size: 14.5, color: C.GREY_A });
        for (let h = 0; h <= 3; h++) seg(ctx, qx - 4, QP.Y(h), qx + 4, QP.Y(h), C.GREY_B, { width: 1.3 });
        seg(ctx, QP.x + QP.w, QP.Y(1), qx, QP.Y(1), K.v, { width: 1, dash: [3, 4] });
        seg(ctx, QP.x + QP.w, QP.Y(3), qx, QP.Y(3), K.w, { width: 1, dash: [3, 4] });
        dot(ctx, qx, QP.Y(0), K.U, 5); tx(ctx, '0 + U', qx + 10, QP.Y(0) + 1, { size: 13.5, color: K.U, align: 'left' });
        dot(ctx, qx, QP.Y(1), K.v, 5); tx(ctx, 'v + U', qx + 10, QP.Y(1) + 1, { size: 13.5, color: K.v, align: 'left' });
        dot(ctx, qx, QP.Y(3), K.w, 5); tx(ctx, 'Tv + U', qx + 10, QP.Y(3) + 1, { size: 13.5, color: K.w, align: 'left' });
        bow(ctx, qx - 6, QP.Y(1) - 4, qx - 6, QP.Y(3) + 4, K.T, { bend: -22, u: clamp(0.4 + 0.6 * p.c1) });
        tx(ctx, 'T/U', qx - 30, QP.Y(2), { size: 14, color: K.T, align: 'right' });
        tx(ctx, 'height y ↦ 3y', 474, QP.Y(2) + 1, { size: 13.5, color: K.T });
        // p_2(T)v = (T - 3I)v = (1/2, 0) in U
        fade(ctx, p.inU, () => {
          vec(ctx, ...o, ...P(1.5, 3), K.v, { width: 1.8, dash: [5, 4], head: 8 });
          tx(ctx, '3v', QP.X(1.5) - 8, QP.Y(3) - 10, { size: 14.5, color: K.v, align: 'right' });
          vec(ctx, ...P(1.5, 3), ...P(2, 3), K.hi, { width: 2.2, head: 8 });
          vec(ctx, ...o, ...P(0.5, 0), K.hi, { width: 3.4, head: 10, u: p.inU });
          tx(ctx, 'p_{2}(T)v', QP.X(0.55) + 6, QP.Y(0) + 18, { size: 14, color: K.hi, align: 'left' });
          dot(ctx, qx, QP.Y(0), K.hi, 6);
        });
        fade(ctx, p.kill, () => {
          ring(ctx, ...o, 12, K.s, 2.6);
          tx(ctx, '0', QP.X(0) - 14, QP.Y(0) + 16, { size: 14.5, color: K.s });
        });
        const cx = 280, ln = (a, y, str, col, o2) => fade(ctx, a, () => tx(ctx, str, cx, y, Object.assign({ size: 14, color: col }, o2 || {})));
        ln(1 - p.inU, 412, 'T/U triples V/U:  p_{2} = minpoly(T/U) = z - 3', K.w);
        ln(1 - p.inU, 438, 'p = minpoly(T) = (z - 2)(z - 3):  p(T/U) = 0, so p_{2} | p', K.p);
        ln(p.inU * (1 - p.kill), 412, 'p_{2}(T)v = Tv - 3v = (1/2, 0) ∈ U', K.hi);
        ln(p.inU * (1 - p.kill), 438, 'v + U goes to 0 + U, so p_{2}(T)v lies in U (3.101)', C.GREY_A);
        ln(p.kill, 412, 'p_{1} = minpoly(T|_{U}) = z - 2:  (T - 2I)(1/2, 0) = 0', K.U);
        ln(p.kill, 438, '(p_{1}p_{2})(T)v = 0 for every v, so p | p_{1}p_{2}', K.s);
      });
      // ---- right: 5B.26
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 552, 50, 388, 422, { title: '5B.26  the divisibility sandwich', color: K.e });
        const n1 = [650, 108], n2 = [846, 108], np = [746, 176], nq = [746, 246];
        nodebox(ctx, ...n1, 130, 30, 'p_{1} = z - 2', K.U);
        nodebox(ctx, ...n2, 130, 30, 'p_{2} = z - 3', K.w);
        nodebox(ctx, ...np, 170, 30, 'p = (z - 2)(z - 3)', K.p);
        nodebox(ctx, ...nq, 210, 30, 'p_{1}p_{2} = (z - 2)(z - 3)', K.p);
        const hi1 = 0.45 + 0.55 * Math.max(p.c1, p.zin), hi2 = 0.45 + 0.55 * Math.max(p.kill, p.zout);
        fade(ctx, hi1, () => {
          vec(ctx, n1[0] + 20, n1[1] + 16, np[0] - 40, np[1] - 16, K.s, { width: 2.2, head: 9 });
          vec(ctx, n2[0] - 20, n2[1] + 16, np[0] + 40, np[1] - 16, K.s, { width: 2.2, head: 9 });
          tx(ctx, 'divides (5.31)', 640, 146, { size: 13, color: K.s });
          tx(ctx, 'divides (5B.25a)', 856, 146, { size: 13, color: K.s });
        });
        fade(ctx, hi2, () => {
          vec(ctx, np[0], np[1] + 16, nq[0], nq[1] - 16, K.s, { width: 2.2, head: 9 });
          tx(ctx, 'divides (5B.25b)', np[0] + 12, 212, { size: 13, color: K.s, align: 'left' });
        });
        // the zero sets on number lines
        const ys = [318, 360, 402], labs = ['eig(T|_{U})', 'eig(T/U)', 'eig(T)'], cols = [K.U, K.w, K.e];
        let X = null;
        ys.forEach((y, i) => {
          tx(ctx, labs[i], 672, y + 1, { size: 14, color: cols[i], align: 'right' });
          X = numline(ctx, 690, 916, y, 0, 5, { labels: i === 2 });
        });
        dot(ctx, X(2), ys[0], K.U, 6); dot(ctx, X(3), ys[1], K.w, 6);
        dot(ctx, X(2), ys[2], K.e, 6); dot(ctx, X(3), ys[2], K.e, 6);
        fade(ctx, p.zin, () => {
          vec(ctx, X(2) - 7, ys[0] + 8, X(2) - 7, ys[2] - 8, K.s, { width: 2, head: 8, u: p.zin });
          vec(ctx, X(3) - 7, ys[1] + 8, X(3) - 7, ys[2] - 8, K.s, { width: 2, head: 8, u: p.zin });
        });
        fade(ctx, p.zout, () => {
          vec(ctx, X(2) + 7, ys[2] - 8, X(2) + 7, ys[0] + 8, K.hi, { width: 2, head: 8, u: p.zout });
          vec(ctx, X(3) + 7, ys[2] - 8, X(3) + 7, ys[1] + 8, K.hi, { width: 2, head: 8, u: p.zout });
        });
        const ln = (a, y, str, col) => fade(ctx, a, () => tx(ctx, str, 746, y, { size: 13.5, color: col }));
        ln(1 - Math.max(p.zin, p.zout), 284, 'zeros in F of each minimal polynomial', C.GREY_B);
        ln(p.zin * (1 - p.zout), 284, 'p_{1} | p and p_{2} | p:  their zeros are zeros of p', K.s);
        ln(p.zout, 284, 'p | p_{1}p_{2}:  a zero of p is a zero of p_{1} or p_{2}', K.hi);
        fade(ctx, 0.3 + 0.7 * p.zout, () => tx(ctx, 'eig(T) = eig(T|_{U}) ∪ eig(T/U)', 746, 446, { size: 15, color: K.e, bold: true }));
      });
    }, { eA: 1, eB: 0, c1: 0, inU: 0, kill: 0, zin: 0, zout: 0 });
    const n = F.note(s, 'Plug in p = minpoly(T): p(T/U)(v + U) = 0 + U → p(T/U) = 0 → Theorem 5.29: minpoly(T/U) divides p.');
    s.step('5B.25(a) Induction on k ≥ 0 shows (T/U)<sup>k</sup>(v + U) = T<sup>k</sup> v + U, so q(T/U)(v + U) = q(T)v + U for every q.', t => {
      t.to(L, { c1: 1 }, { dur: 1.1 });
      F.say(t, n, 'Plug in p = minpoly(T): p(T/U)(v + U) = 0 + U → p(T/U) = 0 → Theorem 5.29: minpoly(T/U) divides p.');
    });
    s.step('5B.25(b) Let p<sub>1</sub> = minpoly(T|<sub>U</sub>) and p<sub>2</sub> = minpoly(T/U); for every v ∈ V, 0 + U = p<sub>2</sub>(T/U)(v + U) = p<sub>2</sub>(T)v + U.', t => {
      t.to(L, { inU: 1 }, { dur: 1.2 });
      F.say(t, n, 'By Lemma 3.101, that means p_{2}(T)v lies in U for every v ∈ V.');
    });
    s.step('5B.25(b) Now apply p<sub>1</sub>(T): ((p<sub>1</sub> p<sub>2</sub>)(T))v = p<sub>1</sub>(T)(p<sub>2</sub>(T)v) = p<sub>1</sub>(T|<sub>U</sub>)(p<sub>2</sub>(T)v) = 0 for every v ∈ V.', t => {
      t.to(L, { kill: 1, eB: 0.6 }, { dur: 1.1 });
      F.say(t, n, 'Hence (p_{1} p_{2})(T) = 0 on V → Theorem 5.29 proves p_{1} * p_{2} is a polynomial multiple of minpoly(T).');
    });
    s.step('5B.26 Turn 5.31 + 5B.25 into a 4-line proof of eig(T) = eig(T|<sub>U</sub>) union eig(T/U) via Theorem 5.27(a).', t => {
      t.to(L, { eA: 0, eB: 1, zin: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since p_{1} | p (5.31) and p_{2} | p (5B.25a), every zero of p_{1} or p_{2} is a zero of p, i.e. an eigenvalue of T.');
    });
    s.step('5B.26 Conversely, since p | p<sub>1</sub> p<sub>2</sub> (5B.25b), p(λ) = 0 ⇒ p<sub>1</sub>(λ)p<sub>2</sub>(λ) = 0 ⇒ p<sub>1</sub>(λ) = 0 or p<sub>2</sub>(λ) = 0.', t => {
      t.to(L, { zout: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 5.27(a), zeros in F are exact eigenvalues → eig(T) = eig(T|_{U}) union eig(T/U).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5B.27-5B.29
  (function () {
    if (!document.getElementById('s-5b27-5b29-complexification-dual-2d-inv')) return;
    const s = new Scene('#s-5b27-5b29-complexification-dual-2d-inv');
    F.title(s, "Exercises 5B.27-5B.29: minpoly(T) survives T_{C} and T', and a 2D invariant subspace always exists");
    const oA = { cx: 710, cy: 285, s: 100 }, oB = { cx: 600, cy: 300, s: 70 };
    const L = F.layer(s, (ctx, p) => {
      // ---- left top: 5B.27
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 20, 50, 420, 206, { title: '5B.27  r = minpoly(T_{C}) = r_{1} + ir_{2},  deg r ≤ deg p', color: K.v });
        const x0 = 118, cw = 80, gp = 6, cxs = [0, 1, 2].map(i => x0 + i * (cw + gp) + cw / 2);
        ['z^{0}', 'z^{1}', 'z^{2}'].forEach((h, i) => tx(ctx, h, cxs[i], 90, { size: 14, color: C.GREY_B }));
        const rows = [['x_{0} + iy_{0}', 'x_{1} + iy_{1}', '1'], ['x_{0}', 'x_{1}', '1'], ['y_{0}', 'y_{1}', '0']];
        const labs = ['r', 'r_{1} = Re r', 'r_{2} = Im r'], cols = [K.p, K.v, K.phi];
        rows.forEach((r, j) => {
          const y = 102 + j * 40;
          tx(ctx, labs[j], x0 - 10, y + 16, { size: 14, color: cols[j], align: 'right' });
          slots(ctx, x0, y, r, { cw, ch: 32, gap: gp, size: 14, color: cols[j], textColor: j === 0 ? C.WHITE : C.GREY_A });
        });
        fade(ctx, 0.3 + 0.7 * p.eA, () => {
          tx(ctx, '= p', 408, 158, { size: 15, color: K.hi });
          tx(ctx, '= 0', 408, 198, { size: 15, color: K.hi });
        });
        tx(ctx, 'r(T_{C})u = r_{1}(T)u + ir_{2}(T)u = 0  for u ∈ V', 230, 236, { size: 13.5, color: C.GREY_A });
      });
      // ---- left bottom: 5B.28
      fade(ctx, 0.55 + 0.45 * p.eD, () => {
        panel(ctx, 20, 266, 420, 206, { title: "5B.28  the dual map T' acts by composition", color: K.phi });
        blob(ctx, 100, 336, 44, 28, K.v); tx(ctx, 'V', 100, 337, { size: 16, color: K.v, bold: true });
        blob(ctx, 230, 336, 44, 28, K.v); tx(ctx, 'V', 230, 337, { size: 16, color: K.v, bold: true });
        blob(ctx, 360, 336, 30, 24, K.s); tx(ctx, 'F', 360, 337, { size: 16, color: K.s, bold: true });
        vec(ctx, 146, 336, 184, 336, K.T, { width: 2.6, head: 9 });
        tx(ctx, 'q(T)', 165, 318, { size: 14, color: K.T });
        vec(ctx, 276, 336, 328, 336, K.phi, { width: 2.6, head: 9 });
        tx(ctx, 'φ', 302, 318, { size: 15, color: K.phi });
        bow(ctx, 104, 366, 356, 362, K.phi, { bend: 22, dash: [6, 4] });
        tx(ctx, "(q(T))'φ = φ ∘ q(T) = q(T')φ", 230, 402, { size: 14, color: K.phi });
        tx(ctx, "(T^{k})' = (T')^{k} by (AB)' = B'A'", 230, 430, { size: 13.5, color: C.GREY_A });
        fade(ctx, 0.3 + 0.7 * p.eD, () => tx(ctx, "q(T) = 0 ⇔ q(T') = 0:  minpoly(T') = minpoly(T)", 230, 454, { size: 13.5, color: K.hi }));
      });
      // ---- right: 5B.29
      fade(ctx, 0.55 + 0.45 * p.eR, () => {
        panel(ctx, 452, 50, 488, 422, { title: '5B.29  a 2D invariant subspace when dim V ≥ 2', color: K.U });
        tx(ctx, 'factor p = minpoly(T) into irreducible factors (4.13, 4.16)', 696, 92, { size: 13.5, color: C.GREY_B });
        // Case A: T(a, b, c) = (rotation by 60 degrees of (a, b), 2c), v = (0.8, 0, 1)
        fade(ctx, 1 - p.B, () => {
          tx(ctx, 'Case A', 696, 118, { size: 15, color: K.U, bold: true });
          const Q = (x, y, z) => proj(oA, x, y, z);
          const W = [Q(-1.6, -1.7, 0), Q(1.1, -1.7, 0), Q(1.1, 1.0, 0), Q(-1.6, 1.0, 0)];
          ctx.save(); ctx.beginPath(); W.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
          ctx.globalAlpha *= 0.1 + 0.12 * p.w; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.1 + 0.12 * p.w;
          ctx.strokeStyle = K.U; ctx.lineWidth = 1.6 + p.w; ctx.stroke(); ctx.restore();
          tx(ctx, p.w > 0.5 ? 'W = span(w, Tw)' : 'plane c = 0', 764, 352, { size: 14, color: K.U, align: 'left' });
          seg(ctx, ...Q(0, 0, -0.45), ...Q(0, 0, 1.35), C.GREY_C, { width: 1.4 });
          tx(ctx, 'c-axis', Q(0, 0, 1.35)[0] + 6, Q(0, 0, 1.35)[1] + 2, { size: 13.5, color: C.GREY_B, align: 'left' });
          const o = Q(0, 0, 0);
          vec(ctx, ...o, ...Q(0.8, 0, 1), K.v, { width: 3 });
          seg(ctx, ...Q(0.8, 0, 1), ...Q(0.8, 0, 0), K.v, { width: 1.2, dash: [3, 4] });
          tx(ctx, 'v', Q(0.8, 0, 1)[0] + 9, Q(0.8, 0, 1)[1], { size: 15.5, color: K.v, align: 'left' });
          vec(ctx, ...o, ...Q(-1.2, 0.6928, 0), K.p, { width: 3 });
          tx(ctx, 'w = q(T)v', Q(-1.2, 0.6928, 0)[0] - 6, Q(-1.2, 0.6928, 0)[1] - 10, { size: 14.5, color: K.p, align: 'right' });
          fade(ctx, p.w, () => {
            vec(ctx, ...o, ...Q(-1.2, -0.6928, 0), K.w, { width: 3, u: p.w });
            tx(ctx, 'Tw', Q(-1.2, -0.6928, 0)[0] - 8, Q(-1.2, -0.6928, 0)[1] + 4, { size: 14.5, color: K.w, align: 'right' });
            vec(ctx, ...o, ...Q(0, -1.3856, 0), K.w, { width: 2.4, u: clamp(2 * p.w - 1) });
            tx(ctx, 'T^{2}w', Q(0, -1.3856, 0)[0] + 10, Q(0, -1.3856, 0)[1] + 6, { size: 14.5, color: K.w, align: 'left' });
            vec(ctx, ...Q(-1.2, -0.6928, 0), ...Q(0, -1.3856, 0), K.s, { width: 1.8, dash: [5, 4], head: 8, u: clamp(2 * p.w - 1) });
            tx(ctx, '-w', (Q(-1.2, -0.6928, 0)[0] + Q(0, -1.3856, 0)[0]) / 2 - 8, (Q(-1.2, -0.6928, 0)[1] + Q(0, -1.3856, 0)[1]) / 2 + 12, { size: 14, color: K.s, align: 'right' });
          });
        });
        // Case B: T(a, b, c) = (2a + b, 3b, 5c), u_1 = (1, 0, 0), u_2 = (0, 1/2, 0)
        fade(ctx, p.B, () => {
          tx(ctx, 'Case B', 696, 118, { size: 15, color: K.U, bold: true });
          const Q = (x, y, z) => proj(oB, x, y, z);
          const W = [Q(-0.7, -0.5, 0), Q(2.4, -0.5, 0), Q(2.4, 1.9, 0), Q(-0.7, 1.9, 0)];
          ctx.save(); ctx.beginPath(); W.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
          ctx.globalAlpha *= 0.18; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.18;
          ctx.strokeStyle = K.U; ctx.lineWidth = 2.4; ctx.stroke(); ctx.restore();
          tx(ctx, 'span(u_{1}, u_{2})', W[0][0], W[0][1] + 18, { size: 14, color: K.U, align: 'left' });
          seg(ctx, ...Q(0, 0, -0.4), ...Q(0, 0, 1.2), C.GREY_C, { width: 1.4 });
          tx(ctx, 'c-axis', Q(0, 0, 1.2)[0] + 6, Q(0, 0, 1.2)[1] + 2, { size: 13.5, color: C.GREY_B, align: 'left' });
          seg(ctx, ...Q(-0.7, 0, 0), ...Q(2.4, 0, 0), K.U, { width: 4.5 });
          tx(ctx, 'U', Q(-0.7, 0, 0)[0] - 8, Q(-0.7, 0, 0)[1] + 2, { size: 15, color: K.U, align: 'right', bold: true });
          seg(ctx, ...Q(-0.7, 0.5, 0), ...Q(2.4, 0.5, 0), K.v, { width: 1.6, dash: [6, 4] });
          seg(ctx, ...Q(-0.7, 1.5, 0), ...Q(2.4, 1.5, 0), K.w, { width: 1.6, dash: [6, 4] });
          tx(ctx, 'u_{2} + U', Q(2.4, 0.5, 0)[0] + 6, Q(2.4, 0.5, 0)[1], { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, '3u_{2} + U', Q(2.4, 1.5, 0)[0] + 6, Q(2.4, 1.5, 0)[1], { size: 13.5, color: K.w, align: 'left' });
          const o = Q(0, 0, 0);
          vec(ctx, ...o, ...Q(2, 0, 0), K.w, { width: 2.2, head: 9 });
          vec(ctx, ...o, ...Q(1, 0, 0), K.v, { width: 3.2 });
          tx(ctx, 'u_{1}', Q(1, 0, 0)[0], Q(1, 0, 0)[1] + 18, { size: 14.5, color: K.v });
          tx(ctx, 'Tu_{1} = 2u_{1}', Q(2, 0, 0)[0], Q(2, 0, 0)[1] + 18, { size: 14, color: K.w });
          vec(ctx, ...o, ...Q(0, 0.5, 0), K.v, { width: 3.2 });
          tx(ctx, 'u_{2}', Q(0, 0.5, 0)[0] - 8, Q(0, 0.5, 0)[1] - 8, { size: 14.5, color: K.v, align: 'right' });
          vec(ctx, ...o, ...Q(0, 1.5, 0), K.v, { width: 1.6, dash: [5, 4], head: 8 });
          tx(ctx, '3u_{2}', Q(0, 1.5, 0)[0] - 8, Q(0, 1.5, 0)[1] - 6, { size: 14, color: K.v, align: 'right' });
          vec(ctx, ...o, ...Q(0.5, 1.5, 0), K.w, { width: 3 });
          tx(ctx, 'Tu_{2}', Q(0.5, 1.5, 0)[0] + 6, Q(0.5, 1.5, 0)[1] - 12, { size: 14.5, color: K.w, align: 'left' });
          vec(ctx, ...Q(0, 1.5, 0), ...Q(0.5, 1.5, 0), K.hi, { width: 2, head: 8 });
        });
        const ln = (a, y, str, col) => fade(ctx, a, () => tx(ctx, str, 696, y, { size: 13.5, color: col }));
        ln((1 - p.w) * (1 - p.B), 404, 'Case A (F = R): p = (x^{2} + bx + c)q with b^{2} < 4c', K.U);
        ln((1 - p.w) * (1 - p.B), 428, 'example T(a, b, c) = (rotate (a, b) by 60°, 2c)', C.GREY_A);
        ln((1 - p.w) * (1 - p.B), 452, 'p = (x^{2} - x + 1)(x - 2),  q = x - 2,  v = (0.8, 0, 1)', K.p);
        ln(p.w * (1 - p.B), 404, 'w = q(T)v = (-1.2, 0.69, 0) ≠ 0,  T^{2}w = Tw - w', K.p);
        ln(p.w * (1 - p.B), 428, 'Tw is not a multiple of w (b^{2} < 4c), so dim W = 2', C.GREY_A);
        ln(p.w * (1 - p.B), 452, 'T(Tw) = -bTw - cw ∈ W:  W = span(w, Tw) is T-invariant', K.U);
        ln(p.B, 404, 'Case B example: T(a, b, c) = (2a + b, 3b, 5c), p = (x-2)(x-3)(x-5)', C.GREY_A);
        ln(p.B, 428, 'Tu_{1} = 2u_{1},   Tu_{2} = 3u_{2} + u_{1}/2 ∈ 3u_{2} + U', K.w);
        ln(p.B, 452, 'u_{2} + U is an eigenvector of T/U:  span(u_{1}, u_{2}) is T-invariant', K.U);
      });
    }, { eA: 1, eD: 0, eR: 0, w: 0, B: 0 });
    const n = F.note(s, 'Split monic r = r_{1} + i r_{2} (r_{1}, r_{2} ∈ P(R), r_{1} monic); r(T_{C}) = 0 gives r_{1}(T) = r_{2}(T) = 0, so r = p.');
    s.step('5B.27 Let p = minpoly(T) in P(R) and r = minpoly(T<sub>C</sub>) in P(C): p(T) = 0 ⇒ p(T<sub>C</sub>) = 0 ⇒ deg r ≤ deg p.', t => {
      F.say(t, n, 'Split monic r = r_{1} + i r_{2} (r_{1}, r_{2} ∈ P(R), r_{1} monic); r(T_{C}) = 0 gives r_{1}(T) = r_{2}(T) = 0, so r = p.');
    });
    s.step("5B.28 Induction with (AB)′ = B′A′ (3.120c) gives (T<sup>k</sup>)′ = (T′)<sup>k</sup> ⇒ (q(T))′ = q(T′) for every q ∈ P(F).", t => {
      t.to(L, { eA: 0, eD: 1 }, { dur: 1.0 });
      F.say(t, n, "By Ex 3F.15 (S = 0 ⇔ S′ = 0), q(T) = 0 ⇔ q(T′) = 0 → minpoly(T′) = minpoly(T).");
    });
    s.step('5B.29 Universal 2D T-invariant subspace when dim V ≥ 2 (over R or C): factor p = minpoly(T) into irreducible factors (4.16 for F = R, 4.13 for F = C).', t => {
      t.to(L, { eD: 0, eR: 1 }, { dur: 1.0 });
      F.say(t, n, 'Case A (F = R and p has irreducible factor x^{2} + bx + c, b^{2} < 4c): write p = (x^{2} + bx + c)q, deg q < deg p.');
    });
    s.step('5B.29 Case A finish: pick v with w = q(T)v ≠ 0, so (T<sup>2</sup> + bT + cI)w = 0', t => {
      t.to(L, { w: 1 }, { dur: 1.4 });
      F.say(t, n, 'As in Lemma 5.33, w is not an eigenvector (b^{2} < 4c), so W = span(w, Tw) is 2-dimensional and T-invariant.');
    });
    s.step('5B.29 Case B (p splits into linear factors over F: always true for F = C, and the remaining case for F = R).', t => {
      t.to(L, { B: 1 }, { dur: 1.2 });
      F.say(t, n, 'Pick eigenvector u_{1}, U = span(u_{1}); minpoly(T/U) | p gives T/U an eigenvector u_{2} + U; span(u_{1}, u_{2}) works.');
    });
    s.done();
  })();
})();
