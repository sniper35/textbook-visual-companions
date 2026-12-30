/* Axler, Linear Algebra Done Right 4e, ch02x5 (exercises 2C.11-2C.20) - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C, drawRich } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, fade, clamp, blob } = F;
  // Colour key of the book: vector blue, codomain teal, scalar/dim green, map gold, subspace purple,
  // eigenvalue pink, polynomial orange, bad red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, s: C.GREEN, U: C.PURPLE_A, T: C.GOLD, bad: C.RED, hi: C.YELLOW, g: C.GREY_B };

  // Opacity of page i while a numeric prop pg crossfades between pages 0, 1, 2, ...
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
    const ws = parts.map(([s]) => measure(ctx, s, o));
    const W = ws.reduce((a, b) => a + b, 0);
    let x = o.align === 'left' ? cx : cx - W / 2;
    parts.forEach(([s, col], i) => { tx(ctx, s, x, y, Object.assign({}, o, { align: 'left', color: col || C.GREY_A })); x += ws[i]; });
    return W;
  }
  // Oblique projection of R^3 onto the stage: e1 toward the viewer (down-left), e2 right, e3 up.
  const proj3 = (O, S) => (x, y, z) => [O[0] - 0.5 * S * x + S * y, O[1] + 0.36 * S * x - S * z];
  // A filled polygon (a piece of a plane).
  function poly(ctx, pts, col, o = {}) {
    ctx.save(); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
    ctx.globalAlpha *= o.fillAlpha ?? 0.15; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.15;
    ctx.strokeStyle = col; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  }
  // The parallelogram {s a + t b : |s| <= ea, |t| <= eb} through the origin, projected by Pj.
  const sheet = (Pj, a, b, ea, eb) => [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([s, t]) =>
    Pj(s * ea * a[0] + t * eb * b[0], s * ea * a[1] + t * eb * b[1], s * ea * a[2] + t * eb * b[2]));
  // A row of n boxes ("dimension slots"); colFn(i) gives a colour for a filled slot or null for an empty one.
  function strip(ctx, x, y, n, colFn, o = {}) {
    const cw = o.cw ?? 36, ch = o.ch ?? 32, gap = o.gap ?? 5;
    for (let i = 0; i < n; i++) {
      const col = colFn(i), bx = x + i * (cw + gap);
      ctx.save();
      ctx.strokeStyle = col || C.GREY_D; ctx.lineWidth = col ? 1.8 : 1.2; ctx.setLineDash(col ? [] : [3, 3]);
      ctx.beginPath(); ctx.rect(bx, y, cw, ch); ctx.stroke();
      if (col) { ctx.globalAlpha *= o.fillAlpha ?? 0.3; ctx.fillStyle = col; ctx.fillRect(bx, y, cw, ch); }
      ctx.restore();
    }
    return x + n * (cw + gap) - gap;
  }
  // A translucent yellow band behind columns i0..i1 of a strip (inclusive), rows y0..y1.
  function band(ctx, x, cw, gap, i0, i1, y0, y1, a, col = K.hi) {
    if (i1 < i0) return;
    fade(ctx, a, () => {
      ctx.save(); ctx.globalAlpha *= 0.16; ctx.fillStyle = col;
      ctx.fillRect(x + i0 * (cw + gap) - 3, y0, (i1 - i0 + 1) * (cw + gap) - gap + 6, y1 - y0); ctx.restore();
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]);
      ctx.strokeRect(x + i0 * (cw + gap) - 3, y0, (i1 - i0 + 1) * (cw + gap) - gap + 6, y1 - y0); ctx.restore();
    });
  }
  // A red cross over a box.
  function cross(ctx, x, y, w, h, a = 1) {
    fade(ctx, a, () => { seg(ctx, x + 4, y + 4, x + w - 4, y + h - 4, K.bad, { width: 2.6 }); seg(ctx, x + w - 4, y + 4, x + 4, y + h - 4, K.bad, { width: 2.6 }); });
  }

  // ---------------------------------------------------------------- Scene 1: 2C.11-2C.13 pairwise bounds
  (function () {
    if (!document.getElementById('s-2c11-2c13-pairwise-grassmann')) return;
    const s = new Scene('#s-2c11-2c13-pairwise-grassmann');
    F.title(s, 'Exercises 2C.11-2C.13: dim(U ∩ W) ≥ dim U + dim W - dim V, used three times');
    const Pj = proj3([220, 290], 80);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1];
    const cases = [
      { n: 3, u: 2, w: 2, V: 'R^{3}' },
      { n: 6, u: 4, w: 4, V: 'C^{6}' },
      { n: 8, u: 3, w: 5, V: 'R^{8}' },
      { n: 9, u: 5, w: 5, V: 'R^{9}' },
    ];
    const cw = 40, gap = 6, rx = 425, rcx = 677;
    const L = F.layer(s, (ctx, p) => {
      // ---------- left: a low-dimensional picture
      panel(ctx, 30, 56, 380, 410, { color: C.GREY_D });
      const O = Pj(0, 0, 0);
      const twoPlanes = (xvec) => {
        poly(ctx, sheet(Pj, e1, e2, 1.3, 1.5), K.w, { fillAlpha: 0.13 });
        poly(ctx, sheet(Pj, e1, e3, 1.3, 1.3), K.U, { fillAlpha: 0.16 });
        seg(ctx, ...Pj(-1.75, 0, 0), ...Pj(1.75, 0, 0), K.hi, { width: 4 });
        tx(ctx, 'U', ...Pj(-1.1, 0, 1.55), { size: 17, color: K.U });
        tx(ctx, 'W', ...Pj(1.2, 1.75, 0), { size: 17, color: K.w });
        const q = Pj(1.75, 0, 0);
        tx(ctx, 'U ∩ W', q[0] - 6, q[1] + 18, { size: 15, color: K.hi, align: 'right' });
        if (xvec) { vec(ctx, ...O, ...Pj(1.2, 0, 0), K.hi, { width: 3.6, head: 12 }); tx(ctx, 'x ≠ 0', ...Pj(0.75, -0.55, 0.12), { size: 15, color: K.hi }); }
        dot(ctx, ...O, C.WHITE, 4);
      };
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, 'Two planes U, W through 0 in R^{3}', 220, 84, { size: 14.5, font: 'sans', color: C.GREY_A });
        twoPlanes(false);
        rowc(ctx, [['dim(U ∩ W) ≥ ', K.hi], ['2', K.U], [' + ', C.GREY_A], ['2', K.w], [' - ', C.GREY_A], ['3', K.s], [' = 1', K.hi]], 220, 448, { size: 15 });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        tx(ctx, 'A 2-dimensional piece of U ∩ W', 220, 84, { size: 14.5, font: 'sans', color: C.GREY_A });
        tx(ctx, '(drawn real; 2C.11 lives in C^{6})', 220, 106, { size: 13.5, font: 'sans', color: C.GREY_C });
        poly(ctx, sheet(Pj, e1, e2, 1.4, 1.6), K.hi, { fillAlpha: 0.09 });
        seg(ctx, ...Pj(0, -1.6, 0), ...Pj(0, 1.6, 0), C.GREY_C, { dash: [6, 5], width: 1.6 });
        tx(ctx, 'span(u_{1})', ...Pj(0, -1.5, 0.28), { size: 14, color: C.GREY_B });
        vec(ctx, ...O, ...Pj(0, 1.1, 0), K.v, { width: 3.2 }); tx(ctx, 'u_{1}', ...Pj(0, 1.05, 0.3), { size: 16, color: K.v });
        const q2 = Pj(1.1, 0.9, 0); vec(ctx, ...O, ...q2, K.v, { width: 3.2 }); tx(ctx, 'u_{2}', q2[0] + 12, q2[1] + 8, { size: 16, color: K.v, align: 'left' });
        dot(ctx, ...O, C.WHITE, 4);
        tx(ctx, 'u_{2} is off the line span(u_{1}), and', 220, 424, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'u_{1} is off span(u_{2}): neither is a multiple', 220, 446, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, pageA(p.pg, 2), () => {
        tx(ctx, 'The same count one size down: R^{3}', 220, 84, { size: 14.5, font: 'sans', color: C.GREY_A });
        seg(ctx, ...Pj(0, 0, -1.5), ...O, K.U, { width: 3, dash: [6, 5] });
        poly(ctx, sheet(Pj, e1, e2, 1.3, 1.5), K.w, { fillAlpha: 0.16 });
        seg(ctx, ...O, ...Pj(0, 0, 1.6), K.U, { width: 3.4 });
        tx(ctx, 'U (a line)', ...Pj(0, 0.62, 1.5), { size: 15, color: K.U });
        tx(ctx, 'W (a plane)', 300, 344, { size: 15, color: K.w, align: 'left' });
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, 'U ∩ W = {0}', O[0] - 12, O[1] + 20, { size: 15, color: K.hi, align: 'right' });
        rowc(ctx, [['1', K.U], [' + ', C.GREY_A], ['2', K.w], [' - ', C.GREY_A], ['3', K.s], [' = 0,  so  R^{3} = U ⊕ W', K.hi]], 220, 448, { size: 15 });
      });
      fade(ctx, pageA(p.pg, 3), () => {
        tx(ctx, 'A positive bound means a nonzero vector', 220, 84, { size: 14.5, font: 'sans', color: C.GREY_A });
        twoPlanes(true);
        tx(ctx, 'dim(U ∩ W) ≥ 1, while dim {0} = 0', 220, 448, { size: 15, font: 'sans', color: K.hi });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        tx(ctx, 'Two 5-element subsets of a 9-element set', 220, 84, { size: 14.5, font: 'sans', color: C.GREY_A });
        blob(ctx, 220, 270, 170, 140, C.GREY_B, { fillAlpha: 0.04 }); tx(ctx, 'S', 70, 160, { size: 17, color: C.GREY_A });
        blob(ctx, 160, 280, 100, 85, K.U, { fillAlpha: 0.12 }); tx(ctx, 'S_{1}', 120, 180, { size: 16, color: K.U });
        blob(ctx, 280, 280, 100, 85, K.w, { fillAlpha: 0.12 }); tx(ctx, 'S_{2}', 320, 180, { size: 16, color: K.w });
        [[105, 250], [140, 315], [175, 240], [125, 285]].forEach(q => dot(ctx, ...q, K.U, 6));
        [[300, 250], [265, 315], [335, 290], [290, 345]].forEach(q => dot(ctx, ...q, K.w, 6));
        dot(ctx, 220, 280, K.hi, 7);
        tx(ctx, 'shared', 220, 304, { size: 13.5, font: 'sans', color: K.hi });
        rowc(ctx, [['#(S_{1} ∩ S_{2}) ≥ ', K.hi], ['5', K.U], [' + ', C.GREY_A], ['5', K.w], [' - ', C.GREY_A], ['9', K.s], [' = 1', K.hi]], 220, 448, { size: 15 });
      });

      // ---------- right: the dimension count as slots
      panel(ctx, rx, 56, 505, 410, { title: 'Count dimensions: U and W must fit inside V', color: K.s });
      fade(ctx, (1 - pageA(p.pg, 4)) * (0.55 + 0.45 * p.f), () => {
        rowc(ctx, [['dim(U ∩ W)', K.hi], [' = ', C.GREY_A], ['dim U', K.U], [' + ', C.GREY_A], ['dim W', K.w], [' - ', C.GREY_A], ['dim(U + W)', C.GREY_B]], rcx, 104, { size: 15.5 });
        rowc(ctx, [['≥ ', C.GREY_A], ['dim U', K.U], [' + ', C.GREY_A], ['dim W', K.w], [' - ', C.GREY_A], ['dim V', K.s], ['   since dim(U + W) ≤ dim V (2.37)', C.GREY_B]], rcx, 132, { size: 15 });
      });
      fade(ctx, pageA(p.pg, 4), () => {
        rowc(ctx, [['#(S_{1} ∩ S_{2})', K.hi], [' = ', C.GREY_A], ['#S_{1}', K.U], [' + ', C.GREY_A], ['#S_{2}', K.w], [' - ', C.GREY_A], ['#(S_{1} ∪ S_{2})', C.GREY_B]], rcx, 104, { size: 15.5 });
        tx(ctx, 'and #(S_{1} ∪ S_{2}) ≤ #S, exactly as dim(U + W) ≤ dim V', rcx, 132, { size: 14, font: 'sans', color: C.GREY_B });
      });
      cases.forEach((c, i) => fade(ctx, pageA(p.pg, i), () => {
        const W = c.n * (cw + gap) - gap, x0 = rcx + 22 - W / 2, k = c.u + c.w - c.n;
        const rows = [['V = ' + c.V, 156, () => C.GREY_B], ['U', 202, j => (j < c.u ? K.U : null)], ['W', 248, j => (j >= c.n - c.w ? K.w : null)]];
        band(ctx, x0, cw, gap, c.n - c.w, c.u - 1, 196, 286, p.sh);
        rows.forEach(([lab, y, f]) => { tx(ctx, lab, x0 - 12, y + 17, { size: 15, color: f(c.n - 1) || f(0), align: 'right' }); strip(ctx, x0, y, c.n, f, { cw, gap, ch: 32 }); });
        const shared = k > 0 ? `at least ${k} slot${k > 1 ? 's' : ''} shared` : 'no slot shared: U and W tile V';
        tx(ctx, shared, x0 + W / 2, 306, { size: 14, font: 'sans', color: K.hi });
        const rel = i === 2 ? ' = ' : ' ≥ ';
        rowc(ctx, [['dim(U ∩ W)' + rel, K.hi], [String(c.u), K.U], [' + ', C.GREY_A], [String(c.w), K.w], [' - ', C.GREY_A], [String(c.n), K.s], [' = ' + k, K.hi]], rcx, 342, { size: 17 });
        const msg = [
          ['2 + 2 > 3: two planes in R^{3} must share a line', ''],
          ['a basis of U ∩ W has at least 2 vectors u_{1}, u_{2};', 'independent, so neither is a scalar multiple of the other'],
          ['here U + W = R^{8}, so the inequality is an equality:', 'U ∩ W = {0}, and R^{8} = U ⊕ W by 1.46'],
          ['dim(U ∩ W) ≥ 1 > 0 = dim {0},', 'so U ∩ W contains a nonzero vector'],
        ][i];
        tx(ctx, msg[0], rcx, 384, { size: 14, font: 'sans', color: C.GREY_A });
        if (msg[1]) tx(ctx, msg[1], rcx, 408, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'each slot stands for one dimension, not for a particular vector', rcx, 446, { size: 13, font: 'sans', color: C.GREY_C });
      }));
      fade(ctx, pageA(p.pg, 4), () => {
        const x0 = rcx - 200;
        const row = (y, n, a, b, lab) => {
          tx(ctx, lab, rcx, y - 40, { size: 14.5, font: 'sans', color: C.GREY_A });
          for (let j = 0; j < n; j++) {
            const inA = j < a, inB = j >= n - b, col = inA && inB ? K.hi : inA ? K.U : K.w;
            dot(ctx, x0 + 20 + j * 46, y, col, inA && inB ? 8 : 6.5);
          }
          seg(ctx, x0 + 12, y - 16, x0 + 28 + (a - 1) * 46, y - 16, K.U, { width: 3 }); tx(ctx, 'S_{1}', x0 - 8, y - 16, { size: 14.5, color: K.U, align: 'right' });
          seg(ctx, x0 + 12 + (n - b) * 46, y + 16, x0 + 28 + (n - 1) * 46, y + 16, K.w, { width: 3 }); tx(ctx, 'S_{2}', x0 - 8, y + 16, { size: 14.5, color: K.w, align: 'right' });
        };
        row(212, 8, 3, 5, '#S = 8, #S_{1} = 3, #S_{2} = 5, #(S_{1} ∪ S_{2}) = 8');
        tx(ctx, 'S_{1} ∩ S_{2} = ∅  (3 + 5 - 8 = 0)', rcx, 258, { size: 15, color: K.hi });
        row(348, 9, 5, 5, '#S = 9, #S_{1} = #S_{2} = 5');
        tx(ctx, 'one element shared  (5 + 5 - 9 = 1)', rcx, 394, { size: 15, color: K.hi });
        tx(ctx, 'dimension counts behave like element counts (book p. 48)', rcx, 440, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
    }, { pg: 0, f: 1, sh: 1 });
    const n = F.note(s, 'Since U + W ≤ V, Theorem 2.37 gives dim(U + W) ≤ dim V → dim(U ∩ W) ≥ dim U + dim W − dim V.');
    s.step('Rearrange Theorem 2.43: dim(U ∩ W) = dim U + dim W − dim(U + W)', t => {
      t.set(L, { sh: 0 }); t.to(L, { sh: 1 }, { dur: 0.9 });
      F.say(t, n, 'Since U + W ≤ V, Theorem 2.37 gives dim(U + W) ≤ dim V → dim(U ∩ W) ≥ dim U + dim W − dim V.');
    });
    s.step('2C.11 in C<sup>6</sup> (dim U = dim W = 4): dim(U ∩ W) ≥ 4 + 4 − 6 = 2', t => {
      t.to(L, { pg: 1, f: 0 }, { dur: 1 });
      F.say(t, n, 'Any basis of U ∩ W has ≥ 2 vectors; pick first two u_{1}, u_{2} → indep ⇒ neither is a multiple of the other.');
    });
    s.step('2C.12 in R<sup>8</sup> (dim U = 3, dim W = 5, U + W = R<sup>8</sup>): dim(U ∩ W) = 3 + 5 − 8 = 0', t => {
      t.to(L, { pg: 2 }, { dur: 1 });
      F.say(t, n, 'A 0-dimensional subspace has basis () and equals {0}; by Theorem 1.46, R^{8} = U ⊕ W.');
    });
    s.step('2C.13 in R<sup>9</sup> (dim U = dim W = 5): dim(U ∩ W) ≥ 5 + 5 − 9 = 1', t => {
      t.to(L, { pg: 3 }, { dur: 1 });
      F.say(t, n, 'Since dim {0} = 0, dim(U ∩ W) ≥ 1 forces U ∩ W ≠ {0}.');
    });
    s.step('Book p. 48 Set Analogy: #S = 8, #S<sub>1</sub> = 3, #S<sub>2</sub> = 5, #(S<sub>1</sub> U S<sub>2</sub>) = 8 ⇒ S<sub>1</sub> ∩ S<sub>2</sub> = ∅ set', t => {
      t.to(L, { pg: 4 }, { dur: 1 });
      F.say(t, n, 'And two 5-element subsets of a 9-element set must share ≥ 5 + 5 − 9 = 1 element.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 2C.14-2C.15 triple intersections
  (function () {
    if (!document.getElementById('s-2c14-2c15-triple-intersections')) return;
    const s = new Scene('#s-2c14-2c15-triple-intersections');
    F.title(s, 'Exercises 2C.14-2C.15: two rounds of the pairwise bound give the triple bound');
    // dim V = 10; V_1 = slots 0-6, V_2 = slots 3-9, U = V_1 ∩ V_2 = slots 3-6 (4 = 7 + 7 - 10);
    // V_3 has 7 slots but only 6 lie outside U, so it takes slot 3 as well.
    const cw = 32, gap = 4, x0 = 168;
    const in1 = j => j <= 6, in2 = j => j >= 3, inU = j => j >= 3 && j <= 6, in3 = j => j <= 3 || j >= 7;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 56, 520, 410, { title: 'Dimension slots in V, drawn for 2C.14 (dim V = 10)', color: K.s });
      const rows = [
        ['V  (10)', 92, () => C.GREY_B, 1],
        ['V_{1}  (7)', 136, j => (in1(j) ? K.v : null), 1],
        ['V_{2}  (7)', 180, j => (in2(j) ? K.w : null), 1],
        ['U = V_{1} ∩ V_{2}', 236, j => (inU(j) ? K.hi : null), p.u],
        ['V_{3}  (7)', 292, j => (in3(j) ? K.U : null), 1],
        ['U ∩ V_{3}', 348, j => (j === 3 ? K.hi : null), p.t],
      ];
      band(ctx, x0, cw, gap, 3, 6, 130, 218, p.u);
      band(ctx, x0, cw, gap, 3, 3, 230, 330 + 56 * p.t, p.v3);
      rows.forEach(([lab, y, f, a]) => fade(ctx, a, () => {
        tx(ctx, lab, x0 - 12, y + 17, { size: 14.5, color: f(3) || f(0) || C.GREY_B, align: 'right' });
        strip(ctx, x0, y, 10, f, { cw, gap, ch: 32 });
      }));
      fade(ctx, p.u * (1 - p.v3), () => {
        tx(ctx, 'V_{1} and V_{2} need 7 + 7 = 14 slots but V has 10:', 290, 412, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'at least 4 are shared, so dim U ≥ 4', 290, 434, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, p.v3 * (1 - p.t), () => {
        tx(ctx, 'only 10 - 4 = 6 slots lie outside U, and V_{3} needs 7:', 290, 412, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'at least 1 lands inside U', 290, 434, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, p.t * (1 - p.m), () => {
        tx(ctx, 'V_{1} ∩ V_{2} ∩ V_{3} = U ∩ V_{3} has dimension ≥ 1,', 290, 412, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'so it contains a nonzero vector', 290, 434, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, p.m, () => {
        tx(ctx, 'each new intersection gives up at most dim V slots;', 290, 412, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'the same count works for subsets of a set S', 290, 434, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, 1 - p.u, () => tx(ctx, 'U and U ∩ V_{3} are filled in by the two steps', 290, 424, { size: 14, font: 'sans', color: C.GREY_B }));

      // right: the algebra
      const rx = 565, cx = 747;
      panel(ctx, rx, 56, 365, 410, { title: 'Theorems 2.43 and 2.37, twice', color: K.T });
      fade(ctx, 0.55 + 0.45 * p.g, () => {
        rowc(ctx, [['2C.15:  ', C.GREY_B], ['d_{1} + d_{2} + d_{3}', K.s], [' > ', C.GREY_A], ['2 dim V', K.s]], cx, 100, { size: 15 });
        rowc(ctx, [['⇒  ', C.GREY_A], ['V_{1} ∩ V_{2} ∩ V_{3} ≠ {0}', K.hi]], cx, 124, { size: 15 });
        rowc(ctx, [['2C.14:  ', C.GREY_B], ['7 + 7 + 7 = 21 > 20 = 2 · 10', K.s]], cx, 152, { size: 15 });
      });
      seg(ctx, rx + 20, 172, rx + 345, 172, C.GREY_D, { width: 1 });
      fade(ctx, p.u, () => {
        tx(ctx, 'Step 1: V_{1} and V_{2}', cx, 194, { size: 13.5, font: 'sans', color: K.v });
        rowc(ctx, [['dim U', K.hi], [' ≥ ', C.GREY_A], ['d_{1} + d_{2} - dim V', C.GREY_A], [' = 4', K.s]], cx, 218, { size: 15 });
      });
      fade(ctx, p.v3, () => {
        tx(ctx, 'Step 2: U and V_{3}', cx, 248, { size: 13.5, font: 'sans', color: K.U });
        rowc(ctx, [['dim(U ∩ V_{3})', K.hi], [' ≥ ', C.GREY_A], ['dim U + d_{3} - dim V', C.GREY_A]], cx, 272, { size: 15 });
        rowc(ctx, [['≥ 4 + 7 - 10 = 1', K.s]], cx, 294, { size: 15 });
      });
      fade(ctx, p.t, () => {
        tx(ctx, 'Substitute Step 1 into Step 2', cx, 324, { size: 13.5, font: 'sans', color: K.hi });
        rowc(ctx, [['dim(V_{1} ∩ V_{2} ∩ V_{3})', K.hi], [' ≥', C.GREY_A]], cx, 348, { size: 15 });
        rowc(ctx, [['d_{1} + d_{2} + d_{3} - 2 dim V', C.GREY_A], ['  = 21 - 20 = 1', K.s]], cx, 370, { size: 15 });
      });
      fade(ctx, p.m, () => {
        seg(ctx, rx + 20, 388, rx + 345, 388, C.GREY_D, { width: 1 });
        rowc(ctx, [['dim(V_{1} ∩ ... ∩ V_{m})', K.hi], [' ≥ ', C.GREY_A], ['Σ d_{k} - (m - 1) dim V', K.s]], cx, 412, { size: 14.5 });
        rowc(ctx, [['#(S_{1} ∩ S_{2} ∩ S_{3})', K.hi], [' ≥ ', C.GREY_A], ['Σ #S_{k} - 2 #S', K.s]], cx, 440, { size: 14.5 });
      });
    }, { g: 1, u: 0, v3: 0, t: 0, m: 0 });
    const n = F.note(s, 'Notice 7 + 7 + 7 = 21 > 20 = 2 · 10 satisfies dim V_{1} + dim V_{2} + dim V_{3} > 2 dim V.');
    s.step('Prove general 2C.15 first (2C.14 is the special case dim V = 10, dim V<sub>1</sub> = dim V<sub>2</sub> = dim V<sub>3</sub> = 7)', t => {
      F.say(t, n, 'Notice 7 + 7 + 7 = 21 > 20 = 2 · 10 satisfies dim V_{1} + dim V_{2} + dim V_{3} > 2 dim V.');
    });
    s.step('Step 1: Apply 2.43 & 2.37 to V<sub>1</sub> and V<sub>2</sub> inside V', t => {
      t.to(L, { u: 1, g: 0 }, { dur: 1 });
      F.say(t, n, 'dim(V_{1} ∩ V_{2}) = dim V_{1} + dim V_{2} − dim(V_{1} + V_{2}) ≥ dim V_{1} + dim V_{2} − dim V.');
    });
    s.step('Step 2: Set U = V<sub>1</sub> ∩ V<sub>2</sub> (a subspace of V by 1C.10) and apply 2.43 & 2.37 to U and V<sub>3</sub>', t => {
      t.to(L, { v3: 1 }, { dur: 1 });
      F.say(t, n, 'dim(V_{1} ∩ V_{2} ∩ V_{3}) = dim(U ∩ V_{3}) = dim U + dim V_{3} − dim(U + V_{3}) ≥ dim U + dim V_{3} − dim V.');
    });
    s.step('Substitute Step 1 into Step 2: dim(V<sub>1</sub> ∩ V<sub>2</sub> ∩ V<sub>3</sub>) ≥ dim V<sub>1</sub> + dim V<sub>2</sub> + dim V<sub>3</sub> − 2 dim V', t => {
      t.to(L, { t: 1 }, { dur: 1 });
      F.say(t, n, 'When d_{1} + d_{2} + d_{3} > 2 dim V, the RHS is strictly positive (≥ 1), so V_{1} ∩ V_{2} ∩ V_{3} ≠ {0}.');
    });
    s.step('General m-subspace pattern by induction: dim(cap<sub>k=1</sub><sup>m</sup> V<sub>k</sub>) ≥ Σ<sub>k=1</sub><sup>m</sup> dim V<sub>k</sub> − (m − 1) dim V', t => {
      t.to(L, { m: 1 }, { dur: 1 });
      F.say(t, n, 'Mirrors De Morgan set bound #(S_{1} ∩ S_{2} ∩ S_{3}) ≥ #S_{1} + #S_{2} + #S_{3} − 2 #S for subsets of S.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 2C.16 U as an intersection of hyperplanes
  (function () {
    if (!document.getElementById('s-2c16-hyperplane-intersection')) return;
    const s = new Scene('#s-2c16-hyperplane-intersection');
    F.title(s, 'Exercise 2C.16: U is the intersection of n - m subspaces of dimension n - 1');
    // drawn case n = 3, m = 1: u_1 = e_3, w_1 = e_1, w_2 = e_2; H_1 = span(u_1, w_2), H_2 = span(u_1, w_1)
    const Pj = proj3([240, 288], 85);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1];
    const cw = 46, gap = 4, sx = 557;
    const basis = ['u_{1}', '...', 'u_{m}', 'w_{1}', 'w_{2}', '...', 'w_{n-m}'];
    const L = F.layer(s, (ctx, p) => {
      // ---------- left: n = 3, m = 1
      panel(ctx, 30, 56, 420, 410, { color: C.GREY_D });
      tx(ctx, 'Drawn for n = 3, m = 1 (two hyperplanes)', 240, 80, { size: 14.5, font: 'sans', color: C.GREY_A });
      const O = Pj(0, 0, 0), cH1 = K.w, cH2 = C.MAROON_A;
      fade(ctx, p.h, () => {
        poly(ctx, sheet(Pj, e2, e3, 1.45, 1.15), cH1, { fillAlpha: 0.12 });
        poly(ctx, sheet(Pj, e1, e3, 1.2, 1.15), cH2, { fillAlpha: 0.14 });
        const q1 = Pj(0, 1.45, -1.15), q2 = Pj(1.2, 0, 0.55);
        tx(ctx, 'H_{1} = span(u_{1}, w_{2})', q1[0] - 60, q1[1] + 20, { size: 14.5, color: cH1, align: 'left' });
        tx(ctx, 'H_{2} = span(u_{1}, w_{1})', q2[0] - 8, q2[1] + 4, { size: 14.5, color: cH2, align: 'right' });
      });
      // the line U
      const onU = p.inc > 0.5;
      seg(ctx, ...Pj(0, 0, -1.35), ...Pj(0, 0, 1.45), onU ? K.hi : K.U, { width: 3 + 2.5 * p.inc });
      const qU = Pj(0, 0, 1.45);
      tx(ctx, onU ? 'U = H_{1} ∩ H_{2}' : 'U = span(u_{1})', qU[0], qU[1] - 14, { size: 15, color: onU ? K.hi : K.U });
      vec(ctx, ...O, ...Pj(0, 0, 1), K.U, { width: 3.4 });
      fade(ctx, 1 - p.x, () => tx(ctx, 'u_{1}', ...Pj(0, 0.2, 0.7), { size: 16, color: K.U, align: 'left' }));
      fade(ctx, 1 - 0.5 * p.x, () => {
        const q1 = Pj(1, 0, 0), q2 = Pj(0, 1, 0);
        vec(ctx, ...O, ...q1, K.v, { width: 3 }); tx(ctx, 'w_{1}', q1[0] - 6, q1[1] + 16, { size: 16, color: K.v, align: 'right' });
        vec(ctx, ...O, ...q2, K.v, { width: 3 }); tx(ctx, 'w_{2}', q2[0] + 6, q2[1] + 16, { size: 16, color: K.v, align: 'left' });
      });
      dot(ctx, ...O, C.WHITE, 4);
      // a vector expanded on the full basis; membership in H_1, H_2 kills b_1, b_2
      fade(ctx, p.x, () => {
        const a = 1.2, b1 = 1.0 * (1 - p.k), b2 = 1.25 * (1 - p.k);
        const A = Pj(0, 0, a), B = Pj(b1, 0, a), V = Pj(b1, b2, a);
        if (b1 > 0.03) vec(ctx, ...A, ...B, K.v, { width: 2.2, dash: [5, 4], head: 8 });
        if (b2 > 0.03) vec(ctx, ...B, ...V, K.v, { width: 2.2, dash: [5, 4], head: 8 });
        fade(ctx, 1 - p.k * 1.6, () => {
          tx(ctx, 'a_{1}u_{1}', A[0] - 10, A[1] - 8, { size: 14, color: K.U, align: 'right' });
          tx(ctx, 'b_{1}w_{1}', (A[0] + B[0]) / 2 - 16, (A[1] + B[1]) / 2 + 16, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'b_{2}w_{2}', (B[0] + V[0]) / 2 + 24, (B[1] + V[1]) / 2 + 18, { size: 14, color: K.v });
        });
        dot(ctx, ...V, K.hi, 6.5);
        tx(ctx, 'v', V[0] + 10, V[1] - 10, { size: 17, color: K.hi, align: 'left' });
        fade(ctx, p.k, () => tx(ctx, 'v = a_{1}u_{1} lies on U', V[0] + 12, V[1] + 14, { size: 14.5, color: K.hi, align: 'left' }));
      });
      fade(ctx, 1 - p.h, () => {
        tx(ctx, 'u_{1} is a basis of U; extended by w_{1}, w_{2}', 240, 426, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'it becomes a basis of V = R^{3} (2.32)', 240, 448, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.h * (1 - p.x), () => {
        tx(ctx, 'each H_{j} drops one w_{j}: a plane, dim = 3 - 1 = 2', 240, 440, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, p.x, () => {
        tx(ctx, 'v in H_{1} forces b_{1} = 0; v in H_{2} forces b_{2} = 0', 240, 440, { size: 14, font: 'sans', color: p.k > 0.5 ? K.hi : C.GREY_A });
      });
      // ---------- right: the general case as lists
      panel(ctx, 465, 56, 465, 410, { title: 'General n and m: which basis vectors each list keeps', color: K.U });
      const colB = j => (j < 3 ? K.U : K.v);
      tx(ctx, 'basis', sx - 12, 112, { size: 15, color: C.GREY_A, align: 'right' });
      slots(ctx, sx, 94, basis, { cw, gap, ch: 34, color: colB, textColor: colB, size: 14 });
      tx(ctx, 'length n', sx + 3.5 * (cw + gap) - gap / 2, 144, { size: 13.5, font: 'sans', color: C.GREY_B });
      const hrows = [['H_{1}', 3, 168], ['H_{2}', 4, 212], ['H_{n-m}', 6, 270]];
      fade(ctx, p.h, () => {
        band(ctx, sx, cw, gap, 0, 2, 162, 310, p.inc, K.U);
        hrows.forEach(([lab, drop, y]) => {
          tx(ctx, lab, sx - 12, y + 18, { size: 15, color: lab === 'H_{2}' ? C.MAROON_A : K.w, align: 'right' });
          slots(ctx, sx, y, basis, { cw, gap, ch: 34, color: j => (j === drop ? C.GREY_D : colB(j)), textColor: j => (j === drop ? C.GREY_C : colB(j)), size: 14 });
          cross(ctx, sx + drop * (cw + gap), y, cw, 34);
        });
        tx(ctx, '...', sx + 3.5 * (cw + gap), 260, { size: 16, color: C.GREY_B });
        fade(ctx, 1 - p.inc, () => tx(ctx, 'H_{j} keeps every basis vector except w_{j}: dim H_{j} = n - 1', 697, 332, { size: 14, font: 'sans', color: C.GREY_A }));
        fade(ctx, p.inc, () => tx(ctx, 'u_{1}, ..., u_{m} sit in every H_{j}, so U ⊆ H_{1} ∩ ... ∩ H_{n-m}', 697, 332, { size: 14, font: 'sans', color: K.U }));
      });
      fade(ctx, p.x, () => {
        tx(ctx, 'v', sx - 12, 374, { size: 16, color: K.hi, align: 'right' });
        const bs = ['b_{1}', 'b_{2}', '...', 'b_{n-m}'], zs = ['0', '0', '...', '0'];
        slots(ctx, sx, 356, ['a_{1}', '...', 'a_{m}'], { cw, gap, ch: 34, color: K.U, textColor: K.U, size: 14 });
        const bx = sx + 3 * (cw + gap);
        fade(ctx, 1 - p.k, () => slots(ctx, bx, 356, bs, { cw, gap, ch: 34, color: K.v, textColor: K.v, size: 14 }));
        fade(ctx, p.k, () => slots(ctx, bx, 356, zs, { cw, gap, ch: 34, color: K.hi, textColor: K.hi, size: 15, fill: K.hi }));
        fade(ctx, 1 - p.k, () => tx(ctx, 'coefficients of v on the full basis are unique (2.28)', 697, 414, { size: 14, font: 'sans', color: C.GREY_A }));
        fade(ctx, p.k, () => {
          tx(ctx, 'v in H_{j} also has an expansion with 0 · w_{j}, so b_{j} = 0', 697, 414, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'v = a_{1}u_{1} + ... + a_{m}u_{m} ∈ U', 697, 440, { size: 15, color: K.hi });
        });
      });
    }, { h: 0, inc: 0, x: 0, k: 0 });
    const n = F.note(s, 'Pick basis u_{1}.u_{m} of U (empty list if m = 0) and extend via 2.32 to basis u_{1}.u_{m}, w_{1}.w_{n−m} of V.');
    s.step('2C.16 Setup: dim U = m &lt; n = dim V, so n − m ≥ 1', t => {
      F.say(t, n, 'Pick basis u_{1}.u_{m} of U (empty list if m = 0) and extend via 2.32 to basis u_{1}.u_{m}, w_{1}.w_{n−m} of V.');
    });
    s.step('For each j ∈ {1, …, n − m}, define H<sub>j</sub> = span(u<sub>1</sub>.u<sub>m</sub>, w<sub>1</sub>.w<sub>j−1</sub>, w<sub>j+1</sub>.w<sub>n−m</sub>)', t => {
      t.to(L, { h: 1 }, { dur: 1 });
      F.say(t, n, 'Sublist of a basis is linearly independent and spans H_{j}, with length n − 1, so dim H_{j} = n − 1.');
    });
    s.step('Inclusion 1 (U ⊆ cap<sub>j=1</sub><sup>n−m</sup> H<sub>j</sub>): every H<sub>j</sub> contains u<sub>1</sub>.u<sub>m</sub>, hence contains U', t => {
      t.to(L, { inc: 1 }, { dur: 0.8 });
      F.say(t, n, 'Therefore U ⊆ H_{1} ∩ H_{2} cap … ∩H_{n−m}.');
    });
    s.step('Inclusion 2 (∩H<sub>j</sub> ⊆ U): expand any v ∈ ∩ H<sub>j</sub> uniquely on full basis (2.28)', t => {
      t.to(L, { x: 1 }, { dur: 0.9 });
      F.say(t, n, 'v = a_{1} u_{1} + ⋯ + a_{m} u_{m} + b_{1} w_{1} + ⋯ + b_{n−m} w_{n−m}.');
    });
    s.step('For each j, v ∈ H<sub>j</sub> also has an expansion with 0 · w<sub>j</sub>; uniqueness (2.28) forces b<sub>j</sub> = 0', t => {
      t.to(L, { k: 1 }, { dur: 1.3 });
      F.say(t, n, 'Hence v = a_{1} u_{1} + ⋯ + a_{m} u_{m} ∈ U → cap_{j=1}^{n−m} H_{j} = U.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 2C.17-2C.18 subadditivity, 1D direct sum
  (function () {
    if (!document.getElementById('s-2c17-2c18-subadditivity-1d-decomp')) return;
    const s = new Scene('#s-2c17-2c18-subadditivity-1d-decomp');
    F.title(s, 'Exercises 2C.17-2C.18: concatenated bases bound dim of a sum; a basis splits V into lines');
    const Pj = proj3([240, 292], 90), Pk = proj3([240, 282], 105);
    const e1 = [1, 0, 0], e2 = [0, 1, 0], e3 = [0, 0, 1];
    const add = (...vs) => vs.reduce((a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
    const sc = (k, v) => v.map(c => k * c);
    // 2C.17 drawn: V_1 = span(e_1, e_2), V_2 = span(e_2, e_3), V_3 = span(e_1 + e_3)
    const v1 = add(sc(0.8, e1), sc(0.6, e2)), v2 = add(sc(0.5, e2), sc(0.7, e3)), v3 = sc(0.4, [1, 0, 1]);
    const s1 = v1, s2 = add(v1, v2), s3 = add(v1, v2, v3);  // (1.2, 1.1, 1.1)
    // 2C.18 drawn: basis b_1 = e_1, b_2 = (0, 1, 0.3), b_3 = (0, -0.4, 1); v = 0.9 b_1 + b_2 + b_3
    const B = [[1, 0, 0], [0, 1, 0.3], [0, -0.4, 1]], cB = [K.v, K.w, K.U];
    const a = [0.9, 1, 1];
    const cw = 62, gap = 6, sx = 552, cx = 697;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 56, 420, 410, { color: C.GREY_D });
      const O = Pj(0, 0, 0), P = v => Pj(...v);
      // ---------- 2C.17 picture
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, 'Drawn: V_{1} = span(e_{1}, e_{2}), V_{2} = span(e_{2}, e_{3}),', 240, 80, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'V_{3} = span(e_{1} + e_{3}) in R^{3}', 240, 102, { size: 14, font: 'sans', color: C.GREY_A });
        poly(ctx, sheet(Pj, e1, e2, 1.25, 1.45), K.v, { fillAlpha: 0.1 });
        poly(ctx, sheet(Pj, e2, e3, 1.45, 1.25), K.w, { fillAlpha: 0.1 });
        seg(ctx, ...Pj(-1.3, 0, -1.3), ...Pj(1.3, 0, 1.3), K.U, { width: 2.6 });
        const l1 = Pj(1.25, -1.45, 0), l2 = Pj(0, 1.45, 1.25), l3 = Pj(-1.3, 0, -1.3);
        tx(ctx, 'V_{1}', l1[0] + 4, l1[1] + 16, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'V_{2}', l2[0] + 8, l2[1] + 4, { size: 15, color: K.w, align: 'left' });
        tx(ctx, 'V_{3}', l3[0] + 8, l3[1] + 6, { size: 15, color: K.U, align: 'left' });
        fade(ctx, 1 - 0.65 * p.sp + 0.65 * p.tr, () => {
          const hw = p.tr > 0.5 ? 4 : 3, q1 = P(e1), q2 = P(e2), q3 = P(e3), q4 = Pj(1, 0, 1);
          vec(ctx, ...O, ...q1, p.tr > 0.5 ? K.hi : K.v, { width: hw }); tx(ctx, 'e_{1}', q1[0] - 4, q1[1] + 18, { size: 15, color: p.tr > 0.5 ? K.hi : K.v, align: 'right' });
          vec(ctx, ...O, ...q2, p.tr > 0.5 ? K.hi : K.v, { width: hw }); tx(ctx, 'e_{2}', q2[0] + 4, q2[1] - 12, { size: 15, color: p.tr > 0.5 ? K.hi : K.v, align: 'left' });
          vec(ctx, ...O, ...q3, p.tr > 0.5 ? K.hi : K.w, { width: hw }); tx(ctx, 'e_{3}', q3[0] + 8, q3[1] - 4, { size: 15, color: p.tr > 0.5 ? K.hi : K.w, align: 'left' });
          fade(ctx, 1 - 0.7 * p.tr, () => { vec(ctx, ...O, ...q4, K.U, { width: 2.6 }); tx(ctx, 'e_{1} + e_{3}', q4[0] - 8, q4[1] + 10, { size: 14.5, color: K.U, align: 'right' }); });
        });
        fade(ctx, p.sp * (1 - 0.6 * p.tr), () => {
          vec(ctx, ...O, ...P(s1), K.v, { width: 2.6 });
          vec(ctx, ...P(s1), ...P(s2), K.w, { width: 2.6 });
          vec(ctx, ...P(s2), ...P(s3), K.U, { width: 2.6 });
          vec(ctx, ...O, ...P(s3), K.hi, { width: 3.2 });
          const q = P(s3);
          tx(ctx, 'v_{1} + v_{2} + v_{3}', q[0] + 10, q[1] - 10, { size: 15, color: K.hi, align: 'left' });
          const m1 = Pj(0.4, 0.3, 0), m2 = P(add(s1, sc(0.5, v2))), m3 = P(add(s2, sc(0.5, v3)));
          tx(ctx, 'v_{1}', m1[0] + 2, m1[1] + 18, { size: 14.5, color: K.v });
          tx(ctx, 'v_{2}', m2[0] + 10, m2[1] + 4, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, 'v_{3}', m3[0] + 10, m3[1] + 2, { size: 14.5, color: K.U, align: 'left' });
        });
        dot(ctx, ...O, C.WHITE, 4);
        fade(ctx, p.tr, () => tx(ctx, 'V_{1} + V_{2} + V_{3} = R^{3}: dim 3 ≤ 2 + 2 + 1 = 5', 240, 446, { size: 14.5, color: K.hi }));
      });
      // ---------- 2C.18 picture
      fade(ctx, pageA(p.pg, 1), () => {
        const Q = v => Pk(...v), O = Pk(0, 0, 0), P = Q;
        tx(ctx, 'Drawn for n = 3: V_{k} = span(v_{k}) is a line', 240, 80, { size: 14.5, font: 'sans', color: C.GREY_A });
        B.forEach((b, k) => {
          seg(ctx, ...Q(sc(-1.4, b)), ...Q(sc(1.6, b)), cB[k], { width: 2, dash: [6, 4] });
          vec(ctx, ...O, ...Q(b), cB[k], { width: 3.2 });
        });
        const t1 = Q(B[0]), t2 = Q(B[1]), t3 = Q(B[2]), L1 = Q(sc(1.75, B[0])), L2 = Q(sc(1.6, B[1])), L3 = Q(sc(1.6, B[2]));
        tx(ctx, 'v_{1}', t1[0] + 12, t1[1] + 12, { size: 16, color: cB[0], align: 'left' });
        tx(ctx, 'v_{2}', t2[0], t2[1] + 20, { size: 16, color: cB[1] });
        tx(ctx, 'v_{3}', t3[0] - 10, t3[1], { size: 16, color: cB[2], align: 'right' });
        tx(ctx, 'V_{1}', L1[0], L1[1] + 6, { size: 15, color: cB[0] });
        tx(ctx, 'V_{2}', L2[0], L2[1] - 16, { size: 15, color: cB[1] });
        tx(ctx, 'V_{3}', L3[0] - 12, L3[1], { size: 15, color: cB[2], align: 'right' });
        fade(ctx, p.ds, () => {
          const q1 = P(sc(a[0], B[0])), q2 = P(add(sc(a[0], B[0]), sc(a[1], B[1]))), q3 = P(add(sc(a[0], B[0]), sc(a[1], B[1]), sc(a[2], B[2])));
          vec(ctx, ...O, ...q1, cB[0], { width: 2.4, dash: [5, 3] });
          vec(ctx, ...q1, ...q2, cB[1], { width: 2.4, dash: [5, 3] });
          vec(ctx, ...q2, ...q3, cB[2], { width: 2.4, dash: [5, 3] });
          vec(ctx, ...O, ...q3, K.hi, { width: 3.2 });
          tx(ctx, 'v = 0.9v_{1} + v_{2} + v_{3}', q3[0] + 10, q3[1] - 8, { size: 14.5, color: K.hi, align: 'left' });
          tx(ctx, 'one piece from each V_{k}', 240, 452, { size: 14.5, font: 'sans', color: K.hi });
        });
        dot(ctx, ...O, C.WHITE, 4);
      });

      // ---------- right panel
      panel(ctx, 465, 56, 465, 410, { color: K.s });
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, '2C.17: concatenate one basis of each V_{k}', cx, 76, { size: 14.5, font: 'sans', color: K.s, bold: true });
        const cB1 = K.v, cB2 = K.w, cB3 = K.U;
        const rows = [['B_{1}', ['e_{1}', 'e_{2}'], cB1, 98], ['B_{2}', ['e_{2}', 'e_{3}'], cB2, 140], ['B_{3}', ['e_{1} + e_{3}'], cB3, 182]];
        rows.forEach(([lab, vals, col, y]) => {
          tx(ctx, lab, sx - 12, y + 17, { size: 15, color: col, align: 'right' });
          slots(ctx, sx, y, vals, { cw, gap, ch: 32, color: col, textColor: col, size: 14 });
          tx(ctx, 'd = ' + vals.length, sx + 2 * (cw + gap) + 16, y + 17, { size: 14, color: K.s, align: 'left' });
        });
        vec(ctx, cx, 222, cx, 244, C.GREY_B, { width: 2, head: 8 });
        const Lv = ['e_{1}', 'e_{2}', 'e_{2}', 'e_{3}', 'e_{1} + e_{3}'], Lc = [cB1, cB1, cB2, cB2, cB3];
        tx(ctx, 'L', sx - 12, 268, { size: 16, color: C.WHITE, align: 'right' });
        slots(ctx, sx, 251, Lv, { cw, gap, ch: 34, color: i => Lc[i], textColor: i => Lc[i], size: 14 });
        cross(ctx, sx + 2 * (cw + gap), 251, cw, 34, p.tr);
        cross(ctx, sx + 4 * (cw + gap), 251, cw, 34, p.tr);
        tx(ctx, 'length of L = 2 + 2 + 1 = d_{1} + d_{2} + d_{3} = 5', cx, 304, { size: 14.5, color: K.s });
        fade(ctx, p.sp * (1 - 0.5 * p.tr), () => {
          rowc(ctx, [['(0.8e_{1} + 0.6e_{2})', cB1], [' + ', C.GREY_A], ['(0.5e_{2} + 0.7e_{3})', cB2], [' + ', C.GREY_A], ['0.4(e_{1} + e_{3})', cB3]], cx, 336, { size: 14.5 });
          tx(ctx, 'every v_{1} + v_{2} + v_{3} is a combination of L, so L spans', cx, 360, { size: 14, font: 'sans', color: C.GREY_A });
        });
        fade(ctx, p.tr, () => {
          tx(ctx, '2.30 deletes each entry in the span of earlier ones:', cx, 394, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'basis (e_{1}, e_{2}, e_{3}) of the sum, length 3 ≤ 5', cx, 418, { size: 14.5, color: K.hi });
          tx(ctx, 'in general dim(V_{1} + ... + V_{m}) ≤ d_{1} + ... + d_{m}', cx, 444, { size: 14.5, color: K.hi });
        });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        tx(ctx, '2C.18: one line per basis vector', cx, 76, { size: 14.5, font: 'sans', color: K.s, bold: true });
        tx(ctx, 'basis', sx - 12, 115, { size: 15, color: C.GREY_A, align: 'right' });
        slots(ctx, sx, 98, ['v_{1}', 'v_{2}', '...', 'v_{n}'], { cw, gap, ch: 34, color: i => [K.v, K.w, C.GREY_B, K.U][i], textColor: i => [K.v, K.w, C.GREY_B, K.U][i] });
        ['V_{1} = span(v_{1})', 'V_{2} = span(v_{2})', '...', 'V_{n} = span(v_{n})'].forEach((l, i) => {
          const col = [K.v, K.w, C.GREY_B, K.U][i];
          tx(ctx, l, cx - 60, 166 + i * 26, { size: 15, color: col });
          if (i !== 2) tx(ctx, 'dim 1', cx + 90, 166 + i * 26, { size: 14.5, color: K.s });
        });
        tx(ctx, 'v_{k} ≠ 0, so (v_{k}) is a basis of V_{k}', cx, 276, { size: 14, font: 'sans', color: C.GREY_A });
        fade(ctx, p.ds, () => {
          seg(ctx, 485, 296, 910, 296, C.GREY_D, { width: 1 });
          tx(ctx, 'sum: every v = a_{1}v_{1} + ... + a_{n}v_{n}, so V = V_{1} + ... + V_{n}', cx, 322, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'directness: u_{k} = a_{k}v_{k} in V_{k} and', cx, 354, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'u_{1} + ... + u_{n} = 0  ⇒  a_{1} = ... = a_{n} = 0', cx, 378, { size: 15, color: C.GREY_A });
          tx(ctx, 'by independence, so every u_{k} = 0', cx, 402, { size: 14, font: 'sans', color: C.GREY_A });
          tx(ctx, 'V = V_{1} ⊕ ... ⊕ V_{n}  (1.45)', cx, 438, { size: 16, color: K.hi });
        });
      });
    }, { pg: 0, sp: 0, tr: 0, ds: 0 });
    const n = F.note(s, 'Concatenated list L = (B_{1}, …, B_{m}) has finite length d_{1} + ⋯ + d_{m}.');
    s.step('2C.17 Proof 1 (Direct Concatenation): pick basis B<sub>k</sub> of length d<sub>k</sub> = dim V<sub>k</sub> for each k = 1, …, m', t => {
      F.say(t, n, 'Concatenated list L = (B_{1}, …, B_{m}) has finite length d_{1} + ⋯ + d_{m}.');
    });
    s.step('2C.17 Every v<sub>1</sub> + ⋯ + v<sub>m</sub> expands into L, and every entry of L lies in V<sub>1</sub> + ⋯ + V<sub>m</sub>', t => {
      t.to(L, { sp: 1 }, { dur: 1 });
      F.say(t, n, 'So L spans V_{1} + ⋯ + V_{m} → V_{1} + ⋯ + V_{m} is finite-dimensional (2.9).');
    });
    s.step('2C.17 By Theorem 2.30 (or 2.22 applied to a basis of the sum), dim(V<sub>1</sub> + ⋯ + V<sub>m</sub>) ≤ length of L = dim V<sub>1</sub> + ⋯ + dim V<sub>m</sub>', t => {
      t.to(L, { tr: 1 }, { dur: 1 });
      F.say(t, n, '(Proof 2: induction on m using Theorem 2.43 and −dim(cap) ≤ 0 works too.)');
    });
    s.step('2C.18 Given dim V = n ≥ 1, pick any basis v<sub>1</sub>, …, v<sub>n</sub> of V and set V<sub>k</sub> = span(v<sub>k</sub>) for k = 1, …, n', t => {
      t.to(L, { pg: 1 }, { dur: 1 });
      F.say(t, n, 'Each v_{k} ≠ 0 is a length-1 basis of V_{k}, so dim V_{k} = 1.');
    });
    s.step('2C.18 Span of v<sub>1</sub>.v<sub>n</sub> gives V = V<sub>1</sub> + ⋯ + V<sub>n</sub>; if u<sub>1</sub> + ⋯ + u<sub>n</sub> = sum a<sub>k</sub> v<sub>k</sub> = 0, independence forces every a<sub>k</sub> = 0', t => {
      t.to(L, { ds: 1 }, { dur: 1 });
      F.say(t, n, 'By Theorem 1.45, V = V_{1} ⊕ ⋯ ⊕ V_{n}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 2C.19-2C.20 three subspaces
  (function () {
    if (!document.getElementById('s-2c19-2c20-three-subspace-formulas')) return;
    const s = new Scene('#s-2c19-2c20-three-subspace-formulas');
    F.title(s, 'Exercises 2C.19-2C.20: three lines in F^2 break inclusion-exclusion; an averaged formula is exact');
    const P = plane({ x: 40, y: 70, w: 360, h: 360, xr: [-2.6, 2.6], yr: [-2.6, 2.6], ticks: { x: [-2, -1, 1, 2], y: [-2, -1, 1, 2] } });
    const lineThru = (ctx, d, col, o = {}) => {
      ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
      seg(ctx, P.X(-5 * d[0]), P.Y(-5 * d[1]), P.X(5 * d[0]), P.Y(5 * d[1]), col, o); ctx.restore();
    };
    const c1 = K.v, c2 = K.w, c3 = K.U, cx = 677;
    const L = F.layer(s, (ctx, p) => {
      // ---------- left: V_1 = x-axis, V_2 = y-axis, V_3 = {y = x}
      fade(ctx, p.sum, () => { ctx.save(); ctx.globalAlpha *= 0.09; ctx.fillStyle = K.v; ctx.fillRect(P.x, P.y, P.w, P.h); ctx.restore(); });
      P.draw(ctx);
      lineThru(ctx, [1, 0], c1, { width: 3 });
      lineThru(ctx, [0, 1], c2, { width: 3 });
      lineThru(ctx, [1, 1], p.sum > 0.5 ? K.hi : c3, { width: 3 + 1.5 * p.sum });
      vec(ctx, P.X(0), P.Y(0), P.X(1), P.Y(0), c1, { width: 3.2 }); vec(ctx, P.X(0), P.Y(0), P.X(0), P.Y(1), c2, { width: 3.2 });
      vec(ctx, P.X(0), P.Y(0), P.X(1), P.Y(1), p.sum > 0.5 ? K.hi : c3, { width: 3.2 });
      tx(ctx, 'V_{1} = span(1, 0)', P.X(2.5), P.Y(0) - 14, { size: 14.5, color: c1, align: 'right' });
      tx(ctx, 'V_{2} = span(0, 1)', P.X(0) - 8, P.Y(2.45), { size: 14.5, color: c2, align: 'right' });
      tx(ctx, 'V_{3} = span(1, 1)', P.X(2.2) - 8, P.Y(2.2), { size: 14.5, color: p.sum > 0.5 ? K.hi : c3, align: 'right' });
      dot(ctx, P.X(0), P.Y(0), K.bad, 5.5);
      tx(ctx, 'every pairwise ∩ is {0}', P.X(0.15), P.Y(-1.2), { size: 14, font: 'sans', color: K.bad, align: 'left' });
      fade(ctx, p.sum, () => {
        tx(ctx, 'V_{1} + V_{2} = F^{2} (shaded)', P.X(0.15), P.Y(-1.75), { size: 14, color: K.v, align: 'left' });
        tx(ctx, '(V_{1} + V_{2}) ∩ V_{3} = V_{3}', P.X(0.15), P.Y(-2.2), { size: 14, color: K.hi, align: 'left' });
      });
      tx(ctx, 'drawn in R^{2}; F^{2} behaves the same', 220, 456, { size: 13.5, font: 'sans', color: C.GREY_C });

      // ---------- right
      panel(ctx, 425, 56, 505, 410, { color: K.s });
      fade(ctx, pageA(p.pg, 0), () => {
        tx(ctx, 'Inclusion-exclusion for three finite sets', cx, 78, { size: 14.5, font: 'sans', color: K.s, bold: true });
        blob(ctx, cx - 36, 150, 56, 56, c1, { fillAlpha: 0.1 }); blob(ctx, cx + 36, 150, 56, 56, c2, { fillAlpha: 0.1 }); blob(ctx, cx, 205, 56, 56, c3, { fillAlpha: 0.1 });
        tx(ctx, 'S_{1}', cx - 110, 130, { size: 15, color: c1 }); tx(ctx, 'S_{2}', cx + 110, 130, { size: 15, color: c2 }); tx(ctx, 'S_{3}', cx + 78, 246, { size: 15, color: c3 });
        tx(ctx, '#(S_{1} ∪ S_{2} ∪ S_{3}) = Σ #S_{i} - Σ #(S_{i} ∩ S_{j})', cx, 296, { size: 15, color: C.GREY_A });
        tx(ctx, '+ #(S_{1} ∩ S_{2} ∩ S_{3})', cx + 60, 320, { size: 15, color: C.GREY_A });
        tx(ctx, 'replace # by dim and ∪ by +: the guess of 2C.19', cx, 356, { size: 14, font: 'sans', color: K.hi });
        tx(ctx, 'dim(V_{1} + V_{2} + V_{3}) =? Σ dim V_{i} - Σ dim(V_{i} ∩ V_{j})', cx, 386, { size: 15, color: K.hi });
        tx(ctx, '+ dim(V_{1} ∩ V_{2} ∩ V_{3})', cx + 60, 410, { size: 15, color: K.hi });
      });
      fade(ctx, pageA(p.pg, 1), () => {
        tx(ctx, '2C.19: test the guess on the three lines', cx, 78, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        tx(ctx, 'left side', cx, 112, { size: 13.5, font: 'sans', color: C.GREY_B });
        rowc(ctx, [['dim(V_{1} + V_{2} + V_{3}) = dim F^{2} = ', C.GREY_A], ['2', K.hi]], cx, 136, { size: 16 });
        tx(ctx, 'right side', cx, 172, { size: 13.5, font: 'sans', color: C.GREY_B });
        rowc(ctx, [['1 + 1 + 1', K.s], [' - ', C.GREY_A], ['(0 + 0 + 0)', K.bad], [' + ', C.GREY_A], ['0', K.bad], [' = ', C.GREY_A], ['3', K.bad]], cx, 196, { size: 16 });
        rowc(ctx, [['2 ≠ 3', K.bad]], cx, 232, { size: 20 });
        seg(ctx, 445, 258, 910, 258, C.GREY_D, { width: 1 });
        tx(ctx, 'the set formula uses S_{3} ∩ (S_{1} ∪ S_{2}) = (S_{3} ∩ S_{1}) ∪ (S_{3} ∩ S_{2});', cx, 286, { size: 14, font: 'sans', color: C.GREY_A });
        tx(ctx, 'for subspaces the analogue fails:', cx, 310, { size: 14, font: 'sans', color: C.GREY_A });
        rowc(ctx, [['(V_{1} + V_{2}) ∩ V_{3} = V_{3}', K.hi], ['   but   ', C.GREY_B], ['(V_{1} ∩ V_{3}) + (V_{2} ∩ V_{3}) = {0}', K.bad]], cx, 344, { size: 14.5 });
        tx(ctx, 'a line inside the plane V_{1} + V_{2} need not lie in V_{1} or in V_{2}', cx, 380, { size: 14, font: 'sans', color: C.GREY_A });
      });
      fade(ctx, pageA(p.pg, 2), () => {
        tx(ctx, '2C.20: Theorem 2.43 twice, three ways (D = dim(V_{1} + V_{2} + V_{3}))', cx, 78, { size: 14, font: 'sans', color: K.s });
        const eqr = (y, lab, i, j, k, show) => fade(ctx, show, () => {
          tx(ctx, lab, 445, y, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          rowc(ctx, [['D = ', C.GREY_A], ['d_{1} + d_{2} + d_{3}', K.s], [' - ', C.GREY_A], [`dim(V_{${i}} ∩ V_{${j}})`, K.bad], [' - ', C.GREY_A], [`dim((V_{${i}} + V_{${j}}) ∩ V_{${k}})`, K.hi]], 445, y + 24, { size: 15, align: 'left' });
          rowc(ctx, [['check: 2 = 3 - ', C.GREY_C], ['0', K.bad], [' - ', C.GREY_C], ['1', K.hi]], 790, y, { size: 14, align: 'left', font: 'sans' });
        });
        eqr(106, 'grouping (V_{1} + V_{2}) + V_{3}', 1, 2, 3, p.a);
        eqr(164, 'grouping (V_{1} + V_{3}) + V_{2}', 1, 3, 2, p.b);
        eqr(222, 'grouping (V_{2} + V_{3}) + V_{1}', 2, 3, 1, p.b);
        fade(ctx, p.c, () => {
          seg(ctx, 445, 278, 910, 278, C.GREY_D, { width: 1 });
          tx(ctx, 'add the three and divide by 3:', 445, 300, { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
          rowc(ctx, [['D = ', C.GREY_A], ['Σ d_{k}', K.s], [' - ', C.GREY_A], ['(1/3) Σ dim(V_{i} ∩ V_{j})', K.bad]], cx, 330, { size: 15.5 });
          rowc(ctx, [['- ', C.GREY_A], ['(1/3) Σ dim((V_{i} + V_{j}) ∩ V_{k})', K.hi]], cx + 40, 358, { size: 15.5 });
          tx(ctx, 'sums over the pairs {i, j}, with k the remaining index', cx, 384, { size: 13.5, font: 'sans', color: C.GREY_B });
          rowc(ctx, [['on the lines of 2C.19:  ', C.GREY_B], ['3', K.s], [' - ', C.GREY_A], ['0/3', K.bad], [' - ', C.GREY_A], ['(1 + 1 + 1)/3', K.hi], [' = 2', C.WHITE]], cx, 424, { size: 16 });
        });
      });
    }, { pg: 0, sum: 0, a: 0, b: 0, c: 0 });
    const n = F.note(s, 'Replacing # by dim and U by + predicts the conjectured formula in 2C.19.');
    s.step('2C.19 Motivation: for 3 finite sets, #(S<sub>1</sub> U S<sub>2</sub> U S<sub>3</sub>) = sum #S<sub>i</sub> − sum #(S<sub>i</sub> ∩ S<sub>j</sub>) + #(S<sub>1</sub> ∩ S<sub>2</sub> ∩ S<sub>3</sub>)', t => {
      F.say(t, n, 'Replacing # by dim and U by + predicts the conjectured formula in 2C.19.');
    });
    s.step('2C.19 Why it fails: subspace intersection does not distribute over subspace sum', t => {
      t.to(L, { pg: 1, sum: 1 }, { dur: 1 });
      F.say(t, n, 'In F^{2}, V_{1}=span(1,0), V_{2}=span(0,1), V_{3}=span(1,1): dim(V_{1}+V_{2}+V_{3}) = 2, yet the formula gives 3.');
    });
    s.step('2C.20 Exact formula derivation: apply Theorem 2.43 twice to (V<sub>1</sub> + V<sub>2</sub>) + V<sub>3</sub>', t => {
      t.to(L, { pg: 2, a: 1 }, { dur: 1 });
      F.say(t, n, 'dim(V_{1}+V_{2}+V_{3}) = d_{1} + d_{2} + d_{3} − dim(V_{1} ∩ V_{2}) − dim((V_{1}+V_{2}) ∩ V_{3}), by 2.43 twice.');
    });
    s.step('2C.20 Write the same exact identity for the other two groupings (V<sub>1</sub> + V<sub>3</sub>) + V<sub>2</sub> and (V<sub>2</sub> + V<sub>3</sub>) + V<sub>1</sub>', t => {
      t.to(L, { b: 1 }, { dur: 1 });
      F.say(t, n, 'Notice each single pairing already gives an exact integer formula; averaging the three adds symmetry.');
    });
    s.step('2C.20 Add all three equations and divide by 3', t => {
      t.to(L, { c: 1 }, { dur: 1 });
      F.say(t, n, 'Yields the exact symmetric 1/3 formula; check on 2C.19 lines: 3 − 0/3 − (1 + 1 + 1)/3 = 2.');
    });
    s.done();
  })();
})();
