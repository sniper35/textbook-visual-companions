/* Axler, Linear Algebra Done Right 4e, ch03x11 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, fade, clamp } = F;
  // Colour key of the book: vector blue, coset / image teal, map gold, scalar green, subspace purple,
  // functional maroon, null space / failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };

  // A full line through point q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(q[0] - 30 * d[0]), P.Y(q[1] - 30 * d[1]), P.X(q[0] + 30 * d[0]), P.Y(q[1] + 30 * d[1]), color, o);
    ctx.restore();
  }

  // A label on a dark backing, so it stays readable where it sits on a line.
  function tag(ctx, str, x, y, color, o = {}) {
    const size = o.size ?? 14;
    ctx.save(); ctx.globalAlpha = 0; const w = tx(ctx, str, x, y, { size }); ctx.restore();
    ctx.save(); ctx.globalAlpha *= 0.88; ctx.fillStyle = C.BG; ctx.fillRect(x - w / 2 - 4, y - size * 0.7, w + 8, size * 1.45); ctx.restore();
    tx(ctx, str, x, y, { size, color });
  }

  // An arrow between two data points of plane P.
  function pvec(ctx, P, a, b, color, o) { vec(ctx, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), color, o); }

  // A crossed-out stroke through a piece of text of width w centred at (x, y).
  function strike(ctx, x, y, w, color) { seg(ctx, x - w / 2, y + 1, x + w / 2, y + 1, color, { width: 2 }); }

  // One sequence (x_1, x_2, ...) as a row of boxed entries followed by an ellipsis.
  // o: { cw, ch, gap, size, col(i, v), fill(i, v), tc(i, v), dots }
  function seqRow(ctx, x, y, vals, o = {}) {
    const cw = o.cw ?? 26, ch = o.ch ?? 28, gap = o.gap ?? 3;
    vals.forEach((v, i) => {
      const bx = x + i * (cw + gap), f = o.fill ? o.fill(i, v) : null;
      if (f) { ctx.save(); ctx.globalAlpha *= o.fillAlpha ?? 0.28; ctx.fillStyle = f; ctx.fillRect(bx, y, cw, ch); ctx.restore(); }
      ctx.save(); ctx.strokeStyle = o.col ? o.col(i, v) : C.GREY_D; ctx.lineWidth = o.width ?? 1.3;
      ctx.strokeRect(bx, y, cw, ch); ctx.restore();
      tx(ctx, String(v), bx + cw / 2, y + ch / 2 + 1, { size: o.size ?? 14, color: o.tc ? o.tc(i, v) : (String(v) === '0' ? C.GREY_C : C.WHITE) });
    });
    if (o.dots !== false) tx(ctx, '…', x + vals.length * (cw + gap) + 4, y + ch / 2, { size: 16, color: C.GREY_B, align: 'left' });
  }

  // Lines of text centred at x, starting at y, spaced dy; rows: [text, color, opts].
  function linesAt(ctx, x, y, dy, rows, size) {
    rows.forEach((r, i) => { if (r) tx(ctx, r[0], x, y + i * dy, Object.assign({ size, color: r[1] || C.GREY_A }, r[2] || {})); });
  }
  const lines = (ctx, x, y, dy, rows) => linesAt(ctx, x, y, dy, rows, 14.5);

  // ---------------------------------------------------------------- Scene 1: 3E.11 and 3E.12
  (function () {
    if (!document.getElementById('s-3e11-3e12-finf-quotient-affhull')) return;
    const s = new Scene('#s-3e11-3e12-finf-quotient-affhull');
    F.title(s, 'Exercises 3E.11-3E.12: F^{∞}/U is infinite-dimensional, and the affine hull of m points is a translate');
    const N = 16, X0 = 112, CW = 26, GAP = 3;
    const cx = i => X0 + i * (CW + GAP) + CW / 2;
    const blk = n => { let r = 1; while (n % 2 === 0) { n /= 2; r++; } return r; };
    const BC = [null, C.BLUE, C.TEAL, C.GREEN, C.GOLD, C.PINK];
    const idx = Array.from({ length: N }, (_, i) => i + 1);
    const zeros = () => idx.map(() => '0');
    const xr = zeros(); xr[1] = '3'; xr[4] = '1';
    const yr = zeros(); yr[4] = '-1'; yr[8] = '2';
    const sr = zeros(); sr[1] = '3'; sr[8] = '2';
    const mr = zeros(); mr[1] = '-6'; mr[4] = '-2';
    const a = [0, 2, -1, 3];
    const wr = idx.map(n => String(blk(n) <= 3 ? a[blk(n)] : 0));
    const RY = [112, 146, 180, 214];
    // 3E.12 in R^3 (oblique view): m = 2 points, A = v_1 + span(v_2 - v_1)
    const O3 = [716, 384], k3 = 42;
    const P3 = q => [O3[0] + k3 * (q[1] - 0.5 * q[0]), O3[1] - k3 * (q[2] - 0.38 * q[0])];
    const add = (p, q, c = 1) => p.map((x, i) => x + c * q[i]);
    const v1 = [0, 0.5, 2.5], v2 = [0, 2.5, 3.5], d = [0, 2, 1], e = [1, 0, 1];
    const xl = add(v1, d, 1.5); // -0.5 v_1 + 1.5 v_2
    const b0 = add(add(v1, e, 0.6), d, -0.3);
    const poly = (ctx, pts, color, alpha) => {
      ctx.save(); ctx.beginPath(); pts.forEach((q, i) => { const [x, y] = P3(q); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.closePath();
      ctx.globalAlpha *= alpha; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= alpha;
      ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.restore();
    };
    const patch = base => [[-0.5, -0.6], [1.75, -0.6], [1.75, 0.9], [-0.5, 0.9]].map(([sd, se]) => add(add(base, d, sd), e, se));
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3E.11
      fade(ctx, 0.5 + 0.5 * p.eA, () => {
        panel(ctx, 24, 50, 586, 424, { title: '3E.11: U = sequences with finitely many nonzero entries', color: K.v });
        idx.forEach((n, i) => {
          tx(ctx, String(n), cx(i), 96, { size: 13, font: 'sans', color: C.GREY_C });
          fade(ctx, p.b, () => tx(ctx, String(n), cx(i), 96, { size: 13, font: 'sans', color: BC[blk(n)], bold: true }));
        });
        tx(ctx, 'n', 104, 96, { size: 14, color: C.GREY_B, align: 'right' });
        // (a) supports of x, y, x + y and -2x
        fade(ctx, 1 - p.b, () => {
          const rows = [['x', xr], ['y', yr], ['x + y', sr], ['-2x', mr]];
          rows.forEach(([lab, vals], r) => {
            tx(ctx, lab, 104, RY[r] + 14, { size: 15, color: K.v, align: 'right' });
            seqRow(ctx, X0, RY[r], vals, { fill: (i, v) => (v !== '0' ? K.v : null) });
          });
          ctx.save(); ctx.strokeStyle = K.bad; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
          ctx.strokeRect(cx(4) - 15, RY[2] - 2, 30, 32); ctx.restore();
          lines(ctx, 317, 268, 26, [
            ['supp(x) = {2, 5},   supp(y) = {5, 9}', C.GREY_A],
            ['supp(x + y) = {2, 9} ⊆ supp(x) ∪ supp(y)   (1 + (-1) = 0 at n = 5)', K.v],
            ['supp(0) = ∅,   supp(cx) ⊆ supp(x)', C.GREY_A],
            ['finite sets stay finite: U is a subspace of F^{∞}', K.s, { font: 'sans', size: 14 }]
          ]);
        });
        // (b) the blocks B_r and the vectors v^(r)
        fade(ctx, p.b, () => {
          for (let r = 1; r <= 4; r++) {
            fade(ctx, r === 4 ? 1 - 0.65 * p.c : 1, () => {
              tx(ctx, `v^{(${r})}`, 104, RY[r - 1] + 14, { size: 15, color: BC[r], align: 'right' });
              seqRow(ctx, X0, RY[r - 1], idx.map(n => (blk(n) === r ? '1' : '0')), {
                fill: (i, v) => (v === '1' ? BC[r] : null), col: (i, v) => (v === '1' ? BC[r] : C.GREY_D)
              });
            });
          }
          const bl = [['B_{1} = {1, 3, 5, 7, …}', 1], ['B_{2} = {2, 6, 10, 14, …}', 2], ['B_{3} = {4, 12, 20, …}', 3], ['B_{4} = {8, 24, 40, …}', 4]];
          bl.forEach(([t, r], i) => tx(ctx, t, i % 2 ? 450 : 190, 268 + 26 * Math.floor(i / 2), { size: 14.5, color: BC[r] }));
          tx(ctx, 'n = 2^{r-1}(2j - 1) in exactly one way: disjoint infinite blocks', 317, 320, { size: 14, font: 'sans', color: C.GREY_B });
        });
        // the combination w
        fade(ctx, p.c, () => {
          tx(ctx, 'w', 104, 360, { size: 15, color: C.WHITE, align: 'right' });
          seqRow(ctx, X0, 346, wr, { fill: (i, v) => (v !== '0' ? BC[blk(i + 1)] : null), col: (i, v) => (v !== '0' ? BC[blk(i + 1)] : C.GREY_D) });
          lines(ctx, 317, 398, 26, [
            ['w = 2v^{(1)} - v^{(2)} + 3v^{(3)}   (m = 3, a = (2, -1, 3))', C.GREY_A],
            ['on B_{1} the entry w_{n} = 2 for infinitely many n, so w ∉ U', K.bad],
            ['w ∈ U forces a_{1} = a_{2} = a_{3} = 0: the cosets are independent', K.s, { font: 'sans', size: 14 }]
          ]);
        });
      });
      // ---- right: 3E.12
      fade(ctx, 0.5 + 0.5 * p.eB, () => {
        panel(ctx, 622, 50, 314, 424, { title: '3E.12: affine hull, m = 2 points in R^{3}', color: K.U });
        // axes
        const ax = [[2.4, 0, 0, 'x'], [0, 4.6, 0, 'y'], [0, 0, 4.7, 'z']];
        ax.forEach(([a1, a2, a3, l]) => {
          const [x, y] = P3([a1, a2, a3]);
          seg(ctx, ...O3, x, y, C.GREY_C, { width: 1.2 });
          tx(ctx, l, x + (l === 'x' ? -8 : l === 'y' ? 10 : 0), y + (l === 'z' ? -10 : 0), { size: 14, color: C.GREY_B });
        });
        // subspace S and translate B (step 5)
        fade(ctx, p.e, () => {
          poly(ctx, patch([0, 0, 0]), K.U, 0.14);
          poly(ctx, patch(v1), K.w, 0.12);
          const [sx, sy] = P3(add(add([0, 0, 0], e, -0.6), d, 1.75)), [bx, by] = P3(add(add(v1, e, -0.6), d, 1.75));
          tx(ctx, 'S', sx + 12, sy + 4, { size: 16, color: K.U, align: 'left' });
          tx(ctx, 'B', bx + 12, by + 4, { size: 16, color: K.w, align: 'left' });
          const [qx, qy] = P3(b0);
          dot(ctx, qx, qy, K.w, 5.5);
          tx(ctx, 'b_{0}', qx - 8, qy + 4, { size: 15, color: K.w, align: 'right' });
          const [ux, uy] = P3(v1);
          bow(ctx, qx + 4, qy - 4, ux - 4, uy + 6, K.T, { bend: -16, width: 2, u: clamp(p.e * 1.4) });
        });
        // W = span(v_2 - v_1) through 0 and A = v_1 + W
        const [w0x, w0y] = P3(add([0, 0, 0], d, -0.85)), [w1x, w1y] = P3(add([0, 0, 0], d, 2.15));
        seg(ctx, w0x, w0y, w1x, w1y, K.U, { width: 3 });
        tx(ctx, 'W', w1x - 2, w1y + 18, { size: 16, color: K.U });
        const [a0x, a0y] = P3(add(v1, d, -1.0)), [a1x, a1y] = P3(add(v1, d, 1.75));
        seg(ctx, a0x, a0y, a1x, a1y, K.w, { width: 3 });
        tx(ctx, 'A', a0x - 6, a0y + 4, { size: 16, color: K.w, align: 'right' });
        dot(ctx, ...O3, C.GREY_A, 4);
        tx(ctx, '0', O3[0] - 8, O3[1] + 12, { size: 14, color: C.GREY_A });
        const [p1x, p1y] = P3(v1), [p2x, p2y] = P3(v2);
        dot(ctx, p1x, p1y, K.v, 6); tx(ctx, 'v_{1}', p1x - 2, p1y - 18, { size: 15, color: K.v });
        dot(ctx, p2x, p2y, K.v, 6); tx(ctx, 'v_{2}', p2x + 4, p2y + 20, { size: 15, color: K.v });
        // v_2 - v_1 copied at 0 (step 4)
        fade(ctx, p.d, () => {
          vec(ctx, ...O3, ...P3(d), K.U, { width: 2.6, u: p.d });
          tx(ctx, 'v_{2} - v_{1}', P3(d)[0] + 6, P3(d)[1] + 18, { size: 14, color: K.U, align: 'left' });
          seg(ctx, ...O3, p1x, p1y, C.GREY_C, { width: 1.2, dash: [3, 4] });
          const [xx, xy] = P3(xl);
          vec(ctx, p1x, p1y, xx, xy, K.U, { width: 2.4, u: clamp(p.d * 1.3 - 0.3) });
          fade(ctx, clamp(p.d * 2 - 1), () => {
            dot(ctx, xx, xy, K.hi, 6);
            tx(ctx, 'x', xx + 4, xy - 14, { size: 15, color: K.hi });
          });
        });
        // formulas at the top of the panel
        fade(ctx, p.d * (1 - p.e), () => lines(ctx, 779, 98, 25, [
          ['x = λ_{1}v_{1} + λ_{2}v_{2},  λ_{1} + λ_{2} = 1', C.GREY_A, { size: 14 }],
          ['x = v_{1} + λ_{2}(v_{2} - v_{1}) ∈ v_{1} + W', K.U, { size: 14 }],
          ['λ = (-0.5, 1.5);  dim W = 1 ≤ m - 1', K.s, { size: 14 }]
        ]));
        fade(ctx, p.e, () => lines(ctx, 779, 98, 25, [
          ['B = b_{0} + S = v_{1} + S  (3.101)', K.w, { size: 14 }],
          ['v_{2} - v_{1} ∈ S, so W ⊆ S', K.U, { size: 14 }],
          ['A = v_{1} + W ⊆ v_{1} + S = B', K.s, { size: 14 }]
        ]));
        fade(ctx, 1 - p.d, () => lines(ctx, 779, 98, 25, [
          ['A = {λ_{1}v_{1} + λ_{2}v_{2} : λ_{1} + λ_{2} = 1}', C.GREY_A, { size: 14 }],
          ['the line through v_{1} and v_{2}', C.GREY_B, { size: 14, font: 'sans' }]
        ]));
      });
    }, { eA: 1, eB: 0, b: 0, c: 0, d: 0, e: 0 });
    const n = F.note(s, 'Scaling c·x only shrinks or preserves nonzero indices → U is a subspace of F^{∞}.');
    s.step('3E.11(a): 0 has 0 nonzeros; x + y has nonzeros only where x ≠ 0 or y ≠ 0 (union of two finite sets)', t => {
      F.say(t, n, 'Scaling c·x only shrinks or preserves nonzero indices → U is a subspace of F^{∞}.');
    });
    s.step('3E.11(b): Partition N = {1, 2, 3, …} into infinitely many disjoint infinite blocks B<sub>r</sub> = {2<sup>r−1</sup>(2j − 1) : j ≥ 1}', t => {
      t.to(L, { b: 1 }, { dur: 1.2 });
      F.say(t, n, 'Let v^{(r)} ∈ F^{∞} have 1 at indices n ∈ B_{r} and 0 elsewhere.');
    });
    s.step('3E.11(b): If a<sub>1</sub>(v<sup>(1)</sup> + U) + ⋯ + a<sub>m</sub>(v<sup>(m)</sup> + U) = 0 + U, then w = sum a<sub>r</sub> v<sup>(r)</sup> lies in U', t => {
      t.to(L, { c: 1 }, { dur: 1.1 });
      F.say(t, n, 'On the infinite block B_{r}, w equals a_{r} everywhere → w ∈ U forces a_{r} = 0 for each r.');
    });
    s.step('3E.12(a)&(c): Substitute λ<sub>1</sub> = 1 − (λ<sub>2</sub> + ⋯ + λ<sub>m</sub>) into Σ<sub>k=1</sub><sup>m</sup> λ<sub>k</sub> v<sub>k</sub>', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      t.to(L, { d: 1 }, { dur: 1.3, delay: 0.6 });
      F.say(t, n, 'Gives v_{1} + Σ_{k=2}^{m} λ_{k} (v_{k} − v_{1}) → A = v_{1} + W where W = span(v_{2} − v_{1}, …, v_{m} − v_{1}).');
    });
    s.step('3E.12(b): If B = b<sub>0</sub> + S contains {v<sub>1</sub>, …, v<sub>m</sub>}, re-center B = v<sub>1</sub> + S (3.101); then v<sub>k</sub> − v<sub>1</sub> lies in S, so W ≤ S and A ≤ B', t => {
      t.to(L, { e: 1 }, { dur: 1.3 });
      F.say(t, n, '(Equivalently, apply Exercise 3E.9 inductively to affine combinations of m points.)');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 3E.14 and 3E.15
  (function () {
    if (!document.getElementById('s-3e14-3e15-quotient-bases-splice')) return;
    const s = new Scene('#s-3e14-3e15-quotient-bases-splice');
    F.title(s, 'Exercises 3E.14-3E.15: a complement basis pushes down to V/U, and quotient and subspace bases splice');
    // left: U = span((2, 1)), W = span(w_1), w_1 = (-1, 1); coset c(w_1 + U) is the line through c w_1
    const A = plane({ x: 40, y: 84, w: 418, h: 280, xr: [-2.6, 3.0], yr: [-1.4, 3.2] });
    const ud = [2, 1], w1 = [-1, 1], u = [2, 1], ww = [-1.5, 1.5], v = [0.5, 2.5];
    // right: U = span(u_1), u_1 = (2, 0); v_1 = (1, 1); coset a(v_1 + U) is the line y = a
    const B = plane({ x: 500, y: 84, w: 380, h: 280, xr: [-2.4, 3.2], yr: [-1.4, 3.2] });
    const QX = 906, QY = a => B.Y(a);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3E.14
      fade(ctx, 0.5 + 0.5 * p.eA, () => {
        panel(ctx, 24, 50, 450, 424, { title: '3E.14: V = U ⊕ W, basis w_{1} of W (m = 1 shown)', color: K.U });
        A.draw(ctx);
        const O = [A.X(0), A.Y(0)];
        for (const c of [-1, 1, 2]) line(ctx, A, [-c, c], ud, K.w, { width: 1.4, dash: [6, 5] });
        tx(ctx, '-(w_{1} + U)', A.X(2.25), A.Y(-0.4) + 16, { size: 14, color: K.w });
        tx(ctx, 'w_{1} + U', A.X(2.4), A.Y(2.7) + 14, { size: 14, color: K.w, align: 'left' });
        tx(ctx, '2(w_{1} + U)', A.X(-1.1), A.Y(2.9) - 2, { size: 14, color: K.w, align: 'right' });
        line(ctx, A, [0, 0], ud, K.U, { width: 3 });
        tx(ctx, 'U = 0 + U', A.X(2.2), A.Y(1.1) + 18, { size: 15, color: K.U, align: 'left' });
        line(ctx, A, [0, 0], w1, K.v, { width: 2.4 });
        tx(ctx, 'W', A.X(0.95) + 12, A.Y(-0.95) + 4, { size: 16, color: K.v, align: 'left' });
        pvec(ctx, A, [0, 0], w1, K.v, { width: 2.8 });
        tx(ctx, 'w_{1}', A.X(-1) + 12, A.Y(1) - 4, { size: 15, color: K.v, align: 'left' });
        fade(ctx, 1 - p.s2, () => {
          dot(ctx, ...O, K.hi, 6.5);
          tx(ctx, 'U ∩ W = {0}', O[0] + 12, O[1] + 18, { size: 15, color: K.hi, align: 'left' });
        });
        // step 2: v = u + w and its coset
        fade(ctx, p.s2, () => {
          line(ctx, A, ww, ud, K.w, { width: 3 });
          tag(ctx, '1.5(w_{1} + U)', A.X(-2.0), A.Y(1.25), K.w);
          pvec(ctx, A, [0, 0], u, K.U, { width: 2.6, u: p.s2 });
          tx(ctx, 'u', A.X(2) + 8, A.Y(1) - 10, { size: 15, color: K.U, align: 'left' });
          pvec(ctx, A, [0, 0], ww, K.v, { width: 2.6, u: p.s2 });
          tx(ctx, 'w', A.X(-1.5) - 6, A.Y(1.5) - 12, { size: 15, color: K.v, align: 'right' });
          seg(ctx, A.X(u[0]), A.Y(u[1]), A.X(v[0]), A.Y(v[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
          pvec(ctx, A, [0, 0], v, C.WHITE, { width: 2.8, u: clamp(p.s2 * 1.5 - 0.5) });
          tx(ctx, 'v', A.X(v[0]) + 10, A.Y(v[1]) + 14, { size: 15, color: C.WHITE, align: 'left' });
        });
        fade(ctx, 1 - p.s2, () => lines(ctx, 249, 392, 27, [
          ['U = span((2, 1)),  w_{1} = (-1, 1)', C.GREY_A],
          ['c_{1}(w_{1} + U) = 0 + U  ⇒  c_{1}w_{1} ∈ U ∩ W = {0}  ⇒  c_{1} = 0', K.s],
          ['the cosets c(w_{1} + U) are the lines parallel to U', C.GREY_B, { font: 'sans', size: 14 }]
        ]));
        fade(ctx, p.s2, () => lines(ctx, 249, 392, 27, [
          ['v = (0.5, 2.5) = u + w,  u = (2, 1) ∈ U,  w = 1.5w_{1} ∈ W', C.GREY_A],
          ['v + U = w + U = 1.5(w_{1} + U)', K.w],
          ['every coset is a multiple of w_{1} + U: it spans V/U', K.s, { font: 'sans', size: 14 }]
        ]));
      });
      // ---- right: 3E.15
      fade(ctx, 0.5 + 0.5 * p.eB, () => {
        panel(ctx, 486, 50, 450, 424, { title: '3E.15: basis v_{1} + U of V/U, basis u_{1} of U', color: K.v });
        B.draw(ctx);
        // V/U drawn as the heights of the horizontal cosets
        seg(ctx, QX, QY(-1.2), QX, QY(3.1), K.w, { width: 1.6 });
        tx(ctx, 'V/U', QX, B.y - 8, { size: 14, color: K.w });
        for (let a = -1; a <= 3; a++) {
          seg(ctx, QX - 5, QY(a), QX + 5, QY(a), K.w, { width: 1.6 });
          tx(ctx, String(a), QX + 10, QY(a), { size: 13, font: 'sans', color: K.w, align: 'left' });
        }
        ctx.save(); ctx.globalAlpha *= 0.55;
        for (const a of [-1, 2, 3]) line(ctx, B, [0, a], [1, 0], K.w, { width: 1.2, dash: [4, 6] });
        ctx.restore();
        line(ctx, B, [0, 1], [1, 0], K.w, { width: 1.8, dash: [7, 5] });
        tx(ctx, 'v_{1} + U', B.X(-1.6), B.Y(1) - 13, { size: 14.5, color: K.w });
        line(ctx, B, [0, 0], [1, 0], K.U, { width: 3 });
        tx(ctx, 'U = 0 + U', B.X(-1.6), B.Y(0) + 16, { size: 14.5, color: K.U });
        pvec(ctx, B, [0, 0], [2, 0], K.U, { width: 3 });
        tx(ctx, 'u_{1}', B.X(2) - 4, B.Y(0) - 14, { size: 15, color: K.U });
        pvec(ctx, B, [0, 0], [1, 1], K.v, { width: 2.8 });
        tx(ctx, 'v_{1}', B.X(1) + 10, B.Y(1) - 10, { size: 15, color: K.v, align: 'left' });
        // step 4: pi slides each vector along U onto the V/U axis
        fade(ctx, p.pi * (1 - p.sp), () => {
          vec(ctx, B.X(1) + 8, B.Y(1), QX - 6, QY(1), K.T, { width: 2, dash: [6, 4], u: p.pi });
          vec(ctx, B.X(2) + 10, B.Y(0), QX - 6, QY(0), K.T, { width: 2, dash: [6, 4], u: p.pi });
          tx(ctx, 'π', B.X(2.65), B.Y(1) - 14, { size: 16, color: K.T });
          tx(ctx, 'π', B.X(2.65), B.Y(0) - 14, { size: 16, color: K.T });
          dot(ctx, QX, QY(1), K.w, 5.5); dot(ctx, QX, QY(0), K.hi, 5.5);
        });
        // step 5: v = 2v_1 - u_1
        fade(ctx, p.sp, () => {
          line(ctx, B, [0, 2], [1, 0], K.w, { width: 3 });
          tx(ctx, '2(v_{1} + U)', B.X(-1.6), B.Y(2) - 14, { size: 14.5, color: K.w });
          seg(ctx, B.X(1), B.Y(1), B.X(2), B.Y(2), K.v, { width: 1.6, dash: [5, 4] });
          dot(ctx, B.X(2), B.Y(2), K.v, 5);
          tx(ctx, '2v_{1}', B.X(2) + 10, B.Y(2) + 14, { size: 14.5, color: K.v, align: 'left' });
          vec(ctx, B.X(2), B.Y(2), B.X(0) + 6, B.Y(2), K.U, { width: 2.6, u: clamp(p.sp * 1.4 - 0.4) });
          tx(ctx, '-u_{1}', B.X(1.25), B.Y(2) - 13, { size: 14.5, color: K.U });
          pvec(ctx, B, [0, 0], [0, 2], C.WHITE, { width: 2.8, u: p.sp });
          tx(ctx, 'v', B.X(0) - 10, B.Y(1.2), { size: 15, color: C.WHITE, align: 'right' });
          dot(ctx, QX, QY(2), K.hi, 5.5);
        });
        const rows3 = [
          ['V = R^{2}:  u_{1} = (2, 0),  v_{1} = (1, 1)', C.GREY_A],
          ['suppose a_{1}v_{1} + b_{1}u_{1} = 0 in V', C.GREY_A],
          ['the cosets a(v_{1} + U) are the horizontal lines y = a', C.GREY_B, { font: 'sans', size: 14 }]
        ];
        const rows4 = [
          ['π:  a_{1}(v_{1} + U) + b_{1}(0 + U) = 0 + U', K.T],
          ['a_{1}(v_{1} + U) is the line y = a_{1}, so a_{1} = 0', K.s],
          ['then b_{1}u_{1} = 0 gives b_{1} = 0: independent', K.s]
        ];
        const rows5 = [
          ['v = (0, 2):  v + U = 2(v_{1} + U)', K.w],
          ['v - 2v_{1} = (-2, 0) = -u_{1} ∈ U', K.U],
          ['v = 2v_{1} - u_{1}: the list v_{1}, u_{1} spans V', K.s]
        ];
        fade(ctx, 1 - p.pi, () => lines(ctx, 711, 392, 27, rows3));
        fade(ctx, p.pi * (1 - p.sp), () => lines(ctx, 711, 392, 27, rows4));
        fade(ctx, p.sp, () => lines(ctx, 711, 392, 27, rows5));
      });
    }, { eA: 1, eB: 0, s2: 0, pi: 0, sp: 0 });
    const n = F.note(s, 'Independence: sum c_{k}(w_{k} + U) = 0 + U ⇒ sum c_{k} w_{k} ∈ U ∩ W = {0}, so all c_{k} = 0.');
    s.step('3E.14 Assume V = U ⊕ W and w<sub>1</sub>, …, w<sub>m</sub> is a basis of W; consider w<sub>1</sub>+U, …, w<sub>m</sub>+U in V/U', t => {
      F.say(t, n, 'Independence: sum c_{k}(w_{k} + U) = 0 + U ⇒ sum c_{k} w_{k} ∈ U ∩ W = {0}, so all c_{k} = 0.');
    });
    s.step('3E.14 Spanning V/U: any v ∈ V writes as u + w (u ∈ U, w = sum c<sub>k</sub> w<sub>k</sub> in W)', t => {
      t.to(L, { s2: 1 }, { dur: 1.3 });
      F.say(t, n, 'Then v + U = (u + w) + U = w + U = sum c_{k}(w_{k} + U) → w_{1}+U, …, w_{m}+U spans V/U.');
    });
    s.step('3E.15 Setup: v<sub>1</sub>+U, …, v<sub>m</sub>+U is a basis of V/U and u<sub>1</sub>, …, u<sub>n</sub> is a basis of U', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      F.say(t, n, 'Independence of v_{1}, …, v_{m}, u_{1}, …, u_{n}: suppose sum a_{j} v_{j} + sum b_{k} u_{k} = 0 in V.');
    });
    s.step('3E.15 Apply quotient map π: sum a<sub>j</sub>(v<sub>j</sub> + U) + 0 = 0 + U ⇒ all a<sub>j</sub> = 0 (since v<sub>j</sub>+U is a basis of V/U)', t => {
      t.to(L, { pi: 1 }, { dur: 1.2 });
      F.say(t, n, 'Left with sum b_{k} u_{k} = 0 ⇒ all b_{k} = 0 (since u_{k} basis of U) → the full list is independent.');
    });
    s.step('3E.15 Spanning V: for any v ∈ V, expand v + U = sum a<sub>j</sub>(v<sub>j</sub> + U), so v − sum a<sub>j</sub> v<sub>j</sub> lies in U', t => {
      t.to(L, { sp: 1 }, { dur: 1.3 });
      F.say(t, n, 'Expand v − sum a_{j} v_{j} = sum b_{k} u_{k} ∈ U → v = sum a_{j} v_{j} + sum b_{k} u_{k}, so the list spans V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 3E.13 and 3E.18
  (function () {
    if (!document.getElementById('s-3e13-3e18-finite-codim-split')) return;
    const s = new Scene('#s-3e13-3e18-finite-codim-split');
    F.title(s, 'Exercises 3E.13 & 3E.18: V = F^{∞}, U = {x : x_{1} = 0}, and only V/U is finite-dimensional');
    const SX = 158, SW = 40, SG = 5, RY = [116, 170, 224, 278];
    const vv = [3, 1, 4, 1, 5, 9, 2, 6];
    const NL = { x0: 652, k: 50, y: 136 }; // number line F = V/U: value t at x0 + (t + 1) k
    const NX = t => NL.x0 + (t + 1) * NL.k;
    const row = (ctx, r, lab, vals, col, o = {}) => {
      tx(ctx, lab, SX - 10, RY[r] + 15, { size: 15, color: col, align: 'right' });
      seqRow(ctx, SX, RY[r], vals.map(String), Object.assign({ cw: SW, ch: 30, gap: SG, size: 14.5,
        fill: (i, v) => (v !== '0' ? col : null), col: (i, v) => (v !== '0' ? col : C.GREY_D) }, o));
    };
    const first = (ctx, r, color) => { // outline the first entry of row r
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.4; ctx.strokeRect(SX - 3, RY[r] - 3, SW + 6, 36); ctx.restore();
    };
    const L = F.layer(s, (ctx, p) => {
      const m = [0, p.m1, p.m2, p.m3, p.m4, p.m5];
      const lines = (c, x, y, dy, rows) => linesAt(c, x, y, dy, rows, 15.5);
      panel(ctx, 24, 50, 586, 424, { title: 'Sequences in V = F^{∞} (first 8 entries shown)', color: K.v });
      panel(ctx, 622, 50, 314, 424, { title: 'V/U ≅ F:  x + U ↦ x_{1}', color: K.w });
      for (let i = 0; i < 8; i++) tx(ctx, `x_{${i + 1}}`, SX + i * (SW + SG) + SW / 2, 98, { size: 13.5, color: C.GREY_C });
      row(ctx, 0, 'v', vv, K.v);
      // number line V/U
      seg(ctx, NX(-1) - 10, NL.y, NX(4) + 10, NL.y, K.w, { width: 1.8 });
      for (let t = -1; t <= 4; t++) {
        seg(ctx, NX(t), NL.y - 5, NX(t), NL.y + 5, K.w, { width: 1.6 });
        tx(ctx, String(t), NX(t), NL.y + 18, { size: 13, font: 'sans', color: C.GREY_B });
      }
      // ---- step 1: dim V = dim U = infinity, but V/U is F
      fade(ctx, m[1], () => {
        row(ctx, 1, 'u ∈ U', [0, 2, 7, 1, 8, 2, 8, 1], K.U); first(ctx, 1, K.hi);
        row(ctx, 2, 'v + u', [3, 3, 11, 2, 13, 11, 10, 7], K.v);
        first(ctx, 0, K.w); first(ctx, 2, K.w);
        lines(ctx, 317, 352, 32, [
          ['U = {x ∈ F^{∞} : x_{1} = 0}:  dim U = ∞  and  dim V = ∞', K.U],
          ['dim V - dim U = ∞ - ∞ is meaningless here', K.bad],
          ['v + U = (v + u) + U: the first entry alone decides the coset', K.w],
          ['so π(x) = x + U only remembers x_{1}', C.GREY_B, { font: 'sans', size: 15 }]
        ]);
        dot(ctx, NX(3), NL.y, K.w, 6);
        tx(ctx, 'v + U = (v + u) + U', NX(3), NL.y - 18, { size: 14, color: K.w });
        lines(ctx, 779, 214, 36, [
          ['V/U ≅ F, so dim V/U = 1', K.s],
          ['U and V are infinite-dimensional;', C.GREY_A, { font: 'sans', size: 15 }],
          ['only the quotient V/U is finite', C.GREY_A, { font: 'sans', size: 15 }],
          ['3E.18 must avoid dim V entirely', C.GREY_B, { font: 'sans', size: 15 }]
        ]);
      });
      // ---- step 2: W = span(e_1, e_2), V = U + W, rank-nullity on W
      fade(ctx, m[2], () => {
        row(ctx, 1, 'u', [0, 0, 4, 1, 5, 9, 2, 6], K.U); first(ctx, 1, K.U);
        row(ctx, 2, 'w', [3, 1, 0, 0, 0, 0, 0, 0], K.s);
        row(ctx, 3, 'e_{2}', [0, 1, 0, 0, 0, 0, 0, 0], K.bad);
        tx(ctx, '+', SX - 36, RY[2] - 9, { size: 16, color: C.GREY_B });
        lines(ctx, 317, 352, 32, [
          ['W = span(e_{1}, e_{2}) is finite-dimensional and V = U + W', K.s],
          ['v = u + w  and  v + U = w + U = π|_{W}(w)', K.w],
          ['e_{2} ∈ U, so π|_{W}(e_{2}) = 0 + U', K.bad],
          ['every coset is hit: range π|_{W} = V/U', C.GREY_B, { font: 'sans', size: 15 }]
        ]);
        dot(ctx, NX(3), NL.y, K.w, 6);
        tx(ctx, 'π|_{W}(w) = v + U', NX(3), NL.y - 18, { size: 14, color: K.w });
        dot(ctx, NX(0), NL.y, K.bad, 6);
        tx(ctx, 'π|_{W}(e_{2})', NX(0), NL.y - 18, { size: 14, color: K.bad });
        lines(ctx, 779, 214, 36, [
          ['π|_{W}(ae_{1} + be_{2}) = a(e_{1} + U)', K.T, { size: 15 }],
          ['null π|_{W} = span(e_{2})', K.bad],
          ['dim W = dim null + dim range', C.GREY_A, { size: 15 }],
          ['2 = 1 + 1 ≥ 1 = dim V/U', K.s]
        ]);
      });
      // ---- step 3: lift the basis e_1 + U, W = span(e_1)
      fade(ctx, m[3], () => {
        row(ctx, 1, 'e_{1}', [1, 0, 0, 0, 0, 0, 0, 0], K.s);
        row(ctx, 2, 'ce_{1}', ['c', 0, 0, 0, 0, 0, 0, 0], K.s); first(ctx, 2, K.hi);
        lines(ctx, 317, 352, 32, [
          ['e_{1} + U is a basis of V/U  (m = 1);  W = span(e_{1})', K.s],
          ['ce_{1} ∈ U means its first entry c is 0', K.hi],
          ['so U ∩ W = {0}', K.s],
          ['(any lift v_{j} of a basis v_{j} + U works the same way)', C.GREY_B, { font: 'sans', size: 15 }]
        ]);
        dot(ctx, NX(1), NL.y, K.w, 6);
        tx(ctx, 'e_{1} + U', NX(1), NL.y - 18, { size: 14, color: K.w });
        dot(ctx, NX(0), NL.y, K.hi, 6);
        tx(ctx, '0 + U', NX(0) - 6, NL.y - 18, { size: 14, color: K.hi, align: 'right' });
        lines(ctx, 779, 214, 36, [
          ['c(e_{1} + U) = 0 + U', K.w],
          ['⇒  c = 0', K.s],
          ['W = {(c, 0, 0, …)} meets U', C.GREY_A, { font: 'sans', size: 15 }],
          ['only in the zero sequence', C.GREY_A, { font: 'sans', size: 15 }]
        ]);
      });
      // ---- steps 4 and 5: v = (v - 3e_1) + 3e_1
      fade(ctx, m[4] + m[5], () => {
        row(ctx, 1, 'v - 3e_{1}', [0, 1, 4, 1, 5, 9, 2, 6], K.U); first(ctx, 1, K.U);
        row(ctx, 2, '3e_{1}', [3, 0, 0, 0, 0, 0, 0, 0], K.s);
        tx(ctx, '+', SX - 92, RY[2] - 9, { size: 16, color: C.GREY_B });
        dot(ctx, NX(3), NL.y, K.w, 6);
        tx(ctx, 'v + U = 3(e_{1} + U)', NX(3), NL.y - 18, { size: 14, color: K.w });
      });
      fade(ctx, m[4], () => {
        lines(ctx, 317, 352, 32, [
          ['v + U = 3(e_{1} + U), so v - 3e_{1} ∈ U', K.U],
          ['v = (v - 3e_{1}) + 3e_{1} ∈ U + W', K.v],
          ['with U ∩ W = {0}:  V = U ⊕ W  (1.46)', K.s]
        ]);
        lines(ctx, 779, 214, 36, [
          ['V = U ⊕ W', K.s],
          ['dim W = 1 = m = dim V/U', K.s],
          ['U stays infinite-dimensional', C.GREY_A, { font: 'sans', size: 15 }]
        ]);
      });
      fade(ctx, m[5], () => {
        bow(ctx, SX + 8 * (SW + SG) + 20, RY[2] + 15, SX + 8 * (SW + SG) + 20, RY[0] + 15, K.T, { bend: -34, width: 2.2, u: clamp(m[5] * 1.3) });
        tx(ctx, 'Φ', SX + 8 * (SW + SG) + 62, RY[1] + 15, { size: 17, color: K.T });
        lines(ctx, 317, 352, 32, [
          ['u = v - 3e_{1} ∈ U,   q = 3(e_{1} + U) ∈ V/U', C.GREY_A],
          ['Φ(u, q) = u + α(q) = (v - 3e_{1}) + 3e_{1} = v', K.T],
          ['Ψ(v) = (v - α(πv), πv) undoes Φ', K.s]
        ]);
        lines(ctx, 779, 214, 36, [
          ['α(c(e_{1} + U)) = ce_{1}', K.T],
          ['α = (π|_{W})^{-1} : V/U → W', C.GREY_A, { size: 15 }],
          ['Φ : U × (V/U) → V', K.T],
          ['V ≅ U × (V/U)', K.s]
        ]);
      });
    }, { m1: 1, m2: 0, m3: 0, m4: 0, m5: 0 });
    const n = F.note(s, '3E.18(a): If W ≤ V is fin-dim with V = U + W, restrict π : V → V/U to W.');
    s.step('3E.18 Crucial alert: V and U may both be infinite-dimensional; only V/U is assumed finite-dimensional', t => {
      F.say(t, n, '3E.18(a): If W ≤ V is fin-dim with V = U + W, restrict π : V → V/U to W.');
    });
    s.step('3E.18(a): For any v = u + w ∈ V, v + U = w + U = π|<sub>W</sub>(w), so range(π|<sub>W</sub>) = V/U', t => {
      t.to(L, { m1: 0, m2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Rank-Nullity (3.21) on fin-dim W gives dim W = dim null(π|_{W}) + dim(V/U) ≥ dim(V/U).');
    });
    s.step('3E.18(b): Let v<sub>1</sub>+U, …, v<sub>m</sub>+U be a basis of V/U (m = dim V/U) and define W = span(v<sub>1</sub>, …, v<sub>m</sub>)', t => {
      t.to(L, { m2: 0, m3: 1 }, { dur: 1.0 });
      F.say(t, n, 'If sum c_{j} v_{j} = 0 (or in U), then sum c_{j}(v_{j} + U) = 0 + U ⇒ all c_{j} = 0; so U ∩ W = {0}.');
    });
    s.step('3E.18(b): For any v ∈ V, v + U = sum c<sub>j</sub>(v<sub>j</sub> + U) ⇒ u = v − sum c<sub>j</sub> v<sub>j</sub> in U ⇒ v = u + sum c<sub>j</sub> v<sub>j</sub> in U + W', t => {
      t.to(L, { m3: 0, m4: 1 }, { dur: 1.0 });
      F.say(t, n, 'Since U ∩ W = {0} (1.46), V = U ⊕ W with dim W = m = dim(V/U).');
    });
    s.step('3E.13 Conclude V ≅ U × (V/U): pick W from 3E.18(b), and let α = (π|<sub>W</sub>)<sup>−1</sup> : V/U → W', t => {
      t.to(L, { m4: 0, m5: 1 }, { dur: 1.1 });
      F.say(t, n, 'Map Φ : U × (V/U) → V given by Φ(u, q) = u + α(q) is injective & surjective, an isomorphism.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 3E.16 and 3E.17
  (function () {
    if (!document.getElementById('s-3e16-3e17-codim1-hyperplanes')) return;
    const s = new Scene('#s-3e16-3e17-codim1-hyperplanes');
    F.title(s, 'Exercises 3E.16-3E.17: nonzero functionals and subspaces with dim V/U = 1 come in matching pairs');
    const A = plane({ x: 40, y: 80, w: 418, h: 250, xr: [-2.6, 3.0], yr: [-1.4, 2.6] });
    const B = plane({ x: 502, y: 80, w: 418, h: 250, xr: [-2.6, 3.0], yr: [-1.4, 2.6] });
    // number lines F under each plane: value t in [-2, 4]
    const NY = 382, nx = (P, t) => P.x + 10 + (t + 2) / 6 * (P.w - 20);
    const numline = (ctx, P, lab) => {
      seg(ctx, nx(P, -2) - 8, NY, nx(P, 4) + 8, NY, K.s, { width: 1.8 });
      for (let t = -2; t <= 4; t++) {
        seg(ctx, nx(P, t), NY - 5, nx(P, t), NY + 5, K.s, { width: 1.6 });
        tx(ctx, String(t), nx(P, t), NY + 17, { size: 13, font: 'sans', color: C.GREY_B });
      }
      tx(ctx, lab, P.x - 4, NY, { size: 15, color: K.s, align: 'right' });
    };
    // where the line {phi = c} (direction dir) leaves the box: label it there
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 3E.16 with phi(x, y) = x + y
      fade(ctx, 0.5 + 0.5 * p.eA, () => {
        panel(ctx, 24, 50, 450, 424, { title: '3E.16: φ ≠ 0, here φ(x, y) = x + y on V = R^{2}', color: K.phi });
        A.draw(ctx);
        for (let c = -2; c <= 4; c++) if (c) line(ctx, A, [c, 0], [1, -1], K.phi, { width: 1.3 });
        for (const c of [-1, 1, 2, 3, 4]) {
          const xb = c + 1.4; // exit at the bottom edge y = -1.4
          if (xb <= 3.0) tx(ctx, `φ = ${c}`, A.X(xb), A.y + A.h + 12, { size: 13, color: K.phi });
          else tx(ctx, `φ = ${c}`, A.x + A.w + 4, A.Y(c - 3.0), { size: 13, color: K.phi, align: 'left' });
        }
        line(ctx, A, [0, 0], [1, -1], K.bad, { width: 3 });
        tx(ctx, 'null φ', A.X(-1.25), A.Y(1.25) - 14, { size: 15, color: K.bad, align: 'right' });
        numline(ctx, A, 'F');
        // step 1: the coset v + null phi goes to phi(v)
        fade(ctx, 1 - p.r, () => {
          line(ctx, A, [2, 0], [1, -1], K.w, { width: 3 });
          tag(ctx, 'v + null φ', A.X(0.4), A.Y(1.6), K.w);
          dot(ctx, A.X(1.5), A.Y(0.5), C.WHITE, 5.5);
          tx(ctx, 'v', A.X(1.5) + 9, A.Y(0.5) - 8, { size: 15, color: C.WHITE, align: 'left' });
          bow(ctx, A.X(1.5), A.Y(0.5) + 8, nx(A, 2), NY - 8, K.T, { bend: 26, width: 2, u: clamp(p.k1) });
          dot(ctx, nx(A, 2), NY, K.w, 5.5);
          lines(ctx, 249, 424, 26, [
            ['dim V - dim null φ', K.bad],
            ['V/(null φ) ≅ range φ:  v + null φ ↦ φ(v)  (3.107(d))', K.w]
          ]);
          strike(ctx, 249, 424, 150, K.bad);
        });
        // step 2: range phi = F
        fade(ctx, p.r, () => {
          seg(ctx, nx(A, -2) - 8, NY, nx(A, 4) + 8, NY, K.s, { width: 5 });
          pvec(ctx, A, [0, 0], [1, 1], K.v, { width: 2.8 });
          tx(ctx, 'v_{0}', A.X(1) + 9, A.Y(1) + 2, { size: 15, color: K.v, align: 'left' });
          pvec(ctx, A, [0, 0], [1.5, 1.5], K.v, { width: 1.8, dash: [6, 4], u: p.r });
          tx(ctx, '1.5v_{0}', A.X(1.5) + 9, A.Y(1.5) - 6, { size: 14.5, color: K.v, align: 'left' });
          dot(ctx, nx(A, 2), NY, K.v, 5.5); dot(ctx, nx(A, 3), NY, K.hi, 5.5);
          tx(ctx, 'φ(v_{0}) = 2', nx(A, 2) - 4, NY - 15, { size: 13.5, color: K.v, align: 'right' });
          tx(ctx, '3', nx(A, 3) + 6, NY - 14, { size: 13.5, color: K.hi, align: 'left' });
          lines(ctx, 249, 424, 26, [
            ['φ(v_{0}) = 2 ≠ 0 and φ((a/2)v_{0}) = a for every a', K.v],
            ['range φ = F, so dim V/(null φ) = dim F = 1', K.s]
          ]);
        });
      });
      // ---- right: 3E.17 with U = span((2, 1)), v_0 = (0, 1)
      fade(ctx, 0.5 + 0.5 * p.eB, () => {
        panel(ctx, 486, 50, 450, 424, { title: '3E.17: U = span((2, 1)), dim V/U = 1', color: K.U });
        B.draw(ctx);
        for (const a of [-1, 1, 2]) line(ctx, B, [0, a], [2, 1], K.w, { width: 1.4, dash: [6, 5] });
        const cl = [[-1, '-(v_{0} + U)'], [1, 'v_{0} + U'], [2, '2(v_{0} + U)']];
        cl.forEach(([a, l]) => tx(ctx, l, B.X(0) - 8, B.Y(a) - 13, { size: 13.5, color: K.w, align: 'right' }));
        line(ctx, B, [0, 0], [2, 1], p.z > 0.5 ? K.hi : K.U, { width: 3 + 1.5 * p.z });
        tx(ctx, p.z > 0.5 ? 'U = null φ' : 'U', B.X(2.4), B.Y(1.2) + 18, { size: 15, color: p.z > 0.5 ? K.hi : K.U, align: 'left' });
        pvec(ctx, B, [0, 0], [0, 1], K.v, { width: 2.6 });
        numline(ctx, B, 'F');
        for (const a of [-1, 1, 2]) dot(ctx, nx(B, a), NY, K.w, 4.5);
        dot(ctx, nx(B, 0), NY, p.z > 0.5 ? K.hi : K.U, 4.5);
        fade(ctx, 1 - p.f, () => lines(ctx, 711, 424, 26, [
          ['dim V/U = 1 = dim F:  τ : V/U → F  (3.70)', K.T],
          ['τ(a(v_{0} + U)) = a,  v_{0} = (0, 1)', K.w]
        ]));
        // step 4: phi = tau o pi at v = (1, 2.5)
        fade(ctx, p.f * (1 - p.z), () => {
          line(ctx, B, [0, 2], [2, 1], K.w, { width: 3 });
          pvec(ctx, B, [0, 0], [-1, 1.5], C.WHITE, { width: 2.6, u: p.f });
          tx(ctx, 'v', B.X(-1) - 8, B.Y(1.5) - 6, { size: 15, color: C.WHITE, align: 'right' });
          bow(ctx, B.X(-1) - 4, B.Y(1.5) + 8, nx(B, 2) - 4, NY - 8, K.T, { bend: 70, width: 2.2, u: clamp(p.f * 1.4 - 0.4) });
          tx(ctx, 'φ = τ ∘ π', nx(B, 2) + 10, NY - 26, { size: 15, color: K.T, align: 'left' });
          dot(ctx, nx(B, 2), NY, K.hi, 6);
          lines(ctx, 711, 424, 26, [
            ['φ(v) = τ(v + U) = τ(2(v_{0} + U)) = 2', K.T],
            ['here φ(x, y) = y - x/2;  v = (-1, 1.5)', C.GREY_A]
          ]);
        });
        // step 5: null phi = U
        fade(ctx, p.z, () => {
          dot(ctx, B.X(2), B.Y(1), K.hi, 6);
          tx(ctx, 'u', B.X(2) - 6, B.Y(1) - 16, { size: 15, color: K.hi });
          bow(ctx, B.X(2), B.Y(1) + 8, nx(B, 0) + 3, NY - 9, K.T, { bend: -30, width: 2, u: p.z });
          lines(ctx, 711, 424, 26, [
            ['φ(v) = 0 ⇔ v + U = 0 + U ⇔ v ∈ U', K.hi],
            ['τ injective, so null φ = U exactly', K.s]
          ]);
        });
      });
    }, { eA: 1, eB: 0, k1: 1, r: 0, f: 0, z: 0 });
    const n = F.note(s, 'Instead use the First Isomorphism Theorem 3.107(d): V/(null φ) is isomorphic to range φ.');
    s.step('3E.16 Notice V need not be finite-dimensional → do not write dim V − dim(null φ)', t => {
      F.say(t, n, 'Instead use the First Isomorphism Theorem 3.107(d): V/(null φ) is isomorphic to range φ.');
    });
    s.step('3E.16 Because φ : V → F is nonzero, range φ is a nonzero subspace of 1-dimensional F', t => {
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence range φ = F (dim F = 1), so Theorem 3.70 gives dim(V/(null φ)) = dim F = 1.');
    });
    s.step('3E.17 Conversely, assume U ≤ V satisfies dim(V/U) = 1 (again V may be infinite-dimensional)', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 0.8 });
      F.say(t, n, 'Because dim(V/U) = 1 = dim F, Theorem 3.70 gives an isomorphism τ : V/U → F.');
    });
    s.step('3E.17 Compose τ with the quotient map π : V → V/U to define φ = τ ∘ π ∈ L(V, F)', t => {
      t.to(L, { f: 1 }, { dur: 1.3 });
      F.say(t, n, '(Concretely, if v_{0} + U is a basis of V/U, τ(a(v_{0} + U)) = a.)');
    });
    s.step('3E.17 Verify null φ = U: because τ is injective, φ(v) = 0 ⇔ τ(v + U) = 0 ⇔ v + U = 0 + U ⇔ v ∈ U', t => {
      t.to(L, { z: 1 }, { dur: 1.1 });
      F.say(t, n, 'Proves U = null φ for a linear functional φ ∈ L(V, F).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 3E.19
  (function () {
    if (!document.getElementById('s-3e19-universal-quotient-factor')) return;
    const s = new Scene('#s-3e19-universal-quotient-factor');
    F.title(s, 'Exercise 3E.19: T = S ∘ π for some S in L(V/U, W) exactly when U ⊆ null T');
    // V = R^2, U = span((2, 1)), v_0 = (0, 1), coset index a(x, y) = y - x/2; W = R, T(x, y) = 2y - x = 2a
    const P = plane({ x: 36, y: 74, w: 330, h: 330, xr: [-2.2, 3.2], yr: [-1.2, 4.3] });
    const XQ = 4.4, QX = P.X(XQ), WX = 566;
    const QY = a => P.Y(a + XQ / 2), WY = t => P.Y(t / 2 + XQ / 2);
    const cos = a => [0, a]; // a point of the coset a(v_0 + U)
    // the coset line a(v_0 + U) inside the plane plus its run to the V/U axis
    const coset = (ctx, a, color, o = {}) => {
      line(ctx, P, cos(a), [2, 1], color, o);
      seg(ctx, P.X(3.2), P.Y(1.6 + a), QX, QY(a), color, { width: o.width ?? 1.4, dash: [2, 5] });
    };
    const sArrow = (ctx, a, color, u = 1) => vec(ctx, QX + 8, QY(a), WX - 8, WY(2 * a), color, { width: 2.2, head: 9, u });
    const tBow = (ctx, q, color, u = 1, bend = 40) => bow(ctx, P.X(q[0]) + 6, P.Y(q[1]) - 6, WX - 6, WY(2 * q[1] - q[0]) - 3, color, { bend, width: 2, dash: [6, 4], u });
    const L = F.layer(s, (ctx, p) => {
      const m = [0, p.m1, p.m2, p.m3, p.m4, p.m5];
      P.draw(ctx);
      for (const a of [-1, 1, 2]) coset(ctx, a, K.w, { width: 1.2, dash: [6, 5] });
      coset(ctx, 0, K.U, { width: 3 });
      tx(ctx, 'U = null T', P.X(-1.2) + 6, P.Y(-0.6) - 14, { size: 14.5, color: K.U, align: 'right' });
      tx(ctx, 'T(x, y) = 2y - x,  v_{0} = (0, 1)', 200, 436, { size: 14.5, color: C.GREY_A });
      tx(ctx, 'tick a on V/U is the coset a(v_{0} + U), a line parallel to U', 300, 462, { size: 13.5, font: 'sans', color: C.GREY_B });
      // V/U and W as number lines
      seg(ctx, QX, QY(-1.3), QX, QY(2.1), K.w, { width: 1.8 });
      seg(ctx, WX, WY(-2.6), WX, WY(4.2), K.w, { width: 1.8 });
      tx(ctx, 'V/U', QX, QY(2.1) - 14, { size: 15, color: K.w });
      tx(ctx, 'W = R', WX, WY(4.2) - 14, { size: 15, color: K.w });
      tx(ctx, 'π', (P.X(3.2) + QX) / 2, QY(2.1) - 14, { size: 16, color: K.T });
      for (let a = -1; a <= 2; a++) {
        seg(ctx, QX - 5, QY(a), QX + 5, QY(a), K.w, { width: 1.6 });
        tx(ctx, String(a), QX + 10, QY(a) + 11, { size: 13, font: 'sans', color: a === 0 ? K.U : K.w, align: 'left' });
      }
      for (let t = -2; t <= 4; t++) {
        seg(ctx, WX - 5, WY(t), WX + 5, WY(t), K.w, { width: 1.6 });
        tx(ctx, String(t), WX + 10, WY(t), { size: 13, font: 'sans', color: C.GREY_B, align: 'left' });
      }
      ctx.save(); ctx.globalAlpha *= 0.4;
      for (let a = -1; a <= 2; a++) sArrow(ctx, a, K.T);
      ctx.restore();
      tx(ctx, 'S', (QX + WX) / 2, WY(4.2) - 14, { size: 16, color: K.T });
      // the commutative triangle
      const tri = (hl) => {
        const V = [652, 104], Q = [876, 104], W = [764, 196];
        tx(ctx, 'V', ...V, { size: 18, color: K.v }); tx(ctx, 'V/U', ...Q, { size: 18, color: K.w }); tx(ctx, 'W', ...W, { size: 18, color: K.w });
        vec(ctx, V[0] + 16, V[1], Q[0] - 26, Q[1], K.T, { width: 2.2 });
        tx(ctx, 'π', (V[0] + Q[0]) / 2 - 5, V[1] - 14, { size: 16, color: K.T });
        vec(ctx, Q[0] - 8, Q[1] + 14, W[0] + 14, W[1] - 12, K.T, { width: 2.2 });
        tx(ctx, 'S', (Q[0] + W[0]) / 2 + 24, (Q[1] + W[1]) / 2 - 2, { size: 16, color: K.T });
        vec(ctx, V[0] + 8, V[1] + 14, W[0] - 14, W[1] - 12, hl ? K.hi : K.T, { width: 2.2 + hl });
        tx(ctx, 'T', (V[0] + W[0]) / 2 - 24, (V[1] + W[1]) / 2 - 2, { size: 16, color: hl ? K.hi : K.T });
      };
      tri(p.m5 > 0.5 ? 1 : 0);
      // ---- step 1: u in U goes to 0
      fade(ctx, m[1], () => {
        dot(ctx, P.X(2), P.Y(1), K.hi, 6);
        tx(ctx, 'u', P.X(2) - 4, P.Y(1) + 18, { size: 15, color: K.hi });
        dot(ctx, QX, QY(0), K.hi, 5.5); dot(ctx, WX, WY(0), K.hi, 5.5);
        sArrow(ctx, 0, K.hi);
        lines(ctx, 776, 262, 30, [
          ['(⇒) T = S ∘ π, u ∈ U = null π', C.GREY_A],
          ['π(u) = 0 + U', K.w],
          ['Tu = S(0 + U) = 0', K.T],
          ['so U ⊆ null T', K.s]
        ]);
      });
      // ---- steps 2 and 3: well defined
      const v1 = [0, 1.5], v2 = [2, 2.5];
      fade(ctx, m[2] + m[3], () => {
        coset(ctx, 1.5, K.w, { width: 3 });
        dot(ctx, P.X(v1[0]), P.Y(v1[1]), C.WHITE, 5.5); dot(ctx, P.X(v2[0]), P.Y(v2[1]), C.WHITE, 5.5);
        tx(ctx, 'v_{1}', P.X(v1[0]) - 8, P.Y(v1[1]) - 12, { size: 15, color: C.WHITE, align: 'right' });
        tx(ctx, 'v_{2}', P.X(v2[0]) - 4, P.Y(v2[1]) - 16, { size: 15, color: C.WHITE });
        dot(ctx, QX, QY(1.5), K.hi, 5.5);
      });
      fade(ctx, m[2], () => lines(ctx, 776, 262, 30, [
        ['(⇐) U ⊆ null T; try S(v + U) = Tv', C.GREY_A],
        ['v_{1} = (0, 1.5),  v_{2} = (2, 2.5)', C.WHITE],
        ['v_{1} + U = v_{2} + U = 1.5(v_{0} + U)', K.w],
        ['does S get one value here?', K.bad, { font: 'sans', size: 14 }]
      ]));
      fade(ctx, m[3], () => {
        vec(ctx, P.X(v2[0]) - 4, P.Y(v2[1]) + 2, P.X(v1[0]) + 6, P.Y(v1[1]) - 3, K.U, { width: 2.4, u: m[3] });
        tx(ctx, 'v_{1} - v_{2}', P.X(0.8), P.Y(1.9) - 18, { size: 14.5, color: K.U });
        tBow(ctx, v1, K.T, m[3], 56); tBow(ctx, v2, K.T, m[3], 40);
        sArrow(ctx, 1.5, K.hi);
        dot(ctx, WX, WY(3), K.hi, 6);
        lines(ctx, 776, 262, 30, [
          ['v_{1} - v_{2} = (-2, -1) ∈ U ⊆ null T', K.U],
          ['Tv_{1} = 3 = Tv_{2}', K.T],
          ['S(1.5(v_{0} + U)) = 3', K.hi],
          ['one value: S is well defined', K.s]
        ]);
      });
      // ---- step 4: linearity
      fade(ctx, m[4], () => {
        const a = [0, 1], b = [1, 1], c = [1, 2];
        seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(c[0]), P.Y(c[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
        seg(ctx, P.X(b[0]), P.Y(b[1]), P.X(c[0]), P.Y(c[1]), C.GREY_C, { width: 1.2, dash: [3, 4] });
        pvec(ctx, P, [0, 0], a, K.v, { width: 2.6 }); tx(ctx, 'v', P.X(0) - 10, P.Y(0.8), { size: 15, color: K.v, align: 'right' });
        pvec(ctx, P, [0, 0], b, K.v, { width: 2.6 }); tx(ctx, 'x', P.X(1) + 8, P.Y(1) + 10, { size: 15, color: K.v, align: 'left' });
        pvec(ctx, P, [0, 0], c, C.WHITE, { width: 2.6, u: m[4] }); tx(ctx, 'v + x', P.X(1) + 8, P.Y(2) - 8, { size: 15, color: C.WHITE, align: 'left' });
        for (const q of [1, 0.5]) { dot(ctx, QX, QY(q), K.v, 5); dot(ctx, WX, WY(2 * q), K.v, 5); }
        dot(ctx, QX, QY(1.5), K.hi, 6); dot(ctx, WX, WY(3), K.hi, 6);
        sArrow(ctx, 1.5, K.hi);
        lines(ctx, 776, 262, 30, [
          ['v = (0, 1), x = (1, 1), v + x = (1, 2)', C.GREY_A],
          ['in V/U:  1 + 0.5 = 1.5', K.w],
          ['S:  Tv + Tx = 2 + 1 = 3 = T(v + x)', K.T],
          ['S(λ(v + U)) = T(λv) = λTv', K.s]
        ]);
      });
      // ---- step 5: T = S o pi
      fade(ctx, m[5], () => {
        const q = [1, 2.5];
        coset(ctx, 2, K.w, { width: 3 });
        pvec(ctx, P, [0, 0], q, C.WHITE, { width: 2.6 });
        tx(ctx, 'v', P.X(1) - 10, P.Y(2.5) - 8, { size: 15, color: C.WHITE, align: 'right' });
        dot(ctx, QX, QY(2), K.w, 6);
        sArrow(ctx, 2, K.T);
        tBow(ctx, q, K.hi, m[5], 46);
        dot(ctx, WX, WY(4), K.hi, 6);
        lines(ctx, 776, 262, 30, [
          ['(S ∘ π)(v) = S(v + U) = Tv', K.hi],
          ['v = (1, 2.5):  S(2(v_{0} + U)) = 4 = Tv', C.GREY_A, { size: 14 }],
          ['T = S ∘ π', K.s],
          ['U = null T here, so S is injective', C.GREY_B, { font: 'sans', size: 14 }]
        ]);
      });
    }, { m1: 1, m2: 0, m3: 0, m4: 0, m5: 0 });
    const n = F.note(s, 'Since null π = U, π(u) = 0 + U (zero of V/U); thus Tu = S(π(u)) = S(0 + U) = 0.');
    s.step('3E.19 (⇒): Suppose there exists S ∈ L(V/U, W) with T = S ∘ π; take any u ∈ U', t => {
      F.say(t, n, 'Since null π = U, π(u) = 0 + U (zero of V/U); thus Tu = S(π(u)) = S(0 + U) = 0.');
    });
    s.step('3E.19 (⇐) Step 1: Conversely assume U ≤ null T, and attempt to define S : V/U → W by S(v + U) = Tv', t => {
      t.to(L, { m1: 0, m2: 1 }, { dur: 1.0 });
      F.say(t, n, 'Must check well-definedness: suppose v_{1} + U = v_{2} + U ∈ V/U.');
    });
    s.step('3E.19 (⇐) Step 2: By Lemma 3.101, v<sub>1</sub> − v<sub>2</sub> lies in U; since U ≤ null T, v<sub>1</sub> − v<sub>2</sub> lies in null T', t => {
      t.to(L, { m2: 0, m3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Therefore T(v_{1} − v_{2}) = 0 ⇒ Tv_{1} = Tv_{2}, so S(v_{1} + U) = Tv_{1} is well defined.');
    });
    s.step('3E.19 (⇐) Step 3: Check linearity of S on V/U using Definition 3.102', t => {
      t.to(L, { m3: 0, m4: 1 }, { dur: 1.1 });
      F.say(t, n, 'S((v+U)+(x+U)) = S((v+x)+U) = T(v+x) = Tv + Tx = S(v+U) + S(x+U); homogeneity is similar.');
    });
    s.step('3E.19 (⇐) Step 4: For every v ∈ V, (S ∘ π)(v) = S(v + U) = Tv → T = S ∘ π', t => {
      t.to(L, { m4: 0, m5: 1 }, { dur: 1.2 });
      F.say(t, n, '(Note: S is injective iff U = null T, recovering Theorem 3.107 as the special case U = null T.)');
    });
    s.done();
  })();
})();
