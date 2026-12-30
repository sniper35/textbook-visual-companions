/* Axler, Linear Algebra Done Right 4e, ch06x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, lerp } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, polynomial orange, form maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, p: C.ORANGE, f: C.MAROON_A, bad: C.RED, hi: C.YELLOW };

  // Number with at most d decimals, trailing zeros dropped.
  function fmt(x, d = 2) {
    let r = Math.round(x * Math.pow(10, d)) / Math.pow(10, d);
    if (Math.abs(r) < 1e-9) r = 0;
    return String(r).replace('-', '−');
  }
  // Run fn clipped to the box of plane P.
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // An arc for an angle at (x, y) from stage angle a0 to a1 (radians, canvas orientation).
  function arcA(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, Math.min(a0, a1), Math.max(a0, a1));
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke(); ctx.restore();
  }
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  // A small cross mark.
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A closed polyline (filled faintly) or an open one; pts in stage units.
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (!o.open) ctx.closePath();
    if (o.fa) { ctx.save(); ctx.globalAlpha *= o.fa; ctx.fillStyle = o.fill || color; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // A horizontal bar of value v at scale k (stage units per unit), starting at x.
  function bar(ctx, x, y, v, k, color, o = {}) {
    const h = o.h ?? 14;
    ctx.save(); ctx.globalAlpha *= o.a ?? 0.8; ctx.fillStyle = color; ctx.fillRect(x, y - h / 2, v * k, h); ctx.restore();
  }
  // A short legend line (solid or dashed) followed by text.
  function legend(ctx, x, y, color, str, o = {}) {
    seg(ctx, x, y, x + 22, y, color, { width: 2.6, dash: o.dash });
    tx(ctx, str, x + 30, y, { size: o.size ?? 13.5, color: o.tc || color, align: 'left' });
  }
  // Lines of text centred on x from y0, dy apart; each entry is a string or [string, color, bold, size].
  function lines(ctx, x, y0, dy, arr, o = {}) {
    arr.forEach((e, i) => {
      if (!e) return;
      const [str, col, b, sz] = Array.isArray(e) ? e : [e];
      tx(ctx, str, x, y0 + i * dy, { size: sz || o.size || 14, color: col || o.color || C.GREY_A, bold: !!b, align: o.align || 'center' });
    });
  }
  // The plane P's point (x, y) in stage units.
  const at = P => (x, y) => [P.X(x), P.Y(y)];

  // ---------------------------------------------------------------- Scene 1: 6A.25-6A.27
  (function () {
    if (!document.getElementById('s-6a25-6a27-lp-and-polarization')) return;
    const s = new Scene('#s-6a25-6a27-lp-and-polarization');
    F.title(s, 'Exercises 6A.25-6A.27: only p = 2 passes the parallelogram test, and norms recover ⟨u, v⟩');
    const PA = plane({ x: 36, y: 84, w: 190, h: 190, xr: [-1.7, 1.7], yr: [-1.7, 1.7], ticks: { x: [-1, 1], y: [-1, 1] } });
    const PG = plane({ x: 76, y: 318, w: 344, h: 122, xr: [0.8, 6.2], yr: [0, 9], equal: false, grid: false });
    const PB = plane({ x: 468, y: 80, w: 250, h: 250, xr: [-1.4, 4.6], yr: [-1.6, 3.6] });
    // the unit ball of the l^p norm: |x|^p + |y|^p = 1
    const ball = (P, pp) => {
      const pts = [];
      for (let i = 0; i <= 160; i++) {
        const th = i / 160 * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th);
        pts.push([P.X(Math.sign(c) * Math.pow(Math.abs(c), 2 / pp)), P.Y(Math.sign(sn) * Math.pow(Math.abs(sn), 2 / pp))]);
      }
      return pts;
    };
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.25
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 420, 422, { title: '6A.25  ‖(x, y)‖ = (|x|^{p} + |y|^{p})^{1/p} on R^{2}', color: K.s });
        PA.draw(ctx);
        const A = at(PA);
        fade(ctx, p.t, () => {
          poly(ctx, ball(PA, 1), K.bad, { dash: [5, 4], width: 1.6 });
          poly(ctx, ball(PA, 4), K.bad, { dash: [2, 4], width: 1.8 });
        });
        poly(ctx, ball(PA, 2), K.s, { width: 2.2, fa: 0.1, fill: K.s });
        fade(ctx, p.t, () => {
          seg(ctx, ...A(1, 0), ...A(1, 1), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...A(0, 1), ...A(1, 1), C.GREY_B, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...A(0, 0), ...A(1, 1), K.w, { width: 2.6 });
          vec(ctx, ...A(0, 0), ...A(1, -1), K.U, { width: 2.6 });
          tx(ctx, 'u + v', A(1, 1)[0] - 6, A(1, 1)[1] - 12, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'u − v', A(1, -1)[0] - 6, A(1, -1)[1] + 14, { size: 14, color: K.U, align: 'right' });
        });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        tx(ctx, 'u', A(1, 0)[0] + 4, A(1, 0)[1] + 14, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v', A(0, 1)[0] - 8, A(0, 1)[1] - 6, { size: 15, color: K.v, align: 'right' });
        const cx = 340;
        lines(ctx, cx, 102, 22, [['p = 2:  ‖(x, y)‖ = √(x^{2} + y^{2})', K.s], ['the norm of ⟨(x, y), (x′, y′)⟩ = xx′ + yy′', K.s, false, 12.5]]);
        fade(ctx, p.t, () => {
          lines(ctx, cx, 156, 22, [['u = (1, 0),  v = (0, 1)', K.v], '‖u‖ = ‖v‖ = 1 for every p', '‖u ± v‖ = (1 + 1)^{1/p} = 2^{1/p}']);
          legend(ctx, 262, 230, K.bad, 'unit ball, p = 1', { dash: [5, 4] });
          legend(ctx, 262, 252, K.s, 'unit ball, p = 2');
          legend(ctx, 262, 274, K.bad, 'unit ball, p = 4', { dash: [2, 4] });
        });
        // the parallelogram test as a function of p
        fade(ctx, 0.3 + 0.7 * p.t, () => {
          PG.draw(ctx);
          seg(ctx, PG.x, PG.y, PG.x, PG.Y(0), C.GREY_C, { width: 1.4 });
          [1, 2, 3, 4, 5, 6].forEach(v => tx(ctx, String(v), PG.X(v), PG.Y(0) + 13, { size: 12.5, font: 'sans', color: C.GREY_C }));
          [2, 4, 6, 8].forEach(v => tx(ctx, String(v), PG.x - 6, PG.Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' }));
          tx(ctx, 'p', PG.x + PG.w + 10, PG.Y(0), { size: 14, color: C.GREY_B });
        });
        fade(ctx, p.t, () => {
          seg(ctx, PG.x, PG.Y(4), PG.x + PG.w, PG.Y(4), K.hi, { width: 1.6, dash: [6, 4] });
          tx(ctx, '2(‖u‖^{2} + ‖v‖^{2}) = 4', PG.X(6.1), PG.Y(4) - 11, { size: 13, color: K.hi, align: 'right' });
          clipP(ctx, PG, () => {
            const pts = [];
            for (let i = 0; i <= 120; i++) { const q = 0.8 + i / 120 * 5.4; pts.push([PG.X(q), PG.Y(2 * Math.pow(2, 2 / q))]); }
            poly(ctx, pts, K.s, { open: true, width: 2.6 });
          });
          tx(ctx, '‖u + v‖^{2} + ‖u − v‖^{2} = 2 · 2^{2/p}', PG.X(1.3), PG.y - 12, { size: 13.5, color: K.s, align: 'left' });
          dot(ctx, PG.X(1), PG.Y(8), K.bad, 5);
          tx(ctx, '8 ≠ 4', PG.X(1) + 10, PG.Y(8) + 2, { size: 13, color: K.bad, align: 'left' });
          dot(ctx, PG.X(4), PG.Y(2 * Math.SQRT2), K.bad, 5);
          tx(ctx, '2.83 ≠ 4', PG.X(4) + 4, PG.Y(2 * Math.SQRT2) + 15, { size: 13, color: K.bad, align: 'left' });
          dot(ctx, PG.X(2), PG.Y(4), K.hi, 6);
          tx(ctx, 'p = 2', PG.X(2) + 8, PG.Y(4) + 15, { size: 13.5, color: K.hi, align: 'left', bold: true });
        });
      });
      // ---- right: 6A.26 and 6A.27
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 456, 50, 480, 422, { color: K.v });
        fade(ctx, 1 - p.cx, () => tx(ctx, '6A.26  F = R:  ⟨u, v⟩ = (‖u + v‖^{2} − ‖u − v‖^{2})/4', 696, 70, { size: 14.5, font: 'sans', color: K.v, bold: true }));
        fade(ctx, p.cx, () => tx(ctx, '6A.27  F = C:  ⟨u, v⟩ from ‖u ± v‖ and ‖u ± iv‖', 696, 70, { size: 14.5, font: 'sans', color: K.v, bold: true }));
        PB.draw(ctx);
        const B = at(PB);
        const cx = 828;
        // real case: u = (3, 1), v = (1, 2) in R^2
        fade(ctx, 1 - p.cx, () => {
          seg(ctx, ...B(3, 1), ...B(4, 3), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...B(1, 2), ...B(4, 3), C.GREY_B, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...B(0, 0), ...B(4, 3), K.w, { width: 2.6 });
          vec(ctx, ...B(1, 2), ...B(3, 1), K.U, { width: 2.6 });
          seg(ctx, ...B(1, 2), ...B(1.5, 0.5), C.GREY_B, { width: 1.3, dash: [3, 3] });
          seg(ctx, ...B(0, 0), ...B(1.5, 0.5), K.s, { width: 5 });
          ra(ctx, ...B(1.5, 0.5), ...B(1, 2), ...B(3, 1), K.hi, 9);
          arcA(ctx, ...B(0, 0), 30, -Math.atan2(2, 1), -Math.atan2(1, 3), K.hi);
          tx(ctx, '45°', B(0, 0)[0] + 44 * Math.cos(-0.71), B(0, 0)[1] + 44 * Math.sin(-0.71), { size: 13, color: K.hi });
          vec(ctx, ...B(0, 0), ...B(3, 1), K.v, { width: 3 });
          vec(ctx, ...B(0, 0), ...B(1, 2), K.v, { width: 3 });
          tx(ctx, 'u', B(3, 1)[0] + 4, B(3, 1)[1] + 14, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'v', B(1, 2)[0] - 8, B(1, 2)[1] - 4, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'u + v', B(4, 3)[0] - 6, B(4, 3)[1] - 10, { size: 14, color: K.w, align: 'right' });
          tx(ctx, 'u − v', B(2.2, 1.6)[0] + 6, B(2.2, 1.6)[1] - 4, { size: 14, color: K.U, align: 'left' });
          lines(ctx, cx, 104, 22, [['u = (3, 1),  v = (1, 2)', K.v], ['⟨u, v⟩ = 3 · 1 + 1 · 2 = 5', K.s], ['angle 45°:  √10 √5 cos 45° = 5', C.GREY_B, false, 13.5]]);
          lines(ctx, cx, 180, 22, ['‖u ± v‖^{2}', '= ‖u‖^{2} ± 2⟨u, v⟩ + ‖v‖^{2}', '= 10 ± 10 + 5']);
          lines(ctx, cx, 258, 22, [['v projects onto u at', C.GREY_B, false, 13.5], ['(5/10) u = (1.5, 0.5)', K.s, false, 13.5]]);
          const rows = [['‖u + v‖^{2}', 25, K.w, '25'], ['‖u − v‖^{2}', 5, K.U, '5'], ['difference', 20, K.s, '20 = 4 · 5']];
          rows.forEach(([lab, v, col, val], i) => {
            const y = 352 + i * 26;
            tx(ctx, lab, 562, y, { size: 14, color: col, align: 'right' });
            bar(ctx, 572, y, v, 12, col);
            tx(ctx, val, 580 + v * 12, y, { size: 14, color: col, align: 'left' });
          });
          tx(ctx, '(‖u + v‖^{2} − ‖u − v‖^{2})/4 = 20/4 = 5 = ⟨u, v⟩', 696, 440, { size: 14.5, color: K.s, bold: true });
        });
        // complex case: V = C, u = 2 + i, v = 1 + i
        fade(ctx, p.cx, () => {
          tx(ctx, 'Re', PB.x + PB.w - 2, PB.Y(0) - 12, { size: 13, color: C.GREY_B, align: 'right' });
          tx(ctx, 'Im', PB.X(0) + 8, PB.y + 10, { size: 13, color: C.GREY_B, align: 'left' });
          circ(ctx, ...B(2, 1), Math.SQRT2 * PB.k, C.GREY_C, { dash: [3, 4], width: 1.2 });
          fade(ctx, p.re, () => {
            [[3, 2, '13', 8, -10], [1, 0, '1', 8, 14]].forEach(([a, b, lab, dx, dy]) => {
              seg(ctx, ...B(0, 0), ...B(a, b), K.w, { width: 2.2 });
              vec(ctx, ...B(2, 1), ...B(a, b), K.w, { width: 1.6, dash: [4, 3], head: 8 });
              dot(ctx, ...B(a, b), K.w, 5);
              tx(ctx, lab, B(a, b)[0] + dx, B(a, b)[1] + dy, { size: 14, color: K.w, align: 'left', bold: true });
            });
            tx(ctx, 'u + v', B(3, 2)[0] + 8, B(3, 2)[1] + 10, { size: 13, color: K.w, align: 'left' });
          });
          fade(ctx, p.im, () => {
            [[1, 2, '5', -10, -10], [3, 0, '9', 8, 14]].forEach(([a, b, lab, dx, dy]) => {
              seg(ctx, ...B(0, 0), ...B(a, b), K.U, { width: 2.2 });
              vec(ctx, ...B(2, 1), ...B(a, b), K.U, { width: 1.6, dash: [4, 3], head: 8 });
              dot(ctx, ...B(a, b), K.U, 5);
              tx(ctx, lab, B(a, b)[0] + dx, B(a, b)[1] + dy, { size: 14, color: K.U, align: dx < 0 ? 'right' : 'left', bold: true });
            });
            tx(ctx, 'u + iv', B(1, 2)[0] + 8, B(1, 2)[1] - 12, { size: 13, color: K.U, align: 'left' });
          });
          vec(ctx, ...B(0, 0), ...B(1, 1), K.v, { width: 2.4 });
          vec(ctx, ...B(0, 0), ...B(-1, 1), K.v, { width: 2, dash: [5, 4] });
          bow(ctx, ...B(1.05, 1.15), ...B(-0.95, 1.15), C.GREY_B, { bend: -18, width: 1.4, head: 7 });
          tx(ctx, '· i', B(0, 1.42)[0], B(0, 1.42)[1], { size: 13, color: C.GREY_B });
          vec(ctx, ...B(0, 0), ...B(2, 1), K.v, { width: 3.2 });
          tx(ctx, 'u', B(2, 1)[0] + 6, B(2, 1)[1] + 2, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'v', B(1, 1)[0] - 6, B(1, 1)[1] - 6, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'iv', B(-1, 1)[0] - 6, B(-1, 1)[1] - 4, { size: 15, color: K.v, align: 'right' });
          fade(ctx, p.fin, () => {
            dot(ctx, ...B(3, -1), K.s, 6.5);
            tx(ctx, '⟨u, v⟩ = 3 − i', B(3, -1)[0] - 12, B(3, -1)[1] + 2, { size: 14, color: K.s, align: 'right', bold: true });
          });
          lines(ctx, cx, 104, 22, ['V = C,  ⟨z, w⟩ = z conj(w)', ['u = 2 + i,  v = 1 + i', K.v], ['iv = −1 + i:  v turned by 90°', K.v, false, 13.5]]);
          lines(ctx, cx, 180, 22, ['u ± v and u ± iv lie on', 'the circle of radius |v| = √2', 'around u'], { color: C.GREY_B, size: 13.5 });
          fade(ctx, p.fin, () => lines(ctx, cx, 256, 22, [['⟨u, v⟩ = (2 + i)(1 − i)', K.s], ['= 3 − i', K.s, true]]));
          fade(ctx, p.re, () => lines(ctx, 580, 354, 24, [['‖u + v‖^{2} = |3 + 2i|^{2} = 13', K.w], ['‖u − v‖^{2} = |1|^{2} = 1', K.w], ['13 − 1 = 12 = 4 Re⟨u, v⟩', K.s, true]]));
          fade(ctx, p.im, () => lines(ctx, 816, 354, 24, [['‖u + iv‖^{2} = |1 + 2i|^{2} = 5', K.U], ['‖u − iv‖^{2} = |3|^{2} = 9', K.U], ['5 − 9 = −4 = 4 Im⟨u, v⟩', K.s, true]]));
          fade(ctx, p.fin, () => tx(ctx, '12 + (−4)i = 4(3 − i):  ⟨u, v⟩ = 3 − i from four norms', 696, 444, { size: 14.5, color: K.hi, bold: true }));
        });
      });
    }, { eA: 1, eB: 0, t: 0, cx: 0, re: 0, im: 0, fin: 0 });
    const n = F.note(s, '6A.25 (⇒): Assume ‖(x, y)‖ = (|x|^{p} + |y|^{p})^{1/p} (p > 0) comes from an inner product on R^{2}.');
    s.step('6A.25 (⇐): If p = 2, ‖(x, y)‖ = √(x<sup>2</sup> + y<sup>2</sup>) is the norm of the Euclidean inner product on R<sup>2</sup>.', t => {
      F.say(t, n, '6A.25 (⇒): Assume ‖(x, y)‖ = (|x|^{p} + |y|^{p})^{1/p} (p > 0) comes from an inner product on R^{2}.');
    });
    s.step('6A.25 Apply Parallelogram Equality (6.21) to u = (1, 0) and v = (0, 1) (where ‖u‖ = ‖v‖ = 1).', t => {
      t.to(L, { t: 1 }, { dur: 1.4 });
      F.say(t, n, '‖u + v‖ = ‖u − v‖ = (1 + 1)^{1/p} = 2^{1/p} ⇒ 2^{2/p} + 2^{2/p} = 2(1 + 1) ⇒ 2^{2/p} = 2 ⇒ p = 2.');
    });
    s.step('6A.26 Over F = R (⟨v, u⟩ = ⟨u, v⟩): ‖u + v‖<sup>2</sup> = ‖u‖<sup>2</sup> + 2⟨u, v⟩ + ‖v‖<sup>2</sup> and ‖u − v‖<sup>2</sup> = ‖u‖<sup>2</sup> − 2⟨u, v⟩ + ‖v‖<sup>2</sup>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      F.say(t, n, 'Subtract and divide by 4: (‖u + v‖^{2} − ‖u − v‖^{2}) / 4 = 4⟨u, v⟩ / 4 = ⟨u, v⟩.');
    });
    s.step('6A.27 Over F = C (⟨v, u⟩ = conj(⟨u, v⟩)): ‖u + v‖<sup>2</sup> − ‖u − v‖<sup>2</sup> = 2(⟨u, v⟩ + conj(⟨u, v⟩)) = 4 Re⟨u, v⟩.', t => {
      t.to(L, { cx: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { re: 1 }, { dur: 1 });
      t.then(0.3);
      t.to(L, { im: 1 }, { dur: 1 });
      F.say(t, n, 'Replace v by i v (using ⟨u, iv⟩ = −i⟨u, v⟩ and ⟨iv, u⟩ = i conj(⟨u, v⟩)): ‖u + iv‖^{2} − ‖u − iv‖^{2} = 4 Im⟨u, v⟩.');
    });
    s.step('6A.27 Multiply the second difference by i and add: 4 Re⟨u, v⟩ + 4i Im⟨u, v⟩ = 4⟨u, v⟩', t => {
      t.to(L, { fin: 1 }, { dur: 1.2 });
      F.say(t, n, 'Dividing by 4 recovers ⟨u, v⟩ uniquely from the norm alone.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 6A.28
  (function () {
    if (!document.getElementById('s-6a28-jordan-von-neumann-proof')) return;
    const s = new Scene('#s-6a28-jordan-von-neumann-proof');
    F.title(s, 'Exercise 6A.28: a norm that satisfies the parallelogram equality comes from an inner product');
    // The example norm on R^2: ||(x, y)||^2 = x^2 + xy + y^2 (it satisfies 6.21; its unit ball is a tilted ellipse).
    const N = (x, y) => x * x + x * y + y * y;
    const ell = P => {
      const pts = [];
      for (let i = 0; i <= 120; i++) {
        const th = i / 120 * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th), r = 1 / Math.sqrt(1 + c * sn);
        pts.push([P.X(r * c), P.Y(r * sn)]);
      }
      return pts;
    };
    const PL = plane({ x: 40, y: 92, w: 460, h: 360, xr: [-1.6, 3.6], yr: [-1.4, 2.4] });
    const P1 = plane({ x: 40, y: 92, w: 224, h: 196, xr: [-0.6, 4.4], yr: [-0.6, 3.4] });
    const P2 = plane({ x: 280, y: 92, w: 224, h: 196, xr: [-0.6, 4.4], yr: [-0.6, 3.4] });
    const PT = plane({ x: 76, y: 96, w: 400, h: 312, xr: [-2.3, 2.3], yr: [-6.2, 6.2], equal: false, grid: false });
    const PC = plane({ x: 44, y: 92, w: 460, h: 370, xr: [-1.9, 3.6], yr: [-0.7, 3.5] });
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 24, 50, 492, 422, { color: K.s });
      panel(ctx, 528, 50, 408, 422, { color: K.f });
      const cx = 732;
      // ---- mode 1: B(u, v) and B(v, v)
      fade(ctx, p.m1, () => {
        tx(ctx, 'Step 1:  B(u, v) = (‖u + v‖^{2} − ‖u − v‖^{2})/4', 270, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        PL.draw(ctx);
        const A = at(PL);
        poly(ctx, ell(PL), K.s, { fa: 0.1, fill: K.s, width: 1.8 });
        tx(ctx, '‖x‖ = 1', A(-1.5, 1.3)[0], A(-1.5, 1.3)[1], { size: 13.5, color: K.s, align: 'left' });
        const ux = 2 - p.col, uy = 1 - p.col;
        seg(ctx, ...A(ux, uy), ...A(ux + 1, uy), C.GREY_B, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...A(1, 0), ...A(ux + 1, uy), C.GREY_B, { width: 1.2, dash: [4, 4] });
        vec(ctx, ...A(0, 0), ...A(ux + 1, uy), K.w, { width: 2.6 });
        fade(ctx, 1 - p.col, () => vec(ctx, ...A(1, 0), ...A(ux, uy), K.U, { width: 2.6 }));
        vec(ctx, ...A(0, 0), ...A(ux, uy), K.v, { width: 3.2 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.2 });
        tx(ctx, 'v', A(1, 0)[0] - 4, A(1, 0)[1] + 16, { size: 15, color: K.v });
        fade(ctx, 1 - p.col, () => {
          tx(ctx, 'u', A(ux, uy)[0] - 8, A(ux, uy)[1] - 6, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'u − v', A(2.2, 0.25)[0], A(2.2, 0.25)[1], { size: 14, color: K.U, align: 'left' });
          tx(ctx, '‖u − v‖^{2} = ' + fmt(N(ux - 1, uy)), A(2.2, 0.25)[0], A(2.2, 0.25)[1] + 20, { size: 13.5, color: K.U, align: 'left' });
        });
        tx(ctx, 'u + v', A(ux + 1, uy)[0] + 8, A(ux + 1, uy)[1] - 18, { size: 14, color: K.w, align: 'left' });
        tx(ctx, '‖u + v‖^{2} = ' + fmt(N(ux + 1, uy)), A(ux + 1, uy)[0] + 8, A(ux + 1, uy)[1] + 2, { size: 13.5, color: K.w, align: 'left' });
        fade(ctx, p.col, () => {
          tx(ctx, 'u = v,  u + v = 2v,  u − v = 0', 270, 436, { size: 14, color: K.hi });
          dot(ctx, ...A(1, 0), K.U, 5);
        });
        lines(ctx, cx, 96, 22, [['a norm that satisfies 6.21:', C.GREY_B, false, 13.5], ['‖(x, y)‖^{2} = x^{2} + xy + y^{2}', K.s], ['its unit ball is the tilted ellipse', K.s, false, 13.5]]);
        lines(ctx, cx, 174, 24, [['B(u, v) = (‖u + v‖^{2} − ‖u − v‖^{2})/4', K.f], 'u = (2, 1),  v = (1, 0):  (13 − 3)/4 = 2.5']);
        fade(ctx, p.col, () => {
          lines(ctx, cx, 234, 22, [['slide u onto v:', C.GREY_B, false, 13.5], 'B(v, v) = (‖2v‖^{2} − ‖0‖^{2})/4', ['= (4 − 0)/4 = 1 = ‖v‖^{2}', K.s, true]]);
          lines(ctx, cx, 318, 24, [['so B(v, v) = ‖v‖^{2} > 0 when v ≠ 0', K.s], 'B(u, v) = B(v, u) since ‖u − v‖ = ‖v − u‖', 'B(u, −v) = −B(u, v) since ‖−x‖ = ‖x‖']);
        });
      });
      // ---- mode 2: additivity from two parallelograms
      fade(ctx, p.m2, () => {
        tx(ctx, 'Step 2:  6.21 on two parallelograms', 270, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        [[P1, 1, K.w, 'x', 'y'], [P2, -1, K.U, 'x′', 'y′']].forEach(([P, sg, col, xl, yl]) => {
          P.draw(ctx);
          const A = at(P);
          const X = [2 + sg, 1], Y = [1, 2], S = [X[0] + 1, 3];
          poly(ctx, [A(0, 0), A(...X), A(...S), A(...Y)], col, { fa: 0.1, width: 1.4 });
          seg(ctx, ...A(0, 0), ...A(...S), col, { width: 2.6 });
          seg(ctx, ...A(...Y), ...A(...X), col, { width: 2.6, dash: [6, 3] });
          vec(ctx, ...A(0, 0), ...A(2, 1), K.v, { width: 2.2, head: 8 });
          vec(ctx, ...A(2, 1), ...A(...X), K.v, { width: 2.2, head: 7, dash: sg < 0 ? [4, 3] : [] });
          tx(ctx, xl, A(...X)[0] + (sg > 0 ? 8 : 10), A(...X)[1] + 10, { size: 14.5, color: col, align: 'left' });
          tx(ctx, yl, A(...Y)[0] - 8, A(...Y)[1] - 4, { size: 14.5, color: col, align: 'right' });
          tx(ctx, xl + ' + ' + yl, A(...S)[0] + 6, A(...S)[1] - 10, { size: 13.5, color: col, align: 'left' });
          tx(ctx, sg > 0 ? 'u_{1} + v' : 'u_{1} − v', P.x + P.w / 2, P.y + P.h + 14, { size: 13.5, color: K.v });
          fade(ctx, p.m3, () => {
            const n2 = N(...S), nd = N(X[0] - 1, X[1] - 2), nx = N(...X);
            tx(ctx, fmt(n2), A(...S)[0] + 6, A(...S)[1] + 10, { size: 14, color: K.hi, align: 'left', bold: true });
            const md = [(X[0] + 1) / 2 + 0.25, 1.5];
            tx(ctx, fmt(nd), A(...md)[0] + 8, A(...md)[1] + 6, { size: 14, color: K.hi, align: 'left', bold: true });
            tx(ctx, fmt(nx), A(X[0] / 2, X[1] / 2)[0] + 4, A(X[0] / 2, X[1] / 2)[1] + 16, { size: 13.5, color: K.hi });
            tx(ctx, '7', A(0.5, 1)[0] - 10, A(0.5, 1)[1], { size: 13.5, color: K.hi, align: 'right' });
          });
        });
        lines(ctx, 270, 318, 22, [['left: x = u_{1} + v,  y = u_{2}', K.w, false, 13.5], ['right: x′ = u_{1} − v,  y′ = u_{2}', K.U, false, 13.5]]);
        lines(ctx, cx, 96, 22, [['u_{1} = (2, 1),  u_{2} = (1, 2),  v = (1, 0)', K.v]]);
        lines(ctx, cx, 124, 22, [['6.21 on x = u_{1} + v,  y = u_{2}:', K.w], '‖x + y‖^{2} + ‖x − y‖^{2} = 2‖x‖^{2} + 2‖y‖^{2}', '37 + 3 = 2 · 13 + 2 · 7']);
        lines(ctx, cx, 198, 22, [['6.21 on x′ = u_{1} − v,  y′ = u_{2}:', K.U], '‖x′ + y′‖^{2} + ‖x′ − y′‖^{2} = 2‖x′‖^{2} + 2‖y′‖^{2}', '19 + 1 = 2 · 3 + 2 · 7']);
        fade(ctx, p.m3, () => {
          lines(ctx, cx, 278, 24, [['subtract:  37 − 19 + 3 − 1 = 2(13 − 3)', K.hi], '4B(u_{1} + u_{2}, v) + 4B(u_{1} − u_{2}, v) = 8B(u_{1}, v)', '18 + 2 = 20']);
          lines(ctx, cx, 354, 22, ['swap u_{1}, u_{2}:  B(u_{2} − u_{1}, v) = −B(u_{1} − u_{2}, v)', '18 − 2 = 16 = 8B(u_{2}, v)']);
          lines(ctx, cx, 410, 24, [['add:  8B(u_{1} + u_{2}, v) = 8B(u_{1}, v) + 8B(u_{2}, v)', K.s], ['36 = 20 + 16', K.s, true]]);
          // B values as bars
          const k = 56, x0 = 176;
          [['B(u_{1}, v)', [2.5], '2.5'], ['B(u_{2}, v)', [2], '2'], ['B(u_{1} + u_{2}, v)', [2.5, 2], '4.5']].forEach(([lab, vs, val], i) => {
            const y = 380 + i * 26;
            tx(ctx, lab, x0 - 8, y, { size: 13.5, color: K.f, align: 'right' });
            let bx = x0;
            vs.forEach((v, j) => { bar(ctx, bx, y, v, k, K.s, { a: j || i === 1 ? 0.5 : 0.85 }); bx += v * k; });
            tx(ctx, val, bx + 8, y, { size: 14, color: K.s, align: 'left' });
          });
          tx(ctx, '(37 − 19)/4 = 4.5 = 2.5 + 2', 270, 458, { size: 13.5, color: K.s });
        });
      });
      // ---- mode 4: real homogeneity
      fade(ctx, p.m4, () => {
        tx(ctx, 'Step 3:  B(tu, v) = tB(u, v),  from Z to Q to R', 270, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        PT.draw(ctx);
        seg(ctx, PT.X(0), PT.y, PT.X(0), PT.y + PT.h, C.GREY_C, { width: 1.4 });
        [-2, -1, 1, 2].forEach(v => tx(ctx, String(v).replace('-', '−'), PT.X(v), PT.Y(0) + 14, { size: 12.5, font: 'sans', color: C.GREY_C }));
        [-5, 5].forEach(v => tx(ctx, String(v).replace('-', '−'), PT.X(0) - 8, PT.Y(v), { size: 12.5, font: 'sans', color: C.GREY_C, align: 'right' }));
        tx(ctx, 't', PT.x + PT.w + 10, PT.Y(0), { size: 15, color: C.GREY_B });
        tx(ctx, 'B(tu, v)', PT.X(0) + 8, PT.y + 2, { size: 14, color: K.f, align: 'left' });
        if (p.r > 0.001) {
          const t1 = lerp(-2.3, 2.3, p.r);
          seg(ctx, PT.X(-2.3), PT.Y(-2.3 * 2.5), PT.X(t1), PT.Y(t1 * 2.5), K.s, { width: 2.6 });
        }
        fade(ctx, p.q, () => {
          for (let k = -18; k <= 18; k++) if (k % 8) dot(ctx, PT.X(k / 8), PT.Y(2.5 * k / 8), K.hi, 2.6);
          for (let k = -6; k <= 6; k++) if (k % 3) dot(ctx, PT.X(k / 3), PT.Y(2.5 * k / 3), K.hi, 2.6);
        });
        fade(ctx, p.z, () => {
          for (let k = -2; k <= 2; k++) dot(ctx, PT.X(k), PT.Y(2.5 * k), K.f, 5.5);
          tx(ctx, '(1, 2.5)', PT.X(1) + 10, PT.Y(2.5) + 10, { size: 13, color: K.f, align: 'left' });
        });
        fade(ctx, p.z, () => { dot(ctx, 110, 440, K.f, 5.5); tx(ctx, 't ∈ Z', 120, 440, { size: 13.5, color: K.f, align: 'left' }); });
        fade(ctx, p.q, () => { dot(ctx, 230, 440, K.hi, 3); tx(ctx, 't ∈ Q', 240, 440, { size: 13.5, color: K.hi, align: 'left' }); });
        fade(ctx, p.r, () => legend(ctx, 330, 440, K.s, 't ∈ R'));
        lines(ctx, cx, 96, 22, [['u = (2, 1),  v = (1, 0):  B(u, v) = 2.5', K.v]]);
        lines(ctx, cx, 130, 22, [['t ∈ Z:  additivity gives', K.f], 'B(nu, v) = nB(u, v),  B(−u, v) = −B(u, v)']);
        lines(ctx, cx, 186, 22, [['t = a/b ∈ Q:', K.hi], 'bB((a/b)u, v) = B(au, v) = aB(u, v)']);
        lines(ctx, cx, 242, 22, [['t ∈ R:  by the triangle inequality', K.s], '|‖tu + v‖ − ‖su + v‖| ≤ |t − s| ‖u‖,', 'so t ↦ B(tu, v) is continuous', 'and equals tB(u, v) on the dense set Q']);
        lines(ctx, cx, 346, 24, [['B(tu, v) = 2.5 t for every real t', K.s, true], ['the example: B(x, y) = x_{1}y_{1} + (x_{1}y_{2} + x_{2}y_{1})/2 + x_{2}y_{2}', C.GREY_B, false, 12.5]]);
      });
      // ---- mode 5: complex case
      fade(ctx, p.m5, () => {
        tx(ctx, 'Step 4:  over C, multiplying by i keeps every norm', 270, 70, { size: 14.5, font: 'sans', color: K.f, bold: true });
        PC.draw(ctx);
        const A = at(PC);
        tx(ctx, 'Re', PC.x + PC.w - 2, PC.Y(0) - 12, { size: 13, color: C.GREY_B, align: 'right' });
        tx(ctx, 'Im', PC.X(0) + 8, PC.y + 10, { size: 13, color: C.GREY_B, align: 'left' });
        clipP(ctx, PC, () => circ(ctx, ...A(0, 0), PC.k, K.s, { dash: [5, 4], width: 1.4 }));
        tx(ctx, '|z| = 1', A(0.55, -0.55)[0] + 4, A(0.55, -0.55)[1] + 8, { size: 13, color: K.s, align: 'left' });
        const an = p.rot * Math.PI / 2, rot = (x, y) => [x * Math.cos(an) - y * Math.sin(an), x * Math.sin(an) + y * Math.cos(an)];
        const draw = (f, al, dash) => fade(ctx, al, () => {
          seg(ctx, ...A(...f(2, 1)), ...A(...f(3, 1)), C.GREY_B, { width: 1.2, dash: [4, 4] });
          seg(ctx, ...A(...f(1, 0)), ...A(...f(3, 1)), C.GREY_B, { width: 1.2, dash: [4, 4] });
          vec(ctx, ...A(0, 0), ...A(...f(3, 1)), K.w, { width: 2.4, dash });
          vec(ctx, ...A(...f(1, 0)), ...A(...f(2, 1)), K.U, { width: 2.4, dash });
          vec(ctx, ...A(0, 0), ...A(...f(2, 1)), K.v, { width: 3, dash });
          vec(ctx, ...A(0, 0), ...A(...f(1, 0)), K.v, { width: 3, dash });
        });
        draw((x, y) => [x, y], 1, []);
        tx(ctx, 'u', A(2, 1)[0] + 2, A(2, 1)[1] - 12, { size: 15, color: K.v });
        tx(ctx, 'v', A(1, 0)[0] + 2, A(1, 0)[1] + 16, { size: 15, color: K.v });
        tx(ctx, '|u + v|^{2} = 10', A(3.5, -0.18)[0], A(3.5, -0.18)[1], { size: 13.5, color: K.w, align: 'right' });
        tx(ctx, '|u − v|^{2} = 2', A(3.5, -0.45)[0], A(3.5, -0.45)[1], { size: 13.5, color: K.U, align: 'right' });
        if (p.rot > 0.01) {
          draw(rot, 0.9, [6, 4]);
          ctx.save(); ctx.strokeStyle = C.GREY_C; ctx.lineWidth = 1.2; ctx.setLineDash([2, 4]); ctx.beginPath();
          ctx.arc(PC.X(0), PC.Y(0), Math.sqrt(5) * PC.k, -Math.atan2(1, 2) - an, -Math.atan2(1, 2)); ctx.stroke(); ctx.restore();
        }
        fade(ctx, Math.max(0, (p.rot - 0.8) * 5), () => {
          tx(ctx, 'iu', A(-1, 2)[0] - 8, A(-1, 2)[1] - 4, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'iv', A(0, 1)[0] - 8, A(0, 1)[1] + 4, { size: 15, color: K.v, align: 'right' });
          tx(ctx, '|i(u + v)|^{2} = 10', A(-1, 3)[0] + 10, A(-1, 3)[1] + 4, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, '|i(u − v)|^{2} = 2', A(-0.5, 1.5)[0] - 12, A(-0.5, 1.5)[1] + 4, { size: 13.5, color: K.U, align: 'right' });
          tx(ctx, 'B(iu, iv) = (10 − 2)/4 = 2 = B(u, v)', A(1.9, 3.15)[0], A(1.9, 3.15)[1], { size: 14, color: K.hi, bold: true });
        });
        lines(ctx, cx, 96, 24, [['V = C with ‖z‖ = |z|:  u = 2 + i,  v = 1', K.v], '‖ix‖ = |i| ‖x‖ = ‖x‖, so B(iu, iv) = B(u, v)']);
        lines(ctx, cx, 162, 24, [['⟨u, v⟩ = B(u, v) + iB(u, iv)', K.f, true], 'B(u, v) = (|3 + i|^{2} − |1 + i|^{2})/4 = (10 − 2)/4 = 2', 'B(u, iv) = (|2 + 2i|^{2} − |2|^{2})/4 = (8 − 4)/4 = 1', ['⟨u, v⟩ = 2 + i = u conj(v)', K.s, true]]);
        lines(ctx, cx, 272, 24, ['B(u, iu) = (|1 + 3i|^{2} − |3 − i|^{2})/4 = 0', ['so ⟨u, u⟩ = B(u, u) = ‖u‖^{2}', K.s]]);
        lines(ctx, cx, 334, 24, ['⟨iu, v⟩ = −1 + 2i = i(2 + i) = i⟨u, v⟩', '⟨v, u⟩ = 2 − i = conj(⟨u, v⟩)', ['all inner product axioms hold', K.s, true]]);
      });
    }, { m1: 1, m2: 0, m3: 0, m4: 0, m5: 0, col: 0, z: 0, q: 0, r: 0, rot: 0 });
    const n = F.note(s, 'Gives positivity, definiteness, ‖v‖ = √(⟨v, v⟩), and symmetry B(u, v) = B(v, u) since ‖u − v‖ = ‖v − u‖.');
    s.step('6A.28 Step 1 (Real part B(u, v) = (‖u+v‖<sup>2</sup> − ‖u-v‖<sup>2</sup>)/4): check B(v, v) = (‖2v‖<sup>2</sup> − ‖0‖<sup>2</sup>)/4 = ‖v‖<sup>2</sup>.', t => {
      t.to(L, { col: 1 }, { dur: 1.6 });
      F.say(t, n, 'Gives positivity, definiteness, ‖v‖ = √(⟨v, v⟩), and symmetry B(u, v) = B(v, u) since ‖u − v‖ = ‖v − u‖.');
    });
    s.step('6A.28 Step 2 (Additivity B(u<sub>1</sub> + u<sub>2</sub>, v) = B(u<sub>1</sub>, v) + B(u<sub>2</sub>, v)):', t => {
      t.to(L, { m1: 0, m2: 1 }, { dur: 1 });
      F.say(t, n, "Apply parallelogram law to x = u_{1} + v, y = u_{2} and to x′ = u_{1} − v, y′ = u_{2}, then subtract the two results.");
    });
    s.step('6A.28 ‖u<sub>1</sub>+u<sub>2</sub>+v‖<sup>2</sup> − ‖u<sub>1</sub>+u<sub>2</sub>−v‖<sup>2</sup> + ‖u<sub>1</sub>−u<sub>2</sub>+v‖<sup>2</sup> − ‖u<sub>1</sub>−u<sub>2</sub>−v‖<sup>2</sup> = 2(‖u<sub>1</sub>+v‖<sup>2</sup> − ‖u<sub>1</sub>−v‖<sup>2</sup>).', t => {
      t.to(L, { m3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Swap u_{1} ↔ u_{2} (notice ‖u_{2}-u_{1}+v‖ = ‖u_{1}-u_{2}-v‖) and add: 8B(u_{1}+u_{2}, v) = 8B(u_{1}, v) + 8B(u_{2}, v).');
    });
    s.step('6A.28 Step 3 (Real homogeneity B(t u, v) = t B(u, v) for t ∈ R): additivity gives it for t ∈ Z, then for t ∈ Q.', t => {
      t.to(L, { m2: 0, m3: 0, m4: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { z: 1 }, { dur: 0.7 });
      t.then(0.2);
      t.to(L, { q: 1 }, { dur: 0.8 });
      t.then(0.2);
      t.to(L, { r: 1 }, { dur: 1.2 });
      F.say(t, n, 'By triangle inequality, t ↦ ‖t u +- v‖ is continuous on R, so B(t u, v) = t B(u, v) extends from Q to R.');
    });
    s.step('6A.28 Step 4 (Complex case ⟨u, v⟩ = B(u, v) + i B(u, iv)): since ‖i x‖ = |i| ‖x‖ = ‖x‖, B(iu, iv) = B(u, v).', t => {
      t.to(L, { m4: 0, m5: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { rot: 1 }, { dur: 1.6 });
      F.say(t, n, 'Yields ⟨v, u⟩ = conj(⟨u, v⟩), ⟨u, u⟩ = ‖u‖^{2} (since B(u, iu) = 0), and ⟨iu, v⟩ = i⟨u, v⟩.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 6A.29-6A.30
  (function () {
    if (!document.getElementById('s-6a29-6a30-product-and-complexification')) return;
    const s = new Scene('#s-6a29-6a30-product-and-complexification');
    F.title(s, 'Exercises 6A.29-6A.30: the inner product on V_{1} × ⋯ × V_{m} and on the complexification V_{C}');
    // 6A.29: m = 3, each V_k = R^2; v = ((1, 2), (-1, 1), (0, -2)), u = ((2, 1), (-2, 0), (1, 1))
    const Q = [36, 166, 296].map(x => plane({ x, y: 80, w: 116, h: 116, xr: [-2.4, 2.4], yr: [-2.4, 2.4], grid: false }));
    const vk = [[1, 2], [-1, 1], [0, -2]], uk = [[2, 1], [-2, 0], [1, 1]];
    const nv = [5, 2, 4], ip = [4, 2, -2];
    // 6A.30: V = R^2, u = (2, 1), v = (-1, 1), w = (1, -1), x = (0, 2)
    const QR = plane({ x: 470, y: 88, w: 220, h: 180, xr: [-1.6, 3.6], yr: [-1.6, 2.6] });
    const QI = plane({ x: 712, y: 88, w: 220, h: 180, xr: [-1.6, 3.6], yr: [-1.6, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- left: 6A.29
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 420, 422, { title: '6A.29  V_{1} × V_{2} × V_{3},  each V_{k} = R^{2}', color: K.v });
        Q.forEach((P, i) => {
          P.draw(ctx);
          const A = at(P);
          tx(ctx, 'V_{' + (i + 1) + '}', P.x + 4, P.y + 8, { size: 13.5, color: C.GREY_B, align: 'left' });
          fade(ctx, p.uk, () => vec(ctx, ...A(0, 0), ...A(...uk[i]), K.w, { width: 2.4, head: 8 }));
          vec(ctx, ...A(0, 0), ...A(...vk[i]), K.v, { width: 2.8, head: 9 });
          const e = A(...vk[i]);
          tx(ctx, 'v_{' + (i + 1) + '}', e[0] + (vk[i][0] < 0 ? -8 : 8), e[1] + (vk[i][1] < 0 ? 10 : -4), { size: 14.5, color: K.v, align: vk[i][0] < 0 ? 'right' : 'left' });
          fade(ctx, p.uk, () => {
            const f = A(...uk[i]);
            tx(ctx, 'u_{' + (i + 1) + '}', f[0] + (uk[i][0] < 0 ? -2 : 4), f[1] + 14, { size: 14.5, color: K.w, align: uk[i][0] < 0 ? 'right' : 'left' });
          });
          tx(ctx, '‖v_{' + (i + 1) + '}‖^{2} = ' + nv[i], P.x + P.w / 2, 212, { size: 14, color: K.s });
          fade(ctx, p.uk, () => tx(ctx, '⟨u_{' + (i + 1) + '}, v_{' + (i + 1) + '}⟩ = ' + String(ip[i]).replace('-', '−'), P.x + P.w / 2, 234, { size: 14, color: K.w }));
        });
        tx(ctx, '‖(v_{1}, v_{2}, v_{3})‖^{2} = 5 + 2 + 4 = 11 ≥ 0', 234, 264, { size: 14.5, color: K.s });
        let bx = 80;
        nv.forEach((v, i) => {
          bar(ctx, bx, 290, v, 22, K.s, { a: i % 2 ? 0.5 : 0.85, h: 16 });
          tx(ctx, '‖v_{' + (i + 1) + '}‖^{2}', bx + v * 11, 290, { size: 12.5, color: C.BG });
          bx += v * 22;
        });
        tx(ctx, '= 11', bx + 8, 290, { size: 14, color: K.s, align: 'left' });
        tx(ctx, 'the total is 0 only when every piece ‖v_{k}‖^{2} is 0', 234, 318, { size: 13.5, color: K.hi });
        fade(ctx, p.uk, () => {
          tx(ctx, '⟨(u_{1}, u_{2}, u_{3}), (v_{1}, v_{2}, v_{3})⟩ = 4 + 2 + (−2) = 4', 234, 350, { size: 14, color: K.w });
          tx(ctx, 'each axiom holds slot by slot, hence for the sum', 234, 372, { size: 13.5, color: C.GREY_B });
          tx(ctx, 'F^{n} =', 76, 410, { size: 15, color: C.GREY_A, align: 'right' });
          const sx = 86, cw = 46, gap = 28;
          ['F', 'F', '⋯', 'F'].forEach((f, i) => {
            if (i) tx(ctx, '×', sx + i * (cw + gap) - gap / 2, 410, { size: 15, color: C.GREY_B });
          });
          slots(ctx, sx, 395, ['x_{1}', 'x_{2}', '⋯', 'x_{n}'], { cw, ch: 30, gap, color: K.v, size: 14.5 });
          tx(ctx, '⟨x, y⟩ = x_{1} conj(y_{1}) + ⋯ + x_{n} conj(y_{n})', 234, 448, { size: 14, color: K.s });
        });
      });
      // ---- right: 6A.30
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 456, 50, 480, 422, { title: '6A.30  V_{C} = V × V,  u + iv ↔ (u, v),  V = R^{2}', color: K.U });
        const R = at(QR), I = at(QI), z = 1 - p.z0;
        QR.draw(ctx); QI.draw(ctx);
        tx(ctx, 'real parts', QR.x + QR.w / 2, QR.y + QR.h + 13, { size: 13.5, color: C.GREY_B });
        tx(ctx, 'imaginary parts', QI.x + QI.w / 2, QI.y + QI.h + 13, { size: 13.5, color: C.GREY_B });
        vec(ctx, ...R(0, 0), ...R(2, 1), K.v, { width: 2.8 });
        vec(ctx, ...R(0, 0), ...R(1, -1), K.w, { width: 2.8 });
        tx(ctx, 'u', R(2, 1)[0] + 2, R(2, 1)[1] - 12, { size: 15, color: K.v });
        tx(ctx, 'w', R(1, -1)[0] + 8, R(1, -1)[1] + 6, { size: 15, color: K.w, align: 'left' });
        vec(ctx, ...I(0, 0), ...I(-z, z), K.v, { width: 2.8 });
        vec(ctx, ...I(0, 0), ...I(0, 2 * z), K.w, { width: 2.8 });
        fade(ctx, z, () => {
          tx(ctx, 'v', I(-1, 1)[0] - 8, I(-1, 1)[1] - 2, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'x', I(0, 2)[0] - 8, I(0, 2)[1] + 2, { size: 15, color: K.w, align: 'right' });
        });
        fade(ctx, p.z0, () => { dot(ctx, ...I(0, 0), K.hi, 6); tx(ctx, 'v = x = 0', I(0, 0)[0] + 8, I(0, 0)[1] + 14, { size: 14, color: K.hi, align: 'left' }); });
        fade(ctx, p.sw, () => {
          bow(ctx, ...R(2.1, 0.8), ...R(1.2, -0.75), K.hi, { bend: -22, width: 1.6, head: 7 });
          bow(ctx, ...I(0.15, 1.9), ...I(-0.85, 1.15), K.hi, { bend: -20, width: 1.6, head: 7 });
          tx(ctx, 'swap', R(2.6, -0.4)[0], R(2.6, -0.4)[1], { size: 13.5, color: K.hi });
          tx(ctx, 'swap', I(0.4, 1.0)[0], I(0.4, 1.0)[1] + 6, { size: 13.5, color: K.hi, align: 'left' });
        });
        fade(ctx, p.hm, () => {
          vec(ctx, ...R(2, 1), ...R(3, 0), C.GREY_B, { width: 1.6, dash: [4, 3], head: 7 });
          vec(ctx, ...R(0, 0), ...R(3, 0), K.hi, { width: 2.8 });
          tx(ctx, 'u − v', R(3, 0)[0] - 2, R(3, 0)[1] + 16, { size: 14, color: K.hi });
          vec(ctx, ...I(-1, 1), ...I(1, 2), C.GREY_B, { width: 1.6, dash: [4, 3], head: 7 });
          vec(ctx, ...I(0, 0), ...I(1, 2), K.hi, { width: 2.8 });
          tx(ctx, 'u + v', I(1, 2)[0] + 8, I(1, 2)[1] + 4, { size: 14, color: K.hi, align: 'left' });
        });
        const cx = 696;
        lines(ctx, cx, 300, 23, [['u = (2, 1),  v = (−1, 1),  w = (1, −1),  x = (0, 2)', C.GREY_B, false, 13.5], ['⟨u + iv, w + ix⟩_{C} = ⟨u, w⟩ + ⟨v, x⟩ + i(⟨v, w⟩ − ⟨u, x⟩)', K.f], '= 1 + 2 + i(−2 − 2) = 3 − 4i']);
        fade(ctx, p.b3, () => {
          tx(ctx, '⟨u + i0, w + i0⟩_{C} = ⟨u, w⟩ + 0 + i(0 − 0) = ⟨u, w⟩ = 1', cx, 376, { size: 14, color: K.hi });
          fade(ctx, p.nb, () => {
            tx(ctx, '‖u + iv‖_{C}^{2} = ‖u‖^{2} + ‖v‖^{2} = 5 + 2 = 7', cx, 402, { size: 14, color: K.s });
            bar(ctx, 560, 428, 5, 30, K.s, { a: 0.85 });
            bar(ctx, 710, 428, 2, 30, K.s, { a: 0.5 });
            tx(ctx, '‖u‖^{2} = 5', 635, 428, { size: 12.5, color: C.BG });
            tx(ctx, '‖v‖^{2}', 740, 428, { size: 12.5, color: C.BG });
            tx(ctx, '= 7,  0 only if u = v = 0', 778, 428, { size: 13.5, color: K.s, align: 'left' });
          });
        });
        fade(ctx, p.b4, () => lines(ctx, cx, 376, 24, [['use ⟨w, u⟩ = ⟨u, w⟩ on the real space V:', C.GREY_B, false, 13.5], '⟨w + ix, u + iv⟩_{C} = 1 + 2 + i(2 − (−2)) = 3 + 4i', ['= conj(3 − 4i) = conj(⟨u + iv, w + ix⟩_{C})', K.s, true]]));
        fade(ctx, p.b5, () => lines(ctx, cx, 376, 24, ['(1 + i)(u + iv) = (u − v) + i(u + v) = (3, 0) + i(1, 2)', '⟨(3, 0) + i(1, 2), w + ix⟩_{C} = 3 + 4 + i(−1 − 0) = 7 − i', ['(1 + i)(3 − 4i) = 7 − i', K.s, true]]));
      });
    }, { eA: 1, eB: 0, uk: 0, z0: 0, nb: 0, sw: 0, hm: 0, b3: 0, b4: 0, b5: 0 });
    const n = F.note(s, 'A sum of m nonnegative real numbers is 0 iff each ‖v_{k}‖^{2} = 0 iff v_{k} = 0 for every k.');
    s.step('6A.29 Positivity & definiteness on V<sub>1</sub> × ⋯ × V<sub>m</sub>: ⟨(v<sub>1</sub>, …, v<sub>m</sub>), (v<sub>1</sub>, …, v<sub>m</sub>)⟩ = ‖v<sub>1</sub>‖<sup>2</sup> + ⋯ + ‖v<sub>m</sub>‖<sup>2</sup> ≥ 0.', t => {
      F.say(t, n, 'A sum of m nonnegative real numbers is 0 iff each ‖v_{k}‖^{2} = 0 iff v_{k} = 0 for every k.');
    });
    s.step('6A.29 Additivity, 1st-slot homogeneity, and conjugate symmetry hold term-by-term because each inner product on V<sub>k</sub> has them.', t => {
      t.to(L, { uk: 1 }, { dur: 1.2 });
      F.say(t, n, 'Notice F^{n} with Euclidean inner product is simply F × ⋯ × F.');
    });
    s.step('6A.30(b) First evaluate ⟨u + i0, w + i0⟩<sub>C</sub> = ⟨u, w⟩ + 0 + i(0 − 0) = ⟨u, w⟩ and ⟨u+iv, u+iv⟩<sub>C</sub> = ‖u‖<sup>2</sup> + ‖v‖<sup>2</sup>.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { z0: 1, b3: 1 }, { dur: 1.1 });
      t.then(0.4);
      t.to(L, { z0: 0, nb: 1 }, { dur: 1.1 });
      F.say(t, n, 'Immediately proves positivity, definiteness (‖u‖^{2} + ‖v‖^{2} = 0 ⇔ u = v = 0), and the norm formula.');
    });
    s.step('6A.30(a) Check conjugate symmetry (using real symmetry ⟨w, u⟩ = ⟨u, w⟩ on V):', t => {
      t.to(L, { b3: 0, nb: 0, b4: 1, sw: 1 }, { dur: 1.1 });
      F.say(t, n, 'conj(⟨w+ix, u+iv⟩_{C}) = ⟨w,u⟩ + ⟨x,v⟩ − i(⟨x,u⟩ − ⟨w,v⟩) = ⟨u,w⟩ + ⟨v,x⟩ + i(⟨v,w⟩ − ⟨u,x⟩).');
    });
    s.step('6A.30(a) Check complex homogeneity ⟨(a + bi)(u + iv), w + ix⟩<sub>C</sub> = ⟨(au − bv) + i(bu + av), w + ix⟩<sub>C</sub>.', t => {
      t.to(L, { b4: 0, sw: 0, b5: 1 }, { dur: 0.9 });
      t.then(0.1);
      t.to(L, { hm: 1 }, { dur: 1.2 });
      F.say(t, n, 'Real bilinearity expands directly to (a + bi)(⟨u,w⟩ + ⟨v,x⟩ + i(⟨v,w⟩ − ⟨u,x⟩)) = (a + bi)⟨u+iv, w+ix⟩_{C}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 6A.31-6A.34
  (function () {
    if (!document.getElementById('s-6a31-6a34-midpoint-tangents-apollonius')) return;
    const s = new Scene('#s-6a31-6a34-midpoint-tangents-apollonius');
    F.title(s, 'Exercises 6A.31-6A.34: the midpoint identity, at most one closest point, tangents to a sphere, Apollonius');
    // 6A.31 / 6A.34: w = (0, 0), u = (-1, -3), v = (3, -3), m = (1, -3), fourth vertex u + v - w = (2, -6)
    const PA = plane({ x: 36, y: 86, w: 292, h: 300, xr: [-1.8, 3.8], yr: [-6.5, 0.9], grid: false });
    // 6A.32: w = (0, 0), u = (-1.5, -2), v = (1.5, -2), m = (0, -2), E = [-2.7, 2.7] x [-3.7, -2]
    const PB = plane({ x: 362, y: 84, w: 272, h: 250, xr: [-2.9, 2.9], yr: [-3.9, 0.9], grid: false });
    // 6A.33: f(t) = (2 cos t, 2 sin t), f'(t) = (-2 sin t, 2 cos t)
    const PC = plane({ x: 666, y: 90, w: 260, h: 236, xr: [-3.0, 2.6], yr: [-2.4, 3.0], grid: false });
    const L = F.layer(s, (ctx, p) => {
      // ---- A: 6A.31 and 6A.34
      fade(ctx, 0.55 + 0.45 * p.eA, () => {
        panel(ctx, 24, 50, 316, 422, { color: K.s });
        fade(ctx, 1 - p.ap, () => tx(ctx, '6A.31  midpoint identity', 182, 70, { size: 14.5, font: 'sans', color: K.s, bold: true }));
        fade(ctx, p.ap, () => tx(ctx, '6A.34  Apollonius, w = 0', 182, 70, { size: 14.5, font: 'sans', color: K.s, bold: true }));
        PA.draw(ctx);
        const A = at(PA);
        fade(ctx, 1 - 0.6 * p.ap, () => {
          poly(ctx, [A(0, 0), A(-1, -3), A(2, -6), A(3, -3)], C.GREY_B, { dash: [5, 4], width: 1.3, fa: 0.05 });
          tx(ctx, 'u + v − w', A(2, -6)[0] + 8, A(2, -6)[1] + 2, { size: 13.5, color: C.GREY_B, align: 'left' });
        });
        seg(ctx, ...A(0, 0), ...A(2, -6), K.s, { width: 1.6, dash: [2, 4] });
        seg(ctx, ...A(0, 0), ...A(-1, -3), K.v, { width: 2.6 });
        seg(ctx, ...A(0, 0), ...A(3, -3), K.v, { width: 2.6 });
        seg(ctx, ...A(-1, -3), ...A(3, -3), K.U, { width: 2.6 });
        seg(ctx, ...A(0, 0), ...A(1, -3), K.s, { width: 3 });
        dot(ctx, ...A(0, 0), C.WHITE, 4.5); dot(ctx, ...A(-1, -3), K.v, 4.5); dot(ctx, ...A(3, -3), K.v, 4.5); dot(ctx, ...A(1, -3), K.hi, 5);
        tx(ctx, 'w', A(0, 0)[0] - 8, A(0, 0)[1] - 6, { size: 15, color: C.WHITE, align: 'right' });
        tx(ctx, 'u', A(-1, -3)[0] - 8, A(-1, -3)[1] + 4, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v', A(3, -3)[0] + 8, A(3, -3)[1] + 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'm', A(1, -3)[0] + 2, A(1, -3)[1] + 16, { size: 15, color: K.hi });
        fade(ctx, 1 - p.ap, () => {
          tx(ctx, '10', A(-0.5, -1.5)[0] - 8, A(-0.5, -1.5)[1], { size: 13.5, color: K.v, align: 'right' });
          tx(ctx, '18', A(1.5, -1.5)[0] + 8, A(1.5, -1.5)[1] - 4, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, '10', A(0.5, -1.5)[0] + 6, A(0.5, -1.5)[1] + 8, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '16', A(2.2, -3)[0], A(2.2, -3)[1] + 14, { size: 13.5, color: K.U });
          lines(ctx, 182, 404, 22, [['squared lengths shown;  x = w − u,  y = w − v', C.GREY_B, false, 12.5], ['4 · 10 + 16 = 2(10 + 18) = 56', K.s], ['‖w − m‖^{2} = 28/2 − 16/4 = 10', K.s, true]]);
        });
        fade(ctx, p.ap, () => {
          tx(ctx, 'a', A(-0.5, -1.5)[0] - 8, A(-0.5, -1.5)[1], { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'b', A(1.5, -1.5)[0] + 8, A(1.5, -1.5)[1] - 4, { size: 15, color: K.v, align: 'left' });
          tx(ctx, 'd', A(0.5, -1.5)[0] + 6, A(0.5, -1.5)[1] + 8, { size: 15, color: K.s, align: 'left' });
          tx(ctx, 'c', A(2.2, -3)[0], A(2.2, -3)[1] + 14, { size: 15, color: K.U });
          lines(ctx, 182, 404, 22, [['a^{2} = 10,  b^{2} = 18,  c^{2} = 16,  d^{2} = 10', C.GREY_B, false, 13.5], ['a^{2} + b^{2} = 10 + 18 = 28', K.s], ['c^{2}/2 + 2d^{2} = 8 + 20 = 28', K.s, true]]);
        });
      });
      // ---- B: 6A.32
      fade(ctx, 0.55 + 0.45 * p.eB, () => {
        panel(ctx, 352, 50, 292, 422, { title: '6A.32  at most one closest point', color: K.U });
        const B = at(PB);
        poly(ctx, [B(-2.7, -2), B(2.7, -2), B(2.7, -3.7), B(-2.7, -3.7)], K.U, { fa: 0.16, width: 1.6 });
        tx(ctx, 'E', B(2.3, -3.3)[0], B(2.3, -3.3)[1], { size: 16, color: K.U });
        tx(ctx, 'E holds midpoints', B(-0.2, -3.3)[0], B(-0.2, -3.3)[1], { size: 13, color: K.U });
        clipP(ctx, PB, () => circ(ctx, ...B(0, 0), 2.5 * PB.k, K.s, { dash: [5, 4], width: 1.4 }));
        seg(ctx, ...B(0, 0), ...B(-1.5, -2), K.v, { width: 2.4 });
        seg(ctx, ...B(0, 0), ...B(1.5, -2), K.v, { width: 2.4 });
        dot(ctx, ...B(0, 0), C.WHITE, 4.5);
        tx(ctx, 'w', B(0, 0)[0], B(0, 0)[1] - 14, { size: 15, color: C.WHITE });
        dot(ctx, ...B(-1.5, -2), K.v, 5); dot(ctx, ...B(1.5, -2), K.v, 5);
        tx(ctx, 'u', B(-1.5, -2)[0] - 8, B(-1.5, -2)[1] + 12, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'v', B(1.5, -2)[0] + 8, B(1.5, -2)[1] + 12, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'd', B(-0.95, -0.9)[0] - 6, B(-0.95, -0.9)[1], { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'd', B(0.95, -0.9)[0] + 6, B(0.95, -0.9)[1], { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'radius d = 2.5', B(1.4, 0.55)[0], B(1.4, 0.55)[1], { size: 13, color: K.s, align: 'left' });
        fade(ctx, p.mid, () => {
          dot(ctx, ...B(0, -2), K.hi, 5.5);
          tx(ctx, 'm', B(0, -2)[0] + 6, B(0, -2)[1] + 14, { size: 15, color: K.hi, align: 'left' });
        });
        fade(ctx, p.cl, () => {
          seg(ctx, ...B(0, 0), ...B(0, -2), K.bad, { width: 3 });
          ra(ctx, ...B(0, -2), ...B(0, 0), ...B(1.5, -2), K.hi, 9);
          tx(ctx, '2', B(0, -1)[0] + 6, B(0, -1)[1], { size: 14, color: K.bad, align: 'left', bold: true });
        });
        fade(ctx, 1 - p.cl, () => lines(ctx, 498, 360, 22, [['suppose u, v ∈ E are both closest:', C.GREY_A, false, 13.5], ['‖w − u‖ = ‖w − v‖ = d', K.v], ['then m = (u + v)/2 ∈ E too', K.hi], ['test x = m', C.GREY_B, false, 13.5]].map((e, i) => (i >= 2 && p.mid < 0.5 ? null : e))));
        fade(ctx, p.cl, () => lines(ctx, 498, 360, 22, [['d^{2} ≤ ‖w − m‖^{2} = d^{2} − ‖u − v‖^{2}/4', C.GREY_A, false, 13.5], ['here: 6.25 ≤ 6.25 − 9/4 = 4', K.bad], ['m is closer than u and v', K.bad, false, 13.5], ['so ‖u − v‖ = 0:  u = v', K.s, true]]));
      });
      // ---- C: 6A.33
      fade(ctx, 0.55 + 0.45 * p.eC, () => {
        panel(ctx, 656, 50, 280, 422, { title: '6A.33  a curve on a sphere', color: K.w });
        const Cq = at(PC);
        PC.draw(ctx);
        circ(ctx, ...Cq(0, 0), 2 * PC.k, K.s, { width: 2, fill: K.s, fa: 0.05 });
        tx(ctx, '‖x‖ = c = 2', Cq(-1.2, -2.15)[0], Cq(-1.2, -2.15)[1], { size: 13, color: K.s });
        const ph = (50 + 85 * p.ph) * Math.PI / 180, fx = 2 * Math.cos(ph), fy = 2 * Math.sin(ph);
        ctx.save(); ctx.strokeStyle = K.v; ctx.lineWidth = 4; ctx.globalAlpha *= 0.55; ctx.beginPath();
        ctx.arc(PC.X(0), PC.Y(0), 2 * PC.k, -ph, -50 * Math.PI / 180); ctx.stroke(); ctx.restore();
        vec(ctx, ...Cq(0, 0), ...Cq(fx, fy), K.v, { width: 3 });
        vec(ctx, ...Cq(fx, fy), ...Cq(fx - 2 * Math.sin(ph), fy + 2 * Math.cos(ph)), K.w, { width: 3 });
        ra(ctx, ...Cq(fx, fy), ...Cq(0, 0), ...Cq(fx - Math.sin(ph), fy + Math.cos(ph)), K.hi, 10);
        dot(ctx, ...Cq(0, 0), C.GREY_A, 3.5);
        tx(ctx, 'f(t)', Cq(fx / 2, fy / 2)[0] + 10, Cq(fx / 2, fy / 2)[1] + 4, { size: 14.5, color: K.v, align: 'left' });
                const mx = Cq(fx - Math.sin(ph), fy + Math.cos(ph)), ox = Math.cos(ph), oy = -Math.sin(ph);
        tx(ctx, 'f′(t)', mx[0] + 18 * ox, mx[1] + 18 * oy, { size: 14.5, color: K.w });
        lines(ctx, 796, 340, 22, [['f(t) = (2 cos t, 2 sin t),  n = 2', C.GREY_B, false, 13], ['(Σ f_{k}g_{k})′ = Σ f_{k}′g_{k} + Σ f_{k}g_{k}′', C.GREY_A, false, 13.5], ['⟨f, g⟩′ = ⟨f′, g⟩ + ⟨f, g′⟩', K.f], ['⟨f(t), f(t)⟩ = c^{2}  ⇒  2⟨f′(t), f(t)⟩ = 0', C.GREY_A, false, 13.5], ['velocity ⊥ radius: tangent', K.hi, true]]);
      });
    }, { eA: 1, eB: 0, eC: 0, mid: 0, cl: 0, ph: 0, ap: 0 });
    const n = F.note(s, '4‖w − (u+v)/2‖^{2} + ‖u − v‖^{2} = 2(‖w − u‖^{2} + ‖w − v‖^{2}) → divide by 4 and rearrange.');
    s.step('6A.31 Apply Parallelogram Equality (6.21) to x = w − u and y = w − v (so x + y = 2(w − (u+v)/2) and x − y = v − u).', t => {
      F.say(t, n, '4‖w − (u+v)/2‖^{2} + ‖u − v‖^{2} = 2(‖w − u‖^{2} + ‖w − v‖^{2}) → divide by 4 and rearrange.');
    });
    s.step('6A.32 Suppose u, v ∈ E both minimize distance to w: ‖w − u‖ ≤ ‖w − x‖ and ‖w − v‖ ≤ ‖w − x‖ for all x ∈ E.', t => {
      t.to(L, { eA: 0, eB: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { mid: 1 }, { dur: 0.9 });
      F.say(t, n, 'First setting x = v and x = u forces ‖w − u‖ = ‖w − v‖ = d; next test x = m = (u + v)/2, which lies in E.');
    });
    s.step('6A.32 Since m ∈ E, d<sup>2</sup> ≤ ‖w − m‖<sup>2</sup> = (d<sup>2</sup> + d<sup>2</sup>)/2 − ‖u − v‖<sup>2</sup> / 4 = d<sup>2</sup> − ‖u − v‖<sup>2</sup> / 4.', t => {
      t.to(L, { cl: 1 }, { dur: 1.2 });
      F.say(t, n, 'Forces ‖u − v‖^{2} ≤ 0 ⇒ u = v (at most one closest point in any midpoint-convex set E).');
    });
    s.step("6A.33(a)-(c) Componentwise product rule gives (sum f<sub>k</sub> g<sub>k</sub>)′ = sum f<sub>k</sub>′ g<sub>k</sub> + sum f<sub>k</sub> g<sub>k</sub>′, that is ⟨f, g⟩' = ⟨f′, g⟩ + ⟨f, g′⟩.", t => {
      t.to(L, { eB: 0, eC: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { ph: 1 }, { dur: 2 });
      F.say(t, n, "If ‖f(t)‖ = c, differentiate ⟨f(t), f(t)⟩ = c^{2}: 2⟨f′(t), f(t)⟩ = 0 ⇒ f′(t) is tangent to the sphere.");
    });
    s.step('6A.34 Apollonius: place opposite vertex at w = 0 and base vertices at u, v with a = ‖u‖, b = ‖v‖, c = ‖u − v‖, median d = ‖(u + v)/2‖.', t => {
      t.to(L, { eC: 0, eA: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { ap: 1 }, { dur: 1.1 });
      F.say(t, n, 'Plug w = 0 into 6A.31: d^{2} = (a^{2} + b^{2})/2 − c^{2} / 4 → multiply by 2 to get a^{2} + b^{2} = c^{2}/2 + 2d^{2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 6A.35
  (function () {
    if (!document.getElementById('s-6a35-harmonic-sphere-dirichlet')) return;
    const s = new Scene('#s-6a35-harmonic-sphere-dirichlet');
    F.title(s, 'Exercise 6A.35: a harmonic p with p = q on ‖x‖ = 1, because T r = Δ((1 − ‖x‖^{2})r) is onto');
    // Example: n = 2, q = x^3 (m = 3), V = P_1(R^2) = span(1, x, y); T(1) = -4, T(x) = -8x, T(y) = -8y.
    // Tr = -Delta q = -6x gives r = 3x/4 and p = (x^3 - 3xy^2 + 3x)/4.
    const fq = (x, y) => x * x * x;
    const fb = (x, y) => 1 - x * x - y * y;
    const fc = (x, y) => (1 - x * x - y * y) * 0.75 * x;
    const fp = (x, y) => (x * x * x - 3 * x * y * y + 3 * x) / 4;
    const DX = [548, 700, 852], DY = 166, R = 60;
    const PG = plane({ x: 506, y: 318, w: 404, h: 112, xr: [0, 2 * Math.PI], yr: [-1.2, 1.2], equal: false, grid: false });
    // A disk heat map of f on the unit disk: orange above 0, blue below 0.
    function heat(ctx, cx, cy, f, a) {
      if (a <= 0.003) return;
      const c = 4;
      ctx.save();
      for (let py = cy - R; py < cy + R; py += c) for (let px = cx - R; px < cx + R; px += c) {
        const x = (px + c / 2 - cx) / R, y = -(py + c / 2 - cy) / R;
        if (x * x + y * y > 1) continue;
        const v = f(x, y);
        ctx.globalAlpha = a * (0.08 + 0.8 * Math.min(1, Math.abs(v)));
        ctx.fillStyle = v >= 0 ? K.p : K.v;
        ctx.fillRect(px, py, c, c);
      }
      ctx.restore();
    }
    // Ring of boundary values of f on the circle.
    function ring(ctx, cx, cy, f, a) {
      if (a <= 0.003) return;
      ctx.save(); ctx.lineWidth = 6;
      for (let i = 0; i < 90; i++) {
        const t0 = i / 90 * 2 * Math.PI, t1 = (i + 1.1) / 90 * 2 * Math.PI, v = f(Math.cos((t0 + t1) / 2), Math.sin((t0 + t1) / 2));
        ctx.globalAlpha = a * (0.15 + 0.85 * Math.min(1, Math.abs(v)));
        ctx.strokeStyle = v >= 0 ? K.p : K.v;
        ctx.beginPath(); ctx.arc(cx, cy, R + 5, -t1, -t0); ctx.stroke();
      }
      ctx.restore();
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the operator T on V
      panel(ctx, 24, 50, 428, 422, { title: 'n = 2,  q(x, y) = x^{3},  m = deg q = 3', color: K.p });
      fade(ctx, 0.55 + 0.45 * p.e1, () => {
        tx(ctx, 'V = P_{m−2}(R^{2}) = P_{1}(R^{2}),  dim V = 3', 238, 98, { size: 14.5, color: K.v });
        tx(ctx, 'basis', 150, 129, { size: 13.5, color: C.GREY_B, align: 'right' });
        slots(ctx, 162, 114, ['1', 'x', 'y'], { cw: 46, ch: 30, gap: 6, color: K.v });
        tx(ctx, 'q ∉ span: Δq = 6x ≠ 0, so q is not harmonic', 238, 164, { size: 13.5, color: K.bad });
      });
      fade(ctx, 0.4 + 0.6 * p.e2, () => {
        [[84, 96, 'r ∈ P_{1}', K.v], [238, 160, '(1 − ‖x‖^{2}) r ∈ P_{3}', K.p], [392, 96, 'Tr ∈ P_{1}', K.T]].forEach(([x, w, str, col]) => {
          panel(ctx, x - w / 2, 188, w, 30, { color: col, radius: 6 });
          tx(ctx, str, x, 204, { size: 14, color: col });
        });
        vec(ctx, 134, 203, 156, 203, C.GREY_B, { width: 1.8, head: 7 });
        vec(ctx, 320, 203, 342, 203, C.GREY_B, { width: 1.8, head: 7 });
        tx(ctx, 'multiplying raises degree by 2;  Δ lowers it by at least 2', 238, 236, { size: 13, color: C.GREY_B });
        tx(ctx, 'T(1) = −4,   T(x) = −8x,   T(y) = −8y', 238, 262, { size: 14.5, color: K.T });
        tx(ctx, 'M(T) =', 90, 324, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 98, 284, [['−4', '0', '0'], ['0', '−8', '0'], ['0', '0', '−8']], { cw: 40, ch: 27, size: 15,
          color: (r, c) => (r === c ? K.T : C.GREY_C), bg: (r, c) => (r === c && p.e4 > 0.5 ? K.hi : null) });
      });
      fade(ctx, p.e3, () => lines(ctx, 336, 290, 22, [['if Tr = 0, let h = (1 − ‖x‖^{2}) r', C.GREY_A, false, 13.5], ['Δh = 0, and h = 0 on ‖x‖ = 1', K.bad, false, 13.5]]));
      fade(ctx, p.e4, () => lines(ctx, 336, 340, 22, [['h = 0, so r = 0:  null T = {0}', K.s, false, 13.5], ['3.65:  T is onto V', K.s, true, 13.5]]));
      fade(ctx, p.e5, () => lines(ctx, 238, 398, 24, [['Tr = −Δq = −6x:  r = bx with −8b = −6,  b = 3/4', K.T, false, 13.5], ['p = x^{3} + (1 − x^{2} − y^{2}) · 3x/4', K.p], ['= (x^{3} − 3xy^{2} + 3x)/4,   Δp = 0', K.s, true]]));
      // ---- right: the three disks and the values on the circle
      panel(ctx, 464, 50, 472, 422, { color: C.GREY_D });
      heat(ctx, DX[0], DY, fq, 1);
      ring(ctx, DX[0], DY, fq, 1);
      heat(ctx, DX[1], DY, fb, 1 - p.e5);
      heat(ctx, DX[1], DY, fc, p.e5);
      heat(ctx, DX[2], DY, fp, p.e5);
      ring(ctx, DX[2], DY, fp, p.e5);
      DX.forEach(x => circ(ctx, x, DY, R, C.GREY_B, { width: 1.2 }));
      fade(ctx, 0.3 + 0.7 * p.e3, () => circ(ctx, DX[1], DY, R + 2, K.bad, { width: 3 }));
      tx(ctx, 'q = x^{3}', DX[0], 88, { size: 15, color: K.p });
      tx(ctx, 'Δq = 6x', DX[0], 244, { size: 13.5, color: K.bad });
      fade(ctx, 1 - p.e5, () => {
        tx(ctx, '1 − ‖x‖^{2}', DX[1], 88, { size: 15, color: K.p });
        tx(ctx, 'p = ?', DX[2], DY, { size: 16, color: C.GREY_B });
        tx(ctx, 'harmonic', DX[2], 244, { size: 13.5, color: C.GREY_B });
      });
      tx(ctx, '0 on ‖x‖ = 1', DX[1], 244, { size: 13.5, color: K.bad });
      fade(ctx, p.e5, () => {
        tx(ctx, '(1 − ‖x‖^{2}) · 3x/4', DX[1], 88, { size: 14.5, color: K.p });
        tx(ctx, 'p', DX[2], 88, { size: 15, color: K.p });
        tx(ctx, 'Δp = 0', DX[2], 244, { size: 13.5, color: K.s, bold: true });
        tx(ctx, '+', 624, DY, { size: 22, color: C.GREY_A });
        tx(ctx, '=', 776, DY, { size: 22, color: C.GREY_A });
      });
      // colour key
      for (let i = 0; i < 11; i++) {
        const v = -1 + i / 5;
        ctx.save(); ctx.globalAlpha = 0.08 + 0.8 * Math.abs(v); ctx.fillStyle = v >= 0 ? K.p : K.v; ctx.fillRect(640 + i * 12, 268, 12, 10); ctx.restore();
      }
      tx(ctx, '−1', 632, 273, { size: 12.5, color: K.v, align: 'right' });
      tx(ctx, '1', 780, 273, { size: 12.5, color: K.p, align: 'left' });
      tx(ctx, '0', 706, 288, { size: 12.5, color: C.GREY_B });
      // values on the circle, as functions of the angle θ
      tx(ctx, 'values on the circle ‖x‖ = 1 at angle θ', 708, 306, { size: 13.5, color: C.GREY_B });
      seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), C.GREY_C, { width: 1.3 });
      seg(ctx, PG.x, PG.y, PG.x, PG.y + PG.h, C.GREY_C, { width: 1.3 });
      [[Math.PI, 'π'], [2 * Math.PI, '2π']].forEach(([v, l]) => tx(ctx, l, PG.X(v), PG.Y(0) + 13, { size: 12.5, color: C.GREY_C }));
      [1, -1].forEach(v => tx(ctx, String(v).replace('-', '−'), PG.x - 6, PG.Y(v), { size: 12.5, color: C.GREY_C, align: 'right' }));
      const curve = (f, col, o) => {
        const pts = [];
        for (let i = 0; i <= 120; i++) { const th = i / 120 * 2 * Math.PI; pts.push([PG.X(th), PG.Y(f(Math.cos(th), Math.sin(th)))]); }
        poly(ctx, pts, col, Object.assign({ open: true }, o));
      };
      curve(fq, K.p, { width: 3.4 });
      tx(ctx, 'q = cos^{3} θ', PG.X(0.15), PG.Y(1.05), { size: 13, color: K.p, align: 'left' });
      fade(ctx, p.e3, () => {
        seg(ctx, PG.x, PG.Y(0), PG.x + PG.w, PG.Y(0), K.bad, { width: 2.6 });
        tx(ctx, '(1 − ‖x‖^{2}) r = 0', PG.X(5.6), PG.Y(0) + 13, { size: 13, color: K.bad, align: 'right' });
      });
      fade(ctx, p.e5, () => {
        curve(fp, K.hi, { width: 1.8, dash: [6, 5] });
        tx(ctx, 'p = q on the circle', PG.X(3.6), PG.Y(-0.85), { size: 13.5, color: K.hi, align: 'left', bold: true });
      });
    }, { e1: 1, e2: 0, e3: 0, e4: 0, e5: 0 });
    const n = F.note(s, 'Let V = P_{m−2}(R^{n}) be all polynomials on R^{n} of total degree ≤ m − 2, a finite-dimensional space.');
    s.step('6A.35 Setup: let q be a polynomial on R<sup>n</sup> of total degree ≤ m (if m &lt; 2, Δ q = 0 already and p = q works).', t => {
      F.say(t, n, 'Let V = P_{m−2}(R^{n}) be all polynomials on R^{n} of total degree ≤ m − 2, a finite-dimensional space.');
    });
    s.step('6A.35 Check T(r) = Δ((1 − ‖x‖<sup>2</sup>)r) maps V into V: for r ∈ P<sub>m−2</sub>(R<sup>n</sup>), (1 − x<sub>1</sub><sup>2</sup> − … − x<sub>n</sub><sup>2</sup>) r has total degree ≤ m.', t => {
      t.to(L, { e1: 0, e2: 1 }, { dur: 1.1 });
      F.say(t, n, 'Each second partial d^{2} / dx_{k}^{2} lowers total degree by at least 2, so T(r) lies in P_{m−2}(R^{n}) = V.');
    });
    s.step('6A.35 Prove T is injective using the given harmonic maximum-principle fact: suppose r ∈ V satisfies Tr = 0.', t => {
      t.to(L, { e3: 1 }, { dur: 1.1 });
      F.say(t, n, 'Then h(x) = (1 − ‖x‖^{2})r(x) is a harmonic function on R^{n} (Δ h = Tr = 0) that vanishes on ‖x‖ = 1.');
    });
    s.step('6A.35 By the given fact, h = 0 identically on R<sup>n</sup>, so r(x) = 0 for all ‖x‖ ≠ 1; by continuity r = 0, so T is injective.', t => {
      t.to(L, { e4: 1 }, { dur: 1.1 });
      F.say(t, n, 'By Theorem 3.65 (injective operator on finite-dim V is surjective), T : V → V is surjective.');
    });
    s.step('6A.35 Since deg q ≤ m, −Δ q lies in P<sub>m−2</sub>(R<sup>n</sup>) = V → pick r ∈ V with Tr = −Δ q and set p = q + (1 − ‖x‖<sup>2</sup>)r.', t => {
      t.to(L, { e3: 0.35, e5: 1 }, { dur: 1.4 });
      F.say(t, n, 'Then Δ p = Δ q + Tr = 0 (harmonic) and for ‖x‖ = 1, p(x) = q(x) + 0 = q(x).');
    });
    s.done();
  })();
})();
