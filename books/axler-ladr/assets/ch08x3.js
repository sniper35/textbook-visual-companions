/* Axler, Linear Algebra Done Right 4e, ch08x3 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade } = F;
  // Colour key of the book: vector/domain blue, codomain/image teal, map gold, scalar/dim green,
  // subspace purple, eigenvalue pink, polynomial orange, functional maroon, null space/failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, U2: C.PURPLE, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI;

  // ---------------------------------------------------------------- small helpers
  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // The line span((dx, dy)) through the origin of plane P, clipped to its box.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), Lr = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-Lr * dx / n), P.Y(-Lr * dy / n), P.X(Lr * dx / n), P.Y(Lr * dy / n), color, o));
  }
  // An arrow along the circle of radius R about (cx, cy), from angle a0 to a1 (radians, counterclockwise, y up).
  function arcA(ctx, cx, cy, R, a0, a1, color, o = {}) {
    const n = 40, pts = [];
    for (let i = 0; i <= n; i++) { const a = a0 + (a1 - a0) * i / n; pts.push([cx + R * Math.cos(a), cy - R * Math.sin(a)]); }
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.beginPath();
    pts.slice(0, n - 3).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore();
    vec(ctx, pts[n - 5][0], pts[n - 5][1], pts[n][0], pts[n][1], color, { width: o.width ?? 2, head: 9 });
  }
  function circle(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.2; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.restore();
  }
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // A chain "a -> b -> c" drawn left to right from x; labels in color, arrows in acol (labelled alab).
  function chain(ctx, x, y, labels, color, o = {}) {
    const size = o.size ?? 15, ar = o.ar ?? 30, gap = 6, acol = o.acol || K.T;
    let cx = x;
    labels.forEach((l, i) => {
      const col = typeof color === 'function' ? color(i) : color;
      cx += tx(ctx, l, cx, y, { size, color: col, align: 'left' }) + gap;
      if (i < labels.length - 1) {
        vec(ctx, cx, y, cx + ar, y, acol, { width: 2, head: 8 });
        if (o.alab) tx(ctx, o.alab, cx + ar / 2, y - 11, { size: 12.5, color: acol });
        cx += ar + gap;
      }
    });
    return cx;
  }
  // A bracket under (or over) [x1, x2] at height y with a label.
  function brace(ctx, x1, x2, y, label, color, o = {}) {
    const d = o.up ? -6 : 6;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
    ctx.moveTo(x1, y - d); ctx.lineTo(x1, y); ctx.lineTo(x2, y); ctx.lineTo(x2, y - d); ctx.stroke(); ctx.restore();
    if (label) tx(ctx, label, (x1 + x2) / 2, y + (o.up ? -12 : 13), { size: o.size ?? 13.5, color });
  }
  // A bar chart of dim null S^k for k = 0..K: the null-space tower drawn as a staircase.
  // o: { x, y, w, h, dims, ymax, col(k), hl(k) }
  function stair(ctx, o) {
    const K1 = o.dims.length, cw = o.w / K1, base = o.y + o.h, u = o.h / o.ymax;
    const Yv = v => base - v * u, Xk = k => o.x + (k + 0.5) * cw;
    ctx.save(); ctx.strokeStyle = '#1b1e27'; ctx.lineWidth = 1;
    for (let v = 1; v <= o.ymax; v++) { ctx.beginPath(); ctx.moveTo(o.x, Yv(v)); ctx.lineTo(o.x + o.w, Yv(v)); ctx.stroke(); }
    ctx.restore();
    o.dims.forEach((d, k) => {
      const col = o.col ? o.col(k) : K.bad;
      if (d > 0) {
        ctx.save(); ctx.globalAlpha *= 0.32; ctx.fillStyle = col; ctx.fillRect(Xk(k) - cw * 0.36, Yv(d), cw * 0.72, d * u); ctx.restore();
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.strokeRect(Xk(k) - cw * 0.36, Yv(d), cw * 0.72, d * u); ctx.restore();
      }
      tx(ctx, String(d), Xk(k), Yv(d) - 10, { size: 13.5, color: col, font: 'sans' });
      tx(ctx, String(k), Xk(k), base + 13, { size: 13, color: C.GREY_B, font: 'sans' });
    });
    seg(ctx, o.x, base, o.x + o.w, base, C.GREY_C, { width: 1.4 });
    seg(ctx, o.x, o.y - 4, o.x, base, C.GREY_C, { width: 1.4 });
    for (let v = 0; v <= o.ymax; v++) tx(ctx, String(v), o.x - 7, Yv(v), { size: 12.5, color: C.GREY_C, font: 'sans', align: 'right' });
    tx(ctx, 'k', o.x + o.w + 8, base + 13, { size: 14, color: C.GREY_B, align: 'left' });
    return { Yv, Xk, cw, base };
  }

  // ---------------------------------------------------------------- Scene 1: 8B.1-8B.3
  (function () {
    if (!document.getElementById('s-8b1-8b3-rotation-inverse-and-similarity')) return;
    const s = new Scene('#s-8b1-8b3-rotation-inverse-and-similarity');
    F.title(s, 'Exercises 8B.1-8B.3: generalized eigenspaces of a rotation, of T^{-1}, and of S^{-1}TS');
    // 8B.1: each vector of C^2 drawn as its two coordinates w, z in two copies of the complex plane.
    const mk = (x, y) => plane({ x, y, w: 104, h: 104, xr: [-1.5, 1.5], yr: [-1.5, 1.5] });
    const W1 = mk(52, 104), Z1 = mk(186, 104), W2 = mk(52, 240), Z2 = mk(186, 240);
    // 8B.2: T = [[2, 1, 0], [0, 2, 0], [0, 0, 4]], T^{-1} = [[1/2, -1/4, 0], [0, 1/2, 0], [0, 0, 1/4]].
    const NX = v => 352 + v * 62;
    // 8B.3: T = diag(2, 3), S = [[1, 1], [0, 1]], S^{-1}TS = [[2, -1], [0, 3]].
    const PT = plane({ x: 654, y: 96, w: 118, h: 118, xr: [-1.6, 1.6], yr: [-1.6, 1.6] });
    const PS = plane({ x: 806, y: 96, w: 118, h: 118, xr: [-1.6, 1.6], yr: [-1.6, 1.6] });
    // One eigenvector of T in C^2: v = (wv, zv) and Tv = lam v, each coordinate turned by +-90 degrees.
    function eigRow(ctx, Pw, Pz, wv, zv, turn, head) {
      [[Pw, wv, 'w'], [Pz, zv, 'z']].forEach(([P, c, nm]) => {
        P.draw(ctx);
        circle(ctx, P.X(0), P.Y(0), P.k, C.GREY_C, { dash: [4, 4] });
        tx(ctx, nm, P.x + 6, P.y + 10, { size: 14, color: C.GREY_B, align: 'left' });
        const a0 = Math.atan2(c[1], c[0]), a1 = a0 + turn * PI / 2;
        arcA(ctx, P.X(0), P.Y(0), P.k, a0 + turn * 0.14, a1 - turn * 0.14, K.T);
        const vx = P.X(Math.cos(a0)), vy = P.Y(Math.sin(a0)), tx1 = P.X(Math.cos(a1)), ty1 = P.Y(Math.sin(a1));
        dot(ctx, vx, vy, K.v, 5.5); dot(ctx, tx1, ty1, K.w, 5.5);
        const off = (x0, y0) => [(x0 - P.X(0)) * 0.42, (y0 - P.Y(0)) * 0.42];
        const [ox, oy] = off(vx, vy), [qx, qy] = off(tx1, ty1);
        tx(ctx, 'v', vx + ox * 0.6 + (Math.abs(ox) < 4 ? 10 : 0), vy + oy * 0.6 + (Math.abs(oy) < 4 ? -9 : 0), { size: 14, color: K.v });
        tx(ctx, 'Tv', tx1 + qx * 0.6 + (Math.abs(qx) < 4 ? 14 : 0), ty1 + qy * 0.6 + (Math.abs(qy) < 4 ? 9 : 0), { size: 14, color: K.w });
      });
      tx(ctx, head, 170, Pw.y - 10, { size: 13.5, color: K.e });
    }
    const L = F.layer(s, (ctx, p) => {
      // ---- 8B.1
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 296, 422, { title: '8B.1  T(w, z) = (-z, w) on C^{2}', color: K.T });
        eigRow(ctx, W1, Z1, [1, 0], [0, -1], 1, 'v = (1, -i):  Tv = (i, 1) = i·v');
        eigRow(ctx, W2, Z2, [1, 0], [0, 1], -1, 'v = (1, i):  Tv = (-i, 1) = -i·v');
        tx(ctx, 'M(T) =', 108, 382, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 116, 360, [['0', '-1'], ['1', '0']], { cw: 34, ch: 22, size: 14, color: () => K.T });
        tx(ctx, 'T^{2} = -I', 196, 382, { size: 15, color: K.T, align: 'left' });
        tx(ctx, 'z^{2} + 1 = (z - i)(z + i):  λ = i, -i', 170, 418, { size: 14, color: K.p });
        tx(ctx, 'G(i, T) = span((1, -i))', 170, 440, { size: 14, color: K.U });
        tx(ctx, 'G(-i, T) = span((1, i))', 170, 460, { size: 14, color: K.U });
      });
      // ---- 8B.2
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 328, 50, 302, 422, { title: '8B.2  G(λ, T) = G(1/λ, T^{-1})', color: K.e });
        seg(ctx, NX(-0.15), 120, NX(4.3), 120, C.GREY_B, { width: 1.5 });
        seg(ctx, NX(0), 114, NX(0), 126, C.GREY_B, { width: 1.3 });
        bow(ctx, NX(2), 120, NX(0.5) + 3, 116, K.e, { bend: 24, width: 1.8, head: 8 });
        bow(ctx, NX(4), 120, NX(0.25) + 2, 116, K.e, { bend: 40, width: 1.8, head: 8 });
        dot(ctx, NX(2), 120, K.e, 5.5); dot(ctx, NX(4), 120, K.e, 5.5);
        dot(ctx, NX(0.5), 120, K.e, 5, { hollow: true }); dot(ctx, NX(0.25), 120, K.e, 5, { hollow: true });
        tx(ctx, '2', NX(2), 138, { size: 14, color: K.e }); tx(ctx, '4', NX(4), 138, { size: 14, color: K.e });
        tx(ctx, '1/4', NX(0.25) - 2, 138, { size: 13, color: K.e, align: 'right' });
        tx(ctx, '1/2', NX(0.5) + 3, 138, { size: 13, color: K.e, align: 'left' });
        tx(ctx, 'λ ↦ 1/λ', NX(3.2), 90, { size: 13.5, color: K.e });
        tx(ctx, '● eig T = {2, 4}     ○ eig T^{-1} = {1/2, 1/4}', 479, 160, { size: 13, color: K.e });
        tx(ctx, 'T', 397, 184, { size: 15, color: K.T });
        tx(ctx, 'T^{-1}', 543, 184, { size: 15, color: K.T });
        const bg = (r, c) => (r < 2 && c < 2 ? K.U : r === 2 && c === 2 ? K.U2 : null);
        matrix(ctx, 346, 196, [['2', '1', '0'], ['0', '2', '0'], ['0', '0', '4']], { cw: 34, ch: 22, size: 14, bg });
        matrix(ctx, 480, 196, [['1/2', '-1/4', '0'], ['0', '1/2', '0'], ['0', '0', '1/4']], { cw: 42, ch: 22, size: 13.5, bg });
        tx(ctx, 'G(2, T) = G(1/2, T^{-1}) = span(e_{1}, e_{2})', 479, 284, { size: 13.5, color: K.U });
        tx(ctx, 'G(4, T) = G(1/4, T^{-1}) = span(e_{3})', 479, 306, { size: 13.5, color: K.U });
        fade(ctx, p.f, () => {
          tx(ctx, 'T^{-1} - (1/λ)I = -(1/λ)T^{-1}(T - λI)', 479, 336, { size: 14, color: K.T });
          tx(ctx, 'λ = 2:  -(1/2)T^{-1}e_{1} = -(1/4)e_{1}', 479, 358, { size: 13.5, color: C.GREY_A });
        });
        fade(ctx, p.g, () => {
          tx(ctx, '(T^{-1} - (1/λ)I)^{n} = (-1/λ)^{n}T^{-n}(T - λI)^{n}', 479, 386, { size: 13.5, color: K.T });
          tx(ctx, 'T - 2I', 340, 414, { size: 13.5, color: K.T, align: 'left' });
          chain(ctx, 448, 414, ['e_{2}', 'e_{1}', '0'], i => (i === 2 ? K.bad : K.v), { size: 14, ar: 26 });
          tx(ctx, 'T^{-1} - (1/2)I', 340, 442, { size: 13.5, color: K.T, align: 'left' });
          chain(ctx, 448, 442, ['e_{2}', '-(1/4)e_{1}', '0'], i => (i === 2 ? K.bad : K.v), { size: 14, ar: 26 });
          tx(ctx, 'same null spaces of the n-th powers', 479, 464, { size: 13, color: K.bad, font: 'sans' });
        });
      });
      // ---- 8B.3
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 640, 50, 298, 422, { title: '8B.3  T and S^{-1}TS', color: K.v });
        [[PT, [[1, 0], [0, 1]], 'T'], [PS, [[1, 0], [-1, 1]], 'S^{-1}TS']].forEach(([P, ev, nm]) => {
          P.draw(ctx);
          line(ctx, P, ...ev[0], K.U, { width: 2.4 }); line(ctx, P, ...ev[1], K.U, { width: 2.4 });
          vec(ctx, P.X(0), P.Y(0), P.X(ev[0][0]), P.Y(ev[0][1]), K.v, { width: 3 });
          vec(ctx, P.X(0), P.Y(0), P.X(ev[1][0]), P.Y(ev[1][1]), K.v, { width: 3 });
          tx(ctx, 'λ = 2', P.X(ev[0][0]) - 2, P.Y(ev[0][1]) + 14, { size: 13, color: K.e, align: 'left' });
          if (ev[1][0] < 0) tx(ctx, 'λ = 3', P.X(ev[1][0]) - 4, P.Y(ev[1][1]) + 16, { size: 13, color: K.e, align: 'right' });
          else tx(ctx, 'λ = 3', P.X(ev[1][0]) + 6, P.Y(ev[1][1]) - 2, { size: 13, color: K.e, align: 'left' });
          tx(ctx, nm, P.x + 4, P.y + P.h - 10, { size: 14, color: K.T, align: 'left' });
        });
        vec(ctx, 776, 155, 803, 155, K.T, { width: 2.2, head: 8 });
        tx(ctx, 'S^{-1}', 789, 172, { size: 13, color: K.T });
        tx(ctx, 'T', 690, 234, { size: 14.5, color: K.T }); tx(ctx, 'S', 789, 234, { size: 14.5, color: K.T });
        tx(ctx, 'S^{-1}TS', 890, 234, { size: 14.5, color: K.T });
        matrix(ctx, 662, 244, [['2', '0'], ['0', '3']], { cw: 28, ch: 22, size: 14 });
        matrix(ctx, 761, 244, [['1', '1'], ['0', '1']], { cw: 28, ch: 22, size: 14 });
        matrix(ctx, 858, 244, [['2', '-1'], ['0', '3']], { cw: 32, ch: 22, size: 14 });
        tx(ctx, 'S^{-1}e_{1} = e_{1},   S^{-1}e_{2} = (-1, 1)', 789, 312, { size: 13.5, color: K.v });
        fade(ctx, p.h, () => {
          tx(ctx, '(S^{-1}TS - λI)^{k} = S^{-1}(T - λI)^{k}S', 789, 340, { size: 14, color: K.T });
          tx(ctx, 'each inner SS^{-1} = I drops out', 789, 362, { size: 13, color: C.GREY_A, font: 'sans' });
        });
        fade(ctx, p.k, () => {
          tx(ctx, 'k = 1:  eigenvalues 2, 3 for both', 789, 392, { size: 13.5, color: K.e });
          tx(ctx, 'k = n:  G(λ, S^{-1}TS) = S^{-1}(G(λ, T))', 789, 416, { size: 13.5, color: K.U });
          tx(ctx, 'G(3, S^{-1}TS) = span((-1, 1)) = S^{-1}(span(e_{2}))', 789, 440, { size: 12.5, color: K.U });
          tx(ctx, 'dims agree: same multiplicities', 789, 462, { size: 13.5, color: K.s, bold: true, font: 'sans' });
        });
      });
    }, { a: 1, b: 0, c: 0, f: 0, g: 0, h: 0, k: 0 });
    const n = F.note(s, 'Since dim C^{2} = 2, each multiplicity is 1 (8.25): G(i, T) = E(i, T) = span((1, −i)), G(−i, T) = span((1, i)).');
    s.step('8B.1 On C<sup>2</sup>, T(w, z) = (−z, w) satisfies T<sup>2</sup> = −I, so min poly is z<sup>2</sup> + 1 = (z − i)(z + i) and the eigenvalues are i and −i.', t => {
      F.say(t, n, 'Since dim C^{2} = 2, each multiplicity is 1 (8.25): G(i, T) = E(i, T) = span((1, −i)), G(−i, T) = span((1, i)).');
    });
    s.step('8B.2 Assume T is invertible and λ ≠ 0 (if λ = 0, 1/λ is undefined; for invertible T, 0 is not an eigenvalue anyway).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { f: 1 }, { dur: 1 });
      F.say(t, n, 'Factor T^{−1} − (1/λ)I = −(1/λ) T^{−1} (T − λ I), where T^{−1} commutes with T − λ I.');
    });
    s.step('8B.2 Raise both sides to power n = dim V using commutativity of −(1/λ)T<sup>−1</sup> and (T − λ I):', t => {
      t.to(L, { g: 1 }, { dur: 1.2 });
      F.say(t, n, '(T^{−1} − (1/λ)I)^{n} = (−1/λ)^{n} (T^{−1})^{n} (T − λ I)^{n}; the prefactor is invertible, so the null spaces agree.');
    });
    s.step('8B.3 Let S ∈ L(V) be invertible and n = dim V; for every λ ∈ F and k ≥ 1, telescoping the inner factors S S<sup>−1</sup> = I gives:', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { h: 1 }, { dur: 1 });
      F.say(t, n, '(S^{−1} T S − λ I)^{k} = (S^{−1}(T − λ I)S)^{k} = S^{−1} (T − λ I)^{k} S.');
    });
    s.step('8B.3 At k = 1, null(S<sup>−1</sup>TS − λ I) = S<sup>−1</sup>(null(T − λ I)) (same eigenvalues); at k = n, G(λ, S<sup>−1</sup>TS) = S<sup>−1</sup>(G(λ, T)).', t => {
      t.to(L, { k: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since S^{−1} is an isomorphism on V, dim G(λ, S^{−1}TS) = dim G(λ, T), so the multiplicities agree.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 8B.4-8B.5
  (function () {
    if (!document.getElementById('s-8b4-8b5-null-growth-and-two-eig-bounds')) return;
    const s = new Scene('#s-8b4-8b5-null-growth-and-two-eig-bounds');
    F.title(s, 'Exercises 8B.4-8B.5: how long null T^{k} keeps growing limits the nonzero eigenvalues');
    // 8B.4 example on C^4: T(z) = (z_2, z_3, 0, 5z_4), dims of null T^k = 0, 1, 2, 3, 3.
    // 8B.5 example on C^5: T(z) = (z_2, z_3, 0, 3z_4, 8z_5), dims of null T^k = 0, 1, 2, 3, 3, 3.
    const M4 = [['0', '1', '0', '0'], ['0', '0', '1', '0'], ['0', '0', '0', '0'], ['0', '0', '0', '5']];
    const M5 = [['0', '1', '0', '0', '0'], ['0', '0', '1', '0', '0'], ['0', '0', '0', '0', '0'], ['0', '0', '0', '3', '0'], ['0', '0', '0', '0', '8']];
    const mcol = (r, c) => (r === c && r >= 3 ? K.e : (c === r + 1 && r < 2) ? K.hi : C.GREY_B);
    const SX = (x0, i) => x0 + i * 54;          // left edge of slot i (46 wide, gap 8)
    const L = F.layer(s, (ctx, p) => {
      // ---- 8B.4
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 452, 422, { title: '8B.4 example:  T(z) = (z_{2}, z_{3}, 0, 5z_{4}) on C^{4},  n = 4', color: K.T });
        tx(ctx, 'dim null T^{k}', 66, 96, { size: 14, color: K.bad, align: 'left' });
        const g = stair(ctx, { x: 70, y: 116, w: 220, h: 150, dims: [0, 1, 2, 3, 3], ymax: 4,
          col: k => (k === 3 ? K.hi : K.bad) });
        seg(ctx, 70, g.Yv(3), 290, g.Yv(3), K.s, { width: 1.4, dash: [5, 4] });
        tx(ctx, 'n - 1', 294, g.Yv(3), { size: 13, color: K.s, align: 'left' });
        tx(ctx, '≠', (g.Xk(2) + g.Xk(3)) / 2, g.Yv(3) - 26, { size: 16, color: K.hi });
        tx(ctx, 'M(T)', 390, 100, { size: 14.5, color: K.T });
        matrix(ctx, 332, 112, M4, { cw: 29, ch: 24, size: 14, color: mcol });
        chain(ctx, 334, 236, ['e_{3}', 'e_{2}', 'e_{1}', '0'], i => (i === 3 ? K.bad : K.v), { size: 14.5, ar: 22, alab: 'T' });
        tx(ctx, 'Te_{4} = 5e_{4}', 334, 264, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, '0 < 1 < 2 < 3:  strict up to k = n - 1,  dim null T^{3} = 3 ≥ n - 1', 248, 308, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.o, () => {
          const x0 = 74, y0 = 346;
          brace(ctx, SX(x0, 0), SX(x0, 3) + 46, y0 - 8, 'dim V = n = 4', C.GREY_B, { up: true });
          slots(ctx, x0, y0, ['', '', '', ''], { cw: 46, ch: 34, gap: 8, color: C.GREY_B });
          slots(ctx, x0, y0, ['e_{1}', 'e_{2}', 'e_{3}'], { cw: 46, ch: 34, gap: 8, color: K.bad, fill: K.bad, size: 14 });
          slots(ctx, SX(x0, 3), y0, ['v_{1}'], { cw: 46, ch: 34, color: K.e, fill: K.e, size: 14 });
          slots(ctx, SX(x0, 4), y0, ['v_{2}'], { cw: 46, ch: 34, color: K.bad, fill: K.bad, size: 14 });
          cross(ctx, SX(x0, 4) + 23, y0 + 17, 13, K.bad);
          brace(ctx, SX(x0, 0), SX(x0, 2) + 46, y0 + 42, 'G(0, T): dim ≥ n - 1', K.bad);
          tx(ctx, 'λ_{1}', SX(x0, 3) + 23, y0 + 55, { size: 13.5, color: K.e });
          tx(ctx, 'λ_{2}', SX(x0, 4) + 23, y0 + 55, { size: 13.5, color: K.bad });
          tx(ctx, 'v_{2} would need (n - 1) + 1 + 1 = n + 1 > n dimensions', 248, 424, { size: 13.5, color: K.bad });
          tx(ctx, 'at most 2 eigenvalues: here 0 and 5', 248, 456, { size: 14, color: K.e, bold: true });
        });
      });
      // ---- 8B.5
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 486, 50, 452, 422, { title: '8B.5 example:  T(z) = (z_{2}, z_{3}, 0, 3z_{4}, 8z_{5}),  n = 5', color: K.s });
        tx(ctx, 'dim null T^{k}', 530, 96, { size: 14, color: K.bad, align: 'left' });
        const g = stair(ctx, { x: 534, y: 116, w: 228, h: 150, dims: [0, 1, 2, 3, 3, 3], ymax: 5,
          col: k => (k >= 3 && p.d > 0.5 ? K.s : K.bad) });
        seg(ctx, 534, g.Yv(3), 762, g.Yv(3), K.s, { width: 1.4, dash: [5, 4] });
        tx(ctx, 'n - 2', 766, g.Yv(3), { size: 13, color: K.s, align: 'left' });
        fade(ctx, p.x * (1 - p.d), () => {
          seg(ctx, 534, g.Yv(4), 762, g.Yv(4), K.bad, { width: 1.2, dash: [3, 4] });
          tx(ctx, 'n - 1', 766, g.Yv(4), { size: 13, color: K.bad, align: 'left' });
          [4, 5].forEach(k => {
            ctx.save(); ctx.strokeStyle = K.bad; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.6;
            ctx.strokeRect(g.Xk(k) - g.cw * 0.36, g.Yv(4), g.cw * 0.72, g.Yv(3) - g.Yv(4)); ctx.restore();
          });
          cross(ctx, (g.Xk(4) + g.Xk(5)) / 2, (g.Yv(4) + g.Yv(3)) / 2, 9, K.bad);
        });
        fade(ctx, p.d, () => {
          brace(ctx, g.Xk(3) - g.cw * 0.4, g.Xk(5) + g.cw * 0.4, g.Yv(3) - 26, 'flat from k = n - 2', K.s, { up: true });
        });
        tx(ctx, 'M(T)', 862, 100, { size: 14.5, color: K.T });
        matrix(ctx, 798, 112, M5, { cw: 26, ch: 22, size: 13.5, color: mcol });
        tx(ctx, 'eigenvalues 0, 3, 8', 862, 250, { size: 13.5, color: K.e });
        fade(ctx, p.s, () => {
          const x0 = 546, y0 = 346;
          brace(ctx, SX(x0, 0), SX(x0, 4) + 46, y0 - 8, 'dim V = n = 5', C.GREY_B, { up: true });
          slots(ctx, x0, y0, ['e_{1}', 'e_{2}', 'e_{3}'], { cw: 46, ch: 34, gap: 8, color: K.bad, fill: K.bad, size: 14 });
          slots(ctx, SX(x0, 3), y0, ['u_{3}', 'u_{8}'], { cw: 46, ch: 34, gap: 8, color: K.U, fill: K.U, size: 14 });
          fade(ctx, 1 - p.d, () => {
            brace(ctx, SX(x0, 0), SX(x0, 2) + 46, y0 + 42, 'G(0, T)', K.bad);
            brace(ctx, SX(x0, 3), SX(x0, 3) + 46, y0 + 42, 'E(3)', K.U);
            brace(ctx, SX(x0, 4), SX(x0, 4) + 46, y0 + 42, 'E(8)', K.U);
          });
          fade(ctx, p.d, () => {
            brace(ctx, SX(x0, 0), SX(x0, 2) + 46, y0 + 42, 'null T^{3}', K.bad);
            brace(ctx, SX(x0, 3), SX(x0, 4) + 46, y0 + 42, 'range T^{3}', K.w);
          });
          tx(ctx, 'dim G(0, T) + 1 + 1 ≤ n,  so dim G(0, T) ≤ n - 2 = 3', 712, 424, { size: 13.5, color: K.s });
        });
        fade(ctx, p.x * (1 - p.d), () => {
          tx(ctx, 'a strict step at k = n - 2 would give dim ≥ n - 1 = 4', 712, 308, { size: 13.5, color: K.bad });
        });
        fade(ctx, p.d, () => {
          tx(ctx, 'null T^{3} = null T^{4} = null T^{5},  range T^{3} = range T^{5}', 712, 308, { size: 13.5, color: K.s });
          tx(ctx, 'V = null T^{3} ⊕ range T^{3} = span(e_{1}, e_{2}, e_{3}) ⊕ span(e_{4}, e_{5})', 712, 456, { size: 13.5, color: K.w, bold: true });
        });
      });
    }, { a: 1, b: 0, o: 0, s: 0, x: 0, d: 0 });
    const n = F.note(s, 'Hence dim G(0, T) = dim null T^{n} ≥ dim null T^{n−1} ≥ n − 1 ≥ 1 (so 0 is an eigenvalue of T).');
    s.step('8B.4 Let n = dim V ≥ 2; because null T<sup>n−2</sup> ≠ null T<sup>n−1</sup>, Theorem 8.2 forces all n − 1 inclusions {0} = null T<sup>0</sup> ≤ ⋯ ≤ null T<sup>n−1</sup> to be strict, so dim null T<sup>n−1</sup> ≥ n − 1.', t => {
      F.say(t, n, 'Hence dim G(0, T) = dim null T^{n} ≥ dim null T^{n−1} ≥ n − 1 ≥ 1 (so 0 is an eigenvalue of T).');
    });
    s.step('8B.4 Suppose T had two nonzero distinct eigenvalues λ<sub>1</sub> ≠ λ<sub>2</sub> (in addition to 0), with eigenvectors v<sub>1</sub> and v<sub>2</sub>.', t => {
      t.to(L, { o: 1 }, { dur: 1.2 });
      F.say(t, n, 'By 8.12, G(0, T) + span(v_{1}) + span(v_{2}) would be a direct sum in V of dimension ≥ (n − 1) + 2 > n.');
    });
    s.step('8B.5 Suppose T ∈ L(V) has 3 and 8 as eigenvalues (Note: requires dim V ≥ 2, since eigenvectors for 3 ≠ 8 are linearly independent).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s: 1 }, { dur: 1 });
      F.say(t, n, 'Pick eigenvectors u_{3} ∈ E(3, T) and u_{8} ∈ E(8, T); by Theorem 8.12, G(0, T) + span(u_{3}) + span(u_{8}) is direct.');
    });
    s.step('8B.5 Taking dimensions gives dim G(0, T) + 1 + 1 ≤ n, so dim null T<sup>n</sup> = dim G(0, T) ≤ n − 2.', t => {
      t.to(L, { x: 1 }, { dur: 1.2 });
      F.say(t, n, 'If null T^{n−2} ≠ null T^{n−1}, Step 1 of 8B.4 would force dim null T^{n} ≥ n − 1, a contradiction.');
    });
    s.step('8B.5 Hence null T<sup>n−2</sup> = null T<sup>n−1</sup> (= null T<sup>n</sup> by 8.2) and range T<sup>n−2</sup> = range T<sup>n</sup> (by 8A.9 and 8A.7).', t => {
      t.to(L, { d: 1 }, { dur: 1.2 });
      F.say(t, n, 'Substituting into Theorem 8.4 (V = null T^{n} ⊕ range T^{n}) proves V = null T^{n−2} ⊕ range T^{n−2}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 8B.6-8B.8
  (function () {
    if (!document.getElementById('s-8b6-8b8-minpoly-exponent-sharp-d-and-split')) return;
    const s = new Scene('#s-8b6-8b8-minpoly-exponent-sharp-d-and-split');
    F.title(s, 'Exercises 8B.6-8B.8: the exponent e, the power d, and the decomposition of V into the G(λ_{k}, T)');
    // Example on F^5: T(z) = (2z_1 + z_2, 2z_2, 2z_3, 7z_4 + z_5, 7z_5), lam = 2.
    // p(z) = (z - 2)^2 (z - 7)^2, r(z) = (z - 7)^2; dims of null(T - 2I)^k = 0, 2, 3, 3, 3, 3; e = 2, d = 3, n = 5.
    const MT = [['2', '1', '0', '0', '0'], ['0', '2', '0', '0', '0'], ['0', '0', '2', '0', '0'], ['0', '0', '0', '7', '1'], ['0', '0', '0', '0', '7']];
    const bgT = (r, c) => (r < 3 && c < 3 ? K.U : r >= 3 && c >= 3 ? K.U2 : null);
    const colT = (r, c) => (c === r + 1 && MT[r][c] === '1' ? K.hi : r === c ? K.e : C.GREY_C);
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the matrix, the minimal polynomial, then the decomposition
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 308, 422, { title: 'T on F^{5} and its minimal polynomial', color: K.p });
        tx(ctx, 'M(T) =', 100, 155, { size: 15, color: K.T, align: 'right' });
        matrix(ctx, 108, 90, MT, { cw: 34, ch: 26, size: 15, bg: bgT, color: colT });
        tx(ctx, 'p(z) = (z - 2)^{2}(z - 7)^{2}', 176, 244, { size: 15.5, color: K.p });
        tx(ctx, 'e = 2,   r(z) = (z - 7)^{2},   r(2) = 25 ≠ 0', 176, 268, { size: 13.5, color: K.p });
        fade(ctx, p.q * (1 - p.g), () => {
          tx(ctx, 'r(T)|_{U} =', 118, 320, { size: 14.5, color: K.p, align: 'right' });
          matrix(ctx, 126, 288, [['25', '-10', '0'], ['0', '25', '0'], ['0', '0', '25']], { cw: 40, ch: 22, size: 14, color: () => K.p });
          tx(ctx, 'invertible', 254, 320, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, '(T - 2I)^{2} r(T)|_{U} = p(T)|_{U} = 0', 176, 380, { size: 13.5, color: C.GREY_A });
          tx(ctx, '⇒ (T - 2I)^{2}|_{U} = 0,  so m_{0} ≤ e', 176, 404, { size: 13.5, color: K.s });
          tx(ctx, 'q(z) = (z - 2)^{2} r(z) kills V,  so e ≤ m_{0}', 176, 428, { size: 13.5, color: K.s });
          tx(ctx, 'e = m_{0} = 2', 176, 454, { size: 15, color: K.p, bold: true });
        });
        fade(ctx, p.g, () => {
          const x0 = 46, y0 = 300;
          slots(ctx, x0, y0, ['e_{1}', 'e_{2}', 'e_{3}'], { cw: 46, ch: 34, gap: 6, color: K.U, fill: K.U, size: 14 });
          slots(ctx, x0 + 156, y0, ['e_{4}', 'e_{5}'], { cw: 46, ch: 34, gap: 6, color: K.U2, fill: K.U2, size: 14 });
          brace(ctx, x0, x0 + 150, y0 + 42, 'G(2, T)', K.U);
          brace(ctx, x0 + 156, x0 + 254, y0 + 42, 'G(7, T)', K.U2);
          tx(ctx, 'V = G(2, T) ⊕ G(7, T)', 176, 384, { size: 15, color: K.U, bold: true });
          tx(ctx, '(⇒) e_{1}, .., e_{5}: a basis of generalized eigenvectors', 176, 408, { size: 13, color: C.GREY_A });
          tx(ctx, 'p(z) = (z - 2)^{2}(z - 7)^{2} splits', 176, 430, { size: 13.5, color: K.p });
        });
        fade(ctx, p.h, () => {
          tx(ctx, '(⇐) split p gives such a basis; 8.12: the sum is direct', 176, 454, { size: 13, color: K.s });
        });
      });
      // ---- middle: the null-space tower of T - 2I
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 340, 50, 290, 422, { title: 'null(T - 2I)^{k} for λ = 2', color: K.bad });
        tx(ctx, 'dim null(T - 2I)^{k}', 380, 94, { size: 13.5, color: K.bad, align: 'left' });
        const g = stair(ctx, { x: 384, y: 112, w: 204, h: 170, dims: [0, 2, 3, 3, 3, 3], ymax: 5,
          col: k => (k === 3 && p.d3 > 0.5 ? K.hi : K.bad) });
        seg(ctx, 384, g.Yv(3), 588, g.Yv(3), K.s, { width: 1.4, dash: [5, 4] });
        tx(ctx, 'd = 3', 591, g.Yv(3), { size: 13, color: K.s, align: 'left' });
        tx(ctx, 'e', g.Xk(2), g.base + 33, { size: 14.5, color: K.p });
        tx(ctx, 'd', g.Xk(3), g.base + 33, { size: 14.5, color: K.s });
        tx(ctx, 'n', g.Xk(5), g.base + 33, { size: 14.5, color: C.GREY_B });
        tx(ctx, 'null(T - 2I) = span(e_{1}, e_{3})', 485, 344, { size: 13.5, color: K.bad });
        tx(ctx, 'null(T - 2I)^{2} = span(e_{1}, e_{2}, e_{3})', 485, 368, { size: 13.5, color: K.bad });
        tx(ctx, '= G(2, T), dim d = 3: growth stops at k = e = 2', 485, 392, { size: 13.5, color: K.p });
        fade(ctx, p.d3, () => {
          tx(ctx, 'k = d = 3:  null(T - 2I)^{3} = G(2, T)', 485, 424, { size: 13.5, color: K.hi });
          tx(ctx, 'e ≤ d ≤ n, so power d always suffices', 485, 448, { size: 13.5, color: K.s });
        });
      });
      // ---- right: the chains of N = T - 2I on U = G(2, T), and T - 2I on W
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 640, 50, 298, 422, { title: 'N = (T - 2I)|_{U},  U = G(2, T)', color: K.U });
        panel(ctx, 656, 84, 266, 132, { color: K.U, fill: K.U, fillAlpha: 0.07, dash: [5, 4] });
        tx(ctx, 'U', 668, 100, { size: 14.5, color: K.U, align: 'left' });
        chain(ctx, 700, 118, ['e_{2}', 'e_{1}', '0'], i => (i === 2 ? K.bad : K.v), { size: 15, ar: 34, alab: 'N' });
        chain(ctx, 700, 156, ['e_{3}', '0'], i => (i === 1 ? K.bad : K.v), { size: 15, ar: 34, alab: 'N' });
        tx(ctx, 'longest chain has length 2:  N^{2} = 0', 789, 194, { size: 13.5, color: K.p });
        fade(ctx, p.d3, () => {
          tx(ctx, 'dim U = d = 3:  N^{d} = N^{3} = 0  (8.16)', 789, 236, { size: 13.5, color: K.hi });
        });
        fade(ctx, p.q, () => {
          tx(ctx, 'W = range(T - 2I)^{5} = span(e_{4}, e_{5})', 789, 270, { size: 13.5, color: K.w });
          tx(ctx, '(T - 2I)|_{W} =', 742, 318, { size: 14, color: K.T, align: 'right' });
          matrix(ctx, 750, 296, [['5', '1'], ['0', '5']], { cw: 30, ch: 22, size: 14, color: () => K.T });
          tx(ctx, 'injective', 822, 318, { size: 13.5, color: K.s, align: 'left' });
          tx(ctx, 'e_{4} ↦ 5e_{4},   e_{5} ↦ e_{4} + 5e_{5}', 789, 362, { size: 13.5, color: K.w });
          tx(ctx, 'p(T)|_{W} = 0  ⇒  r(T)|_{W} = 0', 789, 388, { size: 13.5, color: K.p });
          tx(ctx, '(T - 7I)|_{W} = [[0, 1], [0, 0]] squares to 0', 789, 412, { size: 13, color: C.GREY_A });
        });
      });
    }, { a: 1, b: 1, c: 1, q: 0, d3: 0, g: 0, h: 0 });
    const n = F.note(s, 'Claim 1 (m_{0} ≤ e): on U = G(λ, T), T|_{U} − λ I_{U} is nilpotent; if r(T)u = 0 for some u ∈ U, then u = 0.');
    s.step('8B.6 Factor minimal polynomial p(z) = (z − λ)<sup>e</sup> r(z) with r(λ) ≠ 0, and let m<sub>0</sub> = min{m ≥ 1 : (T − λ I)<sup>m</sup>|<sub>G(λ, T)</sub> = 0}.', t => {
      F.say(t, n, 'Claim 1 (m_{0} ≤ e): on U = G(λ, T), T|_{U} − λ I_{U} is nilpotent; if r(T)u = 0 for some u ∈ U, then u = 0.');
    });
    s.step('8B.6 Hence r(T)|<sub>U</sub> is injective → invertible on U; since (T − λ I)<sup>e</sup> r(T)|<sub>U</sub> = p(T)|<sub>U</sub> = 0, we get (T − λ I)<sup>e</sup>|<sub>U</sub> = 0, so m<sub>0</sub> ≤ e.', t => {
      t.to(L, { b: 0.3, q: 1 }, { dur: 1.2 });
      F.say(t, n, 'Claim 2 (e ≤ m_{0}): by 8.4, V = U ⊕ W with W = range(T − λ I)^{n} invariant and T − λ I injective on W.');
    });
    s.step('8B.7 Let d = dim G(λ, T) ≥ 1 (since λ is an eigenvalue): by 8.1, null(T − λ I)<sup>d</sup> ≤ null(T − λ I)<sup>dim V</sup> = G(λ, T).', t => {
      t.to(L, { a: 0.3, b: 1, d3: 1 }, { dur: 1.2 });
      F.say(t, n, 'Conversely, N = (T − λ I)|_{G(λ, T)} is nilpotent on d-dimensional G(λ, T), so N^{d} = 0 by 8.16.');
    });
    s.step('8B.8 Suppose λ<sub>1</sub>, …, λ<sub>m</sub> are the distinct eigenvalues of T ∈ L(V) (over R or C):', t => {
      t.to(L, { a: 1, b: 0.3, c: 0.3, g: 1 }, { dur: 1.2 });
      F.say(t, n, '(⇒) V = G(λ_{1}, T) ⊕ ⋯ ⊕ G(λ_{m}, T) ⇒ concatenating bases gives a gen-eigvec basis, so the min poly splits (8A.11).');
    });
    s.step('8B.8 (⇐) If min poly splits over F, Ex 8A.11 gives a basis of V of gen eigvecs (each in some G(λ<sub>k</sub>, T)), and the sum of the G(λ<sub>k</sub>, T) is direct by 8.12.', t => {
      t.to(L, { h: 1 }, { dur: 1 });
      F.say(t, n, 'Hence V = G(λ_{1}, T) ⊕ ⋯ ⊕ G(λ_{m}, T).');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 8B.9
  (function () {
    if (!document.getElementById('s-8b9-jordan-chevalley-decomposition')) return;
    const s = new Scene('#s-8b9-jordan-chevalley-decomposition');
    F.title(s, 'Exercise 8B.9: T = D + N with D diagonalizable, N nilpotent and DN = ND');
    // T = [[6, 1, 1], [0, 6, 1], [0, 0, 7]]: G(6, T) = span(e_1, e_2), G(7, T) = span(u), u = (2, 1, 1).
    // D = [[6, 0, 2], [0, 6, 1], [0, 0, 7]], N = [[0, 1, -1], [0, 0, 0], [0, 0, 0]], N^2 = 0, DN = ND.
    // v = (1, 2, 1) = u_1 + u_2, u_1 = (-1, 1, 0), u_2 = (2, 1, 1); Dv = (8, 13, 7); Nu_1 = e_1, Ne_1 = 0.
    const ox = 262, oy = 262, k = 56;
    const pr = (x, y, z) => [ox + k * (x - 0.6 * y), oy - k * (z + 0.4 * y)];
    const P = a => pr(a[0], a[1], a[2]);
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 1, () => {
        panel(ctx, 22, 50, 430, 422, { title: 'V = G(6, T) ⊕ G(7, T),  v = u_{1} + u_{2}', color: K.U });
        // the plane G(6, T) and the line G(7, T)
        poly(ctx, [pr(-2, -0.6, 0), pr(2.2, -0.6, 0), pr(2.2, 2.4, 0), pr(-2, 2.4, 0)], K.U, { fa: 0.12 });
        seg(ctx, ...pr(-2, 0, 0), ...pr(2.2, 0, 0), C.GREY_C, { width: 1 });
        seg(ctx, ...pr(0, -0.6, 0), ...pr(0, 2.4, 0), C.GREY_C, { width: 1 });
        seg(ctx, ...pr(-1.7, -0.85, -0.85), ...pr(3.3, 1.65, 1.65), C.PURPLE, { width: 3 });
        tx(ctx, 'G(6, T) = span(e_{1}, e_{2})', pr(-2, 2.4, 0)[0] - 4, pr(-2, 2.4, 0)[1] - 12, { size: 13.5, color: K.U, align: 'left' });
        tx(ctx, 'G(7, T) = span(u)', pr(3.3, 1.65, 1.65)[0] - 10, pr(3.3, 1.65, 1.65)[1] - 4, { size: 13.5, color: C.PURPLE, align: 'right' });
        // v = u_1 + u_2 (dotted drops show the heights above the plane G(6, T))
        seg(ctx, ...P([2, 1, 1]), ...P([2, 1, 0]), C.GREY_C, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...P([1, 2, 1]), ...P([1, 2, 0]), C.GREY_C, { width: 1.2, dash: [3, 3] });
        seg(ctx, ...P([-1, 1, 0]), ...P([1, 2, 1]), K.v, { width: 1.2, dash: [5, 4] });
        seg(ctx, ...P([2, 1, 1]), ...P([1, 2, 1]), K.v, { width: 1.2, dash: [5, 4] });
        vec(ctx, ...P([0, 0, 0]), ...P([-1, 1, 0]), K.v, { width: 3 });
        vec(ctx, ...P([0, 0, 0]), ...P([2, 1, 1]), K.v, { width: 3 });
        vec(ctx, ...P([0, 0, 0]), ...P([1, 2, 1]), C.WHITE, { width: 3.2 });
        tx(ctx, 'u_{1}', P([-1, 1, 0])[0] - 8, P([-1, 1, 0])[1] - 6, { size: 15, color: K.v, align: 'right' });
        tx(ctx, 'u_{2} = u', P([2, 1, 1])[0] + 8, P([2, 1, 1])[1] - 4, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'v', P([1, 2, 1])[0], P([1, 2, 1])[1] - 14, { size: 15, color: C.WHITE });
        dot(ctx, ...P([0, 0, 0]), C.GREY_A, 3.5);
        // N on u_1: u_1 -> e_1 -> 0
        fade(ctx, p.nn, () => {
          vec(ctx, ...P([0, 0, 0]), ...P([1, 0, 0]), K.hi, { width: 3 });
          tx(ctx, 'e_{1}', P([1, 0, 0])[0] + 10, P([1, 0, 0])[1] + 4, { size: 14.5, color: K.hi, align: 'left' });
          bow(ctx, P([-1, 1, 0])[0] + 2, P([-1, 1, 0])[1] + 6, P([1, 0, 0])[0] - 2, P([1, 0, 0])[1] + 6, K.T, { bend: 30, width: 2, head: 8 });
          tx(ctx, 'N', 204, 276, { size: 14.5, color: K.T });
        });
        fade(ctx, p.ch, () => {
          bow(ctx, P([1, 0, 0])[0] - 4, P([1, 0, 0])[1] - 5, P([0, 0, 0])[0] + 4, P([0, 0, 0])[1] - 5, K.T, { bend: 16, width: 2, head: 8 });
          tx(ctx, 'N', 302, 240, { size: 14.5, color: K.T });
        });
        tx(ctx, 'v = (1, 2, 1) = u_{1} + u_{2}', 237, 360, { size: 14, color: C.WHITE });
        tx(ctx, 'u_{1} = (-1, 1, 0) ∈ G(6, T),   u_{2} = (2, 1, 1) ∈ G(7, T)', 237, 382, { size: 13.5, color: K.v });
        tx(ctx, 'Dv = 6u_{1} + 7u_{2} = (8, 13, 7)', 237, 406, { size: 14, color: K.e });
        fade(ctx, p.nn, () => tx(ctx, 'Nu_{1} = (T - 6I)u_{1} = e_{1},   Nu_{2} = (T - 7I)u_{2} = 0', 237, 430, { size: 13.5, color: K.T }));
        fade(ctx, p.ch, () => tx(ctx, 'N^{2}u_{1} = Ne_{1} = 0:   u_{1} → e_{1} → 0', 237, 454, { size: 14, color: K.bad }));
      });
      // ---- right: the matrices
      fade(ctx, 1, () => {
        panel(ctx, 462, 50, 476, 422, { title: 'matrices of T = D + N', color: K.T });
        const row = (y, mt, md, mn, aN, cd) => {
          tx(ctx, 'T', 551, y - 12, { size: 15, color: K.T }); tx(ctx, 'D', 702, y - 12, { size: 15, color: K.e });
          fade(ctx, aN, () => tx(ctx, 'N', 851, y - 12, { size: 15, color: K.bad }));
          matrix(ctx, 500, y, mt, { cw: 34, ch: 26, size: 15, color: () => K.T });
          tx(ctx, '=', 626, y + 39, { size: 18 });
          matrix(ctx, 651, y, md, { cw: 34, ch: 26, size: 15, color: cd || (() => K.e) });
          tx(ctx, '+', 777, y + 39, { size: 18 });
          fade(ctx, aN, () => matrix(ctx, 800, y, mn, { cw: 34, ch: 26, size: 15, color: () => K.bad,
            bg: (r, c) => (p.nn > 0.5 && mn[r][c] !== '0' ? K.hi : null) }));
        };
        row(104, [['6', '1', '1'], ['0', '6', '1'], ['0', '0', '7']], [['6', '0', '2'], ['0', '6', '1'], ['0', '0', '7']],
          [['0', '1', '-1'], ['0', '0', '0'], ['0', '0', '0']], 0.25 + 0.75 * p.nn);
        tx(ctx, 'standard basis e_{1}, e_{2}, e_{3};   Tu = 7u for u = (2, 1, 1)', 700, 206, { size: 13.5, color: C.GREY_B });
        fade(ctx, p.dd, () => {
          row(244, [['6', '1', '0'], ['0', '6', '0'], ['0', '0', '7']], [['6', '0', '0'], ['0', '6', '0'], ['0', '0', '7']],
            [['0', '1', '0'], ['0', '0', '0'], ['0', '0', '0']], 0.25 + 0.75 * p.nn, (r, c) => (r === c ? K.e : C.GREY_C));
          tx(ctx, 'basis e_{1}, e_{2}, u of eigenvectors of D:  D = diag(6, 6, 7)', 700, 344, { size: 13.5, color: K.e });
        });
        fade(ctx, p.nn, () => tx(ctx, 'N = T - D:  T - 6I on G(6, T),  T - 7I on G(7, T)', 700, 372, { size: 13.5, color: K.T }));
        fade(ctx, p.ch, () => tx(ctx, 'N^{2} = 0, so N^{n} = N^{3} = 0:  N is nilpotent', 700, 398, { size: 13.5, color: K.bad }));
        fade(ctx, p.cm, () => {
          tx(ctx, 'DN = ND =', 572, 440, { size: 15, color: K.s, align: 'right' });
          matrix(ctx, 580, 416, [['0', '6', '-6'], ['0', '0', '0'], ['0', '0', '0']], { cw: 30, ch: 16, size: 13, color: () => K.s });
          tx(ctx, 'on G(λ_{k}, T):  DN = λ_{k}N = ND', 690, 440, { size: 13.5, color: K.s, align: 'left' });
        });
      });
    }, { dd: 0, nn: 0, ch: 0, cm: 0 });
    const n = F.note(s, 'Every v ∈ V writes uniquely as v = u_{1} + ⋯ + u_{m} with u_{k} ∈ G(λ_{k}, T); define Dv = λ_{1} u_{1} + ⋯ + λ_{m} u_{m}.');
    s.step('8B.9 Because F = C, Theorem 8.22 gives V = G(λ<sub>1</sub>, T) ⊕ ⋯ ⊕ G(λ<sub>m</sub>, T) for the distinct eigenvalues λ<sub>1</sub>, …, λ<sub>m</sub> of T.', t => {
      F.say(t, n, 'Every v ∈ V writes uniquely as v = u_{1} + ⋯ + u_{m} with u_{k} ∈ G(λ_{k}, T); define Dv = λ_{1} u_{1} + ⋯ + λ_{m} u_{m}.');
    });
    s.step('8B.9 Check D is linear and diagonalizable: choosing a basis of each G(λ<sub>k</sub>, T) and concatenating gives a basis of V:', t => {
      t.to(L, { dd: 1 }, { dur: 1.2 });
      F.say(t, n, 'Every basis vector u ∈ G(λ_{k}, T) satisfies Du = λ_{k} u, so V has a basis of eigenvectors of D.');
    });
    s.step('8B.9 Set N = T − D ∈ L(V) (so T = D + N automatically); check N is nilpotent:', t => {
      t.to(L, { nn: 1 }, { dur: 1.2 });
      F.say(t, n, 'For u_{k} ∈ G(λ_{k}, T), T u_{k} lies in G(λ_{k}, T) (8.22b), so N u_{k} = T u_{k} − λ_{k} u_{k} = (T − λ_{k} I) u_{k}.');
    });
    s.step('8B.9 Iterating n = dim V times on u<sub>k</sub> ∈ G(λ<sub>k</sub>, T) = null(T − λ<sub>k</sub> I)<sup>n</sup> gives N<sup>n</sup> u<sub>k</sub> = (T − λ<sub>k</sub> I)<sup>n</sup> u<sub>k</sub> = 0.', t => {
      t.to(L, { ch: 1 }, { dur: 1.2 });
      F.say(t, n, 'By linearity across V = ⊕ G(λ_{k}, T), N^{n} = 0 on V ⇒ N is nilpotent.');
    });
    s.step('8B.9 Check commutativity DN = ND on each u<sub>k</sub> ∈ G(λ<sub>k</sub>, T) (noting N u<sub>k</sub> lies in G(λ<sub>k</sub>, T)):', t => {
      t.to(L, { cm: 1 }, { dur: 1.2 });
      F.say(t, n, 'D(N u_{k}) = λ_{k} (N u_{k}) = N(λ_{k} u_{k}) = N(D u_{k}) ⇒ DN = ND on all of V.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 8B.10-8B.12
  (function () {
    if (!document.getElementById('s-8b10-8b12-schur-inequality-and-c4-examples')) return;
    const s = new Scene('#s-8b10-8b12-schur-inequality-and-c4-examples');
    F.title(s, "Exercises 8B.10-8B.12: Schur's inequality, and operators on C^{4} with prescribed polynomials");
    // 8B.10: M(T, (f_1, f_2)) = [[3, 2], [0, -2]] in the ONB f_1, f_2: eigenvalues 3, -2.
    // ||Tf_1||^2 = 9, ||Tf_2||^2 = 4 + 4 = 8, sum 17 >= 9 + 4 = 13. For e_1 = (1, 1)/√2, e_2 = (1, -1)/√2:
    // Te_1 = (5, -2)/√2, Te_2 = (1, 2)/√2, ||Te_1||^2 = 14.5, ||Te_2||^2 = 2.5, sum 17.
    const G = plane({ x: 40, y: 82, w: 270, h: 222, xr: [-1.4, 4.3], yr: [-2.5, 2.2] });
    const r2 = Math.SQRT2;
    const L = F.layer(s, (ctx, p) => {
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 456, 422, { title: "8B.10  Schur basis f_{1}, f_{2}:  M = [[3, 2], [0, -2]]", color: K.s });
        G.draw(ctx);
        const A = (x, y) => [G.X(x), G.Y(y)];
        // components of Tf_2 = 2f_1 - 2f_2
        seg(ctx, ...A(2, -2), ...A(0, -2), K.hi, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...A(2, -2), ...A(2, 0), K.T, { width: 1.2, dash: [4, 4] });
        seg(ctx, ...A(0, 0), ...A(0, -2), K.hi, { width: 4 });
        tx(ctx, 'M_{2,2} = -2', A(0, -2)[0] - 6, A(0, -2)[1], { size: 13.5, color: K.hi, align: 'right' });
        tx(ctx, 'M_{1,2} = 2', A(2, 0)[0] + 4, A(2, 0)[1] - 12, { size: 13, color: K.T, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(3, 0), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(2, -2), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3.4 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3.4 });
        tx(ctx, 'f_{1}', A(1, 0)[0] - 4, A(1, 0)[1] + 15, { size: 14.5, color: K.v });
        tx(ctx, 'f_{2}', A(0, 1)[0] - 8, A(0, 1)[1] - 2, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'Tf_{1} = 3f_{1}', A(3, 0)[0] + 2, A(3, 0)[1] + 15, { size: 14, color: K.w, align: 'left' });
        tx(ctx, 'Tf_{2}', A(2, -2)[0] + 8, A(2, -2)[1] + 4, { size: 14, color: K.w, align: 'left' });
        fade(ctx, p.e, () => {
          vec(ctx, ...A(0, 0), ...A(1 / r2, 1 / r2), K.v, { width: 2, dash: [5, 4], head: 8 });
          vec(ctx, ...A(0, 0), ...A(1 / r2, -1 / r2), K.v, { width: 2, dash: [5, 4], head: 8 });
          vec(ctx, ...A(0, 0), ...A(5 / r2, -2 / r2), K.w, { width: 2, dash: [5, 4], head: 8 });
          vec(ctx, ...A(0, 0), ...A(1 / r2, 2 / r2), K.w, { width: 2, dash: [5, 4], head: 8 });
          tx(ctx, 'e_{1}', A(1 / r2, 1 / r2)[0] + 6, A(1 / r2, 1 / r2)[1] + 2, { size: 13.5, color: K.v, align: 'left' });
          tx(ctx, 'e_{2}', A(1 / r2, -1 / r2)[0] - 6, A(1 / r2, -1 / r2)[1] + 8, { size: 13.5, color: K.v, align: 'right' });
          tx(ctx, 'Te_{1}', A(5 / r2, -2 / r2)[0] + 6, A(5 / r2, -2 / r2)[1], { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'Te_{2}', A(1 / r2, 2 / r2)[0] + 6, A(1 / r2, 2 / r2)[1] - 4, { size: 13.5, color: K.w, align: 'left' });
        });
        // bars: column norms against diagonal entries
        const bx = 300, sc = 9.4, bar = (y, parts) => {
          let x = bx;
          parts.forEach(([v, col, u]) => {
            const w = v * sc * (u ?? 1);
            ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = col; ctx.fillRect(x, y - 7, w, 14); ctx.restore();
            x += w;
          });
        };
        tx(ctx, '||Tf_{1}||^{2} = |M_{1,1}|^{2} = 9', bx - 10, 330, { size: 13.5, color: K.w, align: 'right' });
        bar(330, [[9, K.e]]);
        tx(ctx, '||Tf_{2}||^{2} = 4 + 4 = 8 ≥ |M_{2,2}|^{2}', bx - 10, 354, { size: 13.5, color: K.w, align: 'right' });
        bar(354, [[4, K.e], [4, K.T]]);
        fade(ctx, p.s, () => {
          tx(ctx, '|λ_{1}|^{2} + |λ_{2}|^{2} = 9 + 4 = 13', bx - 10, 386, { size: 13.5, color: K.e, align: 'right' });
          bar(386, [[13, K.e, p.s]]);
          tx(ctx, '||Tf_{1}||^{2} + ||Tf_{2}||^{2} = 17', bx - 10, 410, { size: 13.5, color: K.w, align: 'right' });
          bar(410, [[13, K.e, p.s], [4, K.T, p.s]]);
        });
        fade(ctx, p.e, () => {
          tx(ctx, '||Te_{1}||^{2} + ||Te_{2}||^{2} = 14.5 + 2.5 = 17', bx - 10, 434, { size: 13.5, color: K.v, align: 'right' });
          bar(434, [[14.5, K.v], [2.5, K.w]]);
          tx(ctx, '13 ≤ 17 in every ONB; the gap 4 = |M_{1,2}|^{2}', 250, 460, { size: 14, color: K.s, bold: true });
        });
      });
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 490, 50, 448, 422, { title: '8B.11-8B.12  prescribed polynomials on C^{4}', color: K.p });
        const blk = (pairs) => (r, c) => { for (const [cells, col] of pairs) if (cells(r, c)) return col; return null; };
        fade(ctx, 0.5 + 0.5 * p.r11, () => {
          tx(ctx, '8B.11', 512, 94, { size: 14.5, color: K.p, bold: true, align: 'left' });
          matrix(ctx, 512, 110, [['7', '0', '0', '0'], ['0', '7', '0', '0'], ['0', '0', '8', '0'], ['0', '0', '0', '8']],
            { cw: 32, ch: 26, size: 15, color: (r, c) => (r === c ? K.e : C.GREY_C),
              bg: blk([[(r, c) => r < 2 && c < 2, K.U], [(r, c) => r >= 2 && c >= 2, K.U2]]) });
          tx(ctx, 'T(z) = (7z_{1}, 7z_{2}, 8z_{3}, 8z_{4})', 660, 120, { size: 13.5, color: K.T, align: 'left' });
          tx(ctx, 'G(7, T) = span(e_{1}, e_{2})', 660, 144, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'G(8, T) = span(e_{3}, e_{4})', 660, 166, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'char poly (z - 7)^{2}(z - 8)^{2}', 660, 192, { size: 13.5, color: K.p, align: 'left' });
          tx(ctx, 'min poly (z - 7)(z - 8)', 660, 214, { size: 13.5, color: K.p, align: 'left' });
        });
        fade(ctx, 0.5 + 0.5 * p.r12, () => {
          tx(ctx, '8B.12', 512, 260, { size: 14.5, color: K.p, bold: true, align: 'left' });
          matrix(ctx, 512, 276, [['1', '0', '0', '0'], ['0', '5', '1', '0'], ['0', '0', '5', '0'], ['0', '0', '0', '5']],
            { cw: 32, ch: 26, size: 15, color: (r, c) => (r === c ? K.e : r === 1 && c === 2 ? K.hi : C.GREY_C),
              bg: blk([[(r, c) => r === 0 && c === 0, K.U2], [(r, c) => r >= 1 && c >= 1, K.U]]) });
          tx(ctx, 'T(z) = (z_{1}, 5z_{2} + z_{3}, 5z_{3}, 5z_{4})', 660, 286, { size: 13.5, color: K.T, align: 'left' });
          chain(ctx, 660, 314, ['e_{3}', 'e_{2}', '0'], i => (i === 2 ? K.bad : K.v), { size: 14.5, ar: 34, alab: 'T - 5I' });
          chain(ctx, 812, 314, ['e_{4}', '0'], i => (i === 1 ? K.bad : K.v), { size: 14.5, ar: 26 });
          tx(ctx, 'dim null(T - 5I)^{k} = 2, 3, 3, ..', 660, 342, { size: 13.5, color: K.bad, align: 'left' });
          tx(ctx, 'G(5, T) = span(e_{2}, e_{3}, e_{4}):  dim 3, so char poly (z - 1)(z - 5)^{3}', 714, 412, { size: 13, color: K.U });
          tx(ctx, 'longest chain 2, so min poly (z - 1)(z - 5)^{2}', 714, 436, { size: 13.5, color: K.p });
          tx(ctx, '(T - I)(T - 5I)^{2} = 0,  (T - I)(T - 5I) ≠ 0', 714, 460, { size: 13.5, color: K.s });
        });
      });
    }, { a: 1, b: 0, s: 0, e: 0, r11: 0, r12: 0 });
    const n = F.note(s, 'By Theorem 8.31, the diagonal entries M_{1,1}, …, M_{n,n} are precisely λ_{1}, …, λ_{n}, repeated by multiplicity.');
    s.step("8B.10 Because F = C, Schur's Theorem (6.38) gives an ONB f<sub>1</sub>, …, f<sub>n</sub> of V in which M = M(T, (f<sub>1</sub>, …, f<sub>n</sub>)) is upper-triangular.", t => {
      F.say(t, n, 'By Theorem 8.31, the diagonal entries M_{1,1}, …, M_{n,n} are precisely λ_{1}, …, λ_{n}, repeated by multiplicity.');
    });
    s.step('8B.10 For each column j = 1, …, n, Parseval on ONB f<sub>1</sub>, …, f<sub>n</sub> gives ‖Tf<sub>j</sub>‖<sup>2</sup> = Σ<sub>i=1</sub><sup>j</sup> |M<sub>i,j</sub>|<sup>2</sup> ≥ |M<sub>j,j</sub>|<sup>2</sup>.', t => {
      t.to(L, { s: 1 }, { dur: 1.4 });
      F.say(t, n, 'Summing j = 1, …, n gives |λ_{1}|^{2} + ⋯ + |λ_{n}|^{2} = Σ_{j=1}^{n} |M_{j,j}|^{2} ≤ Σ_{j=1}^{n} ‖Tf_{j}‖^{2}.');
    });
    s.step('8B.10 Finally, Exercise 7A.5 (or Ex 8D.11: both equal tr(T<sup>∗</sup> T)) proves Σ<sub>j=1</sub><sup>n</sup> ‖Tf<sub>j</sub>‖<sup>2</sup> = Σ<sub>k=1</sub><sup>n</sup> ‖Te<sub>k</sub>‖<sup>2</sup> for the two ONBs.', t => {
      t.to(L, { e: 1 }, { dur: 1.2 });
      F.say(t, n, 'Hence |λ_{1}|^{2} + ⋯ + |λ_{n}|^{2} ≤ ‖Te_{1}‖^{2} + ⋯ + ‖Te_{n}‖^{2}.');
    });
    s.step('8B.11 Operator T ∈ L(C<sup>4</sup>) with characteristic polynomial (z − 7)<sup>2</sup> (z − 8)<sup>2</sup>:', t => {
      t.to(L, { a: 0, b: 1, r11: 1 }, { dur: 1 });
      F.say(t, n, 'Define T(z_{1}, z_{2}, z_{3}, z_{4}) = (7z_{1}, 7z_{2}, 8z_{3}, 8z_{4}) → diag(7, 7, 8, 8), with char poly (z − 7)^{2} (z − 8)^{2}.');
    });
    s.step('8B.12 Operator T ∈ L(C<sup>4</sup>) with char poly (z − 1)(z − 5)<sup>3</sup> and min poly (z − 1)(z − 5)<sup>2</sup>:', t => {
      t.to(L, { r11: 0, r12: 1 }, { dur: 1 });
      F.say(t, n, 'Define T(z_{1}, z_{2}, z_{3}, z_{4}) = (z_{1}, 5z_{2} + z_{3}, 5z_{3}, 5z_{4}) → M(T) = diag([1], [[5, 1], [0, 5]], [5]).');
    });
    s.done();
  })();
})();
