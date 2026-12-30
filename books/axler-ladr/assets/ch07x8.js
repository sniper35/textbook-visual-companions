/* Axler, Linear Algebra Done Right 4e, ch07x8 - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, slots, matrix, fade, lerp, clamp, bow } = F;
  // Colour key of the book: vector blue, codomain/image teal, map gold, scalar/norm green,
  // subspace purple, eigenvalue pink, polynomial orange, functional/adjoint maroon, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, phi: C.MAROON, bad: C.RED, hi: C.YELLOW };
  const PI = Math.PI, S3 = Math.sqrt(3), R5 = Math.sqrt(5);

  function clipP(ctx, P, fn) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); fn(); ctx.restore();
  }
  // A circle (stage units); o: { fill, fa, dash, width }.
  function circ(ctx, x, y, r, color, o = {}) {
    ctx.save(); ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * PI);
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.6; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The image of the unit circle under the 2 x 2 real matrix M, drawn in plane P.
  function ell(ctx, P, M, color, o = {}) {
    ctx.save(); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const t = 2 * PI * i / 160, c = Math.cos(t), s = Math.sin(t);
      const X = P.X(M[0][0] * c + M[0][1] * s), Y = P.Y(M[1][0] * c + M[1][1] * s);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.closePath();
    if (o.fill) { ctx.save(); ctx.globalAlpha *= o.fa ?? 0.12; ctx.fillStyle = o.fill; ctx.fill(); ctx.restore(); }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // The line through 0 in direction (dx, dy), clipped to the box of plane P.
  function line(ctx, P, dx, dy, color, o = {}) {
    const n = Math.hypot(dx, dy), Lr = 40;
    clipP(ctx, P, () => seg(ctx, P.X(-Lr * dx / n), P.Y(-Lr * dy / n), P.X(Lr * dx / n), P.Y(Lr * dy / n), color, o));
  }
  // Right-angle mark at corner (x, y) between the directions toward (ax, ay) and (bx, by).
  function ra(ctx, x, y, ax, ay, bx, by, color, s = 10) {
    const l1 = Math.hypot(ax - x, ay - y) || 1, l2 = Math.hypot(bx - x, by - y) || 1;
    const ux = (ax - x) / l1 * s, uy = (ay - y) / l1 * s, vx = (bx - x) / l2 * s, vy = (by - y) / l2 * s;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(x + ux, y + uy); ctx.lineTo(x + ux + vx, y + uy + vy); ctx.lineTo(x + vx, y + vy); ctx.stroke();
    ctx.restore();
  }
  function poly(ctx, pts, color, o = {}) {
    ctx.save();
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
    ctx.save(); ctx.globalAlpha *= o.fa ?? 0.14; ctx.fillStyle = color; ctx.fill(); ctx.restore();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 1.4; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  function box(ctx, x, y, w, h, color, o = {}) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.2; ctx.setLineDash(o.dash || []);
    ctx.strokeRect(x, y, w, h); ctx.restore();
  }
  // A dashed circular arc of radius r (stage units) from stage angle a0 to a1, with an arrowhead at a1.
  function arcArrow(ctx, x, y, r, a0, a1, color) {
    ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.8; ctx.setLineDash([5, 3]);
    ctx.beginPath(); ctx.arc(x, y, r, a0, a1, a1 < a0); ctx.stroke(); ctx.setLineDash([]);
    const ex = x + r * Math.cos(a1), ey = y + r * Math.sin(a1), tang = a1 + (a1 < a0 ? -PI / 2 : PI / 2);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 9 * Math.cos(tang - 0.45), ey - 9 * Math.sin(tang - 0.45));
    ctx.lineTo(ex - 9 * Math.cos(tang + 0.45), ey - 9 * Math.sin(tang + 0.45));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }
  // Width of rich text without drawing it.
  function tw(ctx, str, size) {
    ctx.save(); ctx.globalAlpha = 0; const w = tx(ctx, str, 0, 0, { size, align: 'left' }); ctx.restore(); return w;
  }
  // One line made of coloured pieces [[text, colour], ...], centred on x (or left from x).
  function rowc(ctx, parts, x, y, o = {}) {
    const size = o.size ?? 14, ws = parts.map(([str]) => tw(ctx, str, size));
    let cx = o.align === 'left' ? x : x - ws.reduce((a, b) => a + b, 0) / 2;
    parts.forEach(([str, col], i) => { tx(ctx, str, cx, y, { size, color: col, align: 'left' }); cx += ws[i]; });
  }
  // A label just past the tip (ex, ey) of an arrow from (ox, oy).
  function lbl(ctx, str, ox, oy, ex, ey, color, d = 14, size = 14.5) {
    const dx = ex - ox, dy = ey - oy, n = Math.hypot(dx, dy) || 1;
    tx(ctx, str, ex + dx / n * d, ey + dy / n * d, { size, color });
  }
  // An oblique projection of R^3 with origin (ox, oy) and scale k.
  const proj = (ox, oy, k) => (x, y, z) => [ox + k * (y - 0.36 * x), oy - k * (z - 0.42 * x)];
  // The orthogonal matrix Q = (1/3)[[2, -1, 2], [2, 2, -1], [-1, 2, 2]]; its columns form an ONB of R^3.
  const QC = [[2 / 3, 2 / 3, -1 / 3], [-1 / 3, 2 / 3, 2 / 3], [2 / 3, -1 / 3, 2 / 3]];

  // ---------------------------------------------------------------- Scene 1: 7D.1-7D.3
  (function () {
    if (!document.getElementById('s-7d1-7d3-isometry-pairs-conformal-and-group')) return;
    const s = new Scene('#s-7d1-7d3-isometry-pairs-conformal-and-group');
    F.title(s, 'Exercises 7D.1-7D.3: orthonormal pairs, orthogonality preservers T = cS, and the unitary group');
    const pr = proj(168, 190, 92), O = pr(0, 0, 0);
    const PB = plane({ x: 342, y: 80, w: 276, h: 252, xr: [-2.3, 3.1], yr: [-2.3, 3.1] });
    const PC = plane({ x: 650, y: 80, w: 276, h: 252, xr: [-2.6, 2.6], yr: [-2.6, 2.6] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7D.1: S = Q maps the ONB e_1, e_2, e_3 to Se_1, Se_2, Se_3, checked pair by pair
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 300, 422, { title: '7D.1  test S on every orthonormal pair', color: K.v });
        const E = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        E.forEach((e, i) => {
          const q = pr(...e);
          vec(ctx, ...O, ...q, K.v, { width: 2.2, head: 8, dash: [5, 4] });
          lbl(ctx, 'e_{' + (i + 1) + '}', ...O, ...q, K.v, 12, 14);
        });
        const act = p.pk > 0 && p.pk < 3 ? Math.floor(p.pk) : -1;
        const pairs = [[0, 1], [0, 2], [1, 2]];
        pairs.forEach(([j, k], i) => fade(ctx, clamp(p.pk - i), () => ra(ctx, ...O, ...pr(...QC[j]), ...pr(...QC[k]), K.hi, 11)));
        QC.forEach((f, i) => {
          const q = pr(...f), hot = act >= 0 && pairs[act].includes(i);
          vec(ctx, ...O, ...q, hot ? K.hi : K.w, { width: hot ? 3.6 : 3 });
          lbl(ctx, 'Se_{' + (i + 1) + '}', ...O, ...q, hot ? K.hi : K.w, 18, 14.5);
        });
        tx(ctx, 'M(S) = (1/3)', 150, 318, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 156, 288, [['2', '-1', '2'], ['2', '2', '-1'], ['-1', '2', '2']], { cw: 30, ch: 20, size: 14, color: () => K.T });
        const rows = ['⟨Se_{1}, Se_{2}⟩ = (-2 + 4 - 2)/9 = 0', '⟨Se_{1}, Se_{3}⟩ = (4 - 2 - 2)/9 = 0', '⟨Se_{2}, Se_{3}⟩ = (-2 - 2 + 4)/9 = 0'];
        rows.forEach((r, i) => tx(ctx, r, 172, 372 + 23 * i, { size: 14, color: i === act ? K.hi : (p.pk > i + 0.999 ? K.s : C.GREY_B) }));
        tx(ctx, 'each ||Se_{k}|| = 1, so Se_{1}, Se_{2}, Se_{3} is', 172, 438, { size: 13.5, color: K.w });
        tx(ctx, 'an ONB: S is an isometry (7.49d)', 172, 458, { size: 13.5, color: p.pk > 2.99 ? K.hi : K.w });
      });
      // ---- 7D.2: T = 2S with S the rotation by 30 degrees preserves orthogonality
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 330, 50, 300, 422, { title: '7D.2  T = 2S,  S = rotation by 30°', color: K.T });
        PB.draw(ctx);
        const A = (x, y) => [PB.X(x), PB.Y(y)];
        circ(ctx, ...A(0, 0), PB.k, K.s, { dash: [5, 4], width: 1.3 });
        circ(ctx, ...A(0, 0), 2 * PB.k, K.w, { width: 1.4, dash: [2, 4] });
        tx(ctx, 'radius c = 2', ...A(-1.25, -1.95), { size: 13.5, color: K.w, align: 'right' });
        fade(ctx, p.c, () => {
          vec(ctx, ...A(0, 0), ...A(1, 1), K.v, { width: 2, head: 8, dash: [5, 4] });
          vec(ctx, ...A(0, 0), ...A(1, -1), K.v, { width: 2, head: 8, dash: [5, 4] });
          vec(ctx, ...A(0, 0), ...A(S3 - 1, S3 + 1), K.w, { width: 2.2, head: 9, dash: [6, 4] });
          vec(ctx, ...A(0, 0), ...A(S3 + 1, 1 - S3), K.w, { width: 2.2, head: 9, dash: [6, 4] });
          ra(ctx, ...A(0, 0), ...A(S3 - 1, S3 + 1), ...A(S3 + 1, 1 - S3), K.hi, 12);
          tx(ctx, 'T(e_{1} + e_{2})', A(S3 - 1, S3 + 1)[0] + 8, A(S3 - 1, S3 + 1)[1] + 4, { size: 13.5, color: K.w, align: 'left' });
          tx(ctx, 'T(e_{1} - e_{2})', A(S3 + 1, 1 - S3)[0] - 4, A(S3 + 1, 1 - S3)[1] + 18, { size: 13.5, color: K.w, align: 'right' });
          tx(ctx, 'e_{1} - e_{2}', A(1, -1)[0] - 6, A(1, -1)[1] + 6, { size: 13.5, color: K.v, align: 'right' });
        });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(S3, 1), K.w, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(-1, S3), K.w, { width: 3 });
        ra(ctx, ...A(0, 0), ...A(S3, 1), ...A(-1, S3), K.hi, 11);
        tx(ctx, 'e_{1}', A(1, 0)[0] + 6, A(1, 0)[1] - 1, { size: 14.5, color: K.v, align: 'left' });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 14, A(0, 1)[1] + 2, { size: 14.5, color: K.v });
        tx(ctx, 'Te_{1}', A(S3, 1)[0] + 6, A(S3, 1)[1] - 6, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'Te_{2}', A(-1, S3)[0] - 6, A(-1, S3)[1] - 4, { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, '⟨Tu, Tv⟩ = |c|^{2}⟨Su, Sv⟩ = 4⟨u, v⟩', 480, 352, { size: 14, color: K.s });
        tx(ctx, 'dim V = 1:  c = ||Te_{1}|| > 0,  S = T/c', 480, 374, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.c, () => {
          tx(ctx, '⟨e_{1} + e_{2}, e_{1} - e_{2}⟩ = 1 - 1 = 0', 480, 400, { size: 14, color: K.v });
          tx(ctx, '0 = ||Te_{1}||^{2} - ||Te_{2}||^{2}:  both equal c = 2', 480, 422, { size: 13.5, color: K.s });
          tx(ctx, 'diag(2, 1) fails: ⟨(2, 1), (2, -1)⟩ = 4 - 1 = 3', 480, 448, { size: 13.5, color: K.bad });
        });
      });
      // ---- 7D.3: S_2 = rotation by 90°, S_1 = reflection in y = x, v = (2, 1)
      fade(ctx, 0.55 + 0.45 * p.d, () => {
        panel(ctx, 638, 50, 300, 422, { title: '7D.3  unitaries compose and invert', color: K.s });
        PC.draw(ctx);
        const A = (x, y) => [PC.X(x), PC.Y(y)];
        line(ctx, PC, 1, 1, K.U, { width: 1.6, dash: [6, 5] });
        tx(ctx, 'y = x', ...A(1.85, 2.35), { size: 13.5, color: K.U, align: 'right' });
        circ(ctx, ...A(0, 0), R5 * PC.k, K.s, { dash: [5, 4], width: 1.5 });
        const a0 = Math.atan2(-1, 2);   // stage angle of v
        fade(ctx, p.s2, () => {
          arcArrow(ctx, ...A(0, 0), R5 * PC.k + 9, a0, a0 - PI / 2 * p.s2 + 0.05, K.T);
          vec(ctx, ...A(0, 0), ...A(-1, 2), K.w, { width: 3, u: p.s2 });
          tx(ctx, 'S_{2}v', A(-1, 2)[0] - 8, A(-1, 2)[1] + 4, { size: 14.5, color: K.w, align: 'right' });
        });
        fade(ctx, p.s1, () => {
          seg(ctx, ...A(-1, 2), ...A(2, -1), K.T, { width: 1.5, dash: [3, 4] });
          vec(ctx, ...A(0, 0), ...A(2, -1), K.w, { width: 3.2, u: p.s1 });
          tx(ctx, 'S_{1}S_{2}v', A(2, -1)[0] - 30, A(2, -1)[1] + 22, { size: 14.5, color: K.w });
        });
        fade(ctx, p.inv, () => {
          arcArrow(ctx, ...A(0, 0), 0.45 * R5 * PC.k, a0, a0 + PI / 2 * p.inv - 0.05, K.phi);
          vec(ctx, ...A(0, 0), ...A(1, -2), K.phi, { width: 3, u: p.inv });
          tx(ctx, 'S_{2}^{-1}v', A(1, -2)[0] + 10, A(1, -2)[1] + 16, { size: 14.5, color: K.phi, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(2, 1), K.v, { width: 3.2 });
        tx(ctx, 'v', A(2, 1)[0] + 8, A(2, 1)[1] - 6, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'S_{2}: rotate by 90°,  S_{1}: reflect in y = x', 788, 352, { size: 13.5, color: K.T });
        tx(ctx, 'v = (2, 1) ↦ (-1, 2) ↦ (2, -1)', 788, 374, { size: 14, color: K.w });
        fade(ctx, 0.3 + 0.7 * p.s1, () => tx(ctx, 'all on the circle ||x|| = √5 = ||v||', 788, 396, { size: 13.5, color: K.s }));
        fade(ctx, p.inv, () => {
          tx(ctx, 'S_{2}^{-1} = S_{2}^{*}: rotate by -90°', 788, 424, { size: 13.5, color: K.phi });
          tx(ctx, 'S_{2}^{-1}v = (1, -2), length √5 again', 788, 446, { size: 13.5, color: K.phi });
        });
      });
    }, { a: 1, b: 0, c: 0, d: 0, pk: 0, s2: 0, s1: 0, inv: 0 });
    const n = F.note(s, 'For every 1 ≤ j < k ≤ n, e_{j}, e_{k} is an orthonormal list ⇒ Se_{j}, Se_{k} is orthonormal, so S is an isometry.');
    s.step('7D.1 (⇒): Immediate from 7.49(c); (⇐): pick an ONB e<sub>1</sub>, …, e<sub>n</sub> of V (n = dim V ≥ 2)', t => {
      t.to(L, { pk: 3 }, { dur: 2.4 });
      F.say(t, n, 'For every 1 ≤ j < k ≤ n, e_{j}, e_{k} is an orthonormal list ⇒ Se_{j}, Se_{k} is orthonormal, so S is an isometry.');
    });
    s.step('7D.2 (⇒): If T = cS (S isometry), ⟨Tu, Tv⟩ = |c|<sup>2</sup> ⟨Su, Sv⟩ = |c|<sup>2</sup> ⟨u, v⟩, so ⟨u, v⟩ = 0 implies ⟨Tu, Tv⟩ = 0.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      F.say(t, n, '7D.2 (⇐): If dim V = 1, pick unit e_{1}: c = ‖Te_{1}‖ > 0 (since T≠0) and S = T/c is an isometry.');
    });
    s.step('7D.2 For dim V ≥ 2 take an ONB e<sub>1</sub>, …, e<sub>n</sub>; for j ≠ k, ⟨e<sub>j</sub>, e<sub>k</sub>⟩ = 0 ⇒ ⟨Te<sub>j</sub>, Te<sub>k</sub>⟩ = 0, and ⟨e<sub>j</sub> + e<sub>k</sub>, e<sub>j</sub> − e<sub>k</sub>⟩ = 1 − 1 = 0 ⇒ ⟨T(e<sub>j</sub> + e<sub>k</sub>), T(e<sub>j</sub> − e<sub>k</sub>)⟩ = 0.', t => {
      t.to(L, { c: 1 }, { dur: 1.2 });
      F.say(t, n, 'Using ⟨Te_{j}, Te_{k}⟩ = 0 = ⟨Te_{k}, Te_{j}⟩, 0 = ‖Te_{j}‖^{2} − ‖Te_{k}‖^{2} ⇒ all ‖Te_{k}‖ equal one value c > 0.');
    });
    s.step('7D.3(a) If S<sub>1</sub>, S<sub>2</sub> ∈ L(V) are unitary, then both are invertible (so S<sub>1</sub> S<sub>2</sub> is invertible) and both preserve norms:', t => {
      t.to(L, { b: 0, d: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { s2: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { s1: 1 }, { dur: 1 });
      F.say(t, n, '‖(S_{1} S_{2})v‖ = ‖S_{1}(S_{2} v)‖ = ‖S_{2} v‖ = ‖v‖ ⇒ S_{1} S_{2} is unitary.');
    });
    s.step('7D.3(b) If S ∈ L(V) is unitary, Theorem 7.53(c) & (f) give S<sup>−1</sup> = S<sup>∗</sup>, and S<sup>∗</sup> is unitary, so S<sup>−1</sup> is unitary.', t => {
      t.to(L, { inv: 1 }, { dur: 1.4 });
      F.say(t, n, '(Or directly: ‖S^{−1}v‖ = ‖S(S^{−1}v)‖ = ‖v‖ for every v ∈ V, so S^{−1} is unitary.)');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 7D.4-7D.5
  (function () {
    if (!document.getElementById('s-7d4-7d5-unitary-split-and-reflections')) return;
    const s = new Scene('#s-7d4-7d5-unitary-split-and-reflections');
    F.title(s, 'Exercises 7D.4-7D.5: when A + iB is unitary, and self-adjoint unitaries as reflections 2P_{U} - I');
    const PZ = plane({ x: 32, y: 80, w: 204, h: 204, xr: [-1.3, 1.3], yr: [-1.3, 1.3] });
    const PR = plane({ x: 496, y: 80, w: 266, h: 262, xr: [-2.2, 2.4], yr: [-2.2, 2.4] });
    const L = F.layer(s, (ctx, p) => {
      // ---- 7D.4: A = diag(0.6, -0.8), B = diag(0.8, 0.6), so S = A + iB = diag(0.6 + 0.8i, -0.8 + 0.6i)
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 452, 422, { title: '7D.4  S = A + iB with A = A^{*}, B = B^{*}', color: K.T });
        PZ.draw(ctx);
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        circ(ctx, ...Z(0, 0), PZ.k, K.s, { width: 1.5 + 1.5 * p.sub, dash: p.sub > 0.5 ? [] : [5, 4] });
        tx(ctx, 'Re', PZ.x + PZ.w - 2, Z(0, 0)[1] - 11, { size: 13, color: C.GREY_C, align: 'right' });
        tx(ctx, 'Im', Z(0, 0)[0] + 6, PZ.y + 8, { size: 13, color: C.GREY_C, align: 'left' });
        const pts = [[0.6, 0.8], [-0.8, 0.6]];
        fade(ctx, p.adj, () => pts.forEach(([x, y]) => {
          seg(ctx, ...Z(x, y), ...Z(x, -y), K.phi, { width: 1.3, dash: [3, 4] });
          dot(ctx, ...Z(x, -y), K.phi, 5.5);
        }));
        pts.forEach(([x, y]) => dot(ctx, ...Z(x, y), K.e, 6));
        tx(ctx, '0.6 + 0.8i', Z(0.6, 0.8)[0] + 9, Z(0.6, 0.8)[1] - 6, { size: 13.5, color: K.e, align: 'left' });
        tx(ctx, '-0.8 + 0.6i', Z(-0.8, 0.6)[0] - 2, Z(-0.8, 0.6)[1] - 16, { size: 13.5, color: K.e });
        fade(ctx, p.adj, () => {
          tx(ctx, '0.6 - 0.8i', Z(0.6, -0.8)[0] + 9, Z(0.6, -0.8)[1] + 6, { size: 13.5, color: K.phi, align: 'left' });
          tx(ctx, '-0.8 - 0.6i', Z(-0.8, -0.6)[0] - 2, Z(-0.8, -0.6)[1] + 16, { size: 13.5, color: K.phi });
        });
        fade(ctx, p.sub, () => tx(ctx, '|z| = 1', ...Z(0.08, -1.16), { size: 13.5, color: K.s, align: 'left' }));
        const cx = 358;
        tx(ctx, 'A = diag(0.6, -0.8)', cx, 100, { size: 14, color: K.T });
        tx(ctx, 'B = diag(0.8, 0.6)', cx, 122, { size: 14, color: K.T });
        tx(ctx, 'S = A + iB', cx, 152, { size: 14, color: K.T });
        tx(ctx, '= diag(0.6 + 0.8i, -0.8 + 0.6i)', cx, 172, { size: 13.5, color: K.e });
        fade(ctx, 0.25 + 0.75 * p.adj, () => {
          tx(ctx, 'S^{*} = A^{*} - iB^{*} = A - iB', cx, 204, { size: 14, color: K.phi });
          tx(ctx, '= diag(0.6 - 0.8i, -0.8 - 0.6i)', cx, 224, { size: 13.5, color: K.phi });
        });
        fade(ctx, 0.25 + 0.75 * p.sub, () => {
          tx(ctx, 'AB = BA = diag(0.48, -0.48)', cx, 256, { size: 13.5, color: K.T });
          tx(ctx, 'A^{2} + B^{2} = diag(1, 1) = I', cx, 276, { size: 13.5, color: K.s });
        });
        const g = K.s, r = K.bad, w = C.GREY_A;
        rowc(ctx, [['S^{*}S = (A - iB)(A + iB) = ', w], ['(A^{2} + B^{2})', g], [' + ', w], ['i(AB - BA)', r]], 248, 314, { size: 14 });
        rowc(ctx, [['SS^{*} = (A + iB)(A - iB) = ', w], ['(A^{2} + B^{2})', g], [' - ', w], ['i(AB - BA)', r]], 248, 338, { size: 14 });
        fade(ctx, p.sub, () => {
          rowc(ctx, [['subtract:  S^{*}S - SS^{*} = ', w], ['2i(AB - BA)', r], [' = I - I = 0', w]], 248, 372, { size: 13.5 });
          tx(ctx, 'so AB = BA', 248, 394, { size: 14, color: K.hi });
          rowc(ctx, [['add:  S^{*}S + SS^{*} = ', w], ['2(A^{2} + B^{2})', g], [' = 2I', w]], 248, 422, { size: 13.5 });
          tx(ctx, 'so A^{2} + B^{2} = I; conversely both give I', 248, 444, { size: 14, color: K.hi });
        });
      });
      // ---- 7D.5: U = span((2, 1)), S = 2P_U - I = [[0.6, 0.8], [0.8, -0.6]], v = (0.5, 2)
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 422, { title: '7D.5  S = S^{*} = S^{-1} is a reflection', color: K.U });
        PR.draw(ctx);
        const A = (x, y) => [PR.X(x), PR.Y(y)];
        line(ctx, PR, 2, 1, K.U, { width: 2.8 });
        line(ctx, PR, -1, 2, K.U, { width: 2.2, dash: [7, 5] });
        tx(ctx, 'U', ...A(2.25, 1.38), { size: 16, color: K.U });
        tx(ctx, 'U^{⊥}', ...A(-1.32, 2.12), { size: 16, color: K.U, align: 'right' });
        fade(ctx, p.r, () => {
          circ(ctx, ...A(0, 0), Math.sqrt(4.25) * PR.k, K.s, { dash: [5, 4], width: 1.4 });
          seg(ctx, ...A(0.5, 2), ...A(1.9, -0.8), K.hi, { width: 1.5, dash: [4, 4] });
          ra(ctx, ...A(1.2, 0.6), ...A(1.9, -0.8), ...A(2.2, 1.1), K.hi, 10);
          vec(ctx, ...A(0, 0), ...A(1.9, -0.8), K.w, { width: 3.2, u: p.r });
          tx(ctx, 'Sv', A(1.9, -0.8)[0] + 8, A(1.9, -0.8)[1] + 10, { size: 15, color: K.w, align: 'left' });
        });
        fade(ctx, p.m * (1 - p.f), () => seg(ctx, ...A(0.5, 2), ...A(1.2, 0.6), K.U, { width: 1.5, dash: [4, 4] }));
        fade(ctx, p.f, () => {
          vec(ctx, ...A(0, 0), ...A(-0.7, 1.4), K.v, { width: 2.6, head: 9 });
          vec(ctx, ...A(0, 0), ...A(0.7, -1.4), K.w, { width: 2.6, head: 9, u: p.f });
          seg(ctx, ...A(-0.7, 1.4), ...A(0.5, 2), K.v, { width: 1.2, dash: [3, 4] });
          tx(ctx, 'w', A(-0.7, 1.4)[0] - 8, A(-0.7, 1.4)[1] + 2, { size: 15, color: K.v, align: 'right' });
          tx(ctx, 'Sw = -w', A(0.7, -1.4)[0] - 8, A(0.7, -1.4)[1] + 8, { size: 14.5, color: K.w, align: 'right' });
          circ(ctx, ...A(1.2, 0.6), 9, K.hi, { width: 1.6 });
          tx(ctx, 'Su = u', A(1.2, 0.6)[0] - 18, A(1.2, 0.6)[1] - 20, { size: 14.5, color: K.hi, align: 'right' });
        });
        fade(ctx, p.m, () => {
          vec(ctx, ...A(0, 0), ...A(1.2, 0.6), K.v, { width: 2.6, head: 9 });
          tx(ctx, 'u = P_{U}v', A(1.2, 0.6)[0] + 22, A(1.2, 0.6)[1] + 22, { size: 14, color: K.v, align: 'left' });
        });
        vec(ctx, ...A(0, 0), ...A(0.5, 2), K.v, { width: 3.2 });
        tx(ctx, 'v', A(0.5, 2)[0] + 8, A(0.5, 2)[1] + 2, { size: 15, color: K.v, align: 'left' });
        // matrices
        const mx = 806;
        tx(ctx, 'S = 2P_{U} - I =', 850, 98, { size: 14, color: K.T });
        matrix(ctx, mx, 110, [['0.6', '0.8'], ['0.8', '-0.6']], { cw: 44, ch: 24, size: 14, color: () => K.T });
        fade(ctx, 0.3 + 0.7 * p.m, () => {
          tx(ctx, 'S^{2} = S^{*}S = I', 850, 178, { size: 14, color: K.s });
          tx(ctx, 'P = (S + I)/2 =', 850, 210, { size: 14, color: K.U });
          matrix(ctx, mx, 222, [['0.8', '0.4'], ['0.4', '0.2']], { cw: 44, ch: 24, size: 14, color: () => K.U });
          tx(ctx, 'P^{*} = P = P^{2}', 850, 290, { size: 14, color: K.U });
        });
        tx(ctx, 'U = span((2, 1)),   U^{⊥} = span((-1, 2))', 710, 366, { size: 14, color: K.U });
        fade(ctx, p.m, () => tx(ctx, 'P_{U}v = (1.2, 0.6) for v = (0.5, 2)', 710, 390, { size: 14, color: K.v }));
        fade(ctx, p.f, () => {
          tx(ctx, 'u = (1.2, 0.6) ∈ U:  Su = 2u - u = u', 710, 414, { size: 14, color: K.v });
          tx(ctx, 'w = v - u = (-0.7, 1.4) ∈ U^{⊥}:  Sw = -w', 710, 436, { size: 14, color: K.w });
        });
        fade(ctx, p.r, () => tx(ctx, 'Sv = u - w = (1.9, -0.8),  ||Sv|| = ||v|| = √4.25', 710, 460, { size: 14, color: K.hi }));
      });
    }, { a: 1, b: 0, adj: 0, sub: 0, m: 0, f: 0, r: 0 });
    const n = F.note(s, 'Compute S^{∗} S = (A − iB)(A + iB) = A^{2} + B^{2} + i(AB − BA) and S S^{∗} = A^{2} + B^{2} − i(AB − BA).');
    s.step('7D.4 Since A<sup>∗</sup> = A and B<sup>∗</sup> = B, the adjoint of S = A + iB is S<sup>∗</sup> = A − iB', t => {
      t.to(L, { adj: 1 }, { dur: 1.2 });
      F.say(t, n, 'Compute S^{∗} S = (A − iB)(A + iB) = A^{2} + B^{2} + i(AB − BA) and S S^{∗} = A^{2} + B^{2} − i(AB − BA).');
    });
    s.step('7D.4 (⇒): If S is unitary, S<sup>∗</sup> S = I = S S<sup>∗</sup> (7.53b); subtracting gives 2i(AB − BA) = 0, so AB = BA, and then A<sup>2</sup> + B<sup>2</sup> = I.', t => {
      t.to(L, { sub: 1 }, { dur: 1.2 });
      F.say(t, n, '7D.4 (⇐): If AB = BA and A^{2} + B^{2} = I, both formulas above simplify to I, so S is unitary.');
    });
    s.step('7D.5 (a ⇒ b): If S is self-adjoint (S<sup>∗</sup> = S) and unitary (S<sup>∗</sup> S = I), then S<sup>2</sup> = S<sup>∗</sup> S = I; set P = (S + I)/2.', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { m: 1 }, { dur: 1 });
      F.say(t, n, 'Then P^{∗} = P and P^{2} = (S^{2} + 2S + I)/4 = (2S + 2I)/4 = P → by Ex 7A.20, P = P_{U} and S = 2P − I.');
    });
    s.step('7D.5 (b ⇒ c): If S = 2P<sub>U</sub> − I for U ≤ V, then for u ∈ U, Su = 2u − u = u, and for w ∈ U<sup>⊥</sup>, Sw = 0 − w = −w.', t => {
      t.to(L, { f: 1 }, { dur: 1.4 });
      F.say(t, n, '7D.5 (c ⇒ a): Split v = u + w ∈ U ⊕ U^{⊥} → Sv = u − w = (2P_{U} − I)v, so S = S^{∗} and S^{2} = I.');
    });
    s.step('Geometric intuition: S = 2P<sub>U</sub> − I is the orthogonal reflection across the subspace U (a Householder reflection when dim U<sup>⊥</sup> = 1).', t => {
      t.to(L, { r: 1 }, { dur: 1.4 });
      F.say(t, n, 'Preserves lengths and angles while flipping the normal complement U^{⊥}.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 7D.6-7D.8
  (function () {
    if (!document.getElementById('s-7d6-7d8-unitary-similarity-and-unit-col-trap')) return;
    const s = new Scene('#s-7d6-7d8-unitary-similarity-and-unit-col-trap');
    F.title(s, 'Exercises 7D.6-7D.8: same spectrum on F^{3} is unitary equivalence; multiplicity and unit columns are traps');
    const p1 = proj(124, 190, 78), p2 = proj(356, 190, 78);
    const PD = plane({ x: 494, y: 322, w: 210, h: 140, xr: [-1.65, 1.65], yr: [-1.1, 1.25] });
    const LAM = ['2', '5', '7'];
    const L = F.layer(s, (ctx, p) => {
      // ---- 7D.6: T_1 = diag(2, 5, 7) with e_k, T_2 = Q diag(2, 5, 7) Q^T with f_k = columns of Q
      fade(ctx, 0.55 + 0.45 * p.a, () => {
        panel(ctx, 22, 50, 452, 422, { title: '7D.6  normal T_{1}, T_{2} on R^{3}, eigenvalues 2, 5, 7', color: K.v });
        const O1 = p1(0, 0, 0), O2 = p2(0, 0, 0);
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(e => seg(ctx, ...O2, ...p2(...e), C.GREY_D, { width: 1.2, dash: [3, 4] }));
        const draw3 = (pp, O, V, nm) => V.forEach((e, i) => {
          const q = pp(...e);
          vec(ctx, ...O, ...q, K.v, { width: 3 });
          const dx = q[0] - O[0], dy = q[1] - O[1], d = Math.hypot(dx, dy);
          rowc(ctx, [[nm + '_{' + (i + 1) + '}', K.v], ['  ' + LAM[i], K.e]], q[0] + dx / d * 20, q[1] + dy / d * 16, { size: 14.5 });
        });
        fade(ctx, p.o, () => {
          ra(ctx, ...O1, ...p1(1, 0, 0), ...p1(0, 1, 0), K.hi, 10); ra(ctx, ...O1, ...p1(0, 1, 0), ...p1(0, 0, 1), K.hi, 10);
          ra(ctx, ...O2, ...p2(...QC[0]), ...p2(...QC[1]), K.hi, 10); ra(ctx, ...O2, ...p2(...QC[1]), ...p2(...QC[2]), K.hi, 10);
        });
        draw3(p1, O1, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 'e');
        draw3(p2, O2, QC, 'f');
        fade(ctx, p.sm, () => bow(ctx, 192, 134, 306, 134, K.T, { bend: -18, u: p.sm, label: 'S: e_{k} ↦ f_{k}' }));
        tx(ctx, 'T_{1} = diag(2, 5, 7)', 124, 296, { size: 14.5, color: K.T });
        tx(ctx, 'T_{2} = (1/9)', 316, 296, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 322, 266, [['41', '-16', '14'], ['-16', '35', '2'], ['14', '2', '50']], { cw: 36, ch: 20, size: 13.5, color: () => K.T });
        tx(ctx, 'distinct eigenvalues of a normal operator', 248, 350, { size: 13.5, color: K.U });
        tx(ctx, 'have orthogonal eigenvectors (7.22): two ONBs', 248, 370, { size: 13.5, color: K.U });
        fade(ctx, p.ch, () => {
          const y = 404, xs = [58, 150, 262, 386], nm = ['e_{k}', 'f_{k}', 'λ_{k}f_{k}', 'λ_{k}e_{k}'];
          const cs = [K.v, K.v, K.w, K.v], ms = [['S', K.T], ['T_{2}', K.T], ['S^{*}', K.phi]];
          nm.forEach((t, i) => tx(ctx, t, xs[i], y, { size: 15, color: cs[i] }));
          for (let i = 0; i < 3; i++) {
            const x1 = xs[i] + 26, x2 = xs[i + 1] - 32;
            vec(ctx, x1, y, x2, y, ms[i][1], { width: 2, head: 8, u: clamp(p.ch * 3 - i) });
            tx(ctx, ms[i][0], (x1 + x2) / 2, y - 14, { size: 13.5, color: ms[i][1] });
          }
          tx(ctx, '(S^{*}T_{2}S)e_{k} = λ_{k}e_{k} = T_{1}e_{k},  k = 1, 2, 3', 248, 438, { size: 14, color: K.hi });
          tx(ctx, 'since S^{*}f_{k} = S^{-1}f_{k} = e_{k} (S unitary, 7.53)', 248, 460, { size: 13.5, color: K.phi });
        });
      });
      // ---- 7D.7: T_1 = diag(2, 2, 5, 7) and T_2 = diag(2, 5, 5, 7) on F^4
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 236, { title: '7D.7  same eigenvalues on F^{4}, different multiplicity', color: K.T });
        const hl = (n) => (i) => (i < n ? K.U : C.GREY_D);
        tx(ctx, 'T_{1} = diag', 562, 105, { size: 14.5, color: K.T, align: 'right' });
        slots(ctx, 570, 88, ['2', '2', '5', '7'], { cw: 38, ch: 34, color: hl(2), fill: i => (i < 2 && p.hl > 0.5 ? K.U : '#000000'), textColor: i => (i < 2 ? K.e : C.GREY_A) });
        tx(ctx, 'T_{2} = diag', 562, 151, { size: 14.5, color: K.T, align: 'right' });
        slots(ctx, 570, 134, ['2', '5', '5', '7'], { cw: 38, ch: 34, color: hl(1), fill: i => (i < 1 && p.hl > 0.5 ? K.U : '#000000'), textColor: i => (i < 1 ? K.e : C.GREY_A) });
        fade(ctx, 0.35 + 0.65 * p.hl, () => {
          tx(ctx, 'dim null(T_{1} - 2I) = 2', 760, 105, { size: 13.5, color: K.U, align: 'left' });
          tx(ctx, 'dim null(T_{2} - 2I) = 1', 760, 151, { size: 13.5, color: K.U, align: 'left' });
        });
        tx(ctx, 'both real diagonal, so self-adjoint; both have eigenvalues {2, 5, 7}', 710, 196, { size: 13.5, color: C.GREY_A });
        fade(ctx, p.ob, () => {
          poly(ctx, [[500, 270], [574, 270], [612, 230], [538, 230]], K.U, { fa: 0.2, width: 1.8 });
          tx(ctx, 'dim 2', 556, 251, { size: 13.5, color: K.U });
          bow(ctx, 618, 250, 688, 250, K.T, { bend: -14, u: p.ob });
          tx(ctx, 'S', 653, 228, { size: 14, color: K.T });
          seg(ctx, 696, 250, 790, 250, K.U, { width: 3 });
          tx(ctx, 'dim 1', 743, 236, { size: 13.5, color: K.U });
          seg(ctx, 645, 242, 661, 258, K.bad, { width: 2.6 }); seg(ctx, 661, 242, 645, 258, K.bad, { width: 2.6 });
          tx(ctx, 'no injective map', 864, 240, { size: 13.5, color: K.bad });
          tx(ctx, 'from dim 2 to dim 1', 864, 260, { size: 13.5, color: K.bad });
        });
      });
      // ---- 7D.8: Se_1 = Se_2 = e_1 on F^2
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 482, 294, 456, 178, { color: K.bad });
        tx(ctx, '7D.8  unit images of one ONB', 710, 310, { size: 14.5, font: 'sans', color: K.bad, bold: true });
        PD.draw(ctx);
        const A = (x, y) => [PD.X(x), PD.Y(y)];
        circ(ctx, ...A(0, 0), PD.k, K.s, { dash: [5, 4], width: 1.3 });
        seg(ctx, ...A(-Math.SQRT2, 0), ...A(Math.SQRT2, 0), K.w, { width: 4 });
        vec(ctx, ...A(0, 0), ...A(1, -1), K.bad, { width: 2, head: 8, dash: [5, 4] });
        tx(ctx, 'e_{1} - e_{2} ↦ 0', A(1, -1)[0] + 6, A(1, -1)[1] - 6, { size: 13.5, color: K.bad, align: 'left' });
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(1, 0), K.v, { width: 3 });
        bow(ctx, ...A(0.08, 1), ...A(0.96, 0.1), K.T, { bend: -18, u: p.tr, width: 2 });
        tx(ctx, 'e_{2}', A(0, 1)[0] - 12, A(0, 1)[1] + 4, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'e_{1} = Se_{1} = Se_{2}', A(1, 0)[0] - 30, A(1, 0)[1] - 13, { size: 13.5, color: K.w, align: 'left' });
        tx(ctx, 'M(S) =', 800, 342, { size: 14.5, color: K.T, align: 'right' });
        matrix(ctx, 808, 320, [['1', '1'], ['0', '0']], { cw: 34, ch: 22, size: 14.5, color: () => K.T });
        tx(ctx, '||Se_{1}|| = ||Se_{2}|| = 1', 822, 384, { size: 13.5, color: K.w });
        tx(ctx, 'S(e_{1} - e_{2}) = 0: not injective', 822, 406, { size: 13.5, color: K.bad });
        tx(ctx, 'S(unit circle) = [-√2, √2] × {0}', 822, 428, { size: 13.5, color: K.w });
        tx(ctx, 'so S is not unitary', 822, 450, { size: 13.5, color: p.tr > 0.9 ? K.hi : C.GREY_A });
      });
    }, { a: 1, b: 0, c: 0, o: 0, sm: 0, ch: 0, hl: 0, ob: 0, tr: 0 });
    const n = F.note(s, 'Because T_{1} is normal, Theorem 7.22 proves e_{1}, e_{2}, e_{3} are pairwise orthogonal, so they form an ONB.');
    s.step('7D.6 This works over both R and C: on F<sup>3</sup>, T<sub>1</sub> has 3 distinct eigenvalues 2, 5, 7 ∈ F, so it has unit eigenvectors e<sub>1</sub>, e<sub>2</sub>, e<sub>3</sub>, and likewise T<sub>2</sub> has unit eigenvectors f<sub>1</sub>, f<sub>2</sub>, f<sub>3</sub> for the same eigenvalues.', t => {
      t.to(L, { o: 1 }, { dur: 1 });
      F.say(t, n, 'Because T_{1} is normal, Theorem 7.22 proves e_{1}, e_{2}, e_{3} are pairwise orthogonal, so they form an ONB.');
    });
    s.step('7D.6 Define S ∈ L(F<sup>3</sup>) by Se<sub>k</sub> = f<sub>k</sub> (k = 1, 2, 3); by Theorem 7.53(d), S is unitary (it maps an ONB to an ONB).', t => {
      t.to(L, { sm: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { ch: 1 }, { dur: 1.5 });
      F.say(t, n, 'For each k ∈ {1, 2, 3} with λ_{k} ∈ {2, 5, 7}: (S^{∗} T_{2} S)e_{k} = S^{∗}(T_{2} f_{k}) = λ_{k} S^{∗} f_{k} = λ_{k} e_{k} = T_{1} e_{k}.');
    });
    s.step('7D.7 On F<sup>4</sup> (standard ONB), define self-adjoint T<sub>1</sub>(z) = (2z<sub>1</sub>, 2z<sub>2</sub>, 5z<sub>3</sub>, 7z<sub>4</sub>) and T<sub>2</sub>(z) = (2z<sub>1</sub>, 5z<sub>2</sub>, 5z<sub>3</sub>, 7z<sub>4</sub>).', t => {
      t.to(L, { a: 0, b: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { hl: 1 }, { dur: 1 });
      F.say(t, n, 'Both have eigenvalue set {2, 5, 7}, yet dim null(T_{1} − 2I) = 2 whereas dim null(T_{2} − 2I) = 1.');
    });
    s.step('7D.7 Why no unitary (or even invertible) S satisfies T<sub>1</sub> = S<sup>∗</sup> T<sub>2</sub> S = S<sup>−1</sup> T<sub>2</sub> S:', t => {
      t.to(L, { ob: 1 }, { dur: 1.4 });
      F.say(t, n, 'If T_{1} = S^{−1} T_{2} S, then T_{1} − 2I = S^{−1}(T_{2} − 2I)S, so S maps null(T_{1} − 2I) injectively into null(T_{2} − 2I).');
    });
    s.step('7D.8 If dim V = 1, ‖Se<sub>1</sub>‖ = 1 forces S = cI with |c| = 1 (unitary), so a counterexample needs dim V ≥ 2.', t => {
      t.to(L, { b: 0, c: 1 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { tr: 1 }, { dur: 1.2 });
      F.say(t, n, 'Counterexample on V = F^{2} with standard ONB e_{1}, e_{2}: Se_{1} = Se_{2} = e_{1} gives ‖Se_{k}‖ = 1, yet S(e_{1} − e_{2}) = 0.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 7D.9
  (function () {
    if (!document.getElementById('s-7d9-schur-contraction-unit-eigs-unitary')) return;
    const s = new Scene('#s-7d9-schur-contraction-unit-eigs-unitary');
    F.title(s, 'Exercise 7D.9: a complex contraction whose eigenvalues have |λ| = 1 is unitary');
    const PZ = plane({ x: 344, y: 82, w: 272, h: 272, xr: [-1.35, 1.35], yr: [-1.35, 1.35] });
    // Illustrative diagonal entries on the unit circle: 0.6 + 0.8i, -1, -0.28 - 0.96i.
    const EIG = [[0.6, 0.8, 'a_{1,1}'], [-1, 0, 'a_{2,2}'], [-0.28, -0.96, 'a_{3,3}']];
    // Sizes |a_{j,k}|^2 that nonzero entries above the diagonal would add to column k (k = 1, 2, 3).
    const OFF = [0, 0.3, 0.45];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the Schur matrix
      panel(ctx, 22, 50, 300, 422, { title: 'Schur basis (6.38), F = C', color: K.v });
      tx(ctx, 'M(T) in an ONB e_{1}, e_{2}, e_{3}', 172, 94, { size: 14, color: K.v });
      const mx = 64, my = 112, cw = 72, ch = 46;
      const cells = [0, 1, 2].map(r => [0, 1, 2].map(c => (r > c ? '0' : (c > r && p.z > 0.5 ? '0' : 'a_{' + (r + 1) + ',' + (c + 1) + '}'))));
      matrix(ctx, mx, my, cells, { cw, ch, size: 16, color: (r, c) => (r === c ? K.e : r > c ? C.GREY_C : (p.z > 0.5 ? K.s : K.bad)),
        bg: (r, c) => (r === c && p.dg > 0.5 ? K.e : null) });
      fade(ctx, p.lz * (1 - p.col), () => {
        poly(ctx, [[mx + 4, my + ch + 2], [mx + 4, my + 3 * ch - 2], [mx + 2 * cw - 2, my + 3 * ch - 2]], K.hi, { fa: 0.08, width: 1.6, dash: [4, 3] });
      });
      fade(ctx, p.col, () => box(ctx, mx + 2 * cw + 4, my + 2, cw - 12, 3 * ch - 4, K.hi));
      tx(ctx, 'Te_{k} = a_{1,k}e_{1} + .. + a_{k,k}e_{k}', 172, 288, { size: 14, color: p.col > 0.5 ? K.hi : K.w });
      tx(ctx, '||Te_{k}||^{2} = |a_{1,k}|^{2} + .. + |a_{k,k}|^{2}', 172, 312, { size: 14, color: K.s });
      tx(ctx, '(Pythagoras in the ONB)', 172, 334, { size: 13.5, color: C.GREY_B });
      fade(ctx, p.z, () => {
        tx(ctx, 'M(T) = diag(a_{1,1}, a_{2,2}, a_{3,3})', 172, 378, { size: 14, color: K.s });
        tx(ctx, 'Te_{k} = a_{k,k}e_{k},  |a_{k,k}| = 1', 172, 402, { size: 14, color: K.e });
        tx(ctx, 'ONB e_{k} ↦ ONB a_{k,k}e_{k}', 172, 426, { size: 14, color: K.w });
        tx(ctx, 'so T is unitary (7.55)', 172, 452, { size: 15, color: K.hi, bold: true });
      });
      // ---- middle: diagonal entries are eigenvalues on the unit circle
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 330, 50, 300, 422, { title: 'diagonal = eigenvalues (5.41)', color: K.e });
        PZ.draw(ctx);
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        circ(ctx, ...Z(0, 0), PZ.k, K.e, { width: 2.6, fill: K.s, fa: 0.07 });
        tx(ctx, '|z| = 1', ...Z(0.9, -1.15), { size: 13.5, color: K.e, align: 'left' });
        EIG.forEach(([x, y, nm], i) => {
          dot(ctx, ...Z(x, y), K.e, 6.5);
          if (p.dg > 0.5 || p.z > 0.5) circ(ctx, ...Z(x, y), 11, K.hi, { width: 1.6 });
          const off = [[10, -10, 'left'], [-10, -14, 'right'], [8, 16, 'left']][i];
          tx(ctx, nm, Z(x, y)[0] + off[0], Z(x, y)[1] + off[1], { size: 14.5, color: K.e, align: off[2] });
        });
        tx(ctx, 'e.g. 0.6 + 0.8i,  -1,  -0.28 - 0.96i', 480, 380, { size: 13.5, color: C.GREY_B });
        tx(ctx, '|a_{1,1}| = |a_{2,2}| = |a_{3,3}| = 1', 480, 406, { size: 14, color: K.e });
        tx(ctx, 'so each |a_{k,k}|^{2} = 1', 480, 430, { size: 14, color: K.s });
        tx(ctx, '(the shaded disk |z| ≤ 1 holds every eigenvalue', 480, 452, { size: 13, color: C.GREY_C });
        tx(ctx, 'of a contraction; here all sit on its edge)', 480, 468, { size: 13, color: C.GREY_C });
      });
      // ---- right: column norms against the bound 1
      fade(ctx, 0.55 + 0.45 * p.c, () => {
        panel(ctx, 638, 50, 300, 422, { title: '||Te_{k}||^{2}, column by column', color: K.s });
        const base = 392, sc = 196, xs = [712, 788, 864], bw = 42, top = base - sc;
        seg(ctx, 664, base, 920, base, C.GREY_C, { width: 1.4 });
        xs.forEach((x, k) => {
          const d = sc, o = OFF[k] * sc * p.bar * (1 - p.sq);
          ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = K.e; ctx.fillRect(x - bw / 2, base - d, bw, d); ctx.restore();
          if (o > 0.5) {
            ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = K.bad; ctx.fillRect(x - bw / 2, base - d - o, bw, o); ctx.restore();
            tx(ctx, '+' + (OFF[k] * (1 - p.sq)).toFixed(2), x, base - d - o - 12, { size: 13, color: K.bad });
          }
          tx(ctx, 'k = ' + (k + 1), x, base + 16, { size: 13.5, color: C.GREY_A });
        });
        seg(ctx, 664, top, 920, top, K.s, { width: 2, dash: [7, 4] });
        tx(ctx, 'bound ||e_{k}||^{2} = 1', 668, top - 64, { size: 13.5, color: K.s, align: 'left' });
        vec(ctx, 684, top - 54, 684, top - 6, K.s, { width: 1.6, head: 7 });
        fade(ctx, p.sq, () => tx(ctx, 'squeezed to 0', 864, top - 22, { size: 13.5, color: K.hi }));
        ctx.save(); ctx.globalAlpha *= 0.8; ctx.fillStyle = K.e; ctx.fillRect(664, 428, 14, 12); ctx.restore();
        tx(ctx, '|a_{k,k}|^{2} = 1', 686, 434, { size: 13.5, color: K.e, align: 'left' });
        ctx.save(); ctx.globalAlpha *= 0.85; ctx.fillStyle = K.bad; ctx.fillRect(664, 450, 14, 12); ctx.restore();
        tx(ctx, 'sum_{j<k} |a_{j,k}|^{2} (entries above the diagonal)', 686, 456, { size: 13, color: K.bad, align: 'left' });
      });
    }, { b: 0, c: 0, lz: 0, dg: 0, col: 0, bar: 0, sq: 0, z: 0 });
    const n = F.note(s, "By Schur's Theorem (6.38), choose an orthonormal basis e_{1}, …, e_{n} of V in which M(T) = (a_{j,k}) is upper-triangular.");
    s.step('7D.9 Assume F = C, ‖Tv‖ ≤ ‖v‖ for all v ∈ V, and every eigenvalue of T has absolute value 1.', t => {
      t.to(L, { lz: 1 }, { dur: 1 });
      F.say(t, n, "By Schur's Theorem (6.38), choose an orthonormal basis e_{1}, …, e_{n} of V in which M(T) = (a_{j,k}) is upper-triangular.");
    });
    s.step('7D.9 By Theorem 5.41, the diagonal entries a<sub>1,1</sub>, …, a<sub>n,n</sub> of upper-triangular M(T) are the eigenvalues of T.', t => {
      t.to(L, { b: 1, dg: 1 }, { dur: 1 });
      F.say(t, n, 'By hypothesis, |a_{k,k}| = 1 (so |a_{k,k}|^{2} = 1) for every k = 1, …, n.');
    });
    s.step('7D.9 For any column k ∈ {1, …, n}, Te<sub>k</sub> = a<sub>1,k</sub> e<sub>1</sub> + ⋯ + a<sub>k,k</sub> e<sub>k</sub>, so orthonormality of e<sub>1</sub>, …, e<sub>n</sub> gives:', t => {
      t.to(L, { b: 0, c: 1, col: 1, dg: 0 }, { dur: 0.8 });
      t.then(0.1);
      t.to(L, { bar: 1 }, { dur: 1.2 });
      F.say(t, n, '‖Te_{k}‖^{2} = |a_{1,k}|^{2} + ⋯ + |a_{k−1,k}|^{2} + |a_{k,k}|^{2} = (Σ_{j=1}^{k−1} |a_{j,k}|^{2}) + 1.');
    });
    s.step('7D.9 Apply the contraction hypothesis ‖Te<sub>k</sub>‖ ≤ ‖e<sub>k</sub>‖ = 1 (so ‖Te<sub>k</sub>‖<sup>2</sup> ≤ 1):', t => {
      t.to(L, { sq: 1 }, { dur: 1.6 });
      F.say(t, n, '(Σ_{j=1}^{k−1} |a_{j,k}|^{2}) + 1 ≤ 1  ⇒  Σ_{j=1}^{k−1} |a_{j,k}|^{2} = 0  ⇒  a_{j,k} = 0 for all j < k.');
    });
    s.step('7D.9 Thus M(T) = diag(a<sub>1,1</sub>, …, a<sub>n,n</sub>) with |a<sub>k,k</sub>| = 1 on ONB e<sub>1</sub>, …, e<sub>n</sub>', t => {
      t.to(L, { z: 1, col: 0, c: 0, b: 1, lz: 0 }, { dur: 1 });
      F.say(t, n, 'By Theorem 7.55 ((b) ⇒ (a)), T is a unitary operator.');
    });
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 7D.10
  (function () {
    if (!document.getElementById('s-7d10-selfadjoint-contraction-unitary-lift')) return;
    const s = new Scene('#s-7d10-selfadjoint-contraction-unitary-lift');
    F.title(s, 'Exercise 7D.10: I - T^{2} is positive, and T + i√(I - T^{2}) is unitary');
    // T = Q diag(0.6, -0.8) Q^T with q_1 = (2, 1)/√5, q_2 = (-1, 2)/√5; R = Q diag(0.8, 0.6) Q^T.
    const MT = [[0.32, 0.56], [0.56, -0.52]], MM = [[0.584, 0.112], [0.112, 0.416]], MR = [[0.76, 0.08], [0.08, 0.64]];
    const PL = plane({ x: 34, y: 78, w: 296, h: 296, xr: [-1.25, 1.25], yr: [-1.25, 1.25] });
    const PZ = plane({ x: 520, y: 78, w: 296, h: 296, xr: [-1.25, 1.25], yr: [-1.25, 1.25] });
    const q1 = [2 / R5, 1 / R5], q2 = [-1 / R5, 2 / R5];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the operators on R^2 (a real instance of a self-adjoint contraction)
      panel(ctx, 22, 50, 452, 422, { title: 'T = T^{*}, ||Tv|| ≤ ||v||: the unit circle and its images', color: K.T });
      PL.draw(ctx);
      const A = (x, y) => [PL.X(x), PL.Y(y)];
      line(ctx, PL, ...q1, K.U, { width: 1.4 + 1.8 * p.cm });
      line(ctx, PL, ...q2, K.U, { width: 1.4 + 1.8 * p.cm });
      circ(ctx, ...A(0, 0), PL.k, K.s, { dash: [5, 4], width: 1.4 });
      fade(ctx, 0.35 + 0.65 * (1 - p.r), () => ell(ctx, PL, MM, K.s, { dash: [3, 4], width: 1.6 }));
      fade(ctx, p.r, () => ell(ctx, PL, MR, K.s, { width: 2.4, fill: K.s, fa: 0.08 }));
      ell(ctx, PL, MT, K.w, { fill: K.w, fa: 0.08 });
      vec(ctx, ...A(0, 0), ...A(...q1), K.v, { width: 2.6, head: 9 });
      vec(ctx, ...A(0, 0), ...A(...q2), K.v, { width: 2.6, head: 9 });
      tx(ctx, 'q_{1}', A(...q1)[0] + 2, A(...q1)[1] + 16, { size: 14.5, color: K.v });
      tx(ctx, 'q_{2}', A(...q2)[0] - 12, A(...q2)[1] + 4, { size: 14.5, color: K.v, align: 'right' });
      tx(ctx, 'T(circle)', ...A(-0.62, -0.98), { size: 13.5, color: K.w, align: 'right' });
      fade(ctx, p.r, () => tx(ctx, 'R(circle)', ...A(0.62, -1.02), { size: 13.5, color: K.s, align: 'left' }));
      fade(ctx, p.g, () => {
        vec(ctx, ...A(0, 0), ...A(0, 1), K.v, { width: 3 });
        vec(ctx, ...A(0, 0), ...A(0.56, -0.52), K.w, { width: 3 });
        tx(ctx, 'v = e_{2}', A(0, 1)[0] + 8, A(0, 1)[1] + 8, { size: 14, color: K.v, align: 'left' });
        tx(ctx, 'Tv', A(0.56, -0.52)[0] + 8, A(0.56, -0.52)[1] + 6, { size: 14, color: K.w, align: 'left' });
      });
      // matrices
      const cx = 404;
      tx(ctx, 'T =', cx, 92, { size: 14, color: K.T });
      matrix(ctx, 352, 102, [['0.32', '0.56'], ['0.56', '-0.52']], { cw: 52, ch: 22, size: 13.5, color: () => K.T });
      tx(ctx, 'I - T^{2} =', cx, 168, { size: 14, color: K.s });
      matrix(ctx, 352, 178, [['0.584', '0.112'], ['0.112', '0.416']], { cw: 52, ch: 22, size: 13.5, color: () => K.s });
      fade(ctx, 0.2 + 0.8 * p.r, () => {
        tx(ctx, 'R = √(I - T^{2}) =', cx, 244, { size: 14, color: K.s });
        matrix(ctx, 352, 254, [['0.76', '0.08'], ['0.08', '0.64']], { cw: 52, ch: 22, size: 13.5, color: () => K.s });
      });
      fade(ctx, p.cm, () => {
        tx(ctx, 'R = p(I - T^{2}),', cx, 324, { size: 14, color: K.p });
        tx(ctx, 'p(x) = (5x + 2.4)/7', cx, 346, { size: 14, color: K.p });
      });
      tx(ctx, 'T: 0.6 on q_{1} = (2, 1)/√5,  -0.8 on q_{2} = (-1, 2)/√5', 248, 392, { size: 13.5, color: K.e });
      fade(ctx, 0.3 + 0.7 * p.g, () => tx(ctx, '⟨(I - T^{2})v, v⟩ = 1 - ||Tv||^{2} = 1 - 0.584 = 0.416 ≥ 0', 248, 414, { size: 13.5, color: K.s }));
      fade(ctx, p.r, () => tx(ctx, 'R: 0.8 on q_{1}, 0.6 on q_{2};  R ≥ 0 and R^{2} = I - T^{2}', 248, 436, { size: 13.5, color: K.s }));
      fade(ctx, p.cm, () => tx(ctx, 'shared eigenvectors q_{1}, q_{2}, so TR = RT', 248, 458, { size: 13.5, color: K.hi }));
      // ---- right: lifting each eigenvalue t of T to t + i√(1 - t^2) on the unit circle
      fade(ctx, 0.55 + 0.45 * p.b, () => {
        panel(ctx, 482, 50, 456, 422, { title: 'eigenvalues: T, then T + iR in C', color: K.e });
        PZ.draw(ctx);
        const Z = (x, y) => [PZ.X(x), PZ.Y(y)];
        circ(ctx, ...Z(0, 0), PZ.k, K.s, { dash: p.u > 0.5 ? [] : [5, 4], width: 1.4 + 1.6 * p.u });
        tx(ctx, 'Re', PZ.x + PZ.w - 2, Z(0, 0)[1] - 11, { size: 13, color: C.GREY_C, align: 'right' });
        tx(ctx, 'Im', Z(0, 0)[0] + 6, PZ.y + 8, { size: 13, color: C.GREY_C, align: 'left' });
        seg(ctx, ...Z(-1, 0), ...Z(1, 0), K.T, { width: 3 });
        tx(ctx, '[-1, 1]', ...Z(-0.3, -0.14), { size: 13, color: K.T });
        const ev = [[0.6, 0.8], [-0.8, 0.6]];
        ev.forEach(([t0, r0], i) => {
          const h = r0 * p.l;
          dot(ctx, ...Z(t0, 0), K.e, 5);
          tx(ctx, i ? 't_{2} = -0.8' : 't_{1} = 0.6', Z(t0, 0)[0], Z(t0, 0)[1] + 18, { size: 13.5, color: K.e });
          if (h > 0.01) {
            seg(ctx, ...Z(t0, 0), ...Z(t0, h), K.s, { width: 2.6 });
            tx(ctx, 'r_{' + (i + 1) + '} = ' + r0, Z(t0, h / 2)[0] + (i ? -8 : 8), Z(t0, h / 2)[1], { size: 13.5, color: K.s, align: i ? 'right' : 'left' });
            dot(ctx, ...Z(t0, h), p.u > 0.5 ? K.hi : K.e, 6);
          }
          fade(ctx, p.py, () => {
            seg(ctx, ...Z(0, 0), ...Z(t0, r0), K.e, { width: 1.6, dash: [5, 4] });
            ra(ctx, ...Z(t0, 0), ...Z(0, 0), ...Z(t0, r0), K.hi, 9);
          });
          fade(ctx, p.u, () => {
            circ(ctx, ...Z(t0, r0), 11, K.hi, { width: 1.8 });
            const lab = i ? '-0.8 + 0.6i' : '0.6 + 0.8i';
            tx(ctx, lab, Z(t0, r0)[0] + (i ? -14 : 14), Z(t0, r0)[1] - 12, { size: 13.5, color: K.hi, align: i ? 'right' : 'left' });
          });
        });
        tx(ctx, '|t_{k}| ≤ 1 since ||Tq_{k}|| ≤ ||q_{k}||', 710, 392, { size: 13.5, color: K.e });
        fade(ctx, p.l, () => tx(ctx, 'R lifts each t_{k} by r_{k} = √(1 - t_{k}^{2})', 710, 414, { size: 13.5, color: K.s }));
        fade(ctx, p.py, () => tx(ctx, '0.6^{2} + 0.8^{2} = (-0.8)^{2} + 0.6^{2} = 1:  T^{2} + R^{2} = I', 710, 436, { size: 13.5, color: K.hi }));
        fade(ctx, p.u, () => tx(ctx, 'T + iR has eigenvalues 0.6 + 0.8i, -0.8 + 0.6i on |z| = 1', 710, 458, { size: 13.5, color: K.hi }));
      });
    }, { b: 0, g: 0, r: 0, l: 0, cm: 0, py: 0, u: 0 });
    const n = F.note(s, 'And for every v ∈ V, ⟨(I − T^{2})v, v⟩ = ⟨v, v⟩ − ⟨T^{2} v, v⟩ = ‖v‖^{2} − ‖Tv‖^{2} ≥ 0.');
    s.step('7D.10(a) Because T = T<sup>∗</sup>, (I − T<sup>2</sup>)<sup>∗</sup> = I<sup>∗</sup> − (T<sup>∗</sup>)<sup>2</sup> = I − T<sup>2</sup>, so I − T<sup>2</sup> is self-adjoint.', t => {
      t.to(L, { g: 1 }, { dur: 1.2 });
      F.say(t, n, 'And for every v ∈ V, ⟨(I − T^{2})v, v⟩ = ⟨v, v⟩ − ⟨T^{2} v, v⟩ = ‖v‖^{2} − ‖Tv‖^{2} ≥ 0.');
    });
    s.step('7D.10(a) By Definition 7.34, I − T<sup>2</sup> is a positive operator (so its unique positive square root √(I − T<sup>2</sup>) exists, 7.39).', t => {
      t.to(L, { r: 1, g: 0, b: 1 }, { dur: 1 });
      t.then(0.1);
      t.to(L, { l: 1 }, { dur: 1.2 });
      F.say(t, n, 'Note R = √(I − T^{2}) is positive, hence self-adjoint, with R^{2} = I − T^{2}.');
    });
    s.step('7D.10(b) Check that T and R = √(I − T<sup>2</sup>) commute: by Exercise 7C.17, R = p(I − T<sup>2</sup>) for some polynomial p.', t => {
      t.to(L, { cm: 1 }, { dur: 1.2 });
      F.say(t, n, 'Since T commutes with I − T^{2}, T commutes with every polynomial in I − T^{2}, so TR = RT.');
    });
    s.step('7D.10(b) Check sum of squares of self-adjoint operators A = T and B = R = √(I − T<sup>2</sup>):', t => {
      t.to(L, { py: 1 }, { dur: 1.2 });
      F.say(t, n, 'A^{2} + B^{2} = T^{2} + (I − T^{2}) = I.');
    });
    s.step('7D.10(b) By Exercise 7D.4 (with A = T and B = √(I − T<sup>2</sup>) over F = C), AB = BA and A<sup>2</sup> + B<sup>2</sup> = I imply that A + iB = T + i √(I − T<sup>2</sup>) is unitary.', t => {
      t.to(L, { u: 1 }, { dur: 1.2 });
      F.say(t, n, '');
    });
    s.done();
  })();
})();
