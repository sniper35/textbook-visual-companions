/* Axler, Linear Algebra Done Right 4e, ch05b - animated scenes (drawn with assets/fig.js). */
(function () {
  'use strict';
  const { Scene, C } = Companion;
  const F = AxFig, { vec, seg, dot, tx, panel, plane, bow, slots, matrix, fade, clamp } = F;
  // Colour key of the book: vector blue, image teal, map gold, scalar green, subspace purple,
  // eigenvalue pink, polynomial orange, failure red, highlight yellow.
  const K = { v: C.BLUE, w: C.TEAL, T: C.GOLD, s: C.GREEN, U: C.PURPLE_A, e: C.PINK, p: C.ORANGE, bad: C.RED, hi: C.YELLOW };
  const T_HAT = 'T^', S_HAT = 'S^';

  // Every scene animates one prop st = 0, 1, 2, ... (the step index).
  const on = (p, i) => clamp(p.st - i + 1);              // fades in during step i, then stays
  const only = (p, i) => clamp(1 - Math.abs(p.st - i));  // visible during step i only

  // A full line through point q with direction d, clipped to the plane's box.
  function line(ctx, P, q, d, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    seg(ctx, P.X(q[0] - 30 * d[0]), P.Y(q[1] - 30 * d[1]), P.X(q[0] + 30 * d[0]), P.Y(q[1] + 30 * d[1]), color, o);
    ctx.restore();
  }
  // Screen point of data point b, or of where the segment a -> b leaves the plane's box.
  function clipPt(P, a, b, m = 8) {
    const ax = P.X(a[0]), ay = P.Y(a[1]), bx = P.X(b[0]), by = P.Y(b[1]);
    let t = 1;
    const x0 = P.x + m, x1 = P.x + P.w - m, y0 = P.y + m, y1 = P.y + P.h - m;
    if (bx > x1) t = Math.min(t, (x1 - ax) / (bx - ax));
    if (bx < x0) t = Math.min(t, (x0 - ax) / (bx - ax));
    if (by > y1) t = Math.min(t, (y1 - ay) / (by - ay));
    if (by < y0) t = Math.min(t, (y0 - ay) / (by - ay));
    return [ax + (bx - ax) * t, ay + (by - ay) * t];
  }
  function cross(ctx, x, y, r, color) {
    seg(ctx, x - r, y - r, x + r, y + r, color, { width: 3 });
    seg(ctx, x - r, y + r, x + r, y - r, color, { width: 3 });
  }
  // Vector from the origin of P to data point b.
  function pv(ctx, P, b, color, o = {}) { vec(ctx, P.X(0), P.Y(0), P.X(b[0]), P.Y(b[1]), color, o); }
  // A wide translucent pink band under an image vector: "this image stays on the line".
  function band(ctx, x1, y1, x2, y2, color = K.e) {
    fade(ctx, 0.35, () => seg(ctx, x1, y1, x2, y2, color, { width: 9 }));
  }
  // Lines of text centred at x from y, each [text, color, opts].
  function rows(ctx, list, x, y, o = {}) {
    const dy = o.dy ?? 27;
    list.forEach((r, i) => {
      if (!r) return;
      const [s, col, oo] = r;
      tx(ctx, s, x, y + i * dy, Object.assign({ size: o.size ?? 14.5, color: col || C.GREY_A, align: o.align || 'center' }, o.sans ? { font: 'sans' } : {}, oo || {}));
    });
  }
  const sans = { font: 'sans' };
  function head(ctx, s, x, y, color) { tx(ctx, s, x, y, { size: 14.5, font: 'sans', bold: true, color }); }
  // A closed disk |z - c| <= r in plane P (equal scale).
  function disk(ctx, P, cx, cy, r, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.arc(P.X(cx), P.Y(cy), r * P.k, 0, 2 * Math.PI);
    if (o.fill !== false) { ctx.globalAlpha *= o.fillAlpha ?? 0.1; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha /= o.fillAlpha ?? 0.1; }
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2; ctx.setLineDash(o.dash || []); ctx.stroke();
    ctx.restore();
  }
  // Graph of f on [a, b] in plane P, clipped to its box.
  function curve(ctx, P, f, a, b, color, o = {}) {
    ctx.save();
    ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    ctx.strokeStyle = color; ctx.lineWidth = o.width ?? 2.4; ctx.setLineDash(o.dash || []);
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) { const x = a + (b - a) * i / 200; if (i) ctx.lineTo(P.X(x), P.Y(f(x))); else ctx.moveTo(P.X(x), P.Y(f(x))); }
    ctx.stroke();
    ctx.restore();
  }
  // One step: move st to i, run extra(t), then set the narration.
  function go(t, L, n, i, ro, extra) {
    if (i > 0) t.to(L, { st: i }, { dur: 1 });
    if (extra) extra(t);
    F.say(t, n, ro);
  }

  // ---------------------------------------------------------------- Scene 1: 5.35-5.42
  (function () {
    const id = 's-upper-triangular-flags-spectrum-535-542';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5C (5.35-5.42): upper-triangular M(T), invariant flags, and the eigenvalues on the diagonal');
    const P = plane({ x: 500, y: 86, w: 410, h: 296, xr: [-1.3, 4.3], yr: [-0.9, 3.7], ticks: { x: [1, 2, 3], y: [1, 2, 3] } });
    const I4 = [0, 1, 2, 3];
    const MT = I4.map(r => I4.map(c => r > c ? '0' : r === c ? `λ_{${r + 1}}` : '*'));
    const MK = I4.map(r => I4.map(c => r > c ? '0' : r === c ? (r === 2 ? '0' : `λ_{${r + 1}} - λ_{3}`) : '*'));
    const mx = 140, my = 116, cw = 66, ch = 42;
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the n = 4 picture
      panel(ctx, 30, 52, 430, 420, { color: K.T });
      head(ctx, only(p, 3) > 0.5 ? 'M(T - λ_{3}I) in the same basis v_{1}, ..., v_{4}' : 'M(T) with respect to one basis v_{1}, ..., v_{4}', 245, 72, K.T);
      I4.forEach(k => {
        tx(ctx, `col ${k + 1}`, mx + k * cw + cw / 2, my - 14, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, `v_{${k + 1}}`, mx - 12, my + k * ch + ch / 2, { size: 14.5, color: K.v, align: 'right' });
      });
      const wK = only(p, 3);
      fade(ctx, 1 - wK, () => matrix(ctx, mx, my, MT, { cw, ch, size: 15.5, color: (r, c) => r > c ? K.bad : r === c ? K.e : C.GREY_A, bg: (r, c) => r > c ? K.bad : null }));
      fade(ctx, wK, () => {
        matrix(ctx, mx, my, MK, { cw, ch, size: 13.5, color: (r, c) => r > c ? C.GREY_C : (r === 2 && c === 2) ? K.hi : r === c ? K.e : C.GREY_A, bg: (r, c) => (r === 2 && c === 2) ? K.hi : null });
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
        ctx.strokeRect(mx + 3, my + 3, 3 * cw - 6, 2 * ch - 6); ctx.restore();
      });
      // the flag span(v_1) in span(v_1, v_2) in ...: nested purple brackets, one per prefix
      const col = p.sw > 0 && p.sw < 4.99 ? Math.min(3, Math.floor(p.sw)) : -1;
      fade(ctx, 0.3 + 0.7 * on(p, 1), () => I4.forEach(k => {
        const x = mx + 4 * cw + 12 + 9 * k, hl = only(p, 1) > 0.5 && col === k;
        seg(ctx, x, my + 5, x, my + (k + 1) * ch - 5, hl ? K.hi : K.U, { width: hl ? 3.4 : 2.4 });
        seg(ctx, x - 4, my + (k + 1) * ch - 5, x, my + (k + 1) * ch - 5, hl ? K.hi : K.U, { width: 2 });
      }));
      fade(ctx, only(p, 1) * (col >= 0 ? 1 : 0), () => {
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2.6;
        ctx.strokeRect(mx + col * cw + 3, my + 3, cw - 6, (col + 1) * ch - 6); ctx.restore();
      });
      const yl = 338, cx = 245;
      fade(ctx, only(p, 0), () => rows(ctx, [
        ['upper-triangular: A_{j,k} = 0 whenever j > k', C.GREY_A],
        ['n(n - 1)/2 = 6 of the n^{2} = 16 entries are 0 (red)', K.bad],
        ['one basis v_{1}, ..., v_{n} for input and output', C.GREY_B, sans]], cx, yl, { dy: 30 }));
      fade(ctx, only(p, 1), () => rows(ctx, [
        ['column k is 0 below row k, so', C.GREY_A, sans],
        ['Tv_{k} ∈ span(v_{1}, ..., v_{k}) for each k', K.U],
        ['span(v_{1}) ⊂ span(v_{1}, v_{2}) ⊂ ... ⊂ V, each T-invariant', K.U]], cx, yl, { dy: 30 }));
      fade(ctx, only(p, 2), () => rows(ctx, [
        ['(T - λ_{k}I)v_{k} ∈ span(v_{1}, ..., v_{k-1})', K.T],
        ['so (T - λ_{1}I) ··· (T - λ_{k}I) kills span(v_{1}, ..., v_{k})', K.T],
        ['k = n:  (T - λ_{1}I) ··· (T - λ_{n}I) = 0', K.hi]], cx, yl, { dy: 30 }));
      fade(ctx, only(p, 3), () => rows(ctx, [
        ['the (3, 3) entry of M(T - λ_{3}I) is 0, so', K.hi],
        ['span(v_{1}, v_{2}, v_{3}) → span(v_{1}, v_{2}): dim 3 → dim 2', K.T],
        ['not injective (3.22): λ_{3} is an eigenvalue', K.e]], cx, yl, { dy: 30 }));
      fade(ctx, only(p, 4), () => rows(ctx, [
        ['q(z) = (z - λ_{1}) ··· (z - λ_{n}) has q(T) = 0', K.p],
        ['minpoly(T) divides q (5.29)', K.p],
        ['so eig(T) = {λ_{1}, ..., λ_{n}} exactly', K.e]], cx, yl, { dy: 30 }));

      // ---- right: T(x, y) = (2x + y, 3y), v_1 = e_1, v_2 = e_2
      panel(ctx, 480, 52, 450, 420, { title: 'Example on R^{2}: T(x, y) = (2x + y, 3y)', color: K.w });
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      line(ctx, P, [0, 0], [1, 0], K.U, { width: 3 });
      tx(ctx, on(p, 4) > 0.5 ? 'E(2, T) = span(v_{1})' : 'span(v_{1})', P.X(4.25), P.Y(0) + 30, { size: 14, color: on(p, 4) > 0.5 ? K.e : K.U, align: 'right' });
      // span(v_2) is not invariant
      fade(ctx, only(p, 1), () => {
        line(ctx, P, [0, 0], [0, 1], K.U, { width: 1.6, dash: [6, 5] });
        tx(ctx, 'span(v_{2})', P.X(0) - 8, P.Y(3.45), { size: 14, color: K.U, align: 'right' });
      });
      // Tv_1 = 2v_1 stays on span(v_1)
      band(ctx, ...O, P.X(2), P.Y(0));
      pv(ctx, P, [2, 0], K.e, { width: 3 });
      tx(ctx, 'Tv_{1} = 2v_{1}', P.X(2.05), P.Y(0) - 16, { size: 14.5, color: K.e });
      // Tv_2 = (1, 3)
      fade(ctx, (1 - 0.7 * on(p, 2)) * (1 - on(p, 3)), () => {
        pv(ctx, P, [1, 3], K.w);
        tx(ctx, 'Tv_{2} = v_{1} + 3v_{2} = (1, 3)', P.X(1) + 10, P.Y(3) - 4, { size: 14.5, color: K.w, align: 'left' });
      });
      pv(ctx, P, [1, 0], K.v, { width: 3 });
      pv(ctx, P, [0, 1], K.v, { width: 3 });
      tx(ctx, 'v_{1}', P.X(0.5), P.Y(0) - 14, { size: 15, color: K.v });
      tx(ctx, 'v_{2}', P.X(0) + 9, P.Y(1.1), { size: 15, color: K.v, align: 'left' });
      // (T - 3I)v_2 = v_1 and (T - 2I)v_1 = 0
      fade(ctx, only(p, 2), () => {
        const u1 = clamp((p.st - 1) * 2), u2 = clamp((p.st - 1.5) * 2);
        bow(ctx, P.X(0) + 6, P.Y(1) + 2, P.X(1) + 2, P.Y(0) - 8, K.T, { bend: -34, u: u1, width: 2.4 });
        fade(ctx, u1, () => tx(ctx, 'T - 3I', P.X(0.9), P.Y(0.85), { size: 14.5, color: K.T, align: 'left' }));
        bow(ctx, P.X(1) - 4, P.Y(0) + 8, P.X(0) + 6, P.Y(0) + 6, K.T, { bend: -22, u: u2, width: 2.4 });
        fade(ctx, u2, () => {
          tx(ctx, 'T - 2I', P.X(0.5), P.Y(-0.65), { size: 14.5, color: K.T });
          dot(ctx, ...O, K.hi, 6);
        });
      });
      // lambda_2 = 3: the kernel of T - 3I is span((1, 1))
      fade(ctx, on(p, 3), () => {
        line(ctx, P, [0, 0], [1, 1], K.U, { width: 2.2 });
        band(ctx, ...O, P.X(3), P.Y(3));
        pv(ctx, P, [3, 3], K.e, { width: 3, u: on(p, 3) });
        pv(ctx, P, [1, 1], K.e, { width: 3 });
        tx(ctx, 'u = (1, 1)', P.X(1) + 10, P.Y(1) + 8, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'Tu = (3, 3) = 3u', P.X(3) - 10, P.Y(3) - 12, { size: 14.5, color: K.e, align: 'right' });
        tx(ctx, on(p, 4) > 0.5 ? 'E(3, T)' : 'null(T - 3I)', P.X(3.55), P.Y(3.55) + 16, { size: 14, color: on(p, 4) > 0.5 ? K.e : K.U, align: 'left' });
      });
      // bottom strip
      fade(ctx, 1 - only(p, 4), () => {
        tx(ctx, 'M(T) =', 552, 429, { size: 15, color: C.GREY_A, align: 'right' });
        matrix(ctx, 560, 402, [['2', '1'], ['0', '3']], { cw: 34, ch: 27, size: 15, color: (r, c) => r === c ? K.e : r > c ? K.bad : C.GREY_A, bg: (r, c) => r > c ? K.bad : null });
      });
      const rx = 772;
      fade(ctx, only(p, 0), () => rows(ctx, [['Tv_{1} = 2v_{1}', K.e], ['Tv_{2} = v_{1} + 3v_{2}', K.w]], rx, 415, { dy: 28 }));
      fade(ctx, only(p, 1), () => rows(ctx, [['v_{1} is an eigenvector', K.e, sans], ['Tv_{2} leaves span(v_{2})', K.w, sans]], rx, 415, { dy: 28 }));
      fade(ctx, only(p, 2), () => rows(ctx, [['(T - 3I)v_{2} = v_{1}', K.T], ['(T - 2I)v_{1} = 0', K.T]], rx, 415, { dy: 28 }));
      fade(ctx, only(p, 3), () => rows(ctx, [['(T - 3I)(1, 1) = 0', K.T], ['λ_{2} = 3 is an eigenvalue', K.e]], rx, 415, { dy: 28 }));
      fade(ctx, only(p, 4), () => rows(ctx, [
        ['eig(T) = {2, 3}, the diagonal of M(T)', K.e],
        ['Caution: B = [[2, 1], [2, 3]] row reduces to [[2, 1], [0, 2]],', K.bad, { size: 13.5 }],
        ['yet eig(B) = {1, 4}: elimination changes eigenvalues', K.bad, { size: 13.5 }]], 705, 404, { dy: 25 }));
    }, { st: 0, sw: 0 });
    const n = F.note(s, 'Almost half of all n^{2} entries (specifically the n(n-1)/2 entries below the diagonal) equal 0.');
    s.step('5.35-5.38: The matrix M(T) of an operator uses one basis v<sub>1</sub>, …, v<sub>n</sub> for both input and output; upper-triangular means A<sub>j,k</sub> = 0 whenever j &gt; k.', t => go(t, L, n, 0, 'Almost half of all n^2 entries (specifically the n(n-1)/2 entries below the diagonal) equal 0.'));
    s.step('5.39 Equivalence: A<sub>j,k</sub> = 0 for j &gt; k ⇔ Tv<sub>k</sub> in span(v<sub>1</sub>, …, v<sub>k</sub>) for each k ⇔ every prefix span(v<sub>1</sub>, …, v<sub>k</sub>) is invariant under T.', t => go(t, L, n, 1, 'Notice v_1 is an eigenvector (Tv_1 = lambda_1 v_1), while v_2, ..., v_n need not be eigenvectors.', t => t.to(L, { sw: 4.999 }, { dur: 2.8, delay: 0.6 })));
    s.step('5.40 Inductive annihilation: (T − λ<sub>1</sub> I) kills span(v<sub>1</sub>); (T − λ<sub>2</sub> I) maps v<sub>2</sub> into span(v<sub>1</sub>), so (T − λ<sub>1</sub> I)(T − λ<sub>2</sub> I) kills span(v<sub>1</sub>, v<sub>2</sub>).', t => go(t, L, n, 2, 'Continuing for k = 1, ..., n kills every basis vector v_k, so (T - lambda_1 I)...(T - lambda_n I) = 0.'));
    s.step('5.41 Every diagonal entry λ<sub>k</sub> is an eigenvalue: (T − λ<sub>k</sub> I) maps span(v<sub>1</sub>, …, v<sub>k</sub>) into span(v<sub>1</sub>, …, v<sub>k−1</sub>).', t => go(t, L, n, 3, 'By 3.22 (dim domain > dim codomain), T - lambda_k I restricted to span(v_1, ..., v_k) is not injective.'));
    s.step('5.41 No other eigenvalues: q(T) = prod(T − λ<sub>k</sub> I) = 0, so minpoly(T) divides q (5.29); every eigenvalue is a zero of minpoly(T), hence one of the λ<sub>k</sub>.', t => go(t, L, n, 4, 'Caution (p. 160): a row echelon form from Gaussian elimination does not preserve eigenvalues.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 2: 5.43-5.47
  (function () {
    const id = 's-upper-triangular-minpoly-criterion-543-547';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5C (5.43-5.47): an upper-triangular basis exists exactly when minpoly(T) splits');
    const Q = plane({ x: 50, y: 92, w: 390, h: 260, xr: [-2.6, 2.6], yr: [-1.8, 1.9] });
    const Z = plane({ x: 500, y: 96, w: 410, h: 236, xr: [-1.6, 4.2], yr: [-1.7, 1.7], ticks: { x: [1, 2] }, xlab: 'Re', ylab: 'Im' });
    const I3 = [0, 1, 2], I4 = [0, 1, 2, 3], I5 = [0, 1, 2, 3, 4];
    const MA = I3.map(r => I3.map(c => r > c ? '0' : r === c ? `α_{${r + 1}}` : '*'));
    const MB = I5.map(r => I5.map(c => {
      if (c < 3) return r < 3 ? (r > c ? '0' : r === c ? `μ_{${r + 1}}` : '*') : '0';
      return r < 3 ? '*' : r === c ? 'λ_{m}' : '0';
    }));
    const labB = ['u_{1}', 'u_{2}', 'u_{3}', 'v_{1}', 'v_{2}'];
    const DR = ['?', '?', '?', '?'], DC = ['i', '-i', '3', '3'];
    const M4 = D => I4.map(r => I4.map(c => r > c ? '0' : r === c ? D[r] : '*'));
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 430, 420, { color: K.p });
      // view 0: (=>)
      fade(ctx, only(p, 0), () => {
        head(ctx, '(=>) upper-triangular M(T) gives linear factors', 245, 72, K.p);
        matrix(ctx, 155, 100, MA, { cw: 60, ch: 40, size: 16, color: (r, c) => r > c ? K.bad : r === c ? K.e : C.GREY_A });
        tx(ctx, 'M(T) =', 145, 160, { size: 15, align: 'right' });
        vec(ctx, 245, 228, 245, 250, K.T, { width: 2.2, head: 8 });
        tx(ctx, '(T - α_{1}I)(T - α_{2}I)(T - α_{3}I) = 0   (5.40)', 245, 268, { size: 15, color: K.T });
        vec(ctx, 245, 286, 245, 308, K.p, { width: 2.2, head: 8 });
        tx(ctx, 'minpoly(T) divides (z - α_{1})(z - α_{2})(z - α_{3})', 245, 326, { size: 15, color: K.p });
        vec(ctx, 245, 344, 245, 366, K.p, { width: 2.2, head: 8 });
        tx(ctx, 'minpoly(T) = (z - λ_{1}) ··· (z - λ_{m})', 245, 384, { size: 15.5, color: K.p });
        tx(ctx, 'λ_{1}, ..., λ_{m}: the distinct values among the α_{k}', 245, 420, { size: 13.5, font: 'sans', color: C.GREY_B });
      });
      // view 1: m = 1, T = lambda_1 I with lambda_1 = 1.5
      fade(ctx, only(p, 1), () => {
        head(ctx, 'Base case m = 1: minpoly(T) = z - λ_{1}, so T = λ_{1}I', 245, 72, K.p);
        Q.draw(ctx);
        [[1, 0.6], [-0.9, 0.8], [0.4, -1.0], [-1.1, -0.5]].forEach(v => {
          line(ctx, Q, [0, 0], v, K.U, { width: 1.2, dash: [5, 5] });
          band(ctx, Q.X(0), Q.Y(0), Q.X(1.5 * v[0]), Q.Y(1.5 * v[1]));
          pv(ctx, Q, [1.5 * v[0], 1.5 * v[1]], K.e, { width: 2.6, u: clamp(p.st * 1.3 - 0.3) });
          pv(ctx, Q, v, K.v, { width: 2.6 });
        });
        tx(ctx, 'v', Q.X(0.8) + 2, Q.Y(0.48) + 14, { size: 15, color: K.v, align: 'left' });
        tx(ctx, 'Tv = 1.5v', Q.X(1.5) + 8, Q.Y(0.9) + 14, { size: 15, color: K.e, align: 'left' });
        rows(ctx, [['every nonzero v is an eigenvector (λ_{1} = 1.5 shown)', K.e, sans], ['M(T) = λ_{1}I is diagonal in every basis', K.s]], 245, 386, { dy: 30 });
      });
      // view 2: the inductive step, M = 3, N = 2
      fade(ctx, only(p, 2), () => {
        head(ctx, 'Inductive step: U = range(T - λ_{m}I), basis u_{k} of U, then v_{k}', 245, 72, K.p);
        const x0 = 150, y0 = 112, cw2 = 54, ch2 = 34;
        labB.forEach((l, k) => {
          tx(ctx, l, x0 + k * cw2 + cw2 / 2, y0 - 12, { size: 14.5, color: k < 3 ? K.U : K.v });
          tx(ctx, l, x0 - 10, y0 + k * ch2 + ch2 / 2, { size: 14.5, color: k < 3 ? K.U : K.v, align: 'right' });
        });
        matrix(ctx, x0, y0, MB, { cw: cw2, ch: ch2, size: 15,
          color: (r, c) => (r > c || (r >= 3 && c >= 3 && r !== c)) ? C.GREY_C : r === c ? K.e : c >= 3 ? K.T : C.GREY_A,
          bg: (r, c) => r < 3 && c < 3 ? K.U : c >= 3 && r < 3 ? K.T : null });
        rows(ctx, [
          ['purple: M(T|_{U}) is upper-triangular by induction', K.U, sans],
          ['Tv_{k} = (T - λ_{m}I)v_{k} + λ_{m}v_{k}', K.T],
          ['gold entries: (T - λ_{m}I)v_{k} ∈ U;  pink: λ_{m}v_{k}', C.GREY_A, sans],
          ['every column is 0 below the diagonal', K.hi, sans]], 245, 322, { dy: 30, size: 14 });
      });
      // views 3-4: Ex 5.43 on F^4
      fade(ctx, clamp(on(p, 3)), () => {
        head(ctx, 'Ex 5.43: an upper-triangular M(T) on F^{4}?', 245, 72, K.p);
        fade(ctx, 1 - on(p, 4), () => matrix(ctx, 129, 100, M4(DR), { cw: 58, ch: 38, size: 16, color: (r, c) => r === c ? K.bad : r > c ? C.GREY_C : C.GREY_A }));
        fade(ctx, on(p, 4), () => matrix(ctx, 129, 100, M4(DC), { cw: 58, ch: 38, size: 16, color: (r, c) => r === c ? K.e : r > c ? C.GREY_C : C.GREY_A }));
        fade(ctx, 1 - on(p, 4), () => rows(ctx, [
          ['over R: the diagonal would hold real eigenvalues', C.GREY_A, sans],
          ['and minpoly(T) would split into real linear', C.GREY_A, sans],
          ['factors (5.44), but z^{2} + 1 has no real zero', K.bad, sans],
          ['so no basis of R^{4} works', K.bad, sans]], 245, 300, { dy: 30 }));
        fade(ctx, on(p, 4), () => rows(ctx, [
          ['over C: diagonal i, -i, 3, 3 in a suitable basis', K.e, sans],
          ['FTA (4.13): every minpoly(T) splits over C', K.p, sans],
          ['so every operator on a complex V', K.s, sans],
          ['is upper-triangular in some basis (5.47)', K.s, sans]], 245, 300, { dy: 30 }));
      });

      // ---- right: zeros of minpoly(T) for Ex 5.43
      fade(ctx, 0.55 + 0.45 * on(p, 3), () => {
        panel(ctx, 480, 52, 450, 420, { title: 'Zeros of minpoly(T) = (z^{2} + 1)(z - 3)^{2}', color: K.p });
        Z.draw(ctx);
        fade(ctx, on(p, 3), () => {
          seg(ctx, Z.x, Z.Y(0), Z.x + Z.w, Z.Y(0), K.s, { width: 5 });
          tx(ctx, 'R', Z.X(-1.45), Z.Y(0) - 14, { size: 15, color: K.s });
        });
        dot(ctx, Z.X(3), Z.Y(0), K.e, 7);
        dot(ctx, Z.X(3), Z.Y(0), K.e, 12, { hollow: true });
        tx(ctx, 'z = 3 (double)', Z.X(3), Z.Y(0) - 26, { size: 14.5, color: K.e });
        const red = only(p, 3);
        [1, -1].forEach(sg => {
          fade(ctx, 1 - red, () => dot(ctx, Z.X(0), Z.Y(sg), K.e, 7));
          fade(ctx, red, () => { dot(ctx, Z.X(0), Z.Y(sg), K.bad, 8, { hollow: true }); cross(ctx, Z.X(0), Z.Y(sg), 5, K.bad); });
        });
        tx(ctx, 'i', Z.X(0) + 14, Z.Y(1), { size: 15, color: red > 0.5 ? K.bad : K.e, align: 'left' });
        tx(ctx, '-i', Z.X(0) + 14, Z.Y(-1), { size: 15, color: red > 0.5 ? K.bad : K.e, align: 'left' });
        fade(ctx, 1 - on(p, 3), () => rows(ctx, [
          ['9 - 6z + 10z^{2} - 6z^{3} + z^{4}', K.p],
          ['= (z^{2} + 1)(z - 3)^{2}', K.p],
          ['5.44 asks: does it split into linear factors?', C.GREY_B, sans]], 705, 372, { dy: 30 }));
        fade(ctx, only(p, 3), () => rows(ctx, [
          ['over R: z^{2} + 1 has no zero on the green line', K.bad, sans],
          ['5.44 fails: no upper-triangular basis', K.bad, sans],
          ['T is the operator of Ex 5.43 on R^{4}', C.GREY_B, sans]], 705, 372, { dy: 30 }));
        fade(ctx, on(p, 4), () => rows(ctx, [
          ['over C: z^{2} + 1 = (z - i)(z + i)', K.e],
          ['minpoly(T) = (z - i)(z + i)(z - 3)^{2}', K.p],
          ['all four linear factors: 5.44 applies', K.s, sans]], 705, 372, { dy: 30 }));
      });
    }, { st: 0 });
    const n = F.note(s, 'By 5.29, minpoly(T) divides prod(z − α_{k}), so minpoly(T) is a product of linear factors z − λ_{j}.');
    s.step('5.44 Forward (⇒): if M(T) is upper-triangular with diagonal α<sub>1</sub>, …, α<sub>n</sub>, then prod(T − α<sub>k</sub> I) = 0 by 5.40.', t => go(t, L, n, 0, 'By 5.29, minpoly(T) divides prod(z - alpha_k), so minpoly(T) is a product of linear factors z - lambda_j.'));
    s.step('5.44 Converse (⇐) by induction on m: m = 1 gives T = λ<sub>1</sub> I, which is upper-triangular (indeed diagonal) in every basis.', t => go(t, L, n, 1, 'For m > 1, set U = range(T - lambda_m I) (T-invariant by 5.18); on U, (T - lambda_1 I)...(T - lambda_{m-1} I) = 0.'));
    s.step('5.45-5.46 By induction, pick a basis u<sub>1</sub>, …, u<sub>M</sub> of U giving T|<sub>U</sub> an upper-triangular matrix, and extend it to a basis u<sub>1</sub>, …, u<sub>M</sub>, v<sub>1</sub>, …, v<sub>N</sub> of V.', t => go(t, L, n, 2, 'For each v_k: Tv_k = (T - lambda_m I)v_k + lambda_m v_k lies in U + span(v_k), so M(T) is upper-triangular.'));
    s.step('5.43 Field contrast on F<sup>4</sup>: minpoly(T) = 9 − 6z + 10z<sup>2</sup> − 6z<sup>3</sup> + z<sup>4</sup> = (z<sup>2</sup> + 1)(z − 3)<sup>2</sup>', t => go(t, L, n, 3, 'Over R, the factor z^2 + 1 blocks 5.44 (no upper-triangular basis); over C, z^2 + 1 = (z - i)(z + i) splits.'));
    s.step("5.47 Universal Complex Theorem (Schur's precursor; Chapter 7 upgrades the basis to an orthonormal one): over C, every operator on V has an upper-triangular matrix with respect to some basis.", t => go(t, L, n, 4, 'Over F = C, FTA 4.13 splits every minpoly(T) into linear factors, so 5.44 gives every T an upper-triangular basis.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 3: 5.48-5.59
  (function () {
    const id = 's-eigenspace-direct-sum-diag-548-559';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5D (5.48-5.59): eigenspaces, their direct sum, and when T is diagonalizable');
    const P = plane({ x: 44, y: 84, w: 402, h: 380, xr: [-2.2, 9.4], yr: [-4.6, 8.6], ticks: { x: [2, 4, 6, 8] } });
    const v1 = [1, 4], v2 = [7, 5];
    const L = F.layer(s, (ctx, p) => {
      const aL = 1 - on(p, 3);
      // ---- left: Ex 5.51 in the plane
      fade(ctx, aL, () => {
        panel(ctx, 30, 52, 430, 420, { title: 'Ex 5.51: T(x, y) = (41x + 7y, -20x + 74y)', color: K.e });
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        line(ctx, P, [0, 0], v1, K.U, { width: 2.4 });
        line(ctx, P, [0, 0], v2, K.U, { width: 2.4 });
        tx(ctx, 'E(69, T)', P.X(2.2) + 6, P.Y(8.2), { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'E(46, T)', P.X(9.2), P.Y(4.3), { size: 14.5, color: K.U, align: 'right' });
        // images run off the picture along their own lines
        const t1 = clipPt(P, [0, 0], [69, 276]), t2 = clipPt(P, [0, 0], [322, 230]);
        band(ctx, ...O, ...t1); band(ctx, ...O, ...t2);
        vec(ctx, ...O, ...t1, K.e, { width: 2.6, dash: [7, 5] });
        vec(ctx, ...O, ...t2, K.e, { width: 2.6, dash: [7, 5] });
        tx(ctx, 'T(1, 4) = 69(1, 4)', P.X(-2.0), P.Y(7.2), { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'T(7, 5) = 46(7, 5)', t2[0] - 4, t2[1] - 26, { size: 14, color: K.e, align: 'right' });
        pv(ctx, P, v1, K.e, { width: 3.2 });
        pv(ctx, P, v2, K.e, { width: 3.2 });
        tx(ctx, '(1, 4)', P.X(1) + 10, P.Y(4) + 6, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, '(7, 5)', P.X(7) - 8, P.Y(5) - 16, { size: 14.5, color: K.e, align: 'right' });
        // a non-eigenvector leaves its line
        fade(ctx, only(p, 0), () => {
          const t3 = clipPt(P, [0, 0], [41, -20]);
          vec(ctx, ...O, ...t3, C.GREY_B, { width: 1.8, dash: [4, 4], head: 8 });
          pv(ctx, P, [1, 0], C.GREY_A, { width: 2.4 });
          tx(ctx, 'T(1, 0) = (41, -20)', P.X(0.3), P.Y(-2.35), { size: 13.5, color: C.GREY_B, align: 'left' });
          tx(ctx, 'leaves its line', P.X(0.3), P.Y(-3.05), { size: 13.5, font: 'sans', color: C.GREY_B, align: 'left' });
        });
        // 5.54: v_2 = -v_1 is not on E(46, T)
        fade(ctx, only(p, 1), () => {
          pv(ctx, P, [-1, -4], K.bad, { width: 2.4, dash: [6, 4] });
          cross(ctx, P.X(-1), P.Y(-4), 6, K.bad);
          tx(ctx, '-(1, 4) ∉ E(46, T)', P.X(-1) + 20, P.Y(-3.75), { size: 14.5, color: K.bad, align: 'left' });
          dot(ctx, ...O, K.hi, 6);
          tx(ctx, 'only common point: 0', P.X(0.6), P.Y(-1.2), { size: 14, font: 'sans', color: K.hi, align: 'left' });
        });
        // 5.55: the two eigenvectors span R^2
        fade(ctx, only(p, 2), () => {
          seg(ctx, P.X(0.5), P.Y(2), P.X(4), P.Y(4.5), C.GREY_B, { width: 1.4, dash: [4, 4] });
          seg(ctx, P.X(3.5), P.Y(2.5), P.X(4), P.Y(4.5), C.GREY_B, { width: 1.4, dash: [4, 4] });
          pv(ctx, P, [4, 4.5], K.v, { width: 2.6 });
          tx(ctx, '(4, 4.5)', P.X(4) + 8, P.Y(4.5) - 12, { size: 14, color: K.v, align: 'left' });
        });
      });
      // ---- right: views 0-2
      fade(ctx, aL, () => {
        panel(ctx, 480, 52, 450, 420, { color: K.U });
        fade(ctx, only(p, 0), () => {
          head(ctx, 'E(λ, T) = null(T - λI)', 705, 72, K.U);
          tx(ctx, 'M(T) =', 600, 128, { size: 15, align: 'right' });
          matrix(ctx, 608, 100, [['41', '7'], ['-20', '74']], { cw: 44, ch: 28, size: 15 });
          vec(ctx, 708, 128, 748, 128, K.T, { width: 2, head: 8 });
          matrix(ctx, 760, 100, [['69', '0'], ['0', '46']], { cw: 44, ch: 28, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
          tx(ctx, 'basis (1, 4), (7, 5)', 804, 176, { size: 13.5, font: 'sans', color: K.e });
          rows(ctx, [
            ['T(1, 4) = (69, 276) = 69(1, 4)', K.e],
            ['T(7, 5) = (322, 230) = 46(7, 5)', K.e],
            ['E(69, T) = span((1, 4)),  E(46, T) = span((7, 5))', K.U],
            ['every other λ has E(λ, T) = {0}: not an eigenvalue', C.GREY_B, sans]], 705, 230, { dy: 34 });
        });
        fade(ctx, only(p, 1), () => {
          head(ctx, '5.54: the sum of eigenspaces is direct', 705, 72, K.U);
          rows(ctx, [
            ['v_{1} + ... + v_{m} = 0,   v_{k} ∈ E(λ_{k}, T)', C.WHITE],
            ['the nonzero v_{k} would be eigenvectors', C.GREY_A, sans],
            ['for distinct eigenvalues, hence independent (5.11)', C.GREY_A, sans],
            ['so a sum of them cannot be 0 unless all v_{k} = 0', K.hi, sans],
            ['here: E(69, T) ∩ E(46, T) = {0}', K.U]], 705, 130, { dy: 40 });
        });
        fade(ctx, only(p, 2), () => {
          head(ctx, '5.55: concatenate bases of the eigenspaces', 705, 72, K.U);
          tx(ctx, 'basis of E(69, T)', 600, 116, { size: 13.5, font: 'sans', color: C.GREY_B });
          slots(ctx, 560, 130, ['(1, 4)'], { cw: 80, color: K.e });
          tx(ctx, 'basis of E(46, T)', 810, 116, { size: 13.5, font: 'sans', color: C.GREY_B });
          slots(ctx, 770, 130, ['(7, 5)'], { cw: 80, color: K.e });
          vec(ctx, 705, 180, 705, 206, K.T, { width: 2, head: 8 });
          slots(ctx, 619, 214, ['(1, 4)', '(7, 5)'], { cw: 80, color: K.e });
          tx(ctx, 'always linearly independent', 705, 276, { size: 14, font: 'sans', color: C.GREY_A });
          // dimension count
          const bx = 590, by = 304, u = 70;
          [0, 1].forEach(k => { ctx.save(); ctx.globalAlpha *= 0.5; ctx.fillStyle = K.s; ctx.fillRect(bx + k * u + 2, by, u - 4, 22); ctx.restore(); });
          ctx.save(); ctx.strokeStyle = C.GREY_B; ctx.lineWidth = 1.5; ctx.strokeRect(bx, by - 4, 2 * u, 30); ctx.restore();
          tx(ctx, '1 + 1 = 2 = dim R^{2}', bx + 2 * u + 16, by + 11, { size: 15, color: K.s, align: 'left' });
          rows(ctx, [
            ['total length = dim V  <=>  eigenbasis of V', K.s],
            ['(4, 4.5) = ½(1, 4) + ½(7, 5), for example', K.v],
            ['M(T) = diag(69, 46),  V = E(69, T) ⊕ E(46, T)', K.e, { size: 13.5 }]], 705, 370, { dy: 30 });
        });
      });
      // ---- view 3: 5.57, the shift on F^3
      fade(ctx, only(p, 3), () => {
        panel(ctx, 30, 52, 900, 420, { title: 'Ex 5.57: T(a, b, c) = (b, c, 0) on F^{3} has only one eigenline', color: K.bad });
        const xs = [140, 330, 520, 700], yy = 170, lab = ['e_{3}', 'e_{2}', 'e_{1}', '0'];
        xs.forEach((x, k) => {
          if (k === 2) { dot(ctx, x, yy, K.e, 22, { hollow: true }); }
          dot(ctx, x, yy, k === 3 ? K.hi : k === 2 ? K.e : K.v, 7);
          tx(ctx, lab[k], x, yy + 32, { size: 17, color: k === 3 ? K.hi : k === 2 ? K.e : K.v });
          if (k < 3) {
            vec(ctx, x + (k === 2 ? 26 : 16), yy, xs[k + 1] - (k === 1 ? 26 : 16), yy, K.T, { width: 2.6, u: clamp(p.st * 2 - 5 - k * 0.3) });
            tx(ctx, 'T', (x + xs[k + 1]) / 2, yy - 16, { size: 15, color: K.T });
          }
        });
        tx(ctx, 'Te_{1} = 0 = 0e_{1}: E(0, T) = span(e_{1})', 520, 236, { size: 15, color: K.e });
        tx(ctx, 'e_{2}, e_{3} move to other lines: not eigenvectors', 235, 236, { size: 14, font: 'sans', color: C.GREY_B });
        tx(ctx, 'M(T) =', 790, 170, { size: 15, align: 'right' });
        matrix(ctx, 800, 125, [['0', '1', '0'], ['0', '0', '1'], ['0', '0', '0']], { cw: 34, ch: 30, size: 15, color: (r, c) => r === c ? K.e : C.GREY_A });
        // dimension bars
        const bx = 330, u = 110;
        tx(ctx, 'dim E(0, T)', bx - 14, 300, { size: 15, color: K.s, align: 'right' });
        ctx.save(); ctx.globalAlpha *= 0.55; ctx.fillStyle = K.s; ctx.fillRect(bx, 288, u - 4, 24); ctx.restore();
        tx(ctx, '1', bx + u / 2, 300, { size: 15, color: C.WHITE });
        tx(ctx, 'dim F^{3}', bx - 14, 340, { size: 15, color: C.GREY_A, align: 'right' });
        [0, 1, 2].forEach(k => { ctx.save(); ctx.globalAlpha *= 0.35; ctx.fillStyle = C.GREY_B; ctx.fillRect(bx + k * u, 328, u - 4, 24); ctx.restore(); });
        tx(ctx, '3', bx + 1.5 * u, 340, { size: 15, color: C.WHITE });
        seg(ctx, bx + u, 300, bx + 3 * u - 4, 300, K.bad, { width: 2, dash: [5, 4] });
        tx(ctx, 'missing', bx + 2 * u, 284, { size: 13.5, font: 'sans', color: K.bad });
        rows(ctx, [
          ['sum of dim E(λ, T) over all eigenvalues = 1 < 3 = dim F^{3}: 5.55(d) fails', K.bad],
          ['the only eigenvalue is 0 over R and over C alike, so T is not diagonalizable even over C', C.GREY_A, sans]], 480, 396, { dy: 32 });
      });
      // ---- view 4: Ex 5.58-5.59
      fade(ctx, only(p, 4), () => {
        panel(ctx, 30, 52, 900, 420, { title: 'Ex 5.59: T(x, y, z) = (2x + y, 5y + 3z, 8z): three distinct eigenvalues on F^{3}', color: K.T });
        tx(ctx, 'M(T) =', 110, 140, { size: 15, align: 'right' });
        matrix(ctx, 120, 95, [['2', '1', '0'], ['0', '5', '3'], ['0', '0', '8']], { cw: 34, ch: 30, size: 15, color: (r, c) => r === c ? K.e : r > c ? C.GREY_C : C.GREY_A });
        const ev = [['(1, 0, 0)', '2'], ['(1, 3, 0)', '5'], ['(1, 6, 6)', '8']];
        ev.forEach(([v, l], k) => tx(ctx, `T${v} = ${l}${v}`, 330, 100 + k * 32, { size: 15.5, color: K.e, align: 'left' }));
        // dims 1 + 1 + 1
        const bx = 640, u = 70;
        [0, 1, 2].forEach(k => { ctx.save(); ctx.globalAlpha *= 0.5; ctx.fillStyle = K.s; ctx.fillRect(bx + k * u + 2, 112, u - 4, 24); ctx.restore(); });
        tx(ctx, 'dim E(2, T) + dim E(5, T) + dim E(8, T)', bx + 1.5 * u, 92, { size: 13.5, font: 'sans', color: K.s });
        tx(ctx, '1 + 1 + 1 = 3 = dim F^{3}', bx + 1.5 * u, 158, { size: 15, color: K.s });
        tx(ctx, 'each dim E ≥ 1, and 3 of them: diagonalizable', bx + 1.5 * u, 186, { size: 13.5, font: 'sans', color: C.GREY_B });
        rows(ctx, [
          ['(0, 0, 1) = (1/6)(1, 0, 0) - (1/3)(1, 3, 0) + (1/6)(1, 6, 6)', K.v],
          ['T^{100}(0, 0, 1) = (2^{100}/6)(1, 0, 0) - (5^{100}/3)(1, 3, 0) + (8^{100}/6)(1, 6, 6)', K.e],
          ['each eigenvector is only scaled: no matrix multiplication needed', C.GREY_B, sans]], 480, 262, { dy: 46, size: 16 });
        tx(ctx, 'check: 1/6 - 1/3 + 1/6 = 0,  -1 + 1 = 0,  (1/6)·6 = 1', 480, 420, { size: 14, color: C.GREY_B });
      });
    }, { st: 0 });
    const n = F.note(s, 'Ex 5.51: [[41, 7], [−20, 74]] diagonalizes to diag(69, 46) in the basis (1, 4), (7, 5).');
    s.step('5.48-5.53: E(λ, T) = null(T − λ I) collects all λ-eigenvectors plus 0; λ is an eigenvalue of T iff E(λ, T) ≠ {0}.', t => go(t, L, n, 0, 'Ex 5.51: [[41, 7], [-20, 74]] diagonalizes to diag(69, 46) in the basis (1, 4), (7, 5).'));
    s.step('5.54 Direct sum of eigenspaces: if v<sub>1</sub> + ⋯ + v<sub>m</sub> = 0 with v<sub>k</sub> ∈ E(λ<sub>k</sub>, T) (distinct λ<sub>k</sub>), then every v<sub>k</sub> = 0.', t => go(t, L, n, 1, 'Any nonzero terms would be linearly dependent eigenvectors for distinct eigenvalues, contradicting 5.11.'));
    s.step('5.55(a)-(d): Concatenating bases of E(λ<sub>1</sub>, T), …, E(λ<sub>m</sub>, T) always gives a linearly independent list.', t => go(t, L, n, 2, 'It spans V (forming an eigenbasis) iff its total length sum dim E(lambda_k, T) equals dim V.'));
    s.step('5.57 Defective warning: T(a, b, c) = (b, c, 0) on F<sup>3</sup> has sole eigenvalue 0 with dim E(0, T) = 1 &lt; 3 = dim F<sup>3</sup>.', t => go(t, L, n, 3, 'Fails 5.55(d) over both R and C -> not diagonalizable even over C.'));
    s.step('5.58-5.59: dim V distinct eigenvalues ⇒ each dim E ≥ 1 ⇒ sum = dim V ⇒ diagonalizable', t => go(t, L, n, 4, 'Ex 5.59: (0,0,1) = (1/6)(1,0,0) - (1/3)(1,3,0) + (1/6)(1,6,6), so T^100 scales these by 2^100, 5^100, 8^100.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 4: 5.60-5.65
  (function () {
    const id = 's-squarefree-minpoly-diag-proof-560-565';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5D (5.60-5.65): diagonalizable exactly when minpoly(T) has distinct linear factors');
    const P = plane({ x: 500, y: 86, w: 410, h: 296, xr: [-2.4, 3.6], yr: [-2.6, 2.3], ticks: { x: [1, 2, 3], y: [-2, -1, 1, 2] } });
    const J = plane({ x: 60, y: 262, w: 370, h: 156, xr: [-1.6, 2.6], yr: [-0.7, 1.6] });
    const R5 = plane({ x: 60, y: 96, w: 370, h: 262, xr: [-2.5, 2.5], yr: [-2.05, 2.05], ticks: { y: [-1, 1] }, xlab: 'Re', ylab: 'Im' });
    const roots = [[-1.671, 0], [-0.118, 1.587], [-0.118, -1.587], [1.402, 0], [0.506, 0]];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 430, 420, { color: K.p });
      // view 0: (=>) with T = diag(2, 2, 5)
      fade(ctx, only(p, 0), () => {
        head(ctx, '(=>) eigenbasis: T = diag(2, 2, 5) on F^{3}', 245, 72, K.p);
        const D = v => [0, 1, 2].map(r => [0, 1, 2].map(c => r === c ? v[r] : '0'));
        tx(ctx, 'T - 2I', 115, 104, { size: 14.5, color: K.T });
        matrix(ctx, 70, 118, D(['0', '0', '3']), { cw: 30, ch: 28, size: 14.5, color: (r, c) => r === c && r < 2 ? K.hi : C.GREY_B });
        tx(ctx, '·', 180, 160, { size: 22 });
        tx(ctx, 'T - 5I', 245, 104, { size: 14.5, color: K.T });
        matrix(ctx, 200, 118, D(['-3', '-3', '0']), { cw: 30, ch: 28, size: 14.5, color: (r, c) => r === c && r === 2 ? K.hi : C.GREY_B });
        tx(ctx, '=', 310, 160, { size: 18 });
        matrix(ctx, 330, 118, D(['0', '0', '0']), { cw: 30, ch: 28, size: 14.5, color: () => K.hi });
        rows(ctx, [
          ['each basis vector e_{k} is killed by one factor', C.GREY_A, sans],
          ['distinct eigenvalues λ_{1} = 2, λ_{2} = 5: one factor each', K.e, sans],
          ['minpoly(T) = (z - 2)(z - 5)', K.p],
          ['the repeated diagonal 2 does not repeat the factor', C.GREY_B, sans]], 245, 254, { dy: 34 });
      });
      // view 1: induction
      fade(ctx, only(p, 1), () => {
        head(ctx, '(<=) induction on m: U = range(T - λ_{m}I)', 245, 72, K.p);
        rows(ctx, [
          ['U is T-invariant (5.18)', C.GREY_A, sans],
          ['for u = (T - λ_{m}I)x:  ∏_{k<m}(T - λ_{k}I)u = minpoly(T)(T)x = 0', K.T, { size: 13.5 }],
          ['so minpoly(T|_{U}) divides ∏_{k<m}(z - λ_{k})', K.p],
          ['m - 1 distinct linear factors: induction applies', K.p, sans],
          ['U has a basis of eigenvectors of T', K.e, sans],
          ['example (right): U = span((1, -2)) = E(1, T)', K.U, sans]], 245, 120, { dy: 50 });
      });
      // view 2: why distinctness matters, and the repeated-factor contrast
      fade(ctx, only(p, 2), () => {
        head(ctx, 'Why the λ_{k} must be distinct', 245, 72, K.p);
        rows(ctx, [
          ['u ∈ range(T - λ_{m}I) ∩ null(T - λ_{m}I):', C.GREY_A],
          ['0 = ∏_{k<m}(T - λ_{k}I)u = ∏_{k<m}(λ_{m} - λ_{k})u', K.T],
          ['every λ_{m} - λ_{k} ≠ 0, so u = 0', K.hi]], 245, 108, { dy: 32 });
        tx(ctx, 'repeated factor: T(x, y) = (3x + y, 3y), minpoly (z - 3)^{2}', 245, 228, { size: 13.5, font: 'sans', color: K.bad });
        J.draw(ctx);
        line(ctx, J, [0, 0], [1, 0], K.bad, { width: 4 });
        pv(ctx, J, [0, 1], K.v, { width: 2.6 });
        tx(ctx, 'e_{2}', J.X(0) - 8, J.Y(1), { size: 15, color: K.v, align: 'right' });
        bow(ctx, J.X(0) + 6, J.Y(1) + 4, J.X(1), J.Y(0) - 8, K.T, { bend: -26, width: 2.2 });
        dot(ctx, J.X(1), J.Y(0), K.T, 5);
        tx(ctx, '(T - 3I)e_{2} = e_{1}', J.X(1.1), J.Y(0.75), { size: 14, color: K.T, align: 'left' });
        tx(ctx, 'range(T - 3I) = null(T - 3I) = span(e_{1})', 245, J.y + J.h + 14, { size: 14, color: K.bad });
        tx(ctx, 'not a direct sum: no eigenbasis', 245, J.y + J.h + 40, { size: 13.5, font: 'sans', color: K.bad });
      });
      // view 3: Ex 5.60, the zeros of 3 - 6z + z^5
      fade(ctx, only(p, 3), () => {
        head(ctx, 'Ex 5.60: the 5 zeros of 3 - 6z + z^{5} in C', 245, 72, K.p);
        R5.draw(ctx);
        roots.forEach(([a, b], k) => {
          dot(ctx, R5.X(a), R5.Y(b), K.e, 6);
          const lab = b === 0 ? a.toFixed(3) : `${a.toFixed(3)} ${b > 0 ? '+' : '-'} ${Math.abs(b).toFixed(3)}i`;
          tx(ctx, lab, R5.X(a) + (b === 0 ? 0 : 10), R5.Y(b) + (b === 0 ? (k === 4 ? -16 : 18) : 0), { size: 13.5, color: K.e, align: b === 0 ? 'center' : 'left' });
        });
        rows(ctx, [
          ['5 distinct zeros: distinct linear factors over C', K.e, sans],
          ['dim range(T - λ_{m}I) + dim null(T - λ_{m}I) = dim V', C.GREY_A, { size: 13.5 }]], 245, 392, { dy: 32 });
      });
      // view 4: 5.61 and 5.65
      fade(ctx, only(p, 4), () => {
        head(ctx, '5.61: a repeated factor; 5.65: restrictions', 245, 72, K.p);
        tx(ctx, 'M(T) =', 150, 136, { size: 15, align: 'right' });
        matrix(ctx, 160, 94, [['6', '1', '0'], ['0', '6', '0'], ['0', '0', '7']], { cw: 34, ch: 28, size: 15, color: (r, c) => r === c ? K.e : C.GREY_A });
        tx(ctx, '(T - 6I)(T - 7I) ≠ 0', 360, 122, { size: 14.5, color: K.bad });
        tx(ctx, '(T - 6I)^{2}(T - 7I) = 0', 360, 150, { size: 14.5, color: K.p });
        rows(ctx, [
          ['minpoly(T) = (z - 6)^{2}(z - 7): repeated factor', K.bad],
          ['so T is not diagonalizable (5.62)', K.bad, sans],
          ['5.65: T diagonalizable, U invariant under T:', C.GREY_A, sans],
          ['minpoly(T|_{U}) divides minpoly(T) (5.31)', K.p],
          ['factors of (z - λ_{1}) ··· (z - λ_{m}) stay distinct', K.p, sans],
          ['so T|_{U} is diagonalizable', K.s, sans]], 245, 214, { dy: 40 });
      });

      // ---- right: T(x, y) = (3x + y, y), eigenvalues 1 and 3
      fade(ctx, 1 - 0.45 * on(p, 4), () => {
        panel(ctx, 480, 52, 450, 420, { title: 'Example: T(x, y) = (3x + y, y), λ_{1} = 1, λ_{2} = 3', color: K.e });
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        // U = range(T - 3I) = span((1, -2)) and null(T - 3I) = span(e_1)
        fade(ctx, on(p, 1), () => {
          line(ctx, P, [0, 0], [1, -2], K.U, { width: 3.2 });
          tx(ctx, 'U = range(T - 3I)', P.X(-0.95), P.Y(1.75), { size: 14, color: K.U, align: 'right' });
        });
        fade(ctx, on(p, 2), () => {
          line(ctx, P, [0, 0], [1, 0], K.U, { width: 3.2 });
          tx(ctx, 'null(T - 3I) = E(3, T)', P.X(3.55), P.Y(0) + 30, { size: 14, color: K.U, align: 'right' });
        });
        fade(ctx, only(p, 1), () => {
          const x = [-1, 0.7], y = [0.7, -1.4];
          pv(ctx, P, x, K.v, { width: 2.6 });
          tx(ctx, 'x = (-1, 0.7)', P.X(-1) - 6, P.Y(0.7) + 18, { size: 14, color: K.v, align: 'right' });
          bow(ctx, P.X(x[0]) - 2, P.Y(x[1]) + 8, P.X(y[0]) - 8, P.Y(y[1]) + 2, K.T, { bend: 50, width: 2.2, u: clamp(p.st * 1.5 - 0.5) });
          dot(ctx, P.X(y[0]), P.Y(y[1]), K.T, 5.5);
          tx(ctx, 'T - 3I', P.X(-1.2), P.Y(-1.2), { size: 14.5, color: K.T, align: 'right' });
        });
        fade(ctx, only(p, 2), () => {
          dot(ctx, ...O, K.hi, 7);
          dot(ctx, ...O, K.hi, 13, { hollow: true });
          tx(ctx, 'U ∩ null(T - 3I) = {0}', P.X(-0.3), P.Y(-0.6), { size: 14.5, color: K.hi, align: 'right' });
        });
        fade(ctx, only(p, 3), () => {
          seg(ctx, P.X(-0.5), P.Y(1), P.X(2), P.Y(1), C.GREY_B, { width: 1.4, dash: [4, 4] });
          seg(ctx, P.X(2.5), P.Y(0), P.X(2), P.Y(1), C.GREY_B, { width: 1.4, dash: [4, 4] });
          pv(ctx, P, [2, 1], K.v, { width: 2.8 });
          pv(ctx, P, [-0.5, 1], K.U, { width: 2.4 });
          pv(ctx, P, [2.5, 0], K.U, { width: 2.4 });
          tx(ctx, '(2, 1)', P.X(2) + 8, P.Y(1) - 10, { size: 14.5, color: K.v, align: 'left' });
          tx(ctx, '(-0.5, 1) ∈ U', P.X(-0.6) - 4, P.Y(1) + 18, { size: 14, color: K.U, align: 'right' });
        });
        // the eigenbasis: v_1 = (1, 0) with Tv_1 = 3v_1, v_2 = (1, -2) with Tv_2 = v_2
        band(ctx, ...O, P.X(3), P.Y(0));
        pv(ctx, P, [3, 0], K.e, { width: 3 });
        pv(ctx, P, [1, 0], K.e, { width: 3.4 });
        pv(ctx, P, [1, -2], K.e, { width: 3.4 });
        dot(ctx, P.X(1), P.Y(-2), K.e, 11, { hollow: true });
        tx(ctx, 'Tv_{1} = 3v_{1}', P.X(3) - 4, P.Y(0) - 16, { size: 14.5, color: K.e, align: 'right' });
        tx(ctx, 'v_{1}', P.X(0.5), P.Y(0) - 14, { size: 15, color: K.e });
        tx(ctx, 'Tv_{2} = v_{2} = (1, -2)', P.X(1) + 16, P.Y(-2), { size: 14.5, color: K.e, align: 'left' });
        const rx = 705, ry = 408;
        fade(ctx, only(p, 0), () => rows(ctx, [['(T - I)(T - 3I) kills v_{1} and v_{2}', K.T], ['so minpoly(T) = (z - 1)(z - 3)', K.p]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 1), () => rows(ctx, [['(T - 3I)(-1, 0.7) = (0.7, -1.4) ∈ U', K.T], ['on U, T - I = 0: eigenbasis v_{2} of U', K.e]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 2), () => rows(ctx, [['u in both: 0 = (T - I)u = (3 - 1)u = 2u', K.hi], ['so u = 0', K.hi]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 3), () => rows(ctx, [['(2, 1) = (-0.5, 1) + (2.5, 0) ∈ U ⊕ E(3, T)', K.v], ['eigenbasis of V: v_{2} from U, v_{1} from E(3, T)', K.e]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 4), () => rows(ctx, [['distinct factors (z - 1)(z - 3):', K.p, sans], ['diagonalizable, as this plane shows', C.GREY_A, sans]], rx, ry, { dy: 28 }));
      });
    }, { st: 0 });
    const n = F.note(s, 'And every λ_{k} is a zero of minpoly(T) (5.27a), so minpoly(T) = (z − λ_{1})…(z − λ_{m}).');
    s.step('5.62 (⇒): On an eigenbasis with distinct eigenvalues λ<sub>1</sub>, …, λ<sub>m</sub>, Π<sub>k=1</sub><sup>m</sup> (T − λ<sub>k</sub> I) sends every basis vector to 0, so it equals 0.', t => go(t, L, n, 0, 'And every lambda_k is a zero of minpoly(T) (5.27a), so minpoly(T) = (z - lambda_1)...(z - lambda_m).'));
    s.step('5.62 (⇐) Induction on m: let U = range(T − λ<sub>m</sub> I); on U, Π<sub>k=1</sub><sup>m−1</sup> (T − λ<sub>k</sub> I) = 0.', t => go(t, L, n, 1, 'By 5.29 + induction, U has a basis of eigenvectors of T.'));
    s.step('5.62 Why distinctness is crucial: take u ∈ range(T − λ<sub>m</sub> I) ∩ null(T − λ<sub>m</sub> I).', t => go(t, L, n, 2, 'Then 0 = prod_{k<m}(T - lambda_k I)u = prod_{k<m}(lambda_m - lambda_k)u; distinct lambdas force u = 0.'));
    s.step('5.62 By Rank-Nullity 3.21 + 3.94, V = range(T − λ<sub>m</sub> I) ⊕ null(T − λ<sub>m</sub> I), so an eigenbasis of U joined with a basis of E(λ<sub>m</sub>, T) is an eigenbasis of V.', t => go(t, L, n, 3, "Ex 5.60: 3 - 6z + z^5 has 5 distinct zeros in C (equivalently gcd(p, p') = 1, Ex 5D.15), so T is diagonalizable."));
    s.step('5.61 & 5.65: an operator with minpoly (z − 6)<sup>2</sup>(z − 7) is not diagonalizable; and if T is diagonalizable and U is T-invariant, then T|<sub>U</sub> is diagonalizable.', t => go(t, L, n, 4, 'minpoly(T|_U) divides minpoly(T) (5.31), so it inherits distinct linear factors and 5.62 applies.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 5: 5.66-5.67
  (function () {
    const id = 's-gershgorin-disk-theorem-566-567';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5D (5.66-5.67): every eigenvalue lies in a Gershgorin disk of some row');
    // A = [[3, 1, 1], [-1, 2, 0.5], [0.5, -0.5, -3]]; eigenvalues 2.504 ± 0.738i and -3.008
    const A = [['3', '1', '1'], ['-1', '2', '0.5'], ['0.5', '-0.5', '-3']];
    const D = [[3, 2], [2, 1.5], [-3, 1]];
    const lam = [[2.504, 0.738], [2.504, -0.738], [-3.008, 0]];
    const P = plane({ x: 362, y: 92, w: 556, h: 244, xr: [-4.6, 5.6], yr: [-2.2, 2.2], ticks: { x: [-4, -2, 1, 2, 3, 5], y: [-2, 2] }, xlab: 'Re', ylab: 'Im' });
    const cAbs = [0.958, 1, 0.158];
    const L = F.layer(s, (ctx, p) => {
      // ---- left: the matrix and the proof bookkeeping
      panel(ctx, 30, 52, 312, 420, { title: 'A = M(T)', color: K.T });
      const mx = 66, my = 100, cw = 54, ch = 38;
      const j2 = clamp(on(p, 1)) * (1 - on(p, 4));
      fade(ctx, j2, () => { ctx.save(); ctx.globalAlpha *= 0.18; ctx.fillStyle = K.hi; ctx.fillRect(mx - 4, my + ch + 2, 3 * cw + 8, ch - 4); ctx.restore(); });
      matrix(ctx, mx, my, A, { cw, ch, size: 15.5, color: (r, c) => r === c ? K.T : C.GREY_A });
      tx(ctx, 'R_{j}', 272, my - 12, { size: 15, color: K.T });
      ['2', '1.5', '1'].forEach((r, k) => tx(ctx, r, 272, my + k * ch + ch / 2, { size: 15.5, color: K.T }));
      tx(ctx, 'j = 2', 300, my + 1.5 * ch, { size: 13.5, font: 'sans', color: K.hi, align: 'left' });
      seg(ctx, 248, my - 2, 248, my + 3 * ch + 2, C.GREY_D, { width: 1.2 });
      const yl = 262, cx = 186;
      fade(ctx, only(p, 0), () => rows(ctx, [
        ['row j: center A_{j,j} (gold)', K.T, sans],
        ['radius R_{j} = sum_{k ≠ j} |A_{j,k}|', K.T],
        ['D_{1}: |z - 3| ≤ 2', K.T],
        ['D_{2}: |z - 2| ≤ 1.5', K.T],
        ['D_{3}: |z + 3| ≤ 1', K.T]], cx, yl, { dy: 36 }));
      // coordinates of the eigenvector, scaled so that c_2 = 1
      fade(ctx, clamp(on(p, 1)) * (1 - on(p, 4)), () => {
        tx(ctx, '|c_{k}| for w = c_{1}v_{1} + c_{2}v_{2} + c_{3}v_{3}', cx, yl - 6, { size: 13.5, color: C.GREY_A });
        cAbs.forEach((c, k) => {
          const y = yl + 18 + k * 26, hl = k === 1;
          tx(ctx, `|c_{${k + 1}}|`, 74, y + 8, { size: 14, color: hl ? K.hi : K.v, align: 'right' });
          ctx.save(); ctx.globalAlpha *= 0.6; ctx.fillStyle = hl ? K.hi : K.v; ctx.fillRect(82, y, 170 * c, 16); ctx.restore();
          tx(ctx, c.toFixed(3), 82 + 170 * c + 6, y + 8, { size: 13.5, color: hl ? K.hi : K.v, align: 'left' });
        });
      });
      fade(ctx, only(p, 1), () => rows(ctx, [['j = 2 has the largest |c_{j}|', K.hi, sans], ['so |c_{k}/c_{2}| ≤ 1 for every k', C.GREY_A, sans]], cx, 378, { dy: 30 }));
      fade(ctx, only(p, 2), () => rows(ctx, [
        ['row 2 of λw = Tw:', C.GREY_A, sans],
        ['λc_{2} = -c_{1} + 2c_{2} + 0.5c_{3}', K.T],
        ['λ - 2 = -c_{1} + 0.5c_{3}  (c_{2} = 1)', K.e]], cx, 362, { dy: 30 }));
      fade(ctx, only(p, 3), () => rows(ctx, [
        ['|λ - 2| = 0.894', K.e],
        ['≤ |c_{1}| + 0.5|c_{3}| = 1.037', C.GREY_A],
        ['≤ R_{2} = 1.5', K.hi]], cx, 362, { dy: 30 }));
      fade(ctx, only(p, 4), () => rows(ctx, [
        ['strict dominance |A_{j,j}| > R_{j}:', K.s, sans],
        ['|3| > 2,  |2| > 1.5,  |-3| > 1', K.s],
        ['0 lies in no disk', K.hi, sans],
        ['0 is not an eigenvalue: T invertible', K.s, sans]], cx, yl + 6, { dy: 36 }));

      // ---- right: the disks in C
      panel(ctx, 350, 52, 580, 420, { title: 'The row disks D_{1}, D_{2}, D_{3} in C', color: K.T });
      P.draw(ctx);
      const hl2 = only(p, 3);
      D.forEach(([c, r], k) => {
        disk(ctx, P, c, 0, r, k === 1 && hl2 > 0.5 ? K.hi : K.T, { fillAlpha: 0.08, width: k === 1 && hl2 > 0.5 ? 3 : 2 });
        dot(ctx, P.X(c), P.Y(0), K.T, 4.5);
      });
      tx(ctx, 'D_{1}', P.X(4.7), P.Y(1.75), { size: 15, color: K.T });
      tx(ctx, 'D_{2}', P.X(1.0), P.Y(1.38), { size: 15, color: hl2 > 0.5 ? K.hi : K.T });
      tx(ctx, 'D_{3}', P.X(-3), P.Y(1.3), { size: 15, color: K.T });
      // column disks (A^t) in step 5
      fade(ctx, on(p, 4), () => {
        [[3, 1.5], [2, 1.5], [-3, 1.5]].forEach(([c, r]) => disk(ctx, P, c, 0, r, K.w, { fill: false, dash: [6, 5], width: 1.8 }));
        dot(ctx, P.X(0), P.Y(0), K.hi, 6);
        dot(ctx, P.X(0), P.Y(0), K.hi, 12, { hollow: true });
        tx(ctx, '0', P.X(0) - 12, P.Y(0) - 14, { size: 15, color: K.hi, align: 'right' });
      });
      // the chosen eigenvalue, then all of them
      fade(ctx, clamp(on(p, 2)) * (1 - on(p, 4)), () => {
        vec(ctx, P.X(2), P.Y(0), P.X(2.504), P.Y(0.738), K.T, { width: 2.6, head: 8, u: clamp(p.st - 1) });
        fade(ctx, only(p, 2), () => tx(ctx, 'λ - A_{2,2}', P.X(2.05), P.Y(0.62), { size: 14, color: K.T, align: 'right' }));
      });
      fade(ctx, only(p, 3), () => {
        disk(ctx, P, 2, 0, 0.894, K.e, { fill: false, dash: [4, 4], width: 1.6 });
        disk(ctx, P, 2, 0, 1.037, C.GREY_B, { fill: false, dash: [2, 4], width: 1.6 });
      });
      lam.forEach(([a, b], k) => {
        const w = k === 0 ? clamp(0.35 + on(p, 1)) : clamp(0.35 + on(p, 3));
        fade(ctx, w, () => dot(ctx, P.X(a), P.Y(b), K.e, 6.5));
      });
      fade(ctx, clamp(on(p, 1)), () => {
        seg(ctx, P.X(-0.2), P.Y(1.5), P.X(2.45), P.Y(0.78), K.e, { width: 1.2, dash: [3, 3] });
        tx(ctx, 'λ = 2.504 + 0.738i', P.X(-0.25), P.Y(1.55), { size: 14.5, color: K.e, align: 'right' });
      });
      fade(ctx, clamp(0.35 + on(p, 3)), () => {
        seg(ctx, P.X(-0.2), P.Y(-1.5), P.X(2.45), P.Y(-0.78), K.e, { width: 1.2, dash: [3, 3] });
        tx(ctx, '2.504 - 0.738i', P.X(-0.25), P.Y(-1.55), { size: 14, color: K.e, align: 'right' });
        tx(ctx, '-3.008', P.X(-3.008), P.Y(0) + 20, { size: 14, color: K.e });
      });
      const rx = 640, ry = 372;
      fade(ctx, only(p, 0), () => rows(ctx, [['every eigenvalue of T lies in D_{1} ∪ D_{2} ∪ D_{3} (5.67)', K.e], ['eig(T) = {2.504 ± 0.738i, -3.008} (pink)', K.e], ['over R the disks become intervals on the real line', C.GREY_B, sans]], rx, ry, { dy: 32 }));
      fade(ctx, only(p, 1), () => rows(ctx, [['Tw = λw with w ≠ 0, λ = 2.504 + 0.738i', K.e], ['its largest coordinate is c_{2}, so j = 2', K.hi, sans]], rx, ry, { dy: 32 }));
      fade(ctx, only(p, 2), () => rows(ctx, [['λ - A_{2,2} = -c_{1} + 0.5c_{3}', K.T], ['= (0.579 + 0.763i) + (-0.075 - 0.025i) = 0.504 + 0.738i', K.T, { size: 13.5 }]], rx, ry, { dy: 32 }));
      fade(ctx, only(p, 3), () => rows(ctx, [['dashed circles: radius 0.894 (pink) and 1.037 (grey)', C.GREY_A, sans], ['both inside D_{2}: λ ∈ D_{2}', K.hi, sans], ['-3.008 lies in D_{3}: its eigenvector peaks at j = 3', K.e, sans]], rx, ry, { dy: 30 }));
      fade(ctx, only(p, 4), () => rows(ctx, [['0 is outside every row disk (5D.22)', K.hi, sans], ['dashed teal: column disks of A^{t}, radii 1.5, 1.5, 1.5', K.w, sans], ['they trap the same eigenvalues (5D.23)', K.e, sans]], rx, ry, { dy: 30 }));
    }, { st: 0 });
    const n = F.note(s, 'Radius R_{j} = Σ_{k ≠ j} |A_{j,k}| measures the total off-diagonal coupling in row j.');
    s.step('5.66 Definition: row j of A = M(T) defines a closed disk (in C) or interval (in R) centered at A<sub>j,j</sub> with radius R<sub>j</sub>.', t => go(t, L, n, 0, 'Radius R_j = sum_{k ≠ j} |A_{j,k}| measures the total off-diagonal coupling in row j.'));
    s.step('5.67 Proof setup: let Tw = λ w with w = c<sub>1</sub> v<sub>1</sub> + ⋯ + c<sub>n</sub> v<sub>n</sub> ≠ 0', t => go(t, L, n, 1, 'Choose index j in {1, ..., n} with largest coordinate modulus |c_j| = max{|c_1|, ..., |c_n|} > 0.'));
    s.step('5.69-5.70 Equate v<sub>j</sub> coefficients in λ w = Tw: λ c<sub>j</sub> = Σ<sub>k=1</sub><sup>n</sup> A<sub>j,k</sub> c<sub>k</sub>', t => go(t, L, n, 2, 'Move the diagonal term A_{j,j} c_j to the left and divide by c_j ≠ 0: lambda - A_{j,j} = sum_{k≠j} A_{j,k} c_k / c_j.'));
    s.step('5.67 Triangle inequality + |c<sub>k</sub> / c<sub>j</sub>| ≤ 1: |λ − A<sub>j,j</sub>| ≤ Σ<sub>k ≠ j</sub> |A<sub>j,k</sub>| = R<sub>j</sub>.', t => go(t, L, n, 3, 'Proves lambda lies inside the j-th Gershgorin disk.'));
    s.step('Payoffs (Ex 5D.22-23): strict diagonal dominance |A<sub>j,j</sub>| &gt; R<sub>j</sub> for every j excludes 0 from all disks, so T is invertible.', t => go(t, L, n, 4, "And applying 5.67 to the dual map T', whose matrix is A^t, gives the same theorem with column sums."));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 6: 5.71-5.77
  (function () {
    const id = 's-commuting-eigenspace-simul-diag-571-577';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5E (5.71-5.77): commuting operators keep each other\'s eigenspaces');
    // S = [[3, -2], [1, 0]], T = [[-4, 6], [-3, 5]]; S b1 = 2b1, S b2 = b2, T b1 = -b1, T b2 = 2b2
    const P = plane({ x: 500, y: 86, w: 410, h: 290, xr: [-4.7, 4.7], yr: [-2.6, 3.0], ticks: { x: [2, 4], y: [-2, 2] } });
    const b1 = [2, 1], b2 = [1, 1];
    // 3 lit cells out of 1000 (0.31% of all pairs commute)
    const lit = [417, 418, 739];
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 430, 420, { color: K.T });
      fade(ctx, only(p, 0), () => {
        head(ctx, '5.71-5.74: commuting pairs are rare', 245, 72, K.T);
        const gx = 65, gy = 96, c = 9;
        ctx.save();
        for (let i = 0; i < 1000; i++) {
          const r = Math.floor(i / 40), q = i % 40, isLit = lit.includes(i);
          ctx.fillStyle = isLit ? K.s : '#2a2f3a';
          ctx.fillRect(gx + q * c, gy + r * c, c - 1.5, c - 1.5);
        }
        ctx.restore();
        lit.forEach(i => { const r = Math.floor(i / 40), q = i % 40; dot(ctx, gx + q * c + 3.7, gy + r * c + 3.7, K.hi, 9, { hollow: true }); });
        rows(ctx, [
          ['1,000 cells = all 11^{8} = 214,358,881 pairs (S, T)', C.GREY_A, sans],
          ['of 2 × 2 integer matrices with entries in [-5, 5]', C.GREY_A, sans],
          ['674,609 commute: 0.31%, about 3 cells', K.s, sans],
          ['ST = TS  <=>  M(S)M(T) = M(T)M(S)', K.T]], 245, 345, { dy: 28 });
      });
      fade(ctx, only(p, 1), () => {
        head(ctx, '5.75: E(λ, S) is invariant under T', 245, 72, K.T);
        rows(ctx, [
          ['Sv = λv', K.e],
          ['S(Tv) = (ST)v', C.GREY_A],
          ['= (TS)v', K.T],
          ['= T(Sv) = T(λv)', C.GREY_A],
          ['= λ(Tv)', K.e],
          ['so Tv ∈ E(λ, S)', K.U]], 245, 118, { dy: 46, size: 17 });
      });
      fade(ctx, only(p, 2), () => {
        head(ctx, '5.76 (=>): diagonal matrices commute', 245, 72, K.T);
        const d = (a, b) => [[a, '0'], ['0', b]];
        matrix(ctx, 60, 110, d('a_{1}', 'a_{2}'), { cw: 46, ch: 32, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
        matrix(ctx, 170, 110, d('b_{1}', 'b_{2}'), { cw: 46, ch: 32, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
        tx(ctx, '=', 280, 142, { size: 18 });
        matrix(ctx, 300, 110, d('a_{1}b_{1}', 'a_{2}b_{2}'), { cw: 64, ch: 32, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
        rows(ctx, [
          ['= diag(b_{1}, b_{2}) diag(a_{1}, a_{2})', C.GREY_A],
          ['same basis diagonalizes S and T  =>  ST = TS (5.74)', K.s, sans],
          ['(<=): assume S, T diagonalizable and ST = TS', K.T, sans],
          ['example (right): both are diagonal in (2, 1), (1, 1)', C.GREY_B, sans]], 245, 230, { dy: 44 });
      });
      fade(ctx, only(p, 3), () => {
        head(ctx, '5.77: split V into eigenspaces of S', 245, 72, K.T);
        tx(ctx, 'V = E(2, S) ⊕ E(1, S)   (5.55(c))', 245, 106, { size: 16, color: K.U });
        slots(ctx, 80, 180, ['span((2, 1))'], { cw: 130, color: K.U });
        slots(ctx, 280, 180, ['span((1, 1))'], { cw: 130, color: K.U });
        tx(ctx, '⊕', 245, 199, { size: 18, color: K.U });
        bow(ctx, 110, 178, 180, 178, K.T, { bend: 24, width: 2 }); tx(ctx, 'T', 145, 150, { size: 15, color: K.T });
        bow(ctx, 310, 178, 380, 178, K.T, { bend: 24, width: 2 }); tx(ctx, 'T', 345, 150, { size: 15, color: K.T });
        rows(ctx, [
          ['each block E(λ_{k}, S) is T-invariant (5.75)', K.U, sans],
          ['T restricted to E(λ_{k}, S) is diagonalizable (5.65)', K.e, sans],
          ['so each block has an eigenbasis of T', K.e, sans]], 245, 246, { dy: 40 });
      });
      fade(ctx, only(p, 4), () => {
        head(ctx, 'One basis diagonalizes both', 245, 72, K.T);
        tx(ctx, 'basis (2, 1), (1, 1)', 245, 108, { size: 15, color: K.e });
        tx(ctx, 'M(S) =', 92, 158, { size: 15, align: 'right' });
        matrix(ctx, 100, 130, [['2', '0'], ['0', '1']], { cw: 40, ch: 28, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
        tx(ctx, 'M(T) =', 300, 158, { size: 15, align: 'right' });
        matrix(ctx, 308, 130, [['-1', '0'], ['0', '2']], { cw: 40, ch: 28, size: 15, color: (r, c) => r === c ? K.e : C.GREY_C });
        rows(ctx, [
          ['concatenate the block eigenbases, k = 1, ..., m', C.GREY_A, sans],
          ['each vector: eigenvector of S (it lies in E(λ_{k}, S))', K.U, sans],
          ['and an eigenvector of T (chosen so in its block)', K.e, sans]], 245, 250, { dy: 40 });
      });

      // ---- right: the plane
      panel(ctx, 480, 52, 450, 420, { title: 'S = [[3, -2], [1, 0]],   T = [[-4, 6], [-3, 5]]', color: K.e });
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)];
      line(ctx, P, [0, 0], b1, K.U, { width: 2.6 });
      line(ctx, P, [0, 0], b2, K.U, { width: 2.6 });
      tx(ctx, 'E(2, S)', P.X(4.6), P.Y(2.3) - 14, { size: 14.5, color: K.U, align: 'right' });
      tx(ctx, 'E(1, S)', P.X(2.95) - 8, P.Y(2.95), { size: 14.5, color: K.U, align: 'right' });
      const wA = 1 - only(p, 1), wB = only(p, 1);
      fade(ctx, wA, () => {
        band(ctx, ...O, P.X(4), P.Y(2)); pv(ctx, P, [4, 2], K.e, { width: 2.6 });
        band(ctx, ...O, P.X(-2), P.Y(-1)); pv(ctx, P, [-2, -1], K.e, { width: 2.6 });
        band(ctx, ...O, P.X(2), P.Y(2)); pv(ctx, P, [2, 2], K.e, { width: 2.6 });
        tx(ctx, 'Sb_{1} = 2b_{1}', P.X(4) + 4, P.Y(1.1), { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'Tb_{1} = -b_{1}', P.X(-1.2), P.Y(-1) + 22, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'Tb_{2} = 2b_{2}', P.X(2) - 10, P.Y(2) - 4, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'Sb_{2} = b_{2}', P.X(1) - 12, P.Y(1) - 8, { size: 14, color: K.e, align: 'right' });
        dot(ctx, P.X(1), P.Y(1), K.e, 10, { hollow: true });
        // step 3: T maps each line into itself
        fade(ctx, only(p, 3), () => {
          bow(ctx, P.X(2) + 6, P.Y(1) + 8, P.X(-2) + 6, P.Y(-1) + 8, K.T, { bend: -30, width: 2 });
          bow(ctx, P.X(1) + 8, P.Y(1) - 4, P.X(2) + 8, P.Y(2) - 4, K.T, { bend: -24, width: 2 });
        });
      });
      fade(ctx, wB, () => {
        band(ctx, ...O, P.X(-4), P.Y(-2));
        pv(ctx, P, [-4, -2], K.e, { width: 2.8, u: clamp(p.st * 2 - 1) });
        pv(ctx, P, [-2, -1], K.w, { width: 3.2 });
        tx(ctx, 'Tv = (-2, -1)', P.X(-1.9), P.Y(-0.55), { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, 'S(Tv) = 2(Tv)', P.X(-4.55), P.Y(-1.0), { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, '= (-4, -2)', P.X(-4.55), P.Y(-1.45), { size: 14.5, color: K.e, align: 'left' });
      });
      pv(ctx, P, b1, on(p, 4) > 0.5 ? K.hi : K.v, { width: 3.2 });
      pv(ctx, P, b2, on(p, 4) > 0.5 ? K.hi : K.v, { width: 3.2 });
      tx(ctx, wB > 0.5 ? 'v = b_{1}' : 'b_{1}', P.X(2) + 8, P.Y(1) + 14, { size: 15, color: on(p, 4) > 0.5 ? K.hi : K.v, align: 'left' });
      tx(ctx, 'b_{2}', P.X(1.35), P.Y(1.05), { size: 15, color: on(p, 4) > 0.5 ? K.hi : K.v });
      const rx = 705, ry = 404;
      fade(ctx, only(p, 0), () => rows(ctx, [['ST = TS = [[-6, 8], [-4, 6]]', K.s], ['b_{1} = (2, 1), b_{2} = (1, 1) stay on their lines', K.e, sans]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 1), () => rows(ctx, [['v ∈ E(2, S) and Tv ∈ E(2, S)', K.U], ['S(Tv) = 2(Tv): Tv is again a 2-eigenvector of S', K.e, sans]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 2), () => rows(ctx, [['in the basis b_{1}, b_{2}:', C.GREY_A, sans], ['M(S) = diag(2, 1),  M(T) = diag(-1, 2)', K.e]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 3), () => rows(ctx, [['T maps E(2, S) and E(1, S) into themselves', K.T, sans], ['gold arrows: T on each line', K.T, sans]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 4), () => rows(ctx, [['b_{1}, b_{2}: a common eigenbasis of S and T', K.hi, sans], ['Sb_{1} = 2b_{1}, Tb_{1} = -b_{1};  Sb_{2} = b_{2}, Tb_{2} = 2b_{2}', K.e, { size: 13.5 }]], rx, ry, { dy: 28 }));
    }, { st: 0 });
    const n = F.note(s, 'Book p. 175 exact census (verified in Listing 5.4): only 674,609 of the 11^{8} = 214,358,881 pairs commute.');
    s.step('5.71-5.74: ST = TS (e.g. partial derivatives D<sub>w</sub> D<sub>z</sub> = D<sub>z</sub> D<sub>w</sub> on P<sub>m</sub>(C<sup>2</sup>, C)) ⇔ M(S)M(T) = M(T)M(S) in any basis.', t => go(t, L, n, 0, 'Book p. 175 exact census (verified in Listing 5.4): only 674,609 of the 11^8 = 214,358,881 pairs commute.'));
    s.step('5.75 Fundamental bridge: suppose ST = TS and v ∈ E(λ, S) (meaning Sv = λ v)', t => go(t, L, n, 1, 'Then S(Tv) = (ST)v = (TS)v = T(Sv) = T(lambda v) = lambda(Tv) -> Tv lies in E(lambda, S).'));
    s.step('5.76 (⇒): Any two diagonal matrices commute, so if S and T are diagonal in the same basis, ST = TS by 5.74.', t => go(t, L, n, 2, '5.76 (<=): Assume S and T are both diagonalizable and ST = TS.'));
    s.step('5.77 Decompose V = E(λ<sub>1</sub>, S) ⊕ ⋯ ⊕ E(λ<sub>m</sub>, S) by 5.55(c); by 5.75 each block E(λ<sub>k</sub>, S) is T-invariant.', t => go(t, L, n, 3, 'By Corollary 5.65 (restriction of diagonalizable T is diagonalizable), each block has an eigenbasis of T.'));
    s.step('5.76 Concatenate those block eigenbases across k = 1, …, m to get a basis of V', t => go(t, L, n, 4, 'Every basis vector lies in some E(lambda_k, S) (eigenvector of S) and is an eigenvector of T.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 7: 5.78-5.80
  (function () {
    const id = 's-common-eigvec-simul-triangular-578-580';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5E (5.78-5.80): a common eigenvector, then one basis that triangularizes S and T');
    // 3-d picture: S = diag(2, 2, 5), T = [[3, 1, 0], [0, 3, 0], [0, 0, 1]], ST = TS
    const O3 = [236, 288], ex = [-30, 17], ey = [48, 10], ez = [0, -46];
    const pr = (x, y, z) => [O3[0] + x * ex[0] + y * ey[0] + z * ez[0], O3[1] + x * ex[1] + y * ey[1] + z * ez[1]];
    const Q = plane({ x: 500, y: 86, w: 410, h: 290, xr: [-1.6, 3.4], yr: [-0.9, 2.65], ticks: { x: [1, 2, 3], y: [1, 2] } });
    const w0 = [0.5, 1];
    const lat = []; for (let b = 0; b <= 3; b++) for (let a = 0; a + b <= 3; a++) lat.push([a, b]);
    const mono = (a, b) => (a === 0 && b === 0) ? '1' : (a ? (a > 1 ? `w^{${a}}` : 'w') : '') + (b ? (b > 1 ? `z^{${b}}` : 'z') : '');
    const LX = a => 95 + a * 80, LY = b => 346 - b * 70;
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 430, 420, { color: K.e });
      // view 0: the common eigenvector in E(2, S)
      fade(ctx, only(p, 0), () => {
        head(ctx, '5.78: U = E(2, S) is T-invariant; T|_{U} has an eigenvector', 245, 72, K.e);
        const cs = [[-1.3, -1.6], [3.3, -1.6], [3.3, 2.6], [-1.3, 2.6]].map(([x, y]) => pr(x, y, 0));
        ctx.save(); ctx.beginPath(); cs.forEach((c, i) => i ? ctx.lineTo(...c) : ctx.moveTo(...c)); ctx.closePath();
        ctx.globalAlpha *= 0.12; ctx.fillStyle = K.U; ctx.fill(); ctx.globalAlpha /= 0.12; ctx.strokeStyle = K.U; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
        tx(ctx, 'U = E(2, S)', cs[3][0] + 10, cs[3][1] - 30, { size: 14.5, color: K.U, align: 'right' });
        seg(ctx, ...pr(0, 0, 0), ...pr(0, 0, 3.4), C.GREY_C, { width: 1.4, dash: [4, 4] });
        seg(ctx, ...pr(-1.3, 0, 0), ...pr(3.3, 0, 0), K.e, { width: 2.2 });
        const o = pr(0, 0, 0);
        band(ctx, ...o, ...pr(3, 0, 0));
        vec(ctx, ...o, ...pr(3, 0, 0), K.e, { width: 2.8 });
        vec(ctx, ...o, ...pr(1, 3, 0), K.w, { width: 2.6 });
        vec(ctx, ...o, ...pr(1, 0, 0), K.v, { width: 3.4 });
        vec(ctx, ...o, ...pr(0, 1, 0), K.v, { width: 3 });
        vec(ctx, ...o, ...pr(0, 0, 1), K.v, { width: 3 });
        tx(ctx, 'v_{1} = e_{1}', pr(1, 0, 0)[0] - 4, pr(1, 0, 0)[1] - 14, { size: 14.5, color: K.v, align: 'right' });
        tx(ctx, 'Te_{1} = 3e_{1}', pr(3, 0, 0)[0] + 4, pr(3, 0, 0)[1] + 24, { size: 14.5, color: K.e, align: 'right' });
        tx(ctx, 'e_{2}', pr(0, 1, 0)[0] + 4, pr(0, 1, 0)[1] - 12, { size: 14.5, color: K.v });
        tx(ctx, 'Te_{2} = (1, 3, 0) ∈ U', pr(1, 3, 0)[0] - 30, pr(1, 3, 0)[1] + 18, { size: 14.5, color: K.w, align: 'left' });
        tx(ctx, 'e_{3}: Se_{3} = 5e_{3}', pr(0, 0, 1)[0] + 10, pr(0, 0, 1)[1], { size: 14.5, color: K.v, align: 'left' });
        rows(ctx, [
          ['S = diag(2, 2, 5),  T = [[3, 1, 0], [0, 3, 0], [0, 0, 1]],  ST = TS', C.GREY_A, { size: 13.5 }],
          ['common eigenvector e_{1}: Se_{1} = 2e_{1}, Te_{1} = 3e_{1}', K.e, { size: 14 }]], 245, 414, { dy: 28 });
      });
      // view 1: D_w and D_z on P_3(C^2, C)
      fade(ctx, only(p, 1), () => {
        head(ctx, '5.79: D_{w} and D_{z} on P_{3}(C^{2}, C)', 245, 72, K.e);
        ctx.save(); ctx.strokeStyle = K.U; ctx.lineWidth = 2;
        ctx.strokeRect(LX(0) - 30, LY(3) - 22, 60, LY(0) - LY(3) + 44);
        ctx.setLineDash([6, 4]); ctx.strokeRect(LX(0) - 34, LY(0) - 18, LX(3) - LX(0) + 68, 36); ctx.restore();
        tx(ctx, 'E(0, D_{w})', LX(0) + 36, LY(3) - 6, { size: 14, color: K.U, align: 'left' });
        tx(ctx, 'polys in z alone', LX(0) + 36, LY(3) + 14, { size: 13, font: 'sans', color: K.U, align: 'left' });
        tx(ctx, 'E(0, D_{z}): polys in w alone', LX(1.5), LY(0) + 34, { size: 13.5, color: K.U });
        bow(ctx, LX(2) - 14, LY(1) + 10, LX(1) + 14, LY(1) + 10, K.T, { bend: -14, width: 2 });
        tx(ctx, 'D_{w}', LX(1.5), LY(1) + 34, { size: 14, color: K.T });
        bow(ctx, LX(1) - 12, LY(2) + 10, LX(1) - 12, LY(1) - 12, K.T, { bend: 14, width: 2 });
        tx(ctx, 'D_{z}', LX(1) - 26, LY(1.5), { size: 14, color: K.T, align: 'right' });
        lat.forEach(([a, b]) => {
          const isOne = a === 0 && b === 0;
          if (isOne) dot(ctx, LX(0), LY(0), K.hi, 16, { hollow: true });
          tx(ctx, mono(a, b), LX(a), LY(b), { size: 16, color: isOne ? K.hi : C.WHITE });
        });
        rows(ctx, [
          ['D_{w}(w^{2}z) = 2wz = D_{z}(wz^{2}); nilpotent, not diagonalizable', C.GREY_A, { size: 13.5 }],
          ['common eigenvectors: the nonzero constants', K.hi, sans]], 245, 420, { dy: 28 });
      });
      // view 2: setting up the induction
      fade(ctx, only(p, 2), () => {
        head(ctx, '5.80: induction on n = dim V', 245, 72, K.e);
        rows(ctx, [
          ['n = 1: every 1 × 1 matrix is upper-triangular', C.GREY_A, sans],
          ['v_{1}: a common eigenvector of S and T (5.78)', K.e, sans],
          ['V = span(v_{1}) ⊕ W', K.U],
          ['P(av_{1} + w) = w   (P: V → W)', K.T],
          [`${S_HAT} = P ∘ S|_{W},   ${T_HAT} = P ∘ T|_{W}  ∈ L(W)`, K.T],
          ['dim W = n - 1: induction will apply', K.s, sans]], 245, 118, { dy: 50 });
      });
      // view 3: the projected pair commutes
      fade(ctx, only(p, 3), () => {
        head(ctx, `5.80: ${S_HAT} and ${T_HAT} commute on W`, 245, 72, K.e);
        rows(ctx, [
          [`Tw = av_{1} + ${T_HAT}w`, K.w],
          ['Sv_{1} = λv_{1}, so P(Sv_{1}) = 0', K.e],
          [`(${S_HAT}${T_HAT})w = P(S(${T_HAT}w)) = P(S(Tw - av_{1}))`, C.GREY_A],
          ['= P(STw) - aP(Sv_{1}) = P(STw)', C.GREY_A],
          [`= P(TSw) = (${T_HAT}${S_HAT})w`, K.T],
          ['the same argument with S and T swapped', C.GREY_B, sans]], 245, 118, { dy: 50 });
      });
      // view 4: both matrices upper-triangular
      fade(ctx, only(p, 4), () => {
        head(ctx, 'Basis v_{1}, v_{2}, ..., v_{n}: both upper-triangular', 245, 72, K.e);
        const I4 = [0, 1, 2, 3];
        const blk = (L0, c0) => I4.map(r => I4.map(c => r === 0 ? (c === 0 ? L0 : `${c0}_{${c + 1}}`) : r > c ? '0' : '*'));
        [[60, 'M(S)', blk('λ', 'a')], [258, 'M(T)', blk('μ', 'b')]].forEach(([x, lab, cells]) => {
          tx(ctx, lab, x + 72, 104, { size: 15, color: C.WHITE });
          matrix(ctx, x, 120, cells, { cw: 36, ch: 30, size: 14.5,
            color: (r, c) => r === 0 ? (c === 0 ? K.e : K.T) : r > c ? C.GREY_C : C.GREY_A,
            bg: (r, c) => (r >= 1 && c >= 1 && r <= c) ? K.U : null });
          ctx.save(); ctx.strokeStyle = K.U; ctx.lineWidth = 1.6; ctx.strokeRect(x + 36, 150, 108, 90); ctx.restore();
        });
        tx(ctx, `purple: M(${S_HAT}) and M(${T_HAT}) on W, upper-triangular by induction`, 245, 270, { size: 13.5, font: 'sans', color: K.U });
        rows(ctx, [
          [`Sv_{k} = a_{k}v_{1} + ${S_HAT}v_{k}`, K.T],
          [`Tv_{k} = b_{k}v_{1} + ${T_HAT}v_{k}`, K.T],
          ['both lie in span(v_{1}, ..., v_{k})', K.hi]], 245, 312, { dy: 36 });
      });

      // ---- right: the plane, V = span(v_1) + W with W = span((0.5, 1))
      fade(ctx, 0.55 + 0.45 * on(p, 2), () => {
        panel(ctx, 480, 52, 450, 420, { title: 'V = span(v_{1}) ⊕ W, Tv_{1} = 3v_{1}, Tw = v_{1} + 2w', color: K.U });
        Q.draw(ctx);
        line(ctx, Q, [0, 0], [1, 0], K.e, { width: 2.6 });
        line(ctx, Q, [0, 0], w0, K.U, { width: 2.6 });
        tx(ctx, 'span(v_{1})', Q.X(3.35), Q.Y(0) + 30, { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'W', Q.X(1.32) + 10, Q.Y(2.6) + 8, { size: 15, color: K.U, align: 'left' });
        band(ctx, Q.X(0), Q.Y(0), Q.X(3), Q.Y(0));
        pv(ctx, Q, [3, 0], K.e, { width: 2.8 });
        tx(ctx, 'Tv_{1} = 3v_{1}', Q.X(3) - 4, Q.Y(0) - 16, { size: 14.5, color: K.e, align: 'right' });
        pv(ctx, Q, [1, 0], K.e, { width: 3.4 });
        tx(ctx, 'v_{1}', Q.X(0.5), Q.Y(0) - 14, { size: 15, color: K.e });
        pv(ctx, Q, w0, K.v, { width: 3 });
        tx(ctx, 'w', Q.X(0.5) - 10, Q.Y(1) - 4, { size: 15, color: K.v, align: 'right' });
        fade(ctx, only(p, 2), () => {
          const x = [2.1, 1.2], px = [0.6, 1.2];
          pv(ctx, Q, x, K.v, { width: 2.6 });
          vec(ctx, Q.X(x[0]) - 4, Q.Y(x[1]), Q.X(px[0]) + 6, Q.Y(px[1]), K.T, { width: 2, dash: [5, 4], head: 8, u: clamp(p.st * 2 - 3) });
          dot(ctx, Q.X(px[0]), Q.Y(px[1]), K.T, 5);
          tx(ctx, '1.5v_{1} + 1.2w', Q.X(x[0]) + 8, Q.Y(x[1]) + 4, { size: 14.5, color: K.v, align: 'left' });
          tx(ctx, 'P(1.5v_{1} + 1.2w) = 1.2w', Q.X(0.78), Q.Y(px[1]) - 22, { size: 14.5, color: K.T, align: 'left' });
        });
        fade(ctx, on(p, 3), () => {
          pv(ctx, Q, [2, 2], K.w, { width: 2.8 });
          seg(ctx, Q.X(1), Q.Y(2), Q.X(2), Q.Y(2), K.T, { width: 2, dash: [5, 4] });
          dot(ctx, Q.X(1), Q.Y(2), K.U, 6);
          tx(ctx, 'Tw = (2, 2)', Q.X(2) + 8, Q.Y(2) + 4, { size: 14.5, color: K.w, align: 'left' });
          tx(ctx, `${T_HAT} w = 2w`, Q.X(1) - 10, Q.Y(2), { size: 14.5, color: K.U, align: 'right' });
          tx(ctx, 'a = 1', Q.X(1.55), Q.Y(2) - 12, { size: 14, color: K.T });
        });
        const rx = 705, ry = 404;
        fade(ctx, 1 - on(p, 2), () => rows(ctx, [['example: T = [[3, 1], [0, 2]], S = 2T - I', C.GREY_A], ['in the basis v_{1}, w; ST = TS', C.GREY_B, sans]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 2), () => rows(ctx, [['P moves along span(v_{1}) onto W', K.T, sans], ['(gold dashed arrow)', C.GREY_B, sans]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 3), () => rows(ctx, [[`Tw = v_{1} + 2w, so ${T_HAT}w = P(Tw) = 2w`, K.w], [`Sw = 2v_{1} + 3w, so ${S_HAT}w = 3w`, C.GREY_A]], rx, ry, { dy: 28 }));
        fade(ctx, only(p, 4), () => {
          tx(ctx, 'M(T) =', 560, 428, { size: 15, align: 'right' });
          matrix(ctx, 568, 402, [['3', '1'], ['0', '2']], { cw: 32, ch: 26, size: 15, color: (r, c) => r === c ? K.e : r > c ? C.GREY_C : K.T });
          tx(ctx, 'M(S) =', 740, 428, { size: 15, align: 'right' });
          matrix(ctx, 748, 402, [['5', '2'], ['0', '3']], { cw: 32, ch: 26, size: 15, color: (r, c) => r === c ? K.e : r > c ? C.GREY_C : K.T });
          tx(ctx, 'in v_{1}, w', 862, 428, { size: 14, color: C.GREY_B, align: 'left' });
        });
      });
    }, { st: 0 });
    const n = F.note(s, 'By 5.75, U is T-invariant; applying 5.19 to T|_{U} gives v_{1} ≠ 0 in U with Tv_{1} = μ v_{1}: a common eigenvector.');
    s.step('5.78 Two-line proof over C (dim V &gt; 0): by 5.19, S has an eigenvalue λ, so U = E(λ, S) ≠ {0}.', t => go(t, L, n, 0, 'By 5.75, U is T-invariant; applying 5.19 to T|_U gives v_1 ≠ 0 in U with Tv_1 = mu v_1: a common eigenvector.'));
    s.step('5.79 Bivariate polynomial check: D<sub>w</sub> and D<sub>z</sub> on P<sub>m</sub>(C<sup>2</sup>, C) are nilpotent (not diagonalizable when m ≥ 1), yet they commute.', t => go(t, L, n, 1, 'E(0, D_w) = polynomials in z alone; E(0, D_z) = polynomials in w alone; nonzero constants lie in both.'));
    s.step('5.80 Simultaneous upper-triangularization over C by induction on n = dim V (base n = 1 is immediate).', t => go(t, L, n, 2, 'Pick a common eigenvector v_1 (5.78), choose V = span(v_1) (+) W, and let P(av_1 + w) = w project onto W.'));
    s.step('5.80 Verify S^ w = P(Sw) and T^ w = P(Tw) commute on W: write Tw = a v<sub>1</sub> + T^ w; since v<sub>1</sub> is an eigenvector of S, P(S v<sub>1</sub>) = 0.', t => go(t, L, n, 3, '(S^ T^)w = P(S(Tw - a v_1)) = P(STw) = P(TSw) = (T^ S^)w.'));
    s.step('5.80 Inductive basis v<sub>2</sub>, …, v<sub>n</sub> of W makes S^ v<sub>k</sub>, T^ v<sub>k</sub> ∈ span(v<sub>2</sub>, …, v<sub>k</sub>)', t => go(t, L, n, 4, 'Then Sv_k = a_k v_1 + S^ v_k and Tv_k = b_k v_1 + T^ v_k lie in span(v_1, ..., v_k).'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 8: 5.81 and Ex 5E.10
  (function () {
    const id = 's-commuting-sum-product-spectra-581';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Section 5E (5.81, Ex 5E.10): eigenvalues of S + T and ST pair up slot by slot when ST = TS');
    // S = [[1, 2], [0, 3]], T = S^2 - 2S = [[-1, 4], [0, 3]]: alpha = (1, 3), beta = (-1, 3)
    const P = plane({ x: 500, y: 86, w: 410, h: 296, xr: [-2.6, 5.0], yr: [-2.4, 5.0], ticks: { x: [4], y: [2, 4] } });
    const NL = { x0: 70, x1: 420, a: -2, b: 10, y: 410 };
    const NX = v => NL.x0 + (v - NL.a) / (NL.b - NL.a) * (NL.x1 - NL.x0);
    const L = F.layer(s, (ctx, p) => {
      panel(ctx, 30, 52, 430, 420, { color: K.e });
      const showNL = on(p, 1) * (1 - on(p, 4));
      fade(ctx, showNL, () => {
        seg(ctx, NL.x0 - 6, NL.y, NL.x1 + 6, NL.y, C.GREY_C, { width: 1.4 });
        [-2, 0, 2, 4, 6, 8, 10].forEach(v => { seg(ctx, NX(v), NL.y - 4, NX(v), NL.y + 4, C.GREY_C, { width: 1.2 }); tx(ctx, String(v), NX(v), NL.y + 18, { size: 13, font: 'sans', color: C.GREY_C }); });
      });
      const ys = NL.y - 14;
      const mopt = (r, c) => r === c ? K.e : r > c ? C.GREY_C : C.GREY_A;
      fade(ctx, only(p, 0), () => {
        head(ctx, 'One basis makes M(S) and M(T) upper-triangular', 245, 72, K.e);
        tx(ctx, 'M(S)', 130, 104, { size: 15 }); matrix(ctx, 90, 118, [['1', '2'], ['0', '3']], { cw: 40, ch: 30, size: 15, color: mopt });
        tx(ctx, 'M(T)', 360, 104, { size: 15 }); matrix(ctx, 320, 118, [['-1', '4'], ['0', '3']], { cw: 40, ch: 30, size: 15, color: mopt });
        tx(ctx, 'slot 1', 287, 214, { size: 13, font: 'sans', color: C.GREY_B });
        tx(ctx, 'slot 2', 339, 214, { size: 13, font: 'sans', color: C.GREY_B });
        slots(ctx, 265, 228, ['1', '3'], { cw: 44, color: K.e });
        tx(ctx, 'diagonal of M(S):  α =', 252, 247, { size: 14.5, color: K.e, align: 'right' });
        slots(ctx, 265, 276, ['-1', '3'], { cw: 44, color: K.e });
        tx(ctx, 'diagonal of M(T):  β =', 252, 295, { size: 14.5, color: K.e, align: 'right' });
        ctx.save(); ctx.strokeStyle = K.hi; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
        ctx.strokeRect(261, 223, 52, 92); ctx.strokeRect(313, 223, 52, 92); ctx.restore();
        tx(ctx, 'slot k pairs α_{k} with β_{k}', 245, 348, { size: 14, font: 'sans', color: K.hi });
        tx(ctx, 'eig(S) = {1, 3},  eig(T) = {-1, 3}  (5.41)', 245, 384, { size: 14.5, color: K.e });
      });
      fade(ctx, only(p, 1), () => {
        head(ctx, 'M(S + T) = M(S) + M(T)', 245, 72, K.e);
        matrix(ctx, 205, 104, [['0', '6'], ['0', '6']], { cw: 40, ch: 30, size: 15, color: mopt });
        rows(ctx, [['diagonal: 1 + (-1) = 0,   3 + 3 = 6', K.e], ['eig(S + T) = {α_{1} + β_{1}, α_{2} + β_{2}} = {0, 6}', K.e], ['(5.41 applied to the upper-triangular sum)', C.GREY_B, sans]], 245, 212, { dy: 36 });
        [0, 6].forEach(v => dot(ctx, NX(v), ys, K.e, 6.5));
      });
      fade(ctx, only(p, 2), () => {
        head(ctx, 'M(ST) = M(S)M(T)', 245, 72, K.e);
        matrix(ctx, 205, 104, [['-1', '10'], ['0', '9']], { cw: 40, ch: 30, size: 15, color: mopt });
        rows(ctx, [['diagonal: 1 · (-1) = -1,   3 · 3 = 9', K.e], ['eig(ST) = {α_{1}β_{1}, α_{2}β_{2}} = {-1, 9}', K.e], ['(products of upper-triangular matrices, Ex 5C.2)', C.GREY_B, sans]], 245, 212, { dy: 36 });
        [-1, 9].forEach(v => dot(ctx, NX(v), ys, K.e, 6.5));
      });
      fade(ctx, only(p, 3), () => {
        head(ctx, 'Only matched slots count', 245, 72, K.bad);
        rows(ctx, [
          ['α_{1} + β_{2} = 1 + 3 = 4', K.bad],
          ['α_{2} + β_{1} = 3 + (-1) = 2', K.bad],
          ['neither is an eigenvalue of S + T = [[0, 6], [0, 6]]', C.GREY_A, sans],
          ['without ST = TS: S = [[0, 1], [0, 0]], T = S^{t}', K.T, sans],
          ['eig(S) = eig(T) = {0}, yet eig(S + T) = {1, -1}', K.bad, sans]], 245, 116, { dy: 40 });
        [0, 6].forEach(v => dot(ctx, NX(v), ys, K.e, 6.5));
        [2, 4].forEach(v => cross(ctx, NX(v), ys, 6, K.bad));
      });
      fade(ctx, only(p, 4), () => {
        head(ctx, 'Ex 5E.10: over R the theorem fails', 245, 72, K.bad);
        rows(ctx, [
          ['S(x, y) = (-y, x): rotation by 90°', K.T],
          ['T = -S: rotation by -90°', K.T],
          ['ST = TS = -S^{2} = I', K.s],
          ['eig(S) = eig(T) = ∅ over R', K.bad],
          ['S + T = 0 has eigenvalue 0', K.e],
          ['ST = I has eigenvalue 1', K.e],
          ['0 and 1 are sums or products of nothing', C.GREY_B, sans]], 245, 112, { dy: 46 });
      });

      // ---- right: the plane
      panel(ctx, 480, 52, 450, 420, { color: K.e });
      const ttl = ['Common eigenvectors v_{a} = (1.2, 0), v_{b} = (0.5, 0.5)', 'S + T on the common eigenvectors', 'ST on the common eigenvectors', 'S = [[0, 1], [0, 0]], T = S^{t}: S + T swaps x, y', 'S(x, y) = (-y, x), T = -S on R^{2}'];
      ttl.forEach((t, i) => fade(ctx, only(p, i), () => head(ctx, t, 705, 72, i >= 3 ? K.bad : K.e)));
      P.draw(ctx);
      const O = [P.X(0), P.Y(0)], va = [1.2, 0], vb = [0.5, 0.5];
      fade(ctx, 1 - on(p, 3), () => {
        line(ctx, P, [0, 0], [1, 0], K.U, { width: 2.4 });
        line(ctx, P, [0, 0], [1, 1], K.U, { width: 2.4 });
        fade(ctx, only(p, 0), () => {
          band(ctx, ...O, P.X(-1.2), P.Y(0)); pv(ctx, P, [-1.2, 0], K.e, { width: 2.6 });
          band(ctx, ...O, P.X(1.5), P.Y(1.5)); pv(ctx, P, [1.5, 1.5], K.e, { width: 2.6 });
          dot(ctx, P.X(1.2), P.Y(0), K.e, 10, { hollow: true });
          tx(ctx, 'Tv_{a} = -v_{a}', P.X(-1.2), P.Y(0) - 16, { size: 14, color: K.e });
          tx(ctx, 'Sv_{a} = v_{a}', P.X(1.0), P.Y(0) + 26, { size: 14, color: K.e, align: 'left' });
          tx(ctx, 'Sv_{b} = Tv_{b} = 3v_{b}', P.X(1.5) + 10, P.Y(1.5) + 4, { size: 14, color: K.e, align: 'left' });
        });
        fade(ctx, only(p, 1), () => {
          band(ctx, ...O, P.X(3), P.Y(3)); pv(ctx, P, [3, 3], K.e, { width: 2.8, u: clamp(p.st * 2 - 1) });
          dot(ctx, ...O, K.hi, 6);
          tx(ctx, '(S + T)v_{a} = 0 = 0v_{a}', P.X(0.25), P.Y(-0.95), { size: 14, color: K.hi, align: 'left' });
          tx(ctx, '(S + T)v_{b} = 6v_{b} = (3, 3)', P.X(3) - 4, P.Y(3) - 18, { size: 14, color: K.e, align: 'right' });
        });
        fade(ctx, only(p, 2), () => {
          band(ctx, ...O, P.X(4.5), P.Y(4.5)); pv(ctx, P, [4.5, 4.5], K.e, { width: 2.8, u: clamp(p.st * 2 - 3) });
          band(ctx, ...O, P.X(-1.2), P.Y(0)); pv(ctx, P, [-1.2, 0], K.e, { width: 2.6 });
          tx(ctx, 'STv_{a} = -v_{a}', P.X(-1.2), P.Y(0) - 16, { size: 14, color: K.e });
          tx(ctx, 'STv_{b} = 9v_{b} = (4.5, 4.5)', P.X(4.5) - 6, P.Y(4.5) - 4, { size: 14, color: K.e, align: 'right' });
        });
        pv(ctx, P, va, K.v, { width: 3.2 }); pv(ctx, P, vb, K.v, { width: 3.2 });
        tx(ctx, 'v_{a}', P.X(0.7), P.Y(0) - 13, { size: 15, color: K.v });
        tx(ctx, 'v_{b}', P.X(0.5) - 8, P.Y(0.5) - 6, { size: 15, color: K.v, align: 'right' });
      });
      fade(ctx, only(p, 3), () => {
        line(ctx, P, [0, 0], [1, 1], K.U, { width: 2.4 });
        line(ctx, P, [0, 0], [1, -1], K.U, { width: 2.4 });
        band(ctx, ...O, P.X(2), P.Y(2)); pv(ctx, P, [2, 2], K.e, { width: 3 });
        pv(ctx, P, [1.5, -1.5], K.v, { width: 2.8 });
        band(ctx, ...O, P.X(-1.5), P.Y(1.5)); pv(ctx, P, [-1.5, 1.5], K.e, { width: 2.8 });
        dot(ctx, P.X(2), P.Y(2), K.e, 10, { hollow: true });
        tx(ctx, '(2, 2), λ = 1', P.X(2) + 14, P.Y(2) + 6, { size: 14, color: K.e, align: 'left' });
        tx(ctx, '(1.5, -1.5)', P.X(1.5) + 10, P.Y(-1.5), { size: 14, color: K.v, align: 'left' });
        tx(ctx, '(-1.5, 1.5)', P.X(-1.0), P.Y(0.8), { size: 14, color: K.e, align: 'right' });
        tx(ctx, 'λ = -1', P.X(-1.0), P.Y(0.38), { size: 14, color: K.e, align: 'right' });
      });
      fade(ctx, only(p, 4), () => {
        const v = [2, 1], Sv = [-1, 2], Tv = [1, -2];
        pv(ctx, P, Sv, K.w, { width: 2.6 }); pv(ctx, P, Tv, K.w, { width: 2.6 });
        pv(ctx, P, v, K.v, { width: 3 });
        dot(ctx, P.X(2), P.Y(1), K.e, 11, { hollow: true });
        bow(ctx, P.X(1.95) - 4, P.Y(1.15) - 8, P.X(-0.85), P.Y(2.05), K.T, { bend: 40, width: 2 });
        bow(ctx, P.X(2.1), P.Y(0.8) + 6, P.X(1.15), P.Y(-1.9), K.T, { bend: -40, width: 2 });
        tx(ctx, 'v = STv', P.X(2) + 14, P.Y(1) + 18, { size: 14.5, color: K.e, align: 'left' });
        tx(ctx, 'Sv', P.X(-1) - 8, P.Y(2), { size: 14.5, color: K.w, align: 'right' });
        tx(ctx, 'Tv', P.X(1) + 8, P.Y(-2) + 4, { size: 14.5, color: K.w, align: 'left' });
        dot(ctx, ...O, K.hi, 6);
        tx(ctx, '(S + T)v = 0', P.X(-0.2), P.Y(-0.5), { size: 14, color: K.hi, align: 'right' });
      });
      const rx = 705, ry = 408;
      fade(ctx, only(p, 0), () => rows(ctx, [['S = [[1, 2], [0, 3]],  T = S^{2} - 2S = [[-1, 4], [0, 3]]', C.GREY_A, { size: 13.5 }], ['ST = TS: both keep the two purple lines', K.s, sans]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 1), () => rows(ctx, [['eigenvalues 0 and 6 = matched sums', K.e, sans]], rx, ry + 14));
      fade(ctx, only(p, 2), () => rows(ctx, [['eigenvalues -1 and 9 = matched products', K.e, sans]], rx, ry + 14));
      fade(ctx, only(p, 3), () => rows(ctx, [['eig(S + T) = {1, -1}, though eig(S) = eig(T) = {0}', K.e, sans], ['ST ≠ TS, and the pairing of 5.81 breaks down', K.bad, sans]], rx, ry, { dy: 28 }));
      fade(ctx, only(p, 4), () => rows(ctx, [['S and T turn every line: no real eigenvector', K.bad, sans], ['yet ST = I keeps every vector (pink ring)', K.e, sans]], rx, ry, { dy: 28 }));
    }, { st: 0 });
    const n = F.note(s, 'Let α_{1}, …, α_{n} be the diagonal of M(S) (= eig(S)) and β_{1}, …, β_{n} the diagonal of M(T).');
    s.step('5.81 Step 1: Over F = C with ST = TS, choose a basis v<sub>1</sub>, …, v<sub>n</sub> in which both M(S) and M(T) are upper-triangular (5.80).', t => go(t, L, n, 0, 'Let alpha_1, ..., alpha_n be the diagonal of M(S) (= eig(S)) and beta_1, ..., beta_n the diagonal of M(T).'));
    s.step('5.81 Step 2: By Ex 5C.2(a), M(S + T) = M(S) + M(T) is upper-triangular with diagonal α<sub>1</sub> + β<sub>1</sub>, …, α<sub>n</sub> + β<sub>n</sub>.', t => go(t, L, n, 1, 'By Theorem 5.41, every eigenvalue of S + T equals alpha_k + beta_k for some k.'));
    s.step('5.81 Step 3: By Ex 5C.2(b), M(ST) = M(S)M(T) is upper-triangular with diagonal α<sub>1</sub>*β<sub>1</sub>, …, α<sub>n</sub>*β<sub>n</sub>.', t => go(t, L, n, 2, 'By Theorem 5.41, every eigenvalue of ST equals alpha_k * beta_k for some k.'));
    s.step('Caution: a sum α<sub>j</sub> + β<sub>k</sub> with j ≠ k need not be an eigenvalue of S + T: only matched diagonal slots count.', t => go(t, L, n, 3, 'When ST ≠ TS, 5.81 can fail: S = [[0,1],[0,0]] and T = S^t have eig = {0}, yet S + T has eigenvalue 1.'));
    s.step('Ex 5E.10 Sharpness of F = C: on R<sup>2</sup>, let S(x,y) = (−y,x) and T = −S (so ST = TS = I)', t => go(t, L, n, 4, 'Over R, eig(S) = eig(T) = empty, yet S + T = 0 has eigenvalue 0 and ST = I has eigenvalue 1.'));
    s.done();
  })();

  // ---------------------------------------------------------------- Scene 9: Ex 5D.21 and 5D.15
  (function () {
    const id = 's-fibonacci-golden-ratio-front-cover-5d21';
    if (!document.getElementById(id)) return;
    const s = new Scene('#' + id);
    F.title(s, 'Exercises 5D.21 and 5D.15: the Fibonacci formula from an eigenbasis, and a root-free test');
    const phi = (1 + Math.sqrt(5)) / 2, psi = (1 - Math.sqrt(5)) / 2, r5 = Math.sqrt(5);
    const P = plane({ x: 44, y: 86, w: 402, h: 376, xr: [-1.7, 8.9], yr: [-1.4, 9.2], ticks: { x: [1, 2, 3, 5, 8], y: [1, 2, 3, 5, 8] } });
    const G = plane({ x: 60, y: 92, w: 370, h: 300, xr: [-2.3, 2.3], yr: [-9, 12], equal: false, ticks: { x: [-2, -1, 1, 2], y: [-5, 5, 10] } });
    const orbit = [[0, 1], [1, 1], [1, 2], [2, 3], [3, 5], [5, 8]];
    const fib = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34];
    const L = F.layer(s, (ctx, p) => {
      const aP = 1 - on(p, 3);
      panel(ctx, 30, 52, 430, 420, { color: aP > 0.5 ? K.e : K.p });
      // ---- left, views 0-2: the plane
      fade(ctx, aP, () => {
        head(ctx, 'T(x, y) = (y, x + y) on R^{2}', 245, 72, K.e);
        P.draw(ctx);
        const O = [P.X(0), P.Y(0)];
        line(ctx, P, [0, 0], [1, phi], K.U, { width: 2.4 });
        line(ctx, P, [0, 0], [1, psi], K.U, { width: 2.4 });
        tx(ctx, 'E(φ, T)', P.X(9.2 / phi) + 8, P.Y(9.0), { size: 14.5, color: K.U, align: 'left' });
        tx(ctx, 'E(ψ, T)', P.X(2.4), P.Y(-1.1), { size: 14.5, color: K.U, align: 'left' });
        // the orbit (F_n, F_{n+1})
        fade(ctx, 1 - 0.5 * only(p, 1), () => {
          orbit.forEach((q, k) => {
            if (k) bow(ctx, P.X(orbit[k - 1][0]) + 3, P.Y(orbit[k - 1][1]) - 3, P.X(q[0]) - 3, P.Y(q[1]) + 5, K.T, { bend: k < 3 ? 10 : 16, width: 1.6, head: 7, dash: [4, 3] });
            dot(ctx, P.X(q[0]), P.Y(q[1]), K.v, 5.5);
          });
          tx(ctx, '(0, 1)', P.X(0) - 8, P.Y(1) - 4, { size: 14, color: K.v, align: 'right' });
          tx(ctx, 'T^{5}(0, 1) = (5, 8)', P.X(5) - 10, P.Y(8) + 4, { size: 14.5, color: K.v, align: 'right' });
          tx(ctx, '(2, 3)', P.X(2) + 10, P.Y(3) + 6, { size: 14, color: K.v, align: 'left' });
          tx(ctx, '(3, 5)', P.X(3) + 10, P.Y(5) + 6, { size: 14, color: K.v, align: 'left' });
        });
        // eigenvectors stay on their lines
        band(ctx, ...O, P.X(phi), P.Y(phi * phi)); pv(ctx, P, [phi, phi * phi], K.e, { width: 2.6 });
        band(ctx, ...O, P.X(psi), P.Y(psi * psi)); pv(ctx, P, [psi, psi * psi], K.e, { width: 2.6 });
        pv(ctx, P, [1, phi], K.e, { width: 3.4 }); pv(ctx, P, [1, psi], K.e, { width: 3.4 });
        tx(ctx, 'v_{1}', P.X(1) + 8, P.Y(phi) + 6, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'Tv_{1}', P.X(phi) + 9, P.Y(phi * phi) + 10, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'v_{2}', P.X(1) + 8, P.Y(psi) + 4, { size: 14, color: K.e, align: 'left' });
        tx(ctx, 'Tv_{2}', P.X(psi) - 2, P.Y(0) + 17, { size: 14, color: K.e, align: 'right' });
        rows(ctx, [['v_{1} = (1, φ),  Tv_{1} = φv_{1}', K.e, { size: 14, align: 'right' }],
          ['v_{2} = (1, ψ),  Tv_{2} = ψv_{2}', K.e, { size: 14, align: 'right' }]], P.X(8.7), P.Y(2.2), { dy: 24 });
        // (0, 1) = v_1/sqrt5 - v_2/sqrt5, and the phi^5 part of T^5(0, 1)
        fade(ctx, only(p, 1), () => {
          const a = [1 / r5, phi / r5], b = [-1 / r5, -psi / r5];
          seg(ctx, P.X(a[0]), P.Y(a[1]), P.X(0), P.Y(1), C.GREY_B, { width: 1.4, dash: [4, 4] });
          seg(ctx, P.X(b[0]), P.Y(b[1]), P.X(0), P.Y(1), C.GREY_B, { width: 1.4, dash: [4, 4] });
          pv(ctx, P, a, K.hi, { width: 2.6, head: 8 }); pv(ctx, P, b, K.hi, { width: 2.6, head: 8 });
          pv(ctx, P, [0, 1], K.v, { width: 3 });
          const c5 = phi ** 5 / r5;
          band(ctx, ...O, P.X(c5), P.Y(c5 * phi));
          pv(ctx, P, [c5, c5 * phi], K.e, { width: 2.4, dash: [6, 4], u: clamp(p.st * 2 - 1) });
          tx(ctx, 'φ^{5}v_{1}/√5 = (4.96, 8.02)', P.X(c5) + 8, P.Y(c5 * phi) + 22, { size: 14, color: K.e, align: 'left' });
        });
      });
      // ---- left, views 3-4: the graph of p(x) = x^5 - 6x + 3
      fade(ctx, on(p, 3), () => {
        head(ctx, 'p(x) = x^{5} - 6x + 3 and its derivative', 245, 72, K.p);
        G.draw(ctx);
        curve(ctx, G, x => x ** 5 - 6 * x + 3, -2.3, 2.3, K.p, { width: 2.8 });
        curve(ctx, G, x => 5 * x ** 4 - 6, -2.3, 2.3, K.p, { width: 1.6, dash: [6, 5] });
        curve(ctx, G, x => 3 * (x - 1) ** 2 * (x + 1), -2.3, 2.3, K.bad, { width: 1.8, dash: [3, 4] });
        [-1.6709, 0.5055, 1.4016].forEach(r => dot(ctx, G.X(r), G.Y(0), K.e, 6));
        dot(ctx, G.X(1), G.Y(0), K.bad, 9, { hollow: true });
        tx(ctx, 'p', G.X(2.0) + 12, G.Y(10), { size: 15, color: K.p, align: 'left' });
        tx(ctx, "p'", G.X(-1.65) - 6, G.Y(10), { size: 15, color: K.p, align: 'right' });
        tx(ctx, 'r = 3(x - 1)^{2}(x + 1)', G.X(2.25), G.Y(-7.9), { size: 14, color: K.bad, align: 'right' });
        rows(ctx, [
          ['p crosses 0 at 3 real zeros; 2 more are -0.118 ± 1.587i', K.e, { size: 13.5 }],
          ["red: a double zero at 1 is a common zero of r and r'", K.bad, { size: 13.5, font: 'sans' }]], 245, 418, { dy: 28 });
      });

      // ---- right
      panel(ctx, 480, 52, 450, 420, { color: K.e });
      fade(ctx, only(p, 0), () => {
        head(ctx, 'Front cover of the book: Fibonacci by an operator', 705, 72, K.e);
        tx(ctx, 'M(T) =', 640, 132, { size: 15, align: 'right' });
        matrix(ctx, 648, 104, [['0', '1'], ['1', '1']], { cw: 36, ch: 28, size: 15 });
        tx(ctx, 'n', 560, 186, { size: 14.5, color: C.GREY_B }); tx(ctx, 'T^{n}(0, 1)', 680, 186, { size: 14.5, color: C.GREY_B });
        orbit.forEach((q, k) => {
          tx(ctx, String(k), 560, 214 + k * 24, { size: 14.5, color: C.GREY_A });
          tx(ctx, `(${q[0]}, ${q[1]}) = (F_{${k}}, F_{${k + 1}})`, 680, 214 + k * 24, { size: 14.5, color: K.v });
        });
        rows(ctx, [['minpoly(T) = z^{2} - z - 1', K.p], ['φ = 1.618..., ψ = -0.618...: distinct real zeros', K.e, { size: 14 }]], 705, 380, { dy: 30 });
      });
      fade(ctx, only(p, 1), () => {
        head(ctx, 'Decompose (0, 1) in the eigenbasis', 705, 72, K.e);
        rows(ctx, [
          ['(0, 1) = ((1, φ) - (1, ψ))/√5', K.hi],
          ['T^{n} scales (1, φ) by φ^{n} and (1, ψ) by ψ^{n}', K.e, sans],
          ['T^{n}(0, 1) = (φ^{n}(1, φ) - ψ^{n}(1, ψ))/√5', K.e],
          ['first coordinate:', C.GREY_A, sans],
          ['F_{n} = (φ^{n} - ψ^{n})/√5', K.s, { size: 17 }],
          ['n = 5: (11.090 + 0.090)/√5 = 5', C.GREY_A]], 705, 116, { dy: 46 });
      });
      fade(ctx, only(p, 2), () => {
        head(ctx, 'F_{n} is the integer closest to φ^{n}/√5', 705, 72, K.e);
        const cx = [540, 640, 720], y0 = 104;
        ['n', 'φ^{n}/√5', 'F_{n}'].forEach((h, i) => tx(ctx, h, cx[i], y0, { size: 14.5, color: C.GREY_B }));
        tx(ctx, 'error |ψ|^{n}/√5', 840, y0, { size: 14, color: C.GREY_B });
        const bx = 780, bw = 120;
        seg(ctx, bx + bw / 2, y0 + 14, bx + bw / 2, y0 + 14 + 10 * 25, K.bad, { width: 1.4, dash: [4, 4] });
        tx(ctx, '1/2', bx + bw / 2, y0 + 14 + 10 * 25 + 12, { size: 13, color: K.bad });
        for (let k = 0; k <= 9; k++) {
          const y = y0 + 26 + k * 25, ap = phi ** k / r5, err = Math.abs(psi) ** k / r5;
          tx(ctx, String(k), cx[0], y, { size: 14.5, color: C.GREY_A });
          tx(ctx, ap.toFixed(3), cx[1], y, { size: 14.5, color: K.e });
          tx(ctx, String(fib[k]), cx[2], y, { size: 14.5, color: K.s });
          ctx.save(); ctx.globalAlpha *= 0.6; ctx.fillStyle = K.hi; ctx.fillRect(bx, y - 7, bw * err, 14); ctx.restore();
        }
        tx(ctx, '|ψ| < 1, so every error is below 1/2', 705, 400, { size: 14, font: 'sans', color: K.hi });
      });
      fade(ctx, only(p, 3), () => {
        head(ctx, '5D.15: test for diagonalizability over C', 705, 72, K.p);
        rows(ctx, [
          ['5.62: T diagonalizable  <=>', C.GREY_A, sans],
          ['p = minpoly(T) has no factor (z - λ)^{2}', K.p],
          ['(z - λ)^{2} divides p  <=>  p(λ) = p\'(λ) = 0', K.bad],
          ['so: T diagonalizable  <=>  gcd(p, p\') = 1', K.s],
          ['no root of p has to be found', C.GREY_B, sans]], 705, 124, { dy: 52 });
      });
      fade(ctx, only(p, 4), () => {
        head(ctx, 'Euclid on p = z^{5} - 6z + 3, p\' = 5z^{4} - 6', 705, 72, K.p);
        rows(ctx, [
          ["1.  p = (z/5)p' + r_{1},   r_{1} = -24z/5 + 3", K.p],
          ["2.  p' = q_{2}r_{1} + r_{2},   r_{2} = -21451/4096", K.p],
          ['3.  r_{1} = q_{3}r_{2} + 0', K.p],
          ['last nonzero remainder: a constant', C.GREY_A, sans],
          ["so gcd(p, p') = 1: 5 distinct zeros", K.s],
          ['T with minpoly 3 - 6z + z^{5} is diagonalizable', K.e, sans]], 705, 120, { dy: 48 });
      });
    }, { st: 0 });
    const n = F.note(s, 'minpoly(T) = z^{2} − z − 1 has two distinct real zeros φ = (1 + √(5))/2 and ψ = (1 − √(5))/2.');
    s.step('5D.21(a)-(b) Front-cover payoff promised on Book p. 132: T(x,y) = (y, x+y) satisfies T<sup>n</sup>(0, 1) = (F<sub>n</sub>, F<sub>n+1</sub>) for every n ≥ 0.', t => go(t, L, n, 0, 'minpoly(T) = z^2 - z - 1 has two distinct real zeros phi = (1 + sqrt(5))/2 and psi = (1 - sqrt(5))/2.'));
    s.step('5D.21(c)-(d) Eigenvectors v<sub>1</sub> = (1, φ) and v<sub>2</sub> = (1, ψ) decompose (0, 1) = ((1, φ) − (1, ψ))/√(5).', t => go(t, L, n, 1, 'Applying T^n gives T^n(0, 1) = (phi^n(1, phi) - psi^n(1, psi))/sqrt(5) -> F_n = (phi^n - psi^n)/sqrt(5).'));
    s.step('5D.21(e) Closest-integer miracle: |ψ| = (√(5) − 1)/2 ≈ 0.618 &lt; 1, so |ψ|<sup>n</sup> / √(5) &lt; 1/2 for every n ≥ 0.', t => go(t, L, n, 2, 'Because |F_n - phi^n/sqrt(5)| < 1/2 for every n >= 0, F_n is the integer closest to phi^n/sqrt(5).'));
    s.step('5D.15 How to test diagonalizability over C in degree ≥ 5 without numerically approximating roots.', t => go(t, L, n, 3, 'By 5.62, T is diagonalizable iff p = minpoly(T) has no repeated factor (z - lambda)^2.'));
    s.step('5D.15 By Exercise 4.8, p has distinct zeros iff p and p′ share no common zero iff the monic gcd(p, p′) equals 1.', t => go(t, L, n, 4, 'Euclidean polynomial GCD over Q proves 3 - 6z + z^5 is diagonalizable in 3 division steps, with no root finding.'));
    s.done();
  })();
})();
