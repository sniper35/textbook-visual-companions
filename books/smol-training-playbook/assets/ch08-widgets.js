/* Interactive SVG widgets for The Smol Training Playbook, Chapter 8.
 *   #w-pref-losses   DPO, IPO, APO-zero, and APO-down loss and 2D gradient displacement explorer
 *   #w-grpo-overlong GRPO group-relative advantages, PPO clipping, and DAPO overlong penalty ramp
 *
 * Exact mathematical parity with code/ch08_examples.py and window.CH08.
 * Every colored SVG <text> sets inline style="fill: ..." to override companion.css line 218.
 */
(function () {
  'use strict';

  const COL = {
    bg: '#0b0d12',
    panel: '#10141c',
    grid: '#1d222c',
    axis: '#6d6b63',
    fg: '#ece8dd',
    muted: '#a39f91',
    base: '#58C4DD',
    cand: '#5CD0B3',
    lr: '#F0AC5F',
    loss: '#FF862F',
    spike: '#FC6255',
    ok: '#83C167',
    data: '#9A72AC',
    pref: '#FF729F',
    hi: '#F4D345',
  };

  function sigmoid(x) {
    if (x >= 0) {
      const e = Math.exp(-x);
      return 1 / (1 + e);
    }
    const e = Math.exp(x);
    return e / (1 + e);
  }

  function logsigmoid(x) {
    if (x >= 0) return -Math.log1p(Math.exp(-x));
    return x - Math.log1p(Math.exp(x));
  }

  function sigPrime(x) {
    const s = sigmoid(x);
    return s * (1 - s);
  }

  // Exact parity with code/ch08_examples.py: preference_loss()
  function evalPref(dc, dr, beta, kind) {
    const m = dc - dr;
    const lc = dc / beta;
    const lr = dr / beta;
    if (kind === 'dpo') {
      const g = sigmoid(-m);
      return { loss: -logsigmoid(m), gC: -g, gR: g };
    }
    if (kind === 'ipo') {
      const diff = (lc - lr) - 1 / (2 * beta);
      const gd = (2 / beta) * diff;
      return { loss: diff * diff, gC: gd, gR: -gd };
    }
    if (kind === 'apo_zero') {
      return {
        loss: -sigmoid(dc) + sigmoid(dr),
        gC: -sigPrime(dc),
        gR: sigPrime(dr),
      };
    }
    // apo_down
    const sm = sigPrime(m);
    return {
      loss: sigmoid(dc) - sigmoid(m),
      gC: sigPrime(dc) - sm,
      gR: sm,
    };
  }

  // Exact parity with code/ch08_examples.py: overlong_penalty()
  function overlongPenalty(len, lMax, lCache) {
    const start = lMax - lCache;
    if (len <= start) return 0;
    if (len <= lMax) return (start - len) / lCache;
    return -1;
  }

  function setBtnGroup(btns, activeVal) {
    btns.forEach(b => {
      const on = b.dataset.val === String(activeVal);
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  const LOSS_META = {
    dpo: { label: 'DPO', color: COL.base, note: 'Purely relative margin m = Δc − Δr: chosen and rejected pushes stay equal in magnitude.' },
    ipo: { label: 'IPO', color: COL.pref, note: 'Quadratic target on unscaled log-ratio gap equal to 1/(2β); gradient flips sign past target.' },
    apo_zero: { label: 'APO-zero', color: COL.cand, note: 'Independently pulls Δc upward and Δr downward, anchoring strong chosen answers above SFT.' },
    apo_down: { label: 'APO-down', color: COL.data, note: 'Anchors both chosen and rejected downward when even chosen outputs fall below the policy.' },
  };

  // ------------------------------------------------------------------ Widget 1: #w-pref-losses
  (function () {
    const host = document.getElementById('w-pref-losses');
    if (!host) return;

    const state = {
      loss: 'apo_zero',
      beta: 0.10,
      lc: -1.5,
      lr: -3.0,
    };

    host.innerHTML =
      '<div class="controls">' +
        '<div class="ctrl-grid">' +
          '<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between">' +
            '<div class="btn-row" id="wpl-loss">' +
              '<button type="button" data-val="dpo">DPO</button>' +
              '<button type="button" data-val="ipo">IPO</button>' +
              '<button type="button" data-val="apo_zero">APO-zero</button>' +
              '<button type="button" data-val="apo_down">APO-down</button>' +
            '</div>' +
            '<div class="btn-row" id="wpl-presets">' +
              '<button type="button" data-val="origin">Origin</button>' +
              '<button type="button" data-val="displaced">Displaced</button>' +
              '<button type="button" data-val="sat">Saturated</button>' +
              '<button type="button" data-val="weak">Weak c</button>' +
            '</div>' +
          '</div>' +
          '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px 18px">' +
            '<label><span>β (KL scale): <b id="wpl-beta-v">0.10</b></span>' +
              '<input id="wpl-beta" type="range" min="0.05" max="0.50" step="0.01" value="0.10"></label>' +
            '<label><span>Chosen log(π/π<sub>ref</sub>): <b id="wpl-lc-v">-1.5</b></span>' +
              '<input id="wpl-lc" type="range" min="-4.0" max="4.0" step="0.1" value="-1.5"></label>' +
            '<label><span>Rejected log(π/π<sub>ref</sub>): <b id="wpl-lr-v">-3.0</b></span>' +
              '<input id="wpl-lr" type="range" min="-4.0" max="4.0" step="0.1" value="-3.0"></label>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="scroll"><svg id="wpl-svg" viewBox="0 0 880 326" width="100%" style="display:block;min-width:680px;background:#0b0d12;border-radius:8px;border:1px solid #262c38" role="img" aria-label="Preference loss cross-section and 2D gradient displacement field"></svg></div>' +
      '<div class="readout" id="wpl-out"></div>' +
      '<figcaption><b>Explore</b>Switch between DPO, IPO, APO-zero, and APO-down to inspect the exact loss <i>L</i>(Δ<sub><i>c</i></sub>, Δ<sub><i>r</i></sub>) and negative-gradient field (−∂<i>L</i>/∂Δ<sub><i>c</i></sub>, −∂<i>L</i>/∂Δ<sub><i>r</i></sub>) matching <code>code/ch08_examples.py</code>.</figcaption>';

    const svg = host.querySelector('#wpl-svg');
    const out = host.querySelector('#wpl-out');
    const lossBtns = Array.from(host.querySelectorAll('#wpl-loss button'));
    const preBtns = Array.from(host.querySelectorAll('#wpl-presets button'));
    const sBeta = host.querySelector('#wpl-beta');
    const sLc = host.querySelector('#wpl-lc');
    const sLr = host.querySelector('#wpl-lr');
    const vBeta = host.querySelector('#wpl-beta-v');
    const vLc = host.querySelector('#wpl-lc-v');
    const vLr = host.querySelector('#wpl-lr-v');

    function render() {
      setBtnGroup(lossBtns, state.loss);
      vBeta.textContent = state.beta.toFixed(2);
      vLc.textContent = state.lc.toFixed(1);
      vLr.textContent = state.lr.toFixed(1);
      sBeta.value = String(state.beta);
      sLc.value = String(state.lc);
      sLr.value = String(state.lr);

      const meta = LOSS_META[state.loss];
      const dcCur = state.beta * state.lc;
      const drCur = state.beta * state.lr;
      const cur = evalPref(dcCur, drCur, state.beta, state.loss);
      const all = ['dpo', 'ipo', 'apo_zero', 'apo_down'].map(k => ({ k, ...LOSS_META[k], r: evalPref(dcCur, drCur, state.beta, k) }));

      // Left SVG panel: Loss slice L(dc, drCur) across dc in [-2, 2]
      const lx = 58, ly = 44, lw = 350, lh = 224;
      const samples = [];
      let yMin = Infinity, yMax = -Infinity;
      for (let i = 0; i <= 80; i++) {
        const dc = -2.0 + 4.0 * i / 80;
        const lv = evalPref(dc, drCur, state.beta, state.loss).loss;
        samples.push([dc, lv]);
        if (lv < yMin) yMin = lv;
        if (lv > yMax) yMax = lv;
      }
      const pad = Math.max(0.15, (yMax - yMin) * 0.12);
      yMin -= pad;
      yMax += pad;
      const Xl = v => lx + (v + 2.0) / 4.0 * lw;
      const Yl = v => ly + lh - (v - yMin) / (yMax - yMin) * lh;
      const pathD = samples.map((p, i) => `${i === 0 ? 'M' : 'L'}${Xl(p[0]).toFixed(1)},${Yl(p[1]).toFixed(1)}`).join(' ');

      const curDcCl = Math.max(-2.0, Math.min(2.0, dcCur));
      const curLv = evalPref(curDcCl, drCur, state.beta, state.loss).loss;
      const cxL = Xl(curDcCl), cyL = Yl(curLv);
      const slopeLen = 0.35;
      const slG = evalPref(curDcCl, drCur, state.beta, state.loss).gC;
      const tx2 = Xl(Math.max(-2, Math.min(2, curDcCl + slopeLen)));
      const ty2 = Yl(Math.max(yMin, Math.min(yMax, curLv + slG * slopeLen)));

      const yTicks = [yMin + pad, (yMin + yMax) / 2, yMax - pad];

      let leftSvg = '';
      leftSvg += `<text x="${lx + lw / 2}" y="24" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">${meta.label} slice L(Δ<tspan dy="3" font-size="10">c</tspan><tspan dy="-3">, Δ</tspan><tspan dy="3" font-size="10">r</tspan><tspan dy="-3">=${drCur.toFixed(2)})</tspan></text>`;
      leftSvg += `<rect x="${lx}" y="${ly}" width="${lw}" height="${lh}" fill="#10141c" stroke="${COL.grid}" stroke-width="1"/>`;
      // Shade displacement region dc < 0
      leftSvg += `<rect x="${lx}" y="${ly}" width="${Xl(0) - lx}" height="${lh}" fill="${COL.spike}" fill-opacity="0.06"/>`;
      leftSvg += `<line x1="${Xl(0)}" y1="${ly}" x2="${Xl(0)}" y2="${ly + lh}" stroke="${COL.axis}" stroke-dasharray="4 4" stroke-width="1"/>`;
      yTicks.forEach(t => {
        const py = Yl(t);
        leftSvg += `<line x1="${lx}" y1="${py.toFixed(1)}" x2="${lx + lw}" y2="${py.toFixed(1)}" stroke="${COL.grid}" stroke-width="1"/>`;
        leftSvg += `<text x="${lx - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${t.toFixed(2)}</text>`;
      });
      [-2, -1, 0, 1, 2].forEach(xv => {
        const px = Xl(xv);
        leftSvg += `<text x="${px.toFixed(1)}" y="${ly + lh + 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${xv.toFixed(0)}</text>`;
      });
      leftSvg += `<text x="${lx + lw / 2}" y="${ly + lh + 38}" text-anchor="middle" font-size="12" style="fill:${COL.muted}">Scaled chosen margin Δ<tspan dy="3" font-size="9.5">c</tspan><tspan dy="-3"> = β log(π/π</tspan><tspan dy="3" font-size="9.5">ref</tspan><tspan dy="-3">)(y</tspan><tspan dy="3" font-size="9.5">c</tspan><tspan dy="-3">)</tspan></text>`;
      leftSvg += `<path d="${pathD}" fill="none" stroke="${meta.color}" stroke-width="2.6"/>`;
      leftSvg += `<line x1="${cxL.toFixed(1)}" y1="${cyL.toFixed(1)}" x2="${tx2.toFixed(1)}" y2="${ty2.toFixed(1)}" stroke="${COL.hi}" stroke-width="2.2"/>`;
      leftSvg += `<circle cx="${cxL.toFixed(1)}" cy="${cyL.toFixed(1)}" r="5.5" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.5"/>`;
      leftSvg += `<text x="${lx + 8}" y="${ly + 16}" font-size="10.5" style="fill:${COL.spike}">Δ<tspan dy="2" font-size="8.5">c</tspan><tspan dy="-2"> &lt; 0 (displaced)</tspan></text>`;

      // Right SVG panel: 2D negative gradient field (-dL/ddc, -dL/ddr) on [-2, 2]^2
      const rx = 492, ry = 44, rw = 344, rh = 224;
      const Xr = v => rx + (v + 2.0) / 4.0 * rw;
      const Yr = v => ry + rh - (v + 2.0) / 4.0 * rh;

      let rightSvg = '';
      rightSvg += `<text x="${rx + rw / 2}" y="24" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">Negative-gradient push (−∂L/∂Δ<tspan dy="3" font-size="10">c</tspan><tspan dy="-3">, −∂L/∂Δ</tspan><tspan dy="3" font-size="10">r</tspan><tspan dy="-3">)</tspan></text>`;
      rightSvg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="#10141c" stroke="${COL.grid}" stroke-width="1"/>`;
      // Shade both-displaced quadrant (dc < 0, dr < 0)
      rightSvg += `<rect x="${rx}" y="${Yr(0)}" width="${Xr(0) - rx}" height="${ry + rh - Yr(0)}" fill="${COL.spike}" fill-opacity="0.11"/>`;
      rightSvg += `<line x1="${Xr(0)}" y1="${ry}" x2="${Xr(0)}" y2="${ry + rh}" stroke="${COL.axis}" stroke-dasharray="4 4" stroke-width="1"/>`;
      rightSvg += `<line x1="${rx}" y1="${Yr(0)}" x2="${rx + rw}" y2="${Yr(0)}" stroke="${COL.axis}" stroke-dasharray="4 4" stroke-width="1"/>`;
      rightSvg += `<line x1="${Xr(-2)}" y1="${Yr(-2)}" x2="${Xr(2)}" y2="${Yr(2)}" stroke="${COL.grid}" stroke-dasharray="5 5" stroke-width="1.2"/>`;
      rightSvg += `<text x="${rx + 8}" y="${ry + rh - 10}" font-size="10.5" style="fill:${COL.spike}">both &lt; 0</text>`;
      rightSvg += `<text x="${rx + rw - 8}" y="${ry + 16}" text-anchor="end" font-size="10.5" style="fill:${COL.ok}">Δ<tspan dy="2" font-size="8.5">c</tspan><tspan dy="-2">&gt;0, Δ</tspan><tspan dy="2" font-size="8.5">r</tspan><tspan dy="-2">&lt;0 (ideal)</tspan></text>`;

      // Vector field grid (7 x 5)
      let maxMag = 0;
      const grid = [];
      for (let ix = 0; ix < 7; ix++) {
        for (let iy = 0; iy < 5; iy++) {
          const dc = -1.65 + 3.3 * ix / 6;
          const dr = -1.6 + 3.2 * iy / 4;
          const g = evalPref(dc, dr, state.beta, state.loss);
          const vx = -g.gC, vy = -g.gR;
          const mag = Math.hypot(vx, vy);
          if (mag > maxMag) maxMag = mag;
          grid.push({ dc, dr, vx, vy, mag });
        }
      }
      const scale = maxMag > 1e-9 ? 20 / maxMag : 1;
      grid.forEach(pt => {
        const px = Xr(pt.dc), py = Yr(pt.dr);
        const len = Math.max(2, Math.min(22, pt.mag * scale));
        const dx = pt.mag > 1e-9 ? (pt.vx / pt.mag) * len : 0;
        const dy = pt.mag > 1e-9 ? -(pt.vy / pt.mag) * len : 0;
        const col = pt.vx >= 0 ? COL.cand : COL.spike;
        rightSvg += `<line x1="${px.toFixed(1)}" y1="${py.toFixed(1)}" x2="${(px + dx).toFixed(1)}" y2="${(py + dy).toFixed(1)}" stroke="${col}" stroke-width="1.5" opacity="0.8"/>`;
        rightSvg += `<circle cx="${(px + dx).toFixed(1)}" cy="${(py + dy).toFixed(1)}" r="1.8" fill="${col}"/>`;
      });

      // Live marker for current (dcCur, drCur)
      const pxC = Xr(Math.max(-2, Math.min(2, dcCur)));
      const pyC = Yr(Math.max(-2, Math.min(2, drCur)));
      const vm = Math.hypot(-cur.gC, -cur.gR);
      const uLen = Math.min(34, Math.max(8, vm * scale * 1.4));
      const mx = vm > 1e-9 ? (-cur.gC / vm) * uLen : 0;
      const my = vm > 1e-9 ? (cur.gR / vm) * uLen : 0;
      rightSvg += `<line x1="${pxC.toFixed(1)}" y1="${pyC.toFixed(1)}" x2="${(pxC + mx).toFixed(1)}" y2="${(pyC + my).toFixed(1)}" stroke="${COL.hi}" stroke-width="3"/>`;
      rightSvg += `<circle cx="${pxC.toFixed(1)}" cy="${pyC.toFixed(1)}" r="6" fill="${COL.hi}" stroke="${COL.bg}" stroke-width="1.5"/>`;

      [-2, -1, 0, 1, 2].forEach(xv => {
        rightSvg += `<text x="${Xr(xv).toFixed(1)}" y="${ry + rh + 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${xv}</text>`;
      });
      [-2, -1, 0, 1, 2].forEach(yv => {
        rightSvg += `<text x="${rx - 8}" y="${(Yr(yv) + 4).toFixed(1)}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${yv}</text>`;
      });
      rightSvg += `<text x="${rx + rw / 2}" y="${ry + rh + 38}" text-anchor="middle" font-size="12" style="fill:${COL.muted}">Δ<tspan dy="3" font-size="9.5">c</tspan><tspan dy="-3"> (horizontal) vs Δ</tspan><tspan dy="3" font-size="9.5">r</tspan><tspan dy="-3"> (vertical)</tspan></text>`;

      svg.innerHTML = leftSvg + rightSvg;

      const cPush = (-cur.gC) > 1e-5 ? 'up' : ((-cur.gC) < -1e-5 ? 'down' : 'flat');
      const rPush = (-cur.gR) > 1e-5 ? 'up' : ((-cur.gR) < -1e-5 ? 'down' : 'flat');
      const cCol = cPush === 'up' ? COL.ok : (cPush === 'down' ? COL.spike : COL.hi);
      const tbl = all.map(item =>
        `<span style="margin-right:14px;color:${item.k === state.loss ? item.color : COL.muted}"><b>${item.label}</b>: L=${item.r.loss.toFixed(3)}, −∂L/∂Δ<sub>c</sub>=${(-item.r.gC >= 0 ? '+' : '') + (-item.r.gC).toFixed(3)}, −∂L/∂Δ<sub>r</sub>=${(-item.r.gR >= 0 ? '+' : '') + (-item.r.gR).toFixed(3)}</span>`
      ).join('');
      out.innerHTML =
        `<p>Active <b>${meta.label}</b> at Δ<sub>c</sub> = <b>${dcCur.toFixed(3)}</b>, Δ<sub>r</sub> = <b>${drCur.toFixed(3)}</b> (margin <i>m</i> = ${(dcCur - drCur).toFixed(3)}): chosen push is <b style="color:${cCol}">${cPush}</b> (${(-cur.gC >= 0 ? '+' : '') + (-cur.gC).toFixed(4)}), rejected push is <b>${rPush}</b> (${(-cur.gR >= 0 ? '+' : '') + (-cur.gR).toFixed(4)}). ${meta.note}</p>` +
        `<p style="font-size:12px;margin-top:6px">${tbl}</p>`;
    }

    lossBtns.forEach(b => b.addEventListener('click', () => { state.loss = b.dataset.val; render(); }));
    preBtns.forEach(b => b.addEventListener('click', () => {
      const v = b.dataset.val;
      if (v === 'origin') { state.beta = 0.10; state.lc = 0.0; state.lr = 0.0; }
      else if (v === 'displaced') { state.beta = 0.25; state.lc = -2.0; state.lr = -4.0; }
      else if (v === 'sat') { state.beta = 0.30; state.lc = 3.5; state.lr = -3.5; }
      else if (v === 'weak') { state.beta = 0.20; state.lc = -0.8; state.lr = 2.4; }
      render();
    }));
    sBeta.addEventListener('input', () => { state.beta = parseFloat(sBeta.value); render(); });
    sLc.addEventListener('input', () => { state.lc = parseFloat(sLc.value); render(); });
    sLr.addEventListener('input', () => { state.lr = parseFloat(sLr.value); render(); });
    render();
  })();

  // ------------------------------------------------------------------ Widget 2: #w-grpo-overlong
  (function () {
    const host = document.getElementById('w-grpo-overlong');
    if (!host) return;

    const state = {
      lMax: 2560,
      lCache: 512,
      eps: 0.20,
      rho: 1.28,
      focus: 2, // 0..3 -> y3
      preset: 'balanced',
      rollouts: [
        { id: 'y1', len: 1150, ver: 1 },
        { id: 'y2', len: 1850, ver: 1 },
        { id: 'y3', len: 2176, ver: 1 },
        { id: 'y4', len: 2950, ver: 0 },
      ],
    };

    host.innerHTML =
      '<div class="controls">' +
        '<div class="ctrl-grid">' +
          '<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between">' +
            '<div class="btn-row" id="wg-presets">' +
              '<button type="button" data-val="balanced">Balanced</button>' +
              '<button type="button" data-val="hack">Long-CoT hack</button>' +
              '<button type="button" data-val="equal">All equal (A=0)</button>' +
              '<button type="button" data-val="strict">Strict 1.5 to 2k</button>' +
            '</div>' +
            '<div class="btn-row" id="wg-focus">' +
              '<button type="button" data-val="0">y1</button>' +
              '<button type="button" data-val="1">y2</button>' +
              '<button type="button" data-val="2">y3</button>' +
              '<button type="button" data-val="3">y4</button>' +
            '</div>' +
          '</div>' +
          '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:10px 16px">' +
            '<label><span>L<sub>max</sub>: <b id="wg-lmax-v">2560</b></span>' +
              '<input id="wg-lmax" type="range" min="1536" max="4608" step="128" value="2560"></label>' +
            '<label><span>L<sub>cache</sub>: <b id="wg-lcache-v">512</b></span>' +
              '<input id="wg-lcache" type="range" min="256" max="1024" step="64" value="512"></label>' +
            '<label><span>Clip ε: <b id="wg-eps-v">0.20</b></span>' +
              '<input id="wg-eps" type="range" min="0.05" max="0.40" step="0.01" value="0.20"></label>' +
            '<label><span>Focus ratio ρ: <b id="wg-rho-v">1.28</b></span>' +
              '<input id="wg-rho" type="range" min="0.50" max="1.50" step="0.02" value="1.28"></label>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="scroll"><svg id="wg-svg" viewBox="0 0 880 356" width="100%" style="display:block;min-width:680px;background:#0b0d12;border-radius:8px;border:1px solid #262c38" role="img" aria-label="DAPO overlong penalty ramp, PPO clipped surrogate, and GRPO rollout advantage bars"></svg></div>' +
      '<div class="readout" id="wg-out"></div>' +
      '<figcaption><b>Explore</b>Adjust <i>L</i><sub>max</sub>, soft cache width <i>L</i><sub>cache</sub>, clip ε, and importance ratio ρ to inspect the DAPO overlong penalty, group-relative advantages <i>Â</i><sub><i>i</i></sub>, and zero-gradient clipping plateaus.</figcaption>';

    const svg = host.querySelector('#wg-svg');
    const out = host.querySelector('#wg-out');
    const preBtns = Array.from(host.querySelectorAll('#wg-presets button'));
    const focBtns = Array.from(host.querySelectorAll('#wg-focus button'));
    const sLmax = host.querySelector('#wg-lmax');
    const sLcache = host.querySelector('#wg-lcache');
    const sEps = host.querySelector('#wg-eps');
    const sRho = host.querySelector('#wg-rho');
    const vLmax = host.querySelector('#wg-lmax-v');
    const vLcache = host.querySelector('#wg-lcache-v');
    const vEps = host.querySelector('#wg-eps-v');
    const vRho = host.querySelector('#wg-rho-v');

    function render() {
      const lCacheEff = Math.min(state.lCache, state.lMax - 256);
      setBtnGroup(preBtns, state.preset);
      setBtnGroup(focBtns, state.focus);
      vLmax.textContent = String(state.lMax);
      vLcache.textContent = String(lCacheEff);
      vEps.textContent = state.eps.toFixed(2);
      vRho.textContent = state.rho.toFixed(2);
      sLmax.value = String(state.lMax);
      sLcache.value = String(lCacheEff);
      sEps.value = String(state.eps);
      sRho.value = String(state.rho);

      const start = state.lMax - lCacheEff;
      const rows = state.rollouts.map(r => {
        const rLen = overlongPenalty(r.len, state.lMax, lCacheEff);
        return { ...r, rLen, rTot: r.ver + rLen };
      });
      const meanR = rows.reduce((a, r) => a + r.rTot, 0) / rows.length;
      const varR = rows.reduce((a, r) => a + Math.pow(r.rTot - meanR, 2), 0) / rows.length;
      const stdR = Math.sqrt(varR);
      const degen = stdR <= 1e-6;
      rows.forEach(r => {
        r.adv = degen ? 0 : (r.rTot - meanR) / (stdR + 1e-6);
      });

      // Left SVG: overlong penalty ramp
      const lx = 58, ly = 42, lw = 352, lh = 166;
      const xMaxP = Math.max(5000, state.lMax + 600);
      const Xl = v => lx + v / xMaxP * lw;
      const Yl = v => ly + lh - (v + 1.15) / 1.35 * lh;

      let leftSvg = '';
      leftSvg += `<text x="${lx + lw / 2}" y="24" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">DAPO penalty R<tspan dy="3" font-size="10">length</tspan><tspan dy="-3">(y) [start ${start}, max ${state.lMax}]</tspan></text>`;
      leftSvg += `<rect x="${lx}" y="${ly}" width="${lw}" height="${lh}" fill="#10141c" stroke="${COL.grid}"/>`;
      leftSvg += `<rect x="${Xl(start).toFixed(1)}" y="${ly}" width="${(Xl(state.lMax) - Xl(start)).toFixed(1)}" height="${lh}" fill="${COL.spike}" fill-opacity="0.11"/>`;
      [-1.0, -0.5, 0.0].forEach(t => {
        const py = Yl(t);
        leftSvg += `<line x1="${lx}" y1="${py.toFixed(1)}" x2="${lx + lw}" y2="${py.toFixed(1)}" stroke="${COL.grid}"/>`;
        leftSvg += `<text x="${lx - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${t.toFixed(1)}</text>`;
      });
      [0, 1000, 2000, 3000, 4000, 5000].filter(v => v <= xMaxP).forEach(v => {
        leftSvg += `<text x="${Xl(v).toFixed(1)}" y="${ly + lh + 16}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${v / 1000}k</text>`;
      });
      const rampPts = `M${Xl(0)},${Yl(0)} L${Xl(start)},${Yl(0)} L${Xl(state.lMax)},${Yl(-1)} L${Xl(xMaxP)},${Yl(-1)}`;
      leftSvg += `<path d="${rampPts}" fill="none" stroke="${COL.spike}" stroke-width="2.5"/>`;
      rows.forEach((r, idx) => {
        const isF = idx === state.focus;
        const cx = Xl(Math.min(xMaxP, r.len)), cy = Yl(r.rLen);
        const col = r.rLen < 0 ? COL.spike : COL.ok;
        const onRamp = r.rLen < 0 && r.rLen > -1;
        const lxOff = onRamp ? cx + 10 : cx;
        const lyOff = onRamp ? cy - 8 : cy - 11;
        const anchor = onRamp ? 'start' : 'middle';
        leftSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isF ? 6.5 : 4.8}" fill="${isF ? COL.hi : col}" stroke="${COL.bg}" stroke-width="1.4"/>`;
        leftSvg += `<text x="${lxOff.toFixed(1)}" y="${lyOff.toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${isF ? COL.hi : COL.fg}">${r.id}</text>`;
      });

      // Right SVG: PPO clipped surrogate for focused rollout
      const foc = rows[state.focus];
      const rx = 492, ry = 42, rw = 344, rh = 166;
      const aMag = Math.max(0.8, Math.abs(foc.adv) * 1.6);
      const Xr = v => rx + (v - 0.5) / 1.0 * rw;
      const Yr = v => ry + rh - (v + aMag) / (2 * aMag) * rh;

      let rightSvg = '';
      rightSvg += `<text x="${rx + rw / 2}" y="24" text-anchor="middle" font-size="13" font-weight="600" style="fill:${COL.fg}">Clipped objective for ${foc.id} (Â = ${(foc.adv >= 0 ? '+' : '') + foc.adv.toFixed(3)})</text>`;
      rightSvg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="#10141c" stroke="${COL.grid}"/>`;
      const lo = 1 - state.eps, hi = 1 + state.eps;
      rightSvg += `<rect x="${Xr(Math.max(0.5, lo)).toFixed(1)}" y="${ry}" width="${(Xr(Math.min(1.5, hi)) - Xr(Math.max(0.5, lo))).toFixed(1)}" height="${rh}" fill="${COL.hi}" fill-opacity="0.08"/>`;
      rightSvg += `<line x1="${rx}" y1="${Yr(0).toFixed(1)}" x2="${rx + rw}" y2="${Yr(0).toFixed(1)}" stroke="${COL.axis}" stroke-dasharray="4 4"/>`;
      rightSvg += `<line x1="${Xr(1).toFixed(1)}" y1="${ry}" x2="${Xr(1).toFixed(1)}" y2="${ry + rh}" stroke="${COL.axis}" stroke-dasharray="4 4"/>`;

      let dUnc = '', dClip = '';
      for (let i = 0; i <= 50; i++) {
        const rv = 0.5 + i / 50;
        const u1 = rv * foc.adv;
        const u2 = Math.max(lo, Math.min(hi, rv)) * foc.adv;
        const m = Math.min(u1, u2);
        dUnc += `${i === 0 ? 'M' : 'L'}${Xr(rv).toFixed(1)},${Yr(Math.max(-aMag, Math.min(aMag, u1))).toFixed(1)} `;
        dClip += `${i === 0 ? 'M' : 'L'}${Xr(rv).toFixed(1)},${Yr(Math.max(-aMag, Math.min(aMag, m))).toFixed(1)} `;
      }
      rightSvg += `<path d="${dUnc}" fill="none" stroke="${COL.axis}" stroke-dasharray="4 3" stroke-width="1.4"/>`;
      rightSvg += `<path d="${dClip}" fill="none" stroke="${foc.adv >= 0 ? COL.cand : COL.spike}" stroke-width="2.6"/>`;

      const u1Cur = state.rho * foc.adv;
      const u2Cur = Math.max(lo, Math.min(hi, state.rho)) * foc.adv;
      const curMin = Math.min(u1Cur, u2Cur);
      const isClipped = !degen && u2Cur < u1Cur - 1e-9;
      rightSvg += `<circle cx="${Xr(state.rho).toFixed(1)}" cy="${Yr(Math.max(-aMag, Math.min(aMag, curMin))).toFixed(1)}" r="6" fill="${isClipped ? COL.hi : COL.ok}" stroke="${COL.bg}" stroke-width="1.4"/>`;
      rightSvg += `<text x="${rx + 8}" y="${ry + 16}" font-size="10.5" style="fill:${COL.hi}">[${lo.toFixed(2)}, ${hi.toFixed(2)}]${isClipped ? ' · grad = 0' : ''}</text>`;
      [0.5, 0.8, 1.0, 1.2, 1.5].forEach(v => {
        rightSvg += `<text x="${Xr(v).toFixed(1)}" y="${ry + rh + 16}" text-anchor="middle" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">${v.toFixed(1)}</text>`;
      });
      rightSvg += `<text x="${rx - 8}" y="${(Yr(0) + 4).toFixed(1)}" text-anchor="end" font-size="10.5" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">0.0</text>`;

      // Bottom strip: rollout reward + advantage summary bars
      let botSvg = '';
      botSvg += `<rect x="58" y="248" width="778" height="90" rx="6" fill="#10141c" stroke="${COL.grid}"/>`;
      botSvg += `<text x="72" y="268" font-size="11.5" font-weight="600" style="fill:${COL.muted}">Group summary (mean R<tspan dy="2" font-size="9">tot</tspan><tspan dy="-2"> = ${meanR.toFixed(3)}, std = ${stdR.toFixed(3)}${degen ? ', guarded zero-variance' : ''})</tspan></text>`;
      rows.forEach((r, idx) => {
        const bx = 76 + idx * 190;
        const isF = idx === state.focus;
        const barZero = bx + 132;
        const barW = Math.max(-34, Math.min(34, r.adv * 18));
        botSvg += `<rect x="${bx - 6}" y="278" width="178" height="48" rx="5" fill="${isF ? '#1d2432' : 'transparent'}" stroke="${isF ? COL.hi : COL.grid}"/>`;
        botSvg += `<text x="${bx + 4}" y="296" font-size="11.2" font-weight="600" style="fill:${COL.fg}">${r.id} (${r.len})</text>`;
        botSvg += `<text x="${bx + 166}" y="296" text-anchor="end" font-size="10.8" font-family="JetBrains Mono, monospace" style="fill:${r.adv >= 0 ? COL.cand : COL.spike}">${(r.adv >= 0 ? '+' : '') + r.adv.toFixed(2)}</text>`;
        botSvg += `<text x="${bx + 4}" y="316" font-size="10.2" font-family="JetBrains Mono, monospace" style="fill:${COL.muted}">R=${r.ver}+(${r.rLen.toFixed(2)})</text>`;
        botSvg += `<line x1="${barZero}" y1="305" x2="${barZero}" y2="320" stroke="${COL.axis}"/>`;
        botSvg += `<rect x="${barW >= 0 ? barZero : barZero + barW}" y="308" width="${Math.abs(barW).toFixed(1)}" height="9" fill="${barW >= 0 ? COL.cand : COL.spike}"/>`;
      });

      svg.innerHTML = leftSvg + rightSvg + botSvg;

      const gradTxt = degen
        ? 'zero (degenerate zero-variance group)'
        : (isClipped ? '<b>0 (clipped)</b>: policy overshot in the helpful direction' : `<b>${foc.adv.toFixed(3)}</b> (unclipped gradient wrt ρ)`);
      out.innerHTML =
        `<p>Selected <b>${foc.id}</b>: length = <b>${foc.len}</b> tok, verifier <i>R</i><sub>ver</sub> = ${foc.ver}, penalty <i>R</i><sub>len</sub> = <b>${foc.rLen.toFixed(3)}</b>, total <i>R</i><sub>tot</sub> = <b>${foc.rTot.toFixed(3)}</b>, advantage <i>Â</i> = <b>${(foc.adv >= 0 ? '+' : '') + foc.adv.toFixed(3)}</b>. At ρ = <b>${state.rho.toFixed(2)}</b>, local slope ∂<i>g</i>/∂ρ = ${gradTxt}.</p>`;
    }

    preBtns.forEach(b => b.addEventListener('click', () => {
      const p = b.dataset.val;
      state.preset = p;
      if (p === 'balanced') {
        state.lMax = 2560; state.lCache = 512; state.eps = 0.20; state.rho = 1.28; state.focus = 2;
        state.rollouts = [
          { id: 'y1', len: 1150, ver: 1 }, { id: 'y2', len: 1850, ver: 1 },
          { id: 'y3', len: 2176, ver: 1 }, { id: 'y4', len: 2950, ver: 0 },
        ];
      } else if (p === 'hack') {
        state.lMax = 4096; state.lCache = 512; state.eps = 0.20; state.rho = 1.10; state.focus = 3;
        state.rollouts = [
          { id: 'y1', len: 900, ver: 0 }, { id: 'y2', len: 1600, ver: 0 },
          { id: 'y3', len: 3400, ver: 1 }, { id: 'y4', len: 3900, ver: 1 },
        ];
      } else if (p === 'equal') {
        state.lMax = 2560; state.lCache = 512; state.eps = 0.20; state.rho = 1.15; state.focus = 0;
        state.rollouts = [
          { id: 'y1', len: 900, ver: 1 }, { id: 'y2', len: 1200, ver: 1 },
          { id: 'y3', len: 1500, ver: 1 }, { id: 'y4', len: 1800, ver: 1 },
        ];
      } else if (p === 'strict') {
        state.lMax = 2048; state.lCache = 512; state.eps = 0.15; state.rho = 0.72; state.focus = 2;
        state.rollouts = [
          { id: 'y1', len: 1000, ver: 1 }, { id: 'y2', len: 1450, ver: 1 },
          { id: 'y3', len: 1920, ver: 1 }, { id: 'y4', len: 2400, ver: 0 },
        ];
      }
      render();
    }));
    focBtns.forEach(b => b.addEventListener('click', () => { state.focus = parseInt(b.dataset.val, 10); render(); }));
    sLmax.addEventListener('input', () => { state.lMax = parseInt(sLmax.value, 10); render(); });
    sLcache.addEventListener('input', () => { state.lCache = parseInt(sLcache.value, 10); render(); });
    sEps.addEventListener('input', () => { state.eps = parseFloat(sEps.value); render(); });
    sRho.addEventListener('input', () => { state.rho = parseFloat(sRho.value); render(); });
    render();
  })();
})();
