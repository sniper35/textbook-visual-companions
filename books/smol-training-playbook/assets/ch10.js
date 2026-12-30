/* Animated 3b1b-style canvas scenes for The Smol Training Playbook, Chapter 10 (pp. 186-205).
 * 10 scenes, 46 steps total. All numerical data come directly from window.CH10 (checks/ch10_checks.py).
 * Rules: integer upper bounds on Bt()/R(), nonzero t.to() on every step > 0, no unbraced _/^ in mono,
 * no dash asides, no exclamation marks, and zero self-check answer spoilers.
 */
(function () {
  'use strict';

  const D = window.CH10;
  const F = window.SmolFig;
  if (!D || !F) return;
  const { K, C, lerp, clamp, R, Bt, regrow, lit, seg, vec, dot, tx, wrap, rrect, panel, facts, fade, layer, title, note, say, legend, axes, polyline } = F;

  function clipFrame(ctx, x, y, w, h, fn) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    fn();
    ctx.restore();
  }

  function heatColor(t) {
    // Smooth dark-slate -> blue -> teal -> gold -> orange ramp matching Companion palette.
    const u = clamp(t, 0, 1);
    const stops = [
      [0.0, [20, 32, 48]],
      [0.25, [37, 94, 145]],
      [0.52, [68, 175, 168]],
      [0.78, [232, 178, 86]],
      [1.0, [242, 118, 56]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [u0, c0] = stops[i];
      const [u1, c1] = stops[i + 1];
      if (u <= u1) {
        const f = (u - u0) / (u1 - u0);
        const r = Math.round(lerp(c0[0], c1[0], f));
        const g = Math.round(lerp(c0[1], c1[1], f));
        const b = Math.round(lerp(c0[2], c1[2], f));
        return `rgb(${r},${g},${b})`;
      }
    }
    return 'rgb(242,118,56)';
  }

  // ------------------------------------------------------------------ Scene 1: s-gds-topology (4 steps)
  (function () {
    const s = new Companion.Scene('#s-gds-topology');
    title(s, 'p5 GPU-to-Storage Topology: CPU Bounce Path vs GPUDirect Storage (pp. 187–189)');
    const n = F.note(s, 'On p5.48xlarge, eight 3.5 TB NVMe SSDs sit behind PCIe bridges beside the eight H100 GPUs.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      // Left panel: hardware topology + data paths
      panel(ctx, 24, 52, 564, 412, { title: 'Single p5.48xlarge I/O Path', color: C.GREY_D, titleColor: C.WHITE });

      // Component nodes
      const drawNode = (x, y, w, h, label, sub, col, alpha = 1) => {
        fade(ctx, alpha, () => {
          panel(ctx, x, y, w, h, { color: col, fill: col, fillAlpha: 0.14, radius: 8 });
          tx(ctx, label, x + w / 2, y + h / 2 - (sub ? 9 : 0), { size: 13.5, color: C.WHITE, bold: true });
          if (sub) tx(ctx, sub, x + w / 2, y + h / 2 + 12, { size: 11.5, color: col, font: 'mono' });
        });
      };

      drawNode(54, 108, 138, 66, 'Local NVMe', '8 x 3.5 TB RAID 0', K.ok);
      drawNode(238, 108, 144, 66, 'PCIe Bridge', '15.75 GB/s link', K.lr);
      drawNode(426, 108, 138, 66, 'H100 GPU', '80 GiB HBM3', K.base);
      drawNode(238, 250, 144, 66, 'Host DRAM', 'CPU bounce buffer', K.spike, st >= 2 ? 0.52 : 1);
      drawNode(54, 250, 138, 66, 'Network FS', 'WekaFS / Lustre', K.mem);

      // Static physical PCIe links
      seg(ctx, 192, 141, 238, 141, C.GREY_D, { width: 2 });
      seg(ctx, 382, 141, 426, 141, C.GREY_D, { width: 2 });
      seg(ctx, 310, 174, 310, 250, C.GREY_D, { width: 2 });
      seg(ctx, 192, 283, 238, 283, C.GREY_D, { width: 2 });

      // Phase 1: Traditional CPU-bounced path (shown at st=0 and st=1 emphasized)
      const cpuA = st <= 1 ? 1 : 0.25;
      fade(ctx, cpuA, () => {
        const u = st === 0 ? 1 : R(p, 0, 1);
        vec(ctx, 123, 174, 282, 250, K.spike, { width: 2.8, u: st === 1 ? clamp(u * 1.4) : 1, dash: [6, 4] });
        vec(ctx, 338, 250, 495, 174, K.spike, { width: 2.8, u: st === 1 ? clamp((u - 0.35) * 1.5) : 1, dash: [6, 4] });
        tx(ctx, '1. DMA to RAM', 92, 230, { size: 11.5, color: K.spike, align: 'left' });
        tx(ctx, '2. Copy to HBM3', 476, 230, { size: 11.5, color: K.spike, align: 'center' });
      });

      // Phase 2: GPUDirect Storage direct DMA bypass
      const gdsA = Bt(p, 2, 3);
      fade(ctx, gdsA, () => {
        const u = st === 2 ? R(p, 1, 2) : 1;
        vec(ctx, 192, 130, 238, 130, K.cand, { width: 3.4, u: clamp(u * 1.8) });
        vec(ctx, 382, 130, 426, 130, K.cand, { width: 3.4, u: clamp((u - 0.45) * 1.9) });
        panel(ctx, 118, 344, 384, 52, { color: K.cand, fill: K.cand, fillAlpha: 0.1, radius: 7 });
        tx(ctx, 'GPUDirect Storage (DMA bypass)', 310, 362, { size: 13, color: K.cand, bold: true });
        tx(ctx, 'Skips CPU bounce buffer via PCIe peer DMA', 310, 381, { size: 11.5, color: C.GREY_A });
      });

      // Phase 0/1 legend note inside panel
      if (st <= 1) {
        panel(ctx, 118, 344, 384, 52, { color: K.spike, fill: K.spike, fillAlpha: 0.09, radius: 7 });
        tx(ctx, 'Traditional CPU-Bounced I/O', 310, 362, { size: 13, color: K.spike, bold: true });
        tx(ctx, 'Extra DRAM copy adds latency and CPU overhead', 310, 381, { size: 11.5, color: C.GREY_A });
      }

      // Phase 3: gdscheck status strip
      fade(ctx, Bt(p, 3, 3), () => {
        panel(ctx, 54, 408, 508, 42, { color: K.hi, fill: K.hi, fillAlpha: 0.09, radius: 7 });
        tx(ctx, 'gdscheck.py -p: NVMe Supported | WekaFS Unsupported | GDS off', 308, 429, { size: 10.6, color: K.hi, font: 'mono' });
      });

      // Right panel: mounted storage tiers from df -h / lsblk (p. 188)
      const items = [
        ['/scratch', '28 TB (md0, XFS)', 26.59, K.ok],
        ['/fsx', '393 TB WekaFS', 4.21, K.base],
        ['/admin', '4.5 TB FSx Lustre', 1.13, K.lr],
        ['/root', '291 GB EBS (ext4)', 1.09, K.spike],
      ];
      panel(ctx, 610, 52, 326, 252, { title: 'Cluster Filesystems (df -h)', color: C.GREY_D, titleColor: C.WHITE });
      items.forEach((it, i) => {
        const yy = 104 + i * 48;
        tx(ctx, it[0], 628, yy, { size: 13, color: it[3], align: 'left', font: 'mono', bold: true });
        tx(ctx, it[1], 628, yy + 17, { size: 11.5, color: C.GREY_B, align: 'left' });
        const bw = (it[2] / 26.59) * 102;
        ctx.save();
        ctx.fillStyle = '#19202b';
        rrect(ctx, 814, yy - 6, 102, 16, 4);
        ctx.fill();
        ctx.fillStyle = it[3];
        rrect(ctx, 814, yy - 6, Math.max(4, bw), 16, 4);
        ctx.fill();
        ctx.restore();
        tx(ctx, `${it[2].toFixed(2)} GiB/s`, 916, yy + 20, { size: 11, color: C.WHITE, align: 'right', font: 'mono' });
      });

      facts(ctx, 610, 320, 326, [
        ['Local array', '8 x 3.5 TB', K.ok],
        ['RAID level', 'RAID 0 (no parity)', K.spike],
        ['WekaFS used', '263 / 393 TB (67%)', K.base],
        ['Lustre used', '2.9 / 4.5 TB (63%)', K.lr],
        ['GDS cluster state', 'Not enabled', K.hi],
      ], { title: 'Key Cluster Facts (pp. 187–192)', color: C.GREY_D, lh: 22, size: 12 });
    }, { st: 0 });

    s.step('The p5.48xlarge topology pairs eight H100 GPUs with eight local NVMe drives behind PCIe bridges, alongside WekaFS, FSx Lustre, and EBS.', t => {
      t.mark();
    });
    s.step('Without GPUDirect Storage, data travels twice across PCIe: DMA from NVMe into host DRAM, then a CPU-mediated copy into GPU HBM3.', t => {
      t.to(L, { st: 1 }, { dur: 0.85 });
      say(t, n, 'CPU bounce buffers double PCIe traffic and compete for host memory bandwidth on every read and write.');
      t.mark();
    });
    s.step('GPUDirect Storage enables peer DMA directly between the NVMe controller and HBM3 over PCIe, bypassing the host DRAM bounce buffer.', t => {
      t.to(L, { st: 2 }, { dur: 0.85 });
      say(t, n, 'Bypassing host DRAM frees CPU cycles and cuts latency, especially for small concurrent reads.');
      t.mark();
    });
    s.step('On this cluster, gdscheck.py reported NVMe as Supported and WekaFS as Unsupported, yet p. 192 says GDS was not enabled. The heatmaps on pp. 191–192 show the CPU ONLY mode.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Even without GDS enabled, local 8-drive RAID 0 reaches 26.59 GiB/s because PCIe lanes are aggregated across eight SSDs.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 2: s-storage-heatmaps (5 steps)
  (function () {
    const s = new Companion.Scene('#s-storage-heatmaps');
    title(s, 'Measured CPU-ONLY Bandwidth Heatmaps in GiB/s (pp. 191–192)');
    const n = F.note(s, 'All four 6 x 8 matrices are transcribed verbatim from p-191.png and p-192.png (frozen tab: CPU ONLY, Bandwidth).');

    const tiers = [
      { key: 'scratch', name: '/scratch (NVMe RAID 0)', peak: 26.59, maxScale: 26.59, x: 78, y: 80, col: K.ok },
      { key: 'fsx', name: '/fsx (WekaFS)', peak: 4.21, maxScale: 4.21, x: 528, y: 80, col: K.base },
      { key: 'admin', name: '/admin (FSx Lustre)', peak: 1.13, maxScale: 1.13, x: 78, y: 274, col: K.lr },
      { key: 'root', name: '/root (Amazon EBS)', peak: 1.09, maxScale: 1.09, x: 528, y: 274, col: K.spike },
    ];
    const cw = 46, ch = 22.5;
    const threads = D.storage.threads;
    const ios = D.storage.ioLabels;

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const reveal = st === 0 ? 1 : clamp(p.rev);
      tiers.forEach((tr, ti) => {
        const mat = D.storage.tiers[tr.key].matrix_gibs;
        const dimOthers = (st === 2 && tr.key !== 'scratch') || (st === 3 && tr.key !== 'fsx' && tr.key !== 'admin') || (st === 4 && tr.key !== 'scratch');
        const alpha = dimOthers ? 0.36 : 1;
        fade(ctx, alpha, () => {
          tx(ctx, `${tr.name}  (scale 0 to ${tr.maxScale.toFixed(2)} GiB/s)`, tr.x + 4 * cw, tr.y - 16, { size: 12.5, color: tr.col, bold: true });
          for (let r = 0; r < 6; r++) {
            tx(ctx, String(threads[r]), tr.x - 10, tr.y + r * ch + ch / 2, { size: 10.5, color: C.GREY_C, align: 'right', font: 'mono' });
            for (let c = 0; c < 8; c++) {
              const val = mat[r][c];
              const cx = tr.x + c * cw;
              const cy = tr.y + r * ch;
              const frac = clamp(val / tr.maxScale);
              ctx.save();
              ctx.fillStyle = heatColor(frac * reveal);
              ctx.fillRect(cx + 1, cy + 1, cw - 2, ch - 2);
              ctx.restore();
              const isPeak = Math.abs(val - tr.peak) < 1e-6;
              const is64kPeak = r === 5 && c === 0;
              if ((st === 2 && tr.key === 'scratch' && isPeak) || (st === 3 && isPeak)) {
                ctx.save();
                ctx.strokeStyle = K.hi;
                ctx.lineWidth = 2.4;
                ctx.strokeRect(cx + 1.5, cy + 1.5, cw - 3, ch - 3);
                ctx.restore();
              }
              if (st === 4 && tr.key === 'scratch' && (is64kPeak || isPeak)) {
                ctx.save();
                ctx.strokeStyle = is64kPeak ? K.pref : K.hi;
                ctx.lineWidth = 2.5;
                ctx.strokeRect(cx + 1.5, cy + 1.5, cw - 3, ch - 3);
                ctx.restore();
              }
              tx(ctx, val.toFixed(2), cx + cw / 2, cy + ch / 2 + 0.5, {
                size: 9.8,
                color: frac > 0.55 ? '#0b0d12' : C.WHITE,
                font: 'mono',
                bold: isPeak,
              });
            }
          }
          for (let c = 0; c < 8; c++) {
            tx(ctx, ios[c], tr.x + c * cw + cw / 2, tr.y + 6 * ch + 12, { size: 10, color: C.GREY_B, font: 'mono' });
          }
          ctx.save();
          ctx.translate(tr.x - 42, tr.y + 3 * ch);
          ctx.rotate(-Math.PI / 2);
          tx(ctx, 'Threads', 0, 0, { size: 10.5, color: C.GREY_C, align: 'center' });
          ctx.restore();
        });
      });

      // Highlight callout ribbon at bottom of figure (above note)
      if (st === 1) {
        panel(ctx, 118, 434, 724, 34, { color: K.base, fill: K.base, fillAlpha: 0.1, radius: 6 });
        tx(ctx, 'Each panel uses its own color scale: /scratch peaks 6.32x higher than /fsx and 23.5x higher than /admin.', 480, 451, { size: 12, color: C.WHITE });
      } else if (st === 2) {
        panel(ctx, 118, 434, 724, 34, { color: K.hi, fill: K.hi, fillAlpha: 0.1, radius: 6 });
        tx(ctx, 'Source check: /scratch ties at 26.59 GiB/s in both (4 threads, 4M) and (64 threads, 1M); p. 192 names only (64, 1M).', 480, 451, { size: 12, color: K.hi });
      } else if (st === 3) {
        panel(ctx, 118, 434, 724, 34, { color: K.lr, fill: K.lr, fillAlpha: 0.1, radius: 6 });
        tx(ctx, '/fsx peaks at (16, 1M) = 4.21 GiB/s; /admin plateaus around 1.13 GiB/s from 4 threads upward; /root ignores threads.', 480, 451, { size: 12, color: K.lr });
      } else if (st === 4) {
        panel(ctx, 118, 434, 724, 34, { color: K.pref, fill: K.pref, fillAlpha: 0.1, radius: 6 });
        tx(ctx, 'At (64, 64K): 20.59 GiB/s / 64 KiB = 337,347 IOPS (190 us latency) vs 26.59 GiB/s peak for large 1M–8M checkpoints.', 480, 451, { size: 12, color: K.pref });
      }
    }, { st: 0, rev: 1 });

    s.step('All four cluster filesystems share the same grid: 1 to 64 threads vertically and 64K to 8M I/O block sizes horizontally.', t => {
      t.mark();
    });
    s.step('Each heatmap normalizes to its own peak, hiding a 24x absolute range from 1.09 GiB/s (/root) to 26.59 GiB/s (/scratch).', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Always inspect the color scale before comparing heatmaps: orange on /root is slower than blue on /scratch.');
      t.mark();
    });
    s.step('On /scratch, the peak value 26.59 GiB/s appears twice: at (4 threads, 4M) and at (64 threads, 1M).', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Large 4M requests saturate the RAID 0 stripe with just 4 threads; p. 192 omits that tie and cites only (64, 1M).');
      t.mark();
    });
    s.step('Network filesystems saturate differently: WekaFS (/fsx) peaks at (16, 1M) = 4.21 GiB/s, while Lustre (/admin) hits 1.13 GiB/s across four tied cells.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'On /root EBS, every column from 64K to 1M is flat across thread counts: extra threads add nothing there.');
      t.mark();
    });
    s.step('Small 64K I/O maximizes IOPS (337K at 64 threads on /scratch, 190 us latency), while 1M–8M I/O maximizes checkpoint bandwidth.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Throughput and IOPS pull in opposite directions: match block size to the workload pattern.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 3: s-stack-hierarchy (5 steps)
  (function () {
    const s = new Companion.Scene('#s-stack-hierarchy');
    title(s, 'Full-Stack Bandwidth Ladder, Checkpoint Writes and Local M3 Max SSD');
    const n = F.note(s, 'Bandwidth spans three orders of magnitude from HBM3 (3,000 GB/s) to shared network filesystems (~1.2 GB/s).');

    const stack = D.stackBandwidthGbs; // 8 entries sorted high->low
    const ckpts = [
      { label: '/scratch RAID 0', s: D.storage.tiers.scratch.ckpt_write_s, col: K.ok },
      { label: '/fsx WekaFS', s: D.storage.tiers.fsx.ckpt_write_s, col: K.base },
      { label: '/admin Lustre', s: D.storage.tiers.admin.ckpt_write_s, col: K.lr },
      { label: '/root EBS', s: D.storage.tiers.root.ckpt_write_s, col: K.spike },
    ];
    const apfs = D.localApfs.rows;

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      // Left: log10 horizontal bar chart (1 to 10,000 GB/s)
      panel(ctx, 24, 52, 520, 412, { title: 'Measured Cluster Bandwidth Ladder (log GB/s, p. 193)', color: C.GREY_D, titleColor: C.WHITE });
      const bx0 = 186, bwMax = 304;
      const toX = gbs => bx0 + (Math.log10(Math.max(0.5, gbs)) / Math.log10(5000)) * bwMax;
      [1, 10, 100, 1000].forEach(v => {
        const px = toX(v);
        seg(ctx, px, 96, px, 416, K.grid, { width: 1 });
        tx(ctx, v >= 1000 ? `${v / 1000}T` : `${v}G`, px, 430, { size: 11, color: C.GREY_C, font: 'mono' });
      });
      tx(ctx, 'Decimal GB/s (log scale; GiB/s converted x 1.0737)', bx0 + bwMax / 2, 449, { size: 11, color: C.GREY_B });

      const uBar = st === 0 ? 1 : R(p, 0, 1);
      stack.forEach((it, i) => {
        const yy = 108 + i * 38;
        const col = it.tier === 'intra-gpu' ? K.base : it.tier === 'intra-node' ? K.cand : it.tier === 'inter-node' ? K.data : it.tier === 'host-gpu' ? K.lr : K.ok;
        const highlight = st >= 1 && st <= 2 && it.tier === 'storage';
        tx(ctx, it.label, bx0 - 10, yy + 10, { size: 12, color: highlight ? K.hi : C.GREY_A, align: 'right' });
        const len = Math.max(6, (toX(it.gbs) - bx0) * (st === 1 ? clamp(uBar * 1.2) : 1));
        ctx.save();
        ctx.fillStyle = it.label.includes('root') ? K.spike : it.label.includes('admin') ? K.lr : col;
        ctx.globalAlpha *= (st === 2 && it.tier !== 'storage') ? 0.32 : 0.86;
        rrect(ctx, bx0, yy, len, 20, 4);
        ctx.fill();
        ctx.restore();
        tx(ctx, `${it.gbs >= 100 ? it.gbs.toFixed(0) : it.gbs.toFixed(1)}`, bx0 + len + 7, yy + 10, { size: 11.5, color: C.WHITE, align: 'left', font: 'mono' });
      });

      // Right top: SmolLM3 40.09 GiB checkpoint write time
      panel(ctx, 566, 52, 370, 202, { title: 'SmolLM3 40.09 GiB Checkpoint Write Time', color: C.GREY_D, titleColor: C.WHITE });
      const cu = st >= 2 ? (st === 2 ? R(p, 1, 2) : 1) : 1;
      fade(ctx, st >= 2 ? 1 : 0.85, () => {
        ckpts.forEach((ck, i) => {
          const yy = 94 + i * 30;
          tx(ctx, ck.label, 582, yy + 8, { size: 11.5, color: ck.col, align: 'left' });
          const maxLen = 152;
          const len = Math.max(4, (ck.s / 50) * maxLen * cu);
          ctx.save();
          ctx.fillStyle = ck.col;
          ctx.globalAlpha *= 0.84;
          rrect(ctx, 706, yy, len, 17, 4);
          ctx.fill();
          ctx.restore();
          tx(ctx, `${ck.s.toFixed(1)} s`, 706 + len + 8, yy + 8.5, { size: 11.5, color: C.WHITE, align: 'left', font: 'mono' });
        });
      });

      // Right bottom: local Apple M3 Max APFS SSD measured sweep
      panel(ctx, 566, 268, 370, 196, { title: 'Local M3 Max APFS SSD (1 GiB file, F_NOCACHE)', color: K.data, titleColor: K.data });
      const P = axes({
        x: 616, y: 310, w: 300, h: 112,
        xr: [0, 4], yr: [0, 6],
        xt: [0, 1, 2, 3, 4], yt: [0, 2, 4, 6],
        fx: i => apfs[i].io, fy: v => String(v),
        xlab: 'Block size (median of 5 trials)',
        ylab: 'GiB/s', ylabDx: 32,
      });
      P.draw(ctx);
      const au = st >= 3 ? (st === 3 ? R(p, 2, 3) : 1) : 1;
      clipFrame(ctx, P.x, P.y, P.w, P.h, () => {
        polyline(ctx, P, apfs.map((r, i) => [i, r.writeMedGibs]), K.ok, { width: 2.5, dots: true, u: au });
        polyline(ctx, P, apfs.map((r, i) => [i, r.readMedGibs]), K.base, { width: 2.5, dots: true, u: au });
      });
      legend(ctx, 628, 318, [
        { label: 'Write', color: K.ok },
        { label: 'Read', color: K.base },
      ], { gap: 16, size: 11.5 });

      if (st === 4) {
        panel(ctx, 582, 220, 338, 22, { color: K.hi, fill: K.hi, fillAlpha: 0.14, radius: 5 });
        tx(ctx, '26.59 GiB/s = 28.55 GB/s (+7.4% unit factor)', 751, 231, { size: 11, color: K.hi, font: 'mono' });
      }
    }, { st: 0 });

    s.step('HBM3 delivers ~3,000 GB/s inside the GPU, NVLink delivers 786 GB/s across a node, and storage sits 100x to 2,500x lower.', t => {
      t.mark();
    });
    s.step('Storage bandwidth sets the floor for data loading and checkpoint stalls, with /scratch 23.5x faster than /admin Lustre.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Converting p. 191 binary GiB/s into decimal GB/s aligns storage bars with NVLink and EFA decimal specs.');
      t.mark();
    });
    s.step('A SmolLM3 checkpoint is 40.09 GiB: weights, FP32 master and AdamW moments, no gradients. It writes in 1.5 s on /scratch, 9.5 s on /fsx, 35.5 s on /admin, and 36.8 s on /root.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Those are disk rates at peak. One GPU also has to push the data through its 14.2 GB/s host link, which takes 3.0 s.');
      t.mark();
    });
    s.step('Our local Apple M3 Max APFS SSD shows the same block-size climb: sequential reads rise from 0.51 GiB/s (64K) to 5.14 GiB/s (8M). Writes are flat near 4.6 GiB/s, since one flush covers the whole file.', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      say(t, n, 'One read at a time: a 64 KiB read takes 121 μs, an 8 MiB read, 128 times larger, only 1,521 μs. One laptop drive stays well below the 8-drive RAID 0 stripe.');
      t.mark();
    });
    s.step('Watch unit drift on p. 193: 26.59 GiB/s (binary 1024^3) equals 28.55 GB/s (decimal 10^9), a 7.37% difference.', t => {
      t.to(L, { st: 4 }, { dur: 0.65 });
      say(t, n, 'Mixing GiB/s and GB/s in one summary sentence introduces avoidable 7.4% comparison error.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 4: s-dcgm-pipeline (4 steps)
  (function () {
    const s = new Companion.Scene('#s-dcgm-pipeline');
    title(s, 'Resilient Training Lifecycle: Diagnostics, Monitoring, Backup and Evals (pp. 194–198)');
    const n = F.note(s, 'Production readiness turns hardware failures from multi-day outages into automated, bounded interruptions.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      // Top row: 4-stage pipeline boxes
      const stages = [
        { x: 34, w: 204, title: '1. Upfront Tests', col: K.base, sub: 'DCGM + GPU Fryer', foot: '2 bad GPUs caught' },
        { x: 264, w: 204, title: '2. Fixed Slurm Pool', col: K.cand, sub: '48 active + 1 spare', foot: 'Same nodes tracked' },
        { x: 494, w: 204, title: '3. Live Telemetry', col: K.lr, sub: 'Prometheus + Grafana', foot: 'Slack throttle alerts' },
        { x: 724, w: 204, title: '4. Async S3 + Evals', col: K.ok, sub: 'Local -> S3 -> LightEval', foot: 'W&B / Trackio curves' },
      ];
      stages.forEach((sg, i) => {
        const active = st >= i;
        fade(ctx, active ? 1 : 0.34, () => {
          panel(ctx, sg.x, 62, sg.w, 128, { color: sg.col, fill: sg.col, fillAlpha: st === i ? 0.16 : 0.08, radius: 9, title: sg.title, titleColor: sg.col });
          tx(ctx, sg.sub, sg.x + sg.w / 2, 122, { size: 13, color: C.WHITE, bold: true });
          tx(ctx, sg.foot, sg.x + sg.w / 2, 152, { size: 11.5, color: C.GREY_A });
        });
        if (i < 3) vec(ctx, sg.x + sg.w + 2, 126, stages[i + 1].x - 2, 126, active ? C.WHITE : C.GREY_D, { width: 2.2 });
      });

      // Bottom left: DCGM diagnostic coverage matrix (visible columns from p-194.png)
      panel(ctx, 34, 218, 486, 240, { title: 'DCGM Diagnostic Levels (visible cols, p. 194)', color: C.GREY_D, titleColor: C.WHITE });
      const cols = ['SW', 'PCIe/NVL', 'Mem', 'Mem BW', 'Diag', 'Stress'];
      const rows = [
        ['r1 (Short)', 'Seconds', [1, 1, 1, 0, 0, 0]],
        ['r2 (Med)', '< 2 min', [1, 1, 1, 1, 1, 0]],
        ['r3 (Long)', '< 30 min', [1, 1, 1, 1, 1, 1]],
        ['r4 (XLong)', '1–2 hr', [1, 1, 1, 1, 1, 1]],
      ];
      cols.forEach((cl, j) => tx(ctx, cl, 206 + j * 53, 266, { size: 10.5, color: C.GREY_B }));
      rows.forEach((rw, i) => {
        const yy = 304 + i * 34;
        const hi = st === 0 && i === 1;
        if (hi) {
          ctx.save(); ctx.fillStyle = K.base; ctx.globalAlpha *= 0.14; rrect(ctx, 44, yy - 13, 466, 26, 5); ctx.fill(); ctx.restore();
        }
        tx(ctx, rw[0], 50, yy, { size: 11.5, color: C.WHITE, align: 'left', bold: hi });
        tx(ctx, rw[1], 124, yy, { size: 10.5, color: C.GREY_B, align: 'left', font: 'mono' });
        rw[2].forEach((ok, j) => {
          dot(ctx, 206 + j * 53, yy, ok ? K.ok : C.GREY_D, ok ? 6 : 3.5, { hollow: !ok });
        });
      });
      tx(ctx, 'Note: col 8 ("Tar...") is right-clipped in p-194.png PDF export.', 277, 442, { size: 10.5, color: C.GREY_C });

      // Bottom right: Hot-spare + S3 checkpoint flow & StarCoder post-mortem
      panel(ctx, 542, 218, 386, 114, { title: 'Cluster Allocation (48 + 1 Nodes)', color: K.cand, titleColor: K.cand });
      // Draw 48 tiny active squares + 1 spare
      for (let i = 0; i < 48; i++) {
        const col = i % 16, row = Math.floor(i / 16);
        ctx.save();
        ctx.fillStyle = (st === 1 && i === 21) ? K.spike : K.cand;
        ctx.globalAlpha *= (st === 1 && i === 21) ? 0.95 : 0.72;
        ctx.fillRect(560 + col * 18, 258 + row * 18, 13, 13);
        ctx.restore();
      }
      // Spare node
      ctx.save();
      ctx.fillStyle = K.hi;
      rrect(ctx, 868, 267, 42, 32, 5);
      ctx.fill();
      ctx.restore();
      tx(ctx, 'Spare', 889, 283, { size: 11, color: '#0b0d12', bold: true });
      if (st >= 1) vec(ctx, 866, 283, 560 + 5 * 18 + 15, 258 + 18 + 7, K.hi, { width: 1.8, dash: [4, 3], u: st === 1 ? R(p, 0, 1) : 1 });

      facts(ctx, 542, 344, 386, [
        ['Save cadence', '2 h (288 ckpts / 24 d)', K.ok],
        ['Local retention', '1 latest copy only', K.cand],
        ['Offload target', 'S3 confirmed -> rm local', K.base],
        ['StarCoder 15B', 'rm -rf cost 1 day', K.spike],
      ], { title: 'Checkpoint Safety Policy (p. 198)', color: K.spike, lh: 21, size: 11.5 });
    }, { st: 0 });

    s.step('Upfront burn-in tests combine GPU Fryer and DCGM diagnostics (r2 checks software, PCIe/NVLink, memory, bandwidth, and diagnostics in under 2 minutes; targeted stress starts at r3), catching two bad GPUs.', t => {
      t.mark();
    });
    s.step('A fixed 48-node Slurm reservation keeps node health histories consistent, while one hot spare runs evals and swaps in immediately on failure.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Treating the spare node like a spare tire removes queue wait time when a node drops out.');
      t.mark();
    });
    s.step('Prometheus scrapes DCGM metrics including DCGM_FI_DEV_CLOCK_THROTTLE_REASONS into Grafana and Slack alerts before nodes crash the job.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      say(t, n, 'Proactive drainage lets you swap a degrading GPU at a clean checkpoint boundary instead of crashing mid-step.');
      t.mark();
    });
    s.step('Every 2 hours, nanotron saves one local checkpoint, confirms S3 backup before deleting locally, triggers LightEval, and logs to W&B or Trackio.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Automated backups prevent a StarCoder 15B repeat, where a leftover rm -rf deleted final checkpoints and cost a full day.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 5: s-thermal-straggler (5 steps)
  (function () {
    const s = new Companion.Scene('#s-thermal-straggler');
    title(s, 'Thermal Throttling Cascade: One Slow GPU Bottlenecks Every Collective (p. 197)');
    const n = F.note(s, 'Schematic curve anchored to p-197.png values (480 GB/s at 1–2 nodes, ~340 to 355 GB/s for 3 to 13, ~105 to 80 GB/s at 15 and 16).');

    const msgTicks = ['10 B', '1 KB', '100 KB', '10 MB', '100 MB', '1 GB', '9.3 GB'];
    // Illustrative schematic curves matching p-197.png shape & headline anchors.
    const c1 = [[0, 0.2], [1, 1], [2, 18], [3, 185], [4, 400], [5, 445], [6, 482]];
    const c8 = [[0, 0.1], [1, 0.5], [2, 3], [3, 38], [4, 155], [5, 272], [6, 356]];
    const c13 = [[0, 0.1], [1, 0.4], [2, 2], [3, 33], [4, 122], [5, 247], [6, 338]];
    const c14 = [[0, 0.1], [1, 0.4], [2, 2], [3, 33], [4, 127], [5, 250], [5.65, 308], [5.96, 80]];
    const cThrot = [[0, 0.1], [1, 0.3], [2, 1], [3, 20], [4, 52], [5, 105], [6, 80]];

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const P = axes({
        x: 78, y: 66, w: 506, h: 356,
        xr: [0, 6], yr: [0, 520],
        xt: [0, 1, 2, 3, 4, 5, 6], yt: [0, 100, 200, 300, 400, 500],
        fx: i => msgTicks[i], fy: v => `${v}`,
        xlab: 'AllReduce message size (log spacing, schematic)',
        ylab: 'Bandwidth (GB/s)', ylabDx: 48,
      });
      P.draw(ctx);

      clipFrame(ctx, P.x, P.y, P.w, P.h, () => {
        polyline(ctx, P, c1, K.lr, { width: 2.4, u: st === 0 ? 1 : 1 });
        if (st >= 1) polyline(ctx, P, c8, K.base, { width: 2.4, u: st === 1 ? R(p, 0, 1) : 1 });
        if (st >= 2) polyline(ctx, P, c13, K.cand, { width: 2.6, u: st === 2 ? R(p, 1, 2) : 1 });
        if (st >= 3) polyline(ctx, P, c14, K.data, { width: 2.2, dash: [6, 4], u: st === 3 ? R(p, 2, 3) : 1 });
        if (st >= 3) polyline(ctx, P, cThrot, K.spike, { width: 3.1, u: st === 3 ? R(p, 2, 3) : 1 });
      });

      if (st >= 3) {
        const dropX = P.X(5.4), yHi = P.Y(330), yLo = P.Y(98);
        fade(ctx, Bt(p, 3, 4), () => {
          vec(ctx, dropX, yHi, dropX, yLo + 6, K.spike, { width: 2.2, head: 8 });
          ctx.save();
          ctx.fillStyle = '#090b10';
          rrect(ctx, P.X(4.15), P.Y(194), 98, 22, 4);
          ctx.fill();
          ctx.restore();
          tx(ctx, '-70% collapse', P.X(4.73), P.Y(183), { size: 11.5, color: K.spike, bold: true });
        });
      }

      legend(ctx, 90, 82, [
        { label: '1–2 nodes (480 GB/s)', color: K.lr },
        { label: '8 nodes (~355 GB/s)', color: K.base },
        { label: '13 nodes (~338 GB/s)', color: K.cand },
        { label: '14 nodes (drops to ~80 at 8.6 GB)', color: K.data, dash: [6, 4] },
        { label: '15–16 nodes (~105→80 GB/s)', color: K.spike },
      ], { vertical: true, rowH: 20, size: 11.5 });

      // Right panel: synchronous barrier race diagram (nodes 8..15 sequentially)
      panel(ctx, 608, 62, 326, 396, { title: 'Synchronous AllReduce Barrier', color: C.GREY_D, titleColor: C.WHITE });
      const nNodes = 8;
      const barBase = 696, barFull = 212;
      const throtOn = st >= 3;
      const prog = st === 4 ? R(p, 3, 4) : 1;
      for (let i = 0; i < nNodes; i++) {
        const yy = 108 + i * 32;
        const nodeNum = 8 + i;
        const slow = throtOn && nodeNum === 14;
        const frac = slow ? 1.0 : 0.29;
        tx(ctx, slow ? 'Slow node' : `Node ${nodeNum}`, 620, yy + 7, { size: 11.5, color: slow ? K.spike : C.GREY_B, align: 'left', font: 'mono' });
        ctx.save();
        ctx.fillStyle = slow ? K.spike : K.cand;
        rrect(ctx, barBase, yy, barFull * frac * (st === 4 ? clamp(prog * (slow ? 1 : 3.4)) : 1), 15, 3);
        ctx.fill();
        if (throtOn && !slow) {
          ctx.fillStyle = K.spike;
          ctx.globalAlpha *= 0.22;
          rrect(ctx, barBase + barFull * 0.29, yy, barFull * 0.71, 15, 3);
          ctx.fill();
        }
        ctx.restore();
      }
      if (throtOn) {
        seg(ctx, barBase + barFull, 98, barBase + barFull, 360, K.hi, { width: 1.8, dash: [4, 4] });
        tx(ctx, 'barrier = max t_{i}', barBase + barFull - 4, 375, { size: 11.5, color: K.hi, align: 'right', font: 'math' });
        tx(ctx, 'Idle wait (71% of the collective)', barBase + barFull * 0.64, 398, { size: 11, color: K.spike });
      }
      panel(ctx, 624, 412, 294, 34, { color: K.hi, fill: K.hi, fillAlpha: 0.08, radius: 6 });
      tx(ctx, throtOn ? '1 throttled GPU drags all peers down.' : 'Healthy peers finish in lockstep.', 771, 429, { size: 11.5, color: throtOn ? K.hi : K.ok });
    }, { st: 0 });

    s.step('At 1 to 2 nodes, large-message AllReduce climbs smoothly to ~480 GB/s as payload amortizes collective launch latency.', t => {
      t.mark();
    });
    s.step('Expanding to 8 nodes introduces inter-node fabric hops, settling near 355 GB/s for multi-GB gradient tensors.', t => {
      t.to(L, { st: 1 }, { dur: 0.7 });
      say(t, n, 'Small messages (< 100 KB) stay latency-bound near zero bandwidth regardless of node count.');
      t.mark();
    });
    s.step('Through 13 nodes, large-message bandwidth stays near 340 GB/s, so adding nodes does not by itself slow the collective.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'All healthy nodes finish their local compute and enter the AllReduce barrier together.');
      t.mark();
    });
    s.step('With 15 and 16 nodes, one thermally throttled GPU holds the collective at ~105 GB/s (~80 GB/s at 9.3 GB). The 14-node curve also falls to ~80 GB/s at the largest sizes.', t => {
      t.to(L, { st: 3 }, { dur: 0.85 });
      say(t, n, 'The other healthy nodes are forced to idle at the synchronous barrier waiting for the slowest participant.');
      t.mark();
    });
    s.step('Because distributed training runs at max <i>t</i><sub><i>i</i></sub>, thermal checks and DCGM throttle alerts protect the entire cluster, not just one card.', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      say(t, n, 'Note: p-196.png Grafana screenshot failed to render in the PDF export; p-197.png preserves the AllReduce collapse.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 6: s-young-daly (5 steps, code panel)
  (function () {
    const s = new Companion.Scene('#s-young-daly', {
      code: {
        title: 'Young–Daly renewal model',
        lang: 'py',
        lines: [
          ['1', 'tau_y = sqrt(2 * delta * M)'],
          ['2', 'waste = delta/tau + tau/(2*M) + R/M'],
          ['3', 'E_T = expm1((tau + delta)/M) * (M + R)'],
          ['4', 'goodput = tau / E_T'],
        ],
        vars: { tau_y: K.hi, delta: K.lr, M: K.base, tau: K.cand, waste: K.spike, goodput: K.ok, E_T: K.data, R: K.mem },
      },
    });
    title(s, 'Optimal Checkpoint Interval: Young–Daly Tradeoff (M = 24 h MTBF)');
    const n = F.note(s, 'Added theory quantifying p. 198 cadence: saving too often burns I/O stall; saving too rarely burns rollback work.');

    const M = 24.0;
    const exactWaste = (tau, d, rH) => {
      const eCycle = Math.expm1((tau + d) / M) * (M + rH);
      return 1 - tau / eCycle;
    };
    const exactTauOpt = d => {
      const tauY = Math.sqrt(2 * d * M);
      let lo = Math.min(1e-6 * M, 0.1 * tauY);
      let hi = M * (1 - 1e-9);
      for (let i = 0; i < 90; i++) {
        const mid = 0.5 * (lo + hi);
        const val = (1 - mid / M) * Math.exp((mid + d) / M) - 1;
        if (val > 0) lo = mid; else hi = mid;
      }
      return 0.5 * (lo + hi);
    };
    const curves = [
      { label: '/scratch sync (1.5 s, R=5m)', d: 1.5078 / 3600, rH: 5.0 / 60.0, col: K.ok },
      { label: '/fsx WekaFS (9.5 s, R=5m)', d: 9.523 / 3600, rH: 5.0 / 60.0, col: K.base },
      { label: '/admin Lustre (35.5 s, R=5m)', d: 35.48 / 3600, rH: 5.0 / 60.0, col: K.lr },
      { label: 'Heavy stall (6 min, R=10m)', d: 6.0 / 60.0, rH: 10.0 / 60.0, col: K.spike },
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const P = axes({
        x: 78, y: 66, w: 540, h: 356,
        xr: [0.08, 4.5], yr: [0, 14],
        xt: [0.5, 1, 2, 3, 4], yt: [0, 3, 6, 9, 12],
        fx: v => `${v}h`, fy: v => `${v}%`,
        xlab: 'Checkpoint interval τ (hours)',
        ylab: 'Total waste fraction (%)', ylabDx: 44,
      });
      P.draw(ctx);

      const sample = cv => {
        const pts = [];
        for (let i = 0; i <= 90; i++) {
          const tau = 0.08 + (4.5 - 0.08) * i / 90;
          const w = 100 * exactWaste(tau, cv.d, cv.rH);
          pts.push([tau, w]);
        }
        return pts;
      };

      clipFrame(ctx, P.x, P.y, P.w, P.h, () => {
        if (st <= 1) {
          const cv = curves[3];
          const ioPts = [], rbPts = [];
          for (let i = 0; i <= 90; i++) {
            const tau = 0.08 + (4.5 - 0.08) * i / 90;
            ioPts.push([tau, 100 * cv.d / tau]);
            rbPts.push([tau, 100 * (0.5 * tau + cv.rH) / M]);
          }
          polyline(ctx, P, ioPts, K.lr, { width: 2.1, dash: [6, 4] });
          polyline(ctx, P, rbPts, K.data, { width: 2.1, dash: [3, 4] });
        }
        polyline(ctx, P, sample(curves[3]), K.spike, { width: 2.7, u: 1 });
        if (st >= 2) polyline(ctx, P, sample(curves[2]), K.lr, { width: 2.4, u: st === 2 ? R(p, 1, 2) : 1 });
        if (st >= 3) polyline(ctx, P, sample(curves[1]), K.base, { width: 2.4, u: st === 3 ? R(p, 2, 3) : 1 });
        if (st >= 3) polyline(ctx, P, sample(curves[0]), K.ok, { width: 2.4, u: st === 3 ? R(p, 2, 3) : 1 });
      });

      // 2 h and 4 h playbook markers with opaque backdrops so lines never pierce text
      if (st >= 4) {
        [2, 4].forEach(h => {
          seg(ctx, P.X(h), P.y, P.X(h), P.y + P.h, K.cand, { width: 1.4, dash: [5, 4] });
          ctx.save();
          ctx.fillStyle = '#090b10';
          rrect(ctx, P.X(h) - 16, P.y + 4, 32, 18, 4);
          ctx.fill();
          ctx.restore();
          tx(ctx, `${h} h`, P.X(h), P.y + 13, { size: 11, color: K.cand, font: 'mono' });
        });
      }

      // Exact renewal optimal dots matching facts() card
      const showDots = st >= 1 ? (st === 1 ? [3] : st === 2 ? [3, 2] : [3, 2, 1, 0]) : [3];
      showDots.forEach(idx => {
        const cv = curves[idx];
        const tauOpt = exactTauOpt(cv.d);
        const wOpt = 100 * exactWaste(tauOpt, cv.d, cv.rH);
        if (tauOpt >= 0.08 && tauOpt <= 4.5 && wOpt <= 14) {
          dot(ctx, P.X(tauOpt), P.Y(wOpt), cv.col, 5.5, { hollow: true, width: 2.3 });
          if (idx === 3 && st >= 1) {
            seg(ctx, P.X(tauOpt), P.Y(wOpt), P.X(tauOpt), P.y + P.h, K.hi, { width: 1.3, dash: [4, 4] });
            ctx.save();
            ctx.fillStyle = '#090b10';
            rrect(ctx, P.X(tauOpt) - 52, P.Y(wOpt) - 28, 104, 19, 4);
            ctx.fill();
            ctx.restore();
            tx(ctx, `τ* = ${(tauOpt * 60).toFixed(1)} m`, P.X(tauOpt), P.Y(wOpt) - 18.5, { size: 11, color: K.hi, font: 'math' });
          }
        }
      });

      facts(ctx, 642, 66, 294, [
        ['MTBF (M)', '24 h (assumed)', K.base],
        ['Restart (R)', '5 min (10m heavy)', K.mem],
        ['/scratch τ*', '8.5 min (99.1%)', K.ok],
        ['/fsx τ*', '21.3 min (98.2%)', K.base],
        ['/admin τ*', '40.9 min (96.8%)', K.lr],
        ['6 min stall τ*', '127.5 min (90.5%)', K.spike],
      ], { title: 'Exact Renewal Optima', color: C.GREY_D, lh: 23, size: 11.5 });

      facts(ctx, 642, 266, 294, [
        ['Test regime', 'd=0.25h, M=6h, R=0.5h', C.GREY_A],
        ['MC cycles', '40,000 renewals', K.data],
        ['MC E[T]', '2.2007 ± 0.0047 h', K.ok],
        ['Exact E[T]', '2.2013 h (z = 0.13)', K.hi],
        ['1st-ord G', '62.50% vs 68.14%', K.spike],
      ], { title: 'Monte Carlo Check (checks/)', color: K.hi, lh: 22, size: 11.5 });

      // Legend in the open space above the curves (steps 1 and 2), then bottom right below them
      if (st <= 1) {
        ctx.save();
        ctx.fillStyle = '#090b10';
        rrect(ctx, 296, 72, 232, 68, 6);
        ctx.fill();
        ctx.restore();
        legend(ctx, 306, 88, [
          { label: 'Exact waste (R=10m)', color: K.spike },
          { label: '1st-ord stall δ/τ', color: K.lr, dash: [6, 4] },
          { label: '1st-ord rollback (τ/2+R)/M', color: K.data, dash: [3, 4] },
        ], { vertical: true, rowH: 19, size: 10.8 });
      } else {
        ctx.save();
        ctx.fillStyle = '#090b10';
        rrect(ctx, 368, 314, 244, 86, 6);
        ctx.fill();
        ctx.restore();
        legend(ctx, 378, 329, curves.map(c => ({ label: c.label, color: c.col })), { vertical: true, rowH: 19, size: 10.8 });
      }
    }, { st: 0 });

    s.step('Checkpointing balances two opposing wastes: writing too often burns δ/τ in I/O stalls, while writing too rarely loses τ/(2M) in rollback.', {
      hl: ['2'], tok: ['waste', 'delta', 'tau', 'M', 'R'], watch: { M: '24 h', R: '10 min' }, trace: 'W(tau) = delta/tau + (tau/2 + R)/M'
    }, t => { t.mark(); });
    s.step('For a 6-minute stall (R = 10 min, M = 24 h), exact renewal hits τ* = 127.5 min (9.48% waste, 90.5% goodput), vs Young’s 131.5 min estimate.', {
      hl: ['1'], tok: ['tau_y', 'delta', 'M'], watch: { delta: '6 min', tau_y: '131.5 m', tau_exact: '127.5 m' }, trace: 'exact tau* = 127.5 m; Young = 131.5 m'
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'Notice R cancels out of the derivative dW/dτ = 0 under the renewal model where restart is uninterrupted.');
      t.mark();
    });
    s.step('Switching to /admin Lustre (35.5 s write) pulls the optimum left to 40.9 min and raises goodput to 96.8%.', {
      hl: ['3', '4'], tok: ['E_T', 'goodput'], watch: { delta: '35.5 s', goodput: '96.8%' }, trace: 'tau_exact = 40.9 min, waste = 3.17%'
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      t.mark();
    });
    s.step('Fast local /scratch NVMe (1.51 s peak) pushes optimal saves down to 8.5 min (99.1% goodput), so each failure loses only minutes.', {
      hl: ['4'], tok: ['goodput', 'tau'], watch: { delta: '1.51 s', goodput: '99.1%' }, trace: 'tau_exact = 8.5 min (scratch sync)'
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      say(t, n, 'Because /scratch has RAID 0 zero parity, fast local saves must immediately offload to durable S3.');
      t.mark();
    });
    s.step('The book’s 2 h and 4 h cadences sit far right of the fast-storage optima: on /scratch they waste 4.5% and 8.4%, against 0.9% at 8.5 min.', {
      hl: ['3', '4'], tok: ['E_T', 'goodput'], watch: { M: '24 h', tau: '2 h, 4 h' }, trace: 'waste(2 h) = 4.46%, waste(4 h) = 8.43%'
    }, t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Our 24 h between failures is an assumption; the book prints none. With one failure a week the same cadences waste 0.7% and 1.3%.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 7: s-cluster-sizing (4 steps, code panel)
  (function () {
    const s = new Companion.Scene('#s-cluster-sizing', {
      code: {
        title: 'Cluster sizing (p. 199)',
        lang: 'py',
        lines: [
          ['1', 'C = 6 * N * D'],
          ['2', 'eff = peak_tf * mfu_rel'],
          ['3', 'raw = C / (eff * T_sec)'],
          ['4', 'gpus = ceil(raw / 8) * 8'],
        ],
        vars: { C: K.lr, N: K.base, D: K.data, eff: K.ok, peak_tf: K.cand, mfu_rel: K.hi, raw: K.loss, gpus: K.ok },
      },
    });
    title(s, 'SmolLM3 GPU Cluster Sizing: Achieved 720 TF vs Datasheet 989.4 TF (p. 199)');
    const n = F.note(s, 'Using datasheet peak instead of measured GEMM peak hides a 104-GPU shortfall: the 4-week run takes 5.41 weeks (+35.3%).');

    const bars = [
      { label: 'Datasheet trap\n(989.4 TF x 30%)', raw: 275.7, rnd: 280, nodes: 35, wk: 5.41, col: K.spike },
      { label: 'SmolLM3 plan\n(720 TF x 30%)', raw: 378.9, rnd: 384, nodes: 48, wk: 3.95, col: K.ok },
      { label: 'sm_75 bug\n(500 TF x 30%)', raw: 545.6, rnd: 552, nodes: 69, wk: 2.75, col: K.lr },
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      // Top equation waterfall strip
      panel(ctx, 28, 56, 904, 88, { color: C.GREY_D, radius: 9 });
      // The plan's numbers: C in step 1, the rest in step 2; later steps compare other rates below
      const litBoxes = [[0], [1, 2, 3], [], []][Math.round(st)] || [];
      const boxes = [
        [48, 'C = 6 × 3B × 11T', '1.98 × 10^{23} FLOPs', K.lr],
        [282, 'eff = 720 × 0.30', '216 TF/s per GPU', K.ok],
        [508, 'T = 4 wk × 604,800', '2.419 × 10^{6} s', K.base],
        [726, 'raw = C / (eff × T)', '378.91 → 384 GPUs', K.hi],
      ];
      boxes.forEach((b, i) => {
        panel(ctx, b[0], 70, 190, 60, { color: b[3], fill: b[3], fillAlpha: litBoxes.includes(i) ? 0.17 : 0.08, radius: 7 });
        tx(ctx, b[1], b[0] + 95, 89, { size: 11.5, color: b[3], font: 'sans' });
        tx(ctx, b[2], b[0] + 95, 112, { size: 12.5, color: C.WHITE, bold: true });
        if (i < 3) tx(ctx, ['÷  (', '×', ')  ='][i], [260, 490, 712][i], 100, { size: 13.5, color: C.GREY_B, bold: true });
      });

      // Bottom left: bar comparison of GPU counts
      const P = axes({
        x: 92, y: 186, w: 460, h: 224,
        xr: [0, 3], yr: [0, 640],
        xt: [], yt: [0, 160, 320, 480, 640],
        fy: v => String(v),
        ylab: 'GPUs required (rounded to 8-GPU nodes)', ylabDx: 52,
      });
      P.draw(ctx);

      const shown = st === 0 ? [1] : st === 1 ? [1] : st === 2 ? [0, 1] : [0, 1, 2];
      bars.forEach((b, i) => {
        if (!shown.includes(i)) return;
        const bx = P.x + 28 + i * 144;
        const u = (st === 2 && i === 0) ? R(p, 1, 2) : (st === 3 && i === 2) ? R(p, 2, 3) : 1;
        const val = b.rnd * u;
        const by = P.Y(val);
        ctx.save();
        ctx.fillStyle = b.col;
        ctx.globalAlpha *= 0.82;
        rrect(ctx, bx, by, 96, P.Y(0) - by, 5);
        ctx.fill();
        ctx.restore();
        tx(ctx, `${b.rnd} GPUs`, bx + 48, by - 22, { size: 12, color: b.col, font: 'mono', bold: true });
        tx(ctx, `raw ${b.raw.toFixed(1)}`, bx + 48, by - 8, { size: 10.5, color: C.GREY_A, font: 'mono' });
        const ls = b.label.split('\n');
        tx(ctx, ls[0], bx + 48, P.y + P.h + 15, { size: 11.5, color: C.WHITE });
        tx(ctx, ls[1], bx + 48, P.y + P.h + 31, { size: 10.5, color: C.GREY_B, font: 'mono' });
      });

      // Right facts card: exact MFU caveat + schedule slip
      facts(ctx, 590, 186, 342, [
        ['Model x tokens', '3B x 11T (p. 199)', K.data],
        ['11.1T stage sum', 'raw 382.36 → 384', K.base],
        ['Datasheet MFU', '216 / 989.4 = 21.8%', K.hi],
        ['Achieved util.', '216 / 720 = 30.0%', K.ok],
        ['280-GPU actual', '5.41 wk (+35.3%)', K.spike],
        ['sm_75 regression', '552 GPUs (69 nodes)', K.lr],
      ], { title: 'Sizing Sensitivity (checks/)', color: C.GREY_D, lh: 26, size: 12 });

      panel(ctx, 590, 392, 342, 62, { color: K.hi, fill: K.hi, fillAlpha: 0.08, radius: 7 });
      wrap(ctx, '48 nodes x 8 H100s = 384 = 2^{7} × 3 GPUs leaves 5.1 GPUs of buffer above 378.91 raw for restarts.', 604, 412, 314, { size: 11.5, color: K.hi });
    }, { st: 0 });

    s.step('SmolLM3 computes <i>C</i> = 6<i>ND</i> = 1.98 × 10<sup>23</sup> FLOPs for 3B parameters over 11T tokens.', {
      hl: ['1'], tok: ['C', 'N', 'D'], watch: { N: '3B', D: '11T', C: '1.98e23' }, trace: 'C = 6 * 3e9 * 11e12 = 1.98e23 FLOPs'
    }, t => { t.mark(); });
    s.step('At 30% of the measured 720 TF/s BF16 GEMM ceiling (216 TF/s effective), 4 weeks yields 378.91 raw GPUs, rounding up to 384 (48 nodes).', {
      hl: ['2', '3', '4'], tok: ['eff', 'raw', 'gpus'], watch: { eff: '216 TF/s', raw: '378.91', gpus: '384' }, trace: '1.98e23 / (216e12 * 2.419e6) = 378.91'
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      t.mark();
    });
    s.step('Substituting the 989.4 TF/s datasheet peak at 30% predicts only 275.7 raw (280 GPUs), causing a 5.41-week run if effective speed stays 216 TF/s.', {
      hl: ['2', '3'], tok: ['peak_tf', 'raw'], watch: { peak_tf: '989.4 TF', raw: '275.74' }, trace: '280 GPUs at 216 TF/s takes 5.41 weeks'
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      say(t, n, '216 TF/s equals 30.0% of the 720 TF/s kernel ceiling, which is 21.8% strict datasheet MFU.');
      t.mark();
    });
    s.step('An old-architecture kernel bug (sm_75 fallback at 500 TF/s, p. 161) would inflate the 4-week budget to 552 GPUs (69 nodes).', {
      hl: ['2', '4'], tok: ['peak_tf', 'gpus'], watch: { peak_tf: '500 TF', gpus: '552' }, trace: '545.63 raw -> 69 nodes = 552 GPUs'
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 8: s-amdahl-scaling (5 steps)
  (function () {
    const s = new Companion.Scene('#s-amdahl-scaling');
    title(s, "Amdahl's Law Strong Scaling: Speedup S(P) and Efficiency E(P) (p. 200)");
    const n = F.note(s, 'Under fixed serial fraction s, speedup caps at 1/s no matter how many GPUs P you rent.');

    const sVals = [
      { key: '0.00', label: 's = 0.00 (ideal)', col: K.ok },
      { key: '0.01', label: 's = 0.01 (cap 100x)', col: K.lr },
      { key: '0.02', label: 's = 0.02 (cap 50x)', col: K.cand },
      { key: '0.05', label: 's = 0.05 (cap 20x)', col: K.base },
      { key: '0.10', label: 's = 0.10 (cap 10x)', col: K.data },
      { key: '0.20', label: 's = 0.20 (cap 5x)', col: K.spike },
    ];
    const pArr = [];
    for (let i = 0; i <= 100; i++) pArr.push(1 + 499 * i / 100);

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const PS = axes({
        x: 74, y: 66, w: 382, h: 318,
        xr: [1, 500], yr: [0, 200],
        xt: [1, 100, 200, 300, 400, 500], yt: [0, 50, 100, 150, 200],
        fx: String, fy: v => `${v}×`,
        xlab: 'Number of GPUs (P)', ylab: 'Speedup S(P)', ylabDx: 48,
      });
      const PE = axes({
        x: 540, y: 66, w: 382, h: 318,
        xr: [1, 500], yr: [0, 100],
        xt: [1, 100, 200, 300, 400, 500], yt: [0, 20, 40, 60, 80, 100],
        fx: String, fy: v => `${v}%`,
        xlab: 'Number of GPUs (P)', ylab: 'Efficiency E(P)', ylabDx: 48,
      });
      PS.draw(ctx);
      PE.draw(ctx);

      const maxIdx = st === 0 ? 6 : st === 1 ? 6 : st === 2 ? 6 : 6;
      const uDraw = st === 0 ? 1 : st === 1 ? R(p, 0, 1) : 1;

      clipFrame(ctx, PS.x, PS.y, PS.w, PS.h, () => {
        sVals.slice(0, maxIdx).forEach((sv, idx) => {
          const sf = parseFloat(sv.key);
          const ptsS = pArr.map(P => [P, 1 / (sf + (1 - sf) / P)]);
          const dash = sf >= 0.05 ? [6, 4] : [];
          const dim = st === 2 && sf !== 0.10;
          fade(ctx, dim ? 0.30 : 1, () => {
            polyline(ctx, PS, ptsS, sv.col, { width: (st === 2 && sf === 0.10) ? 3.2 : 2.3, dash, u: idx >= 3 ? uDraw : 1 });
          });
        });
        if (st >= 2) seg(ctx, PS.x, PS.Y(10), PS.x + PS.w, PS.Y(10), K.data, { width: 1.3, dash: [3, 4] });
        if (st >= 3) seg(ctx, PS.X(384), PS.y, PS.X(384), PS.y + PS.h, K.hi, { width: 1.7, dash: [5, 4] });
      });

      clipFrame(ctx, PE.x, PE.y, PE.w, PE.h, () => {
        sVals.slice(0, maxIdx).forEach((sv, idx) => {
          const sf = parseFloat(sv.key);
          const ptsE = pArr.map(P => [P, 100 / (P * sf + (1 - sf))]);
          const dash = sf >= 0.05 ? [6, 4] : [];
          const dim = st === 2 && sf !== 0.10;
          fade(ctx, dim ? 0.30 : 1, () => {
            polyline(ctx, PE, ptsE, sv.col, { width: (st === 2 && sf === 0.10) ? 3.2 : 2.3, dash, u: idx >= 3 ? uDraw : 1 });
          });
        });
        if (st >= 3) seg(ctx, PE.X(384), PE.y, PE.X(384), PE.y + PE.h, K.hi, { width: 1.7, dash: [5, 4] });
      });

      // Endpoint annotations at P = 384 with opaque pills offset left of the dashed line
      if (st >= 3) {
        [[PS, 384], [PE, 384]].forEach(([AX, pv]) => {
          const lx = AX.X(pv) - 52;
          ctx.save();
          ctx.fillStyle = '#090b10';
          rrect(ctx, lx, AX.y + 6, 44, 18, 4);
          ctx.fill();
          ctx.restore();
          tx(ctx, 'P=384', lx + 22, AX.y + 15, { size: 10.5, color: K.hi, font: 'mono' });
        });
        [
          ['0.01', 79.5, 20.7, K.lr],
          ['0.05', 19.1, 4.96, K.base],
          ['0.10', 9.77, 2.54, K.data],
        ].forEach(([k, sv, ev, col]) => {
          dot(ctx, PS.X(384), PS.Y(sv), col, 4.5);
          dot(ctx, PE.X(384), PE.Y(ev), col, 4.5);
        });
      }

      if (st === 4) {
        // Place opaque callout inside PE upper-middle space strictly clear of s=0.00 (y=66) and P=384 (x=833)
        ctx.save();
        ctx.fillStyle = '#090b10';
        rrect(ctx, 594, 92, 224, 78, 7);
        ctx.fill();
        ctx.restore();
        panel(ctx, 594, 92, 224, 78, { color: K.ok, fill: K.ok, fillAlpha: 0.1, radius: 7 });
        wrap(ctx, 'Weak scaling grows GBS with P so per-GPU compute stays fixed, avoiding strong-scaling collapse.', 608, 110, 196, { size: 11.2, color: K.ok, lh: 16 });
      }

      // Clean legend strip across the middle below x labels
      legend(ctx, 48, 444, sVals.map(sv => ({ label: sv.label, color: sv.col, dash: parseFloat(sv.key) >= 0.05 ? [5, 3] : [] })), { gap: 11, size: 10.6 });
    }, { st: 0 });

    s.step('Amdahl strong scaling fixes total work and asks how speedup S(P) and efficiency E(P) behave as GPUs P grow from 1 to 500.', t => {
      t.mark();
    });
    s.step('Dashed curves (s = 0.05, 0.10, 0.20) bend almost immediately toward flat ceilings at 20x, 10x, and 5x.', t => {
      t.to(L, { st: 1 }, { dur: 0.8 });
      say(t, n, 'Even 1% unparallelizable overhead caps speedup at 100x and leaves 20.7% efficiency at 384 GPUs.');
      t.mark();
    });
    s.step('Highlighting s = 0.10: no cluster size ever exceeds 10x speedup, and efficiency plunges below 3% before reaching 400 GPUs.', t => {
      t.to(L, { st: 2 }, { dur: 0.7 });
      say(t, n, 'Here s is a share of the one-GPU run time. A 10% communication share measured on 384 GPUs is a 346x speedup, not a 10x cap.');
      t.mark();
    });
    s.step('At P = 384 GPUs, S(384) = 79.5x (20.7% eff.) for s = 0.01, 19.1x (5.0%) for s = 0.05, and 9.77x (2.54%) for s = 0.10.', t => {
      t.to(L, { st: 3 }, { dur: 0.75 });
      t.mark();
    });
    s.step('SmolLM3 used weak scaling instead: growing GBS with cluster size keeps compute per GPU constant.', t => {
      t.to(L, { st: 4 }, { dur: 0.75 });
      say(t, n, 'Read Amdahl with its hypothesis: constant total work W and fixed s. Weak scaling breaks both assumptions.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 9: s-memory-timeline (5 steps)
  (function () {
    const s = new Companion.Scene('#s-memory-timeline');
    title(s, "SmolLM3 Unsharded Single-GPU Memory Timeline: nanotron predict_memory (p. 202)");
    const n = F.note(s, 'Static state totals 52,785 MiB (= 18 B/param × 3.075B params); activations add 21,288 MiB for a 74,073 MiB peak.');

    const m = D.memory.componentsMib;
    // Stacked segments per phase: [bf16, fp32_p, fp32_g, opt, act]
    const phases = [
      { label: 'Model\nInit', parts: [m.bf16_model, 0, 0, 0, 0], total: 5865 },
      { label: 'Grad\nAccum', parts: [m.bf16_model, m.fp32_params, m.fp32_grads, 0, 0], total: 29325 },
      { label: '1st Fwd\nBwd', parts: [m.bf16_model, m.fp32_params, m.fp32_grads, 0, m.activations], total: 50613 },
      { label: 'Opt\nStep', parts: [m.bf16_model, m.fp32_params, m.fp32_grads, m.optimizer_states, 0], total: 52785 },
      { label: '2nd Fwd\nBwd', parts: [m.bf16_model, m.fp32_params, m.fp32_grads, m.optimizer_states, m.activations], total: 74073 },
      { label: '2nd Opt\nStep', parts: [m.bf16_model, m.fp32_params, m.fp32_grads, m.optimizer_states, 0], total: 52785 },
    ];
    const segMeta = [
      ['BF16 weights (2 B)', K.loss],
      ['FP32 master (4 B)', K.lr],
      ['FP32 grads (4 B)', K.cand],
      ['AdamW m,v (8 B)', K.base],
      ['Activations', K.pref],
    ];

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      const P = axes({
        x: 78, y: 66, w: 546, h: 332,
        xr: [0, 6], yr: [0, 88000],
        xt: [], yt: [0, 20000, 40000, 60000, 80000],
        fy: v => `${v / 1000}k`,
        ylab: 'Memory (MiB)', ylabDx: 46,
      });
      P.draw(ctx);

      // 80 GiB = 81,920 MiB H100 ceiling
      seg(ctx, P.x, P.Y(81920), P.x + P.w, P.Y(81920), K.spike, { width: 1.9, dash: [7, 4] });
      tx(ctx, 'H100 80 GiB = 81,920 MiB', P.x + 8, P.Y(81920) - 10, { size: 11, color: K.spike, align: 'left', font: 'mono' });

      phases.forEach((ph, i) => {
        const bx = P.x + 16 + i * 88;
        const bw = 60;
        // Step i + 1 talks about bar i: full height at every rest, dim until its step; the last bar comes with step 5
        const u = i >= 1 && i <= 4 ? regrow(p, i - 1, i, 0) : 1;
        const on = lit(p, Math.min(i, 4), 0.16);
        let acc = 0;
        fade(ctx, on, () => {
          ph.parts.forEach((val, j) => {
            if (val <= 0) return;
            const y0 = P.Y(acc * u);
            const y1 = P.Y((acc + val) * u);
            ctx.save();
            ctx.fillStyle = segMeta[j][1];
            ctx.globalAlpha *= 0.86;
            ctx.fillRect(bx, y1, bw, Math.max(0, y0 - y1));
            ctx.strokeStyle = C.BG;
            ctx.lineWidth = 1;
            ctx.strokeRect(bx, y1, bw, Math.max(0, y0 - y1));
            ctx.restore();
            acc += val;
          });
          tx(ctx, String(ph.total), bx + bw / 2, P.Y(ph.total * u) - 10, { size: 11, color: i === 4 ? K.hi : C.WHITE, font: 'mono', bold: i === 4 });
        });
        const ls = ph.label.split('\n');
        tx(ctx, ls[0], bx + bw / 2, P.y + P.h + 15, { size: 11, color: C.GREY_A });
        tx(ctx, ls[1], bx + bw / 2, P.y + P.h + 29, { size: 11, color: C.GREY_A });
      });

      if (st >= 3) {
        // Highlight lazy AdamW jump at Optimizer Step (bar 3)
        const xOpt = P.x + 16 + 3 * 88 + 30;
        const yBot = P.Y(29325), yTop = P.Y(52785);
        fade(ctx, Bt(p, 3, 4), () => {
          tx(ctx, '+23.5k', xOpt, (yBot + yTop) / 2, { size: 10.5, color: '#0b0d12', bold: true, font: 'mono' });
        });
      }

      if (st >= 4) {
        // Headroom bracket inside the 28 px gap between bar 4 (506) and bar 5 (534), clear of '74073'
        const xPk = P.x + 16 + 4 * 88 + 68;
        seg(ctx, xPk, P.Y(74073), xPk, P.Y(81920), K.hi, { width: 2 });
        seg(ctx, xPk - 6, P.Y(74073), xPk + 6, P.Y(74073), K.hi, { width: 1.6 });
        seg(ctx, xPk - 6, P.Y(81920), xPk + 6, P.Y(81920), K.hi, { width: 1.6 });
        tx(ctx, '7,847 free', xPk, P.Y(81920) - 18, { size: 10.5, color: K.hi, font: 'mono' });
      }

      // Right breakdown facts panel
      facts(ctx, 646, 66, 288, [
        ['Inferred N', '3.0749 B params', K.hi],
        ['BF16 weights', '5,865 MiB (2 B/p)', K.loss],
        ['FP32 master', '11,730 MiB (4 B/p)', K.lr],
        ['FP32 grads', '11,730 MiB (4 B/p)', K.cand],
        ['AdamW m, v', '23,460 MiB (8 B/p)', K.base],
        ['Static sum', '52,785 MiB (18 B/p)', C.WHITE],
        ['Activations', '21,288 MiB', K.pref],
        ['Overhead (sep.)', '104 MiB', K.data],
      ], { title: 'p-202.png Component Audit', color: C.GREY_D, lh: 24, size: 11.5 });

      panel(ctx, 646, 308, 288, 90, { color: K.hi, fill: K.hi, fillAlpha: 0.08, radius: 7 });
      wrap(ctx, 'Peak bar prints 74,073 MiB (52,785 + 21,288). Adding 104 MiB overhead gives 74,177 MiB (7,743 MiB headroom inside 80 GiB).', 660, 324, 260, { size: 11.5, color: K.hi });

      legend(ctx, 76, 456, segMeta.map(([label, color]) => ({ label, color, swatch: true })), { gap: 16, size: 11.5 });
    }, { st: 0 });

    s.step('The unsharded single-GPU memory timeline climbs from 5,865 MiB at init to 74,073 MiB on the second forward-backward pass, leaving little headroom.', t => {
      t.mark();
    });
    s.step('Allocating FP32 master weights (11,730 MiB) and FP32 gradients (11,730 MiB) lifts static memory to 29,325 MiB before the first step.', t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      say(t, n, 'From 5,865 MiB BF16 at 2 bytes/param, we infer N ≈ 3.075 billion parameters.');
      t.mark();
    });
    s.step('The first forward-backward pass adds 21,288 MiB of activations, hitting 50,613 MiB before AdamW moments exist.', t => {
      t.to(L, { st: 2 }, { dur: 0.75 });
      t.mark();
    });
    s.step('On step 1, AdamW lazily allocates m and v (+23,460 MiB), raising the static floor permanently to 52,785 MiB (= 18 B/param).', t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      say(t, n, 'Step 1 often looks safe until the first optimizer.step() triggers an unexpected out-of-memory crash.');
      t.mark();
    });
    s.step('On the second forward-backward pass, activations stack atop all 52,785 MiB to hit 74,073 MiB (74,177 MiB with 104 MiB overhead).', t => {
      t.to(L, { st: 4 }, { dur: 0.8 });
      say(t, n, 'With only 7.7 GiB left, scaling micro-batch size requires TP, PP, or ZeRO sharding.');
      t.mark();
    });
    s.done();
  })();

  // ------------------------------------------------------------------ Scene 10: s-3d-parallelism (4 steps, code panel)
  (function () {
    const s = new Companion.Scene('#s-3d-parallelism', {
      code: {
        title: 'SmolLM3 stage1_8T layout',
        lang: 'py',
        lines: [
          ['1', 'assert DP * TP * PP == 384'],
          ['2', 'GBS = DP * MBS * GA * SEQLEN'],
          ['3', 'tok_gpu = GBS / 384'],
          ['4', 'bubble = (PP - 1) / (GA + PP - 1)'],
        ],
        vars: { DP: K.base, TP: K.cand, PP: K.spike, GBS: K.ok, MBS: K.lr, GA: K.data, SEQLEN: K.pref, tok_gpu: K.hi, bubble: K.spike },
      },
    });
    title(s, 'SmolLM3 384-GPU Layout: TP = 2 Intra-Node NVLink, DP = 192 Inter-Node EFA (pp. 203–204)');
    const n = F.note(s, 'Mapping high-frequency TP = 2 inside NVLink and DP = 192 across EFA avoids PP bubbles and ZeRO collectives.');

    const L = layer(s, (ctx, p) => {
      const st = p.st;
      // Draw 4 representative nodes (of 48) showing 8 GPUs each = 4 TP=2 pairs
      panel(ctx, 24, 54, 608, 250, { title: 'Cluster Slice: 4 of 48 Nodes (Each Node = 8 H100s = 4 TP=2 Pairs)', color: C.GREY_D, titleColor: C.WHITE });
      for (let nd = 0; nd < 4; nd++) {
        const nx = 44 + nd * 144;
        panel(ctx, nx, 94, 130, 190, { title: `Node ${nd + 1}`, color: C.GREY_D, titleSize: 12 });
        for (let pr = 0; pr < 4; pr++) {
          const py = 128 + pr * 37;
          // TP=2 pair frame
          if (st >= 0) {
            ctx.save();
            ctx.strokeStyle = K.cand;
            ctx.lineWidth = st === 1 ? 2.1 : 1.3;
            rrect(ctx, nx + 11, py, 108, 28, 5);
            ctx.stroke();
            ctx.restore();
          }
          // GPU A, GPU B
          [0, 1].forEach(g => {
            const gx = nx + 17 + g * 56;
            ctx.save();
            ctx.fillStyle = g === 0 ? K.cand : K.base;
            ctx.globalAlpha *= 0.85;
            rrect(ctx, gx, py + 5, 40, 18, 3);
            ctx.fill();
            ctx.restore();
            tx(ctx, `G${pr * 2 + g}`, gx + 20, py + 14, { size: 10, color: '#0b0d12', bold: true, font: 'mono' });
          });
          // NVLink arrow between pair
          seg(ctx, nx + 58, py + 14, nx + 72, py + 14, K.hi, { width: 2.2 });
        }
      }
      // Inter-node EFA DP AllReduce line across top row of pairs
      if (st >= 2) {
        const u = st === 2 ? R(p, 1, 2) : 1;
        for (let nd = 0; nd < 3; nd++) {
          vec(ctx, 44 + nd * 144 + 118, 142, 44 + (nd + 1) * 144 + 12, 142, K.base, { width: 2.4, u });
        }
        tx(ctx, 'DP = 192 gradient AllReduce over inter-node EFA (~42 GB/s)', 328, 294, { size: 11, color: K.base });
      }

      // Bottom left: GBS factor bars + PP bubble comparison
      panel(ctx, 24, 320, 608, 142, { title: 'Why PP = 1 Beats PP = 4 When GRAD_ACC = 1', color: st === 3 ? K.spike : C.GREY_D, titleColor: st === 3 ? K.spike : C.WHITE });
      const drawSchedule = (y, label, stages, col) => {
        tx(ctx, label, 40, y + 14, { size: 11.5, color: col, align: 'left', bold: true });
        for (let slot = 0; slot < 8; slot++) {
          const sx = 178 + slot * 52;
          const busy = stages === 1 || (slot >= 1 && slot <= 4 && (slot === 1 || slot === 4 || stages === 4));
          // Show exact 1F1B for GA=1, PP=4: each stage active only 1/4 of time
          const isAct = stages === 1 ? true : (slot === 3 || slot === 4);
          ctx.save();
          ctx.fillStyle = isAct ? col : '#1d222c';
          ctx.globalAlpha *= isAct ? 0.85 : 0.7;
          rrect(ctx, sx, y, 46, 26, 4);
          ctx.fill();
          ctx.restore();
          tx(ctx, isAct ? 'F/B' : 'idle', sx + 23, y + 13, { size: 10.5, color: isAct ? '#0b0d12' : C.GREY_C, font: 'mono' });
        }
      };
      drawSchedule(362, 'PP=1 (0% bubble)', 1, K.ok);
      drawSchedule(402, 'PP=4, GA=1 (75%)', 4, K.spike);
      tx(ctx, '1F1B bubble = (PP - 1) / (GA + PP - 1)', 480, 444, { size: 11, color: C.GREY_B, font: 'mono' });

      // Right facts card
      facts(ctx, 654, 54, 280, [
        ['Total GPUs', '384 = 2⁷ × 3', K.hi],
        ['DP × TP × PP', '192 × 2 × 1', C.WHITE],
        ['ZeRO stage', 'ZeRO-0 (no shard)', K.ok],
        ['Static / GPU', '25.77 GiB', K.cand],
        ['MBS (seqs/GPU)', '3 sequences', K.lr],
        ['GRAD_ACC', '1 micro-batch', K.data],
        ['SEQLEN', '4,096 tokens', K.pref],
        ['Exact GBS', '2,359,296 tok', K.ok],
        ['Tokens / GPU', '6,144 (book: ~8K)', K.hi],
      ], { title: 'Chosen stage1_8T Config', color: K.cand, lh: 26, size: 11.5 });

      panel(ctx, 654, 344, 280, 118, { color: K.lr, fill: K.lr, fillAlpha: 0.08, radius: 7 });
      tx(ctx, 'Verified source slips (pp. 201–204)', 794, 364, { size: 11.5, color: K.lr, bold: true });
      wrap(ctx, '1. p. 203 calls MBS "tokens", yet GBS multiplies MBS by SEQLEN (sequences).\n2. 192×3×1×4,096 = 2.36M, not 2.3M.\n3. 2.36M/384 = 6,144 tok/GPU, not ~8K.', 668, 384, 254, { size: 10.8, color: C.GREY_A, lh: 16 });
    }, { st: 0 });

    s.step('Factorizing 384 = 2<sup>7</sup> × 3 gives 67 valid (TP, PP, DP) layouts with TP ∈ {1, 2, 3, 4, 6, 8}; SmolLM3 picks DP = 192, TP = 2, PP = 1.', {
      hl: ['1'], tok: ['DP', 'TP', 'PP'], watch: { DP: 192, TP: 2, PP: 1 }, trace: '192 * 2 * 1 = 384 GPUs (48 nodes)'
    }, t => { t.mark(); });
    s.step('TP = 2 splits each layer across two neighboring GPUs inside one node, keeping heavy per-layer collectives on 900 GB/s NVLink 4.0.', {
      hl: ['1'], tok: ['TP'], watch: { static_GPU: '25.77 GiB', link: 'NVLink' }, trace: '51.55 GiB / 2 = 25.77 GiB static/GPU'
    }, t => {
      t.to(L, { st: 1 }, { dur: 0.75 });
      t.mark();
    });
    s.step('DP = 192 replicas synchronize gradients once per step across EFA; ZeRO-0 avoids extra all-gather and reduce-scatter overhead.', {
      hl: ['2', '3'], tok: ['DP', 'GBS', 'MBS', 'GA', 'SEQLEN', 'tok_gpu'], watch: { GBS: '2,359,296', tok_gpu: '6,144' }, trace: '192 * 3 * 1 * 4096 = 2,359,296 tokens'
    }, t => {
      t.to(L, { st: 2 }, { dur: 0.8 });
      t.mark();
    });
    s.step('With only 1 micro-batch per step (GRAD_ACC = 1), PP = 4 would leave 75% of stage slots idle in pipeline bubbles; PP = 1 keeps 0% bubble.', {
      hl: ['4'], tok: ['PP', 'GA', 'bubble'], watch: { 'PP=1': '0%', 'PP=4': '75%' }, trace: '(4 - 1) / (1 + 4 - 1) = 3/4 = 75%'
    }, t => {
      t.to(L, { st: 3 }, { dur: 0.8 });
      t.mark();
    });
    s.done();
  })();

  Companion.applyOnly();
})();
