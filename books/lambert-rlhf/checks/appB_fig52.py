#!/usr/bin/env python3
"""Appendix B, Figure 52 (p. 245): read the bar heights off the book's raster and compare them with the
public AlpacaEval 2.0 leaderboard.

    python3 books/lambert-rlhf/checks/appB_fig52.py

Steps
1. `pdfimages` pulls the embedded figure (2561 x 1012 px) out of PDF page 245 into .scratch/.
2. Bars are found by colour (blue: length-controlled win rate; dark green: raw win rate), 13 per panel.
3. The y axis is calibrated from the tick labels themselves: the rows of dark text left of each panel's
   first bar form 10 (LC: 0-45%) and 9 (WR: 0-40%) clusters; their centres are regressed on the tick values.
   The fitted 0% line is compared with the bars' common bottom edge, a check that the calibration is right.
4. Each bar's top edge gives its value. The model names are typed in from the figure's x-axis labels
   (read from the page image) because OCR is not available here.
5. The values are compared with data/appB-alpacaeval2-leaderboard-2026-11-29.csv (fetched by
   checks/appB_alpaca.py from the alpaca_eval GitHub repository).
Writes data/appB-fig52.json; print the log into data/appB-fig52-2026-11-29.txt.
"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent.parent
SCR = ROOT / ".scratch" / "lambert-rlhf-appB"
PDF = Path.home() / "Downloads/rlhfbook_11_11.pdf"

# x-axis labels, left to right, read from the page image (PDF p. 245)
LC_NAMES = ["Claude 3 Opus", "GPT-4 0314", "Claude 3 Sonnet", "Orca-2.5+DNO (7B)", "Mistral Large", "GPT-4 0613",
            "Contextual AI", "Mistral Medium", "Yi Chat 34B", "Mixtral 8x7B v0.1", "GPT 3.5 Turbo 1106",
            "Mistral 7B v0.2", "LLAMA 2 Chat 70B"]
WR_NAMES = ["Orca-2.5+DNO (7B)", "Contextual AI", "Yi Chat 34B", "Claude 3 Opus", "Claude 3 Sonnet", "GPT-4 0314",
            "Mistral Medium", "Mistral Large", "Mixtral 8x7B v0.1", "GPT-4 0613", "Mistral 7B v0.2",
            "GPT 3.5 Turbo 1106", "LLAMA 2 Chat 70B"]
# figure label -> leaderboard row name (None: not on the public leaderboard)
CSV_NAME = {"Claude 3 Opus": "claude-3-opus-20240229", "GPT-4 0314": "gpt4_0314", "Claude 3 Sonnet": "claude-3-sonnet-20240229",
            "Orca-2.5+DNO (7B)": None, "Mistral Large": "mistral-large-2402", "GPT-4 0613": "gpt4_0613",
            "Contextual AI": "Contextual-KTO-Mistral-PairRM", "Mistral Medium": "mistral-medium", "Yi Chat 34B": "Yi-34B-Chat",
            "Mixtral 8x7B v0.1": "Mixtral-8x7B-Instruct-v0.1", "GPT 3.5 Turbo 1106": "gpt-3.5-turbo-1106",
            "Mistral 7B v0.2": "Mistral-7B-Instruct-v0.2", "LLAMA 2 Chat 70B": "llama-2-70b-chat-hf"}


def runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def panel(img, bar_mask, ticks, names):
    cols = runs(bar_mask.sum(0) > 30)
    assert len(cols) == 13, cols
    tops, bottoms = [], []
    for x0, x1 in cols:
        core = bar_mask[:, x0 + 8:x1 - 8].mean(1) > 0.5            # rows where the bar's middle is bar-coloured
        ys = np.where(core)[0]
        tops.append(ys.min()); bottoms.append(ys.max())
    # tick labels: dark text in the strip left of the first bar
    r, g, b = (img[..., k].astype(int) for k in range(3))
    dark = (r < 140) & (g < 140) & (b < 140) & (np.abs(r - g) < 25) & (np.abs(g - b) < 25)
    strip = dark[:, max(0, cols[0][0] - 110):cols[0][0] - 6]
    rows = runs(strip.sum(1) > 0)
    rows = [(a, z) for a, z in rows if z - a >= 6 and a < max(bottoms) + 30]     # glyph rows, not specks
    assert len(rows) == len(ticks), (len(rows), rows)
    centres = np.array([(a + z) / 2 for a, z in rows])
    vals = np.array(sorted(ticks, reverse=True), dtype=float)                       # top label first
    slope, icpt = np.polyfit(centres, vals, 1)
    resid = vals - (slope * centres + icpt)
    zero_px = -icpt / slope
    out = [{"name": n, "value": round(float(slope * (t - 0.5) + icpt), 2)} for n, t in zip(names, tops)]
    return out, {"tick_rows": len(rows), "px_per_point": round(float(-1 / slope), 3), "tick_fit_max_resid": round(float(np.abs(resid).max()), 3),
                 "zero_line_px": round(float(zero_px), 1), "bar_bottom_px": int(np.median(bottoms))}


def main():
    SCR.mkdir(parents=True, exist_ok=True)
    png = SCR / "fig52-000.png"
    if not png.exists():
        subprocess.run(["pdfimages", "-png", "-f", "245", "-l", "245", str(PDF), str(SCR / "fig52")], check=True)
    img = np.asarray(Image.open(png).convert("RGB"))
    r, g, b = (img[..., k].astype(int) for k in range(3))
    blue = (b > 150) & (b - r > 50)
    green = (g < 110) & (r < 110) & (b < 90) & (g > r) & (g - b > 5)
    half = img.shape[1] // 2
    lc, lc_cal = panel(img[:, :half], blue[:, :half], list(range(0, 50, 5)), LC_NAMES)
    wr, wr_cal = panel(img[:, half:], green[:, half:], list(range(0, 45, 5)), WR_NAMES)
    print(f"# Figure 52, p. 245: raster {img.shape[1]} x {img.shape[0]} px")
    print(f"calibration LC: {lc_cal}")
    print(f"calibration WR: {wr_cal}")

    lb = {row[""]: row for row in csv.DictReader(open(HERE / "data/appB-alpacaeval2-leaderboard-2026-11-29.csv"))}
    wr_by = {d["name"]: d["value"] for d in wr}
    rows = []
    print(f"\n{'model':22s} {'fig LC':>7s} {'board LC':>9s} {'fig WR':>7s} {'board WR':>9s}  note")
    for d in lc:
        n = d["name"]; key = CSV_NAME[n]; row = lb.get(key) if key else None
        blc = float(row["length_controlled_winrate"]) if row else None
        bwr = float(row["win_rate"]) if row else None
        note = ""
        if row and (abs(blc - d["value"]) > 1.0 or abs(bwr - wr_by[n]) > 1.0):
            note = "DIFFERS"
        if n == "GPT 3.5 Turbo 1106":
            alt = lb["gpt-3.5-turbo-0613"]
            note += f"  (gpt-3.5-turbo-0613 on the board: LC {float(alt['length_controlled_winrate']):.1f}, WR {float(alt['win_rate']):.1f})"
        print(f"{n:22s} {d['value']:7.1f} {blc if blc is not None else float('nan'):9.1f} {wr_by[n]:7.1f} {bwr if bwr is not None else float('nan'):9.1f}  {note}")
        rows.append({"name": n, "fig_lc": d["value"], "fig_wr": wr_by[n], "board_lc": blc, "board_wr": bwr,
                     "board_len": int(row["avg_length"]) if row else None, "csv": key})
    good = [x for x in rows if x["board_lc"] is not None and x["name"] != "GPT 3.5 Turbo 1106"]
    dlc = max(abs(x["fig_lc"] - x["board_lc"]) for x in good)
    dwr = max(abs(x["fig_wr"] - x["board_wr"]) for x in good)
    print(f"\nlargest |figure - leaderboard| over the {len(good)} other listed models: LC {dlc:.2f}, WR {dwr:.2f} points")
    rank_lc = {x["name"]: i + 1 for i, x in enumerate(sorted(rows, key=lambda x: -x["fig_lc"]))}
    rank_wr = {x["name"]: i + 1 for i, x in enumerate(sorted(rows, key=lambda x: -x["fig_wr"]))}
    for x in rows:
        x["rank_lc"], x["rank_wr"] = rank_lc[x["name"]], rank_wr[x["name"]]
    print("rank in figure (WR -> LC):", ", ".join(f"{x['name']} {x['rank_wr']}->{x['rank_lc']}" for x in rows))
    dno = next(x for x in rows if x["name"].startswith("Orca"))
    gpt = next(x for x in rows if x["name"] == "GPT-4 0314")
    print(f"Orca-2.5+DNO 7B: WR {dno['fig_wr']:.1f} vs GPT-4 0314 {gpt['fig_wr']:.1f}; LC {dno['fig_lc']:.1f} vs {gpt['fig_lc']:.1f}")
    json.dump({"lc_cal": lc_cal, "wr_cal": wr_cal, "rows": rows, "max_diff_lc": dlc, "max_diff_wr": dwr},
              open(HERE / "data/appB-fig52.json", "w"), indent=1)


if __name__ == "__main__":
    main()
