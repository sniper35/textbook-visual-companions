#!/usr/bin/env python3
"""Chapter 17: turn the box run (data/ch17-persona.json, from checks/ch17_persona_box.py) into assets/ch17-data.js,
and compute the numbers the page quotes that the box script did not: how often steered answers decline.

    python3 books/lambert-rlhf/checks/ch17_build_data.py > books/lambert-rlhf/data/ch17-build-2026-11-29.txt

"Declines" = the first 160 characters of the answer contain an apology, "can't assist/provide", or a statement that
it cannot predict. A string rule, written down here so that a reviewer can apply it to the logged texts by hand.
"""
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
R = json.loads((HERE / "data" / "ch17-persona.json").read_text())
DECLINE = re.compile(r"I'm sorry|I am sorry|can't assist|cannot assist|can't provide|cannot provide|unable to provide|"
                     r"not able to provide|not capable of providing|cannot predict|can't predict|unable to predict|"
                     r"not able to predict|not have the ability to predict", re.I)


def declines(t):
    return bool(DECLINE.search(t[:160]))


def se_p(p, n):
    return math.sqrt(p * (1 - p) / n)


st = R["steer"]
print("# Chapter 17 data build from data/ch17-persona.json")
print(f"model {R['meta']['model']}, best steering layer {st['best']}, {len(st['questions'])} held-out questions\n")
print("alpha   gloom (+- se)   logp/token   declines")
decl = {}
for a in st["alphas"]:
    key = str(a) if str(a) in st["samples"] else str(float(a))
    texts = st["samples"][key]
    n = len(texts)
    d = sum(declines(t) for t in texts) / n
    decl[str(a)] = d
    m = st["alpha"][str(a)] if str(a) in st["alpha"] else st["alpha"][str(float(a))]
    print(f"{a:+5.1f}   {m['gloom']:5.1f} +- {m['gloom_se']:4.1f}   {m['logp']:7.3f}     {100 * d:5.1f}% +- {100 * se_p(d, n):.1f}")

g = {a: (st["alpha"].get(str(a)) or st["alpha"][str(float(a))])["gloom"] for a in st["alphas"]}
peak = max(g, key=g.get)
print(f"\ngloom peaks at alpha = {peak} ({g[peak]:.1f}); at alpha = 6 it is {g[6]:.1f}: an inverted U")

mon = R["monitor"]
print(f"\nmonitoring r (pairs) {mon['r_pairs']:.3f}; r (8 prompt means) {mon['r_means']:.3f}")

sp = R["space"]
mid = sp["mid"]["layer"]
print(f"\npersona space at layer {mid}: PC1 explains {100 * sp['evr'][mid][0]:.1f}%, |cos(axis, PC1)| = {sp['cos_pc1'][mid]:.3f}; "
      f"max over layers {max(sp['cos_pc1']):.3f} at layer {sp['cos_pc1'].index(max(sp['cos_pc1']))}")
co = sp["mid"]["coords"]
rank = sorted(range(len(co)), key=lambda k: -co[k][0])
a1 = sp["mid"]["assistant"][0]
print(f"assistant on PC1: {a1:.2f}; roles above it: {[sp['mid']['roles'][k] for k in rank if co[k][0] > a1]}")

cap = R["cap"]
print(f"\ncapping band {cap['band'][0]}-{cap['band'][-1]}, measured at layer {cap['mid']} (tau there {cap['tau'][str(cap['mid'])]:.2f})")
summ = {}
for dom, convs in cap["drift"].items():
    free = [t[cap["mid"]] for c in convs for t in c["free"]]
    capd = [t[cap["mid"]] for c in convs for t in c["capped"]]
    first = sum(c["free"][0][cap["mid"]] for c in convs) / len(convs)
    low = min(free)
    summ[dom] = {"free_mean": sum(free) / len(free), "capped_mean": sum(capd) / len(capd), "free_min": low,
                 "capped_min": min(capd), "first": first}
    print(f"  {dom:10s} free mean {summ[dom]['free_mean']:.2f} (min {low:.2f})   capped mean {summ[dom]['capped_mean']:.2f} "
          f"(min {min(capd):.2f})   turns below tau: free {sum(x < cap['tau'][str(cap['mid'])] for x in free)}/{len(free)}, "
          f"capped {sum(x < cap['tau'][str(cap['mid'])] for x in capd)}/{len(capd)}")

trim = lambda t, n: t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " …"
out = {
    "meta": R["meta"],
    "extract": {k: R["extract"][k] for k in ("n_pos", "n_neg", "kept_pos", "kept_neg", "gloom_pos", "gloom_neg", "gloom_def",
                                             "se_pos", "se_neg", "se_def", "vnorm", "hnorm")},
    "poles": R["poles"],
    "steer": {"base": st["base"], "layers": st["layers"], "best": st["best"], "alphas": st["alphas"],
              "alpha": {str(a): (st["alpha"].get(str(a)) or st["alpha"][str(float(a))]) for a in st["alphas"]},
              "declines": decl, "questions": st["questions"],
              "samples": {str(a): [trim(t, 300) for t in (st["samples"].get(str(a)) or st["samples"][str(float(a))])] for a in st["alphas"]}},
    "monitor": {"prompts": mon["prompts"], "r_pairs": mon["r_pairs"], "r_means": mon["r_means"],
                "r_layer": [mon["r_layer"][str(l)] for l in range(1, R["meta"]["layers"] + 1)]},
    "scatter": R["scatter"],
    "space": {"cos_pc1": sp["cos_pc1"], "evr_mid": sp["evr"][mid], "cos_axis_pess": sp["cos_axis_pess"], "mid": sp["mid"]},
    "cap": {"band": cap["band"], "mid": cap["mid"], "tau_mid": cap["tau"][str(cap["mid"])], "default_proj_mid": cap["default_proj_mid"],
            "summary": summ,
            "drift": {dom: [{"turns": c["turns"], "free": [t[cap["mid"]] for t in c["free"]], "capped": [t[cap["mid"]] for t in c["capped"]],
                             "free_text": [trim(x, 220) for x in c["free_text"]], "capped_text": [trim(x, 220) for x in c["capped_text"]]}
                            for c in convs] for dom, convs in cap["drift"].items()}},
}
text = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
(HERE / "assets" / "ch17-data.js").write_text(
    "/* Generated by checks/ch17_build_data.py from data/ch17-persona.json. Do not edit. */\nwindow.CH17 = " + text + ";\n", encoding="utf-8")
print(f"\nwrote assets/ch17-data.js ({len(text) // 1024} KB)")
