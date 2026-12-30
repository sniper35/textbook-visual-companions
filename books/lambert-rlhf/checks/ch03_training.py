#!/usr/bin/env python3
"""Chapter 3 (Training overview), Lambert RLHF: every measured number on the companion page.

    python3 books/lambert-rlhf/checks/ch03_training.py           # about half a minute on a laptop

Writes data/ch03-results.json and assets/ch03-data.js, and prints a log (keep it in data/).
Four parts:
  1. the thermostat of 3.1.1: exact expected returns (no sampling) of the random policy, eq. (3),
     the best fixed threshold and the optimal policy by dynamic programming, for three heater strengths;
  2. REINFORCE learning the thermostat from a coin-flip policy, 5 seeds;
  3. CartPole (3.1.2): episode lengths of three hand-written policies, 500 episodes each;
  4. eq. (11): the closed-form optimum against plain gradient ascent, and the reward-KL frontier.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "code"))
from ch03_examples import (TEMPS, TARGET, BAND, T_STEPS, cartpole_step, kl_regularised_optimum,  # noqa: E402
                           reinforce_thermostat, FORCE)

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


# ---------------------------------------------------------------- 1. thermostat, exactly
NS = len(TEMPS)
R_S = (np.abs(TEMPS - TARGET) <= BAND).astype(float)
D0 = np.where((TEMPS >= 60) & (TEMPS <= 80), 1 / 21, 0.0)


def P_matrix(heat):
    """P[a, s, s'] for the dynamics of code/ch03_examples.py (same numbers, as a matrix)."""
    P = np.zeros((2, NS, NS))
    for i, s in enumerate(TEMPS):
        for a, moves in ((1, {heat: 0.6, heat - 1: 0.4}), (0, {-1: 0.7, 0: 0.3})):
            for d, p in moves.items():
                j = int(np.clip(s + d, TEMPS[0], TEMPS[-1])) - TEMPS[0]
                P[a, i, j] += p
    return P


def evaluate(p_on, heat, T=T_STEPS):
    """Exact expected return of a stationary policy P(on|s) = p_on[s]: push the state distribution forward."""
    P, d, ret = P_matrix(heat), D0.copy(), 0.0
    for _ in range(T):
        ret += d @ R_S
        d = d @ (p_on[:, None] * P[1] + (1 - p_on)[:, None] * P[0])
    return ret


def dp_optimal(heat, T=T_STEPS):
    """Finite-horizon dynamic programming: optimal value from rho0, and the optimal first action per state."""
    P, V = P_matrix(heat), np.zeros(NS)
    for _ in range(T):
        Q = R_S[None, :] + P @ V           # Q[a, s]
        V, act = Q.max(0), Q.argmax(0)
    return float(D0 @ V), act, Q


def main():
    t00 = time.time()
    R = {}
    log("# Chapter 3 measurements (checks/ch03_training.py)")
    log(f"numpy {np.__version__}, {time.strftime('%Y-%m-%d')}")

    log("\n## 1. Thermostat: exact expected return over 30 steps (max 30), room starts uniform on 60..80 F")
    thermo = {}
    for heat in (2, 3, 4):
        rand = evaluate(np.full(NS, 0.5), heat)
        eq3 = evaluate((TEMPS < TARGET).astype(float), heat)
        soft = evaluate(np.where(TEMPS < TARGET, 0.9, 0.1), heat)
        thr = {int(c): evaluate((TEMPS < c).astype(float), heat) for c in range(64, 75)}
        best_c = max(thr, key=thr.get)
        opt, act, _ = dp_optimal(heat)
        on_states = [int(t) for t, a in zip(TEMPS, act) if a == 1]
        thermo[heat] = {"random": rand, "eq3": eq3, "soft": soft, "thresholds": thr, "best_threshold": best_c,
                        "best_threshold_value": thr[best_c], "optimal": opt, "optimal_on_t0": on_states}
        log(f"heater +{heat}/+{heat - 1}: random {rand:.3f}  eq.(3) on below 70: {eq3:.3f}  softened 0.9/0.1: {soft:.3f}  "
            f"best threshold: on below {best_c} -> {thr[best_c]:.3f}  optimal (DP): {opt:.3f}")
        log(f"   thresholds: " + "  ".join(f"<{c}:{v:.2f}" for c, v in thr.items()))
        log(f"   DP optimal first action: heater on at {min(on_states)}..{max(on_states)} F" if on_states else "   never on")
    R["thermostat"] = {str(k): v for k, v in thermo.items()}

    log("\n## 2. REINFORCE on the thermostat (heater +2/+1): 300 iterations x 32 episodes, lr 0.1, 5 seeds")
    curves, pons, finals = [], [], []
    for seed in range(5):
        theta, curve = reinforce_thermostat(seed=seed)
        p_on = 1 / (1 + np.exp(-theta))
        curves.append(curve)
        pons.append(p_on)
        finals.append(evaluate(p_on, 2))
        log(f"seed {seed}: sampled return first 10 iters {curve[:10].mean():.2f}, last 10 {curve[-10:].mean():.2f}; "
            f"exact value of the learned policy {finals[-1]:.3f}")
    C = np.array(curves)
    mean, se = C.mean(0), C.std(0, ddof=1) / math.sqrt(len(C))
    fin = np.array(finals)
    log(f"exact value of learned policies: {fin.mean():.3f} +- {fin.std(ddof=1) / math.sqrt(5):.3f} (s.e., 5 seeds); "
        f"optimal {thermo[2]['optimal']:.3f}, eq.(3) {thermo[2]['eq3']:.3f}, random {thermo[2]['random']:.3f}")
    pm = np.array(pons).mean(0)
    log("mean learned P(on|s): " + "  ".join(f"{t}:{p:.2f}" for t, p in zip(TEMPS, pm) if 60 <= t <= 80))
    R["reinforce"] = {"iter": list(range(1, len(mean) + 1))[::3], "mean": mean[::3].round(3).tolist(),
                      "se": se[::3].round(3).tolist(), "p_on": pm.round(3).tolist(), "temps": TEMPS.tolist(),
                      "final_exact": fin.round(3).tolist()}

    log("\n## 3. CartPole: 500 episodes per policy, start uniform in +-0.05, cap 500 steps")
    policies = {
        "random": lambda s, g: FORCE if g.random() < 0.5 else -FORCE,
        "lean": lambda s, g: FORCE if s[2] > 0 else -FORCE,
        "lean_spin": lambda s, g: FORCE if s[2] + 0.5 * s[3] > 0 else -FORCE,
    }
    cart = {}
    for name, pol in policies.items():
        g = np.random.default_rng(3)
        lens = []
        for _ in range(500):
            s, n = tuple(g.uniform(-0.05, 0.05, 4)), 0
            while n < 500:
                s, r, done = cartpole_step(s, pol(s, g))
                n += 1
                if done:
                    break
            lens.append(n)
        L = np.array(lens)
        cart[name] = {"mean": float(L.mean()), "se": float(L.std(ddof=1) / math.sqrt(len(L))),
                      "median": float(np.median(L)), "capped": float((L >= 500).mean())}
        log(f"{name:>10}: mean {L.mean():6.1f} +- {cart[name]['se']:.1f} steps, median {np.median(L):.0f}, "
            f"reached the 500 cap in {100 * (L >= 500).mean():.0f}%")
    log("sweep of k in a = F sign(theta + k theta_dot), 200 starts each (seed 3):")
    sweep = {}
    for k in (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0):
        g = np.random.default_rng(3)
        lens, by_x = [], 0
        for _ in range(200):
            s, n = tuple(g.uniform(-0.05, 0.05, 4)), 0
            while n < 500:
                s, r, done = cartpole_step(s, FORCE if s[2] + k * s[3] > 0 else -FORCE)
                n += 1
                if done:
                    by_x += abs(s[0]) > 2.4
                    break
            lens.append(n)
        L = np.array(lens)
        sweep[str(k)] = {"mean": float(L.mean()), "capped": float((L >= 500).mean())}
        log(f"  k = {k:<5} mean length {L.mean():6.1f}, reached 500 in {100 * (L >= 500).mean():5.1f}%, "
            f"failures by the track edge: {by_x}, by the angle: {int((L < 500).sum()) - by_x}")
    cart["sweep"] = sweep
    s, n = (0.0, 0.0, 0.05, 0.0), 0                     # Scene 2's start, run past the usual cap
    while n < 5000:
        s, r, done = cartpole_step(s, FORCE if s[2] + 0.5 * s[3] > 0 else -FORCE)
        n += 1
        if done:
            break
    cart["scene_long_run"] = {"steps": n, "x": s[0]}
    log(f"Scene 2 start (theta 0.05), k = 0.5, no cap: ends at step {n} with x = {s[0]:.3f} (the track edge)")
    R["cartpole"] = cart

    log("\n## 4. Eq. (11) on one prompt with five completions")
    r = np.array([0.1, 0.6, 1.0, 1.2, 2.0])
    pi_ref = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    worst = 0.0
    for beta in (2.0, 0.5, 0.2):
        pi, er, kl, obj = kl_regularised_optimum(r, pi_ref, beta)
        z = np.log(pi_ref).copy()                           # gradient ascent on the logits, from pi_ref
        for _ in range(200000):
            p = np.exp(z - z.max())
            p /= p.sum()
            f = r - beta * (np.log(p) - np.log(pi_ref))     # d objective / d p, up to a constant
            z += 2.0 * p * (f - p @ f)                      # softmax chain rule
        p = np.exp(z - z.max())
        p /= p.sum()
        obj_ga = float(p @ r - beta * p @ (np.log(p) - np.log(pi_ref)))
        worst = max(worst, abs(obj_ga - obj), float(np.abs(p - pi).max()))
        log(f"beta {beta}: closed form objective {obj:.6f}, gradient ascent {obj_ga:.6f}, max |pi diff| "
            f"{np.abs(p - pi).max():.1e}; E[r] {er:.3f}, KL {kl:.3f}")
    assert worst < 1e-6
    betas = np.exp(np.linspace(math.log(0.03), math.log(30), 61))
    front = [kl_regularised_optimum(r, pi_ref, b) for b in betas]
    R["kl"] = {"r": r.tolist(), "pi_ref": pi_ref.tolist(), "beta": betas.round(5).tolist(),
               "exp_r": [round(f[1], 5) for f in front], "kl": [round(f[2], 5) for f in front],
               "max_residual": worst}
    log(f"largest residual between the two routes: {worst:.1e}")

    out = HERE / "data" / "ch03-results.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(R, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    (HERE / "assets").mkdir(exist_ok=True)
    (HERE / "assets" / "ch03-data.js").write_text(
        "/* Generated by checks/ch03_training.py from data/ch03-results.json. Do not edit. */\nwindow.CH03 = " + text + ";\n",
        encoding="utf-8")
    log(f"\nwrote data/ch03-results.json ({out.stat().st_size} bytes) and assets/ch03-data.js; total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
