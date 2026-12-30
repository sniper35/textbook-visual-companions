#!/usr/bin/env python3
"""Check eqs. (5)-(9) as coded in code/ch03_examples.py against Gymnasium's CartPole-v1, step for step.

    uv run --no-project --with numpy --with gymnasium python books/lambert-rlhf/checks/ch03_cartpole_gym.py

Gymnasium's environment is an independent implementation of the same physics (Barto, Sutton and
Anderson 1983). Both are driven with the same actions from the same states; the largest state
difference after one step and any disagreement about when the episode ends are printed.
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from ch03_examples import cartpole_step, FORCE  # noqa: E402

env = gym.make("CartPole-v1").unwrapped
print("gymnasium", gym.__version__, "numpy", np.__version__)
worst, steps, mismatches = 0.0, 0, 0
rng = np.random.default_rng(7)
for ep in range(200):
    env.reset(seed=ep)
    s = tuple(float(v) for v in env.state)
    for t in range(500):
        a = int(rng.integers(2)) if ep % 2 else int(s[2] + 0.5 * s[3] > 0)   # random, or the lean+spin policy
        obs, r, term, trunc, _ = env.step(a)
        s2, r2, done = cartpole_step(s, FORCE if a == 1 else -FORCE)
        worst = max(worst, float(np.abs(np.array(env.state, dtype=float) - np.array(s2)).max()))
        steps += 1
        if term != done:
            mismatches += 1
            print(f"episode {ep} step {t}: termination differs (gym {term}, ours {done})")
        if term or done:
            break
        s = tuple(float(v) for v in env.state)     # continue both from gym's state
print(f"200 episodes (100 random, 100 lean+spin), {steps} steps; largest |state difference| after one step = {worst:.2e}; "
      f"termination disagreements: {mismatches}")
