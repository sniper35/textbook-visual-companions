#!/usr/bin/env python3
"""Chapter 3 (Training overview) implementation examples: the code shown on the companion page, runnable.

    python3 books/lambert-rlhf/code/ch03_examples.py                     # numpy examples + self-test
    uv run --no-project --with numpy --with torch python books/lambert-rlhf/code/ch03_examples.py   # also the PyTorch ones

The page's listings are the regions marked `# [region: name]`, copied in by tools/listings.py, so what
the page shows is what this file runs. Notation follows the chapter: the state s is the prompt (or a
room temperature), the action a is the completion (or heater on/off), r is the reward.
"""
import math

import numpy as np

# [region: thermostat]
TEMPS = np.arange(55, 86)                  # every temperature the room can have, in °F: 31 states
TARGET, BAND, T_STEPS = 70, 2, 30          # reward band 68..72 °F, episode length


def rho0(s):
    """Initial-state distribution: the room starts anywhere from 60 to 80 °F, uniformly."""
    return 1 / 21 if 60 <= s <= 80 else 0.0


def transition(s, a, heat=2):
    """p(s' | s, a) as {s': prob}. Heater on: warms by `heat` (60%) or heat-1 (40%).
    Heater off: cools by 1 (70%) or stays (30%). The agent controls a, never these numbers."""
    moves = {heat: 0.6, heat - 1: 0.4} if a == 1 else {-1: 0.7, 0: 0.3}
    out = {}
    for d, p in moves.items():
        s2 = int(np.clip(s + d, TEMPS[0], TEMPS[-1]))
        out[s2] = out.get(s2, 0.0) + p
    return out


def reward(s, a):
    return 1.0 if abs(s - TARGET) <= BAND else 0.0       # +1 inside 68..72 °F, whatever the action


def threshold_policy(s):
    """Eq. (3) made slightly random: P(on | s) = 0.9 below 70 °F, 0.1 otherwise."""
    return 0.9 if s < TARGET else 0.1


def log_prob_trajectory(states, actions, pi=threshold_policy):
    """log p_pi(tau) of eq. (1): log rho0(s0) + sum_t [log pi(a_t|s_t) + log p(s_t+1|s_t,a_t)]."""
    logp = math.log(rho0(states[0]))
    for t, a in enumerate(actions):
        p_on = pi(states[t])
        logp += math.log(p_on if a == 1 else 1 - p_on)              # the policy's choice
        logp += math.log(transition(states[t], a)[states[t + 1]])    # the room's physics
    return logp
# [end]


# [region: reinforce]
def reinforce_thermostat(iters=300, batch=32, lr=0.1, seed=0, heat=2):
    """Learn P(on | s) = sigmoid(theta[s]) from scratch (theta = 0: a coin flip) by REINFORCE.
    The loop of section 3.1.1: observe a state, choose an action, receive a reward, update."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(len(TEMPS))                        # one logit per temperature
    curve = []
    for _ in range(iters):
        S = np.zeros((batch, T_STEPS), dtype=int)       # state indices      (B, T)
        A = np.zeros((batch, T_STEPS), dtype=int)       # actions, 1 = on    (B, T)
        R = np.zeros((batch, T_STEPS))                  # rewards            (B, T)
        s = rng.integers(60, 81, batch)                 # s0 ~ rho0
        for t in range(T_STEPS):
            i = s - TEMPS[0]
            p_on = 1 / (1 + np.exp(-theta[i]))
            a = (rng.random(batch) < p_on).astype(int)  # a_t ~ pi(. | s_t)
            S[:, t], A[:, t], R[:, t] = i, a, np.abs(s - TARGET) <= BAND
            up = np.where(rng.random(batch) < 0.6, heat, heat - 1)
            down = np.where(rng.random(batch) < 0.7, -1, 0)
            s = np.clip(s + np.where(a == 1, up, down), TEMPS[0], TEMPS[-1])
        G = R[:, ::-1].cumsum(1)[:, ::-1]               # reward-to-go, gamma = 1    (B, T)
        adv = G - G.mean(0, keepdims=True)              # baseline: batch mean at each t
        p_on = 1 / (1 + np.exp(-theta[S]))
        score = A - p_on                                # d log pi(a|s) / d theta[s] for a sigmoid policy
        grad = np.zeros_like(theta)
        np.add.at(grad, S, adv * score)                 # sum over every (episode, step) that visited s
        theta += lr * grad / batch                      # gradient ascent on expected return
        curve.append(R.sum(1).mean())
    return theta, np.array(curve)
# [end]


# [region: cartpole]
G, M_CART, M_POLE, HALF_LEN, FORCE, DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02   # the usual CartPole constants


def cartpole_step(state, a):
    """One Euler step of eqs. (5)-(9). state = (x, x_dot, theta, theta_dot); a = +FORCE or -FORCE."""
    x, x_dot, th, th_dot = state
    total = M_CART + M_POLE
    alpha = (a + M_POLE * HALF_LEN * th_dot ** 2 * math.sin(th)) / total                   # (5)
    th_acc = (G * math.sin(th) - math.cos(th) * alpha) / (
        HALF_LEN * (4 / 3 - M_POLE * math.cos(th) ** 2 / total))                           # (6)
    x_acc = alpha - M_POLE * HALF_LEN * th_acc * math.cos(th) / total                      # (7)
    x, x_dot = x + DT * x_dot, x_dot + DT * x_acc                                          # (8)
    th, th_dot = th + DT * th_dot, th_dot + DT * th_acc                                    # (9)
    done = abs(x) > 2.4 or abs(th) > 12 * math.pi / 180                                    # episode ends
    return (x, x_dot, th, th_dot), 0.0 if done else 1.0, done
# [end]


# [region: kl_optimum]
def kl_regularised_optimum(r, pi_ref, beta):
    """Exact maximiser of eq. (11) for one prompt with a finite set of completions:
    pi*(a) is proportional to pi_ref(a) * exp(r(a) / beta). Returns pi*, E[r], KL, objective."""
    logits = np.log(pi_ref) + r / beta
    pi = np.exp(logits - logits.max())
    pi /= pi.sum()
    exp_r = float(pi @ r)
    kl = float(pi @ (np.log(pi) - np.log(pi_ref)))          # reverse KL, sampled from pi
    return pi, exp_r, kl, exp_r - beta * kl
# [end]


def self_test_numpy(log):
    # eq. (1) on the trajectory of Scene 1: 65 -on-> 67 -on-> 69 -on-> 70 -off-> 69
    states, actions = [65, 67, 69, 70, 69], [1, 1, 1, 0]
    lp = log_prob_trajectory(states, actions)
    by_hand = (1 / 21) * 0.9 ** 4 * 0.6 * 0.6 * 0.4 * 0.7
    log(f"thermostat: p(tau) = {math.exp(lp):.6e}  by hand (1/21)(0.9^4)(0.6)(0.6)(0.4)(0.7) = {by_hand:.6e}")
    assert abs(math.exp(lp) - by_hand) < 1e-12
    ret = sum(reward(s, a) for s, a in zip(states, actions))
    log(f"thermostat: return of that trajectory (4 steps, gamma = 1) = {ret:.0f}")
    assert ret == 2

    theta, curve = reinforce_thermostat(seed=0)
    p_on = 1 / (1 + np.exp(-theta))
    log(f"REINFORCE (seed 0, 300 iterations x 32 episodes): return {curve[:10].mean():.2f} in the first 10 iterations, "
        f"{curve[-10:].mean():.2f} in the last 10")
    log("  learned P(on | s): " + "  ".join(f"{t}:{p:.2f}" for t, p in zip(TEMPS, p_on) if 62 <= t <= 76))
    assert curve[-10:].mean() > curve[:10].mean() + 5

    s, n = (0.0, 0.0, 0.05, 0.0), 0
    s1, r1, _ = cartpole_step(s, +FORCE)
    log(f"cartpole: from theta = 0.05 rad, one push of +10 N gives state {tuple(round(v, 6) for v in s1)}, reward {r1:.0f}")
    while True:                                   # push toward the side the pole leans: sign(theta)
        s, r, done = cartpole_step(s, FORCE if s[2] > 0 else -FORCE)
        n += 1
        if done or n >= 500:
            break
    log(f"cartpole: lean-following policy from theta = 0.05 lasts {n} steps")

    r = np.array([0.1, 0.6, 1.0, 1.2, 2.0])
    pi_ref = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    for beta in (10.0, 0.5, 0.1):
        pi, er, kl, obj = kl_regularised_optimum(r, pi_ref, beta)
        log_z = math.log(float(pi_ref @ np.exp(r / beta)))
        log(f"KL optimum beta = {beta:>4}: pi* = {np.round(pi, 3)}  E[r] = {er:.3f}  KL = {kl:.3f}  "
            f"objective = {obj:.4f}  beta*logZ = {beta * log_z:.4f}")
        assert abs(obj - beta * log_z) < 1e-9          # the optimum's value is beta * log Z


# [region: rlhf_reward]
def per_token_rewards(scores, logprobs, ref_logprobs, mask, beta=0.1):
    """Eq. (11) as most PPO-style RLHF trainers apply it: a KL penalty on every completion
    token and the reward model's one scalar on the last one. gamma = 1, so the return at
    token t is the plain sum of the rewards from t to the end.
    scores: (B,)   logprobs, ref_logprobs, mask: (B, L)"""
    kl = (logprobs - ref_logprobs) * mask                   # per-token log-ratio       (B, L)
    rewards = -beta * kl                                    # the penalty, every token  (B, L)
    L = mask.shape[-1]
    last = L - 1 - mask.flip(-1).argmax(-1)                 # index of the final token  (B,)
    rewards[torch.arange(len(scores)), last] += scores      # r_theta(s, a) lands once  (B, L)
    returns = rewards.flip(-1).cumsum(-1).flip(-1) * mask   # reward-to-go, gamma = 1   (B, L)
    return rewards, returns
# [end]


# [region: mopd]
def mopd_loss(student_logps, teacher_logps_by_name, teacher_of, mask):
    """Multi-teacher on-policy distillation (section 3.2.4, Chapter 12). The student wrote these
    completions; each one is scored, token by token, by the teacher of its prompt's domain.
    student_logps: (B, L) log pi_student of the sampled tokens, with grad
    teacher_logps_by_name: {name: (B, L)} the same tokens under each teacher, no grad
    teacher_of: list of B teacher names (the routing)   mask: (B, L) 1 on completion tokens"""
    teacher_logps = torch.stack([teacher_logps_by_name[n][i] for i, n in enumerate(teacher_of)])  # (B, L)
    adv = (teacher_logps - student_logps).detach()          # per-token advantage, stop-grad   (B, L)
    per_token = -adv * student_logps                        # REINFORCE form                   (B, L)
    return (per_token * mask).sum() / mask.sum()            # mean over completion tokens
# [end]


def self_test_torch(log):
    # The tokens of Scene 4: one completion of 5 tokens after a 3-token prompt (prompt masked out).
    logprobs = torch.tensor([[0.0, 0.0, 0.0, -1.2, -0.4, -1.6, -0.3, -0.9]])
    ref_logprobs = torch.tensor([[0.0, 0.0, 0.0, -1.5, -0.5, -1.0, -0.3, -1.4]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.float)
    scores = torch.tensor([0.8])
    rewards, returns = per_token_rewards(scores, logprobs, ref_logprobs, mask, beta=0.1)
    log("per-token rewards: " + " ".join(f"{v + 0.0:+.2f}" for v in rewards[0, 3:].tolist()))
    log("returns (gamma=1): " + " ".join(f"{v:+.2f}" for v in returns[0, 3:].tolist()))
    kl_sum = float(((logprobs - ref_logprobs) * mask).sum())
    log(f"sum of log-ratios over the completion = {kl_sum:.2f}; return at the first token = 0.8 - 0.1 * {kl_sum:.2f} "
        f"= {0.8 - 0.1 * kl_sum:.2f}")
    assert abs(returns[0, 3].item() - (0.8 - 0.1 * kl_sum)) < 1e-6
    assert abs(rewards[0, 7].item() - (0.8 - 0.1 * 0.5)) < 1e-6 and rewards[0, :3].abs().sum() == 0

    # MOPD: the expected gradient of the sampled loss equals the gradient of the exact reverse KL.
    torch.manual_seed(0)
    V = 6
    z = torch.randn(V, requires_grad=True)                   # student logits at one position
    t_logp = torch.log_softmax(torch.randn(V), -1)           # the routed teacher's distribution
    s_logp = torch.log_softmax(z, -1)
    exact = (s_logp.exp() * (s_logp - t_logp)).sum()         # KL(student || teacher), full vocabulary
    g_exact, = torch.autograd.grad(exact, z)
    g_sampled = torch.zeros(V)
    for v in range(V):                                       # expectation over the token the student samples
        s_logp = torch.log_softmax(z, -1)
        loss = mopd_loss(s_logp[v].view(1, 1), {"math": t_logp[v].view(1, 1)}, ["math"], torch.ones(1, 1))
        g, = torch.autograd.grad(loss, z)
        g_sampled += s_logp[v].exp().detach() * g
    err = float((g_sampled - g_exact).abs().max())
    log(f"MOPD: expected gradient of the sampled loss vs gradient of exact reverse KL, max |diff| = {err:.2e}")
    assert err < 1e-6

    # Routing: two prompts, two teachers.
    s_lp = torch.tensor([[-0.5, -1.0], [-2.0, -0.1]], requires_grad=True)
    teachers = {"math": torch.tensor([[-0.2, -1.5], [-9.0, -9.0]]), "code": torch.tensor([[-9.0, -9.0], [-1.0, -0.1]])}
    loss = mopd_loss(s_lp, teachers, ["math", "code"], torch.ones(2, 2))
    log(f"MOPD routed loss on 2 prompts x 2 tokens = {loss.item():.4f} (by hand: -(0.3*-0.5 - 0.5*-1.0 + 1.0*-2.0 + 0*-0.1)/4 = {-(0.3 * -0.5 + -0.5 * -1.0 + 1.0 * -2.0) / 4:.4f})")
    assert abs(loss.item() - (-(0.3 * -0.5 + -0.5 * -1.0 + 1.0 * -2.0) / 4)) < 1e-6


try:
    import torch
except ImportError:            # numpy-only run
    torch = None


def main():
    lines = []

    def log(msg):
        print(msg)
        lines.append(msg)

    self_test_numpy(log)
    if torch is not None:
        self_test_torch(log)
    else:
        log("(torch not installed: PyTorch examples skipped)")
    log("all checks passed")


if __name__ == "__main__":
    main()
