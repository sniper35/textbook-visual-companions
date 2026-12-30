"""Every number on the "Exploration, Distributional RL and Intrinsic Motivation" page (Murphy RL overview, 7.1 to 7.4).

    .venv/bin/python books/murphy-rl-overview/checks/ch07a_checks.py > books/murphy-rl-overview/data/ch07a-checks-2026-12-22.txt

Reads data/ch07a-runs-2026-12-22.json (written by checks/ch07a_train.py), repeats parts of it, and writes
assets/ch07a-data.js (window.CH07A). Seeded and deterministic; under a minute on a laptop.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / 'code'), str(BOOK / 'checks')]
import ch07a_examples as ex  # noqa: E402
import ch07a_train as tr  # noqa: E402

RUNS = json.loads(tr.OUT.read_text())
DATA = {}
np.set_printoptions(precision=4, suppress=True, linewidth=150)
r = tr.r


def section(title):
    print(f'\n== {title}')


def best_arm_named(X, mu1, mu2):
    """Expected simple regret after T pulls: gap times the chance that the arm with the lower success rate has the larger
    posterior mean (a tie is settled by a coin)."""
    T, wrong = len(X) - 1, 0.0
    n1, w1, w2, ok = ex.layer(T)
    like = np.where(ok, mu1 ** w1 * (1 - mu1) ** np.maximum(n1 - w1, 0) * mu2 ** w2 * (1 - mu2) ** np.maximum(T - n1 - w2, 0), 0)
    name1 = ex.choose((w1 + 1) / (n1 + 2), (w2 + 1) / (T - n1 + 2))
    assert abs((X * like).sum() - 1) < 1e-9
    return abs(mu1 - mu2) * float((X * like * ((1 - name1) if mu1 > mu2 else name1)).sum())


# ---------------------------------------------------------------- 7.1
def regret_one_world():
    section('7.1 one world: success rates 0.7 and 0.3, 20 pulls (exact)')
    turns = lambda t: np.full((1, 1, 1), 1.0 if t % 2 == 0 else 0.0)
    out = {}
    for name, f in (('thompson', lambda t: ex.policy_layer('thompson', t)), ('turns', turns), ('greedy', lambda t: ex.policy_layer('greedy', t))):
        X = ex.paths(f, 20)[20]
        reg, simple = ex.regret(X, 0.7, 0.3)[0, 0], best_arm_named(X, 0.7, 0.3)
        out[name] = [reg, reg / 0.4, simple]
        print(f'  {name}: cumulative regret {reg:.4f} = 0.4 x {reg / 0.4:.3f} pulls of the worse arm; simple regret {simple:.4f} (names the wrong arm with chance {simple / 0.4:.4f})')
    assert out['turns'][0] > out['thompson'][0] and out['turns'][2] < out['thompson'][2]
    rng, w, n, run = np.random.default_rng(0), np.zeros(2), np.zeros(2), []
    for _ in range(20):
        a = ex.thompson(w, n - w, rng)
        win = int(rng.random() < [0.7, 0.3][a])
        n[a] += 1
        w[a] += win
        run.append([a, win])
    bad = int(n[1])
    print(f'  one run of Thompson sampling, seed 0: arms {[a + 1 for a, _ in run]}, wins {[b for _, b in run]}; {bad} pulls of arm 2, wins {int(w.sum())}; '
          f'gap counted {0.4 * bad:.1f}; 14 - wins = {14 - int(w.sum())}')
    DATA['world'] = dict(run=run, exact={k: r(v, 4) for k, v in out.items()})


def regret_maps():
    section('7.1 all worlds: exact regret after 20 pulls on a grid of success rates')
    T, coarse, fine = 20, np.linspace(0, 1, 21), np.linspace(0, 1, 101)
    v, plan = ex.bayes_optimal(T)
    z, mm, weight = ex.minimax(T, coarse)
    print(f'  Bayes-optimal: expected wins {v:.4f}, Bayesian regret {T * 2 / 3 - v:.4f} = 20 x 2/3 - wins; minimax program: value {z:.4f}')
    DATA['maps'] = dict(T=T)
    for name, f in (('bayes', lambda t: plan[t]), ('minimax', lambda t: mm[t]), ('thompson', lambda t: ex.policy_layer('thompson', t))):
        X = ex.paths(f, T)[T]
        G, H, avg = ex.regret(X, coarse, coarse), ex.regret(X, fine, fine), ex.bayes_regret(X)
        G, H = (G + G.T) / 2, (H + H.T) / 2                 # toss a coin once for which arm is called arm 1 (changes only the program's policy)
        i, j = np.unravel_index(np.argmax(H), H.shape)
        top = [round(float(fine[i]), 2), round(float(fine[j]), 2)]
        print(f'  {name}: average {avg:.4f}, largest {H.max():.4f} at {top} (on the coarse grid {G.max():.4f}); in the world (0.7, 0.3) {ex.regret(X, 0.7, 0.3)[0, 0]:.4f}; symmetric: {np.allclose(G, G.T, atol=1e-6)}')
        DATA['maps'][name] = dict(map=r(G, 3), avg=round(avg, 4), max=round(float(H.max()), 4), at=top)
    m = DATA['maps']
    assert m['bayes']['avg'] < m['minimax']['avg'] < m['thompson']['avg'] and m['minimax']['max'] < m['bayes']['max'] < m['thompson']['max']
    # duality: the worst prior of the program makes its own Bayes-optimal regret equal to the minimax value
    on = {k: p for k, p in weight.items() if p > 1e-7}
    print(f'  hardest prior: {len(on)} worlds, gaps {sorted({round(float(abs(a - b)), 2) for a, b in on})}, total weight {sum(on.values()):.4f}')
    V = 0.0
    P = np.array(list(on.values()))
    M = np.array(list(on))
    layers = {}
    for t in range(T, -1, -1):                              # Bayes-optimal regret for that prior, by dynamic programming
        for n1 in range(t + 1):
            for w1 in range(n1 + 1):
                for w2 in range(t - n1 + 1):
                    if t == T:
                        layers[t, n1, w1, w2] = 0.0
                        continue
                    L = P * M[:, 0] ** w1 * (1 - M[:, 0]) ** (n1 - w1) * M[:, 1] ** w2 * (1 - M[:, 1]) ** (t - n1 - w2)
                    gap = M[:, 0] - M[:, 1]
                    q1 = (L * np.maximum(-gap, 0)).sum() + layers[t + 1, n1 + 1, w1 + 1, w2] + layers[t + 1, n1 + 1, w1, w2]
                    q2 = (L * np.maximum(gap, 0)).sum() + layers[t + 1, n1, w1, w2 + 1] + layers[t + 1, n1, w1, w2]
                    layers[t, n1, w1, w2] = min(q1, q2)
    V = layers[0, 0, 0, 0]
    print(f'  planning against that prior gives regret {V:.6f}, the minimax value is {z:.6f}')
    assert abs(V - z) < 1e-4                                # the solver meets its constraints to about 1e-5 here


def mdp_regret():
    section('7.1.1 regret in an MDP: (7.3) as printed against the footnote')
    # start: left -> dead end (pays 0 whatever one does), right -> cave (dig pays 1, leave pays 0). All other rewards 0.
    R = {('start', 'left'): 0, ('start', 'right'): 0, ('dead end', 'left'): 0, ('dead end', 'right'): 0, ('cave', 'left'): 0, ('cave', 'right'): 1}
    nxt, best = {'left': 'dead end', 'right': 'cave'}, 'right'
    s, printed, total = 'start', 0, 0
    for a in ('left', 'left'):
        printed += R[s, best] - R[s, a]
        total += R[s, a]
        s = nxt[a] if s == 'start' else None
    print(f'  agent that goes left: (7.3), rewards compared in the states the agent visits: {printed}; footnote, difference of the returns: {1 - total}')
    assert printed == 0 and 1 - total == 1


def moving():
    section('7.1.2 two arms (0.8, 0.2) that swap after 100 of 200 pulls: Thompson sampling')
    C = RUNS['change']
    print('  forgetting factor and dynamic regret, tuning runs:', list(zip(C['dials'], r(C['tune'], 2))), 'best', C['best'])
    for k in ('all', 'forget', 'told'):
        for b in (0, 1):
            x = C[k][b]
            print(f"  {k}, batch {b}: dynamic regret {x['dynamic']:.2f} (standard error {x['se']:.2f}), against the best single arm {x['static']:.2f}")
    print('  best single arm earns 0.8 x 100 + 0.2 x 100 = 100, the moving best 160; variation budget |0.2 - 0.8| + |0.8 - 0.2| = 1.2')
    got = tr.change_runs(1.0, 4000, 0)
    assert abs(160 - got.sum(1).mean() - C['all'][0]['dynamic']) < 1e-9
    half = (0.8 - got.mean(0)).cumsum()
    print(f"  all data: regret {half[99]:.2f} at the swap, {half[-1]:.2f} at the end")
    DATA['change'] = {k: dict(curve=C[k][0]['curve'], dyn=r(C[k][0]['dynamic'], 2), dyn2=r(C[k][1]['dynamic'], 2), se=r(C[k][0]['se'], 2), stat=r(C[k][0]['static'], 2)) for k in ('all', 'forget', 'told')}
    DATA['change']['best'] = C['best']


# ---------------------------------------------------------------- 7.2.1
def planning():
    section('7.2.1 planning over beliefs')
    b = ((3, 2), (0, 0))
    rows = []
    for h in range(1, 9):
        q = [ex.Q(b, a, h) for a in (0, 1)]
        rows.append([h, *q])
        print(f'  arm 1 with 3 wins and 2 losses, arm 2 untried, {h} pulls left: Q = {q[0]:.4f}, {q[1]:.4f}, difference {q[1] - q[0]:+.4f}')
    h = 5
    after = {k: ex.V(x, h - 1) for k, x in dict(w1=((4, 2), (0, 0)), l1=((3, 3), (0, 0)), w2=((3, 2), (1, 0)), l2=((3, 2), (0, 1))).items()}
    print('  5 pulls left, values of the four next beliefs with 4 left:', {k: round(v, 4) for k, v in after.items()})
    assert abs(4 / 7 * (1 + after['w1']) + 3 / 7 * after['l1'] - rows[4][1]) < 1e-12 and abs(0.5 * (1 + after['w2']) + 0.5 * after['l2'] - rows[4][2]) < 1e-12
    first = next(h for h, a, c in rows if c > a)
    print(f'  the untried arm becomes the better choice from {first} pulls left on (checked to 8)')
    twenty = [ex.Q(b, 1, k) - ex.Q(b, 0, k) for k in range(first, 26)]
    assert min(twenty) > 0
    print('  and it stays so up to 25 pulls left')
    DATA['plan'] = dict(rows=r(rows, 4), after={k: round(v, 4) for k, v in after.items()}, first=first)
    n = {h: math.comb(h + 4, 4) for h in (10, 100, 1000)}
    print('  beliefs of two arms with at most h pulls, C(h + 4, 4):', n, '; ten arms, h = 100: C(120, 20) =', f'{math.comb(120, 20):.2e}')
    count = sum((n1 + 1) * (t - n1 + 1) for t in range(11) for n1 in range(t + 1))
    assert count == n[10]
    first_moves = ex.bayes_optimal(20)[1][0]
    print(f'  first pull of the Bayes-optimal plan with 20 pulls: probability of arm 1 is {first_moves[0, 0, 0]} because Q is tied')


def gittins():
    section('7.2.1.1 Gittins index, uniform prior')
    tab = ex.gittins_table(0.9, 14)
    T = np.array([[tab[w + l, w] for l in range(6)] for w in range(6)])
    print('  gamma = 0.9, rows wins 0..5, columns losses 0..5\n', T.round(4))
    for w, l, pub in ((0, 0, 0.7029), (1, 0, 0.8001), (0, 1, 0.5001)):
        g = ex.gittins(w, l, 0.9)
        print(f'  ({w}, {l}): {g:.4f} by root finding, {T[w, l]:.4f} from the table')
        assert abs(g - T[w, l]) < 2e-6 and abs(g - pub) < 6e-5
    print(f'  untried arm: gamma 0.5: {ex.gittins(0, 0, 0.5):.4f}, 0.95: {ex.gittins(0, 0, 0.95):.4f}, 0.99: {ex.gittins(0, 0, 0.99):.4f} (by summing 600 steps)')
    DATA['gittins'] = dict(table=r(T, 3), line=[[round(p, 3), round(ex.arm_value(0, 0, p, 0.9), 4)] for p in np.linspace(0.5, 0.85, 36)])
    print(f'  three wins and two losses: index {T[3, 2]:.4f}, mean {4 / 7:.4f}; untried arm: index {T[0, 0]:.4f}, mean 0.5')


# ---------------------------------------------------------------- 7.2.2, 7.2.3
def thompson():
    section('7.2.2 Thompson sampling')
    p = ex.thompson_prob(12)[3, 2, 4]
    rng = np.random.default_rng(0)
    d = np.stack([rng.beta(3, 2, 8), rng.beta(5, 6, 8)], 1)
    print(f'  arm 1: 2 wins 1 loss, mean {3 / 5:.4f}; arm 2: 4 wins 5 losses, mean {5 / 11:.4f}; P(arm 1 better) = {p:.4f}')
    print('  first eight pairs of draws, seed 0:', d.round(3).tolist(), 'arm 1 chosen', int((d[:, 0] > d[:, 1]).sum()), 'of 8')
    more = ex.thompson_prob(120)[30, 20, 40]
    print(f'  ten times the data (20 of 30, 40 of 90): P(arm 1 better) = {more:.4f}')
    b = ((2, 1), (4, 5))
    q = [[ex.Q(b, a, h) for a in (0, 1)] for h in (1, 5, 10)]
    print('  planning on the first pair of counts, 1, 5 and 10 pulls left:', r(q, 4))
    x = np.linspace(0, 1, 101)
    pdf = lambda a, c: np.exp((a - 1) * np.log(np.clip(x, 1e-12, 1)) + (c - 1) * np.log(np.clip(1 - x, 1e-12, 1)) - ex.betaln(a, c))
    DATA['thompson'] = dict(p=round(p, 4), more=round(more, 4), draws=r(d, 3), pdf=[r(pdf(3, 2), 3), r(pdf(5, 6), 3)], pdf10=[r(pdf(21, 11), 3), r(pdf(41, 51), 3)])
    f = [np.mean([ex.thompson(np.array([2, 4]), np.array([1, 5]), rng) == 0 for _ in range(n)]) for n in (1000,)]
    print(f'  share of arm 1 in 1,000 choices: {f[0]:.3f}')
    DATA['thompson']['share'] = round(f[0], 3)


def ucb():
    section('7.2.3 upper confidence bounds')
    wins, n = np.array([6, 3, 1]), np.array([10, 6, 3])
    t = int(n.sum())
    width = np.sqrt(2 * np.log(t) / n)
    print(f'  three arms, wins {wins}, pulls {n}, t = {t}: means {wins / n}, widths sqrt(2 log t / N) {width}, bounds {wins / n + width}')
    w4 = np.sqrt(2 * np.log(t + 1) / np.array([10, 6, 4]))
    print(f'  after one more loss of arm 3: mean {1 / 4}, bounds {np.array([0.6, 0.5, 0.25]) + w4}')
    DATA['ucb'] = dict(wins=wins.tolist(), n=n.tolist(), mean=r(wins / n, 3), width=r(width, 3), next=r(np.array([0.6, 0.5, 0.25]) + w4, 3), width2=r(w4, 3))
    print(f'  chance allowed per side: t^-4 = {t ** -4.0:.2e}; with constant width c / sqrt(N) it is exp(-2 c^2) = {math.exp(-1):.3f} for c = 0.707 at every N')
    worst = 0
    for N in range(1, 41):                                  # Hoeffding: P(mean + u <= mu) <= exp(-2 N u^2)
        for mu in np.linspace(0.02, 0.98, 49):
            for c in (0.5, 0.7071, 1.0):
                miss = binom.cdf(math.ceil(N * mu - c * math.sqrt(N) - 1e-9), N, mu) if N * mu - c * math.sqrt(N) >= -1e-9 else 0.0
                k = np.arange(N + 1)
                miss = binom.pmf(k, N, mu)[k / N + c / math.sqrt(N) <= mu + 1e-12].sum()
                assert miss <= math.exp(-2 * c * c) + 1e-12
                worst = max(worst, miss / math.exp(-2 * c * c))
    print(f'  Hoeffding checked for N = 1..40, 49 success rates, three widths: the true chance is at most {worst:.3f} of the bound')
    # a constant width can lock the better arm out for ever: 0.707 / sqrt(k) < 0.5 needs k >= 3
    c, mu1, mu2 = 0.5 ** 0.5, 0.6, 0.5
    k = next(k for k in range(1, 50) if c / math.sqrt(k) < mu2)
    print(f'  constant width 0.707: after {k} losses in the first {k} pulls the bound of the better arm is {c / math.sqrt(k):.3f} < 0.5; chance of that start {0.4 ** k:.4f}')
    alive, lost = np.zeros(4002), 0.0                       # arm 2 (rate 0.5): chance that its bound ever falls below 0.408
    alive[0] = 1.0
    for n in range(1, 4001):
        new = np.zeros(4002)
        new[:n + 1] = 0.5 * alive[:n + 1]
        new[1:n + 1] += 0.5 * alive[:n]
        w = np.arange(n + 1)
        out = w / n + c / math.sqrt(n) < c / math.sqrt(k)
        lost += new[:n + 1][out].sum()
        new[:n + 1][out] = 0
        alive = new
        if n in (1000, 4000):
            print(f'  arm 2, whose rate is 0.5, falls below that bound at some time in its first {n} pulls with chance {lost:.4f}; so the start alone locks arm 1 out in about {0.4 ** k * (1 - lost):.4f} of all runs')
    DATA['lock'] = dict(k=k, bound=round(c / math.sqrt(k), 3), p=round(0.4 ** k, 4))


def comparison():
    section('7.2 exact Bayesian regret after 100 pulls, uniform prior; 15 dials per family, same criterion')
    T, E = RUNS['tune'], RUNS['exact']
    names = {'epsilon': 'epsilon-greedy, constant', 'epsilon/t': 'epsilon-greedy, c/t', 'ucb': 'UCB, c sqrt(log t / N)', 'ucb constant': 'UCB, c / sqrt(N)', 'thompson': 'Thompson, sharpened'}
    for f in tr.FAMILIES:
        x = T[f]
        print(f"  {names[f]}: best dial {x['best']:.4g} of {x['dial'][0]:.4g}..{x['dial'][-1]:.4g}, regret {min(x['regret']):.4f}{' (smallest dial tried)' if x['at_edge'] else ''}; all {r(x['regret'], 3)}")
    print('  the same dials by a continuous search between the neighbours on the grid:', {f: r(v, 4) for f, v in RUNS['fine'].items()})
    for f, d in (('ucb', T['ucb']['best']), ('thompson', 1.0), ('greedy', 0.0), ('epsilon', 0.0)):
        v = ex.bayes_regret(ex.paths(lambda t: ex.policy_layer(f, t, d), 100)[100])
        print(f'  recomputed, {f} {d:.4g}: {v:.4f}')
        if f in ('ucb', 'thompson'):
            assert abs(v - E[f'{f} {d:.4g}']['100']['bayes']) < 1e-9
    print('  method, then T = 25, 50, 100, 200: Bayesian regret | largest regret over worlds | regret in the world (0.7, 0.3)')
    for k, x in E.items():
        print(f'  {k:24s}', *(' '.join(f"{x[t][q]:7.3f}" for t in ('25', '50', '100', '200')) + ' |' for q in ('bayes', 'worst', 'fixed')))
        print(f"  {'':24s} factor per doubling, largest regret:", [round(x[b]['worst'] / x[a]['worst'], 3) for a, b in (('25', '50'), ('50', '100'), ('100', '200'))],
              '; added per doubling in (0.7, 0.3):', [round(x[b]['fixed'] - x[a]['fixed'], 3) for a, b in (('25', '50'), ('50', '100'), ('100', '200'))], '; worst world at 200:', x['200']['where'])
    best = E['bayes-optimal']['100']['bayes']
    assert all(x['100']['bayes'] > best for k, x in E.items() if k != 'bayes-optimal')
    # the unsharpened quadrature is exact; the sharpened one is checked by doubling its nodes
    old = ex.nodes
    a = ex.thompson_prob(60, T['thompson']['best'])
    ex.nodes = lambda m: old(2 * m)
    print(f"  sharpened Thompson: change when the quadrature nodes are doubled {np.abs(a - ex.thompson_prob(60, T['thompson']['best']))[ex.layer(60)[3] & True].max():.1e}")
    ex.nodes = old
    first = lambda t: (lambda n1, w1, w2, ok: ((w1 + 1) / (n1 + 2) >= (w2 + 1) / (t - n1 + 2) - 1e-12).astype(float))(*ex.layer(t))
    X = ex.paths(first, 100)[100]
    print(f"  ties: greedy that always gives ties to arm 1 has Bayesian regret {ex.bayes_regret(X):.4f} (coin: {E['greedy 0']['100']['bayes']:.4f}); in the world (0.7, 0.3) {ex.regret(X, .7, .3)[0, 0]:.3f}, in (0.3, 0.7) {ex.regret(X, .3, .7)[0, 0]:.3f}")
    for k, name in (('thompson 1', 'thompson'), ('greedy 0', 'greedy'), ('ucb 1.414', 'ucb1')):
        for q in ('fixed', 'worst'):
            for t in (25, 50, 100, 200):
                assert abs(RUNS['curves'][name][q][RUNS['curves']['T'].index(t)] - E[k][str(t)][q]) < 1e-9
    DATA['curves'] = {k: (v if k == 'T' else {q: r(x, 3) for q, x in v.items()}) for k, v in RUNS['curves'].items()}
    n2 = E['ucb 1.414']['200']['fixed'] / 0.4
    print(f'  UCB1 in (0.7, 0.3) after 200 pulls: {n2:.1f} pulls of the worse arm, whose width is sqrt(2 log 200 / {n2:.1f}) = {math.sqrt(2 * math.log(200) / n2):.3f}, against a gap of 0.4')
    DATA['tune'] = {f: dict(dial=T[f]['dial'], regret=r(T[f]['regret'], 4), best=T[f]['best']) for f in tr.FAMILIES}
    keep = ['bayes-optimal', 'greedy 0', 'epsilon 0.1'] + [f"{f} {T[f]['best']:.4g}" for f in tr.FAMILIES if f != 'epsilon'] + ['thompson 1', 'ucb 1.414']
    DATA['exact'] = {k: dict(bayes=[r(E[k][t]['bayes'], 3) for t in ('25', '50', '100', '200')], worst=[r(E[k][t]['worst'], 3) for t in ('25', '50', '100', '200')],
                             fixed=[r(E[k][t]['fixed'], 3) for t in ('25', '50', '100', '200')], where=[E[k][t]['where'] for t in ('25', '50', '100', '200')], map=r(E[k]['map'], 3)) for k in keep}
    print('  worst worlds for Thompson sampling at T = 25, 50, 100, 200:', [r(w, 2) for w in DATA['exact']['thompson 1']['where']])


def growth():
    section('7.1, 7.2 how regret grows: world (0.6, 0.5), 100,000 pulls, 1,000 runs per batch')
    B, M = RUNS['bandit'], RUNS['bandit']['marks']
    kl = 0.5 * math.log(0.5 / 0.6) + 0.5 * math.log(0.5 / 0.4)
    print(f'  Lai and Robbins: slope at least gap / KL(0.5, 0.6) = 0.1 / {kl:.5f} = {0.1 / kl:.3f} per unit of log T')
    i4, i5, i2, i3 = (M.index(10 ** k) for k in (4, 5, 2, 3))
    for k, x in B.items():
        if k == 'marks':
            continue
        for b in (0, 1):
            y = x[b]
            print(f"  {k:20s} batch {b}: T=100 {y['mean'][i2]:.2f}, 1,000 {y['mean'][i3]:.2f}, 10,000 {y['mean'][i4]:.2f}, 100,000 {y['mean'][i5]:.1f} (se {y['se'][i5]:.1f}), median {y['median'][i5]:.1f}; "
                  f"last factor of ten adds {(y['mean'][i5] - y['mean'][i4]) / math.log(10):.2f} per unit of log T; runs mostly on the worse arm after 10,000: {y['stuck']:.3f}")
        exact = RUNS['exact'][k]['100']['close']
        z = (x[0]['mean'][i2] - exact) / x[0]['se'][i2]
        assert abs(z) < 4
    for k in ('ucb 0.3873', 'thompson 1'):
        for b in (0, 1):
            print(f"  {k}, batch {b}: mean without the worst k of 1,000 runs {B[k][b]['without']}; runs with regret above 500: {B[k][b]['over500']}")
    c2 = RUNS['tune']['ucb']['best'] ** 2
    print(f'  UCB with c^2 = {c2:.3f}: after n losses the bound c sqrt(log t / n) reaches 0.5 at t = exp({0.25 / c2:.3f} n); n = 5, 6, 7: {[round(math.exp(0.25 / c2 * n)) for n in (5, 6, 7)]}; such a start has chance 0.4^n = {[round(0.4 ** n, 4) for n in (5, 6, 7)]}; '
          f'with n = {4 * c2:.2f} log T the regret is at least about T^{1 - 4 * c2 * math.log(2.5):.2f}; with c^2 = 2 the same start gives T^{1 - 8 * math.log(2.5):.2f}, so nothing')
    print('  at T = 100 every simulated mean agrees with the exact value within 4 standard errors')
    DATA['growth'] = dict(marks=M, slope=round(0.1 / kl, 3), **{k: dict(mean=r(x[0]['mean'], 2), se=r(x[0]['se'], 2), mean2=r(x[1]['mean'], 2), median=r(x[0]['median'], 2), stuck=[x[0]['stuck'], x[1]['stuck']]) for k, x in B.items() if k != 'marks'})


def context():
    section('Figure 7.1: Thompson sampling on the linear-Gaussian contextual bandit')
    C = RUNS['context']
    for b in ('0', '1'):
        x = C[b]
        print(f"  batch {b}, 400 runs: final regret {x['final']:.1f} (se {x['se']:.1f}); 10, 50, 90 percent quantiles {[x['q'][i][-1] for i in range(3)]}; shares of the arms {x['share']}; arm 1 in the window {x['arm1_in_window']:.3f}; c in c sqrt(k) fitted per run {x['c']}")
    ts, reg, arm = tr.context_runs(400, 0)
    assert abs(reg[:, -1].mean() - C['0']['final']) < 1e-9
    W = tr.W_TRUE
    roots = [np.roots(W[k][::-1]) for k in (0, 2)]
    a, b = sorted(float(z) for rr in roots for z in rr if z > 0)
    s = np.array([1, 5 / 3, (5 / 3) ** 2])
    print(f'  arm 0 pays less than 0 before t = {b:.3f}, arm 2 less than 0 after t = {a:.3f}: in between arm 1, which pays 0, is the best; there arms 0 and 2 pay {W[0] @ s:.3f}, {W[2] @ s:.3f} at t = 5/3')
    n = np.linspace(0, 4, 500)
    print(f'  {int(((n > a) & (n < b)).sum())} of 500 steps; cumulative reward of the best arm after t = {b:.2f} with 500 steps: {sum(W[0] @ [1, t, t * t] for t in n if t > b):.0f} (Figure 7.1(b) ends near 1,430)')
    DATA['context'] = dict(t=C['t'], q=C['0']['q'], one=C['0']['one'], c=C['0']['c'], final=[r(C['0']['final'], 1), r(C['1']['final'], 1)], window=[round(a, 3), round(b, 3)])


def door():
    section('7.2.1.2 a door that opens with unknown chance p, uniform prior')
    for pay in (0.35, 0.4, 0.45):
        for h in (2, 3, 4, 5, 6, 10, 20):
            a, b = ex.door_choices(0, 0, h, pay)
            print(f'  pay {pay}, {h} steps left: take {a:.4f}, try {b:.4f}', '-> tie' if abs(a - b) < 1e-12 else '-> try' if b > a else '-> take')
    q = {h: ex.door_choices(0, 0, h, 0.35) for h in range(1, 41)}
    tie, better = [h for h in q if h > 1 and abs(q[h][0] - q[h][1]) < 1e-12], [h for h in q if q[h][1] > q[h][0] + 1e-12]
    print(f'  pay 0.35, 1 to 40 steps left: a tie at {tie}, trying strictly better at {better[0]} and from {better[1]} to {better[-1]}')
    assert tie == [5] and better == [4, *range(6, 41)]
    # with p known to be 1/2: trying is worth it iff the pay per step of the loop "try until open, collect" exceeds pay
    print('  p known to be 1/2: try-and-collect takes 3 steps on average and earns 1, so 1/3 a step')
    hall = [0.0, 0.35]                                      # value of the hall when p is known to be 1/2, pay 0.35
    for h in range(2, 201):
        take, attempt = 0.35 + hall[h - 1], 0.5 * (1 + hall[h - 2]) + 0.5 * hall[h - 1]
        assert attempt < take
        hall.append(take)
    print('  pay 0.35 and p known to be 1/2: taking the pay is better at every horizon up to 200')
    c = 0.35
    take3, try3 = ex.door_choices(0, 0, 3, c)
    v2_open, v2_shut = 1 + c, max(2 * c, 1 / 3 * 1 + 2 / 3 * c)
    assert abs(try3 - (0.5 * v2_open + 0.5 * v2_shut)) < 1e-12
    print(f'  by hand, pay 0.35, 3 left: try = 0.5 x {v2_open:.4f} + 0.5 x {v2_shut:.4f} = {try3:.4f}; take = {take3:.4f}')


# ---------------------------------------------------------------- exploration in MDPs
def sea():
    section('7.2 deep sea: episodes until the prize is found; dials tuned at N = 8 on 40 other seeds, 8 dials each (epsilon 12); 40 runs per point and batch')
    S = RUNS['sea']
    for k, x in S.items():
        print(f"  {k}: dials {x['dials']}, mean episodes at N = 8 (cap 4,000) {r(x['tune_find'], 1)} -> {x['best']}")
        for b in (0, 1):
            y = x['batches'][b]
            print(f"    batch {b}: N {x['N']}, mean {r(y['mean'], 1)}, se {r(y['se'], 1)}, median {y['median']}, 10 and 90 percent {r(y['lo'], 0)} {r(y['hi'], 0)}, not found within 40,000: {y['missed']}")
        print(f"    regret over 1,000 episodes at N = 8, own dial {x['best_regret']} (tuning {r(x['tune_regret'], 1)}): {r(x['regret'], 1)} (mean, se; two batches)")
    print('  epsilon-greedy with small epsilon, regret over 1,000 episodes at N = 8, 400 other runs each: ' + '; '.join(f"{d}: {x['mean']:.1f} (se {x['se']:.1f}), {x['good']} runs below 500" for d, x in RUNS['sea_small'].items()))
    for k in S:
        assert S[k]['best_regret'] not in (S[k]['dials'][0], S[k]['dials'][-1])      # the best dial lies inside the range
        e = [tr.sea_first((k, 6, S[k]['best'], s, 40000)) for s in range(40)]
        assert abs(np.mean(e) - S[k]['batches'][0]['mean'][S[k]['N'].index(6)]) < 1e-9
    print('  N = 6, batch 0 repeated for the four methods: identical')
    for N in (5, 7):
        e = np.array([len(ex.dive('bonus on the choice', N, 1e6, s, 5000)) for s in range(400)])
        # by hand: the first pair of visits to a cell is split in random order, every later pair left first (right costs), so the first
        # prize comes in episode 2^j with chance 2^-(N - j + 1) for j = 1..N, and in episode 1 with chance 2^-N
        law = {2 ** j: 2.0 ** -(N - j + 1) for j in range(1, N + 1)} | {1: 2.0 ** -N}
        mean = sum(k * q for k, q in law.items())
        print(f'  a bonus so large that only counts matter, N = {N}: 400 runs, mean {e.mean():.1f} (se {e.std(ddof=1) / 20:.1f}), by hand {mean:.1f}; share of runs that need all {2 ** N} {(e == 2 ** N).mean():.3f}, by hand 0.5; random play 2^N = {2 ** N} on average')
        assert abs(sum(law.values()) - 1) < 1e-12 and set(e.tolist()) <= set(law) and abs(e.mean() - mean) < 4 * e.std() / 20 and abs((e == 2 ** N).mean() - 0.5) < 0.1
    print('  the same law for N = 4, 6, 8, 10, 12:', [round(sum(2 ** j * 2.0 ** -(N - j + 1) for j in range(1, N + 1)) + 2.0 ** -N, 1) for N in (4, 6, 8, 10, 12)])
    kinds = ('bonus on the choice', 'bonus in the reward')
    DATA['sea'] = {k: dict(N=x['N'], mean=r(x['batches'][0]['mean'], 1), mean2=r(x['batches'][1]['mean'], 1), se=x['batches'][0]['se'], median=x['batches'][0]['median'], best=x['best'], regret=r(x['regret'], 1), best_regret=x['best_regret']) for k, x in S.items()}
    # where the diver goes: N = 8, the first 64 episodes without stopping at the prize, mean over 100 seeds
    for k in kinds:
        N, total = 8, np.zeros((8, 8))
        for seed in range(100):
            rng, seaw, D = np.random.default_rng([seed, N]), ex.DeepSea(N, np.random.default_rng([seed, N, 7])), ex.Counts(N)
            for _ in range(64):
                Q, col = ex.scores(k, D, S[k]['best'], rng), 0
                for row in range(N):
                    a = rng.integers(2) if abs(Q[row, col, 0] - Q[row, col, 1]) < 1e-9 else int(np.argmax(Q[row, col]))
                    nxt, rew = seaw.step(row, col, a)
                    D.add(row, col, a, rew, a == seaw.right[row, col])
                    col = nxt
            total += D.n.sum(-1)
        DATA['sea'][k]['visits'] = r(total / 100, 1)
        print(f'  mean visits to the diagonal cells in 64 episodes, {k}:', np.diag(total / 100).round(1))
    # one dive after another with posterior sampling, N = 5, seed 0
    N, seed, dial = 5, 0, S['posterior sampling']['best']
    rng, seaw, D, log = np.random.default_rng([seed, N]), ex.DeepSea(N, np.random.default_rng([seed, N, 7])), ex.Counts(N), []
    for k in range(200):
        P = rng.beta(D.r + 0.5, D.n - D.r + 0.5)
        R = rng.normal(D.g / (D.n + 1), dial / np.sqrt(D.n + 1))
        Q = ex.plan(P, R)
        col, want = 0, [0]
        for row in range(N):
            col = min(col + 1, N - 1) if P[row, col, np.argmax(Q[row, col])] > 0.5 else max(col - 1, 0)
            want.append(col)
        col, went, tot = 0, [0], 0
        known = (D.n > 0).astype(int).tolist()
        for row in range(N):
            a = int(np.argmax(Q[row, col]))
            nxt, rew = seaw.step(row, col, a)
            D.add(row, col, a, rew, a == seaw.right[row, col])
            col, tot = nxt, tot + rew
            went.append(col)
        log.append(dict(want=want, went=went, total=round(tot, 3), known=known, value=round(float(Q[0, 0].max()), 3)))
        if tot > 0.5:
            break
    assert len(log) == len(ex.dive('posterior sampling', N, dial, seed, 200))
    print(f'  posterior sampling, N = 5, seed 0, prior width {dial}: prize in episode {len(log)};', [(x['want'], x['went']) for x in log[:3]], '...', log[-1]['want'], log[-1]['went'])
    many = [len(ex.dive('posterior sampling', N, dial, s, 500)) for s in range(200)]
    print(f'  the same over 200 seeds: median {np.median(many)}, mean {np.mean(many):.1f}')
    log[-1]['after'] = (D.n > 0).astype(int).tolist()
    DATA['psrl'] = dict(right=seaw.right.tolist(), first=log[0], second=log[1], last=log[-1], episodes=len(log), median=float(np.median(many)), pairs=[int(np.sum(x['known'])) for x in log])


# ---------------------------------------------------------------- 7.3
def coin():
    section('7.3 a coin paid for ever: reward 0 or 1, gamma = 1/2; the return is uniform on [0, 2]')
    d, out = [(0.0, 1.0)], []
    for k in range(7):
        v, p = np.array(d).T
        x = np.linspace(0, 2, 2 ** 15 + 1)
        F = np.concatenate([[0], np.cumsum(p)])[np.searchsorted(v, x[:-1] + 1e-12, side='right')]
        a, b = F - x[:-1] / 2, F - x[1:] / 2                # F is flat on each piece and the target is linear: exact integrals
        w1 = float(((a + b) / 2 * np.diff(x)).sum())
        l2 = float(((a * a + a * b + b * b) / 3 * np.diff(x)).sum()) ** 0.5
        ks = float(max(np.abs(a).max(), np.abs(b).max()))
        out.append([k, len(d), w1, l2, ks])
        assert abs(w1 - 0.5 ** k) < 1e-12 and abs(l2 - 0.5 ** k * (2 / 3) ** 0.5) < 1e-12
        print(f'  after {k} backups: {len(d)} atoms, mean {v @ p:.4f}, variance {(v - v @ p) ** 2 @ p:.4f}, Wasserstein-1 {w1:.5f}, Cramer {l2:.5f}, total variation 1 (atoms against a density)')
        d = ex.bellman({0: d}, [(0.5, 0, 0), (0.5, 1, 0)], 0.5)
    DATA['coin'] = dict(dist=r(out, 5))
    # the general bounds on random pairs of distributions, one state
    rng, worst = np.random.default_rng(0), [0, 0]
    for _ in range(300):
        g = rng.uniform(0.1, 0.95)
        A, B = ([(float(x), float(q)) for x, q in zip(rng.normal(size=4), rng.dirichlet(np.ones(4)))] for _ in range(2))
        T = [(0.3, -1.0, 0), (0.7, 0.5, 0)]
        a, b, a2, b2 = (np.array(sorted(z)).T for z in (A, B, ex.bellman({0: A}, T, g), ex.bellman({0: B}, T, g)))
        for i, (pw, bound) in enumerate(((1, g), (2, g ** 0.5))):
            worst[i] = max(worst[i], ex.cdf_distance(*a2, *b2, pw) / ex.cdf_distance(*a, *b, pw) / bound)
    print(f'  300 random pairs, random gamma: distance after / distance before, divided by the bound: Wasserstein-1 (gamma) at most {worst[0]:.3f}, Cramer (sqrt gamma) at most {worst[1]:.3f}')
    assert max(worst) < 1 + 1e-9


def categorical():
    section('7.3.2 categorical projection on the coin')
    atoms = np.linspace(0, 2, 5)
    p, seq = np.eye(5)[0], [[1.0, 0, 0, 0, 0]]
    for _ in range(4):
        p = 0.5 * ex.project(0.5 * atoms, p, atoms) + 0.5 * ex.project(1 + 0.5 * atoms, p, atoms)
        seq.append(p.tolist())
    for k, q in enumerate(seq):
        print(f'  5 atoms, after {k} backups: {np.round(q, 5)}, mean {np.dot(q, atoms):.5f}; plain value iteration {1 - 0.5 ** k:.5f}')
        assert abs(np.dot(q, atoms) - (1 - 0.5 ** k)) < 1e-12
    fix = []
    for m in (3, 5, 11, 51):
        a, p = np.linspace(0, 2, m), np.full(m, 1 / m)
        for _ in range(200):
            p = 0.5 * ex.project(0.5 * a, p, a) + 0.5 * ex.project(1 + 0.5 * a, p, a)
        var = float((a - 1) ** 2 @ p)
        fix.append([m, p @ a, var])
        assert abs(var - (1 / 3 + (a[1] - a[0]) ** 2 / 6)) < 1e-12
        print(f'  {m} atoms: fixed point {p[:4].round(4)}..., mean {p @ a:.4f}, variance {var:.4f} = 1/3 + step^2 / 6 (exact 0.3333)')
    DATA['c51'] = dict(seq=r(seq, 5), fix=r(fix, 4))


def two_roads():
    section('7.3 two roads: bridge returns 5 with chance 0.8 and -4 with 0.2; road returns 2 or 4, chance 1/2 each')
    Z = {}
    Z['after'] = ex.bellman({}, [(0.8, 6, None), (0.2, -3, None)], 1.0)
    Z['bridge'] = ex.bellman(Z, [(1.0, -1, 'after')], 1.0)
    Z['road'] = ex.bellman({}, [(0.5, 2, None), (0.5, 4, None)], 1.0)
    B, R = (np.array(Z[k]).T for k in ('bridge', 'road'))
    print('  bridge', Z['bridge'], 'mean', B[0] @ B[1], '; road', Z['road'], 'mean', R[0] @ R[1])
    for name, a in (('-6..6, step 3', np.linspace(-6, 6, 5)), ('-4..4, step 2', np.linspace(-4, 4, 5))):
        pb, pr = ex.project(*B, a), ex.project(*R, a)
        print(f'  categorical, atoms {name}: bridge {pb.round(4)}, mean {pb @ a:.4f}; road {pr.round(4)}, mean {pr @ a:.4f}')
        DATA.setdefault('roads', {})[name[:5]] = [r(pb, 4), r(pr, 4), round(float(pb @ a), 4), round(float(pr @ a), 4)]
    tab = []
    for N in range(1, 41):
        tab.append([N, float(ex.quantiles(*B, N).mean()), float(ex.quantiles(*R, N).mean())])
    print('  quantiles: N, mean for the bridge, mean for the road:', [r(tab[N - 1], 3) for N in (1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 32)])
    flip, tie = [int(t[0]) for t in tab if t[1] < t[2] - 1e-9], [int(t[0]) for t in tab if abs(t[1] - t[2]) < 1e-9]
    print('  N from 1 to 40 for which the road looks better:', flip, '; for which the two tie:', tie)
    assert flip == [3, 4, 8, 13] and tie == [9, 18]
    worst = lambda z: ex.quantiles(*z, 1000)[:200].mean()
    print(f'  mean of the worst fifth: bridge {worst(B):.3f}, road {worst(R):.3f}')
    rng, runs = np.random.default_rng(0), []
    for _ in range(40):
        q = np.zeros(4)
        for k in range(20000):
            q = ex.quantile_step(q, 5.0 if rng.random() < 0.8 else -4.0, 5 / (1 + k) ** 0.7)
        runs.append(q)
    print(f'  quantile regression from samples, N = 4, 20,000 steps, 40 runs: mean estimate {np.mean(runs, 0).round(3)}, mean value {np.mean(runs):.3f}')
    DATA['roads']['quant'] = r(tab, 3)
    y = np.array([5.0, 5.0, -4.0])
    q, path = np.zeros(4), [[0.0] * 4]
    for t in y:
        q = ex.quantile_step(q, t, 1.0)
        path.append(q.tolist())
    print('  three hand steps from 0 with step size 1 and targets 5, 5, -4:', path)
    DATA['roads']['hand'] = r(path, 4)


def same_mean():
    section('7.3 is the mean different? categorical TD and quantile TD against plain TD on the same samples')
    rng = np.random.default_rng(0)
    P, Rw, g = np.array([[0.1, 0.6, 0.3], [0.5, 0.0, 0.5], [0.3, 0.3, 0.4]]), np.array([0.0, 1.0, -1.0]), 0.8
    atoms = np.linspace(-5, 5, 21)
    exact = np.linalg.solve(np.eye(3) - g * P, Rw)
    for label, at in (('atoms -5..5', atoms), ('atoms -1..1', np.linspace(-1, 1, 21))):
        rng = np.random.default_rng(0)
        V, p, q, s, gap, qgap = np.zeros(3), np.zeros((3, 21)), np.zeros((3, 21)), 0, 0.0, 0.0
        p[:, 10] = 1
        for k in range(20000):
            s2, lr = rng.choice(3, p=P[s]), 1 / (1 + k // 3) ** 0.7
            V[s] += lr * (Rw[s] + g * V[s2] - V[s])
            p[s] += lr * (ex.project(Rw[s] + g * at, p[s2], at) - p[s])
            target, tau = Rw[s] + g * q[s2], (np.arange(21) + 0.5) / 21
            q[s] = q[s] + 3 * lr * (tau - (target[None] < q[s][:, None]).mean(1))
            gap, qgap = max(gap, np.abs(p @ at - V).max()), np.abs(q.mean(1) - V).max()
            s = s2
        print(f'  {label}, 20,000 steps: largest difference between the categorical mean and TD at any step {gap:.1e}; final: exact {exact.round(4)}, TD {V.round(4)}, categorical {(p @ at).round(4)}, quantile {q.mean(1).round(4)}')
        if at is atoms:
            assert gap < 1e-10
            assert Rw.min() / (1 - g) >= -5 - 1e-9 and Rw.max() / (1 - g) <= 5 + 1e-9


def clipped_target():
    section('7.3 the returns lie within the atoms, a target does not: x pays -1 and leads to y, y pays 0 and ends, gamma = 0.8')
    for n in (4, 50):
        z = np.linspace(-1, 1, n)
        y = ex.project([0.0], [1.0], z)
        x = ex.project(-1 + 0.8 * z, y, z)
        print(f'  {n} even atoms on [-1, 1]: mean of y {abs(y @ z):.4f}, lowest target with mass {(-1 + 0.8 * z)[y > 1e-12].min():.4f}, mean of x {x @ z:.4f} (value -1)')
    for lo, hi in ((-5, 0), (-5, 5), (-7, 1)):              # contains 0 and r_min / (1 - gamma) = -5: nothing is clipped
        z = np.linspace(lo, hi, 4)
        x = ex.project(-1 + 0.8 * z, ex.project([0.0], [1.0], z), z)
        assert abs(x @ z + 1) < 1e-12
    print('  4 atoms on [-5, 0], [-5, 5] or [-7, 1], which contain 0 and r_min / (1 - gamma) = -5: mean of x -1 exactly')


def encodings():
    section('Figure 7.3: how a number becomes a histogram, atoms -2, -1, 0, 1, 2')
    a = np.linspace(-2, 2, 5)
    for y in (0.0, 0.3, 0.8, 1.9):
        near = a[np.argmin(np.abs(a - y))]
        print(f'  y = {y}: nearest atom {near}, two-hot {ex.two_hot(y, a).round(3)} mean {ex.two_hot(y, a) @ a:.3f};', '; '.join(f'HL-Gauss sigma {s}: {ex.hl_gauss(y, a, s).round(3)} mean {ex.hl_gauss(y, a, s) @ a:.3f}' for s in (0.25, 0.75)))
    fine = np.linspace(-2, 2, 401)
    err = {s: float(max(abs(ex.hl_gauss(y, a, s) @ a - y) for y in fine)) for s in (0.25, 0.5, 0.75, 1.0)}
    mid = {s: float(max(abs(ex.hl_gauss(y, a, s) @ a - y) for y in fine[abs(fine) <= 0.5])) for s in (0.25, 0.5, 0.75, 1.0)}
    print('  largest error of the decoded mean on [-2, 2]:', {k: round(v, 3) for k, v in err.items()}, '; on [-0.5, 0.5]:', {k: round(v, 4) for k, v in mid.items()})
    assert max(abs(ex.two_hot(y, a) @ a - y) for y in fine) < 1e-12
    ent = lambda p: 0.0 - (p[p > 0] * np.log(p[p > 0])).sum()
    print(f'  entropy at y = 0: two-hot {ent(ex.two_hot(0.0, a)):.3f}, HL-Gauss 0.75 {ent(ex.hl_gauss(0.0, a, .75)):.3f}; at y = 0.5: {ent(ex.two_hot(0.5, a)):.3f}, {ent(ex.hl_gauss(0.5, a, .75)):.3f}')


# ---------------------------------------------------------------- 7.4
def expected_bonus(n, K, noisy):
    """Exact means, over what was seen in n earlier visits, of count bonus, surprise, KL(p || q) and information gain."""
    if noisy:                                               # by symmetry one outcome stands for all; its count is binomial
        k = np.arange(n + 1)
        w = binom.pmf(k, n, 1 / K)
    else:
        k, w = np.array([n]), np.array([1.0])
    q, q2 = (k + 1) / (n + K), (k + 2) / (n + K + 1)
    surprise = float(w @ -np.log(q))
    gain = float(w @ (q2 * np.log(q2 / q) + (1 - q2) * math.log((n + K) / (n + K + 1))))
    return [1 / math.sqrt(n + 1), surprise, surprise - (math.log(K) if noisy else 0), gain]


def bonus_curves():
    section('7.4.1 four intrinsic rewards for one cell with 8 possible pictures (exact means)')
    ns = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
    for noisy in (False, True):
        print('  noisy screen' if noisy else '  ordinary cell')
        for n in ns:
            print(f'    after {n} visits: count {expected_bonus(n, 8, noisy)[0]:.4f}, surprise {expected_bonus(n, 8, noisy)[1]:.4f}, KL {expected_bonus(n, 8, noisy)[2]:.5f}, gain {expected_bonus(n, 8, noisy)[3]:.6f}')
    rng = np.random.default_rng(0)                          # the closed sum against simulation with the listed code
    c = rng.multinomial(10, np.full(8, 1 / 8), 20000).astype(float)
    sim = np.array([[*ex.bonuses(x, k), ex.model_error(x, np.full(8, 1 / 8))] for x, k in zip(c, rng.integers(8, size=20000))])
    m, se = sim.mean(0), sim.std(0) / 20000 ** 0.5
    e = expected_bonus(10, 8, True)
    print(f'  screen after 10 visits, 20,000 simulated: surprise {m[1]:.4f}, gain {m[2]:.5f}, KL {m[3]:.4f}; exact {e[1]:.4f}, {e[3]:.5f}, {e[2]:.4f}')
    assert abs(m[1] - e[1]) < 4 * se[1] and abs(m[2] - e[3]) < 4 * se[2] and abs(m[3] - e[2]) < 4 * se[3]
    n = 1000
    print(f'  large n, screen: KL x 2n / 7 = {expected_bonus(n, 8, True)[2] * 2 * n / 7:.3f}, gain x 2 n^2 / 7 = {expected_bonus(n, 8, True)[3] * 2 * n * n / 7:.3f}; ordinary cell: surprise x n / 7 = {expected_bonus(n, 8, False)[1] * n / 7:.3f}; gain x 2 n^3 / 7 = {expected_bonus(n, 8, False)[3] * 2 * n ** 3 / 7:.3f}; log 8 = {math.log(8):.4f}')
    DATA['bonus'] = dict(n=list(range(0, 61)), cell=r([expected_bonus(n, 8, False) for n in range(61)], 4), tv=r([expected_bonus(n, 8, True) for n in range(61)], 4))


def grid():
    section('7.4.1 a grid of 36 cells with a noisy screen, 1,000 moves, 100 runs per batch')
    G = RUNS['grid']
    for k in ('random', 'count', 'surprise', 'gain'):
        for b in (0, 1):
            x = G[k][b]
            print(f"  {k}, batch {b}: all cells seen after median {x['full_median']}, mean {x['full_mean']:.1f} (se {x['full_se']:.1f}), {x['not_full']} runs not finished; share of time at the screen by hundreds of moves {r(x['screen'], 3)} (last se {x['screen_se'][-1]:.3f}); cells seen after 50 moves {x['seen'][10]}")
    for k in ('image', 'new image'):
        name = {'image': 'count of cell and picture, 8 pictures', 'new image': 'count of cell and picture, every picture new'}[k]
        print(f"  {name}: share at the screen in moves 901 to 1,000, two batches {[r(x['screen'][-1], 3) for x in G[k]]} (se {[r(x['screen_se'][-1], 3) for x in G[k]]}); all cells seen after median {[x['full_median'] for x in G[k]]}")
    assert all(s != tr.SCREEN for s in tr.MOVES[tr.SCREEN])  # every move from the screen leaves it: at most half of the time there
    T = tr.grid_runs('count', 100, 0)
    assert np.allclose(np.array([np.bincount(x, minlength=36) for x in T]).mean(0).round(2), G['count'][0]['visits'])
    p, visits = np.eye(36)[tr.START], np.zeros(36)          # random walk: expected visits by summing the state distribution
    M = np.zeros((36, 36))
    for s in range(36):
        for a in range(4):
            M[s, tr.MOVES[s, a]] += 0.25
    for t in range(1001):
        visits += p
        p = p @ M
    d = np.abs(visits - np.array(G['random'][0]['visits']))
    print(f'  random walk: exact expected visits to the screen {visits[tr.SCREEN]:.2f}, simulated {G["random"][0]["visits"][tr.SCREEN]:.2f}; largest gap over cells {d.max():.2f}')
    DATA['grid'] = dict(map=tr.MAP, cells=tr.CELLS, start=tr.START, screen=tr.SCREEN, exact=r(visits, 1), **{k: dict(visits=r(G[k][0]['visits'], 1), early=r(G[k][0]['early'], 1), seen=r(G[k][0]['seen'], 1), screen=r(G[k][0]['screen'], 3),
                        screen2=r(G[k][1]['screen'], 3), full=[G[k][0]['full_median'], G[k][1]['full_median']], mean=[r(G[k][0]['full_mean'], 1), r(G[k][1]['full_mean'], 1)]) for k in ('random', 'count', 'surprise', 'gain')})


def rnd():
    section('7.4.1.2 random network distillation on a line, only [0, 0.4] visited, 100 runs per batch')
    R = RUNS['rnd']
    for b in ('0', '1'):
        for i, m in enumerate(R['marks']):
            print(f"  batch {b}, after {m} training steps: error at 0.2, 0.4, 0.6, 0.8, 1.0 = {[R[b]['mean'][i][j] for j in (10, 20, 30, 40, 50)]} (se at 1.0 {R[b]['se'][i][50]:.3f})")
    DATA['rnd'] = dict(x=R['x'], marks=R['marks'], mean=r(R['0']['mean'], 4), se=r(R['0']['se'], 4))


def empowerment():
    section('7.4.2.1 empowerment on the same grid')
    M, out = tr.MOVES, {}
    for n in (1, 2, 3):
        reach = [{s} for s in range(36)]
        ends = np.arange(36)[:, None]
        for _ in range(n):
            ends = M[ends].reshape(36, -1)
        out[n] = [math.log2(len(set(e))) for e in ends]
        print(f'  {n} moves: corner {out[n][tr.START]:.3f}, doorway {out[n][tr.CELLS.index((2, 3))]:.3f}, largest {max(out[n]):.3f} at {tr.CELLS[int(np.argmax(out[n]))]}')
    s = tr.CELLS.index((2, 5))
    ends = np.array([s])
    for _ in range(2):
        ends = M[ends].reshape(-1)
    P = (ends[:, None] == np.unique(ends)).astype(float)
    base = ex.empowerment(P)
    screen = np.repeat(P / 8, 8, 1)                         # every outcome also carries one of 8 random pictures
    w = np.full(len(P), 1 / len(P))
    H = lambda q: -(q[q > 0] * np.log2(q[q > 0])).sum()
    print(f'  two moves from {tr.CELLS[s]}: {len(np.unique(ends))} cells, capacity {base:.4f} = log2; uniform over the 16 action pairs gives only {H(w @ P):.4f} bits')
    print(f'  with a random picture added: H(S) {H(w @ screen):.4f}, H(S|A) {np.mean([H(x) for x in screen]):.4f}, capacity {ex.empowerment(screen):.4f}')
    assert abs(base - math.log2(len(np.unique(ends)))) < 1e-6 and abs(ex.empowerment(screen) - base) < 1e-6
    slip = []
    for f in np.linspace(0, 0.75, 31).tolist():
        Q = np.eye(4) * (1 - f) + (1 - np.eye(4)) * f / 3
        slip.append([f, ex.empowerment(Q)])
    print('  one move, four free neighbours, move replaced by one of the other three with chance f:', r(slip[::5], 4))
    DATA['emp'] = dict(two=r(out[2], 3), three=r(out[3], 3), slip=r(slip, 3), uniform=round(H(w @ P), 3), HS=round(H(w @ screen), 3))


# ---------------------------------------------------------------- self-checks
def commit_first():
    section('self-check 1: explore m pulls of each arm, then commit (exact)')
    def reg(m, T, d):
        a, b = 0.5 + d / 2, 0.5 - d / 2
        k = np.arange(m + 1)
        pa, pb = binom.pmf(k, m, a), binom.pmf(k, m, b)
        J = np.outer(pa, pb)
        wrong = np.triu(J, 1).sum() + np.trace(J) / 2
        return m * d + (T - 2 * m) * d * wrong, wrong
    for T in (1000, 10000, 100000):
        best = min(range(1, 400), key=lambda m: reg(m, T, 0.2)[0])
        print(f'  gap 0.2, T = {T}: best m {best}, regret {reg(best, T, 0.2)[0]:.2f}; with m = 50: {reg(50, T, 0.2)[0]:.2f}; bound for the chance of the wrong arm at m = 50: exp(-m d^2) = {math.exp(-50 * 0.04):.4f}, true {reg(50, T, 0.2)[1]:.4f}')
    ds = np.linspace(0.005, 0.9, 180)
    prev = None
    for T in (1000, 8000, 64000):
        m = round(T ** (2 / 3) / 2)
        w = max((reg(m, T, d)[0], d) for d in ds)
        print(f'  T = {T}, m = {m}: worst gap {w[1]:.3f}, regret {w[0]:.1f}' + (f', factor {w[0] / prev:.2f} for eight times the horizon' if prev else ''))
        prev = w[0]


def no_contraction():
    section('self-check 4: the distributional optimality operator')
    e, dist = 0.1, lambda a, b: ex.cdf_distance([x for x, _ in a], [p for _, p in a], [x for x, _ in b], [p for _, p in b], 1)
    for g in (1.0, 0.9):
        right = [(-1 + e, 0.5), (1 + e, 0.5)]
        wrong = [(-1 - e, 0.5), (1 - e, 0.5)]
        zero = [(0.0, 1.0)]
        mean = lambda z: sum(x * p for x, p in z)
        x1 = lambda second: ex.bellman({'x2': max((zero, second), key=mean)}, [(1.0, 0, 'x2')], g)
        before, after = dist(right, wrong), dist(x1(right), x1(wrong))
        print(f'  gamma {g}, e = {e}: before {before:.3f}, after one backup, at the first state {after:.3f}, factor {after / before:.2f}; values there {mean(x1(right)):.3f} and {mean(x1(wrong)):.3f}, difference {abs(mean(x1(right)) - mean(x1(wrong))):.3f} <= {g * 2 * e:.3f}')
        assert after > before


if __name__ == '__main__':
    for f in (regret_one_world, regret_maps, mdp_regret, moving, planning, gittins, thompson, ucb, comparison, growth, context, door, sea, coin, categorical,
              two_roads, same_mean, clipped_target, encodings, bonus_curves, grid, rnd, empowerment, commit_first, no_contraction):
        f()
    out = BOOK / 'assets' / 'ch07a-data.js'
    out.write_text('/* Written by checks/ch07a_checks.py. Do not edit by hand. */\nwindow.CH07A = ' + json.dumps(DATA, separators=(',', ':')) + ';\n')
    print('\nall assertions passed')
