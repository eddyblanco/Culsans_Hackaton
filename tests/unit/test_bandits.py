import numpy as np

from culsans_research.math_core.bandits import ThompsonBandit, UCB1Bandit

ARMS = ["a0", "a1", "a2", "a3"]
CTX = {"inquiry_kind": "literature_validation"}


def simulate(policy, seed=0, T=200, switch=50):
    env = np.random.default_rng(seed + 1000)
    chosen, rewards = [], []
    for t in range(T):
        means = {a: 0.3 for a in ARMS}
        means["a0"] = 0.9 if t < switch else 0.1  # el brazo optimo se agota a mitad de la corrida
        means["a1"] = 0.6
        arm, scores = policy.select_arm(ARMS, CTX)
        r = float(env.random() < means[arm])
        policy.update(arm, r, CTX)
        chosen.append(arm)
        rewards.append(r)
    return chosen, rewards


def test_discounted_ts_reexplores_after_change_point():
    chosen, rewards = simulate(ThompsonBandit(np.random.default_rng(0), gamma=0.93))
    assert all(0.0 <= r <= 1.0 for r in rewards)
    # antes del cambio explota a0; despues abandona a0 en pocos pasos
    assert chosen[:50].count("a0") > 30
    first_switch = next(i for i in range(50, 200) if chosen[i] != "a0")
    assert first_switch - 50 < 25
    tail = chosen[150:]
    assert max(ARMS, key=tail.count) == "a1"  # a1 (0.6) es la mejor tras el cambio


def test_discounted_beats_static_and_random_after_drift():
    def total(policy, seeds=range(8)):
        return sum(sum(simulate(policy(s), seed=s, T=300, switch=150)[1]) for s in seeds)

    disc = total(lambda s: ThompsonBandit(np.random.default_rng(s), gamma=0.93))
    
    ucb = total(lambda s: UCB1Bandit(gamma=1.0))
    rnd = total(lambda s: _Random(np.random.default_rng(s)))
    assert disc > ucb and disc > rnd  # criterio de salida de Fase 2: supera a UCB1 estatico y al azar


class _Random:
    def __init__(self, rng): self.rng = rng
    def select_arm(self, arms, ctx): return arms[int(self.rng.integers(len(arms)))], {}
    def update(self, *a): pass


def test_priors_inform_first_choice():
    b = ThompsonBandit(np.random.default_rng(1), priors={("internal_consistency", "document_segments"): (100, 2)})
    picks = [b.select_arm(["document_segments", "web_search"], {"inquiry_kind": "internal_consistency"})[0] for _ in range(20)]
    assert picks.count("document_segments") >= 18


def test_decay_pulls_params_to_uniform_prior_and_floor():
    b = ThompsonBandit(np.random.default_rng(0), gamma=0.5)
    for _ in range(30):
        b.update("x", 1.0, CTX)
    a, _ = b.params(CTX, "x")
    assert a < 4.0  # sin descuento seria 31
    b2 = ThompsonBandit(np.random.default_rng(0), gamma=0.5)
    b2.update("y", 0.0, CTX)
    assert min(b2.params(CTX, "y")) >= 1.0


def test_reproducible_with_seed_and_clips_reward():
    a = ThompsonBandit(np.random.default_rng(7)); b = ThompsonBandit(np.random.default_rng(7))
    assert a.select_arm(ARMS, CTX) == b.select_arm(ARMS, CTX)
    a.update("a0", 5.0, CTX)  # se recorta a 1
    assert a.params(CTX, "a0")[0] <= 2.0 + 1e-9


def test_ucb1_tries_each_arm_then_exploits():
    u = UCB1Bandit()
    seen = set()
    for _ in range(4):
        arm, _ = u.select_arm(ARMS, CTX)
        seen.add(arm)
        u.update(arm, 1.0 if arm == "a2" else 0.0, CTX)
    assert seen == set(ARMS)
    picks = []
    for _ in range(60):
        arm, _ = u.select_arm(ARMS, CTX)
        picks.append(arm)
        u.update(arm, 1.0 if arm == "a2" else 0.0, CTX)
    assert picks.count("a2") > 40


def test_default_gamma_is_093_h_eff_1429():
    import numpy as np

    b = ThompsonBandit(np.random.default_rng(0))
    assert b.gamma == 0.93 and abs(1 / (1 - b.gamma) - 14.29) < 0.01
