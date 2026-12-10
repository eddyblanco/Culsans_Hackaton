from culsans_research.math_core.matching import (
    AUTO_RESOLVE,
    GHOST_BELOW,
    reference_match_score,
    token_set_ratio,
)
from culsans_research.orchestration.rewards import RewardConfig, compute_reward


def test_exact_reference_resolves_and_invented_one_does_not():
    s = reference_match_score("Attention Is All You Need", ["Vaswani, A.", "Shazeer, N."], 2017,
                              "Attention is all you need", ["Ashish Vaswani", "Noam Shazeer"], 2017)
    assert s >= AUTO_RESOLVE
    ghost = reference_match_score("Quantum Cat Learning with Banana Gradients", ["Smith, J."], 2021,
                                  "Attention is all you need", ["Ashish Vaswani"], 2017)
    assert ghost < GHOST_BELOW


def test_token_set_ratio_ignores_order_and_accents():
    assert token_set_ratio("Réseaux de neurones profonds", "profonds neurones de reseaux") > 0.95
    assert token_set_ratio("", "x") == 0.0


def test_reward_bounded_and_reward_hacking_mitigated():
    cfg = RewardConfig()
    verbose = compute_reward([0.1] * 5, [1.0] * 5, [0.9] * 5, 1000, 1000, cfg)  # muy novedoso pero irrelevante
    useful = compute_reward([0.8] * 5, [0.6] * 5, [0.8] * 5, 1000, 1000, cfg)
    assert useful > verbose
    assert 0.0 <= verbose <= 1.0 and 0.0 <= useful <= 1.0
    assert compute_reward([], [], [], 0, 0) == 0.0
    assert compute_reward([1.0], [1.0], [1.0], 10**9, 10**9) >= 0.0
    cheap = compute_reward([0.8], [0.6], [0.8], 100, 100, cfg)
    pricey = compute_reward([0.8], [0.6], [0.8], 19000, 19000, cfg)
    assert cheap > pricey
