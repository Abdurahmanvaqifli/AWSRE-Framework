"""Tests for core/dynamic_alpha.py (dynamic alpha by attack regime, 3.2.6)."""

import numpy as np
import pytest

from core.domain_priority import DOMAIN_ALPHAS, DOMAIN_CONTEXTS_BY_KEY
from core.dynamic_alpha import (
    FIXED_ALPHA,
    K,
    POOL,
    REGIMES,
    PoolMeasurement,
    alpha_dyn_index,
    apply_pool_attack,
    choose_dynamic,
    measure_pool,
    per_attack_utility,
    regime_table,
    simulate,
)
from core.protect import default_mark


@pytest.fixture(scope="module")
def photo():
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 320 * 320).reshape(320, 320)
    grey = np.clip(base + rng.normal(0, 20, (320, 320)), 0, 255).astype(np.uint8)
    return np.stack([grey, np.roll(grey, 7, axis=1), np.roll(grey, 13, axis=0)], axis=2)


@pytest.fixture(scope="module")
def measurement(photo):
    return measure_pool(photo, default_mark())


def test_regime_profiles_are_distributions():
    assert len(POOL) == K == 8
    for regime in REGIMES:
        assert len(regime.profile) == K
        assert sum(regime.profile) == pytest.approx(1.0)
        assert min(regime.profile) > 0


def test_pool_attacks_keep_shape(photo):
    grey = photo[..., 0]
    for attack in POOL:
        attacked = apply_pool_attack(grey, attack.key)
        assert attacked.shape == grey.shape and attacked.dtype == np.uint8
    with pytest.raises(ValueError):
        apply_pool_attack(grey, "nope")


def test_measurement_and_utility(measurement):
    assert measurement.ber.shape == (K, len(DOMAIN_ALPHAS))
    # stronger alpha: lower PSNR, and (averaged over attacks) fewer wrong bits
    assert measurement.psnr[0] > measurement.psnr[-1]
    assert measurement.ber[:, 0].mean() >= measurement.ber[:, -1].mean()
    utility = per_attack_utility(measurement, DOMAIN_CONTEXTS_BY_KEY["natural"])
    assert utility.shape == (K, len(DOMAIN_ALPHAS))
    assert utility.min() >= -1e-9 and utility.max() <= 1 + 1e-9


def test_alpha_dyn_rule_on_a_known_case():
    # two attacks, three alphas: attack 0 prefers alpha index 0, attack 1 index 2
    utility = np.array([[1.0, 0.5, 0.0], [0.0, 0.4, 1.0]])
    assert alpha_dyn_index(utility, [1.0, 0.0]) == 0
    assert alpha_dyn_index(utility, [0.0, 1.0]) == 2
    assert alpha_dyn_index(utility, [0.5, 0.5]) == 0   # tie -> smaller alpha


def test_regime_table_and_choice(measurement):
    context = DOMAIN_CONTEXTS_BY_KEY["heritage"]
    utility = per_attack_utility(measurement, context)
    static_alpha, rows = regime_table(utility, measurement.alphas)
    assert static_alpha in measurement.alphas
    for row in rows:
        # with a known profile alpha_dyn is never worse than static or fixed
        assert row.loss_dynamic <= row.loss_static + 1e-12
        assert row.loss_dynamic <= row.loss_fixed + 1e-12
    uniform = rows[0]
    assert uniform.alpha_dyn == static_alpha
    choice = choose_dynamic(measurement, context, "R3")
    assert choice.alpha == rows[2].alpha_dyn
    assert choose_dynamic(measurement, context, None).alpha == static_alpha


def test_simulation_is_reproducible_and_sane():
    # synthetic photo: robustness ordering differs between attacks
    alphas = DOMAIN_ALPHAS
    ber = np.clip(np.linspace(0.4, 0.0, len(alphas))[None, :] * np.linspace(0.3, 1.2, K)[:, None], 0, 0.5)
    measurement = PoolMeasurement(tuple(alphas), np.linspace(60, 40, len(alphas)),
                                  np.linspace(1.0, 0.99, len(alphas)), ber)
    utility = per_attack_utility(measurement, DOMAIN_CONTEXTS_BY_KEY["natural"])
    first = simulate(measurement, utility, runs=3, steps=50)
    second = simulate(measurement, utility, runs=3, steps=50)
    assert first.overall == second.overall
    assert set(first.overall) == {"fixed", "static", "continuous", "alarm"}
    assert all(v >= 0 for v in first.overall.values())
    assert first.alpha_trace.shape == (200,)
    assert np.allclose(first.lambda_trace.sum(axis=1), 1.0)
    assert FIXED_ALPHA in alphas
