"""Demand patterns: settings, lengths, randomness per origin, custom patterns."""

import logging

import numpy as np
import pytest

from pednstream.ltm.od_manager import BUILT_IN_PATTERNS, DemandConfig, DemandGenerator, ODManager
from pednstream.utils.config import DemandParams

STEPS = 200


def generator(demand=None, seed=0, **kwargs):
    return DemandGenerator(STEPS, demand_params=demand, seed=seed, **kwargs)


@pytest.mark.parametrize("pattern", sorted(BUILT_IN_PATTERNS))
def test_every_pattern_covers_every_step(pattern):
    demand = generator({0: {"pattern": pattern}}).generate(0)
    assert demand.shape == (STEPS + 1,)
    assert demand.min() >= 0 and demand[-1] > 0  # the last step has demand too


@pytest.mark.parametrize("pattern", ["gaussian_peaks", "sudden_demand", "multi_peaks", "single_peak"])
def test_origins_with_the_same_settings_get_different_demand(pattern):
    settings = {"pattern": pattern}
    demand = generator({0: settings, 5: settings, 9: settings})
    first, second, third = (demand.generate(origin) for origin in (0, 5, 9))
    assert not np.array_equal(first, second) and not np.array_equal(second, third)


@pytest.mark.parametrize("pattern", sorted(BUILT_IN_PATTERNS))
def test_seed_makes_demand_reproducible_and_order_free(pattern):
    settings = {0: {"pattern": pattern}, 1: {"pattern": pattern}}
    forward = generator(settings, seed=7)
    a0, a1 = forward.generate(0), forward.generate(1)
    backward = generator(settings, seed=7)
    b1, b0 = backward.generate(1), backward.generate(0)
    assert np.array_equal(a0, b0) and np.array_equal(a1, b1)


def test_without_seed_runs_differ():
    settings = {0: {"pattern": "gaussian_peaks"}}
    assert not np.array_equal(generator(settings, seed=None).generate(0),
                              generator(settings, seed=None).generate(0))


def test_demand_does_not_touch_the_global_generator():
    np.random.seed(3)
    expected = np.random.random(5)
    np.random.seed(3)
    for pattern in BUILT_IN_PATTERNS:
        generator({0: {"pattern": pattern}}).generate(0)
    assert np.array_equal(np.random.random(5), expected)


def test_mean_follows_the_expected_demand():
    # gaussian_peaks: base everywhere, base + peak at 1/4 and 3/4 of the run.
    lam_base, lam_peak = 4.0, 12.0
    settings = {o: {"pattern": "gaussian_peaks", "base_lambda": lam_base, "peak_lambda": lam_peak}
                for o in range(400)}
    demand = generator(settings)
    mean = np.mean([demand.generate(o) for o in settings], axis=0)
    assert mean[0] == pytest.approx(lam_base, rel=0.1)
    assert mean[STEPS // 4] == pytest.approx(lam_base + lam_peak, rel=0.1)
    assert mean[3 * STEPS // 4] == pytest.approx(lam_base + lam_peak, rel=0.1)


def test_constant_is_exact():
    demand = generator({0: {"pattern": "constant", "base_lambda": 3}}).generate(0)
    assert np.all(demand == 3)


def test_settings_from_demand_params_and_defaults(caplog):
    demand = generator({0: DemandParams(pattern="single_peak", peak_lambda=20, extra="ignored")})
    assert demand.config(0) == DemandConfig(pattern="single_peak", peak_lambda=20)
    with caplog.at_level(logging.WARNING, logger="pednstream"):
        assert demand.config(1) == DemandConfig()
    assert "No demand configuration for origin 1" in caplog.text


def test_unknown_pattern():
    with pytest.raises(ValueError, match="Unknown demand pattern: wave"):
        generator({0: {"pattern": "wave"}}).generate(0)


def test_custom_pattern_receives_origin_and_params():
    calls = []

    def wave(origin_id, params):
        calls.append((origin_id, params))
        return np.ones(STEPS)

    demand = generator({2: {"pattern": "wave"}}, params={"simulation_steps": STEPS})
    demand.register_pattern("wave", wave)
    assert "wave" in demand.pattern_names
    assert np.array_equal(demand.generate(2), np.ones(STEPS))
    assert calls == [(2, {"simulation_steps": STEPS})]
    with pytest.raises(ValueError, match="callable"):
        demand.register_pattern("bad", 3)


def test_custom_pattern_replaces_a_built_in_one():
    demand = generator({0: {}})
    demand.register_pattern("gaussian_peaks", lambda origin_id, params: np.zeros(STEPS + 1))
    assert not demand.generate(0).any()


def test_od_manager_defaults_to_equal_shares():
    od = ODManager(10)
    od.init_od_flows([0, 1], [1, 2])
    assert sorted(od.od_flows) == [(0, 1), (0, 2), (1, 2)]
    assert od.get_od_flow(0, 2, 10) == 1 and od.get_od_flow(2, 0, 3) == 0
