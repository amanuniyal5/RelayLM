"""E6's cost model: predicted stage times and the split that balances them."""

import pytest

from relaylm import placement as pl


def test_stage_time_adds_the_embedding_and_head_only_at_the_ends():
    c = pl.StageCost(fixed_ms=1.0, per_layer_ms=2.0, first_extra_ms=0.5, last_extra_ms=3.0)
    assert c.stage_ms(0, 4, 28) == 1.0 + 8.0 + 0.5
    assert c.stage_ms(4, 10, 28) == 1.0 + 12.0
    assert c.stage_ms(20, 28, 28) == 1.0 + 16.0 + 3.0
    assert c.stage_ms(0, 28, 28) == 1.0 + 56.0 + 0.5 + 3.0


def test_profile_weights_mix_decode_and_prefill():
    profile = {"decode": {"fixed_ms": 1, "per_layer_ms": 2, "first_extra_ms": 0,
                          "last_extra_ms": 4},
               "prefill": {"fixed_ms": 11, "per_layer_ms": 12, "first_extra_ms": 0,
                           "last_extra_ms": 14}}
    c = pl.StageCost.from_profile(profile, decode_weight=9, prefill_weight=1)
    assert c.fixed_ms == pytest.approx(2.0)
    assert c.per_layer_ms == pytest.approx(3.0)
    assert c.last_extra_ms == pytest.approx(5.0)


def test_equal_split_matches_the_configs():
    assert pl.equal_split(28, 4) == [0, 7, 14, 21, 28]
    assert pl.equal_split(28, 3) == [0, 9, 19, 28]


def test_identical_machines_without_extras_get_the_equal_split():
    same = [pl.StageCost(0.5, 1.0)] * 4
    assert pl.best_split(same, 28) == [0, 7, 14, 21, 28]


def test_an_expensive_output_head_moves_layers_off_the_last_stage():
    costs = [pl.StageCost(0.0, 1.0)] * 3 + [pl.StageCost(0.0, 1.0, last_extra_ms=3.0)]
    cuts = pl.best_split(costs, 28)
    times = pl.predict(costs, cuts)
    assert cuts[-1] - cuts[-2] < 7            # last stage gets fewer layers
    assert max(times) < max(pl.predict(costs, pl.equal_split(28, 4)))


def test_faster_machines_get_more_layers_and_the_bottleneck_shrinks():
    slow, fast = pl.StageCost(0.0, 2.0), pl.StageCost(0.0, 1.0)
    costs = [slow, slow, fast, fast]
    cuts = pl.best_split(costs, 28)
    layers = [b - a for a, b in pl.ranges(cuts)]
    assert layers[0] < layers[2] and layers[1] < layers[3]
    assert max(pl.predict(costs, cuts)) < max(pl.predict(costs, pl.equal_split(28, 4)))


def test_best_split_is_optimal_by_brute_force():
    costs = [pl.StageCost(0.3, 1.7, first_extra_ms=0.4), pl.StageCost(0.2, 1.1),
             pl.StageCost(0.1, 0.9, last_extra_ms=2.5)]
    best = max(pl.predict(costs, pl.best_split(costs, 12)))
    every = [max(pl.predict(costs, [0, a, b, 12])) for a in range(1, 11)
             for b in range(a + 1, 12)]
    assert best == pytest.approx(min(every))


def test_spec_split_follows_memory_bandwidth():
    names = ["NVIDIA GeForce GTX 1080 Ti"] * 2 + ["NVIDIA GeForce RTX 2080 Ti"] * 2
    cuts = pl.spec_split(names, 28)
    assert cuts == [0, 6, 12, 20, 28]
    with pytest.raises(KeyError):
        pl.spec_split(["Some Other GPU"], 28)


def test_proportional_split_gives_every_stage_a_layer():
    cuts = pl.proportional_split([100.0, 1.0, 1.0], 6)
    assert [b - a for a, b in pl.ranges(cuts)] == [4, 1, 1]
    assert cuts[-1] == 6


def test_calibration_rescales_each_machine_by_its_measured_ratio():
    costs = [pl.StageCost(1.0, 1.0)] * 4
    hosts = ["a", "a", "b", "b"]
    cuts = pl.equal_split(28, 4)
    predicted = pl.predict(costs, cuts)                    # 8 ms each
    measured = [8.0, 8.0, 12.0, 12.0]                      # machine b is 1.5x slower
    calibrated, factors = pl.calibrate(costs, hosts, cuts, measured)
    assert factors == {"a": pytest.approx(1.0), "b": pytest.approx(1.5)}
    assert pl.predict(calibrated, cuts) == pytest.approx(measured)
    better = pl.best_split(calibrated, 28)
    assert better[2] > 14                                  # the slow machine gets fewer layers
    assert max(pl.predict(calibrated, better)) < max(predicted) * 1.5
