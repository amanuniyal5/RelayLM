"""Where the layers go: a cost model for stages on machines of different speeds (E6).

A stage's time per micro-batch is modelled from a per-machine profile
(scripts/profile_layers.py):

    time = fixed + per_layer x layers  (+ the embedding on the first stage)
                                       (+ the final norm and output head on the last)

for decode steps and for prefills, weighted by how many of each the workload has. The
pipeline runs one micro-batch group per stage, so it moves as fast as its slowest stage;
the cost-model split is the contiguous split that minimises the slowest stage's
predicted time (exhaustive search: 4 stages over 28 layers is 2,925 splits).

A profile is taken once, on a node other jobs share, so it can misjudge that node's speed
under the pipeline's real load. Calibration keeps each profile's shape and rescales it by
the ratio of measured to predicted stage time in one run of the equal split
(calibrate()); the calibrated split is then chosen the same way.

Two baselines: the equal split (layers / stages, what configs/qwen1.5b.toml does), and
a spec-sheet split, layers in proportion to each GPU's memory bandwidth (decode reads
every weight once per step, so on paper it is bandwidth-bound).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

# Memory bandwidth from the vendor spec sheets, GB/s.
SPEC_BANDWIDTH_GB_S = {"GTX 1080 Ti": 484.0, "RTX 2080 Ti": 616.0}


@dataclass(frozen=True)
class StageCost:
    """One machine's (one GPU's) stage-time model, ms per micro-batch."""
    fixed_ms: float
    per_layer_ms: float
    first_extra_ms: float = 0.0
    last_extra_ms: float = 0.0

    @classmethod
    def from_profile(cls, profile: dict, decode_weight: float = 1.0,
                     prefill_weight: float = 0.0) -> "StageCost":
        """Average cost per micro-batch for a workload with this many decode steps per
        prefill (profile = the JSON scripts/profile_layers.py writes)."""
        total = decode_weight + prefill_weight
        if total <= 0:
            raise ValueError("weights must add up to more than 0")

        def mix(key: str) -> float:
            return (decode_weight * profile["decode"][key]
                    + prefill_weight * profile["prefill"][key]) / total

        return cls(mix("fixed_ms"), mix("per_layer_ms"), mix("first_extra_ms"),
                   mix("last_extra_ms"))

    def scaled(self, factor: float) -> "StageCost":
        """The same shape on a machine `factor` times as slow (calibration)."""
        return StageCost(self.fixed_ms * factor, self.per_layer_ms * factor,
                         self.first_extra_ms * factor, self.last_extra_ms * factor)

    def stage_ms(self, start: int, end: int, num_layers: int) -> float:
        t = self.fixed_ms + self.per_layer_ms * (end - start)
        if start == 0:
            t += self.first_extra_ms
        if end == num_layers:
            t += self.last_extra_ms
        return t


def ranges(cuts: list[int]) -> list[tuple[int, int]]:
    return list(zip(cuts, cuts[1:]))


def predict(costs: list[StageCost], cuts: list[int]) -> list[float]:
    """Predicted ms per micro-batch of each stage; costs[i] is the GPU stage i runs on."""
    n = cuts[-1]
    return [c.stage_ms(a, b, n) for c, (a, b) in zip(costs, ranges(cuts))]


def equal_split(num_layers: int, stages: int) -> list[int]:
    return [round(i * num_layers / stages) for i in range(stages + 1)]


def proportional_split(weights: list[float], num_layers: int) -> list[int]:
    """Layers in proportion to the weights (at least one each), largest remainder."""
    total = sum(weights)
    exact = [w / total * num_layers for w in weights]
    counts = [max(1, int(x)) for x in exact]
    by_remainder = sorted(range(len(weights)), key=lambda i: exact[i] - int(exact[i]),
                          reverse=True)
    i = 0
    while sum(counts) < num_layers:
        counts[by_remainder[i % len(counts)]] += 1
        i += 1
    while sum(counts) > num_layers:      # only when the minimum of one pushed it over
        j = max((k for k in range(len(counts)) if counts[k] > 1),
                key=lambda k: counts[k] - exact[k])
        counts[j] -= 1
    cuts = [0]
    for c in counts:
        cuts.append(cuts[-1] + c)
    return cuts


def spec_split(gpu_names: list[str], num_layers: int) -> list[int]:
    def bandwidth(name: str) -> float:
        for key, value in SPEC_BANDWIDTH_GB_S.items():
            if key.lower() in name.lower():
                return value
        raise KeyError(f"no spec-sheet bandwidth for {name!r}")
    return proportional_split([bandwidth(g) for g in gpu_names], num_layers)


def best_split(costs: list[StageCost], num_layers: int) -> list[int]:
    """The contiguous split with the smallest slowest-stage time; ties go to the split
    closest to equal (fewest layers moved)."""
    stages = len(costs)
    if not 1 <= stages <= num_layers:
        raise ValueError(f"cannot split {num_layers} layers over {stages} stages")
    even = num_layers / stages

    def key(cuts):
        times = predict(costs, cuts)
        return (round(max(times), 6), sum(abs((b - a) - even) for a, b in ranges(cuts)))

    candidates = ([0, *inner, num_layers]
                  for inner in combinations(range(1, num_layers), stages - 1))
    return list(min(candidates, key=key))


def calibrate(costs: list[StageCost], hosts: list[str], cuts: list[int],
              measured_ms: list[float]) -> tuple[list[StageCost], dict[str, float]]:
    """Rescale each machine's cost by the median measured/predicted ratio of its stages
    in a run with these cuts. Returns the new costs and the factor per machine."""
    predicted = predict(costs, cuts)
    factors = {}
    for host in dict.fromkeys(hosts):
        ratios = sorted(m / p for m, p, h in zip(measured_ms, predicted, hosts)
                        if h == host and p > 0 and m > 0)
        if ratios:
            mid = len(ratios) // 2
            factors[host] = (ratios[mid] if len(ratios) % 2
                             else (ratios[mid - 1] + ratios[mid]) / 2)
        else:
            factors[host] = 1.0
    return [c.scaled(factors[h]) for c, h in zip(costs, hosts)], factors
