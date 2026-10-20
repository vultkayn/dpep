"""A policy's measured ceiling, from its closed-loop probe, and the replay rates chosen from the lowest
ceiling (PLAN §6.3, D5).

scipy (in the SGLang image) gives Student's t quantile.
"""
import json
import math
import statistics
from pathlib import Path

import numpy
import scipy.stats

NS_PER_S = 1_000_000_000
MS_PER_S = 1000


def probe_completion_times_s(probe_records_path: Path) -> list[float]:
    """The completion times of a probe's completed requests (client/replay.py probe_ceiling's records),
    in seconds from the probe's start."""
    header, *records = map(json.loads, probe_records_path.read_text().splitlines())
    return [(record["end_ns"] - header["start_ns"]) / NS_PER_S for record in records if record["end_ns"] is not None]


def measured_ceiling(completion_times_s: list[float], warmup_s: float, window_s: float, batch_count: int,
                     confidence: float) -> tuple[float, float]:
    """Completions per second over the window [warmup_s, warmup_s + window_s) of a probe, and the lower
    end of its two-sided confidence interval by batch means: the window is cut into batch_count equal
    batches, and Student's t (batch_count - 1 degrees of freedom) applies to their rates.

    completion_times_s: probe_completion_times_s'. warmup_s, window_s: seconds. confidence: e.g. 0.90.
    The probe must have lasted warmup_s + window_s (replay.py probe_ceiling's duration_s).
    """
    batch_edges_s = numpy.linspace(warmup_s, warmup_s + window_s, batch_count + 1)
    completions, _ = numpy.histogram(completion_times_s, batch_edges_s)
    batch_rates_per_s = completions / (window_s / batch_count)
    mean_per_s = statistics.fmean(batch_rates_per_s)
    t_quantile = scipy.stats.t.ppf((1 + confidence) / 2, batch_count - 1)
    return mean_per_s, mean_per_s - t_quantile * statistics.stdev(batch_rates_per_s) / math.sqrt(batch_count)


def replay_rates(lower_ceilings_per_s: dict[str, float], rate_fractions: dict[str, float]) -> dict[str, float]:
    """The replay's arrival rates, common to every policy: each of replay.yaml's rate_fractions (by name)
    of the lowest ceiling, in requests per ms (the simulator's unit).

    lower_ceilings_per_s: each policy's lower ceiling (measured_ceiling's second value), per second.
    """
    lowest_per_ms = min(lower_ceilings_per_s.values()) / MS_PER_S
    return {rate_name: fraction * lowest_per_ms for rate_name, fraction in rate_fractions.items()}
