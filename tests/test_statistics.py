"""Unit tests of the population estimate and of the intercept regression, on simulated data."""
from __future__ import annotations

import math

import numpy as np

from residual_belief import analysis, localstats, stages


def test_synthetic_population_specificity():
    """Known absent (S = 0) and known present (S = 0.3) effects, image-clustered."""
    rng = np.random.default_rng(2026)
    import pandas as pd

    def simulate(effect):
        n_img = 400
        rows = []
        for i in range(n_img):
            k = int(rng.integers(1, 6))
            image_effect = rng.normal(0, 0.8)
            for j in range(k):
                rows.append({"row_id": f"i{i}", "specificity_log_odds": effect + image_effect + rng.normal(0, 1.5)})
        return pd.DataFrame(rows)

    covered, rejected_null, detected = 0, 0, 0
    sims = 60
    for s in range(sims):
        res0 = analysis.population_specificity(simulate(0.0), 400, 400, s)
        covered += res0["ci95"][0] <= 0 <= res0["ci95"][1]
        rejected_null += res0["ci95"][0] > 0
        res1 = analysis.population_specificity(simulate(0.3), 400, 400, s)
        detected += res1["ci95"][0] > 0
    assert covered / sims >= 0.85, covered / sims
    assert rejected_null / sims <= 0.10, rejected_null / sims
    assert detected / sims >= 0.80, detected / sims


def test_synthetic_intercept_regression():
    """Nuisance mismatch explains part of S; the intercept recovers S at matched nuisance."""
    rng = np.random.default_rng(99)
    import pandas as pd

    def simulate(intercept):
        rows = []
        for i in range(300):
            image_effect = rng.normal(0, 0.5)
            for j in range(int(rng.integers(1, 5))):
                d1 = rng.normal(0.4, 1.0)    # removal edits are larger on average: a real confound
                d2 = rng.normal(0.0, 1.0)
                s = intercept + 0.5 * d1 - 0.3 * d2 + image_effect + rng.normal(0, 1.0)
                rows.append({"row_id": f"i{i}", "specificity_log_odds": s, "d1": d1, "d2": d2})
        return pd.DataFrame(rows)

    covered, false_pos, power, naive_bias = 0, 0, 0, []
    sims = 40
    for s in range(sims):
        f0 = simulate(0.0)
        r0 = analysis.intercept_regression(f0, ["d1", "d2"], 50, s)
        covered += r0["intercept_ci95_cluster"][0] <= 0 <= r0["intercept_ci95_cluster"][1]
        false_pos += r0["intercept_ci95_cluster"][0] > 0
        naive_bias.append(f0.groupby("row_id").specificity_log_odds.mean().mean())
        r1 = analysis.intercept_regression(simulate(0.3), ["d1", "d2"], 50, s)
        power += r1["intercept_ci95_cluster"][0] > 0
    assert covered / sims >= 0.85 and false_pos / sims <= 0.10 and power / sims >= 0.8, (covered, false_pos, power)
    assert np.mean(naive_bias) > 0.15  # the unadjusted mean is biased by the confound
    return {"coverage_null": covered / sims, "false_positive": false_pos / sims, "power_0.3": power / sims,
            "naive_mean_under_null": float(np.mean(naive_bias))}
