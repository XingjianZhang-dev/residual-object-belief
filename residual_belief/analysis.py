"""Statistics of the audit.

* ``row_bootstrap_ci`` and ``sign_flip_p`` are the reference ``ci_rows`` and
  ``sign_flip_p`` (both analysis scripts define them identically): values are
  averaged within image (row) first; images are resampled.
* Matched specificity of a surviving object j (reference attribution-stage definition):
  ``S_j = (l_base - l_remove_j) - (l_base - l_control_j) = l_control_j - l_remove_j``
  in yes/no log-odds, where base is the target-removed view.  The population
  estimate is the image-weighted mean (mean over images of the mean over the
  image's objects with a valid control).
* attribution intercept test: weighted least squares of S_j on the removal-minus-
  control differences of the edit-quality measures (no centring, so the
  intercept is S at matched nuisance), weights 1 / (objects in the image) to
  match the image-weighted estimand, standard errors clustered by image.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def row_bootstrap_ci(values: pd.Series, row_ids: pd.Series, n_boot: int, rng: np.random.Generator) -> list[float]:
    frame = pd.DataFrame({"value": pd.Series(values).astype(float).to_numpy(), "row_id": pd.Series(row_ids).to_numpy()}).dropna()
    array = frame.groupby("row_id")["value"].mean().to_numpy()
    if not len(array):
        return [float("nan"), float("nan")]
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        boot[index] = rng.choice(array, size=len(array), replace=True).mean()
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def sign_flip_p(values: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(values.mean())
    exceed = 0
    chunk = 1000
    for start in range(0, n_perm, chunk):
        current = min(chunk, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(current, len(values)))
        exceed += int((np.abs((signs * values).mean(axis=1)) >= observed).sum())
    return float((exceed + 1) / (n_perm + 1))


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [float(centre - half), float(centre + half)]


# ---------------------------------------------------------------- attribution pairs

def specificity_pairs(scores: pd.DataFrame, control_view_type: str, prompt_id: str = "neutral") -> pd.DataFrame:
    """One row per (image, surviving object) with a valid control of the given type."""
    data = scores[scores.prompt_id == prompt_id]
    base = data[data.view_type == "target_erased"][["row_id", "yes_no_log_odds", "p_yes"]].rename(
        columns={"yes_no_log_odds": "base_log_odds", "p_yes": "base_p_yes"})
    observed = data[data.view_type == "observed"][["row_id", "p_yes"]].rename(columns={"p_yes": "observed_p_yes"})
    removal = data[data.view_type == "residual_ablation"][
        ["row_id", "view_id", "residual_annotation_id", "residual_category", "yes_no_log_odds", "edited_pixels"]
    ].rename(columns={"yes_no_log_odds": "removal_log_odds", "view_id": "removal_view_id",
                      "edited_pixels": "removal_edited_pixels"})
    control = data[data.view_type == control_view_type].copy()
    control = control[control.matched_control_valid.astype(bool)]
    control = control[["row_id", "view_id", "matched_residual_annotation_id", "yes_no_log_odds", "edited_pixels"]].rename(
        columns={"yes_no_log_odds": "control_log_odds", "view_id": "control_view_id",
                 "matched_residual_annotation_id": "residual_annotation_id", "edited_pixels": "control_edited_pixels"})
    pairs = removal.merge(control, on=["row_id", "residual_annotation_id"], how="inner")
    pairs = pairs.merge(base, on="row_id", how="left").merge(observed, on="row_id", how="left")
    pairs["delta_removal"] = pairs.base_log_odds - pairs.removal_log_odds
    pairs["delta_control"] = pairs.base_log_odds - pairs.control_log_odds
    pairs["specificity_log_odds"] = pairs.delta_removal - pairs.delta_control
    pairs["primary_eligible"] = (pairs.observed_p_yes >= 0.5) & (pairs.base_p_yes >= 0.5)
    return pairs


def population_specificity(pairs: pd.DataFrame, n_boot: int, n_perm: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    per_row = pairs.groupby("row_id").specificity_log_odds.mean()
    return {
        "pairs": int(len(pairs)),
        "images": int(pairs.row_id.nunique()),
        "image_weighted_mean": float(per_row.mean()) if len(per_row) else float("nan"),
        "ci95": row_bootstrap_ci(pairs.specificity_log_odds, pairs.row_id, n_boot, rng),
        "sign_flip_p": sign_flip_p(per_row.to_numpy(), n_perm, rng),
    }


QUALITY_MEASURES = ["mean_change_in_edit", "seam_added_gradient", "ring_ssim", "ring_lpips", "feature_drift"]


def attach_quality_differences(pairs: pd.DataFrame, quality: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    q = quality.drop_duplicates(["row_id", "view_id"], keep="last").set_index(["row_id", "view_id"])
    out = pairs.copy()
    for measure in measures:
        removal = q[measure].reindex(list(zip(out.row_id, out.removal_view_id))).to_numpy()
        control = q[measure].reindex(list(zip(out.row_id, out.control_view_id))).to_numpy()
        out[f"d_{measure}"] = removal - control
    out["d_log_edit_area"] = np.log(out.removal_edited_pixels.astype(float)) - np.log(out.control_edited_pixels.astype(float))
    return out


def intercept_regression(pairs: pd.DataFrame, covariates: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    """S at matched nuisance: WLS intercept with image-clustered SEs and an image bootstrap."""
    import statsmodels.api as sm

    frame = pairs.dropna(subset=["specificity_log_odds", *covariates]).copy()
    if frame.empty:
        return {"pairs": 0}
    counts = frame.groupby("row_id").row_id.transform("size").astype(float)
    weights = 1.0 / counts
    design = sm.add_constant(frame[covariates].astype(float), has_constant="add")
    groups = pd.factorize(frame.row_id)[0]
    fit = sm.WLS(frame.specificity_log_odds.astype(float), design, weights=weights).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    ci = fit.conf_int().loc["const"].tolist()
    rng = np.random.default_rng(seed)
    images = frame.row_id.unique()
    by_image = {image: idx for image, idx in frame.groupby("row_id").indices.items()}
    boot = []
    for _ in range(n_boot):
        chosen = rng.choice(images, size=len(images), replace=True)
        idx = np.concatenate([by_image[image] for image in chosen])
        sample = frame.iloc[idx]
        w = 1.0 / sample.groupby("row_id").row_id.transform("size").astype(float)
        x = sm.add_constant(sample[covariates].astype(float), has_constant="add").to_numpy()
        y = sample.specificity_log_odds.astype(float).to_numpy()
        sw = np.sqrt(w.to_numpy())
        beta, *_ = np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)
        boot.append(beta[0])
    return {
        "pairs": int(len(frame)),
        "images": int(len(images)),
        "covariates": covariates,
        "intercept": float(fit.params["const"]),
        "intercept_ci95_cluster": [float(ci[0]), float(ci[1])],
        "intercept_ci95_bootstrap": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "slopes": {name: float(fit.params[name]) for name in covariates},
        "slope_p": {name: float(fit.pvalues[name]) for name in covariates},
    }


# ---------------------------------------------------------------- measurement helpers

def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted
