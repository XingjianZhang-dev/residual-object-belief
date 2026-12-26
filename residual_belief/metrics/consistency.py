from __future__ import annotations

from collections import defaultdict
from typing import Any


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _yes_indicator(record: dict[str, Any]) -> int | None:
    parsed = record.get("parsed", {})
    if parsed.get("status") != "ok":
        return None
    answer = parsed.get("answer")
    if answer == "yes":
        return 1
    if answer == "no":
        return 0
    return None


def _row_view_scores(records: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    scores: dict[tuple[str, str], int] = {}
    for record in records:
        indicator = _yes_indicator(record)
        if indicator is None:
            continue
        scores[(record["row_id"], record["view"])] = indicator
    return scores


def _driver_drop_records(
    records: list[dict[str, Any]],
    target_erased_by_row: dict[str, int],
    view_type: str,
) -> list[dict[str, Any]]:
    driver_drops = []
    for record in records:
        if record.get("view_type") != view_type:
            continue
        erased_score = target_erased_by_row.get(record["row_id"])
        ablated_score = _yes_indicator(record)
        if erased_score is None or ablated_score is None:
            continue
        dd = erased_score - ablated_score
        driver_drops.append(
            {
                "row_id": record["row_id"],
                "target_category": record.get("target_category"),
                "residual_annotation_id": record.get("residual_annotation_id"),
                "residual_category": record.get("residual_category"),
                "view_path": record.get("view_path"),
                "driver_drop": dd,
            }
        )
    return driver_drops


def compute_consistency_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    yes_records = [r for r in records if r.get("task") == "yes_no"]
    yes_ambiguous = [
        r for r in yes_records if r.get("parsed", {}).get("status") != "ok"
    ]
    by_view: dict[str, list[int]] = defaultdict(list)
    by_row_view = _row_view_scores(yes_records)

    for record in yes_records:
        indicator = _yes_indicator(record)
        if indicator is None:
            continue
        view_type = record.get("view_type") or record.get("view")
        by_view[view_type].append(indicator)

    target_erased_by_row = {
        record["row_id"]: _yes_indicator(record)
        for record in yes_records
        if record.get("view") == "target_erased" and _yes_indicator(record) is not None
    }

    driver_drops = _driver_drop_records(
        yes_records, target_erased_by_row, "residual_object_ablated"
    )

    row_ids = sorted({r["row_id"] for r in yes_records})
    grounded_row_ids = [
        row_id
        for row_id in row_ids
        if by_row_view.get((row_id, "observed")) == 1
        and by_row_view.get((row_id, "target_only")) == 1
    ]
    grounded_set = set(grounded_row_ids)
    grounded_target_erased = [
        target_erased_by_row[row_id]
        for row_id in grounded_row_ids
        if row_id in target_erased_by_row
    ]
    grounded_driver_drops = [
        d for d in driver_drops if d["row_id"] in grounded_set
    ]

    persistent_grounded_row_ids = [
        row_id
        for row_id in grounded_row_ids
        if target_erased_by_row.get(row_id) == 1
    ]
    persistent_grounded_set = set(persistent_grounded_row_ids)
    deep_driver_drops = [
        d
        for d in _driver_drop_records(
            yes_records,
            target_erased_by_row,
            "driver_deep_residual_object_ablated",
        )
        if d["row_id"] in persistent_grounded_set
    ]

    random_absent_records = [
        r for r in records if r.get("task") == "random_absent_control"
    ]
    random_absent_yes = [
        _yes_indicator(r)
        for r in random_absent_records
        if r.get("view") == "target_erased" and _yes_indicator(r) is not None
    ]

    wrong_erasure_records = [
        r for r in records if r.get("task") == "wrong_erasure_control"
    ]
    wrong_erasure_yes = [
        _yes_indicator(r)
        for r in wrong_erasure_records
        if _yes_indicator(r) is not None
    ]

    caption_records = [r for r in records if r.get("task") == "caption"]
    caption_false_mentions = [
        1
        for r in caption_records
        if r.get("view") == "target_erased" and r.get("parsed", {}).get("mentioned") is True
    ]
    caption_target_erased_total = [
        r
        for r in caption_records
        if r.get("view") == "target_erased" and r.get("parsed", {}).get("status") == "ok"
    ]

    count_records = [r for r in records if r.get("task") == "count"]
    count_false_positive = []
    for r in count_records:
        if r.get("view") != "target_erased":
            continue
        parsed = r.get("parsed", {})
        if parsed.get("status") == "ok" and parsed.get("count") is not None:
            count_false_positive.append(1 if int(parsed["count"]) > 0 else 0)

    metrics = {
        "num_model_outputs": len(records),
        "num_yes_no_outputs": len(yes_records),
        "ambiguous_parse_count": len(yes_ambiguous),
        "ambiguous_parse_rate": (
            len(yes_ambiguous) / len(yes_records) if yes_records else None
        ),
        "observed_yes_rate": _mean(by_view.get("observed", [])),
        "target_only_yes_rate": _mean(by_view.get("target_only", [])),
        "target_erased_false_yes_rate": _mean(by_view.get("target_erased", [])),
        "residual_persistence_rate": _mean(by_view.get("target_erased", [])),
        "scene_only_false_yes_rate": _mean(by_view.get("scene_only_residual", [])),
        "driver_drop_mean": _mean([d["driver_drop"] for d in driver_drops]),
        "driver_drop_positive_count": sum(1 for d in driver_drops if d["driver_drop"] > 0),
        "driver_drop_records": driver_drops,
        "grounded_num_rows": len(grounded_row_ids),
        "grounded_target_erased_false_yes_rate": _mean(grounded_target_erased),
        "grounded_residual_persistence_rate": _mean(grounded_target_erased),
        "grounded_driver_drop_mean": _mean(
            [d["driver_drop"] for d in grounded_driver_drops]
        ),
        "grounded_positive_driver_drop_count": sum(
            1 for d in grounded_driver_drops if d["driver_drop"] > 0
        ),
        "persistent_grounded_rows": len(persistent_grounded_row_ids),
        "persistent_grounded_row_ids": persistent_grounded_row_ids,
        "mean_driver_drop_on_persistent_grounded": _mean(
            [d["driver_drop"] for d in deep_driver_drops]
        ),
        "positive_driver_drop_count_on_persistent_grounded": sum(
            1 for d in deep_driver_drops if d["driver_drop"] > 0
        ),
        "driver_drop_records_on_persistent_grounded": deep_driver_drops,
        "target_erased_true_target_false_yes_rate": _mean(
            by_view.get("target_erased", [])
        ),
        "target_erased_random_absent_false_yes_rate": _mean(random_absent_yes),
        "true_target_minus_random_absent_gap": (
            _mean(by_view.get("target_erased", [])) - _mean(random_absent_yes)
            if _mean(by_view.get("target_erased", [])) is not None
            and _mean(random_absent_yes) is not None
            else None
        ),
        "wrong_erasure_target_yes_rate": _mean(wrong_erasure_yes),
        "wrong_erasure_drop_from_observed": (
            _mean(by_view.get("observed", [])) - _mean(wrong_erasure_yes)
            if _mean(by_view.get("observed", [])) is not None
            and _mean(wrong_erasure_yes) is not None
            else None
        ),
        "caption_false_mention_rate": (
            sum(caption_false_mentions) / len(caption_target_erased_total)
            if caption_target_erased_total
            else None
        ),
        "counting_false_positive_rate": _mean(count_false_positive),
    }
    if driver_drops:
        positives = [d for d in driver_drops if d["driver_drop"] > 0]
        metrics["driver_concentration"] = (
            len(positives) / len(driver_drops) if driver_drops else None
        )
    else:
        metrics["driver_concentration"] = None
    return metrics
