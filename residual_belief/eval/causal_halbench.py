from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import numpy as np


TYPE_ALIASES = {"distractor": "absent", "counterfactual": "inpaint"}
TAG_ALIASES = {"counterfactual": "inpainted"}


def normalize_type(value: str) -> str:
    value = str(value).strip().lower()
    return TYPE_ALIASES.get(value, value)


def normalize_tag(value: str) -> str:
    value = str(value).strip().lower()
    return TAG_ALIASES.get(value, value)


def normalize_answer(value: str) -> str | None:
    value = str(value).strip().lower()
    for token in value.replace(".", " ").replace(",", " ").split():
        if token in {"yes", "no"}:
            return token
    return None


def extract_base_name(image_name: str) -> str:
    base, extension = os.path.splitext(image_name)
    parts = base.split("_")
    if len(parts) > 1 and parts[-1].isdigit() and len(parts[-1]) == 3:
        base = "_".join(parts[:-1])
    return base + extension


def score_items(
    qa_data: list[dict[str, Any]], responses: list[dict[str, Any]]
) -> dict[str, float | int]:
    response_by_id = {int(row["id"]): row for row in responses}
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    inpaint_errors = [0, 0]
    paired: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for qa in qa_data:
        response = response_by_id.get(int(qa["id"]))
        if response is None:
            continue
        question_type = normalize_type(qa["type"])
        tag = normalize_tag(qa["tag"])
        expected = normalize_answer(qa["answer"])
        predicted = normalize_answer(response.get("answer", ""))
        correct = expected is not None and predicted == expected
        counts[(question_type, tag)][1] += 1
        counts[(question_type, tag)][0] += int(correct)
        if question_type == "inpaint":
            inpaint_errors[1] += 1
            inpaint_errors[0] += int(not correct)
        if question_type in {"target", "absent"} and tag in {"origin", "inpainted"}:
            paired[(extract_base_name(str(qa["image_name"])), question_type)][tag] = bool(
                correct
            )

    def accuracy(question_type: str, tag: str) -> float:
        correct, total = counts[(question_type, tag)]
        return float(correct / total) if total else float("nan")

    target_origin = accuracy("target", "origin")
    target_inpainted = accuracy("target", "inpainted")
    absent_origin = accuracy("absent", "origin")
    absent_inpainted = accuracy("absent", "inpainted")
    target_pairs = [
        value for (base, kind), value in paired.items() if kind == "target" and base
    ]
    absent_pairs = [
        value for (base, kind), value in paired.items() if kind == "absent" and base
    ]

    def pair_rate(values: list[dict[str, bool]]) -> float:
        complete = [row for row in values if {"origin", "inpainted"} <= set(row)]
        return (
            float(np.mean([row["origin"] and row["inpainted"] for row in complete]))
            if complete
            else float("nan")
        )

    return {
        "target_origin_accuracy": target_origin,
        "target_inpainted_accuracy": target_inpainted,
        "cac": target_origin - target_inpainted,
        "absent_origin_accuracy": absent_origin,
        "absent_inpainted_accuracy": absent_inpainted,
        "nac": absent_inpainted - absent_origin,
        "chr": float(inpaint_errors[0] / inpaint_errors[1])
        if inpaint_errors[1]
        else float("nan"),
        "cpr_target": pair_rate(target_pairs),
        "cpr_absent": pair_rate(absent_pairs),
        "response_records": len(response_by_id),
        "matched_qa_records": int(sum(total for _, total in counts.values())),
        "target_complete_pairs": int(
            sum({"origin", "inpainted"} <= set(row) for row in target_pairs)
        ),
        "absent_complete_pairs": int(
            sum({"origin", "inpainted"} <= set(row) for row in absent_pairs)
        ),
    }


def scene_bootstrap(
    qa_data: list[dict[str, Any]],
    responses: list[dict[str, Any]],
    replicates: int,
    seed: int,
) -> dict[str, list[float]]:
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    response_by_id = {int(row["id"]): row for row in responses}
    for qa in qa_data:
        if int(qa["id"]) in response_by_id:
            by_scene[extract_base_name(str(qa["image_name"]))].append(qa)
    scenes = np.asarray(sorted(by_scene), dtype=object)
    if not len(scenes):
        return {}
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(replicates):
        sampled = rng.choice(scenes, size=len(scenes), replace=True)
        sampled_qa: list[dict[str, Any]] = []
        sampled_responses: list[dict[str, Any]] = []
        next_id = 0
        for scene in sampled:
            for qa in by_scene[str(scene)]:
                copied_qa = dict(qa, id=next_id)
                copied_response = dict(response_by_id[int(qa["id"])], id=next_id)
                sampled_qa.append(copied_qa)
                sampled_responses.append(copied_response)
                next_id += 1
        scored = score_items(sampled_qa, sampled_responses)
        for metric in ["cac", "nac", "chr", "cpr_target", "cpr_absent"]:
            value = float(scored[metric])
            if np.isfinite(value):
                values[metric].append(value)
    return {
        metric: [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))]
        for metric, array in values.items()
        if array
    }
