#!/usr/bin/env python
r"""Run the measurement stage of one model under each removal operator.

Box replacement, Telea and LaMa inpainting, and the photorealistic removers.

Usage:
  python scripts/measure_operators.py --operator photoreal_objectclear \
      --objectclear-repo third_party/ObjectClear \
      --rows-file data/cohorts/coco_verified_286.jsonl \
      --ann-file $COCO_ROOT/annotations/instances_val2017.json \
      --image-dir $COCO_ROOT/val2017 --out-dir $WORK/measurement/qwen25vl7b__photoreal_objectclear \
      --model-id $MODELS_DIR/Qwen2.5-VL-7B-Instruct --max-residuals 0 \
      --batch-size 4 --max-pixels 262144 --gpu-memory-fraction 0.35 \
      --generation-audit-fraction 0.02 --local-files-only --render-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import stages  # noqa: E402


class LazyEngine:
    """Defers loading the remover until the first edit is requested."""

    def __init__(self, build):
        self._build = build
        self._engine = None

    def _get(self):
        if self._engine is None:
            self._engine = self._build()
        return self._engine

    def effective_mask(self, mask):
        return self._get().effective_mask(mask)

    def erase(self, image, mask):
        return self._get().erase(image, mask)


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                  epilog="Every other argument is passed to scripts/measure_target_removal.py.")
    pre.add_argument("--operator", required=True,
                     help="bbox_mean | telea | lama_modelscope | photoreal_rorem | photoreal_objectclear")
    pre.add_argument("--objectclear-repo", default=None)
    pre.add_argument("--photoreal-model-id", default=None)
    pre.add_argument("--photoreal-revision", default=None)
    known, rest = pre.parse_known_args(argv)
    if "--erasure" in rest:
        raise SystemExit("Use --operator instead of --erasure.")
    driver = stages.measurement_driver()
    operator = known.operator

    if operator in {"bbox_mean", "telea", "lama", "lama_modelscope"}:
        sys.argv = [str(stages.SCRIPTS / "measure_target_removal.py"), *rest, "--erasure", operator]
        return int(driver.main())

    if not operator.startswith("photoreal_"):
        raise SystemExit(f"Unknown operator {operator}")
    name = operator[len("photoreal_"):]
    kwargs: dict = {}
    if name == "objectclear":
        if not known.objectclear_repo:
            raise SystemExit("--objectclear-repo is required for photoreal_objectclear")
        kwargs["repo_dir"] = known.objectclear_repo
    if known.photoreal_model_id:
        kwargs["model_id"] = known.photoreal_model_id
    if known.photoreal_revision:
        kwargs["revision"] = known.photoreal_revision

    reference_engine = driver.ErasureEngine
    reference_parse_args = driver.parse_args

    def build():
        from residual_belief import photoreal

        return photoreal.make_engine(name, **kwargs)

    def engine_factory(mode, lama_model_path=None, **extra):
        if mode == operator:
            return LazyEngine(build)
        return reference_engine(mode, lama_model_path=lama_model_path, **extra)

    def parse_args_with_operator():
        args = reference_parse_args()
        args.erasure = operator
        return args

    driver.ErasureEngine = engine_factory
    driver.parse_args = parse_args_with_operator
    # A valid reference choice satisfies the reference parser; it is replaced above.
    sys.argv = [str(stages.SCRIPTS / "measure_target_removal.py"), *rest, "--erasure", "bbox_mean"]
    return int(driver.main())


if __name__ == "__main__":
    raise SystemExit(main())
