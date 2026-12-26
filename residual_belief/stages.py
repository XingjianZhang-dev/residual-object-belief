"""The library's renderers, scorer and reference scripts, under one set of names.

The measurement stage and the attribution stage render their views with two renderers that share their
masking primitives: ``render.target_views`` edits the target itself (exhaustive placement of the matched-area
control, PNG output) and ``render.object_views`` edits the objects that survive the removal of the target
(seeded placement of each control, JPEG output). One scorer class, ``models.hf_vlm.ScoredHfVLM``, serves both.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def coco_rows() -> ModuleType:
    import residual_belief.data.coco_rows as module

    return module


def target_renderer() -> ModuleType:
    """Renderer of the measurement stage (needs OpenCV)."""
    import residual_belief.render.target_views as module

    return module


def object_renderer() -> ModuleType:
    """Renderer of the attribution stage (needs OpenCV)."""
    import residual_belief.render.object_views as module

    return module


def scorer_module() -> ModuleType:
    """``residual_belief.models.hf_vlm`` (needs torch and transformers)."""
    import residual_belief.models.hf_vlm as module

    return module


def measurement_driver() -> ModuleType:
    """``scripts/measure_target_removal.py`` as a module (needs torch)."""
    return _load("residual_belief_measure_target_removal", SCRIPTS / "measure_target_removal.py")


def view_scorer() -> ModuleType:
    """``scripts/score_views.py`` as a module: scores an existing manifest of views."""
    return _load("residual_belief_score_views", SCRIPTS / "score_views.py")


def measurement_analysis_script() -> Path:
    return SCRIPTS / "analyze_target_removal.py"


def attribution_analysis_script() -> Path:
    return SCRIPTS / "analyze_object_removal.py"
