"""The released data are intact, and the release's analyses reproduce the summaries distributed with them."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ADJACENT = DATA / "attribution" / "coco_2000" / "box__adjacent_controls"

pytestmark = pytest.mark.skipif(not (DATA / "MANIFEST.csv").exists(), reason="data/ is not present")


def test_manifest_matches_files() -> None:
    with (DATA / "MANIFEST.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        path = DATA / row["path"]
        assert path.exists(), row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], row["path"]


@pytest.mark.parametrize("script, summary", [
    ("analyze_adjacent_controls_by_overlap.py", "distribution.json"),
    ("analyze_adjacent_controls_beyond_target.py", "inside.json"),
])
def test_adjacent_control_summaries_are_reproduced(script: str, summary: str, tmp_path: Path) -> None:
    out = tmp_path / summary
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--run-dir", str(ADJACENT), "--out", str(out)],
                   check=True, capture_output=True)
    assert json.loads(out.read_text()) == json.loads((ADJACENT / summary).read_text())
