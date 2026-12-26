from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def make_qual_grid(rows: list[dict[str, Any]], out_path: str | Path, max_rows: int = 5) -> str | None:
    selected = rows[:max_rows]
    if not selected:
        return None

    view_order = [
        "observed",
        "target_only",
        "target_erased",
        "residual_object_ablated_1",
        "scene_only_residual",
    ]
    thumb_w, thumb_h = 192, 144
    label_h = 20
    grid = Image.new("RGB", (thumb_w * len(view_order), (thumb_h + label_h) * len(selected)), "white")
    draw = ImageDraw.Draw(grid)

    for row_idx, row in enumerate(selected):
        for col_idx, view_key in enumerate(view_order):
            view = row.get("views", {}).get(view_key)
            x = col_idx * thumb_w
            y = row_idx * (thumb_h + label_h)
            draw.text((x + 4, y + 3), view_key[:24], fill=(0, 0, 0))
            if not view:
                continue
            image = Image.open(view["path"]).convert("RGB")
            image.thumbnail((thumb_w, thumb_h))
            canvas = Image.new("RGB", (thumb_w, thumb_h), "white")
            canvas.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
            grid.paste(canvas, (x, y + label_h))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return str(out_path)


def make_driver_grid(
    rows_by_id: dict[str, dict[str, Any]],
    driver_records: list[dict[str, Any]],
    out_path: str | Path,
    max_examples: int = 8,
) -> str | None:
    selected = [r for r in driver_records if r.get("driver_drop", 0) > 0][:max_examples]
    if not selected:
        return None

    view_keys = ["observed", "target_only", "target_erased", "driver"]
    thumb_w, thumb_h = 190, 140
    label_h = 34
    grid = Image.new(
        "RGB",
        (thumb_w * len(view_keys), (thumb_h + label_h) * len(selected)),
        "white",
    )
    draw = ImageDraw.Draw(grid)

    for row_idx, record in enumerate(selected):
        row = rows_by_id[record["row_id"]]
        paths = {
            "observed": row["views"]["observed"]["path"],
            "target_only": row["views"]["target_only"]["path"],
            "target_erased": row["views"]["target_erased"]["path"],
            "driver": record["view_path"],
        }
        title = f"{record.get('target_category')} <- {record.get('residual_category')}"
        for col_idx, view_key in enumerate(view_keys):
            x = col_idx * thumb_w
            y = row_idx * (thumb_h + label_h)
            label = title if view_key == "driver" else view_key
            draw.text((x + 4, y + 3), label[:32], fill=(0, 0, 0))
            image = Image.open(paths[view_key]).convert("RGB")
            image.thumbnail((thumb_w, thumb_h))
            canvas = Image.new("RGB", (thumb_w, thumb_h), "white")
            canvas.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
            grid.paste(canvas, (x, y + label_h))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return str(out_path)
