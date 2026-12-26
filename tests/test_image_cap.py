from __future__ import annotations

import pytest

pytest.importorskip("torch")

from residual_belief.models.hf_vlm import _cap_image_processor_pixels


class DirectPixelProcessor:
    max_pixels = None


class GridProcessor:
    image_grid_pinpoints = [
        [384, 384],
        [384, 768],
        [768, 384],
        [768, 768],
        [2304, 2304],
    ]


def test_direct_max_pixels_is_set() -> None:
    processor = DirectPixelProcessor()
    capped_grid = _cap_image_processor_pixels(processor, 294_912)
    assert processor.max_pixels == 294_912
    assert capped_grid is None


def test_llava_grid_is_filtered_by_area() -> None:
    processor = GridProcessor()
    capped_grid = _cap_image_processor_pixels(processor, 294_912)
    assert processor.image_grid_pinpoints == [
        [384, 384],
        [384, 768],
        [768, 384],
    ]
    assert capped_grid == processor.image_grid_pinpoints


def test_grid_keeps_smallest_point_when_cap_is_below_native_minimum() -> None:
    processor = GridProcessor()
    capped_grid = _cap_image_processor_pixels(processor, 100_000)
    assert processor.image_grid_pinpoints == [[384, 384]]
    assert capped_grid == [[384, 384]]
