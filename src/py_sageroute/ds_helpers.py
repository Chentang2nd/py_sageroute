"""Low-level Manhattan segment geometry helpers."""

from __future__ import annotations

from .db import Box


def make_segment_box(x0: int, y0: int, x1: int, y1: int, width_nm: int) -> Box:
    """Create a centered Manhattan wire rectangle between `(x0, y0)` and `(x1, y1)` with square end-caps."""
    hw0 = width_nm // 2
    hw1 = width_nm - hw0
    xmin = min(x0, x1) - hw0
    xmax = max(x0, x1) + hw1
    ymin = min(y0, y1) - hw0
    ymax = max(y0, y1) + hw1
    return Box(xmin, ymin, xmax, ymax)
