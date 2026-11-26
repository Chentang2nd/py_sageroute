"""3D non-uniform Hanan + uniform track routing grid with exact symmetry closure."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .db import Box, DesignRules, HierDB, Pin, PinShape, RouterConfig
from .symmetry import SymmetryAxis


@dataclass(frozen=True)
class TargetComponent:
    """Physically connected target shape group for a pin or sub-finger."""

    comp_id: int
    pin_idx: int
    net_name: str
    shapes: Tuple[PinShape, ...]
    access_nodes: Tuple[Tuple[int, int, int], ...]  # (ix, iy, iz)


@dataclass
class Grid3D:
    """3D routing grid over `(xs[ix], ys[iy], layers[iz])`."""

    xs: List[int]
    ys: List[int]
    layers: List[str]  # e.g. ["M1", "M2", "M3", "M4", "M5", "M6"]
    x_to_ix: Dict[int, int]
    y_to_iy: Dict[int, int]
    layer_to_iz: Dict[str, int]
    mirror_ix: Dict[int, int] = field(default_factory=dict)
    mirror_iy: Dict[int, int] = field(default_factory=dict)
    preferred_dir: Dict[int, str] = field(default_factory=dict)  # iz -> "H" or "V"

    @property
    def nx(self) -> int:
        return len(self.xs)

    @property
    def ny(self) -> int:
        return len(self.ys)

    @property
    def nz(self) -> int:
        return len(self.layers)

    def coord(self, ix: int, iy: int, iz: int) -> Tuple[int, int, str]:
        return (self.xs[ix], self.ys[iy], self.layers[iz])

    def nearest_ix(self, x: int) -> int:
        if x in self.x_to_ix:
            return self.x_to_ix[x]
        pos = bisect.bisect_left(self.xs, x)
        if pos <= 0:
            return 0
        if pos >= len(self.xs):
            return len(self.xs) - 1
        if abs(self.xs[pos] - x) < abs(x - self.xs[pos - 1]):
            return pos
        return pos - 1

    def nearest_iy(self, y: int) -> int:
        if y in self.y_to_iy:
            return self.y_to_iy[y]
        pos = bisect.bisect_left(self.ys, y)
        if pos <= 0:
            return 0
        if pos >= len(self.ys):
            return len(self.ys) - 1
        if abs(self.ys[pos] - y) < abs(y - self.ys[pos - 1]):
            return pos
        return pos - 1

    def reflect_node(self, ix: int, iy: int, iz: int) -> Optional[Tuple[int, int, int]]:
        mx = self.mirror_ix.get(ix)
        my = self.mirror_iy.get(iy)
        if mx is None or my is None:
            return None
        return (mx, my, iz)


def _active_routing_layers(rules: DesignRules, config: RouterConfig) -> List[str]:
    metals = rules.routing_metals
    try:
        i0 = metals.index(config.rlayer_min)
    except ValueError:
        i0 = 0
    try:
        i1 = metals.index(config.rlayer_max)
    except ValueError:
        i1 = len(metals) - 1
    if i0 > i1:
        i0, i1 = i1, i0
    return metals[i0 : i1 + 1]


def build_grid_3d(
    db: HierDB,
    axis: Optional[SymmetryAxis] = None,
    margin_nm: int = 1200,
) -> Grid3D:
    """Construct a symmetry-closed 3D routing grid combining uniform tracks and exact pin centers."""
    layers = _active_routing_layers(db.rules, db.config)
    all_polys = db.base_polygons + db.post_place_polygons
    if all_polys:
        xmin = max(db.config.min_x, min(p.bbox[0] for p in all_polys) - margin_nm)
        ymin = max(db.config.min_y, min(p.bbox[1] for p in all_polys) - margin_nm)
        xmax = min(db.config.max_x, max(p.bbox[2] for p in all_polys) + margin_nm)
        ymax = min(db.config.max_y, max(p.bbox[3] for p in all_polys) + margin_nm)
    else:
        xmin, ymin, xmax, ymax = -2000, -2000, 10000, 10000

    step = max(50, db.config.grid_step)
    start_x = (xmin // step) * step
    start_y = (ymin // step) * step

    x_coords: Set[int] = set(range(start_x, xmax + step, step))
    y_coords: Set[int] = set(range(start_y, ymax + step, step))

    # Inject exact Hanan pin-access coordinates
    for pin in db.pins.values():
        for sh in pin.shapes:
            b = sh.box
            cx, cy = b.center
            x_coords.add(cx)
            y_coords.add(cy)
            # Multi-point access along elongated MOSFET pins (SAGERoute 2.0 multi-point pin access)
            if not pin.is_io and not pin.is_guard_ring:
                if b.height >= 200 and b.width <= 120:
                    y_coords.add(b.ymin + 55)
                    y_coords.add(b.ymax - 55)
                elif b.width >= 200 and b.height <= 120:
                    x_coords.add(b.xmin + 55)
                    x_coords.add(b.xmax - 55)

    # Close coordinate sets under symmetry reflection so mirror lockstep A* has 0 rounding error
    if axis is not None:
        if axis.mode in ("vertical_mirror", "central"):
            x_coords.add(axis.axis_x)
            mirrored_x = {2 * axis.axis_x - x for x in x_coords}
            x_coords |= {x for x in mirrored_x if db.config.min_x <= x <= db.config.max_x}
        if axis.mode in ("horizontal_mirror", "central"):
            y_coords.add(axis.axis_y)
            mirrored_y = {2 * axis.axis_y - y for y in y_coords}
            y_coords |= {y for y in mirrored_y if db.config.min_y <= y <= db.config.max_y}

    xs = sorted(x_coords)
    ys = sorted(y_coords)
    x_to_ix = {x: i for i, x in enumerate(xs)}
    y_to_iy = {y: i for i, y in enumerate(ys)}
    layer_to_iz = {lname: i for i, lname in enumerate(layers)}

    mirror_ix: Dict[int, int] = {}
    mirror_iy: Dict[int, int] = {}
    if axis is not None:
        for ix, x in enumerate(xs):
            rx, _ = axis.reflect_point(x, 0)
            if rx in x_to_ix:
                mirror_ix[ix] = x_to_ix[rx]
        for iy, y in enumerate(ys):
            _, ry = axis.reflect_point(0, y)
            if ry in y_to_iy:
                mirror_iy[iy] = y_to_iy[ry]
    else:
        mirror_ix = {i: i for i in range(len(xs))}
        mirror_iy = {i: i for i in range(len(ys))}

    # Alternating preferred routing directions (M1: V, M2: H, M3: V, M4: H, M5: V, M6: H)
    preferred_dir = {iz: ("V" if (iz % 2 == 0) else "H") for iz in range(len(layers))}

    return Grid3D(
        xs=xs,
        ys=ys,
        layers=layers,
        x_to_ix=x_to_ix,
        y_to_iy=y_to_iy,
        layer_to_iz=layer_to_iz,
        mirror_ix=mirror_ix,
        mirror_iy=mirror_iy,
        preferred_dir=preferred_dir,
    )


def _group_connected_pin_shapes(shapes: Sequence[PinShape]) -> List[List[PinShape]]:
    """Partition `shapes` of a Pin into physically touching connected components."""
    n = len(shapes)
    if n <= 1:
        return [list(shapes)] if n == 1 else []
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if shapes[i].gds_layer == shapes[j].gds_layer and shapes[i].box.intersects(shapes[j].box, proper=False):
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: Dict[int, List[PinShape]] = {}
    for i, sh in enumerate(shapes):
        groups.setdefault(_find(i), []).append(sh)
    return list(groups.values())


def extract_pin_target_components(
    pin: Pin,
    grid: Grid3D,
    pin_access_mode: str = "all_shapes",
) -> List[TargetComponent]:
    """Map a logical `Pin` into one or more 3D grid `TargetComponent`s.

    - `pin_access_mode == "all_shapes"` (default): every physically disconnected metal finger
      (e.g., `S_left` and `S_right` of an `nf=2` MOSFET) becomes its own `TargetComponent`
      so both fingers are physically strapped in metal.
    - `pin_access_mode == "unified_pin"`: all shapes of `pin` share one `TargetComponent`
      (reaching any finger marks the pin connected).
    """
    if not pin.shapes:
        return []

    groups = _group_connected_pin_shapes(pin.shapes) if pin_access_mode == "all_shapes" else [list(pin.shapes)]
    out: List[TargetComponent] = []

    for g_idx, sh_group in enumerate(groups):
        nodes: Set[Tuple[int, int, int]] = set()
        for sh in sh_group:
            iz = grid.layer_to_iz.get(sh.layer_name)
            if iz is None:
                continue
            b = sh.box
            # Inset large stripes slightly so vias stay fully enclosed inside the stripe
            if pin.is_io:
                inset_x = min(280, b.width // 4)
                inset_y = min(280, b.height // 4)
                x0, x1 = b.xmin + inset_x, b.xmax - inset_x
                y0, y1 = b.ymin + inset_y, b.ymax - inset_y
            elif pin_access_mode == "unified_pin" and not pin.is_guard_ring:
                # Allow 240-nm wide panda-compat tracks centered up to 55 nm outside narrow M1 pins to overlap cleanly
                x0, x1 = b.xmin - 55, b.xmax + 55
                y0, y1 = b.ymin - 55, b.ymax + 55
            else:
                x0, x1 = b.xmin, b.xmax
                y0, y1 = b.ymin, b.ymax

            ix0 = bisect.bisect_left(grid.xs, x0)
            ix1 = bisect.bisect_right(grid.xs, x1)
            iy0 = bisect.bisect_left(grid.ys, y0)
            iy1 = bisect.bisect_right(grid.ys, y1)

            # For huge IO stripes / Guard Rings, subsample interior tracks to keep frontier lean
            ix_range = list(range(ix0, ix1))
            iy_range = list(range(iy0, iy1))
            if pin.is_io and len(iy_range) > 3:
                mid = iy_range[len(iy_range) // 2]
                iy_range = [iy_range[0], mid, iy_range[-1]]
            if pin.is_guard_ring and len(ix_range) * len(iy_range) > 24:
                ix_range = ix_range[:: max(1, len(ix_range) // 12)]
                iy_range = iy_range[:: max(1, len(iy_range) // 12)]

            for ix in ix_range:
                for iy in iy_range:
                    nodes.add((ix, iy, iz))

            if not nodes:
                cx, cy = b.center
                nodes.add((grid.nearest_ix(cx), grid.nearest_iy(cy), iz))

        out.append(
            TargetComponent(
                comp_id=g_idx,
                pin_idx=pin.idx,
                net_name=pin.net_name,
                shapes=tuple(sh_group),
                access_nodes=tuple(sorted(nodes)),
            )
        )
    return out
