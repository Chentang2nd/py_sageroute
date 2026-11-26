"""Symmetry axis detection and full/partial/central symmetry constraint analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .db import Box, HierDB, Pin


@dataclass(frozen=True)
class SymmetryAxis:
    """Detected global symmetry transformation."""

    mode: str  # "vertical_mirror", "horizontal_mirror", or "central"
    axis_x: int
    axis_y: int = 0

    def reflect_point(self, x: int, y: int) -> Tuple[int, int]:
        if self.mode == "vertical_mirror":
            return (2 * self.axis_x - x, y)
        if self.mode == "horizontal_mirror":
            return (x, 2 * self.axis_y - y)
        if self.mode == "central":
            return (2 * self.axis_x - x, 2 * self.axis_y - y)
        return (x, y)

    def reflect_box(self, box: Box) -> Box:
        p0 = self.reflect_point(box.xmin, box.ymin)
        p1 = self.reflect_point(box.xmax, box.ymax)
        return Box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


@dataclass
class SymmetricNetSpec:
    """Symmetry classification for a net pair `(net_a, net_b)` or self-symmetric net `(net_a, net_a)`."""

    net_a: str
    net_b: str
    is_self_symmetric: bool
    is_partial: bool
    matched_pin_pairs: List[Tuple[int, int]] = field(default_factory=list)
    unmatched_pins_a: List[int] = field(default_factory=list)
    unmatched_pins_b: List[int] = field(default_factory=list)


@dataclass
class SymmetryPlan:
    """Complete symmetry plan extracted from placement + symmetry JSON specs."""

    axis: Optional[SymmetryAxis]
    net_specs: List[SymmetricNetSpec] = field(default_factory=list)
    paired_net_lookup: Dict[str, SymmetricNetSpec] = field(default_factory=dict)


def detect_symmetry_axis(db: HierDB, tolerance_nm: int = 25) -> Optional[SymmetryAxis]:
    """Infer mirror or central symmetry axis from placed symmetric device groups."""
    grp = db.symmetry_device_groups.get(db.top_cell, {})
    if not grp:
        return None

    v_axes: Counter[int] = Counter()
    h_axes: Counter[int] = Counter()
    c_centers: Counter[Tuple[int, int]] = Counter()

    for inst_a_name, inst_b_name in grp.items():
        if inst_a_name not in db.instances or inst_b_name not in db.instances:
            continue
        ba = db.instances[inst_a_name].physical_bbox()
        bb = db.instances[inst_b_name].physical_bbox()
        mid_x = (ba.xmin + bb.xmax) // 2 if ba.xmin <= bb.xmin else (bb.xmin + ba.xmax) // 2
        mid_y = (ba.ymin + bb.ymax) // 2 if ba.ymin <= bb.ymin else (bb.ymin + ba.ymax) // 2

        if abs(ba.ymin - bb.ymin) <= tolerance_nm and abs(ba.ymax - bb.ymax) <= tolerance_nm:
            v_axes[mid_x] += 1
        elif abs(ba.xmin - bb.xmin) <= tolerance_nm and abs(ba.xmax - bb.xmax) <= tolerance_nm:
            h_axes[mid_y] += 1
        else:
            c_centers[(mid_x, mid_y)] += 1

    if db.config.symisland_is_vertical and v_axes:
        best_x = v_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="vertical_mirror", axis_x=best_x, axis_y=0)
    if h_axes:
        best_y = h_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="horizontal_mirror", axis_x=0, axis_y=best_y)
    if c_centers:
        cx, cy = c_centers.most_common(1)[0][0]
        return SymmetryAxis(mode="central", axis_x=cx, axis_y=cy)
    if v_axes:
        best_x = v_axes.most_common(1)[0][0]
        return SymmetryAxis(mode="vertical_mirror", axis_x=best_x, axis_y=0)
    return None


def _build_bidirectional_device_map(db: HierDB) -> Dict[str, str]:
    grp = db.symmetry_device_groups.get(db.top_cell, {})
    mapping: Dict[str, str] = {}
    for a, b in grp.items():
        mapping[a] = b
        mapping[b] = a
    return mapping


def match_pins_under_symmetry(
    pins_a: List[Pin],
    pins_b: List[Pin],
    axis: SymmetryAxis,
    dev_map: Dict[str, str],
    geom_tol_nm: int = 20,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match geometrically mirror-aligned pins between `net_a` and `net_b`.

    Pins whose placed coordinates deviate from exact reflection (e.g., asymmetrically
    rotated devices in input placement) are classified into `unmatched_pins_a/b` so
    SAGERoute's partial-symmetry router builds an exact mirror trunk over aligned pins
    and connects displaced pins cleanly via local branches.
    """
    matched: List[Tuple[int, int]] = []
    used_a = set()
    used_b = set()

    # Pass 1: Structural device-pair + terminal port match verified against reflection tolerance
    for pa in pins_a:
        if pa.is_io or pa.is_guard_ring or pa.instance_name is None:
            continue
        partner_inst = dev_map.get(pa.instance_name)
        if partner_inst is None:
            continue
        rx, ry = axis.reflect_point(*pa.center)
        for pb in pins_b:
            if pb.idx in used_b or pb.is_io or pb.is_guard_ring:
                continue
            if pb.instance_name == partner_inst and pb.port_name == pa.port_name:
                bx, by = pb.center
                if abs(rx - bx) <= geom_tol_nm and abs(ry - by) <= geom_tol_nm:
                    if pa.idx not in used_a and pb.idx not in used_b:
                        used_a.add(pa.idx)
                        used_b.add(pb.idx)
                        matched.append((pa.idx, pb.idx))
                break

    # Pass 2: Pure geometric reflection match for any remaining mirror-aligned pins
    for pa in pins_a:
        if pa.idx in used_a or pa.is_io or pa.is_guard_ring:
            continue
        rx, ry = axis.reflect_point(*pa.center)
        best_pb: Optional[Pin] = None
        best_d = geom_tol_nm + 1
        for pb in pins_b:
            if pb.idx in used_b or pb.is_io or pb.is_guard_ring:
                continue
            bx, by = pb.center
            d = abs(rx - bx) + abs(ry - by)
            if abs(rx - bx) <= geom_tol_nm and abs(ry - by) <= geom_tol_nm and d < best_d:
                best_d = d
                best_pb = pb
        if best_pb is not None:
            used_a.add(pa.idx)
            used_b.add(best_pb.idx)
            matched.append((pa.idx, best_pb.idx))

    unmatched_a = [p.idx for p in pins_a if p.idx not in used_a and not p.is_io and not p.is_guard_ring]
    unmatched_b = [p.idx for p in pins_b if p.idx not in used_b and not p.is_io and not p.is_guard_ring]
    return matched, unmatched_a, unmatched_b


def build_symmetry_plan(db: HierDB) -> SymmetryPlan:
    """Analyze device placement and symmetric net specifications to produce a `SymmetryPlan`."""
    axis = detect_symmetry_axis(db)
    if axis is None:
        return SymmetryPlan(axis=None)

    dev_map = _build_bidirectional_device_map(db)
    plan = SymmetryPlan(axis=axis)
    seen_nets = set()

    # 1. Explicit symmetric net pairs from `symmetric_net.json`
    for raw_a, raw_b in db.symmetric_net_pairs:
        na = db.resolve_net_name(raw_a)
        nb = db.resolve_net_name(raw_b)
        if na not in db.nets or nb not in db.nets:
            continue
        pins_a = db.net_pins(na)
        pins_b = db.net_pins(nb)
        is_self = na == nb
        matched, ua, ub = match_pins_under_symmetry(pins_a, pins_b, axis, dev_map)
        is_partial = bool(ua or ub)
        spec = SymmetricNetSpec(
            net_a=na,
            net_b=nb,
            is_self_symmetric=is_self,
            is_partial=is_partial,
            matched_pin_pairs=matched,
            unmatched_pins_a=ua,
            unmatched_pins_b=ub,
        )
        plan.net_specs.append(spec)
        plan.paired_net_lookup[na] = spec
        plan.paired_net_lookup[nb] = spec
        seen_nets.add(na)
        seen_nets.add(nb)

    # 2. Auto-detect self-symmetric internal/clock signal nets (e.g., `net0`, `net2`, `clk`)
    for net_name, net in db.nets.items():
        if net_name in seen_nets or net.is_io or len(net.pin_indices) < 2:
            continue
        pins = db.net_pins(net_name)
        matched, ua, _ = match_pins_under_symmetry(pins, pins, axis, dev_map)
        non_trivial_pairs = [pair for pair in matched if pair[0] != pair[1]]
        if non_trivial_pairs:
            spec = SymmetricNetSpec(
                net_a=net_name,
                net_b=net_name,
                is_self_symmetric=True,
                is_partial=bool(ua),
                matched_pin_pairs=matched,
                unmatched_pins_a=ua,
                unmatched_pins_b=[],
            )
            plan.net_specs.append(spec)
            plan.paired_net_lookup[net_name] = spec
            seen_nets.add(net_name)

    return plan
