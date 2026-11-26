"""SAGERoute 2.0 (DATE 2024) hierarchical QP fake-pin solver and bundled bus router."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .db import Box, DesignRules, RoutedVia, RoutedWire
from .ds_helpers import make_segment_box


@dataclass(frozen=True)
class FakePinAssignment:
    """Optimal boundary fake-pin placement on a subcircuit perimeter."""

    net_name: str
    subckt_name: str
    side: str  # "left", "right", "bottom", "top"
    x: int
    y: int
    layer_name: str
    objective_cost: float


@dataclass
class FakePinRequest:
    """Specification of an inter-subcircuit net crossing `subckt_bbox`."""

    net_name: str
    subckt_name: str
    internal_points: List[Tuple[int, int]]
    external_points: List[Tuple[int, int]]
    layer_name: str = "M3"
    weight: float = 1.0


def _choose_boundary_side(
    bbox: Box,
    internal_pts: Sequence[Tuple[int, int]],
    external_pts: Sequence[Tuple[int, int]],
) -> Tuple[str, float, float]:
    """Evaluate unconstrained 1D quadratic optimum on all 4 sides of `bbox` and return best `(side, x*, y*)`."""
    all_pts = list(internal_pts) + list(external_pts)
    if not all_pts:
        return ("top", float(bbox.center[0]), float(bbox.ymax))

    mean_x = sum(p[0] for p in all_pts) / len(all_pts)
    mean_y = sum(p[1] for p in all_pts) / len(all_pts)

    clamped_x = min(max(mean_x, float(bbox.xmin)), float(bbox.xmax))
    clamped_y = min(max(mean_y, float(bbox.ymin)), float(bbox.ymax))

    candidates = [
        ("left", float(bbox.xmin), clamped_y),
        ("right", float(bbox.xmax), clamped_y),
        ("bottom", clamped_x, float(bbox.ymin)),
        ("top", clamped_x, float(bbox.ymax)),
    ]
    best_side = "top"
    best_x, best_y = clamped_x, float(bbox.ymax)
    best_val = float("inf")
    for side, cx, cy in candidates:
        val = sum((cx - px) ** 2 + (cy - py) ** 2 for px, py in all_pts)
        if val < best_val:
            best_val = val
            best_side, best_x, best_y = side, cx, cy
    return (best_side, best_x, best_y)


def solve_qp_boundary_fake_pins(
    subckt_bbox: Box,
    requests: Sequence[FakePinRequest],
    rules: DesignRules,
    min_pitch_nm: Optional[int] = None,
) -> List[FakePinAssignment]:
    """Solve SAGERoute 2.0 Quadratic Programming (QP) subcircuit boundary fake-pin assignment.

    For each side `s in {left, right, bottom, top}` of `subckt_bbox`:
    1. Assign each inter-subcircuit net to its minimum-quadratic-wirelength boundary side.
    2. Jointly solve the strictly convex 1D Quadratic Program along that side:
         `min_{t_1, ..., t_m} sum_k a_k * (t_k - target_k)^2`
       subject to:
         `low <= t_1`, `t_m <= high`, and `t_{k+1} - t_k >= pitch` for `k = 1..m-1`
       using `scipy.optimize.minimize(..., method="SLSQP")`, then snap to `mfg_grid_nm`.
    """
    if not requests:
        return []

    by_side: Dict[str, List[Tuple[FakePinRequest, float]]] = {
        "left": [],
        "right": [],
        "bottom": [],
        "top": [],
    }
    for req in requests:
        side, bx, by = _choose_boundary_side(subckt_bbox, req.internal_points, req.external_points)
        coord_1d = by if side in ("left", "right") else bx
        by_side[side].append((req, coord_1d))

    results: List[FakePinAssignment] = []
    for side, items in by_side.items():
        if not items:
            continue
        # Order fake pins monotonically along the boundary according to unconstrained targets
        items.sort(key=lambda pair: (pair[1], pair[0].net_name))
        m = len(items)

        is_vert_edge = side in ("left", "right")
        span_low = float(subckt_bbox.ymin if is_vert_edge else subckt_bbox.xmin)
        span_high = float(subckt_bbox.ymax if is_vert_edge else subckt_bbox.xmax)

        ref_layer = items[0][0].layer_name
        default_pitch = rules.min_width_nm.get(ref_layer, 100) + rules.spacing_nm.get(ref_layer, {}).get(ref_layer, 100)
        pitch = float(min_pitch_nm if min_pitch_nm is not None else default_pitch)

        # Clamp pitch if boundary span is tighter than (m - 1) * pitch
        if m > 1 and (m - 1) * pitch > (span_high - span_low):
            pitch = max(float(rules.mfg_grid_nm), (span_high - span_low) / float(m))

        targets = np.array([t for _, t in items], dtype=float)
        weights = np.array(
            [max(1.0, req.weight * max(1, len(req.internal_points) + len(req.external_points))) for req, _ in items],
            dtype=float,
        )

        if m == 1:
            t_opt = np.array([min(max(targets[0], span_low), span_high)], dtype=float)
        else:
            # Feasible strictly separated initial guess
            t0 = np.linspace(span_low, span_low + (m - 1) * pitch, m)
            shift = min(
                max(0.0, float(np.mean(targets - t0))),
                max(0.0, (span_high - span_low) - (m - 1) * pitch),
            )
            t0 = t0 + shift

            def _qp_obj(t: np.ndarray) -> float:
                diff = t - targets
                return float(np.sum(weights * diff * diff))

            def _qp_jac(t: np.ndarray) -> np.ndarray:
                return 2.0 * weights * (t - targets)

            constraints = [
                {
                    "type": "ineq",
                    "fun": lambda t, idx=i, p=pitch: t[idx + 1] - t[idx] - p,
                }
                for i in range(m - 1)
            ]
            bounds = [(span_low, span_high) for _ in range(m)]
            sol = minimize(_qp_obj, t0, jac=_qp_jac, method="SLSQP", bounds=bounds, constraints=constraints)
            t_opt = sol.x if (sol.success and sol.x is not None) else t0

        snapped_coords: List[int] = [rules.snap(val) for val in t_opt]
        # Guarantee post-snap minimum pitch separation
        int_pitch = rules.snap_up(pitch)
        for i in range(1, m):
            if snapped_coords[i] - snapped_coords[i - 1] < int_pitch:
                snapped_coords[i] = snapped_coords[i - 1] + int_pitch

        for (req, _), coord in zip(items, snapped_coords):
            if side == "left":
                fx, fy = subckt_bbox.xmin, coord
            elif side == "right":
                fx, fy = subckt_bbox.xmax, coord
            elif side == "bottom":
                fx, fy = coord, subckt_bbox.ymin
            else:
                fx, fy = coord, subckt_bbox.ymax

            all_pts = list(req.internal_points) + list(req.external_points)
            cost = float(sum((fx - px) ** 2 + (fy - py) ** 2 for px, py in all_pts))
            results.append(
                FakePinAssignment(
                    net_name=req.net_name,
                    subckt_name=req.subckt_name,
                    side=side,
                    x=fx,
                    y=fy,
                    layer_name=req.layer_name,
                    objective_cost=cost,
                )
            )

    return results


@dataclass
class BusGroup:
    """Grouped multi-bit bus specification."""

    prefix: str
    member_nets: List[str] = field(default_factory=list)


def detect_bus_groups(net_names: Sequence[str], explicit_prefixes: Sequence[str] = ()) -> List[BusGroup]:
    """Identify multi-bit bus net groups (e.g., `D<0>..D<3>`, `bit_0..bit_3`, or explicit prefixes)."""
    buckets: Dict[str, List[Tuple[int, str]]] = {}
    bus_re = re.compile(r"^(.*?)(?:<(\d+)>|\[(\d+)\]|_(\d+))$")

    for n in net_names:
        matched_prefix: Optional[str] = None
        bit_idx = 0
        for ep in explicit_prefixes:
            if n.startswith(ep) and len(n) > len(ep):
                tail = n[len(ep) :].strip("_<>[]")
                if tail.isdigit():
                    matched_prefix = ep
                    bit_idx = int(tail)
                    break
        if matched_prefix is None:
            m = bus_re.match(n)
            if m:
                matched_prefix = m.group(1)
                bit_str = m.group(2) or m.group(3) or m.group(4)
                # Avoid grouping internal single-net names like `double_tail_comparator_net0..net3` unless explicitly listed
                if not matched_prefix.endswith("net") or any(matched_prefix.endswith(ep) for ep in explicit_prefixes):
                    bit_idx = int(bit_str)
                else:
                    matched_prefix = None

        if matched_prefix is not None:
            buckets.setdefault(matched_prefix, []).append((bit_idx, n))

    groups: List[BusGroup] = []
    for prefix, members in sorted(buckets.items()):
        if len(members) >= 2:
            members.sort(key=lambda item: item[0])
            groups.append(BusGroup(prefix=prefix, member_nets=[m[1] for m in members]))
    return groups


def route_bundled_bus(
    bus: BusGroup,
    endpoints_by_net: Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]],
    rules: DesignRules,
    spine_layer: str = "M4",
    tap_layer: str = "M3",
    wire_width_nm: Optional[int] = None,
) -> Tuple[Dict[str, List[RoutedWire]], Dict[str, List[RoutedVia]]]:
    """Generate parallel pitch-matched bundled spine + tap routing for a multi-bit `BusGroup`."""
    w_spine = wire_width_nm or rules.min_width_nm.get(spine_layer, 100)
    w_tap = wire_width_nm or rules.min_width_nm.get(tap_layer, 100)
    sp_spine = rules.spacing_nm.get(spine_layer, {}).get(spine_layer, 140)
    pitch = rules.snap_up(w_spine + sp_spine)

    spine_gds = rules.layer_map[spine_layer]
    tap_gds = rules.layer_map[tap_layer]

    # Determine dominant bus axis (horizontal vs vertical)
    sample_nets = [n for n in bus.member_nets if n in endpoints_by_net]
    if not sample_nets:
        return ({}, {})

    dx_avg = sum(abs(endpoints_by_net[n][1][0] - endpoints_by_net[n][0][0]) for n in sample_nets) / len(sample_nets)
    dy_avg = sum(abs(endpoints_by_net[n][1][1] - endpoints_by_net[n][0][1]) for n in sample_nets) / len(sample_nets)
    horizontal_spine = dx_avg >= dy_avg

    wires_out: Dict[str, List[RoutedWire]] = {}
    vias_out: Dict[str, List[RoutedVia]] = {}

    low_idx = min(int(spine_layer[1:]), int(tap_layer[1:]))
    via_name = f"VIA{low_idx}"
    vrule = rules.via_rules.get(via_name)

    if horizontal_spine:
        base_y = rules.snap(
            sum((endpoints_by_net[n][0][1] + endpoints_by_net[n][1][1]) // 2 for n in sample_nets) // len(sample_nets)
        )
        offset0 = -((len(sample_nets) - 1) * pitch) // 2
        for k, n in enumerate(sample_nets):
            (x0, y0), (x1, y1) = endpoints_by_net[n]
            sy = base_y + offset0 + k * pitch
            w_list = [
                RoutedWire(n, spine_layer, spine_gds, 0, make_segment_box(x0, sy, x1, sy, w_spine)),
                RoutedWire(n, tap_layer, tap_gds, 0, make_segment_box(x0, y0, x0, sy, w_tap)),
                RoutedWire(n, tap_layer, tap_gds, 0, make_segment_box(x1, sy, x1, y1, w_tap)),
            ]
            wires_out[n] = w_list
            v_list: List[RoutedVia] = []
            if vrule is not None:
                for vx, vy in ((x0, sy), (x1, sy)):
                    cw, ch = vrule.cut_w, vrule.cut_h
                    cbox = Box(vx - cw // 2, vy - ch // 2, vx + (cw - cw // 2), vy + (ch - ch // 2))
                    lpad = cbox.expanded(vrule.enc_lower_x, vrule.enc_lower_y)
                    upad = cbox.expanded(vrule.enc_upper_x, vrule.enc_upper_y)
                    v_list.append(
                        RoutedVia(
                            n,
                            via_name,
                            vrule.gds_layer,
                            0,
                            vx,
                            vy,
                            cbox,
                            vrule.lower_metal,
                            rules.layer_map[vrule.lower_metal],
                            lpad,
                            vrule.upper_metal,
                            rules.layer_map[vrule.upper_metal],
                            upad,
                        )
                    )
            vias_out[n] = v_list
    else:
        base_x = rules.snap(
            sum((endpoints_by_net[n][0][0] + endpoints_by_net[n][1][0]) // 2 for n in sample_nets) // len(sample_nets)
        )
        offset0 = -((len(sample_nets) - 1) * pitch) // 2
        for k, n in enumerate(sample_nets):
            (x0, y0), (x1, y1) = endpoints_by_net[n]
            sx = base_x + offset0 + k * pitch
            w_list = [
                RoutedWire(n, spine_layer, spine_gds, 0, make_segment_box(sx, y0, sx, y1, w_spine)),
                RoutedWire(n, tap_layer, tap_gds, 0, make_segment_box(x0, y0, sx, y0, w_tap)),
                RoutedWire(n, tap_layer, tap_gds, 0, make_segment_box(sx, y1, x1, y1, w_tap)),
            ]
            wires_out[n] = w_list
            v_list = []
            if vrule is not None:
                for vx, vy in ((sx, y0), (sx, y1)):
                    cw, ch = vrule.cut_w, vrule.cut_h
                    cbox = Box(vx - cw // 2, vy - ch // 2, vx + (cw - cw // 2), vy + (ch - ch // 2))
                    lpad = cbox.expanded(vrule.enc_lower_x, vrule.enc_lower_y)
                    upad = cbox.expanded(vrule.enc_upper_x, vrule.enc_upper_y)
                    v_list.append(
                        RoutedVia(
                            n,
                            via_name,
                            vrule.gds_layer,
                            0,
                            vx,
                            vy,
                            cbox,
                            vrule.lower_metal,
                            rules.layer_map[vrule.lower_metal],
                            lpad,
                            vrule.upper_metal,
                            rules.layer_map[vrule.upper_metal],
                            upad,
                        )
                    )
            vias_out[n] = v_list

    return (wires_out, vias_out)
