"""DRC-driven optimal via orientation selector, rectangle coalescer, and deduplicator."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .db import Box, DesignRules, RoutedVia, RoutedWire, ViaRule
from .drc import DrcEngine


def _centered_box(cx: int, cy: int, w: int, h: int) -> Box:
    hw0 = w // 2
    hw1 = w - hw0
    hh0 = h // 2
    hh1 = h - hh0
    return Box(cx - hw0, cy - hh0, cx + hw1, cy + hh1)


def candidate_via_geometries(
    via_rule: ViaRule,
    rules: DesignRules,
    cx: int,
    cy: int,
) -> List[Tuple[Box, Box, Box]]:
    """Generate `(cut_box, lower_pad, upper_pad)` candidates for `via_rule` at `(cx, cy)`."""
    cut_box = _centered_box(cx, cy, via_rule.cut_w, via_rule.cut_h)

    low_encs: List[Tuple[int, int]] = [(via_rule.enc_lower_x, via_rule.enc_lower_y)]
    for alt in via_rule.alt_enc_lower:
        if alt not in low_encs:
            low_encs.append(alt)

    up_encs: List[Tuple[int, int]] = [(via_rule.enc_upper_x, via_rule.enc_upper_y)]
    for alt in via_rule.alt_enc_upper:
        if alt not in up_encs:
            up_encs.append(alt)

    min_low_w = rules.min_width_nm.get(via_rule.lower_metal, 90)
    min_up_w = rules.min_width_nm.get(via_rule.upper_metal, 100)

    out: List[Tuple[Box, Box, Box]] = []
    seen = set()
    for lx, ly in low_encs:
        lw = max(min_low_w if lx >= ly else via_rule.cut_w + 2 * lx, via_rule.cut_w + 2 * lx)
        lh = max(min_low_w if ly > lx else via_rule.cut_h + 2 * ly, via_rule.cut_h + 2 * ly)
        # Ensure min width in narrow dimension as well
        lw = max(min_low_w, lw)
        lh = max(min_low_w, lh)
        lpad = _centered_box(cx, cy, lw, lh)

        for ux, uy in up_encs:
            uw = max(min_up_w, via_rule.cut_w + 2 * ux)
            uh = max(min_up_w, via_rule.cut_h + 2 * uy)
            upad = _centered_box(cx, cy, uw, uh)
            key = (lpad, upad)
            if key not in seen:
                seen.add(key)
                out.append((cut_box, lpad, upad))
    return out


def select_best_via(
    *,
    net_name: str,
    via_name: str,
    cx: int,
    cy: int,
    rules: DesignRules,
    drc: DrcEngine,
    allow_soft_routed_conflicts: bool = False,
    preferred_lower_axis: Optional[str] = None,  # "H" or "V"
    preferred_upper_axis: Optional[str] = None,  # "H" or "V"
) -> Tuple[Optional[RoutedVia], Set[str]]:
    """Select the DRC-cleanest via enclosure orientation at `(cx, cy)`.

    Prefers:
    1. Zero routed-net conflicts.
    2. Maximum containment inside existing same-net pin/wire shapes (critical for 90-nm M1 pins).
    3. Alignment with incident wire directions (`preferred_lower_axis` / `preferred_upper_axis`).
    4. Minimum pad footprint area.
    """
    vrule = rules.via_rules[via_name]
    candidates = candidate_via_geometries(vrule, rules, cx, cy)

    best_via: Optional[RoutedVia] = None
    best_conflicts: Set[str] = set()
    best_rank: Optional[Tuple[int, int, int, int]] = None

    low_gds = rules.layer_map[vrule.lower_metal]
    up_gds = rules.layer_map[vrule.upper_metal]

    for cut_box, lpad, upad in candidates:
        ok_cut, conf_cut, _ = drc.check_via_cut(
            net_name, vrule, cut_box, allow_soft_routed_conflicts=allow_soft_routed_conflicts
        )
        if not ok_cut:
            continue
        ok_low, conf_low, _ = drc.check_metal_box(
            net_name, vrule.lower_metal, lpad, allow_soft_routed_conflicts=allow_soft_routed_conflicts
        )
        if not ok_low:
            continue
        ok_up, conf_up, _ = drc.check_metal_box(
            net_name, vrule.upper_metal, upad, allow_soft_routed_conflicts=allow_soft_routed_conflicts
        )
        if not ok_up:
            continue

        conflicts = conf_cut | conf_low | conf_up
        contain = drc.metal_containment_score(net_name, vrule.lower_metal, lpad) + drc.metal_containment_score(
            net_name, vrule.upper_metal, upad
        )

        axis_bonus = 0
        if preferred_lower_axis == "H" and lpad.width >= lpad.height:
            axis_bonus += 1
        elif preferred_lower_axis == "V" and lpad.height >= lpad.width:
            axis_bonus += 1
        if preferred_upper_axis == "H" and upad.width >= upad.height:
            axis_bonus += 1
        elif preferred_upper_axis == "V" and upad.height >= upad.width:
            axis_bonus += 1

        rank = (len(conflicts), -contain, -axis_bonus, lpad.area + upad.area)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_conflicts = conflicts
            best_via = RoutedVia(
                net_name=net_name,
                via_name=via_name,
                gds_layer=vrule.gds_layer,
                datatype=vrule.datatype,
                x=cx,
                y=cy,
                cut_box=cut_box,
                lower_metal=vrule.lower_metal,
                lower_gds_layer=low_gds,
                lower_pad=lpad,
                upper_metal=vrule.upper_metal,
                upper_gds_layer=up_gds,
                upper_pad=upad,
            )
            if len(conflicts) == 0 and contain >= lpad.area:
                # Ideal 0-conflict, 100%-pin-contained via found
                pass

    return (best_via, best_conflicts)


def deduplicate_vias(vias: Sequence[RoutedVia], rules: DesignRules) -> List[RoutedVia]:
    """Eliminate exact duplicate and overlapping/sub-spacing same-net vias."""
    kept: List[RoutedVia] = []
    by_layer: Dict[str, List[RoutedVia]] = {}
    for v in vias:
        vrule = rules.via_rules.get(v.via_name)
        req_sp = vrule.cut_spacing if vrule is not None else 130
        existing = by_layer.setdefault(v.via_name, [])
        skip = False
        for prev in existing:
            if prev.x == v.x and prev.y == v.y:
                skip = True
                break
            if prev.net_name == v.net_name and prev.cut_box.euclidean_distance(v.cut_box) < float(req_sp) - 1e-6:
                skip = True
                break
        if not skip:
            existing.append(v)
            kept.append(v)
    return kept


def coalesce_wires(wires: Sequence[RoutedWire]) -> List[RoutedWire]:
    """Deduplicate identical/contained wire boxes and merge collinear equal-width segments."""
    by_key: Dict[Tuple[str, str, int, int, bool], List[Box]] = {}
    for w in wires:
        key = (w.net_name, w.layer_name, w.gds_layer, w.datatype, w.is_io_stripe)
        by_key.setdefault(key, []).append(w.box)

    merged_out: List[RoutedWire] = []
    for (net_name, lname, glayer, dt, is_io), boxes in by_key.items():
        # Remove exact duplicates first
        uniq = sorted(set(boxes), key=lambda b: (b.xmin, b.ymin, b.xmax, b.ymax))
        changed = True
        while changed:
            changed = False
            next_boxes: List[Box] = []
            used = [False] * len(uniq)
            for i in range(len(uniq)):
                if used[i]:
                    continue
                cur = uniq[i]
                for j in range(i + 1, len(uniq)):
                    if used[j]:
                        continue
                    other = uniq[j]
                    if cur.contains_box(other):
                        used[j] = True
                        changed = True
                    elif other.contains_box(cur):
                        cur = other
                        used[j] = True
                        changed = True
                    # Merge horizontal collinear equal-height overlapping/touching segments
                    elif cur.ymin == other.ymin and cur.ymax == other.ymax and cur.intersects(other, proper=False):
                        cur = Box(min(cur.xmin, other.xmin), cur.ymin, max(cur.xmax, other.xmax), cur.ymax)
                        used[j] = True
                        changed = True
                    # Merge vertical collinear equal-width overlapping/touching segments
                    elif cur.xmin == other.xmin and cur.xmax == other.xmax and cur.intersects(other, proper=False):
                        cur = Box(cur.xmin, min(cur.ymin, other.ymin), cur.xmax, max(cur.ymax, other.ymax))
                        used[j] = True
                        changed = True
                next_boxes.append(cur)
            uniq = sorted(set(next_boxes), key=lambda b: (b.xmin, b.ymin, b.xmax, b.ymax))

        for b in uniq:
            merged_out.append(
                RoutedWire(
                    net_name=net_name,
                    layer_name=lname,
                    gds_layer=glayer,
                    datatype=dt,
                    box=b,
                    is_io_stripe=is_io,
                )
            )
    return merged_out
