"""Post-placement geometry handler (`pp.gds` ingestion & standalone synthesis).

Handles:
1. Ingesting existing post-processed placement GDS (`--pp_gds`) and binding M6 Power Stripes
   to `io` nets (`VDD` top stripe, `VSS` bottom stripe) and Guard Ring M1 rings to `gnd` (`VSS`).
2. Generating NWELL enclosures, inner/outer Guard Rings (OD/PP/CO/M1), and top/bottom M6
   Power Stripes directly from placed devices when `--pp_gds` is not supplied.
3. Extracting layer-aware routing obstacles and sensitive-region keepouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .db import Box, HierDB, Net, Pin, PinShape
from .gds_io import GdsPolygon


@dataclass
class PostPlaceSummary:
    """Summary of post-placement structures bound into `HierDB`."""

    used_existing_pp_gds: bool
    power_stripe_boxes: Dict[str, Box] = field(default_factory=dict)
    guard_ring_m1_boxes: List[Box] = field(default_factory=list)
    sensitive_keepout_boxes: List[Box] = field(default_factory=list)
    overall_bbox: Optional[Box] = None


def _compute_instances_bbox(db: HierDB) -> Box:
    boxes = [inst.physical_bbox() for inst in db.instances.values()]
    if not boxes:
        return Box(0, 0, 2000, 2000)
    return Box(
        min(b.xmin for b in boxes),
        min(b.ymin for b in boxes),
        max(b.xmax for b in boxes),
        max(b.ymax for b in boxes),
    )


def _generate_post_placement_polygons(db: HierDB) -> List[GdsPolygon]:
    """Synthesize NWELL, Guard Ring (OD/PP/CO/M1), and M6 Power Stripes when `pp.gds` is absent."""
    polys: List[GdsPolygon] = []
    inst_bb = _compute_instances_bbox(db)
    lm = db.rules.layer_map
    m1_w = db.rules.min_width_nm.get("M1", 90)

    # 1. Contiguous NWELL enclosure over PMOS instances
    pmos_boxes = [
        inst.physical_bbox()
        for inst in db.instances.values()
        if inst.model_name in db.rules.pmos_models
    ]
    if pmos_boxes and "NW" in lm:
        nw_margin = db.rules.nw_od_nm
        nw_box = Box(
            min(b.xmin for b in pmos_boxes) - nw_margin,
            min(b.ymin for b in pmos_boxes) - nw_margin,
            max(b.xmax for b in pmos_boxes) + nw_margin,
            max(b.ymax for b in pmos_boxes) + nw_margin,
        )
        polys.append(GdsPolygon.from_box(lm["NW"], 0, nw_box.xmin, nw_box.ymin, nw_box.xmax, nw_box.ymax))

    # 2. Outer Guard Ring around core bbox
    gr_pad = max(500, db.config.guard_ring_margin // 4)
    gx0 = inst_bb.xmin - gr_pad
    gy0 = inst_bb.ymin - gr_pad
    gx1 = inst_bb.xmax + gr_pad
    gy1 = inst_bb.ymax + gr_pad

    ring_boxes = [
        Box(gx0, gy0, gx0 + m1_w, gy1),  # left
        Box(gx1 - m1_w, gy0, gx1, gy1),  # right
        Box(gx0, gy0, gx1, gy0 + m1_w),  # bottom
        Box(gx0, gy1 - m1_w, gx1, gy1),  # top
    ]
    for rbox in ring_boxes:
        if "OD" in lm:
            od = rbox.expanded(30)
            polys.append(GdsPolygon.from_box(lm["OD"], 0, od.xmin, od.ymin, od.xmax, od.ymax))
        if "PP" in lm:
            pp = rbox.expanded(70)
            polys.append(GdsPolygon.from_box(lm["PP"], 0, pp.xmin, pp.ymin, pp.xmax, pp.ymax))
        if "M1" in lm:
            polys.append(GdsPolygon.from_box(lm["M1"], 0, rbox.xmin, rbox.ymin, rbox.xmax, rbox.ymax))

    # 3. Top and Bottom M6 Power Stripes (height = 20 * M1_min_w = 1800 nm, matching PANDA)
    top_metal = db.config.rlayer_max
    if top_metal in lm and len(db.config.io_nets) >= 1:
        stripe_h = 20 * m1_w
        stripe_gap = max(1800, db.config.guard_ring_margin)
        sx0 = gx0 - 15
        sx1 = gx1 + 15
        top_gds = lm[top_metal]
        # First IO net (VDD) at top
        polys.append(GdsPolygon.from_box(top_gds, 0, sx0, gy1 + stripe_gap, sx1, gy1 + stripe_gap + stripe_h))
        # Second IO net (VSS) at bottom
        if len(db.config.io_nets) >= 2:
            polys.append(
                GdsPolygon.from_box(top_gds, 0, sx0, gy0 - stripe_gap - stripe_h, sx1, gy0 - stripe_gap)
            )

    return polys


def prepare_post_placement(db: HierDB, enable_sensitive_keepout: bool = False) -> PostPlaceSummary:
    """Bind post-placement polygons (`pp.gds` or synthesized) into `HierDB` pins and obstacles."""
    used_existing = len(db.post_place_polygons) > 0
    if not used_existing:
        db.post_place_polygons = _generate_post_placement_polygons(db)

    lm = db.rules.layer_map
    m1_gds = lm.get("M1", 31)
    top_metal_name = db.config.rlayer_max
    top_metal_gds = lm.get(top_metal_name, 36)

    # Identify M6 power stripes in post_place_polygons
    stripe_candidates: List[Box] = []
    gr_m1_boxes: List[Box] = []
    for poly in db.post_place_polygons:
        b = Box(*poly.bbox)
        if poly.layer == top_metal_gds and b.width >= 2000 and b.height >= 400:
            stripe_candidates.append(b)
        elif poly.layer == m1_gds:
            gr_m1_boxes.append(b)

    # Sort stripe candidates by y: highest y -> first non-ground IO net (VDD), lowest y -> gnd net (VSS)
    stripe_boxes_by_net: Dict[str, Box] = {}
    if stripe_candidates:
        stripe_candidates_sorted = sorted(stripe_candidates, key=lambda b: b.center[1], reverse=True)
        non_gnd_io = [n for n in db.config.io_nets if n != db.config.gnd_net]
        if non_gnd_io and len(stripe_candidates_sorted) >= 1:
            stripe_boxes_by_net[non_gnd_io[0]] = stripe_candidates_sorted[0]
        if db.config.gnd_net in db.config.io_nets and len(stripe_candidates_sorted) >= 2:
            stripe_boxes_by_net[db.config.gnd_net] = stripe_candidates_sorted[-1]

    next_pin_id = (max(db.pins.keys()) + 1) if db.pins else 0

    # Register Power Stripes as IO Pins on their respective nets
    for net_name, sbox in stripe_boxes_by_net.items():
        if net_name not in db.nets:
            db.nets[net_name] = Net(
                name=net_name,
                is_power=(net_name != db.config.gnd_net),
                is_ground=(net_name == db.config.gnd_net),
                is_io=True,
                is_external_port=True,
            )
        io_pin = Pin(
            idx=next_pin_id,
            name=f"{db.top_cell}_IO_{net_name}",
            net_name=net_name,
            instance_name=None,
            port_name=net_name,
            shapes=[PinShape(layer_name=top_metal_name, gds_layer=top_metal_gds, box=sbox)],
            is_io=True,
        )
        db.pins[next_pin_id] = io_pin
        db.nets[net_name].pin_indices.append(next_pin_id)
        next_pin_id += 1

    # Register Guard Ring M1 strips on ground net (`VSS`) so DRC treats them as `VSS`-owned metal
    # and VSS routing can legally touch/bridge them without false spacing conflicts.
    gnd_name = db.config.gnd_net
    if gr_m1_boxes and gnd_name in db.nets:
        # Group into connected components so each ring (inner/outer) is one multi-shape Guard Ring pin
        n_gr = len(gr_m1_boxes)
        parent = list(range(n_gr))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n_gr):
            for j in range(i + 1, n_gr):
                if gr_m1_boxes[i].intersects(gr_m1_boxes[j], proper=False):
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[ri] = rj

        comps: Dict[int, List[Box]] = {}
        for i, b in enumerate(gr_m1_boxes):
            comps.setdefault(_find(i), []).append(b)

        for ring_idx, boxes in enumerate(comps.values()):
            gr_pin = Pin(
                idx=next_pin_id,
                name=f"{db.top_cell}_GR_{ring_idx}",
                net_name=gnd_name,
                instance_name=None,
                port_name="GR",
                shapes=[PinShape(layer_name="M1", gds_layer=m1_gds, box=b) for b in boxes],
                is_guard_ring=True,
            )
            db.pins[next_pin_id] = gr_pin
            db.nets[gnd_name].pin_indices.append(next_pin_id)
            next_pin_id += 1

    # Optional sensitive-area keepout boxes over symmetric differential pair active cores
    if enable_sensitive_keepout:
        sym_grp = db.symmetry_device_groups.get(db.top_cell, {})
        for a, b in sym_grp.items():
            if a in db.instances and b in db.instances and a < b:
                db.sensitive_boxes.append(db.instances[a].physical_bbox())
                db.sensitive_boxes.append(db.instances[b].physical_bbox())

    all_polys = db.base_polygons + db.post_place_polygons
    overall_bb: Optional[Box] = None
    if all_polys:
        overall_bb = Box(
            min(p.bbox[0] for p in all_polys),
            min(p.bbox[1] for p in all_polys),
            max(p.bbox[2] for p in all_polys),
            max(p.bbox[3] for p in all_polys),
        )

    return PostPlaceSummary(
        used_existing_pp_gds=used_existing,
        power_stripe_boxes=stripe_boxes_by_net,
        guard_ring_m1_boxes=gr_m1_boxes,
        sensitive_keepout_boxes=list(db.sensitive_boxes),
        overall_bbox=overall_bb,
    )
