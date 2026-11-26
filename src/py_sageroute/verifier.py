"""Independent geometric 3D connectivity, short-circuit, and LVS label verifier.

Reads the final binary `<top>.route.gds` from disk and extracts true physical
3D connected components over `M1..M6` and `VIA1..VIA5` without relying on router state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .db import Box, HierDB
from .gds_io import read_gds


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


@dataclass
class GeometricVerificationReport:
    """Signoff report produced from independent physical polygon extraction."""

    all_multi_pin_nets_connected: bool
    zero_inter_net_shorts: bool
    all_lvs_ports_labeled: bool
    connected_multi_pin_nets: List[str] = field(default_factory=list)
    open_nets: Dict[str, int] = field(default_factory=dict)  # net -> distinct physical component count
    shorted_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    missing_lvs_labels: List[str] = field(default_factory=list)
    labeled_ports_found: List[str] = field(default_factory=list)
    metal_polygon_counts: Dict[str, int] = field(default_factory=dict)
    via_polygon_counts: Dict[str, int] = field(default_factory=dict)


def verify_routed_gds(
    route_gds_path: str | Path,
    db: HierDB,
    check_all_pin_shapes: bool = True,
) -> GeometricVerificationReport:
    """Independently extract 3D electrical connectivity and shorts from `<top>.route.gds`."""
    lib = read_gds(route_gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)

    rules = db.rules
    metal_names = set(rules.routing_metals)
    via_names = set(rules.routing_vias)

    # Collect all metal and via boxes from the GDS file
    shapes: List[Tuple[str, Box]] = []  # (layer_name, Box)
    by_layer: Dict[str, List[int]] = {m: [] for m in metal_names | via_names}

    for poly in flat.polygons:
        lname = rules.gds_to_layer.get(poly.layer)
        if lname in by_layer:
            idx = len(shapes)
            shapes.append((lname, Box(*poly.bbox)))
            by_layer[lname].append(idx)

    uf = _UnionFind(len(shapes))
    bucket_nm = 1000

    # 1. Union touching/overlapping polygons on each individual metal layer
    for mname in rules.routing_metals:
        indices = by_layer.get(mname, [])
        grid: Dict[Tuple[int, int], List[int]] = {}
        for sidx in indices:
            b = shapes[sidx][1]
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    for other_idx in grid.get((cx, cy), ()):
                        if shapes[other_idx][1].intersects(b, proper=False):
                            uf.union(sidx, other_idx)
                    grid.setdefault((cx, cy), []).append(sidx)

    # Build fast spatial lookup on each metal layer to connect VIAk <-> Mk and M(k+1)
    metal_grids: Dict[str, Dict[Tuple[int, int], List[int]]] = {}
    for mname in rules.routing_metals:
        mg: Dict[Tuple[int, int], List[int]] = {}
        for sidx in by_layer.get(mname, []):
            b = shapes[sidx][1]
            for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                    mg.setdefault((cx, cy), []).append(sidx)
        metal_grids[mname] = mg

    # 2. Union each VIAk cut with enclosing/intersecting Mk and M(k+1) metal polygons
    for vname, vrule in rules.via_rules.items():
        v_indices = by_layer.get(vname, [])
        low_grid = metal_grids.get(vrule.lower_metal, {})
        up_grid = metal_grids.get(vrule.upper_metal, {})
        for vidx in v_indices:
            vbox = shapes[vidx][1]
            for target_grid in (low_grid, up_grid):
                for cx in range(vbox.xmin // bucket_nm, vbox.xmax // bucket_nm + 1):
                    for cy in range(vbox.ymin // bucket_nm, vbox.ymax // bucket_nm + 1):
                        for midx in target_grid.get((cx, cy), ()):
                            if shapes[midx][1].intersects(vbox, proper=False):
                                uf.union(vidx, midx)

    # 3. Map every SPICE/HierDB pin shape to its GDS physical component root(s)
    net_roots: Dict[str, Set[int]] = {}
    connected_multi: List[str] = []
    open_nets: Dict[str, int] = {}

    for net_name, net in sorted(db.nets.items()):
        pins = db.net_pins(net_name)
        pin_comp_sets: List[Set[int]] = []

        for p in pins:
            this_pin_roots: Set[int] = set()
            for sh in p.shapes:
                mg = metal_grids.get(sh.layer_name, {})
                b = sh.box
                matched_root: Optional[int] = None
                for cx in range(b.xmin // bucket_nm, b.xmax // bucket_nm + 1):
                    for cy in range(b.ymin // bucket_nm, b.ymax // bucket_nm + 1):
                        for midx in mg.get((cx, cy), ()):
                            if shapes[midx][1].contains_box(b) or shapes[midx][1].intersects(b, proper=True):
                                matched_root = uf.find(midx)
                                break
                        if matched_root is not None:
                            break
                    if matched_root is not None:
                        break

                if matched_root is not None:
                    this_pin_roots.add(matched_root)
                else:
                    # Unmatched pin shape gets a unique negative sentinel root
                    this_pin_roots.add(-(p.idx * 100 + len(this_pin_roots) + 1))

                if check_all_pin_shapes and not p.is_io and not p.is_guard_ring:
                    pin_comp_sets.append({matched_root if matched_root is not None else -(p.idx * 100 + 99)})

            if not (check_all_pin_shapes and not p.is_io and not p.is_guard_ring) and this_pin_roots:
                pin_comp_sets.append(this_pin_roots)

        all_roots_for_net: Set[int] = set()
        for rs in pin_comp_sets:
            all_roots_for_net |= rs
        net_roots[net_name] = all_roots_for_net

        if len(pin_comp_sets) >= 2:
            # Connected iff there exists a single physical root shared by every required pin/finger
            common = set(pin_comp_sets[0])
            for rs in pin_comp_sets[1:]:
                common &= rs
            if len(common) >= 1 and all(r >= 0 for r in common):
                connected_multi.append(net_name)
            else:
                open_nets[net_name] = len(all_roots_for_net)

    # 4. Inter-net short detection: check whether ANY physical component root is shared between 2 distinct nets
    root_to_nets: Dict[int, Set[str]] = {}
    for net_name, roots in net_roots.items():
        for r in roots:
            if r >= 0:
                root_to_nets.setdefault(r, set()).add(net_name)

    short_pairs_set: Set[Tuple[str, str]] = set()
    for r, nset in root_to_nets.items():
        if len(nset) > 1:
            nsorted = sorted(nset)
            for i in range(len(nsorted)):
                for j in range(i + 1, len(nsorted)):
                    short_pairs_set.add((nsorted[i], nsorted[j]))

    # 5. LVS port text verification
    found_labels = {t.string for t in flat.texts}
    expected_labels = db.config.lvs_pins if db.config.lvs_pins else [
        n.name for n in db.nets.values() if n.is_external_port
    ]
    missing_labels = [lbl for lbl in expected_labels if lbl not in found_labels]

    metal_counts = {m: len(by_layer.get(m, [])) for m in rules.routing_metals}
    via_counts = {v: len(by_layer.get(v, [])) for v in rules.routing_vias}

    return GeometricVerificationReport(
        all_multi_pin_nets_connected=(len(open_nets) == 0),
        zero_inter_net_shorts=(len(short_pairs_set) == 0),
        all_lvs_ports_labeled=(len(missing_labels) == 0),
        connected_multi_pin_nets=connected_multi,
        open_nets=open_nets,
        shorted_net_pairs=sorted(short_pairs_set),
        missing_lvs_labels=missing_labels,
        labeled_ports_found=sorted(found_labels),
        metal_polygon_counts=metal_counts,
        via_polygon_counts=via_counts,
    )
