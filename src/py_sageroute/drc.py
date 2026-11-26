"""Spatial grid-hashed DRC engine supporting `pdk-accurate` and `panda-compat` modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .db import Box, DesignRules, HierDB, RouterConfig, ViaRule


@dataclass(frozen=True)
class IndexedShape:
    """Rectangle stored inside `SpatialLayerIndex`."""

    shape_id: int
    net_name: str
    box: Box
    is_static: bool = False


@dataclass(frozen=True)
class DrcViolation:
    """Detailed DRC violation record."""

    rule_type: str  # "short", "min_spacing", "prl_spacing", "eol_spacing", "via_spacing", "min_width"
    layer_name: str
    net_a: str
    net_b: str
    box_a: Box
    box_b: Optional[Box]
    actual_nm: float
    required_nm: float


class SpatialLayerIndex:
    """Uniform spatial hash grid over integer `Box` primitives on a single layer."""

    def __init__(self, bucket_size_nm: int = 1000) -> None:
        self.bucket = max(100, int(bucket_size_nm))
        self.shapes: Dict[int, IndexedShape] = {}
        self.cells: Dict[Tuple[int, int], List[int]] = {}
        self._next_id = 1

    def _cell_range(self, box: Box) -> Tuple[int, int, int, int]:
        b = self.bucket
        return (box.xmin // b, box.ymin // b, box.xmax // b, box.ymax // b)

    def insert(self, net_name: str, box: Box, is_static: bool = False) -> int:
        sid = self._next_id
        self._next_id += 1
        ishape = IndexedShape(shape_id=sid, net_name=net_name, box=box, is_static=is_static)
        self.shapes[sid] = ishape
        cx0, cy0, cx1, cy1 = self._cell_range(box)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                self.cells.setdefault((cx, cy), []).append(sid)
        return sid

    def remove(self, shape_id: int) -> None:
        ishape = self.shapes.pop(shape_id, None)
        if ishape is None:
            return
        cx0, cy0, cx1, cy1 = self._cell_range(ishape.box)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                lst = self.cells.get((cx, cy))
                if lst and shape_id in lst:
                    lst.remove(shape_id)

    def remove_net_routed(self, net_name: str) -> None:
        to_remove = [
            sid for sid, sh in self.shapes.items() if (not sh.is_static) and sh.net_name == net_name
        ]
        for sid in to_remove:
            self.remove(sid)

    def query(self, search_box: Box) -> List[IndexedShape]:
        cx0, cy0, cx1, cy1 = self._cell_range(search_box)
        seen: Set[int] = set()
        out: List[IndexedShape] = []
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                for sid in self.cells.get((cx, cy), ()):
                    if sid not in seen:
                        seen.add(sid)
                        sh = self.shapes.get(sid)
                        if sh is not None and sh.box.intersects(search_box, proper=False):
                            out.append(sh)
        return out


class DrcEngine:
    """Layer-aware DRC checker for incremental A* probing and full-layout signoff."""

    def __init__(self, rules: DesignRules, config: RouterConfig) -> None:
        self.rules = rules
        self.config = config
        self.metal_indices: Dict[str, SpatialLayerIndex] = {
            m: SpatialLayerIndex(bucket_size_nm=1000) for m in rules.routing_metals
        }
        self.via_indices: Dict[str, SpatialLayerIndex] = {
            v: SpatialLayerIndex(bucket_size_nm=1000) for v in rules.routing_vias
        }
        self._max_search_halo: Dict[str, int] = {}
        for m in rules.routing_metals:
            base_sp = rules.metal_spacing(m, config.min_spacing)
            prl_sp = rules.prl_rules_nm.get(m, (0, 0, 0))[2]
            eol_sp = rules.eol_rules_nm.get(m, (0, 0, 0))[2]
            self._max_search_halo[m] = max(base_sp, prl_sp, eol_sp) + 10

    def load_static_db(self, db: HierDB) -> None:
        """Populate static device/post-placement shapes with exact net ownership."""
        # First index all known pin shapes (device M1 pins, IO M6 stripes, Guard Ring M1 strips)
        claimed_boxes_by_gds: Dict[int, List[Box]] = {}
        for pin in db.pins.values():
            for sh in pin.shapes:
                if sh.layer_name in self.metal_indices:
                    self.metal_indices[sh.layer_name].insert(pin.net_name, sh.box, is_static=True)
                    claimed_boxes_by_gds.setdefault(sh.gds_layer, []).append(sh.box)

        # Index any remaining unclaimed static metal polygons as "__OBS__" obstacles
        for poly in db.base_polygons + db.post_place_polygons:
            lname = db.rules.gds_to_layer.get(poly.layer)
            if lname not in self.metal_indices:
                continue
            pbox = Box(*poly.bbox)
            already = any(cb == pbox or cb.contains_box(pbox) for cb in claimed_boxes_by_gds.get(poly.layer, ()))
            if not already:
                self.metal_indices[lname].insert("__OBS__", pbox, is_static=True)

    def clear_net(self, net_name: str) -> None:
        for idx in self.metal_indices.values():
            idx.remove_net_routed(net_name)
        for idx in self.via_indices.values():
            idx.remove_net_routed(net_name)

    def commit_wire(self, net_name: str, layer_name: str, box: Box) -> int:
        return self.metal_indices[layer_name].insert(net_name, box, is_static=False)

    def commit_via(self, net_name: str, via_name: str, cut_box: Box, lower_metal: str, lower_pad: Box, upper_metal: str, upper_pad: Box) -> Tuple[int, int, int]:
        s_cut = self.via_indices[via_name].insert(net_name, cut_box, is_static=False)
        s_low = self.metal_indices[lower_metal].insert(net_name, lower_pad, is_static=False)
        s_up = self.metal_indices[upper_metal].insert(net_name, upper_pad, is_static=False)
        return (s_cut, s_low, s_up)

    def required_metal_spacing(
        self,
        layer_name: str,
        box_a: Box,
        box_b: Box,
        is_static_neighbor: bool = False,
    ) -> Tuple[str, int]:
        """Compute active spacing rule `(rule_type, required_nm)` between `box_a` and `box_b`."""
        if self.rules.rule_mode == "panda-compat" and is_static_neighbor:
            # Native PANDA checks PDK spacing_rules against static device pins and global min_spacing between routed wires
            base_sp = self.rules.spacing_nm.get(layer_name, {}).get(layer_name, 90)
        else:
            base_sp = self.rules.metal_spacing(layer_name, self.config.min_spacing)
        req_sp = base_sp
        rtype = "min_spacing"

        if self.rules.rule_mode == "pdk-accurate":
            # 1. Parallel-Run-Length (wide wire) spacing
            if layer_name in self.rules.prl_rules_nm:
                wide_w, prl_thresh, wide_sp = self.rules.prl_rules_nm[layer_name]
                wa = min(box_a.width, box_a.height)
                wb = min(box_b.width, box_b.height)
                if max(wa, wb) >= wide_w and box_a.parallel_run_length(box_b) > prl_thresh:
                    if wide_sp > req_sp:
                        req_sp = wide_sp
                        rtype = "prl_spacing"

            # 2. End-of-Line (EOL) head-on spacing
            if layer_name in self.rules.eol_rules_nm:
                eol_w, _eol_within, eol_sp = self.rules.eol_rules_nm[layer_name]
                dx, dy = box_a.gap_xy(box_b)
                prl = box_a.parallel_run_length(box_b)
                if prl > 0:
                    # Separated vertically (dy > 0, dx == 0): check if either has narrow horizontal width (vertical wire end)
                    if dy > 0 and dx == 0:
                        a_is_eol = box_a.width <= eol_w and box_a.height > box_a.width
                        b_is_eol = box_b.width <= eol_w and box_b.height > box_b.width
                        if (a_is_eol or b_is_eol) and eol_sp > req_sp:
                            req_sp = eol_sp
                            rtype = "eol_spacing"
                    # Separated horizontally (dx > 0, dy == 0): check if either has narrow vertical height (horizontal wire end)
                    elif dx > 0 and dy == 0:
                        a_is_eol = box_a.height <= eol_w and box_a.width > box_a.height
                        b_is_eol = box_b.height <= eol_w and box_b.width > box_b.height
                        if (a_is_eol or b_is_eol) and eol_sp > req_sp:
                            req_sp = eol_sp
                            rtype = "eol_spacing"

        return (rtype, req_sp)

    def check_metal_box(
        self,
        net_name: str,
        layer_name: str,
        box: Box,
        allow_soft_routed_conflicts: bool = False,
    ) -> Tuple[bool, Set[str], List[DrcViolation]]:
        """Check whether placing `box` on `layer_name` for `net_name` is DRC-legal.

        Returns `(hard_legal, conflicting_routed_nets, violations)`.
        Static obstacles / pins of other nets are ALWAYS hard-illegal (`hard_legal=False`).
        If `allow_soft_routed_conflicts=True`, conflicts against non-static routed shapes of other
        nets are returned in `conflicting_routed_nets` while `hard_legal` stays `True`.
        """
        idx = self.metal_indices.get(layer_name)
        if idx is None:
            return (True, set(), [])

        halo = self._max_search_halo.get(layer_name, 1600)
        candidates = idx.query(box.expanded(halo))
        routed_conflicts: Set[str] = set()
        violations: List[DrcViolation] = []
        hard_ok = True

        for cand in candidates:
            if cand.net_name == net_name:
                continue
            if box.intersects(cand.box, proper=False):
                violations.append(
                    DrcViolation("short", layer_name, net_name, cand.net_name, box, cand.box, 0.0, 1.0)
                )
                if cand.is_static or not allow_soft_routed_conflicts:
                    hard_ok = False
                else:
                    routed_conflicts.add(cand.net_name)
                continue

            rtype, req_sp = self.required_metal_spacing(
                layer_name, box, cand.box, is_static_neighbor=cand.is_static
            )
            dist = box.euclidean_distance(cand.box)
            if dist < float(req_sp) - 1e-6:
                violations.append(
                    DrcViolation(rtype, layer_name, net_name, cand.net_name, box, cand.box, dist, float(req_sp))
                )
                if cand.is_static or not allow_soft_routed_conflicts:
                    hard_ok = False
                else:
                    routed_conflicts.add(cand.net_name)

        return (hard_ok, routed_conflicts, violations)

    def check_via_cut(
        self,
        net_name: str,
        via_rule: ViaRule,
        cut_box: Box,
        allow_soft_routed_conflicts: bool = False,
    ) -> Tuple[bool, Set[str], List[DrcViolation]]:
        """Check via cut spacing on `via_rule.name`."""
        idx = self.via_indices.get(via_rule.name)
        if idx is None:
            return (True, set(), [])

        req_sp = via_rule.cut_spacing
        candidates = idx.query(cut_box.expanded(req_sp + 10))
        routed_conflicts: Set[str] = set()
        violations: List[DrcViolation] = []
        hard_ok = True

        for cand in candidates:
            if cand.net_name == net_name:
                # Exact duplicate via at identical box is coalesced (allowed); partial/close same-net cut is blocked
                if cand.box == cut_box:
                    continue
                dist = cut_box.euclidean_distance(cand.box)
                if dist < float(req_sp) - 1e-6:
                    hard_ok = False
                    violations.append(
                        DrcViolation("via_spacing", via_rule.name, net_name, cand.net_name, cut_box, cand.box, dist, float(req_sp))
                    )
                continue

            dist = cut_box.euclidean_distance(cand.box)
            if dist < float(req_sp) - 1e-6:
                violations.append(
                    DrcViolation("via_spacing", via_rule.name, net_name, cand.net_name, cut_box, cand.box, dist, float(req_sp))
                )
                if cand.is_static or not allow_soft_routed_conflicts:
                    hard_ok = False
                else:
                    routed_conflicts.add(cand.net_name)

        return (hard_ok, routed_conflicts, violations)

    def metal_containment_score(self, net_name: str, layer_name: str, pad_box: Box) -> int:
        """Return overlap area between `pad_box` and existing same-net metal on `layer_name`."""
        idx = self.metal_indices.get(layer_name)
        if idx is None:
            return 0
        score = 0
        for cand in idx.query(pad_box):
            if cand.net_name == net_name:
                ox = max(0, min(pad_box.xmax, cand.box.xmax) - max(pad_box.xmin, cand.box.xmin))
                oy = max(0, min(pad_box.ymax, cand.box.ymax) - max(pad_box.ymin, cand.box.ymin))
                score += ox * oy
        return score
