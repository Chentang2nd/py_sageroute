"""Multi-constraint 3D A* detailed router with Self-Guided Symmetry (SAGERoute Alg. 2)
and negotiated-congestion rip-up & reroute."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .db import Box, DesignRules, HierDB, Net, Pin, RoutedVia, RoutedWire, RouterConfig
from .drc import DrcEngine
from .ds_helpers import make_segment_box
from .grid_graph import Grid3D, TargetComponent, build_grid_3d, extract_pin_target_components
from .steiner import SteinerTree, build_current_weighted_steiner_tree
from .symmetry import SymmetricNetSpec, SymmetryAxis, SymmetryPlan, build_symmetry_plan
from .via_selector import coalesce_wires, deduplicate_vias, select_best_via
from .wire_sizing import WireSizingResult, solve_lp_wire_sizing

# Direction codes for exact planar bend detection
DIR_NONE = 0
DIR_POS_X = 1
DIR_NEG_X = 2
DIR_POS_Y = 3
DIR_NEG_Y = 4
DIR_UP_Z = 5
DIR_DOWN_Z = 6


def _is_planar_bend(prev_dir: int, new_dir: int) -> bool:
    if prev_dir in (DIR_POS_X, DIR_NEG_X) and new_dir in (DIR_POS_Y, DIR_NEG_Y):
        return True
    if prev_dir in (DIR_POS_Y, DIR_NEG_Y) and new_dir in (DIR_POS_X, DIR_NEG_X):
        return True
    return False


@dataclass
class NetRouteRecord:
    """Per-net routing outcome and metrics."""

    net_name: str
    routed: bool
    num_logical_pins: int
    num_target_components: int
    connected_components: int
    wire_count: int = 0
    via_count: int = 0
    wirelength_nm: int = 0
    sized_width_nm: int = 0
    symmetric_partner: Optional[str] = None
    symmetry_ratio: float = 0.0
    failure_reason: Optional[str] = None


@dataclass
class RoutingRunSummary:
    """Complete summary of a full-circuit routing run."""

    rule_mode: str
    iterations_used: int
    multi_pin_nets_total: int
    multi_pin_nets_routed: int
    single_pin_ports_labeled: int
    total_wires: int
    total_vias: int
    total_wirelength_nm: int
    net_records: Dict[str, NetRouteRecord] = field(default_factory=dict)


class DetailedRouter:
    """SAGERoute 1.0/2.0 3D detailed router over `HierDB`."""

    def __init__(
        self,
        db: HierDB,
        *,
        pin_access_mode: str = "all_shapes",
        steiner_k: int = 2,
    ) -> None:
        self.db = db
        self.rules: DesignRules = db.rules
        self.config: RouterConfig = db.config
        self.pin_access_mode = pin_access_mode
        self.steiner_k = steiner_k

        self.sym_plan: SymmetryPlan = build_symmetry_plan(db)
        self.grid: Grid3D = build_grid_3d(db, axis=self.sym_plan.axis)
        self.drc = DrcEngine(self.rules, self.config)
        self.drc.load_static_db(db)

        # Negotiated congestion history map on 3D grid nodes `(ix, iy, iz)`
        self.history_map: Dict[Tuple[int, int, int], float] = {}
        self.steiner_trees: Dict[str, SteinerTree] = {}
        self.wire_sizing: Dict[str, WireSizingResult] = {}

    def _layer_wire_width(self, net_name: str, iz: int, base_width_nm: int) -> int:
        lname = self.grid.layers[iz]
        min_w = self.rules.min_width_nm.get(lname, 100)
        if self.rules.rule_mode == "panda-compat":
            return max(base_width_nm, self.config.wire_width)
        # In pdk-accurate mode, M1 local pin-escape tracks stay compact (90 nm) so 175-nm MOSFET fingers never short
        if lname == "M1":
            return min_w
        return max(min_w, base_width_nm)

    def _is_in_sensitive_keepout(self, x0: int, y0: int, x1: int, y1: int, iz: int) -> bool:
        if not self.db.sensitive_boxes:
            return False
        # Sensitive keepout restricts lower/mid signal routing over active differential pairs (M2/M3)
        lname = self.grid.layers[iz]
        if lname not in ("M2", "M3"):
            return False
        seg = Box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        return any(sb.intersects(seg, proper=True) for sb in self.db.sensitive_boxes)

    def _heuristic(
        self,
        ix: int,
        iy: int,
        iz: int,
        target_bboxes: Sequence[Tuple[int, int, int, int, int]],
    ) -> float:
        """Admissible 3D Manhattan + minimum via heuristic to nearest target bounding box."""
        x = self.grid.xs[ix]
        y = self.grid.ys[iy]
        best = float("inf")
        ch = min(self.config.cost_h, self.config.cost_v)
        cvia = self.config.cost_via * 0.8
        for tx0, ty0, tx1, ty1, tiz in target_bboxes:
            dx = 0 if tx0 <= x <= tx1 else min(abs(x - tx0), abs(x - tx1))
            dy = 0 if ty0 <= y <= ty1 else min(abs(y - ty0), abs(y - ty1))
            dz = abs(iz - tiz)
            val = ch * (dx + dy) + cvia * dz
            if val < best:
                best = val
        return best if best < float("inf") else 0.0

    def _target_node_bboxes(
        self, target_nodes: Set[Tuple[int, int, int]]
    ) -> List[Tuple[int, int, int, int, int]]:
        by_z: Dict[int, List[Tuple[int, int]]] = {}
        for ix, iy, iz in target_nodes:
            by_z.setdefault(iz, []).append((self.grid.xs[ix], self.grid.ys[iy]))
        out: List[Tuple[int, int, int, int, int]] = []
        for iz, pts in by_z.items():
            # Partition into up to 8 representative anchors + overall z-bbox for fast tight heuristic
            step = max(1, len(pts) // 8)
            for px, py in pts[::step]:
                out.append((px, py, px, py, iz))
        return out

    def _reconstruct_moves(
        self,
        end_state: Tuple[int, int, int, int],
        came_from: Dict[Tuple[int, int, int, int], Tuple[int, int, int, int]],
    ) -> List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
        moves: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
        cur = end_state
        while cur in came_from:
            prev = came_from[cur]
            u = (prev[0], prev[1], prev[2])
            v = (cur[0], cur[1], cur[2])
            if u != v:
                moves.append((u, v))
            cur = prev
        moves.reverse()
        return moves

    def _search_two_subset_astar(
        self,
        *,
        net_name: str,
        source_nodes: Set[Tuple[int, int, int]],
        target_nodes: Set[Tuple[int, int, int]],
        base_width_nm: int,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
        mirror_net_name: Optional[str] = None,
        mirror_axis: Optional[SymmetryAxis] = None,
        max_expansions: int = 180000,
    ) -> Tuple[Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]], Set[str], Optional[str]]:
        """Run 3D direction-aware A* from `source_nodes` to `target_nodes`.

        When `mirror_net_name` and `mirror_axis` are supplied (SAGERoute Alg. 2),
        simultaneously verifies mirror DRC legality for `mirror_net_name` AND checks
        mutual self-spacing between `net_name` and `mirror_net_name` across `mirror_axis`.
        """
        if not source_nodes or not target_nodes:
            return (None, set(), "empty_terminals")

        overlap = source_nodes & target_nodes
        if overlap:
            return ([], set(), None)

        target_bboxes = self._target_node_bboxes(target_nodes)
        pq: List[Tuple[float, float, int, int, int, int]] = []
        g_best: Dict[Tuple[int, int, int, int], float] = {}
        came_from: Dict[Tuple[int, int, int, int], Tuple[int, int, int, int]] = {}
        edge_conflicts_cache: Dict[Tuple[int, int, int, int, int, int], Tuple[bool, Set[str], float]] = {}

        for six, siy, siz in source_nodes:
            st = (six, siy, siz, DIR_NONE)
            h0 = self._heuristic(six, siy, siz, target_bboxes)
            if h0 <= self.config.cost_max:
                g_best[st] = 0.0
                heapq.heappush(pq, (h0, 0.0, six, siy, siz, DIR_NONE))

        max_exceeded_cost: Optional[float] = None
        expansions = 0

        nx, ny, nz = self.grid.nx, self.grid.ny, self.grid.nz
        xs, ys, layers = self.grid.xs, self.grid.ys, self.grid.layers

        while pq and expansions < max_expansions:
            f_cur, g_cur, ix, iy, iz, prev_dir = heapq.heappop(pq)
            st = (ix, iy, iz, prev_dir)
            if g_cur > g_best.get(st, float("inf")) + 1e-6:
                continue

            if (ix, iy, iz) in target_nodes:
                moves = self._reconstruct_moves(st, came_from)
                all_conf: Set[str] = set()
                for (ux, uy, uz), (vx, vy, vz) in moves:
                    ek = (ux, uy, uz, vx, vy, vz)
                    if ek in edge_conflicts_cache:
                        all_conf |= edge_conflicts_cache[ek][1]
                return (moves, all_conf, None)

            expansions += 1
            x0, y0 = xs[ix], ys[iy]
            lname = layers[iz]
            w_nm = self._layer_wire_width(net_name, iz, base_width_nm)
            pref = self.grid.preferred_dir.get(iz, "H")

            # Candidate 6-neighborhood transitions
            neighbors: List[Tuple[int, int, int, int]] = []
            if ix + 1 < nx:
                neighbors.append((ix + 1, iy, iz, DIR_POS_X))
            if ix - 1 >= 0:
                neighbors.append((ix - 1, iy, iz, DIR_NEG_X))
            if iy + 1 < ny:
                neighbors.append((ix, iy + 1, iz, DIR_POS_Y))
            if iy - 1 >= 0:
                neighbors.append((ix, iy - 1, iz, DIR_NEG_Y))
            if iz + 1 < nz:
                neighbors.append((ix, iy, iz + 1, DIR_UP_Z))
            if iz - 1 >= 0:
                neighbors.append((ix, iy, iz - 1, DIR_DOWN_Z))

            for nix, niy, niz, ndir in neighbors:
                ek = (ix, iy, iz, nix, niy, niz)
                cached = edge_conflicts_cache.get(ek)
                if cached is None:
                    if niz == iz:
                        # Planar metal segment
                        x1, y1 = xs[nix], ys[niy]
                        if self._is_in_sensitive_keepout(x0, y0, x1, y1, iz):
                            edge_conflicts_cache[ek] = (False, set(), 0.0)
                            continue
                        seg_box = make_segment_box(x0, y0, x1, y1, w_nm)
                        ok_a, conf_a, _ = self.drc.check_metal_box(
                            net_name, lname, seg_box, allow_soft_routed_conflicts=allow_soft_conflicts
                        )
                        if not ok_a:
                            edge_conflicts_cache[ek] = (False, set(), 0.0)
                            continue

                        conf_total = set(conf_a)
                        if mirror_net_name is not None and mirror_axis is not None:
                            seg_b = mirror_axis.reflect_box(seg_box)
                            # Mutual spacing check if net_a != mirror_net_name
                            if mirror_net_name != net_name:
                                _, req_sp = self.drc.required_metal_spacing(lname, seg_box, seg_b)
                                if seg_box.intersects(seg_b, proper=False) or seg_box.euclidean_distance(seg_b) < float(req_sp) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0)
                                    continue
                            ok_b, conf_b, _ = self.drc.check_metal_box(
                                mirror_net_name, lname, seg_b, allow_soft_routed_conflicts=allow_soft_conflicts
                            )
                            if not ok_b:
                                edge_conflicts_cache[ek] = (False, set(), 0.0)
                                continue
                            conf_total |= conf_b

                        dist = abs(x1 - x0) + abs(y1 - y0)
                        dir_cost = self.config.cost_h if ndir in (DIR_POS_X, DIR_NEG_X) else self.config.cost_v
                        # Discourage long routing on M1 so M1 stays clean for pin access; mild non-preferred penalty
                        layer_mult = 1.0
                        if self.rules.rule_mode == "pdk-accurate":
                            if lname == "M1":
                                layer_mult = 3.5
                            elif (pref == "H" and ndir in (DIR_POS_Y, DIR_NEG_Y)) or (
                                pref == "V" and ndir in (DIR_POS_X, DIR_NEG_X)
                            ):
                                layer_mult = 1.15
                        step_cost = dir_cost * dist * layer_mult
                    else:
                        # Via transition between iz and niz
                        low_z = min(iz, niz)
                        via_name = f"VIA{low_z + 1}"
                        if via_name not in self.rules.via_rules:
                            edge_conflicts_cache[ek] = (False, set(), 0.0)
                            continue
                        via_a, conf_a = select_best_via(
                            net_name=net_name,
                            via_name=via_name,
                            cx=x0,
                            cy=y0,
                            rules=self.rules,
                            drc=self.drc,
                            allow_soft_routed_conflicts=allow_soft_conflicts,
                        )
                        if via_a is None:
                            edge_conflicts_cache[ek] = (False, set(), 0.0)
                            continue

                        conf_total = set(conf_a)
                        if mirror_net_name is not None and mirror_axis is not None:
                            mx, my = mirror_axis.reflect_point(x0, y0)
                            via_b, conf_b = select_best_via(
                                net_name=mirror_net_name,
                                via_name=via_name,
                                cx=mx,
                                cy=my,
                                rules=self.rules,
                                drc=self.drc,
                                allow_soft_routed_conflicts=allow_soft_conflicts,
                            )
                            if via_b is None:
                                edge_conflicts_cache[ek] = (False, set(), 0.0)
                                continue
                            if mirror_net_name != net_name:
                                vrule = self.rules.via_rules[via_name]
                                if via_a.cut_box.euclidean_distance(via_b.cut_box) < float(vrule.cut_spacing) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0)
                                    continue
                                _, sp_low = self.drc.required_metal_spacing(via_a.lower_metal, via_a.lower_pad, via_b.lower_pad)
                                if via_a.lower_pad.euclidean_distance(via_b.lower_pad) < float(sp_low) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0)
                                    continue
                                _, sp_up = self.drc.required_metal_spacing(via_a.upper_metal, via_a.upper_pad, via_b.upper_pad)
                                if via_a.upper_pad.euclidean_distance(via_b.upper_pad) < float(sp_up) - 1e-6:
                                    edge_conflicts_cache[ek] = (False, set(), 0.0)
                                    continue
                            conf_total |= conf_b

                        step_cost = self.config.cost_via

                    hist_pen = self.history_map.get((nix, niy, niz), 0.0) * self.config.history_cost
                    soft_pen = (
                        len(conf_total) * (self.config.cost_obs + present_penalty_factor * self.config.history_cost)
                        if conf_total
                        else 0.0
                    )
                    cached = (True, conf_total, step_cost + hist_pen + soft_pen)
                    edge_conflicts_cache[ek] = cached

                legal, _conf_set, base_edge_cost = cached
                if not legal:
                    continue

                bend_pen = self.config.cost_bend if _is_planar_bend(prev_dir, ndir) else 0.0
                ng = g_cur + base_edge_cost + bend_pen
                nh = self._heuristic(nix, niy, niz, target_bboxes)
                nf = ng + nh
                if nf > self.config.cost_max:
                    if max_exceeded_cost is None or nf < max_exceeded_cost:
                        max_exceeded_cost = nf
                    continue

                nst = (nix, niy, niz, ndir)
                if ng + 1e-6 < g_best.get(nst, float("inf")):
                    g_best[nst] = ng
                    came_from[nst] = st
                    heapq.heappush(pq, (nf, ng, nix, niy, niz, ndir))

        if max_exceeded_cost is not None:
            return (None, set(), f"Cost Too much!!! {int(round(max_exceeded_cost))}")
        return (None, set(), "no_drc_legal_path")

    def _materialize_and_commit_moves(
        self,
        net_name: str,
        moves: Sequence[Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
        base_width_nm: int,
        allow_soft_conflicts: bool = False,
    ) -> Tuple[List[RoutedWire], List[RoutedVia], Set[Tuple[int, int, int]]]:
        """Convert grid moves into physical `RoutedWire` and `RoutedVia` primitives and commit to DRC."""
        wires: List[RoutedWire] = []
        vias: List[RoutedVia] = []
        tree_nodes: Set[Tuple[int, int, int]] = set()

        for (ux, uy, uz), (vx, vy, vz) in moves:
            tree_nodes.add((ux, uy, uz))
            tree_nodes.add((vx, vy, vz))
            x0, y0 = self.grid.xs[ux], self.grid.ys[uy]
            x1, y1 = self.grid.xs[vx], self.grid.ys[vy]
            if uz == vz:
                lname = self.grid.layers[uz]
                glayer = self.rules.layer_map[lname]
                w_nm = self._layer_wire_width(net_name, uz, base_width_nm)
                sbox = make_segment_box(x0, y0, x1, y1, w_nm)
                rw = RoutedWire(
                    net_name=net_name,
                    layer_name=lname,
                    gds_layer=glayer,
                    datatype=0,
                    box=sbox,
                )
                wires.append(rw)
                self.drc.commit_wire(net_name, lname, sbox)
            else:
                low_z = min(uz, vz)
                via_name = f"VIA{low_z + 1}"
                rvia, _ = select_best_via(
                    net_name=net_name,
                    via_name=via_name,
                    cx=x0,
                    cy=y0,
                    rules=self.rules,
                    drc=self.drc,
                    allow_soft_routed_conflicts=allow_soft_conflicts,
                )
                if rvia is not None:
                    vias.append(rvia)
                    self.drc.commit_via(
                        net_name,
                        via_name,
                        rvia.cut_box,
                        rvia.lower_metal,
                        rvia.lower_pad,
                        rvia.upper_metal,
                        rvia.upper_pad,
                    )
        return (wires, vias, tree_nodes)

    def _prepare_net_sizing(self, net: Net) -> int:
        pins = self.db.net_pins(net.name)
        stree = build_current_weighted_steiner_tree(
            net.name, pins, rules=self.rules, k=self.steiner_k
        )
        self.steiner_trees[net.name] = stree
        ws = solve_lp_wire_sizing(
            net,
            stree,
            self.rules,
            self.config,
            elec=self.db.elec,
            reference_layer="M2",
        )
        self.wire_sizing[net.name] = ws
        w_nm = ws.default_width_nm
        if net.name in self.db.widen_nets:
            w_nm = max(w_nm, self.config.power_wire_width)
        self.db.net_width_by_name[net.name] = w_nm
        return w_nm

    def _route_single_net(
        self,
        net_name: str,
        *,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        """Route all target components of a single net into one connected tree."""
        net = self.db.nets[net_name]
        pins = self.db.net_pins(net_name)
        base_w = self.db.net_width_by_name.get(net_name) or self._prepare_net_sizing(net)

        comps: List[TargetComponent] = []
        for p in pins:
            comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))

        if len(comps) <= 1:
            self.db.routed_wires[net_name] = []
            self.db.routed_vias[net_name] = []
            return (True, set(), None)

        # Sort components so tight interior device pins connect together first, then Guard Rings / IO Stripes
        def _comp_order_key(c: TargetComponent) -> Tuple[int, int, int]:
            p = self.db.pins[c.pin_idx]
            tier = 2 if p.is_io else (1 if p.is_guard_ring else 0)
            cx, cy = c.shapes[0].box.center
            return (tier, cx, cy)

        comps.sort(key=_comp_order_key)
        connected_nodes: Set[Tuple[int, int, int]] = set(comps[0].access_nodes)
        remaining = list(comps[1:])

        net_wires: List[RoutedWire] = list(self.db.routed_wires.get(net_name, []))
        net_vias: List[RoutedVia] = list(self.db.routed_vias.get(net_name, []))
        total_conflicts: Set[str] = set()
        fail_reason: Optional[str] = None
        connected_count = 1

        while remaining:
            # Pick remaining component closest in Manhattan distance to current connected_nodes
            sample_connected = list(connected_nodes)[:: max(1, len(connected_nodes) // 24)]
            best_idx = 0
            best_dist = 10**12
            for idx, cand in enumerate(remaining):
                if not cand.access_nodes:
                    continue
                sx, sy, _ = cand.access_nodes[0]
                cx0, cy0 = self.grid.xs[sx], self.grid.ys[sy]
                for tx, ty, _ in sample_connected:
                    d = abs(cx0 - self.grid.xs[tx]) + abs(cy0 - self.grid.ys[ty])
                    if d < best_dist:
                        best_dist = d
                        best_idx = idx

            nxt = remaining.pop(best_idx)
            moves, conf, err = self._search_two_subset_astar(
                net_name=net_name,
                source_nodes=set(nxt.access_nodes),
                target_nodes=connected_nodes,
                base_width_nm=base_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
            if moves is None:
                fail_reason = err or "unroutable_component"
                break

            w_new, v_new, t_nodes = self._materialize_and_commit_moves(
                net_name, moves, base_w, allow_soft_conflicts=allow_soft_conflicts
            )
            net_wires.extend(w_new)
            net_vias.extend(v_new)
            connected_nodes |= set(nxt.access_nodes) | t_nodes
            total_conflicts |= conf
            connected_count += 1
            for node_xyz in t_nodes:
                if conf:
                    self.history_map[node_xyz] = self.history_map.get(node_xyz, 0.0) + 1.0

        if connected_count != len(comps):
            # Never leave dangling partial wires/vias for an incomplete net
            self.drc.clear_net(net_name)
            self.db.routed_wires[net_name] = []
            self.db.routed_vias[net_name] = []
            return (False, total_conflicts, fail_reason)

        self.db.routed_wires[net_name] = coalesce_wires(net_wires)
        self.db.routed_vias[net_name] = deduplicate_vias(net_vias, self.rules)
        return (True, total_conflicts, None)

    def _route_symmetric_pair(
        self,
        spec: SymmetricNetSpec,
        *,
        allow_soft_conflicts: bool = False,
        present_penalty_factor: float = 1.5,
    ) -> Tuple[bool, Set[str], Optional[str]]:
        """Route a symmetric net pair `(net_a, net_b)` using SAGERoute Alg. 2 mirror lockstep A*."""
        axis = self.sym_plan.axis
        if axis is None or spec.is_self_symmetric:
            ok, conf, err = self._route_single_net(
                spec.net_a,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
            )
            return (ok, conf, err)

        na, nb = spec.net_a, spec.net_b
        w_a = self.db.net_width_by_name.get(na) or self._prepare_net_sizing(self.db.nets[na])
        w_b = self.db.net_width_by_name.get(nb) or self._prepare_net_sizing(self.db.nets[nb])
        shared_w = max(w_a, w_b)
        self.db.net_width_by_name[na] = shared_w
        self.db.net_width_by_name[nb] = shared_w

        # Build matched component pairs between net_a and net_b
        paired_comps: List[Tuple[TargetComponent, TargetComponent]] = []
        for pa_idx, pb_idx in spec.matched_pin_pairs:
            ca_list = extract_pin_target_components(
                self.db.pins[pa_idx], self.grid, pin_access_mode=self.pin_access_mode
            )
            cb_list = extract_pin_target_components(
                self.db.pins[pb_idx], self.grid, pin_access_mode=self.pin_access_mode
            )
            # Match each sub-finger of pa to its reflected sub-finger on pb
            used_b = set()
            for ca in ca_list:
                rx, ry = axis.reflect_point(*ca.shapes[0].box.center)
                best_j = None
                best_d = 10**9
                for j, cb in enumerate(cb_list):
                    if j in used_b:
                        continue
                    bx, by = cb.shapes[0].box.center
                    d = abs(rx - bx) + abs(ry - by)
                    if d < best_d:
                        best_d = d
                        best_j = j
                if best_j is not None:
                    used_b.add(best_j)
                    paired_comps.append((ca, cb_list[best_j]))

        if len(paired_comps) <= 1:
            ok_a, conf_a, err_a = self._route_single_net(
                na, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            ok_b, conf_b, err_b = self._route_single_net(
                nb, allow_soft_conflicts=allow_soft_conflicts, present_penalty_factor=present_penalty_factor
            )
            return (ok_a and ok_b, conf_a | conf_b, err_a or err_b)

        # Partition matched pairs by side of symmetry axis so same-side pairs connect in pure mirror lockstep
        # before any cross-coupled axis-crossing bridge is attempted.
        left_pairs: List[Tuple[TargetComponent, TargetComponent]] = []
        right_pairs: List[Tuple[TargetComponent, TargetComponent]] = []
        for ca, cb in paired_comps:
            cx, cy = ca.shapes[0].box.center
            if axis.mode in ("vertical_mirror", "central"):
                (left_pairs if cx <= axis.axis_x else right_pairs).append((ca, cb))
            else:
                (left_pairs if cy <= axis.axis_y else right_pairs).append((ca, cb))

        clusters_a: List[Set[Tuple[int, int, int]]] = []
        clusters_b: List[Set[Tuple[int, int, int]]] = []
        wires_a: List[RoutedWire] = []
        vias_a: List[RoutedVia] = []
        wires_b: List[RoutedWire] = []
        vias_b: List[RoutedVia] = []
        conflicts: Set[str] = set()

        for side_group in (left_pairs, right_pairs):
            if not side_group:
                continue
            cur_a: Set[Tuple[int, int, int]] = set(side_group[0][0].access_nodes)
            cur_b: Set[Tuple[int, int, int]] = set(side_group[0][1].access_nodes)
            for ca, cb in side_group[1:]:
                moves_a, conf_step, _err = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=set(ca.access_nodes),
                    target_nodes=cur_a,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                    mirror_net_name=nb,
                    mirror_axis=axis,
                )
                if moves_a is not None:
                    moves_b: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
                    mirror_valid = True
                    for u, v in moves_a:
                        mu = self.grid.reflect_node(*u)
                        mv = self.grid.reflect_node(*v)
                        if mu is None or mv is None:
                            mirror_valid = False
                            break
                        moves_b.append((mu, mv))
                    if mirror_valid:
                        wa, va, ta = self._materialize_and_commit_moves(
                            na, moves_a, shared_w, allow_soft_conflicts=allow_soft_conflicts
                        )
                        wb, vb, tb = self._materialize_and_commit_moves(
                            nb, moves_b, shared_w, allow_soft_conflicts=allow_soft_conflicts
                        )
                        wires_a.extend(wa)
                        vias_a.extend(va)
                        wires_b.extend(wb)
                        vias_b.extend(vb)
                        cur_a |= set(ca.access_nodes) | ta
                        cur_b |= set(cb.access_nodes) | tb
                        conflicts |= conf_step
                        continue

                # Self-guided fallback for this step only
                ma_ind, conf_ia, err_ia = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=set(ca.access_nodes),
                    target_nodes=cur_a,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                mb_ind, conf_ib, err_ib = self._search_two_subset_astar(
                    net_name=nb,
                    source_nodes=set(cb.access_nodes),
                    target_nodes=cur_b,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                if ma_ind is None or mb_ind is None:
                    self.drc.clear_net(na)
                    self.drc.clear_net(nb)
                    self.db.routed_wires[na] = []
                    self.db.routed_vias[na] = []
                    self.db.routed_wires[nb] = []
                    self.db.routed_vias[nb] = []
                    return (False, conflicts, err_ia or err_ib)
                wa, va, ta = self._materialize_and_commit_moves(
                    na, ma_ind, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wb, vb, tb = self._materialize_and_commit_moves(
                    nb, mb_ind, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires_a.extend(wa)
                vias_a.extend(va)
                wires_b.extend(wb)
                vias_b.extend(vb)
                cur_a |= set(ca.access_nodes) | ta
                cur_b |= set(cb.access_nodes) | tb
                conflicts |= conf_ia | conf_ib

            clusters_a.append(cur_a)
            clusters_b.append(cur_b)

        # Bridge left and right clusters if net spans across the symmetry axis (cross-coupled differential latch)
        connected_a = set(clusters_a[0])
        connected_b = set(clusters_b[0])
        if len(clusters_a) == 2:
            # First try mirror lockstep if paths detour without colliding at axis, else dual-layer crossing
            moves_cross_a, conf_ca, _ = self._search_two_subset_astar(
                net_name=na,
                source_nodes=clusters_a[1],
                target_nodes=connected_a,
                base_width_nm=shared_w,
                allow_soft_conflicts=allow_soft_conflicts,
                present_penalty_factor=present_penalty_factor,
                mirror_net_name=nb,
                mirror_axis=axis,
            )
            used_lockstep_cross = False
            if moves_cross_a is not None:
                moves_cross_b = []
                valid_cb = True
                for u, v in moves_cross_a:
                    mu = self.grid.reflect_node(*u)
                    mv = self.grid.reflect_node(*v)
                    if mu is None or mv is None:
                        valid_cb = False
                        break
                    moves_cross_b.append((mu, mv))
                if valid_cb:
                    wa, va, ta = self._materialize_and_commit_moves(
                        na, moves_cross_a, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wb, vb, tb = self._materialize_and_commit_moves(
                        nb, moves_cross_b, shared_w, allow_soft_conflicts=allow_soft_conflicts
                    )
                    wires_a.extend(wa)
                    vias_a.extend(va)
                    wires_b.extend(wb)
                    vias_b.extend(vb)
                    connected_a |= clusters_a[1] | ta
                    connected_b |= clusters_b[1] | tb
                    conflicts |= conf_ca
                    used_lockstep_cross = True

            if not used_lockstep_cross:
                ma_c, conf_ia, err_ia = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=clusters_a[1],
                    target_nodes=connected_a,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                if ma_c is None:
                    self.drc.clear_net(na)
                    self.drc.clear_net(nb)
                    return (False, conflicts, err_ia)
                wa, va, ta = self._materialize_and_commit_moves(
                    na, ma_c, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires_a.extend(wa)
                vias_a.extend(va)
                connected_a |= clusters_a[1] | ta
                conflicts |= conf_ia

                mb_c, conf_ib, err_ib = self._search_two_subset_astar(
                    net_name=nb,
                    source_nodes=clusters_b[1],
                    target_nodes=connected_b,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                if mb_c is None:
                    self.drc.clear_net(na)
                    self.drc.clear_net(nb)
                    return (False, conflicts, err_ib)
                wb, vb, tb = self._materialize_and_commit_moves(
                    nb, mb_c, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires_b.extend(wb)
                vias_b.extend(vb)
                connected_b |= clusters_b[1] | tb
                conflicts |= conf_ib

        # Route any unmatched asymmetric pins (partial symmetry) into the symmetric trunk
        for extra_pin_idx in spec.unmatched_pins_a:
            for comp in extract_pin_target_components(
                self.db.pins[extra_pin_idx], self.grid, pin_access_mode=self.pin_access_mode
            ):
                moves_u, conf_u, err_u = self._search_two_subset_astar(
                    net_name=na,
                    source_nodes=set(comp.access_nodes),
                    target_nodes=connected_a,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                if moves_u is None:
                    self.drc.clear_net(na)
                    self.drc.clear_net(nb)
                    self.db.routed_wires[na] = []
                    self.db.routed_vias[na] = []
                    self.db.routed_wires[nb] = []
                    self.db.routed_vias[nb] = []
                    return (False, conflicts, err_u)
                wa, va, ta = self._materialize_and_commit_moves(
                    na, moves_u, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires_a.extend(wa)
                vias_a.extend(va)
                connected_a |= set(comp.access_nodes) | ta
                conflicts |= conf_u

        for extra_pin_idx in spec.unmatched_pins_b:
            for comp in extract_pin_target_components(
                self.db.pins[extra_pin_idx], self.grid, pin_access_mode=self.pin_access_mode
            ):
                moves_u, conf_u, err_u = self._search_two_subset_astar(
                    net_name=nb,
                    source_nodes=set(comp.access_nodes),
                    target_nodes=connected_b,
                    base_width_nm=shared_w,
                    allow_soft_conflicts=allow_soft_conflicts,
                    present_penalty_factor=present_penalty_factor,
                )
                if moves_u is None:
                    self.drc.clear_net(na)
                    self.drc.clear_net(nb)
                    self.db.routed_wires[na] = []
                    self.db.routed_vias[na] = []
                    self.db.routed_wires[nb] = []
                    self.db.routed_vias[nb] = []
                    return (False, conflicts, err_u)
                wb, vb, tb = self._materialize_and_commit_moves(
                    nb, moves_u, shared_w, allow_soft_conflicts=allow_soft_conflicts
                )
                wires_b.extend(wb)
                vias_b.extend(vb)
                connected_b |= set(comp.access_nodes) | tb
                conflicts |= conf_u

        self.db.routed_wires[na] = coalesce_wires(wires_a)
        self.db.routed_vias[na] = deduplicate_vias(vias_a, self.rules)
        self.db.routed_wires[nb] = coalesce_wires(wires_b)
        self.db.routed_vias[nb] = deduplicate_vias(vias_b, self.rules)
        return (True, conflicts, None)

    def _compute_symmetry_ratio(self, net_a: str, net_b: str) -> float:
        axis = self.sym_plan.axis
        if axis is None:
            return 0.0
        wa = self.db.routed_wires.get(net_a, [])
        wb = self.db.routed_wires.get(net_b, [])
        if not wa and not wb:
            return 1.0
        if not wa or not wb:
            return 0.0
        set_b = {(w.layer_name, w.box) for w in wb}
        matched_len = 0
        total_len = 0
        for w in wa:
            seg_len = max(w.box.width, w.box.height)
            total_len += seg_len
            rb = axis.reflect_box(w.box)
            if (w.layer_name, rb) in set_b:
                matched_len += seg_len
        return float(matched_len) / float(max(1, total_len))

    def _generate_lvs_labels(self) -> None:
        """Emit GDSII TEXT labels for `lvs_pins` (ports + IO stripes) matching PANDA convention."""
        from .gds_io import GdsText

        labels: List[GdsText] = []
        target_names = self.config.lvs_pins if self.config.lvs_pins else [
            n.name for n in self.db.nets.values() if n.is_external_port
        ]
        for raw_port in target_names:
            net_name = self.db.resolve_net_name(raw_port)
            if net_name not in self.db.nets:
                continue
            pins = self.db.net_pins(net_name)
            # Prefer IO stripe if present, else first device pin shape, else first routed wire
            chosen_pos: Optional[Tuple[int, int]] = None
            chosen_metal_gds: int = self.rules.layer_map.get("M1", 31)

            io_pins = [p for p in pins if p.is_io and p.shapes]
            if io_pins:
                sh = io_pins[0].shapes[0]
                chosen_pos = sh.box.center
                chosen_metal_gds = sh.gds_layer
            elif pins and pins[0].shapes:
                sh = pins[0].shapes[0]
                chosen_pos = sh.box.center
                chosen_metal_gds = sh.gds_layer
            elif self.db.routed_wires.get(net_name):
                rw = self.db.routed_wires[net_name][0]
                chosen_pos = rw.box.center
                chosen_metal_gds = rw.gds_layer

            if chosen_pos is not None:
                tlayer = self.rules.text_layer_for_metal(chosen_metal_gds)
                labels.append(
                    GdsText(
                        layer=tlayer,
                        texttype=0,
                        position=chosen_pos,
                        string=raw_port,
                    )
                )
        self.db.lvs_labels = labels

    def route_all(self) -> RoutingRunSummary:
        """Execute Phase 1 (Steiner + LP Wire Sizing + Symmetry) and Phase 2 (3D A* + Rip-Up & Reroute)."""
        multi_pin_nets: List[str] = []
        single_pin_ports: List[str] = []

        for net_name, net in self.db.nets.items():
            self._prepare_net_sizing(net)
            comps: List[TargetComponent] = []
            for p in self.db.net_pins(net_name):
                comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))
            if len(comps) >= 2:
                multi_pin_nets.append(net_name)
            elif net.is_external_port or net_name in self.config.lvs_pins:
                single_pin_ports.append(net_name)

        # Build ordered routing units:
        # 1. Symmetric signal pairs (small bounding span first)
        # 2. Remaining signal nets (small bounding span first)
        # 3. Power/Ground IO nets (`VDD`, `VSS`)
        units: List[Tuple[int, str, Optional[SymmetricNetSpec]]] = []
        handled = set()
        for spec in self.sym_plan.net_specs:
            if not spec.is_self_symmetric and spec.net_a in multi_pin_nets and spec.net_b in multi_pin_nets:
                if spec.net_a not in handled and spec.net_b not in handled:
                    handled.add(spec.net_a)
                    handled.add(spec.net_b)
                    units.append((0, spec.net_a, spec))

        for nname in multi_pin_nets:
            if nname in handled:
                continue
            handled.add(nname)
            if self.rules.rule_mode == "panda-compat":
                # Match native PANDA's exact net ordering (power/ground IO nets first, then clk/signals)
                tier = -1 if self.db.nets[nname].is_io else 1
            else:
                tier = 2 if self.db.nets[nname].is_io else 1
            units.append((tier, nname, None))

        units.sort(
            key=lambda item: (
                item[0],
                self.steiner_trees[item[1]].total_wl_nm if item[1] in self.steiner_trees else 0,
                item[1],
            )
        )

        max_iters = max(1, self.config.max_iterations)
        net_status: Dict[str, Tuple[bool, Optional[str]]] = {}

        # Iteration 1: Clean hard-DRC pass
        failed_or_conflicted: Set[str] = set()
        for _tier, nname, spec in units:
            if spec is not None:
                ok, _conf, err = self._route_symmetric_pair(spec, allow_soft_conflicts=False)
                net_status[spec.net_a] = (ok, err)
                net_status[spec.net_b] = (ok, err)
                if not ok:
                    failed_or_conflicted.add(spec.net_a)
                    failed_or_conflicted.add(spec.net_b)
            else:
                ok, _conf, err = self._route_single_net(nname, allow_soft_conflicts=False)
                net_status[nname] = (ok, err)
                if not ok:
                    failed_or_conflicted.add(nname)

        iterations_used = 1

        # Negotiated-congestion rip-up & reroute loop (when max_iterations > 1 and needed)
        for it in range(2, max_iters + 1):
            if not failed_or_conflicted:
                break
            iterations_used = it
            present_factor = 1.0 + 0.8 * (it - 1)
            next_failed: Set[str] = set()

            # Step A: Route currently failed nets with negotiated soft conflicts enabled to discover blockers
            blockers_to_rip: Set[str] = set()
            for nname in sorted(failed_or_conflicted):
                self.drc.clear_net(nname)
                self.db.routed_wires[nname] = []
                self.db.routed_vias[nname] = []
                ok_soft, conf_nets, err_soft = self._route_single_net(
                    nname,
                    allow_soft_conflicts=True,
                    present_penalty_factor=present_factor,
                )
                if ok_soft and conf_nets:
                    blockers_to_rip |= conf_nets
                    # Immediately clear soft-conflicted wires of nname, rip blockers, reroute nname cleanly first!
                    self.drc.clear_net(nname)
                    self.db.routed_wires[nname] = []
                    self.db.routed_vias[nname] = []
                    for blk in conf_nets:
                        self.drc.clear_net(blk)
                        self.db.routed_wires[blk] = []
                        self.db.routed_vias[blk] = []

                    ok_clean, _, err_clean = self._route_single_net(nname, allow_soft_conflicts=False)
                    net_status[nname] = (ok_clean, err_clean)
                    if not ok_clean:
                        next_failed.add(nname)

                    for blk in sorted(conf_nets):
                        ok_blk, _, err_blk = self._route_single_net(blk, allow_soft_conflicts=False)
                        net_status[blk] = (ok_blk, err_blk)
                        if not ok_blk:
                            next_failed.add(blk)
                else:
                    # Clean up if soft route still couldn't connect or had 0 conflicts
                    if not ok_soft:
                        self.drc.clear_net(nname)
                        self.db.routed_wires[nname] = []
                        self.db.routed_vias[nname] = []
                        next_failed.add(nname)
                    net_status[nname] = (ok_soft, err_soft)

            failed_or_conflicted = next_failed

        self._generate_lvs_labels()

        # Assemble run summary
        records: Dict[str, NetRouteRecord] = {}
        total_wires = 0
        total_vias = 0
        total_wl = 0
        routed_multi = 0

        for nname, net in sorted(self.db.nets.items()):
            pins = self.db.net_pins(nname)
            comps = []
            for p in pins:
                comps.extend(extract_pin_target_components(p, self.grid, pin_access_mode=self.pin_access_mode))

            wires = self.db.routed_wires.get(nname, [])
            vias = self.db.routed_vias.get(nname, [])
            wl = sum(max(w.box.width, w.box.height) for w in wires)
            total_wires += len(wires)
            total_vias += len(vias)
            total_wl += wl

            if len(comps) >= 2:
                ok, err = net_status.get(nname, (False, "not_attempted"))
                if ok:
                    routed_multi += 1
            else:
                ok, err = (True, None)

            sym_partner: Optional[str] = None
            sym_ratio = 0.0
            if nname in self.sym_plan.paired_net_lookup:
                sp = self.sym_plan.paired_net_lookup[nname]
                sym_partner = sp.net_b if sp.net_a == nname else sp.net_a
                sym_ratio = self._compute_symmetry_ratio(nname, sym_partner)

            records[nname] = NetRouteRecord(
                net_name=nname,
                routed=ok,
                num_logical_pins=len(pins),
                num_target_components=len(comps),
                connected_components=len(comps) if ok else 0,
                wire_count=len(wires),
                via_count=len(vias),
                wirelength_nm=wl,
                sized_width_nm=self.db.net_width_by_name.get(nname, 0),
                symmetric_partner=sym_partner,
                symmetry_ratio=sym_ratio,
                failure_reason=None if ok else err,
            )

        return RoutingRunSummary(
            rule_mode=self.rules.rule_mode,
            iterations_used=iterations_used,
            multi_pin_nets_total=len(multi_pin_nets),
            multi_pin_nets_routed=routed_multi,
            single_pin_ports_labeled=len(single_pin_ports),
            total_wires=total_wires,
            total_vias=total_vias,
            total_wirelength_nm=total_wl,
            net_records=records,
        )
