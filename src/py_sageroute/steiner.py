"""Huffman-inspired current-weighted k-ary Steiner tree construction (SAGERoute Alg. 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .db import Box, DesignRules, Pin


@dataclass
class SteinerNode:
    """Node in a current-weighted k-ary Steiner tree."""

    node_id: int
    x: int
    y: int
    current_signed_ma: float = 0.0
    current_weight_ma: float = 0.0
    pin_idx: Optional[int] = None
    is_dummy: bool = False
    is_steiner: bool = False
    children: List[int] = field(default_factory=list)


@dataclass(frozen=True)
class SteinerEdge:
    """Undirected / root-oriented Steiner edge with branch current estimate."""

    u: int
    v: int
    x1: int
    y1: int
    x2: int
    y2: int
    length_nm: int
    current_ma: float

    @property
    def length_um(self) -> float:
        return self.length_nm / 1000.0


@dataclass
class SteinerTree:
    """Constructed Steiner tree over a net's pins."""

    net_name: str
    arity_k: int
    root_id: int
    dummy_count: int
    nodes: Dict[int, SteinerNode]
    edges: List[SteinerEdge]

    @property
    def total_wl_nm(self) -> int:
        return sum(e.length_nm for e in self.edges)

    def root_to_pin_paths(self) -> Dict[int, List[int]]:
        """Return edge-index paths from `root_id` to every real leaf `pin_idx`."""
        adj: Dict[int, List[Tuple[int, int]]] = {nid: [] for nid in self.nodes}
        for eidx, edge in enumerate(self.edges):
            adj[edge.u].append((edge.v, eidx))
            adj[edge.v].append((edge.u, eidx))

        paths: Dict[int, List[int]] = {}
        visited = {self.root_id}
        stack: List[Tuple[int, List[int]]] = [(self.root_id, [])]
        while stack:
            cur, path_edges = stack.pop()
            node = self.nodes[cur]
            if node.pin_idx is not None and not node.is_dummy:
                paths[node.pin_idx] = path_edges
            for nxt, eidx in adj.get(cur, []):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, path_edges + [eidx]))
        return paths


def compute_dummy_padding_count(num_pins: int, k: int) -> int:
    """Compute SAGERoute Alg. 1 dummy leaf count: `[k - 1 - ((|P| - 1) mod (k - 1))] mod (k - 1)`."""
    if k <= 2 or num_pins <= 1:
        return 0
    rem = (num_pins - 1) % (k - 1)
    return (k - 1 - rem) % (k - 1)


def _pin_representative_point(pin: Pin, ref_xy: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """Choose best target point on a Pin (projects onto large IO stripes / multi-shape rings)."""
    if not pin.shapes:
        return (0, 0)
    if ref_xy is None:
        return pin.shapes[0].box.center
    rx, ry = ref_xy
    best_pt = pin.shapes[0].box.center
    best_dist = abs(best_pt[0] - rx) + abs(best_pt[1] - ry)
    for sh in pin.shapes:
        b: Box = sh.box
        cx = min(max(rx, b.xmin + min(100, b.width // 2)), b.xmax - min(100, b.width // 2))
        cy = min(max(ry, b.ymin + min(100, b.height // 2)), b.ymax - min(100, b.height // 2))
        d = abs(cx - rx) + abs(cy - ry)
        if d < best_dist:
            best_dist = d
            best_pt = (cx, cy)
    return best_pt


def balance_point(
    members: Sequence[SteinerNode],
    mfg_grid_nm: int = 5,
) -> Tuple[int, int]:
    """Compute current-weighted BalancePoint snapped to the manufacturing grid."""
    real_members = [m for m in members if not m.is_dummy]
    if not real_members:
        return (0, 0)
    total_w = sum(max(1e-9, m.current_weight_ma) for m in real_members)
    wx = sum(max(1e-9, m.current_weight_ma) * m.x for m in real_members) / total_w
    wy = sum(max(1e-9, m.current_weight_ma) * m.y for m in real_members) / total_w
    g = max(1, mfg_grid_nm)
    sx = int(round(wx / g)) * g
    sy = int(round(wy / g)) * g
    return (sx, sy)


def build_current_weighted_steiner_tree(
    net_name: str,
    pins: Sequence[Pin],
    rules: Optional[DesignRules] = None,
    k: int = 2,
    zero_current_constant_ma: float = 0.1,
) -> SteinerTree:
    """Build a current-weighted k-ary Steiner tree following SAGERoute Algorithm 1.

    - Pads with dummy zero-weight nodes when `k > 2` so `(n + d - 1) % (k - 1) == 0`.
    - Assigns positive baseline `c = zero_current_constant_ma` to zero-current pins.
    - Iteratively clusters `k` lowest-current / spatially proximate nodes into a
      current-weighted `BalancePoint` parent until a single root remains.
    """
    if k < 2:
        raise ValueError(f"Steiner tree arity k must be >= 2, got {k}")
    mfg_grid = rules.mfg_grid_nm if rules is not None else 5

    if not pins:
        return SteinerTree(net_name=net_name, arity_k=k, root_id=-1, dummy_count=0, nodes={}, edges=[])

    # Compute reference centroid of non-IO device pins so large IO stripes project near core
    dev_pins = [p for p in pins if not p.is_io and not p.is_guard_ring and p.shapes]
    if dev_pins:
        avg_x = sum(p.center[0] for p in dev_pins) // len(dev_pins)
        avg_y = sum(p.center[1] for p in dev_pins) // len(dev_pins)
        ref_xy: Optional[Tuple[int, int]] = (avg_x, avg_y)
    else:
        ref_xy = None

    nodes: Dict[int, SteinerNode] = {}
    active_ids: List[int] = []
    next_id = 0

    for p in pins:
        px, py = _pin_representative_point(p, ref_xy=ref_xy if (p.is_io or p.is_guard_ring) else None)
        mag = abs(p.current_ma)
        eff_w = mag if mag > 0.0 else float(zero_current_constant_ma)
        # IO stripes act as root sinks/sources (higher effective weight so Huffman merges toward them last)
        if p.is_io and mag == 0.0:
            eff_w = float(zero_current_constant_ma) * max(2, len(pins))
        node = SteinerNode(
            node_id=next_id,
            x=px,
            y=py,
            current_signed_ma=p.current_ma,
            current_weight_ma=eff_w,
            pin_idx=p.idx,
            is_dummy=False,
            is_steiner=False,
        )
        nodes[next_id] = node
        active_ids.append(next_id)
        next_id += 1

    if len(active_ids) == 1:
        only_id = active_ids[0]
        return SteinerTree(
            net_name=net_name,
            arity_k=k,
            root_id=only_id,
            dummy_count=0,
            nodes=nodes,
            edges=[],
        )

    dummy_count = compute_dummy_padding_count(len(active_ids), k)
    for _ in range(dummy_count):
        dnode = SteinerNode(
            node_id=next_id,
            x=0,
            y=0,
            current_signed_ma=0.0,
            current_weight_ma=0.0,
            pin_idx=None,
            is_dummy=True,
            is_steiner=False,
        )
        nodes[next_id] = dnode
        active_ids.append(next_id)
        next_id += 1

    # Bounding span for distance-normalized Huffman tie-breaking
    real_xs = [nodes[i].x for i in active_ids if not nodes[i].is_dummy]
    real_ys = [nodes[i].y for i in active_ids if not nodes[i].is_dummy]
    span = max(1000.0, float((max(real_xs) - min(real_xs)) + (max(real_ys) - min(real_ys))))
    max_w = max(1e-6, max(nodes[i].current_weight_ma for i in active_ids if not nodes[i].is_dummy))

    edges: List[SteinerEdge] = []

    while len(active_ids) > 1:
        # 1. Include any dummy nodes first (lowest 0 weight in Huffman queue)
        dummies = [i for i in active_ids if nodes[i].is_dummy]
        reals = [i for i in active_ids if not nodes[i].is_dummy]

        chosen: List[int] = []
        if dummies:
            take_d = min(len(dummies), k - 1)
            chosen.extend(dummies[:take_d])

        needed = k - len(chosen)
        reals_sorted = sorted(reals, key=lambda nid: (nodes[nid].current_weight_ma, nodes[nid].node_id))
        anchor_id = reals_sorted[0]
        chosen.append(anchor_id)
        needed -= 1

        if needed > 0:
            ax, ay = nodes[anchor_id].x, nodes[anchor_id].y
            remaining = [nid for nid in reals_sorted[1:]]
            # Huffman-inspired joint current + spatial proximity ranking
            remaining.sort(
                key=lambda nid: (
                    nodes[nid].current_weight_ma / max_w
                    + 0.35 * (abs(nodes[nid].x - ax) + abs(nodes[nid].y - ay)) / span,
                    abs(nodes[nid].x - ax) + abs(nodes[nid].y - ay),
                )
            )
            chosen.extend(remaining[:needed])

        chosen_set = set(chosen)
        active_ids = [nid for nid in active_ids if nid not in chosen_set]
        chosen_nodes = [nodes[nid] for nid in chosen]
        real_chosen = [n for n in chosen_nodes if not n.is_dummy]

        # If final merge includes an IO pin or only 2 real nodes when k==2, check if BalancePoint can snap cleanly
        io_nodes = [
            n
            for n in real_chosen
            if n.pin_idx is not None and any(p.idx == n.pin_idx and p.is_io for p in pins)
        ]
        if io_nodes:
            bx, by = io_nodes[0].x, io_nodes[0].y
        elif len(real_chosen) == 2 and len(active_ids) == 0:
            # Final 2-node merge: direct connection via one node avoids redundant midpoint degree-2 split
            bx, by = real_chosen[0].x, real_chosen[0].y
        else:
            bx, by = balance_point(real_chosen, mfg_grid_nm=mfg_grid)

        signed_sum = sum(n.current_signed_ma for n in real_chosen)
        weight_sum = sum(n.current_weight_ma for n in real_chosen)
        # Kirchhoff magnitude if signed currents cancel partially, else sum of magnitudes
        parent_id = next_id
        next_id += 1
        pnode = SteinerNode(
            node_id=parent_id,
            x=bx,
            y=by,
            current_signed_ma=signed_sum,
            current_weight_ma=weight_sum,
            pin_idx=None,
            is_dummy=False,
            is_steiner=True,
            children=[n.node_id for n in real_chosen],
        )
        nodes[parent_id] = pnode
        active_ids.append(parent_id)

        for child in real_chosen:
            dist = abs(child.x - bx) + abs(child.y - by)
            branch_curr = abs(child.current_signed_ma) if abs(child.current_signed_ma) > 0 else child.current_weight_ma
            edges.append(
                SteinerEdge(
                    u=parent_id,
                    v=child.node_id,
                    x1=bx,
                    y1=by,
                    x2=child.x,
                    y2=child.y,
                    length_nm=dist,
                    current_ma=branch_curr,
                )
            )

    # Prefer IO pin node as logical root for IR-drop tree traversal if one exists
    root_id = active_ids[0]
    for nid, node in nodes.items():
        if node.pin_idx is not None and any(p.idx == node.pin_idx and p.is_io for p in pins):
            root_id = nid
            break

    return SteinerTree(
        net_name=net_name,
        arity_k=k,
        root_id=root_id,
        dummy_count=dummy_count,
        nodes=nodes,
        edges=edges,
    )
