"""LP-based inverse-width wire sizing (`z_e = 1 / w_e`) using SciPy HiGHS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from .db import DesignRules, ElectricalConstraints, Net, RouterConfig
from .steiner import SteinerTree


@dataclass
class WireSizingResult:
    """Per-edge and per-net wire sizing solution in nm."""

    net_name: str
    feasible: bool
    status_message: str
    default_width_nm: int
    edge_widths_nm: Dict[int, int] = field(default_factory=dict)
    max_ir_drop_v: float = 0.0
    max_path_res_ohm: float = 0.0
    estimated_cap_ff: float = 0.0


def solve_lp_wire_sizing(
    net: Net,
    tree: SteinerTree,
    rules: DesignRules,
    config: RouterConfig,
    elec: Optional[ElectricalConstraints] = None,
    reference_layer: str = "M2",
) -> WireSizingResult:
    """Solve SAGERoute LP wire sizing via change of variable `z_e = 1 / w_e` (in 1/um).

    Formulation:
    - Variables: `z_e = 1 / w_e_um` for each non-zero-length Steiner edge `e`.
    - Bounds: `1 / w_max_um <= z_e <= min(1 / w_min_um, J_max * t_um / |I_e|)`.
    - Linear inequalities `A_ub @ z <= b_ub`:
      1. Root-to-leaf static IR drop: `sum_{e in path} (|I_e|_A * r_sq * L_e_um) * z_e <= V_drop_max`.
      2. Pairwise sink IR-drop matching: `|V_drop(p1) - V_drop(p2)| <= V_pair_max`.
      3. Root-to-leaf resistance: `sum_{e in path} (r_sq * L_e_um) * z_e <= R_max`.
    - Objective: Maximize `sum_e L_e_um * z_e` (minimize `-L_e_um * z_e`), which drives
      every `z_e` to its largest electrically legal value and thus minimizes physical
      wire width `w_e = 1 / z_e`, wire area, and parasitic capacitance.
    - Post-processing: `w_e_nm = snap_up(1000 / z_e)` onto the 5-nm manufacturing grid,
      followed by capacitance budget verification (`C_total <= C_max`).
    """
    is_wide_default = net.is_io or (net.name in config.io_nets)
    if rules.rule_mode == "panda-compat":
        fallback_w = config.power_wire_width if is_wide_default else config.wire_width
    else:
        base_min = rules.min_width_nm.get(reference_layer, 100)
        fallback_w = max(base_min, config.power_wire_width if is_wide_default else base_min)
    fallback_w = rules.snap_up(fallback_w)

    if elec is None or not tree.edges:
        return WireSizingResult(
            net_name=net.name,
            feasible=True,
            status_message="default_width_no_elec",
            default_width_nm=fallback_w,
            edge_widths_nm={i: fallback_w for i in range(len(tree.edges))},
        )

    short_name = net.name.split("_", 1)[-1] if "_" in net.name else net.name
    has_net_constraint = any(
        (net.name in d or short_name in d)
        for d in (elec.ir_drop_v, elec.max_res_ohm, elec.max_cap_ff, elec.net_currents_ma)
    ) or any(p.get("net") in (net.name, short_name) for p in elec.pair_ir_drop_v)
    if not has_net_constraint and all(e.current_ma <= 0.100001 for e in tree.edges):
        return WireSizingResult(
            net_name=net.name,
            feasible=True,
            status_message="default_width_unconstrained_net",
            default_width_nm=fallback_w,
            edge_widths_nm={i: fallback_w for i in range(len(tree.edges))},
        )

    n_edges = len(tree.edges)
    w_min_nm = max(rules.min_width_nm.get(reference_layer, 100), rules.mfg_grid_nm)
    w_max_nm = max(w_min_nm, elec.max_width_nm)
    w_min_um = w_min_nm / 1000.0
    w_max_um = w_max_nm / 1000.0

    r_sq = elec.sheet_res_ohm_per_sq.get(reference_layer, 0.25)
    thickness_um = elec.metal_thickness_um.get(reference_layer, 0.18)
    unit_cap = elec.unit_cap_ff_per_um2.get(reference_layer, 0.12)
    fringe_cap_ff_per_um = 0.04
    j_max = max(1e-6, elec.j_max_ma_per_um2)

    net_curr_override = elec.net_currents_ma.get(net.name, elec.net_currents_ma.get(short_name, 0.0))

    # Build variable bounds [z_low, z_high] for each edge
    bounds: List[Tuple[float, float]] = []
    c_obj = np.zeros(n_edges, dtype=float)
    for idx, edge in enumerate(tree.edges):
        l_um = max(0.005, edge.length_um)
        c_obj[idx] = -l_um  # maximize L_e * z_e -> minimize wire width w_e
        z_low = 1.0 / w_max_um
        z_high = 1.0 / w_min_um

        curr_ma = max(edge.current_ma, net_curr_override)
        if curr_ma > 0.0:
            # EM constraint: curr_ma / (w_um * thickness_um) <= j_max  =>  z_e <= j_max * thickness_um / curr_ma
            z_em_max = (j_max * thickness_um) / curr_ma
            z_high = min(z_high, z_em_max)

        if z_high < z_low - 1e-12:
            return WireSizingResult(
                net_name=net.name,
                feasible=False,
                status_message=f"EM infeasible on edge {idx}: required width exceeds max_width_nm={w_max_nm}",
                default_width_nm=w_max_nm,
                edge_widths_nm={i: w_max_nm for i in range(n_edges)},
            )
        bounds.append((z_low, max(z_low, z_high)))

    paths = tree.root_to_pin_paths()
    a_rows: List[np.ndarray] = []
    b_vals: List[float] = []

    ir_limit = elec.ir_drop_v.get(net.name, elec.ir_drop_v.get(short_name))
    res_limit = elec.max_res_ohm.get(net.name, elec.max_res_ohm.get(short_name))

    for pin_idx, edge_indices in paths.items():
        if not edge_indices:
            continue
        if ir_limit is not None:
            row = np.zeros(n_edges, dtype=float)
            for eidx in edge_indices:
                e = tree.edges[eidx]
                curr_a = max(e.current_ma, net_curr_override) * 1e-3
                row[eidx] = curr_a * r_sq * max(0.005, e.length_um)
            if np.any(row > 0):
                a_rows.append(row)
                b_vals.append(float(ir_limit))

        if res_limit is not None:
            row = np.zeros(n_edges, dtype=float)
            for eidx in edge_indices:
                e = tree.edges[eidx]
                row[eidx] = r_sq * max(0.005, e.length_um)
            if np.any(row > 0):
                a_rows.append(row)
                b_vals.append(float(res_limit))

    # Pairwise differential IR-drop constraints: |V(p1) - V(p2)| <= delta_v
    for item in elec.pair_ir_drop_v:
        if item.get("net") not in (net.name, short_name):
            continue
        p1 = int(item["pin_a"])  # type: ignore[arg-type]
        p2 = int(item["pin_b"])  # type: ignore[arg-type]
        dv = float(item["max_diff_v"])  # type: ignore[arg-type]
        if p1 in paths and p2 in paths:
            row = np.zeros(n_edges, dtype=float)
            for eidx in paths[p1]:
                e = tree.edges[eidx]
                row[eidx] += max(e.current_ma, net_curr_override) * 1e-3 * r_sq * max(0.005, e.length_um)
            for eidx in paths[p2]:
                e = tree.edges[eidx]
                row[eidx] -= max(e.current_ma, net_curr_override) * 1e-3 * r_sq * max(0.005, e.length_um)
            a_rows.append(row)
            b_vals.append(dv)
            a_rows.append(-row)
            b_vals.append(dv)

    a_ub = np.vstack(a_rows) if a_rows else None
    b_ub = np.array(b_vals, dtype=float) if b_vals else None

    res = linprog(c=c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return WireSizingResult(
            net_name=net.name,
            feasible=False,
            status_message=f"LP infeasible: {res.message}",
            default_width_nm=w_max_nm,
            edge_widths_nm={i: w_max_nm for i in range(n_edges)},
        )

    edge_widths: Dict[int, int] = {}
    est_cap_ff = 0.0
    for idx, z_val in enumerate(res.x):
        w_um = 1.0 / max(1e-9, float(z_val))
        w_nm = rules.snap_up(w_um * 1000.0)
        w_nm = min(w_max_nm, max(w_min_nm, w_nm))
        edge_widths[idx] = w_nm
        l_um = tree.edges[idx].length_um
        est_cap_ff += unit_cap * l_um * (w_nm / 1000.0) + 2.0 * fringe_cap_ff_per_um * l_um

    # Evaluate post-snapping worst-case path IR drop & resistance
    max_ir = 0.0
    max_res = 0.0
    for edge_indices in paths.values():
        p_ir = 0.0
        p_res = 0.0
        for eidx in edge_indices:
            e = tree.edges[eidx]
            w_um = edge_widths[eidx] / 1000.0
            r_edge = r_sq * (e.length_um / w_um) if w_um > 0 else 0.0
            p_res += r_edge
            p_ir += max(e.current_ma, net_curr_override) * 1e-3 * r_edge
        max_ir = max(max_ir, p_ir)
        max_res = max(max_res, p_res)

    cap_limit = elec.max_cap_ff.get(net.name, elec.max_cap_ff.get(short_name))
    cap_ok = (cap_limit is None) or (est_cap_ff <= float(cap_limit) + 1e-9)
    default_w = max(edge_widths.values()) if edge_widths else fallback_w

    return WireSizingResult(
        net_name=net.name,
        feasible=cap_ok,
        status_message="optimal" if cap_ok else f"capacitance_exceeded ({est_cap_ff:.3f} > {cap_limit})",
        default_width_nm=default_w,
        edge_widths_nm=edge_widths,
        max_ir_drop_v=max_ir,
        max_path_res_ohm=max_res,
        estimated_cap_ff=est_cap_ff,
    )
