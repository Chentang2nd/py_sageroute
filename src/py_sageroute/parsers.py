"""Parsers for SPICE netlists, technology/router JSON configs, PCells, and placement."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .db import (
    Box,
    DesignRules,
    ElectricalConstraints,
    HierDB,
    Net,
    PCellTemplate,
    Pin,
    PinShape,
    PlacedInstance,
    RouterConfig,
    SubCkt,
    ViaRule,
    transform_box_panda,
    transform_polygon_panda,
)
from .gds_io import GdsPolygon, read_gds


def parse_lef_json(path: str | Path, rule_mode: str = "pdk-accurate") -> DesignRules:
    """Parse `lef.json` and normalize all physical dimensions into 1-nm integer DBU."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    unit_n = int(round(float(raw.get("unit_n", 1000))))
    unit_r = float(raw.get("unit_r", 0.001))
    mfg_grid_nm = max(1, int(round(float(raw.get("grid", 0.005)) * unit_n)))

    layer_map: Dict[str, int] = {k: int(v) for k, v in raw.get("layer_map", {}).items()}
    gds_to_layer: Dict[int, str] = {v: k for k, v in layer_map.items()}
    layer_datatype: Dict[str, int] = {k: int(v) for k, v in raw.get("layer_datatype", {}).items()}
    min_width_nm: Dict[str, int] = {
        k: int(round(float(v) * unit_n)) for k, v in raw.get("min_w_rules", {}).items()
    }
    spacing_nm: Dict[str, Dict[str, int]] = {}
    for lk, sub in raw.get("spacing_rules", {}).items():
        spacing_nm[lk] = {rk: int(round(float(rv) * unit_n)) for rk, rv in sub.items()}

    w_via_nm = int(round(float(raw.get("w_via", 0.36)) * unit_n))
    sp_via_nm = int(round(float(raw.get("sp_via", 0.56)) * unit_n))
    en_via_nm = int(round(float(raw.get("en_via", 0.10)) * unit_n))

    metals = sorted(
        [m for m in layer_map if re.fullmatch(r"M\d+", m)],
        key=lambda m: int(m[1:]),
    )
    vias = sorted(
        [v for v in layer_map if re.fullmatch(r"VIA\d+", v)],
        key=lambda v: int(v[3:]),
    )

    via_rules: Dict[str, ViaRule] = {}
    for via_name in vias:
        idx = int(via_name[3:])
        m_low = f"M{idx}"
        m_up = f"M{idx + 1}"
        if m_low not in layer_map or m_up not in layer_map:
            continue
        gds_layer = layer_map[via_name]
        # Native PANDA GDS files emit datatype 0 for routed metals/vias
        dt = 0
        if rule_mode == "panda-compat":
            # Native PANDA uses 240x240 wire-width pads on lower vias; avoid native's 1nm float-truncation via bug
            compat_cut = 120 if idx < 5 else w_via_nm
            compat_sp = 140 if idx < 5 else sp_via_nm
            compat_enc = 60 if idx < 5 else en_via_nm
            via_rules[via_name] = ViaRule(
                name=via_name,
                gds_layer=gds_layer,
                datatype=dt,
                lower_metal=m_low,
                upper_metal=m_up,
                cut_w=compat_cut,
                cut_h=compat_cut,
                cut_spacing=compat_sp,
                enc_lower_x=compat_enc,
                enc_lower_y=compat_enc,
                enc_upper_x=compat_enc,
                enc_upper_y=compat_enc,
            )
        else:
            # TSMC N65 PDK-accurate per-via rules:
            # VIA1..VIA4 are thin/intermediate metal vias; VIA5 is thick top-metal via (matching lef.json scalars).
            if idx == 1:
                via_rules[via_name] = ViaRule(
                    name=via_name,
                    gds_layer=gds_layer,
                    datatype=dt,
                    lower_metal=m_low,
                    upper_metal=m_up,
                    cut_w=90,
                    cut_h=90,
                    cut_spacing=130,
                    enc_lower_x=5,
                    enc_lower_y=40,
                    enc_upper_x=10,
                    enc_upper_y=40,
                    alt_enc_lower=((0, 40), (40, 0), (5, 40), (40, 5), (25, 25)),
                    alt_enc_upper=((10, 40), (40, 10), (25, 25)),
                )
            elif idx in (2, 3, 4):
                via_rules[via_name] = ViaRule(
                    name=via_name,
                    gds_layer=gds_layer,
                    datatype=dt,
                    lower_metal=m_low,
                    upper_metal=m_up,
                    cut_w=100,
                    cut_h=100,
                    cut_spacing=140,
                    enc_lower_x=10,
                    enc_lower_y=40,
                    enc_upper_x=10,
                    enc_upper_y=40,
                    alt_enc_lower=((10, 40), (40, 10), (30, 30)),
                    alt_enc_upper=((10, 40), (40, 10), (30, 30)),
                )
            else:
                via_rules[via_name] = ViaRule(
                    name=via_name,
                    gds_layer=gds_layer,
                    datatype=dt,
                    lower_metal=m_low,
                    upper_metal=m_up,
                    cut_w=w_via_nm,
                    cut_h=w_via_nm,
                    cut_spacing=sp_via_nm,
                    enc_lower_x=max(40, (min_width_nm.get(m_low, 100) - w_via_nm) // 2),
                    enc_lower_y=en_via_nm,
                    enc_upper_x=max(40, (min_width_nm.get(m_up, 400) - w_via_nm) // 2),
                    enc_upper_y=en_via_nm,
                    alt_enc_lower=((40, en_via_nm), (en_via_nm, 40), (en_via_nm, en_via_nm)),
                    alt_enc_upper=((40, en_via_nm), (en_via_nm, 40), (en_via_nm, en_via_nm)),
                )

    # Parallel-run-length (wide-wire) and end-of-line rules in nm:
    # prl_rules_nm[layer] = (wide_width_threshold_nm, prl_threshold_nm, wide_spacing_nm)
    # eol_rules_nm[layer] = (eol_max_width_nm, eol_within_nm, eol_spacing_nm)
    prl_rules_nm: Dict[str, Tuple[int, int, int]] = {}
    eol_rules_nm: Dict[str, Tuple[int, int, int]] = {}
    if rule_mode == "pdk-accurate":
        for m in metals:
            base_sp = spacing_nm.get(m, {}).get(m, 100)
            if m == "M1":
                prl_rules_nm[m] = (300, 300, max(base_sp, 130))
                eol_rules_nm[m] = (120, 45, max(base_sp, 130))
            elif m in ("M2", "M3", "M4", "M5"):
                prl_rules_nm[m] = (400, 400, max(base_sp, 160))
                eol_rules_nm[m] = (140, 50, max(base_sp, 140))
            else:
                prl_rules_nm[m] = (1200, 1000, max(base_sp, 500))
                eol_rules_nm[m] = (450, 100, max(base_sp, 450))

    return DesignRules(
        unit_r=unit_r,
        unit_n=unit_n,
        mfg_grid_nm=mfg_grid_nm,
        nw_od_nm=int(round(float(raw.get("NW_OD", 0.2)) * unit_n)),
        np_od_nm=int(round(float(raw.get("NP_OD", 0.2)) * unit_n)),
        od_w_nm=int(round(float(raw.get("OD_W", 0.2)) * unit_n)),
        w_via_nm=w_via_nm,
        sp_via_nm=sp_via_nm,
        en_via_nm=en_via_nm,
        layer_map=layer_map,
        gds_to_layer=gds_to_layer,
        layer_datatype=layer_datatype,
        min_width_nm=min_width_nm,
        spacing_nm=spacing_nm,
        text_layers=[int(t) for t in raw.get("textlayers", [131, 132, 133, 134, 135, 136])],
        pmos_models=list(raw.get("PMOS", [])),
        nmos_models=list(raw.get("NMOS", [])),
        cap_models=list(raw.get("CAP", [])),
        res_models=list(raw.get("RES", [])),
        routing_metals=metals,
        routing_vias=vias,
        via_rules=via_rules,
        prl_rules_nm=prl_rules_nm,
        eol_rules_nm=eol_rules_nm,
        rule_mode=rule_mode,
    )


def parse_router_config(path: str | Path, max_iterations_override: Optional[int] = None) -> RouterConfig:
    """Parse `allconfig.json`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = RouterConfig(
        cost_h=float(raw.get("costH", 1.0)),
        cost_v=float(raw.get("costV", 1.0)),
        cost_via=float(raw.get("costVia", 800.0)),
        cost_bend=float(raw.get("costB", 500.0)),
        cost_obs=float(raw.get("costOB", 1000.0)),
        history_cost=float(raw.get("history_cost", 800.0)),
        grid_step=int(raw.get("gridStep", 200)),
        big_grid_step=int(raw.get("biggridStep", 1000)),
        rlayer_min=str(raw.get("rlayerMin", "M1")),
        rlayer_max=str(raw.get("rlayerMax", "M6")),
        rvia_min=str(raw.get("rviaMin", "VIA1")),
        rvia_max=str(raw.get("rviaMax", "VIA5")),
        power_wire_width=int(raw.get("powerwireWidth", 240)),
        wire_width=int(raw.get("wireWidth", 240)),
        min_spacing=int(raw.get("min_spacing", 1500)),
        min_x=int(raw.get("minx", -30000)),
        min_y=int(raw.get("miny", -30000)),
        max_x=int(raw.get("maxx", 60000)),
        max_y=int(raw.get("maxy", 60000)),
        cost_max=float(raw.get("costMax", 200000.0)),
        max_iterationp=int(raw.get("max_iterationp", 1)),
        max_iterations=int(raw.get("max_iterations", 1)),
        gnd_net=str(raw.get("gnd", "VSS")),
        io_nets=[str(x) for x in raw.get("io", ["VDD", "VSS"])],
        lvs_pins=[str(x) for x in raw.get("lvs_pins", [])],
        bus_names=[str(x) for x in raw.get("bus_name", [])],
        cap_aware_nets=[str(x) for x in raw.get("cap_aware_nets", [])],
        guard_ring_margin=int(raw.get("guard_ring", 2000)),
        route_magnitude=int(raw.get("route_magnitude", 200)),
        symisland_is_vertical=bool(raw.get("symisland_is_vertical", True)),
        technology_node=str(raw.get("technology_node", "T65")),
    )
    if max_iterations_override is not None:
        cfg.max_iterations = int(max_iterations_override)
    return cfg


def parse_elec_json(path: Optional[str | Path]) -> Optional[ElectricalConstraints]:
    """Parse optional electrical constraints JSON (`--elec`)."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return ElectricalConstraints(
        pin_currents_ma={str(k): float(v) for k, v in raw.get("pin_currents_ma", {}).items()},
        net_currents_ma={str(k): float(v) for k, v in raw.get("net_currents_ma", {}).items()},
        ir_drop_v={str(k): float(v) for k, v in raw.get("ir_drop_v", {}).items()},
        pair_ir_drop_v=list(raw.get("pair_ir_drop_v", [])),
        max_res_ohm={str(k): float(v) for k, v in raw.get("max_res_ohm", {}).items()},
        max_cap_ff={str(k): float(v) for k, v in raw.get("max_cap_ff", {}).items()},
        j_max_ma_per_um2=float(raw.get("j_max_ma_per_um2", 5.0)),
        metal_thickness_um={str(k): float(v) for k, v in raw.get("metal_thickness_um", {}).items()},
        sheet_res_ohm_per_sq={str(k): float(v) for k, v in raw.get("sheet_res_ohm_per_sq", {}).items()},
        unit_cap_ff_per_um2={str(k): float(v) for k, v in raw.get("unit_cap_ff_per_um2", {}).items()},
        max_width_nm=int(raw.get("max_width_nm", 2000)),
    )


def parse_spice_netlist(path: str | Path) -> Tuple[Dict[str, SubCkt], Dict[str, List[Dict[str, object]]]]:
    """Parse SPICE `.subckt ... .ends` blocks with continuation lines (`+`).

    Returns `(subckts, raw_instances_by_subckt)`.
    MOSFET terminal order follows standard SPICE `D G S B -> _0, _1, _2, _3`.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    logical_lines: List[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("+") and logical_lines:
            logical_lines[-1] = logical_lines[-1] + " " + stripped[1:].strip()
        else:
            logical_lines.append(stripped)

    subckts: Dict[str, SubCkt] = {}
    raw_insts: Dict[str, List[Dict[str, object]]] = {}
    cur_sub: Optional[SubCkt] = None

    for line in logical_lines:
        low = line.lower()
        if low.startswith(".subckt"):
            tokens = line.split()
            name = tokens[1]
            ports = tokens[2:]
            cur_sub = SubCkt(name=name, ports=ports)
            subckts[name] = cur_sub
            raw_insts[name] = []
        elif low.startswith(".ends"):
            cur_sub = None
        elif cur_sub is not None:
            tokens = line.split()
            if not tokens:
                continue
            raw_dev_name = tokens[0]
            param_tokens = [t for t in tokens[1:] if "=" in t]
            conn_tokens = [t for t in tokens[1:] if "=" not in t]
            params: Dict[str, str] = {}
            for pt in param_tokens:
                k, v = pt.split("=", 1)
                params[k] = v
            if len(conn_tokens) < 2:
                continue
            model_name = conn_tokens[-1]
            net_Conns = conn_tokens[:-1]

            # Normalize SPICE device prefix (e.g., MM1 -> M1, X0 -> X0)
            if raw_dev_name.upper().startswith("MM") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            elif raw_dev_name.upper().startswith("XX") and len(raw_dev_name) > 2:
                inst_name = raw_dev_name[1:]
            else:
                inst_name = raw_dev_name

            if len(net_Conns) == 4:
                port_labels = ["D", "G", "S", "B"]
            elif len(net_Conns) == 2:
                port_labels = ["PLUS", "MINUS"]
            elif model_name in subckts:
                port_labels = list(subckts[model_name].ports[: len(net_Conns)])
            else:
                port_labels = [f"P{i}" for i in range(len(net_Conns))]

            cur_sub.instance_names.append(inst_name)
            raw_insts[cur_sub.name].append(
                {
                    "inst_name": inst_name,
                    "model_name": model_name,
                    "nets": net_Conns,
                    "port_labels": port_labels,
                    "params": params,
                }
            )
    return subckts, raw_insts


def load_pcell_template(gds_path: str | Path, instance_name: str, model_name: str, rules: DesignRules) -> PCellTemplate:
    """Load a flattened device PCell GDS and bind text port labels (`D/G/S/B`) to M1/metal shapes."""
    lib = read_gds(gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    bb = flat.bounding_box()
    if bb is None:
        raise ValueError(f"PCell GDS {gds_path} has no polygons")
    raw_bbox = Box(*bb)

    # Map text layer -> metal layer (e.g., 131 -> 31 M1)
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = {}
    metal_polys_by_layer: Dict[int, List[Box]] = {}
    for poly in flat.polygons:
        if poly.layer in rules.gds_to_layer:
            lname = rules.gds_to_layer[poly.layer]
            if lname.startswith("M"):
                metal_polys_by_layer.setdefault(poly.layer, []).append(Box(*poly.bbox))

    for txt in flat.texts:
        tx, ty = txt.position
        candidate_gds = txt.layer - 100 if (txt.layer - 100) in metal_polys_by_layer else txt.layer
        matched: List[Tuple[str, int, Box]] = []
        if candidate_gds in metal_polys_by_layer:
            lname = rules.gds_to_layer[candidate_gds]
            for mbox in metal_polys_by_layer[candidate_gds]:
                if mbox.contains_point(tx, ty):
                    matched.append((lname, candidate_gds, mbox))
        if not matched:
            # Fallback: search all metal layers for containment
            for glayer, boxes in metal_polys_by_layer.items():
                lname = rules.gds_to_layer[glayer]
                for mbox in boxes:
                    if mbox.contains_point(tx, ty):
                        matched.append((lname, glayer, mbox))
        lst = port_shapes_raw.setdefault(txt.string, [])
        for item in matched:
            if item not in lst:
                lst.append(item)

    return PCellTemplate(
        cell_name=flat.name,
        instance_name=instance_name,
        model_name=model_name,
        raw_bbox=raw_bbox,
        polygons=flat.polygons,
        texts=flat.texts,
        port_shapes_raw=port_shapes_raw,
    )


def _poly_signature(polys: Sequence[GdsPolygon]) -> Tuple[Tuple[int, Tuple[int, int, int, int]], ...]:
    return tuple((p.layer, p.bbox) for p in polys)


def infer_placement_from_gds(
    gds_path: str | Path,
    ordered_instances: Sequence[PlacedInstance],
) -> Tuple[Dict[str, Tuple[int, int, int, int]], List[GdsPolygon]]:
    """Recover exact `(x, y, rotate_time, mirror_flag)` for every instance from `gp.gds` or `pp.gds`.

    Also returns all remaining post-placement polygons (Guard Rings, Power Stripes, etc.).
    """
    lib = read_gds(gds_path)
    top = lib.top_cells()[0]
    flat = lib.flatten_cell(top.name)
    polys = flat.polygons

    placements: Dict[str, Tuple[int, int, int, int]] = {}
    cursor = 0
    for inst in ordered_instances:
        tmpl = inst.template
        if tmpl is None:
            continue
        k = len(tmpl.polygons)
        if cursor + k > len(polys):
            break
        chunk = polys[cursor : cursor + k]
        chunk_xmin = min(p.bbox[0] for p in chunk)
        chunk_ymin = min(p.bbox[1] for p in chunk)
        target_sig = _poly_signature(chunk)

        found: Optional[Tuple[int, int, int, int]] = None
        for rot in (0, 90, 180, 270):
            for mir in (0, 1):
                cand = [
                    transform_polygon_panda(tp, tmpl.raw_bbox, chunk_xmin, chunk_ymin, rot, mir)
                    for tp in tmpl.polygons
                ]
                if _poly_signature(cand) == target_sig:
                    found = (chunk_xmin, chunk_ymin, rot, mir)
                    break
            if found is not None:
                break

        if found is None:
            raise ValueError(
                f"Could not match PCell polygons for instance {inst.instance_name} at polygon index {cursor} in {gds_path}"
            )
        placements[inst.instance_name] = found
        cursor += k

    extra_polys = list(polys[cursor:])
    return placements, extra_polys


def load_placement_json(path: str | Path, top_cell: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Load placement coordinates from a JSON file (`db_size_information.json` or custom dict)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    target = raw.get(top_cell, raw) if isinstance(raw, dict) else raw
    result: Dict[str, Tuple[int, int, int, int]] = {}
    if isinstance(target, dict):
        for k, v in target.items():
            if isinstance(v, dict) and "x" in v and "y" in v:
                inst_name = k[len(top_cell) + 1 :] if k.startswith(f"{top_cell}_") else k
                result[inst_name] = (
                    int(v["x"]),
                    int(v["y"]),
                    int(v.get("rotate_time", v.get("rot", 0))),
                    int(v.get("mirror_flag", v.get("mir", 0))),
                )
    return result


def synthesize_default_placement(
    ordered_instances: Sequence[PlacedInstance],
    sym_group: Dict[str, str],
    spacing_nm: int = 700,
) -> Dict[str, Tuple[int, int, int, int]]:
    """Deterministic symmetric fallback placement when neither `pp.gds`/`gp.gds` nor `placement_json` is supplied."""
    placements: Dict[str, Tuple[int, int, int, int]] = {}
    by_name = {inst.instance_name: inst for inst in ordered_instances}
    visited = set()
    cur_y = 1000
    axis_x = 3560

    for inst in ordered_instances:
        name = inst.instance_name
        if name in visited:
            continue
        w = inst.template.raw_width if inst.template else 1650
        h = inst.template.raw_height if inst.template else 980
        if name in sym_group:
            partner = sym_group[name]
            visited.add(name)
            visited.add(partner)
            if name == partner:
                placements[name] = (axis_x - w // 2, cur_y, 0, 0)
            else:
                lx = axis_x - spacing_nm // 2 - w
                rx = axis_x + spacing_nm // 2
                placements[name] = (lx, cur_y, 0, 1)
                if partner in by_name:
                    placements[partner] = (rx, cur_y, 0, 0)
            cur_y += h + spacing_nm
        else:
            visited.add(name)
            placements[name] = (axis_x + spacing_nm // 2 + 1800, cur_y, 0, 0)
            cur_y += h + spacing_nm
    return placements


def build_hierdb(
    *,
    tech_json: str | Path,
    config_json: str | Path,
    netlist: str | Path,
    cell_gds_dir: str | Path,
    top_cell: str,
    sym_group_json: Optional[str | Path] = None,
    sym_net_json: Optional[str | Path] = None,
    symmetry_json: Optional[str | Path] = None,
    stdcell_json: Optional[str | Path] = None,
    elec_json: Optional[str | Path] = None,
    pp_gds: Optional[str | Path] = None,
    gp_gds: Optional[str | Path] = None,
    placement_json: Optional[str | Path] = None,
    rule_mode: str = "pdk-accurate",
    max_iterations_override: Optional[int] = None,
) -> HierDB:
    """Construct and populate a complete `HierDB` instance."""
    rules = parse_lef_json(tech_json, rule_mode=rule_mode)
    config = parse_router_config(config_json, max_iterations_override=max_iterations_override)
    elec = parse_elec_json(elec_json)
    subckts, raw_insts = parse_spice_netlist(netlist)

    if top_cell not in subckts:
        raise ValueError(f"Top subcircuit '{top_cell}' not found in {netlist}; available: {list(subckts)}")

    db = HierDB(top_cell=top_cell, rules=rules, config=config, subckts=subckts, elec=elec)

    # Load symmetry group constraints (supporting nested group1/group2 AND flat blocks, plus 'symmetric_gruop' & 'symmetric_group')
    if sym_group_json and Path(sym_group_json).exists():
        sg_raw = json.loads(Path(sym_group_json).read_text(encoding="utf-8"))
        for sck, blk in sg_raw.items():
            if not isinstance(blk, dict):
                continue
            merged_grp: Dict[str, str] = {}
            merged_norm: List[str] = []
            if "symmetric_gruop" in blk or "symmetric_group" in blk:
                grp = blk.get("symmetric_gruop", blk.get("symmetric_group", {}))
                merged_grp.update({str(k): str(v) for k, v in grp.items()})
                merged_norm.extend(str(x) for x in blk.get("normal", []))
            else:
                for sub_blk in blk.values():
                    if isinstance(sub_blk, dict):
                        grp = sub_blk.get("symmetric_gruop", sub_blk.get("symmetric_group", {}))
                        merged_grp.update({str(k): str(v) for k, v in grp.items()})
                        merged_norm.extend(str(x) for x in sub_blk.get("normal", []))
            db.symmetry_device_groups[sck] = merged_grp
            db.normal_devices[sck] = merged_norm

    if symmetry_json and Path(symmetry_json).exists():
        sym_raw = json.loads(Path(symmetry_json).read_text(encoding="utf-8"))
        if "widen_nets" in sym_raw and isinstance(sym_raw["widen_nets"], list):
            db.widen_nets = [str(x) for x in sym_raw["widen_nets"]]

    top_sub = subckts[top_cell]
    top_port_set = set(top_sub.ports)

    # Instantiate top subcircuit devices in C++ std::map lexicographical order (matching PANDA HierDB)
    inst_records = sorted(raw_insts[top_cell], key=lambda item: str(item["inst_name"]))
    cell_dir = Path(cell_gds_dir)

    ordered_instances: List[PlacedInstance] = []
    for idx, rec in enumerate(inst_records):
        inst_name = str(rec["inst_name"])
        model_name = str(rec["model_name"])
        hier_inst = f"{top_cell}_{inst_name}"
        raw_nets: List[str] = list(rec["nets"])  # type: ignore[arg-type]
        port_labels: List[str] = list(rec["port_labels"])  # type: ignore[arg-type]

        ports_by_index: List[Tuple[str, str]] = []
        for plabel, nname in zip(port_labels, raw_nets):
            hier_net = nname if nname in top_port_set else f"{top_cell}_{nname}"
            ports_by_index.append((plabel, hier_net))

        pcell_file = cell_dir / f"{top_cell}__{inst_name}.gds"
        if not pcell_file.exists():
            alt = cell_dir / f"{inst_name}.gds"
            pcell_file = alt if alt.exists() else pcell_file
        tmpl = (
            load_pcell_template(pcell_file, inst_name, model_name, rules)
            if pcell_file.exists()
            else None
        )

        pinst = PlacedInstance(
            idx=idx,
            hier_name=hier_inst,
            instance_name=inst_name,
            subckt_name=top_cell,
            model_name=model_name,
            ports_by_index=ports_by_index,
            params=dict(rec["params"]),  # type: ignore[arg-type]
            template=tmpl,
        )
        ordered_instances.append(pinst)
        db.instances[inst_name] = pinst

    # Resolve placement transforms
    extra_pp_polys: List[GdsPolygon] = []
    if placement_json and Path(placement_json).exists():
        placements = load_placement_json(placement_json, top_cell)
        if pp_gds and Path(pp_gds).exists():
            _, extra_pp_polys = infer_placement_from_gds(pp_gds, ordered_instances)
    elif pp_gds and Path(pp_gds).exists():
        placements, extra_pp_polys = infer_placement_from_gds(pp_gds, ordered_instances)
    elif gp_gds and Path(gp_gds).exists():
        placements, _ = infer_placement_from_gds(gp_gds, ordered_instances)
    else:
        placements = synthesize_default_placement(
            ordered_instances, db.symmetry_device_groups.get(top_cell, {})
        )

    # Apply transforms and create physical Pins + Nets
    pin_counter = 0
    for inst in ordered_instances:
        if inst.instance_name in placements:
            px, py, rot, mir = placements[inst.instance_name]
            inst.x = px
            inst.y = py
            inst.rotate_time = rot
            inst.mirror_flag = mir
            if inst.template is not None:
                pbox = inst.physical_bbox()
                inst.width = pbox.width
                inst.height = pbox.height
        db.base_polygons.extend(inst.transformed_polygons())

        for term_idx, (plabel, hier_net) in enumerate(inst.ports_by_index):
            pin_name = f"{inst.hier_name}_{term_idx}"
            shapes: List[PinShape] = []
            if inst.template is not None and plabel in inst.template.port_shapes_raw:
                for lname, glayer, rbox in inst.template.port_shapes_raw[plabel]:
                    tbox = transform_box_panda(
                        rbox,
                        inst.template.raw_bbox,
                        inst.x,
                        inst.y,
                        inst.rotate_time,
                        inst.mirror_flag,
                    )
                    shapes.append(PinShape(layer_name=lname, gds_layer=glayer, box=tbox))

            p_curr = 0.0
            if elec is not None:
                p_curr = elec.pin_currents_ma.get(
                    pin_name,
                    elec.pin_currents_ma.get(f"{inst.instance_name}.{plabel}", 0.0),
                )

            pin = Pin(
                idx=pin_counter,
                name=pin_name,
                net_name=hier_net,
                instance_name=inst.instance_name,
                port_name=plabel,
                shapes=shapes,
                current_ma=p_curr,
            )
            db.pins[pin_counter] = pin
            inst.pin_indices.append(pin_counter)

            net = db.nets.get(hier_net)
            if net is None:
                is_gnd = hier_net == config.gnd_net
                is_io = hier_net in config.io_nets
                net = Net(
                    name=hier_net,
                    is_power=(is_io and not is_gnd),
                    is_ground=is_gnd,
                    is_io=is_io,
                    is_external_port=(hier_net in top_port_set),
                )
                db.nets[hier_net] = net
            net.pin_indices.append(pin_counter)
            pin_counter += 1

    db.post_place_polygons = extra_pp_polys

    # Resolve symmetric net pairs after nets exist so internal net names (`net3` -> `double_tail_comparator_net3`) resolve cleanly
    if sym_net_json and Path(sym_net_json).exists():
        sn_raw = json.loads(Path(sym_net_json).read_text(encoding="utf-8"))
        for pair in sn_raw.get("symmetry_nets", []):
            if len(pair) == 2:
                n1 = db.resolve_net_name(str(pair[0]))
                n2 = db.resolve_net_name(str(pair[1]))
                db.symmetric_net_pairs.append((n1, n2))
            elif len(pair) == 1:
                n1 = db.resolve_net_name(str(pair[0]))
                db.symmetric_net_pairs.append((n1, n1))

    return db
