"""GDSII and JSON artifact exporters for `<top>.route.gds`, `<top>.route_wires.gds`,
`<top>.route_wires.json`, and `routing_summary.json`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from .astar_router import RoutingRunSummary
from .db import HierDB, RoutedVia, RoutedWire
from .gds_io import GdsCell, GdsLibrary, GdsPolygon, audit_gds_file, write_gds
from .verifier import GeometricVerificationReport, verify_routed_gds
from .via_selector import coalesce_wires, deduplicate_vias


def _routed_polygons(db: HierDB, include_io_stripes: bool = False) -> List[GdsPolygon]:
    polys: List[GdsPolygon] = []

    if include_io_stripes:
        for pin in db.pins.values():
            if pin.is_io:
                for sh in pin.shapes:
                    b = sh.box
                    polys.append(GdsPolygon.from_box(sh.gds_layer, 0, b.xmin, b.ymin, b.xmax, b.ymax))

    all_wires: List[RoutedWire] = []
    for wlist in db.routed_wires.values():
        all_wires.extend(wlist)
    all_wires = coalesce_wires(all_wires)

    all_vias: List[RoutedVia] = []
    for vlist in db.routed_vias.values():
        all_vias.extend(vlist)
    all_vias = deduplicate_vias(all_vias, db.rules)

    for w in all_wires:
        b = w.box
        polys.append(GdsPolygon.from_box(w.gds_layer, w.datatype, b.xmin, b.ymin, b.xmax, b.ymax))

    for v in all_vias:
        cb = v.cut_box
        lp = v.lower_pad
        up = v.upper_pad
        polys.append(GdsPolygon.from_box(v.lower_gds_layer, 0, lp.xmin, lp.ymin, lp.xmax, lp.ymax))
        polys.append(GdsPolygon.from_box(v.gds_layer, v.datatype, cb.xmin, cb.ymin, cb.xmax, cb.ymax))
        polys.append(GdsPolygon.from_box(v.upper_gds_layer, 0, up.xmin, up.ymin, up.xmax, up.ymax))

    return polys


def export_routing_artifacts(
    db: HierDB,
    summary: RoutingRunSummary,
    output_dir: str | Path,
    check_all_pin_shapes: bool = True,
) -> Dict[str, object]:
    """Write all GDSII and JSON outputs to `output_dir` and run independent verification."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    top = db.top_cell

    route_gds_path = out_dir / f"{top}.route.gds"
    wires_gds_path = out_dir / f"{top}.route_wires.gds"
    wires_json_path = out_dir / f"{top}.route_wires.json"
    summary_json_path = out_dir / "routing_summary.json"

    # 1. Merged <top>.route.gds (devices + post-placement + routed metal/vias + LVS labels)
    merged_polys = list(db.base_polygons) + list(db.post_place_polygons) + _routed_polygons(
        db, include_io_stripes=False
    )
    route_lib = GdsLibrary(
        name=f"{top}_LIB",
        user_units_per_dbu=0.001,
        meters_per_dbu=1e-9,
        cells={top: GdsCell(name=top, polygons=merged_polys, texts=list(db.lvs_labels))},
    )
    write_gds(route_lib, route_gds_path)

    # 2. Wires-only <top>.route_wires.gds (IO stripes + routed metal/vias + LVS labels)
    wires_only_polys = _routed_polygons(db, include_io_stripes=True)
    wires_lib = GdsLibrary(
        name=f"{top}_WIRES_LIB",
        user_units_per_dbu=0.001,
        meters_per_dbu=1e-9,
        cells={top: GdsCell(name=top, polygons=wires_only_polys, texts=list(db.lvs_labels))},
    )
    write_gds(wires_lib, wires_gds_path)

    # 3. Compact, deduplicated <top>.route_wires.json
    wires_payload: Dict[str, object] = {
        "top_cell": top,
        "unit_nm": 1,
        "rule_mode": summary.rule_mode,
        "nets": {},
        "labels": [
            {
                "name": t.string,
                "layer": t.layer,
                "x": t.position[0],
                "y": t.position[1],
            }
            for t in db.lvs_labels
        ],
    }
    nets_dict: Dict[str, object] = {}
    for net_name in sorted(db.nets.keys()):
        w_list = coalesce_wires(db.routed_wires.get(net_name, []))
        v_list = deduplicate_vias(db.routed_vias.get(net_name, []), db.rules)
        nets_dict[net_name] = {
            "wires": [
                {
                    "layer": w.layer_name,
                    "gds_layer": w.gds_layer,
                    "bbox": w.box.to_list(),
                }
                for w in w_list
            ],
            "vias": [
                {
                    "via": v.via_name,
                    "gds_layer": v.gds_layer,
                    "x": v.x,
                    "y": v.y,
                    "cut_bbox": v.cut_box.to_list(),
                    "lower_layer": v.lower_metal,
                    "lower_bbox": v.lower_pad.to_list(),
                    "upper_layer": v.upper_metal,
                    "upper_bbox": v.upper_pad.to_list(),
                }
                for v in v_list
            ],
        }
    wires_payload["nets"] = nets_dict
    wires_json_path.write_text(json.dumps(wires_payload, indent=2), encoding="utf-8")

    # 4. Structural GDS stream audit + independent 3D geometric connectivity/short verification
    route_gds_audit = audit_gds_file(route_gds_path)
    wires_gds_audit = audit_gds_file(wires_gds_path)
    geom_verify: GeometricVerificationReport = verify_routed_gds(
        route_gds_path, db, check_all_pin_shapes=check_all_pin_shapes
    )

    summary_payload: Dict[str, object] = {
        "top_cell": top,
        "rule_mode": summary.rule_mode,
        "iterations_used": summary.iterations_used,
        "multi_pin_nets_total": summary.multi_pin_nets_total,
        "multi_pin_nets_routed": summary.multi_pin_nets_routed,
        "single_pin_ports_labeled": summary.single_pin_ports_labeled,
        "total_wires": summary.total_wires,
        "total_vias": summary.total_vias,
        "total_wirelength_nm": summary.total_wirelength_nm,
        "files": {
            "route_gds": str(route_gds_path),
            "route_gds_bytes": route_gds_audit["bytes"],
            "route_wires_gds": str(wires_gds_path),
            "route_wires_gds_bytes": wires_gds_audit["bytes"],
            "route_wires_json": str(wires_json_path),
            "route_wires_json_bytes": wires_json_path.stat().st_size,
        },
        "gds_audit": {
            "route_gds": route_gds_audit,
            "route_wires_gds": wires_gds_audit,
        },
        "independent_geometric_verification": asdict(geom_verify),
        "net_records": {k: asdict(v) for k, v in summary.net_records.items()},
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
