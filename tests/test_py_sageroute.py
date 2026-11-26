"""Unit and integration tests for py_sageroute (SAGERoute 1.0 & 2.0 reproduction)."""

from __future__ import annotations

from pathlib import Path

import pytest

from py_sageroute import (
    Box,
    DrcEngine,
    ElectricalConstraints,
    FakePinRequest,
    GdsCell,
    GdsLibrary,
    GdsPolygon,
    GdsText,
    Net,
    Pin,
    RouterConfig,
    audit_gds_file,
    build_current_weighted_steiner_tree,
    detect_bus_groups,
    parse_lef_json,
    parse_router_config,
    read_gds,
    route_bundled_bus,
    solve_lp_wire_sizing,
    solve_qp_boundary_fake_pins,
    write_gds,
)
from py_sageroute.cli import run_pipeline
from py_sageroute.db import PinShape
from py_sageroute.gds_io import GdsSref, float_to_ibm_hex, ibm_hex_to_float
from py_sageroute.steiner import compute_dummy_padding_count

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS_DIR = PROJECT_ROOT.parent / "inputs"
RETRY_DIR = PROJECT_ROOT.parent / "panda_n65_gds_retry_20261116T091130Z"


def _load_n65_rules(mode: str = "pdk-accurate"):
    return parse_lef_json(INPUTS_DIR / "lef.json", rule_mode=mode)


def test_gds_ibm_float_and_roundtrip(tmp_path: Path) -> None:
    for val in (0.0, 1e-3, 1e-9, -12.5, 1000.0):
        raw = float_to_ibm_hex(val)
        assert len(raw) == 8
        assert ibm_hex_to_float(raw) == pytest.approx(val, rel=1e-12)

    child = GdsCell(
        name="CHILD",
        polygons=[GdsPolygon.from_box(31, 0, 0, 0, 100, 200)],
        texts=[GdsText(layer=131, texttype=0, position=(50, 100), string="P1")],
    )
    top = GdsCell(
        name="TOP",
        polygons=[GdsPolygon.from_box(32, 0, -50, -50, 50, 50)],
        srefs=[GdsSref(sname="CHILD", position=(1000, 2000))],
    )
    lib = GdsLibrary(name="TEST_LIB", cells={"CHILD": child, "TOP": top})
    out_gds = tmp_path / "roundtrip.gds"
    write_gds(lib, out_gds)

    audit = audit_gds_file(out_gds)
    assert audit["endlib"] is True
    assert audit["bytes"] == audit["bytes_consumed"]
    assert audit["error"] is None

    reloaded = read_gds(out_gds)
    flat = reloaded.flatten_cell("TOP")
    assert len(flat.polygons) == 2
    assert len(flat.texts) == 1
    assert flat.texts[0].position == (1050, 2100)


def test_current_weighted_kary_steiner_tree() -> None:
    rules = _load_n65_rules()
    assert compute_dummy_padding_count(5, k=3) == 0
    assert compute_dummy_padding_count(4, k=3) == 1

    pins = [
        Pin(0, "io_vdd", "VDD", shapes=[PinShape("M6", 36, Box(0, 0, 100, 100))], is_io=True, current_ma=-2.2),
        Pin(1, "sink_heavy", "VDD", shapes=[PinShape("M1", 31, Box(2000, 0, 2100, 100))], current_ma=2.0),
        Pin(2, "sink_light_a", "VDD", shapes=[PinShape("M1", 31, Box(2000, 2000, 2100, 2100))], current_ma=0.1),
        Pin(3, "sink_light_b", "VDD", shapes=[PinShape("M1", 31, Box(2200, 2000, 2300, 2100))], current_ma=0.1),
    ]
    tree = build_current_weighted_steiner_tree("VDD", pins, rules=rules, k=3)
    assert tree.dummy_count == 1
    paths = tree.root_to_pin_paths()
    assert set(paths.keys()) == {0, 1, 2, 3}
    assert tree.total_wl_nm > 0


def test_lp_inverse_width_wire_sizing() -> None:
    rules = _load_n65_rules()
    cfg = RouterConfig()
    pins = [
        Pin(0, "src", "VDD", shapes=[PinShape("M2", 32, Box(0, 0, 100, 100))], is_io=True, current_ma=-0.6),
        Pin(1, "dst1", "VDD", shapes=[PinShape("M2", 32, Box(10000, 0, 10100, 100))], current_ma=0.3),
        Pin(2, "dst2", "VDD", shapes=[PinShape("M2", 32, Box(10000, 4000, 10100, 4100))], current_ma=0.3),
    ]
    net = Net(name="VDD", pin_indices=[0, 1, 2], is_power=True, is_io=True)
    tree = build_current_weighted_steiner_tree("VDD", pins, rules=rules, k=2)

    elec = ElectricalConstraints(
        ir_drop_v={"VDD": 0.005},
        pair_ir_drop_v=[{"net": "VDD", "pin_a": 1, "pin_b": 2, "max_diff_v": 0.002}],
        j_max_ma_per_um2=5.0,
        max_width_nm=2000,
    )
    res = solve_lp_wire_sizing(net, tree, rules, cfg, elec=elec, reference_layer="M2")
    assert res.feasible is True
    assert max(res.edge_widths_nm.values()) > rules.min_width_nm["M2"]
    assert all(w % rules.mfg_grid_nm == 0 for w in res.edge_widths_nm.values())

    # Verify EM infeasibility detection when current exceeds max_width_nm capacity
    elec_infeasible = ElectricalConstraints(j_max_ma_per_um2=0.1, max_width_nm=500)
    res_inf = solve_lp_wire_sizing(net, tree, rules, cfg, elec=elec_infeasible, reference_layer="M2")
    assert res_inf.feasible is False


def test_sageroute2_qp_fake_pins_and_bundled_bus() -> None:
    rules = _load_n65_rules()
    bbox = Box(0, 0, 4000, 3000)
    reqs = [
        FakePinRequest("n0", "sub0", internal_points=[(3500, 1480)], external_points=[(5000, 1500)]),
        FakePinRequest("n1", "sub0", internal_points=[(3500, 1500)], external_points=[(5000, 1510)]),
        FakePinRequest("n2", "sub0", internal_points=[(3500, 1520)], external_points=[(5000, 1520)]),
    ]
    assigned = solve_qp_boundary_fake_pins(bbox, reqs, rules, min_pitch_nm=250)
    assert len(assigned) == 3
    assert all(a.side == "right" and a.x == 4000 for a in assigned)
    ys = sorted(a.y for a in assigned)
    assert ys[1] - ys[0] >= 250
    assert ys[2] - ys[1] >= 250

    groups = detect_bus_groups(["D<0>", "D<1>", "D<2>", "double_tail_comparator_net0", "double_tail_comparator_net1"])
    assert len(groups) == 1
    assert groups[0].member_nets == ["D<0>", "D<1>", "D<2>"]
    wires, vias = route_bundled_bus(
        groups[0],
        {
            "D<0>": ((0, 0), (3000, 400)),
            "D<1>": ((0, 300), (3000, 700)),
            "D<2>": ((0, 600), (3000, 1000)),
        },
        rules,
    )
    assert set(wires.keys()) == {"D<0>", "D<1>", "D<2>"}
    assert all(len(vias[k]) == 2 for k in ("D<0>", "D<1>", "D<2>"))


def test_drc_prl_and_eol_spacing() -> None:
    rules = _load_n65_rules("pdk-accurate")
    cfg = parse_router_config(INPUTS_DIR / "allconfig.json")
    drc = DrcEngine(rules, cfg)

    wide_a = Box(0, 0, 500, 1000)
    wide_b = Box(620, 0, 1120, 1000)
    rtype, req_sp = drc.required_metal_spacing("M2", wide_a, wide_b)
    assert rtype == "prl_spacing"
    assert req_sp >= 160

    eol_a = Box(0, 0, 100, 600)
    eol_b = Box(0, 710, 100, 1310)
    rtype_eol, req_eol = drc.required_metal_spacing("M2", eol_a, eol_b)
    assert rtype_eol == "eol_spacing"
    assert req_eol >= 140


def test_n65_double_tail_comparator_end_to_end(tmp_path: Path) -> None:
    pp_gds = RETRY_DIR / "double_tail_comparator.pp.gds"
    gp_gds = RETRY_DIR / "double_tail_comparator.gp.gds"
    assert pp_gds.exists() and gp_gds.exists()

    out_dir = tmp_path / "n65_e2e"
    report = run_pipeline(
        [
            "--tech_json",
            str(INPUTS_DIR / "lef.json"),
            "--config_json",
            str(INPUTS_DIR / "allconfig.json"),
            "--netlist",
            str(INPUTS_DIR / "topology_clean.sp"),
            "--cell_gds_dir",
            str(INPUTS_DIR / "pcells"),
            "--sym_group_json",
            str(INPUTS_DIR / "multi_symmetric_group.json"),
            "--sym_net_json",
            str(INPUTS_DIR / "symmetric_net.json"),
            "--symmetry_json",
            str(INPUTS_DIR / "symmetry.json"),
            "--stdcell_json",
            str(INPUTS_DIR / "stdcell.json"),
            "--pp_gds",
            str(pp_gds),
            "--gp_gds",
            str(gp_gds),
            "--output_dir",
            str(out_dir),
            "--top_cell",
            "double_tail_comparator",
            "--rule-mode",
            "pdk-accurate",
        ]
    )

    assert report["multi_pin_nets_total"] == 9
    assert report["multi_pin_nets_routed"] == 9
    assert report["single_pin_ports_labeled"] == 3
    assert report["total_vias"] < 200

    iv = report["independent_geometric_verification"]
    assert iv["all_multi_pin_nets_connected"] is True
    assert iv["zero_inter_net_shorts"] is True
    assert iv["all_lvs_ports_labeled"] is True
    assert iv["open_nets"] == {}
    assert iv["shorted_net_pairs"] == []
