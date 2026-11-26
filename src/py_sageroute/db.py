"""Core geometric primitives, technology rules, and HierDB layout database."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .gds_io import GdsCell, GdsPolygon, GdsText


@dataclass(frozen=True)
class Box:
    """Axis-aligned integer rectangle in 1-nm database units (DBU)."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def __post_init__(self) -> None:
        if self.xmin > self.xmax or self.ymin > self.ymax:
            object.__setattr__(self, "xmin", min(self.xmin, self.xmax))
            object.__setattr__(self, "xmax", max(self.xmin, self.xmax))
            object.__setattr__(self, "ymin", min(self.ymin, self.ymax))
            object.__setattr__(self, "ymax", max(self.ymin, self.ymax))

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.xmin + self.xmax) // 2, (self.ymin + self.ymax) // 2)

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: int, y: int) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def contains_box(self, other: "Box") -> bool:
        return (
            self.xmin <= other.xmin
            and self.xmax >= other.xmax
            and self.ymin <= other.ymin
            and self.ymax >= other.ymax
        )

    def intersects(self, other: "Box", proper: bool = False) -> bool:
        """Return True if boxes touch/overlap (`proper=False`) or share positive area (`proper=True`)."""
        if proper:
            return (
                self.xmin < other.xmax
                and self.xmax > other.xmin
                and self.ymin < other.ymax
                and self.ymax > other.ymin
            )
        return (
            self.xmin <= other.xmax
            and self.xmax >= other.xmin
            and self.ymin <= other.ymax
            and self.ymax >= other.ymin
        )

    def gap_xy(self, other: "Box") -> Tuple[int, int]:
        """Return non-negative `(dx, dy)` edge-to-edge separation; `(0, 0)` if touching/overlapping."""
        dx = max(0, other.xmin - self.xmax, self.xmin - other.xmax)
        dy = max(0, other.ymin - self.ymax, self.ymin - other.ymax)
        return (dx, dy)

    def euclidean_distance(self, other: "Box") -> float:
        dx, dy = self.gap_xy(other)
        if dx == 0:
            return float(dy)
        if dy == 0:
            return float(dx)
        return math.hypot(dx, dy)

    def parallel_run_length(self, other: "Box") -> int:
        """Overlap length projected onto the axis perpendicular to their separation."""
        dx, dy = self.gap_xy(other)
        if dx > 0 and dy == 0:
            return max(0, min(self.ymax, other.ymax) - max(self.ymin, other.ymin))
        if dy > 0 and dx == 0:
            return max(0, min(self.xmax, other.xmax) - max(self.xmin, other.xmin))
        return 0

    def expanded(self, dx: int, dy: Optional[int] = None) -> "Box":
        ey = dx if dy is None else dy
        return Box(self.xmin - dx, self.ymin - ey, self.xmax + dx, self.ymax + ey)

    def to_list(self) -> List[int]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass(frozen=True)
class ViaRule:
    """Via cut and metal enclosure rules in nm."""

    name: str
    gds_layer: int
    datatype: int
    lower_metal: str
    upper_metal: str
    cut_w: int
    cut_h: int
    cut_spacing: int
    enc_lower_x: int
    enc_lower_y: int
    enc_upper_x: int
    enc_upper_y: int
    # Optional alternate directional enclosures (e.g., rotated EOL/side enclosure)
    alt_enc_lower: Tuple[Tuple[int, int], ...] = ()
    alt_enc_upper: Tuple[Tuple[int, int], ...] = ()


@dataclass
class DesignRules:
    """Technology rules normalized to integer 1-nm DBU."""

    unit_r: float
    unit_n: int
    mfg_grid_nm: int
    nw_od_nm: int
    np_od_nm: int
    od_w_nm: int
    w_via_nm: int
    sp_via_nm: int
    en_via_nm: int
    layer_map: Dict[str, int]
    gds_to_layer: Dict[int, str]
    layer_datatype: Dict[str, int]
    min_width_nm: Dict[str, int]
    spacing_nm: Dict[str, Dict[str, int]]
    text_layers: List[int]
    pmos_models: List[str]
    nmos_models: List[str]
    cap_models: List[str]
    res_models: List[str]
    routing_metals: List[str] = field(default_factory=list)
    routing_vias: List[str] = field(default_factory=list)
    via_rules: Dict[str, ViaRule] = field(default_factory=dict)
    prl_rules_nm: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    eol_rules_nm: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    rule_mode: str = "pdk-accurate"

    def snap(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(round(float(value) / g)) * g

    def snap_up(self, value: float | int) -> int:
        g = max(1, self.mfg_grid_nm)
        return int(math.ceil(float(value) / g - 1e-9)) * g

    def metal_spacing(self, layer_name: str, global_min_spacing: int) -> int:
        if self.rule_mode == "panda-compat":
            sp_tbl = self.spacing_nm.get(layer_name, {}).get(layer_name, global_min_spacing)
            return max(global_min_spacing, sp_tbl) if layer_name != "M6" else sp_tbl
        return self.spacing_nm.get(layer_name, {}).get(layer_name, 100)

    def text_layer_for_metal(self, metal_gds_layer: int) -> int:
        candidate = metal_gds_layer + 100
        if candidate in self.text_layers:
            return candidate
        return self.text_layers[0] if self.text_layers else candidate


@dataclass
class RouterConfig:
    """Shared PANDA / SAGERoute routing configuration (coordinates/widths in nm)."""

    cost_h: float = 1.0
    cost_v: float = 1.0
    cost_via: float = 800.0
    cost_bend: float = 500.0
    cost_obs: float = 1000.0
    history_cost: float = 800.0
    grid_step: int = 200
    big_grid_step: int = 1000
    rlayer_min: str = "M1"
    rlayer_max: str = "M6"
    rvia_min: str = "VIA1"
    rvia_max: str = "VIA5"
    power_wire_width: int = 240
    wire_width: int = 240
    min_spacing: int = 1500
    min_x: int = -30000
    min_y: int = -30000
    max_x: int = 60000
    max_y: int = 60000
    cost_max: float = 200000.0
    max_iterationp: int = 1
    max_iterations: int = 1
    gnd_net: str = "VSS"
    io_nets: List[str] = field(default_factory=lambda: ["VDD", "VSS"])
    lvs_pins: List[str] = field(default_factory=list)
    bus_names: List[str] = field(default_factory=list)
    cap_aware_nets: List[str] = field(default_factory=list)
    guard_ring_margin: int = 2000
    route_magnitude: int = 200
    symisland_is_vertical: bool = True
    technology_node: str = "T65"


@dataclass
class ElectricalConstraints:
    """Optional electrical constraint specification (`elec.json`)."""

    pin_currents_ma: Dict[str, float] = field(default_factory=dict)
    net_currents_ma: Dict[str, float] = field(default_factory=dict)
    ir_drop_v: Dict[str, float] = field(default_factory=dict)
    pair_ir_drop_v: List[Dict[str, object]] = field(default_factory=list)
    max_res_ohm: Dict[str, float] = field(default_factory=dict)
    max_cap_ff: Dict[str, float] = field(default_factory=dict)
    j_max_ma_per_um2: float = 5.0
    metal_thickness_um: Dict[str, float] = field(default_factory=dict)
    sheet_res_ohm_per_sq: Dict[str, float] = field(default_factory=dict)
    unit_cap_ff_per_um2: Dict[str, float] = field(default_factory=dict)
    max_width_nm: int = 2000


@dataclass
class PCellTemplate:
    """Flattened physical PCell template loaded from `pcells/<subckt>__<inst>.gds`."""

    cell_name: str
    instance_name: str
    model_name: str
    raw_bbox: Box
    polygons: List[GdsPolygon]
    texts: List[GdsText]
    # Port label -> list of raw boxes on (metal_layer_name, gds_layer)
    port_shapes_raw: Dict[str, List[Tuple[str, int, Box]]] = field(default_factory=dict)

    @property
    def raw_width(self) -> int:
        return self.raw_bbox.width

    @property
    def raw_height(self) -> int:
        return self.raw_bbox.height


def transform_point_panda(
    x_raw: int,
    y_raw: int,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Tuple[int, int]:
    """Exact PANDA 2D rigid transformation verified against `double_tail_comparator.gp.gds`.

    1. Normalize raw PCell coordinates to `[0, W] x [0, H]` via `(u, v) = (x_raw - xmin, y_raw - ymin)`.
    2. Apply horizontal mirror if `mirror_flag == 1`: `u1 = W - u`, `v1 = v`.
    3. Apply clockwise rotation `rotate_time in {0, 90, 180, 270}` preserving lower-left `(0, 0)`:
       - `0`:   `(u2, v2) = (u1, v1)`
       - `90`:  `(u2, v2) = (v1, W - u1)`
       - `180`: `(u2, v2) = (W - u1, H - v1)`
       - `270`: `(u2, v2) = (H - v1, u1)`
    4. Translate by `(placed_x, placed_y)`.
    """
    w = raw_bbox.width
    h = raw_bbox.height
    u = x_raw - raw_bbox.xmin
    v = y_raw - raw_bbox.ymin
    u1 = (w - u) if mirror_flag else u
    v1 = v
    rot = int(rotate_time) % 360
    if rot == 0:
        u2, v2 = u1, v1
    elif rot == 90:
        u2, v2 = v1, w - u1
    elif rot == 180:
        u2, v2 = w - u1, h - v1
    elif rot == 270:
        u2, v2 = h - v1, u1
    else:
        raise ValueError(f"Unsupported rotate_time={rotate_time}; expected 0, 90, 180, or 270")
    return (placed_x + u2, placed_y + v2)


def transform_box_panda(
    box_raw: Box,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> Box:
    p0 = transform_point_panda(box_raw.xmin, box_raw.ymin, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    p1 = transform_point_panda(box_raw.xmax, box_raw.ymax, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
    return Box(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))


def transform_polygon_panda(
    poly: GdsPolygon,
    raw_bbox: Box,
    placed_x: int,
    placed_y: int,
    rotate_time: int = 0,
    mirror_flag: int = 0,
) -> GdsPolygon:
    pts = tuple(
        transform_point_panda(px, py, raw_bbox, placed_x, placed_y, rotate_time, mirror_flag)
        for px, py in poly.points
    )
    return GdsPolygon(layer=poly.layer, datatype=poly.datatype, points=pts)


@dataclass
class PinShape:
    """Single physical metal box belonging to a logical `Pin`."""

    layer_name: str
    gds_layer: int
    box: Box


@dataclass
class Pin:
    """Hierarchical pin (`<subckt>_<inst>_<term_idx>` or IO/GR pin)."""

    idx: int
    name: str
    net_name: str
    instance_name: Optional[str] = None
    port_name: str = ""
    shapes: List[PinShape] = field(default_factory=list)
    is_io: bool = False
    is_guard_ring: bool = False
    current_ma: float = 0.0

    @property
    def center(self) -> Tuple[int, int]:
        if not self.shapes:
            return (0, 0)
        return self.shapes[0].box.center


@dataclass
class PlacedInstance:
    """Placed device/subcell instance in `HierDB`."""

    idx: int
    hier_name: str
    instance_name: str
    subckt_name: str
    model_name: str
    ports_by_index: List[Tuple[str, str]]  # [(port_label, hier_net_name), ...]
    params: Dict[str, str] = field(default_factory=dict)
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    rotate_time: int = 0
    mirror_flag: int = 0
    template: Optional[PCellTemplate] = None
    pin_indices: List[int] = field(default_factory=list)

    def physical_bbox(self) -> Box:
        if self.template is None:
            return Box(self.x, self.y, self.x + self.width, self.y + self.height)
        rot = int(self.rotate_time) % 360
        pw = self.template.raw_height if rot in (90, 270) else self.template.raw_width
        ph = self.template.raw_width if rot in (90, 270) else self.template.raw_height
        return Box(self.x, self.y, self.x + pw, self.y + ph)

    def transformed_polygons(self) -> List[GdsPolygon]:
        if self.template is None:
            return []
        return [
            transform_polygon_panda(
                p,
                self.template.raw_bbox,
                self.x,
                self.y,
                self.rotate_time,
                self.mirror_flag,
            )
            for p in self.template.polygons
        ]


@dataclass
class Net:
    """Routable electrical net in `HierDB`."""

    name: str
    pin_indices: List[int] = field(default_factory=list)
    is_power: bool = False
    is_ground: bool = False
    is_io: bool = False
    is_external_port: bool = False
    width_override_nm: Optional[int] = None


@dataclass
class SubCkt:
    """Parsed SPICE subcircuit definition."""

    name: str
    ports: List[str]
    instance_names: List[str] = field(default_factory=list)
    boundary: Optional[Box] = None
    depth: int = 0


@dataclass(frozen=True)
class RoutedWire:
    """Single deduplicated Manhattan routed metal rectangle."""

    net_name: str
    layer_name: str
    gds_layer: int
    datatype: int
    box: Box
    is_io_stripe: bool = False


@dataclass(frozen=True)
class RoutedVia:
    """Single deduplicated physical via instance (cut + lower/upper enclosure pads)."""

    net_name: str
    via_name: str
    gds_layer: int
    datatype: int
    x: int
    y: int
    cut_box: Box
    lower_metal: str
    lower_gds_layer: int
    lower_pad: Box
    upper_metal: str
    upper_gds_layer: int
    upper_pad: Box


@dataclass
class HierDB:
    """Complete hierarchical layout database for PANDA / SAGERoute routing."""

    top_cell: str
    rules: DesignRules
    config: RouterConfig
    subckts: Dict[str, SubCkt] = field(default_factory=dict)
    instances: Dict[str, PlacedInstance] = field(default_factory=dict)
    pins: Dict[int, Pin] = field(default_factory=dict)
    nets: Dict[str, Net] = field(default_factory=dict)
    symmetry_device_groups: Dict[str, Dict[str, str]] = field(default_factory=dict)
    normal_devices: Dict[str, List[str]] = field(default_factory=dict)
    symmetric_net_pairs: List[Tuple[str, str]] = field(default_factory=list)
    widen_nets: List[str] = field(default_factory=list)
    net_width_by_name: Dict[str, int] = field(default_factory=dict)
    elec: Optional[ElectricalConstraints] = None
    # Static post-placement shapes (devices + guard rings + power stripes)
    base_polygons: List[GdsPolygon] = field(default_factory=list)
    post_place_polygons: List[GdsPolygon] = field(default_factory=list)
    sensitive_boxes: List[Box] = field(default_factory=list)
    # Routed outputs
    routed_wires: Dict[str, List[RoutedWire]] = field(default_factory=dict)
    routed_vias: Dict[str, List[RoutedVia]] = field(default_factory=dict)
    lvs_labels: List[GdsText] = field(default_factory=list)

    def net_pins(self, net_name: str) -> List[Pin]:
        net = self.nets[net_name]
        return [self.pins[idx] for idx in net.pin_indices if idx in self.pins]

    def resolve_net_name(self, raw_name: str) -> str:
        if raw_name in self.nets:
            return raw_name
        prefixed = f"{self.top_cell}_{raw_name}"
        if prefixed in self.nets:
            return prefixed
        return raw_name

    def build_gp_cell(self) -> GdsCell:
        polys: List[GdsPolygon] = []
        for inst in sorted(self.instances.values(), key=lambda item: item.idx):
            polys.extend(inst.transformed_polygons())
        return GdsCell(name=self.top_cell, polygons=polys, texts=[])
