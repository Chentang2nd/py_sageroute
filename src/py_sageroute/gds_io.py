"""Binary GDSII stream reader, writer, and structural record auditor.

Implements the GDSII Stream Format (v6.0) directly in Python with exact
IBM System/360 hexadecimal floating-point conversion, 32-bit signed integer
DBU coordinates (1 DBU = 1 nm), BOUNDARY, PATH, TEXT, SREF flattening, and
byte-exact ENDLIB verification.
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# GDSII Record Type numbers
REC_HEADER = 0x00
REC_BGNLIB = 0x01
REC_LIBNAME = 0x02
REC_UNITS = 0x03
REC_ENDLIB = 0x04
REC_BGNSTR = 0x05
REC_STRNAME = 0x06
REC_ENDSTR = 0x07
REC_BOUNDARY = 0x08
REC_PATH = 0x09
REC_SREF = 0x0A
REC_AREF = 0x0B
REC_TEXT = 0x0C
REC_LAYER = 0x0D
REC_DATATYPE = 0x0E
REC_WIDTH = 0x0F
REC_XY = 0x10
REC_ENDEL = 0x11
REC_SNAME = 0x12
REC_COLROW = 0x13
REC_TEXTTYPE = 0x16
REC_PRESENTATION = 0x17
REC_STRING = 0x19
REC_STRANS = 0x1A
REC_MAG = 0x1B
REC_ANGLE = 0x1C
REC_PATHTYPE = 0x21

# GDSII Data Types
DT_NODATA = 0x00
DT_BITARRAY = 0x01
DT_INT2 = 0x02
DT_INT4 = 0x03
DT_REAL8 = 0x05
DT_ASCII = 0x06


def ibm_hex_to_float(raw: bytes) -> float:
    """Decode an 8-byte IBM System/360 excess-64 base-16 float to IEEE-754 float."""
    if len(raw) != 8:
        raise ValueError(f"Expected 8 bytes for GDS REAL8, got {len(raw)}")
    if raw == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (raw[0] & 0x80) else 1.0
    exponent = (raw[0] & 0x7F) - 64
    mantissa_int = int.from_bytes(raw[1:], byteorder="big", signed=False)
    if mantissa_int == 0:
        return 0.0
    mantissa = mantissa_int / float(1 << 56)
    return sign * mantissa * (16.0**exponent)


def float_to_ibm_hex(value: float) -> bytes:
    """Encode an IEEE-754 float into an 8-byte IBM System/360 base-16 float."""
    if value == 0.0:
        return b"\x00" * 8
    sign_bit = 0x80 if value < 0.0 else 0x00
    v = abs(float(value))
    # Find base-16 exponent such that 1/16 <= v / 16^exp < 1
    exp16 = int(math.floor(math.log(v, 16.0))) + 1
    mant = v / (16.0**exp16)
    while mant >= 1.0:
        mant /= 16.0
        exp16 += 1
    while mant < (1.0 / 16.0) and mant > 0.0:
        mant *= 16.0
        exp16 -= 1
    mant_int = int(round(mant * (1 << 56)))
    if mant_int >= (1 << 56):
        mant_int >>= 4
        exp16 += 1
    biased_exp = exp16 + 64
    if not (0 <= biased_exp <= 127):
        raise OverflowError(f"Value {value} out of GDSII REAL8 range")
    first_byte = sign_bit | (biased_exp & 0x7F)
    return bytes([first_byte]) + mant_int.to_bytes(7, byteorder="big", signed=False)


def _pack_record(rtype: int, dtype: int, payload: bytes = b"") -> bytes:
    if len(payload) % 2 == 1:
        payload = payload + b"\x00"
    total_len = 4 + len(payload)
    if total_len > 65534:
        raise ValueError(f"GDSII record length {total_len} exceeds 16-bit limit")
    return struct.pack(">HBB", total_len, rtype, dtype) + payload


def _pack_ascii(rtype: int, text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return _pack_record(rtype, DT_ASCII, raw)


def _pack_int2(rtype: int, values: Sequence[int]) -> bytes:
    return _pack_record(rtype, DT_INT2, struct.pack(">" + "h" * len(values), *values))


def _pack_int4(rtype: int, values: Sequence[int]) -> bytes:
    return _pack_record(rtype, DT_INT4, struct.pack(">" + "i" * len(values), *values))


@dataclass(frozen=True)
class GdsPolygon:
    """GDSII polygon with integer DBU coordinates (unclosed vertex ring stored)."""

    layer: int
    datatype: int
    points: Tuple[Tuple[int, int], ...]

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def from_box(layer: int, datatype: int, xmin: int, ymin: int, xmax: int, ymax: int) -> "GdsPolygon":
        x0, x1 = (xmin, xmax) if xmin <= xmax else (xmax, xmin)
        y0, y1 = (ymin, ymax) if ymin <= ymax else (ymax, ymin)
        return GdsPolygon(
            layer=int(layer),
            datatype=int(datatype),
            points=((int(x0), int(y0)), (int(x1), int(y0)), (int(x1), int(y1)), (int(x0), int(y1))),
        )


@dataclass(frozen=True)
class GdsText:
    """GDSII text label in integer DBU coordinates."""

    layer: int
    texttype: int
    position: Tuple[int, int]
    string: str
    presentation: int = 0
    strans: int = 0
    mag: Optional[float] = None
    angle: Optional[float] = None


@dataclass(frozen=True)
class GdsSref:
    """GDSII structure reference (SREF)."""

    sname: str
    position: Tuple[int, int]
    strans: int = 0
    mag: float = 1.0
    angle: float = 0.0


@dataclass
class GdsCell:
    """Single GDSII structure (cell)."""

    name: str
    polygons: List[GdsPolygon] = field(default_factory=list)
    texts: List[GdsText] = field(default_factory=list)
    srefs: List[GdsSref] = field(default_factory=list)

    def bounding_box(self) -> Optional[Tuple[int, int, int, int]]:
        if not self.polygons:
            return None
        xmins, ymins, xmaxs, ymaxs = [], [], [], []
        for poly in self.polygons:
            x0, y0, x1, y1 = poly.bbox
            xmins.append(x0)
            ymins.append(y0)
            xmaxs.append(x1)
            ymaxs.append(y1)
        return (min(xmins), min(ymins), max(xmaxs), max(ymaxs))


@dataclass
class GdsLibrary:
    """In-memory GDSII library."""

    name: str = "PY_SAGEROUTE_LIB"
    user_units_per_dbu: float = 0.001
    meters_per_dbu: float = 1e-9
    version: int = 600
    cells: Dict[str, GdsCell] = field(default_factory=dict)

    def top_cells(self) -> List[GdsCell]:
        referenced = {sref.sname for cell in self.cells.values() for sref in cell.srefs}
        tops = [cell for name, cell in self.cells.items() if name not in referenced]
        return tops if tops else list(self.cells.values())

    def flatten_cell(self, cell_name: str) -> GdsCell:
        """Return a flattened copy of `cell_name` resolving any SREFs recursively."""
        src = self.cells[cell_name]
        if not src.srefs:
            return GdsCell(
                name=src.name,
                polygons=list(src.polygons),
                texts=list(src.texts),
                srefs=[],
            )
        polys = list(src.polygons)
        texts = list(src.texts)
        for sref in src.srefs:
            if sref.sname not in self.cells:
                continue
            sub = self.flatten_cell(sref.sname)
            reflect_x = bool(sref.strans & 0x8000)  # GDS STRANS bit 0 (0x8000): reflect across X-axis (y -> -y)
            rad = math.radians(sref.angle)
            cos_a = round(math.cos(rad), 12)
            sin_a = round(math.sin(rad), 12)
            ox, oy = sref.position

            def _xf(pt: Tuple[int, int]) -> Tuple[int, int]:
                px, py = float(pt[0]), float(-pt[1] if reflect_x else pt[1])
                px *= sref.mag
                py *= sref.mag
                rx = px * cos_a - py * sin_a + ox
                ry = px * sin_a + py * cos_a + oy
                return (int(round(rx)), int(round(ry)))

            for p in sub.polygons:
                polys.append(GdsPolygon(layer=p.layer, datatype=p.datatype, points=tuple(_xf(pt) for pt in p.points)))
            for t in sub.texts:
                texts.append(
                    GdsText(
                        layer=t.layer,
                        texttype=t.texttype,
                        position=_xf(t.position),
                        string=t.string,
                        presentation=t.presentation,
                    )
                )
        return GdsCell(name=src.name, polygons=polys, texts=texts, srefs=[])


def _path_to_polygons(
    layer: int,
    datatype: int,
    pts: Sequence[Tuple[int, int]],
    width: int,
    pathtype: int = 0,
) -> List[GdsPolygon]:
    """Convert Manhattan/general GDS PATH records into closed GdsPolygons."""
    if len(pts) < 2 or width <= 0:
        return []
    half = width // 2
    ext = half if pathtype in (2,) else 0
    out: List[GdsPolygon] = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 == x1:
            ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
            out.append(GdsPolygon.from_box(layer, datatype, x0 - half, ymin - ext, x0 + (width - half), ymax + ext))
        elif y0 == y1:
            xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
            out.append(GdsPolygon.from_box(layer, datatype, xmin - ext, y0 - half, xmax + ext, y0 + (width - half)))
        else:
            dx = x1 - x0
            dy = y1 - y0
            length = math.hypot(dx, dy)
            nx = -dy / length * half
            ny = dx / length * half
            ring = (
                (int(round(x0 + nx)), int(round(y0 + ny))),
                (int(round(x1 + nx)), int(round(y1 + ny))),
                (int(round(x1 - nx)), int(round(y1 - ny))),
                (int(round(x0 - nx)), int(round(y0 - ny))),
            )
            out.append(GdsPolygon(layer=layer, datatype=datatype, points=ring))
    return out


def read_gds(path: str | Path) -> GdsLibrary:
    """Read a binary GDSII file into a `GdsLibrary`."""
    p = Path(path)
    data = p.read_bytes()
    n = len(data)
    if n < 4:
        raise ValueError(f"Invalid/empty GDSII file: {p}")

    lib = GdsLibrary()
    pos = 0
    cur_cell: Optional[GdsCell] = None
    elem_kind: Optional[str] = None
    elem_layer = 0
    elem_dt = 0
    elem_tt = 0
    elem_width = 0
    elem_pathtype = 0
    elem_pres = 0
    elem_strans = 0
    elem_mag: Optional[float] = None
    elem_angle: Optional[float] = None
    elem_xy: List[Tuple[int, int]] = []
    elem_str = ""
    elem_sname = ""
    saw_endlib = False

    while pos < n:
        if pos + 4 > n:
            raise ValueError(f"Truncated GDSII record header at byte {pos} in {p}")
        rec_len, rtype, dtype = struct.unpack(">HBB", data[pos : pos + 4])
        if rec_len < 4 or pos + rec_len > n:
            raise ValueError(f"Invalid GDSII record length {rec_len} at byte {pos} in {p}")
        payload = data[pos + 4 : pos + rec_len]
        pos += rec_len

        if rtype == REC_HEADER and len(payload) >= 2:
            lib.version = struct.unpack(">h", payload[:2])[0]
        elif rtype == REC_LIBNAME:
            lib.name = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rtype == REC_UNITS and len(payload) == 16:
            lib.user_units_per_dbu = ibm_hex_to_float(payload[:8])
            lib.meters_per_dbu = ibm_hex_to_float(payload[8:16])
        elif rtype == REC_BGNSTR:
            cur_cell = GdsCell(name="")
        elif rtype == REC_STRNAME and cur_cell is not None:
            cur_cell.name = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rtype == REC_ENDSTR and cur_cell is not None:
            lib.cells[cur_cell.name] = cur_cell
            cur_cell = None
        elif rtype == REC_BOUNDARY:
            elem_kind = "boundary"
            elem_layer = elem_dt = 0
            elem_xy = []
        elif rtype == REC_PATH:
            elem_kind = "path"
            elem_layer = elem_dt = elem_width = elem_pathtype = 0
            elem_xy = []
        elif rtype == REC_TEXT:
            elem_kind = "text"
            elem_layer = elem_tt = elem_pres = elem_strans = 0
            elem_mag = elem_angle = None
            elem_xy = []
            elem_str = ""
        elif rtype == REC_SREF:
            elem_kind = "sref"
            elem_strans = 0
            elem_mag = elem_angle = None
            elem_xy = []
            elem_sname = ""
        elif rtype == REC_AREF:
            elem_kind = "aref"
            elem_xy = []
        elif rtype == REC_LAYER and elem_kind is not None:
            elem_layer = struct.unpack(">h", payload[:2])[0]
        elif rtype == REC_DATATYPE and elem_kind is not None:
            elem_dt = struct.unpack(">h", payload[:2])[0]
        elif rtype == REC_TEXTTYPE and elem_kind is not None:
            elem_tt = struct.unpack(">h", payload[:2])[0]
        elif rtype == REC_WIDTH and elem_kind is not None:
            elem_width = struct.unpack(">i", payload[:4])[0]
        elif rtype == REC_PATHTYPE and elem_kind is not None:
            elem_pathtype = struct.unpack(">h", payload[:2])[0]
        elif rtype == REC_PRESENTATION and elem_kind is not None:
            elem_pres = struct.unpack(">H", payload[:2])[0]
        elif rtype == REC_STRANS and elem_kind is not None:
            elem_strans = struct.unpack(">H", payload[:2])[0]
        elif rtype == REC_MAG and elem_kind is not None:
            elem_mag = ibm_hex_to_float(payload[:8])
        elif rtype == REC_ANGLE and elem_kind is not None:
            elem_angle = ibm_hex_to_float(payload[:8])
        elif rtype == REC_XY and elem_kind is not None:
            count = len(payload) // 4
            ints = struct.unpack(">" + "i" * count, payload[: count * 4])
            elem_xy = list(zip(ints[0::2], ints[1::2]))
        elif rtype == REC_STRING and elem_kind is not None:
            elem_str = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rtype == REC_SNAME and elem_kind is not None:
            elem_sname = payload.rstrip(b"\x00").decode("ascii", errors="replace")
        elif rtype == REC_ENDEL:
            if cur_cell is not None and elem_kind is not None:
                if elem_kind == "boundary" and len(elem_xy) >= 3:
                    pts = elem_xy[:-1] if len(elem_xy) >= 4 and elem_xy[0] == elem_xy[-1] else elem_xy
                    cur_cell.polygons.append(
                        GdsPolygon(layer=elem_layer, datatype=elem_dt, points=tuple(pts))
                    )
                elif elem_kind == "path" and len(elem_xy) >= 2:
                    cur_cell.polygons.extend(
                        _path_to_polygons(elem_layer, elem_dt, elem_xy, elem_width, elem_pathtype)
                    )
                elif elem_kind == "text" and elem_xy:
                    cur_cell.texts.append(
                        GdsText(
                            layer=elem_layer,
                            texttype=elem_tt,
                            position=elem_xy[0],
                            string=elem_str,
                            presentation=elem_pres,
                            strans=elem_strans,
                            mag=elem_mag,
                            angle=elem_angle,
                        )
                    )
                elif elem_kind == "sref" and elem_xy:
                    cur_cell.srefs.append(
                        GdsSref(
                            sname=elem_sname,
                            position=elem_xy[0],
                            strans=elem_strans,
                            mag=1.0 if elem_mag is None else elem_mag,
                            angle=0.0 if elem_angle is None else elem_angle,
                        )
                    )
            elem_kind = None
        elif rtype == REC_ENDLIB:
            saw_endlib = True
            break

    if not saw_endlib:
        raise ValueError(f"GDSII file {p} missing ENDLIB record")
    return lib


def write_gds(lib: GdsLibrary, path: str | Path) -> Path:
    """Write a `GdsLibrary` to a valid binary GDSII stream file with `ENDLIB`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = (2026, 11, 25, 0, 0, 0, 2026, 11, 25, 0, 0, 0)

    chunks: List[bytes] = [
        _pack_int2(REC_HEADER, [lib.version]),
        _pack_int2(REC_BGNLIB, ts),
        _pack_ascii(REC_LIBNAME, lib.name or "PY_SAGEROUTE_LIB"),
        _pack_record(
            REC_UNITS,
            DT_REAL8,
            float_to_ibm_hex(lib.user_units_per_dbu) + float_to_ibm_hex(lib.meters_per_dbu),
        ),
    ]

    for cell in lib.cells.values():
        chunks.append(_pack_int2(REC_BGNSTR, ts))
        chunks.append(_pack_ascii(REC_STRNAME, cell.name))

        for poly in cell.polygons:
            if len(poly.points) < 3:
                continue
            pts = list(poly.points)
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            flat_xy: List[int] = []
            for x, y in pts:
                flat_xy.append(int(x))
                flat_xy.append(int(y))
            chunks.append(_pack_record(REC_BOUNDARY, DT_NODATA))
            chunks.append(_pack_int2(REC_LAYER, [int(poly.layer)]))
            chunks.append(_pack_int2(REC_DATATYPE, [int(poly.datatype)]))
            chunks.append(_pack_int4(REC_XY, flat_xy))
            chunks.append(_pack_record(REC_ENDEL, DT_NODATA))

        for sref in cell.srefs:
            chunks.append(_pack_record(REC_SREF, DT_NODATA))
            chunks.append(_pack_ascii(REC_SNAME, sref.sname))
            if sref.strans or sref.mag != 1.0 or sref.angle != 0.0:
                chunks.append(_pack_record(REC_STRANS, DT_BITARRAY, struct.pack(">H", sref.strans)))
                if sref.mag != 1.0:
                    chunks.append(_pack_record(REC_MAG, DT_REAL8, float_to_ibm_hex(sref.mag)))
                if sref.angle != 0.0:
                    chunks.append(_pack_record(REC_ANGLE, DT_REAL8, float_to_ibm_hex(sref.angle)))
            chunks.append(_pack_int4(REC_XY, [int(sref.position[0]), int(sref.position[1])]))
            chunks.append(_pack_record(REC_ENDEL, DT_NODATA))

        for txt in cell.texts:
            chunks.append(_pack_record(REC_TEXT, DT_NODATA))
            chunks.append(_pack_int2(REC_LAYER, [int(txt.layer)]))
            chunks.append(_pack_int2(REC_TEXTTYPE, [int(txt.texttype)]))
            if txt.presentation:
                chunks.append(_pack_record(REC_PRESENTATION, DT_BITARRAY, struct.pack(">H", txt.presentation)))
            if txt.strans or txt.mag is not None or txt.angle is not None:
                chunks.append(_pack_record(REC_STRANS, DT_BITARRAY, struct.pack(">H", txt.strans)))
                if txt.mag is not None:
                    chunks.append(_pack_record(REC_MAG, DT_REAL8, float_to_ibm_hex(txt.mag)))
                if txt.angle is not None:
                    chunks.append(_pack_record(REC_ANGLE, DT_REAL8, float_to_ibm_hex(txt.angle)))
            chunks.append(_pack_int4(REC_XY, [int(txt.position[0]), int(txt.position[1])]))
            chunks.append(_pack_ascii(REC_STRING, txt.string))
            chunks.append(_pack_record(REC_ENDEL, DT_NODATA))

        chunks.append(_pack_record(REC_ENDSTR, DT_NODATA))

    chunks.append(_pack_record(REC_ENDLIB, DT_NODATA))
    out_path.write_bytes(b"".join(chunks))
    return out_path


def audit_gds_file(path: str | Path) -> Dict[str, object]:
    """Perform a PANDA-compatible record-level structural audit of a GDSII file."""
    p = Path(path)
    data = p.read_bytes()
    n = len(data)
    pos = 0
    endlib = False
    boundary_count = 0
    path_count = 0
    text_count = 0
    layer_counts: Counter[str] = Counter()
    error: Optional[str] = None
    cur_layer: Optional[int] = None

    try:
        while pos < n:
            if pos + 4 > n:
                error = f"truncated_header_at_{pos}"
                break
            rec_len, rtype, _ = struct.unpack(">HBB", data[pos : pos + 4])
            if rec_len < 4 or pos + rec_len > n:
                error = f"invalid_record_len_{rec_len}_at_{pos}"
                break
            payload = data[pos + 4 : pos + rec_len]
            pos += rec_len
            if rtype == REC_BOUNDARY:
                boundary_count += 1
                cur_layer = None
            elif rtype == REC_PATH:
                path_count += 1
                cur_layer = None
            elif rtype == REC_TEXT:
                text_count += 1
                cur_layer = None
            elif rtype == REC_LAYER and len(payload) >= 2:
                cur_layer = struct.unpack(">h", payload[:2])[0]
                layer_counts[str(cur_layer)] += 1
            elif rtype == REC_ENDLIB:
                endlib = True
                break
    except Exception as exc:  # pragma: no cover - defensive
        error = str(exc)

    return {
        "bytes": n,
        "bytes_consumed": pos,
        "endlib": endlib and (pos == n) and (error is None),
        "error": error,
        "boundary_count": boundary_count,
        "path_count": path_count,
        "text_count": text_count,
        "layer_record_counts": dict(layer_counts),
    }
