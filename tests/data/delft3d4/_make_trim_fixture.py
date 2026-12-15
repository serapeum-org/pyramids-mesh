"""Generate a tiny synthetic Delft3D-4 NEFIS ``trim`` fixture (``.def`` + ``.dat``).

Real ``trim-*`` map files are megabytes; this writes a minimal NEFIS 5 little-endian pair with
the same structure a real file has -- a ``map-const`` group holding the curvilinear grid
(``XCOR``/``YCOR`` corner coordinates and the ``KCS`` active mask), a variable-dimension
``map-series`` group holding a water level ``S1`` per timestep, and a ``map-info-series`` group
holding the timestep stamps ``ITMAPC`` -- so the reader is exercised on the real layout. The
reader itself was validated during development against a real 1.8 MB ``trim-mud`` pair; this
fixture keeps CI self-contained.

Run from the repo to (re)generate the committed fixture::

    python tests/data/delft3d4/_make_trim_fixture.py

NEFIS 5 layout (little-endian, 8-byte addresses) -- see ``pyramids_mesh.drivers.river_flood._nefis``:
``.def`` = 60-byte header + uint64 length + 3 hash tables (elements, cells, groups) + records;
``.dat`` = header + length + 1 hash table (data groups) + records. A fixed group's data starts
at ``+416`` of its record; a variable group has a cell-size at ``+416`` and four nested
256-entry pointer tables from ``+424`` keyed by the 1-based index's bytes ``b3 b2 b1 b0``.
Element data is Fortran-ordered.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_NHASH = 997
_NIL = 0xFFFFFFFFFFFFFFFF

# Tiny curvilinear grid: NMAX rows x MMAX columns of corner points, KMAX vertical layers.
NMAX, MMAX = 3, 4
KMAX = 2
N_TIME = 2


def _bucket(name: str) -> int:
    """NEFIS hash bucket of a 16-char name (``sum of prod of each 4-char group`` mod 997)."""
    codes = [c + 1 for c in name.ljust(16).encode("ascii")[:16]]
    return (
        sum(int(np.prod(codes[4 * k : 4 * k + 4], dtype=object)) for k in range(4))
        % _NHASH
    )


def _txt(s: str, n: int) -> bytes:
    """Space-pad an ASCII string to ``n`` bytes."""
    return s.encode("ascii").ljust(n, b" ")


class _Hashed:
    """A NEFIS file under construction: a header, hash tables, and chained records."""

    def __init__(self, header: str, ntables: int) -> None:
        self.buf = bytearray(header.encode("ascii").ljust(59, b" ") + b"L" + b"\0" * 8)
        self.tables = [len(self.buf) + 8 * _NHASH * t for t in range(ntables)]
        self.buf += struct.pack(f"<{_NHASH * ntables}Q", *([_NIL] * _NHASH * ntables))
        self.last: dict[tuple[int, int], int] = {}

    def add(self, table: int, name: str, record: bytes) -> int:
        """Append a record and link it into ``table``'s bucket for ``name``."""
        off = len(self.buf)
        self.buf += record
        key = (table, _bucket(name))
        if key in self.last:
            struct.pack_into("<Q", self.buf, self.last[key], off)
        else:
            struct.pack_into("<Q", self.buf, self.tables[table] + 8 * key[1], off)
        self.last[key] = off
        return off

    def append(self, data: bytes) -> int:
        """Append raw bytes, returning their offset."""
        off = len(self.buf)
        self.buf += data
        return off

    def finish(self, path: Path) -> None:
        """Record the file length and write the file."""
        struct.pack_into("<Q", self.buf, 60, len(self.buf))
        path.write_bytes(bytes(self.buf))


def _element(
    name: str, typ: str, value_bytes: int, dims: list[int], unit: str
) -> bytes:
    """A 180-byte NEFIS element definition record body."""
    total = int(np.prod(dims)) * value_bytes
    padded = dims + [0] * (5 - len(dims))
    rec = (
        struct.pack("<QQ", _NIL, 180)
        + b"       1"
        + _txt(name, 16)
        + _txt(typ, 8)
        + struct.pack("<QI", total, value_bytes)
        + _txt("", 16)
        + _txt(unit, 16)
        + _txt("", 64)
        + struct.pack("<6I", len(dims), *padded)
    )
    assert len(rec) == 180
    return rec


def _cell(name: str, elements: list[str], cell_bytes: int) -> bytes:
    """A NEFIS cell definition record body (a named list of elements)."""
    return (
        struct.pack("<QQ", _NIL, 52 + 16 * len(elements))
        + b"       2"
        + _txt(name, 16)
        + struct.pack("<QI", cell_bytes, len(elements))
        + b"".join(_txt(e, 16) for e in elements)
    )


def _group(name: str, cell: str, dims: list[int], order: list[int]) -> bytes:
    """A NEFIS group definition record body (cell + dimensions + dimension order)."""
    nd = len(dims)
    return (
        struct.pack("<QQ", _NIL, 100)
        + b"       3"
        + _txt(name, 16)
        + _txt(cell, 16)
        + struct.pack("<11I", nd, *(dims + [0] * (5 - nd)), *(order + [0] * (5 - nd)))
    )


def _fortran(values: np.ndarray, dtype: str) -> bytes:
    """Column-major (Fortran) bytes of an array, as Delft3D stores them."""
    return np.asarray(values, dtype=dtype).tobytes(order="F")


def write(
    def_path: Path,
    dat_path: Path,
    *,
    with_mask: bool = True,
    with_series: bool = True,
    with_time: bool = True,
) -> None:
    """Write a synthetic ``trim`` ``.def``/``.dat`` pair to the two paths.

    The flags drop optional pieces to exercise the driver's branches: ``with_mask=False``
    omits the ``KCS`` mask, ``with_series=False`` omits the ``map-series`` results (grid only),
    and ``with_time=False`` omits the ``map-info-series`` timestamps.
    """
    # A rectangular curvilinear grid, offset from the origin so no active point sits at (0, 0)
    # -- Delft3D's inactive-fill marker. One corner is inactive: XCOR/YCOR 0 and KCS 0, exactly
    # as a real trim file marks points outside the model domain.
    xs = (np.arange(MMAX, dtype=np.float32) + 1) * 100.0  # 100, 200, 300, 400
    ys = (np.arange(NMAX, dtype=np.float32) + 1) * 50.0  # 50, 100, 150
    xcor = np.tile(xs, (NMAX, 1))  # (NMAX, MMAX)
    ycor = np.tile(ys[:, None], (1, MMAX))
    kcs = np.ones((NMAX, MMAX), dtype=np.int32)
    xcor[0, 0] = ycor[0, 0] = 0.0  # inactive fill
    kcs[0, 0] = 0
    s1 = [
        np.full((NMAX, MMAX), -1.0 - 0.5 * t, dtype=np.float32) for t in range(N_TIME)
    ]
    # KFU is a non-REAL (integer) map-series field the driver must SKIP. R1 is a 3-D layered
    # REAL field (dims include KMAX) the driver attaches as a layered variable (D8); its values
    # are distinct per (grid-point, layer, timestep) -- 1000*t + 100*k + flat_grid_index -- so a
    # reader test can pin the (time, layer, node) axis order and the active-node selection.
    kfu = np.ones((NMAX, MMAX), dtype=np.int32)
    _flat = np.arange(NMAX * MMAX, dtype=np.float32).reshape(NMAX, MMAX)
    r1 = [
        (
            1000.0 * t
            + 100.0 * np.arange(KMAX, dtype=np.float32)[None, None, :]
            + _flat[:, :, None]
        ).astype(np.float32)
        for t in range(N_TIME)
    ]
    itmapc = [np.array([3600 * (t + 1)], dtype=np.int32) for t in range(N_TIME)]

    const_elements = ["XCOR", "YCOR"] + (["KCS"] if with_mask else [])
    grid_bytes = NMAX * MMAX * 4

    # ---- .def ----
    d = _Hashed("Deltares, NEFIS Definition File; 5.00.00", 3)
    elements = [
        ("XCOR", "REAL    ", [NMAX, MMAX], "[   M   ]"),
        ("YCOR", "REAL    ", [NMAX, MMAX], "[   M   ]"),
    ]
    if with_mask:
        elements.append(("KCS", "INTEGER ", [NMAX, MMAX], "[   -   ]"))
    if with_series:
        elements.append(("S1", "REAL    ", [NMAX, MMAX], "[   M   ]"))
        elements.append(("KFU", "INTEGER ", [NMAX, MMAX], "[   -   ]"))
        elements.append(("R1", "REAL    ", [NMAX, MMAX, KMAX], "[ KG/M3 ]"))
    if with_time:
        elements.append(("ITMAPC", "INTEGER ", [1], "[   S   ]"))
    for name, typ, dims, unit in elements:
        d.add(0, name, _element(name, typ, 4, dims, unit))
    d.add(
        1,
        "const-cell",
        _cell("const-cell", const_elements, len(const_elements) * grid_bytes),
    )
    if with_series:
        series_elements = ["S1", "KFU", "R1"]
        series_bytes = grid_bytes + grid_bytes + grid_bytes * KMAX
        d.add(1, "series-cell", _cell("series-cell", series_elements, series_bytes))
    if with_time:
        d.add(1, "info-cell", _cell("info-cell", ["ITMAPC"], 4))
    d.add(2, "map-const", _group("map-const", "const-cell", [1], [1]))
    if with_series:
        d.add(2, "map-series", _group("map-series", "series-cell", [0], [1]))
    if with_time:
        d.add(2, "map-info-series", _group("map-info-series", "info-cell", [0], [1]))
    d.finish(def_path)

    # ---- .dat ----
    t = _Hashed("Deltares, NEFIS Data File; 5.00.00", 1)
    const = (
        _fortran(xcor, "<f4")
        + _fortran(ycor, "<f4")
        + (_fortran(kcs, "<i4") if with_mask else b"")
    )
    _data_fixed(t, "map-const", const)
    if with_series:
        blocks = {
            i + 1: _fortran(s1[i], "<f4")
            + _fortran(kfu, "<i4")
            + _fortran(r1[i], "<f4")
            for i in range(N_TIME)
        }
        _data_var(t, "map-series", blocks)
    if with_time:
        _data_var(
            t,
            "map-info-series",
            {i + 1: _fortran(itmapc[i], "<i4") for i in range(N_TIME)},
        )
    t.finish(dat_path)


def _data_fixed(t: _Hashed, name: str, payload: bytes) -> None:
    """Append a fixed-dimension data group (its single record holds ``payload``)."""
    head = (
        struct.pack("<QQ", _NIL, 0)
        + b"       4"
        + _txt(name, 16)
        + _txt(name, 16)
        + b"\0" * 360
    )
    assert len(head) == 416
    off = t.add(0, name, head + payload)
    struct.pack_into("<Q", t.buf, off + 8, 416 + len(payload))


def _data_var(t: _Hashed, name: str, blocks: dict[int, bytes]) -> None:
    """Append a variable-dimension data group with one block per 1-based index."""
    head = (
        struct.pack("<QQ", _NIL, 0)
        + b"       5"
        + _txt(name, 16)
        + _txt(name, 16)
        + b"\0" * 360
    )
    cell_bytes = len(next(iter(blocks.values())))
    off = t.add(
        0,
        name,
        head + struct.pack("<Q", cell_bytes) + struct.pack("<256Q", *([_NIL] * 256)),
    )
    struct.pack_into("<Q", t.buf, off + 8, 424 + 2048)
    tables: dict[tuple[int, ...], int] = {(): off + 424}
    for idx, block in sorted(blocks.items()):
        parts = [(idx >> (8 * k)) & 0xFF for k in range(4)]
        prefix: tuple[int, ...] = ()
        for level in (3, 2, 1):
            slot = tables[prefix] + 8 * parts[level]
            prefix = prefix + (parts[level],)
            if prefix not in tables:
                tables[prefix] = t.append(struct.pack("<256Q", *([_NIL] * 256)))
                struct.pack_into("<Q", t.buf, slot, tables[prefix])
        struct.pack_into("<Q", t.buf, tables[prefix] + 8 * parts[0], t.append(block))


# Tiny trih history: NOSTAT_H monitoring stations, NTRUV_H cross-sections, N_TIME_H records.
NOSTAT_H, NTRUV_H, N_TIME_H = 2, 1, 3
# Reference date / clock. Seconds at record i = ITHISC[i] * TUNIT * DT -> 0, 360, 720 s.
ITDATE_H = [20200101, 0]  # (YYYYMMDD, HHMMSS)
TUNIT_H, DT_H = 1.0, 60.0
ITHISC_H = [0, 6, 12]
# Station world coordinates XYSTAT -- Fortran (2, NOSTAT): row 0 = x, row 1 = y, per station.
XYSTAT_H = np.array([[10.0, 100.0], [20.0, 200.0]], dtype=np.float32)
NAMST_H = ["Station01", "Station02"]
# Cross-section endpoints XYTRA -- Fortran (4, NTRUV): (x1, y1, x2, y2) per transect.
XYTRA_H = np.array([[0.0], [0.0], [300.0], [150.0]], dtype=np.float32)
MNTRA_H = np.array([[1], [1], [4], [3]], dtype=np.int32)
NAMTRA_H = ["Transect1"]
# Station water level ZWL (NOSTAT,) and cross-section discharge CTR/FLTR (NTRUV,), distinct per
# (location, record) so a reader test can pin the (time, location) axis order and the mapping.
ZWL_H = [np.array([1.0 + t, 2.0 + t], dtype=np.float32) for t in range(N_TIME_H)]
CTR_H = [np.array([10.0 * (t + 1)], dtype=np.float32) for t in range(N_TIME_H)]
FLTR_H = [np.array([1000.0 * (t + 1)], dtype=np.float32) for t in range(N_TIME_H)]


def _names(values: list[str], width: int = 20) -> np.ndarray:
    """A fixed-width byte-string array, as NEFIS stores a CHARACTER element."""
    return np.array([v.encode("ascii").ljust(width) for v in values], dtype=f"S{width}")


def write_history(
    def_path: Path,
    dat_path: Path,
    *,
    with_stations: bool = True,
    with_sections: bool = True,
) -> None:
    """Write a faithful Delft3D-4 NEFIS ``trih`` history pair (``.def`` + ``.dat``).

    Mirrors the real ``trih`` layout (verified against the NEFIS 5 definition the OpenEarth-derived
    ``nefis2nc`` reads): a fixed ``his-const`` group of station / cross-section metadata, a
    variable ``his-info-series`` group of per-record time indices, and a variable ``his-series``
    group of the per-record station and cross-section series. It carries no ``map-const`` grid, so
    :meth:`Delft3D4MapDriver._sniff` still claims it but :meth:`Delft3D4MapDriver._parse` declines
    it, while the ``delft3d-4-his`` sampling driver reads it. Real ``trih`` files are megabytes;
    this keeps CI self-contained, the same way the ``trim`` fixture does.

    ``with_stations=False`` writes ``NOSTAT = 0`` and drops the station elements (a cross-sections
    only run); ``with_sections=False`` writes ``NTRUV = 0`` and drops the cross-section elements (a
    stations-only run). These exercise the driver's "no stations" / "no cross-sections" branches.
    """
    name_bytes = 20
    nostat = NOSTAT_H if with_stations else 0
    ntruv = NTRUV_H if with_sections else 0
    const_elements = [
        ("ITDATE", "INTEGER ", 4, [2], "[   -   ]"),
        ("TUNIT", "REAL    ", 4, [1], "[   S   ]"),
        ("DT", "REAL    ", 4, [1], "[   -   ]"),
        ("NOSTAT", "INTEGER ", 4, [1], "[   -   ]"),
        ("NTRUV", "INTEGER ", 4, [1], "[   -   ]"),
    ]
    const_payload = [
        _fortran(np.array(ITDATE_H, dtype=np.int32), "<i4"),
        _fortran(np.array([TUNIT_H], dtype=np.float32), "<f4"),
        _fortran(np.array([DT_H], dtype=np.float32), "<f4"),
        _fortran(np.array([nostat], dtype=np.int32), "<i4"),
        _fortran(np.array([ntruv], dtype=np.int32), "<i4"),
    ]
    series_elements: list[tuple] = []
    series_payload: list[list[bytes]] = [[] for _ in range(N_TIME_H)]
    if with_stations:
        const_elements += [
            ("XYSTAT", "REAL    ", 4, [2, NOSTAT_H], "[   M   ]"),
            ("NAMST", "CHARACTE", name_bytes, [NOSTAT_H], "[   -   ]"),
        ]
        const_payload += [_fortran(XYSTAT_H, "<f4"), _names(NAMST_H).tobytes(order="F")]
        series_elements.append(("ZWL", "REAL    ", 4, [NOSTAT_H], "[   M   ]"))
        for i in range(N_TIME_H):
            series_payload[i].append(_fortran(ZWL_H[i], "<f4"))
    if with_sections:
        const_elements += [
            ("MNTRA", "INTEGER ", 4, [4, NTRUV_H], "[   -   ]"),
            ("XYTRA", "REAL    ", 4, [4, NTRUV_H], "[   M   ]"),
            ("NAMTRA", "CHARACTE", name_bytes, [NTRUV_H], "[   -   ]"),
        ]
        const_payload += [
            _fortran(MNTRA_H, "<i4"),
            _fortran(XYTRA_H, "<f4"),
            _names(NAMTRA_H).tobytes(order="F"),
        ]
        series_elements += [
            ("CTR", "REAL    ", 4, [NTRUV_H], "[ M3/S  ]"),
            ("FLTR", "REAL    ", 4, [NTRUV_H], "[  M3   ]"),
        ]
        for i in range(N_TIME_H):
            series_payload[i] += [_fortran(CTR_H[i], "<f4"), _fortran(FLTR_H[i], "<f4")]
    const_bytes = sum(int(np.prod(dims)) * vb for _, _, vb, dims, _ in const_elements)
    series_bytes = sum(int(np.prod(dims)) * vb for _, _, vb, dims, _ in series_elements)

    # ---- .def ----
    d = _Hashed("Deltares, NEFIS Definition File; 5.00.00", 3)
    for name, typ, vb, dims, unit in const_elements + series_elements:
        d.add(0, name, _element(name, typ, vb, dims, unit))
    d.add(0, "ITHISC", _element("ITHISC", "INTEGER ", 4, [1], "[   -   ]"))
    d.add(
        1,
        "his-const-cell",
        _cell("his-const-cell", [e[0] for e in const_elements], const_bytes),
    )
    d.add(
        1,
        "his-series-cell",
        _cell("his-series-cell", [e[0] for e in series_elements], series_bytes),
    )
    d.add(1, "his-info-cell", _cell("his-info-cell", ["ITHISC"], 4))
    d.add(2, "his-const", _group("his-const", "his-const-cell", [1], [1]))
    d.add(2, "his-series", _group("his-series", "his-series-cell", [0], [1]))
    d.add(2, "his-info-series", _group("his-info-series", "his-info-cell", [0], [1]))
    d.finish(def_path)

    # ---- .dat ----
    t = _Hashed("Deltares, NEFIS Data File; 5.00.00", 1)
    _data_fixed(t, "his-const", b"".join(const_payload))
    _data_var(
        t,
        "his-series",
        {i + 1: b"".join(series_payload[i]) for i in range(N_TIME_H)},
    )
    _data_var(
        t,
        "his-info-series",
        {
            i + 1: _fortran(np.array([ITHISC_H[i]], dtype=np.int32), "<i4")
            for i in range(N_TIME_H)
        },
    )
    t.finish(dat_path)


if __name__ == "__main__":
    here = Path(__file__).parent
    write(here / "trim-synthetic.def", here / "trim-synthetic.dat")
    write_history(here / "trih-synthetic.def", here / "trih-synthetic.dat")
    print("wrote trim-synthetic.def / .dat and trih-synthetic.def / .dat")
