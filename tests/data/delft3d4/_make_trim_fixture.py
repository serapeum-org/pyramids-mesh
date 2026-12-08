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


def write_history(def_path: Path, dat_path: Path) -> None:
    """Write a minimal NEFIS pair with no ``map-const`` grid (a ``trih``-like history file).

    It is a valid NEFIS 5 file, so :meth:`Delft3D4MapDriver._sniff` claims it, but it has no
    curvilinear grid; the driver must decline it cleanly rather than crash.
    """
    d = _Hashed("Deltares, NEFIS Definition File; 5.00.00", 3)
    d.add(0, "ZWL", _element("ZWL", "REAL    ", 4, [2], "[   M   ]"))
    d.add(1, "his-cell", _cell("his-cell", ["ZWL"], 8))
    d.add(2, "his-series", _group("his-series", "his-cell", [0], [1]))
    d.finish(def_path)
    t = _Hashed("Deltares, NEFIS Data File; 5.00.00", 1)
    _data_var(t, "his-series", {1: _fortran(np.zeros(2, dtype=np.float32), "<f4")})
    t.finish(dat_path)


if __name__ == "__main__":
    here = Path(__file__).parent
    write(here / "trim-synthetic.def", here / "trim-synthetic.dat")
    write_history(here / "trih-synthetic.def", here / "trih-synthetic.dat")
    print("wrote trim-synthetic.def / .dat and trih-synthetic.def / .dat")
