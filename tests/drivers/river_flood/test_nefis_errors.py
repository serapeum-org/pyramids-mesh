"""D6: the NEFIS reader's type resolution and its guards against malformed files.

These exercise the parser's error paths -- an important surface for a hand-written binary
reader -- using crafted ``.def``/``.dat`` pairs built from the fixture generator's primitives,
plus direct unit tests of the module-level dtype resolver.
"""

import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest

from pyramids_mesh.drivers.river_flood import _nefis
from pyramids_mesh.drivers.river_flood._nefis import NefisError, NefisFile, _dtype_of

_DATA = Path(__file__).parent.parent.parent / "data" / "delft3d4"


def _gen():
    """Import the (non-package) fixture generator for its NEFIS record primitives."""
    spec = importlib.util.spec_from_file_location(
        "_make_trim", _DATA / "_make_trim_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("type_name", "value_bytes", "expected"),
    [
        ("REAL", 4, np.float32),
        ("REAL", 8, np.float64),
        ("DOUBLE", 8, np.float64),
        ("INTEGER", 4, np.int32),
        ("INTEGER", 2, np.int16),
        ("INTEGER", 8, np.int64),
        ("LOGICAL", 4, np.int32),
        ("COMPLEX", 8, np.complex64),
        ("COMPLEX", 16, np.complex128),
        ("WHATEVER", 8, np.float64),  # unknown -> float by size
        ("WHATEVER", 4, np.float32),
    ],
)
def test_dtype_of_resolves_each_nefis_type(type_name, value_bytes, expected):
    """``_dtype_of`` maps every NEFIS type + value size to the right NumPy dtype."""
    assert _dtype_of(type_name, value_bytes) == np.dtype(expected)


def test_dtype_of_character_is_a_fixed_width_bytestring():
    """A ``CHARACTER`` element becomes a fixed-width byte string of its value size."""
    assert _dtype_of("CHARACTER", 16) == np.dtype(("S", 16))


def _write_def_dat(tmp_path, gen, *, elements, cells, groups, data):
    """Assemble a crafted ``.def``/``.dat`` pair and return its ``.dat`` path."""
    d = gen._Hashed("Deltares, NEFIS Definition File; 5.00.00", 3)
    for name, rec in elements:
        d.add(0, name, rec)
    for name, rec in cells:
        d.add(1, name, rec)
    for name, rec in groups:
        d.add(2, name, rec)
    def_path = tmp_path / "crafted.def"
    d.finish(def_path)
    t = gen._Hashed("Deltares, NEFIS Data File; 5.00.00", 1)
    for writer in data:
        writer(t)
    dat_path = tmp_path / "crafted.dat"
    t.finish(dat_path)
    return def_path, dat_path


def test_group_with_an_undefined_cell_is_skipped_by_groups_and_raises_on_read(tmp_path):
    """A group whose cell is not defined is skipped by ``groups()`` and raises on ``read()``."""
    gen = _gen()
    elements = [("V", gen._element("V", "REAL    ", 4, [1], "[ - ]"))]
    groups = [("g", gen._group("g", "no-such-cell", [1], [1]))]
    _, dat = _write_def_dat(
        tmp_path,
        gen,
        elements=elements,
        cells=[],
        groups=groups,
        data=[lambda t: gen._data_fixed(t, "g", b"\0" * 4)],
    )
    with NefisFile(_, dat) as nf:
        assert "g" not in nf.groups()  # skipped: its cell is undefined
        with pytest.raises(NefisError):
            nf.read("g", "V", 1)


def test_cell_with_an_undefined_element_raises_on_layout(tmp_path):
    """A cell listing an element that has no definition raises ``NefisError`` on read."""
    gen = _gen()
    elements = [("REAL1", gen._element("REAL1", "REAL    ", 4, [1], "[ - ]"))]
    cells = [("c", gen._cell("c", ["REAL1", "GHOST"], 8))]
    groups = [("g", gen._group("g", "c", [1], [1]))]
    _, dat = _write_def_dat(
        tmp_path,
        gen,
        elements=elements,
        cells=cells,
        groups=groups,
        data=[lambda t: gen._data_fixed(t, "g", b"\0" * 8)],
    )
    with NefisFile(_, dat) as nf:
        with pytest.raises(NefisError):
            nf.read("g", "REAL1", 1)  # the cell's sibling element GHOST is undefined


def test_an_empty_variable_group_reports_zero_records(tmp_path):
    """A variable group with no written index has ``n_record == 0`` and declines any read."""
    gen = _gen()
    elements = [("V", gen._element("V", "REAL    ", 4, [1], "[ - ]"))]
    cells = [("c", gen._cell("c", ["V"], 4))]
    groups = [("g", gen._group("g", "c", [0], [1]))]

    def empty_var(t):
        head = (
            struct.pack("<QQ", _nefis._NIL, 0)
            + b"       5"
            + gen._txt("g", 16)
            + gen._txt("g", 16)
            + b"\0" * 360
        )
        off = t.add(
            0,
            "g",
            head + struct.pack("<Q", 4) + struct.pack("<256Q", *([_nefis._NIL] * 256)),
        )
        struct.pack_into("<Q", t.buf, off + 8, 424 + 2048)

    _, dat = _write_def_dat(
        tmp_path, gen, elements=elements, cells=cells, groups=groups, data=[empty_var]
    )
    with NefisFile(_, dat) as nf:
        assert nf.groups()["g"]["n_record"] == 0
        with pytest.raises(IndexError):
            nf.read("g", "V", 1)


def test_wrong_index_arity_raises(tmp_path):
    """Passing the wrong number of indices for a group's dimensions raises ``IndexError``."""
    def_path = _DATA / "trim-synthetic.def"
    with NefisFile(def_path) as nf:
        with pytest.raises(IndexError):
            nf.read("map-const", "XCOR", (1, 1))  # map-const is one-dimensional


def test_a_definition_without_its_data_file_is_rejected(tmp_path):
    """A ``.def`` present but its ``.dat`` sibling missing is a ``NefisError``."""
    gen = _gen()
    def_path, dat_path = _write_def_dat(
        tmp_path,
        gen,
        elements=[("V", gen._element("V", "REAL    ", 4, [1], "[ - ]"))],
        cells=[("c", gen._cell("c", ["V"], 4))],
        groups=[("g", gen._group("g", "c", [1], [1]))],
        data=[lambda t: gen._data_fixed(t, "g", b"\0" * 4)],
    )
    dat_path.unlink()  # remove the .dat, keep the .def
    with pytest.raises(NefisError, match="data file not found"):
        NefisFile(def_path, dat_path)


def test_a_hash_collision_chain_is_followed(tmp_path):
    """Two element names landing in the same hash bucket are both recovered via the chain."""
    gen = _gen()
    # find two distinct 4-char names that collide in the 997-bucket element table
    import itertools
    import string

    names = ("".join(c) for c in itertools.product(string.ascii_uppercase, repeat=3))
    by_bucket: dict[int, str] = {}
    pair = None
    for name in names:
        bucket = gen._bucket(name)
        if bucket in by_bucket:
            pair = (by_bucket[bucket], name)
            break
        by_bucket[bucket] = name
    assert pair is not None, "no colliding pair found"
    elements = [(n, gen._element(n, "REAL    ", 4, [1], "[ - ]")) for n in pair]
    def_path, dat_path = _write_def_dat(
        tmp_path, gen, elements=elements, cells=[], groups=[], data=[]
    )
    with NefisFile(def_path, dat_path) as nf:
        assert pair[0] in nf.elements
        assert pair[1] in nf.elements


def test_reading_an_element_absent_from_the_group_raises(tmp_path):
    """Naming an element that is defined but not in the group's cell is a ``KeyError``."""
    def_path = _DATA / "trim-synthetic.def"
    with NefisFile(def_path) as nf:
        with pytest.raises(KeyError, match="not in group"):
            nf.read("map-info-series", "XCOR", 1)  # XCOR is defined, but in map-const


def test_a_scalar_element_reads_without_element_dimensions(tmp_path):
    """An element with no dimensions (ndim 0) reads back as a bare scalar array."""
    gen = _gen()
    def_path, dat_path = _write_def_dat(
        tmp_path,
        gen,
        elements=[("SCAL", gen._element("SCAL", "REAL    ", 4, [], "[ - ]"))],
        cells=[("c", gen._cell("c", ["SCAL"], 4))],
        groups=[("g", gen._group("g", "c", [1], [1]))],
        data=[lambda t: gen._data_fixed(t, "g", gen._fortran([3.5], "<f4"))],
    )
    with NefisFile(def_path, dat_path) as nf:
        value = nf.read("g", "SCAL", 1)
    assert value.shape == (1,)
    assert float(value.ravel()[0]) == 3.5
