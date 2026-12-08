"""D6: the delft3d-4-map driver reads a Delft3D-4 NEFIS ``trim`` map file into a MeshDataset.

Delft3D-4 (FLOW) writes its map results to a NEFIS pair (``trim-*.dat`` + ``trim-*.def``). The
``delft3d-4-map`` driver reads the ``map-const`` curvilinear grid (``XCOR``/``YCOR``) into a
``Mesh2d`` -- dropping the inactive (0, 0) fill cells -- and attaches the time-varying 2-D
``map-series`` results (e.g. the water level ``S1``) as node variables, with the
``map-info-series`` timestamps as their time axis. The mesh model stays in pyramids-core
(ADR-0005); the NEFIS binary is decoded by the pure-Python reader in ``._nefis``. These tests
run against the committed synthetic ``trim-synthetic`` fixture; the reader + driver were also
validated against a real ``trim-mud`` pair during development.
"""

import pyramids  # noqa: F401  # isort:skip

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import Mesh2d, MeshDataset

from pyramids_mesh.drivers.river_flood.delft3d4 import Delft3D4MapDriver

_DATA = Path(__file__).parent.parent.parent / "data" / "delft3d4"
_TRIM = _DATA / "trim-synthetic.dat"
_TRIH = _DATA / "trih-synthetic.dat"


def _load_generator():
    """Import the (non-package) fixture generator ``_make_trim_fixture.py`` for variant writes."""
    spec = importlib.util.spec_from_file_location(
        "_make_trim", _DATA / "_make_trim_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_variant(tmp_path, **flags):
    """Write a trim variant with the generator's flags, returning its ``.dat`` path."""
    gen = _load_generator()
    dat = tmp_path / "trim-variant.dat"
    gen.write(tmp_path / "trim-variant.def", dat, **flags)
    return dat


def test_trim_reads_as_a_mesh2d_via_read_file():
    """``MeshDataset.read_file(driver="delft3d-4-map")`` builds the grid into a Mesh2d."""
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert isinstance(ds, MeshDataset)
    assert isinstance(ds.mesh, Mesh2d)
    # 3x4 grid points, one inactive corner cell dropped -> 11 nodes, 5 quad faces
    assert (ds.n_node, ds.n_face) == (11, 5)


def test_inactive_fill_cells_are_dropped():
    """No node sits at the Delft3D (0, 0) inactive-fill marker; the active region remains."""
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert int(((ds.mesh.node_x == 0) & (ds.mesh.node_y == 0)).sum()) == 0
    assert float(ds.mesh.node_x.min()) == 100.0
    assert float(ds.mesh.node_x.max()) == 400.0


def test_results_are_node_variables_over_time():
    """The ``S1`` map series comes back node-located with a two-step time axis and units."""
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert "S1" in ds.variable_names
    s1 = np.asarray(ds["S1"].data)
    assert s1.shape == (2, ds.n_node)  # (time, node)
    assert np.allclose(s1[0], -1.0)
    assert np.allclose(s1[1], -1.5)


def test_a_non_real_series_field_is_skipped():
    """A non-REAL map-series field is not a result and is skipped; REAL fields are kept.

    The synthetic map series carries ``S1`` (2-D REAL, kept), ``R1`` (3-D layered REAL, kept --
    see :func:`test_a_3d_layered_series_field_is_attached_with_a_layer_axis`) and ``KFU`` (a
    non-REAL integer field, skipped).
    """
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert "S1" in ds.variable_names
    assert "KFU" not in ds.variable_names  # non-REAL field skipped


def test_a_3d_layered_series_field_is_attached_with_a_layer_axis():
    """D8: a 3-D ``(NMAX, MMAX, KMAX)`` REAL map-series field attaches as ``(time, layer, node)``.

    ``R1`` is read onto the kept active nodes with its layer axis preserved: the dataset reports
    ``n_layer`` and the array is ``(n_time, n_layer, n_node)``. The fixture fills ``R1`` with
    ``1000*t + 100*k + flat_grid_index``, so the per-node deltas pin the time and layer axes and
    the layer-0/time-0 values pin the active-node selection (the inactive flat index 0 is dropped).
    """
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert "R1" in ds.variable_names
    assert ds.n_layer == 2
    r1 = np.asarray(ds["R1"].data)
    assert r1.shape == (2, 2, ds.n_node)  # (time, layer, node); n_node == 11
    assert ds["R1"].has_time is True
    # the 11 active grid points (flat 1..11) are selected; the inactive flat index 0 is dropped
    assert sorted(r1[0, 0].tolist()) == list(range(1, 12))
    assert np.allclose(
        r1[0, 1] - r1[0, 0], 100.0
    )  # layer axis: layer 1 == layer 0 + 100
    assert np.allclose(
        r1[1, 0] - r1[0, 0], 1000.0
    )  # time axis: step 1 == step 0 + 1000


def test_kcs_mask_rides_along_as_a_node_variable():
    """The ``KCS`` active mask is carried as a constant node variable on the kept nodes."""
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert "KCS" in ds.variable_names
    assert np.asarray(ds["KCS"].data).shape == (ds.n_node,)


def test_the_time_axis_comes_from_the_info_series():
    """The dataset's time axis is the ``map-info-series`` ITMAPC stamps, and ``S1`` is on it."""
    ds = MeshDataset.read_file(str(_TRIM), driver="delft3d-4-map")
    assert np.asarray(ds.time_values).tolist() == [3600.0, 7200.0]
    assert ds["S1"].has_time is True
    assert ds["S1"].n_time_steps == 2


def test_sniff_claims_a_trim_file_and_declines_others(tmp_path):
    """``_sniff`` claims a NEFIS ``.dat`` with a sibling ``.def`` and nothing else."""
    driver = Delft3D4MapDriver()
    assert driver.can_open(str(_TRIM)) is True
    # a NEFIS .dat with no sibling .def is not claimed
    lonely = tmp_path / "trim-lonely.dat"
    lonely.write_bytes(_TRIM.read_bytes())
    assert driver.can_open(str(lonely)) is False
    # a non-NEFIS file is not claimed
    plain = tmp_path / "plain.dat"
    plain.write_bytes(b"MESH2D\n1 2 3\n")
    (tmp_path / "plain.def").write_bytes(b"x")
    assert driver.can_open(str(plain)) is False


def test_sniff_on_an_unreadable_path_returns_false(tmp_path):
    """``_sniff`` returns False (not raises) when the path cannot be opened (e.g. a directory)."""
    # call _sniff directly: can_open screens non-files first, so this is the only way to reach
    # the open()-failed guard. Opening a directory raises OSError, which _sniff turns into False.
    assert Delft3D4MapDriver()._sniff(str(tmp_path)) is False


def test_a_trim_file_without_its_def_sibling_is_declined(tmp_path):
    """Reading a ``.dat`` whose ``.def`` sibling is missing raises a format error."""
    lonely = tmp_path / "trim-lonely.dat"
    lonely.write_bytes(_TRIM.read_bytes())
    with pytest.raises(FileFormatNotSupportedError, match="definition file"):
        Delft3D4MapDriver().read(str(lonely))


def test_a_history_file_without_a_grid_is_declined():
    """A NEFIS file with no ``map-const`` grid (a ``trih`` history file) is declined cleanly."""
    with pytest.raises(FileFormatNotSupportedError, match="curvilinear grid"):
        Delft3D4MapDriver().read(str(_TRIH))


def test_a_grid_only_trim_has_no_result_variables(tmp_path):
    """A trim with no ``map-series`` reads the grid with no result variables (just the mask)."""
    dat = _write_variant(tmp_path, with_series=False, with_time=False)
    ds = MeshDataset.read_file(str(dat), driver="delft3d-4-map")
    assert isinstance(ds.mesh, Mesh2d)
    assert "S1" not in ds.variable_names
    assert "KCS" in ds.variable_names


def test_results_without_an_info_series_fall_back_to_step_indices(tmp_path):
    """Without ``map-info-series`` the result keeps its records on a step-index time axis."""
    dat = _write_variant(tmp_path, with_time=False)
    ds = MeshDataset.read_file(str(dat), driver="delft3d-4-map")
    s1 = np.asarray(ds["S1"].data)
    assert s1.shape == (2, ds.n_node)  # still two records
    assert ds["S1"].has_time is True
    assert np.asarray(ds.time_values).tolist() == [
        0.0,
        1.0,
    ]  # step indices, no real stamps


def test_a_trim_without_a_mask_still_reads(tmp_path):
    """A trim with no ``KCS`` element reads the grid and results without a mask variable."""
    dat = _write_variant(tmp_path, with_mask=False)
    ds = MeshDataset.read_file(str(dat), driver="delft3d-4-map")
    assert "KCS" not in ds.variable_names
    assert "S1" in ds.variable_names
    # the inactive (0, 0) cell is still dropped -- the drop keys on the fill coordinate, not
    # on KCS -- so the active grid (11 nodes) reads the same with or without the mask
    assert ds.n_node == 11
