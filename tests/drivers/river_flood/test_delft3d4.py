"""D5: the delft3d-4 driver reads a legacy Delft3D-4 RGFGRID curvilinear grid (.grd) into a Mesh2d.

Delft3D-4 (FLOW) is the structured/curvilinear predecessor of D-Flow FM. Its grid is an ASCII RGFGRID ``.grd``
file: a header (``Coordinate System``, grid sizes ``MMAX NMAX``) then the X then Y coordinates of the grid
points, row by row under ``ETA=`` keywords. This driver reads that curvilinear grid into an unstructured
``Mesh2d`` (every grid cell a quad face) -- the mesh modelling itself stays in pyramids-core (ADR-0005). NEFIS
``trim``/``trih`` RESULTS are a separate, binary concern and are not read here.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import Mesh2d, MeshDataset

from pyramids_mesh.drivers.river_flood.delft3d4 import Delft3D4GridDriver

_GRD = Path(__file__).parent.parent.parent / "data" / "delft3d4" / "synthetic_3x3.grd"


def test_grd_reads_as_a_mesh2d_via_the_driver_object():
    """``Delft3D4GridDriver().read`` builds a 3x3-point grid into a 9-node, 4-quad Mesh2d."""
    ds = Delft3D4GridDriver().read(str(_GRD))
    assert isinstance(ds, MeshDataset)
    assert isinstance(ds.mesh, Mesh2d)
    assert (ds.n_node, ds.n_face) == (9, 4)
    faces = ds.mesh.face_node_connectivity.data
    assert faces.shape == (4, 4)  # four quad cells
    # corner node of the grid is at the origin
    assert float(ds.mesh.node_x.min()) == 0.0
    assert float(ds.mesh.node_y.max()) == 200.0


def test_grd_reads_through_meshdataset_read_file():
    """The registered ``delft3d-4`` driver is reachable via ``MeshDataset.read_file``."""
    ds = MeshDataset.read_file(str(_GRD), driver="delft3d-4")
    assert isinstance(ds.mesh, Mesh2d)
    assert ds.n_face == 4


def test_can_open_claims_a_grd_and_declines_non_grd(tmp_path):
    """``can_open`` accepts a real RGFGRID header and declines a look-alike ``.grd``."""
    assert Delft3D4GridDriver().can_open(str(_GRD)) is True
    junk = tmp_path / "x.grd"
    junk.write_text("this is not a Delft3D grid\n")
    assert Delft3D4GridDriver().can_open(str(junk)) is False


def test_a_grd_with_too_few_coordinate_rows_is_declined(tmp_path):
    """A truncated ``.grd`` (fewer ETA rows than NMAX) is a format error, not a silent partial read."""
    bad = tmp_path / "short.grd"
    bad.write_text(
        "Coordinate System = Cartesian\n"
        "       3       3\n"
        "       0       0       0\n"
        " ETA=    1   0.0   1.0   2.0\n"
    )
    try:
        Delft3D4GridDriver().read(str(bad))
    except FileFormatNotSupportedError:
        pass
    else:  # pragma: no cover - the read must not succeed
        raise AssertionError("a truncated .grd must raise FileFormatNotSupportedError")


def _write(tmp_path, text, name="g.grd"):
    """Write ``text`` to a temp ``.grd`` and return its path string."""
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_sniff_declines_an_unreadable_path(tmp_path):
    """``_sniff`` returns False when the path cannot be opened (e.g. a directory)."""
    assert Delft3D4GridDriver()._sniff(str(tmp_path)) is False


def test_spherical_grid_is_tagged_epsg_4326(tmp_path):
    """A ``Coordinate System = Spherical`` grid is read in geographic coordinates (EPSG:4326)."""
    grd = (
        "Coordinate System = Spherical\n"
        "       2       2\n       0       0       0\n"
        " ETA=    1   4.0   5.0\n ETA=    2   4.0   5.0\n"
        " ETA=    1   51.0   51.0\n ETA=    2   52.0   52.0\n"
    )
    ds = Delft3D4GridDriver().read(_write(tmp_path, grd))
    assert ds.epsg == 4326
    assert ds.n_face == 1


def test_a_non_float_missing_value_is_ignored(tmp_path):
    """A ``Missing Value`` that is not a number is ignored, not fatal."""
    grd = (
        "Coordinate System = Cartesian\n"
        "Missing Value = none\n"
        "       2       2\n       0       0       0\n"
        " ETA=    1   0.0   1.0\n ETA=    2   0.0   1.0\n"
        " ETA=    1   0.0   0.0\n ETA=    2   1.0   1.0\n"
    )
    ds = Delft3D4GridDriver().read(_write(tmp_path, grd))
    assert ds.n_face == 1


def test_a_grd_without_grid_sizes_is_declined(tmp_path):
    """A ``.grd`` with the signature but no ``MMAX NMAX`` size line is a format error."""
    grd = "Coordinate System = Cartesian\n ETA=    1   0.0   1.0\n"
    path = _write(tmp_path, grd)
    with pytest.raises(FileFormatNotSupportedError, match="grid-size line"):
        Delft3D4GridDriver().read(path)


def test_a_non_numeric_coordinate_is_declined(tmp_path):
    """A non-numeric value inside an ``ETA=`` row is a format error, not a crash."""
    grd = (
        "Coordinate System = Cartesian\n"
        "       2       2\n       0       0       0\n"
        " ETA=    1   0.0   oops\n ETA=    2   0.0   1.0\n"
        " ETA=    1   0.0   0.0\n ETA=    2   1.0   1.0\n"
    )
    path = _write(tmp_path, grd)
    with pytest.raises(FileFormatNotSupportedError):
        Delft3D4GridDriver().read(path)


def test_an_eta_row_with_the_wrong_value_count_is_declined(tmp_path):
    """An ``ETA=`` row with the wrong number of values (not MMAX) is a format error."""
    grd = (
        "Coordinate System = Cartesian\n"
        "       2       2\n       0       0       0\n"
        " ETA=    1   0.0\n ETA=    2   0.0   1.0\n"
        " ETA=    1   0.0   0.0\n ETA=    2   1.0   1.0\n"
    )
    path = _write(tmp_path, grd)
    with pytest.raises(FileFormatNotSupportedError, match="values, expected"):
        Delft3D4GridDriver().read(path)


def test_a_cell_touching_a_missing_value_is_dropped(tmp_path):
    """A grid cell with any corner at the missing value is dropped (inactive grid area)."""
    grd = (
        "Coordinate System = Cartesian\n"
        "Missing Value = -999.0\n"
        "       3       2\n       0       0       0\n"
        " ETA=    1   0.0   100.0   200.0\n"
        " ETA=    2   0.0   100.0   -999.0\n"  # point (m=2, n=1) missing
        " ETA=    1   0.0   0.0   0.0\n"
        " ETA=    2   100.0   100.0   100.0\n"
    )
    ds = Delft3D4GridDriver().read(_write(tmp_path, grd))
    # the second of two cells touches the missing point and is dropped
    assert ds.n_face == 1
    # orphan nodes (the missing point and any node left unreferenced) are dropped too, so no
    # node survives carrying the -999 sentinel coordinate
    assert ds.n_node == 4
    assert -999.0 not in ds.mesh.node_x.tolist()
    assert -999.0 not in ds.mesh.node_y.tolist()
