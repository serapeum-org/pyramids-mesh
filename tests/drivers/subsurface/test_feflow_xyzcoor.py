"""FEFLOW XYZCOOR per-node coordinates (plan task 4).

Some decks store coordinates as one `x, y, z` row per node (`XYZCOOR`) rather than the flat
`COOR` stream. The reader parses those into scaled 3-D node coordinates for a representable
topology (e.g. a 3-D surface via `NODE`). A deck that pairs `VARNODE` with `XYZCOOR` and no
layering is an unstructured 3-D volume mesh (tetrahedra / mixed cells) with no faithful
representation yet (pyramids-core#1742); it is declined with a clear message.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader


def _reader(tmp_path, text: str) -> _FeflowReader:
    path = tmp_path / "xyz.fem"
    path.write_text(text)
    return _FeflowReader(str(path))


# A 3-D surface: two triangles over four nodes, coordinates as per-node XYZCOOR rows.
_SURFACE = (
    "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
    "DIMENS\n  4   2   3\nSCALE\n 1,0,1,0,1,0\n"
    "NODE\n 1 2 3\n 1 3 4\n"
    "XYZCOOR\n 0.0, 0.0, 10.0\n 1.0, 0.0, 11.0\n 1.0, 1.0, 12.0\n 0.0, 1.0, 13.0\nEND\n"
)


def test_parse_xyzcoor_reads_scaled_per_node_coordinates(tmp_path):
    """The per-node rows become x/y/z arrays with the SCALE transform applied."""
    reader = _reader(tmp_path, _SURFACE)
    scale = np.array([2.0, 0.0, 1.0, 0.0, 1.0, 100.0])  # x doubled, z offset by 100
    node_x, node_y, node_z = reader._parse_xyzcoor(
        reader._read_sections()["XYZCOOR"], 4, scale
    )
    assert node_x.tolist() == [0.0, 2.0, 2.0, 0.0]
    assert node_y.tolist() == [0.0, 0.0, 1.0, 1.0]
    assert node_z.tolist() == [110.0, 111.0, 112.0, 113.0]


def test_xyzcoor_surface_reads_through_the_driver_with_elevation(tmp_path):
    """A NODE + XYZCOOR surface reads as a 2-D mesh carrying node elevations."""
    parsed = _reader(tmp_path, _SURFACE).build()
    assert parsed.faces.shape == (2, 3)
    assert parsed.node_z is not None
    assert parsed.node_z.tolist() == [10.0, 11.0, 12.0, 13.0]


def test_varnode_xyzcoor_unstructured_deck_builds_cells(tmp_path):
    """A VARNODE + XYZCOOR tet deck is read as a 3-D cell parse (#221), not declined.

    (It used to decline citing pyramids-core#1742; 0.86.0's Mesh3d made it readable. The
    full Mesh3d read is covered in test_feflow_mesh3d.py.)
    """
    tet = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
        "DIMENS\n  4   1   0\nSCALE\n 1,0,1,0,1,0\n"
        "VARNODE\n 1 4 4\n 6 1 2 3 4\n"
        "XYZCOOR\n 0,0,0\n 1,0,0\n 0,1,0\n 0,0,1\nEND\n"
    )
    parsed = _reader(tmp_path, tet).build()
    assert parsed.cells.tolist() == [[1, 2, 3, 4]]
    assert parsed.faces is None
    assert parsed.topology_dimension == 3


def test_xyzcoor_row_count_mismatch_is_rejected(tmp_path):
    """XYZCOOR rows that disagree with the declared node count are declined."""
    reader = _reader(tmp_path, _SURFACE)
    scale = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    xyzcoor = reader._read_sections()["XYZCOOR"]
    with pytest.raises(FileFormatNotSupportedError, match="not the 7 declared"):
        reader._parse_xyzcoor(xyzcoor, 7, scale)


def test_xyzcoor_short_row_is_rejected(tmp_path):
    """A row with fewer than three coordinates is declined."""
    reader = _reader(tmp_path, _SURFACE)
    scale = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    with pytest.raises(FileFormatNotSupportedError, match="fewer than three"):
        reader._parse_xyzcoor(["1.0, 2.0"], 1, scale)


def test_xyzcoor_empty_section_is_rejected(tmp_path):
    """An empty XYZCOOR section is declined."""
    reader = _reader(tmp_path, _SURFACE)
    scale = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    with pytest.raises(FileFormatNotSupportedError, match="no XYZCOOR"):
        reader._parse_xyzcoor([], 4, scale)


def test_xyzcoor_non_numeric_row_is_rejected(tmp_path):
    """A non-numeric XYZCOOR row is declined."""
    reader = _reader(tmp_path, _SURFACE)
    scale = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    with pytest.raises(FileFormatNotSupportedError, match="non-numeric"):
        reader._parse_xyzcoor(["a, b, c"], 1, scale)
