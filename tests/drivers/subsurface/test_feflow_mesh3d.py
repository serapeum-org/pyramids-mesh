"""FEFLOW VARNODE+XYZCOOR unstructured 3-D decks → Mesh3d (#221).

A deck with `VARNODE` connectivity, per-node `XYZCOOR` coordinates and no layering is a
genuinely unstructured 3-D volume mesh (tetrahedra / mixed cells). pyramids-core 0.86.0
represents it as a `Mesh3d`, so the reader builds one instead of declining it.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

from pyramids.netcdf.ugrid import Mesh3d

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader

# A single tetrahedron: VARNODE (type 6, four nodes) + per-node XYZCOOR, no layering.
_TET = (
    "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
    "DIMENS\n  4   1   0\nSCALE\n 1,0,1,0,1,0\n"
    "VARNODE\n 1 4 4\n 6 1 2 3 4\n"
    "XYZCOOR\n 0,0,0\n 1,0,0\n 0,1,0\n 0,0,1\nEND\n"
)

# Two mixed cells: a 4-node tet and a 5-node pyramid over six nodes.
_MIXED = (
    "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
    "DIMENS\n  6   2   0\nSCALE\n 1,0,1,0,1,0\n"
    "VARNODE\n 2 4 5\n 6 1 2 3 4\n 7 1 2 3 4 5\n"
    "XYZCOOR\n 0,0,0\n 1,0,0\n 0,1,0\n 0,0,1\n 1,1,0\n 1,1,1\nEND\n"
)


def _reader(tmp_path, text: str) -> _FeflowReader:
    path = tmp_path / "cells.fem"
    path.write_text(text)
    return _FeflowReader(str(path))


def test_varnode_xyzcoor_builds_a_cells_parse(tmp_path):
    """The parse carries a 1-based cell->node connectivity, node_z, and no faces."""
    parsed = _reader(tmp_path, _TET).build()
    assert parsed.faces is None
    assert parsed.cells.tolist() == [[1, 2, 3, 4]]
    assert parsed.node_z.tolist() == [0.0, 0.0, 0.0, 1.0]
    assert parsed.topology_dimension == 3


def test_mixed_valence_cells_are_fill_padded(tmp_path):
    """A tet beside a pyramid comes back rectangular, the tet row fill-padded."""
    parsed = _reader(tmp_path, _MIXED).build()
    assert parsed.cells.shape == (2, 5)
    assert parsed.cells[0].tolist() == [1, 2, 3, 4, 0]  # 0 == _FILL
    assert parsed.cells[1].tolist() == [1, 2, 3, 4, 5]


def test_cell_types_come_from_the_varnode_element_codes(tmp_path):
    """The leading VARNODE token (FEFLOW element type) is kept as the per-cell type."""
    parsed = _reader(tmp_path, _MIXED).build()
    assert parsed.cell_types is not None
    assert parsed.cell_types.tolist() == [6, 7]  # tet code, pyramid code


def test_unstructured_deck_reads_as_a_mesh3d(tmp_path):
    """The full read returns a Mesh3d with the right node and cell counts."""
    path = tmp_path / "tet.fem"
    path.write_text(_TET)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mesh = Mesh3d.read_file(str(path), driver="feflow")
    assert isinstance(mesh, Mesh3d)
    assert mesh.n_node == 4
    assert mesh.n_cell == 1
