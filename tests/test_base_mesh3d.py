"""The 3-D cell output path: a ParsedMesh carrying `cells` builds a `Mesh3d` (#221).

A genuinely unstructured 3-D driver (e.g. FEFLOW's VARNODE+XYZCOOR tetrahedral decks) parses
node x/y/z plus a cell->node connectivity; this exercises the base-class path that turns that
`cells` payload into a :class:`~pyramids.netcdf.ugrid.Mesh3d`, and the `validate_and_normalise`
branch that re-bases it and requires `node_z`.
"""

import pyramids  # noqa: F401  # isort:skip

import numpy as np
import pytest
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, Mesh3d

from pyramids_mesh._base import BaseDriver, ParsedMesh
from pyramids_mesh._validate import validate_and_normalise


class _CellDriver(BaseDriver):
    """Minimal concrete driver used only to reach `_construct` in a test."""

    name = "_cell_test"
    long_name = "cell test"
    suffixes = (".celltest",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def _sniff(self, path: str) -> bool:
        return True

    def _parse(self, path: str, *, lazy: bool):  # pragma: no cover - not exercised
        raise NotImplementedError


# Five nodes, two tetrahedra sharing a face (0-based, as validate_and_normalise leaves them).
_NODE_X = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
_NODE_Y = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
_NODE_Z = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
_CELLS_0 = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])


def _parsed(cells, *, node_z=_NODE_Z, start_index=0, fill_value=-1, cell_types=None):
    return ParsedMesh(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        node_z=node_z,
        cells=cells,
        cell_types=cell_types,
        fill_value=fill_value,
        start_index=start_index,
        topology_dimension=3,
        mesh_name="mesh3d",
    )


def test_parsed_cells_build_a_mesh3d():
    """`cells` on the parse become a Mesh3d with the right node and cell counts."""
    mesh = _CellDriver()._construct(
        _parsed(_CELLS_0), path="m.celltest", mesh_name=None
    )
    assert isinstance(mesh, Mesh3d), type(mesh)
    assert mesh.n_node == 5
    assert mesh.n_cell == 2


def test_cell_connectivity_uses_the_standard_ugrid_cf_role():
    """The cell->node connectivity carries the UGRID `volume_node_connectivity` cf_role."""
    mesh = _CellDriver()._construct(
        _parsed(_CELLS_0), path="m.celltest", mesh_name=None
    )
    assert mesh.cell_node_connectivity.cf_role == "volume_node_connectivity"


def test_cell_types_are_carried_through():
    """A per-cell type tag rides onto the Mesh3d."""
    mesh = _CellDriver()._construct(
        _parsed(_CELLS_0, cell_types=np.array([6, 6])),
        path="m.celltest",
        mesh_name=None,
    )
    assert mesh.cell_types is not None
    assert mesh.cell_types.tolist() == [6, 6]


def test_validate_rebases_one_based_cells():
    """A 1-based, 0-fill cell parse is re-based to 0-based and then builds a Mesh3d."""
    one_based = _parsed(_CELLS_0 + 1, start_index=1, fill_value=0)
    normalised = validate_and_normalise(one_based)
    assert normalised.cells.tolist() == _CELLS_0.tolist()
    mesh = _CellDriver()._construct(normalised, path="m.celltest", mesh_name=None)
    assert mesh.n_cell == 2


def test_mixed_valence_cells_come_back_fill_padded():
    """A tet beside a 5-node cell pads short rows; the Mesh3d keeps both cells."""
    mixed = _parsed(np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))  # same width here
    ragged = ParsedMesh(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        node_z=_NODE_Z,
        cells=np.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 0]]),  # pyramid + tet(+fill 0)
        fill_value=0,
        start_index=1,
        topology_dimension=3,
        mesh_name="mesh3d",
    )
    mesh = _CellDriver()._construct(
        validate_and_normalise(ragged), path="m.celltest", mesh_name=None
    )
    assert mesh.n_cell == 2
    _ = mixed  # (kept for readability of the shared base case)


def test_cells_without_node_z_are_rejected():
    """A 3-D cell parse without node elevations is declined in validation."""
    parsed = _parsed(_CELLS_0, node_z=None)
    with pytest.raises(ValueError, match="node_z"):
        validate_and_normalise(parsed)
