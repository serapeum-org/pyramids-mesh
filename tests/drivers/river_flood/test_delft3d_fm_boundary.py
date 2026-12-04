"""D4: the delft3d-1d driver declines 2-D/3-D D-Flow FM maps -- those are pyramids-core's job.

A pure 2-D/3-D D-Flow FM map has no 1D ``mesh_topology``, so the ``delft3d-1d`` driver declines it (ADR-0005 --
2-D/3-D UGRID reading belongs to pyramids-core's built-in reader, not this package). These characterise what
pyramids-core 0.84.0's built-in ``MeshDataset.read_file`` does with such a file, against two synthetic fixtures
authored to D-Flow FM UGRID conventions (``Mesh2d_*`` names, 1-based ``face_nodes``, ``mesh2d_*`` results over
time, a ``projected_coordinate_system`` grid-mapping, and for the 3-D case an ``ocean_sigma_coordinate`` layer).

Finding: 2-D maps read fully (mesh + results + CRS); a 3-D map's results are read with their
``(time, layer, face)`` shape but the vertical layer is **not modelled** (``n_volume`` is ``None``) -- tracked
upstream as pyramids-core#1743.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
from pyramids.netcdf.ugrid import Mesh2d, MeshDataset

from pyramids_mesh.drivers.river_flood.delft3d import DeltaresNetworkDriver

_FM = Path(__file__).parent.parent.parent / "data" / "delft3d_fm"
_FM2D = _FM / "fm2d_small_map.nc"
_FM3D = _FM / "fm3d_small_map.nc"


def test_delft3d_1d_declines_a_2d_fm_map():
    """The 1D driver does not claim a pure-2D FM map -- it carries no 1D topology."""
    assert DeltaresNetworkDriver().can_open(str(_FM2D)) is False


def test_delft3d_1d_declines_a_3d_fm_map():
    """The 1D driver does not claim a 3-D FM map either -- still no 1D topology."""
    assert DeltaresNetworkDriver().can_open(str(_FM3D)) is False


def test_builtin_reader_reads_a_2d_fm_map_with_results_and_crs():
    """pyramids-core's built-in reader reads a 2-D FM map: a ``Mesh2d`` + results + EPSG."""
    ds = MeshDataset.read_file(str(_FM2D))
    assert isinstance(ds.mesh, Mesh2d)
    assert (ds.n_node, ds.n_face) == (9, 4)
    assert ds.epsg == 28992
    assert "mesh2d_s1" in ds.variable_names
    assert np.asarray(ds["mesh2d_s1"].data).shape == (3, 4)  # (time, face)


def test_builtin_reader_carries_3d_results_but_does_not_model_the_layer():
    """A 3-D FM map's ``(time, layer, face)`` results are read, but the layer is not modelled.

    pyramids-core 0.84.0 reads ``mesh2d_sa1`` with its full ``(time, layer, face)`` shape, yet ``n_volume`` is
    ``None`` and the ``ocean_sigma_coordinate`` is not surfaced as a layer axis -- the vertical layering is a raw
    array axis, not a modelled 3-D volume. This is the D4 shortfall, reported as pyramids-core#1743.
    """
    ds = MeshDataset.read_file(str(_FM3D))
    assert isinstance(ds.mesh, Mesh2d)
    assert ds.epsg == 28992
    assert np.asarray(ds["mesh2d_sa1"].data).shape == (3, 4, 4)  # (time, layer, face)
    assert (
        ds.n_volume is None
    )  # the sigma layer is not modelled as a 3-D volume topology
