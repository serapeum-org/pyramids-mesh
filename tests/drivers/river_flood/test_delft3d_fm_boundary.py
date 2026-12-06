"""D4: the delft3d-1d driver declines 2-D/3-D D-Flow FM maps -- those are pyramids-core's job.

A pure 2-D/3-D D-Flow FM map has no 1D ``mesh_topology``, so the ``delft3d-1d`` driver declines it (ADR-0005 --
2-D/3-D UGRID reading belongs to pyramids-core's built-in reader, not this package). These characterise what
pyramids-core 0.84.0's built-in ``MeshDataset.read_file`` does with such a file, against two synthetic fixtures
authored to D-Flow FM UGRID conventions (``Mesh2d_*`` names, 1-based ``face_nodes``, ``mesh2d_*`` results over
time, a ``projected_coordinate_system`` grid-mapping, and for the 3-D case an ``ocean_sigma_coordinate`` layer).

Finding: 2-D maps read fully (mesh + results + CRS). A 3-D map's results read with their
``(time, layer, face)`` shape, and since pyramids-core 0.86.0 (#1750, which corrected and closed #1743) the
``ocean_sigma_coordinate`` layer is surfaced on ``MeshDataset.layer_coordinate`` with ``n_layer`` -- while
``n_volume`` stays ``None`` by design (that models a ragged per-column volume, not a uniform-layer map).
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


def test_builtin_reader_surfaces_the_3d_sigma_layer_coordinate():
    """D7: a 3-D FM map's ``(time, layer, face)`` results read, and the sigma layer is now surfaced.

    pyramids-core 0.86.0 (#1750) corrected and closed #1743: the ``ocean_sigma_coordinate`` layer-centre values
    are surfaced on ``MeshDataset.layer_coordinate`` and the uniform layer axis as ``n_layer`` (so ``isel_layer``
    etc. apply). ``n_volume`` stays ``None`` **by design** -- that models a *ragged* per-column volume topology,
    not a uniform-layer map -- which #1743 originally misdiagnosed as the gap. ``mesh2d_sa1`` keeps its full
    ``(time, layer, face)`` shape; the arange fill lets the value assertion catch a layer<->face transpose, not
    just a wrong rank. No Delft3D driver code is involved -- this characterises pyramids-core's built-in read.
    """
    ds = MeshDataset.read_file(str(_FM3D))
    assert isinstance(ds.mesh, Mesh2d)
    assert ds.epsg == 28992
    assert ds.n_layer == 4

    layer = ds.layer_coordinate
    assert layer is not None
    assert layer.standard_name == "ocean_sigma_coordinate"
    assert layer.positive == "up"
    assert np.allclose(np.asarray(layer.values), [-0.125, -0.375, -0.625, -0.875])

    sa1 = np.asarray(ds["mesh2d_sa1"].data)
    assert sa1.shape == (3, 4, 4)  # (time, layer, face)
    assert np.allclose(
        sa1, np.arange(3 * 4 * 4).reshape(3, 4, 4)
    )  # pins the axis order

    # n_volume is for a ragged per-column volume topology, not a uniform-layer map, so it
    # stays None here by design (the #1743 -> #1750 correction).
    assert ds.n_volume is None
