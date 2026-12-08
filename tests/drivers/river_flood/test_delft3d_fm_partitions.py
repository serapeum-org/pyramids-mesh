"""I1: pyramids-core stitches D-Flow FM MPI-partitioned ``*_map.nc`` into one global mesh.

A D-Flow FM run on N MPI domains writes one ``*_NNNN_map.nc`` per domain, each holding that
domain's own faces plus duplicated *ghost* copies of its neighbours', tagged with a per-face
owning-domain variable (``mesh2d_flowelem_domain``) and a global cell id
(``mesh2d_flowelem_globalnr``). A pure FM map has no 1D topology, so the ``delft3d-1d`` driver
declines it and pyramids-core's built-in reader ingests each partition (ADR-0005);
``MeshDataset.combine_partitions`` (pyramids-core 0.87.0, issue #1762) stitches them -- dropping
ghosts via the owning-domain variable and fusing the seam nodes the partitions share.

No Delft3D driver code is needed, so this characterises that end-to-end path -- built-in read of
each partition, then ``combine_partitions`` -- against two synthetic partition fixtures authored
by ``tests/data/delft3d_fm/_make_fm_partition_fixtures.py`` (a 1x4 quad row split into two
domains with a one-face ghost layer and a shared seam).
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
from pyramids.netcdf.ugrid import Mesh2d, MeshDataset

_FM = Path(__file__).parent.parent.parent / "data" / "delft3d_fm"
_PART0 = _FM / "fm2d_part_0000_map.nc"
_PART1 = _FM / "fm2d_part_0001_map.nc"


def test_fm_mpi_partitions_combine_into_one_global_mesh():
    """I1: the two partitions read via the built-in reader and ``combine_partitions`` stitches them.

    Each partition reads as its own local Mesh2d (8 nodes, 3 faces: two owned plus one ghost).
    ``combine_partitions`` drops the ghost faces using ``mesh2d_flowelem_domain`` and fuses the
    shared seam nodes, giving the 4-face / 10-node global mesh -- strictly fewer than the 6 faces
    and 16 nodes a naive concatenation would give, which is what proves the ghost drop and seam
    fuse happened. Each per-face field value lands on the right global element: the global ids and
    the ``mesh2d_s1`` result (set to the global id) both come back as ``0, 1, 2, 3``.
    """
    p0 = MeshDataset.read_file(str(_PART0))  # built-in reader (no driver=)
    p1 = MeshDataset.read_file(str(_PART1))
    assert isinstance(p0.mesh, Mesh2d)
    assert (p0.n_node, p0.n_face) == (8, 3)  # 2 owned faces + 1 ghost
    assert (p1.n_node, p1.n_face) == (8, 3)
    assert np.asarray(p0["mesh2d_flowelem_domain"].data).tolist() == [0, 0, 1]
    assert np.asarray(p1["mesh2d_flowelem_domain"].data).tolist() == [0, 1, 1]

    whole = MeshDataset.combine_partitions([p0, p1])

    assert isinstance(whole.mesh, Mesh2d)
    assert whole.epsg == 28992
    # ghosts dropped (4 faces, not 3 + 3 = 6) and seam nodes fused (10 nodes, not 8 + 8 = 16)
    assert (whole.n_node, whole.n_face) == (10, 4)
    # one face per global id, and each field value landed on its global element
    assert sorted(
        np.asarray(whole["mesh2d_flowelem_globalnr"].data).ravel().tolist()
    ) == [
        0,
        1,
        2,
        3,
    ]
    assert sorted(np.asarray(whole["mesh2d_s1"].data).ravel().tolist()) == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]
