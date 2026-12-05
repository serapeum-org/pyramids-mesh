"""I4/I5: pyramids-core's built-in reader already ingests D-Flow FM Fourier and restart output.

A D-Flow FM run writes, besides the ``*_map.nc`` field maps, a ``*_fou.nc`` Fourier-analysis file
and a ``*_rst.nc`` restart file. Both are ordinary UGRID NetCDF on the same mesh, so they need no
Delft3D driver code -- ``MeshDataset.read_file`` (no ``driver=``) reads them straight into a
``MeshDataset``. These characterisation tests pin that, so a regression upstream would surface
here. They run against two synthetic fixtures authored by
``tests/data/delft3d_fm/_make_fm_output_fixtures.py`` to the same FM UGRID conventions as
``fm2d_small_map.nc``.

The two shapes that distinguish these from a plain map, and that the tests therefore assert:
``*_fou.nc`` carries **static** (no time dimension) amplitude/phase fields on the faces, and
``*_rst.nc`` carries a **single-timestep** snapshot.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
from pyramids.netcdf.ugrid import Mesh2d, MeshDataset

_FM = Path(__file__).parent.parent.parent / "data" / "delft3d_fm"
_FOU = _FM / "fm2d_small_fou.nc"
_RST = _FM / "fm2d_small_rst.nc"


def test_builtin_reader_reads_fm_fourier_output_as_static_face_fields():
    """I4: a ``*_fou.nc`` reads as a Mesh2d with the Fourier amp/phase as static (no-time) fields.

    The amplitude and phase have no time dimension, so they come back ``has_time`` False with one
    value per face -- the built-in reader keeps a static face variable rather than dropping it or
    demanding a time axis.
    """
    ds = MeshDataset.read_file(str(_FOU))
    assert isinstance(ds.mesh, Mesh2d)
    assert ds.n_face == 4
    assert ds.epsg == 28992
    assert set(ds.variable_names) == {"mesh2d_fourier001_amp", "mesh2d_fourier001_phs"}
    amp = ds["mesh2d_fourier001_amp"]
    assert amp.has_time is False
    assert np.asarray(amp.data).shape == (4,)  # one static value per face, no time axis
    assert np.allclose(np.asarray(amp.data), [1.1, 2.2, 3.3, 4.4])


def test_builtin_reader_reads_fm_restart_single_timestep():
    """I5: a ``*_rst.nc`` restart reads as a Mesh2d with its single-timestep state snapshot."""
    ds = MeshDataset.read_file(str(_RST))
    assert isinstance(ds.mesh, Mesh2d)
    assert ds.n_face == 4
    assert ds.epsg == 28992
    assert set(ds.variable_names) == {"mesh2d_s1"}
    s1 = ds["mesh2d_s1"]
    assert s1.has_time is True
    assert np.asarray(s1.data).shape == (1, 4)  # (time=1, face)
    assert np.allclose(np.asarray(s1.data)[0], [0.1, 0.2, 0.3, 0.4])
