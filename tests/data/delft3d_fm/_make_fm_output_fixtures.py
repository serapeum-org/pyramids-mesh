"""Generate tiny synthetic D-Flow FM ``*_fou.nc`` (Fourier) and ``*_rst.nc`` (restart) fixtures.

These mirror the mesh of ``fm2d_small_map.nc`` -- the same 9-node / 4-quad Mesh2d, the ``Mesh2d``
mesh-topology variable, 1-based ``Mesh2d_face_nodes`` and the ``projected_coordinate_system``
(EPSG:28992) -- and carry different result variables, so they exercise the two shapes a plain map
file does not (below). They deliberately omit the map fixture's cosmetic extras: the
``institution`` global attribute, and the result variable's ``coordinates`` attribute (which in
the map fixture dangles at non-existent ``Mesh2d_face_x``/``_y``); ``fou`` also has no ``time``
dimension.

- ``fm2d_small_fou.nc``: a Fourier-analysis output carries **static** (no time dimension)
  amplitude/phase fields on the faces (``mesh2d_fourier001_amp`` / ``_phs``).
- ``fm2d_small_rst.nc``: a restart carries a **single-timestep** state snapshot
  (``mesh2d_s1`` with ``time`` of length 1).
- ``fm3d_small_map.nc``: a 3-D map carries a layered field (``mesh2d_sa1``) over a sigma
  vertical coordinate (``mesh2d_layer_sigma``, ``standard_name: ocean_sigma_coordinate``), so
  the built-in reader surfaces ``MeshDataset.layer_coordinate`` and ``n_layer`` (pyramids-core
  0.86.0, #1750).

The point is to pin that ``pyramids-core``'s built-in UGRID reader already ingests each of these
as a ``MeshDataset`` (they are ordinary UGRID NetCDF); no Delft3D driver code is needed. Written
as NetCDF-3 classic via ``scipy.io.netcdf_file``, matching the committed FM fixtures.

Run from the repo to (re)generate the committed fixtures::

    python tests/data/delft3d_fm/_make_fm_output_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

# EPSG:28992 (Amersfoort / RD New) WKT, as the committed fm2d_small_map.nc carries it.
_WKT = (
    'PROJCS["Amersfoort / RD New",GEOGCS["Amersfoort",DATUM["Amersfoort",'
    'SPHEROID["Bessel 1841",6377397.155,299.1528128]],PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Oblique_Stereographic"],'
    'PARAMETER["latitude_of_origin",52.1561605556],PARAMETER["central_meridian",5.3876388889],'
    'PARAMETER["scale_factor",0.9999079],PARAMETER["false_easting",155000],'
    'PARAMETER["false_northing",463000],UNIT["metre",1],AUTHORITY["EPSG","28992"]]'
)


def _base(f: netcdf_file, *, with_time: bool, n_time: int = 1) -> None:
    """Write the shared FM UGRID skeleton: a 9-node / 4-quad Mesh2d with topology and CRS.

    When ``with_time`` is set, a ``time`` dimension of ``n_time`` steps is added (one step for
    the single-snapshot restart, more for a multi-step map).
    """
    f.Conventions = "CF-1.8 UGRID-1.0 Deltares-0.10"
    f.source = "Delft3D FM (synthetic fixture)"
    f.createDimension("nmesh2d_node", 9)
    f.createDimension("nmesh2d_face", 4)
    f.createDimension("nmesh2d_face_nodes", 4)

    nx = f.createVariable("Mesh2d_node_x", "f8", ("nmesh2d_node",))
    nx.standard_name = "projection_x_coordinate"
    nx.units = "m"
    nx[:] = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype="f8")
    ny = f.createVariable("Mesh2d_node_y", "f8", ("nmesh2d_node",))
    ny.standard_name = "projection_y_coordinate"
    ny.units = "m"
    ny[:] = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype="f8")

    fn = f.createVariable(
        "Mesh2d_face_nodes", "i4", ("nmesh2d_face", "nmesh2d_face_nodes")
    )
    fn.cf_role = "face_node_connectivity"
    fn.start_index = np.int32(1)
    fn._FillValue = np.int32(-999)
    fn[:] = np.array(
        [[1, 2, 5, 4], [2, 3, 6, 5], [4, 5, 8, 7], [5, 6, 9, 8]], dtype="i4"
    )

    mt = f.createVariable("Mesh2d", "i4", ())
    mt.cf_role = "mesh_topology"
    mt.topology_dimension = np.int32(2)
    mt.node_coordinates = "Mesh2d_node_x Mesh2d_node_y"
    mt.face_node_connectivity = "Mesh2d_face_nodes"
    mt.face_dimension = "nmesh2d_face"
    mt.node_dimension = "nmesh2d_node"
    mt.grid_mapping = "projected_coordinate_system"

    crs = f.createVariable("projected_coordinate_system", "i4", ())
    crs.epsg = np.int32(28992)
    crs.EPSG_code = "EPSG:28992"
    crs.grid_mapping_name = "Unknown projected"
    crs.crs_wkt = _WKT

    if with_time:
        f.createDimension("time", n_time)
        t = f.createVariable("time", "f8", ("time",))
        t.standard_name = "time"
        t.units = "seconds since 2020-01-01 00:00:00"
        t[:] = np.arange(n_time, dtype="f8") * 3600.0


def write_fou(path: Path) -> None:
    """Write a Fourier-output fixture: static (no-time) amplitude and phase on the faces."""
    f = netcdf_file(str(path), "w")
    _base(f, with_time=False)
    for name, std in (
        ("mesh2d_fourier001_amp", "sea_surface_height_amplitude"),
        ("mesh2d_fourier001_phs", "sea_surface_height_phase"),
    ):
        v = f.createVariable(name, "f8", ("nmesh2d_face",))
        v.mesh = "Mesh2d"
        v.location = "face"
        v.standard_name = std
        v.grid_mapping = "projected_coordinate_system"
        v[:] = np.array([1.1, 2.2, 3.3, 4.4], dtype="f8")
    f.close()


def write_rst(path: Path) -> None:
    """Write a restart fixture: a single-timestep state snapshot on the faces."""
    f = netcdf_file(str(path), "w")
    _base(f, with_time=True)
    v = f.createVariable("mesh2d_s1", "f8", ("time", "nmesh2d_face"))
    v.mesh = "Mesh2d"
    v.location = "face"
    v.standard_name = "sea_surface_height"
    v.grid_mapping = "projected_coordinate_system"
    v[:] = np.array([[0.1, 0.2, 0.3, 0.4]], dtype="f8")
    f.close()


def write_3d_map(path: Path) -> None:
    """Write a 3-D map fixture: a layered field over a sigma vertical coordinate.

    The map adds a ``nmesh2d_layer`` dimension and a ``mesh2d_layer_sigma`` coordinate whose
    ``standard_name`` is ``ocean_sigma_coordinate`` -- the CF marker ``pyramids-core`` 0.86.0
    scans for to surface :attr:`MeshDataset.layer_coordinate` (#1750). It carries a layered
    face field ``mesh2d_sa1`` shaped ``(time, nmesh2d_layer, nmesh2d_face)`` and a plain 2-D
    ``mesh2d_s1`` shaped ``(time, nmesh2d_face)``, so the built-in reader's uniform-layer model
    (``n_layer`` plus the layer coordinate) can be pinned. The three sizes are deliberately
    distinct -- ``time=2``, ``nmesh2d_layer=3``, ``nmesh2d_face=4`` -- and the layered field is
    filled with ``arange`` so a test can catch a transposed axis order, not just a wrong rank.
    """
    f = netcdf_file(str(path), "w")
    _base(f, with_time=True, n_time=2)
    f.createDimension("nmesh2d_layer", 3)

    sigma = f.createVariable("mesh2d_layer_sigma", "f8", ("nmesh2d_layer",))
    sigma.standard_name = "ocean_sigma_coordinate"
    sigma.positive = "up"
    sigma.formula_terms = "sigma: mesh2d_layer_sigma"
    sigma[:] = np.array([-0.2, -0.5, -0.8], dtype="f8")

    s1 = f.createVariable("mesh2d_s1", "f8", ("time", "nmesh2d_face"))
    s1.mesh = "Mesh2d"
    s1.location = "face"
    s1.standard_name = "sea_surface_height"
    s1.grid_mapping = "projected_coordinate_system"
    s1[:] = np.arange(2 * 4, dtype="f8").reshape(2, 4)

    sa1 = f.createVariable(
        "mesh2d_sa1", "f8", ("time", "nmesh2d_layer", "nmesh2d_face")
    )
    sa1.mesh = "Mesh2d"
    sa1.location = "face"
    sa1.standard_name = "sea_water_salinity"
    sa1.grid_mapping = "projected_coordinate_system"
    sa1[:] = np.arange(2 * 3 * 4, dtype="f8").reshape(2, 3, 4)
    f.close()


if __name__ == "__main__":
    here = Path(__file__).parent
    write_fou(here / "fm2d_small_fou.nc")
    write_rst(here / "fm2d_small_rst.nc")
    write_3d_map(here / "fm3d_small_map.nc")
    print("wrote fm2d_small_fou.nc / fm2d_small_rst.nc / fm3d_small_map.nc")
