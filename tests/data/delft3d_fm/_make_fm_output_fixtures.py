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

The point is to pin that ``pyramids-core``'s built-in UGRID reader already ingests both as a
``MeshDataset`` (they are ordinary UGRID NetCDF); no Delft3D driver code is needed. Written as
NetCDF-3 classic via ``scipy.io.netcdf_file``, matching the committed FM fixtures.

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


def _base(f: netcdf_file, *, with_time: bool) -> None:
    """Write the shared FM UGRID skeleton: a 9-node / 4-quad Mesh2d with topology and CRS."""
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
        f.createDimension("time", 1)
        t = f.createVariable("time", "f8", ("time",))
        t.standard_name = "time"
        t.units = "seconds since 2020-01-01 00:00:00"
        t[:] = [0.0]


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


if __name__ == "__main__":
    here = Path(__file__).parent
    write_fou(here / "fm2d_small_fou.nc")
    write_rst(here / "fm2d_small_rst.nc")
    print("wrote fm2d_small_fou.nc / fm2d_small_rst.nc")
