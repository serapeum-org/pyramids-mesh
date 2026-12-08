"""Generate two tiny synthetic D-Flow FM MPI-partition ``*_map.nc`` fixtures.

A D-Flow FM run on N MPI domains writes one ``*_NNNN_map.nc`` per domain; each holds that
domain's own faces **plus** duplicated *ghost* copies of its neighbours', tagged with a
per-face owning-domain variable (``mesh2d_flowelem_domain``) and a global cell id
(``mesh2d_flowelem_globalnr``). ``MeshDataset.combine_partitions`` (pyramids-core 0.87.0,
#1762) stitches them back into one global mesh -- dropping ghosts via the owning-domain
variable and fusing the seam nodes the partitions share.

This writes a minimal two-domain split of a 1x4 row of quads (a 2x5 node grid, 4 faces):

    global faces:  F0 F1 | F2 F3        domain 0 owns F0, F1 ; domain 1 owns F2, F3
    seam:          the shared edge between F1 and F2 (the nodes at x = 2)

- ``fm2d_part_0000_map.nc`` (domain 0): faces F0, F1 (owned) + F2 (ghost of domain 1).
- ``fm2d_part_0001_map.nc`` (domain 1): faces F1 (ghost of domain 0) + F2, F3 (owned).

Each is ordinary FM UGRID NetCDF on its own local mesh, so pyramids-core's built-in reader
ingests it (the ``delft3d-1d`` driver declines a pure FM map). The per-face ``mesh2d_s1``
result is set to the global id so a test can confirm each field value lands on the right global
element. Written NetCDF-3 classic via ``scipy.io.netcdf_file``, matching the committed FM
fixtures.

Run from the repo to (re)generate the committed fixtures::

    python tests/data/delft3d_fm/_make_fm_partition_fixtures.py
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


def _write_partition(
    path: Path,
    node_x: np.ndarray,
    node_y: np.ndarray,
    faces: np.ndarray,
    domain: np.ndarray,
    globalnr: np.ndarray,
) -> None:
    """Write one FM-UGRID partition file: a Mesh2d plus the domain/globalnr face variables.

    Args:
        path: Output ``.nc`` path.
        node_x: Node x-coordinates, ``(n_node,)``.
        node_y: Node y-coordinates, ``(n_node,)``.
        faces: 1-based ``(n_face, 4)`` face-node connectivity.
        domain: Per-face owning-domain id, ``(n_face,)``.
        globalnr: Per-face global cell id, ``(n_face,)``.
    """
    f = netcdf_file(str(path), "w")
    f.Conventions = "CF-1.8 UGRID-1.0 Deltares-0.10"
    f.source = "Delft3D FM MPI partition (synthetic fixture)"
    f.createDimension("nmesh2d_node", node_x.size)
    f.createDimension("nmesh2d_face", faces.shape[0])
    f.createDimension("nmesh2d_face_nodes", 4)

    nx = f.createVariable("Mesh2d_node_x", "f8", ("nmesh2d_node",))
    nx.standard_name = "projection_x_coordinate"
    nx.units = "m"
    nx[:] = node_x.astype("f8")
    ny = f.createVariable("Mesh2d_node_y", "f8", ("nmesh2d_node",))
    ny.standard_name = "projection_y_coordinate"
    ny.units = "m"
    ny[:] = node_y.astype("f8")

    fn = f.createVariable(
        "Mesh2d_face_nodes", "i4", ("nmesh2d_face", "nmesh2d_face_nodes")
    )
    fn.cf_role = "face_node_connectivity"
    fn.start_index = np.int32(1)
    fn._FillValue = np.int32(-999)
    fn[:] = faces.astype("i4")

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

    dom = f.createVariable("mesh2d_flowelem_domain", "i4", ("nmesh2d_face",))
    dom.mesh = "Mesh2d"
    dom.location = "face"
    dom.long_name = "domain number of flow element"
    dom[:] = domain.astype("i4")

    gnr = f.createVariable("mesh2d_flowelem_globalnr", "i4", ("nmesh2d_face",))
    gnr.mesh = "Mesh2d"
    gnr.location = "face"
    gnr.long_name = "global flow element numbering"
    gnr[:] = globalnr.astype("i4")

    # A per-face result set to the global id, so a test can confirm each value lands on the
    # right global element after the ghosts are dropped and the seam is fused.
    s1 = f.createVariable("mesh2d_s1", "f8", ("nmesh2d_face",))
    s1.mesh = "Mesh2d"
    s1.location = "face"
    s1.standard_name = "sea_surface_height"
    s1.grid_mapping = "projected_coordinate_system"
    s1[:] = globalnr.astype("f8")
    f.close()


def write_partitions(domain0_path: Path, domain1_path: Path) -> None:
    """Write the two-domain FM partition pair to the given ``.nc`` paths."""
    # Domain 0: columns x = 0..3 (8 nodes), faces F0, F1 (owned) + F2 (ghost of domain 1).
    x0 = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype="f8")
    y0 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype="f8")
    faces0 = np.array([[1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7]])
    _write_partition(
        domain0_path,
        x0,
        y0,
        faces0,
        domain=np.array(
            [0, 0, 1]
        ),  # F0, F1 owned by domain 0; F2 is a ghost of domain 1
        globalnr=np.array([0, 1, 2]),
    )
    # Domain 1: columns x = 1..4 (8 nodes), faces F1 (ghost of domain 0) + F2, F3 (owned).
    x1 = np.array([1, 2, 3, 4, 1, 2, 3, 4], dtype="f8")
    y1 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype="f8")
    faces1 = np.array([[1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7]])
    _write_partition(
        domain1_path,
        x1,
        y1,
        faces1,
        domain=np.array(
            [0, 1, 1]
        ),  # F1 is a ghost of domain 0; F2, F3 owned by domain 1
        globalnr=np.array([1, 2, 3]),
    )


if __name__ == "__main__":
    here = Path(__file__).parent
    write_partitions(here / "fm2d_part_0000_map.nc", here / "fm2d_part_0001_map.nc")
    print("wrote fm2d_part_0000_map.nc / fm2d_part_0001_map.nc")
