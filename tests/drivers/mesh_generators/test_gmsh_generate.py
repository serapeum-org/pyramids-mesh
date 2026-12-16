"""Tests for ``generate_mesh`` — the Gmsh orchestration path (#252).

Meshing itself is Gmsh's job; ``generate_mesh`` only drives it (``write_geo`` -> Gmsh ->
``GmshDriver``). The engine is the PyPI ``gmsh`` wheel, pulled by the ``generate`` extra, so
this whole module is skipped when that extra is absent -- the same convention
``test_dfsu.py`` uses for ``mikeio``. The missing-engine behaviour is covered separately in
``test_gmsh.py`` (which needs no engine).
"""

import pyramids  # noqa: F401  # isort:skip

import pytest

pytest.importorskip("gmsh", reason="the generate extra (gmsh) is not installed")

from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402

from pyramids_mesh.drivers.mesh_generators.gmsh import generate_mesh  # noqa: E402

_UNIT_SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def test_generate_mesh_unit_square_produces_faces():
    """A unit square at cl=0.25 meshes to a real surface, not just its four corners."""
    dataset = generate_mesh(_UNIT_SQUARE, characteristic_length=0.25)
    assert isinstance(dataset, MeshDataset)
    assert dataset.mesh.n_face > 0
    # cl=0.25 over a unit square forces interior refinement, so there are more nodes than
    # the four boundary corners: the mesher actually created points.
    assert dataset.mesh.n_node > 4


def test_generate_mesh_from_bounding_box():
    """A (xmin, ymin, xmax, ymax) tuple is accepted and meshed like the equivalent ring."""
    dataset = generate_mesh((0.0, 0.0, 1.0, 1.0), characteristic_length=0.25)
    assert dataset.mesh.n_face > 0


def test_generate_mesh_with_interior_hole_omits_the_hole():
    """An interior hole leaves a void: no face centroid falls inside the hole."""
    hole = [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]
    dataset = generate_mesh(_UNIT_SQUARE, characteristic_length=0.15, holes=[hole])
    faces = dataset.mesh.face_node_connectivity.data
    node_x = dataset.mesh.node_x
    node_y = dataset.mesh.node_y
    for face in faces:
        members = [index for index in face if index >= 0]
        cx = node_x[members].mean()
        cy = node_y[members].mean()
        inside_hole = 0.4 < cx < 0.6 and 0.4 < cy < 0.6
        assert not inside_hole, (cx, cy)


def test_generate_mesh_applies_epsg():
    """When epsg is given it is stamped on the result (Gmsh carries no CRS of its own)."""
    dataset = generate_mesh(_UNIT_SQUARE, characteristic_length=0.5, epsg=4326)
    assert dataset.epsg == 4326
