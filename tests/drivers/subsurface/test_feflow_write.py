"""FEFLOW classic-ASCII writer (plan task 8).

The driver declares ``write_mesh`` and serialises a 2-D surface mesh back to a ``.fem`` deck
(``PROBLEM:`` / ``CLASS`` / ``DIMENS`` / ``SCALE`` / ``NODE`` or ``VARNODE`` / ``COOR``), so a
read -> write -> read round-trip preserves the geometry. A 1-D network, an empty mesh, or a
layered/volume mesh is declined.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import FeflowDriver

_DISV = Path(__file__).parents[2] / "data" / "feflow" / "disv_nodes.fem"


def _read(path) -> MeshDataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MeshDataset.read_file(str(path), driver="feflow")


def test_round_trip_preserves_a_uniform_triangle_mesh(tmp_path):
    """Reading the committed triangle deck, writing it, and re-reading match exactly."""
    source = _read(_DISV)
    out = tmp_path / "round_trip.fem"
    source.io.to_file(str(out), driver="feflow")
    back = _read(out)
    np.testing.assert_allclose(back.mesh.node_x, source.mesh.node_x)
    np.testing.assert_allclose(back.mesh.node_y, source.mesh.node_y)
    np.testing.assert_array_equal(
        back.mesh.face_node_connectivity.data,
        source.mesh.face_node_connectivity.data,
    )


def test_round_trip_preserves_a_mixed_valence_mesh(tmp_path):
    """A triangle-plus-quad mesh round-trips through the VARNODE branch."""
    mixed = tmp_path / "mixed_in.fem"
    mixed.write_text(
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
        "DIMENS\n  5   2   0\nSCALE\n 1,0,1,0,1,0\n"
        "VARNODE\n 2 3 4\n 6 1 2 3\n 9 1 3 4 5\n"
        "COOR\n 0.0, 1.0, 1.0, 0.0, 2.0,  0.0, 0.0, 1.0, 1.0, 0.5\nEND\n"
    )
    source = _read(mixed)
    out = tmp_path / "mixed_out.fem"
    source.io.to_file(str(out), driver="feflow")
    back = _read(out)
    assert back.mesh.n_node == 5
    assert back.mesh.n_face == 2
    np.testing.assert_array_equal(
        back.mesh.face_node_connectivity.data,
        source.mesh.face_node_connectivity.data,
    )


def test_write_rejects_a_layered_volume_mesh(tmp_path):
    """A dataset carrying a volume topology is declined (no layered write)."""
    layered = tmp_path / "layered.fem"
    layered.write_text(
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 1 0 8 8 0 0\n"
        "DIMENS\n  6   1   6\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3 4 5 6\nCOOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-3\n -5.0\t 4-6\nEND\n"
    )
    source = _read(layered)
    assert source.volume_topology is not None
    out = str(tmp_path / "nope.fem")
    with pytest.raises(FileFormatNotSupportedError, match="volume topology"):
        source.io.to_file(out, driver="feflow")


def test_write_rejects_a_dataset_without_faces(tmp_path):
    """A mesh with no face connectivity (a 1-D network) is declined."""

    class _NoFaces:
        volume_topology = None
        mesh = type(
            "M", (), {"face_node_connectivity": type("C", (), {"data": None})()}
        )()

    driver = FeflowDriver()
    target = _NoFaces()
    out = str(tmp_path / "nope.fem")
    with pytest.raises(FileFormatNotSupportedError, match="no face connectivity"):
        driver.write(target, out)


def test_write_rejects_a_mesh_with_no_elements(tmp_path):
    """A face table that is entirely fill (no real elements) is declined."""

    conn = type("C", (), {"data": np.full((1, 3), -1, dtype=np.int64)})()
    mesh = type(
        "M",
        (),
        {
            "face_node_connectivity": conn,
            "node_x": np.array([0.0, 1.0, 0.0]),
            "node_y": np.array([0.0, 0.0, 1.0]),
            "node_z": None,
        },
    )()
    dataset = type("DS", (), {"volume_topology": None, "mesh": mesh})()
    driver = FeflowDriver()
    out = str(tmp_path / "nope.fem")
    with pytest.raises(FileFormatNotSupportedError, match="no element connectivity"):
        driver.write(dataset, out)
