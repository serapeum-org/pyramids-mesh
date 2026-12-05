"""Tests for the DHI MIKE DFSU reader (D8), against a real committed sample.

DFSU is a proprietary DHI binary read through ``mikeio`` (the ``dhi`` extra); the whole
module is skipped when the extra is absent. The fixture is a genuine DFSU result committed
under ``tests/data/dhi/`` -- 535 nodes, 724 mixed triangle/quad elements, three items over
thirteen timesteps.
"""

import pyramids  # noqa: F401  # isort:skip

import pytest

pytest.importorskip("mikeio", reason="the dhi extra (mikeio) is not installed")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pyramids.base._errors import FileFormatNotSupportedError  # noqa: E402
from pyramids.netcdf.ugrid import MeshDataset  # noqa: E402

from pyramids_mesh.drivers.coastal_ocean.mike import DfsuDriver  # noqa: E402

_RESULTS = Path(__file__).parent.parent.parent / "data" / "dhi" / "OdenseHD2D.dfsu"
_LAYERED = Path(__file__).parent.parent.parent / "data" / "dhi" / "basin_3d.dfsu"


def _read():
    """Read the committed DFSU result."""
    return DfsuDriver().read(str(_RESULTS))


def test_reads_mesh_from_mikeio_geometry():
    """The geometry builds a 535-node, 724-element mesh."""
    mesh = _read().mesh
    assert mesh.n_node == 535
    assert mesh.n_face == 724


def test_element_table_is_zero_based_mixed_triangles_and_quads():
    """The 0-based element table pads triangles to the quad width with -1."""
    mesh = _read().mesh
    connectivity = mesh.face_node_connectivity
    assert connectivity.original_start_index == 0
    assert connectivity.data.shape == (724, 4)
    assert int(connectivity.data[connectivity.data != -1].min()) == 0
    assert int(connectivity.data.max()) == 534
    # a mix of triangles (one -1) and quads (none)
    assert bool((connectivity.data == -1).any())


def test_node_elevation_becomes_node_z():
    """The third node coordinate becomes a node-located node_z variable."""
    node_z = _read().get("node_z")
    assert node_z.location == "node"
    assert node_z.shape == (535,)


def test_item_is_face_located_over_time():
    """Each item is a face-located variable over time."""
    level = _read().get("Surface elevation")
    assert level.location == "face"
    assert level.shape == (13, 724)
    assert len(level.attributes["time_values"]) == 13
    # the time axis is seconds from the first step
    assert level.attributes["time_values"][0] == 0.0


def test_all_items_are_present():
    """Every DFSU item becomes a variable; node_z rides alongside."""
    names = _read().variable_names
    assert "Surface elevation" in names
    assert "Depth averaged U velocity" in names
    assert "Depth averaged V velocity" in names


def test_boundary_code_becomes_a_node_variable():
    """The geometry's per-node boundary code is carried as a node variable (D4)."""
    dataset = _read()
    assert "boundary_code" in dataset.variable_names
    code = dataset.get("boundary_code")
    assert code.location == "node"
    assert code.shape == (535,)
    # Odense's estuary mesh has internal nodes (code 0) and boundary nodes (code > 0).
    values = np.asarray(code.data)
    assert int(values.min()) == 0
    assert int(values.max()) > 0


def test_values_are_lazy():
    """A lazy read reports a source without loading the values."""
    level = _read().get("Surface elevation")
    assert level.has_data_source
    assert level._data is None
    assert level.data.shape == (13, 724)


def test_cell_centres_populate_face_xy():
    """The element centres become the face centres."""
    mesh = _read().mesh
    assert mesh.face_x is not None
    assert len(mesh.face_x) == 724


def test_dhi_projection_name_resolves_to_wgs84_utm():
    """Odense's bare ``UTM-33`` label resolves to WGS84 UTM-33 (EPSG:32633), with a warning (S1)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        dataset = _read()
    assert dataset.mesh.crs == 32633


def test_faces_are_counter_clockwise():
    """Every face comes back counter-clockwise."""
    mesh = _read().mesh
    for row in mesh.face_node_connectivity.data[:200]:
        vertices = row[row != -1]
        xs = mesh.node_x[vertices]
        ys = mesh.node_y[vertices]
        signed_area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
        if vertices.size >= 3:
            assert signed_area2 > 0


def test_reached_through_read_file():
    """A plain read_file dispatches to this driver by the .dfsu suffix."""
    dataset = MeshDataset.read_file(str(_RESULTS))
    assert dataset.mesh.n_node == 535


def test_sniff_declines_non_dfs(tmp_path):
    """can_open declines a file without the DFS binary tag."""
    driver = DfsuDriver()
    assert driver.can_open(str(_RESULTS)) is True

    junk = tmp_path / "fake.dfsu"
    junk.write_bytes(b"not a dfs file at all")
    assert driver.can_open(str(junk)) is False


def test_write_round_trips_a_2d_dfsu(tmp_path):
    """read -> write -> read preserves the mesh, items, values and projection (D5)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        before = _read()
    out = tmp_path / "out.dfsu"
    before.io.to_file(str(out), driver="dfsu")
    with pytest.warns(UserWarning, match="assuming WGS84"):
        after = DfsuDriver().read(str(out))

    assert (after.mesh.n_node, after.mesh.n_face) == (535, 724)
    for item in (
        "Surface elevation",
        "Depth averaged U velocity",
        "Depth averaged V velocity",
    ):
        assert item in after.variable_names
    # UTM-33 -> EPSG:32633 is written back and re-resolved
    assert after.mesh.crs == 32633
    # values survive the round trip (DFSU is single precision)
    np.testing.assert_allclose(
        np.asarray(after.get("Surface elevation").data),
        np.asarray(before.get("Surface elevation").data),
        rtol=1e-4,
        atol=1e-6,
        equal_nan=True,
    )
    # node_z and the per-node boundary code round-trip onto the geometry
    np.testing.assert_allclose(
        np.asarray(after.get("node_z").data),
        np.asarray(before.get("node_z").data),
        rtol=1e-4,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(after.get("boundary_code").data),
        np.asarray(before.get("boundary_code").data),
    )


def test_write_declares_capabilities():
    """The driver advertises the write capabilities (D5)."""
    assert {"write_mesh", "write_data"} <= DfsuDriver.capabilities


def test_write_without_faces_is_refused(tmp_path):
    """A dataset with no face connectivity cannot be written as a DFSU."""
    mesh = type("_Mesh", (), {"face_node_connectivity": None})()
    ds = type("_Dataset", (), {"mesh": mesh})()
    with pytest.raises(FileFormatNotSupportedError, match="no face connectivity"):
        DfsuDriver().write(ds, str(tmp_path / "out.dfsu"))


def test_write_without_face_variables_is_refused(tmp_path):
    """A frame-only mesh (only node variables) has no DFSU item, so writing is refused."""
    from pyramids_mesh.drivers.coastal_ocean.mike21 import Mike21Driver

    committed = Path(__file__).parent.parent.parent / "data" / "minimal.mesh"
    frame = Mike21Driver().read(
        str(committed)
    )  # node_z + boundary_code only, no face vars
    with pytest.raises(FileFormatNotSupportedError, match="no face-located variable"):
        DfsuDriver().write(frame, str(tmp_path / "out.dfsu"))


def test_write_layered_dataset_is_refused(tmp_path):
    """A layered 3-D dataset cannot be written: the writer handles the 2-D case only."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        layered = _read_layered()
    with pytest.raises(FileFormatNotSupportedError, match="layered"):
        DfsuDriver().write(layered, str(tmp_path / "out.dfsu"))


def test_non_mesh_dfs_is_a_format_error(tmp_path):
    """A .dfsu that mikeio cannot open as a mesh is a format error, not a crash."""
    # the DFS tag without a valid body: sniff passes, mikeio.open fails -> format error
    broken = tmp_path / "broken.dfsu"
    broken.write_bytes(b"DHI_DFS_ but truncated nonsense body")
    with pytest.raises(FileFormatNotSupportedError, match="could not be opened"):
        DfsuDriver().read(str(broken))


# --- uniform-sigma layered 3-D DFSU (D2') ------------------------------------------------

_N_LAYERS = 10
_N_SURFACE_ELEM = 174
_N_SURFACE_NODE = 122
_N_TIME = 3


def _read_layered():
    """Read the committed uniform-sigma layered 3-D basin DFSU."""
    return DfsuDriver().read(str(_LAYERED))


def test_layered_builds_the_2d_surface_mesh():
    """A uniform-sigma 3-D file reads as its 2-D horizontal surface mesh."""
    mesh = _read_layered().mesh
    assert mesh.n_node == _N_SURFACE_NODE
    assert mesh.n_face == _N_SURFACE_ELEM


def test_layered_items_carry_a_layer_axis():
    """Each item is face-located and shaped (time, n_layer, n_surface)."""
    velocity = _read_layered().get("U velocity")
    assert velocity.location == "face"
    assert velocity.shape == (_N_TIME, _N_LAYERS, _N_SURFACE_ELEM)
    assert velocity.data.shape == (_N_TIME, _N_LAYERS, _N_SURFACE_ELEM)


def test_layered_values_match_mikeios_layer_mapping():
    """The gathered layered values equal mikeio's own per-layer element slices.

    This pins the reshape: our (time, layer, surface) array must be exactly mikeio's flat
    3-D slab gathered through ``get_layer_elements`` for each layer, bottom to top.
    """
    import mikeio

    opened = mikeio.open(str(_LAYERED))
    raw = np.asarray(opened.read(items=["U velocity"])[0].values, dtype=np.float64)
    geometry = opened.geometry
    expected = np.stack(
        [
            raw[:, np.asarray(geometry.get_layer_elements(layer))]
            for layer in range(geometry.n_layers)
        ],
        axis=1,
    )
    got = np.asarray(_read_layered().get("U velocity").data, dtype=np.float64)
    np.testing.assert_allclose(got, expected)


def test_layered_surface_faces_align_with_the_layer_gather():
    """The surface faces line up column-for-column with the layer-element gather.

    The values are gathered per layer through ``get_layer_elements``, while the mesh faces
    come from ``geometry2d``; data lands on the right face only if the two share an order.
    Assert it independently: the dataset's face centres must equal the horizontal centres
    of the bottom layer's 3-D elements, in the same order. Pinning only to mikeio's own
    gather (the test above) would let a future mikeio ordering change regress silently.
    """
    import mikeio

    geometry = mikeio.open(str(_LAYERED)).geometry
    bottom = np.asarray(geometry.get_layer_elements(0))
    centres_3d = np.asarray(geometry.element_coordinates, dtype=np.float64)
    mesh = _read_layered().mesh
    face_centres = np.column_stack([np.asarray(mesh.face_x), np.asarray(mesh.face_y)])
    np.testing.assert_allclose(face_centres, centres_3d[bottom][:, :2])


def test_layered_all_velocity_items_present():
    """Every DFSU item survives the layered read."""
    names = _read_layered().variable_names
    for item in ("U velocity", "V velocity", "W velocity"):
        assert item in names


def test_layered_projection_name_resolves_to_wgs84_utm():
    """basin_3d's bare ``UTM-32`` resolves to WGS84 UTM-32 (EPSG:32632) on the surface mesh (S1)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        dataset = _read_layered()
    assert dataset.mesh.crs == 32632


def test_layered_reached_through_read_file():
    """A plain read_file dispatches the layered file to this driver too."""
    dataset = MeshDataset.read_file(str(_LAYERED))
    assert dataset.mesh.n_face == _N_SURFACE_ELEM
