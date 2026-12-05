"""Tests for the ADCIRC reader (D12), against a real committed sample.

The fixture is the genuine ADCIRC "Shinnecock Inlet" example committed under
``tests/data/adcirc/`` (CC0-1.0, NOAA): ``fort.14`` (3070 nodes, 5780 triangles) and the
matching ``fort.63.nc`` (a 57-step sea-surface-elevation series on the nodes). The tests
read the committed bytes.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError

from pyramids_mesh.drivers.coastal_ocean.adcirc import AdcircDriver

_DATA = Path(__file__).parent.parent.parent / "data" / "adcirc"
_GRID = _DATA / "fort.14"


def _read(path=_GRID):
    """Read the committed ADCIRC grid (and its fort.63.nc results)."""
    return AdcircDriver().read(str(path))


def test_reads_nodes_and_triangles():
    """fort.14 builds a 3070-node, 5780-triangle mesh."""
    mesh = _read().mesh
    assert mesh.n_node == 3070
    assert mesh.n_face == 5780
    assert mesh.face_node_connectivity.data.shape == (5780, 3)


def test_connectivity_is_one_based_resolved_to_zero_based():
    """The 1-based element table arrives 0-based, with the base recorded for a writer."""
    connectivity = _read().mesh.face_node_connectivity
    assert connectivity.original_start_index == 1
    assert int(connectivity.data.min()) == 0
    assert int(connectivity.data.max()) == 3069


def test_node_depth_becomes_node_z():
    """The fort.14 node depth column becomes a node-located node_z variable."""
    dataset = _read()
    node_z = dataset.get("node_z")
    assert node_z.location == "node"
    assert node_z.shape == (3070,)
    # node 1 of the committed grid: depth 4.2878041267
    assert float(node_z.data[0]) == pytest.approx(4.2878041267, rel=1e-6)


def test_node_coordinates_match_the_grid():
    """Node 1's lon/lat match the committed fort.14."""
    mesh = _read().mesh
    assert float(mesh.node_x[0]) == pytest.approx(-72.0576782709, rel=1e-9)
    assert float(mesh.node_y[0]) == pytest.approx(40.9902316949, rel=1e-9)


def test_zeta_is_node_located_over_time():
    """The fort.63.nc elevation series attaches as a node variable over 57 steps."""
    zeta = _read().get("zeta")
    assert zeta.location == "node"
    assert zeta.shape == (57, 3070)
    assert len(zeta.attributes["time_values"]) == 57
    assert zeta.data.shape == (57, 3070)


def test_zeta_carries_the_dry_node_nodata_sentinel():
    """The ADCIRC -99999 dry/missing-node sentinel is recorded as nodata, not real data."""
    zeta = _read().get("zeta")
    assert zeta.nodata == -99999.0
    # the committed sample genuinely contains the sentinel at dry nodes
    assert bool((zeta.data == -99999.0).any())


def test_values_are_lazy():
    """A lazy read reports a source without loading the values."""
    zeta = _read().get("zeta")
    assert zeta.has_data_source
    assert zeta._data is None
    assert zeta.data.shape == (57, 3070)


def test_faces_are_counter_clockwise():
    """Every sampled face comes back counter-clockwise after validation."""
    mesh = _read().mesh
    for row in mesh.face_node_connectivity.data[:300]:
        xs = mesh.node_x[row]
        ys = mesh.node_y[row]
        signed_area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
        assert signed_area2 > 0


def test_bare_mesh_without_results(tmp_path):
    """Without a fort.63.nc sibling, the grid reads as a bare mesh (node_z only)."""
    grid = tmp_path / "fort.14"
    grid.write_bytes(_GRID.read_bytes())
    dataset = AdcircDriver().read(str(grid))
    assert dataset.mesh.n_face == 5780
    assert dataset.get("node_z") is not None
    assert "zeta" not in dataset.variable_names


def test_reached_through_a_directory(tmp_path):
    """A directory holding fort.14 + fort.63.nc reads via driver= on the directory."""
    (tmp_path / "fort.14").write_bytes(_GRID.read_bytes())
    (tmp_path / "fort.63.nc").write_bytes((_DATA / "fort.63.nc").read_bytes())
    dataset = AdcircDriver().read(str(tmp_path))
    assert dataset.mesh.n_node == 3070
    assert dataset.get("zeta").shape == (57, 3070)


def test_can_open_accepts_grid_file_and_directory():
    """can_open accepts the fort.14 file and its directory."""
    driver = AdcircDriver()
    assert driver.can_open(str(_GRID)) is True
    assert driver.can_open(str(_DATA)) is True


def test_can_open_declines_non_adcirc(tmp_path):
    """can_open declines a non-fort.14 file, an empty dir, and a plain text file."""
    driver = AdcircDriver()
    other = tmp_path / "notes.14"
    other.write_text("not an adcirc grid\n", encoding="utf-8")
    assert driver.can_open(str(other)) is False
    assert driver.can_open(str(tmp_path)) is False
    plain = tmp_path / "notes.txt"
    plain.write_text("hello")
    assert driver.can_open(str(plain)) is False


def test_non_triangular_element_is_refused(tmp_path):
    """A non-triangular (type 4) element is refused rather than guessed."""
    grid = tmp_path / "fort.14"
    grid.write_text(
        "quad grid\n"
        "1  4\n"
        "1  0.0  0.0  1.0\n"
        "2  1.0  0.0  1.0\n"
        "3  1.0  1.0  1.0\n"
        "4  0.0  1.0  1.0\n"
        "1  4  1  2  3  4\n",
        encoding="utf-8",
    )
    with pytest.raises(FileFormatNotSupportedError, match="only reads triangular"):
        AdcircDriver().read(str(grid))


def test_read_of_a_non_grid_path_is_a_format_error(tmp_path):
    """read() on a path that is neither a fort.14 nor a directory holding one is refused."""
    other = tmp_path / "notes.txt"
    other.write_text("not a grid")
    with pytest.raises(FileFormatNotSupportedError, match="not an ADCIRC fort.14"):
        AdcircDriver().read(str(other))


def test_declares_read_mesh_and_lazy():
    """The driver advertises read_mesh, read_data, lazy_data and write_mesh."""
    assert set(AdcircDriver.capabilities) == {
        "read_mesh",
        "read_data",
        "lazy_data",
        "write_mesh",
    }


@pytest.mark.parametrize(
    "content",
    [
        "title\nabc def\n1 0.0 0.0 1.0\n",  # non-integer NE/NP -> ValueError guard
        "title\n0 5\n1 0.0 0.0 1.0\n",  # non-positive element count
        "title\n1 1\n1 2\n",  # first node line too short
        "title\n1 1\nx y z w\n",  # non-numeric node fields -> ValueError guard
    ],
)
def test_sniff_declines_malformed_fort14(tmp_path, content):
    """can_open declines a .14 file whose header or first node line is not ADCIRC-shaped."""
    bad = tmp_path / "fort.14"
    bad.write_text(content, encoding="utf-8")
    assert AdcircDriver().can_open(str(bad)) is False


def test_can_open_declines_when_sniff_raises(tmp_path, monkeypatch):
    """A sniff that raises unexpectedly is warned and treated as declining, never raised."""
    grid = tmp_path / "fort.14"
    grid.write_text("title\n1 1\n1 0.0 0.0 1.0\n", encoding="utf-8")
    driver = AdcircDriver()

    def _boom(_path):
        raise OSError("boom")

    monkeypatch.setattr(driver, "_sniff", _boom)
    with pytest.warns(UserWarning, match="failed to sniff"):
        assert driver.can_open(str(grid)) is False


def test_read_attr_returns_none_on_runtime_error():
    """_read_attr swallows a GDAL RuntimeError raised by Read() and returns None."""
    from pyramids_mesh.drivers.coastal_ocean.adcirc import _read_attr

    class _Attr:
        def GetName(self):
            return "units"

        def Read(self):
            raise RuntimeError("unreadable")

    class _Array:
        def GetAttributes(self):
            return [_Attr()]

    assert _read_attr(_Array(), "units") is None


def test_boundary_sections_become_a_per_node_boundary_marker():
    """fort.14 NOPE/NBOU sections (S4) surface as a per-node boundary_marker."""
    dataset = _read()
    marker = dataset.get("boundary_marker")
    assert marker is not None
    assert marker.location == "node"
    assert marker.shape == (3070,)
    data = marker.data
    # The fixture declares one open boundary of 75 nodes (flag 1) and land boundaries
    # (flag 2); interior nodes stay 0.
    assert int((data == 1).sum()) == 75
    assert int((data == 2).sum()) > 0
    assert int((data == 0).sum()) > 0
    assert set(np.unique(data).tolist()) <= {0, 1, 2}


def test_grid_without_boundary_sections_has_no_boundary_marker(tmp_path):
    """A fort.14 with no NOPE/NBOU sections (S4) gains no boundary_marker variable."""
    (tmp_path / "fort.14").write_text(
        "test grid\n1 3\n1 0.0 0.0 1.0\n2 1.0 0.0 2.0\n3 0.0 1.0 3.0\n1 3 1 2 3\n"
    )
    dataset = AdcircDriver().read(str(tmp_path / "fort.14"))
    assert "boundary_marker" not in dataset.variable_names
    assert dataset.get("node_z") is not None


def _mini_grid():
    """A minimal valid 3-node/1-triangle fort.14 body (title, counts, nodes, element)."""
    return "mini\n1 3\n1 0.0 0.0 1.0\n2 1.0 0.0 2.0\n3 0.0 1.0 3.0\n1 3 1 2 3\n"


def test_open_boundary_without_a_land_section_flags_only_open(tmp_path):
    """A grid whose boundary section ends after the open nodes flags open only (S4)."""
    (tmp_path / "fort.14").write_text(
        _mini_grid() + "1 ! NOPE\n2 ! NETA\n2 ! NVDLL\n1\n2\n"
    )
    marker = AdcircDriver().read(str(tmp_path / "fort.14")).get("boundary_marker")
    assert marker is not None
    assert int((marker.data == 1).sum()) == 2
    assert int((marker.data == 2).sum()) == 0


def test_malformed_boundary_tail_never_invalidates_the_grid(tmp_path):
    """A non-integer boundary-node line is tolerated; the grid still reads (S4)."""
    (tmp_path / "fort.14").write_text(_mini_grid() + "1\n2\n2\nbogus\n")
    dataset = AdcircDriver().read(str(tmp_path / "fort.14"))
    assert dataset.mesh.n_node == 3
    assert "boundary_marker" not in dataset.variable_names


def test_truncated_open_segment_is_tolerated(tmp_path):
    """An open segment declaring more nodes than it holds stops cleanly (S4)."""
    # NOPE=1, NETA=2, NVDLL=2, but only one node id before EOF.
    (tmp_path / "fort.14").write_text(_mini_grid() + "1\n2\n2\n1\n")
    marker = AdcircDriver().read(str(tmp_path / "fort.14")).get("boundary_marker")
    assert marker is not None
    assert int((marker.data == 1).sum()) == 1


def test_boundary_header_without_counts_is_tolerated(tmp_path):
    """A boundary section that ends right after NOPE adds no marker (S4)."""
    (tmp_path / "fort.14").write_text(_mini_grid() + "1\n")
    dataset = AdcircDriver().read(str(tmp_path / "fort.14"))
    assert "boundary_marker" not in dataset.variable_names


def test_write_round_trips_nodes_depth_and_triangles(tmp_path):
    """read -> write -> read reproduces the grid, node_z and the boundary marker (S7/S8)."""
    original = _read()
    out = tmp_path / "fort.14"
    AdcircDriver().write(original, str(out))
    assert out.exists()
    back = AdcircDriver().read(str(out))
    assert back.mesh.n_node == original.mesh.n_node
    assert back.mesh.n_face == original.mesh.n_face
    assert (
        back.mesh.face_node_connectivity.data.tolist()
        == original.mesh.face_node_connectivity.data.tolist()
    )
    np.testing.assert_allclose(back.get("node_z").data, original.get("node_z").data)
    # S8: the writer now emits real NOPE/NBOU sections from the boundary node-strings,
    # so the per-node boundary_marker round-trips too (was dropped under S7's empty sections).
    np.testing.assert_array_equal(
        back.get("boundary_marker").data, original.get("boundary_marker").data
    )


def test_write_to_a_directory_creates_fort14(tmp_path):
    """Writing to a directory places a fort.14 inside it (S7)."""
    AdcircDriver().write(_read(), str(tmp_path))
    assert (tmp_path / "fort.14").exists()


def test_write_rejects_a_non_grid_path(tmp_path):
    """Writing to a path that is neither .14 nor a directory is declined (S7)."""
    dataset = _read()
    with pytest.raises(
        FileFormatNotSupportedError, match="fort.14 file or a directory"
    ):
        AdcircDriver().write(dataset, str(tmp_path / "grid.txt"))


def test_boundary_sections_become_boundary_node_strings():
    """fort.14 NOPE/NBOU become ordered, typed BoundaryNodeStrings (S8)."""
    strings = _read().boundary_node_strings
    assert len(strings) == 2
    by_kind = {s.kind: s for s in strings}
    assert set(by_kind) == {"open", "land"}
    assert by_kind["open"].n_nodes == 75
    assert by_kind["land"].n_nodes == 285
    # nodes are 0-based indices into the node array
    assert int(by_kind["open"].nodes.min()) >= 0
    assert int(by_kind["open"].nodes.max()) < 3070


def test_write_round_trips_boundary_node_strings(tmp_path):
    """read -> write -> read reproduces the open/land node-strings with their kinds (S8)."""
    original = _read()
    out = tmp_path / "fort.14"
    AdcircDriver().write(original, str(out))
    back = AdcircDriver().read(str(out))
    before = {s.kind: s for s in original.boundary_node_strings}
    after = {s.kind: s for s in back.boundary_node_strings}
    assert set(after) == {"open", "land"}
    np.testing.assert_array_equal(after["open"].nodes, before["open"].nodes)
    np.testing.assert_array_equal(after["land"].nodes, before["land"].nodes)


def test_out_of_range_boundary_node_id_is_filtered(tmp_path):
    """A boundary node id beyond the node count is skipped, not mis-indexed (S8)."""
    # 3 nodes; open boundary lists node 9 (out of range) then node 1 (in range).
    (tmp_path / "fort.14").write_text(_mini_grid() + "1\n2\n2\n9\n1\n")
    strings = AdcircDriver().read(str(tmp_path / "fort.14")).boundary_node_strings
    assert len(strings) == 1
    assert strings[0].kind == "open"
    # only the in-range id survives (9 filtered, 1 -> index 0)
    assert strings[0].nodes.tolist() == [0]


def test_write_emits_empty_sections_without_boundary_strings(tmp_path):
    """A dataset with no boundary node-strings writes empty NOPE/NBOU sections (S8)."""
    (tmp_path / "in.14").write_text(_mini_grid())
    original = AdcircDriver().read(str(tmp_path / "in.14"))
    assert list(original.boundary_node_strings) == []
    out = tmp_path / "out.14"
    AdcircDriver().write(original, str(out))
    text = out.read_text()
    assert "0 = Number of open boundaries" in text
    assert "0 = Number of land boundaries" in text
    assert list(AdcircDriver().read(str(out)).boundary_node_strings) == []
