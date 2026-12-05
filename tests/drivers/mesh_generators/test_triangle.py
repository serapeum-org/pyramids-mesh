"""Tests for the Triangle / TetGen ``.node`` + ``.ele`` reader (C9).

Triangle (2-D) and TetGen (3-D) share an ASCII mesh split across a ``.node`` vertex file
and an ``.ele`` element file. A genuine 3-D (TetGen) pair is committed under
``tests/data/triangle/`` -- ``mesh.node`` (89 vertices, ``dim=3``) and ``mesh.ele`` (304
tetrahedra, 4 nodes each) -- and the tests read the committed bytes. The index base is
0 or 1 depending on the tool, so a small 1-based pair is synthesised to prove detection.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.mesh_generators.triangle import TriangleDriver

_DATA = Path(__file__).parent.parent.parent / "data" / "triangle"
_NODE = _DATA / "mesh.node"
_ELE = _DATA / "mesh.ele"


def _read(path):
    """Read a committed pair, ignoring the expected winding-fix warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriangleDriver().read(str(path))


def _signed_area_2(xs, ys):
    """Twice the signed polygon area (positive counter-clockwise)."""
    return float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))


def test_reads_nodes_and_faces():
    """mesh.node/mesh.ele read 89 vertices and 304 four-node elements."""
    mesh = _read(_NODE).mesh
    assert mesh.n_node == 89
    assert mesh.n_face == 304
    assert mesh.face_node_connectivity.data.shape == (304, 4)


def test_index_base_zero_is_detected_from_the_committed_pair():
    """The committed pair is 0-based: the base is detected and recorded as 0."""
    connectivity = _read(_NODE).mesh.face_node_connectivity
    assert connectivity.original_start_index == 0
    assert int(connectivity.data.min()) == 0
    assert int(connectivity.data.max()) == 88


def test_index_base_one_is_detected_from_the_first_vertex_id(tmp_path):
    """A 1-based pair is detected from its first vertex id and re-based to 0."""
    (tmp_path / "tri.node").write_text("3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n")
    (tmp_path / "tri.ele").write_text("1 3 0\n1 1 2 3\n")
    mesh = _read(tmp_path / "tri.node").mesh
    assert mesh.n_node == 3
    assert mesh.n_face == 1
    connectivity = mesh.face_node_connectivity
    assert connectivity.original_start_index == 1
    assert int(connectivity.data.min()) == 0
    assert connectivity.data.tolist() == [[0, 1, 2]]


def test_node_z_comes_from_the_third_coordinate():
    """A 3-D (TetGen) pair carries elevation as a node-located node_z variable."""
    node_z = _read(_NODE).get("node_z")
    assert node_z.location == "node"
    assert node_z.shape == (89,)
    # The first committed vertex has z = 6.9999998807907104e-01.
    assert float(node_z.data[0]) == pytest.approx(0.7, abs=1e-6)


def test_faces_are_counter_clockwise_after_validation():
    """Every element's node list comes back non-clockwise on the xy projection."""
    mesh = _read(_NODE).mesh
    for row in mesh.face_node_connectivity.data:
        area2 = _signed_area_2(mesh.node_x[row], mesh.node_y[row])
        # A clockwise face is reversed; a degenerate projection is left alone within
        # tolerance -- neither leaves a face more than negligibly clockwise.
        assert area2 >= -1e-9


def test_read_dispatches_from_either_file_of_the_pair():
    """read() reaches the same mesh whether pointed at the .node or the .ele file."""
    from_node = _read(_NODE)
    from_ele = _read(_ELE)
    assert isinstance(from_node, MeshDataset)
    assert isinstance(from_ele, MeshDataset)
    assert from_node.mesh.n_node == from_ele.mesh.n_node == 89
    assert from_node.mesh.n_face == from_ele.mesh.n_face == 304


def test_can_open_accepts_either_file_of_a_pair():
    """can_open accepts the .node and the .ele file when both are present."""
    driver = TriangleDriver()
    assert driver.can_open(str(_NODE)) is True
    assert driver.can_open(str(_ELE)) is True


def test_can_open_declines_a_stray_file(tmp_path):
    """can_open declines a lone .node with no sibling, and a foreign file."""
    driver = TriangleDriver()
    solo = tmp_path / "solo.node"
    solo.write_text("3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n")
    assert driver.can_open(str(solo)) is False  # no sibling .ele
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    assert driver.can_open(str(other)) is False


def test_read_of_a_non_pair_path_is_a_format_error(tmp_path):
    """read() on a lone .node with no .ele sibling is a clean format error."""
    solo = tmp_path / "solo.node"
    solo.write_text("3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n")
    with pytest.raises(FileFormatNotSupportedError, match="Triangle/TetGen"):
        TriangleDriver().read(str(solo))


def _pair(tmp_path, node_text, ele_text):
    """Write a .node/.ele pair in tmp_path and return the .node path."""
    (tmp_path / "m.node").write_text(node_text)
    (tmp_path / "m.ele").write_text(ele_text)
    return str(tmp_path / "m.node")


def test_can_open_swallows_a_sniff_that_raises(tmp_path):
    """can_open declines and warns when _sniff raises, never letting it escape."""
    node = _pair(
        tmp_path, "3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n", "1 3 0\n1 1 2 3\n"
    )

    class _BrokenSniff(TriangleDriver):
        """A driver whose header sniff always raises, to exercise the guard."""

        def _sniff(self, path):
            """Raise so can_open's never-raise guard is the thing under test."""
            raise RuntimeError("header parser is wrong")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        verdict = _BrokenSniff().can_open(node)

    assert verdict is False
    assert any("treated as declining it" in str(w.message) for w in caught)


def test_can_open_declines_a_single_field_header(tmp_path):
    """can_open declines a pair whose header has fewer than two fields."""
    node = _pair(tmp_path, "3\n1 0.0 0.0\n", "1 3 0\n1 1 2 3\n")
    assert TriangleDriver().can_open(node) is False


def test_can_open_declines_a_missing_path(tmp_path):
    """can_open declines a path that is not a file, pairing nothing."""
    assert TriangleDriver().can_open(str(tmp_path / "gone.node")) is False


def test_read_rejects_a_non_integer_node_header(tmp_path):
    """A .node header whose first token is not an integer is a format error."""
    node = _pair(tmp_path, "foo 2 0 0\n1 0.0 0.0\n", "1 3 0\n1 1 2 3\n")
    with pytest.raises(FileFormatNotSupportedError, match="header"):
        TriangleDriver().read(node)


def test_read_rejects_a_node_file_with_no_header(tmp_path):
    """An empty .node file reports that it has no header line."""
    node = _pair(tmp_path, "", "1 3 0\n1 1 2 3\n")
    with pytest.raises(FileFormatNotSupportedError, match="no header line"):
        TriangleDriver().read(node)


def test_read_rejects_an_unsupported_dimension(tmp_path):
    """A .node header declaring dimension 5 is refused: only 2 or 3 is supported."""
    node = _pair(tmp_path, "3 5 0 0\n1 0.0 0.0 0.0\n", "1 3 0\n1 1 2 3\n")
    with pytest.raises(FileFormatNotSupportedError, match="only 2 or 3 is supported"):
        TriangleDriver().read(node)


def test_read_rejects_too_few_vertex_lines(tmp_path):
    """A .node file declaring more vertices than it holds is a format error."""
    node = _pair(tmp_path, "3 2 0 0\n1 0.0 0.0\n", "1 3 0\n1 1 2 3\n")
    with pytest.raises(FileFormatNotSupportedError, match="declares 3 vertices"):
        TriangleDriver().read(node)


def test_read_rejects_a_non_integer_vertex_id(tmp_path):
    """A .node file whose first vertex id is not an integer is a format error."""
    node = _pair(
        tmp_path, "3 2 0 0\nX 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n", "1 3 0\n1 1 2 3\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="non-integer vertex id"):
        TriangleDriver().read(node)


def test_read_rejects_an_ele_file_with_no_header(tmp_path):
    """An empty .ele file reports that it has no element header."""
    node = _pair(tmp_path, "3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n", "")
    with pytest.raises(FileFormatNotSupportedError, match="no '<#elts>"):
        TriangleDriver().read(node)


def test_read_rejects_too_few_element_lines(tmp_path):
    """An .ele file declaring more elements than it holds is a format error."""
    node = _pair(
        tmp_path, "3 2 0 0\n1 0.0 0.0\n2 1.0 0.0\n3 0.0 1.0\n", "2 3 0\n1 1 2 3\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="declares 2 elements"):
        TriangleDriver().read(node)


def _tri_pair(tmp_path, node_text):
    """Write a .node with the given text plus a one-triangle .ele, return the .node path."""
    (tmp_path / "t.node").write_text(node_text)
    (tmp_path / "t.ele").write_text("1 3 0\n0 0 1 2\n")
    return tmp_path / "t.node"


def test_boundary_marker_is_read_as_an_integer_node_variable(tmp_path):
    """The .node boundary-marker column (S3) becomes an int node_marker variable."""
    node = "3 2 0 1\n0 0.0 0.0 1\n1 1.0 0.0 0\n2 0.0 1.0 1\n"
    dataset = _read(_tri_pair(tmp_path, node))
    marker = dataset.get("node_marker")
    assert marker is not None
    assert marker.location == "node"
    assert marker.shape == (3,)
    assert marker.data.tolist() == [1, 0, 1]


def test_vertex_attributes_are_read_as_node_variables(tmp_path):
    """The .node attribute columns (S3) become float node_attribute_N variables."""
    node = "3 2 2 0\n0 0.0 0.0 10.5 1.0\n1 1.0 0.0 11.5 2.0\n2 0.0 1.0 12.5 3.0\n"
    dataset = _read(_tri_pair(tmp_path, node))
    first = dataset.get("node_attribute_1")
    second = dataset.get("node_attribute_2")
    assert first is not None
    assert second is not None
    assert first.location == "node"
    assert first.shape == (3,)
    assert first.data.tolist() == pytest.approx([10.5, 11.5, 12.5])
    assert second.data.tolist() == pytest.approx([1.0, 2.0, 3.0])


def test_committed_pair_surfaces_marker_and_attribute():
    """The committed mesh.node (dim=3, 1 attr, 1 marker) surfaces both (S3)."""
    dataset = _read(_NODE)
    assert dataset.get("node_marker") is not None
    assert dataset.get("node_marker").shape == (89,)
    assert dataset.get("node_attribute_1") is not None
    assert dataset.get("node_attribute_1").shape == (89,)


def test_plain_node_file_has_no_marker_or_attribute_variables(tmp_path):
    """A plain 'id x y' .node (0 attrs, 0 markers) is unaffected (S3)."""
    node = "3 2 0 0\n0 0.0 0.0\n1 1.0 0.0\n2 0.0 1.0\n"
    dataset = _read(_tri_pair(tmp_path, node))
    assert "node_marker" not in dataset.variable_names
    assert not any(n.startswith("node_attribute_") for n in dataset.variable_names)


def test_header_declaring_more_columns_than_rows_hold_is_declined(tmp_path):
    """A .node header declaring an attribute the rows lack is declined (S3 branch)."""
    node = "3 2 1 0\n0 0.0 0.0\n1 1.0 0.0\n2 0.0 1.0\n"
    path = _tri_pair(tmp_path, node)
    with pytest.raises(FileFormatNotSupportedError, match="too few columns"):
        _read(path)


def test_non_numeric_attribute_value_is_declined(tmp_path):
    """A non-numeric attribute column is declined, not silently read (S3 branch)."""
    node = "3 2 1 0\n0 0.0 0.0 x\n1 1.0 0.0 y\n2 0.0 1.0 z\n"
    path = _tri_pair(tmp_path, node)
    with pytest.raises(FileFormatNotSupportedError, match="non-numeric"):
        _read(path)


def test_zero_vertex_count_is_declined_not_indexerror(tmp_path):
    """A .node declaring 0 vertices is declined cleanly, not a raw IndexError (S1/#115)."""
    (tmp_path / "t.node").write_text("0 2 0 0\n")
    (tmp_path / "t.ele").write_text("1 3 0\n0 0 1 2\n")
    with pytest.raises(FileFormatNotSupportedError, match="non-positive"):
        _read(tmp_path / "t.node")


def test_negative_vertex_count_is_declined(tmp_path):
    """A .node declaring a negative vertex count is declined (S1/#115)."""
    (tmp_path / "t.node").write_text("-3 2 0 0\n0 0.0 0.0\n")
    (tmp_path / "t.ele").write_text("1 3 0\n0 0 1 2\n")
    with pytest.raises(FileFormatNotSupportedError, match="non-positive"):
        _read(tmp_path / "t.node")


def test_zero_element_count_is_declined(tmp_path):
    """An .ele declaring 0 elements is declined cleanly (S1/#115)."""
    (tmp_path / "t.node").write_text("3 2 0 0\n0 0.0 0.0\n1 1.0 0.0\n2 0.0 1.0\n")
    (tmp_path / "t.ele").write_text("0 3 0\n")
    with pytest.raises(FileFormatNotSupportedError, match="non-positive"):
        _read(tmp_path / "t.node")


def test_write_round_trips_nodes_faces_attr_and_marker(tmp_path):
    """read -> write -> read reproduces the committed TetGen pair incl. z/attr/marker (S6)."""
    original = _read(_NODE)
    out = tmp_path / "rt.node"
    TriangleDriver().write(original, str(out))
    assert out.exists()
    assert (tmp_path / "rt.ele").exists()
    back = _read(str(out))
    assert back.mesh.n_node == original.mesh.n_node
    assert back.mesh.n_face == original.mesh.n_face
    assert (
        back.mesh.face_node_connectivity.data.tolist()
        == original.mesh.face_node_connectivity.data.tolist()
    )
    np.testing.assert_allclose(back.get("node_z").data, original.get("node_z").data)
    np.testing.assert_allclose(
        back.get("node_attribute_1").data, original.get("node_attribute_1").data
    )
    assert (
        back.get("node_marker").data.tolist()
        == original.get("node_marker").data.tolist()
    )


def test_write_rejects_a_non_pair_path(tmp_path):
    """Writing to a path that is not .node/.ele is declined (S6)."""
    dataset = _read(_NODE)
    with pytest.raises(FileFormatNotSupportedError, match="must end in"):
        TriangleDriver().write(dataset, str(tmp_path / "mesh.txt"))


def test_write_round_trips_a_plain_2d_triangle_mesh(tmp_path):
    """read -> write -> read reproduces a plain 2-D Triangle mesh (no z/attr/marker) (S6)."""
    (tmp_path / "in.node").write_text(
        "4 2 0 0\n0 0.0 0.0\n1 1.0 0.0\n2 1.0 1.0\n3 0.0 1.0\n"
    )
    (tmp_path / "in.ele").write_text("2 3 0\n0 0 1 2\n1 0 2 3\n")
    original = _read(tmp_path / "in.node")
    out = tmp_path / "out.node"
    TriangleDriver().write(original, str(out))
    back = _read(str(out))
    assert back.mesh.n_node == 4
    assert back.mesh.n_face == 2
    assert (
        back.mesh.face_node_connectivity.data.tolist()
        == original.mesh.face_node_connectivity.data.tolist()
    )
    np.testing.assert_allclose(back.mesh.node_x.data, original.mesh.node_x.data)
    np.testing.assert_allclose(back.mesh.node_y.data, original.mesh.node_y.data)
    assert "node_z" not in back.variable_names
    assert "node_marker" not in back.variable_names
    assert not any(n.startswith("node_attribute_") for n in back.variable_names)
