"""Tests for the Kratos Multiphysics ``.mdpa`` reader, against the committed sample.

The fixture is a genuine Kratos model part committed under ``tests/data/kratos/``
(``small_cube.mdpa``, KratosMultiphysics/Kratos, BSD-3-Clause): 8 ``Begin Nodes`` and 6
``Element3D4N`` tetrahedra. The tests read the committed bytes, so they cover the traps a
real ``.mdpa`` carries: paired ``Begin``/``End`` blocks, the element/property ids that
lead each element row, and volume elements mapped verbatim to face rows (the Exodus
precedent). A tiny inline ``Element2D3N`` snippet covers the 2D-surface preference.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import Mesh1d, MeshDataset, MeshGroup

from pyramids_mesh.drivers.finite_element.kratos import KratosDriver

_DATA = Path(__file__).parent.parent.parent / "data" / "kratos"
_CUBE = _DATA / "small_cube.mdpa"
# Minimal fixtures, one per distinct driver behaviour (see tests/data/kratos/SOURCE.txt).
_COMMENT = _DATA / "comment_after_element_name.mdpa"
_NO_COUNT = _DATA / "element_name_without_node_count.mdpa"
_CONDITIONS_ONLY = _DATA / "conditions_only_no_elements.mdpa"
_NO_MESH = _DATA / "model_part_data_only_no_mesh.mdpa"
_HEX = _DATA / "hexahedra_3d8n.mdpa"
_MIXED = _DATA / "mixed_width_blocks_gapped_ids.mdpa"
_TRUSS = _DATA / "truss_3d2n.mdpa"
_SUBMODELPARTS = _DATA / "submodelparts.mdpa"


def _read(path):
    """Read a committed Kratos model part, silencing winding-normalisation warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KratosDriver().read(str(path))


def _write(tmp_path, name, text):
    """Write an ``.mdpa`` snippet to tmp_path and return its path as a string."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_reads_nodes_and_tetra_elements():
    """small_cube.mdpa builds an 8-node mesh of 6 four-node (tetra) faces."""
    mesh = _read(_CUBE).mesh

    assert mesh.n_node == 8
    assert mesh.n_face == 6
    assert mesh.face_node_connectivity.data.shape == (6, 4)


def test_connectivity_is_resolved_to_zero_based():
    """The 1-based node ids arrive 0-based, with the base recorded for a writer."""
    parsed = KratosDriver()._parse(str(_CUBE), lazy=False)
    assert int(parsed.faces.min()) == 0
    assert parsed.start_index == 0
    assert parsed.original_start_index == 1

    connectivity = _read(_CUBE).mesh.face_node_connectivity
    assert int(connectivity.data.min()) == 0
    assert connectivity.original_start_index == 1


def test_first_element_drops_the_leading_ids():
    """`1 1 2 6 8 1` drops elem_id and prop_id, mapping nodes 2,6,8,1 to 0-based."""
    faces = _read(_CUBE).mesh.face_node_connectivity.data
    real = faces[0][faces[0] != -1]

    # 1-based nodes [2, 6, 8, 1] -> 0-based [1, 5, 7, 0]; winding may reorder, so
    # compare the vertex set.
    assert sorted(int(v) for v in real) == [0, 1, 5, 7]


def test_node_z_is_carried_for_the_three_dimensional_cube():
    """The cube spans z 0..1, so the node z column becomes node_z."""
    dataset = _read(_CUBE)
    parsed = KratosDriver()._parse(str(_CUBE), lazy=False)

    assert parsed.node_z is not None
    node_z = dataset.get("node_z")
    assert node_z.location == "node"
    assert node_z.shape == (8,)


def test_element_type_is_recorded_as_metadata():
    """The element type rides along as metadata."""
    attributes = _read(_CUBE).global_attributes

    assert attributes["source"] == "Kratos"
    assert attributes["element_types"] == ["Element3D4N"]


def test_read_dispatches_to_a_ugrid_dataset():
    """The read path (parse -> validate -> construct) yields a MeshDataset."""
    assert isinstance(_read(_CUBE), MeshDataset)


def test_declares_read_mesh_read_data_and_write_mesh():
    """The driver advertises read_mesh, read_data (NodalData) and write_mesh."""
    assert set(KratosDriver.capabilities) == {"read_mesh", "read_data", "write_mesh"}
    assert KratosDriver.name == "kratos"
    assert KratosDriver.suffixes == (".mdpa",)


_SURFACE_AND_VOLUME = """Begin Nodes
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 1.0 1.0 1.0
End Nodes

Begin Elements Element2D3N
1 1 1 2 3
2 1 2 4 3
End Elements

Begin Elements Element3D4N
1 1 1 2 3 4
End Elements
"""


def test_two_dimensional_surface_elements_are_preferred(tmp_path):
    """When 2D surface elements are present they build the mesh, not the 3D volumes."""
    path = _write(tmp_path, "mixed.mdpa", _SURFACE_AND_VOLUME)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = KratosDriver().read(path)

    mesh = dataset.mesh
    # Two Element2D3N triangles, three nodes wide -- the lone Element3D4N tet is left out.
    assert mesh.n_face == 2
    assert mesh.face_node_connectivity.data.shape == (2, 3)
    assert dataset.global_attributes["element_types"] == ["Element2D3N"]


def test_submodelpart_block_is_read_past(tmp_path):
    """A SubModelPart block's node-id list is not mistaken for Nodes or Elements."""
    text = (
        "Begin Nodes\n"
        "1 0.0 0.0 0.0\n"
        "2 1.0 0.0 0.0\n"
        "3 0.0 1.0 0.0\n"
        "End Nodes\n"
        "Begin Elements Element2D3N\n"
        "1 1 1 2 3\n"
        "End Elements\n"
        "Begin SubModelPart Inlet\n"
        "Begin SubModelPartNodes\n"
        "1\n"
        "2\n"
        "End SubModelPartNodes\n"
        "End SubModelPart\n"
    )
    mesh = KratosDriver().read(_write(tmp_path, "sub.mdpa", text)).mesh

    # The SubModelPart lists nodes 1 and 2 again -- they must not inflate the node count.
    assert mesh.n_node == 3
    assert mesh.n_face == 1


def test_can_open_accepts_kratos_and_declines_others(tmp_path):
    """can_open accepts the sample and declines foreign content, junk, binary and a dir."""
    driver = KratosDriver()
    assert driver.can_open(str(_CUBE)) is True

    # FLAC3D content under a claimed suffix: no Begin Nodes/Elements, so it is declined.
    flac3d = tmp_path / "foreign.mdpa"
    flac3d.write_text("G 1 0 0 0\nZ T4 1 1 2 3 4\n", encoding="utf-8")
    assert driver.can_open(str(flac3d)) is False

    # Nodes but no Elements or Conditions block: a connectivity block is required.
    only_nodes = tmp_path / "noelem.mdpa"
    only_nodes.write_text("Begin Nodes\n1 0 0 0\nEnd Nodes\n", encoding="utf-8")
    assert driver.can_open(str(only_nodes)) is False

    # Nodes plus a Conditions block (no Elements): a condition-only mesh still qualifies.
    nodes_and_conditions = tmp_path / "condonly.mdpa"
    nodes_and_conditions.write_text(
        "Begin Nodes\n1 0 0 0\nEnd Nodes\n"
        "Begin Conditions SurfaceCondition3D3N\n1 1 1 2 3\nEnd Conditions\n",
        encoding="utf-8",
    )
    assert driver.can_open(str(nodes_and_conditions)) is True

    junk = tmp_path / "junk.mdpa"
    junk.write_text("not a model part at all\n", encoding="utf-8")
    assert driver.can_open(str(junk)) is False

    binary = tmp_path / "binary.mdpa"
    binary.write_bytes(bytes(range(256)) * 4)
    assert driver.can_open(str(binary)) is False

    empty = tmp_path / "empty.mdpa"
    empty.write_bytes(b"")
    assert driver.can_open(str(empty)) is False

    assert driver.can_open(str(tmp_path / "missing.mdpa")) is False

    directory = tmp_path / "folder.mdpa"
    directory.mkdir()
    assert driver.can_open(str(directory)) is False

    # Right content, wrong suffix: the suffix gate still applies.
    foreign_suffix = tmp_path / "model.txt"
    foreign_suffix.write_text(
        "Begin Nodes\n1 0 0 0\nEnd Nodes\nBegin Elements E2N\nEnd Elements\n",
        encoding="utf-8",
    )
    assert driver.can_open(str(foreign_suffix)) is False


def test_element_type_without_node_count_takes_width_from_row(tmp_path):
    """An element type with no <count>N takes its node count from the first row's width."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements SomeElement\n1 1 1 2 3\nEnd Elements\n"
    )
    mesh = _read(_write(tmp_path, "notype.mdpa", text)).mesh

    # `SomeElement` names no count; the row `1 1 1 2 3` has three node ids after the two
    # leading ids, so the block is read as three-node faces.
    assert mesh.n_face == 1
    assert mesh.face_node_connectivity.data.shape == (1, 3)


def test_short_element_row_is_refused(tmp_path):
    """An element row short of its node ids is a format error, not an IndexError."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2\nEnd Elements\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="short Element2D3N row"):
        KratosDriver().read(_write(tmp_path, "short.mdpa", text))


def test_file_without_nodes_is_refused(tmp_path):
    """A file carrying elements but no nodes is not a readable mesh."""
    text = "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
    with pytest.raises(FileFormatNotSupportedError, match="declares no Nodes"):
        KratosDriver().read(_write(tmp_path, "nonodes.mdpa", text))


def test_file_without_elements_is_refused(tmp_path):
    """A file with nodes but no elements has no connectivity to build from."""
    text = "Begin Nodes\n1 0 0 0\n2 1 0 0\nEnd Nodes\n"
    with pytest.raises(FileFormatNotSupportedError, match="declares no Elements"):
        KratosDriver().read(_write(tmp_path, "noelements.mdpa", text))


def test_non_numeric_coordinate_is_refused(tmp_path):
    """A non-numeric node coordinate is a format error naming the block."""
    text = "Begin Nodes\n1 x 0 0\nEnd Nodes\nBegin Elements E3N\nEnd Elements\n"
    with pytest.raises(FileFormatNotSupportedError, match="malformed NODES field"):
        KratosDriver().read(_write(tmp_path, "badcoord.mdpa", text))


def test_short_nodes_row_is_refused(tmp_path):
    """A Nodes row short of its id and three coordinates is a format error."""
    text = (
        "Begin Nodes\n1 0.0 0.0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="short Nodes row"):
        KratosDriver().read(_write(tmp_path, "shortnode.mdpa", text))


def test_undefined_node_reference_is_refused(tmp_path):
    """An element naming a node id no Nodes row defines is refused, not guessed."""
    text = (
        "Begin Nodes\n1 0.0 0.0 0.0\n2 1.0 0.0 0.0\n3 0.0 1.0 0.0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 99\nEnd Elements\n"
    )
    with pytest.raises(ValueError, match="node id 99"):
        KratosDriver().read(_write(tmp_path, "badref.mdpa", text))


def test_non_integer_element_node_id_is_refused(tmp_path):
    """A non-integer node id in an element row names the block as a format error."""
    text = (
        "Begin Nodes\n1 0.0 0.0 0.0\n2 1.0 0.0 0.0\n3 0.0 1.0 0.0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 x\nEnd Elements\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="malformed ELEMENTS field"):
        KratosDriver().read(_write(tmp_path, "badint.mdpa", text))


def test_gapped_node_ids_are_resolved_by_position(tmp_path):
    """Gapped, out-of-order node ids resolve by position, not by value."""
    text = (
        "Begin Nodes\n"
        "7 0.0 0.0 0.0\n"
        "3 1.0 0.0 0.0\n"
        "5 0.0 1.0 0.0\n"
        "End Nodes\n"
        "Begin Elements Element2D3N\n"
        "1 1 7 3 5\n"
        "End Elements\n"
    )
    parsed = KratosDriver()._parse(_write(tmp_path, "gapped.mdpa", text), lazy=False)

    # Ids 7, 3, 5 map to their positions 0, 1, 2 -- not to their values.
    assert sorted(int(v) for v in parsed.faces[0]) == [0, 1, 2]


def test_inline_comment_after_element_name_is_tolerated():
    """`Begin Elements Element2D3N// GUI group ...` reads as Element2D3N, not a failure.

    GiD glues an inline ``// GUI group ...`` comment onto the element-type token; the
    comment is stripped before the name is parsed, so the block reads as its real type.
    """
    dataset = _read(_COMMENT)
    mesh = dataset.mesh

    assert mesh.n_node == 4
    assert mesh.n_face == 2
    assert mesh.face_node_connectivity.data.shape == (2, 3)
    assert dataset.global_attributes["element_types"] == ["Element2D3N"]


def test_inline_comment_mid_row_is_stripped(tmp_path):
    """An inline comment on a data row is dropped, not parsed as extra node ids."""
    text = (
        "Begin Nodes\n1 0 0 0  // corner\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3  // triangle\nEnd Elements\n"
    )
    mesh = _read(_write(tmp_path, "midcomment.mdpa", text)).mesh

    assert mesh.n_node == 3
    assert mesh.n_face == 1
    assert mesh.face_node_connectivity.data.shape == (1, 3)


def test_node_count_inferred_from_row_for_a_nameless_type():
    """`VMS3D` carries no <count>N; the first row's width gives four nodes (a tetra)."""
    dataset = _read(_NO_COUNT)
    mesh = dataset.mesh

    assert mesh.n_node == 4
    assert mesh.n_face == 1
    assert mesh.face_node_connectivity.data.shape == (1, 4)
    assert dataset.global_attributes["element_types"] == ["VMS3D"]


def test_hexahedra_build_eight_node_faces():
    """A 3D8N hexahedron is mapped verbatim to an eight-node face (the widest case)."""
    mesh = _read(_HEX).mesh

    assert mesh.n_node == 8
    assert mesh.n_face == 1
    assert mesh.face_node_connectivity.data.shape == (1, 8)


def test_mixed_width_blocks_are_padded_to_the_widest():
    """A quad block and a triangle block pad to width four, the short rows filled with -1."""
    dataset = _read(_MIXED)
    mesh = dataset.mesh
    faces = mesh.face_node_connectivity.data

    assert mesh.n_node == 6
    assert mesh.n_face == 3
    assert faces.shape == (3, 4)
    # The quad fills its row; each triangle leaves one -1 fill.
    assert (faces == -1).sum() == 2
    # Gapped id 10 (the sixth node) resolves to index 5, not to its value.
    assert 5 in faces


def test_conditions_only_mesh_is_built_from_conditions():
    """With no Begin Elements, the Begin Conditions connectivity builds the mesh."""
    dataset = _read(_CONDITIONS_ONLY)
    mesh = dataset.mesh

    assert mesh.n_node == 3
    assert mesh.n_face == 1
    assert dataset.global_attributes["geometry_from"] == "Conditions"
    assert dataset.global_attributes["element_types"] == ["SurfaceCondition3D3N"]


def test_elements_win_over_conditions_and_point_conditions_are_ignored(tmp_path):
    """Real elements build the mesh; 1-node point-load conditions neither build nor shadow.

    A structural file routinely carries point-load conditions (one node per row) beside
    the elements that form the mesh -- those point rows must not be mistaken for a
    degenerate mesh nor suppress the real elements.
    """
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin Conditions PointLoadCondition3D1N\n1 1 1\n2 1 2\nEnd Conditions\n"
    )
    dataset = _read(_write(tmp_path, "withpoints.mdpa", text))

    assert dataset.mesh.n_face == 1
    assert dataset.global_attributes["geometry_from"] == "Elements"


def test_point_only_mesh_is_refused_as_a_point_cloud(tmp_path):
    """A file whose only connectivity is 1-node point elements is not a mesh."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\nEnd Nodes\n"
        "Begin Elements SphericParticle3D\n1 1 1\n2 1 2\nEnd Elements\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="point cloud is not a mesh"):
        KratosDriver().read(_write(tmp_path, "points.mdpa", text))


def test_model_part_data_only_file_is_refused():
    """A ModelPartData-only stub with no Begin Nodes is not a readable mesh."""
    with pytest.raises(FileFormatNotSupportedError, match="declares no Nodes"):
        KratosDriver().read(str(_NO_MESH))


@pytest.mark.parametrize("fixture", [_CUBE, _HEX, _MIXED])
def test_write_round_trips_nodes_and_faces(tmp_path, fixture):
    """Read -> write -> read preserves the node count, face count and connectivity."""
    original = _read(fixture)
    out = str(tmp_path / "roundtrip.mdpa")
    KratosDriver().write(original, out)
    reread = _read(out)

    assert reread.mesh.n_node == original.mesh.n_node
    assert reread.mesh.n_face == original.mesh.n_face

    def face_sets(ds):
        return sorted(
            tuple(sorted(int(v) for v in row if int(v) != -1))
            for row in ds.mesh.face_node_connectivity.data
        )

    assert face_sets(reread) == face_sets(original)

    # Elevation must survive the write (a 3D fixture must not come back flattened).
    had_z = "node_z" in original.variable_names
    assert ("node_z" in reread.variable_names) == had_z
    if had_z:
        before = [float(v) for v in original.get("node_z").data]
        after = [float(v) for v in reread.get("node_z").data]
        assert after == before


def test_written_mdpa_is_one_based_and_declares_its_element_type(tmp_path):
    """The writer emits 1-based ids and keeps a single file's element-type name."""
    out = str(tmp_path / "cube_out.mdpa")
    KratosDriver().write(_read(_CUBE), out)
    text = Path(out).read_text(encoding="utf-8")

    assert "Begin Elements Element3D4N" in text  # round-tripped type name
    assert "\n1 " in f"\n{text}"  # a node/element id of 1 (1-based) is present
    assert "\n0 " not in f"\n{text}"  # nothing is 0-based


def test_write_synthesises_element_type_names_for_a_multi_type_mesh(tmp_path):
    """With several element types the writer synthesises Element{dim}D{n}N per width."""
    text = (
        "Begin Nodes\n"
        "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 1 1 0\n6 1 0 1\n7 1 1 1\n8 0 1 1\n"
        "End Nodes\n"
        "Begin Elements Element3D4N\n1 1 1 2 3 4\nEnd Elements\n"
        "Begin Elements Element3D8N\n2 1 1 2 5 3 4 6 7 8\nEnd Elements\n"
    )
    original = _read(_write(tmp_path, "multi.mdpa", text))
    out = str(tmp_path / "multi_out.mdpa")
    KratosDriver().write(original, out)
    written = Path(out).read_text(encoding="utf-8")

    # Two types -> no single element_types entry -> names synthesised from width and 3D.
    assert "Begin Elements Element3D4N" in written
    assert "Begin Elements Element3D8N" in written
    reread = _read(out)
    assert reread.mesh.n_face == original.mesh.n_face == 2
    assert "node_z" in reread.variable_names  # elevation survived the synthesised path


def test_write_round_trips_the_property_id(tmp_path):
    """The per-element property id is written to the rows and re-read in face order."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 7 1 2 3\n2 9 1 3 4\nEnd Elements\n"
    )
    original = _read(_write(tmp_path, "pid.mdpa", text))
    out = str(tmp_path / "pid_out.mdpa")
    KratosDriver().write(original, out)

    assert [int(v) for v in _read(out).get("property_id").data] == [7, 9]


def test_write_precision_option_rounds_coordinates(tmp_path):
    """A `precision` option rounds coordinates; the default keeps the exact value."""
    text = (
        "Begin Nodes\n1 0.123456789 0 0\n2 1 0 0\n3 0 1 0\n"
        "End Nodes\nBegin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
    )
    ds = _read(_write(tmp_path, "pin.mdpa", text))
    out = str(tmp_path / "p3.mdpa")
    KratosDriver().write(ds, out, precision=3)
    written = Path(out).read_text(encoding="utf-8")

    assert "0.123456789" not in written  # rounded to 3 significant digits
    assert "0.123" in written


def test_elemental_data_unlisted_element_stays_nan(tmp_path):
    """An ElementalData block listing only some elements leaves the rest NaN."""
    import math

    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\n2 1 1 3 4\nEnd Elements\n"
        "Begin ElementalData DENSITY\n1 2.5\nEnd ElementalData\n"
    )
    data = _read(_write(tmp_path, "sparse_ed.mdpa", text)).get("DENSITY").data

    assert data[0] == 2.5
    assert math.isnan(data[1])  # element 2 carried no value


def test_nodal_data_is_read_as_a_sparse_node_variable(tmp_path):
    """`Begin NodalData <VAR>` becomes a node variable; unlisted nodes get the fill value."""
    import math

    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin NodalData TEMPERATURE\n1 0 20.0\n3 1 5.0\nEnd NodalData\n"
    )
    ds = _read(_write(tmp_path, "nd.mdpa", text))

    var = ds.get("TEMPERATURE")
    assert var.location == "node"
    assert var.data.shape == (3,)
    assert var.data[0] == 20.0
    assert var.data[2] == 5.0
    assert math.isnan(var.data[1])  # node 2 carried no value


def test_nodal_data_vector_is_split_into_components(tmp_path):
    """A multi-column NodalData block splits into per-component scalar node variables."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin NodalData VELOCITY\n1 0 1.0 2.0 3.0\nEnd NodalData\n"
    )
    ds = _read(_write(tmp_path, "nv.mdpa", text))

    vx, vy, vz = ds.get("VELOCITY_X"), ds.get("VELOCITY_Y"), ds.get("VELOCITY_Z")
    assert vx.location == "node"
    assert vx.data.shape == (3,)
    assert (vx.data[0], vy.data[0], vz.data[0]) == (1.0, 2.0, 3.0)


def test_elemental_data_is_read_as_a_face_variable(tmp_path):
    """`Begin ElementalData <VAR>` becomes a face variable keyed by element id."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\n2 1 1 3 4\nEnd Elements\n"
        "Begin ElementalData DENSITY\n1 2.5\n2 3.5\nEnd ElementalData\n"
    )
    ds = _read(_write(tmp_path, "ed.mdpa", text))

    var = ds.get("DENSITY")
    assert var.location == "face"
    assert [float(v) for v in var.data] == [2.5, 3.5]


def test_two_node_elements_build_a_one_dimensional_mesh():
    """A pure 2-node (truss/beam/line) .mdpa reads as a Mesh1d, not a rejected face mesh."""
    result = _read(_TRUSS)

    assert isinstance(result, Mesh1d)
    assert result.n_node == 3
    assert result.n_edge == 2


def test_property_id_is_kept_as_a_face_variable(tmp_path):
    """The per-element property/material id survives as a face-located variable."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 7 1 2 3\n2 9 1 3 4\nEnd Elements\n"
    )
    ds = _read(_write(tmp_path, "props.mdpa", text))

    var = ds.get("property_id")
    assert var.location == "face"
    assert [int(v) for v in var.data] == [7, 9]


def test_one_dimensional_read_is_clean_of_data_drop_warnings():
    """A 1D read attaches no data/metadata, so pyramids-core emits no drop warning.

    ``Mesh1d`` carries topology and a CRS only; attaching ``property_id`` or global
    attributes to it would be dropped upstream with a ``UserWarning`` on every read.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = KratosDriver().read(str(_TRUSS))

    assert isinstance(result, Mesh1d)
    dropped = [
        str(w.message) for w in caught if "could not be attached" in str(w.message)
    ]
    assert dropped == [], dropped


def test_two_node_element_edges_resolve_through_the_id_map(tmp_path):
    """The 1D edges carry the file's node ids resolved by position, 0-based."""
    text = (
        "Begin Nodes\n7 0 0 0\n3 1 0 0\n5 2 0 0\nEnd Nodes\n"
        "Begin Elements TrussElement3D2N\n1 1 7 3\n2 1 3 5\nEnd Elements\n"
    )
    result = _read(_write(tmp_path, "edges.mdpa", text))

    assert isinstance(result, Mesh1d)
    edges = result.edge_node_connectivity.data
    # ids 7,3,5 -> positions 0,1,2; edges (7,3) and (3,5) -> (0,1) and (1,2).
    assert sorted(map(sorted, edges.tolist())) == [[0, 1], [1, 2]]


def test_node_only_submodelpart_becomes_a_node_group():
    """A node-only SubModelPart surfaces as a node MeshGroup with 0-based members."""
    groups = _read(_SUBMODELPARTS).groups

    assert "Inlet" in groups
    assert groups["Inlet"].kind == "node"
    # Nodes 1 and 3 -> 0-based indices 0 and 2.
    assert sorted(groups["Inlet"].members.tolist()) == [0, 2]


def test_element_only_submodelpart_becomes_a_face_group():
    """An element-only SubModelPart surfaces as a face MeshGroup indexing faces."""
    groups = _read(_SUBMODELPARTS).groups

    assert groups["Fluid"].kind == "face"
    # Elements 1 and 2 -> faces 0 and 1.
    assert sorted(groups["Fluid"].members.tolist()) == [0, 1]


def test_multi_kind_submodelpart_splits_into_suffixed_groups():
    """A part carrying both nodes and elements becomes two kind-suffixed groups."""
    groups = _read(_SUBMODELPARTS).groups

    assert "Interface" not in groups
    assert groups["Interface (nodes)"].kind == "node"
    assert sorted(groups["Interface (nodes)"].members.tolist()) == [1, 3]
    assert groups["Interface (faces)"].kind == "face"
    assert groups["Interface (faces)"].members.tolist() == [0]


def test_nested_submodelparts_each_become_their_own_group():
    """A nested SubModelPart surfaces under its dotted path alongside its parent."""
    groups = _read(_SUBMODELPARTS).groups

    assert groups["Outer"].kind == "node"
    assert groups["Outer"].members.tolist() == [0]
    assert groups["Outer.Inner"].kind == "node"
    assert groups["Outer.Inner"].members.tolist() == [3]


def test_submodelpart_ids_the_mesh_never_defines_are_dropped(tmp_path):
    """A member id with no matching node/element is dropped, not guessed or raised."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin SubModelPart Wall\n"
        "Begin SubModelPartNodes\n1\n99\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "ghost.mdpa", text)).groups

    # Node 99 is never defined; only node 1 (index 0) survives.
    assert groups["Wall"].members.tolist() == [0]


def test_one_d_network_drops_submodelpart_groups(tmp_path):
    """A 1D (two-node) model with a SubModelPart still returns a Mesh1d, groups dropped."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 2 0 0\nEnd Nodes\n"
        "Begin Elements TrussElement3D2N\n1 1 1 2\n2 1 2 3\nEnd Elements\n"
        "Begin SubModelPart Cable\n"
        "Begin SubModelPartNodes\n1\n2\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
    )
    result = _read(_write(tmp_path, "truss_smp.mdpa", text))

    assert isinstance(result, Mesh1d)


def test_a_mesh_without_submodelparts_has_no_groups():
    """A file carrying no SubModelPart yields an empty groups mapping, not an error."""
    assert _read(_CUBE).groups == {}


def test_submodelpart_conditions_index_faces_for_a_condition_built_mesh(tmp_path):
    """For a condition-built mesh a part's condition ids (not element ids) index faces."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Conditions SurfaceCondition3D3N\n1 1 1 2 3\n2 1 2 4 3\nEnd Conditions\n"
        "Begin SubModelPart Boundary\n"
        "Begin SubModelPartConditions\n1\n2\nEnd SubModelPartConditions\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "cond_smp.mdpa", text)).groups

    assert groups["Boundary"].kind == "face"
    assert sorted(groups["Boundary"].members.tolist()) == [0, 1]


def test_submodelpart_member_block_without_an_open_part_is_ignored(tmp_path):
    """A member block with no enclosing SubModelPart is ignored, not a crash."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin SubModelPartNodes\n1\n2\nEnd SubModelPartNodes\n"
    )
    result = _read(_write(tmp_path, "stray.mdpa", text))

    assert result.groups == {}


def test_duplicate_submodelpart_member_ids_are_deduped(tmp_path):
    """A member id listed twice appears once in the group, in first-seen order."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin SubModelPart Dup\n"
        "Begin SubModelPartNodes\n1\n1\n2\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "dup.mdpa", text)).groups

    assert groups["Dup"].members.tolist() == [0, 1]


def test_unrecognised_inner_block_does_not_break_submodelpart_collection(tmp_path):
    """A SubModelPartData block inside a part is skipped; its member lists still collect."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin SubModelPart Part\n"
        "Begin SubModelPartData\nWEIGHT 1.0\nEnd SubModelPartData\n"
        "Begin SubModelPartNodes\n1\n3\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "smp_data.mdpa", text)).groups

    assert groups["Part"].kind == "node"
    assert sorted(groups["Part"].members.tolist()) == [0, 2]


def test_multi_kind_submodelpart_on_a_condition_built_mesh(tmp_path):
    """On a condition-built mesh a node+condition part splits into node and face groups."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Conditions SurfaceCondition3D3N\n1 1 1 2 3\n2 1 2 4 3\nEnd Conditions\n"
        "Begin SubModelPart Patch\n"
        "Begin SubModelPartNodes\n1\n4\nEnd SubModelPartNodes\n"
        "Begin SubModelPartConditions\n2\nEnd SubModelPartConditions\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "cond_multi.mdpa", text)).groups

    assert groups["Patch (nodes)"].kind == "node"
    assert sorted(groups["Patch (nodes)"].members.tolist()) == [0, 3]
    assert groups["Patch (faces)"].kind == "face"
    assert groups["Patch (faces)"].members.tolist() == [1]


def test_nested_submodelparts_sharing_a_leaf_name_do_not_merge(tmp_path):
    """Two nested parts with the same leaf name stay distinct via their dotted path."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\n2 1 2 4 3\nEnd Elements\n"
        "Begin SubModelPart Fluid\n"
        "Begin SubModelPart Inlet\n"
        "Begin SubModelPartNodes\n1\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
        "End SubModelPart\n"
        "Begin SubModelPart Thermal\n"
        "Begin SubModelPart Inlet\n"
        "Begin SubModelPartNodes\n4\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
        "End SubModelPart\n"
    )
    groups = _read(_write(tmp_path, "collide.mdpa", text)).groups

    assert groups["Fluid.Inlet"].members.tolist() == [0]
    assert groups["Thermal.Inlet"].members.tolist() == [3]


def _groups_shape(result):
    """Map each group name to (kind, sorted members) for round-trip comparison."""
    return {n: (g.kind, sorted(g.members.tolist())) for n, g in result.groups.items()}


def test_submodelpart_groups_round_trip_through_write(tmp_path):
    """Groups read from a model part survive write + re-read (name, kind, members)."""
    original = _read(_SUBMODELPARTS)
    out = tmp_path / "round_trip.mdpa"
    KratosDriver().write(original, str(out))
    reread = _read(str(out))

    assert _groups_shape(reread) == _groups_shape(original)
    assert _groups_shape(original)  # guard: the fixture really does carry groups


def _emitted_submodelpart_names(text):
    """Return the part names from every ``Begin SubModelPart <name>`` line in an .mdpa."""
    marker = "Begin SubModelPart "
    return [
        line.strip()[len(marker) :]
        for line in text.splitlines()
        if line.strip().startswith(marker)
    ]


def test_write_reconstructs_valid_kratos_submodelparts(tmp_path):
    """write() rebuilds single-token parts: multi-kind recombined, nesting re-nested."""
    out = tmp_path / "emit.mdpa"
    KratosDriver().write(_read(_SUBMODELPARTS), str(out))
    text = out.read_text(encoding="utf-8")
    names = _emitted_submodelpart_names(text)

    assert "Begin SubModelPart Inlet" in text
    assert "Begin SubModelPart Fluid" in text
    # The multi-kind Interface part is recombined into ONE single-token part...
    assert "Begin SubModelPart Interface\n" in text
    assert "Interface (nodes)" not in text
    assert "Interface (faces)" not in text
    # ...carrying both inner lists, and the nested Inner is re-nested, not flat-dotted.
    assert "Begin SubModelPart Inner" in text
    assert "Outer.Inner" not in text
    # Every emitted name is a valid single-token Kratos identifier (no spaces).
    assert names
    assert all(" " not in n for n in names), names


def test_write_skips_edge_kind_groups(tmp_path):
    """An edge group has no element in a 2D face mesh, so write() emits nothing for it."""
    base = _read(_SUBMODELPARTS)
    dataset = MeshDataset(
        base.mesh,
        {},
        {},
        groups=[MeshGroup(name="Seam", kind="edge", members=np.array([0]))],
    )
    out = tmp_path / "edge.mdpa"
    KratosDriver().write(dataset, str(out))

    assert "Seam" not in out.read_text(encoding="utf-8")


def _group_element_node_sets(result, name):
    """Return a face group's members as sorted node-id sets, identifying the elements."""
    faces = result.mesh.face_node_connectivity.data
    return sorted(
        tuple(sorted(int(v) for v in faces[f] if int(v) != -1))
        for f in result.groups[name].members
    )


def test_face_group_membership_survives_mixed_width_write(tmp_path):
    """A face group over mixed-width elements keeps the same elements through a write.

    The writer re-emits faces width-sorted (so face indices and element ids both shift);
    this pins that a face group still references the same physical elements afterwards,
    which only holds if the face -> element-id map is correct.
    """
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 1 1 0\n5 2 0 0\nEnd Nodes\n"
        "Begin Elements Element2D4N\n1 1 1 2 4 3\nEnd Elements\n"
        "Begin Elements Element2D3N\n2 1 2 5 4\nEnd Elements\n"
        "Begin SubModelPart Band\n"
        "Begin SubModelPartElements\n1\n2\nEnd SubModelPartElements\n"
        "End SubModelPart\n"
    )
    original = _read(_write(tmp_path, "band.mdpa", text))
    out = tmp_path / "band_round_trip.mdpa"
    KratosDriver().write(original, str(out))
    reread = _read(str(out))

    assert _group_element_node_sets(reread, "Band") == _group_element_node_sets(
        original, "Band"
    )


def test_empty_intermediate_parent_round_trips(tmp_path):
    """A part with no members of its own, only a nested child, is reconstructed on write."""
    text = (
        "Begin Nodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\nEnd Nodes\n"
        "Begin Elements Element2D3N\n1 1 1 2 3\nEnd Elements\n"
        "Begin SubModelPart Shell\n"
        "Begin SubModelPart Skin\n"
        "Begin SubModelPartNodes\n1\nEnd SubModelPartNodes\n"
        "End SubModelPart\n"
        "End SubModelPart\n"
    )
    original = _read(_write(tmp_path, "shell.mdpa", text))
    out = tmp_path / "shell_round_trip.mdpa"
    KratosDriver().write(original, str(out))
    reread = _read(str(out))

    assert "Shell.Skin" in reread.groups
    assert _groups_shape(reread) == _groups_shape(original)
