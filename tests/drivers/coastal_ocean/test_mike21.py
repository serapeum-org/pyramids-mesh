"""Tests for the DHI Mike21 ``.mesh`` reader (D4).

Mike21 is a frame-only text format: a header, node records, an element header, element
records. The tests cover both header layouts (the current EUM 4-field and the legacy
2-field, issue #92), the index base, the projection-to-CRS mapping (a documented trap,
since a DHI name is not a WKT), and the record-shape errors. The legacy-header and
column-order behaviour is anchored on DHI's own vendor samples under
``tests/data/mike21/``.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError

from pyramids_mesh.drivers.coastal_ocean import mike21
from pyramids_mesh.drivers.coastal_ocean.mike21 import (
    Mike21Driver,
    build_minimal_fixture_mike21,
)

_UNIT_SQUARE = """100079 1000 4 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
4 0.0 1.0 0.0 1
2 3 21
1 1 2 3
2 1 3 4
"""

# The same unit square under the legacy 2-field header "<n_nodes> <projection>" (issue
# #92). ``UTM-33`` is a bare DHI label, now resolved to WGS84 UTM-33 (EPSG:32633) with a
# warning (S1).
_UNIT_SQUARE_LEGACY = """4 UTM-33
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
4 0.0 1.0 0.0 1
2 3 21
1 1 2 3
2 1 3 4
"""

_MIKE21_DATA = Path(__file__).parent.parent.parent / "data" / "mike21"


def _write(tmp_path, text, name="domain.mesh"):
    """Write a Mike21 fixture and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_mike21_reads_frame(tmp_path):
    """A unit-square mesh reads into four nodes and two triangular faces."""
    dataset = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE))

    assert dataset.mesh.n_node == 4
    assert dataset.mesh.n_face == 2
    assert dataset.mesh.face_node_connectivity.data.tolist() == [[0, 1, 2], [0, 2, 3]]


def test_mike21_index_base_verified_against_fixture(tmp_path):
    """Connectivity arrives 0-based, with the file's 1-based numbering recorded."""
    dataset = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE))

    connectivity = dataset.mesh.face_node_connectivity
    assert int(connectivity.data.min()) == 0
    assert connectivity.original_start_index == 1


def test_mike21_elevation_becomes_node_variable(tmp_path):
    """The node z column becomes a node-located ``node_z`` variable, not a coordinate."""
    text = _UNIT_SQUARE.replace("1 0.0 0.0 0.0 1", "1 0.0 0.0 2.5 1")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    node_z = dataset.get("node_z")
    assert node_z.location == "node"
    assert node_z.shape == (4,)
    assert node_z.data[0] == 2.5


def test_mike21_non_contiguous_node_ids_resolve_correctly(tmp_path):
    """Gapped node ids are resolved by position, so a renumbered mesh is wired right."""
    text = """100079 1000 4 LONG/LAT
10 0.0 0.0 0.0 1
20 1.0 0.0 0.0 1
30 1.0 1.0 0.0 1
40 0.0 1.0 0.0 1
2 3 21
1 10 20 30
2 10 30 40
"""
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.face_node_connectivity.data.tolist() == [[0, 1, 2], [0, 2, 3]]


def test_mike21_quad_padding_zero_becomes_fill(tmp_path):
    """A triangle padded with a trailing ``0`` in a quad mesh gets ``-1`` fill."""
    text = """100079 1000 4 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
4 0.0 1.0 0.0 1
2 4 21
1 1 2 3 4
2 1 3 4 0
"""
    dataset = Mike21Driver().read(_write(tmp_path, text))

    rows = dataset.mesh.face_node_connectivity.data.tolist()
    assert rows[0] == [0, 1, 2, 3]
    assert rows[1] == [0, 2, 3, -1]


def test_mike21_bare_longlat_resolves_to_wgs84(tmp_path):
    """The bare ``LONG/LAT`` label resolves to WGS84 geographic (EPSG:4326), with a warning (S1)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        dataset = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE))

    # The resolved EPSG lands on the wrapped mesh, and also on the dataset: the 2-D construct
    # path widens an int EPSG to crs_wkt via _crs_wkt_from (matching the 1-D path), so
    # dataset.epsg reads it back. (It once dropped an int EPSG here; corrected with A3, guarded
    # by test_base.py::test_crs_reaches_crs_wkt_for_both_an_int_and_a_string.)
    assert dataset.mesh.crs == 4326
    assert dataset.epsg == 4326


def test_mike21_unknown_projection_label_leaves_crs_none(tmp_path):
    """A label whose datum cannot be assumed (``NON-UTM``) leaves the CRS unset, no warning."""
    import warnings as _w

    text = _UNIT_SQUARE.replace("LONG/LAT", "NON-UTM")
    with _w.catch_warnings():
        _w.simplefilter("error")
        dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.crs_wkt is None
    assert dataset.mesh.crs is None


def test_mike21_epsg_projection_is_carried(tmp_path):
    """A numeric projection the PROJ database validates is carried as an EPSG code."""
    text = _UNIT_SQUARE.replace("LONG/LAT", "32632")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.crs == 32632


def test_mike21_unknown_epsg_projection_leaves_crs_none(tmp_path):
    """A numeric projection PROJ does not recognise is refused, not carried blindly."""
    text = _UNIT_SQUARE.replace("LONG/LAT", "999999")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.crs is None


def test_mike21_wkt_projection_is_carried(tmp_path):
    """A real WKT projection string is validated and carried."""
    from osgeo import osr

    reference = osr.SpatialReference()
    reference.ImportFromEPSG(32632)
    wkt = reference.ExportToWkt()
    text = _UNIT_SQUARE.replace("LONG/LAT", wkt)
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.crs_wkt is not None
    assert "UTM" in dataset.crs_wkt


def test_mike21_garbage_wkt_projection_leaves_crs_none(tmp_path):
    """A WKT-looking string that does not validate is left as None, not carried."""
    text = _UNIT_SQUARE.replace("LONG/LAT", 'PROJCS["not a real projection"]')
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.crs_wkt is None


def test_mike21_boundary_code_is_carried_as_node_variable(tmp_path):
    """The node boundary code is carried as a node-located ``boundary_code`` variable."""
    text = _UNIT_SQUARE.replace("1 0.0 0.0 0.0 1", "1 0.0 0.0 0.0 2")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert "boundary_code" in dataset.variable_names
    code = dataset.get("boundary_code")
    assert code.location == "node"
    assert code.shape == (4,)
    # the first node's boundary code was 2, the rest 1
    assert code.data.tolist() == [2, 1, 1, 1]


def test_mike21_non_integer_boundary_code_is_not_carried(tmp_path):
    """A non-integer boundary column still reads, but yields no ``boundary_code``.

    The reader tolerates a non-integer boundary token (it never validated that column);
    rather than fabricate a code, it simply does not build the variable in that case.
    """
    text = _UNIT_SQUARE.replace("1 0.0 0.0 0.0 1", "1 0.0 0.0 0.0 open")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.n_node == 4
    assert "boundary_code" not in dataset.variable_names


def test_mike21_clockwise_face_is_reversed(tmp_path):
    """A clockwise element is wound counter-clockwise by the base validator."""
    text = """100079 1000 3 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 1.0 0.0 1
3 1.0 0.0 0.0 1
1 3 21
1 1 2 3
"""
    dataset = Mike21Driver().read(_write(tmp_path, text))

    row = dataset.mesh.face_node_connectivity.data[0]
    vertices = row[row != -1]
    xs = dataset.mesh.node_x[vertices]
    ys = dataset.mesh.node_y[vertices]
    signed_area2 = float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    assert signed_area2 > 0


def test_mike21_empty_file_is_refused(tmp_path):
    """An empty file is refused rather than read as an empty mesh."""
    with pytest.raises(FileFormatNotSupportedError, match="is empty"):
        Mike21Driver().read(_write(tmp_path, ""))


def test_mike21_short_node_record_is_refused(tmp_path):
    """A node record missing its z and boundary columns is refused."""
    text = """100079 1000 1 LONG/LAT
1 0.0 0.0
2 3 21
1 1 2 3
"""
    with pytest.raises(FileFormatNotSupportedError, match="short node record"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_truncated_before_elements_is_refused(tmp_path):
    """A file whose node count outruns its records is refused, naming what is missing."""
    text = """100079 1000 9 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
"""
    with pytest.raises(FileFormatNotSupportedError, match="ends before"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_non_numeric_coordinate_names_the_record(tmp_path):
    """A non-numeric coordinate is refused with the record and file named."""
    text = _UNIT_SQUARE.replace("1 0.0 0.0 0.0 1", "1 east 0.0 0.0 1")
    with pytest.raises(FileFormatNotSupportedError, match="malformed node record"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_undefined_node_reference_is_refused(tmp_path):
    """An element referencing a node id no record defines is refused."""
    text = _UNIT_SQUARE.replace("1 1 2 3", "1 1 2 99")
    with pytest.raises(ValueError, match="node id 99"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_can_open_false_on_junk(tmp_path):
    """``can_open`` declines empty, foreign and directory paths without raising."""
    driver = Mike21Driver()
    empty = tmp_path / "empty.mesh"
    empty.write_bytes(b"")
    foreign = tmp_path / "other.mesh"
    foreign.write_text("not a header line at all\n", encoding="utf-8")
    directory = tmp_path / "folder"
    directory.mkdir()

    assert driver.can_open(str(empty)) is False
    assert driver.can_open(str(foreign)) is False
    assert driver.can_open(str(directory)) is False
    assert driver.can_open(str(tmp_path / "absent.mesh")) is False


def test_mike21_can_open_true_on_a_real_header(tmp_path):
    """A file whose first line parses as a header is recognised."""
    assert Mike21Driver().can_open(_write(tmp_path, _UNIT_SQUARE)) is True


def test_mike21_suffix_is_required(tmp_path):
    """Right content under a suffix the driver does not claim is still declined."""
    path = tmp_path / "domain.txt"
    path.write_text(_UNIT_SQUARE, encoding="utf-8")

    assert Mike21Driver().can_open(str(path)) is False


def test_mike21_committed_fixture_reads_and_matches_the_builder(tmp_path):
    """The committed fixture reads, and matches ``build_minimal_fixture_mike21``."""
    committed = Path(__file__).parent.parent.parent / "data" / "minimal.mesh"
    dataset = Mike21Driver().read(str(committed))

    assert dataset.mesh.n_node == 4
    assert dataset.mesh.n_face == 2

    generated = tmp_path / "generated.mesh"
    build_minimal_fixture_mike21(str(generated))
    assert generated.read_text(encoding="utf-8") == committed.read_text(
        encoding="utf-8"
    )


def test_mike21_empty_projection_maps_to_none():
    """``_projection_to_crs`` returns None for an empty projection field directly.

    The Mike21 header always carries a projection token, so the empty case is reached
    only by calling the mapper directly; it is covered here rather than left dark.
    """
    assert mike21._projection_to_crs("") is None


def test_mike21_unrecognised_header_is_refused(tmp_path):
    """A first line with no integer node count in either layout is refused.

    Neither the EUM 4-field nor the legacy 2-field layout applies when the line does not
    start with an integer, so it is rejected as a header rather than read on.
    """
    with pytest.raises(FileFormatNotSupportedError, match="unrecognised header"):
        Mike21Driver().read(_write(tmp_path, "LONG LAT only\n1 0 0 0 1\n"))


def test_mike21_short_element_header_is_refused(tmp_path):
    """An element header with fewer than three fields is refused."""
    text = """100079 1000 1 LONG/LAT
1 0.0 0.0 0.0 1
2 3
1 1 2 3
"""
    with pytest.raises(FileFormatNotSupportedError, match="short element header"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_unusable_element_block_is_refused(tmp_path):
    """An element header declaring zero elements or fewer than three nodes is refused."""
    text = """100079 1000 3 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
0 3 21
"""
    with pytest.raises(FileFormatNotSupportedError, match="not a usable element block"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_short_element_record_is_refused(tmp_path):
    """An element record with fewer than three node ids is refused."""
    text = """100079 1000 3 LONG/LAT
1 0.0 0.0 0.0 1
2 1.0 0.0 0.0 1
3 1.0 1.0 0.0 1
1 3 21
1 1 2
"""
    with pytest.raises(FileFormatNotSupportedError, match="short element record"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_non_integer_node_count_is_refused(tmp_path):
    """A header whose node-count field is not an integer is refused as unrecognised.

    With a non-integer in the EUM count position, the line no longer classifies as the
    EUM layout, and its first field is not an integer either, so it is not a legacy
    header -- it is rejected rather than read with a wrong count.
    """
    text = """abc 1000 4 LONG/LAT
1 0.0 0.0 0.0 1
1 3 21
1 1 2 3
"""
    with pytest.raises(FileFormatNotSupportedError, match="unrecognised header"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_wkt_projection_with_internal_spacing_is_preserved(tmp_path):
    """A WKT projection keeps its internal spacing instead of being whitespace-collapsed.

    The projection is taken from the raw header line, so a WKT carrying tabs or runs of
    spaces reaches PROJ as written rather than re-joined on single spaces.
    """
    from osgeo import osr

    reference = osr.SpatialReference()
    reference.ImportFromEPSG(32632)
    wkt = reference.ExportToWkt()
    spaced = wkt.replace(",", ",  ")  # introduce double spaces PROJ still parses
    text = _UNIT_SQUARE.replace("LONG/LAT", spaced)
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.crs_wkt is not None
    assert "UTM" in dataset.crs_wkt


def test_mike21_importable_but_invalid_wkt_falls_back_to_none(tmp_path):
    """A WKT that imports but fails PROJ validation leaves crs None, not a crash."""
    wkt = (
        'PROJCS["x",GEOGCS["y",DATUM["z",SPHEROID["s",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["deg",0.0174]],PROJECTION["Mercator_1SP"],'
        'UNIT["m",1]]'
    )
    text = _UNIT_SQUARE.replace("LONG/LAT", wkt)
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.crs_wkt is None


def test_mike21_blank_lines_between_records_are_skipped(tmp_path):
    """Blank lines between records are ignored rather than breaking the fixed order."""
    text = _UNIT_SQUARE.replace("2 3 21\n", "\n2 3 21\n")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.n_node == 4
    assert dataset.mesh.n_face == 2


def test_mike21_reads_legacy_two_field_header(tmp_path):
    """The legacy ``<n_nodes> <projection>`` header reads like the EUM one (issue #92).

    The real DHI samples -- ``Oresund.mesh``, ``odense_rough.mesh`` -- use this older
    header, in which the node count is the first field, not the third.
    """
    dataset = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE_LEGACY))

    assert dataset.mesh.n_node == 4
    assert dataset.mesh.n_face == 2
    assert dataset.mesh.face_node_connectivity.data.tolist() == [[0, 1, 2], [0, 2, 3]]


def test_mike21_can_open_true_on_legacy_header(tmp_path):
    """Auto-detection claims a legacy 2-field file, not only an EUM 4-field one."""
    assert Mike21Driver().can_open(_write(tmp_path, _UNIT_SQUARE_LEGACY)) is True


def test_mike21_legacy_header_epsg_projection_is_carried(tmp_path):
    """The projection after a legacy header is mapped just like after an EUM header.

    The projection field sits at index 1 in the legacy layout rather than index 3, so a
    real EPSG code there must still be found and carried.
    """
    text = _UNIT_SQUARE_LEGACY.replace("4 UTM-33", "4 32632")
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert dataset.mesh.crs == 32632


def test_mike21_ambiguous_header_disambiguated_by_records(tmp_path):
    """An ambiguous header is read with the count the records actually support (M4).

    ``3 11 22 ZONE`` classifies as EUM (count 22) but is also a plausible legacy header
    (count 3, projection ``11 22 ZONE``). The file holds 3 node records, so the EUM reading
    runs out and only the legacy count 3 consumes the file; the reader must pick legacy.
    """
    text = (
        "3 11 22 ZONE\n"
        "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 0.0 1.0 0.0 1\n"
        "1 3 21\n1 1 2 3\n"
    )
    dataset = Mike21Driver().read(_write(tmp_path, text))

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (3, 1)


def test_mike21_legacy_header_bare_utm_resolves_to_wgs84(tmp_path):
    """A bare ``UTM-33`` after a legacy header resolves to WGS84 UTM-33 (EPSG:32633) (S1)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        dataset = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE_LEGACY))

    assert dataset.mesh.crs == 32633


def test_mike21_legacy_header_reads_mixed_quad_and_triangle(tmp_path):
    """A legacy-header mesh mixing a quad and a triangle pads the triangle to fill.

    This is the legacy header combined with the quad-padding path: the triangle's fourth
    column is the ``0`` pad, which becomes ``-1`` fill.
    """
    text = (
        "5 UTM-33\n"
        "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 1.0 1.0 0.0 1\n"
        "4 0.0 1.0 0.0 1\n5 2.0 0.0 0.0 1\n"
        "2 4 25\n"
        "1 1 2 3 4\n"
        "2 2 5 3 0\n"
    )
    dataset = Mike21Driver().read(_write(tmp_path, text))
    rows = dataset.mesh.face_node_connectivity.data.tolist()

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (5, 2)
    assert rows[0] == [0, 1, 2, 3]
    assert rows[1][3] == -1


def test_mike21_legacy_header_with_crlf_line_endings_reads(tmp_path):
    """A legacy file with CRLF line endings reads: the ``\\r`` is stripped, not parsed."""
    path = tmp_path / "crlf.mesh"
    path.write_bytes(_UNIT_SQUARE_LEGACY.replace("\n", "\r\n").encode("utf-8"))
    dataset = Mike21Driver().read(str(path))

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (4, 2)


def test_mike21_reads_committed_legacy_vendor_file():
    """The committed DHI ``odense_rough`` sample (legacy header, triangles) reads.

    The first node's coordinates are asserted, not just the counts, to pin the
    node-record column order (x before y): the first record is
    ``1 218234.75 6158181.03 ...``, so a swapped x/y column would flip the UTM-33 easting
    (~218 234) and northing (~6 158 181) and fail here.
    """
    path = _MIKE21_DATA / "odense_rough_legacy_header.mesh"
    dataset = Mike21Driver().read(str(path))

    assert dataset.mesh.n_node == 399
    assert dataset.mesh.n_face == 654
    assert dataset.mesh.node_x[0] == pytest.approx(218234.754787612, abs=1e-3)
    assert dataset.mesh.node_y[0] == pytest.approx(6158181.03268845, abs=1e-3)


def test_mike21_reads_committed_legacy_quad_vendor_file():
    """The committed DHI ``odense_rough_quads`` sample (legacy header, mixed) reads.

    The first node's coordinates pin the column order as in the triangle sample: the
    first record is ``1 212437.69 6157513.14 ...`` (UTM-33 easting then northing).
    """
    path = _MIKE21_DATA / "odense_rough_quads_legacy_header.mesh"
    dataset = Mike21Driver().read(str(path))

    assert dataset.mesh.n_node == 535
    assert dataset.mesh.n_face == 724
    assert dataset.mesh.node_x[0] == pytest.approx(212437.69349466471, abs=1e-3)
    assert dataset.mesh.node_y[0] == pytest.approx(6157513.1362837097, abs=1e-3)


def test_mike21_eum_header_with_non_integer_count_is_refused(tmp_path):
    """A 4-field EUM header whose node-count field is non-integer is refused clearly.

    Two leading integer codes then a non-integer where the count belongs is a malformed
    EUM header, not a legacy one; the read names the bad count field rather than taking
    the EUM item code (``100079``) as the count and failing further down the file.
    """
    text = "100079 1000 many LONG/LAT\n1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n"
    with pytest.raises(FileFormatNotSupportedError, match="malformed EUM header"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_unicode_digit_count_is_declined_not_crashed(tmp_path):
    """A header count written with a Unicode digit is declined, never raised through.

    ``str.isdigit`` accepts superscript and other-script digits that ``int`` rejects, so
    the header check must agree with ``int``: the sniff returns False and the read raises
    the documented ``FileFormatNotSupportedError`` rather than leaking a ``ValueError``.
    """
    path = tmp_path / "unicode.mesh"
    path.write_text("100079 1000 ² LONG/LAT\n1 0.0 0.0 0.0 1\n", encoding="utf-8")

    assert Mike21Driver().can_open(str(path)) is False
    with pytest.raises(FileFormatNotSupportedError):
        Mike21Driver().read(str(path))


def test_mike21_zero_node_count_header_is_refused(tmp_path):
    """A header declaring zero nodes is refused rather than read as an empty mesh."""
    with pytest.raises(FileFormatNotSupportedError, match="unrecognised header"):
        Mike21Driver().read(_write(tmp_path, "0 UTM-33\n1 3 21\n1 1 2 3\n"))


def test_mike21_eum_header_with_zero_count_is_refused_as_non_positive(tmp_path):
    """An EUM header declaring zero nodes names the non-positive count, not 'not integer'.

    ``0`` is a valid integer, so the diagnosis must point at the real problem -- a
    non-positive node count -- rather than claiming the count field is not an integer.
    """
    text = "100079 1000 0 LONG/LAT\n2 3 21\n1 1 2 3\n"
    with pytest.raises(FileFormatNotSupportedError, match="not a positive integer"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_can_open_declines_foreign_integer_leading_file(tmp_path):
    """A foreign ``.mesh`` whose first line is ``<int> <word>`` is declined, not claimed.

    The legacy header is a weak signature on its own (one leading integer), so the sniff
    also requires a node-record-shaped second line; a generic integer-leading file has
    none and is left for another driver rather than taken into ``read`` to fail there.
    """
    driver = Mike21Driver()
    lone = _write(tmp_path, "4\n", name="lone.mesh")
    worded = _write(tmp_path, "100 vertices\nfoo bar\n", name="worded.mesh")
    count_only = _write(tmp_path, "1234\nnot a node record\n", name="count.mesh")

    assert driver.can_open(lone) is False
    assert driver.can_open(worded) is False
    assert driver.can_open(count_only) is False


def test_mike21_can_open_declines_a_medit_mesh(tmp_path):
    """A MEDIT ``.mesh`` (``MeshVersionFormatted`` signature) is not claimed by Mike21."""
    medit = _write(
        tmp_path,
        "MeshVersionFormatted 2\nDimension\n3\nVertices\n4\n0 0 0 1\n",
        name="medit.mesh",
    )

    assert Mike21Driver().can_open(medit) is False


def test_mike21_can_open_declines_a_headerless_node_file(tmp_path):
    """A ``.mesh`` opening with a node record (no header) is declined by the sniff."""
    headerless = _write(
        tmp_path, "1 10.0 20.0 0.0 1\n2 11.0 21.0 0.0 1\n", name="headerless.mesh"
    )

    assert Mike21Driver().can_open(headerless) is False


def test_mike21_can_open_a_header_with_a_very_long_projection(tmp_path):
    """A header whose projection is larger than one read buffer is still auto-detected.

    The sniff must read far enough to reach the node record after a long (WKT) projection
    so ``can_open`` agrees with ``read``; a fixed small window would miss the second line
    and decline a file ``read`` parses.
    """
    long_proj = "PROJCS[" + "A" * 8300 + "]"
    text = (
        f"4 {long_proj}\n"
        "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 1.0 1.0 0.0 1\n4 0.0 1.0 0.0 1\n"
        "2 3 21\n1 1 2 3\n2 1 3 4\n"
    )
    path = _write(tmp_path, text)

    assert Mike21Driver().can_open(path) is True
    assert Mike21Driver().read(path).mesh.n_node == 4


def test_mike21_headerless_node_file_is_refused_at_the_header(tmp_path):
    """A file that opens with a node record is refused as an unrecognised header.

    The first line has node-record shape, not header shape, so the read declines at the
    header line rather than mislabelling a failure several records further down.
    """
    text = "1 10.0 20.0 0.0 1\n2 11.0 21.0 0.0 1\n3 12.0 22.0 0.0 1\n"
    with pytest.raises(FileFormatNotSupportedError, match="unrecognised header"):
        Mike21Driver().read(_write(tmp_path, text))


def test_mike21_can_open_skips_a_blank_line_before_the_first_node(tmp_path):
    """The sniff skips a blank line between the header and the first node record.

    It collects the first two *non-blank* lines, so a blank separator after the header
    does not make it miss the node record and wrongly decline the file.
    """
    text = (
        "4 UTM-33\n\n"
        "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 1.0 1.0 0.0 1\n4 0.0 1.0 0.0 1\n"
        "2 3 21\n1 1 2 3\n2 1 3 4\n"
    )

    assert Mike21Driver().can_open(_write(tmp_path, text)) is True


def test_mike21_can_open_matches_read_on_noninteger_boundary(tmp_path):
    """Sniff accepts a non-integer boundary column, because ``read`` does not validate it.

    ``_read_nodes`` reads the id and the three coordinates and ignores the boundary code,
    so the sniff must not decline a file over a boundary token ``read`` never checks.
    """
    text = (
        "4 UTM-33\n"
        "1 0.0 0.0 0.0 open\n2 1.0 0.0 0.0 open\n"
        "3 1.0 1.0 0.0 open\n4 0.0 1.0 0.0 open\n"
        "2 3 21\n1 1 2 3\n2 1 3 4\n"
    )
    path = _write(tmp_path, text)

    assert Mike21Driver().can_open(path) is True
    assert Mike21Driver().read(path).mesh.n_node == 4


class TestIsInt:
    """Tests for the ``_is_int`` header-field predicate."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("4", True),
            ("0", True),
            ("100079", True),
            ("-5", False),
            ("+4", False),
            ("1_000", False),
            ("many", False),
            ("", False),
            ("3.5", False),
            ("1e3", False),
            ("UTM-33", False),
        ],
    )
    def test_is_int(self, value, expected):
        """``_is_int`` is True only for unsigned base-10 digit text.

        Args:
            value: The field text to classify.
            expected: Whether it should be recognised as an integer.

        Test scenario:
            Unsigned base-10 digit runs (including zero) are True; signed, grouped
            (``1_000``), float, exponent, name and empty forms are False.
        """
        assert mike21._is_int(value) is expected, f"_is_int({value!r}) != {expected}"


class TestClassifyHeader:
    """Tests for ``_classify_header``, the shared EUM/legacy header discriminator."""

    @pytest.mark.parametrize(
        "tokens, expected",
        [
            (["100079", "1000", "4", "LONG/LAT"], (4, 3)),
            (["100079", "1000", "798"], (798, 3)),
            (["399", "UTM-33"], (399, 1)),
            (["399", "32632"], (399, 1)),
            (["4"], None),
            (["100079", "1000", "many", "LONG/LAT"], None),
            (["399", "123", "456", "Zone"], (456, 3)),
            (["1", "0.0", "0.0", "0.0", "1"], None),
            (["LONG", "LAT", "only"], None),
            ([], None),
            (["0", "UTM-33"], None),
            (["100079", "1000", "0", "LONG/LAT"], None),
            (["-5", "UTM-33"], None),
        ],
    )
    def test_classify_header(self, tokens, expected):
        """``_classify_header`` locates the node count and projection, or declines.

        Args:
            tokens: The whitespace-split first line.
            expected: ``(node_count, projection_index)`` or ``None``.

        Test scenario:
            Three leading integers select the EUM layout (count at index 2, projection
            at 3); a single leading integer with a projection selects the legacy layout
            (count at 0, projection at 1). None is returned for: a node-record-shaped
            line, a lone integer, an EUM-shaped line whose count field is non-integer,
            and any line with no positive integer count (empty, non-numeric, zero,
            negative). A legacy projection beginning with two integers is the documented
            ambiguous case -- it is read as EUM ``(456, 3)`` rather than refused.
        """
        assert mike21._classify_header(tokens) == expected, (
            f"_classify_header({tokens!r}) != {expected}"
        )


class TestMike21Writer:
    """Round-trip tests for the Mike21 .mesh writer (W4)."""

    _COMMITTED = Path(__file__).parent.parent.parent / "data" / "minimal.mesh"

    def test_round_trip_preserves_mesh_and_node_z(self, tmp_path):
        """Nodes, faces, the 1-based base and node_z survive read -> write -> read."""
        before = Mike21Driver().read(str(self._COMMITTED))
        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        after = Mike21Driver().read(str(out))
        assert (after.mesh.n_node, after.mesh.n_face) == (
            before.mesh.n_node,
            before.mesh.n_face,
        )
        np.testing.assert_array_equal(
            after.mesh.face_node_connectivity.data,
            before.mesh.face_node_connectivity.data,
        )
        assert after.mesh.face_node_connectivity.original_start_index == 1
        np.testing.assert_allclose(after.mesh.node_x, before.mesh.node_x)
        np.testing.assert_allclose(after.get("node_z").data, before.get("node_z").data)

    def test_round_trip_preserves_boundary_code(self, tmp_path):
        """Per-node boundary codes survive read -> write -> read (M2)."""
        text = (
            "100079 1000 4 LONG/LAT\n"
            "1 0.0 0.0 0.0 2\n2 1.0 0.0 0.0 3\n"
            "3 1.0 1.0 0.0 1\n4 0.0 1.0 0.0 0\n"
            "2 3 21\n1 1 2 3\n2 1 3 4\n"
        )
        before = Mike21Driver().read(_write(tmp_path, text))
        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        after = Mike21Driver().read(str(out))

        np.testing.assert_array_equal(
            after.get("boundary_code").data, before.get("boundary_code").data
        )
        assert after.get("boundary_code").data.tolist() == [2, 3, 1, 0]

    def test_writer_boundary_code_none_when_absent(self):
        """`_writer_boundary_code` returns None when the dataset carries no code column."""
        dataset = type("_Dataset", (), {"variable_names": ()})()
        assert mike21._writer_boundary_code(dataset, 4) is None

    def test_round_trip_preserves_an_epsg_projection(self, tmp_path):
        """A UTM-33 mesh round-trips to EPSG:32633, not the LONG/LAT placeholder (review H1).

        S1 resolves ``UTM-33`` to an int ``mesh.crs`` (32633) with ``crs_wkt`` unset; the
        writer must serialise that EPSG (as a numeric projection the reader validates), not
        fall through to ``LONG/LAT`` and silently rewrite the file to EPSG:4326.
        """
        with pytest.warns(UserWarning, match="assuming WGS84"):
            before = Mike21Driver().read(_write(tmp_path, _UNIT_SQUARE_LEGACY))
        assert before.mesh.crs == 32633

        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        # the projection is written as the numeric EPSG, so the re-read needs no warning
        after = Mike21Driver().read(str(out))
        assert after.mesh.crs == 32633

    def test_round_trip_preserves_absent_crs(self, tmp_path):
        """A mesh with no resolvable CRS round-trips to None, not a fabricated 4326 (review M1).

        S1 maps ``LONG/LAT`` to EPSG:4326, so the writer's no-CRS placeholder must be a label
        the reader leaves ``None`` (``NON-UTM``) -- writing ``LONG/LAT`` would fabricate 4326.
        """
        import warnings as _w

        text = (
            "999 42 3 NON-UTM\n"
            "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 0.0 1.0 0.0 1\n"
            "1 3 21\n1 1 2 3\n"
        )
        with _w.catch_warnings():
            _w.simplefilter("error")  # NON-UTM must not warn (stays None)
            before = Mike21Driver().read(_write(tmp_path, text))
        assert before.mesh.crs is None

        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        with _w.catch_warnings():
            _w.simplefilter("error")
            after = Mike21Driver().read(str(out))
        assert after.mesh.crs is None

    def test_round_trip_preserves_eum_codes(self, tmp_path):
        """Non-default EUM item/unit codes survive read -> write -> read (M3)."""
        text = (
            "999 42 3 NON-UTM\n"
            "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 0.0 1.0 0.0 1\n"
            "1 3 21\n1 1 2 3\n"
        )
        before = Mike21Driver().read(_write(tmp_path, text))
        assert before.global_attributes["eum_item"] == 999
        assert before.global_attributes["eum_unit"] == 42

        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        assert out.read_text(encoding="utf-8").splitlines()[0].startswith("999 42 3")

        after = Mike21Driver().read(str(out))
        assert after.global_attributes["eum_item"] == 999
        assert after.global_attributes["eum_unit"] == 42

    def test_legacy_header_has_no_eum_codes_and_writer_uses_defaults(self, tmp_path):
        """A legacy header carries no EUM codes, so the writer emits the documented defaults."""
        import warnings as _w

        text = (
            "3 NON-UTM\n"
            "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 0.0 1.0 0.0 1\n"
            "1 3 21\n1 1 2 3\n"
        )
        with _w.catch_warnings():
            _w.simplefilter("error")  # NON-UTM must not warn
            before = Mike21Driver().read(_write(tmp_path, text))
        assert "eum_item" not in before.global_attributes

        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        header = out.read_text(encoding="utf-8").splitlines()[0]
        assert header.startswith(f"{mike21._DEFAULT_ITEM} {mike21._DEFAULT_UNIT} 3")

    def test_writer_eum_codes_defaults_when_absent(self):
        """`_writer_eum_codes` falls back to the defaults when no codes are carried."""
        dataset = type("_Dataset", (), {"global_attributes": {}})()
        assert mike21._writer_eum_codes(dataset) == (
            mike21._DEFAULT_ITEM,
            mike21._DEFAULT_UNIT,
        )

    def test_triangle_in_a_quad_table_pads_with_zero(self, tmp_path):
        """A mixed quad+triangle mesh round-trips, the triangle padded to the quad width."""
        text = (
            "100079 1000 5 LONG/LAT\n"
            "1 0.0 0.0 0.0 1\n2 1.0 0.0 0.0 1\n3 1.0 1.0 0.0 1\n"
            "4 0.0 1.0 0.0 1\n5 2.0 0.0 0.0 1\n"
            "2 4 21\n"
            "1 1 2 3 4\n"
            "2 2 5 3 0\n"
        )
        before = Mike21Driver().read(_write(tmp_path, text))
        out = tmp_path / "out.mesh"
        before.io.to_file(str(out), driver="mike21")
        after = Mike21Driver().read(str(out))
        np.testing.assert_array_equal(
            after.mesh.face_node_connectivity.data,
            before.mesh.face_node_connectivity.data,
        )

    def test_write_without_faces_is_refused(self, tmp_path):
        """A faces-less dataset cannot be written as a Mike21 mesh."""
        mesh = type("_Mesh", (), {"face_node_connectivity": None})()
        ds = type("_Dataset", (), {"mesh": mesh})()
        with pytest.raises(FileFormatNotSupportedError, match="no face connectivity"):
            Mike21Driver().write(ds, str(tmp_path / "out.mesh"))

    def test_write_wide_face_is_refused(self, tmp_path):
        """A face with more than four vertices (e.g. an E6T) is refused, not mislabelled.

        Mike21 has only triangle and quad element types, so a 6-node face must raise
        rather than be written with a triangle type code and six node ids.
        """
        conn = type(
            "_Conn",
            (),
            {"data": np.array([[0, 1, 2, 3, 4, 5]]), "original_start_index": 1},
        )()
        mesh = type(
            "_Mesh",
            (),
            {
                "face_node_connectivity": conn,
                "node_x": np.arange(6, dtype=float),
                "node_y": np.arange(6, dtype=float),
            },
        )()
        ds = type("_Dataset", (), {"mesh": mesh, "variable_names": ()})()
        with pytest.raises(FileFormatNotSupportedError, match="triangle"):
            Mike21Driver().write(ds, str(tmp_path / "out.mesh"))

    def test_writer_node_z_none_when_absent(self):
        """`_writer_node_z` returns None when the dataset carries no node_z column."""
        dataset = type("_Dataset", (), {"variable_names": ()})()
        assert mike21._writer_node_z(dataset, 3) is None

    def test_declares_write_mesh(self):
        """The driver advertises the write_mesh capability."""
        assert "write_mesh" in Mike21Driver.capabilities
