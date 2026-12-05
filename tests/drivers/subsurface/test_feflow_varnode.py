"""FEFLOW VARNODE variable-valence connectivity (plan task 3).

A mixed-element deck stores connectivity in `VARNODE` (not the fixed-valence `NODE`), with
`DIMENS` carrying `nodes_per_element = 0`. The first `VARNODE` row is
`<n_elements> <min_valence> <max_valence>`; each element row is `<type-code> <node id>...`.
The reader packs the ragged lists into a fill-padded face table, for both the flat 2-D path
and the layered path (a mixed prism/hex column stack).
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader


def _reader(tmp_path, text: str) -> _FeflowReader:
    path = tmp_path / "varnode.fem"
    path.write_text(text)
    return _FeflowReader(str(path))


# A flat 2-D mixed surface: a triangle (type 6) beside a quad (type 9), five shared nodes.
_FLAT_MIXED = (
    "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
    "DIMENS\n  5   2   0\nSCALE\n 1,0,1,0,1,0\n"
    "VARNODE\n 2 3 4\n 6 1 2 3\n 9 1 3 4 5\n"
    "COOR\n 0.0, 1.0, 1.0, 0.0, 2.0,  0.0, 0.0, 1.0, 1.0, 0.5\nEND\n"
)


def test_parse_varnode_drops_the_type_code_and_keeps_node_ids(tmp_path):
    """The header row is consumed; each element row yields its 1-based node ids only."""
    reader = _reader(tmp_path, _FLAT_MIXED)
    elements = reader._parse_varnode(reader._read_sections())
    assert elements == [[1, 2, 3], [1, 3, 4, 5]]


def test_flat_mixed_deck_builds_a_fill_padded_face_table(tmp_path):
    """A triangle beside a quad comes back rectangular, the triangle fill-padded."""
    parsed = _reader(tmp_path, _FLAT_MIXED).build()
    assert parsed.volume is None
    assert parsed.faces.shape == (2, 4)
    assert parsed.faces[0].tolist() == [1, 2, 3, 0]  # 0 == _FILL
    assert parsed.faces[1].tolist() == [1, 3, 4, 5]


def test_flat_mixed_deck_reads_through_the_driver(tmp_path):
    """The full read builds a 2-D MeshDataset (two faces, five nodes, no volume)."""
    path = tmp_path / "mixed.fem"
    path.write_text(_FLAT_MIXED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = MeshDataset.read_file(str(path), driver="feflow")
    assert dataset.volume_topology is None
    assert dataset.mesh.n_node == 5
    assert dataset.mesh.n_face == 2


def test_varnode_header_that_is_not_a_count_is_rejected(tmp_path):
    """A non-integer VARNODE header count is declined with a clear message."""
    # The header count must start non-alpha (else _read_sections reads it as a section
    # header); "3.5" reaches _parse_varnode's int() and fails there.
    bad = (
        "PROBLEM:\nDIMENS\n  3   1   0\n"
        "VARNODE\n 3.5 3 3\n 6 1 2 3\nCOOR\n 0 1 0 0 0 1\nEND\n"
    )
    reader = _reader(tmp_path, bad)
    sections = reader._read_sections()
    with pytest.raises(FileFormatNotSupportedError, match="VARNODE header"):
        reader._parse_varnode(sections)


def test_varnode_missing_element_rows_is_rejected(tmp_path):
    """A VARNODE header that over-counts the element rows is declined."""
    short = (
        "PROBLEM:\nDIMENS\n  3   5   0\n"
        "VARNODE\n 5 3 3\n 6 1 2 3\nCOOR\n 0 1 0 0 0 1\nEND\n"
    )
    reader = _reader(tmp_path, short)
    sections = reader._read_sections()
    with pytest.raises(FileFormatNotSupportedError, match="declares 5 elements"):
        reader._parse_varnode(sections)


def test_varnode_non_numeric_element_row_is_rejected(tmp_path):
    """A corrupt (non-integer) VARNODE node token is declined, not a bare ValueError."""
    bad = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
        "DIMENS\n  3   1   0\nSCALE\n 1,0,1,0,1,0\n"
        "VARNODE\n 1 3 3\n 6 1 X 3\nCOOR\n 0 1 0 0 0 1\nEND\n"
    )
    reader = _reader(tmp_path, bad)
    sections = reader._read_sections()
    with pytest.raises(FileFormatNotSupportedError, match="non-numeric"):
        reader._parse_varnode(sections)


def test_layered_varnode_deck_extrudes_the_mixed_footprint(tmp_path):
    """A VARNODE prism column (L=1) extrudes a 3-node footprint with one stacked cell."""
    layered = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 1 0 8 8 0 0\n"
        "DIMENS\n  6   1   0\nSCALE\n 1,0,1,0,1,0\n"
        "VARNODE\n 1 6 6\n 7 1 2 3 4 5 6\n"
        "COOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-3\n -5.0\t 4-6\nEND\n"
    )
    parsed = _reader(tmp_path, layered).build()
    assert parsed.faces.tolist() == [[1, 2, 3]]
    assert parsed.volume is not None
    assert parsed.volume.layer_count.tolist() == [1]
    assert parsed.volume.volume_offset.tolist() == [0, 1]
