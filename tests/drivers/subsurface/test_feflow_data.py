"""FEFLOW parameter/data distributions surfaced as mesh variables (plan task 9).

A FEFLOW `.fem` carries parameter sections — initial heads (`INIT_I_FLOW`, node-located) and
material properties (`MAT_I_FLOW`, element-located) — as run-length `value / id-range`
assignments. These tests pin the run-length / id-list decoding and the first surfaced
variable (initial head) against the committed `disv_nodes.fem` and small inline decks.
"""

import pyramids  # noqa: F401  # isort:skip

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError  # noqa: F401

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader

_HEADER = "PROBLEM:\nCLASS (v.7.501)\n   5    1\n"


def _reader(tmp_path, body: str) -> _FeflowReader:
    """Write an inline 2-D one-triangle deck with `body` appended, return its reader."""
    fem = (
        f"{_HEADER}DIMENS\n  3   1   3\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n  1 2 3\nCOOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        f"{body}END\n"
    )
    path = tmp_path / "deck.fem"
    path.write_text(fem)
    return _FeflowReader(str(path))


def test_id_list_parses_glued_and_split_ranges_and_singles():
    """The FEFLOW id-list grammar: `a-b`, `a- b`, and bare singles, all 1-based."""
    tokens = "3 4 6- 9 1048-1052 102".split()
    assert _FeflowReader._parse_id_list(tokens) == [
        3,
        4,
        6,
        7,
        8,
        9,
        1048,
        1049,
        1050,
        1051,
        1052,
        102,
    ]


def test_init_i_flow_becomes_a_node_variable(tmp_path):
    """`INIT_I_FLOW` run-length over node ids becomes a node-located `initial_head`."""
    reader = _reader(tmp_path, "INIT_I_FLOW\n  5.0\t 1-2\n  9.0\t3\n")
    parsed = reader.build()
    assert "initial_head" in parsed.variables, list(parsed.variables)
    var = parsed.variables["initial_head"]
    assert var.location == "node"
    assert var.shape == (3,)
    assert var.values.tolist() == [5.0, 5.0, 9.0]


def test_initial_head_on_the_committed_disv_nodes_deck():
    """disv_nodes carries `INIT_I_FLOW = 10.0` over nodes 1-2496 → uniform initial head."""
    from pathlib import Path

    fem = Path(__file__).parent.parent.parent / "data" / "feflow" / "disv_nodes.fem"
    parsed = _FeflowReader(str(fem)).build()
    var = parsed.variables["initial_head"]
    assert var.location == "node"
    assert var.shape == (2496,)
    assert np.allclose(var.values, 10.0)


def test_mat_i_flow_becomes_named_face_variables(tmp_path):
    """Each named MAT_I_FLOW property becomes a face variable; the default fills the rest."""
    fem = (
        f"{_HEADER}DIMENS\n  3   4   3\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3\n 1 2 3\n 1 2 3\n 1 2 3\n"
        "COOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        'MAT_I_FLOW\n100  1.0 "Conductivity [max]"\n  7.0\t 2- 3\n'
        '102  0.0 "Anisotropy"\n  5.0\t4\nEND\n'
    )
    path = tmp_path / "mat.fem"
    path.write_text(fem)
    parsed = _FeflowReader(str(path)).build()
    assert parsed.variables["conductivity_max"].location == "face"
    assert parsed.variables["conductivity_max"].values.tolist() == [1.0, 7.0, 7.0, 1.0]
    assert parsed.variables["anisotropy"].values.tolist() == [0.0, 0.0, 0.0, 5.0]


def test_mat_i_flow_conductivity_on_the_committed_disv_nodes_deck():
    """disv_nodes MAT_I_FLOW surfaces 'Conductivity [max]' (default 1.0, 8.64e-04 at id 3)."""
    from pathlib import Path

    fem = Path(__file__).parent.parent.parent / "data" / "feflow" / "disv_nodes.fem"
    parsed = _FeflowReader(str(fem)).build()
    cond = parsed.variables["conductivity_max"]
    assert cond.location == "face"
    assert cond.shape == (4842,)
    assert cond.values[2] == pytest.approx(8.64e-04)  # element id 3 is listed first
    assert np.isfinite(
        cond.values
    ).all()  # every element filled (default where unlisted)
    assert len(parsed.variables) >= 2  # at least initial_head + a material property


def test_runlength_handles_wrap_leading_ids_and_out_of_range(tmp_path):
    """Continuation id rows, a leading id row before any value, and out-of-range ids.

    `7 8` precedes any value (ignored); `3.0 1` then a bare `2 3` row wraps the value onto
    nodes 1-3; `9.0 99` targets a non-existent node (ignored, only 3 exist).
    """
    reader = _reader(tmp_path, "INIT_I_FLOW\n 7 8\n 3.0\t 1\n 2 3\n 9.0\t 99\n")
    var = reader.build().variables["initial_head"]
    assert var.values.tolist() == [3.0, 3.0, 3.0]


def test_material_ignores_values_before_a_header_and_out_of_range_ids(tmp_path):
    """A value/id row before the first property header is dropped; out-of-range ids too."""
    fem = (
        f"{_HEADER}DIMENS\n  3   4   3\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3\n 1 2 3\n 1 2 3\n 1 2 3\n"
        "COOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        'MAT_I_FLOW\n 5.0\t 1\n 100 1.0 "P"\n 2 3\n 4.0\t 2\n 9.0\t 99\nEND\n'
    )
    path = tmp_path / "mat_edge.fem"
    path.write_text(fem)
    parsed = _FeflowReader(str(path)).build()
    # the stray "5.0 1" before the header is ignored; "2 3" before any value is ignored;
    # only "4.0 -> element 2" lands; "9.0 -> 99" is out of range; the rest keep default 1.0.
    assert parsed.variables["p"].values.tolist() == [1.0, 4.0, 1.0, 1.0]


def test_sanitize_name_falls_back_for_an_all_symbol_name():
    """A property name with no alphanumerics sanitises to the `property` fallback key."""
    assert _FeflowReader._sanitize_name("[]") == "property"


def test_a_deck_without_data_sections_has_no_variables(tmp_path):
    """A geometry-only deck surfaces no data variables."""
    parsed = _reader(tmp_path, "").build()
    assert parsed.variables == {}
