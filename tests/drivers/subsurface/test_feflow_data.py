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


def test_a_deck_without_data_sections_has_no_variables(tmp_path):
    """A geometry-only deck surfaces no data variables."""
    parsed = _reader(tmp_path, "").build()
    assert parsed.variables == {}
