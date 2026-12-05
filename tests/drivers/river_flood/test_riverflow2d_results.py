"""Tests for the RiverFlow2D ``.textout`` cell-results reader/writer (B2/B3).

The committed fixture ``tests/data/riverflow2d/cell_results.textout`` is an authored
4-cell, 16-column timestep built to the documented layout (Reference Manual §10.5.1 /
Tabla 10.6); it matches the 4 faces of the ``minimal.fed`` mesh, so the two attach.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError

from pyramids_mesh.drivers.river_flood.riverflow2d import RiverFlow2dDriver
from pyramids_mesh.drivers.river_flood.riverflow2d_results import (
    RiverFlow2dResultsDriver,
)

_DATA = Path(__file__).parent.parent.parent / "data" / "riverflow2d"
_MESH = _DATA / "minimal.fed"
_RESULTS = _DATA / "cell_results.textout"


def _mesh():
    """Read the committed 5-node / 4-triangle mesh the results attach to."""
    return RiverFlow2dDriver().read(str(_MESH))


def _write(tmp_path, text):
    """Write ``text`` to a ``.textout`` under ``tmp_path`` and return its path string."""
    path = tmp_path / "cell.textout"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_declares_results_capabilities():
    """The driver is a results-only reader/writer: needs_mesh, not read_mesh."""
    caps = RiverFlow2dResultsDriver.capabilities
    assert {"needs_mesh", "read_data", "write_mesh", "write_data"} <= set(caps)
    assert "read_mesh" not in caps


def test_read_data_surfaces_sixteen_face_variables():
    """The 16 documented columns arrive as face variables of length n_face.

    Test scenario:
        The fixture's 4 rows carry a recognisable ramp; `depth`, `velocity_x` and
        `manning_n` must come back as face-located arrays with those exact values.
    """
    attached = RiverFlow2dResultsDriver().read_data(str(_RESULTS), _mesh())
    assert len(attached) == 16, f"expected 16 variables, got {len(attached)}"
    for name in ("depth", "velocity_x", "manning_n", "froude"):
        assert attached[name].location == "face", f"{name} should be face-located"
        assert attached[name].data.shape == (4,), (
            f"{name} should have one value per face"
        )
    np.testing.assert_allclose(attached["depth"].data, [0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(attached["velocity_x"].data, [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(attached["manning_n"].data, [0.03, 0.03, 0.035, 0.035])


def test_read_data_refuses_cell_count_mismatch(tmp_path):
    """A header cell count that disagrees with the mesh's face count is a ValueError.

    Test scenario:
        The fixture mesh has 4 faces; a ``.textout`` declaring 3 cells cannot attach, and
        the error names both numbers.
    """
    text = "3 16\n" + "\n".join(" ".join(["1.0"] * 16) for _ in range(3)) + "\n"
    with pytest.raises(ValueError, match="3 cells but the mesh has 4 faces"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_read_data_refuses_wrong_parameter_count(tmp_path):
    """A header whose parameter count is not 16 is a format error."""
    text = "4 8\n" + "\n".join(" ".join(["1.0"] * 8) for _ in range(4)) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="not the expected 16"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_read_data_refuses_short_cell_row(tmp_path):
    """A data row that is not 16 numbers is refused rather than padded."""
    text = (
        "4 16\n" + "\n".join(" ".join(["1.0"] * 16) for _ in range(3)) + "\n1.0 2.0\n"
    )
    with pytest.raises(FileFormatNotSupportedError, match="not the expected 16"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_sniff_accepts_the_fixture_and_declines_a_non_cell_textout(tmp_path):
    """can_open accepts a 16-parameter cell file and declines any other ``.textout``."""
    driver = RiverFlow2dResultsDriver()
    assert driver.can_open(str(_RESULTS)) is True
    other = tmp_path / "other.textout"
    other.write_text("4 8\n" + "1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0\n", encoding="utf-8")
    assert driver.can_open(str(other)) is False


def test_write_round_trips_the_cell_results(tmp_path):
    """read_data -> write -> read_data reproduces all 16 columns exactly.

    Test scenario:
        The fixture's variables are attached to the mesh in memory, written back to a
        ``.textout``, and re-read; every column round-trips (repr floats, fixed 16-column
        layout).
    """
    driver = RiverFlow2dResultsDriver()
    mesh = _mesh()
    original = driver.read_data(str(_RESULTS), mesh)
    dataset = mesh
    for name, variable in original.items():
        dataset = dataset.variables.with_variable(name, variable.data, location="face")
    out = tmp_path / "round_trip.textout"
    driver.write(dataset, str(out))

    reread = driver.read_data(str(out), mesh)
    assert set(reread) == set(original)
    for name in original:
        np.testing.assert_allclose(
            reread[name].data, original[name].data, err_msg=f"{name} did not round-trip"
        )
