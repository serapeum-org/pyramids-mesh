"""Tests for the RiverFlow2D ``.textout`` cell-results reader/writer (B2/B3).

The committed fixture ``tests/data/riverflow2d/cell_results.textout`` is an authored
4-cell, 16-column timestep built to the documented layout (Reference Manual §10.5.1 /
Tabla 10.6); it matches the 4 faces of the ``minimal.fed`` mesh, so the two attach.
"""

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path
from types import SimpleNamespace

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


def test_read_raises_pointing_at_attach_data():
    """``read`` refuses with a clear message naming ``attach_data``, not an obscure error.

    Test scenario:
        A results-only file has no topology to return; calling the mesh-reading entry
        point must raise a ``ValueError`` that names the ``attach_data`` recipe rather
        than the inherited ``NotImplementedError('a driver must implement _parse')``.
    """
    with pytest.raises(ValueError, match="no read\\(\\)") as caught:
        RiverFlow2dResultsDriver().read(str(_RESULTS))
    assert "attach_data" in str(caught.value), str(caught.value)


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


def test_read_data_refuses_an_over_long_cell_row(tmp_path):
    """A row with more than 16 numbers is refused, not silently truncated to 16.

    Test scenario:
        The documented contract is exactly 16 columns; an 18-field row is a format
        error naming the offending row rather than a quietly-dropped pair of fields.
    """
    good = [" ".join(["1.0"] * 16) for _ in range(3)]
    over = " ".join(["1.0"] * 18)
    text = "4 16\n" + "\n".join(good + [over]) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="not the expected 16"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_sniff_accepts_the_fixture_and_declines_a_non_cell_textout(tmp_path):
    """can_open accepts a 16-parameter cell file and declines any other ``.textout``."""
    driver = RiverFlow2dResultsDriver()
    assert driver.can_open(str(_RESULTS)) is True
    other = tmp_path / "other.textout"
    other.write_text("4 8\n" + "1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0\n", encoding="utf-8")
    assert driver.can_open(str(other)) is False
    over = tmp_path / "over.textout"
    over.write_text("4 16\n" + " ".join(["1.0"] * 18) + "\n", encoding="utf-8")
    assert driver.can_open(str(over)) is False, (
        "an over-long first row is not cell-shaped"
    )


def test_read_data_refuses_an_empty_file(tmp_path):
    """An empty ``.textout`` is a format error, not a silent empty result.

    Test scenario:
        A file with no significant lines has no header, so it carries no cell results.
    """
    with pytest.raises(FileFormatNotSupportedError, match="is empty"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, "\n   \n"), _mesh())


def test_read_data_refuses_a_non_integer_header(tmp_path):
    """A header whose cell count is not an integer is refused as not ``NELEM 16``.

    Test scenario:
        ``x 16`` has the right parameter count but a non-integer cell count, so the
        header cannot be trusted and the file is declined.
    """
    text = "x 16\n" + "\n".join(" ".join(["1.0"] * 16) for _ in range(4)) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="header is not 'NELEM 16'"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_read_data_refuses_fewer_rows_than_declared(tmp_path):
    """A file holding fewer data rows than its header declares is refused.

    Test scenario:
        The header declares 4 cells but only 2 rows follow; the shortfall is named
        rather than padded or truncated silently.
    """
    text = "4 16\n" + "\n".join(" ".join(["1.0"] * 16) for _ in range(2)) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="holds 2 data rows"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_read_data_refuses_more_rows_than_declared(tmp_path):
    """A file holding more data rows than its header declares is refused, not truncated.

    Test scenario:
        The header declares 4 cells but 6 rows follow; the surplus is refused (symmetric
        with the too-few-rows error) rather than silently keeping only the first 4.
    """
    text = "4 16\n" + "\n".join(" ".join(["1.0"] * 16) for _ in range(6)) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="holds 6 data rows"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


def test_read_data_refuses_a_non_numeric_field(tmp_path):
    """A non-numeric value inside an otherwise-16-field row is refused.

    Test scenario:
        Row 4's final field is ``nan_field`` text rather than a number, so the file is a
        format error naming the offending row.
    """
    good = [" ".join(["1.0"] * 16) for _ in range(3)]
    bad = " ".join(["1.0"] * 15 + ["not_a_number"])
    text = "4 16\n" + "\n".join(good + [bad]) + "\n"
    with pytest.raises(FileFormatNotSupportedError, match="non-numeric field"):
        RiverFlow2dResultsDriver().read_data(_write(tmp_path, text), _mesh())


@pytest.mark.parametrize(
    "text, reason",
    [
        ("4 16\n", "only a header line, no data row"),
        ("x 16\n" + " ".join(["1.0"] * 16) + "\n", "non-integer cell count"),
        ("4 16\n1.0 2.0 3.0\n", "first data row shorter than 16 fields"),
        (
            "4 16\n" + " ".join(["1.0"] * 15 + ["xx"]) + "\n",
            "non-numeric first-row field",
        ),
    ],
)
def test_sniff_declines_malformed_cell_files(tmp_path, text, reason):
    """``can_open`` declines a ``.textout`` that is not RiverFlow2D-cell-shaped.

    Args:
        text: The malformed file body written to a ``.textout``.
        reason: Human-readable description of why this candidate must be declined.

    Test scenario:
        Each candidate shares the ``.textout`` suffix but fails one sniff check (too
        few lines, a non-integer count, a short first row, or a non-numeric field), so
        ``can_open`` must return ``False`` rather than raise.
    """
    path = tmp_path / "candidate.textout"
    path.write_text(text, encoding="utf-8")
    assert RiverFlow2dResultsDriver().can_open(str(path)) is False, reason


def test_write_defaults_absent_columns_to_zero(tmp_path):
    """A mesh missing some result columns still writes a valid file, zero-filling them.

    Test scenario:
        The bare ``.FED`` mesh carries no ``froude``/``depth`` face variables, so those
        columns must be written as ``0.0`` while the file stays a well-formed 16-column,
        4-row ``.textout`` that re-reads.
    """
    driver = RiverFlow2dResultsDriver()
    mesh = _mesh()
    out = tmp_path / "bare.textout"
    driver.write(mesh, str(out))

    reread = driver.read_data(str(out), mesh)
    assert len(reread) == 16, f"expected 16 columns, got {len(reread)}"
    np.testing.assert_allclose(
        reread["froude"].data, [0.0, 0.0, 0.0, 0.0], err_msg="absent column not zeroed"
    )
    np.testing.assert_allclose(reread["depth"].data, [0.0, 0.0, 0.0, 0.0])


def test_column_drops_a_wrong_length_variable():
    """``_column`` returns ``None`` for a variable whose length does not match the faces.

    Test scenario:
        A stale ``depth`` variable of length 3 cannot line up with a 4-face mesh, so the
        writer's column helper drops it (to be written as the ``0.0`` default) rather
        than emit a misaligned column.
    """
    stale = SimpleNamespace(data=np.array([1.0, 2.0, 3.0]))
    dataset = SimpleNamespace(
        variable_names=["depth"], get=lambda name: stale if name == "depth" else None
    )
    assert RiverFlow2dResultsDriver._column(dataset, "depth", 4) is None, (
        "a length-3 variable must be dropped for a 4-face mesh"
    )
    assert RiverFlow2dResultsDriver._column(dataset, "manning_n", 4) is None, (
        "a name absent from the dataset must be dropped"
    )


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
