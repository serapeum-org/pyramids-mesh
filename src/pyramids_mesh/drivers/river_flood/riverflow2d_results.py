"""RiverFlow2D cell-results ``.textout`` reader/writer (task B2/B3, issue #67 follow-up).

RiverFlow2D (Hydronia) writes per-timestep cell results to ASCII files named
``CELL TIME METRIC DDDD HH MM SS.TEXTOUT`` (metric units) or ``... ENG ...`` (English
units), where ``DDDD HH MM SS`` is the simulation time. Each file is **one timestep** and
carries no topology -- the values attach to a mesh the caller already holds (typically the
companion ``.FED`` read by :class:`~pyramids_mesh.drivers.river_flood.riverflow2d.RiverFlow2dDriver`).

Layout, confirmed from the RiverFlow2D Reference Manual (Spanish ed. §10.5.1 / Tabla 10.6)::

    NELEM 16                         <- cell count and the fixed cell-parameter count (16)
    U V |vel| WSE H ZB0 ZB dZB Fr Qsx Qsy |Qs| tau rain infil n   <- NELEM rows, one per cell

The 16 whitespace-separated columns, in order, are the x/y velocity components and their
magnitude, water-surface elevation, depth, initial and current bed elevation, bed-elevation
change, Froude number, the x/y sediment unit-discharge components and their magnitude, bed
shear stress, accumulated rainfall and infiltration volumes, and Manning's n. Rows are in
cell order -- there is no id column -- so the file's cell count must equal the mesh's face
count. This is surfaced as 16 **face** variables.

This is a **results-only** driver: it declares ``needs_mesh`` and implements ``read_data``
(not ``read``), reached through
``MeshDataset.read_file("model.fed", driver="riverflow2d").variables.attach_data(
"cell.textout")``. It reads/writes a **single** ``.textout`` file; RiverFlow2D enumerates a
run's timesteps through a separate ``.OUTFILES`` index whose format is not documented in the
manual, so multi-timestep discovery is a deliberate follow-up, not implemented here.

The format boundary (ADR-0005) is respected: this only parses the file into
``pyramids.netcdf.ugrid`` variables -- no GIS or analysis.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset, MeshVariable

from pyramids_mesh._base import BaseDriver, ParsedVariable

# The format writes a fixed 16 parameters per cell; the header's second integer states it.
_CELL_PARAM_COUNT = 16

# The 16 columns, in file order. These are the surfaced face-variable names.
_COLUMNS = (
    "velocity_x",
    "velocity_y",
    "velocity_magnitude",
    "water_surface_elevation",
    "depth",
    "initial_bed_elevation",
    "bed_elevation",
    "bed_elevation_change",
    "froude",
    "qsx",
    "qsy",
    "qs_magnitude",
    "bed_shear_stress",
    "rainfall_volume",
    "infiltration_volume",
    "manning_n",
)


class RiverFlow2dResultsDriver(BaseDriver):
    """Reader/writer for a single RiverFlow2D ``.textout`` cell-results timestep.

    ``read_data`` parses one ``cell_*.textout`` file into 16 face-located variables (one per
    documented cell parameter) for a mesh the caller supplies, and ``write`` emits that mesh's
    variables back to the same 16-column format. The file carries no topology, so this is a
    ``needs_mesh`` driver: it is reached through ``attach_data`` / ``to_file``, not ``read``.

    Documented limitations:
        - **One file is one timestep.** RiverFlow2D indexes a run's timesteps through a
          separate ``.OUTFILES`` file whose format the manual does not give, so multi-timestep
          discovery is not implemented -- attach one ``.textout`` at a time.
        - **The cell-count check is the only tie to a mesh.** The file names no mesh; its
          header ``NELEM`` is checked against the dataset's face count before any value is
          read, and a mismatch is refused. Two meshes with equal face counts are
          indistinguishable -- a property of the format.
        - **16 fixed columns.** A header whose parameter count is not 16, or a row that is not
          16 numbers, is refused rather than guessed.
        - **No CRS, no topology** are produced -- a ``.textout`` carries neither.

    Example:
        Attach a results file to its mesh (shown, not a doctest -- it needs the committed
        samples)::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("model.fed", driver="riverflow2d")
            results = mesh.variables.attach_data("cell.textout", driver="riverflow2d-results")
            depth = results.get("depth")   # face-located depth, one value per cell
    """

    name = "riverflow2d-results"
    long_name = "RiverFlow2D cell results"
    suffixes = (".textout",)
    api_version = MESH_DRIVER_API_VERSION
    # `needs_mesh` makes `read_data` the entry point (the file has no topology). `write_mesh`
    # is declared because `MeshDataset.io.to_file` dispatches every write through it; `write`
    # here persists the value columns, and `write_data` marks that the data is written.
    capabilities = frozenset({"needs_mesh", "read_data", "write_mesh", "write_data"})

    def read(
        self, path: str, *, mesh_name: str | None = None, lazy: bool = True
    ) -> MeshDataset:
        """Refuse the mesh-reading entry point, naming the one to use instead.

        A ``.textout`` carries values but no topology, so there is no mesh to return.
        Without this override the inherited ``BaseDriver.read`` would reach ``_parse``
        and raise ``NotImplementedError('a driver must implement _parse')``, which hides
        the real recipe; this mirrors the sibling ``DatDriver``.

        Args:
            path: The results file, named in the message.
            mesh_name: Unused; accepted so the signature matches the driver protocol.
            lazy: Unused; accepted so the signature matches the driver protocol.

        Returns:
            MeshDataset: Never returns. The signature matches the protocol so the refusal
                is a clear message rather than a ``TypeError``.

        Raises:
            ValueError: Always. A results-only format has no topology to return, so an
                empty mesh would be a plausible-looking wrong answer.
        """
        raise ValueError(
            f"{self.name} carries values but no mesh, so it has no read(); attach it to "
            f"a mesh you already have with "
            f"MeshDataset.read_file(mesh_path).variables.attach_data({path!r})"
        )

    def _sniff(self, path: str) -> bool:
        """Cheaply confirm a RiverFlow2D ``.textout`` by its header and first data row.

        The header is two integers whose second is the cell-parameter count (16), and the
        first data row is 16 numbers. Never raises: a malformed candidate fails a check and is
        declined. This discriminates the RiverFlow2D cell file from other ``.textout`` users
        (the suffix is shared) by the fixed 16-parameter shape.

        Args:
            path: The ``.textout`` file to inspect; only its first two significant lines are
                read.

        Returns:
            bool: ``True`` when the header and first data row are RiverFlow2D-cell-shaped.
        """
        rows = _first_rows(path, count=2)
        if len(rows) < 2:
            return False
        header, first = rows[0], rows[1]
        if len(header) < 2 or _to_int(header[1]) != _CELL_PARAM_COUNT:
            return False
        if _to_int(header[0]) is None or len(first) != _CELL_PARAM_COUNT:
            return False
        return all(_to_float(token) is not None for token in first)

    def read_data(
        self, path: str, dataset: MeshDataset, *, lazy: bool = True
    ) -> dict[str, MeshVariable]:
        """Read one ``.textout`` file's 16 cell columns as face variables for ``dataset``.

        The header's cell count is checked against ``dataset`` before any value is read -- the
        only tie between the file and a mesh -- then each of the 16 columns becomes a
        face-located variable named for its parameter (see ``_COLUMNS``).

        Args:
            path: The ``.textout`` file.
            dataset: The mesh the values attach to; its face count must equal the file's
                ``NELEM``.
            lazy: Accepted for the driver protocol and ignored -- a ``.textout`` is plain text
                read eagerly, and the driver does not declare ``lazy_data``.

        Returns:
            dict[str, MeshVariable]: The 16 face variables, one per column, each of length
                ``NELEM``.

        Raises:
            FileFormatNotSupportedError: On an empty file, a header that is not
                ``NELEM 16``, a file whose data-row count does not equal its declared cell
                count, or a data row that is not 16 numbers.
            ValueError: If the file's cell count disagrees with ``dataset``'s face count.
        """
        n_face = int(dataset.mesh.n_face)
        values = _read_cells(path, n_face)
        parsed = {
            column: ParsedVariable(
                location="face", shape=(values.shape[0],), values=values[:, index]
            )
            for index, column in enumerate(_COLUMNS)
        }
        return self._build_data_variables(parsed, dataset.mesh_name)

    def write(self, dataset: MeshDataset, path: str, **_options: object) -> None:
        """Write a mesh's data variables as a single RiverFlow2D ``.textout`` file.

        Emits the ``NELEM 16`` header and one row per face, with the 16 documented columns in
        order. Each column is taken from the matching face variable (``depth``, ``manning_n``,
        …) when the dataset carries it and defaults to ``0.0`` otherwise, so a dataset missing
        some columns still writes a valid file. Values use ``repr`` for an exact
        read -> write -> read round-trip.

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` whose face variables are
                written.
            path: The output ``.textout`` path.
            **_options: Ignored; the driver protocol forwards write options, but this format
                has none.
        """
        n_face = int(dataset.mesh.n_face)
        columns = [self._column(dataset, name, n_face) for name in _COLUMNS]
        with open(path, "w", encoding="ascii") as handle:
            handle.write(f"{n_face} {_CELL_PARAM_COUNT}\n")
            for row in range(n_face):
                cells = (
                    0.0 if column is None else float(column[row]) for column in columns
                )
                handle.write(" ".join(repr(value) for value in cells) + "\n")

    @staticmethod
    def _column(dataset: MeshDataset, name: str, expected: int):
        """Return a face variable's values for the writer, or ``None`` when absent.

        The length is checked so a stale variable cannot write a column that does not line up
        with the faces; a mismatch drops it (written as the ``0.0`` default) rather than
        writing garbage.

        Args:
            dataset: The dataset being written.
            name: The variable name to pull.
            expected: The face count the column must match.

        Returns:
            np.ndarray | None: The values when present and correctly shaped, else ``None``.
        """
        if name not in dataset.variable_names:
            return None
        values = np.asarray(dataset.get(name).data)
        if values.shape != (expected,):
            return None
        return values


def _read_cells(path: str, n_face: int) -> np.ndarray:
    """Parse a ``.textout`` into an ``(NELEM, 16)`` float array, checked against ``n_face``.

    Args:
        path: The ``.textout`` file.
        n_face: The mesh face count the header's cell count must equal.

    Returns:
        np.ndarray: The ``(NELEM, 16)`` cell-parameter values.

    Raises:
        FileFormatNotSupportedError: On an empty file, a header that is not ``NELEM 16``, a
            file whose data-row count does not equal its declared cell count, or a row that
            is not 16 numbers.
        ValueError: If the header's cell count does not equal ``n_face``.
    """
    rows = _significant_rows(path)
    if not rows:
        raise FileFormatNotSupportedError(
            f"{path!r} is empty, so it carries no RiverFlow2D cell results"
        )
    header = rows[0]
    nelem = _to_int(header[0]) if header else None
    nparam = _to_int(header[1]) if len(header) > 1 else None
    if nelem is None or nparam is None:
        raise FileFormatNotSupportedError(
            f"{path!r} header is not 'NELEM 16': found {header[:2]!r}"
        )
    if nparam != _CELL_PARAM_COUNT:
        raise FileFormatNotSupportedError(
            f"{path!r} declares {nparam} cell parameters, not the expected "
            f"{_CELL_PARAM_COUNT}"
        )
    if nelem != n_face:
        raise ValueError(
            f"{path!r} declares {nelem} cells but the mesh has {n_face} faces"
        )
    data_rows = rows[1:]
    if len(data_rows) != nelem:
        raise FileFormatNotSupportedError(
            f"{path!r} header declares {nelem} cells but the file holds "
            f"{len(data_rows)} data rows"
        )
    values = np.empty((nelem, _CELL_PARAM_COUNT), dtype=np.float64)
    for index, row in enumerate(data_rows):
        if len(row) != _CELL_PARAM_COUNT:
            raise FileFormatNotSupportedError(
                f"{path!r} cell row {index + 1} has {len(row)} fields, not the expected "
                f"{_CELL_PARAM_COUNT}"
            )
        for column in range(_CELL_PARAM_COUNT):
            parsed = _to_float(row[column])
            if parsed is None:
                raise FileFormatNotSupportedError(
                    f"{path!r} cell row {index + 1} has a non-numeric field {row[column]!r}"
                )
            values[index, column] = parsed
    return values


def _significant_rows(path: str) -> list[list[str]]:
    """Return every non-blank line of the file as its whitespace-split tokens."""
    with open(path, encoding="latin-1") as handle:
        return [tokens for line in handle if (tokens := line.split())]


def _first_rows(path: str, *, count: int) -> list[list[str]]:
    """Return the first ``count`` non-blank lines as token lists, for a cheap sniff."""
    rows: list[list[str]] = []
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            tokens = line.split()
            if tokens:
                rows.append(tokens)
                if len(rows) >= count:
                    break
    return rows


def _to_int(token: str) -> int | None:
    """Return ``token`` as an int, or ``None`` when it is not one."""
    try:
        return int(token)
    except ValueError:
        return None


def _to_float(token: str) -> float | None:
    """Return ``token`` as a float, or ``None`` when it is not one."""
    try:
        return float(token)
    except ValueError:
        return None
