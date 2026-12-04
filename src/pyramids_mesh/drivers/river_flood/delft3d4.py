"""Delft3D-4 (FLOW) RGFGRID curvilinear grid reader (task D5).

Delft3D-4 is the structured/curvilinear predecessor of D-Flow FM. Its grid is an ASCII RGFGRID ``.grd`` file:

- optional ``*`` comment lines;
- a ``Coordinate System = Cartesian`` (or ``Spherical``) line;
- an optional ``Missing Value = <float>`` line;
- a line with two integers ``MMAX NMAX`` -- the number of grid **points** in the M and N directions;
- a line of three integers (legacy, ignored, usually ``0 0 0``);
- the X coordinates of the grid points, one N-row per ``ETA=  <n>`` block (``MMAX`` values each), all N rows;
- then the Y coordinates, the same ``ETA=`` blocks.

This reader turns that curvilinear grid into an unstructured :class:`~pyramids.netcdf.ugrid.Mesh2d`: each grid
point becomes a node and each grid cell a quadrilateral face. The mesh data model and every operation on it stay
in pyramids-core (ADR-0005); this driver only parses the ASCII and hands coordinates + quad connectivity to the
shared construction path. A ``Spherical`` grid is tagged EPSG:4326; a ``Cartesian`` grid carries no CRS (the file
declares none).

Scope: this reads the **grid geometry** only. Delft3D-4 *results* live in NEFIS ``trim-*.dat``/``.def`` (map) and
``trih-*`` (history) binary files, which are a separate, proprietary binary format with no open decoder available
here -- reading them is a tracked follow-up, not part of this driver. The companion ``.enc`` enclosure polygon
(which grid cells are active) is likewise not yet consumed; cells touching a missing-value point are dropped.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION

from pyramids_mesh._base import BaseDriver, ParsedMesh, _crs_wkt_from

_COORD_SYSTEM = "coordinate system"
_MISSING_VALUE = "missing value"
_ETA = "ETA="
_SPHERICAL_EPSG = 4326


class Delft3D4GridDriver(BaseDriver):
    """Reader for a Delft3D-4 (FLOW) RGFGRID curvilinear grid ``.grd`` file.

    Builds the ``MMAX x NMAX`` curvilinear grid into an unstructured
    :class:`~pyramids.netcdf.ugrid.Mesh2d` -- one node per grid point, one quad face per grid cell. Reads the grid
    geometry and its coordinate system only; NEFIS ``trim``/``trih`` results are out of scope (see the module
    docstring).
    """

    name = "delft3d-4"
    long_name = "Delft3D-4 (FLOW) RGFGRID curvilinear grid"
    suffixes = (".grd",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def _sniff(self, path: str) -> bool:
        """Report whether the file looks like an RGFGRID ``.grd`` grid.

        Claims a text file whose head carries the RGFGRID signature -- a ``Coordinate System`` line or an ``ETA=``
        coordinate-block keyword. A ``.grd`` of unrelated content (or a binary file) carries neither and is
        declined. Only the first chunk is read, so a large grid is not parsed just to sniff it.

        Args:
            path: The file to inspect.

        Returns:
            bool: ``True`` when the RGFGRID signature is present in the file head.
        """
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                head = handle.read(4096).lower()
        except OSError:
            return False
        return _COORD_SYSTEM in head or _ETA.lower() in head

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Parse the ``.grd`` grid into a :class:`ParsedMesh` of nodes and quad faces.

        Args:
            path: The ``.grd`` file.
            lazy: Unused -- the grid is small and read eagerly.

        Returns:
            ParsedMesh: Node coordinates, quad ``faces`` (0-based), and the CRS.

        Raises:
            FileFormatNotSupportedError: If the header lacks the ``MMAX NMAX`` grid sizes, or the coordinate
                blocks do not supply exactly ``2 * NMAX`` ``ETA=`` rows of ``MMAX`` values each (a truncated or
                malformed grid).
        """
        with open(path, encoding="utf-8", errors="ignore") as handle:
            text = handle.read()
        crs = self._coordinate_system(text)
        missing = self._missing_value(text)
        lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("*")]
        mmax, nmax, body = self._grid_sizes(lines, path)
        x, y = self._coordinates(body, mmax, nmax, path)
        node_x, node_y, faces = self._to_quads(x, y, missing)
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=-1,
            start_index=0,
            crs=crs,
            topology_dimension=2,
            mesh_name="mesh2d",
            global_attributes={"source": "Delft3D-4 RGFGRID"},
        )

    @staticmethod
    def _coordinate_system(text: str) -> str | None:
        """Return the CRS WKT implied by the ``Coordinate System`` line, or ``None``.

        A spherical grid is geographic WGS84 (EPSG:4326), returned as a WKT string -- the 2-D construction path
        carries a WKT ``crs`` but drops a bare integer EPSG, so the EPSG is widened to WKT here (via
        :func:`~pyramids_mesh._base._crs_wkt_from`). A Cartesian grid declares no CRS.

        Args:
            text: The whole file text.

        Returns:
            str | None: the WGS84 WKT for a spherical grid, or ``None`` for a Cartesian grid.
        """
        for line in text.splitlines():
            low = line.lower()
            if _COORD_SYSTEM in low and "=" in line:
                return _crs_wkt_from(_SPHERICAL_EPSG) if "spherical" in low else None
        return None

    @staticmethod
    def _missing_value(text: str) -> float | None:
        """Return the declared ``Missing Value``, or ``None`` when the file declares none.

        Args:
            text: The whole file text.

        Returns:
            float | None: The missing-value sentinel, or ``None``.
        """
        for line in text.splitlines():
            if _MISSING_VALUE in line.lower() and "=" in line:
                try:
                    return float(line.split("=", 1)[1].strip())
                except ValueError:
                    return None
        return None

    @staticmethod
    def _grid_sizes(lines: list[str], path: str) -> tuple[int, int, str]:
        """Return ``MMAX``, ``NMAX`` and the coordinate-block text that follows the header.

        The sizes are the first line of two-plus integers that is not a ``Coordinate System`` / ``Missing Value``
        assignment. The following line (three legacy integers) is skipped; everything after it is the coordinate
        body.

        Args:
            lines: The file's lines with ``*`` comments already removed.
            path: The source path, for the error message.

        Returns:
            tuple[int, int, str]: ``MMAX``, ``NMAX``, and the remaining coordinate-block text.

        Raises:
            FileFormatNotSupportedError: If no ``MMAX NMAX`` size line is found.
        """
        for index, line in enumerate(lines):
            if "=" in line:
                continue
            tokens = line.split()
            if len(tokens) >= 2 and all(t.lstrip("-").isdigit() for t in tokens[:2]):
                mmax, nmax = int(tokens[0]), int(tokens[1])
                body = "\n".join(
                    lines[index + 2 :]
                )  # skip the three-integer legacy line
                return mmax, nmax, body
        raise FileFormatNotSupportedError(
            f"{path!r} is not a readable Delft3D-4 grid: no 'MMAX NMAX' grid-size line"
        )

    @staticmethod
    def _coordinates(
        body: str, mmax: int, nmax: int, path: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(NMAX, MMAX)`` X and Y coordinate arrays from the ``ETA=`` blocks.

        The body holds ``2 * NMAX`` ``ETA=`` blocks: ``NMAX`` for X then ``NMAX`` for Y. Each block is a row index
        followed by ``MMAX`` values, which may wrap across continuation lines -- so the values are accumulated per
        block regardless of line breaks.

        Args:
            body: The coordinate-block text after the header.
            mmax: Grid points in the M direction (values per row).
            nmax: Grid points in the N direction (rows per coordinate).
            path: The source path, for the error message.

        Returns:
            tuple[np.ndarray, np.ndarray]: The X and Y arrays, each shaped ``(NMAX, MMAX)``.

        Raises:
            FileFormatNotSupportedError: If the block count is not ``2 * NMAX`` or a block does not hold ``MMAX``
                values -- a truncated or malformed grid.
        """
        blocks = body.split(_ETA)[1:]
        if len(blocks) != 2 * nmax:
            raise FileFormatNotSupportedError(
                f"{path!r} is not a readable Delft3D-4 grid: expected {2 * nmax} ETA= "
                f"coordinate rows for a {mmax}x{nmax} grid, found {len(blocks)}"
            )
        rows = []
        for block in blocks:
            tokens = block.split()
            try:
                values = [float(t) for t in tokens[1:]]  # tokens[0] is the row index
            except ValueError as error:
                raise FileFormatNotSupportedError(
                    f"{path!r} has a non-numeric coordinate in an ETA= row: {error}"
                ) from error
            if len(values) != mmax:
                raise FileFormatNotSupportedError(
                    f"{path!r} has an ETA= row with {len(values)} values, expected {mmax}"
                )
            rows.append(values)
        x = np.asarray(rows[:nmax], dtype=np.float64)
        y = np.asarray(rows[nmax:], dtype=np.float64)
        return x, y

    @staticmethod
    def _to_quads(
        x: np.ndarray, y: np.ndarray, missing: float | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Turn the ``(NMAX, MMAX)`` grid into flat node coordinates and quad face connectivity.

        Grid point ``(m, n)`` is flat index ``n * MMAX + m``. Each interior cell becomes one quad face in
        counter-clockwise order; a cell with any corner at the missing value is dropped (that part of the grid is
        inactive). Only grid points that a surviving face still references become nodes -- a missing-value point,
        and any point left unreferenced once its cells are dropped, is an orphan and is removed rather than kept
        with the sentinel coordinate. The surviving faces are re-indexed onto the kept nodes.

        Args:
            x: X coordinates, shape ``(NMAX, MMAX)``.
            y: Y coordinates, shape ``(NMAX, MMAX)``.
            missing: The missing-value sentinel, or ``None``.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Flat ``node_x``, ``node_y`` (one per **referenced** grid
                point) and the ``(n_face, 4)`` 0-based quad connectivity re-indexed onto them.
        """
        nmax, mmax = x.shape
        flat_x = x.reshape(-1)
        flat_y = y.reshape(-1)
        is_missing = (
            None
            if missing is None
            else (np.isclose(flat_x, missing) | np.isclose(flat_y, missing))
        )
        grid_faces = []
        for n in range(nmax - 1):
            for m in range(mmax - 1):
                corners = [
                    n * mmax + m,
                    n * mmax + (m + 1),
                    (n + 1) * mmax + (m + 1),
                    (n + 1) * mmax + m,
                ]
                if is_missing is not None and any(is_missing[c] for c in corners):
                    continue
                grid_faces.append(corners)
        if not grid_faces:
            return flat_x[:0], flat_y[:0], np.empty((0, 4), dtype=np.int64)
        grid_faces = np.asarray(grid_faces, dtype=np.int64)
        # Keep only grid points a surviving face references, and re-index the faces onto them.
        used = np.unique(grid_faces)
        remap = np.full(flat_x.shape[0], -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0])
        return flat_x[used], flat_y[used], remap[grid_faces]
