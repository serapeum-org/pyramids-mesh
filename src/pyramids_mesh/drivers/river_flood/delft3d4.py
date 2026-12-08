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

from pathlib import Path

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable, _crs_wkt_from
from pyramids_mesh.drivers.river_flood._nefis import NefisError, NefisFile

_COORD_SYSTEM = "coordinate system"
_MISSING_VALUE = "missing value"
_ETA = "ETA="
_SPHERICAL_EPSG = 4326

# NEFIS trim group/element names (Delft3D-4 map file).
_MAP_CONST = "map-const"
_MAP_SERIES = "map-series"
_MAP_INFO_SERIES = "map-info-series"
_GRID_X, _GRID_Y, _MASK = "XCOR", "YCOR", "KCS"
_TIME_ELEMENTS = ("ITMAPC", "ITMAPS")
_NEFIS_DATA_SIGNATURE = "nefis data file"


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


class Delft3D4MapDriver(BaseDriver):
    """Reader for a Delft3D-4 (FLOW) NEFIS ``trim`` map file.

    Delft3D-4 writes its map results to a NEFIS pair -- ``trim-<name>.dat`` with a sibling
    ``trim-<name>.def``. This reads the curvilinear grid from the ``map-const`` group
    (``XCOR``/``YCOR`` corner coordinates) into an unstructured
    :class:`~pyramids.netcdf.ugrid.Mesh2d` -- one node per grid point, one quad face per cell --
    dropping the cells Delft3D marks inactive (``XCOR == YCOR == 0`` fill outside the domain)
    and their orphaned nodes, then re-indexing the survivors. The time-varying 2-D ``map-series``
    results (e.g. the water level ``S1``) and the ``KCS`` active mask are attached as
    node-located variables, with the ``map-info-series`` timestamps as the results' time axis.

    A ``map-series`` field is stored once per grid index ``(n, m)`` -- the same count as the
    ``XCOR``/``YCOR`` nodes -- so each value is attached to its grid-point node. Physically a
    water-level (zeta) quantity lives at the cell centre, half a cell from the corner node, so
    this placement carries the raw model field on the grid index rather than re-staggering it;
    that is the standard simplification for viewing a staggered-grid field on a corner mesh.
    The NEFIS binary is decoded by :mod:`pyramids_mesh.drivers.river_flood._nefis` (pure Python,
    no NEFIS C library).

    Because a ``.dat`` suffix is shared with other formats, this driver is reached by naming it
    explicitly -- ``MeshDataset.read_file(path, driver="delft3d-4-map")``; :meth:`_sniff` claims
    only a file whose header is a NEFIS data file with a sibling ``.def``. Three-dimensional
    (layered) results are not modelled here -- the vertical layer/volume read gap is tracked as
    D7/pyramids-core#1743; only 2-D fields shaped like the grid are attached.
    """

    name = "delft3d-4-map"
    long_name = "Delft3D-4 (FLOW) NEFIS trim map file"
    suffixes = (".dat",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "read_data"})

    def _sniff(self, path: str) -> bool:
        """Report whether ``path`` is a Delft3D-4 NEFIS ``trim`` data file.

        Claims a file whose 60-byte header is a NEFIS data file and that has a sibling ``.def``
        definition file. A NEFIS history (``trih``) file matches the signature too, but without
        a ``map-const`` grid :meth:`_parse` declines it cleanly.

        Args:
            path: The ``.dat`` file to inspect.

        Returns:
            bool: ``True`` for a NEFIS data file with a sibling ``.def``.
        """
        try:
            with open(path, "rb") as handle:
                head = handle.read(60).decode("ascii", errors="ignore").lower()
        except OSError:
            return False
        return _NEFIS_DATA_SIGNATURE in head and Path(path).with_suffix(".def").exists()

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Parse the NEFIS ``trim`` grid and 2-D results into a :class:`ParsedMesh`.

        Args:
            path: The ``trim-*.dat`` file (its ``.def`` sibling is read alongside).
            lazy: Unused -- the grid and the small map series are read eagerly.

        Returns:
            ParsedMesh: The ``XCOR``/``YCOR`` grid as a Mesh2d, with ``KCS`` and the 2-D
                ``map-series`` results attached as node variables over time.

        Raises:
            FileFormatNotSupportedError: If the ``.def`` sibling is missing, the file is not a
                readable NEFIS trim file, or it carries no ``map-const`` grid.
        """
        def_path = Path(path).with_suffix(".def")
        if not def_path.exists():
            raise FileFormatNotSupportedError(
                f"{path!r} has no sibling NEFIS '.def' definition file"
            )
        try:
            nefis = NefisFile(def_path, path)
        except NefisError as error:  # pragma: no cover - a corrupt NEFIS body that passes the header sniff
            raise FileFormatNotSupportedError(
                f"{path!r} is not a readable Delft3D-4 NEFIS file: {error}"
            ) from error
        try:
            xcor, ycor = self._grid(nefis, path)
            node_x, node_y, faces, kept = self._active_quads(xcor, ycor)
            variables = self._variables(nefis, xcor.shape, kept)
        finally:
            nefis.close()
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=-1,
            start_index=0,
            crs=None,
            topology_dimension=2,
            mesh_name="mesh2d",
            variables=variables,
            global_attributes={"source": "Delft3D-4 NEFIS trim"},
        )

    @staticmethod
    def _grid(nefis: NefisFile, path: str) -> tuple[np.ndarray, np.ndarray]:
        """Read the ``map-const`` ``XCOR``/``YCOR`` corner grid as two ``(NMAX, MMAX)`` arrays."""
        try:
            xcor = np.asarray(nefis.read(_MAP_CONST, _GRID_X, 1), dtype=np.float64)
            ycor = np.asarray(nefis.read(_MAP_CONST, _GRID_Y, 1), dtype=np.float64)
        except (KeyError, IndexError, NefisError) as error:
            raise FileFormatNotSupportedError(
                f"{path!r} has no readable {_MAP_CONST}/{_GRID_X} curvilinear grid "
                f"(is it a trih history file?): {error}"
            ) from error
        if xcor.ndim != 2 or xcor.shape != ycor.shape or min(xcor.shape) < 2:
            raise FileFormatNotSupportedError(  # pragma: no cover - a degenerate (sub-2x2 or non-2-D) grid
                f"{path!r} has an unreadable grid: XCOR {xcor.shape}, YCOR {ycor.shape}"
            )
        return xcor, ycor

    @staticmethod
    def _active_quads(
        xcor: np.ndarray, ycor: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Turn the ``(NMAX, MMAX)`` corner grid into the active mesh, dropping inactive fill.

        Delft3D fills inactive grid points with ``XCOR == YCOR == 0``; a cell touching one is
        outside the model domain and is dropped (otherwise it collapses onto the origin,
        polluting the mesh with degenerate faces and a cluster of (0, 0) nodes). Only grid
        points a surviving cell references become nodes; the faces are re-indexed onto them.

        Node ``i = n * MMAX + m`` is grid point ``(n, m)`` before re-indexing -- the same flat
        (C) order as ``XCOR.ravel()`` -- so the returned ``kept`` index selects the matching
        values out of any result array raveled the same way.

        Args:
            xcor: Grid x-coordinates, shape ``(NMAX, MMAX)``.
            ycor: Grid y-coordinates, shape ``(NMAX, MMAX)``.

        Returns:
            tuple: ``node_x``, ``node_y`` (kept nodes), the ``(n_face, 4)`` 0-based quad
                connectivity re-indexed onto them, and ``kept`` -- the flat indices of the kept
                grid points, to subset per-node result arrays.
        """
        nmax, mmax = xcor.shape
        flat_x, flat_y = xcor.ravel(), ycor.ravel()
        # Delft3D writes inactive points as exactly (0, 0); isclose tolerates a float round-trip
        # and the active domain never sits at the origin, so no real point is misread as fill.
        is_fill = np.isclose(flat_x, 0.0) & np.isclose(flat_y, 0.0)
        rows, cols = np.meshgrid(
            np.arange(nmax - 1), np.arange(mmax - 1), indexing="ij"
        )
        top_left = (rows.ravel() * mmax + cols.ravel()).astype(np.int64)
        quads = np.column_stack(
            [top_left, top_left + 1, top_left + mmax + 1, top_left + mmax]
        )
        active = ~is_fill[quads].any(axis=1)
        quads = quads[active]
        if quads.size == 0:
            raise FileFormatNotSupportedError(
                "the NEFIS grid has no active cells"
            )  # pragma: no cover - a grid with every cell inactive
        kept = np.unique(quads)
        remap = np.full(flat_x.shape[0], -1, dtype=np.int64)
        remap[kept] = np.arange(kept.shape[0])
        return flat_x[kept], flat_y[kept], remap[quads], kept

    @classmethod
    def _variables(
        cls, nefis: NefisFile, grid_shape: tuple[int, ...], kept: np.ndarray
    ) -> dict[str, ParsedVariable]:
        """Collect the node variables -- ``KCS`` mask and 2-D ``map-series`` results -- on the kept nodes.

        Args:
            nefis: The open NEFIS file.
            grid_shape: The full ``(NMAX, MMAX)`` grid shape, before dropping inactive cells.
            kept: Flat indices of the kept grid points (from :meth:`_active_quads`), used to
                select each per-node result down to the active mesh.

        Returns:
            dict[str, ParsedVariable]: Node variables keyed by element name.
        """
        n_grid = int(np.prod(grid_shape))
        variables: dict[str, ParsedVariable] = {}
        mask = cls._mask_variable(nefis, n_grid, kept)
        if mask is not None:
            variables[_MASK] = mask
        groups = nefis.groups()
        series = groups.get(_MAP_SERIES)
        if series is None:
            return variables
        n_time = series["n_record"]
        if n_time <= 0:  # pragma: no cover - a present but empty map-series
            return variables
        # The map series always has a time axis; its stamps come from map-info-series, or fall
        # back to step indices when that group is absent (a result record still needs a time
        # coordinate to build).
        times = cls._times(nefis, groups, n_time)
        if times is None:
            times = np.arange(n_time, dtype=np.float64)
        grid = list(grid_shape)
        for name in nefis.group_elements(_MAP_SERIES):
            element = nefis.elements.get(name)
            if element is None or "REAL" not in element["type"].upper():
                continue  # a non-REAL map-series field (e.g. an integer mask) is not a result
            dims = list(element["dims"])
            if dims == grid:
                # a 2-D result on the grid -> (time, node)
                variables[name] = cls._series_variable(
                    nefis, name, kept, n_time, times, element
                )
            elif dims[: len(grid)] == grid and len(dims) == len(grid) + 1:
                # a 3-D layered result: the grid dims plus one trailing layer dim (D8) ->
                # (time, layer, node)
                variables[name] = cls._series_variable(
                    nefis, name, kept, n_time, times, element, n_layer=dims[-1]
                )
            # else: a map-series field whose dims are neither the 2-D grid nor the grid plus a
            # single trailing layer dim cannot be placed on this mesh, so it is skipped. This
            # includes a 4-D per-constituent field such as `R1(NMAX, MMAX, KMAX, LSTSCI)` (one
            # layered field per transported substance) -- carrying those as separate layered
            # variables is a follow-up, out of scope for D8's single-layer-axis case.
        return variables

    @classmethod
    def _series_variable(
        cls,
        nefis: NefisFile,
        name: str,
        kept: np.ndarray,
        n_time: int,
        times: np.ndarray,
        element: dict,
        *,
        n_layer: int | None = None,
    ) -> ParsedVariable:
        """Read a REAL ``map-series`` field onto the kept nodes as a node variable.

        With ``n_layer`` ``None`` the field is 2-D and reads as ``(time, node)``. Otherwise it is
        a 3-D ``(NMAX, MMAX, KMAX)`` layered field: each layer's grid is selected down to the kept
        active nodes and stacked, giving ``(time, layer, node)`` with a declared layer axis
        (``layer_values``). The trim file carries no explicit vertical coordinate, so the layer
        indices stand in -- enough to make ``n_layer`` and ``selection.isel_layer`` read the array
        as layered; the ragged per-column ``VolumeTopology`` case stays out of scope.

        Args:
            nefis: The open NEFIS file.
            name: The map-series element name.
            kept: Flat indices of the kept (active) grid points.
            n_time: The number of time records.
            times: The time coordinate for the records.
            element: The NEFIS element definition (for its unit).
            n_layer: The layer count for a 3-D field, or ``None`` for a 2-D field.

        Returns:
            ParsedVariable: The node variable, ``(time, node)`` or ``(time, layer, node)``.
        """
        slabs = []
        for t in range(n_time):
            field = np.asarray(nefis.read(_MAP_SERIES, name, t + 1), dtype=np.float64)
            if n_layer is None:
                slabs.append(field.ravel()[kept])
            else:
                slabs.append(
                    np.stack([field[..., k].ravel()[kept] for k in range(n_layer)])
                )
        values = np.stack(slabs)
        return ParsedVariable(
            location="node",
            shape=values.shape,
            values=values,
            units=element["unit"] or None,
            time_values=times,
            layer_values=(
                None if n_layer is None else np.arange(n_layer, dtype=np.float64)
            ),
        )

    @staticmethod
    def _mask_variable(
        nefis: NefisFile, n_grid: int, kept: np.ndarray
    ) -> ParsedVariable | None:
        """Read ``KCS`` as a constant node variable on the kept nodes, or ``None`` if absent."""
        try:
            kcs = np.asarray(nefis.read(_MAP_CONST, _MASK, 1)).ravel()
        except (KeyError, IndexError, NefisError):
            return None
        if (
            kcs.size != n_grid
        ):  # pragma: no cover - a KCS mask whose size disagrees with the grid
            return None
        values = kcs[kept].astype(np.int32)
        return ParsedVariable(location="node", shape=values.shape, values=values)

    @staticmethod
    def _times(
        nefis: NefisFile, groups: dict[str, object], n_time: int
    ) -> np.ndarray | None:
        """Read the ``map-info-series`` timestamps as a float time axis, or ``None``."""
        if _MAP_INFO_SERIES not in groups:
            return None
        for element in _TIME_ELEMENTS:
            if (
                element not in nefis.elements
            ):  # pragma: no cover - the ITMAPS fallback (ITMAPC is present in real trim files)
                continue
            try:
                stamps = [
                    float(
                        np.asarray(
                            nefis.read(_MAP_INFO_SERIES, element, t + 1)
                        ).ravel()[0]
                    )
                    for t in range(n_time)
                ]
            except (
                KeyError,
                IndexError,
                NefisError,
            ):  # pragma: no cover - a corrupt time element
                continue
            return np.asarray(stamps, dtype=np.float64)
        return None  # pragma: no cover - no readable time element
