"""RiverFlow2D ``.FED`` reader and writer (task C29, issue #67).

RiverFlow2D (Hydronia) stores its triangular mesh as a single ASCII
``.FED`` file. The layout, confirmed against the 16 meshes shipped in Hydronia's
``ExampleProjects`` package (Hoh River, Brumadinho tailings, DamBreach, …), is::

    NELEM NNODES 5 5                                                   <- 4 integers
    IN  X  Y  ZB  INITWSE  MINERODELEV  BCTYPE  BCFILENAME             <- NNODES lines
    IE  N1 N2 N3  MANNINGN  ELZB  ELINITWSE  ELMINERODELEV  <reserved> <- NELEM lines

Node and element ids are 1-based and consecutive; every element is a counter-clockwise
triangle (``N1 N2 N3``). The header's trailing two fields are unused dummies, and a
trailing element column is reserved (``0.0`` in every shipped mesh).

What becomes what: ``X``/``Y`` are the node coordinates, ``ZB`` the node bed elevation
(a ``node_z`` variable), and the connectivity the triangular faces. The per-cell data in
a ``.FED`` is **element-located**: ``MANNINGN`` (``manning_n``), ``ELZB`` (``element_z``,
the cell-centred bed elevation), ``ELINITWSE`` (``init_wse``) and ``ELMINERODELEV``
(``min_erode_elev``) are carried as face variables. The per-node
``INITWSE``/``MINERODELEV``/``BCTYPE`` columns are **surfaced as node variables**
(``node_init_wse`` / ``node_min_erode_elev`` / ``bc_type``) when a mesh populates them --
they are sentinel in every shipped mesh, so an all-sentinel column is dropped. ``BCFILENAME``
is a ``.TBA`` reference and is not parsed (that boundary-condition file is model config).

This driver reads **and writes** the ``.FED`` mesh. RiverFlow2D's own results are a
per-timestep ``cell_*_[timestamp].textout`` series indexed by an ``.OUTFILES`` file
(``.vtk`` is an opt-in ParaView export); none of those are read here -- this is the mesh
only. No CRS: a ``.FED`` carries projected metric coordinates but declares no authority, so
``crs`` is ``None`` rather than guessed.

See ``planning/design.md`` and issue #67. The format boundary (ADR-0005) is respected:
this only parses the file into ``pyramids.netcdf.ugrid`` objects -- no GIS or analysis.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable

# Minimum token counts for a well-formed line. The header names four integers but only the
# first two carry meaning; a node line names eight fields but we read the first four; an
# element line names nine but we read through the eighth.
_MIN_HEADER_FIELDS = 2
_MIN_NODE_FIELDS = 4  # IN X Y ZB (the columns this reader consumes)
_MIN_ELEM_FIELDS = 8  # IE N1 N2 N3 MANNINGN ELZB ELINITWSE ELMINERODELEV
_TRIANGLE = 3

# Node line optional columns (0-based) beyond the IN X Y ZB this reader builds the mesh
# from: INITWSE, MINERODELEV and BCTYPE. Sentinel in every shipped mesh, so surfaced only
# when a mesh actually populates them. BCFILENAME (column 7) is a `.TBA` reference and is
# not parsed (ADR-0005: model configuration, not mesh).
_NODE_INITWSE = 4
_NODE_MINERODE = 5
_NODE_BCTYPE = 6

# RiverFlow2D's "no value" sentinel, carried as nodata on the variables that use it.
_FILL = -9999.0


class RiverFlow2dDriver(BaseDriver):
    """Reader and writer for the RiverFlow2D (Hydronia) ``.FED`` triangular mesh.

    ``read`` builds the surface mesh from the single ``.FED`` file: node coordinates, the
    bed elevation as ``node_z``, the 1-based triangular connectivity, and the element
    Manning's n, cell bed elevation, initial water-surface elevation and minimum erodible
    elevation as face variables. ``write`` emits that mesh back to a ``.FED``.

    Documented limitations:
        - **Triangles only.** A ``.FED`` is a triangulation; a line that does not carry
          three node ids is refused rather than guessed, and a face whose three vertices
          are not distinct (a zero-area degenerate triangle) is refused too.
        - **Ids are 1-based and consecutive.** The format numbers nodes ``1..NNODES`` in
          order; a file that breaks that is refused rather than silently mis-wired. The
          base is recorded for a writer.
        - **Per-cell data is element-located.** ``manning_n``, ``element_z`` (the cell
          bed elevation ``ELZB``), ``init_wse`` and ``min_erode_elev`` are face variables;
          ``-9999`` is recorded as nodata on ``min_erode_elev``.
        - **Node BC columns are surfaced when populated.** The node ``INITWSE`` /
          ``MINERODELEV`` / ``BCTYPE`` columns become node variables ``node_init_wse`` /
          ``node_min_erode_elev`` / ``bc_type`` when any node is non-sentinel (the ``node_``
          prefix disambiguates from the element ``init_wse`` / ``min_erode_elev``); an
          all-sentinel column, as in every shipped mesh, is dropped.
        - **Boundary-condition time series are not here.** The ``BCTYPE`` marker is surfaced
          (above), but the hydrographs it refers to live in the companion ``.TBA`` file and
          ``BCFILENAME`` is left unparsed -- that file is model configuration, not mesh.
        - **Results are not read here.** RiverFlow2D's results are a per-timestep
          ``cell_*_[timestamp].textout`` series indexed by ``.OUTFILES`` (``.vtk`` is an
          opt-in ParaView export); reading them is not yet implemented.
        - **No CRS.** The coordinates are projected metres with no declared authority, so
          ``crs`` is ``None``.

    Example:
        Read a RiverFlow2D mesh and write it back (shown, not run as a doctest -- it needs
        the committed sample)::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("model.fed", driver="riverflow2d")
            bed = mesh.get("node_z")        # node-located bed elevation
            n = mesh.get("manning_n")       # face-located Manning's n
            RiverFlow2dDriver().write(mesh, "out.fed")   # read -> write round-trips
    """

    name = "riverflow2d"
    long_name = "RiverFlow2D mesh"
    suffixes = (".fed",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "write_mesh", "write_data"})

    def _sniff(self, path: str) -> bool:
        """Cheaply confirm a ``.FED`` by its header and first node line.

        Discriminating without reading the whole file: line 1 is ``NELEM NNODES ...``
        (two positive integers) and the first node line is ``IN X Y ZB ...`` (an integer
        id followed by three floats). Never raises for a parse failure -- a malformed
        candidate simply fails one of the checks and is declined.

        Args:
            path: The ``.fed`` file to inspect; only its first two significant lines are
                read.

        Returns:
            bool: ``True`` when the header and first node line are FED-shaped, else
                ``False``.
        """
        rows = _first_rows(path, count=2)
        if len(rows) < 2:
            return False
        header, node = rows[0], rows[1]
        if len(header) < _MIN_HEADER_FIELDS or len(node) < _MIN_NODE_FIELDS:
            return False
        nelem = _maybe_int(header[0])
        nnodes = _maybe_int(header[1])
        if nelem is None or nnodes is None or nelem <= 0 or nnodes <= 0:
            return False
        if _maybe_int(node[0]) is None:
            return False
        return all(_maybe_float(token) is not None for token in node[1:4])

    def _parse(
        self, path: str, *, lazy: bool, crs: str | int | None = None
    ) -> ParsedMesh:
        """Read a ``.FED`` file into a :class:`ParsedMesh`.

        Args:
            path: The ``.FED`` file.
            lazy: Unused -- a ``.FED`` is plain text and read eagerly.
            crs: Optional coordinate reference system to attach to the mesh, as an EPSG int
                or a WKT string. A ``.FED`` stores projected metric coordinates but declares
                no authority, so ``crs`` is ``None`` by default; pass it when the projection
                is known out of band. Supplied through ``read``/``read_file`` as a read
                option (pyramids-core 0.86.0, issue #1749).

        Returns:
            ParsedMesh: Nodes, bed elevation, the 1-based triangular connectivity, the
                element Manning/WSE/erode face variables, and ``crs`` when given.

        Raises:
            FileFormatNotSupportedError: On a missing or malformed header, a short or
                non-numeric node/element line, a non-integer element vertex, a
                non-triangular or degenerate element, non-consecutive node ids, or a file
                declaring no elements.
            ValueError: If an element references a node id outside ``1..NNODES``.
        """
        parsed = _FedReader(path).build()
        if crs is not None:
            parsed.crs = crs
        return parsed

    def write(self, dataset: MeshDataset, path: str, **_options: object) -> None:
        """Write a mesh back to a RiverFlow2D ``.FED`` file.

        Emits the ``NELEM NNODES 5 5`` header, one node line
        ``IN X Y ZB INITWSE MINERODELEV BCTYPE BCFILENAME`` per node, and one element line
        ``IE N1 N2 N3 MANNINGN ELZB ELINITWSE ELMINERODELEV 0.0`` per triangle. Ids are
        written on the ``.FED`` format's own 1-based numbering (which the reader requires),
        regardless of the source mesh's base -- pyramids stores connectivity 0-based, so a
        0-based source (STL/OBJ/VTK/...) is still written as a valid 1-based ``.FED``.

        Node elevation comes from a node-located ``node_z`` variable; the four element
        columns from the face-located ``manning_n`` / ``element_z`` / ``init_wse`` /
        ``min_erode_elev`` variables. Each defaults to a format sentinel when absent
        (``0.0``, or ``-9999`` for ``min_erode_elev``), so a mesh from another format still
        writes a valid ``.FED``. The node ``INITWSE`` / ``MINERODELEV`` / ``BCTYPE`` columns
        are taken from the ``node_init_wse`` / ``node_min_erode_elev`` / ``bc_type`` node
        variables when present (so a populated mesh round-trips) and default to their
        sentinels otherwise; ``BCFILENAME`` and the reserved trailing element column are
        always the sentinel, since the reader does not surface them. Floats are written with
        ``repr`` so a read -> write -> read round-trip is exact.

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` to write. Its faces
                must all be triangles.
            path: The output ``.fed`` path.
            **_options: Ignored; the driver protocol forwards write options, but a ``.FED``
                has none.

        Raises:
            FileFormatNotSupportedError: If the dataset has no face connectivity, or any
                face is not a triangle -- a ``.FED`` is a triangulation and has no element
                for another vertex count.
        """
        mesh = dataset.mesh
        connectivity = mesh.face_node_connectivity
        if connectivity is None or connectivity.data is None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no face connectivity to write "
                f"as a RiverFlow2D .FED mesh"
            )
        faces = np.asarray(connectivity.data)
        node_x = np.asarray(mesh.node_x, dtype=np.float64)
        node_y = np.asarray(mesh.node_y, dtype=np.float64)
        columns = {
            name: self._writer_column(dataset, name, len(faces))
            for name in ("manning_n", "element_z", "init_wse", "min_erode_elev")
        }
        node_z = self._writer_column(dataset, "node_z", len(node_x))
        node_cols = {
            name: self._writer_column(dataset, name, len(node_x))
            for name in ("node_init_wse", "node_min_erode_elev", "bc_type")
        }
        with open(path, "w", encoding="ascii") as handle:
            handle.write(f"{len(faces)} {len(node_x)} 5 5\n")
            self._write_nodes(handle, node_x, node_y, node_z, node_cols)
            self._write_elements(handle, faces, columns)

    @staticmethod
    def _write_nodes(handle, node_x, node_y, node_z, node_cols) -> None:
        """Write the node block, one 1-based node line per node.

        Node ids are ``index + 1`` (the format's own numbering). ``ZB`` is the bed
        elevation (``0.0`` when no ``node_z`` is carried). The ``INITWSE`` / ``MINERODELEV``
        / ``BCTYPE`` columns come from the node variables ``node_init_wse`` /
        ``node_min_erode_elev`` / ``bc_type`` when present -- so a mesh that carried node BC
        data round-trips -- and default to their sentinels (``0.0`` / ``-9999`` / ``0``)
        otherwise. ``BCFILENAME`` is always the ``0`` sentinel, since the reader does not
        surface it.

        Args:
            handle: The open output stream.
            node_x: Node x-coordinates.
            node_y: Node y-coordinates.
            node_z: Node bed elevations, or ``None`` to default each to ``0.0``.
            node_cols: ``{name: values | None}`` for ``node_init_wse`` /
                ``node_min_erode_elev`` / ``bc_type``; a ``None`` entry writes that column's
                sentinel.
        """
        init_wse = node_cols["node_init_wse"]
        min_erode = node_cols["node_min_erode_elev"]
        bc_type = node_cols["bc_type"]
        for index in range(len(node_x)):
            x = float(node_x[index])
            y = float(node_y[index])
            z = 0.0 if node_z is None else float(node_z[index])
            iw = 0.0 if init_wse is None else float(init_wse[index])
            me = _FILL if min_erode is None else float(min_erode[index])
            bt = 0 if bc_type is None else int(bc_type[index])
            handle.write(f"{index + 1} {x!r} {y!r} {z!r} {iw!r} {me!r} {bt} 0\n")

    @staticmethod
    def _write_elements(handle, faces, columns) -> None:
        """Write the element block, one 1-based triangle record per face.

        Element and vertex ids are 1-based (``row_index + 1``, ``vertex + 1``) -- pyramids
        stores connectivity 0-based, so adding one restores the format's numbering. Each of
        the four face columns defaults to its sentinel (``0.0``, or ``-9999`` for
        ``min_erode_elev``) when absent, and the ninth column is the reserved ``0.0``.

        Args:
            handle: The open output stream.
            faces: The ``(n_elem, 3)`` 0-based connectivity (``-1`` fill is skipped).
            columns: The ``manning_n`` / ``element_z`` / ``init_wse`` / ``min_erode_elev``
                arrays, each either length ``n_elem`` or ``None`` when absent.

        Raises:
            FileFormatNotSupportedError: If a face is not a triangle -- a ``.FED`` has no
                element for any other vertex count.
        """
        manning = columns["manning_n"]
        element_z = columns["element_z"]
        init_wse = columns["init_wse"]
        min_erode = columns["min_erode_elev"]
        for row_index, row in enumerate(faces):
            vertices = [int(v) for v in row if int(v) != -1]
            if len(vertices) != _TRIANGLE:
                raise FileFormatNotSupportedError(
                    f"cannot write element {row_index + 1} with {len(vertices)} "
                    f"vertices to a RiverFlow2D .FED: the format is triangles only"
                )
            ids = " ".join(str(v + 1) for v in vertices)
            man = 0.0 if manning is None else float(manning[row_index])
            elz = 0.0 if element_z is None else float(element_z[row_index])
            iws = 0.0 if init_wse is None else float(init_wse[row_index])
            mer = _FILL if min_erode is None else float(min_erode[row_index])
            handle.write(f"{row_index + 1} {ids} {man!r} {elz!r} {iws!r} {mer!r} 0.0\n")

    @staticmethod
    def _writer_column(dataset: MeshDataset, name: str, expected: int):
        """Return a variable's values for the writer, or ``None`` when it is absent.

        The length is checked so a stale variable cannot write a column that does not line
        up with the nodes or faces; a mismatch drops it rather than writing garbage.

        Args:
            dataset: The dataset being written.
            name: The variable name to pull.
            expected: The length the column must have (the node or face count).

        Returns:
            np.ndarray | None: The values when present and correctly shaped, else ``None``.
        """
        if name not in dataset.variable_names:
            return None
        values = np.asarray(dataset.get(name).data)
        if values.shape != (expected,):
            return None
        return values


class _FedReader:
    """One ``.FED`` file, parsed into a :class:`ParsedMesh`."""

    def __init__(self, path: str) -> None:
        self.path = path

    def build(self) -> ParsedMesh:
        """Parse the file and assemble the mesh with its face variables.

        Returns:
            ParsedMesh: Node coordinates, bed elevation (``node_z``), the 1-based
                triangular connectivity, and the ``manning_n`` / ``element_z`` /
                ``init_wse`` / ``min_erode_elev`` face variables.

        Raises:
            FileFormatNotSupportedError: On an empty file, a short or non-integer header,
                a header that declares more nodes/elements than the file holds, a
                non-positive node or element count, a short or non-numeric node/element
                line, a non-integer element vertex, non-consecutive node ids, or a
                degenerate (repeated-vertex) face.
            ValueError: If an element references a node id outside ``1..NNODES``.
        """
        rows = _significant_rows(self.path)
        if not rows:
            raise FileFormatNotSupportedError(
                f"{self.path!r} is empty, so it carries no RiverFlow2D mesh"
            )
        nelem, nnodes = self._header(rows[0])
        if nnodes <= 0:
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares a non-positive node count {nnodes}, "
                f"so it carries no mesh"
            )
        node_rows = rows[1 : 1 + nnodes]
        elem_rows = rows[1 + nnodes : 1 + nnodes + nelem]
        if len(node_rows) < nnodes or len(elem_rows) < nelem:
            raise FileFormatNotSupportedError(
                f"{self.path!r} header declares {nnodes} nodes and {nelem} elements but "
                f"the file holds {len(node_rows)} node and {len(elem_rows)} element lines"
            )
        if nelem <= 0:
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares no elements, so it carries no mesh"
            )
        node_x, node_y, node_z, node_fields = self._nodes(node_rows)
        faces, manning, element_z, init_wse, min_erode = self._elements(
            elem_rows, nnodes
        )
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=-1,
            # The connectivity holds the file's own 1-based ids; the template method
            # re-bases it to 0-based and records the base for a writer.
            start_index=1,
            node_z=node_z,
            crs=None,
            variables={
                "manning_n": ParsedVariable(
                    location="face", shape=(nelem,), values=manning
                ),
                "element_z": ParsedVariable(
                    location="face", shape=(nelem,), values=element_z
                ),
                "init_wse": ParsedVariable(
                    location="face", shape=(nelem,), values=init_wse
                ),
                "min_erode_elev": ParsedVariable(
                    location="face", shape=(nelem,), values=min_erode, nodata=_FILL
                ),
                **_node_bc_variables(node_fields),
            },
            global_attributes={"source": "RiverFlow2D .FED"},
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    def _header(self, row: list[str]) -> tuple[int, int]:
        """Read ``NELEM NNODES`` from the header line; the trailing dummies are ignored."""
        if len(row) < _MIN_HEADER_FIELDS:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has a short header: expected 'NELEM NNODES ...', "
                f"found {row!r}"
            )
        nelem = _maybe_int(row[0])
        nnodes = _maybe_int(row[1])
        if nelem is None or nnodes is None:
            raise FileFormatNotSupportedError(
                f"{self.path!r} header is not two integers: found {row[:2]!r}"
            )
        return nelem, nnodes

    def _nodes(self, node_rows: list[list[str]]):
        """Read the node block into x, y and bed-elevation arrays.

        The node ids must be consecutive ``1..NNODES`` -- the format's guarantee -- so
        the face connectivity can index node ``k`` at array position ``k - 1``. A file
        that breaks this is refused rather than silently mis-wired.

        Args:
            node_rows: The node block, each row already split into whitespace tokens.

        Returns:
            tuple: The ``node_x``, ``node_y`` and ``node_z`` (bed-elevation) arrays, each of
                length ``len(node_rows)``, and a ``node_fields`` dict of the optional
                ``init_wse`` / ``min_erode`` / ``bc_type`` node columns (sentinel-filled
                where a line omits them).

        Raises:
            FileFormatNotSupportedError: On a node line with fewer than four fields, a
                non-numeric coordinate, or a node id that is not its 1-based position.
        """
        node_x = np.empty(len(node_rows), dtype=np.float64)
        node_y = np.empty(len(node_rows), dtype=np.float64)
        node_z = np.empty(len(node_rows), dtype=np.float64)
        init_wse = np.empty(len(node_rows), dtype=np.float64)
        min_erode = np.empty(len(node_rows), dtype=np.float64)
        bc_type = np.empty(len(node_rows), dtype=np.float64)
        for index, row in enumerate(node_rows):
            if len(row) < _MIN_NODE_FIELDS:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} has a short node line: expected 'IN X Y ZB ...', "
                    f"found {len(row)} field(s)"
                )
            native = _maybe_int(row[0])
            if native != index + 1:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} node ids are not consecutive from 1: expected "
                    f"{index + 1}, found {row[0]!r}"
                )
            node_x[index] = self._float(row[1], "node")
            node_y[index] = self._float(row[2], "node")
            node_z[index] = self._float(row[3], "node")
            # Optional BC columns; sentinel-filled when a node line is short of them.
            init_wse[index] = (
                self._float(row[_NODE_INITWSE], "node")
                if len(row) > _NODE_INITWSE
                else 0.0
            )
            min_erode[index] = (
                self._float(row[_NODE_MINERODE], "node")
                if len(row) > _NODE_MINERODE
                else _FILL
            )
            bc_type[index] = (
                self._float(row[_NODE_BCTYPE], "node")
                if len(row) > _NODE_BCTYPE
                else 0.0
            )
        node_fields = {
            "init_wse": init_wse,
            "min_erode": min_erode,
            "bc_type": bc_type,
        }
        return node_x, node_y, node_z, node_fields

    def _elements(self, elem_rows: list[list[str]], nnodes: int):
        """Read the element block into connectivity and the three face-variable columns.

        Args:
            elem_rows: The element block, each row already split into whitespace tokens.
            nnodes: The node count, used to bound-check each vertex id.

        Returns:
            tuple: The ``(n_elem, 3)`` 1-based face connectivity and the per-element
                ``manning_n``, ``element_z``, ``init_wse`` and ``min_erode_elev`` columns.

        Raises:
            FileFormatNotSupportedError: On an element line with fewer than eight fields,
                a non-integer vertex token, a non-numeric Manning/WSE/erode field, or a
                degenerate face whose three vertices are not distinct.
            ValueError: If a vertex id is an integer outside ``1..NNODES`` -- a referential
                error, matching the sibling drivers' convention.
        """
        faces = np.empty((len(elem_rows), _TRIANGLE), dtype=np.int64)
        manning = np.empty(len(elem_rows), dtype=np.float64)
        element_z = np.empty(len(elem_rows), dtype=np.float64)
        init_wse = np.empty(len(elem_rows), dtype=np.float64)
        min_erode = np.empty(len(elem_rows), dtype=np.float64)
        for index, row in enumerate(elem_rows):
            if len(row) < _MIN_ELEM_FIELDS:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} has a short element line: expected 'IE N1 N2 N3 "
                    f"MANNINGN ELZB ELINITWSE ELMINERODELEV', found {len(row)} field(s)"
                )
            for column in range(_TRIANGLE):
                vertex = _maybe_int(row[1 + column])
                if vertex is None:
                    raise FileFormatNotSupportedError(
                        f"{self.path!r} element {index + 1} vertex {row[1 + column]!r} "
                        f"is not an integer node id"
                    )
                if not 1 <= vertex <= nnodes:
                    raise ValueError(
                        f"{self.path!r} element {index + 1} references node id "
                        f"{vertex}, outside 1..{nnodes}"
                    )
                faces[index, column] = vertex
            if len(set(faces[index])) != _TRIANGLE:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} element {index + 1} repeats a vertex "
                    f"{faces[index].tolist()}, so it is a degenerate (zero-area) face"
                )
            manning[index] = self._float(row[4], "element")
            element_z[index] = self._float(row[5], "element")
            init_wse[index] = self._float(row[6], "element")
            min_erode[index] = self._float(row[7], "element")
        return faces, manning, element_z, init_wse, min_erode

    def _float(self, token: str, kind: str) -> float:
        """Parse a float field, or raise naming the record it came from."""
        value = _maybe_float(token)
        if value is None:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has a {kind} line with a non-numeric field {token!r}"
            )
        return value


def _node_bc_variables(node_fields: dict) -> dict:
    """Build node-located variables for the node BC columns a mesh actually populates.

    ``INITWSE`` / ``MINERODELEV`` / ``BCTYPE`` are sentinel on every node in every shipped
    mesh, so a column is surfaced only when at least one node is non-sentinel -- an
    all-sentinel column is dropped, leaving such meshes' output unchanged. The names are
    prefixed ``node_`` where an element-located variable of the same meaning already exists
    (``init_wse`` / ``min_erode_elev`` are the element ELINITWSE / ELMINERODELEV columns).

    Args:
        node_fields: The ``init_wse`` / ``min_erode`` / ``bc_type`` node arrays from
            :meth:`_FedReader._nodes`.

    Returns:
        dict: ``{name: ParsedVariable}`` for each non-all-sentinel column -- any of
            ``node_init_wse`` (node INITWSE), ``node_min_erode_elev`` (node MINERODELEV,
            ``-9999`` nodata) and ``bc_type`` (node BCTYPE). Empty when all are sentinel.
    """
    # A column is surfaced only when some node departs from the sentinel. np.isclose, not
    # ==/!=, so the float comparison is tolerant (and satisfies SonarCloud S1244).
    surfaced: dict = {}
    init_wse = node_fields["init_wse"]
    if np.any(~np.isclose(init_wse, 0.0)):
        surfaced["node_init_wse"] = ParsedVariable(
            location="node", shape=init_wse.shape, values=init_wse
        )
    min_erode = node_fields["min_erode"]
    if np.any(~np.isclose(min_erode, _FILL)):
        surfaced["node_min_erode_elev"] = ParsedVariable(
            location="node", shape=min_erode.shape, values=min_erode, nodata=_FILL
        )
    bc_type = node_fields["bc_type"]
    if np.any(~np.isclose(bc_type, 0.0)):
        surfaced["bc_type"] = ParsedVariable(
            location="node", shape=bc_type.shape, values=bc_type
        )
    return surfaced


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


def _maybe_int(token: str) -> int | None:
    """Return ``token`` as an int, or ``None`` when it is not one."""
    try:
        return int(token)
    except ValueError:
        return None


def _maybe_float(token: str) -> float | None:
    """Return ``token`` as a float, or ``None`` when it is not one."""
    try:
        return float(token)
    except ValueError:
        return None
