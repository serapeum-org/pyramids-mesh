"""Triangle / TetGen ``.node`` + ``.ele`` reader (task C9).

Triangle (2-D) and TetGen (3-D) share one ASCII mesh layout split across two sibling
files. The ``.node`` file lists the vertices and the ``.ele`` file lists the elements:

- ``.node`` header ``<#verts> <dim> <#attrs> <#bndmarkers>``, then one
  ``id x y [z] [attrs...] [marker]`` line per vertex.
- ``.ele`` header ``<#elts> <nodes-per-elt> <#attrs>``, then one ``id n1 n2 n3[ n4]``
  line per element.

The index base is 0 or 1 depending on the tool, and is whatever the first vertex id is,
so it is detected rather than assumed. Triangle writes ``dim=2`` with 3-node triangles;
TetGen writes ``dim=3`` with 4-node tetrahedra, whose element node lists are read as the
faces. The vertices map to ``node_x``/``node_y`` (and ``node_z`` when ``dim=3``) and the
element node lists to ``face_node_connectivity``. Pure ASCII, parsed with the stdlib and
numpy -- no declared dependency.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import os
import warnings

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable
from pyramids_mesh._text import iter_records

_NODE = ".node"
_ELE = ".ele"
# The spatial dimensions and element sizes the two tools write: Triangle is 2-D with
# 3-node triangles, TetGen 3-D with 4-node tetrahedra.
_DIMENSIONS = (2, 3)
_ELEMENT_SIZES = (3, 4)


class TriangleDriver(BaseDriver):
    """Reader for the Triangle / TetGen ``.node`` + ``.ele`` mesh pair.

    The ``.node`` file carries the vertices and the ``.ele`` file the elements; either
    one can be the path handed to ``read_file`` and the sibling is found beside it. The
    vertices become the node coordinates (and ``node_z`` for a 3-D mesh), and the element
    node lists become the face-node connectivity.

    Documented limitations:
        - **Both files are required.** ``.node`` and ``.ele`` are a pair sharing a stem;
          ``read_file`` is pointed at either and the other is read from beside it.
          ``can_open`` declines a lone ``.node`` or ``.ele`` with no sibling.
        - **The index base is detected, not assumed.** It is whatever the first vertex id
          is -- ``0`` or ``1`` -- resolved to 0-based and recorded for a writer. Vertices
          are read in file order, as both tools write them contiguously from the base.
        - **TetGen tetrahedra are read as 4-node faces.** The element node list is taken
          verbatim as the face connectivity; no 3-D cell topology is derived here. Faces
          are normalised to counter-clockwise winding on the ``xy`` projection.
        - **Per-vertex attributes and the boundary marker are read** into node variables
          when the ``.node`` header declares them: each of the ``<#attrs>`` columns becomes
          a float ``node_attribute_<n>`` (1-based) and the ``<#bndmarkers>`` column becomes
          an integer ``node_marker``. A plain ``id x y`` file (no attribute or marker
          columns) gains no such variables. No CRS is declared -- the format carries none,
          so ``crs`` is ``None`` rather than guessed. For a 3-D mesh the third coordinate
          becomes a ``node_z`` variable.

    Example:
        Read a Triangle/TetGen pair by either of its files (shown, not run as a doctest --
        it needs a real ``.node``/``.ele`` pair)::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("path/to/mesh.node")
            elevation = mesh.get("node_z")  # present only for a 3-D (TetGen) mesh
    """

    name = "triangle"
    long_name = "Triangle/TetGen"
    suffixes = (_NODE, _ELE)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "write_mesh"})

    def can_open(self, path: str) -> bool:
        """Report whether ``path`` is one half of a Triangle/TetGen pair.

        Accepts a ``.node`` or ``.ele`` file whose sibling exists beside it and whose own
        first line parses as the matching Triangle/TetGen header. Never raises -- a sniff
        error is warned and the file declined, as the base contract requires.

        Args:
            path: The filesystem path to test.

        Returns:
            bool: ``True`` for a ``.node``/``.ele`` file whose sibling is present and whose
                header sniffs as this format.
        """
        if self._pair(path) is None:
            return False
        try:
            return self._sniff(path)
        except Exception as error:  # noqa: BLE001 - the contract is never to raise
            warnings.warn(
                f"{self.name} failed to sniff {path!r} and is treated as declining it: "
                f"{type(error).__name__}: {error}",
                stacklevel=2,
            )
            return False

    @staticmethod
    def _pair(path: str) -> tuple[str, str] | None:
        """Resolve the ``(node_path, ele_path)`` pair from either file of it.

        Args:
            path: A ``.node`` or ``.ele`` file.

        Returns:
            tuple[str, str] | None: The node and element paths when both exist, else
                ``None`` for a wrong suffix, a missing file or a missing sibling.
        """
        if not os.path.isfile(path):
            return None
        lowered = path.lower()
        if lowered.endswith(_NODE):
            ele = path[: -len(_NODE)] + _ELE
            return (path, ele) if os.path.isfile(ele) else None
        if lowered.endswith(_ELE):
            node = path[: -len(_ELE)] + _NODE
            return (node, path) if os.path.isfile(node) else None
        return None

    def _sniff(self, path: str) -> bool:
        """Report whether ``path``'s first line is a valid header for its suffix.

        A ``.node`` header is ``<#verts> <dim> ...`` with ``dim`` 2 or 3; an ``.ele``
        header is ``<#elts> <nodes-per-elt> ...`` with 3 or 4 nodes per element. Both are
        all-integer lines, which is discriminating enough to decline a foreign file.

        Args:
            path: The file whose header to inspect.

        Returns:
            bool: ``True`` when the header parses and its second field is in range.
        """
        header = self._header(path)
        if header is None or len(header) < 2:
            return False
        if path.lower().endswith(_NODE):
            return header[1] in _DIMENSIONS
        return header[1] in _ELEMENT_SIZES

    @staticmethod
    def _header(path: str) -> list[int] | None:
        """Return the first significant line as integers, or ``None`` if it is not.

        Args:
            path: The file to read the header from.

        Returns:
            list[int] | None: The header fields as integers, or ``None`` when the file
                has no significant line or its first one is not all integers.
        """
        for keyword, fields in iter_records(path):
            try:
                return [int(token) for token in (keyword, *fields)]
            except ValueError:
                return None
        return None

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a Triangle/TetGen pair into a :class:`ParsedMesh`.

        Args:
            path: Either the ``.node`` or the ``.ele`` file of the pair.
            lazy: Unused -- the pair is small ASCII and read whole.

        Returns:
            ParsedMesh: The nodes, element connectivity and -- for a 3-D mesh -- the
                ``node_z`` elevation.

        Raises:
            FileFormatNotSupportedError: If the path is not a ``.node``/``.ele`` pair, or
                either file's header or body is malformed.
        """
        pair = self._pair(path)
        if pair is None:
            raise FileFormatNotSupportedError(
                f"{path!r} is not a Triangle/TetGen mesh: a .node and its sibling .ele "
                f"(or the reverse) must both be present"
            )
        node_path, ele_path = pair
        node_x, node_y, node_z, base, attributes, markers = self._read_nodes(node_path)
        faces = self._read_elements(ele_path)
        variables: dict[str, ParsedVariable] = {}
        for index, attribute in enumerate(attributes, start=1):
            variables[f"node_attribute_{index}"] = ParsedVariable(
                location="node",
                shape=(int(attribute.shape[0]),),
                values=attribute,
                attributes={"long_name": f"Triangle/TetGen vertex attribute {index}"},
            )
        if markers is not None:
            variables["node_marker"] = ParsedVariable(
                location="node",
                shape=(int(markers.shape[0]),),
                values=markers,
                attributes={"long_name": "Triangle/TetGen node boundary marker"},
            )
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=-1,
            # Both files share one base; validate re-bases and records it for a writer.
            start_index=base,
            original_start_index=base,
            node_z=node_z,
            crs=None,
            variables=variables,
            global_attributes={"source": "Triangle/TetGen"},
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    def write(self, dataset: MeshDataset, path: str, **_options: object) -> None:
        """Write a mesh back to a Triangle/TetGen ``.node``/``.ele`` pair.

        ``path`` is either half of the pair; both files are written beside each other
        sharing its stem. The ``.node`` header is ``<#verts> <dim> <#attrs> <#bndmarkers>``
        with ``dim`` 3 when a ``node_z`` variable is present (TetGen) else 2, followed by
        ``id x y [z] [attrs...] [marker]`` per vertex -- the ``node_attribute_<n>`` and
        ``node_marker`` variables round-trip here. The ``.ele`` header is
        ``<#elts> <nodes-per-elt> 0`` followed by ``id n1 n2 n3[ n4]`` per element. Ids are
        emitted at the connectivity's recorded base.

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` to write.
            path: The output ``.node`` or ``.ele`` path; the sibling is written beside it.
            **_options: Unused.

        Raises:
            FileFormatNotSupportedError: If ``path`` does not end in ``.node``/``.ele``, or
                the dataset carries no face connectivity.
        """
        lowered = path.lower()
        if lowered.endswith(_NODE):
            node_path, ele_path = path, path[: -len(_NODE)] + _ELE
        elif lowered.endswith(_ELE):
            node_path, ele_path = path[: -len(_ELE)] + _NODE, path
        else:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: a Triangle/TetGen path must end in "
                f"'.node' or '.ele'"
            )
        mesh = dataset.mesh
        connectivity = mesh.face_node_connectivity
        if connectivity is None or connectivity.data is None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no face connectivity to write"
            )
        base = connectivity.original_start_index or 0
        self._write_node_file(node_path, dataset, base)
        self._write_ele_file(ele_path, np.asarray(connectivity.data), base)

    @staticmethod
    def _write_node_file(node_path: str, dataset: MeshDataset, base: int) -> None:
        """Write the ``.node`` file with its ``<#verts> <dim> <#attrs> <#bndmarkers>`` header."""
        mesh = dataset.mesh
        node_x = np.asarray(mesh.node_x, dtype=np.float64)
        node_y = np.asarray(mesh.node_y, dtype=np.float64)
        names = dataset.variable_names
        node_z = (
            np.asarray(dataset.get("node_z").data, dtype=np.float64)
            if "node_z" in names
            else None
        )
        attribute_names = sorted(
            (name for name in names if name.startswith("node_attribute_")),
            key=lambda name: int(name.rsplit("_", 1)[1]),
        )
        attributes = [
            np.asarray(dataset.get(name).data, dtype=np.float64)
            for name in attribute_names
        ]
        marker = (
            np.asarray(dataset.get("node_marker").data).astype(np.int64)
            if "node_marker" in names
            else None
        )
        dim = 3 if node_z is not None else 2
        n_markers = 1 if marker is not None else 0
        lines = [f"{len(node_x)} {dim} {len(attributes)} {n_markers}\n"]
        for i in range(len(node_x)):
            parts = [str(i + base), repr(float(node_x[i])), repr(float(node_y[i]))]
            if node_z is not None:
                parts.append(repr(float(node_z[i])))
            parts.extend(repr(float(column[i])) for column in attributes)
            if marker is not None:
                parts.append(str(int(marker[i])))
            lines.append(" ".join(parts) + "\n")
        with open(node_path, "w", encoding="ascii") as handle:
            handle.writelines(lines)

    @staticmethod
    def _write_ele_file(ele_path: str, faces: np.ndarray, base: int) -> None:
        """Write the ``.ele`` file: a ``<#elts> <nodes-per-elt> 0`` header, then elements."""
        per_element = faces.shape[1] if faces.ndim == 2 else 0
        lines = [f"{len(faces)} {per_element} 0\n"]
        for i, row in enumerate(faces):
            ids = [int(value) + base for value in row if int(value) != -1]
            lines.append(f"{i + base} " + " ".join(str(v) for v in ids) + "\n")
        with open(ele_path, "w", encoding="ascii") as handle:
            handle.writelines(lines)

    def _read_nodes(
        self, node_path: str
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        int,
        list[np.ndarray],
        np.ndarray | None,
    ]:
        """Parse the ``.node`` file into coordinates, base, attributes and marker.

        Args:
            node_path: The ``.node`` file.

        Returns:
            tuple: ``(node_x, node_y, node_z, base, attributes, markers)`` -- the x and y
                coordinates, the z coordinates when ``dim == 3`` else ``None``, the vertex
                id base, the ``<#attrs>`` per-vertex attribute columns as a list of float64
                arrays (empty when none), and the ``<#bndmarkers>`` boundary-marker column
                as an int64 array, or ``None`` when the header declares no marker column.

        Raises:
            FileFormatNotSupportedError: On a malformed header, an unsupported
                dimension, or fewer vertex lines than the header declares.
        """
        records = list(iter_records(node_path))
        count, dim, n_attrs, n_markers = self._dimensions(records, node_path)
        rows = records[1 : 1 + count]
        if len(rows) < count:
            raise FileFormatNotSupportedError(
                f"{node_path!r} declares {count} vertices but holds {len(rows)}"
            )
        base = self._as_int(rows[0][0], node_path)
        coordinates = np.array(
            [[float(value) for value in fields[:dim]] for _, fields in rows],
            dtype=np.float64,
        )
        node_z = coordinates[:, 2] if dim == 3 else None
        attributes, markers = self._read_attributes_and_marker(
            rows, node_path, dim=dim, n_attrs=n_attrs, n_markers=n_markers
        )
        return coordinates[:, 0], coordinates[:, 1], node_z, base, attributes, markers

    @staticmethod
    def _read_attributes_and_marker(
        rows: list[tuple[str, list[str]]],
        node_path: str,
        *,
        dim: int,
        n_attrs: int,
        n_markers: int,
    ) -> tuple[list[np.ndarray], np.ndarray | None]:
        """Read the attribute columns and the boundary marker the header declares.

        The columns after the ``dim`` coordinates are, in order, ``n_attrs`` float
        attribute columns and then the boundary marker (present when ``n_markers >= 1``).
        Both are read only when every vertex row actually carries them; a header that
        declares more columns than the rows hold is declined rather than read partially.

        Args:
            rows: The vertex records, each ``(id, [coords..., attrs..., marker])``.
            node_path: The ``.node`` path, for error messages.
            dim: The spatial dimension (how many leading columns are coordinates).
            n_attrs: The number of per-vertex attribute columns the header declares.
            n_markers: ``1`` when the header declares a boundary-marker column, else ``0``.

        Returns:
            tuple: ``(attributes, markers)`` -- a list of ``n_attrs`` float64 arrays and
                the int64 marker array (or ``None`` when ``n_markers`` is 0).

        Raises:
            FileFormatNotSupportedError: When a row is missing a declared column, or an
                attribute/marker value is not numeric.
        """
        needed = dim + n_attrs + n_markers
        if needed <= dim:
            return [], None
        if any(len(fields) < needed for _, fields in rows):
            raise FileFormatNotSupportedError(
                f"{node_path!r} header declares {n_attrs} attribute(s) and "
                f"{n_markers} marker(s) but a vertex line holds too few columns"
            )
        try:
            attributes = [
                np.array(
                    [float(fields[dim + i]) for _, fields in rows], dtype=np.float64
                )
                for i in range(n_attrs)
            ]
            markers = (
                np.array(
                    [int(fields[dim + n_attrs]) for _, fields in rows], dtype=np.int64
                )
                if n_markers
                else None
            )
        except ValueError as error:
            raise FileFormatNotSupportedError(
                f"{node_path!r} has a non-numeric attribute or marker value: {error}"
            ) from error
        return attributes, markers

    def _dimensions(self, records: list, node_path: str) -> tuple[int, int, int, int]:
        """Return the vertex count, dimension, attribute count and marker count.

        Returns:
            tuple: ``(count, dim, n_attrs, n_markers)`` from the ``.node`` header
                ``<#verts> <dim> [<#attrs> [<#bndmarkers>]]``; the attribute and marker
                counts default to ``0`` when the header omits them.

        Raises:
            FileFormatNotSupportedError: On an empty or non-integer header, or a
                dimension that is neither 2 nor 3.
        """
        if not records:
            raise FileFormatNotSupportedError(f"{node_path!r} has no header line")
        header = self._header(node_path)
        if header is None or len(header) < 2:
            raise FileFormatNotSupportedError(
                f"{node_path!r} has no '<#verts> <dim>' header"
            )
        count, dim = header[0], header[1]
        if count < 1:
            raise FileFormatNotSupportedError(
                f"{node_path!r} declares a non-positive vertex count {count}"
            )
        if dim not in _DIMENSIONS:
            raise FileFormatNotSupportedError(
                f"{node_path!r} declares dimension {dim}; only 2 or 3 is supported"
            )
        n_attrs = header[2] if len(header) >= 3 and header[2] > 0 else 0
        n_markers = 1 if len(header) >= 4 and header[3] >= 1 else 0
        return count, dim, n_attrs, n_markers

    def _read_elements(self, ele_path: str) -> np.ndarray:
        """Parse the ``.ele`` file into the element node connectivity.

        Args:
            ele_path: The ``.ele`` file.

        Returns:
            np.ndarray: The element node lists, shape ``(n_elts, nodes_per_elt)``, with
                ids still in the file's own base.

        Raises:
            FileFormatNotSupportedError: On a malformed header or fewer element lines
                than the header declares.
        """
        records = list(iter_records(ele_path))
        header = self._header(ele_path)
        if header is None or len(header) < 2:
            raise FileFormatNotSupportedError(
                f"{ele_path!r} has no '<#elts> <nodes-per-elt>' header"
            )
        count, per_element = header[0], header[1]
        if count < 1:
            raise FileFormatNotSupportedError(
                f"{ele_path!r} declares a non-positive element count {count}"
            )
        rows = records[1 : 1 + count]
        if len(rows) < count:
            raise FileFormatNotSupportedError(
                f"{ele_path!r} declares {count} elements but holds {len(rows)}"
            )
        return np.array(
            [[int(node) for node in fields[:per_element]] for _, fields in rows],
            dtype=np.int64,
        )

    @staticmethod
    def _as_int(token: str, path: str) -> int:
        """Return ``token`` as an int, or raise a format error naming ``path``."""
        try:
            return int(token)
        except ValueError as error:
            raise FileFormatNotSupportedError(
                f"{path!r} has a non-integer vertex id {token!r}"
            ) from error
