"""Kratos Multiphysics ``.mdpa`` reader and writer.

An ``.mdpa`` is Kratos' flat, block-keyed ASCII model part: ``//`` comments (whole-line
or inline -- GiD glues an inline ``// GUI group ...`` onto the element-type token) and
paired ``Begin <Block> ... End <Block>`` sections. ``Begin Nodes`` holds
``<id> <x> <y> <z>`` rows; ``Begin Elements <ElementType>`` holds
``<elem_id> <prop_id> <n1>..<nN>`` rows. The element type usually names the node count
(``Element3D4N`` a four-node tetrahedron, ``Element2D3N`` a three-node surface triangle);
when it does not (``VMS3D``, ``MonolithicPFEM22D``) the count is taken from the width of
the first row. ``Begin Conditions`` is read only when the file has no ``Begin Elements``
with connectivity -- a condition-only mesh (IGA, some shape-optimisation cases) builds
from its conditions. ``Begin NodalData`` and ``Begin ElementalData`` become node- and
face-located data variables, and the per-element property id is kept as a ``property_id``
variable; ``Begin Properties`` is read past, and each ``Begin SubModelPart`` named set
becomes a :class:`~pyramids.netcdf.ugrid.MeshGroup` of its nodes or faces on the mesh.

Connectivity drives the topology. A file of three-or-more-node elements becomes a 2D face
mesh -- each element a fill-padded face row, the Exodus precedent (``exodus.py``), not
expanded into bounding polygons, because boundary extraction is pyramids' job, not a
driver's (ADR-0005); when it carries 2D surface elements (``Element2D3N``/``Element2D4N``)
those become the faces, else the 3D volume elements are mapped verbatim (a tetrahedron's
four node ids a four-node face). A file of only two-node elements (truss/beam/line) becomes
a 1D ``Mesh1d``, which carries topology and a CRS only -- node elevation, metadata and data
variables are not attached to a 1D mesh. One-node point elements (DEM particles) are
refused -- a point cloud is not a mesh. Node ids are 1-based and resolved through
:func:`~pyramids_mesh._text.native_id_map`; the coordinates carry no datum, so ``crs`` is
``None``.

Writing (:meth:`KratosDriver.write`) emits a geometry model part -- nodes and one
``Begin Elements`` block per face width, and a ``SubModelPart`` hierarchy rebuilt from the
mesh's ``MeshGroup``s -- round-tripping a mesh this driver read, named sets included.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import re
from collections.abc import Callable, Mapping

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset, MeshGroup

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable
from pyramids_mesh._text import iter_records, native_id_map

# Kratos comments open with `//`, C++-style, not `#`.
_COMMENT = "//"

_BEGIN = "BEGIN"
_END = "END"
_NODES = "NODES"
_ELEMENTS = "ELEMENTS"
_CONDITIONS = "CONDITIONS"
_NODAL_DATA = "NODALDATA"
_ELEMENTAL_DATA = "ELEMENTALDATA"
# A `Begin SubModelPart <name>` names a set of entities (an inlet, a wall, a material); its
# nested `Begin SubModelPartNodes`/`SubModelPartElements`/`SubModelPartConditions` blocks
# list the member ids. Parts may nest.
_SUBMODELPART = "SUBMODELPART"
_SUBMODELPART_NODES = "SUBMODELPARTNODES"
_SUBMODELPART_ELEMENTS = "SUBMODELPARTELEMENTS"
_SUBMODELPART_CONDITIONS = "SUBMODELPARTCONDITIONS"
# The inner id-list blocks keyed to the member kind they fill on a part.
# The per-kind name suffix the reader adds when a SubModelPart carries members of more than
# one kind (a single-kind part keeps its bare name). The writer reads these suffixes back to
# recombine the split into one `Begin SubModelPart` block with both member lists.
_GROUP_KIND_SUFFIX = {"node": " (nodes)", "face": " (faces)"}
_SUBMODELPART_MEMBER_KEY = {
    _SUBMODELPART_NODES: "node",
    _SUBMODELPART_ELEMENTS: "element",
    _SUBMODELPART_CONDITIONS: "condition",
}

# An element type name usually ends in the node count followed by `N`: Element3D4N is
# four nodes, Element2D3N three. Names that do not (VMS3D, MonolithicPFEM22D) take the
# count from the first row instead. The dimension tag (`2D`/`3D`) decides which elements
# become faces.
_NODE_COUNT_RE = re.compile(r"(\d+)N$")
_TWO_DIMENSIONAL = "2D"
# A mesh element needs at least an edge; one node per row is a point cloud, not a mesh.
_MIN_NODES_PER_ELEMENT = 2
# A face needs at least three nodes; a two-node element is a 1D edge (truss/beam/line),
# built as a Mesh1d rather than a degenerate face.
_MIN_FACE_NODES = 3


class KratosDriver(BaseDriver):
    """Reader and writer for the Kratos Multiphysics model part (``.mdpa``).

    ``Begin Nodes`` rows become ``node_x``/``node_y`` and, when any is non-zero,
    ``node_z``; three-or-more-node elements become the fill-padded
    ``face_node_connectivity`` (one face row per element, the leading element id dropped),
    while a file of only two-node elements becomes a 1D ``Mesh1d``. A file mixing face
    widths pads the short rows to the widest with ``-1``. The per-element property id and
    any ``NodalData``/``ElementalData`` ride along as data variables.

    Documented behaviour:
        - **Faces beat edges; 2D surface faces beat 3D volumes.** Any element with three or
          more nodes builds a 2D mesh and wins over two-node line elements (which, alone,
          build a 1D ``Mesh1d``). Among faces, an ``Element2D*`` surface is preferred to a
          3D volume, which is otherwise mapped verbatim -- a ``Element3D4N`` tetrahedron's
          four node ids a four-node face (the Exodus precedent), not expanded into bounding
          triangles. Winding is judged in the ``xy`` plane.
        - **The element type usually names the node count, else the row width gives it.**
          ``Element2D3N`` is three nodes; a name without a trailing ``<count>N``
          (``VMS3D``, ``MonolithicPFEM22D``) takes its node count from the first row. One
          node per element (DEM ``SphericParticle3D``) is a point cloud, not a mesh, and
          is refused.
        - **Node ids are resolved through an id map.** Kratos numbers from 1 and may gap
          or reorder ids, so connectivity is resolved by position; the ``1`` base is
          recorded for the writer.
        - **Elements build the mesh; Conditions are a fallback.** A file with no
          ``Begin Elements`` connectivity builds from its ``Begin Conditions`` instead
          (IGA / shape-optimisation surface meshes). ``Properties`` is read past; each
          ``SubModelPart`` becomes a ``MeshGroup`` (see below).
        - **SubModelParts become named groups (2D only).** Each ``Begin SubModelPart
          <name>`` block (its node / element id lists) becomes a
          :class:`~pyramids.netcdf.ugrid.MeshGroup` per populated kind on
          ``MeshDataset.groups`` -- a single-kind part under its name, a multi-kind one
          split into ``"<name> (nodes)"`` / ``"<name> (faces)"``. A nested part is named
          by its dotted Kratos path (``Fluid.Inlet``), so same-named parts under
          different parents stay distinct. A 1D ``Mesh1d`` carries no groups.
        - **Data rides along as variables (2D only).** The property id is a ``property_id``
          variable; ``NodalData``/``ElementalData`` become node/face variables (a vector
          block split into per-component scalars). The ``NodalData`` fixity flag is dropped.
          A 1D ``Mesh1d`` carries topology and a CRS only, so none of this is attached to a
          network.
        - **Writing emits a geometry model part.** :meth:`write` round-trips nodes,
          elements and the ``SubModelPart`` named sets, rebuilding a loadable Kratos
          hierarchy from the ``MeshGroup``s -- the multi-kind ``<name> (nodes)`` /
          ``(faces)`` split recombined into one part, dotted paths re-nested.
        - The format carries no datum, so ``crs`` is ``None``.

    Example:
        Read a Kratos model part (shown, not run as a doctest -- it reads a committed
        data file), reached through ``read_file``::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("model.mdpa")
            mesh.mesh.n_node, mesh.mesh.n_face
    """

    name = "kratos"
    long_name = "Kratos Multiphysics model part"
    suffixes = (".mdpa",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "read_data", "write_mesh"})

    def _sniff(self, path: str) -> bool:
        """Report whether the file carries ``Begin Nodes`` and Elements or Conditions.

        The file is decoded leniently -- so a binary or empty file answers ``False``
        rather than raising -- and scanned (short-circuiting once both are seen) for a
        ``Begin Nodes`` block and a ``Begin Elements`` *or* ``Begin Conditions`` block.
        Requiring a nodes block plus some connectivity block keeps a FLAC3D ``.f3grid``
        or an unrelated text file from qualifying, while still accepting a condition-only
        mesh (IGA); the whole file is read because the ``Begin Nodes`` block precedes the
        connectivity, so a large node block must not push the opener past a fixed window.

        Args:
            path: The file to inspect.

        Returns:
            bool: ``True`` when a nodes block and a connectivity block are both found.
        """
        with open(path, "rb") as handle:
            prefix = handle.read()
        has_nodes = False
        has_connectivity = False
        for line in prefix.decode("utf-8-sig", errors="replace").splitlines():
            tokens = line.strip().split()
            if len(tokens) < 2 or tokens[0].upper() != _BEGIN:
                continue
            block = tokens[1].upper()
            if block == _NODES:
                has_nodes = True
            elif block in (_ELEMENTS, _CONDITIONS):
                has_connectivity = True
            if has_nodes and has_connectivity:
                return True
        return False

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a Kratos ``.mdpa`` into a :class:`~pyramids_mesh._base.ParsedMesh`.

        Args:
            path: The ``.mdpa`` file to read.
            lazy: Ignored -- an ``.mdpa`` is plain text and read eagerly.

        Returns:
            ParsedMesh: Nodes, plus either the fill-padded face connectivity (a 2D mesh) or
                the edge connectivity (a 1D ``Mesh1d``), built from the preferred element
                set -- or the conditions, when no elements carry connectivity. Element
                types ride as metadata; the property id and any ``NodalData``/
                ``ElementalData`` ride as data variables.

        Raises:
            FileFormatNotSupportedError: If the file declares no nodes, or no elements or
                conditions with connectivity; if a block declares fewer than two nodes per
                element (point elements); if an element row is short; or if a numeric field
                is not a number.
        """
        scan = _Scan(path)
        scan.run()
        return scan.build()

    def write(self, dataset: MeshDataset, path: str, **options: object) -> None:
        """Write a 2D mesh back to a Kratos ``.mdpa`` model part.

        Emits a ``ModelPartData``/``Properties`` preamble, one ``Begin Nodes`` row per node
        (``id x y z``, 1-based) and one ``Begin Elements <type>`` block per distinct face
        width. The element-type name is round-tripped from the single ``element_types``
        metadata entry when the mesh has exactly one, else synthesised as
        ``Element{dim}D{n}N`` from the face width and whether the mesh carries elevation.
        The per-element property id comes from a ``property_id`` variable when present, else
        ``0``; node elevation from a ``node_z`` variable, else ``0``. Coordinates are
        written at full ``float64`` precision, so a projected easting in the millions does
        not lose metres to a fixed number of decimals.

        The dataset's :class:`~pyramids.netcdf.ugrid.MeshGroup`s are written back as a
        loadable Kratos ``SubModelPart`` hierarchy: the reader's multi-kind ``<name>
        (nodes)`` / ``(faces)`` split is recombined into one ``Begin SubModelPart <name>``
        block with both node and element lists, and a dotted path (``Outer.Inner``) is
        re-nested as a child block -- so a read then write round-trips the named sets and
        every emitted name is a valid single-token Kratos identifier. Arbitrary
        ``NodalData``/``ElementalData`` are still not emitted.

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` to write.
            path: The output ``.mdpa`` path.
            **options: ``precision`` sets the coordinate format -- an int number of
                significant digits, or the default ``"repr"`` for an exact float64
                round-trip (so a projected easting in the millions keeps every metre).

        Raises:
            FileFormatNotSupportedError: If the dataset has no face connectivity (writing a
                1D network to ``.mdpa`` is not supported).
        """
        mesh = dataset.mesh
        connectivity = getattr(mesh, "face_node_connectivity", None)
        if connectivity is None or connectivity.data is None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no face connectivity; writing a "
                f"1D network to .mdpa is not supported"
            )
        faces = np.asarray(connectivity.data)
        node_x = np.asarray(mesh.node_x, dtype=np.float64)
        node_y = np.asarray(mesh.node_y, dtype=np.float64)
        node_z = _writer_column(dataset, "node_z", len(node_x))
        prop = _writer_column(dataset, "property_id", len(faces))
        dimension = 3 if node_z is not None and bool(np.any(node_z)) else 2
        single_type = self._single_element_type(dataset)
        fmt = _coordinate_formatter(options.get("precision", "repr"))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("Begin ModelPartData\nEnd ModelPartData\n\n")
            handle.write("Begin Properties 0\nEnd Properties\n\n")
            handle.write("Begin Nodes\n")
            for index in range(len(node_x)):
                z = 0.0 if node_z is None else float(node_z[index])
                handle.write(
                    f"{index + 1} {fmt(node_x[index])} {fmt(node_y[index])} {fmt(z)}\n"
                )
            handle.write("End Nodes\n")
            face_to_elem = self._write_element_blocks(
                handle, faces, prop, dimension, single_type
            )
            self._write_submodelpart_blocks(handle, dataset, face_to_elem)

    @staticmethod
    def _single_element_type(dataset: MeshDataset) -> str | None:
        """Return the sole ``element_types`` metadata entry, or ``None`` if not exactly one.

        A file read with one element type round-trips its name; a mixed-type mesh cannot,
        because the reader merged the blocks, so each width's name is synthesised instead.
        """
        types = dataset.global_attributes.get("element_types")
        if isinstance(types, (list, tuple)) and len(types) == 1:
            return str(types[0])
        return None

    @staticmethod
    def _write_element_blocks(
        handle: object,
        faces: np.ndarray,
        prop: np.ndarray | None,
        dimension: int,
        single_type: str | None,
    ) -> dict[int, int]:
        """Write one ``Begin Elements`` block per distinct real face width.

        Element ids are sequential and 1-based across all blocks; node ids are the mesh's
        0-based indices written 1-based; the property column is the ``property_id`` value
        or ``0``. The single committed element-type name is reused only when the mesh has
        exactly one width, else each block's name is synthesised from its width.

        Returns:
            dict[int, int]: Each face's 0-based index mapped to the 1-based element id it
                was written as -- the faces are emitted width-sorted, not in face order,
                so a ``face`` group needs this map to name its members' element ids.
        """
        by_width: dict[int, list[tuple[int, list[int]]]] = {}
        for face_index, row in enumerate(faces):
            vertices = [int(v) for v in row if int(v) != -1]
            by_width.setdefault(len(vertices), []).append((face_index, vertices))
        reuse = single_type is not None and len(by_width) == 1
        face_to_elem: dict[int, int] = {}
        elem_id = 1
        for width in sorted(by_width):
            name = single_type if reuse else f"Element{dimension}D{width}N"
            handle.write(f"\nBegin Elements {name}\n")
            for face_index, vertices in by_width[width]:
                pid = 0 if prop is None else int(prop[face_index])
                ids = " ".join(str(v + 1) for v in vertices)
                handle.write(f"{elem_id} {pid} {ids}\n")
                face_to_elem[face_index] = elem_id
                elem_id += 1
            handle.write("End Elements\n")
        return face_to_elem

    @staticmethod
    def _write_submodelpart_blocks(
        handle: object, dataset: MeshDataset, face_to_elem: dict[int, int]
    ) -> None:
        """Write the dataset's :class:`MeshGroup`s back as Kratos ``SubModelPart`` blocks.

        Reconstructs a loadable Kratos hierarchy, inverting the reader's two naming
        transforms: a multi-kind part the reader split into ``<name> (nodes)`` /
        ``(faces)`` groups is recombined into one ``Begin SubModelPart <name>`` block
        carrying both a ``SubModelPartNodes`` and a ``SubModelPartElements`` list, and a
        dotted path (``Outer.Inner``) is re-nested as a child ``Begin SubModelPart Inner``
        inside its parent -- so every emitted name is a single-token Kratos identifier.
        Node members are written 1-based; face members map through ``face_to_elem`` to the
        element ids the writer assigned; an ``edge`` group (no element in a 2D mesh) and a
        face member outside ``face_to_elem`` are dropped.
        """
        parts, roots = KratosDriver._reassemble_submodelparts(
            dataset.groups, face_to_elem
        )
        for path in roots:
            KratosDriver._emit_submodelpart(handle, path, parts)

    @staticmethod
    def _reassemble_submodelparts(
        groups: Mapping[str, MeshGroup], face_to_elem: dict[int, int]
    ) -> tuple[dict[str, _PartNode], list[str]]:
        """Fold the MeshGroups back into a tree of SubModelParts keyed by dotted path.

        Returns the parts keyed by full dotted path and the ordered top-level paths. Each
        group's name decodes to a part path and a member kind (:meth:`_split_group_name`);
        a dotted path registers the part as a child of its parent, creating empty ancestor
        parts as needed.
        """
        parts: dict[str, _PartNode] = {}
        roots: list[str] = []

        def ensure(path: str) -> _PartNode:
            if path in parts:
                return parts[path]
            node = parts[path] = _PartNode()
            parent, _dot, _leaf = path.rpartition(".")
            if parent:
                ensure(parent).children.append(path)
            else:
                roots.append(path)
            return node

        for name, group in groups.items():
            base, member_kind = KratosDriver._split_group_name(name, group.kind)
            if member_kind is None:
                continue
            members = np.asarray(group.members).tolist()
            part = ensure(base)
            if member_kind == "node":
                part.node_ids.extend(int(m) + 1 for m in members)
            else:
                part.element_ids.extend(
                    face_to_elem[int(m)] for m in members if int(m) in face_to_elem
                )
        return parts, roots

    @staticmethod
    def _split_group_name(name: str, kind: str) -> tuple[str, str | None]:
        """Decode a group name into its ``(part path, member kind)``.

        A ``<name> (nodes)`` / ``(faces)`` suffix (the reader's multi-kind split) names the
        member kind and is stripped from the path; otherwise a ``node`` group is nodes and
        a ``face`` group is elements. An ``edge`` group has no element in a 2D face mesh, so
        its member kind is ``None`` -- the caller skips it.
        """
        for member_kind, suffix in _GROUP_KIND_SUFFIX.items():
            if name.endswith(suffix):
                return name[: -len(suffix)], member_kind
        return name, kind if kind in ("node", "face") else None

    @staticmethod
    def _emit_submodelpart(
        handle: object, path: str, parts: dict[str, _PartNode]
    ) -> None:
        """Write the ``Begin SubModelPart`` block for ``path``, then its nested children."""
        part = parts[path]
        handle.write(f"\nBegin SubModelPart {path.rpartition('.')[2]}\n")
        KratosDriver._emit_member_list(handle, "SubModelPartNodes", part.node_ids)
        KratosDriver._emit_member_list(handle, "SubModelPartElements", part.element_ids)
        for child in part.children:
            KratosDriver._emit_submodelpart(handle, child, parts)
        handle.write("End SubModelPart\n")

    @staticmethod
    def _emit_member_list(handle: object, block: str, ids: list[int]) -> None:
        """Write a ``Begin <block> ... End <block>`` id list, or nothing when empty."""
        if not ids:
            return
        handle.write(f"Begin {block}\n")
        for member_id in ids:
            handle.write(f"{member_id}\n")
        handle.write(f"End {block}\n")


class _PartNode:
    """A SubModelPart being reassembled for writing: its members and nested children.

    ``node_ids`` / ``element_ids`` are the 1-based ids to emit; ``children`` holds the full
    dotted paths of the parts nested one level under this one.
    """

    def __init__(self) -> None:
        self.node_ids: list[int] = []
        self.element_ids: list[int] = []
        self.children: list[str] = []


class _ElementGroup:
    """One ``Begin Elements``/``Begin Conditions <type>`` block's rows.

    ``node_count`` is ``None`` when the type name carries no ``<count>N`` suffix; it is
    then filled from the width of the first row the block holds.
    """

    def __init__(
        self, element_type: str, node_count: int | None, two_dimensional: bool
    ) -> None:
        self.element_type = element_type
        self.node_count = node_count
        self.two_dimensional = two_dimensional
        self.vertices: list[list[int]] = []
        self.prop_ids: list[int] = []
        self.elem_ids: list[int] = []


class _Scan:
    """One ``.mdpa`` file, streamed once into nodes and element groups by block."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.node_ids: list[int] = []
        self.node_x: list[float] = []
        self.node_y: list[float] = []
        self.node_z: list[float] = []
        self.groups: list[_ElementGroup] = []
        self.cond_groups: list[_ElementGroup] = []
        # Data blocks: (variable_name, [(entity_id, [values...]), ...]).
        self.nodal_data: list[tuple[str, list[tuple[int, list[float]]]]] = []
        self.elemental_data: list[tuple[str, list[tuple[int, list[float]]]]] = []
        # SubModelParts, keyed by dotted path in file order -> the native member ids of
        # each kind. A nested part is keyed by its full `Parent.Child` path (Kratos's own
        # identity), so same-named parts under different parents stay distinct.
        # `_smp_stack` tracks the open parts for nesting; `_smp_target` is the id list the
        # current inner block fills.
        self.submodelparts: dict[str, dict[str, list[int]]] = {}
        self._smp_stack: list[str] = []
        self._smp_target: list[int] | None = None
        # The block currently open: `_NODES`, `_ELEMENTS`, `_CONDITIONS`, `_NODAL_DATA`,
        # `_ELEMENTAL_DATA`, or None/other (read past).
        self._block: str | None = None
        self._group: _ElementGroup | None = None
        self._data_rows: list[tuple[int, list[float]]] | None = None

    def run(self) -> None:
        """Stream the file, routing each row by the block it sits in.

        Raises:
            FileFormatNotSupportedError: On a short row or a non-numeric field.
        """
        for keyword, fields in iter_records(self.path, comment=_COMMENT):
            upper = keyword.upper()
            if upper == _BEGIN:
                self._open_block(fields)
            elif upper == _END:
                self._close_block(fields)
            elif self._block == _NODES:
                self._add_node(keyword, fields)
            elif self._block in (_ELEMENTS, _CONDITIONS) and self._group is not None:
                self._add_element(keyword, fields)
            elif self._block == _NODAL_DATA and self._data_rows is not None:
                self._add_data_row(keyword, fields, has_fixity=True)
            elif self._block == _ELEMENTAL_DATA and self._data_rows is not None:
                self._add_data_row(keyword, fields, has_fixity=False)
            elif self._smp_target is not None:
                self._add_submodelpart_id(keyword)

    def _open_block(self, fields: list[str]) -> None:
        """Begin a block, tracking ``Nodes``, ``Elements``, ``Conditions`` and SubModelParts.

        ``Elements`` build the mesh; ``Conditions`` are collected separately and used only
        as a fallback (see :meth:`build`). A ``Begin SubModelPart <name>`` opens a named
        set whose inner ``SubModelPart{Nodes,Elements,Conditions}`` blocks list member
        ids; ``Properties`` and any other block are read past.
        """
        block = fields[0].upper() if fields else ""
        self._data_rows = None
        self._smp_target = None
        if self._open_submodelpart(block, fields):
            return
        if block == _NODES:
            self._block = _NODES
            self._group = None
        elif block in (_ELEMENTS, _CONDITIONS):
            self._block = block
            element_type = fields[1] if len(fields) > 1 else ""
            self._group = self._start_group(element_type)
            target = self.groups if block == _ELEMENTS else self.cond_groups
            target.append(self._group)
        elif block in (_NODAL_DATA, _ELEMENTAL_DATA):
            # `Begin NodalData <VAR>` / `Begin ElementalData <VAR>`: collect the rows under
            # the variable name for :meth:`build` to turn into a data variable.
            self._block = block
            self._group = None
            variable = fields[1] if len(fields) > 1 else ""
            rows: list[tuple[int, list[float]]] = []
            target = self.nodal_data if block == _NODAL_DATA else self.elemental_data
            target.append((variable, rows))
            self._data_rows = rows
        else:
            # A Properties block, or an unrecognised one (e.g. SubModelPartData inside a
            # part): read past its rows until its End. The SubModelPart stack is left
            # untouched, so a part's member blocks are still collected around it.
            self._block = None
            self._group = None

    def _open_submodelpart(self, block: str, fields: list[str]) -> bool:
        """Open a SubModelPart or one of its member blocks; report whether it was one.

        A ``Begin SubModelPart <name>`` pushes the part onto the stack and registers it
        keyed by its dotted path (Kratos's own identity), so two nested parts sharing a
        leaf name -- ``Fluid.Inlet`` vs ``Thermal.Inlet`` -- stay distinct rather than
        merging. A ``Begin SubModelPart{Nodes,Elements,Conditions}`` points
        ``_smp_target`` at that part's id list of the matching kind. Any other block is
        not ours: return ``False`` so :meth:`_open_block` handles it.
        """
        if block == _SUBMODELPART:
            # The name is the rest of the line after `SubModelPart` -- joined, not just the
            # first token, so a written group name carrying a space (the multi-kind
            # ``<name> (nodes)`` / ``(faces)`` split) round-trips through a re-read.
            self._smp_stack.append(" ".join(fields[1:]))
            self.submodelparts.setdefault(
                ".".join(self._smp_stack),
                {"node": [], "element": [], "condition": []},
            )
            self._block = _SUBMODELPART
            self._group = None
            return True
        if block in _SUBMODELPART_MEMBER_KEY:
            self._block = block
            self._group = None
            self._smp_target = self._submodelpart_id_list(block)
            return True
        return False

    def _submodelpart_id_list(self, block: str) -> list[int] | None:
        """Return the open part's id list for an inner Nodes/Elements/Conditions block.

        ``None`` when no SubModelPart is open (a stray inner block), so its rows are
        ignored rather than mis-filed.
        """
        if not self._smp_stack:
            return None
        members = self.submodelparts[".".join(self._smp_stack)]
        return members[_SUBMODELPART_MEMBER_KEY[block]]

    def _add_submodelpart_id(self, keyword: str) -> None:
        """Collect one entity id inside a SubModelPart member block.

        Each row is a single native id (a node, element or condition id); the id map
        resolves it to a 0-based index only at build time, once the mesh is known.
        """
        assert self._smp_target is not None  # guarded by the caller
        self._smp_target.append(_as_int(self.path, self._block, keyword))

    def _close_block(self, fields: list[str]) -> None:
        """Close the block an ``End`` ends, keeping the SubModelPart stack consistent.

        ``End SubModelPart`` pops the innermost part, so a nested part returns to its
        parent; ``End SubModelPart{Nodes,Elements,Conditions}`` closes an inner id list
        but stays inside the part; every other ``End`` just resets the row-routing state.
        """
        ending = fields[0].upper() if fields else ""
        if ending == _SUBMODELPART:
            if self._smp_stack:
                self._smp_stack.pop()
            self._smp_target = None
            self._block = _SUBMODELPART if self._smp_stack else None
        elif ending in _SUBMODELPART_MEMBER_KEY:
            self._smp_target = None
            self._block = _SUBMODELPART if self._smp_stack else None
        else:
            self._block = None
            self._group = None
            self._data_rows = None

    def _start_group(self, element_type: str) -> _ElementGroup:
        """Build the group for an ``Elements``/``Conditions`` block from its type name.

        The node count is read from the name's trailing ``<count>N`` when present
        (``Element2D3N`` -> 3); a name without one (``VMS3D``) leaves it ``None``, to be
        filled from the first row's width in :meth:`_add_element`.
        """
        match = _NODE_COUNT_RE.search(element_type)
        node_count = int(match.group(1)) if match is not None else None
        return _ElementGroup(
            element_type,
            node_count,
            _TWO_DIMENSIONAL in element_type.upper(),
        )

    def _add_node(self, keyword: str, fields: list[str]) -> None:
        """Collect one ``<id> <x> <y> <z>`` node row inside a ``Begin Nodes`` block.

        Raises:
            FileFormatNotSupportedError: If the row is short of an id and three
                coordinates, or a field is not numeric.
        """
        tokens = [keyword, *fields]
        if len(tokens) < 4:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has a short Nodes row: expected an id and three "
                f"coordinates, found {len(tokens)} field(s)"
            )
        self.node_ids.append(_as_int(self.path, _NODES, tokens[0]))
        self.node_x.append(_as_float(self.path, _NODES, tokens[1]))
        self.node_y.append(_as_float(self.path, _NODES, tokens[2]))
        self.node_z.append(_as_float(self.path, _NODES, tokens[3]))

    def _add_element(self, keyword: str, fields: list[str]) -> None:
        """Collect one element (or condition) row, dropping the leading two ids.

        A row is ``<elem_id> <prop_id> <n1>..<nN>``; the two leading ids are dropped and
        the next ``node_count`` tokens are the connectivity. When the block's type name
        carried no ``<count>N`` the count is unknown until here -- it is taken from this
        row's width and held for the rest of the block.

        Point blocks (one node per row) are recorded, not rejected here: a file may hold
        1-node point-load conditions alongside the real elements that build the mesh, so
        whether a point block matters is decided at selection time (see :meth:`build`).

        Raises:
            FileFormatNotSupportedError: If the row is short of its node ids, or a node id
                is not an integer.
        """
        assert self._group is not None  # guarded by the caller
        tokens = [keyword, *fields]
        count = self._group.node_count
        if count is None:
            # No <count>N in the type name (VMS3D, MonolithicPFEM22D): the row width is
            # the only source. `<id> <prop> <n1>..<nN>` -> count is the rest.
            count = len(tokens) - 2
            self._group.node_count = count
        if len(tokens) < 2 + count:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has a short {self._group.element_type} row: expected an "
                f"element id, a property id and {count} node ids, found {len(tokens)}"
            )
        self._group.elem_ids.append(_as_int(self.path, self._block, tokens[0]))
        self._group.prop_ids.append(_as_int(self.path, self._block, tokens[1]))
        self._group.vertices.append(
            [_as_int(self.path, self._block, tok) for tok in tokens[2 : 2 + count]]
        )

    def _add_data_row(
        self, keyword: str, fields: list[str], *, has_fixity: bool
    ) -> None:
        """Collect one ``NodalData``/``ElementalData`` row as ``(id, [values])``.

        A ``NodalData`` row is ``<node_id> <is_fixed> <value...>`` -- the fixity flag is
        dropped; an ``ElementalData`` row is ``<elem_id> <value...>`` with no flag. Both
        may be scalar or vector, and both are sparse (only the listed entities carry a
        value). A row with no value at all is skipped.
        """
        assert self._data_rows is not None  # guarded by the caller
        tokens = [keyword, *fields]
        value_tokens = tokens[2:] if has_fixity else tokens[1:]
        if not value_tokens:
            return
        native = _as_int(self.path, self._block, tokens[0])
        values = [_as_float(self.path, self._block, tok) for tok in value_tokens]
        self._data_rows.append((native, values))

    def build(self) -> ParsedMesh:
        """Assemble the parsed mesh from the nodes and the preferred element set.

        Returns:
            ParsedMesh: The mesh, 0-based after id resolution with the ``1`` base
                recorded for a writer, and the element type recorded as metadata.

        Raises:
            FileFormatNotSupportedError: If the file declares no nodes, or no elements or
                conditions with connectivity.
            ValueError: If an element references a node id the file never defined, or two
                nodes share an id.
        """
        if not self.node_ids:
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares no Nodes, so it is not a readable Kratos mesh"
            )
        # Elements build the mesh; fall back to Conditions only when no element block
        # carries connectivity (a condition-only mesh: IGA, some shape optimisation).
        chosen, kind = self._mesh_candidates(self.groups)
        from_conditions = not chosen
        if from_conditions:
            chosen, kind = self._mesh_candidates(self.cond_groups)
        if not chosen:
            if self._has_only_point_groups():
                raise FileFormatNotSupportedError(
                    f"{self.path!r} declares only point elements (one node per element -- "
                    f"DEM particles or point loads); a point cloud is not a mesh"
                )
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares no Elements or Conditions with connectivity, so "
                f"there is nothing to build a mesh from"
            )
        node_map = native_id_map(self.node_ids)
        if kind == "edge":
            return self._build_network(chosen, node_map)
        nodal = self._nodal_variables(node_map, len(self.node_ids))
        data_variables = {**nodal, **self._elemental_variables(chosen)}
        groups = self._submodelpart_groups(node_map, chosen, from_conditions)
        return self._build_mesh2d(
            chosen, node_map, from_conditions, data_variables, groups
        )

    def _build_mesh2d(
        self,
        chosen: list[_ElementGroup],
        node_map: dict[int, int],
        from_conditions: bool,
        data_variables: dict[str, ParsedVariable],
        groups: list[MeshGroup],
    ) -> ParsedMesh:
        """Build the 2D face mesh from the chosen face groups (>= three nodes each)."""
        faces = self._resolve_faces(chosen, node_map)
        node_z = np.array(self.node_z, dtype=np.float64)
        types = sorted({group.element_type for group in chosen})
        return ParsedMesh(
            node_x=np.array(self.node_x, dtype=np.float64),
            node_y=np.array(self.node_y, dtype=np.float64),
            faces=faces,
            fill_value=-1,
            # Node ids were resolved through the id map, so the connectivity is already
            # 0-based; Kratos numbers from 1, recorded for a writer to restore.
            start_index=0,
            original_start_index=1,
            node_z=node_z if bool(np.any(node_z)) else None,
            crs=None,
            variables={**self._property_id_variable(chosen, "face"), **data_variables},
            global_attributes={
                "source": "Kratos",
                "element_types": types,
                "geometry_from": "Conditions" if from_conditions else "Elements",
            },
            groups=groups,
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    @staticmethod
    def _property_id_variable(
        chosen: list[_ElementGroup], location: str
    ) -> dict[str, ParsedVariable]:
        """Return the per-element Kratos property (material) id as an int variable.

        The second column of every element/condition row is the property id Kratos binds
        a material/region to; it is kept here as a ``location`` variable (``"face"`` for a
        2D mesh, ``"edge"`` for a 1D network) in element order.
        """
        prop_ids = np.array(
            [pid for group in chosen for pid in group.prop_ids], dtype=np.int64
        )
        return {
            "property_id": ParsedVariable(
                location=location, shape=prop_ids.shape, values=prop_ids
            )
        }

    def _nodal_variables(
        self, node_map: dict[int, int], n_node: int
    ) -> dict[str, ParsedVariable]:
        """Turn each ``Begin NodalData`` block into a node-located data variable.

        Each block is sparse -- only the listed nodes carry a value -- so the array is
        ``NaN``-filled and the listed nodes are written at their id-mapped positions. A
        one-column block is a scalar ``(n_node,)`` variable; a vector block splits into
        per-component scalars (see :func:`_data_variables`).
        """
        return _data_variables(self.nodal_data, node_map, n_node, "node")

    def _elemental_variables(
        self, chosen: list[_ElementGroup]
    ) -> dict[str, ParsedVariable]:
        """Turn each ``Begin ElementalData`` block into a face-located data variable.

        Element ids are mapped to face positions in the order the chosen groups emit their
        faces (the same order :meth:`_resolve_faces` uses), so a value lands on its
        element's face; unlisted elements keep ``NaN``.
        """
        element_index = self._element_index(chosen)
        n_face = len(element_index)
        return _data_variables(self.elemental_data, element_index, n_face, "face")

    @staticmethod
    def _element_index(chosen: list[_ElementGroup]) -> dict[int, int]:
        """Map each chosen element's native id to its 0-based face position.

        The order is the one :meth:`_resolve_faces` emits faces in, so an element id
        resolves to the face built from that element.
        """
        return {
            elem_id: face
            for face, elem_id in enumerate(
                eid for group in chosen for eid in group.elem_ids
            )
        }

    def _submodelpart_groups(
        self,
        node_map: dict[int, int],
        chosen: list[_ElementGroup],
        from_conditions: bool,
    ) -> list[MeshGroup]:
        """Turn each parsed SubModelPart into a :class:`MeshGroup` per populated kind.

        A Kratos SubModelPart is a multi-kind named set (nodes + elements + conditions),
        while a ``MeshGroup`` names entities of a single kind, so a part with members of
        more than one kind becomes one group per kind: a single-kind part keeps its bare
        name, and a multi-kind part is split into ``"<name> (nodes)"`` / ``"<name>
        (faces)"`` to keep names unique. Node ids resolve through ``node_map``; face
        membership resolves through the element-id -> face map, reading a part's element
        ids for an element-built mesh or its condition ids for a condition-built one
        (:meth:`build`'s ``from_conditions``). An id the mesh never defined is dropped,
        and a kind with no surviving member yields no group. A nested part is named by its
        dotted Kratos path (``Fluid.Inlet``), so same-named parts under different parents
        do not collide.

        Args:
            node_map: The node-id -> 0-based-index mapping.
            chosen: The element groups that built the mesh (their ids index the faces).
            from_conditions: Whether the mesh was built from conditions, so a part's
                condition ids (not its element ids) index the faces.

        Returns:
            list[MeshGroup]: One group per populated kind of each part, in file order.
        """
        element_index = self._element_index(chosen)
        face_kind = "condition" if from_conditions else "element"
        groups: list[MeshGroup] = []
        for name, members in self.submodelparts.items():
            node_members = [node_map[i] for i in members["node"] if i in node_map]
            face_members = [
                element_index[i] for i in members[face_kind] if i in element_index
            ]
            present = [
                (kind, found)
                for kind, found in (("node", node_members), ("face", face_members))
                if found
            ]
            multi = len(present) > 1
            for kind, found in present:
                groups.append(
                    MeshGroup(
                        name=name + _GROUP_KIND_SUFFIX[kind] if multi else name,
                        kind=kind,
                        members=np.array(list(dict.fromkeys(found)), dtype=np.int64),
                    )
                )
        return groups

    def _build_network(
        self, chosen: list[_ElementGroup], node_map: dict[int, int]
    ) -> ParsedMesh:
        """Build a 1D network from the chosen two-node (truss/beam/line) groups.

        A Kratos model whose connectivity is all two-node elements is a 1D line model, not
        a surface mesh; its edges go in ``network_edges`` with ``topology_dimension=1`` so
        the base driver returns a :class:`~pyramids.netcdf.ugrid.Mesh1d`. A ``Mesh1d``
        carries topology and a CRS only, so node elevation, element-type metadata and the
        ``property_id``/``NodalData`` variables are **not** attached here -- pyramids-core
        drops them from a 1D mesh (with a warning), so attaching them would be noise. Data
        on a 1D network needs the upstream ``Mesh1d`` variable support.
        """
        edges = np.array(
            [
                [_index_of(native, node_map, self.path) for native in vertices]
                for group in chosen
                for vertices in group.vertices
            ],
            dtype=np.int64,
        )
        return ParsedMesh(
            node_x=np.array(self.node_x, dtype=np.float64),
            node_y=np.array(self.node_y, dtype=np.float64),
            network_edges=edges,
            fill_value=-1,
            start_index=0,
            original_start_index=1,
            crs=None,
            topology_dimension=1,
        )

    def _mesh_candidates(
        self, groups: list[_ElementGroup]
    ) -> tuple[list[_ElementGroup], str | None]:
        """Pick the groups that build the mesh and whether they are faces or edges.

        Face groups (>= :data:`_MIN_FACE_NODES` nodes) win over edge groups: a file that
        carries any surface/volume elements builds a 2D mesh from those and leaves its
        two-node line elements (boundary edges, trusses) out. Among the faces, 2D surface
        groups win over 3D volume ones (a surface mesh is preferred to the volume it
        bounds), and a purely volumetric file maps its 3D elements verbatim. A file whose
        only connectivity is two-node elements builds a 1D network instead. 1-node point
        blocks (DEM particles, point-load conditions) qualify as neither, so they neither
        build nor shadow a real mesh.

        Returns:
            tuple[list[_ElementGroup], str | None]: the chosen groups and ``"face"`` or
                ``"edge"``; ``([], None)`` when nothing qualifies.
        """
        populated = [group for group in groups if group.vertices]
        faces = [g for g in populated if (g.node_count or 0) >= _MIN_FACE_NODES]
        if faces:
            two_dimensional = [g for g in faces if g.two_dimensional]
            return (two_dimensional or faces), "face"
        edges = [g for g in populated if (g.node_count or 0) == _MIN_NODES_PER_ELEMENT]
        if edges:
            return edges, "edge"
        return [], None

    def _has_only_point_groups(self) -> bool:
        """Whether every block that held rows was a 1-node point block.

        Distinguishes a DEM particle / point-load file (a point cloud) from one with no
        connectivity at all, so :meth:`build` can name the real reason it is not a mesh.
        """
        groups_with_rows = [
            group for group in (*self.groups, *self.cond_groups) if group.vertices
        ]
        return bool(groups_with_rows) and all(
            (group.node_count or 0) < _MIN_NODES_PER_ELEMENT
            for group in groups_with_rows
        )

    def _resolve_faces(
        self, groups: list[_ElementGroup], node_map: dict[int, int]
    ) -> np.ndarray:
        """Map each chosen element's node ids to 0-based indices, padding short rows.

        Args:
            groups: The element groups that build the mesh.
            node_map: The node-id -> 0-based-index mapping.

        Returns:
            np.ndarray: The ``(n_element, max_nodes)`` fill-padded face connectivity.

        Raises:
            ValueError: If an element references a node id the file never defined.
        """
        rows = [vertices for group in groups for vertices in group.vertices]
        width = max(len(vertices) for vertices in rows)
        faces = np.full((len(rows), width), -1, dtype=np.int64)
        for row, vertices in enumerate(rows):
            for column, native in enumerate(vertices):
                faces[row, column] = _index_of(native, node_map, self.path)
        return faces


def _coordinate_formatter(precision: object) -> Callable[[object], str]:
    """Return a coordinate formatter from a ``precision`` option.

    ``"repr"`` (the default) writes the exact ``float64`` round-trip, so a projected
    easting in the millions keeps every metre; an integer writes that many significant
    digits.
    """
    if precision == "repr":
        return lambda value: repr(float(value))
    digits = int(precision)
    return lambda value: format(float(value), f".{digits}g")


def _writer_column(dataset: MeshDataset, name: str, expected: int) -> np.ndarray | None:
    """Return a data variable's array for the writer, or ``None`` if unusable.

    Used for ``node_z`` and ``property_id`` on write: the variable must exist, carry an
    array, and hold one value per entity (``expected``); otherwise the column defaults.
    """
    if name not in dataset.variable_names:
        return None
    variable = dataset.get(name)
    data = None if variable is None else variable.data
    if data is None or len(data) != expected:
        return None
    return np.asarray(data)


# Component suffixes for a vector data block: the mesh model stores one scalar per
# entity, so a k-column NodalData/ElementalData block becomes k scalar variables.
_COMPONENT_SUFFIXES = {2: ("_X", "_Y"), 3: ("_X", "_Y", "_Z")}


def _data_variables(
    blocks: list[tuple[str, list[tuple[int, list[float]]]]],
    index_map: dict[int, int],
    count: int,
    location: str,
) -> dict[str, ParsedVariable]:
    """Build sparse scalar data variables from ``NodalData``/``ElementalData`` blocks.

    Each named block becomes one variable per value column, ``NaN``-filled over ``count``
    entities and written at the id-mapped positions. A one-column block is the scalar
    ``<name>``; a k-column (vector) block is split into scalars -- ``<name>_X/_Y/_Z`` for
    two or three columns, else ``<name>_1``..``<name>_k`` -- because the mesh model stores
    one value per entity, not an ``(n, k)`` array. Entities a block does not list keep
    ``NaN``, and an id the mesh never defined is skipped rather than guessed.

    Args:
        blocks: The collected ``(variable_name, [(entity_id, [values]), ...])`` blocks.
        index_map: Entity id -> 0-based position (``node_map`` for nodes, the element-id
            -> face-index map for elements).
        count: The number of entities a variable spans (``n_node`` or ``n_face``).
        location: The mesh location the variables live on (``"node"`` or ``"face"``).

    Returns:
        dict[str, ParsedVariable]: One entry per value column of each named block.
    """
    variables: dict[str, ParsedVariable] = {}
    for name, rows in blocks:
        if name and rows:
            variables.update(_block_columns(name, rows, index_map, count, location))
    return variables


def _block_columns(
    name: str,
    rows: list[tuple[int, list[float]]],
    index_map: dict[int, int],
    count: int,
    location: str,
) -> dict[str, ParsedVariable]:
    """Build the per-column variables for one NodalData/ElementalData block.

    The block's widest row sets the column count: one column is the scalar ``name``, more
    become ``name_X/_Y/_Z`` (or ``name_1``..``name_k``). Each column is ``NaN``-filled over
    ``count`` entities and written at the id-mapped positions; an id the mesh never defined
    is skipped.
    """
    width = max(len(values) for _id, values in rows)
    suffixes = (
        ("",)
        if width == 1
        else _COMPONENT_SUFFIXES.get(width, tuple(f"_{i + 1}" for i in range(width)))
    )
    columns = [np.full((count,), np.nan, dtype=np.float64) for _ in suffixes]
    for native, values in rows:
        index = index_map.get(native)
        if index is not None:
            for column, value in zip(columns, values):
                column[index] = value
    return {
        name + suffix: ParsedVariable(location=location, shape=(count,), values=column)
        for suffix, column in zip(suffixes, columns)
    }


def _index_of(native: int, node_map: dict[int, int], path: str) -> int:
    """Return a node id's 0-based index, or raise naming the undefined id.

    Args:
        native: The node id an element referenced.
        node_map: The node-id -> 0-based-index mapping.
        path: The source path, for the error message.

    Returns:
        int: The 0-based node index.

    Raises:
        ValueError: If the id was never defined by a ``Begin Nodes`` row.
    """
    try:
        return node_map[native]
    except KeyError:
        raise ValueError(
            f"{path!r} has an element referencing node id {native}, which no Nodes row "
            f"defines"
        ) from None


def _as_int(path: str, block: str, value: str) -> int:
    """Parse one field as an integer, naming the block and file if it is not one.

    Args:
        path: The source path, for the error message.
        block: The block being read, for the error message.
        value: The field text.

    Returns:
        int: The parsed value.

    Raises:
        FileFormatNotSupportedError: If the field is not an integer.
    """
    try:
        return int(value)
    except ValueError as error:
        raise FileFormatNotSupportedError(
            f"{path!r} has a malformed {block} field: expected an integer, found "
            f"{value!r}"
        ) from error


def _as_float(path: str, block: str, value: str) -> float:
    """Parse one field as a float, naming the block and file if it is not one.

    Args:
        path: The source path, for the error message.
        block: The block being read, for the error message.
        value: The field text.

    Returns:
        float: The parsed value.

    Raises:
        FileFormatNotSupportedError: If the field is not a number.
    """
    try:
        return float(value)
    except ValueError as error:
        raise FileFormatNotSupportedError(
            f"{path!r} has a malformed {block} field: expected a number, found "
            f"{value!r}"
        ) from error
