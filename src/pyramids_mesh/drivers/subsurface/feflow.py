"""DHI FEFLOW classic ASCII ``.fem`` mesh reader.

FEFLOW is DHI's finite-element groundwater model. Its classic ASCII ``.fem`` file is a
keyword deck: a sequence of all-caps section headers (``PROBLEM:``, ``CLASS``, ``DIMENS``,
``SCALE``, ``NODE``, ``COOR`` and many more) each followed by the section's numeric rows,
up to a trailing ``END``. This driver reads the mesh those sections describe -- the node
coordinates and the element-to-node connectivity -- and builds a ``pyramids.netcdf.ugrid``
surface mesh. The physics, boundary-condition, material and time-series sections that
follow the geometry are not interpreted.

The geometry lives in four sections:

- ``DIMENS`` -- a single row ``<n_nodes> <n_elements> <nodes_per_element> ...``. The
  third field is the element valence: ``3`` triangle, ``4`` quad or tetrahedron, ``6``
  prism, ``8`` hexahedron.
- ``SCALE`` -- six numbers, a ``(scale, offset)`` pair per axis, used to map the stored
  coordinates to real-world ones: ``real = stored * scale + offset`` for x, then y, then
  z. A 2D mesh leaves the z pair at zero.
- ``NODE`` -- ``n_elements`` rows, each ``nodes_per_element`` 1-based node ids; the
  element-to-node connectivity.
- ``COOR`` -- a single flat, comma-separated stream (wrapped ~12 values per line) of all
  node x-coordinates, then all y, then -- for a 3D mesh -- all z. Whether z is present is
  decided by the stream length: ``len(COOR) / n_nodes`` is ``2`` or ``3``.

The ``.fem`` suffix is **shared** with the Nastran bulk-data format, so ``can_open``
requires the FEFLOW signature -- the first two non-blank statements being ``PROBLEM:`` then
``CLASS`` -- and declines a Nastran deck (which opens on ``$`` comment lines and
``BEGIN BULK``). This reader builds the mesh only from the **classic ASCII** ``.fem``
layout; a FEFLOW v6/v7 deck that stores its mesh in a ``BINARY`` block is detected and
declined with an explicit message rather than mis-parsed. See ``docs/reference/feflow.md``.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import os
import re

import numpy as np
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset

from pyramids_mesh._base import BaseDriver, ParsedMesh, ParsedVariable, VolumeLayers

# Section headers. A FEFLOW deck opens each section with an all-caps keyword line and the
# section runs until the next keyword; only these four carry the geometry this reader
# builds, the rest (physics, boundary conditions, materials, time series) are ignored.
_PROBLEM = "PROBLEM"
_CLASS = "CLASS"
_DIMENS = "DIMENS"
_SCALE = "SCALE"
_NODE = "NODE"
_COOR = "COOR"

# VARNODE (plan task 3): variable-valence connectivity for a mixed-element deck (prism + hex,
# tri + quad). Its first data row is ``<n_elements> <min_valence> <max_valence>``; each element
# row is ``<element-type-code> <node id>...`` where the node-id count is that element's valence.
# DIMENS carries ``nodes_per_element = 0`` for such a deck, so connectivity comes from here.
_VARNODE = "VARNODE"

# XYZCOOR (plan task 4): per-node coordinates written one ``x, y, z`` row per node, the
# alternative to the flat ``COOR`` stream. A deck pairing VARNODE with XYZCOOR and no layering
# is an unstructured 3-D volume mesh (tetrahedra / mixed cells), which has no faithful
# representation yet (pyramids-core#1742) and is declined rather than mis-read as 2-D faces.
_XYZCOOR = "XYZCOOR"

# Parameter/data distribution sections (plan task 9). FEFLOW writes these as run-length
# ``<value> <id-list>`` rows: INIT_I_FLOW is node-located (initial hydraulic head); MAT_I_FLOW
# is element-located and nests one named material property per ``<code> <default> "<name>"``
# header (conductivities, etc.).
_INIT_FLOW = "INIT_I_FLOW"
_MAT_FLOW = "MAT_I_FLOW"

# A 3-D LAYERED deck (prism/hex): the mesh is a 2-D slice extruded through ``CLASS`` field 5
# layers. ``COOR`` holds only the slice (x, y); ``ELEV_I`` holds the per-node elevation. The
# reader builds the 2-D footprint plus a VolumeTopology of ``layers`` cells per column.
_ELEV = "ELEV_I"

# A FEFLOW v6/v7 deck may store its mesh in a BINARY block (marked by a ``BINARY`` section
# header and carrying NUL bytes) instead of the ASCII NODE/COOR sections. This reader parses
# only the ASCII layout, so a binary deck is detected and declined with a clear message.
_BINARY = "BINARY"

# 1-based node ids never take 0, so 0 is a safe pad for a short element row (a mixed
# triangle/quad deck); pyramids rewrites it to -1 during normalisation. A single-valence
# deck pads nothing.
_FILL = 0


class FeflowDriver(BaseDriver):
    """Reader for the DHI FEFLOW classic ASCII ``.fem`` finite-element mesh.

    ``read_file`` dispatches to this driver on the ``.fem`` suffix. Because that suffix is
    also Nastran's, ``can_open`` confirms the FEFLOW signature -- the first two non-blank
    statements being ``PROBLEM:`` then ``CLASS`` -- and declines a Nastran bulk-data deck.

    The mesh comes from the ``NODE`` (element-to-node connectivity, 1-based) and ``COOR``
    (the flat coordinate stream) sections, with ``DIMENS`` giving the counts and element
    valence and ``SCALE`` the per-axis ``(scale, offset)`` transform applied to the
    coordinates. A 3D deck (``COOR`` three coordinates per node) carries the elevation as
    ``node_z``.

    Documented limitations:
        - **Geometry only.** Only ``DIMENS`` / ``SCALE`` / ``NODE`` / ``COOR`` are read;
          the physics, boundary-condition, material and time-series sections are not
          interpreted -- this package reads the mesh file format, not the full model.
        - **Node ids are 1-based.** Connectivity is resolved to 0-based and the base
          recorded for a writer. A mixed-valence deck pads short rows; a single-valence
          deck (the triangular test fixture) pads nothing.
        - **CRS from ``GeoCS``.** A populated ``GeoCS=`` option value is read and normalised to
          WKT via GDAL's ``SetFromUserInput`` (it accepts an ``epsg:`` authority string, WKT,
          PROJ4, PROJ-JSON or ESRI ``.prj`` text); an empty value -- which is every public
          sample -- or one GDAL cannot interpret leaves ``crs`` as ``None``. Node coordinates
          are returned in the file's own frame: the ``SCALE`` statement's per-axis
          scale/offset is applied to recover them from the stored ``COOR`` values, as the
          FEFLOW format specifies.
        - **``.fem`` is shared with Nastran.** ``can_open`` keys on the ``PROBLEM:`` /
          ``CLASS`` signature so a Nastran deck sharing the suffix is declined rather than
          mis-parsed.
        - **Classic ASCII only.** A FEFLOW deck may store its mesh in a ``BINARY`` block
          instead of ASCII ``NODE`` / ``COOR`` sections. ``can_open`` still accepts it on
          the ASCII ``PROBLEM:`` / ``CLASS`` header (it is a FEFLOW file), but the reader
          then rejects it with an explicit ``FileFormatNotSupportedError`` rather than
          mis-reading it as a missing ``NODE`` section, since this reader parses only the
          ASCII layout.

    Example:
        Read a FEFLOW mesh by its ``.fem`` file (shown, not run as a doctest -- it needs a
        real FEFLOW file)::

            from pyramids.netcdf.ugrid import MeshDataset

            mesh = MeshDataset.read_file("model/disv_nodes.fem", driver="feflow")
            surface = mesh.mesh      # the finite-element mesh
    """

    name = "feflow"
    long_name = "DHI FEFLOW (classic ASCII)"
    suffixes = (".fem",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "write_mesh"})

    def _sniff(self, path: str) -> bool:
        """Report whether the file opens as a FEFLOW deck, never raising.

        Reads only the first two non-blank lines and accepts the file when their leading
        tokens are ``PROBLEM`` then ``CLASS`` (the ``PROBLEM:`` colon is tolerated). A
        Nastran deck opens on ``$`` comment lines and ``BEGIN BULK``, so it fails this
        check and is declined -- which is the whole point of the signature, since the two
        formats share the ``.fem`` suffix.

        Args:
            path: The file to inspect.

        Returns:
            bool: ``True`` only when the first two statements are ``PROBLEM:`` then
                ``CLASS``.
        """
        try:
            statements: list[str] = []
            with open(path, encoding="latin-1") as handle:
                for raw in handle:
                    stripped = raw.strip()
                    if stripped:
                        statements.append(stripped)
                        if len(statements) >= 2:
                            break
        except OSError:
            return False
        if len(statements) < 2:
            return False
        first = statements[0].split()[0].upper().rstrip(":")
        second = statements[1].split()[0].upper().rstrip(":")
        return first == _PROBLEM and second == _CLASS

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a ``.fem`` file into a :class:`ParsedMesh`.

        Args:
            path: The ``.fem`` file.
            lazy: Unused -- a FEFLOW mesh is read whole.

        Returns:
            ParsedMesh: The finite-element surface mesh, 1-based as written, with
                ``node_z`` when the deck is 3D.

        Raises:
            FileFormatNotSupportedError: If the path is not a file, the file is a binary
                FEFLOW ``.fem`` (its mesh in a ``BINARY`` block rather than ASCII sections),
                or the ``DIMENS`` / ``SCALE`` / ``NODE`` / ``COOR`` sections are missing,
                malformed, or disagree with the declared dimensions.
        """
        if not os.path.isfile(path):
            raise FileFormatNotSupportedError(f"{path!r} is not a FEFLOW .fem file")
        return _FeflowReader(path).build()

    def write(self, dataset: MeshDataset, path: str, **_options: object) -> None:
        """Write a 2-D surface mesh back to a classic-ASCII FEFLOW ``.fem`` deck.

        Emits the ``PROBLEM:`` / ``CLASS`` signature, a ``DIMENS`` count row, an identity
        ``SCALE``, the connectivity (``NODE`` for a single-valence mesh, ``VARNODE`` for a
        mixed-valence one), and the flat ``COOR`` stream (all-x, then all-y). Node ids are
        written 1-based and the x/y coordinates at full ``float64`` precision (via ``repr``),
        so a projected easting round-trips exactly.

        Only the 2-D footprint is written. A ``MeshDataset``'s ``Mesh2d`` carries x and y
        only, so node elevation -- including a 3-D surface's ``node_z`` the reader surfaces as
        a variable -- is **not** written; pyramids-core already warns that the mesh frame is
        written without its data. The dataset's CRS is likewise not emitted (no ``GeoCS=`` line
        is produced), so a read-then-write drops the projection the reader recovered. A 1-D
        network (no faces) or a layered/volume mesh (``volume_topology``) is declined, because
        the layered ``ELEV_I`` slice structure this package reads is not reconstructed on write.

        Args:
            dataset: The :class:`~pyramids.netcdf.ugrid.MeshDataset` to write.
            path: The output ``.fem`` path.
            **_options: Unused.

        Raises:
            FileFormatNotSupportedError: If the dataset carries a volume topology, has no
                face connectivity, or has no elements.
        """
        if getattr(dataset, "volume_topology", None) is not None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset carries a volume topology; the FEFLOW "
                f"writer emits only 2-D surface decks, not layered/3-D meshes"
            )
        mesh = dataset.mesh
        connectivity = getattr(mesh, "face_node_connectivity", None)
        if connectivity is None or connectivity.data is None:
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no face connectivity; writing a 1-D "
                f"network to a FEFLOW .fem deck is not supported"
            )
        faces = np.asarray(connectivity.data)
        node_x = np.asarray(mesh.node_x, dtype=np.float64)
        node_y = np.asarray(mesh.node_y, dtype=np.float64)
        # Drop the -1 fill padding; re-base the 0-based ids back to the file's 1-based form.
        elements = [[int(v) + 1 for v in row if int(v) != -1] for row in faces]
        if not any(elements):
            raise FileFormatNotSupportedError(
                f"cannot write {path!r}: the dataset has no element connectivity rows"
            )
        self._write_deck(path, node_x, node_y, elements)

    @staticmethod
    def _write_deck(
        path: str,
        node_x: np.ndarray,
        node_y: np.ndarray,
        elements: list[list[int]],
    ) -> None:
        """Serialise the counts, connectivity and coordinates into a classic ASCII deck.

        A single-valence mesh is written as ``NODE`` (``DIMENS`` carries the valence); a
        mixed-valence mesh as ``VARNODE`` (``DIMENS`` valence ``0``, each row prefixed with
        its node count as the element-type token). The x/y coordinates go out as the flat
        ``COOR`` stream (all-x then all-y), ten values per row.

        Args:
            path: The output ``.fem`` path.
            node_x: Node x coordinates.
            node_y: Node y coordinates.
            elements: One 1-based node-id list per element.
        """
        widths = {len(ids) for ids in elements}
        uniform = len(widths) == 1
        lines = ["PROBLEM:", "CLASS", "   2 1 0 3 0 0 8 8 0 0", "DIMENS"]
        valence = next(iter(widths)) if uniform else 0
        lines.append(f"  {len(node_x)}  {len(elements)}  {valence}")
        lines += ["SCALE", " 1 0 1 0 1 0"]
        if uniform:
            lines.append("NODE")
            lines += [" " + " ".join(str(i) for i in ids) for ids in elements]
        else:
            lines.append("VARNODE")
            lines.append(f" {len(elements)} {min(widths)} {max(widths)}")
            # Lead each row with its node count as the element-type token (the reader drops it).
            lines += [
                " " + " ".join(str(token) for token in (len(ids), *ids))
                for ids in elements
            ]
        coords = [repr(float(v)) for v in node_x] + [repr(float(v)) for v in node_y]
        lines.append("COOR")
        lines += [
            " " + ", ".join(coords[start : start + 10])
            for start in range(0, len(coords), 10)
        ]
        lines.append("END")
        with open(path, "w", encoding="ascii") as handle:
            handle.write("\n".join(lines) + "\n")


class _FeflowReader:
    """One ``.fem`` file: scan the keyword sections and assemble the mesh."""

    def __init__(self, path: str) -> None:
        self.path = path
        # The raw ``GeoCS=`` option value, captured verbatim during the section scan (the
        # section keyword logic upper-cases and splits on spaces, which would mangle a WKT or
        # PROJ4 value, so it is read off the raw line instead). ``None`` until seen.
        self._geocs: str | None = None
        # Per-element FEFLOW type code (the leading VARNODE token), captured in
        # :meth:`_parse_varnode` and surfaced as ``cell_types`` on a 3-D cell mesh. ``None``
        # until a VARNODE section is parsed.
        self._cell_types: list[int] | None = None

    def build(self) -> ParsedMesh:
        """Read the sections and build the finite-element mesh.

        Most decks build a 2-D surface (``faces`` from ``NODE``/``VARNODE``, coordinates from
        ``COOR``); a layered prism/hex deck adds a ``VolumeLayers`` payload; and a
        ``VARNODE`` + ``XYZCOOR`` unstructured deck builds a 3-D cell parse (``cells`` +
        ``node_z``) that the base path turns into a ``Mesh3d`` (#221).

        Returns:
            ParsedMesh: Nodes from ``COOR`` / ``XYZCOOR`` (``SCALE`` applied), 1-based,
                fill-padded ``faces`` (surface) or ``cells`` (3-D), and ``node_z`` for a 3-D
                deck.

        Raises:
            FileFormatNotSupportedError: If a required section is missing or malformed.
        """
        sections = self._read_sections()
        scale = self._parse_scale(sections.get(_SCALE, []))
        elements = self._parse_varnode(sections)
        if elements is not None:
            # VARNODE deck: DIMENS valence is 0; take the counts and derive the valence here.
            n_nodes, n_elements = self._dimens_counts(sections.get(_DIMENS, []))
            nodes_per_element = max((len(ids) for ids in elements), default=0)
        else:
            n_nodes, n_elements, nodes_per_element = self._parse_dimens(
                sections.get(_DIMENS, [])
            )
        layers = self._class_layers(sections)
        has_connectivity = elements is not None or bool(sections.get(_NODE))
        if self._is_layered(sections, n_nodes, n_elements, layers, has_connectivity):
            return self._build_layered(
                sections,
                n_nodes,
                n_elements,
                nodes_per_element,
                scale,
                layers,
                elements,
            )
        if elements is not None and _XYZCOOR in sections and not sections.get(_COOR):
            # VARNODE + XYZCOOR, no layering: a genuinely unstructured 3-D volume mesh
            # (tetrahedra / mixed cells). pyramids-core 0.86.0 represents these as a Mesh3d
            # (cell->node connectivity), so build one instead of declining (#221).
            return self._build_cells(sections, n_nodes, elements, scale)
        if elements is not None:
            faces = self._faces_from_lists(elements)
        else:
            faces = self._parse_nodes(
                sections.get(_NODE, []), n_elements, nodes_per_element
            )
        node_x, node_y, node_z = self._parse_coordinates(sections, n_nodes, scale)
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=_FILL,
            start_index=1,  # NODE ids are 1-based; pyramids re-bases and records the base
            original_start_index=1,
            node_z=node_z,
            crs=self._parse_crs(),
            variables=self._parse_data_variables(sections, n_nodes, n_elements),
            global_attributes={"source": "DHI FEFLOW .fem"},
            topology_dimension=2,
            mesh_name="mesh2d",
        )

    def _class_layers(self, sections: dict[str, list[str]]) -> int:
        """Read the layer count from the ``CLASS`` row (field 5); ``0`` if absent.

        A layered FEFLOW deck records its number of vertical layers ``L`` as the fifth field
        of the ``CLASS`` data row (so ``slices = L + 1``). A 2-D deck leaves it ``0``.

        Args:
            sections: The grouped keyword sections.

        Returns:
            int: The declared layer count, or ``0`` when there is none.
        """
        rows = sections.get(_CLASS, [])
        if not rows:
            return 0
        parts = rows[0].replace(",", " ").split()
        try:
            return int(parts[4])
        except (IndexError, ValueError):
            return 0

    def _is_layered(
        self,
        sections: dict[str, list[str]],
        n_nodes: int,
        n_elements: int,
        layers: int,
        has_connectivity: bool,
    ) -> bool:
        """Report whether the deck is a 3-D layered mesh this reader reconstructs.

        True only when ``CLASS`` declares layers, an ``ELEV_I`` section is present, the node
        and element counts divide by the slice and layer counts, and ``COOR`` carries just
        the 2-D slice (``2 * nodes_per_slice`` values) rather than a full 3-D stream.
        Anything else takes the flat 2-D path.

        Args:
            sections: The grouped keyword sections.
            n_nodes: Total node count from ``DIMENS``.
            n_elements: Total element count from ``DIMENS``.
            layers: The ``CLASS`` layer count.
            has_connectivity: Whether the deck carries element connectivity (``NODE`` or
                ``VARNODE``).

        Returns:
            bool: ``True`` for a reconstructable layered deck.
        """
        if layers < 1 or _ELEV not in sections or not has_connectivity:
            return False
        slices = layers + 1
        if n_nodes % slices or n_elements % layers:
            return False
        nodes_per_slice = n_nodes // slices
        coor_count = sum(
            1
            for line in sections.get(_COOR, [])
            for token in line.replace(",", " ").split()
            if token.strip()
        )
        return coor_count == 2 * nodes_per_slice

    def _build_layered(
        self,
        sections: dict[str, list[str]],
        n_nodes: int,
        n_elements: int,
        nodes_per_element: int,
        scale: np.ndarray,
        layers: int,
        elements: list[list[int]] | None,
    ) -> ParsedMesh:
        """Reconstruct a 3-D layered deck as a 2-D footprint plus vertical layering.

        The mesh is a 2-D slice (``COOR``) extruded through ``layers`` layers; node ids are
        slice-major (``slice = (id-1)//nodes_per_slice``) and the elements are layer-major
        (element ``e`` is layer ``e // n_columns`` of column ``e % n_columns``). The 2-D
        footprint is the slice mesh -- nodes are the slice coordinates, faces are each
        column's base face (its top-slice nodes, re-indexed slice-local) -- and a
        :class:`~pyramids_mesh._base.VolumeLayers` records the ``layers`` cells stacked in
        each column. A mixed deck (prism + hex, via ``VARNODE``) yields a fill-padded footprint
        (triangles beside quads). The per-node ``ELEV_I`` elevations become the volumes'
        ``layer_z`` (see :meth:`_layer_z`).

        Args:
            sections: The grouped keyword sections.
            n_nodes: Total 3-D node count from ``DIMENS``.
            n_elements: Total 3-D element count from ``DIMENS``.
            nodes_per_element: Element valence (prism 6, hex 8); the widest for a mixed deck.
            scale: The per-axis ``SCALE`` transform.
            layers: The layer count from ``CLASS``.
            elements: The ``VARNODE`` per-element node-id lists, or ``None`` for a ``NODE``
                deck (its rows are read here).

        Returns:
            ParsedMesh: The 2-D footprint carrying a ``VolumeLayers`` layering payload.
        """
        slices = layers + 1
        nodes_per_slice = n_nodes // slices
        n_columns = n_elements // layers
        # The connectivity must carry exactly the declared element rows, or the layer-major
        # footprint slice below reads past the end; raise the documented error (as the flat
        # _parse_nodes path does) rather than a bare IndexError on a truncated deck.
        row_count = len(sections.get(_NODE, [])) if elements is None else len(elements)
        if row_count != n_elements:
            source = "NODE" if elements is None else "VARNODE"
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares {n_elements} elements but its {source} section "
                f"carries {row_count} element rows"
            )
        node_x, node_y, _ = self._parse_coor(
            sections.get(_COOR, []), nodes_per_slice, scale
        )
        if elements is None:
            node_rows = sections.get(_NODE, [])
            column_ids = [
                [
                    int(token)
                    for token in node_rows[column]
                    .replace(",", " ")
                    .split()[:nodes_per_element]
                ]
                for column in range(n_columns)
            ]
        else:
            # Layer-major: the first n_columns elements are the base (layer-0) cells.
            column_ids = elements[:n_columns]
        base_faces = []
        for ids in column_ids:
            slice_index = [(identifier - 1) // nodes_per_slice for identifier in ids]
            top = min(slice_index)
            base_faces.append(
                [
                    ((identifier - 1) % nodes_per_slice) + 1
                    for identifier, sl in zip(ids, slice_index)
                    if sl == top
                ]
            )
        base_width = max((len(face) for face in base_faces), default=0)
        faces = np.full((n_columns, base_width), _FILL, dtype=np.int64)
        for column, base_face in enumerate(base_faces):
            faces[column, : len(base_face)] = base_face
        volume = VolumeLayers(
            layer_count=np.full(n_columns, layers, dtype=np.int64),
            volume_offset=np.arange(
                0, (n_columns + 1) * layers, layers, dtype=np.int64
            ),
            layer_z=self._layer_z(sections, base_faces, nodes_per_slice, layers),
        )
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            fill_value=_FILL,
            start_index=1,
            original_start_index=1,
            crs=self._parse_crs(),
            variables={},
            global_attributes={"source": "DHI FEFLOW .fem (layered)"},
            topology_dimension=2,
            mesh_name="mesh2d",
            volume=volume,
        )

    def _layer_z(
        self,
        sections: dict[str, list[str]],
        base_faces: list[list[int]],
        nodes_per_slice: int,
        layers: int,
    ) -> np.ndarray | None:
        """Per-volume vertical coordinate from ``ELEV_I``, CSR order, bottom layer first.

        Each stacked volume's ``layer_z`` is the mean elevation of its cell's nodes -- the
        column's base-face nodes on the two bounding slices (slice-major id
        ``slice * nodes_per_slice + local``). Within a column the ``layers`` values are
        ordered bottom-first (ascending elevation), which is the order
        :class:`~pyramids.netcdf.ugrid.VolumeTopology` expects and is independent of the
        file's slice orientation. Columns follow the footprint order, matching
        ``volume_offset``.

        Args:
            sections: The grouped keyword sections (must carry ``ELEV_I``; ``_is_layered``
                guarantees it on the build path).
            base_faces: Each column's base face as 1-based slice-local node ids.
            nodes_per_slice: Nodes in one slice.
            layers: Layers per column.

        Returns:
            np.ndarray | None: ``(n_volume,)`` float64 elevations, or ``None`` when the deck
                carries no ``ELEV_I``.
        """
        if _ELEV not in sections:
            return None
        elevation = self._parse_node_elevation(
            sections[_ELEV], nodes_per_slice, layers + 1
        )
        column_z: list[float] = []
        for base_face in base_faces:
            locals0 = [local - 1 for local in base_face]
            means = []
            for layer in range(layers):
                lower = layer * nodes_per_slice
                upper = (layer + 1) * nodes_per_slice
                nodes = [lower + loc for loc in locals0] + [
                    upper + loc for loc in locals0
                ]
                means.append(float(np.mean(elevation[nodes])))
            means.sort()  # bottom-first: lowest elevation of the column first
            column_z.extend(means)
        return np.asarray(column_z, dtype=np.float64)

    def _parse_node_elevation(
        self, lines: list[str], nodes_per_slice: int, slices: int
    ) -> np.ndarray:
        """Per-node elevation from a layered ``ELEV_I`` section (slice-organised).

        ``ELEV_I`` on a layered deck is organised by slice, not as one flat per-node run: a
        bare integer line selects the 1-based slice (the first slice, ``1``, is implicit), and
        a ``<z> <id-list>`` line assigns that elevation to the given **slice-local** node ids
        on the current slice. A local id ``L`` on slice ``s`` is the slice-major global node
        ``(s - 1) * nodes_per_slice + L``.

        Args:
            lines: The data rows of the ``ELEV_I`` section.
            nodes_per_slice: Nodes in one slice.
            slices: Slice count (``layers + 1``).

        Returns:
            np.ndarray: ``(nodes_per_slice * slices,)`` float64 elevations.
        """
        elevation = np.full(nodes_per_slice * slices, np.nan, dtype=np.float64)
        current_slice = 1
        for line in lines:
            tokens = line.replace(",", " ").split()
            if len(tokens) == 1 and not self._is_value_token(tokens[0]):
                current_slice = int(tokens[0])
                continue
            value = float(tokens[0])
            base = (current_slice - 1) * nodes_per_slice
            for local in self._parse_id_list(tokens[1:]):
                elevation[base + (local - 1)] = value
        return elevation

    def _read_sections(self) -> dict[str, list[str]]:
        """Group the data lines by the keyword section they sit in.

        The file is read once, as text, in a single streaming pass that also declines a
        binary FEFLOW ``.fem`` -- one whose mesh lives in a binary block rather than ASCII
        ``NODE`` / ``COOR`` sections -- with an explicit message instead of mis-reading it
        as a missing ``NODE`` section. Two tells trip it, both inside that one pass: a line
        carrying a NUL byte, and a ``BINARY`` section header (a real binary deck usually has
        both, and whichever its stream reaches first is reported). Otherwise a line whose
        first character is a letter or underscore opens a section (its first token,
        upper-cased and with a trailing colon stripped, is the key); any other non-blank
        line is a data row of the current section. The first occurrence of each keyword
        wins, so a header seen twice extends the same section. The read is universal-newline,
        so a stray control byte inside a data row does not split the row.

        Returns:
            dict[str, list[str]]: The data rows of each section, keyed by upper-case name.

        Raises:
            FileFormatNotSupportedError: If the file cannot be read, or it is a binary
                FEFLOW ``.fem`` (NUL bytes, or a ``BINARY`` section) rather than the classic
                ASCII format.
        """
        sections: dict[str, list[str]] = {}
        current: str | None = None
        try:
            with open(self.path, encoding="latin-1") as text_stream:
                for raw in text_stream:
                    if "\x00" in raw:
                        raise FileFormatNotSupportedError(
                            f"{self.path!r} contains NUL bytes, so it is a binary "
                            f"FEFLOW .fem rather than the classic ASCII NODE/COOR "
                            f"format this reader parses; only the classic ASCII .fem "
                            f"format is supported"
                        )
                    line = raw.strip()
                    if not line:
                        continue
                    if line[:6].lower() == "geocs=":
                        # Capture the CRS value verbatim (case and spaces preserved).
                        self._geocs = line[6:].strip() or None
                    current = self._classify_line(line, current, sections)
        except OSError as error:
            raise FileFormatNotSupportedError(
                f"{self.path!r} could not be read as a FEFLOW .fem file: {error}"
            ) from error
        return sections

    def _classify_line(
        self, line: str, current: str | None, sections: dict[str, list[str]]
    ) -> str | None:
        """Route one non-blank line into ``sections`` and return the active section.

        A line whose first character is a letter or underscore opens a section (its first
        token, upper-cased, colon stripped) and becomes the active one; any other line is a
        data row appended to the active section. A ``BINARY`` header is declined, since this
        reader parses only the classic ASCII layout.

        Args:
            line: The stripped, non-empty line.
            current: The section active before this line.
            sections: The section map being built (mutated in place).

        Returns:
            str | None: The section active after this line.

        Raises:
            FileFormatNotSupportedError: If the line opens a ``BINARY`` section.
        """
        if line[0].isalpha() or line[0] == "_":
            current = line.split()[0].upper().rstrip(":")
            if current == _BINARY:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} declares a BINARY section, so it is a binary FEFLOW "
                    f".fem whose mesh is stored in a binary block, not the ASCII NODE/COOR "
                    f"sections this reader parses; only the classic ASCII .fem format is "
                    f"supported"
                )
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
        return current

    def _parse_crs(self) -> str | None:
        """Return the deck's CRS as WKT, or ``None`` when absent or unparseable.

        The ``GeoCS=`` option value (captured in :meth:`_read_sections`) is, per DHI's ``ifm``
        API, one of several interchangeable encodings -- an authority string (``epsg:4326``),
        WKT, a PROJ4 string, PROJ-JSON, or ESRI ``.prj`` text. GDAL's
        ``SpatialReference.SetFromUserInput`` accepts all of them, so the raw value is handed
        to it and re-exported as WKT (the form :func:`~pyramids_mesh._base._crs_wkt_from`
        passes straight through). An empty value, or one GDAL cannot interpret, yields ``None``
        rather than a wrong projection.

        ``osgeo`` is the copy pyramids vendors (already on ``sys.path`` from ``import
        pyramids``); the import is kept inside the method so this package never grows a
        top-level GDAL import.

        Returns:
            str | None: The CRS as a WKT string, or ``None`` when there is no usable ``GeoCS``.
        """
        if not self._geocs:
            return None
        from osgeo import osr

        srs = osr.SpatialReference()
        try:
            # GDAL signals a bad CRS by raising (caught below) on this build; the non-zero
            # return path guards GDAL builds that report failure by code instead.
            if srs.SetFromUserInput(self._geocs) != 0:  # pragma: no cover
                return None
        except (RuntimeError, ValueError):
            return None
        return srs.ExportToWkt() or None

    def _dimens_counts(self, lines: list[str]) -> tuple[int, int]:
        """Read ``(n_nodes, n_elements)`` from the ``DIMENS`` row, ignoring the valence.

        This is the part a ``VARNODE`` deck still carries (its valence field is ``0``); the
        ``NODE`` path layers the valence check on top via :meth:`_parse_dimens`.

        Args:
            lines: The data rows of the ``DIMENS`` section.

        Returns:
            tuple[int, int]: The node count and element count.

        Raises:
            FileFormatNotSupportedError: If the section is missing, the first two fields are
                not integers, or either count is not positive.
        """
        if not lines:
            raise FileFormatNotSupportedError(f"{self.path!r} has no DIMENS section")
        parts = lines[0].replace(",", " ").split()
        try:
            n_nodes = int(parts[0])
            n_elements = int(parts[1])
        except (IndexError, ValueError) as error:
            raise FileFormatNotSupportedError(
                f"{self.path!r} DIMENS row {lines[0]!r} is not "
                f"'<n_nodes> <n_elements> ...': {error}"
            ) from error
        if n_nodes <= 0 or n_elements <= 0:
            raise FileFormatNotSupportedError(
                f"{self.path!r} DIMENS declares n_nodes {n_nodes}, n_elements "
                f"{n_elements}; both must be positive"
            )
        return n_nodes, n_elements

    def _parse_dimens(self, lines: list[str]) -> tuple[int, int, int]:
        """Read the ``DIMENS`` row into ``(n_nodes, n_elements, nodes_per_element)``.

        Args:
            lines: The data rows of the ``DIMENS`` section.

        Returns:
            tuple[int, int, int]: The node count, element count and element valence.

        Raises:
            FileFormatNotSupportedError: If the section is missing or its first row has
                fewer than three integers, or the valence is below three (a ``VARNODE`` deck,
                whose valence is ``0``, never reaches here).
        """
        n_nodes, n_elements = self._dimens_counts(lines)
        parts = lines[0].replace(",", " ").split()
        try:
            nodes_per_element = int(parts[2])
        except (IndexError, ValueError) as error:
            raise FileFormatNotSupportedError(
                f"{self.path!r} DIMENS row {lines[0]!r} is not "
                f"'<n_nodes> <n_elements> <nodes_per_element> ...': {error}"
            ) from error
        if nodes_per_element < 3:
            raise FileFormatNotSupportedError(
                f"{self.path!r} DIMENS declares nodes_per_element {nodes_per_element}; "
                f"an element needs at least three nodes"
            )
        return n_nodes, n_elements, nodes_per_element

    def _parse_varnode(self, sections: dict[str, list[str]]) -> list[list[int]] | None:
        """Parse a ``VARNODE`` section into one 1-based node-id list per element.

        The first data row is ``<n_elements> <min_valence> <max_valence>``; each of the
        following ``n_elements`` rows is ``<element-type-code> <node id>...`` -- the leading
        token names the FEFLOW element type and the rest are the element's 1-based node ids
        (a prism has six, a hexahedron eight, so rows vary in length). Returns ``None`` when
        the deck has no ``VARNODE`` section (it uses the fixed-valence ``NODE`` layout).

        Args:
            sections: The grouped keyword sections.

        Returns:
            list[list[int]] | None: One node-id list per element, or ``None`` when absent.

        Raises:
            FileFormatNotSupportedError: If the header count is not an integer, the section
                holds fewer element rows than it declares, or an element row is non-numeric.
        """
        rows = sections.get(_VARNODE)
        if not rows:
            return None
        header = rows[0].replace(",", " ").split()
        try:
            declared = int(header[0])
        except (IndexError, ValueError) as error:
            raise FileFormatNotSupportedError(
                f"{self.path!r} VARNODE header {rows[0]!r} is not "
                f"'<n_elements> <min_valence> <max_valence>': {error}"
            ) from error
        element_rows = rows[1 : 1 + declared]
        if len(element_rows) < declared:
            raise FileFormatNotSupportedError(
                f"{self.path!r} VARNODE declares {declared} elements but carries "
                f"{len(element_rows)} element rows"
            )
        elements = []
        types = []
        for row in element_rows:
            try:
                tokens = [int(token) for token in row.replace(",", " ").split()]
            except ValueError as error:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} VARNODE row {row!r} is non-numeric: {error}"
                ) from error
            types.append(tokens[0])  # the leading token is the FEFLOW element-type code
            elements.append(tokens[1:])
        self._cell_types = types
        return elements

    def _faces_from_lists(self, elements: list[list[int]]) -> np.ndarray:
        """Pack ragged per-element node-id lists into a fill-padded face table.

        Each list stays 1-based (pyramids re-bases); a list shorter than the widest element
        is padded with :data:`_FILL`, so a mixed triangle/quad (or prism/hex) deck comes back
        rectangular.

        Args:
            elements: One 1-based node-id list per element.

        Returns:
            np.ndarray: The ``(n_elements, max_width)`` int64 connectivity table.
        """
        width = max((len(ids) for ids in elements), default=0)
        faces = np.full((len(elements), width), _FILL, dtype=np.int64)
        for row, ids in enumerate(elements):
            faces[row, : len(ids)] = ids
        return faces

    def _build_cells(
        self,
        sections: dict[str, list[str]],
        n_nodes: int,
        elements: list[list[int]],
        scale: np.ndarray,
    ) -> ParsedMesh:
        """Build an unstructured 3-D cell mesh from ``VARNODE`` + ``XYZCOOR`` (#221).

        A deck whose connectivity is ``VARNODE`` and whose coordinates are per-node
        ``XYZCOOR``, with no layering, is a genuinely 3-D volume mesh (tetrahedra / mixed
        cells). The per-cell node lists (already parsed from ``VARNODE``) become a fill-padded
        ragged cell->node connectivity, ``XYZCOOR`` gives the node ``x``/``y``/``z``, and each
        cell's leading ``VARNODE`` element-type code becomes its ``cell_types`` tag; the base
        path turns this into a :class:`~pyramids.netcdf.ugrid.Mesh3d`.

        Args:
            sections: The grouped keyword sections.
            n_nodes: Total node count from ``DIMENS`` (cross-checks the ``XYZCOOR`` rows).
            elements: One 1-based node-id list per cell, from :meth:`_parse_varnode`.
            scale: The per-axis ``SCALE`` transform.

        Returns:
            ParsedMesh: Nodes with ``node_z`` and a ``cells`` connectivity (``topology_dimension``
                ``3``), which the base path builds into a ``Mesh3d``.
        """
        node_x, node_y, node_z = self._parse_xyzcoor(sections[_XYZCOOR], n_nodes, scale)
        cell_types = None if self._cell_types is None else np.asarray(self._cell_types)
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            node_z=node_z,
            cells=self._faces_from_lists(elements),
            cell_types=cell_types,
            fill_value=_FILL,
            start_index=1,
            original_start_index=1,
            crs=self._parse_crs(),
            global_attributes={"source": "DHI FEFLOW .fem (3-D cells)"},
            topology_dimension=3,
            mesh_name="mesh3d",
        )

    def _parse_scale(self, lines: list[str]) -> np.ndarray:
        """Read the ``SCALE`` row into six ``(scale, offset)`` numbers per axis.

        A missing or short ``SCALE`` is treated as identity -- scale ``1``, offset ``0`` --
        for the axes it does not cover, so a deck that omits it reads its coordinates
        verbatim.

        Args:
            lines: The data rows of the ``SCALE`` section.

        Returns:
            np.ndarray: ``[sx, ox, sy, oy, sz, oz]`` as float64, padded with the identity
                transform where the file is short.
        """
        scale = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        if not lines:
            return scale
        values = [
            float(token)
            for token in lines[0].replace(",", " ").split()
            if token.strip()
        ]
        for index, value in enumerate(values[:6]):
            scale[index] = value
        return scale

    def _parse_nodes(
        self, lines: list[str], n_elements: int, nodes_per_element: int
    ) -> np.ndarray:
        """Read the ``NODE`` section into a 1-based, fill-padded face table.

        Each row is ``nodes_per_element`` 1-based node ids. Rows are kept 1-based (pyramids
        re-bases and rewinds them); a row shorter than the widest is padded with
        :data:`_FILL`, so a mixed triangle/quad deck comes back rectangular.

        Args:
            lines: The data rows of the ``NODE`` section.
            n_elements: ``n_elements`` from ``DIMENS``, used to cross-check the row count.
            nodes_per_element: The element valence from ``DIMENS``; at most this many ids
                are read per row.

        Returns:
            np.ndarray: The ``(n_elements, max_width)`` int64 connectivity table.

        Raises:
            FileFormatNotSupportedError: If the section is empty, the row count disagrees
                with ``n_elements``, or a row is non-numeric or carries no ids.
        """
        if not lines:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has no NODE section entries"
            )
        if len(lines) != n_elements:
            raise FileFormatNotSupportedError(
                f"{self.path!r} declares {n_elements} elements but the NODE section has "
                f"{len(lines)} rows"
            )
        rows: list[list[int]] = []
        for line in lines:
            try:
                ids = [
                    int(token)
                    for token in line.replace(",", " ").split()[:nodes_per_element]
                ]
            except ValueError as error:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} NODE row {line!r} is non-numeric: {error}"
                ) from error
            if not ids:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} NODE row {line!r} carries no node ids"
                )
            rows.append(ids)
        width = max(len(ids) for ids in rows)
        faces = np.full((n_elements, width), _FILL, dtype=np.int64)
        for index, ids in enumerate(rows):
            faces[index, : len(ids)] = ids
        return faces

    def _parse_coor(
        self, lines: list[str], n_nodes: int, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Read the flat ``COOR`` stream into scaled node coordinates.

        ``COOR`` is one comma-separated stream of every node's x, then every node's y, then
        -- for a 3D mesh -- every node's z, wrapped across lines. The number of coordinates
        per node is inferred from the stream length (``len / n_nodes``), and the ``SCALE``
        transform ``real = stored * scale + offset`` is applied per axis.

        Args:
            lines: The data rows of the ``COOR`` section.
            n_nodes: ``n_nodes`` from ``DIMENS``, used to split and cross-check the stream.
            scale: The six ``(scale, offset)`` numbers from :meth:`_parse_scale`.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray | None]: ``node_x``, ``node_y`` and
                ``node_z`` (``None`` for a 2D mesh), all float64 with ``SCALE`` applied.

        Raises:
            FileFormatNotSupportedError: If the section is empty, non-numeric, or its
                length is not a 2D or 3D multiple of ``n_nodes``.
        """
        if not lines:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has no COOR section entries"
            )
        try:
            stream = np.array(
                [
                    float(token)
                    for line in lines
                    for token in line.replace(",", " ").split()
                    if token.strip()
                ],
                dtype=np.float64,
            )
        except ValueError as error:
            raise FileFormatNotSupportedError(
                f"{self.path!r} COOR stream is non-numeric: {error}"
            ) from error
        if n_nodes == 0 or stream.size % n_nodes != 0:
            raise FileFormatNotSupportedError(
                f"{self.path!r} COOR carries {stream.size} values, not a whole multiple "
                f"of the {n_nodes} declared nodes"
            )
        n_dims = stream.size // n_nodes
        if n_dims not in (2, 3):
            raise FileFormatNotSupportedError(
                f"{self.path!r} COOR implies {n_dims} coordinates per node; only 2D and "
                f"3D meshes are read"
            )
        node_x = stream[0:n_nodes] * scale[0] + scale[1]
        node_y = stream[n_nodes : 2 * n_nodes] * scale[2] + scale[3]
        node_z = None
        if n_dims == 3:
            node_z = stream[2 * n_nodes : 3 * n_nodes] * scale[4] + scale[5]
        return node_x, node_y, node_z

    def _parse_coordinates(
        self, sections: dict[str, list[str]], n_nodes: int, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Read node coordinates from ``COOR`` (flat stream) or ``XYZCOOR`` (per-node rows).

        A deck uses one or the other. ``COOR`` is preferred when present; otherwise the
        per-node ``XYZCOOR`` rows are read. When neither is present the ``COOR`` reader runs
        on the empty section so the classic "no COOR section" error is reported.

        Args:
            sections: The grouped keyword sections.
            n_nodes: ``n_nodes`` from ``DIMENS``.
            scale: The six ``(scale, offset)`` numbers from :meth:`_parse_scale`.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray | None]: ``node_x``, ``node_y`` and
                ``node_z`` (``None`` for a 2-D ``COOR`` mesh), float64 with ``SCALE`` applied.
        """
        if not sections.get(_COOR) and sections.get(_XYZCOOR):
            return self._parse_xyzcoor(sections[_XYZCOOR], n_nodes, scale)
        return self._parse_coor(sections.get(_COOR, []), n_nodes, scale)

    def _parse_xyzcoor(
        self, lines: list[str], n_nodes: int, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read the per-node ``XYZCOOR`` rows into scaled 3-D node coordinates.

        Unlike the flat ``COOR`` stream, ``XYZCOOR`` writes one ``x, y, z`` row per node. The
        ``SCALE`` transform ``real = stored * scale + offset`` is applied per axis, and a
        ``z`` is always returned (``XYZCOOR`` is a 3-D coordinate section).

        Args:
            lines: The data rows of the ``XYZCOOR`` section.
            n_nodes: ``n_nodes`` from ``DIMENS``, used to cross-check the row count.
            scale: The six ``(scale, offset)`` numbers from :meth:`_parse_scale`.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: ``node_x``, ``node_y`` and ``node_z``,
                float64 with ``SCALE`` applied.

        Raises:
            FileFormatNotSupportedError: If the section is empty, a row is non-numeric or has
                fewer than three coordinates, or the row count disagrees with ``n_nodes``.
        """
        if not lines:
            raise FileFormatNotSupportedError(
                f"{self.path!r} has no XYZCOOR section entries"
            )
        rows = []
        for line in lines:
            try:
                values = [
                    float(token)
                    for token in line.replace(",", " ").split()
                    if token.strip()
                ]
            except ValueError as error:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} XYZCOOR row {line!r} is non-numeric: {error}"
                ) from error
            if len(values) < 3:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} XYZCOOR row {line!r} carries fewer than three coordinates"
                )
            rows.append(values[:3])
        if len(rows) != n_nodes:
            raise FileFormatNotSupportedError(
                f"{self.path!r} XYZCOOR carries {len(rows)} rows, not the {n_nodes} "
                f"declared nodes"
            )
        coords = np.array(rows, dtype=np.float64)
        node_x = coords[:, 0] * scale[0] + scale[1]
        node_y = coords[:, 1] * scale[2] + scale[3]
        node_z = coords[:, 2] * scale[4] + scale[5]
        return node_x, node_y, node_z

    def _parse_data_variables(
        self, sections: dict[str, list[str]], n_nodes: int, n_elements: int
    ) -> dict[str, ParsedVariable]:
        """Surface FEFLOW parameter/data distributions as mesh variables.

        Reads the run-length data sections into :class:`ParsedVariable` objects keyed by a
        readable name: ``INIT_I_FLOW`` becomes a node-located ``initial_head``, and each
        named property inside ``MAT_I_FLOW`` becomes a face-located (element) variable. A
        deck without those sections yields no variable.

        Args:
            sections: The grouped keyword sections.
            n_nodes: The node count -- the length of a node-located distribution.
            n_elements: The element count -- the length of an element-located distribution.

        Returns:
            dict[str, ParsedVariable]: Data variables, empty when the deck carries none.
        """
        variables: dict[str, ParsedVariable] = {}
        init = sections.get(_INIT_FLOW)
        if init:
            variables["initial_head"] = ParsedVariable(
                location="node",
                shape=(n_nodes,),
                values=self._parse_runlength(init, n_nodes),
                attributes={"long_name": "FEFLOW initial hydraulic head (INIT_I_FLOW)"},
            )
        material = sections.get(_MAT_FLOW)
        if material:
            for name, values in self._parse_material(material, n_elements).items():
                variables[self._sanitize_name(name)] = ParsedVariable(
                    location="face",
                    shape=(n_elements,),
                    values=values,
                    attributes={
                        "long_name": f"FEFLOW material property (MAT_I_FLOW): {name}"
                    },
                )
        return variables

    def _parse_material(
        self, lines: list[str], n_elements: int
    ) -> dict[str, np.ndarray]:
        """Read ``MAT_I_FLOW`` into one element array per named material property.

        The section nests properties: a header row ``<code> <default> "<name>"`` opens a
        property (its array starts filled with the default), then run-length
        ``<value> <id-list>`` rows (with wrapped continuation id rows) assign values to
        elements until the next header. Unassigned elements keep the default.

        Args:
            lines: The data rows of the ``MAT_I_FLOW`` section.
            n_elements: The element count the ids index into.

        Returns:
            dict[str, np.ndarray]: Each property name mapped to its ``(n_elements,)`` array.
        """
        properties: dict[str, np.ndarray] = {}
        current_name: str | None = None
        current_value: float | None = None
        for line in lines:
            if '"' in line:
                before = line[: line.index('"')].split()
                current_name = line.split('"')[1]
                default = (
                    float(before[1])
                    if len(before) >= 2 and self._is_value_token(before[1])
                    else np.nan
                )
                properties[current_name] = np.full(
                    n_elements, default, dtype=np.float64
                )
                current_value = None
                continue
            if current_name is None:
                continue
            tokens = line.replace("\t", " ").split()
            if not tokens:  # pragma: no cover - a stored section row is never blank
                continue
            if self._is_value_token(tokens[0]):
                current_value = float(tokens[0])
                id_tokens = tokens[1:]
            else:
                id_tokens = tokens
            if current_value is None:
                continue
            for identifier in self._parse_id_list(id_tokens):
                if 1 <= identifier <= n_elements:
                    properties[current_name][identifier - 1] = current_value
        return properties

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Turn a FEFLOW property name into a safe, lower-case variable key.

        ``"Conductivity [max]"`` -> ``conductivity_max``: non-alphanumeric runs collapse to
        a single underscore and the edges are trimmed, so the key is a valid identifier
        while the original name is kept in the variable's ``long_name`` attribute.

        Args:
            name: The raw property name from the file.

        Returns:
            str: The sanitised, lower-case key.
        """
        key = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
        return key or "property"

    def _parse_runlength(self, lines: list[str], length: int) -> np.ndarray:
        """Expand a run-length ``<value> <id-list>`` section into a dense array.

        Each row either opens a new assignment -- a leading float value followed by the ids
        it applies to -- or continues the current value's id-list (a row of ids only, as
        FEFLOW wraps long lists across lines). Ids are 1-based; unassigned entries stay
        ``NaN``.

        Args:
            lines: The data rows of the section.
            length: The count the ids index into (``n_nodes`` for a node section).

        Returns:
            np.ndarray: ``(length,)`` float64, ``NaN`` where no value was assigned.
        """
        values = np.full(length, np.nan, dtype=np.float64)
        current: float | None = None
        for line in lines:
            tokens = line.replace("\t", " ").split()
            if not tokens:  # pragma: no cover - a stored section row is never blank
                continue
            if self._is_value_token(tokens[0]):
                current = float(tokens[0])
                id_tokens = tokens[1:]
            else:
                id_tokens = tokens
            if current is None:
                continue
            for identifier in self._parse_id_list(id_tokens):
                if 1 <= identifier <= length:
                    values[identifier - 1] = current
        return values

    @staticmethod
    def _is_value_token(token: str) -> bool:
        """Report whether a token is a float *value* rather than an integer id or range.

        FEFLOW writes distribution values in decimal/scientific form (``8.64e-04``,
        ``1.0``), while ids and ranges are plain integers (``102``, ``6-9``). A decimal
        point or exponent is what tells them apart.

        Args:
            token: A whitespace-delimited token from a data row.

        Returns:
            bool: ``True`` if the token is a value literal.
        """
        return any(character in token for character in ".eE")

    @staticmethod
    def _parse_id_list(tokens: list[str]) -> list[int]:
        """Expand a FEFLOW id-list into explicit 1-based ids.

        The grammar mixes glued ranges (``6-9``), split ranges (``6-`` then ``9``) and bare
        singles (``102``). A token ending in ``-`` opens a range the next token closes.

        Args:
            tokens: The id tokens of one or more rows, in order.

        Returns:
            list[int]: The expanded 1-based ids, in the order written.
        """
        ids: list[int] = []
        pending_start: int | None = None
        for token in tokens:
            if pending_start is not None:
                ids.extend(range(pending_start, int(token) + 1))
                pending_start = None
            elif token.endswith("-"):
                pending_start = int(token[:-1])
            elif "-" in token:
                start, end = token.split("-", 1)
                ids.extend(range(int(start), int(end) + 1))
            else:
                ids.append(int(token))
        return ids
