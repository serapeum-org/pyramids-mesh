"""Driver scaffolding: the template-method base class and the parsed-mesh intermediate.

Holds ``BaseDriver``, whose ``read`` is a template method running ``_parse`` ->
``validate_and_normalise`` -> construct, so a format driver implements ``_parse`` and
nothing structural. Also holds ``ParsedMesh`` / ``ParsedVariable``, this package's
internal intermediate between a file and ``pyramids.netcdf.ugrid`` types.

``ParsedMesh`` is deliberately richer than pyramids' ``construct.MeshArrays`` tuple,
which cannot carry edge connectivity, per-variable time, per-variable nodata or units,
a WKT CRS (Selafin and DFSU have no EPSG), a 1D network, or node elevation.

See ``planning/design.md`` sections 3, 6, 17 and 19. Implemented by task S2.
"""

from __future__ import annotations

import inspect
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pyramids.netcdf.ugrid import (
    MESH_DRIVER_API_VERSION,
    BoundaryNodeString,
    Connectivity,
    Mesh1d,
    Mesh1d2d,
    Mesh2d,
    Mesh3d,
    MeshDataset,
    MeshGroup,
    MeshTopologyInfo,
    MeshVariable,
    Network,
    VolumeTopology,
)

from pyramids_mesh._validate import validate_and_normalise

# The axis-name a one-dimensional variable carries per location, used only to label
# the dataset's dimensions; the element count itself lives in ``shape``.
_LOCATION_DIMENSION = {"node": "n_node", "face": "n_face", "edge": "n_edge"}

# The axis-name a layered variable carries for its vertical axis. pyramids identifies the
# layer axis positionally -- element last, time wherever `dimensions` names it, layer the
# remaining middle axis -- so the only requirement on this name is that it is NOT
# time-like: `time_axis_index` matches `time`/`t`/`time*`/`*_time`/`*_time_*` by name, and
# a layer dimension caught by that would be mistaken for the time axis.
_LAYER_DIMENSION = "n_layer"


def _dimensions_for(parsed_var: ParsedVariable) -> tuple[str, ...]:
    """Return the dimension names a variable's shape corresponds to.

    Shared with the active-mask sibling, which describes the same elements over the same
    time axis and so must be labelled the same way.

    The order is ``(time?, layer?, element)``, which is the layout pyramids reads: the
    element axis last, the time axis wherever it is named, and the layer axis the one
    left between them. A layered variable **must** be labelled here -- an unlabelled
    two-axis array falls back to "the leading axis of a >1-D array is time", so its layer
    axis would be read as a time axis instead.

    Args:
        parsed_var: The parsed variable.

    Returns:
        tuple[str, ...]: The dimension names, in array-axis order.
    """
    # `check_shapes` has already rejected any other location, so this cannot miss.
    dimension = _LOCATION_DIMENSION[parsed_var.location]
    names = [dimension]
    if parsed_var.layer_values is not None:
        names.insert(0, _LAYER_DIMENSION)
    if parsed_var.time_values is not None:
        names.insert(0, "time")
    return tuple(names)


def _as_float_array(values: np.ndarray | None) -> np.ndarray | None:
    """Return ``values`` as a float64 array, or ``None``.

    Face and edge centres go through this for the same reason node coordinates do: a
    driver may hand over a plain list, and pyramids' coordinate arrays are float64.

    Args:
        values: A coordinate array, a sequence, or ``None``.

    Returns:
        np.ndarray | None: The float64 array, or ``None`` when nothing was given.
    """
    if values is None:
        return None
    return np.asarray(values, dtype=np.float64)


def _recorded_start_index(parsed: ParsedMesh) -> int:
    """Return the connectivity base to record on ``Connectivity`` for a writer to emit.

    Args:
        parsed: The validated mesh.

    Returns:
        int: ``original_start_index`` when it is set -- which it always is after
            ``validate_and_normalise``, since normalisation resolves it -- else
            ``start_index``, for a mesh handed over unvalidated.
    """
    if parsed.original_start_index is None:
        return parsed.start_index
    return parsed.original_start_index


def _crs_wkt_from(crs: Any) -> str | None:
    """Return a WKT string for a parsed CRS (an int EPSG or a WKT string), else ``None``.

    A :class:`~pyramids.netcdf.ugrid.MeshDataset` reads its EPSG back from ``crs_wkt``, not
    from the wrapped mesh's own CRS, so a driver that reports an integer EPSG -- as the
    Deltares reader does -- must have it widened to WKT or the dataset loses the projection.
    A WKT string passes through unchanged; an unknown or unconvertible code yields ``None``
    rather than a bogus projection.

    Args:
        crs: The parsed CRS: an integer EPSG code, a WKT string, or ``None``.

    Returns:
        str | None: The CRS as WKT, or ``None`` when there is none or it cannot be resolved.
    """
    if crs is None:
        return None
    if isinstance(crs, str):
        return crs
    # osgeo is vendored by pyramids (already imported above); the import is kept out of
    # module scope so this package never grows a top-level GDAL import.
    from osgeo import osr

    srs = osr.SpatialReference()
    try:
        if srs.ImportFromEPSG(int(crs)) != 0:
            return None
    except (RuntimeError, ValueError, TypeError):
        return None
    return srs.ExportToWkt()


@dataclass
class ParsedVariable:
    """One data variable as a driver's ``_parse`` produced it, before construction.

    Either ``values`` (eager) or ``loader`` (lazy) carries the array; ``shape`` is
    always set from the file header so the lazy path never forces a read to learn it.

    Attributes:
        location: Mesh location the variable lives on -- ``"node"``, ``"face"`` or
            ``"edge"``.
        shape: The variable's array shape, correct before any lazy load.
        values: The eager array, or ``None`` when the variable is lazy.
        loader: A zero-argument callable returning the array, or ``None`` when eager.
            It must close over a path, never an open file handle (see design section 7).
        units: The variable's units, if the file declares them.
        standard_name: A CF standard name, if known.
        nodata: The fill/no-data value, if the file declares one.
        time_values: The time coordinate, when the variable varies in time.
        layer_values: The vertical coordinate, when the variable is layered -- a
            uniformly layered 3D file such as a TELEMAC 3D Selafin (issue #153). Setting
            it declares a layer axis, which is what makes ``n_layer``, ``layer_values``
            and ``selection.isel_layer`` read the array as ``(time?, layer, element)``;
            leaving it ``None`` keeps the 2D ``(time?, element)`` reading. It is the
            uniform case only: a **ragged** per-column file still belongs under design
            section 21.1's rule, and ``VolumeTopology`` is the model for that.
        active: A per-step active (wet/dry) mask, attached as a sibling variable rather
            than folded into the values (see design section 21.2).
        attributes: Extra per-variable metadata to carry onto the built
            ``MeshVariable``. It exists because a format often declares something with
            no field of its own here and no home on the dataset -- DAT's ``RT_JULIAN``
            reference time and ``TIMEUNITS``, or a NetCDF variable's CF attributes.
            ``time_values`` and ``layer_values`` are reserved: each is set from the field
            of that name and an entry here would contradict it.
    """

    location: str
    shape: tuple[int, ...]
    values: np.ndarray | None = None
    loader: Callable[[], np.ndarray] | None = None
    units: str | None = None
    standard_name: str | None = None
    nodata: float | None = None
    time_values: np.ndarray | None = None
    layer_values: np.ndarray | None = None
    active: np.ndarray | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NetworkBranches:
    """A 1D branch network's raw layer, as a driver parsed it (issue #135).

    The branch (``network1d``) layer of a Deltares 1D model: the branches as polylines,
    their identifiers, and an optional per-branch declared length. A driver reads these
    raw arrays and this carries them to :meth:`BaseDriver._construct_network_layer`, which
    builds a :class:`~pyramids.netcdf.ugrid.Network`. The coordinate derivation and the
    network data model are pyramids-core's (ADR-0005); this is only the parsed arrays.

    Attributes:
        branch_ids: Branch identifiers in branch order, shape ``(n_branch,)``.
        geom_x: Flat branch-vertex x-coordinates, the branches concatenated in order,
            shape ``(n_vertex,)``.
        geom_y: Flat branch-vertex y-coordinates, shape ``(n_vertex,)``.
        vertices_per_branch: Vertex count of each branch, shape ``(n_branch,)``, summing
            to ``n_vertex``.
        edge_length: Optional per-branch declared length, shape ``(n_branch,)``, or
            ``None`` when the file declares none.
    """

    branch_ids: np.ndarray
    geom_x: np.ndarray
    geom_y: np.ndarray
    vertices_per_branch: np.ndarray
    edge_length: np.ndarray | None = None


@dataclass(frozen=True)
class CoupledSurface:
    """The 2D surface and 1D-2D contacts of a combined 1D2D model (issue #133).

    A coupled D-Flow FM model is a 1D channel network, a 2D surface mesh, and the
    ``link1d2d`` contacts that tie 1D nodes to 2D faces. The 1D half rides on the
    :class:`ParsedMesh` itself (its ``node_x``/``node_y``/``edges``); this carries the 2D
    half and the contacts, so :meth:`BaseDriver._construct_mesh1d2d` can build a
    :class:`~pyramids.netcdf.ugrid.Mesh1d2d`. The 2D mesh and the coupling are pyramids-core's
    data model (ADR-0005); these are only the parsed arrays.

    Attributes:
        node_x: 2D node x-coordinates, shape ``(n_2d_node,)``.
        node_y: 2D node y-coordinates, shape ``(n_2d_node,)``.
        faces: 2D face-node connectivity, ``(n_face, max_nodes)``, fill-padded, using the
            file's own ``start_index``.
        contact_1d_node: Per-contact 1D node index, shape ``(n_contact,)``, into the 1D
            mesh's nodes.
        contact_2d_face: Per-contact 2D face index, shape ``(n_contact,)``, into the 2D
            mesh's faces, aligned with ``contact_1d_node``.
        fill_value: The pad value the file used for short 2D face rows.
        start_index: The base of ``faces``, subtracted to make it 0-based.
        contact_ids: Optional per-contact identifiers, shape ``(n_contact,)``; ``None``
            when the file declares none.
    """

    node_x: np.ndarray
    node_y: np.ndarray
    faces: np.ndarray
    contact_1d_node: np.ndarray
    contact_2d_face: np.ndarray
    fill_value: int = -1
    start_index: int = 0
    contact_ids: np.ndarray | None = None


@dataclass(frozen=True)
class VolumeLayers:
    """Ragged vertical layering of a layered 3-D mesh, as a driver parsed it.

    A layered finite-element mesh -- e.g. a FEFLOW groundwater deck, a 2-D slice extruded
    through several layers -- rides on the :class:`ParsedMesh` as a 2-D footprint mesh
    (its ``node_x``/``node_y``/``faces``) plus this per-column layer structure, which
    :meth:`BaseDriver._construct_dataset` builds into a
    :class:`~pyramids.netcdf.ugrid.VolumeTopology`. The vertical data model is
    pyramids-core's (ADR-0005); these are only the parsed arrays, in the CSR layout
    ``VolumeTopology`` expects.

    Attributes:
        layer_count: Active layers per column (2-D face), shape ``(n_face,)``, each
            non-negative.
        volume_offset: CSR offsets into the flat volume axis, shape ``(n_face + 1,)``;
            ``layer_count[f] == volume_offset[f + 1] - volume_offset[f]`` and the last
            entry is ``n_volume``.
        layer_z: Optional vertical coordinate per volume, shape ``(n_volume,)``.
        interface_z: Optional vertical coordinate per layer interface, shape
            ``(n_volume + n_face,)``.
    """

    layer_count: np.ndarray
    volume_offset: np.ndarray
    layer_z: np.ndarray | None = None
    interface_z: np.ndarray | None = None


@dataclass
class ParsedMesh:
    """A mesh as a driver's ``_parse`` produced it, before validation and construction.

    Coordinates and connectivity are as the file gave them: ``faces``/``edges`` use the
    file's own base (``start_index``) and pad value (``fill_value``) until
    ``validate_and_normalise`` rewrites them to the 0-based, ``-1``-padded,
    counter-clockwise form pyramids assumes. Validation then sets ``start_index`` to
    ``0``, because the re-basing is done, and leaves the base a writer should emit in
    ``original_start_index`` -- so the two fields never contradict each other.

    Attributes:
        node_x: Node x-coordinates, shape ``(n_node,)``.
        node_y: Node y-coordinates, shape ``(n_node,)``.
        faces: Face-node connectivity, ``(n_face, max_nodes)``, fill-padded; ``None``
            for a pure 1D network.
        edges: This mesh's own edge-node connectivity, ``(n_edge, 2)``, as
            ``Mesh2d.edge_node_connectivity`` -- what edge-located data is indexed by.
        network_edges: A **separate 1D topology's** edges, ``(n_edge, 2)``. Kept apart
            from ``edges`` because they are different things: 2DM's ``E2L`` elements are
            channel elements, not the edges of the surface mesh, and feeding them to
            ``Mesh2d.edge_node_connectivity`` would silently mislabel them. A file
            holding both names its topologies separately, and the caller picks one with
            ``mesh_name``.
        fill_value: The pad value the file used for short face rows.
        start_index: The base ``validate_and_normalise`` subtracts from connectivity.
            It is the file's own base for a format whose ids are contiguous; a driver
            that resolves ids through ``_text.native_id_map`` has already produced
            0-based indices and leaves this ``0``. Validation sets it to ``0`` on its
            output, since by then there is nothing left to subtract.
        original_start_index: The base a **writer** should emit, recorded on
            ``Connectivity``. It is deliberately *not* "the base the file used": a
            format whose ids are renumbered or gapped has no single base, so there is
            nothing to round-trip -- what a writer needs is the numbering the format
            specifies. Defaults to ``start_index`` when ``None``, so a driver whose
            ids are contiguous need not set it; an id-mapping driver sets it to the
            base its format writes.
        node_z: Node elevation, carried as a node variable rather than a coordinate
            (see design section 6); ``None`` when the format has none.
        face_x: Face-centre x-coordinates, if the file provides them.
        face_y: Face-centre y-coordinates, if the file provides them.
        crs: The coordinate reference system as an EPSG int or a WKT string; ``None``
            when the format carries none.
        variables: Data variables keyed by name.
        global_attributes: File-level attributes to carry onto the dataset.
        groups: Named entity sets (:class:`~pyramids.netcdf.ugrid.MeshGroup`) the file
            carries -- Kratos ``SubModelPart``s, gmsh physical groups, Exodus node/side
            sets -- attached to the built 2D dataset; empty when the format or parse has
            none. A 1D (``Mesh1d``) result carries topology and a CRS only, so groups are
            dropped there.
        topology_dimension: ``2`` for a mesh, ``1`` for a network, ``3`` for a cell mesh.
        mesh_name: The topology name to build under.
        cells: A 3-D unstructured cell->node connectivity, ``(n_cell, max_nodes)``,
            fill-padded; ``None`` for a 2-D/1-D parse. When set the result is a
            :class:`~pyramids.netcdf.ugrid.Mesh3d` built from ``node_x``/``node_y``/``node_z``
            and these cells, so ``node_z`` is required (issue #221).
        cell_types: Optional per-cell element-type tag, ``(n_cell,)``, carried onto the
            ``Mesh3d``; ``None`` leaves the cell types unset.
        network_branches: The 1D branch (``network1d``) layer, when the file carries one
            and the driver offers it under :attr:`BaseDriver.network_mesh_name`; ``None``
            otherwise. Selected by ``mesh_name`` into a
            :class:`~pyramids.netcdf.ugrid.Network` (issue #135), separately from the
            ``mesh1d`` discretisation this same parse also describes.
        coupled: The 2D surface and 1D-2D contacts of a combined 1D2D model, when the file
            is one; ``None`` otherwise. When set, the parse's own ``node_x``/``edges`` are
            the 1D half and this is the 2D half, built together into a
            :class:`~pyramids.netcdf.ugrid.Mesh1d2d` (issue #133).
        boundary_node_strings: Declared, ordered, typed boundary node-strings the source
            carries (an ADCIRC ``fort.14`` ``NOPE``/``NBOU`` section), as
            :class:`~pyramids.netcdf.ugrid.BoundaryNodeString` objects with 0-based node
            indices; empty when the format declares none. Carried onto the 2D dataset.
    """

    node_x: np.ndarray
    node_y: np.ndarray
    faces: np.ndarray | None = None
    edges: np.ndarray | None = None
    network_edges: np.ndarray | None = None
    network_branches: NetworkBranches | None = None
    coupled: CoupledSurface | None = None
    volume: VolumeLayers | None = None
    # A genuinely 3-D unstructured cell topology (#221): when set, the parse builds a
    # pyramids ``Mesh3d`` (nodes x/y/z + this cell->node connectivity), not a 2-D surface.
    # ``cells`` is fill-padded ragged like ``faces`` and shares ``start_index`` /
    # ``fill_value``; ``node_z`` is required; ``cell_types`` is the optional per-cell tag.
    cells: np.ndarray | None = None
    cell_types: np.ndarray | None = None
    fill_value: int = -1
    start_index: int = 0
    original_start_index: int | None = None
    node_z: np.ndarray | None = None
    face_x: np.ndarray | None = None
    face_y: np.ndarray | None = None
    crs: str | int | None = None
    variables: dict[str, ParsedVariable] = field(default_factory=dict)
    global_attributes: dict[str, Any] = field(default_factory=dict)
    groups: list[MeshGroup] = field(default_factory=list)
    topology_dimension: int = 2
    mesh_name: str = "mesh2d"
    boundary_node_strings: list[BoundaryNodeString] = field(default_factory=list)


class BaseDriver:
    """Shared scaffolding for every file-format driver.

    A subclass sets the class attributes and implements ``_parse`` (and usually
    ``_sniff``); ``read`` is a template method that must not be overridden, so the
    0-based / fill-padded / counter-clockwise invariants cannot be skipped. The
    attribute and method names mirror the ``MeshDriver`` protocol pyramids discovers.

    Attributes:
        name: The unique driver name, also the value accepted by ``driver=``.
        long_name: A human-readable name for listings.
        suffixes: The lowercase, dot-prefixed suffixes this driver claims.
        api_version: Must equal pyramids' ``MESH_DRIVER_API_VERSION``.
        capabilities: The capability tokens this driver declares.
        network_mesh_name: The name a separate 1D topology is offered under. A format
            carrying both a surface and a network lists the two separately from
            ``mesh_names``, and ``read(path, mesh_name=...)`` selects one.
    """

    name: str = ""
    long_name: str = ""
    suffixes: tuple[str, ...] = ()
    api_version: int = MESH_DRIVER_API_VERSION
    capabilities: frozenset[str] = frozenset()

    # The name under which a separate 1D topology is offered. A format carrying both a
    # surface and a network names them separately, and the caller selects one through
    # `mesh_name`; this is the 1D half of that pair.
    network_mesh_name: str = "network1d"

    def can_open(self, path: str) -> bool:
        """Report whether this driver recognises the file, without ever raising.

        A missing path or a directory answers ``False``, and so does a suffix this
        driver does not claim. Everything about the file's *content* is the subclass's
        ``_sniff`` to judge, and the default ``_sniff`` judges nothing -- so on
        ``BaseDriver`` itself an empty file with a claimed suffix answers ``True``. A
        driver that means to decline an empty or foreign file reads a header signature,
        as :meth:`~pyramids_mesh.drivers.river_flood.sms.TwoDmDriver._sniff` does.

        A ``_sniff`` that fails for any reason is reported as a warning and the file
        declined, so a broken candidate cannot abort driver dispatch. Only ``_sniff``
        sits inside that guard: a ``TypeError`` from being handed something that is not
        a path is the caller's mistake, not a verdict about a file, so it propagates.

        Args:
            path: The filesystem path to test.

        Returns:
            bool: ``True`` only when the suffix matches and ``_sniff`` accepts the file.

        Examples:
            - The path checks and the suffix are all the base class decides. With the
              default ``_sniff``, which accepts whatever reaches it, an empty file
              under a claimed suffix is recognised and a missing one is not:

                >>> import os
                >>> import tempfile
                >>> from pyramids_mesh._base import BaseDriver
                >>> class TinyDriver(BaseDriver):
                ...     name = "tiny"
                ...     suffixes = (".tiny",)
                >>> driver = TinyDriver()
                >>> with tempfile.TemporaryDirectory() as directory:
                ...     empty = os.path.join(directory, "empty.tiny")
                ...     open(empty, "wb").close()
                ...     verdicts = (
                ...         driver.can_open(empty),
                ...         driver.can_open(os.path.join(directory, "gone.tiny")),
                ...         driver.can_open(directory),
                ...     )
                >>> verdicts
                (True, False, False)

            - A ``_sniff`` that raises never escapes: the file is declined and the
              driver named, so one broken candidate cannot abort dispatch for the rest:

                >>> import os
                >>> import tempfile
                >>> import warnings
                >>> from pyramids_mesh._base import BaseDriver
                >>> class BrokenSniffDriver(BaseDriver):
                ...     name = "broken"
                ...     suffixes = (".tiny",)
                ...
                ...     def _sniff(self, path):
                ...         raise RuntimeError("header parser is wrong")
                >>> with tempfile.TemporaryDirectory() as directory:
                ...     path = os.path.join(directory, "f.tiny")
                ...     with open(path, "wb") as handle:
                ...         _ = handle.write(b"anything at all")
                ...     with warnings.catch_warnings(record=True) as caught:
                ...         warnings.simplefilter("always")
                ...         verdict = BrokenSniffDriver().can_open(path)
                >>> verdict
                False
                >>> str(caught[0].message).split(" and ")[-1]
                'is treated as declining it: RuntimeError: header parser is wrong'
        """
        # Outside the guard on purpose: a bad argument type is the caller's error, not a
        # verdict about a file, so it propagates rather than becoming a warning.
        if not os.path.isfile(path):
            return False
        if not self._has_suffix(path):
            return False
        try:
            return self._sniff(path)
        except Exception as error:  # noqa: BLE001 - the contract is never to raise
            # Narrower than this (OSError alone) left the guarantee false for a _sniff
            # that hit a decoding or parsing error. Declining is the right answer, but
            # a driver whose sniff raises is a bug, so it is named rather than hidden.
            warnings.warn(
                f"{self.name or type(self).__name__} failed to sniff {path!r} and is "
                f"treated as declining it: {type(error).__name__}: {error}",
                stacklevel=2,
            )
            return False

    def mesh_names(self, path: str) -> list[str]:
        """List the topology names in the file.

        A single-mesh format returns a one-item list; ``multi_mesh`` drivers override
        this to read the names from the file.

        Args:
            path: The filesystem path, unused by the single-mesh default.

        Returns:
            list[str]: The configured mesh name, as a one-item list.

        Examples:
            - A single-mesh driver names one topology, so the list it returns is the
              set of values ``read``'s ``mesh_name`` will accept:

                >>> from pyramids_mesh._base import BaseDriver
                >>> class TinyDriver(BaseDriver):
                ...     name = "tiny"
                ...     suffixes = (".tiny",)
                >>> TinyDriver().mesh_names("anything.tiny")
                ['mesh2d']
        """
        return [self._default_mesh_name]

    def read(
        self,
        path: str,
        *,
        mesh_name: str | None = None,
        lazy: bool = True,
        **options: Any,
    ) -> MeshDataset | Mesh1d | Network | Mesh1d2d:
        """Read the file into a fully-built pyramids object.

        Template method: ``_parse`` turns the file into a :class:`ParsedMesh`,
        ``validate_and_normalise`` enforces pyramids' invariants, and the result is
        constructed into a :class:`~pyramids.netcdf.ugrid.MeshDataset` -- or a
        :class:`~pyramids.netcdf.ugrid.Mesh1d` when the topology is one-dimensional.
        Do not override it; a driver that bypasses validation loses every invariant.

        Args:
            path: The file to read.
            mesh_name: Which topology to build. A format carrying both a surface mesh
                and a 1D network names them separately -- see ``mesh_names`` -- and
                this selects one. Note that ``Mesh1d`` has no name of its own, so
                on the 1D path the value only chooses the topology; it is not recorded
                anywhere.
            lazy: Forwarded to ``_parse`` so a format with a real deferred loader can
                honour it.
            **options: Format-specific read settings, forwarded to ``_parse`` uninterpreted
                -- the read counterpart of ``write``'s ``**options``, and what
                ``MeshDataset.read_file`` passes down (pyramids-core 0.86.0, issue #1749). A
                driver opts into an option by naming it in its ``_parse`` signature; an option
                no ``_parse`` accepts is refused by name rather than reaching it as an
                unexpected keyword. The motivating case is a format storing projected
                coordinates with no declared authority, where only the caller knows the CRS.

        Returns:
            MeshDataset | Mesh1d | Network | Mesh1d2d: The built object -- a dataset or a
                bare 1D mesh for a single topology, a ``Network`` for the ``network1d``
                branch layer, or a ``Mesh1d2d`` for a coupled 1D2D file.

        Raises:
            ValueError: If ``mesh_name`` is not one of the topologies ``mesh_names``
                offers for this file, if the driver offers a 1D topology its ``_parse``
                did not produce, if a synthesised variable would collide with one the
                file already defines, or on any invariant
                :func:`~pyramids_mesh._validate.validate_and_normalise` enforces.
            Exception: Whatever ``_parse`` raises for a malformed file -- a format
                driver raises ``FileFormatNotSupportedError``, which is pyramids' own
                type rather than one invented here.

        Examples:
            - A driver implements ``_parse`` and inherits everything else. Here the
              file is 1-based and its single face is wound clockwise; the template
              method re-bases the connectivity and reverses the face, so neither
              mistake can reach the caller:

                >>> import numpy as np
                >>> from pyramids_mesh._base import BaseDriver, ParsedMesh
                >>> class TinyDriver(BaseDriver):
                ...     name = "tiny"
                ...     suffixes = (".tiny",)
                ...     capabilities = frozenset({"read_mesh"})
                ...
                ...     def _parse(self, path, *, lazy):
                ...         return ParsedMesh(
                ...             node_x=np.array([0.0, 1.0, 1.0]),
                ...             node_y=np.array([0.0, 1.0, 0.0]),
                ...             faces=np.array([[1, 2, 3]]),
                ...             start_index=1,
                ...         )
                >>> dataset = TinyDriver().read("anything.tiny")
                >>> dataset.mesh.n_node, dataset.mesh.n_face
                (3, 1)
                >>> dataset.mesh.face_node_connectivity.data.tolist()
                [[2, 1, 0]]

            - A ``_parse`` reporting a one-dimensional topology builds a network
              instead, which is a separate type with edges rather than faces:

                >>> import numpy as np
                >>> from pyramids_mesh._base import BaseDriver, ParsedMesh
                >>> class TinyNetworkDriver(BaseDriver):
                ...     name = "tiny1d"
                ...     suffixes = (".tiny",)
                ...     capabilities = frozenset({"read_mesh"})
                ...
                ...     def _parse(self, path, *, lazy):
                ...         return ParsedMesh(
                ...             node_x=np.array([0.0, 1.0, 2.0]),
                ...             node_y=np.array([0.0, 0.0, 0.0]),
                ...             edges=np.array([[0, 1], [1, 2]]),
                ...             topology_dimension=1,
                ...         )
                >>> network = TinyNetworkDriver().read("channels.tiny")
                >>> network.n_node, network.n_edge
                (3, 2)
                >>> network.edge_node_connectivity.data.tolist()
                [[0, 1], [1, 2]]

            - A file holding both a surface and a 1D network puts the latter in
              ``network_edges``, and ``mesh_name`` picks which of the two this read
              returns. Each read warns about the half it leaves behind:

                >>> import numpy as np
                >>> import warnings
                >>> from pyramids_mesh._base import BaseDriver, ParsedMesh
                >>> class TinyMixedDriver(BaseDriver):
                ...     name = "tinymixed"
                ...     suffixes = (".tiny",)
                ...     capabilities = frozenset({"read_mesh", "multi_mesh"})
                ...
                ...     def mesh_names(self, path):
                ...         return ["mesh2d", "network1d"]
                ...
                ...     def _parse(self, path, *, lazy):
                ...         return ParsedMesh(
                ...             node_x=np.array([0.0, 1.0, 1.0, 2.0]),
                ...             node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...             faces=np.array([[0, 1, 2]]),
                ...             network_edges=np.array([[2, 3]]),
                ...         )
                >>> driver = TinyMixedDriver()
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore")
                ...     surface = driver.read("both.tiny")
                ...     channels = driver.read("both.tiny", mesh_name="network1d")
                >>> surface.mesh.face_node_connectivity.data.tolist()
                [[0, 1, 2]]
                >>> channels.edge_node_connectivity.data.tolist()
                [[2, 3]]

              A ``multi_mesh`` driver must name its topologies, because ``mesh_name``
              is checked against ``mesh_names``: a name the driver does not offer is
              refused rather than quietly resolved to something else.

            - Asking for the 1D topology of a file that has none is an error rather
              than an empty network:

                >>> import numpy as np
                >>> from pyramids_mesh._base import BaseDriver, ParsedMesh
                >>> class SurfaceOnlyDriver(BaseDriver):
                ...     name = "surfaceonly"
                ...     suffixes = (".tiny",)
                ...
                ...     def _parse(self, path, *, lazy):
                ...         return ParsedMesh(
                ...             node_x=np.array([0.0, 1.0, 1.0]),
                ...             node_y=np.array([0.0, 0.0, 1.0]),
                ...             faces=np.array([[0, 1, 2]]),
                ...         )
                >>> try:
                ...     SurfaceOnlyDriver().read("flat.tiny", mesh_name="network1d")
                ... except ValueError as error:
                ...     print(str(error).split(";")[0])
                surfaceonly does not offer a 'network1d' topology in 'flat.tiny'
        """
        if options:
            self._reject_unknown_read_options(options)
        parsed = self._parse(path, lazy=lazy, **options)
        parsed = validate_and_normalise(parsed)
        return self._construct(parsed, path=path, mesh_name=mesh_name)

    def _reject_unknown_read_options(self, options: dict[str, Any]) -> None:
        """Refuse a read option this driver's ``_parse`` cannot accept, with a clear message.

        ``MeshDataset.read_file`` forwards ``**options`` to the driver uninterpreted
        (pyramids-core 0.86.0, issue #1749). A driver opts into an option by naming it in its
        ``_parse`` signature (or by taking ``**kwargs``); anything else would reach ``_parse``
        as an unexpected keyword and raise a bare ``TypeError``. This turns that into a message
        naming the driver and the rejected option(s). A ``_parse`` that takes ``**kwargs``
        accepts everything, so nothing is rejected.

        Args:
            options: The read options passed to :meth:`read`; only called when non-empty.

        Raises:
            TypeError: If any option is not a parameter of this driver's ``_parse`` and
                ``_parse`` declares no ``**kwargs`` catch-all.
        """
        parameters = inspect.signature(self._parse).parameters
        if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            return
        unknown = sorted(name for name in options if name not in parameters)
        if unknown:
            raise TypeError(
                f"the {self.name!r} driver does not accept read option(s) {unknown}"
            )

    # -- hooks a driver implements -------------------------------------------------

    def _sniff(self, path: str) -> bool:
        """Content check behind ``can_open``; the default accepts any suffix match.

        Args:
            path: The file to inspect; the default ignores it.

        Returns:
            bool: ``True``. Subclasses override to read a cheap header signature.
        """
        return True

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Turn the file into a :class:`ParsedMesh`; the one method a driver writes.

        Args:
            path: The file to parse.
            lazy: When ``True``, defer variable values behind a loader.

        Returns:
            ParsedMesh: The file's topology and variable metadata as plain arrays.

        Raises:
            NotImplementedError: Always, on the base class. ``BaseDriver`` is abstract
                and is never registered; a concrete driver overrides this.
        """
        raise NotImplementedError("a driver must implement _parse")

    # -- shared construction -------------------------------------------------------

    @property
    def _default_mesh_name(self) -> str:
        """The mesh name used when a caller names none."""
        return "mesh2d"

    def _has_suffix(self, path: str) -> bool:
        """Whether the path ends with one of this driver's declared suffixes."""
        lowered = path.lower()
        return any(lowered.endswith(suffix) for suffix in self.suffixes)

    def _construct(
        self, parsed: ParsedMesh, *, path: str, mesh_name: str | None
    ) -> MeshDataset | Mesh1d | Network | Mesh1d2d | Mesh3d:
        """Build pyramids objects from a validated :class:`ParsedMesh`.

        Args:
            parsed: The validated, normalised mesh.
            path: The source path, recorded on the dataset.
            mesh_name: The topology name to build under; defaults to the parsed name.

        Returns:
            MeshDataset | Mesh1d | Network | Mesh1d2d | Mesh3d: A ``Mesh3d`` for a 3-D
                unstructured cell parse (``cells`` set), a ``Network`` for the ``network1d``
                branch layer, a ``Mesh1d2d`` for a coupled 1D2D file, a bare ``Mesh1d`` or
                a ``MeshDataset`` for a 1D topology, else a ``MeshDataset`` surface.
        """
        node_x = np.asarray(parsed.node_x, dtype=np.float64)
        node_y = np.asarray(parsed.node_y, dtype=np.float64)
        name = mesh_name or parsed.mesh_name
        # Validate the requested name once, up front, so the "does not offer" contract
        # holds uniformly -- the Network and Mesh1d2d short-circuits below return before
        # _wants_network's own check would run, so without this a typo'd mesh_name is
        # silently ignored on a coupled or branch-layer read.
        if mesh_name is not None:
            self._require_offered(mesh_name, path)
        # A genuinely 3-D unstructured cell parse (nodes x/y/z + a cell->node connectivity)
        # comes back as a Mesh3d (#221), not a 2-D surface -- it has no faces and the 2-D
        # paths below would reject it.
        if parsed.cells is not None:
            return self._construct_mesh3d(parsed, node_x, node_y)
        # The 1D branch (network1d) layer is a separate object from the mesh1d
        # discretisation this same parse describes: naming it returns the branches as a
        # Network (issue #135), not the computational Mesh1d. Gated on a parsed branch
        # layer so a driver that offers network1d as a bare Mesh1d (SMS) is unaffected.
        if mesh_name == self.network_mesh_name and parsed.network_branches is not None:
            return self._construct_network_layer(parsed)
        # A combined 1D2D file is one coupled object -- a 1D network, a 2D surface and the
        # contacts between them -- so it comes back whole as a Mesh1d2d (issue #133),
        # reached through Mesh1d2d.read_file. Its halves are then mesh1d2d.mesh1d /
        # .mesh2d. Gated on a parsed 2D half so a pure-1D file is unaffected.
        if parsed.coupled is not None:
            return self._construct_mesh1d2d(parsed, node_x, node_y)
        if self._wants_network(parsed, mesh_name):
            # A purely 1D parse that carries data (a per-node branch index and offset, or
            # results over time) rides home on a MeshDataset wrapping the Mesh1d; a purely
            # topological one stays a bare Mesh1d (issue #134). "Purely 1D" excludes a 1D
            # network selected out of a multi-mesh file (``network_edges``/``faces`` set):
            # that file's variables belong to its surface, not its network, so they must not
            # be forced onto the 1D mesh. See `_construct_dataset_1d`.
            pure_1d = parsed.faces is None and parsed.network_edges is None
            if pure_1d and parsed.variables:
                return self._construct_dataset_1d(
                    parsed, node_x, node_y, name=name, path=path
                )
            return self._construct_network(parsed, node_x, node_y)
        return self._construct_dataset(parsed, node_x, node_y, name=name, path=path)

    def _require_offered(self, mesh_name: str, path: str) -> None:
        """Raise if ``mesh_name`` is not one of the topologies this file offers.

        The single place the ``mesh_name`` contract is enforced, so every read path --
        the surface, the 1D discretisation, the ``network1d`` branch layer and a coupled
        1D2D file -- refuses an unoffered name the same way rather than quietly ignoring
        it. A ``multi_mesh`` driver names its topologies via :meth:`mesh_names`.

        Args:
            mesh_name: The topology the caller asked for.
            path: The file being read, so the offered names can be listed.

        Raises:
            ValueError: If ``mesh_name`` is not one of :meth:`mesh_names`.
        """
        offered = self.mesh_names(path)
        if mesh_name not in offered:
            raise ValueError(
                f"{self.name or type(self).__name__} does not offer a {mesh_name!r} "
                f"topology in {path!r}; it offers {offered!r}"
            )

    def _wants_network(self, parsed: ParsedMesh, mesh_name: str | None) -> bool:
        """Decide whether this read builds the 1D topology rather than the surface.

        A purely one-dimensional parse always does. A file holding both offers the
        network under :attr:`network_mesh_name`, so the caller selects it explicitly.

        The name is taken as already validated: :meth:`_construct`, this method's only
        caller, runs :meth:`_require_offered` up front, so an unoffered name has already
        raised before this runs. This method therefore does not re-check it (and needs no
        ``path``) -- re-checking here evaluated :meth:`mesh_names` a second time, which
        does file I/O for some drivers.

        Args:
            parsed: The validated mesh.
            mesh_name: The topology the caller asked for, if any; pre-validated by
                :meth:`_construct`.

        Returns:
            bool: ``True`` to build a ``Mesh1d``.
        """
        if mesh_name is None:
            return parsed.topology_dimension == 1
        if mesh_name == self.network_mesh_name:
            return True
        return parsed.topology_dimension == 1

    @staticmethod
    def _network_edges(parsed: ParsedMesh) -> np.ndarray | None:
        """Return the 1D topology's edges, whichever field a driver put them in.

        A format that is only ever one-dimensional has nothing to disambiguate and puts
        its edges in ``edges``; one carrying a surface mesh as well uses
        ``network_edges`` so the two are never confused.
        """
        if parsed.network_edges is not None:
            return parsed.network_edges
        if parsed.faces is None:
            return parsed.edges
        return None

    def _build_mesh1d(
        self, parsed: ParsedMesh, node_x: np.ndarray, node_y: np.ndarray
    ) -> Mesh1d:
        """Build the 1D :class:`~pyramids.netcdf.ugrid.Mesh1d` both 1D paths share.

        The nodes come from ``node_x`` / ``node_y`` and the edges from the parse's 1D
        connectivity (via :meth:`_network_edges`), re-based to 0 with the file's own base
        kept on the :class:`~pyramids.netcdf.ugrid.Connectivity` for a writer. Shared by
        :meth:`_construct_network` (which then warns about what a bare ``Mesh1d`` drops) and
        :meth:`_construct_dataset_1d` (which wraps it in a ``MeshDataset`` with the parsed
        data), so the edge-base handling and the no-edges guard live in exactly one place.

        Args:
            parsed: The validated 1D mesh.
            node_x: The node x-coordinates as float64.
            node_y: The node y-coordinates as float64.

        Returns:
            Mesh1d: The 1D topology (nodes + edge-node connectivity + CRS).

        Raises:
            ValueError: If the read was routed to the 1D path but the parse holds no edges
                for it -- a driver whose ``mesh_names`` offers a network its ``_parse``
                never produced. An empty ``Mesh1d`` would be a silent answer to a question
                the file cannot answer.
        """
        edges = self._network_edges(parsed)
        if edges is None:
            raise ValueError(
                f"{self.name or type(self).__name__} offered a "
                f"{self.network_mesh_name!r} topology for this file but parsed no 1D "
                f"edges for it; mesh_names and _parse disagree"
            )
        edge_conn = Connectivity(
            data=np.asarray(edges),
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=_recorded_start_index(parsed),
        )
        return Mesh1d(node_x, node_y, edge_node_connectivity=edge_conn, crs=parsed.crs)

    def _construct_mesh1d2d(
        self, parsed: ParsedMesh, node_x: np.ndarray, node_y: np.ndarray
    ) -> Mesh1d2d:
        """Build a coupled :class:`~pyramids.netcdf.ugrid.Mesh1d2d` (issue #133).

        The 1D half is built from the parse's own 1D topology (via :meth:`_build_mesh1d`);
        the 2D half and the 1D-2D contacts come from :attr:`ParsedMesh.coupled`. The 2D
        faces are re-based to 0 with the file's recorded base kept on the
        :class:`~pyramids.netcdf.ugrid.Connectivity` for a writer, mirroring the 1D edge
        handling. The two meshes and their coupling are pyramids-core's data model
        (ADR-0005); this only assembles the parsed arrays into the containers.

        Args:
            parsed: The validated mesh whose :attr:`~ParsedMesh.coupled` is set; its own
                1D topology is the channel network.
            node_x: The 1D node x-coordinates as float64.
            node_y: The 1D node y-coordinates as float64.

        Returns:
            Mesh1d2d: The coupled model -- the 1D ``mesh1d``, the 2D ``mesh2d``, and the
                per-contact 1D-node / 2D-face indices, all sharing the parse's CRS.
        """
        coupled = parsed.coupled
        mesh1d = self._build_mesh1d(parsed, node_x, node_y)
        faces = np.asarray(coupled.faces)
        rebased = np.where(faces == coupled.fill_value, -1, faces - coupled.start_index)
        face_conn = Connectivity(
            data=rebased,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=coupled.start_index,
        )
        mesh2d = Mesh2d(
            node_x=np.asarray(coupled.node_x, dtype=np.float64),
            node_y=np.asarray(coupled.node_y, dtype=np.float64),
            face_node_connectivity=face_conn,
            crs=parsed.crs,
        )
        return Mesh1d2d(
            mesh1d=mesh1d,
            mesh2d=mesh2d,
            contact_1d_node=np.asarray(coupled.contact_1d_node),
            contact_2d_face=np.asarray(coupled.contact_2d_face),
            contact_ids=coupled.contact_ids,
            crs=parsed.crs,
        )

    def _construct_network_layer(self, parsed: ParsedMesh) -> Network:
        """Build the 1D branch network from the parsed branch layer (issue #135).

        The ``network1d`` layer -- the branches as polylines, their identifiers and an
        optional per-branch declared length -- becomes a
        :class:`~pyramids.netcdf.ugrid.Network`. The driver only parsed the raw arrays
        onto :attr:`ParsedMesh.network_branches`; the branch data model and every
        geometry operation on it are pyramids-core's (ADR-0005), so this hands the arrays
        straight to the ``Network`` constructor and nothing else. The CRS comes from the
        same parse that fed the discretisation, so the two topologies agree on projection.

        Args:
            parsed: The validated mesh whose :attr:`~ParsedMesh.network_branches` is set.

        Returns:
            Network: The branch network -- ``n_branch`` branches over ``n_vertex`` flat
                vertices, with branch ids, optional per-branch length, and the parse's CRS.
        """
        branches = parsed.network_branches
        return Network(
            branch_ids=branches.branch_ids,
            geom_x=branches.geom_x,
            geom_y=branches.geom_y,
            vertices_per_branch=branches.vertices_per_branch,
            edge_length=branches.edge_length,
            crs=parsed.crs,
        )

    def _construct_network(
        self, parsed: ParsedMesh, node_x: np.ndarray, node_y: np.ndarray
    ) -> Mesh1d:
        """Build a :class:`~pyramids.netcdf.ugrid.Mesh1d` from a 1D parse.

        ``Mesh1d`` carries a topology and a CRS and nothing else -- it has no
        parameter for data variables, node elevation or global attributes -- so anything
        the file carried beside the topology cannot come along. Rather than drop it
        silently, each omission is warned about by name. Carrying it properly needs
        ``Mesh1d`` to grow somewhere to put it, which is upstream work in
        ``pyramids-core``, not something to fake here.

        Raises:
            ValueError: If this read was routed to the 1D path but the parse holds no
                edges for it -- a driver whose ``mesh_names`` offers a network its
                ``_parse`` never produced. Returning an empty ``Mesh1d`` would make
                that a silent answer to a question the file cannot answer.
        """
        mesh = self._build_mesh1d(parsed, node_x, node_y)
        self._warn_network_drops(parsed)
        return mesh

    def _construct_dataset_1d(
        self,
        parsed: ParsedMesh,
        node_x: np.ndarray,
        node_y: np.ndarray,
        *,
        name: str,
        path: str,
    ) -> MeshDataset:
        """Build a 1D :class:`~pyramids.netcdf.ugrid.MeshDataset` from a data-carrying parse.

        A :class:`Mesh1d` holds a topology and a CRS only, so a 1D file that also carries
        data -- a per-node branch index and offset, node elevation, or ``*`` results over
        time -- would lose it (:meth:`_construct_network` warns and drops it). Since
        ``pyramids-core`` 0.83.0 a :class:`~pyramids.netcdf.ugrid.MeshDataset` wraps a
        :class:`Mesh1d` as readily as a :class:`Mesh2d` (pyramids-core #1652), so the data
        rides home on the dataset instead, reached through
        :meth:`~pyramids.netcdf.ugrid.MeshDataset.read_file` (issue #134). A purely
        topological 1D file still builds a bare :class:`Mesh1d` through
        :meth:`_construct_network`.

        The ``topology_info`` records the mesh name (so the dataset reports ``mesh1d`` and
        not the default ``mesh2d``), the 1D dimension, the coordinate/edge variable names,
        and the data variables' locations. ``crs_wkt`` carries the projection, since a
        dataset reads its EPSG back from the WKT rather than from the wrapped mesh.

        Args:
            parsed: The validated 1D mesh carrying the data variables.
            node_x: The node x-coordinates as float64.
            node_y: The node y-coordinates as float64.
            name: The topology name the dataset and its variables are built under.
            path: The source path, recorded on the dataset.

        Returns:
            MeshDataset: The 1D dataset carrying the mesh and its data variables.

        Raises:
            ValueError: If the read was routed to the 1D path but the parse holds no edges
                for it -- raised by :meth:`_build_mesh1d`, the same guard
                :meth:`_construct_network` uses.
        """
        mesh = self._build_mesh1d(parsed, node_x, node_y)
        data_variables = self._build_variables(parsed, name)
        crs_wkt = _crs_wkt_from(parsed.crs)
        topology_info = MeshTopologyInfo(
            mesh_name=name,
            topology_dimension=1,
            node_x_var=f"{name}_node_x",
            node_y_var=f"{name}_node_y",
            edge_node_var=f"{name}_edge_nodes",
            data_variables={
                var_name: variable.location
                for var_name, variable in data_variables.items()
            },
            crs_wkt=crs_wkt,
        )
        # Carry the network1d branch layer on the dataset when the file has one, so a
        # read -> write keeps it: pyramids-core 0.86.0 serialises MeshDataset.network when
        # the caller passes no network= (#1752). The driver only parsed the raw arrays; the
        # Network data model and its serialisation are pyramids-core's (ADR-0005).
        network = (
            self._construct_network_layer(parsed)
            if parsed.network_branches is not None
            else None
        )
        return MeshDataset(
            mesh=mesh,
            data_variables=data_variables,
            global_attributes=dict(parsed.global_attributes),
            topology_info=topology_info,
            crs_wkt=crs_wkt,
            file_name=str(path),
            network=network,
        )

    def _construct_mesh3d(
        self, parsed: ParsedMesh, node_x: np.ndarray, node_y: np.ndarray
    ) -> Mesh3d:
        """Build a :class:`~pyramids.netcdf.ugrid.Mesh3d` from a 3-D unstructured parse.

        The parse carries node ``x``/``y``/``z`` and a fill-padded ragged cell->node
        connectivity (``parsed.cells``), already re-based to 0-based by
        :func:`~pyramids_mesh._validate.validate_and_normalise`. ``cell_types`` rides along
        when the driver tagged each cell; the CRS is carried through unchanged.

        Args:
            parsed: The validated, normalised 3-D cell parse (``cells`` and ``node_z`` set).
            node_x: Node x-coordinates as float64.
            node_y: Node y-coordinates as float64.

        Returns:
            Mesh3d: The unstructured cell mesh.
        """
        cell_conn = Connectivity(
            data=np.asarray(parsed.cells),
            fill_value=-1,
            # The UGRID term for a 3-D cell topology is volume_node_connectivity -- the
            # cf_role pyramids-core's own Mesh3d.from_arrays / to_file use when serialising.
            cf_role="volume_node_connectivity",
            original_start_index=_recorded_start_index(parsed),
        )
        cell_types = (
            None if parsed.cell_types is None else np.asarray(parsed.cell_types)
        )
        return Mesh3d(
            node_x,
            node_y,
            np.asarray(parsed.node_z, dtype=np.float64),
            cell_node_connectivity=cell_conn,
            cell_types=cell_types,
            crs=parsed.crs,
        )

    def _construct_dataset(
        self,
        parsed: ParsedMesh,
        node_x: np.ndarray,
        node_y: np.ndarray,
        *,
        name: str,
        path: str,
    ) -> MeshDataset:
        """Build a :class:`~pyramids.netcdf.ugrid.MeshDataset` from a 2D parse.

        When the file also holds a separate 1D topology, this result is only its surface
        half, so the other half is named rather than quietly left out. The warning
        belongs here and not in ``_parse``: only at construction is it known which
        topology the caller actually asked for.
        """
        if parsed.network_edges is not None:
            warnings.warn(
                f"this file also holds a {self.network_mesh_name!r} topology, which is "
                f"not in this result; read it with "
                f"Mesh1d.read_file(path, mesh_name={self.network_mesh_name!r})",
                stacklevel=2,
            )
        face_conn = Connectivity(
            data=np.asarray(parsed.faces),
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=_recorded_start_index(parsed),
        )
        edge_conn = None
        if parsed.edges is not None:
            edge_conn = Connectivity(
                data=np.asarray(parsed.edges),
                fill_value=-1,
                cf_role="edge_node_connectivity",
                original_start_index=_recorded_start_index(parsed),
            )
        mesh = Mesh2d(
            node_x,
            node_y,
            face_node_connectivity=face_conn,
            edge_node_connectivity=edge_conn,
            face_x=_as_float_array(parsed.face_x),
            face_y=_as_float_array(parsed.face_y),
            crs=parsed.crs,
        )
        data_variables = self._build_variables(parsed, name)
        # Widen an EPSG int or a WKT string to the ``crs_wkt`` the dataset records, matching
        # `_construct_dataset_1d`. The old `isinstance(..., str)` check silently dropped an
        # int EPSG, so a driver that set `parsed.crs = 25830` (a read `crs=` override) built a
        # mesh with no CRS.
        crs_wkt = _crs_wkt_from(parsed.crs)
        volume_topology = None
        if parsed.volume is not None:
            volume_topology = VolumeTopology(
                layer_count=np.asarray(parsed.volume.layer_count),
                volume_offset=np.asarray(parsed.volume.volume_offset),
                layer_z=_as_float_array(parsed.volume.layer_z),
                interface_z=_as_float_array(parsed.volume.interface_z),
            )
        return MeshDataset(
            mesh=mesh,
            data_variables=data_variables,
            global_attributes=dict(parsed.global_attributes),
            topology_info=None,
            crs_wkt=crs_wkt,
            file_name=str(path),
            volume_topology=volume_topology,
            boundary_node_strings=parsed.boundary_node_strings or None,
            groups=parsed.groups or None,
        )

    def _warn_network_drops(self, parsed: ParsedMesh) -> None:
        """Warn by name about everything this 1D read leaves behind.

        Two different losses, and the surface mesh is the one a reader most needs told:
        a file holding both topologies returns one of them, and the other half is not in
        this result. Beyond that, ``Mesh1d`` carries a topology and a CRS only, so
        node elevation, variables and global attributes have nowhere to go at all.

        Every warning in this package uses ``stacklevel=2``, which blames the frame that
        called into the driver. No constant can blame the user's own line: a direct
        ``driver.read()`` and a dispatched ``MeshDataset.read_file()`` are different
        depths, so a value tuned for one points inside the other.

        Args:
            parsed: The validated mesh about to become a network.
        """
        if parsed.faces is not None:
            warnings.warn(
                f"this file also holds a {parsed.mesh_name!r} surface mesh, which is "
                f"not in this result; read it with MeshDataset.read_file(path)",
                stacklevel=2,
            )
        dropped: list[str] = []
        if parsed.node_z is not None:
            dropped.append("node_z")
        dropped.extend(sorted(parsed.variables))
        if parsed.global_attributes:
            dropped.append("global_attributes")
        if not dropped:
            return
        warnings.warn(
            f"Mesh1d carries a topology and a CRS only, so {', '.join(dropped)} "
            f"could not be attached to this 1D mesh and "
            f"{'is' if len(dropped) == 1 else 'are'} not in the result",
            stacklevel=2,
        )

    def _build_data_variables(
        self, variables: dict[str, ParsedVariable], mesh_name: str
    ) -> dict[str, MeshVariable]:
        """Turn parsed data variables into ``MeshVariable`` objects.

        A per-step active mask on a variable becomes a sibling variable named
        ``<var>_active`` rather than being folded into the values as NaN, so the
        information survives and stays inspectable (design section 21.2).

        Split out of :meth:`_build_variables` so the results-only path can share it: a
        ``needs_mesh`` driver's ``read_data`` returns variables for a mesh it did not
        parse, so it has no :class:`ParsedMesh` to hand over, but it must build its
        variables -- and its active siblings -- exactly the way ``read`` does.

        Args:
            variables: The parsed variables, keyed by name.
            mesh_name: The mesh name every variable is built under.

        Returns:
            dict[str, MeshVariable]: The variables, plus one ``<var>_active`` sibling
                for each variable carrying an active mask.

        Raises:
            ValueError: If an active mask's ``<var>_active`` name is one the file
                already defines as a variable of its own, where one would silently
                replace the other.
        """
        built: dict[str, MeshVariable] = {}
        for var_name, parsed_var in variables.items():
            built[var_name] = self._build_variable(var_name, parsed_var, mesh_name)
            if parsed_var.active is not None:
                active_name = f"{var_name}_active"
                if active_name in variables:
                    raise ValueError(
                        f"the active mask of {var_name!r} would be attached as "
                        f"{active_name!r}, which this file already defines as a "
                        f"variable of its own"
                    )
                built[active_name] = MeshVariable(
                    name=active_name,
                    # The mask describes its parent's elements, so it lives where the
                    # parent lives, carries the parent's dimensions and -- enforced by
                    # `check_shapes` -- the parent's shape. Hardcoding "face" mislabelled
                    # it and gave it a shape that contradicted the location.
                    location=parsed_var.location,
                    mesh_name=mesh_name,
                    shape=tuple(np.shape(parsed_var.active)),
                    dimensions=_dimensions_for(parsed_var),
                    _data=np.asarray(parsed_var.active),
                )
        return built

    def _build_variables(
        self, parsed: ParsedMesh, name: str
    ) -> dict[str, MeshVariable]:
        """Turn parsed variables (and ``node_z``) into ``MeshVariable`` objects.

        The variables themselves go through :meth:`_build_data_variables`, which the
        results-only ``read_data`` path shares. ``node_z`` is handled here because only
        a parsed *mesh* carries it, and it becomes a node-located variable rather than a
        coordinate (design section 6).

        Args:
            parsed: The validated mesh carrying the variables.
            name: The mesh name every variable is built under.

        Returns:
            dict[str, MeshVariable]: The data variables, keyed by name.

        Raises:
            ValueError: If a synthesised name is already taken -- a variable whose
                active mask would be attached as ``<var>_active`` when the file defines
                ``<var>_active`` itself, or a parse carrying both a ``node_z``
                coordinate and a variable of that name. Either way one would silently
                replace the other.
        """
        built = self._build_data_variables(parsed.variables, name)
        if parsed.node_z is not None:
            if "node_z" in parsed.variables:
                raise ValueError(
                    "this file carries both a node_z coordinate and a variable named "
                    "'node_z'; the elevation would silently replace the variable"
                )
            built["node_z"] = MeshVariable(
                name="node_z",
                location="node",
                mesh_name=name,
                shape=(len(parsed.node_x),),
                _data=np.asarray(parsed.node_z, dtype=np.float64),
            )
        return built

    @staticmethod
    def _build_variable(
        var_name: str, parsed_var: ParsedVariable, name: str
    ) -> MeshVariable:
        """Build one ``MeshVariable`` from a :class:`ParsedVariable`.

        Raises:
            ValueError: If ``attributes`` carries a ``time_values`` or ``layer_values``
                entry of its own. Each key is set from the field of that name, so
                accepting both would let a driver silently publish a time or layer axis
                that contradicts the one the variable's dimensions were labelled from.
        """
        attributes: dict[str, Any] = dict(parsed_var.attributes)
        for reserved, source in (
            ("time_values", parsed_var.time_values),
            ("layer_values", parsed_var.layer_values),
        ):
            if reserved in attributes:
                raise ValueError(
                    f"variable {var_name!r} sets {reserved!r} in attributes, which is "
                    f"reserved: it is written from ParsedVariable.{reserved}, and two "
                    f"sources for one axis can disagree"
                )
            if source is not None:
                attributes[reserved] = np.asarray(source)
        dimensions = _dimensions_for(parsed_var)
        return MeshVariable(
            name=var_name,
            location=parsed_var.location,
            mesh_name=name,
            shape=tuple(parsed_var.shape),
            attributes=attributes,
            nodata=parsed_var.nodata,
            units=parsed_var.units,
            standard_name=parsed_var.standard_name,
            dimensions=dimensions,
            _data=parsed_var.values,
            _loader=parsed_var.loader,
        )
