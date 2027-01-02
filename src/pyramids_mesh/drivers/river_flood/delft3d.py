"""Deltares 1D network reader (task C1).

Delft3D FM / D-HYDRO writes its 1D hydrodynamic models as UGRID-1.0 NetCDF with the
Deltares extension. Such a file carries two one-dimensional topologies: a ``network`` of
branches (``network_node_x``/``network_node_y``, ``network_edge_nodes``, branch geometry)
and a ``mesh1d`` discretisation of computational nodes along those branches
(``mesh1d_node_x``/``mesh1d_node_y``, ``mesh1d_edge_nodes``, with a branch index and an
offset per node). A map file adds ``mesh1d_*`` result variables over ``time``.

This reader builds the ``mesh1d`` discretisation -- its nodes and its
``edge_node_connectivity`` -- because that is the computational network results live on.
When the file carries data on that discretisation (a per-node branch index and offset, or
``mesh1d_*`` results over time) the reader returns a
:class:`~pyramids.netcdf.ugrid.MeshDataset` wrapping a
:class:`~pyramids.netcdf.ugrid.Mesh1d`, so the data comes back rather than being dropped
(issue #134); a purely topological file returns a bare :class:`Mesh1d`. Most files store
the node geometry as a branch
index and an along-branch offset rather than explicit x/y; when explicit x/y is absent the
reader reads the branch geometry (the ``network``'s ``edge_geometry``) and derives the
node x/y through :func:`pyramids.netcdf.ugrid.place_nodes_on_network` -- the linear-
referencing primitive lives upstream, not in this driver (ADR-0005). Both topologies are
found by their ``cf_role``
attributes (``mesh_topology`` on the dummy topology variable, ``edge_node_connectivity``
on the edge table), never by a hard-coded name, so the two spelling conventions in the
wild (``network``/``mesh1d`` and ``network1d``/``mesh1d``) read the same way.

The same file's ``network`` branch layer reads as a
:class:`~pyramids.netcdf.ugrid.Network` when selected with ``mesh_name="network1d"``
(issue #135); a coupled 1D2D file reads whole as a
:class:`~pyramids.netcdf.ugrid.Mesh1d2d` (issue #133); and a 1D mesh writes back to
UGRID-1.0 NetCDF through ``MeshDataset.io.to_file(path, driver="delft3d-1d")`` (issue
#132). Each uses ``pyramids-core`` 0.84.0's own 1D read/write entry points -- the data
model and serialisation stay upstream (ADR-0005).

It is a hydrodynamic model's native format, so it belongs here (design section 1), read
through the NetCDF substrate the vendored GDAL already provides -- the same
multidimensional route the other NetCDF drivers use, with no declared ``netCDF4`` or
``h5py``. The topology dummy variables are scalar, which GDAL's default listing omits, so
the root group is listed with ``SHOW_ALL=YES`` to surface them.

A Deltares 1D file uses ``.nc`` and is not plain 2D UGRID, so ``read_file`` reaches this
driver through its NetCDF-suffix fallback (``pyramids-core`` 0.69.0).
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from osgeo import gdal
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import (
    MESH_DRIVER_API_VERSION,
    MeshDataset,
    place_nodes_on_network,
)

from pyramids_mesh._base import (
    BaseDriver,
    CoupledSurface,
    NetworkBranches,
    ParsedMesh,
    ParsedVariable,
)
from pyramids_mesh.drivers.river_flood.threedi import (
    _ThreeDiLoader,  # reopen-per-read lazy loader
)

# The cf_role tokens that identify the pieces of a UGRID topology.
_MESH_TOPOLOGY = "mesh_topology"
_MESH_TOPOLOGY_CONTACT = "mesh_topology_contact"
_FACE_NODE = "face_node_connectivity"
# pyramids-core's network1d writer tags the branch-id array with this cf_role (as a
# standalone variable) instead of a branch_id attribute on the topology.
_BRANCH_ID = "branch_id"

# The standard names a UGRID node-coordinate may carry, used to tell the x and y
# coordinates apart from the branch index and offset in the same node_coordinates list.
# `pyramids-core`'s CF writer tags a projected coordinate with the first spelling and a
# geographic one with the second; a CRS-less mesh carries no standard name and is told by
# its `axis` role instead (`_axis_of`, issue #267).
_X_STANDARD_NAMES = ("projection_x_coordinate", "longitude")
_Y_STANDARD_NAMES = ("projection_y_coordinate", "latitude")

# The option that makes GDAL list scalar (dimensionless) arrays too, so the topology
# dummy variables -- which carry the cf_role attributes -- are visible.
_SHOW_ALL = ["SHOW_ALL=YES"]


def _string_attr(array, name: str):
    """Return a GDAL MD-array attribute as a string, or ``None`` when absent.

    Args:
        array: The GDAL multidimensional array.
        name: The attribute name to read.

    Returns:
        str | None: The attribute's value as a string, or ``None``.
    """
    for attribute in array.GetAttributes():
        if attribute.GetName() == name:
            try:
                return str(attribute.Read())
            except RuntimeError:
                return None
    return None


def _axis_of(array) -> str | None:
    """Return `"X"` or `"Y"` for a horizontal node-coordinate array, else `None`.

    A node-coordinate names its horizontal role in one of two ways, depending on the CRS
    the file was written for. `pyramids-core`'s CF writer tags a projected coordinate with
    the `projection_x_coordinate` / `projection_y_coordinate` standard name, a geographic
    one with `longitude` / `latitude`, and -- for a mesh with no CRS -- writes only the
    `axis` role (`X` / `Y`) and no standard name. The `axis` attribute is trusted only when
    no standard name is present, so a branch index or offset carrying its own standard name
    is never mistaken for a coordinate (issue #267).

    Args:
        array: The GDAL multidimensional coordinate array.

    Returns:
        str | None: `"X"` or `"Y"` for a horizontal coordinate, otherwise `None`.
    """
    standard_name = _string_attr(array, "standard_name")
    if standard_name in _X_STANDARD_NAMES:
        return "X"
    if standard_name in _Y_STANDARD_NAMES:
        return "Y"
    axis = _string_attr(array, "axis") if standard_name is None else None
    return axis if axis in ("X", "Y") else None


def _attr_map(array) -> dict:
    """Return every attribute of a GDAL MD-array as a ``name -> value`` mapping.

    Args:
        array: The GDAL multidimensional array.

    Returns:
        dict: The array's attributes, each read to its native Python value; an
            attribute that fails to read is omitted.
    """
    attributes: dict = {}
    for attribute in array.GetAttributes():
        try:
            attributes[attribute.GetName()] = attribute.Read()
        except RuntimeError:
            continue
    return attributes


def _fill_value(array):
    """Return a result array's declared no-data value, or ``None``.

    Args:
        array: The GDAL multidimensional array.

    Returns:
        float | None: ``_FillValue`` or ``missing_value`` when declared, else ``None`` --
            the Deltares format declares no sentinel of its own to fall back to.
    """
    attributes = {a.GetName(): a for a in array.GetAttributes()}
    for name in ("_FillValue", "missing_value"):
        attribute = attributes.get(name)
        if attribute is not None:
            try:
                return float(np.asarray(attribute.Read()).ravel()[0])
            except (RuntimeError, ValueError, TypeError, IndexError):
                pass
    return None


class DeltaresNetworkDriver(BaseDriver):
    """Reader for Delft3D FM / D-HYDRO 1D network UGRID NetCDF.

    The driver builds the ``mesh1d`` discretisation: its nodes come from the node x/y
    coordinates and its edges from the ``edge_node_connectivity`` table (re-based to 0 if
    the file is 1-based, the base kept for a writer). When the discretisation stores no
    explicit node x/y -- the common
    D-HYDRO shape, where nodes are a branch index plus an along-branch offset -- the driver
    reads the network's branch geometry and derives the x/y through
    :func:`pyramids.netcdf.ugrid.place_nodes_on_network` (the linear-referencing primitive
    is upstream, not reimplemented here). The per-node branch index and offset, and every
    ``mesh1d_*`` result variable over ``time``, are parsed as node-located or edge-located
    variables.

    Both topologies are discovered by their ``cf_role`` attributes rather than by name,
    so a file spelling the network ``network`` or ``network1d`` reads identically. The
    discretisation is told from the bare network by its ``coordinate_space`` attribute,
    which only the discretisation carries.

    A file that carries data on the discretisation -- the per-node branch index and
    offset, or ``mesh1d_*`` results over time -- comes back as a
    :class:`~pyramids.netcdf.ugrid.MeshDataset` wrapping that :class:`Mesh1d`, so the data
    rides home rather than being dropped (issue #134); it is read through
    :meth:`~pyramids.netcdf.ugrid.MeshDataset.read_file`. A purely topological file -- node
    geometry and edges, nothing else -- still reads as a bare :class:`Mesh1d` through
    :meth:`~pyramids.netcdf.ugrid.Mesh1d.read_file`.

    Beyond the discretisation, three topologies/directions are reachable (each delegating
    its data model and serialisation to ``pyramids-core`` 0.84.0, ADR-0005):

        - **The ``network1d`` branch layer** -- the branches as polylines, their ids and
          declared per-branch lengths -- reads as a :class:`~pyramids.netcdf.ugrid.Network`
          by selecting it: ``Network.read_file(path, driver="delft3d-1d",
          mesh_name="network1d")`` (issue #135).
        - **A combined 1D2D file** -- a 1D network, a 2D surface and the ``link1d2d``
          contacts coupling them -- is claimed by ``can_open`` and reads whole as a
          :class:`~pyramids.netcdf.ugrid.Mesh1d2d` through
          :meth:`~pyramids.netcdf.ugrid.Mesh1d2d.read_file` (issue #133).
        - **Writing**: ``MeshDataset.io.to_file(path, driver="delft3d-1d")`` writes the 1D
          mesh back to UGRID-1.0 NetCDF through pyramids-core's own 1D writer (issue #132).

    Documented behaviour:
        - **Edge indices honour the file's ``start_index``.** A 1-based table is re-based
          to 0 and the base recorded for the writer.
        - A combined 1D2D file reads as a :class:`~pyramids.netcdf.ugrid.Mesh1d2d`, so
          ``MeshDataset.read_file`` / ``Mesh1d.read_file`` on it report the mismatch and
          point at ``Mesh1d2d.read_file``; its halves are then ``mesh1d2d.mesh1d`` /
          ``.mesh2d``.
        - Result values are lazy: the loader reopens the file per read, closing over a path.
        - The CRS comes from the file's EPSG code when it declares one, else ``None``.

    Example:
        Read a Deltares 1D map file (shown, not run as a doctest -- it needs a real
        NetCDF file). A map file carries results, so it is a dataset::

            from pyramids.netcdf.ugrid import MeshDataset

            ds = MeshDataset.read_file("FlowFM_map.nc", driver="delft3d-1d")
            print(ds.n_node, ds.n_edge)
            print(ds["mesh1d_s1"].shape)          # water level over time
    """

    name = "delft3d-1d"
    long_name = "Delft3D FM / D-HYDRO 1D network"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset(
        {
            "read_mesh",
            "read_data",
            "lazy_data",
            "multi_mesh",
            "write_mesh",
            "write_data",
        }
    )

    @property
    def _default_mesh_name(self) -> str:
        """The discretisation topology, read when no ``mesh_name`` is given."""
        return "mesh1d"

    def write(self, dataset: MeshDataset, path: str, **options: object) -> None:
        """Write a 1D mesh back to UGRID-1.0 NetCDF (issue #132).

        The driver is no longer read-only: it declares ``write_mesh`` / ``write_data`` and
        ``MeshDataset.io.to_file(path, driver="delft3d-1d")`` reaches here. Serialising a 1D
        topology -- the node geometry, the ``edge_node_connectivity`` and the CRS, with the
        per-node branch index/offset and any ``mesh1d_*`` results carried as node/edge
        variables -- is pyramids-core's own UGRID-1.0 writer (pyramids-core 0.84.0 #1700).
        Per ADR-0005 this delegates to that writer rather than emitting NetCDF itself. A
        file written here re-reads through the driver with its topology and CRS intact --
        :meth:`_crs` recognises the ``crs_wkt`` the writer records.

        Args:
            dataset: The 1D :class:`~pyramids.netcdf.ugrid.MeshDataset` to write.
            path: The output ``.nc`` path.
            **options: Forwarded verbatim to pyramids-core's writer
                (:meth:`~pyramids.netcdf.ugrid.MeshDataset.io.to_file`), so a caller's
                write options reach it unchanged.
        """
        dataset.io.to_file(str(path), **options)

    def mesh_names(self, path: str) -> list[str]:
        """List the topologies a caller may select with ``mesh_name``.

        A Deltares 1D file carries two 1D topologies: the ``mesh1d`` discretisation (the
        computational nodes, read by default into a ``Mesh1d`` / ``MeshDataset``) and the
        ``network1d`` branch layer (the branches as polylines, read into a
        :class:`~pyramids.netcdf.ugrid.Network` through ``Network.read_file`` -- issue
        #135). Both are offered so either is reachable through its own read entry point.

        Args:
            path: The file; the two topologies are a fixed property of the format.

        Returns:
            list[str]: ``["mesh1d", "network1d"]`` -- the discretisation and the branch
                layer, the names ``read``'s ``mesh_name`` accepts.
        """
        return [self._default_mesh_name, self.network_mesh_name]

    def _sniff(self, path: str) -> bool:
        """Report whether the file is a Deltares 1D network, by its cf_role topologies.

        Claims a file carrying a one-dimensional ``mesh_topology`` in two cases: a pure-1D
        file (a 1D topology and no 2D ``face_node_connectivity``), and a coupled **1D2D**
        file (a 1D topology, a 2D mesh, and a ``mesh_topology_contact`` linking them -- read
        as a ``Mesh1d2d``, issue #133). A plain 2D UGRID file (2D faces, no 1D topology) is
        still declined to the built-in reader, as is a 2D file with no contacts. A 3Di or
        TUFLOW FV ``.nc`` has no ``mesh_topology`` variable at all and so is declined.
        Opening a non-NetCDF file raises inside GDAL and is reported as "not Deltares 1D"
        rather than propagated.

        Args:
            path: The file to inspect.

        Returns:
            bool: ``True`` for a pure-1D file, or a 1D topology coupled to a 2D mesh by
                contacts; ``False`` for a plain 2D file or one with no 1D topology.
        """
        with gdal.ExceptionMgr(useExceptions=True):
            try:
                dataset = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER | gdal.OF_READONLY)
            except RuntimeError:
                return False
            try:
                root = dataset.GetRootGroup()
                topologies = _topology_variables(root)
                has_contacts = _contact_topology(root) is not None
            finally:
                dataset.Close()
        has_1d = any(_topology_dimension(attrs) == 1 for attrs in topologies.values())
        has_2d_faces = any(
            _topology_dimension(attrs) == 2 and _FACE_NODE in attrs
            for attrs in topologies.values()
        )
        # A 1D file is claimed; a 2D file is claimed only when contacts couple it to the
        # 1D topology (a 1D2D model). A plain 2D file (2D faces, no contacts) is declined.
        return has_1d and (not has_2d_faces or has_contacts)

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        """Read a Deltares 1D file's ``mesh1d`` discretisation into a :class:`ParsedMesh`.

        Args:
            path: The Deltares 1D ``.nc`` file.
            lazy: When ``True``, leave each result variable behind a loader.

        Returns:
            ParsedMesh: The 1D network, the per-node branch index and offset, and the
                ``mesh1d_*`` result variables.

        Raises:
            FileFormatNotSupportedError: If the file carries no 1D ``mesh_topology``.
        """
        return _DeltaresReader(path, lazy=lazy).build()


def _topology_variables(group) -> dict:
    """Return every ``mesh_topology`` dummy variable in the group, by name.

    The topology variables are scalar, so the group is listed with ``SHOW_ALL=YES`` to
    surface them; each is read for its ``cf_role`` and only the ``mesh_topology`` ones are
    kept.

    Args:
        group: The NetCDF root group.

    Returns:
        dict: ``topology name -> attribute mapping`` for each ``mesh_topology`` variable.
    """
    topologies: dict = {}
    for name in group.GetMDArrayNames(_SHOW_ALL):
        attributes = _attr_map(group.OpenMDArray(name))
        if _as_str(attributes.get("cf_role")) == _MESH_TOPOLOGY:
            topologies[name] = attributes
    return topologies


def _branch_id_variable(group, network_name: str) -> str | None:
    """Return the branch-id array pyramids-core's ``network1d`` writer emits, or ``None``.

    That writer tags the ids with ``cf_role: branch_id`` on a standalone variable rather
    than naming them through a ``branch_id`` attribute on the topology. The conventional
    ``<network>_branch_id`` name is preferred so the right array is chosen when a file
    carries more than one; otherwise the first variable with that ``cf_role`` is used.

    Args:
        group: The NetCDF root group.
        network_name: The branch-network topology's name.

    Returns:
        str | None: The branch-id variable's name, or ``None`` when none is tagged.
    """
    preferred = f"{network_name}_branch_id"
    fallback = None
    for name in group.GetMDArrayNames(_SHOW_ALL):
        if _as_str(_attr_map(group.OpenMDArray(name)).get("cf_role")) == _BRANCH_ID:
            if name == preferred:
                return name
            if fallback is None:
                fallback = name
    return fallback


def _contact_topology(group) -> tuple[str, dict] | None:
    """Return the ``mesh_topology_contact`` variable's name and attributes, or ``None``.

    A coupled 1D2D model carries a ``link1d2d`` / ``contacts`` variable whose ``cf_role``
    is ``mesh_topology_contact``; its data is the ``(n_contact, 2)`` index table linking
    1D nodes to 2D faces, and its ``contact`` attribute orders the two columns. A file
    with no such variable is not a coupled model.

    Args:
        group: The NetCDF root group.

    Returns:
        tuple[str, dict] | None: The contact variable's name and attribute mapping, or
            ``None`` when the file declares no contact topology.
    """
    for name in group.GetMDArrayNames(_SHOW_ALL):
        attributes = _attr_map(group.OpenMDArray(name))
        if _as_str(attributes.get("cf_role")) == _MESH_TOPOLOGY_CONTACT:
            return name, attributes
    return None


def _contact_mesh_order(spec) -> list:
    """Return the mesh names a contact's ``contact`` attribute lists, in column order.

    A ``mesh_topology_contact`` orders its two index columns by its ``contact`` attribute,
    for example ``"mesh1d: node Mesh2d: face"`` -> ``["mesh1d", "Mesh2d"]``. The mesh names
    are the tokens ending in a colon, in the order they appear.

    Args:
        spec: The ``contact`` attribute value, or ``None``.

    Returns:
        list: The mesh names in column order, or an empty list when the attribute is
            absent.
    """
    if spec is None:
        return []
    return [token[:-1] for token in str(spec).split() if token.endswith(":")]


def _topology_dimension(attributes: dict) -> int:
    """Return a topology's ``topology_dimension`` as an int, or ``0`` when absent."""
    value = attributes.get("topology_dimension")
    if value is None:
        return 0
    try:
        return int(np.asarray(value).ravel()[0])
    except (ValueError, TypeError, IndexError):
        return 0


def _as_str(value):
    """Return a GDAL attribute value as a plain string, or ``None``."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else None
    return str(value)


class DHydro1dDriver(DeltaresNetworkDriver):
    """The same Delft3D FM 1D reader, registered under the D-HYDRO name.

    Delft3D FM and the D-HYDRO Suite are the same software under two names, both of which
    write this 1D-network UGRID file, so the reader is exposed under both ``delft3d-1d``
    (the base class) and ``dhydro-1d`` (this alias). Behaviour is identical; only the
    ``name`` a caller passes to ``driver=`` differs.
    """

    name = "dhydro-1d"
    long_name = "D-HYDRO / Delft3D FM 1D network"


class _DeltaresReader:
    """One Deltares 1D file: build the ``mesh1d`` network and its variables."""

    def __init__(self, path: str, *, lazy: bool) -> None:
        self.path = path
        self.lazy = lazy

    def build(self) -> ParsedMesh:
        """Open the file and assemble the 1D network and its variables.

        Returns:
            ParsedMesh: The ``mesh1d`` network with its node and result variables.

        Raises:
            FileFormatNotSupportedError: If the file carries no 1D ``mesh_topology``, or
                if it is openable but malformed -- an attribute naming a UGRID array
                (a ``node_coordinates`` entry, ``edge_geometry``, ``node_count``, a
                connectivity) that the file does not actually contain. GDAL raises
                ``RuntimeError`` for such a dangling reference; it is translated here so a
                file the driver cannot read is declined, never thrown as a raw GDAL error.
        """
        with gdal.ExceptionMgr(useExceptions=True):
            dataset = gdal.OpenEx(self.path, gdal.OF_MULTIDIM_RASTER | gdal.OF_READONLY)
            try:
                group = dataset.GetRootGroup()
                topo_name, topo = self._discretisation(group)
                node_x, node_y = self._node_coordinates(group, topo_name, topo)
                edges, start_index = self._edges(group, topo)
                variables = self._node_attribute_variables(group, topo)
                variables.update(self._result_variables(group, topo_name))
                crs = self._crs(group)
                network_branches = self._network_layer(group, topo)
                coupled = self._coupled_surface(group, topo_name)
                source = _string_attr(group, "source") or "Deltares 1D network"
            except FileFormatNotSupportedError:
                raise
            except RuntimeError as error:
                raise FileFormatNotSupportedError(
                    f"{self.path!r} is not a readable Deltares 1D network: {error}"
                ) from error
            finally:
                dataset.Close()
        return ParsedMesh(
            node_x=node_x,
            node_y=node_y,
            edges=edges,
            fill_value=-1,
            start_index=start_index,
            # The file's own base is recorded so a writer re-emits the same numbering.
            original_start_index=start_index,
            crs=crs,
            variables=variables,
            global_attributes={"source": source},
            topology_dimension=1,
            mesh_name=topo_name,
            network_branches=network_branches,
            coupled=coupled,
        )

    def _discretisation(self, group) -> tuple[str, dict]:
        """Return the ``mesh1d`` discretisation topology's name and attributes.

        The discretisation is the 1D ``mesh_topology`` carrying a ``coordinate_space``
        attribute -- the one whose nodes are positioned inside a network's coordinate
        space. A file with a single 1D topology and no such marker falls back to that
        one.

        Raises:
            FileFormatNotSupportedError: If no 1D ``mesh_topology`` is present.
        """
        topologies = _topology_variables(group)
        one_d = {
            name: attrs
            for name, attrs in topologies.items()
            if _topology_dimension(attrs) == 1
        }
        if not one_d:
            raise FileFormatNotSupportedError(
                f"{self.path!r} is not a Deltares 1D network: no 1D mesh_topology"
            )
        for name, attrs in one_d.items():
            if attrs.get("coordinate_space") is not None:
                return name, attrs
        name = next(iter(one_d))
        return name, one_d[name]

    def _node_coordinates(
        self, group, topo_name: str, topo: dict
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the discretisation's node x and y coordinates.

        A `mesh1d` discretisation positions its nodes in one of two ways, and modern
        Delft3D FM / D-HYDRO files use the second far more often than the first:

        1. **Explicit x/y.** The `node_coordinates` attribute lists an x and a y array,
           told from the branch index and offset in the same list by their horizontal axis
           (`_axis_of`: a projected or geographic x/y standard name, or -- on a CRS-less
           file -- an `axis` role).
        2. **Branch + offset.** The `node_coordinates` attribute lists only a branch
           index and an along-branch offset; the x/y must be reconstructed by linear
           referencing each node's offset along its branch's polyline geometry, which the
           coordinate-space `network` carries (`edge_geometry`).

        Three sources are tried in order of fidelity: the x/y named by the topology
        (case 1); failing that, explicit `<mesh1d>_node_x` / `_node_y` arrays that are
        present in the file but not referenced by `node_coordinates` (a common D-HYDRO
        shape); failing that, reconstruction from the branch index and offset (case 2).

        Args:
            group: The NetCDF root group.
            topo_name: The discretisation topology's name, used to find its sibling
                node-coordinate arrays.
            topo: The discretisation topology's attribute mapping.

        Returns:
            tuple[np.ndarray, np.ndarray]: The node x and y coordinates.

        Raises:
            FileFormatNotSupportedError: If no x/y is named, none is present as sibling
                arrays, and none can be reconstructed from the branch geometry.
        """
        names = _split(topo.get("node_coordinates"))
        node_x, node_y = _xy_by_axis(group, names)
        if node_x is not None and node_y is not None:
            return node_x, node_y
        node_x, node_y = self._xy_from_sibling_arrays(group, topo_name)
        if node_x is not None and node_y is not None:
            return node_x, node_y
        reconstructed = self._reconstruct_node_coordinates(group, topo, names)
        if reconstructed is not None:
            return reconstructed
        raise FileFormatNotSupportedError(
            f"{self.path!r} mesh1d topology has no x/y node coordinates in {names!r}, "
            f"no sibling {topo_name}_node_x/_node_y arrays, and none could be "
            f"reconstructed from the network branch geometry"
        )

    def _xy_from_sibling_arrays(self, group, topo_name: str):
        """Return explicit node x/y arrays present in the file but not named by the topology.

        D-HYDRO often writes `<mesh1d>_node_x` / `_node_y` alongside a
        `node_coordinates` attribute that references only the branch index and offset.
        When present, those arrays are the authoritative node geometry and are preferred
        over reconstruction. Only node arrays belonging to the discretisation are
        considered -- an array is matched by its horizontal axis (`_axis_of`: a projected
        or geographic x/y standard name, or an `axis` role on a CRS-less file), a name
        beginning with the topology's own name and an underscore (so a sibling topology
        such as `mesh1d2d` is not matched), and a `node` role in the name (so an edge
        or face coordinate is never mistaken for a node one).

        Args:
            group: The NetCDF root group.
            topo_name: The discretisation topology's name (the array-name prefix).

        Returns:
            tuple[np.ndarray | None, np.ndarray | None]: The x and y arrays, or
                `(None, None)` when either is absent.
        """
        node_x = node_y = None
        for name in group.GetMDArrayNames(_SHOW_ALL):
            if not name.startswith(f"{topo_name}_") or "node" not in name:
                continue
            array = group.OpenMDArray(name)
            axis = _axis_of(array)
            if axis == "X" and node_x is None:
                node_x = np.asarray(array.ReadAsArray(), np.float64)
            elif axis == "Y" and node_y is None:
                node_y = np.asarray(array.ReadAsArray(), np.float64)
        if node_x is None or node_y is None:
            return None, None
        return node_x, node_y

    def _reconstruct_node_coordinates(self, group, topo: dict, names: list):
        """Reconstruct node x/y by linear referencing along the network branch geometry.

        Each node is given as a branch index (``mesh1d_node_branch`` /
        ``mesh1d_node_branch_id``) and an along-branch distance
        (``mesh1d_node_offset`` / ``mesh1d_node_branch_offset``). The branch index is
        re-based to 0 with the array's ``start_index``; the offset is a chainage along the
        branch. The coordinate-space ``network`` named by the topology's
        ``coordinate_space`` carries the branch polylines through its ``edge_geometry`` and
        a per-branch declared length (``edge_length``). This method only reads those raw
        arrays; the node x/y is derived by
        :func:`~pyramids.netcdf.ugrid.place_nodes_on_network`, the linear-referencing
        primitive -- the coordinate derivation is owned by pyramids, not duplicated here
        (ADR-0005).

        Args:
            group: The NetCDF root group.
            topo: The discretisation topology's attribute mapping.
            names: The topology's ``node_coordinates`` entries (branch and offset arrays).

        Returns:
            tuple[np.ndarray, np.ndarray] | None: The reconstructed node x and y, or
                ``None`` when the file carries no coordinate space, no branch/offset pair,
                or no usable branch geometry (including a dangling array reference).

        Raises:
            FileFormatNotSupportedError: The branch geometry is present but cannot be
                resolved -- a non-numeric or mis-shaped branch/offset/geometry array, or
                :func:`~pyramids.netcdf.ugrid.place_nodes_on_network` rejecting it
                (mismatched lengths, an out-of-range or fractional branch index, a
                non-tiling vertex count, a non-finite value, ...). The underlying cause is
                chained so the real reason is not lost, and no raw ``ValueError`` /
                ``TypeError`` escapes the driver's decline contract.
        """
        coordinate_space = _as_str(topo.get("coordinate_space"))
        if coordinate_space is None:
            return None
        try:
            branch_name, offset_name = _branch_offset_names(group, names)
            if branch_name is None or offset_name is None:
                return None
            branch_array = group.OpenMDArray(branch_name)
            # No int cast here: the branch index is handed to place_nodes_on_network as
            # read (minus the file's start_index), so its _coerce_branch_index_to_int64
            # guard can reject a fractional/non-finite index rather than the driver
            # silently truncating it to a wrong branch.
            branch = np.asarray(branch_array.ReadAsArray()) - self._start_index(
                branch_array
            )
            offset = np.asarray(
                group.OpenMDArray(offset_name).ReadAsArray(), np.float64
            )
            geometry = _network_branch_geometry(group, coordinate_space)
            if geometry is None:
                return None
            geom_x, geom_y, vertices_per_branch, edge_length = geometry
            # The derivation is owned by pyramids (ADR-0005); the driver only reads the raw
            # arrays and hands them to the linear-referencing primitive.
            return place_nodes_on_network(
                branch, offset, geom_x, geom_y, vertices_per_branch, edge_length
            )
        except RuntimeError:
            # A dangling reference (an array named but absent) makes the file unreadable;
            # decline with the generic message so build() reports it.
            return None
        except (ValueError, TypeError) as error:
            # Malformed branch+offset data: a non-numeric / mis-shaped coordinate array, or
            # place_nodes_on_network rejecting the geometry. Decline with the cause chained
            # rather than leaking a raw error, honouring the driver's decline contract.
            # (place_nodes_on_network documents a ValueError-only contract for bad input;
            # TypeError guards a non-numeric array that fails arithmetic before the
            # primitive sees it. A future non-ValueError from the primitive would fall to
            # the RuntimeError clause or escape, so this coupling is deliberate.)
            raise FileFormatNotSupportedError(
                f"{self.path!r} has branch+offset mesh1d geometry that could not be "
                f"resolved to coordinates: {error}"
            ) from error

    def _network_layer(self, group, topo: dict) -> NetworkBranches | None:
        """Read the ``network1d`` branch layer, or ``None`` when the file has none.

        The discretisation's ``coordinate_space`` names the branch network. Its branch
        polylines, per-branch vertex count and declared length come from
        :func:`_network_branch_geometry` -- the same raw arrays the node-coordinate
        reconstruction reads -- and the branch identifiers from the network topology's
        ``branch_id`` attribute or pyramids-core's ``cf_role: branch_id`` variable
        (see :meth:`_branch_ids`). These are carried on a
        :class:`~pyramids_mesh._base.NetworkBranches` so
        :meth:`~pyramids_mesh._base.BaseDriver._construct_network_layer` can build a
        :class:`~pyramids.netcdf.ugrid.Network` (issue #135); the branch data model itself
        is pyramids-core's (ADR-0005). A read that raises inside GDAL for a dangling
        reference is left to :meth:`build`, which translates it into a decline.

        Args:
            group: The NetCDF root group.
            topo: The discretisation topology's attribute mapping.

        Returns:
            NetworkBranches | None: The parsed branch layer, or ``None`` when the file
                declares no coordinate-space network or no usable branch geometry.
        """
        coordinate_space = _as_str(topo.get("coordinate_space"))
        if coordinate_space is None:
            return None
        geometry = _network_branch_geometry(group, coordinate_space)
        if geometry is None:
            return None
        geom_x, geom_y, vertices_per_branch, edge_length = geometry
        branch_ids = self._branch_ids(
            group, coordinate_space, vertices_per_branch.shape[0]
        )
        return NetworkBranches(
            branch_ids=branch_ids,
            geom_x=geom_x,
            geom_y=geom_y,
            vertices_per_branch=vertices_per_branch,
            edge_length=edge_length,
        )

    def _branch_ids(self, group, network_name: str, branch_count: int) -> np.ndarray:
        """Return the network's branch identifiers, or positional ids as a fallback.

        The network topology's ``branch_id`` attribute names a string array of one
        identifier per branch, defining branch order. Deltares ``*_net.nc`` files use that
        attribute; pyramids-core's own ``network1d`` writer instead emits the ids as a
        standalone variable tagged ``cf_role: branch_id`` (named ``<network>_branch_id``)
        with no pointer on the topology, so both conventions are accepted and a 1D model
        written through the driver round-trips its ids. When neither is present, unreadable,
        or does not have one entry per branch, positional ids ``"0"`` .. ``"n-1"`` are
        synthesised so a :class:`~pyramids.netcdf.ugrid.Network` can still be built -- the
        identifiers are labels, not geometry.

        Args:
            group: The NetCDF root group.
            network_name: The branch-network topology's name.
            branch_count: The number of branches the geometry describes.

        Returns:
            np.ndarray: One identifier per branch, shape ``(branch_count,)``.
        """
        network = _topology_variables(group).get(network_name)
        name = _as_str(network.get("branch_id")) if network else None
        if name is None:
            name = _branch_id_variable(group, network_name)
        if name is not None:
            try:
                values = group.OpenMDArray(name).Read()
            except RuntimeError:
                values = None
            if values is not None and len(values) == branch_count:
                return np.array([str(value).strip() for value in values])
        return np.array([str(index) for index in range(branch_count)])

    def _coupled_surface(self, group, topo_name: str) -> CoupledSurface | None:
        """Read the 2D surface and 1D-2D contacts of a coupled model, or ``None`` (#133).

        A coupled 1D2D file carries a 2D ``mesh_topology`` and a
        ``mesh_topology_contact`` linking 1D nodes to 2D faces. Both are read -- the 2D
        node geometry and face-node connectivity, and the contact index table -- and
        returned on a :class:`~pyramids_mesh._base.CoupledSurface` so
        :meth:`~pyramids_mesh._base.BaseDriver._construct_mesh1d2d` can build the
        :class:`~pyramids.netcdf.ugrid.Mesh1d2d`. A pure-1D file (no contact topology or
        no 2D mesh) returns ``None`` and reads as a 1D network as before.

        Args:
            group: The NetCDF root group.
            topo_name: The 1D discretisation topology's name, used to decide which contact
                column indexes the 1D mesh.

        Returns:
            CoupledSurface | None: The 2D half and contacts, or ``None`` for a pure-1D
                file.
        """
        contact = _contact_topology(group)
        if contact is None:
            return None
        surface = self._two_d_mesh(group)
        if surface is None:
            return None
        node_x, node_y, faces, fill_value, start_index = surface
        contact_1d_node, contact_2d_face, contact_ids = self._contacts(
            group, contact, topo_name
        )
        return CoupledSurface(
            node_x=node_x,
            node_y=node_y,
            faces=faces,
            contact_1d_node=contact_1d_node,
            contact_2d_face=contact_2d_face,
            fill_value=fill_value,
            start_index=start_index,
            contact_ids=contact_ids,
        )

    def _two_d_mesh(self, group):
        """Return the 2D mesh's node x/y, face connectivity, fill value and start index.

        Picks the 2D ``mesh_topology`` carrying a ``face_node_connectivity``. Its node x
        and y are taken by their ``projection_x``/``projection_y`` standard name, falling
        back to the first two ``node_coordinates`` entries in declared order.

        Args:
            group: The NetCDF root group.

        Returns:
            tuple | None: ``(node_x, node_y, faces, fill_value, start_index)``, or ``None``
                when no 2D face topology is present.
        """
        for attrs in _topology_variables(group).values():
            if _topology_dimension(attrs) != 2 or _FACE_NODE not in attrs:
                continue
            coordinate_names = _split(attrs.get("node_coordinates"))
            if len(coordinate_names) < 2:
                return None
            # The guarded picker returns None when only one axis is identified, rather
            # than risk swapping x and y (the same guard _geometry_vertex_xy applies to
            # branch vertices); a 2D mesh we cannot orient confidently is left unread.
            node_xy = _geometry_vertex_xy(group, coordinate_names)
            if node_xy is None:
                return None
            node_x, node_y = node_xy
            face_array = group.OpenMDArray(_as_str(attrs.get(_FACE_NODE)))
            faces = np.asarray(face_array.ReadAsArray())
            fill = _fill_value(face_array)
            fill_value = -1 if fill is None else int(fill)
            return node_x, node_y, faces, fill_value, self._start_index(face_array)
        return None

    def _contacts(self, group, contact: tuple[str, dict], topo_name: str):
        """Return the per-contact 1D-node and 2D-face indices and optional ids (#133).

        The contact variable's ``(n_contact, 2)`` index table has one column per mesh; its
        ``contact`` attribute (for example ``"mesh1d: node Mesh2d: face"``) names the two
        meshes in column order. The column naming the 1D discretisation (``topo_name``)
        becomes the 1D-node index and the other the 2D-face index, so the two are never
        swapped; when the attribute names neither, the UGRID convention of 1D-first is
        used.

        Args:
            group: The NetCDF root group.
            contact: The contact variable's name and attribute mapping.
            topo_name: The 1D discretisation topology's name.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray | None]: The 1D-node indices, the
                2D-face indices, and per-contact ids (or ``None`` when none are declared).
        """
        name, attributes = contact
        array = group.OpenMDArray(name)
        data = np.asarray(array.ReadAsArray())
        meshes = _contact_mesh_order(_as_str(attributes.get("contact")))
        one_d_column = meshes.index(topo_name) if topo_name in meshes else 0
        # Re-base the contact indices to 0 by the contact variable's own start_index
        # (a D-Flow FM `links` table is 1-based), mirroring how the 2D faces and the 1D
        # edges are re-based elsewhere. pyramids-core's Mesh1d2d expects 0-based node /
        # face indices; passing the raw 1-based values makes `_validate` reject the top
        # index (e.g. a 296-node mesh1d sees a contact_1d_node of 296, outside [0, 295]).
        start = self._start_index(array)
        contact_1d_node = np.asarray(data[:, one_d_column]) - start
        contact_2d_face = np.asarray(data[:, 1 - one_d_column]) - start
        contact_ids = self._contact_ids(group, attributes, data.shape[0])
        return contact_1d_node, contact_2d_face, contact_ids

    def _contact_ids(self, group, attributes: dict, count: int) -> np.ndarray | None:
        """Return per-contact identifiers, or ``None`` when absent or unreadable.

        An attribute on the contact variable names a string array of one id per contact.
        Two spellings occur in the wild and both are accepted: Deltares / D-HYDRO
        ``*_net.nc`` files write ``contact_id`` (singular), while
        :meth:`pyramids.netcdf.ugrid.Mesh1d2d.to_file` writes ``contact_ids`` (plural,
        pyramids-core >=0.86.0) -- so a coupled model round-trips through the driver with
        its ids intact. The singular spelling wins when both are present. The array is
        carried only when present, readable and one-per-contact; anything else yields
        ``None`` (the positional index is then used in exports). Ids are labels, so a
        missing or odd array never fails the read.

        Args:
            group: The NetCDF root group.
            attributes: The contact variable's attribute mapping.
            count: The number of contacts the index table holds.

        Returns:
            np.ndarray | None: One id per contact, or ``None``.
        """
        id_name = _as_str(attributes.get("contact_id")) or _as_str(
            attributes.get("contact_ids")
        )
        if id_name is None:
            return None
        try:
            values = group.OpenMDArray(id_name).Read()
        except RuntimeError:
            return None
        if values is None or len(values) != count:
            return None
        return np.array([str(value).strip() for value in values])

    def _edges(self, group, topo: dict) -> tuple[np.ndarray, int]:
        """Return the discretisation's edge-node connectivity and its start index.

        Raises:
            FileFormatNotSupportedError: If the topology names no edge connectivity.
        """
        connectivity = _as_str(topo.get("edge_node_connectivity"))
        if connectivity is None:
            raise FileFormatNotSupportedError(
                f"{self.path!r} mesh1d topology declares no edge_node_connectivity"
            )
        array = group.OpenMDArray(connectivity)
        edges = np.asarray(array.ReadAsArray(), np.int64)
        start_index = self._start_index(array)
        return edges, start_index

    @staticmethod
    def _start_index(array) -> int:
        """Return a connectivity array's ``start_index``, defaulting to ``0``."""
        value = _attr_map(array).get("start_index")
        if value is None:
            return 0
        try:
            return int(np.asarray(value).ravel()[0])
        except (ValueError, TypeError, IndexError):
            return 0

    def _node_attribute_variables(self, group, topo: dict) -> dict:
        """Carry the per-node branch index and offset as eager node variables.

        Every ``node_coordinates`` entry that is not the x or y geometry -- the branch
        index and the along-branch offset -- becomes a node-located variable, so the
        position of each computational node within its branch is preserved. They are
        small and static, so they are read eagerly rather than deferred.

        Args:
            group: The NetCDF root group.
            topo: The discretisation topology's attribute mapping.

        Returns:
            dict: One eager node :class:`ParsedVariable` per non-geometry node
                coordinate, keyed by its array name.
        """
        variables: dict = {}
        for name in _split(topo.get("node_coordinates")):
            array = group.OpenMDArray(name)
            if _axis_of(array) is not None:
                continue
            standard_name = _string_attr(array, "standard_name")
            values = np.asarray(array.ReadAsArray())
            variables[name] = ParsedVariable(
                location="node",
                shape=values.shape,
                values=values,
                standard_name=standard_name,
                units=_string_attr(array, "units"),
            )
        return variables

    def _result_variables(self, group, topo_name: str) -> dict:
        """Build a variable for each ``mesh1d_*`` result on the discretisation.

        A result array declares which topology it belongs to with a ``mesh`` attribute
        and which location with a ``location`` attribute; an array whose ``mesh`` is the
        discretisation and whose ``location`` is ``node`` or ``edge`` becomes a variable.
        A temporal result carries the ``time`` coordinate; a static one (bed level, cell
        area) carries none.

        Args:
            group: The NetCDF root group.
            topo_name: The discretisation topology's name, matched against ``mesh``.

        Returns:
            dict: One :class:`ParsedVariable` per result array, keyed by its name.
        """
        variables: dict = {}
        times_cache: dict = {}
        for name in sorted(group.GetMDArrayNames()):
            array = group.OpenMDArray(name)
            attributes = _attr_map(array)
            if _as_str(attributes.get("mesh")) != topo_name:
                continue
            location = _as_str(attributes.get("location"))
            if location not in ("node", "edge"):
                continue
            dimensions = [d.GetName() for d in array.GetDimensions()]
            shape = tuple(d.GetSize() for d in array.GetDimensions())
            times = self._times(group, dimensions, times_cache)
            loader = _ThreeDiLoader(self.path, name)
            variables[name] = ParsedVariable(
                location=location,
                shape=shape,
                loader=loader if self.lazy else None,
                values=None if self.lazy else loader(),
                units=_string_attr(array, "units"),
                standard_name=_string_attr(array, "standard_name"),
                nodata=_fill_value(array),
                time_values=times,
            )
        return variables

    def _times(self, group, dimensions: list, cache: dict):
        """Return the time coordinate when a result's first dimension is the time axis.

        A result's leading dimension names the time axis, and the coordinate array shares
        that name; it is read once and cached, so a file of many results reads ``time``
        only once.

        Args:
            group: The NetCDF root group.
            dimensions: The result array's dimension names, outermost first.
            cache: A per-build cache mapping a time-dimension name to its coordinate.

        Returns:
            np.ndarray | None: The time coordinate, or ``None`` for a static result.
        """
        if not dimensions:
            return None
        time_dim = dimensions[0]
        if time_dim not in cache:
            cache[time_dim] = self._read_time(group, time_dim)
        return cache[time_dim]

    @staticmethod
    def _read_time(group, time_dim: str):
        """Read the coordinate array named after the time dimension, or ``None``.

        A result's first dimension is only a time axis when a coordinate variable of the
        same name exists and is itself one-dimensional over that axis; anything else
        (a spatial-only array, a missing coordinate) returns ``None``.
        """
        if time_dim not in set(group.GetMDArrayNames(_SHOW_ALL)):
            return None
        array = group.OpenMDArray(time_dim)
        dimensions = [d.GetName() for d in array.GetDimensions()]
        if dimensions != [time_dim]:
            return None
        return np.asarray(array.ReadAsArray(), np.float64)

    def _crs(self, group):
        """Return the file's CRS as an EPSG code, a WKT string, or ``None``.

        Delft3D FM records its CRS on a grid-mapping variable carrying an ``epsg``
        attribute; that integer code is preferred. A file this driver *wrote* records the
        CRS the way pyramids-core's UGRID writer does -- a ``crs`` variable carrying a
        ``crs_wkt`` attribute and no ``epsg`` -- so that spelling is read too, and the WKT
        is returned when no ``epsg`` is found. This is what lets a written file round-trip
        its projection (issue #132); it is reading, not a guessed CRS. No code and no WKT
        means no CRS.

        Args:
            group: The NetCDF root group.

        Returns:
            int | str | None: An EPSG code, a WKT string, or ``None``.
        """
        wkt = None
        for name in group.GetMDArrayNames(_SHOW_ALL):
            attributes = _attr_map(group.OpenMDArray(name))
            if "epsg" in attributes:
                try:
                    code = int(np.asarray(attributes["epsg"]).ravel()[0])
                except (ValueError, TypeError, IndexError):
                    code = 0
                if code > 0:
                    return code
            if wkt is None and "crs_wkt" in attributes:
                text = _as_str(attributes["crs_wkt"])
                if text:
                    wkt = text
        return wkt


def _xy_by_axis(group, names: list):
    """Return the x and y arrays among `names`, picked by their horizontal axis.

    The `node_coordinates` list mixes geometry with the branch index and offset; the x
    and y are the entries whose horizontal axis `_axis_of` resolves to `X` / `Y` --
    a projected or geographic x/y standard name, or, on a CRS-less file, an `axis` role.

    Args:
        group: The NetCDF root group.
        names: The candidate coordinate-array names.

    Returns:
        tuple[np.ndarray | None, np.ndarray | None]: The x and y arrays, or `None` for
            either that is not named.
    """
    node_x = node_y = None
    for name in names:
        axis = _axis_of(group.OpenMDArray(name))
        if axis == "X":
            node_x = np.asarray(group.OpenMDArray(name).ReadAsArray(), np.float64)
        elif axis == "Y":
            node_y = np.asarray(group.OpenMDArray(name).ReadAsArray(), np.float64)
    return node_x, node_y


def _branch_offset_names(group, names: list):
    """Return the branch-index and along-branch-offset array names among ``names``.

    A ``mesh1d`` discretisation names its branch index and offset under either spelling
    (``mesh1d_node_branch`` / ``mesh1d_node_offset`` or ``mesh1d_node_branch_id`` /
    ``mesh1d_node_branch_offset``). They are matched by name first -- the entry whose name
    contains ``offset`` is the offset (tested before ``branch`` so the alternate spelling's
    ``..._branch_offset`` is not mistaken for the branch index), the remaining entry whose
    name contains ``branch`` is the branch index. Any entry left unresolved falls back to
    dtype: an integer entry is the branch index, a floating-point entry the offset. The
    name test avoids feeding an unstandardised x/y array (a float that tier 0 missed) into
    reconstruction as if it were a distance.

    Args:
        group: The NetCDF root group.
        names: The topology's ``node_coordinates`` entries.

    Returns:
        tuple[str | None, str | None]: The branch-index and offset array names, each
            ``None`` when neither the name nor the dtype identifies one.
    """
    branch_name, offset_name = _branch_offset_by_name(names)
    if branch_name is not None and offset_name is not None:
        # Both resolved by name; skip the dtype pass so an unrelated extra entry (a
        # dangling reference among them included) is never opened just to be discarded.
        return branch_name, offset_name
    return _branch_offset_by_dtype(group, names, branch_name, offset_name)


def _branch_offset_by_name(names: list):
    """Match the branch index and offset by name, testing ``offset`` before ``branch``.

    ``offset`` is tested first so the alternate spelling's ``..._branch_offset`` is read as
    the offset, not mistaken for the branch index.

    Args:
        names: The topology's ``node_coordinates`` entries.

    Returns:
        tuple[str | None, str | None]: The branch and offset names found by name, each
            ``None`` when no entry's name identifies it.
    """
    branch_name = offset_name = None
    for name in names:
        lowered = name.lower()
        if offset_name is None and "offset" in lowered:
            offset_name = name
        elif branch_name is None and "branch" in lowered:
            branch_name = name
    return branch_name, offset_name


def _branch_offset_by_dtype(group, names: list, branch_name, offset_name):
    """Fill any unresolved branch/offset name by dtype: integer is branch, float is offset.

    Args:
        group: The NetCDF root group.
        names: The topology's ``node_coordinates`` entries.
        branch_name: The branch name already found by name, or ``None``.
        offset_name: The offset name already found by name, or ``None``.

    Returns:
        tuple[str | None, str | None]: The branch and offset names, each ``None`` when
            neither name nor dtype identifies one.
    """
    for name in names:
        if name in (branch_name, offset_name):
            continue
        values = np.asarray(group.OpenMDArray(name).ReadAsArray())
        if branch_name is None and np.issubdtype(values.dtype, np.integer):
            branch_name = name
        elif offset_name is None and np.issubdtype(values.dtype, np.floating):
            offset_name = name
    return branch_name, offset_name


def _network_branch_geometry(group, network_name: str):
    """Return a network's branch polylines: the vertex x, vertex y, and per-branch count.

    The coordinate-space ``network`` topology carries its branch polylines through an
    ``edge_geometry`` container, whose ``node_coordinates`` name the vertex x and y and
    whose ``node_count`` gives the number of vertices on each branch (the branches
    concatenated into one flat vertex list). The vertex x and y are picked by standard
    name, falling back to the first two entries in declared order.

    Args:
        group: The NetCDF root group.
        network_name: The coordinate-space network topology's name.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None: The flat
            vertex x, flat vertex y, per-branch vertex count, and per-branch declared
            length (``edge_length``, or ``None`` when the network declares none), or
            ``None`` when the network declares no usable branch geometry.
    """
    network = _topology_variables(group).get(network_name)
    if network is None:
        return None
    geometry_name = _as_str(network.get("edge_geometry"))
    if geometry_name is None:
        return None
    geometry = _attr_map(group.OpenMDArray(geometry_name))
    coordinate_names = _split(geometry.get("node_coordinates"))
    count_name = _as_str(geometry.get("node_count"))
    if len(coordinate_names) < 2 or count_name is None:
        return None
    vertex_xy = _geometry_vertex_xy(group, coordinate_names)
    if vertex_xy is None:
        return None
    geom_x, geom_y = vertex_xy
    vertices_per_branch = np.asarray(
        group.OpenMDArray(count_name).ReadAsArray()
    ).astype(np.int64, copy=False)
    edge_length = _branch_lengths(group, network, vertices_per_branch.shape[0])
    return geom_x, geom_y, vertices_per_branch, edge_length


def _geometry_vertex_xy(group, coordinate_names: list):
    """Return the geometry's flat vertex x and y arrays, or `None` when ambiguous.

    The vertex x and y are picked by their horizontal axis (`_axis_of`: a projected or
    geographic x/y standard name, or an `axis` role when there is no standard name). When
    neither array has one they are taken in declared x, y order; when exactly one does the
    match is ambiguous (declared order may disagree with the named axis), so `None` is
    returned rather than risk swapping x and y.

    Args:
        group: The NetCDF root group.
        coordinate_names: The geometry container's `node_coordinates` entries.

    Returns:
        tuple[np.ndarray, np.ndarray] | None: The vertex x and y, or `None` when only
            one of the two has a horizontal axis.
    """
    geom_x, geom_y = _xy_by_axis(group, coordinate_names)
    if geom_x is not None and geom_y is not None:
        return geom_x, geom_y
    if geom_x is not None or geom_y is not None:
        return None
    geom_x = np.asarray(
        group.OpenMDArray(coordinate_names[0]).ReadAsArray(), np.float64
    )
    geom_y = np.asarray(
        group.OpenMDArray(coordinate_names[1]).ReadAsArray(), np.float64
    )
    return geom_x, geom_y


def _branch_lengths(group, network: dict, branch_count: int):
    """Return a network's per-branch declared length (``edge_length``), or ``None``.

    The ``edge_length`` attribute of the network topology names the array of branch
    lengths used to interpret chainage offsets. It is used only when it is present and has
    one length per branch; anything else falls back to chord-length measurement.

    Args:
        group: The NetCDF root group.
        network: The network topology's attribute mapping.
        branch_count: The number of branches the geometry describes.

    Returns:
        np.ndarray | None: The per-branch length, or ``None`` when it is absent or does
            not have one entry per branch.
    """
    length_name = _as_str(network.get("edge_length"))
    if length_name is None:
        return None
    edge_length = np.asarray(group.OpenMDArray(length_name).ReadAsArray(), np.float64)
    if edge_length.shape != (branch_count,):
        return None
    return edge_length


def _split(value) -> list:
    """Split a UGRID space-separated name list attribute into its names.

    Args:
        value: The attribute value -- a single space-separated string, a list already
            split by GDAL, or ``None``.

    Returns:
        list: The individual names, or an empty list when the attribute is absent.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        names: list = []
        for item in value:
            names.extend(str(item).split())
        return names
    return str(value).split()
