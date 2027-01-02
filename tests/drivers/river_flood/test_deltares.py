"""Tests for the Deltares 1D network reader (C1), against real committed samples.

Delft3D FM / D-HYDRO writes 1D hydrodynamic models as UGRID-1.0 + Deltares-extension
NetCDF: a ``network`` of branches and a ``mesh1d`` discretisation of computational nodes,
with ``mesh1d_*`` results over time on a map file. The driver builds a ``Mesh1d`` from
the ``mesh1d`` discretisation, finding both topologies by their ``cf_role`` attributes.

Several genuine samples are committed under ``tests/data/deltares1d/``: a pure-1D topology
(``korte-woerden``), a tiny combined 1D2D topology (``UGrid_1D2D``), and a pure-1D map
file with 97 result steps (``Haskoning``). Three more exercise the branch+offset node
geometry that most D-HYDRO files use instead of explicit x/y: ``dsd-demo`` (reconstructed
from the branch geometry), ``magdalena`` (explicit ``mesh1d_node_x`` present but not
referenced by the topology), and ``f101-boundary`` (the alternate ``branch_id`` /
``branch_offset`` spelling, reconstructed). The tests read the committed bytes.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import (
    Mesh1d,
    Mesh1d2d,
    Mesh2d,
    MeshDataset,
    Network,
    UnsupportedMeshFormatError,
)

from pyramids_mesh.drivers.river_flood.delft3d import (
    DeltaresNetworkDriver,
    _as_str,
    _attr_map,
    _axis_of,
    _branch_id_variable,
    _branch_offset_names,
    _contact_mesh_order,
    _DeltaresReader,
    _fill_value,
    _network_branch_geometry,
    _split,
    _string_attr,
    _topology_dimension,
)

_DATA = Path(__file__).parent.parent.parent / "data" / "deltares1d"
_KORTE = _DATA / "korte-woerden-1d_FlowFM_net.nc"
_UGRID_1D2D = _DATA / "UGrid_1D2D_net.nc"
_UGRID_1D2D_1BASED = _DATA / "UGrid_1D2D_1based_net.nc"
_HASKONING = _DATA / "Haskoning_example_map.nc"
_DSD = _DATA / "branchoffset_1d_minimal_no-hidden-xy__dsd-demo.nc"
_MAGDALENA = _DATA / "branchoffset_1d_hidden-xy__magdalena.nc"
_F101 = _DATA / "branchoffset-altnames_1d__f101-boundary.nc"
_THREEDI = Path(__file__).parent.parent.parent / "data" / "3di" / "results_3di.nc"


def _read(path):
    """Read a Deltares 1D file, ignoring the expected network-drop warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DeltaresNetworkDriver().read(str(path))


def _parse(path, *, lazy=True):
    """Parse a Deltares 1D file to a validated ParsedMesh, without constructing."""
    from pyramids_mesh._validate import validate_and_normalise

    driver = DeltaresNetworkDriver()
    return validate_and_normalise(driver._parse(str(path), lazy=lazy))


def _read_dataset(path, *, lazy=True):
    """Read a data-carrying Deltares 1D file as a MeshDataset (the public results path).

    A file whose nodes carry a branch index / offset or whose topology carries ``mesh1d_*``
    results is a dataset, not a bare topology, so it comes back through
    ``MeshDataset.read_file`` rather than ``Mesh1d.read_file`` (issue #134).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MeshDataset.read_file(str(path), driver="delft3d-1d", lazy=lazy)


def _reconstructed_reference(path):
    """Interpolate node x/y with shapely -- an oracle independent of pyramids' primitive.

    Uses ``shapely.LineString.interpolate`` per branch rather than
    ``pyramids.netcdf.ugrid.place_nodes_on_network`` (which the driver calls), so a match
    proves the driver feeds the primitive correctly and the chainage math agrees, not
    merely that the driver agrees with itself.
    """
    from shapely.geometry import LineString

    dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    try:
        group = dataset.GetRootGroup()
        branch = np.asarray(group.OpenMDArray("mesh1d_node_branch").ReadAsArray())
        branch = branch.astype(np.int64) - 1  # the sample is 1-based
        offset = np.asarray(
            group.OpenMDArray("mesh1d_node_offset").ReadAsArray(), np.float64
        )
        geom_x = np.asarray(
            group.OpenMDArray("network1d_geom_x").ReadAsArray(), np.float64
        )
        geom_y = np.asarray(
            group.OpenMDArray("network1d_geom_y").ReadAsArray(), np.float64
        )
        counts = np.asarray(
            group.OpenMDArray("network1d_geom_node_count").ReadAsArray()
        ).astype(np.int64)
        edge_length = np.asarray(
            group.OpenMDArray("network1d_edge_length").ReadAsArray(), np.float64
        )
    finally:
        dataset.Close()
    starts = np.concatenate(([0], np.cumsum(counts)))
    node_x = np.empty(branch.shape[0], np.float64)
    node_y = np.empty(branch.shape[0], np.float64)
    for index, (branch_index, offset_value) in enumerate(zip(branch, offset)):
        begin, end = int(starts[branch_index]), int(starts[branch_index + 1])
        line = LineString(np.column_stack([geom_x[begin:end], geom_y[begin:end]]))
        # offset is a chainage in [0, edge_length]; map it to chord distance for shapely.
        length = float(edge_length[branch_index])
        chord = offset_value if length <= 0 else offset_value * line.length / length
        point = line.interpolate(float(chord))
        node_x[index], node_y[index] = point.x, point.y
    return node_x, node_y


def _sibling_node_xy(path):
    """Read a file's explicit ``mesh1d_node_x`` / ``mesh1d_node_y`` arrays."""
    dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    try:
        group = dataset.GetRootGroup()
        node_x = np.asarray(
            group.OpenMDArray("mesh1d_node_x").ReadAsArray(), np.float64
        )
        node_y = np.asarray(
            group.OpenMDArray("mesh1d_node_y").ReadAsArray(), np.float64
        )
    finally:
        dataset.Close()
    return node_x, node_y


def _network_geometry_bounds(path):
    """Return a file's network branch-geometry ``(x_min, x_max), (y_min, y_max)`` bounds."""
    dataset = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    try:
        group = dataset.GetRootGroup()
        geom_x = np.asarray(group.OpenMDArray("network1d_geom_x").ReadAsArray(), float)
        geom_y = np.asarray(group.OpenMDArray("network1d_geom_y").ReadAsArray(), float)
    finally:
        dataset.Close()
    return (geom_x.min(), geom_x.max()), (geom_y.min(), geom_y.max())


def test_pure_1d_network_reads_node_and_edge_counts():
    """The korte-woerden mesh1d discretisation reads as an 86-node, 91-edge dataset.

    The branch index and offset are data, so the file comes back as a ``MeshDataset`` over
    the ``mesh1d`` discretisation (issue #134); its topology is the wrapped ``Mesh1d``.
    """
    ds = _read(_KORTE)
    assert isinstance(ds, MeshDataset)
    assert isinstance(ds.mesh, Mesh1d)
    assert (ds.n_node, ds.n_edge) == (86, 91)
    data = ds.mesh.edge_node_connectivity.data
    assert data.shape == (91, 2)
    assert int(data.min()) == 0
    assert int(data.max()) == 85


def test_pure_1d_reads_a_mesh1d_dataset_combined_reads_a_mesh1d2d():
    """A pure-1D file is a mesh1d ``MeshDataset``; a combined file is a ``Mesh1d2d``.

    The topologies are found by cf_role. A pure-1D file (korte) reads its mesh1d
    discretisation into a ``MeshDataset`` (issue #134). A combined 1D2D file now reads
    whole as a ``Mesh1d2d`` (issue #133), whose 1D half is ``model.mesh1d``; the same four
    nodes / three edges are reached there rather than as the top-level result.
    """
    korte = _read(_KORTE)
    assert isinstance(korte, MeshDataset)
    assert isinstance(korte.mesh, Mesh1d)

    combined = _read(_UGRID_1D2D)
    assert isinstance(combined, Mesh1d2d)
    assert isinstance(combined.mesh1d, Mesh1d)
    assert (combined.mesh1d.n_node, combined.mesh1d.n_edge) == (4, 3)


def test_crs_comes_from_the_declared_epsg():
    """The dataset carries the file's EPSG code (Amersfoort / RD New, 28992)."""
    assert _read(_KORTE).epsg == 28992


def test_network_layer_is_reachable_as_a_network():
    """#135: the ``network1d`` branch layer reads as a pyramids-core ``Network``.

    The discretisation still reads as a mesh1d dataset; selecting the ``network1d``
    topology returns the branch layer -- the polyline geometry, branch ids and declared
    per-branch lengths -- as a ``Network`` through ``Network.read_file``. The korte sample
    has 91 branches, each a two-vertex straight line (182 vertices total).
    """
    net = Network.read_file(str(_KORTE), driver="delft3d-1d", mesh_name="network1d")
    assert isinstance(net, Network)
    assert net.n_branch == 91
    assert net.n_vertex == 182
    assert net.branch_ids[0] == "Lei1"
    assert net.edge_length is not None
    assert net.edge_length.shape == (91,)
    assert net.crs is not None
    assert net.crs.to_epsg() == 28992


def test_network1d_is_offered_and_the_discretisation_still_reads():
    """The driver offers ``network1d`` beside the discretisation, which is unchanged.

    Naming ``network1d`` selects the branch layer; the default read (no ``mesh_name``)
    still returns the mesh1d discretisation as a ``MeshDataset`` (issue #134), so the
    branch-layer addition does not disturb the discretisation path.
    """
    driver = DeltaresNetworkDriver()
    assert "network1d" in driver.mesh_names(str(_KORTE))
    assert isinstance(_read(_KORTE), MeshDataset)


def test_combined_1d2d_reads_as_a_mesh1d2d():
    """#133: a coupled 1D2D file reads as a ``Mesh1d2d`` with both meshes and contacts.

    The ``UGrid_1D2D`` sample couples a mesh1d channel to a nine-face Mesh2d surface with
    three ``link1d2d`` contacts. The driver now returns the coupled model whole, reached
    through ``Mesh1d2d.read_file``; the contacts map each 1D node to its 2D face. The
    ``links`` contact attribute (``"mesh1d: node Mesh2d: face"``) orders the two columns,
    so the 1D-node and 2D-face indices are not swapped.
    """
    model = Mesh1d2d.read_file(str(_UGRID_1D2D), driver="delft3d-1d")
    assert isinstance(model, Mesh1d2d)
    assert isinstance(model.mesh1d, Mesh1d)
    assert isinstance(model.mesh2d, Mesh2d)
    assert (model.mesh1d.n_node, model.mesh1d.n_edge) == (4, 3)
    assert model.mesh2d.n_face == 9
    assert model.n_contact == 3
    assert model.contact_1d_node.tolist() == [3, 2, 1]
    assert model.contact_2d_face.tolist() == [0, 3, 6]
    # the per-contact identifiers ride along too
    assert model.contact_ids is not None
    assert [str(cid) for cid in model.contact_ids] == [
        "1D2Dlink_3_0",
        "1D2Dlink_2_3",
        "1D2Dlink_1_6",
    ]


def test_coupled_1d2d_rebases_one_based_contacts_to_zero_based():
    """The 1D-2D contact indices are re-based to 0 by the ``links`` ``start_index``.

    A real D-Flow FM 1D2D file writes its ``mesh_topology_contact`` table 1-based
    (``start_index = 1``); pyramids-core's ``Mesh1d2d`` expects 0-based node / face indices.
    ``UGrid_1D2D_1based_net.nc`` is the 0-based ``UGrid_1D2D`` fixture with its ``links``
    shifted to 1-based (see ``_make_1based_1d2d_fixture.py``), so a correct reader must
    subtract the ``start_index`` and land on exactly the same contacts as the 0-based fixture
    (``[3, 2, 1]`` / ``[0, 3, 6]``). Before the fix the driver passed the raw 1-based values,
    and ``Mesh1d2d`` rejected the top 1D-node index (``4`` for a 4-node mesh1d, outside
    ``[0, 3]``) with a ``ValueError``.
    """
    model = Mesh1d2d.read_file(str(_UGRID_1D2D_1BASED), driver="delft3d-1d")
    assert isinstance(model, Mesh1d2d)
    # identical to the 0-based fixture's contacts -- the start_index was applied
    assert model.contact_1d_node.tolist() == [3, 2, 1]
    assert model.contact_2d_face.tolist() == [0, 3, 6]
    # and every re-based 1D-node index is in range for the 4-node mesh1d
    assert int(model.contact_1d_node.max()) == model.mesh1d.n_node - 1
    assert int(model.contact_1d_node.min()) >= 0


def test_contact_mesh_order_parses_and_orders_the_contact_spec():
    """The contact's ``contact`` attribute decides which column is the 1D mesh (#133).

    The column order is read from the attribute, not assumed, so a spec that lists the 2D
    mesh first is handled correctly and the 1D-node / 2D-face indices are never swapped. A
    missing attribute yields an empty list (the read then falls back to 1D-first).
    """
    assert _contact_mesh_order("mesh1d: node Mesh2d: face") == ["mesh1d", "Mesh2d"]
    assert _contact_mesh_order("Mesh2d: face mesh1d: node") == ["Mesh2d", "mesh1d"]
    assert _contact_mesh_order(None) == []


def test_combined_1d2d_file_is_now_claimed():
    """#133: ``can_open`` claims a coupled 1D2D file (it used to decline it)."""
    assert DeltaresNetworkDriver().can_open(str(_UGRID_1D2D)) is True


def test_an_unoffered_mesh_name_is_refused_on_a_coupled_file():
    """An unoffered ``mesh_name`` raises on a coupled file, as it does on a pure-1D one.

    The coupled-file path returns a ``Mesh1d2d`` before the usual name check ran, so a
    typo'd topology name used to be ignored. ``mesh_name`` is now validated up front, so
    the ``does not offer`` contract holds uniformly whichever object the file produces.
    """
    with pytest.raises(ValueError, match="does not offer a 'bogus' topology"):
        DeltaresNetworkDriver().read(str(_UGRID_1D2D), mesh_name="bogus")


def test_an_explicit_mesh_name_evaluates_mesh_names_once():
    """An explicit ``mesh_name`` validates once, not twice (no doubled ``mesh_names`` I/O).

    ``_construct`` validates the name up front and ``_wants_network`` trusts that, so a read
    with an explicit name evaluates ``mesh_names()`` a single time -- which matters for a
    driver whose ``mesh_names`` reads the file (SMS parses its element table there).
    """

    class _CountingDriver(DeltaresNetworkDriver):
        """A driver counting how often ``mesh_names`` is evaluated during a read."""

        def __init__(self):
            super().__init__()
            self.name_calls = 0

        def mesh_names(self, path):
            """Count the call, then defer to the base list."""
            self.name_calls += 1
            return super().mesh_names(path)

    driver = _CountingDriver()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        driver.read(str(_KORTE), mesh_name="mesh1d")
    assert driver.name_calls == 1


def test_the_driver_declares_a_write_capability():
    """#132: the driver is no longer read-only -- it declares ``write_mesh``."""
    capabilities = DeltaresNetworkDriver().capabilities
    assert "write_mesh" in capabilities
    assert "write_data" in capabilities


def test_a_1d_network_round_trips_through_the_driver_writer(tmp_path):
    """#132: a 1D dataset writes back to UGRID NetCDF and re-reads equal.

    ``MeshDataset.io.to_file(path, driver="delft3d-1d")`` now serialises the mesh1d
    discretisation through pyramids-core's 1D UGRID writer (ADR-0005 -- the driver
    delegates, it does not hand-roll NetCDF). The node geometry, the edge connectivity and
    the CRS all survive the round trip.
    """
    ds = _read_dataset(_KORTE)
    out = tmp_path / "round_trip_net.nc"
    ds.io.to_file(str(out), driver="delft3d-1d")
    assert out.exists()

    back = MeshDataset.read_file(str(out), driver="delft3d-1d")
    assert (back.n_node, back.n_edge) == (ds.n_node, ds.n_edge)
    assert np.array_equal(
        back.mesh.edge_node_connectivity.data, ds.mesh.edge_node_connectivity.data
    )
    assert np.allclose(back.mesh.node_x, ds.mesh.node_x)
    assert np.allclose(back.mesh.node_y, ds.mesh.node_y)
    assert back.epsg == 28992


def test_a_1d_model_write_preserves_the_network1d_layer(tmp_path):
    """D2: a 1D model written through the driver keeps its ``network1d`` branch layer.

    Reading a Deltares 1D file as a ``MeshDataset`` now carries the ``network1d`` branch
    layer on :attr:`MeshDataset.network` (built from the parse's branch arrays), so writing
    it back through ``MeshDataset.io.to_file(path, driver="delft3d-1d")`` emits both the
    ``mesh1d`` discretisation and the ``network1d`` layer -- pyramids-core 0.86.0 writes the
    carried network when the caller passes none (#1752). The written file therefore re-reads
    its branch layer as a ``Network`` (which it could not before: the write dropped it).
    Serialisation is pyramids-core's (ADR-0005); the driver only carries the parsed layer
    onto the dataset.
    """
    ds = _read_dataset(_KORTE)
    source_net = Network.read_file(
        str(_KORTE), driver="delft3d-1d", mesh_name="network1d"
    )
    assert ds.network is not None  # the read now carries the branch layer

    out = tmp_path / "round_trip_with_network.nc"
    ds.io.to_file(str(out), driver="delft3d-1d")

    back_net = Network.read_file(str(out), driver="delft3d-1d", mesh_name="network1d")
    assert isinstance(back_net, Network)
    assert back_net.n_branch == source_net.n_branch
    assert back_net.branch_ids.tolist() == source_net.branch_ids.tolist()
    # the discretisation still round-trips alongside the branch layer
    back = MeshDataset.read_file(str(out), driver="delft3d-1d")
    assert (back.n_node, back.n_edge) == (ds.n_node, ds.n_edge)


def test_a_coupled_1d2d_round_trips_through_the_driver_writer(tmp_path):
    """D1: a coupled ``Mesh1d2d`` writes back through the driver and re-reads equal.

    Reading a 1D2D file through the driver yields a
    :class:`~pyramids.netcdf.ugrid.Mesh1d2d` (:func:`test_combined_1d2d_reads_as_a_mesh1d2d`).
    ``Mesh1d2d.to_file`` -- the coupled-1D2D UGRID writer that landed in pyramids-core 0.85.0
    (pyramids-core#1744; it raised ``AttributeError`` on 0.84.0, which is why the package
    floor is now 0.85.0) -- serialises the coupled model back to UGRID-1.0 (the D-HYDRO 1D2D
    format the driver reads). Per ADR-0005 the serialization is pyramids-core's; this test
    pins that a model read through the ``delft3d-1d`` driver round-trips through that writer
    and re-reads through the driver equal: the mesh1d channel, the nine-face Mesh2d, and the
    three ``link1d2d`` contacts with their 1D-node/2D-face mapping all survive. (The
    per-contact *identifiers* survive too, as of pyramids-core 0.86.0; that is pinned
    separately by :func:`test_coupled_1d2d_write_preserves_contact_ids`.)
    """
    model = Mesh1d2d.read_file(str(_UGRID_1D2D), driver="delft3d-1d")
    out = tmp_path / "round_trip_1d2d.nc"
    model.to_file(str(out))
    assert out.exists()

    back = Mesh1d2d.read_file(str(out), driver="delft3d-1d")
    assert isinstance(back, Mesh1d2d)
    assert (back.mesh1d.n_node, back.mesh1d.n_edge) == (
        model.mesh1d.n_node,
        model.mesh1d.n_edge,
    )
    assert back.mesh2d.n_face == model.mesh2d.n_face
    assert np.allclose(back.mesh1d.node_x, model.mesh1d.node_x)
    assert np.allclose(back.mesh2d.node_y, model.mesh2d.node_y)
    assert np.array_equal(
        back.mesh2d.face_node_connectivity.data,
        model.mesh2d.face_node_connectivity.data,
    )
    # the 1D<->2D contacts survive, with their node/face mapping
    assert back.n_contact == model.n_contact
    assert back.contact_1d_node.tolist() == model.contact_1d_node.tolist()
    assert back.contact_2d_face.tolist() == model.contact_2d_face.tolist()


def test_coupled_1d2d_write_preserves_contact_ids(tmp_path):
    """D1: the per-contact identifiers survive a coupled-model round trip through the driver.

    pyramids-core 0.86.0 made :meth:`~pyramids.netcdf.ugrid.Mesh1d2d.to_file` serialise the
    ``link1d2d`` identifier strings (pyramids-core#1751, the write half) -- it emits a
    ``link1d2d_ids`` array and a ``contact_ids`` (plural) attribute pointing at it. The
    ``delft3d-1d`` reader surfaces them back onto :attr:`Mesh1d2d.contact_ids` because
    :meth:`_DeltaresReader._contact_ids` accepts that plural spelling as well as the
    singular ``contact_id`` real D-HYDRO files use. Together the two give a lossless
    ``contact_ids`` round trip, which this test pins; before 0.86.0 the writer dropped the
    ids and this was a strict-xfail tripwire.
    """
    model = Mesh1d2d.read_file(str(_UGRID_1D2D), driver="delft3d-1d")
    assert model.contact_ids is not None  # present on read
    out = tmp_path / "round_trip_1d2d_ids.nc"
    model.to_file(str(out))
    back = Mesh1d2d.read_file(str(out), driver="delft3d-1d")
    assert back.contact_ids is not None
    assert [str(c) for c in back.contact_ids] == [str(c) for c in model.contact_ids]


def test_one_based_edges_are_rebased_and_the_base_recorded():
    """The Haskoning map file is 1-based; edges re-base to 0 and the base is kept."""
    ds = _read(_HASKONING)
    assert (ds.n_node, ds.n_edge) == (344, 342)
    data = ds.mesh.edge_node_connectivity.data
    assert int(data.min()) == 0
    assert int(data.max()) == 343
    assert ds.mesh.edge_node_connectivity.original_start_index == 1


def test_branch_and_offset_are_carried_as_node_variables():
    """The per-node branch index and offset are parsed as node-located variables."""
    parsed = _parse(_KORTE)
    branch = parsed.variables["mesh1d_node_branch"]
    offset = parsed.variables["mesh1d_node_offset"]
    assert branch.location == "node"
    assert offset.location == "node"
    assert branch.shape == (86,)
    assert offset.shape == (86,)
    # they are static node data, carried eagerly rather than deferred
    assert branch.values is not None


def test_branch_offset_only_file_is_read_by_reconstruction():
    """A file whose nodes are branch+offset (no x/y) reconstructs node coordinates.

    ``dsd-demo`` stores no ``mesh1d_node_x`` anywhere; the node x/y is rebuilt by linear
    referencing each node's offset along its branch polyline. The reconstructed nodes land
    inside the network's geometry bounds and are all finite.
    """
    ds = _read(_DSD)
    assert isinstance(ds, MeshDataset)
    mesh = ds.mesh
    assert (ds.n_node, ds.n_edge) == (12, 13)
    assert np.isfinite(mesh.node_x).all()
    assert np.isfinite(mesh.node_y).all()
    # the reconstruction matches an independent shapely interpolation of the raw arrays
    expected_x, expected_y = _reconstructed_reference(_DSD)
    assert np.allclose(mesh.node_x, expected_x)
    assert np.allclose(mesh.node_y, expected_y)
    # and every node lands within the network's own geometry bounds
    geom_x, geom_y = _network_geometry_bounds(_DSD)
    assert geom_x[0] - 1e-6 <= mesh.node_x.min()
    assert mesh.node_x.max() <= geom_x[1] + 1e-6
    assert geom_y[0] - 1e-6 <= mesh.node_y.min()
    assert mesh.node_y.max() <= geom_y[1] + 1e-6


def test_reconstruction_reproduces_stored_coordinates_on_a_real_file():
    """Reconstruction of the magdalena network reproduces its stored node x/y exactly.

    ``magdalena`` carries both branch+offset geometry and authoritative
    ``mesh1d_node_x`` / ``_node_y``. Reconstructing directly (bypassing the sibling-array
    tier) and comparing to the stored arrays is a real 447-node ground truth for the
    linear-referencing math -- they must agree to within floating-point tolerance.
    """
    dataset = gdal.OpenEx(str(_MAGDALENA), gdal.OF_MULTIDIM_RASTER)
    try:
        group = dataset.GetRootGroup()
        reader = _DeltaresReader(str(_MAGDALENA), lazy=True)
        _, topo = reader._discretisation(group)
        names = _split(topo.get("node_coordinates"))
        recon_x, recon_y = reader._reconstruct_node_coordinates(group, topo, names)
    finally:
        dataset.Close()
    stored_x, stored_y = _sibling_node_xy(_MAGDALENA)
    # rtol=0 so the atol is the real bound (projected coords ~5e5 would otherwise let the
    # default rtol=1e-5 pass a ~5 m error); the residual is 0, so this tight check holds.
    assert np.allclose(recon_x, stored_x, rtol=0, atol=1e-6)
    assert np.allclose(recon_y, stored_y, rtol=0, atol=1e-6)


def test_unreferenced_node_xy_arrays_are_preferred_over_reconstruction():
    """Explicit ``mesh1d_node_x`` present but unlisted is used verbatim, not reconstructed.

    ``magdalena`` lists only branch+offset in ``node_coordinates`` yet carries genuine
    ``mesh1d_node_x`` / ``_node_y`` arrays; those authoritative values are returned
    exactly, in preference to interpolating.
    """
    ds = _read(_MAGDALENA)
    assert ds.n_node == 447
    stored_x, stored_y = _sibling_node_xy(_MAGDALENA)
    assert np.array_equal(ds.mesh.node_x, stored_x)
    assert np.array_equal(ds.mesh.node_y, stored_y)


def test_alternate_branch_offset_spelling_is_reconstructed():
    """The ``branch_id`` / ``branch_offset`` spelling reconstructs the same way.

    ``f101-boundary`` names its node geometry ``mesh1d_node_branch_id`` /
    ``mesh1d_node_branch_offset``; the reader tells branch from offset by dtype, so the
    spelling does not matter and the nodes reconstruct to finite coordinates.
    """
    ds = _read(_F101)
    assert ds.n_node == 164
    assert np.isfinite(ds.mesh.node_x).all()
    assert np.isfinite(ds.mesh.node_y).all()
    # the alternate-spelling arrays are still carried as node variables
    parsed = _parse(_F101)
    assert parsed.variables["mesh1d_node_branch_id"].location == "node"
    assert parsed.variables["mesh1d_node_branch_offset"].location == "node"


def test_result_variables_attach_over_time():
    """The mesh1d_* results are node/edge variables over the 97-step time axis."""
    parsed = _parse(_HASKONING)
    s1 = parsed.variables["mesh1d_s1"]
    q1 = parsed.variables["mesh1d_q1"]
    assert s1.location == "node"
    assert s1.shape == (97, 344)
    assert s1.standard_name == "sea_surface_height"
    assert s1.time_values is not None
    assert s1.time_values.shape == (97,)
    assert q1.location == "edge"
    assert q1.shape == (97, 342)
    assert q1.standard_name == "discharge"
    # the four results the sample is documented to carry are all present
    for name in ("mesh1d_s1", "mesh1d_waterdepth", "mesh1d_u1", "mesh1d_q1"):
        assert name in parsed.variables


def test_result_values_are_lazy():
    """A lazy parse leaves each result behind a loader, read only on demand."""
    parsed = _parse(_HASKONING, lazy=True)
    s1 = parsed.variables["mesh1d_s1"]
    assert s1.values is None
    assert s1.loader is not None
    loaded = s1.loader()
    assert loaded.shape == (97, 344)


def test_map_file_reads_as_a_dataset_carrying_its_results():
    """A map file's ``mesh1d_*`` results ride home on a ``MeshDataset`` (issue #134).

    The returned object is a dataset over the ``mesh1d`` discretisation, not a bare
    topology: its node and edge results are addressable, the 97-step time axis is present,
    and the four documented results are all there.
    """
    ds = _read_dataset(_HASKONING)
    assert isinstance(ds, MeshDataset)
    assert ds.mesh_name == "mesh1d"
    assert isinstance(ds.mesh, Mesh1d)
    assert (ds.n_node, ds.n_edge) == (344, 342)
    for name in ("mesh1d_s1", "mesh1d_waterdepth", "mesh1d_u1", "mesh1d_q1"):
        assert name in ds.variable_names
    s1 = ds["mesh1d_s1"]
    assert s1.location == "node"
    assert s1.shape == (97, 344)
    q1 = ds["mesh1d_q1"]
    assert q1.location == "edge"
    assert q1.shape == (97, 342)
    assert ds.time_stamp is not None
    assert len(ds.time_stamp) == 97


def test_branch_and_offset_ride_home_on_the_dataset():
    """The per-node branch index and offset come back as node variables (issue #134).

    They were parsed and validated before, then dropped because a ``Mesh1d`` had nowhere to
    put them; now the data-carrying read returns a ``MeshDataset`` that keeps them.
    """
    ds = _read_dataset(_KORTE)
    assert isinstance(ds, MeshDataset)
    assert (ds.n_node, ds.n_edge) == (86, 91)
    assert ds["mesh1d_node_branch"].location == "node"
    assert ds["mesh1d_node_offset"].location == "node"
    assert ds["mesh1d_node_branch"].shape == (86,)


def test_a_data_carrying_file_is_refused_by_mesh1d_read_file():
    """A results/branch file is a dataset; ``Mesh1d.read_file`` points at ``MeshDataset``.

    The isinstance gate in pyramids' dispatcher refuses to hand a ``MeshDataset`` back as a
    ``Mesh1d``; the error names ``MeshDataset.read_file`` as the way through.
    """
    with pytest.raises(UnsupportedMeshFormatError):
        Mesh1d.read_file(str(_HASKONING), driver="delft3d-1d")


def test_result_values_stay_lazy_on_the_dataset():
    """A lazy dataset read defers each result until its values are touched (issue #134)."""
    ds = _read_dataset(_HASKONING, lazy=True)
    s1 = ds["mesh1d_s1"]
    # the values load on demand and have the documented shape
    assert np.asarray(s1.data).shape == (97, 344)


def test_can_open_claims_1d_and_coupled_1d2d_and_declines_other_and_junk(tmp_path):
    """can_open claims pure-1D and coupled 1D2D files, declines other-model and junk."""
    driver = DeltaresNetworkDriver()
    # pure-1D topology and a pure-1D map file are claimed
    assert driver.can_open(str(_KORTE)) is True
    assert driver.can_open(str(_HASKONING)) is True
    # a coupled 1D2D file (a 1D topology, a 2D mesh and link1d2d contacts) is claimed too,
    # read as a Mesh1d2d (issue #133); a plain 2D file with no contacts is still declined
    assert driver.can_open(str(_UGRID_1D2D)) is True
    # a 3Di result .nc has no mesh_topology at all, so it is declined
    assert driver.can_open(str(_THREEDI)) is False
    # non-NetCDF junk and a directory are declined without raising
    junk = tmp_path / "plain.nc"
    junk.write_bytes(b"\x00\x01 not netcdf \xff")
    assert driver.can_open(str(junk)) is False
    directory = tmp_path / "folder.nc"
    directory.mkdir()
    assert driver.can_open(str(directory)) is False


class _Attr:
    """A stand-in GDAL attribute returning a fixed value, or raising on read."""

    def __init__(self, name, value=None, raises=False):
        self._name = name
        self._value = value
        self._raises = raises

    def GetName(self):
        """Return the attribute name."""
        return self._name

    def Read(self):
        """Return the stored value, or raise ``RuntimeError`` when so configured."""
        if self._raises:
            raise RuntimeError("unreadable attribute")
        return self._value


class _Dim:
    """A stand-in GDAL dimension reporting a name and size."""

    def __init__(self, name, size=0):
        self._name = name
        self._size = size

    def GetName(self):
        """Return the dimension name."""
        return self._name

    def GetSize(self):
        """Return the dimension size."""
        return self._size


class _Array:
    """A stand-in GDAL MD-array with attributes, dimensions and a read value."""

    def __init__(self, attrs=None, value=None, dims=None, read=None, read_raises=False):
        self._attrs = attrs or []
        self._value = value
        self._dims = dims or []
        self._read = read
        self._read_raises = read_raises

    def GetAttributes(self):
        """Return the array's attribute handles."""
        return list(self._attrs)

    def ReadAsArray(self):
        """Return the array's stored value."""
        return self._value

    def Read(self):
        """Return the string-array read value, or raise ``RuntimeError`` when configured."""
        if self._read_raises:
            raise RuntimeError("unreadable string array")
        return self._read

    def GetDimensions(self):
        """Return the array's dimension handles."""
        return list(self._dims)


class _Group:
    """A stand-in GDAL group exposing named arrays, ignoring list options."""

    def __init__(self, arrays=None):
        self._arrays = arrays or {}

    def GetMDArrayNames(self, options=None):
        """Return the names of the group's arrays."""
        return list(self._arrays)

    def OpenMDArray(self, name):
        """Return the named array."""
        return self._arrays[name]


def _topo_array(dimension, *, coordinate_space=False):
    """Build a fake ``mesh_topology`` dummy array of the given topology dimension."""
    attrs = [_Attr("cf_role", "mesh_topology"), _Attr("topology_dimension", dimension)]
    if coordinate_space:
        attrs.append(_Attr("coordinate_space", "network"))
    return _Array(attrs=attrs)


def _reader():
    """A reader bound to a dummy path, for exercising its white-box helpers."""
    return _DeltaresReader("dummy.nc", lazy=True)


def test_string_attr_returns_none_when_read_raises():
    """``_string_attr`` returns ``None`` when the attribute read raises ``RuntimeError``."""
    array = _Array(attrs=[_Attr("standard_name", raises=True)])
    assert _string_attr(array, "standard_name") is None


def test_attr_map_skips_an_unreadable_attribute():
    """``_attr_map`` drops an attribute whose read raises and keeps the rest."""
    array = _Array(attrs=[_Attr("good", 1), _Attr("bad", raises=True)])
    assert _attr_map(array) == {"good": 1}


def test_two_d_mesh_declines_a_partial_standard_name_coordinate_set():
    """A 2D mesh with only one axis tagged is declined, not axis-swapped (#133).

    ``_two_d_mesh`` uses the guarded x/y picker, so a partial ``projection_x``/
    ``projection_y`` standard-name match returns ``None`` (the 2D half is unreadable)
    rather than guessing declared order and risking an x/y swap -- the same guard the
    branch-geometry reader applies.
    """
    topo = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 2),
            _Attr("face_node_connectivity", "faces"),
            _Attr("node_coordinates", "nx ny"),
        ]
    )
    group = _Group(
        {
            "Mesh2d": topo,
            "nx": _Array(
                attrs=[_Attr("standard_name", "projection_x_coordinate")],
                value=np.array([0.0, 1.0]),
            ),
            "ny": _Array(attrs=[], value=np.array([0.0, 1.0])),
            "faces": _Array(value=np.array([[0, 1]])),
        }
    )
    assert _reader()._two_d_mesh(group) is None


def test_fill_value_reads_a_declared_fill_value():
    """``_fill_value`` returns a declared ``_FillValue`` as a float."""
    array = _Array(attrs=[_Attr("_FillValue", -999.0)])
    assert _fill_value(array) == -999.0


def test_branch_ids_fall_back_to_positional_when_absent_or_unreadable():
    """``_branch_ids`` synthesises positional ids when the array is absent, unreadable, or
    miscounted -- the identifiers are labels, so a Network is still built (#135)."""
    reader = _reader()
    net = _Array(
        attrs=[_Attr("cf_role", "mesh_topology"), _Attr("topology_dimension", 1)]
    )
    assert reader._branch_ids(_Group({"net": net}), "net", 3).tolist() == [
        "0",
        "1",
        "2",
    ]
    with_id = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 1),
            _Attr("branch_id", "bids"),
        ]
    )
    raises = _Group({"net": with_id, "bids": _Array(read_raises=True)})
    assert reader._branch_ids(raises, "net", 2).tolist() == ["0", "1"]
    mismatch = _Group({"net": with_id, "bids": _Array(read=["only-one"])})
    assert reader._branch_ids(mismatch, "net", 2).tolist() == ["0", "1"]


def test_network_layer_returns_none_without_usable_branch_geometry():
    """``_network_layer`` returns ``None`` when the coordinate-space network declares no
    branch geometry (#135)."""
    network = _Array(
        attrs=[_Attr("cf_role", "mesh_topology"), _Attr("topology_dimension", 1)]
    )
    assert (
        _reader()._network_layer(
            _Group({"network": network}), {"coordinate_space": "network"}
        )
        is None
    )


def test_coupled_surface_returns_none_without_a_2d_mesh():
    """``_coupled_surface`` declines when a contact topology exists but no 2D mesh does (#133)."""
    links = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology_contact"),
            _Attr("contact", "mesh1d: node Mesh2d: face"),
        ]
    )
    assert _reader()._coupled_surface(_Group({"links": links}), "mesh1d") is None


def test_two_d_mesh_declines_fewer_than_two_node_coordinates():
    """``_two_d_mesh`` declines a 2D topology naming fewer than two node coordinates (#133)."""
    topo = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 2),
            _Attr("face_node_connectivity", "faces"),
            _Attr("node_coordinates", "only_x"),
        ]
    )
    assert _reader()._two_d_mesh(_Group({"Mesh2d": topo})) is None


def test_contact_ids_returns_none_when_absent_unreadable_or_miscounted():
    """``_contact_ids`` yields ``None`` when the id attribute is missing, unreadable, or has
    the wrong length -- ids are optional labels (#133)."""
    reader = _reader()
    assert reader._contact_ids(_Group({}), {}, 2) is None
    raises = _Group({"cids": _Array(read_raises=True)})
    assert reader._contact_ids(raises, {"contact_id": "cids"}, 2) is None
    mismatch = _Group({"cids": _Array(read=["only-one"])})
    assert reader._contact_ids(mismatch, {"contact_id": "cids"}, 2) is None


def test_contact_ids_reads_both_the_singular_and_plural_attribute_spellings():
    """``_contact_ids`` accepts ``contact_id`` (Deltares files) and ``contact_ids`` (the
    plural spelling pyramids-core 0.86.0's ``Mesh1d2d.to_file`` writes); the singular wins
    when both are present."""
    reader = _reader()
    group = _Group({"ids": _Array(read=["a", "b"])})
    assert reader._contact_ids(group, {"contact_id": "ids"}, 2).tolist() == ["a", "b"]
    assert reader._contact_ids(group, {"contact_ids": "ids"}, 2).tolist() == ["a", "b"]
    both = _Group(
        {"sing": _Array(read=["s0", "s1"]), "plur": _Array(read=["p0", "p1"])}
    )
    assert reader._contact_ids(
        both, {"contact_id": "sing", "contact_ids": "plur"}, 2
    ).tolist() == ["s0", "s1"]


def test_branch_id_variable_finds_the_cf_role_tagged_array():
    """``_branch_id_variable`` locates pyramids-core's ``cf_role: branch_id`` array.

    The ``<network>_branch_id`` name is preferred so the right array is chosen when a file
    carries more than one cf_role-tagged variable; otherwise the first such variable is
    used, and ``None`` is returned when none is tagged (then positional ids are synthesised).
    """
    branch_attr = [_Attr("cf_role", "branch_id")]
    preferred = _Group(
        {
            "network1d_branch_id": _Array(attrs=branch_attr),
            "other_branch_id": _Array(attrs=branch_attr),
        }
    )
    assert _branch_id_variable(preferred, "network1d") == "network1d_branch_id"

    # no conventional name -> fall back to the FIRST cf_role: branch_id variable, and a
    # later tagged variable does not displace it
    only_other = _Group(
        {
            "odd_name_ids": _Array(attrs=branch_attr),
            "later_ids": _Array(attrs=branch_attr),
        }
    )
    assert _branch_id_variable(only_other, "network1d") == "odd_name_ids"

    # nothing tagged -> None
    none_tagged = _Group({"geom_x": _Array(attrs=[_Attr("cf_role", "something_else")])})
    assert _branch_id_variable(none_tagged, "network1d") is None


def test_crs_ignores_an_empty_crs_wkt():
    """``_crs`` returns ``None`` when the only CRS variable carries an empty ``crs_wkt`` (#132)."""
    crs = _Array(attrs=[_Attr("crs_wkt", "")])
    assert _reader()._crs(_Group({"crs": crs})) is None


def test_fill_value_none_when_the_sentinel_is_unparseable():
    """A ``_FillValue`` that is not numeric falls through to ``None``."""
    array = _Array(attrs=[_Attr("_FillValue", "not-a-number")])
    assert _fill_value(array) is None


def test_topology_dimension_defaults_to_zero():
    """``_topology_dimension`` is ``0`` for a missing or unparseable value."""
    assert _topology_dimension({}) == 0
    assert _topology_dimension({"topology_dimension": "x"}) == 0


def test_as_str_handles_list_values():
    """``_as_str`` takes the first element of a list and ``None`` for an empty list."""
    assert _as_str(["abc", "def"]) == "abc"
    assert _as_str([]) is None


def test_split_handles_none_and_lists():
    """``_split`` returns ``[]`` for ``None`` and flattens a list of name strings."""
    assert _split(None) == []
    assert _split(["a b", "c"]) == ["a", "b", "c"]


def test_start_index_defaults_to_zero():
    """``_start_index`` is ``0`` for a missing or unparseable ``start_index``."""
    assert _DeltaresReader._start_index(_Array(attrs=[])) == 0
    bad = _Array(attrs=[_Attr("start_index", "x")])
    assert _DeltaresReader._start_index(bad) == 0


def test_discretisation_raises_without_a_1d_topology():
    """``_discretisation`` raises when the file carries no 1D ``mesh_topology``."""
    group = _Group({"mesh2d": _topo_array(2)})
    with pytest.raises(FileFormatNotSupportedError, match="no 1D mesh_topology"):
        _reader()._discretisation(group)


def test_discretisation_falls_back_without_a_coordinate_space():
    """A lone 1D topology with no ``coordinate_space`` is used as the discretisation."""
    group = _Group({"mesh1d": _topo_array(1)})
    name, attrs = _reader()._discretisation(group)
    assert name == "mesh1d"
    assert _as_str(attrs["cf_role"]) == "mesh_topology"


def test_node_coordinates_raise_without_x_or_y():
    """``_node_coordinates`` raises when no entry carries the x/y standard name."""
    group = _Group(
        {
            "a": _Array(attrs=[_Attr("standard_name", "foo")]),
            "b": _Array(attrs=[_Attr("standard_name", "bar")]),
        }
    )
    topo = {"node_coordinates": "a b"}
    with pytest.raises(FileFormatNotSupportedError, match="no x/y node coordinates"):
        _reader()._node_coordinates(group, "mesh1d", topo)


def test_branch_offset_names_tells_branch_from_offset_by_dtype():
    """The integer entry is the branch index; the float entry is the offset."""
    group = _Group(
        {
            "mesh1d_node_branch": _Array(value=np.array([0, 1, 2], np.int32)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 1.5], np.float64)),
        }
    )
    branch, offset = _branch_offset_names(
        group, ["mesh1d_node_offset", "mesh1d_node_branch"]
    )
    assert branch == "mesh1d_node_branch"
    assert offset == "mesh1d_node_offset"


def test_reconstruct_returns_none_without_a_coordinate_space():
    """Reconstruction declines when the topology names no coordinate-space network."""
    group = _Group({})
    result = _reader()._reconstruct_node_coordinates(group, {}, ["a", "b"])
    assert result is None


def test_branch_offset_names_ignores_a_non_numeric_entry():
    """A ``node_coordinates`` entry that is neither integer nor float is skipped."""
    group = _Group(
        {
            "label": _Array(value=np.array(["a", "b"], dtype=object)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 1.0], np.float64)),
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
        }
    )
    branch, offset = _branch_offset_names(
        group, ["label", "mesh1d_node_offset", "mesh1d_node_branch"]
    )
    assert branch == "mesh1d_node_branch"
    assert offset == "mesh1d_node_offset"


def test_reconstruct_returns_none_without_a_branch_offset_pair():
    """A coordinate space but no integer branch index declines reconstruction."""
    group = _Group(
        {
            "x": _Array(value=np.array([0.0], np.float64)),
            "y": _Array(value=np.array([0.0], np.float64)),
        }
    )
    topo = {"coordinate_space": "network", "node_coordinates": "x y"}
    assert _reader()._reconstruct_node_coordinates(group, topo, ["x", "y"]) is None


def test_reconstruct_returns_none_when_network_has_no_geometry():
    """A valid branch+offset pair but a geometry-less network declines reconstruction."""
    group = _Group(
        {
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 5.0], np.float64)),
            "network": _topo_array(1),
        }
    )
    topo = {
        "coordinate_space": "network",
        "node_coordinates": "mesh1d_node_branch mesh1d_node_offset",
    }
    names = ["mesh1d_node_branch", "mesh1d_node_offset"]
    assert _reader()._reconstruct_node_coordinates(group, topo, names) is None


def _net_topo(edge_geometry=None):
    """Build a fake 1D network ``mesh_topology`` with an optional ``edge_geometry``."""
    attrs = [_Attr("cf_role", "mesh_topology"), _Attr("topology_dimension", 1)]
    if edge_geometry is not None:
        attrs.append(_Attr("edge_geometry", edge_geometry))
    return _Array(attrs=attrs)


def test_network_branch_geometry_none_when_network_absent():
    """No network topology of the given name yields ``None``."""
    assert _network_branch_geometry(_Group({}), "network") is None


def test_network_branch_geometry_none_without_edge_geometry():
    """A network that declares no ``edge_geometry`` yields ``None``."""
    group = _Group({"network": _net_topo()})
    assert _network_branch_geometry(group, "network") is None


def test_network_branch_geometry_none_without_full_geometry():
    """A geometry container missing its vertex x/y or count yields ``None``."""
    geometry = _Array(
        attrs=[_Attr("node_coordinates", "only_x"), _Attr("node_count", None)]
    )
    group = _Group({"network": _net_topo("geom"), "geom": geometry})
    assert _network_branch_geometry(group, "network") is None


def test_network_branch_geometry_falls_back_to_positional_xy():
    """Vertex x/y with no standard name are taken as the first two coordinate entries."""
    group = _Group(
        {
            "network": _net_topo("geom"),
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 1.0])),
            "gy": _Array(value=np.array([0.0, 0.0])),
            "cnt": _Array(value=np.array([2])),
        }
    )
    geom_x, geom_y, counts, edge_length = _network_branch_geometry(group, "network")
    assert np.allclose(geom_x, [0.0, 1.0])
    assert np.allclose(geom_y, [0.0, 0.0])
    assert counts.tolist() == [2]
    assert edge_length is None  # this network declares no edge_length attribute


def test_network_branch_geometry_ignores_a_wrong_length_edge_length():
    """An ``edge_length`` that is not one value per branch is ignored (``edge_length`` None)."""
    network = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 1),
            _Attr("edge_geometry", "geom"),
            _Attr("edge_length", "el"),
        ]
    )
    group = _Group(
        {
            "network": network,
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 1.0])),
            "gy": _Array(value=np.array([0.0, 0.0])),
            "cnt": _Array(value=np.array([2])),  # one branch
            "el": _Array(value=np.array([10.0, 20.0, 30.0])),  # three lengths, not one
        }
    )
    _, _, counts, edge_length = _network_branch_geometry(group, "network")
    assert edge_length is None
    assert counts.tolist() == [2]


def test_network_branch_geometry_declines_a_partial_standard_name_match():
    """Only one geometry axis carrying a standard name declines, rather than risk a swap.

    If ``geom_y`` is standard-named but ``geom_x`` is not, falling back to positional order
    could silently swap x and y; the reader declines (``None``) instead.
    """
    group = _Group(
        {
            "network": _net_topo("geom"),
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 1.0])),  # no standard name
            "gy": _Array(
                value=np.array([2.0, 3.0]),
                attrs=[_Attr("standard_name", "projection_y_coordinate")],
            ),
            "cnt": _Array(value=np.array([2])),
        }
    )
    assert _network_branch_geometry(group, "network") is None


class _RaisingGroup(_Group):
    """A group whose ``OpenMDArray`` raises ``RuntimeError`` for one missing name."""

    def __init__(self, arrays, missing):
        super().__init__(arrays)
        self._missing = missing

    def OpenMDArray(self, name):
        """Raise ``RuntimeError`` for the missing name, else defer to the base group."""
        if name == self._missing:
            raise RuntimeError(f"Array {name} does not exist")
        return super().OpenMDArray(name)


def test_reconstruct_declines_on_a_dangling_geometry_reference():
    """A geometry container named but absent declines, not raises ``RuntimeError``.

    ``build`` documents ``FileFormatNotSupportedError`` for a malformed file; a dangling
    ``edge_geometry`` reference must therefore make reconstruction return ``None`` (the
    caller then declines), never let GDAL's ``RuntimeError`` escape.
    """
    group = _RaisingGroup(
        {
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 5.0], np.float64)),
            "network": _net_topo("geom"),
        },
        missing="geom",
    )
    topo = {
        "coordinate_space": "network",
        "node_coordinates": "mesh1d_node_branch mesh1d_node_offset",
    }
    names = ["mesh1d_node_branch", "mesh1d_node_offset"]
    assert _reader()._reconstruct_node_coordinates(group, topo, names) is None


def _branch_offset_group(branch, offset):
    """A fake group with a 2-vertex branch geometry and the given branch/offset arrays."""
    return _Group(
        {
            "mesh1d_node_branch": _Array(value=branch),
            "mesh1d_node_offset": _Array(value=offset),
            "network": _net_topo("geom"),
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 10.0])),
            "gy": _Array(value=np.array([0.0, 0.0])),
            "cnt": _Array(value=np.array([2])),
        }
    )


_BRANCH_OFFSET_TOPO = {
    "coordinate_space": "network",
    "node_coordinates": "mesh1d_node_branch mesh1d_node_offset",
}
_BRANCH_OFFSET_NAMES = ["mesh1d_node_branch", "mesh1d_node_offset"]


def test_reconstruct_raises_a_format_error_with_the_primitive_diagnosis():
    """Malformed geometry raises FileFormatNotSupportedError chaining the primitive's reason.

    A branch index and offset of different lengths make ``place_nodes_on_network`` raise a
    ``ValueError``; the driver must re-raise it as a declining ``FileFormatNotSupportedError``
    whose message carries the upstream cause, not swallow it into a bare ``None`` (and never
    leak a raw ``IndexError``).
    """
    group = _branch_offset_group(np.array([0, 0, 1], np.int64), np.array([0.0, 5.0]))
    reader = _reader()
    with pytest.raises(
        FileFormatNotSupportedError, match="could not be resolved"
    ) as exc:
        reader._reconstruct_node_coordinates(
            group, _BRANCH_OFFSET_TOPO, _BRANCH_OFFSET_NAMES
        )
    assert "shape" in str(exc.value), f"upstream diagnosis not chained: {exc.value}"
    assert isinstance(exc.value.__cause__, ValueError), (
        "ValueError not chained as cause"
    )


def test_reconstruct_declines_a_non_numeric_offset_array():
    """A non-numeric offset array declines with the coercion cause chained, not a raw error.

    A malformed file whose ``mesh1d_node_offset`` is non-numeric fails the driver's
    ``np.asarray(..., float64)`` coercion; that is a format problem, so the driver declines
    with ``FileFormatNotSupportedError`` (cause chained), never leaking a raw ``ValueError``.
    """
    group = _branch_offset_group(
        np.array([0, 1], np.int64), np.array(["x", "y"], dtype=object)
    )
    reader = _reader()
    with pytest.raises(
        FileFormatNotSupportedError, match="could not be resolved"
    ) as exc:
        reader._reconstruct_node_coordinates(
            group, _BRANCH_OFFSET_TOPO, _BRANCH_OFFSET_NAMES
        )
    assert exc.value.__cause__ is not None, "coercion cause not chained"


def test_reconstruct_rejects_a_fractional_branch_index():
    """A fractional branch index declines rather than being silently truncated.

    The driver no longer pre-casts the branch index to int, so ``place_nodes_on_network``'s
    guard rejects a fractional index (``0.7``) instead of the driver truncating it to ``0``
    and placing the node on the wrong branch.
    """
    group = _branch_offset_group(np.array([0.0, 0.7]), np.array([0.0, 5.0]))
    reader = _reader()
    with pytest.raises(FileFormatNotSupportedError, match="could not be resolved"):
        reader._reconstruct_node_coordinates(
            group, _BRANCH_OFFSET_TOPO, _BRANCH_OFFSET_NAMES
        )


def test_reconstruct_rebases_a_one_based_branch_index():
    """A branch array with ``start_index=1`` is re-based to 0 before the primitive runs.

    Branch ids ``[1, 1]`` on a single-branch network (index 0) would be out of range without
    re-basing; with ``start_index=1`` they resolve to that branch's two endpoints.
    """
    group = _Group(
        {
            "mesh1d_node_branch": _Array(
                value=np.array([1, 1], np.int64), attrs=[_Attr("start_index", 1)]
            ),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 10.0])),
            "network": _net_topo("geom"),
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 10.0])),
            "gy": _Array(value=np.array([0.0, 0.0])),
            "cnt": _Array(value=np.array([2])),
        }
    )
    node_x, node_y = _reader()._reconstruct_node_coordinates(
        group, _BRANCH_OFFSET_TOPO, _BRANCH_OFFSET_NAMES
    )
    assert np.allclose(node_x, [0.0, 10.0])
    assert np.allclose(node_y, [0.0, 0.0])


def test_reconstruct_leaves_a_zero_based_branch_index_unchanged():
    """With no ``start_index`` attribute the branch index defaults to 0-based and is used as-is."""
    group = _branch_offset_group(np.array([0, 0], np.int64), np.array([0.0, 10.0]))
    node_x, node_y = _reader()._reconstruct_node_coordinates(
        group, _BRANCH_OFFSET_TOPO, _BRANCH_OFFSET_NAMES
    )
    assert np.allclose(node_x, [0.0, 10.0])
    assert np.allclose(node_y, [0.0, 0.0])


def test_parse_declines_a_non_numeric_offset_file_end_to_end(monkeypatch):
    """A malformed branch+offset file declines from ``_parse`` with FileFormatNotSupportedError.

    End to end (not just the private method): a file whose only node geometry is branch +
    a non-numeric offset must leave ``_parse`` as the driver's documented decline type, never
    a raw ``ValueError``.
    """
    from pyramids_mesh.drivers.river_flood import delft3d

    mesh1d = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 1),
            _Attr("coordinate_space", "network"),
            _Attr("node_coordinates", "mesh1d_node_branch mesh1d_node_offset"),
        ]
    )
    group = _Group(
        {
            "mesh1d": mesh1d,
            "network": _net_topo("geom"),
            "geom": _Array(
                attrs=[_Attr("node_coordinates", "gx gy"), _Attr("node_count", "cnt")]
            ),
            "gx": _Array(value=np.array([0.0, 10.0])),
            "gy": _Array(value=np.array([0.0, 0.0])),
            "cnt": _Array(value=np.array([2])),
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
            "mesh1d_node_offset": _Array(value=np.array(["x", "y"], dtype=object)),
        }
    )
    monkeypatch.setattr(delft3d.gdal, "OpenEx", lambda *a, **k: _FakeDataset(group))
    driver = delft3d.DeltaresNetworkDriver()
    with pytest.raises(FileFormatNotSupportedError, match="could not be resolved"):
        driver._parse("malformed.nc", lazy=True)


class _FakeDataset:
    """A stand-in GDAL dataset exposing a fixed root group and a no-op close."""

    def __init__(self, group):
        self._group = group

    def GetRootGroup(self):
        """Return the fixed root group."""
        return self._group

    def Close(self):
        """Do nothing; the fake holds no resources."""


def test_build_translates_a_dangling_reference_to_a_format_error(monkeypatch):
    """A ``node_coordinates`` entry naming a missing array is declined, not raised raw.

    ``build`` opens a file whose 1D topology references ``missing_x``; GDAL raises
    ``RuntimeError`` on the dereference, which must surface as the documented
    ``FileFormatNotSupportedError``.
    """
    from pyramids_mesh.drivers.river_flood import delft3d

    topo = _Array(
        attrs=[
            _Attr("cf_role", "mesh_topology"),
            _Attr("topology_dimension", 1),
            _Attr("node_coordinates", "missing_x missing_y"),
        ]
    )
    group = _RaisingGroup({"mesh1d": topo}, missing="missing_x")
    monkeypatch.setattr(delft3d.gdal, "OpenEx", lambda *a, **k: _FakeDataset(group))
    driver = delft3d.DeltaresNetworkDriver()
    with pytest.raises(FileFormatNotSupportedError, match="not a readable Deltares 1D"):
        driver._parse("dangling.nc", lazy=True)


def test_build_propagates_a_format_error_unwrapped(monkeypatch):
    """A ``FileFormatNotSupportedError`` from inside build re-raises as itself."""
    from pyramids_mesh.drivers.river_flood import delft3d

    group = _Group({"mesh2d": _topo_array(2)})
    monkeypatch.setattr(delft3d.gdal, "OpenEx", lambda *a, **k: _FakeDataset(group))
    driver = delft3d.DeltaresNetworkDriver()
    with pytest.raises(FileFormatNotSupportedError, match="no 1D mesh_topology"):
        driver._parse("no_1d.nc", lazy=True)


def test_branch_offset_names_falls_back_to_dtype_when_names_are_unhelpful():
    """Entries named neither ``offset`` nor ``branch`` are resolved by dtype."""
    group = _Group(
        {
            "foo": _Array(value=np.array([0, 1], np.int64)),
            "bar": _Array(value=np.array([0.0, 1.0], np.float64)),
        }
    )
    assert _branch_offset_names(group, ["foo", "bar"]) == ("foo", "bar")


def test_branch_offset_names_mixes_name_and_dtype_resolution():
    """One entry matched by name, the other by dtype; the named one is skipped by dtype.

    ``mesh1d_node_offset`` resolves by name; the branch index (named ``idx``) resolves by
    its integer dtype, and the dtype loop skips the already-named offset entry.
    """
    group = _Group(
        {
            "mesh1d_node_offset": _Array(value=np.array([0.0, 5.0], np.float64)),
            "idx": _Array(value=np.array([0, 1], np.int64)),
        }
    )
    assert _branch_offset_names(group, ["mesh1d_node_offset", "idx"]) == (
        "idx",
        "mesh1d_node_offset",
    )


def test_branch_offset_names_skips_the_dtype_loop_once_resolved_by_name():
    """Resolving both by name skips the dtype loop, so an extra dangling entry is not read.

    A third ``node_coordinates`` entry that would raise ``RuntimeError`` if opened must not
    be touched once branch and offset are found by name, or a file with an unrelated
    dangling entry would needlessly fail reconstruction.
    """
    group = _RaisingGroup(
        {
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 1.0], np.float64)),
        },
        missing="extra",
    )
    branch, offset = _branch_offset_names(
        group, ["mesh1d_node_branch", "mesh1d_node_offset", "extra"]
    )
    assert (branch, offset) == ("mesh1d_node_branch", "mesh1d_node_offset")


def test_sibling_arrays_require_a_name_boundary():
    """A sibling topology's node array (``mesh1d2d_node_x``) is not matched for ``mesh1d``."""
    group = _Group(
        {
            "mesh1d2d_node_x": _Array(
                value=np.array([0.0]),
                attrs=[_Attr("standard_name", "projection_x_coordinate")],
            ),
            "mesh1d2d_node_y": _Array(
                value=np.array([0.0]),
                attrs=[_Attr("standard_name", "projection_y_coordinate")],
            ),
        }
    )
    assert _reader()._xy_from_sibling_arrays(group, "mesh1d") == (None, None)


def test_branch_offset_names_prefers_names_over_an_unstandardised_xy():
    """Name matching keeps a float x/y array from being mistaken for the offset.

    With a float ``mesh1d_node_x`` listed first, a dtype-only rule would take it as the
    offset; matching ``offset`` / ``branch`` by name selects the real arrays instead.
    """
    group = _Group(
        {
            "mesh1d_node_x": _Array(value=np.array([1.0, 2.0], np.float64)),
            "mesh1d_node_offset": _Array(value=np.array([0.0, 5.0], np.float64)),
            "mesh1d_node_branch": _Array(value=np.array([0, 1], np.int64)),
        }
    )
    branch, offset = _branch_offset_names(
        group, ["mesh1d_node_x", "mesh1d_node_offset", "mesh1d_node_branch"]
    )
    assert branch == "mesh1d_node_branch"
    assert offset == "mesh1d_node_offset"


def test_branch_offset_names_handles_the_alternate_spelling_by_name():
    """``..._branch_offset`` is the offset, not the branch, despite containing ``branch``."""
    group = _Group(
        {
            "mesh1d_node_branch_id": _Array(value=np.array([0, 1], np.int64)),
            "mesh1d_node_branch_offset": _Array(value=np.array([0.0, 5.0], np.float64)),
        }
    )
    branch, offset = _branch_offset_names(
        group, ["mesh1d_node_branch_id", "mesh1d_node_branch_offset"]
    )
    assert branch == "mesh1d_node_branch_id"
    assert offset == "mesh1d_node_branch_offset"


def test_edges_raise_without_edge_connectivity():
    """``_edges`` raises when the topology declares no ``edge_node_connectivity``."""
    with pytest.raises(FileFormatNotSupportedError, match="no edge_node_connectivity"):
        _reader()._edges(_Group({}), {})


def test_result_variables_skip_a_non_node_edge_location():
    """A result on the mesh but located on faces is skipped, not mislabelled."""
    array = _Array(attrs=[_Attr("mesh", "mesh1d"), _Attr("location", "face")])
    group = _Group({"mesh1d_face": array})
    assert _reader()._result_variables(group, "mesh1d") == {}


def test_times_is_none_for_a_static_result():
    """``_times`` returns ``None`` when a result array has no dimensions."""
    assert _reader()._times(_Group({}), [], {}) is None


def test_read_time_rejects_a_non_axis_coordinate():
    """``_read_time`` returns ``None`` when the named array is not 1D over its axis."""
    array = _Array(dims=[_Dim("time"), _Dim("extra")])
    group = _Group({"time": array})
    assert _DeltaresReader._read_time(group, "time") is None


def test_crs_is_none_when_no_valid_epsg_is_found():
    """``_crs`` returns ``None`` when the only ``epsg`` attribute is unparseable."""
    group = _Group({"grid": _Array(attrs=[_Attr("epsg", "not-a-code")])})
    assert _reader()._crs(group) is None


def test_a_geographic_1d_mesh_reads_back(tmp_path):
    """#267: a 1D mesh in longitude/latitude writes and reads back with its node x/y.

    `pyramids-core`'s CF writer tags a geographic mesh's node coordinates with the
    ``longitude`` / ``latitude`` standard name (and ``axis`` ``X`` / ``Y``), not the
    projected ``projection_x_coordinate`` names. The reader now recognises either, so an
    EPSG:4326 file -- written without error by the same driver -- round-trips instead of
    raising ``FileFormatNotSupportedError``.
    """
    node_x = np.array([4.88, 4.90, 4.92])
    node_y = np.array([52.08, 52.09, 52.10])
    edges = np.array([[0, 1], [1, 2]])
    out = tmp_path / "net_4326.nc"
    MeshDataset.from_mesh1d(node_x, node_y, edges, epsg=4326).io.to_file(
        str(out), driver="delft3d-1d"
    )

    back = _read(out)
    assert np.allclose(back.node_x, node_x)
    assert np.allclose(back.node_y, node_y)
    # a bare 1D topology carries its CRS as a WKT string; it identifies EPSG:4326
    spatial_ref = osr.SpatialReference()
    spatial_ref.ImportFromWkt(back.crs)
    assert spatial_ref.GetAuthorityCode(None) == "4326"


def test_a_crs_less_1d_mesh_reads_back(tmp_path):
    """#267: a 1D mesh with no CRS (axis-only node coordinates) reads back.

    A mesh written without a CRS carries node coordinates tagged only with the ``axis``
    role (``X`` / ``Y``) and no standard name (`pyramids-core`'s CF writer). The reader now
    falls back to that ``axis`` role, so such a file round-trips with its node x/y intact
    and no CRS. (``MeshDataset.from_mesh1d`` cannot emit a CRS-less file -- it requires an
    EPSG -- so the fixture is built through the low-level ``Mesh1d`` with ``crs=None``.)
    """
    node_x = np.array([4.88, 4.90, 4.92])
    node_y = np.array([52.08, 52.09, 52.10])
    edges = np.array([[0, 1], [1, 2]])
    out = tmp_path / "net_nocrs.nc"
    Mesh1d(
        node_x=node_x, node_y=node_y, edge_node_connectivity=edges, crs=None
    ).to_file(str(out), driver="delft3d-1d")

    back = _read(out)
    assert np.allclose(back.node_x, node_x)
    assert np.allclose(back.node_y, node_y)
    assert back.crs is None


def test_a_reprojected_network_reads_back_in_geographic(tmp_path):
    """#267: the Korte Woerden network, reprojected to EPSG:4326, writes and reads back.

    Reprojecting a real projected 1D network to geographic and writing it yields a file
    whose node coordinates carry the ``longitude`` / ``latitude`` standard name. The reader
    reads it back with the same node coordinates and ``epsg == 4326``, and it does not carry
    the longitude/latitude arrays as node data -- only the branch index and offset remain
    node variables (the reader's node-attribute filter now excludes a geographic coordinate
    too).
    """
    ds = _read_dataset(_KORTE)
    reprojected = ds.spatial.to_crs(4326)
    out = tmp_path / "korte_4326_net.nc"
    reprojected.io.to_file(str(out), driver="delft3d-1d")

    back = MeshDataset.read_file(str(out), driver="delft3d-1d")
    assert back.epsg == 4326
    assert np.allclose(back.mesh.node_x, reprojected.mesh.node_x)
    assert np.allclose(back.mesh.node_y, reprojected.mesh.node_y)
    parsed = _parse(out)
    assert set(parsed.variables) == {"mesh1d_node_branch", "mesh1d_node_offset"}


@pytest.mark.parametrize(
    "attrs, expected",
    [
        ([_Attr("standard_name", "projection_x_coordinate")], "X"),
        ([_Attr("standard_name", "projection_y_coordinate")], "Y"),
        ([_Attr("standard_name", "longitude"), _Attr("axis", "X")], "X"),
        ([_Attr("standard_name", "latitude"), _Attr("axis", "Y")], "Y"),
        ([_Attr("axis", "X")], "X"),
        ([_Attr("axis", "Y")], "Y"),
        ([], None),
        ([_Attr("axis", "Z")], None),
        ([_Attr("standard_name", "mesh1d_node_branch_id"), _Attr("axis", "X")], None),
    ],
)
def test_axis_of_classifies_a_horizontal_coordinate(attrs, expected):
    """#267: ``_axis_of`` maps a coordinate array to ``"X"`` / ``"Y"`` or ``None``.

    The projected and geographic standard names both resolve to their axis, and a CRS-less
    array carrying only an ``axis`` role resolves by that role. An array with neither a
    known standard name nor an X/Y axis -- including a branch index that carries its own
    standard name next to a stray axis -- resolves to ``None``, so it is read as node data
    and a file that names no real x/y still raises "no x/y node coordinates".
    """
    assert _axis_of(_Array(attrs=attrs)) == expected
