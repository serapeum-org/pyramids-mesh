"""Tests for the template-method base driver and the parsed-mesh intermediate (S2).

Each test drives a stub whose ``_parse`` returns a hand-built :class:`ParsedMesh`, so
the base class's ``read`` pipeline -- parse, validate, construct -- is exercised without
any file format in the way.
"""

import gc
import warnings

import pyramids  # noqa: F401  # isort:skip

import numpy as np
import pytest
from pyramids.netcdf.ugrid import Mesh1d, MeshDataset

from pyramids_mesh._base import (
    BaseDriver,
    ParsedMesh,
    ParsedVariable,
    _crs_wkt_from,
    _recorded_start_index,
)


class _StubDriver(BaseDriver):
    """A driver whose ``_parse`` hands back a pre-built mesh."""

    name = "stub"
    long_name = "Stub format"
    suffixes = (".stub",)
    capabilities = frozenset({"read_mesh", "read_data"})

    def __init__(self, parsed: ParsedMesh) -> None:
        self._parsed = parsed

    def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
        return self._parsed


def _unit_square(**overrides) -> ParsedMesh:
    """A two-triangle unit-square parse, 0-based and counter-clockwise."""
    base = dict(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
    )
    base.update(overrides)
    return ParsedMesh(**base)


class _OptionDriver(_StubDriver):
    """A stub whose ``_parse`` records a read option, to prove ``read`` forwards it."""

    def __init__(self, parsed: ParsedMesh) -> None:
        super().__init__(parsed)
        self.seen: object = "unset"

    def _parse(self, path: str, *, lazy: bool, tag: object = None) -> ParsedMesh:
        self.seen = tag
        return self._parsed


def test_base_driver_read_is_template_method():
    """A valid stub ``_parse`` flows through to a built ``MeshDataset``."""
    dataset = _StubDriver(_unit_square()).read("mesh.stub")

    assert isinstance(dataset, MeshDataset)
    assert dataset.mesh.n_node == 4
    assert dataset.mesh.n_face == 2


def test_read_forwards_a_declared_option_to_parse():
    """A read option a driver's ``_parse`` declares is forwarded to it."""
    driver = _OptionDriver(_unit_square())
    driver.read("mesh.stub", tag="hello")
    assert driver.seen == "hello", f"option not forwarded; _parse saw {driver.seen!r}"


def test_read_without_options_leaves_parse_call_unchanged():
    """With no read options the call is identical to before — the option default stands."""
    driver = _OptionDriver(_unit_square())
    driver.read("mesh.stub")
    assert driver.seen is None, f"expected the default None, got {driver.seen!r}"


def test_read_rejects_an_option_the_driver_does_not_accept():
    """An option a driver's ``_parse`` cannot take is refused with a clear message."""
    with pytest.raises(TypeError, match="does not accept read option"):
        _StubDriver(_unit_square()).read("mesh.stub", bogus=1)


def test_read_accepts_any_option_when_parse_takes_kwargs():
    """A ``_parse`` with a ``**kwargs`` catch-all accepts any read option, unrejected."""

    class _KwargsDriver(_StubDriver):
        def _parse(self, path: str, *, lazy: bool, **kwargs: object) -> ParsedMesh:
            return self._parsed

    dataset = _KwargsDriver(_unit_square()).read("mesh.stub", anything=1, more="ok")
    assert isinstance(dataset, MeshDataset), "a **kwargs _parse must accept any option"


def test_node_z_becomes_variable_not_coordinate():
    """``node_z`` is carried as a node-located variable, never a mesh coordinate."""
    parsed = _unit_square(node_z=np.array([1.0, 2.0, 3.0, 4.0]))

    dataset = _StubDriver(parsed).read("mesh.stub")

    assert "node_z" in dataset.variable_names
    assert dataset.get("node_z").location == "node"
    assert not hasattr(dataset.mesh, "node_z")


def test_active_becomes_sibling_variable():
    """A per-step active mask is attached as a sibling ``<var>_active`` variable."""
    parsed = _unit_square(
        variables={
            "wl": ParsedVariable(
                location="face",
                shape=(2,),
                values=np.array([0.5, 0.7]),
                active=np.array([1, 0], dtype=np.int8),
            )
        }
    )

    dataset = _StubDriver(parsed).read("mesh.stub")

    assert "wl_active" in dataset.variable_names
    assert dataset.get("wl_active").location == "face"


def test_active_sibling_inherits_its_parent_location():
    """The mask describes its parent's elements, so it lives where the parent lives."""
    parsed = _unit_square(
        variables={
            "wl": ParsedVariable(
                location="node",
                shape=(4,),
                values=np.zeros(4),
                active=np.array([1, 1, 0, 1], dtype=np.int8),
            )
        }
    )

    sibling = _StubDriver(parsed).read("mesh.stub").get("wl_active")

    assert sibling.location == "node"
    assert sibling.shape == (4,)


def test_wrongly_sized_active_mask_raises():
    """A mask that does not describe its parent's elements is refused.

    The sibling is synthesised after ``check_shapes`` and is not in
    ``parsed.variables``, so nothing downstream would ever question its shape.
    """
    parsed = _unit_square(
        variables={
            "depth": ParsedVariable(
                location="face",
                shape=(2,),
                values=np.zeros(2),
                active=np.array([1, 0, 1, 0, 1], dtype=np.int8),
            )
        }
    )

    with pytest.raises(ValueError, match="active mask of 'depth'"):
        _StubDriver(parsed).read("mesh.stub")


def test_active_sibling_carries_the_parents_dimensions():
    """A per-step mask is labelled with the same dimensions as the variable it masks."""
    parsed = _unit_square(
        variables={
            "wl": ParsedVariable(
                location="face",
                shape=(2, 2),
                values=np.zeros((2, 2)),
                time_values=np.array([0.0, 1.0]),
                active=np.ones((2, 2), dtype=np.int8),
            )
        }
    )

    dataset = _StubDriver(parsed).read("mesh.stub")

    assert dataset.get("wl_active").dimensions == ("time", "n_face")
    assert dataset.get("wl_active").shape == (2, 2)


def test_node_z_colliding_with_a_parsed_variable_raises():
    """A file defining its own ``node_z`` variable is not silently overwritten."""
    parsed = _unit_square(
        node_z=np.array([9.0, 9.0, 9.0, 9.0]),
        variables={
            "node_z": ParsedVariable(
                location="face", shape=(2,), values=np.array([42.0, 43.0])
            )
        },
    )

    with pytest.raises(ValueError, match="both a node_z coordinate"):
        _StubDriver(parsed).read("mesh.stub")


def test_active_sibling_colliding_with_a_parsed_variable_raises():
    """A generated ``<var>_active`` name that the file already uses is an error."""
    parsed = _unit_square(
        variables={
            "wl": ParsedVariable(
                location="face",
                shape=(2,),
                values=np.zeros(2),
                active=np.array([1, 0], dtype=np.int8),
            ),
            "wl_active": ParsedVariable(
                location="face", shape=(2,), values=np.zeros(2)
            ),
        }
    )

    with pytest.raises(ValueError, match="already defines"):
        _StubDriver(parsed).read("mesh.stub")


def test_face_centres_are_converted_to_float_arrays():
    """Face centres given as plain lists reach ``Mesh2d`` as float64 arrays."""
    parsed = _unit_square(face_x=[0.5, 0.5], face_y=[0.25, 0.75])

    mesh = _StubDriver(parsed).read("mesh.stub").mesh

    assert mesh.face_x.dtype == np.float64
    np.testing.assert_allclose(mesh.face_y, [0.25, 0.75])


def test_topology_dimension_1_yields_network1d():
    """A 1D topology builds a ``Mesh1d`` rather than a ``MeshDataset``."""
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64),
        topology_dimension=1,
    )

    result = _StubDriver(parsed).read("channels.stub")

    assert isinstance(result, Mesh1d)
    assert result.n_node == 3
    assert result.n_edge == 2


def test_loader_survives_driver_garbage_collection(tmp_path):
    """A lazy variable's loader keeps working after the driver object is gone."""
    payload = tmp_path / "wl.npy"
    np.save(payload, np.array([3.0, 4.0]))
    path = str(payload)

    def _load() -> np.ndarray:
        return np.load(path)

    parsed = _unit_square(
        variables={"wl": ParsedVariable(location="face", shape=(2,), loader=_load)}
    )
    driver = _StubDriver(parsed)
    dataset = driver.read("mesh.stub")

    variable = dataset.get("wl")
    assert variable.has_data_source
    del driver, parsed
    gc.collect()

    np.testing.assert_array_equal(variable.data, np.array([3.0, 4.0]))


def test_topology_info_is_none_for_non_netcdf():
    """A non-NetCDF format names no file variables, so ``topology_info`` is ``None``."""
    dataset = _StubDriver(_unit_square()).read("mesh.stub")

    assert dataset._topology_info is None


class _RaisingSniffDriver(_StubDriver):
    """A driver whose content sniff hits an unreadable file."""

    def _sniff(self, path: str) -> bool:
        raise OSError("the file could not be read")


class _BadSniffDriver(_StubDriver):
    """A driver whose content sniff has a bug unrelated to the filesystem."""

    def _sniff(self, path: str) -> bool:
        raise UnicodeDecodeError("utf-8", b"", 0, 1, "contrived")


@pytest.mark.parametrize("driver_class", [_RaisingSniffDriver, _BadSniffDriver])
def test_can_open_never_raises_whatever_the_sniff_does(tmp_path, driver_class):
    """``can_open`` declines and warns for any sniff failure, not just ``OSError``.

    A raising ``can_open`` would abort driver dispatch for every other driver, so the
    base class contains the failure -- but names it, since a sniff that raises is a bug.
    """
    path = tmp_path / "unreadable.stub"
    path.write_text("anything", encoding="utf-8")

    with pytest.warns(UserWarning, match="failed to sniff"):
        assert driver_class(_unit_square()).can_open(str(path)) is False


def test_can_open_accepts_a_matching_suffix_by_default(tmp_path):
    """The default ``_sniff`` accepts any file whose suffix the driver claims."""
    path = tmp_path / "mesh.stub"
    path.write_text("content is not inspected by the default sniff", encoding="utf-8")

    assert _StubDriver(_unit_square()).can_open(str(path)) is True


def test_can_open_rejects_a_foreign_suffix(tmp_path):
    """A file the driver does not claim is declined on the suffix alone."""
    path = tmp_path / "mesh.other"
    path.write_text("content", encoding="utf-8")

    assert _StubDriver(_unit_square()).can_open(str(path)) is False


def test_recorded_start_index_falls_back_to_start_index():
    """Construction still records a base if it is handed an unvalidated mesh.

    ``validate_and_normalise`` always resolves ``original_start_index``, so this
    fallback is unreachable through ``read``; it keeps a direct ``_construct`` call from
    handing ``None`` to ``Connectivity``.
    """
    parsed = _unit_square(start_index=1, original_start_index=None)

    assert _recorded_start_index(parsed) == 1


def test_mesh_names_defaults_to_one_entry():
    """A single-mesh format reports exactly one topology name."""
    assert BaseDriver().mesh_names("anything.stub") == ["mesh2d"]


def test_base_parse_is_abstract():
    """``BaseDriver`` is abstract: it is never registered and cannot parse."""
    with pytest.raises(NotImplementedError, match="must implement _parse"):
        BaseDriver()._parse("mesh.stub", lazy=True)


def test_edges_become_edge_connectivity_on_a_2d_mesh():
    """Edges supplied beside faces are carried as ``edge_node_connectivity``.

    Edge-located data needs this; a driver giving both gets both, rather than the
    edges being silently dropped.
    """
    parsed = _unit_square(edges=np.array([[0, 1], [1, 2]], dtype=np.int64))

    dataset = _StubDriver(parsed).read("mesh.stub")

    edge_connectivity = dataset.mesh.edge_node_connectivity
    assert edge_connectivity is not None
    np.testing.assert_array_equal(edge_connectivity.data, [[0, 1], [1, 2]])


def test_bare_network_construction_warns_about_what_it_cannot_carry():
    """A bare 1D build names the node elevation and global attributes it cannot carry.

    A ``Mesh1d`` takes a topology and a CRS only. A purely 1D parse that carries *data
    variables* now rides home on a ``MeshDataset`` (issue #134), but one with only node
    elevation and global attributes -- neither a data variable -- still becomes a bare
    ``Mesh1d``, and the omission is named rather than dropped silently.
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64),
        node_z=np.array([5.0, 6.0, 7.0]),
        global_attributes={"source": "test"},
        topology_dimension=1,
    )

    with pytest.warns(UserWarning, match="node_z") as record:
        result = _StubDriver(parsed).read("channels.stub")

    assert isinstance(result, Mesh1d)
    message = str(record[0].message)
    assert "node_z" in message
    assert "global_attributes" in message


def test_data_carrying_1d_parse_builds_a_dataset_keeping_its_variables():
    """A purely 1D parse with data variables builds a ``MeshDataset`` that keeps them.

    Before ``pyramids-core`` 0.83.0 a 1D read could only be a bare ``Mesh1d``, so node and
    edge variables were parsed, validated, then dropped with a warning. Now the data rides
    home on a ``MeshDataset`` wrapping the ``Mesh1d`` -- quietly, nothing lost (issue #134).
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64),
        variables={
            "wl": ParsedVariable(location="node", shape=(3,), values=np.zeros(3))
        },
        global_attributes={"source": "test"},
        topology_dimension=1,
        mesh_name="mesh1d",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is dropped, so nothing is warned
        result = _StubDriver(parsed).read("channels.stub")

    assert isinstance(result, MeshDataset)
    assert isinstance(result.mesh, Mesh1d)
    assert result.mesh_name == "mesh1d"
    assert result["wl"].location == "node"
    assert dict(result.global_attributes).get("source") == "test"


def test_construct_dataset_1d_raises_when_the_parse_has_no_edges():
    """The 1D-dataset path guards the same ``mesh_names``/``_parse`` disagreement as the bare
    path: routed to build a 1D dataset, but the parse holds no edges to build it from.
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0]),
        node_y=np.array([0.0, 0.0]),
        faces=None,
        edges=None,
        network_edges=None,
        variables={
            "wl": ParsedVariable(location="node", shape=(2,), values=np.zeros(2))
        },
        topology_dimension=1,
        mesh_name="mesh1d",
    )
    driver = _StubDriver(parsed)

    with pytest.raises(ValueError, match="parsed no 1D"):
        driver._construct_dataset_1d(
            parsed, parsed.node_x, parsed.node_y, name="mesh1d", path="x.stub"
        )


def test_crs_wkt_from_widens_each_crs_form():
    """``_crs_wkt_from`` passes WKT through, widens an int EPSG to WKT, and yields None for none.

    A ``MeshDataset`` reads its EPSG back from ``crs_wkt`` rather than the wrapped mesh, so the
    driver's integer EPSG must become WKT or the projection is lost.
    """
    assert _crs_wkt_from(None) is None
    wkt = 'GEOGCS["WGS 84",DATUM["unknown"]]'
    assert _crs_wkt_from(wkt) == wkt  # a WKT string passes through unchanged
    widened = _crs_wkt_from(28992)  # Amersfoort / RD New
    assert widened is not None
    assert "Amersfoort" in widened


def test_crs_wkt_from_returns_none_when_epsg_lookup_fails(monkeypatch):
    """An EPSG that fails to resolve -- by error code or by raising -- yields None, not junk."""
    from osgeo import osr

    monkeypatch.setattr(osr.SpatialReference, "ImportFromEPSG", lambda self, code: 1)
    assert _crs_wkt_from(999999) is None  # non-zero return -> None

    def _raise(self, code):
        raise RuntimeError("unknown EPSG")

    monkeypatch.setattr(osr.SpatialReference, "ImportFromEPSG", _raise)
    assert _crs_wkt_from(999999) is None  # raised -> None


def test_network_construction_is_quiet_when_there_is_nothing_to_drop():
    """A bare 1D topology carries everything it had, so nothing is warned about."""
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0]),
        node_y=np.array([0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1]], dtype=np.int64),
        topology_dimension=1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _StubDriver(parsed).read("channels.stub")

    assert result.n_edge == 1


def test_network_drop_warning_is_singular_for_a_single_omission():
    """One omission reads "is not in the result", not "are".

    The plural is chosen by a conditional expression inside the f-string, which no
    branch report can see: the message is built on every 1D read, so a wrong agreement
    would be executed by the whole suite and caught by none of it.
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0]),
        node_y=np.array([0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1]], dtype=np.int64),
        global_attributes={"source": "test"},
        topology_dimension=1,
    )

    with pytest.warns(UserWarning) as record:
        _StubDriver(parsed).read("channels.stub")

    message = str(record[0].message)
    assert "so global_attributes could not be attached" in message
    assert "and is not in the result" in message
    assert "are not in the result" not in message


def test_edge_located_variable_names_the_edge_dimension():
    """An edge-located variable is built against ``n_edge``, not a face or node axis.

    ``_LOCATION_DIMENSION`` carries three entries and the suite only ever built the
    first two, so an edge variable mislabelled as ``n_face`` would have gone unnoticed.
    """
    parsed = _unit_square(
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64),
        variables={
            "flux": ParsedVariable(
                location="edge", shape=(2,), values=np.array([1.0, 2.0])
            )
        },
    )

    variable = _StubDriver(parsed).read("mesh.stub").get("flux")

    assert variable.location == "edge"
    assert variable.dimensions == ("n_edge",)


def test_static_variable_names_only_its_location_dimension():
    """A variable with no time coordinate carries one dimension and no time values."""
    parsed = _unit_square(
        variables={
            "material": ParsedVariable(
                location="face", shape=(2,), values=np.array([1.0, 2.0])
            )
        }
    )

    variable = _StubDriver(parsed).read("mesh.stub").get("material")

    assert variable.dimensions == ("n_face",)
    assert "time_values" not in variable.attributes


def test_mesh_name_argument_names_the_built_topology():
    """``mesh_name`` selects the name every variable is built under, not just a label.

    A variable whose ``mesh_name`` does not match the mesh it belongs to cannot be
    resolved back to its topology, and nothing else in the suite pins the argument to
    the variables it reaches.
    """
    parsed = _unit_square(
        variables={
            "material": ParsedVariable(
                location="face", shape=(2,), values=np.array([1.0, 2.0])
            )
        }
    )

    dataset = _StubDriver(parsed).read("mesh.stub", mesh_name="mesh2d")

    assert dataset.get("material").mesh_name == "mesh2d"


def test_an_unoffered_mesh_name_is_refused():
    """A topology the driver does not offer is refused, not quietly swapped.

    Asking for a network that is not in the file already raised, so silently honouring
    a typo by returning a different topology was the asymmetry -- and for a multi_mesh
    driver ``mesh_name`` is the only way to choose a half.
    """
    with pytest.raises(ValueError, match="does not offer a 'not-a-topology'"):
        _StubDriver(_unit_square()).read("mesh.stub", mesh_name="not-a-topology")


def test_a_driver_whose_mesh_names_lies_is_reported():
    """A driver offering a network it did not parse is named as the bug it is."""

    class _LyingDriver(_StubDriver):
        def mesh_names(self, path: str) -> list[str]:
            return ["mesh2d", "network1d"]

    with pytest.raises(ValueError, match="mesh_names and _parse disagree"):
        _LyingDriver(_unit_square()).read("mesh.stub", mesh_name="network1d")


def test_suffix_matching_ignores_case(tmp_path):
    """A suffix the operating system upper-cased is still claimed.

    ``_has_suffix`` lower-cases the path for exactly this, and every other test feeds
    it an already-lowercase name, so the folding was executed but never proved.
    """
    path = tmp_path / "MESH.STUB"
    path.write_text("content", encoding="utf-8")

    assert _StubDriver(_unit_square()).can_open(str(path)) is True


def test_can_open_propagates_a_bad_argument_type():
    """A value that is not a path at all is the caller's mistake, so it is not caught.

    ``can_open`` promises never to raise *a verdict about a file*, and the path checks
    sit outside the guard on purpose. Pulling ``os.path.isfile`` inside it would turn
    the mistake into a silent ``False`` plus a warning blaming the driver for a file
    that was never named -- and the guard is proved to swallow everything else, so
    nothing pinned the boundary of what it swallows.
    """
    with pytest.raises(TypeError):
        _StubDriver(_unit_square()).can_open(None)


def test_the_lazy_flag_reaches_the_driver_parse():
    """``read`` forwards ``lazy`` to ``_parse``, and defers by default.

    ``_parse`` is the only place a format can honour it, every stub in the suite
    ignores it, and the invariant harness only ever passes ``True`` -- so ``read``
    could have pinned the flag and no test would have noticed.
    """

    class _LazySpy(_StubDriver):
        """A stub recording the ``lazy`` value each read hands to ``_parse``."""

        def __init__(self, parsed: ParsedMesh) -> None:
            super().__init__(parsed)
            self.seen: list[bool] = []

        def _parse(self, path: str, *, lazy: bool) -> ParsedMesh:
            self.seen.append(lazy)
            return super()._parse(path, lazy=lazy)

    spy = _LazySpy(_unit_square())
    spy.read("mesh.stub", lazy=False)
    spy.read("mesh.stub", lazy=True)
    spy.read("mesh.stub")

    assert spy.seen == [False, True, True], f"_parse saw {spy.seen}"


_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
)


@pytest.mark.parametrize(
    "crs, expected_wkt, wkt_contains",
    [
        pytest.param(None, None, None, id="no-crs"),
        pytest.param(4326, None, "WGS 84", id="epsg-int"),
        pytest.param(_WKT, _WKT, None, id="wkt-string"),
    ],
)
def test_crs_reaches_crs_wkt_for_both_an_int_and_a_string(
    crs, expected_wkt, wkt_contains
):
    """The 2D dataset's ``crs_wkt`` carries both an EPSG int and a WKT string, as WKT.

    ``ParsedMesh.crs`` accepts an EPSG int or a WKT string. Both are widened to WKT via
    ``_crs_wkt_from`` (an int EPSG becomes its full ``PROJCS``/``GEOGCS`` WKT, never the
    literal ``"4326"``), matching the 1D dataset path. This is what lets a driver attach a
    caller-supplied ``crs=`` read override (finding A3): before the fix the 2D path kept
    ``crs_wkt`` only for a string and silently dropped an int EPSG.
    """
    dataset = _StubDriver(_unit_square(crs=crs)).read("mesh.stub")

    if wkt_contains is not None:
        assert dataset.crs_wkt is not None, "an int EPSG must widen to WKT, not drop"
        assert wkt_contains in dataset.crs_wkt, f"crs_wkt was {dataset.crs_wkt!r}"
        assert dataset.crs_wkt != str(crs), "the int must be real WKT, not stringified"
    else:
        assert dataset.crs_wkt == expected_wkt, f"crs_wkt was {dataset.crs_wkt!r}"
    assert dataset.mesh.crs == crs, f"the mesh lost the CRS: {dataset.mesh.crs!r}"


def test_network_edges_win_over_edges_when_a_parse_carries_both():
    """``network_edges`` is the 1D topology, so it is preferred over ``edges``.

    A real driver sets one or the other, so the precedence in ``_network_edges`` was
    only ever executed one branch at a time. Swapping the two would hand a mixed
    file's surface edges to ``Mesh1d`` as its channels -- the mislabelling the two
    separate fields exist to prevent.
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1]], dtype=np.int64),
        network_edges=np.array([[1, 2]], dtype=np.int64),
        topology_dimension=1,
    )

    network = _StubDriver(parsed).read("channels.stub")

    np.testing.assert_array_equal(network.edge_node_connectivity.data, [[1, 2]])


def test_a_one_dimensional_parse_builds_a_network_under_any_offered_name():
    """A 1D parse has no surface to build, so the surface name still yields a network.

    ``_wants_network`` ends by re-reading ``topology_dimension`` for a name that is not
    the network's own, and only the ``False`` outcome of that line was ever produced.
    The ``True`` one is what keeps ``mesh_name='mesh2d'`` from constructing a
    ``Mesh2d`` out of a parse that has no faces at all.
    """
    parsed = ParsedMesh(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        faces=None,
        edges=np.array([[0, 1], [1, 2]], dtype=np.int64),
        topology_dimension=1,
    )

    result = _StubDriver(parsed).read("channels.stub", mesh_name="mesh2d")

    assert isinstance(result, Mesh1d)
    assert result.n_edge == 2


def test_temporal_variable_carries_time_values_and_dimensions():
    """A variable with a time coordinate records it and names a time dimension."""
    parsed = _unit_square(
        variables={
            "wl": ParsedVariable(
                location="face",
                shape=(2, 2),
                values=np.array([[0.1, 0.2], [0.3, 0.4]]),
                time_values=np.array([0.0, 1.0]),
                units="m",
                standard_name="sea_surface_height",
                nodata=-999.0,
            )
        }
    )

    variable = _StubDriver(parsed).read("mesh.stub").get("wl")

    assert variable.dimensions == ("time", "n_face")
    assert variable.units == "m"
    assert variable.standard_name == "sea_surface_height"
    assert variable.nodata == -999.0
    np.testing.assert_allclose(variable.attributes["time_values"], [0.0, 1.0])


def test_build_variable_rejects_reserved_time_values_attribute():
    """A variable whose attributes claim 'time_values' is refused as a contradiction.

    'time_values' is written from ``ParsedVariable.time_values``; letting a driver also
    set it in ``attributes`` would publish two sources for one time axis.
    """
    import numpy as np
    import pytest

    from pyramids_mesh._base import BaseDriver, ParsedVariable

    parsed = ParsedVariable(
        location="node",
        shape=(3,),
        values=np.zeros(3),
        attributes={"time_values": np.array([0.0])},
    )
    with pytest.raises(ValueError, match="reserved"):
        BaseDriver()._build_data_variables({"depth": parsed}, "mesh2d")


def test_layered_variable_names_a_layer_dimension():
    """A variable carrying layer values is labelled ``(n_layer, <location>)``.

    Test scenario:
        A static 3-layer face variable of shape ``(3, 2)`` must be labelled
        ``("n_layer", "n_face")``. Without the layer dimension the same shape reads as
        ``("n_face",)`` -- one name for a two-axis array -- and pyramids then takes the
        leading axis for time.
    """
    parsed = _unit_square(
        variables={
            "u": ParsedVariable(
                location="face",
                shape=(3, 2),
                values=np.arange(6, dtype=float).reshape(3, 2),
                layer_values=np.array([0.0, 1.0, 2.0]),
            )
        }
    )

    variable = _StubDriver(parsed).read("mesh.stub").get("u")

    assert variable.dimensions == ("n_layer", "n_face"), (
        f"expected ('n_layer', 'n_face'), got {variable.dimensions}"
    )


def test_layered_temporal_variable_names_time_then_layer():
    """Time comes first, then the layer axis, then the element axis.

    Test scenario:
        ``(2, 3, 2)`` with both a time and a layer coordinate must be labelled
        ``("time", "n_layer", "n_face")``, the order pyramids' ``_layer_axis`` expects:
        element last, time wherever it is named, layer the remaining middle axis.
    """
    parsed = _unit_square(
        variables={
            "u": ParsedVariable(
                location="face",
                shape=(2, 3, 2),
                values=np.zeros((2, 3, 2)),
                time_values=np.array([0.0, 1.0]),
                layer_values=np.array([0.0, 1.0, 2.0]),
            )
        }
    )

    variable = _StubDriver(parsed).read("mesh.stub").get("u")

    assert variable.dimensions == ("time", "n_layer", "n_face"), (
        f"expected ('time', 'n_layer', 'n_face'), got {variable.dimensions}"
    )


def test_a_layered_variable_is_selectable_by_layer():
    """The layer axis a driver declares is the one pyramids indexes (issue #153).

    Test scenario:
        This is the end-to-end contract the layer plumbing exists for: after a driver
        publishes ``layer_values``, ``n_layer`` counts the layers, ``layer_values``
        returns the coordinate, and ``selection.isel_layer(1)`` yields that layer's row
        rather than a time step.
    """
    values = np.arange(6, dtype=float).reshape(3, 2)
    parsed = _unit_square(
        variables={
            "u": ParsedVariable(
                location="face",
                shape=(3, 2),
                values=values,
                layer_values=np.array([-0.5, -1.5, -2.5]),
            )
        }
    )

    dataset = _StubDriver(parsed).read("mesh.stub")

    assert dataset.n_layer == 3, f"expected 3 layers, got {dataset.n_layer}"
    assert dataset.layer_values == [-0.5, -1.5, -2.5], (
        f"expected [-0.5, -1.5, -2.5], got {dataset.layer_values}"
    )
    selected = np.asarray(dataset.selection.isel_layer(1).get("u").data)
    assert np.array_equal(selected, values[1]), (
        f"expected layer 1 to be {values[1]}, got {selected}"
    )


def test_layer_values_in_attributes_is_reserved():
    """``layer_values`` cannot also be set through ``attributes``.

    Test scenario:
        The coordinate is written from ``ParsedVariable.layer_values``, so a driver
        setting the same key in ``attributes`` would publish two layer coordinates that
        can disagree -- rejected, exactly as ``time_values`` is.
    """
    parsed = _unit_square(
        variables={
            "u": ParsedVariable(
                location="face",
                shape=(3, 2),
                values=np.zeros((3, 2)),
                layer_values=np.array([0.0, 1.0, 2.0]),
                attributes={"layer_values": np.array([9.0])},
            )
        }
    )

    driver = _StubDriver(parsed)

    with pytest.raises(ValueError, match="reserved"):
        driver.read("mesh.stub")
