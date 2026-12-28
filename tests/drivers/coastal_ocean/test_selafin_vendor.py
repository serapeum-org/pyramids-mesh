"""Tests for the TELEMAC Selafin driver against real files, not fixtures of our own.

Every other Selafin test builds its fixture with ``write_selafin`` and reads it back, so the
reader and the writer share one set of assumptions about the record layout and cannot
contradict each other. These tests break that circle: they run the reader over files written
by TELEMAC itself and by BlueKenue, and pin the numbers those files imply.

The decisive one is the ``IKLE`` row-versus-column order, which the format specifies row-major
(one element's ``NDP`` node ids contiguous) but which no fixture could confirm, because a
transposed writer paired with a transposed reader round-trips perfectly. A real file settles
it: read row-major the elements tessellate the domain exactly once, and read column-major they
do not.

The four samples are committed under ``tests/data/selafin/`` like every other fixture, so these
run offline in the ordinary suite with no marker and no download -- a check that only runs when
someone remembers to ask for it is not a check. ``tests/data/selafin/README.md`` records each
file's source, licence and what it covers.
"""

import pyramids  # noqa: F401  # isort:skip

import pathlib
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset, UnsupportedMeshFormatError

from pyramids_mesh.drivers.coastal_ocean.telemac import SelafinDriver

from .selafin_header import read_header

_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "selafin"


@pytest.fixture
def sample():
    """Return a resolver from a sample's name to its committed path.

    A fixture rather than a module constant so a missing file fails the test that needs it
    with the path it looked for, instead of at import time for the whole module.

    Returns:
        Callable[[str], str]: maps a file name under ``tests/data/selafin`` to its path.
    """

    def resolve(name: str) -> str:
        path = _SAMPLE_DIR / name
        assert path.exists(), f"missing committed sample: {path}"
        return str(path)

    return resolve


def _signed_areas(dataset: MeshDataset) -> np.ndarray:
    """Return the signed area of every triangular face, in node order."""
    connectivity = np.asarray(dataset.mesh.face_node_connectivity.data)
    x = np.asarray(dataset.mesh.node_x)[connectivity]
    y = np.asarray(dataset.mesh.node_y)[connectivity]
    return 0.5 * (
        x[:, 0] * (y[:, 1] - y[:, 2])
        + x[:, 1] * (y[:, 2] - y[:, 0])
        + x[:, 2] * (y[:, 0] - y[:, 1])
    )


def _transposed_areas(dataset: MeshDataset) -> np.ndarray:
    """Return the signed areas the file would give if ``IKLE`` were read column-major.

    Re-flattens the connectivity to the order it is stored in and reshapes it the other way
    round, which is what a transposed reader would have produced.
    """
    connectivity = np.asarray(dataset.mesh.face_node_connectivity.data)
    n_face, ndp = connectivity.shape
    flat = connectivity.reshape(-1)
    transposed = flat.reshape(ndp, n_face).T
    x = np.asarray(dataset.mesh.node_x)[transposed]
    y = np.asarray(dataset.mesh.node_y)[transposed]
    return 0.5 * (
        x[:, 0] * (y[:, 1] - y[:, 2])
        + x[:, 1] * (y[:, 2] - y[:, 0])
        + x[:, 2] * (y[:, 0] - y[:, 1])
    )


def _bbox_area(dataset: MeshDataset) -> float:
    """Return the area of the dataset's bounding box."""
    min_x, min_y, max_x, max_y = dataset.total_bounds
    return float((max_x - min_x) * (max_y - min_y))


def test_telemac_2d_output_reads_with_its_header_counts(sample):
    """A real TELEMAC 2D result file reads with the counts, variables and units it declares."""
    dataset = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (648, 1030)
    assert dataset.variable_names == [
        "VELOCITY U",
        "VELOCITY V",
        "WATER DEPTH",
        "FREE SURFACE",
        "BOTTOM",
        # Not a result series: the IPOBO boundary numbering, carried through the read.
        "boundary_node_number",
    ]
    assert dataset.get("VELOCITY U").units == "M/S"
    assert dataset.get("VELOCITY U").location == "node"
    assert dataset.get("VELOCITY U").data.shape == (17, 648)
    assert tuple(dataset.total_bounds) == pytest.approx(
        (-25000.0, -500.0, 25000.0, 500.0)
    )
    np.testing.assert_allclose(
        np.asarray(dataset.time_stamp)[:4], [0.0, 10000.0, 20000.0, 30000.0]
    )


def test_ikle_is_read_row_major_on_a_telemac_file(sample):
    """Row-major ``IKLE`` tessellates a real TELEMAC domain exactly once; column-major does not.

    This is the check no hand-built fixture can make: a transposed writer feeding a transposed
    reader agrees with itself. Against a file TELEMAC wrote, the row-major reading gives 1030
    counter-clockwise triangles whose areas sum to the domain's 50 km x 1 km footprint, while the
    column-major reading folds the mesh onto itself -- 537 inverted triangles covering 89 times
    the domain.
    """
    dataset = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")

    areas = _signed_areas(dataset)
    assert (areas > 0).all(), "every triangle should be counter-clockwise"
    assert np.abs(areas).sum() == pytest.approx(_bbox_area(dataset), rel=1e-6)

    transposed = _transposed_areas(dataset)
    assert (transposed < 0).sum() == 537
    assert np.abs(transposed).sum() > 80 * _bbox_area(dataset)


def test_every_node_of_a_telemac_file_is_referenced(sample):
    """No node is orphaned and no index escapes the declared range."""
    dataset = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")

    connectivity = np.asarray(dataset.mesh.face_node_connectivity.data)
    assert len(np.unique(connectivity)) == 648
    assert connectivity.min() == 0
    assert connectivity.max() == 647
    assert dataset.mesh.face_node_connectivity.original_start_index == 1


def test_bluekenue_written_geometry_reads_the_same_way(sample):
    """A file from a second, independent writer confirms the layout and the row-major order.

    ``qgismesh.slf`` was written by BlueKenue / QGIS rather than by TELEMAC, is big-endian, holds
    geometry only (one ``BOTTOM`` field, one step) and sits in projected UTM coordinates -- so it
    also covers the large-coordinate case the synthetic unit-square fixture cannot.
    """
    dataset = MeshDataset.read_file(sample("qgismesh.slf"), driver="selafin")

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (12814, 25007)
    assert dataset.variable_names == ["BOTTOM", "boundary_node_number"]
    assert dataset.total_bounds[0] == pytest.approx(315120.22, abs=0.01)
    assert dataset.total_bounds[3] == pytest.approx(5346307.5, abs=0.01)

    areas = _signed_areas(dataset)
    assert (areas > 0).all()
    assert np.abs(_transposed_areas(dataset)).sum() > 1000 * np.abs(areas).sum()


def test_crs_is_never_inferred_from_projected_coordinates(sample):
    """UTM-magnitude coordinates do not tempt the driver into guessing a CRS."""
    dataset = MeshDataset.read_file(sample("qgismesh.slf"), driver="selafin")

    assert dataset.crs is None


def test_a_genuine_layered_3d_file_is_read_as_layers(sample):
    """A real 3D file (``NDP=6`` prisms, 5 planes) reads as a layered mesh (issue #153).

    It was refused until the layer axis existed; reading it as flat 2D was never the
    alternative, since that returns every plane's nodes under 6-node faces.
    """
    path = sample("r3d_bump.slf")

    dataset = MeshDataset.read_file(path, driver="selafin")

    assert (dataset.n_node, dataset.n_face, dataset.n_layer) == (1452, 2620, 5), (
        f"expected (1452, 2620, 5), got "
        f"{(dataset.n_node, dataset.n_face, dataset.n_layer)}"
    )


def test_a_single_layer_extracted_from_a_3d_run_reads_as_2d(sample):
    """One layer extracted from a 3D run is a 2D triangular mesh and reads as one.

    ``r3d_bump_extracted_bottom_layer.slf`` carries ``IPARAM[6] = 5`` from the 3D run it came
    from, but its elements are ``NDP=3`` triangles: 2620 of them over 1452 nodes, tessellating
    the flume's 21.2 x 2.0 footprint exactly once. Keying the guard on the plane count refused
    it; keying it on ``NDP`` reads it.
    """
    dataset = MeshDataset.read_file(
        sample("r3d_bump_extracted_bottom_layer.slf"), driver="selafin"
    )

    assert (dataset.mesh.n_node, dataset.mesh.n_face) == (1452, 2620)
    areas = _signed_areas(dataset)
    assert (areas > 0).all()
    assert np.abs(areas).sum() == pytest.approx(41.92, rel=1e-4)
    assert dataset.get("ELEVATION Z").data.shape == (3, 1452)


def test_header_metadata_survives_the_read(sample):
    """The title, the start date and the boundary numbering reach the dataset.

    All three are in the header and were previously read only to keep the record count
    straight. Without the start date a series of seconds has no anchor, and the boundary
    numbering is an ordering that cannot be rederived from the topology.
    """
    dataset = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")

    assert dataset.global_attributes["title"] == "Sloped flume Rouse profile test"
    assert dataset.global_attributes["start_date"] == "1900-01-01T00:00:00"
    assert dataset.global_attributes["n_boundary_nodes"] == 264

    boundary = np.asarray(dataset.get("boundary_node_number").data)
    assert boundary.shape == (648,)
    assert np.count_nonzero(boundary) == 264
    assert boundary.max() == 264


def test_a_file_without_a_date_record_has_no_start_date(sample):
    """``start_date`` is absent rather than invented when the file declares no date.

    ``qgismesh.slf`` has ``IPARAM[9] = 0``, so there is no date record to anchor anything to
    and no key is added. Its title survives, short as it is.
    """
    dataset = MeshDataset.read_file(sample("qgismesh.slf"), driver="selafin")

    assert "start_date" not in dataset.global_attributes
    assert dataset.global_attributes["title"] == "new Selafin"


def test_the_boundary_record_is_read_even_when_iparam_claims_none(sample):
    """``IPOBO`` is read from its record, never trusted to ``IPARAM[7]``.

    BlueKenue writes a populated boundary record while leaving the boundary-point count at
    zero: ``qgismesh.slf`` has ``IPARAM[7] = 0`` and 619 non-zero ``IPOBO`` entries. Keying
    the read on the count would silently drop a real boundary numbering, so the record is
    always read and the count recomputed from it.
    """
    path = sample("qgismesh.slf")

    assert read_header(path)["iparam"][7] == 0

    dataset = MeshDataset.read_file(path, driver="selafin")
    boundary = np.asarray(dataset.get("boundary_node_number").data)
    assert np.count_nonzero(boundary) == 619
    assert dataset.global_attributes["n_boundary_nodes"] == 619


def test_can_open_accepts_every_file_the_read_handles(sample):
    """``can_open`` answers for readability, not merely for the format.

    Auto-detection trusts it, so the sniff and the read must agree about every file.
    Both now resolve the layering through one shared rule, so the layered 3D file is
    accepted here exactly because the read handles it. The refusals this sniff must
    decline are pinned separately, by
    ``test_the_sniff_declines_what_the_read_refuses`` and the parallel and
    plane-count cases beside it.
    """
    driver = SelafinDriver()

    assert driver.can_open(sample("r2d_tidal_flats.slf")) is True
    assert driver.can_open(sample("qgismesh.slf")) is True
    assert driver.can_open(sample("r3d_bump_extracted_bottom_layer.slf")) is True
    assert driver.can_open(sample("r3d_bump.slf")) is True


def test_round_trip_of_a_real_file_preserves_every_value(tmp_path, sample):
    """Write a real file back out and read it again: mesh, times and values all survive."""
    source = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")
    out = tmp_path / "round_trip.slf"
    source.io.to_file(str(out), driver="selafin")
    back = MeshDataset.read_file(str(out), driver="selafin")

    assert (back.mesh.n_node, back.mesh.n_face) == (648, 1030)
    np.testing.assert_array_equal(
        np.asarray(source.mesh.face_node_connectivity.data),
        np.asarray(back.mesh.face_node_connectivity.data),
    )
    np.testing.assert_allclose(source.mesh.node_x, back.mesh.node_x)
    np.testing.assert_allclose(source.mesh.node_y, back.mesh.node_y)
    np.testing.assert_allclose(
        np.asarray(source.time_stamp), np.asarray(back.time_stamp)
    )
    assert back.variable_names == source.variable_names
    for name in source.variable_names:
        np.testing.assert_allclose(
            np.asarray(source.get(name).data), np.asarray(back.get(name).data)
        )


def test_round_trip_of_a_real_file_preserves_its_header(tmp_path, sample):
    """A written file keeps the source's identity instead of the writer's defaults.

    The title is the run's own name, the date record is the anchor for the time axis, and
    ``IPOBO`` is what TELEMAC needs to attach boundary conditions -- a file written with all
    three zeroed out is geometry that no longer belongs to the model that produced it.
    """
    source = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")
    out = tmp_path / "round_trip.slf"
    source.io.to_file(str(out), driver="selafin")

    header = read_header(out)

    assert header["title"] == "Sloped flume Rouse profile test"
    assert header["iparam"][7] == 264
    assert header["iparam"][9] == 1
    assert header["date"] == [1900, 1, 1, 0, 0, 0]
    assert np.count_nonzero(header["ipobo"]) == 264

    back = MeshDataset.read_file(str(out), driver="selafin")
    assert back.global_attributes["title"] == "Sloped flume Rouse profile test"
    assert back.global_attributes["start_date"] == "1900-01-01T00:00:00"
    assert back.global_attributes["n_boundary_nodes"] == 264


def test_the_boundary_numbering_is_not_written_as_a_result_series(tmp_path, sample):
    """``IPOBO`` goes back into its own record, not into the variable list.

    It arrives as a node variable so that it survives a read, which makes it a candidate for
    the data slabs; writing it there would invent a sixth result and shift the record layout.
    """
    source = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")
    out = tmp_path / "round_trip.slf"
    source.io.to_file(str(out), driver="selafin")

    names = read_header(out)["names"]

    assert len(names) == 5
    assert names == [
        "VELOCITY U",
        "VELOCITY V",
        "WATER DEPTH",
        "FREE SURFACE",
        "BOTTOM",
    ]


def _prism_file_with_plane_count(source, destination, planes):
    """Copy a prism file, overwriting its ``IPARAM[6]`` plane count.

    Args:
        source: The 3D sample to copy.
        destination: Where to write the patched copy.
        planes: The plane count to stamp into ``IPARAM[6]``.

    Returns:
        str: The patched file's path.
    """
    data = bytearray(pathlib.Path(source).read_bytes())
    # Walk the records to find IPARAM's payload: title, the two counts, one record per
    # variable name, then IPARAM itself.
    offset = 0

    def skip():
        nonlocal offset
        length = int.from_bytes(data[offset : offset + 4], "big")
        start = offset + 4
        offset = start + length + 4
        return start, length

    skip()
    start, _ = skip()
    n_variables = int.from_bytes(data[start : start + 4], "big") + int.from_bytes(
        data[start + 4 : start + 8], "big"
    )
    for _ in range(n_variables):
        skip()
    start, _ = skip()
    data[start + 4 * 6 : start + 4 * 7] = int(planes).to_bytes(4, "big")
    pathlib.Path(destination).write_bytes(bytes(data))
    return str(destination)


def test_a_prism_file_whose_counts_do_not_divide_is_refused(tmp_path, sample):
    """Prisms are read only when the surface mesh really divides out of the 3D counts.

    ``r3d_bump.slf`` is 7260 nodes / 10480 elements. Stamping ``NPLAN=7`` leaves
    ``7260 % 7 == 1``, so no stacked-plane layout can hold and the file is refused rather
    than read as a mesh that would be silently wrong.
    """
    path = _prism_file_with_plane_count(
        sample("r3d_bump.slf"), tmp_path / "bad_planes.slf", 7
    )

    with pytest.raises(FileFormatNotSupportedError, match="do not divide"):
        SelafinDriver().read(path)


@pytest.mark.parametrize("planes", [0, 1])
def test_a_prism_file_claiming_fewer_than_two_planes_is_refused(
    tmp_path, sample, planes
):
    """A prism file cannot declare 0 or 1 planes, and asking is not a division by zero.

    Test scenario:
        A stacked layout needs at least two planes to hold one prism layer. ``NPLAN=1``
        is the dangerous value: the prism-layer count is ``NELEM % (NPLAN - 1)``, so a
        rule that divided before checking the plane count would raise
        ``ZeroDivisionError`` instead of refusing the file. Both values must come
        back as an ordinary refusal, from the read and from the sniff alike.

        The refusal must also say *why*. Blaming divisibility here would be
        self-contradictory: ``7260 % 1 == 0``, so a message printing
        ``expected NPOIN % NPLAN == 0`` states an expectation this file satisfies, and
        for ``NPLAN=0`` that term is not even defined. The reason is the plane count.
    """
    path = _prism_file_with_plane_count(
        sample("r3d_bump.slf"), tmp_path / f"planes_{planes}.slf", planes
    )

    with pytest.raises(FileFormatNotSupportedError, match="at least two") as excinfo:
        SelafinDriver().read(path)
    assert "do not divide" not in str(excinfo.value), (
        "the counts do divide (or the division is undefined) when NPLAN < 2; the "
        "refusal must name the plane count as the reason instead"
    )
    assert SelafinDriver().can_open(path) is False, (
        f"the sniff must decline a prism file claiming {planes} plane(s) too"
    )


def test_the_sniff_declines_what_the_read_refuses(tmp_path, sample):
    """``can_open`` must decline the non-dividing prism file the read refuses.

    The sniff and the read share one layering rule precisely so this cannot drift.
    """
    path = _prism_file_with_plane_count(
        sample("r3d_bump.slf"), tmp_path / "bad_planes.slf", 7
    )

    assert SelafinDriver().can_open(path) is False


def test_refusing_a_file_is_the_documented_error_type(tmp_path, sample):
    """A refusal is a format error, not a bare ``ValueError`` from the record helpers."""
    driver = SelafinDriver()
    path = _prism_file_with_plane_count(
        sample("r3d_bump.slf"), tmp_path / "bad_planes.slf", 7
    )

    with pytest.raises(FileFormatNotSupportedError):
        driver.read(path)


def test_the_shared_header_helper_agrees_with_the_driver(sample):
    """The test helper's record walk matches the driver's on every committed sample.

    The helper is deliberately a separate implementation -- reading a written file back
    through the code that wrote it would make these tests circular -- which means the two
    can drift. This pins them together on real files, including the big-endian ones and the
    one with no date record. Its own doctest is not collected by CI (`--doctest-modules`
    targets `src/`), so this is what verifies the documented behaviour.
    """
    from pyramids_mesh._binary import detect_endianness
    from pyramids_mesh.drivers.coastal_ocean.telemac import _peek_header

    for name in ("r2d_tidal_flats.slf", "qgismesh.slf", "r3d_bump.slf"):
        path = sample(name)
        header = read_header(path)
        iparam, ndp, nelem, npoin = _peek_header(
            path, detect_endianness(path, expect_first_record=80)
        )

        assert header["ndp"] == ndp, f"{name}: ndp {header['ndp']} vs driver {ndp}"
        assert header["iparam"] == iparam.tolist(), f"{name}: IPARAM disagrees"
        assert len(header["ipobo"]) == header["npoin"], f"{name}: IPOBO length"
        assert (header["nelem"], header["npoin"]) == (nelem, npoin), (
            f"{name}: counts {(header['nelem'], header['npoin'])} vs driver "
            f"{(nelem, npoin)}"
        )

    # The date record is read exactly when the flag says it is there: qgismesh has no
    # flag, and reading one anyway would consume the dimensions record.
    assert read_header(sample("qgismesh.slf"))["date"] is None
    assert read_header(sample("r2d_tidal_flats.slf"))["date"] == [1900, 1, 1, 0, 0, 0]


class TestLayered3dRead:
    """Reading a layered 3D Selafin (``NDP=6`` prisms), issue #153."""

    @staticmethod
    def _read(sample):
        """Read the committed 3D sample.

        Returns:
            MeshDataset: The layered dataset.
        """
        return MeshDataset.read_file(sample("r3d_bump.slf"), driver="selafin")

    def test_the_surface_mesh_is_the_first_plane(self, sample):
        """A 5-plane file of 7260 nodes / 10480 prisms yields a 1452/2620 surface.

        Test scenario:
            ``NPOIN / NPLAN`` and ``NELEM / (NPLAN - 1)`` are both exact for this file,
            and TELEMAC's own single-plane extraction of the same run
            (``r3d_bump_extracted_bottom_layer.slf``) is 1452 nodes / 2620 triangles --
            so those are the counts, not an approximation.
        """
        dataset = self._read(sample)

        assert dataset.n_node == 1452, f"expected 1452 nodes, got {dataset.n_node}"
        assert dataset.n_face == 2620, f"expected 2620 faces, got {dataset.n_face}"

    def test_the_layer_axis_is_exposed(self, sample):
        """The 5 planes arrive as a layer axis, not folded into time or nodes.

        Test scenario:
            ``n_layer`` is the plane count from ``IPARAM[6]``, and ``layer_values`` is the
            plane index: ``ELEVATION Z`` varies per node, so there is no single scalar
            depth per layer to use instead.
        """
        dataset = self._read(sample)

        assert dataset.n_layer == 5, f"expected 5 layers, got {dataset.n_layer}"
        assert dataset.layer_values == [0, 1, 2, 3, 4], (
            f"expected plane indices [0..4], got {dataset.layer_values}"
        )

    def test_a_variable_is_shaped_time_layer_node(self, sample):
        """Each variable is ``(n_time, 5, 1452)``, the layout pyramids indexes.

        Test scenario:
            The file's per-step slab is 7260 values; reshaped on the stacked-plane layout
            it is 5 planes of 1452. The dimension names must say so, or the layer axis
            reads as a second time axis.
        """
        dataset = self._read(sample)
        variable = dataset.get("VELOCITY U")

        assert variable.shape[1:] == (5, 1452), (
            f"expected (..., 5, 1452), got {variable.shape}"
        )
        assert variable.dimensions == ("time", "n_layer", "n_node"), (
            f"expected ('time', 'n_layer', 'n_node'), got {variable.dimensions}"
        )

    def test_the_bottom_plane_equals_telemacs_own_extraction(self, sample):
        """Plane 0 matches the single-layer file TELEMAC extracted from the same run.

        Test scenario:
            This is the external check on the whole derivation: ``r3d_bump.slf`` read as
            layers, bottom plane, versus ``r3d_bump_extracted_bottom_layer.slf`` read as
            a plain 2D mesh. Same run, same values -- if the plane ordering or the
            reshape were wrong, these would differ.
        """
        bottom = self._read(sample).selection.isel_layer(0)
        extracted = MeshDataset.read_file(
            sample("r3d_bump_extracted_bottom_layer.slf"), driver="selafin"
        )

        assert bottom.n_node == extracted.n_node, (
            f"{bottom.n_node} nodes vs {extracted.n_node}"
        )
        mine = np.asarray(bottom.get("VELOCITY U").data)[0]
        theirs = np.asarray(extracted.get("VELOCITY U").data)[0]
        assert np.allclose(mine, theirs), (
            f"bottom plane differs from TELEMAC's extraction: "
            f"max |diff| = {np.abs(mine - theirs).max()}"
        )

    def test_the_boundary_numbering_stays_three_dimensional(self, sample):
        """IPOBO is a 3D ordering, so it is carried layered rather than sliced.

        Test scenario:
            The record holds 7260 entries with 1410 non-zero -- 282 per plane, and the
            planes are **not** identical. Slicing it to the surface would silently drop
            1128 of those entries, so it is published as ``(5, 1452)``.
        """
        variable = self._read(sample).get("boundary_node_number")

        assert variable.shape == (5, 1452), f"expected (5, 1452), got {variable.shape}"
        values = np.asarray(variable.data)
        assert int((values != 0).sum()) == 1410, (
            f"expected 1410 non-zero boundary numbers, got {int((values != 0).sum())}"
        )

    def test_can_open_accepts_a_3d_file(self, sample):
        """Auto-detection must pick up a 3D file now that the read works.

        Test scenario:
            ``can_open`` previously returned ``False`` for ``NDP=6`` so that the sniff
            agreed with a read that refused; with the read supported it must agree the
            other way, or ``read_file`` without an explicit driver still fails.
        """
        dataset = MeshDataset.read_file(sample("r3d_bump.slf"))

        assert dataset.n_layer == 5, (
            f"auto-detected read gave n_layer={dataset.n_layer}"
        )

    def test_a_2d_file_is_unchanged(self, sample):
        """The 2D path keeps its exact previous behaviour.

        Test scenario:
            ``r2d_tidal_flats.slf`` (``NDP=3``, ``NPLAN=0``) must still read 648 nodes /
            1030 faces with no layer axis -- the regression guard for the 3D work.
        """
        dataset = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")

        assert (dataset.n_node, dataset.n_face) == (648, 1030), (
            f"expected (648, 1030), got {(dataset.n_node, dataset.n_face)}"
        )
        assert dataset.n_layer is None, f"expected no layer axis, got {dataset.n_layer}"

    def test_a_single_plane_extracted_file_is_not_treated_as_3d(self, sample):
        """``NDP`` decides, not the inherited plane count.

        Test scenario:
            ``r3d_bump_extracted_bottom_layer.slf`` carries its parent's ``IPARAM[6]=5``
            while its elements are plain triangles. Keying on the plane count would read
            it as layered and corrupt it; keying on ``NDP=3`` reads it as the 2D mesh it
            is.
        """
        dataset = MeshDataset.read_file(
            sample("r3d_bump_extracted_bottom_layer.slf"), driver="selafin"
        )

        assert (dataset.n_node, dataset.n_face) == (1452, 2620), (
            f"expected (1452, 2620), got {(dataset.n_node, dataset.n_face)}"
        )
        assert dataset.n_layer is None, f"expected no layer axis, got {dataset.n_layer}"

    def test_a_lazy_layered_read_loads_the_shape_it_declared(self, sample):
        """A deferred layered variable loads exactly the shape its header promised.

        Test scenario:
            The lazy path declares ``(n_time, nplan, surface_npoin)`` from the header
            while the loader splits the planes itself, so the two can disagree without
            anything noticing: a loader left flat would hand back ``(3, 7260)``
            against a declared ``(3, 5, 1452)``, and every other layered test reads
            eagerly. Each variable is checked against its own declaration and
            against the eager read of the same file, value for value.
        """
        lazy = MeshDataset.read_file(
            sample("r3d_bump.slf"), driver="selafin", lazy=True
        )
        eager = self._read(sample)

        for name in eager.variable_names:
            declared = lazy.get(name).shape
            loaded = np.asarray(lazy.get(name).data)
            assert loaded.shape == tuple(declared), (
                f"{name}: declared {tuple(declared)}, loaded {loaded.shape}"
            )
            np.testing.assert_allclose(
                loaded,
                np.asarray(eager.get(name).data),
                err_msg=f"{name} differs between the lazy and eager layered reads",
            )


class TestLayered3dWrite:
    """Writing a layered 3D Selafin back out (issue #153)."""

    def test_a_3d_file_round_trips(self, tmp_path, sample):
        """Read a real 3D file, write it, read it back: every count and value survives.

        Test scenario:
            ``r3d_bump.slf`` is 1452 surface nodes over 5 planes with 2620 surface
            triangles. The written file must declare the 3D counts again -- NDP=6,
            NPOIN=7260, NELEM=10480, NPLAN=5 -- so that reading it back gives the same
            layered mesh, not a 2D one.
        """
        source = MeshDataset.read_file(sample("r3d_bump.slf"), driver="selafin")
        out = tmp_path / "round_trip_3d.slf"

        source.io.to_file(str(out), driver="selafin")
        back = MeshDataset.read_file(str(out), driver="selafin")

        assert (back.n_node, back.n_face, back.n_layer) == (1452, 2620, 5), (
            f"expected (1452, 2620, 5), got {(back.n_node, back.n_face, back.n_layer)}"
        )
        for name in source.variable_names:
            np.testing.assert_allclose(
                np.asarray(source.get(name).data),
                np.asarray(back.get(name).data),
                err_msg=f"{name} changed across the 3D round trip",
            )

    def test_the_written_header_declares_the_3d_counts(self, tmp_path, sample):
        """The written file's own header says 6-node prisms over 5 planes.

        Test scenario:
            Read back through the independent header walker rather than the driver, so a
            writer that stamped the surface counts instead of the 3D ones is caught here
            rather than hidden by a reader that agrees with it.
        """
        source = MeshDataset.read_file(sample("r3d_bump.slf"), driver="selafin")
        out = tmp_path / "round_trip_3d.slf"

        source.io.to_file(str(out), driver="selafin")
        header = read_header(str(out))

        assert header["ndp"] == 6, f"expected NDP=6, got {header['ndp']}"
        assert header["npoin"] == 7260, f"expected NPOIN=7260, got {header['npoin']}"
        assert header["nelem"] == 10480, f"expected NELEM=10480, got {header['nelem']}"
        assert header["iparam"][6] == 5, (
            f"expected NPLAN=5 in IPARAM[6], got {header['iparam'][6]}"
        )

    def test_the_boundary_numbering_survives_the_round_trip(self, tmp_path, sample):
        """All 1410 non-zero IPOBO entries come back, not just the surface plane's 282.

        Test scenario:
            The layered IPOBO is flattened back into the record plane-major. Writing only
            the surface plane would return 282 non-zero entries out of 7260.
        """
        source = MeshDataset.read_file(sample("r3d_bump.slf"), driver="selafin")
        out = tmp_path / "round_trip_3d.slf"

        source.io.to_file(str(out), driver="selafin")
        header = read_header(str(out))

        nonzero = sum(1 for value in header["ipobo"] if value)
        assert nonzero == 1410, f"expected 1410 non-zero IPOBO entries, got {nonzero}"

    def test_a_2d_write_is_unchanged(self, tmp_path, sample):
        """The 2D write path keeps its exact previous behaviour.

        Test scenario:
            ``r2d_tidal_flats.slf`` round-trips to NDP=3, NPOIN=648, NELEM=1030 and a
            zero plane count -- the regression guard for the extrusion work.
        """
        source = MeshDataset.read_file(sample("r2d_tidal_flats.slf"), driver="selafin")
        out = tmp_path / "round_trip_2d.slf"

        source.io.to_file(str(out), driver="selafin")
        header = read_header(str(out))

        assert (header["ndp"], header["npoin"], header["nelem"]) == (3, 648, 1030), (
            f"expected (3, 648, 1030), got "
            f"{(header['ndp'], header['npoin'], header['nelem'])}"
        )
        assert header["iparam"][6] == 0, (
            f"a 2D file must declare no planes, got {header['iparam'][6]}"
        )
