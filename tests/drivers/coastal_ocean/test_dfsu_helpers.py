"""Unit tests for the DFSU reader's pure helpers, without the ``mikeio`` backend.

``mike.py`` imports ``mikeio`` lazily, so its helper functions can be exercised on the
plain ``dev`` environment with light duck-typed doubles -- no ``dhi`` extra needed. The
full read against a real ``.dfsu`` file lives in ``test_dfsu.py`` (skipped without
``mikeio``); this file covers the projection mapping (D1) with fast, backend-free cases.
"""

import pyramids  # noqa: F401  # isort:skip

import types

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError

from pyramids_mesh.drivers.coastal_ocean.mike import (
    _boundary_code_variable,
    _dfsu_projection,
    _DfsuReader,
    _DfsuWriter,
    _geometry_crs,
    _geometry_kind,
    _is_uniform_sigma,
)


def _geometry(projection):
    """A minimal geometry double carrying only a ``projection`` attribute."""
    return types.SimpleNamespace(projection=projection)


def _named_geometry(class_name, **attrs):
    """A geometry double whose class name is ``class_name`` (what the guard keys on)."""
    obj = type(class_name, (), {})()
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


class TestGeometryCrs:
    """D1 -- the DFSU projection mikeio exposes is surfaced, not dropped."""

    @pytest.mark.parametrize(
        "label, epsg", [("UTM-33", 32633), ("UTM-32", 32632), ("LONG/LAT", 4326)]
    )
    def test_bare_dhi_label_resolves_to_wgs84(self, label, epsg):
        """A bare UTM-NN / LONG-LAT label resolves to its WGS84 EPSG, with a warning (S1)."""
        with pytest.warns(UserWarning, match="assuming WGS84"):
            assert _geometry_crs(_geometry(label)) == epsg

    def test_unknown_label_stays_none(self):
        """A label whose datum cannot be assumed (e.g. ``NON-UTM``) stays ``None``."""
        import warnings as _w

        with _w.catch_warnings():
            _w.simplefilter("error")
            assert _geometry_crs(_geometry("NON-UTM")) is None

    def test_missing_projection_is_none(self):
        """A geometry with no projection (``None``) maps to ``None``."""
        assert _geometry_crs(_geometry(None)) is None

    def test_absent_projection_attribute_is_none(self):
        """A geometry object without a ``projection`` attribute maps to ``None``."""
        assert _geometry_crs(types.SimpleNamespace()) is None

    def test_valid_epsg_is_carried(self):
        """A numeric projection the PROJ database validates is carried as an EPSG int."""
        assert _geometry_crs(_geometry("32633")) == 32633

    def test_valid_wkt_is_carried(self):
        """A real WKT projection string is carried through verbatim."""
        from osgeo import osr

        reference = osr.SpatialReference()
        reference.ImportFromEPSG(32633)
        wkt = reference.ExportToWkt()
        assert _geometry_crs(_geometry(wkt)) == wkt


class TestIsUniformSigma:
    """D2′ -- the uniform-sigma test that decides whether a 3-D file is read as layered."""

    def test_uniform_sigma_is_true(self):
        """No z-layers and an equal layer count per column is uniform sigma."""
        geometry = _named_geometry(
            "GeometryFM3D", n_z_layers=0, n_layers_per_column=[10, 10, 10]
        )
        assert _is_uniform_sigma(geometry) is True

    def test_any_z_layers_is_not_uniform_sigma(self):
        """A sigma-z file (z-layers present) is ragged, not uniform sigma."""
        geometry = _named_geometry(
            "GeometryFM3D", n_z_layers=2, n_layers_per_column=[10, 10]
        )
        assert _is_uniform_sigma(geometry) is False

    def test_ragged_column_counts_are_not_uniform_sigma(self):
        """Columns with differing layer counts are ragged, not uniform sigma."""
        geometry = _named_geometry(
            "GeometryFM3D", n_z_layers=0, n_layers_per_column=[10, 9, 10]
        )
        assert _is_uniform_sigma(geometry) is False

    def test_empty_is_not_uniform_sigma(self):
        """No per-column counts at all is not uniform sigma."""
        geometry = _named_geometry("GeometryFM3D", n_z_layers=0, n_layers_per_column=[])
        assert _is_uniform_sigma(geometry) is False


class TestGeometryKind:
    """D2/D3/D2′ -- classify the geometry: 2-D, uniform-sigma layered, or refused.

    The classifier keys on the geometry's exact class name, which is what ``mikeio`` names
    each kind, so a double named after the real mikeio class exercises the real behaviour
    without the backend.
    """

    def test_plain_fm2d_is_2d(self):
        """A plain horizontal 2-D flexible-mesh geometry classifies as 2-D."""
        assert _geometry_kind(_named_geometry("GeometryFM2D"), "domain.dfsu") == "2d"

    def test_uniform_sigma_fm3d_is_layered(self):
        """A uniform-sigma 3-D geometry classifies as layered."""
        geometry = _named_geometry(
            "GeometryFM3D", n_z_layers=0, n_layers_per_column=[10, 10, 10]
        )
        assert _geometry_kind(geometry, "domain.dfsu") == "layered"

    def test_ragged_fm3d_is_refused(self):
        """A ragged sigma-z / z-layer 3-D geometry is refused, naming it ragged."""
        geometry = _named_geometry(
            "GeometryFM3D", n_z_layers=3, n_layers_per_column=[10, 10]
        )
        with pytest.raises(FileFormatNotSupportedError, match="ragged"):
            _geometry_kind(geometry, "domain.dfsu")

    @pytest.mark.parametrize(
        "geometry_class_name",
        [
            "GeometryFMVerticalProfile",
            "GeometryFMVerticalColumn",
            "GeometryFMAreaSpectrum",
            "GeometryFMLineSpectrum",
            "GeometryFMPointSpectrum",
        ],
    )
    def test_vertical_and_spectral_are_refused(self, geometry_class_name):
        """Vertical-profile/column and spectral DFSU geometries are refused by name."""
        geometry = _named_geometry(geometry_class_name)
        with pytest.raises(FileFormatNotSupportedError, match=geometry_class_name):
            _geometry_kind(geometry, "domain.dfsu")


class TestFaces:
    """D6 -- an empty element table is a clear format error, not a bare ValueError."""

    def test_empty_element_table_is_refused(self):
        """An empty element table raises FileFormatNotSupportedError, not ValueError."""
        with pytest.raises(FileFormatNotSupportedError, match="empty element table"):
            _DfsuReader._faces([], "empty.dfsu")

    def test_mixed_triangles_and_quads_pad_to_fill(self):
        """A mixed table pads triangles to the widest row with -1."""
        faces = _DfsuReader._faces([[0, 1, 2], [0, 1, 2, 3]], "domain.dfsu")
        assert faces.shape == (2, 4)
        assert faces[0].tolist() == [0, 1, 2, -1]
        assert faces[1].tolist() == [0, 1, 2, 3]
        assert faces.dtype == np.int64


class TestBoundaryCodeVariable:
    """D4 -- the DFSU per-node boundary code is carried as a node variable."""

    def test_codes_become_a_node_variable(self):
        """A codes array matching the node count becomes a node-located int variable."""
        geometry = types.SimpleNamespace(codes=[0, 1, 1, 2])
        variable = _boundary_code_variable(geometry, 4)
        assert variable is not None
        assert variable.location == "node"
        assert variable.shape == (4,)
        assert variable.values.tolist() == [0, 1, 1, 2]
        assert variable.values.dtype == np.int64

    def test_no_codes_is_none(self):
        """A geometry exposing no codes yields no variable (not an error)."""
        assert _boundary_code_variable(types.SimpleNamespace(), 4) is None

    def test_mismatched_length_is_none(self):
        """A codes array that does not match the node count is skipped, not forced."""
        geometry = types.SimpleNamespace(codes=[0, 1, 1])
        assert _boundary_code_variable(geometry, 4) is None


class TestDfsuProjectionWrite:
    """D5 -- the DHI projection string the writer emits for a dataset's CRS."""

    @pytest.mark.parametrize(
        "crs, expected",
        [
            (4326, "LONG/LAT"),
            (32633, "UTM-33"),
            (32601, "UTM-1"),
            (32660, "UTM-60"),
            (
                2271,
                "NON-UTM",
            ),  # a non-WGS84 EPSG cannot be named -> no-datum placeholder
            (None, "NON-UTM"),  # no CRS -> placeholder the reader maps back to None
            ("a wkt string", "NON-UTM"),
        ],
    )
    def test_dfsu_projection(self, crs, expected):
        """A WGS84 UTM/geographic EPSG inverts to its DHI name; anything else is NON-UTM.

        The fallback is NON-UTM, not LONG/LAT: LONG/LAT now resolves to EPSG:4326, so using
        it for a no-CRS mesh would fabricate a CRS on the round trip.
        """
        mesh = types.SimpleNamespace(crs=crs)
        assert _dfsu_projection(mesh) == expected


class TestDfsuWriterTimeIndex:
    """D5 -- the writer's seconds-from-start -> datetime reconstruction."""

    def test_time_index_from_seconds(self):
        """A variable's seconds time axis becomes a datetime index with the same spacing."""
        import pandas as pd

        variable = types.SimpleNamespace(attributes={"time_values": [0.0, 3600.0]})
        index = _DfsuWriter._time_index(pd, variable, 2)
        assert len(index) == 2
        assert (index[1] - index[0]).total_seconds() == 3600.0

    def test_time_index_fallback_without_time_values(self):
        """With no time axis, a 1-second-step index of the right length is synthesised."""
        import pandas as pd

        variable = types.SimpleNamespace(attributes={})
        index = _DfsuWriter._time_index(pd, variable, 3)
        assert len(index) == 3
