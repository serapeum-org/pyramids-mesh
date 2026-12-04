"""Unit tests for the DFSU reader's pure helpers, without the ``mikeio`` backend.

``mike.py`` imports ``mikeio`` lazily, so its helper functions can be exercised on the
plain ``dev`` environment with light duck-typed doubles -- no ``dhi`` extra needed. The
full read against a real ``.dfsu`` file lives in ``test_dfsu.py`` (skipped without
``mikeio``); this file covers the projection mapping (D1) with fast, backend-free cases.
"""

import pyramids  # noqa: F401  # isort:skip

import types

import pytest
from pyramids.base._errors import FileFormatNotSupportedError

import numpy as np

from pyramids_mesh.drivers.coastal_ocean.mike import (
    _DfsuReader,
    _boundary_code_variable,
    _geometry_crs,
    _require_horizontal_2d,
)


def _geometry(projection):
    """A minimal geometry double carrying only a ``projection`` attribute."""
    return types.SimpleNamespace(projection=projection)


class TestGeometryCrs:
    """D1 -- the DFSU projection mikeio exposes is surfaced, not dropped."""

    @pytest.mark.parametrize("label", ["UTM-33", "UTM-32", "LONG/LAT", "NON-UTM"])
    def test_dhi_label_is_not_guessed(self, label):
        """A DHI-internal projection label maps to ``None`` rather than a fake CRS."""
        assert _geometry_crs(_geometry(label)) is None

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


class TestRequireHorizontal2d:
    """D2/D3 -- only the horizontal 2-D flexible mesh is read; other kinds are refused.

    The guard keys on the geometry's exact class name, which is what ``mikeio`` names each
    kind, so a double named after the real mikeio class exercises the real behaviour
    without the backend. ``GeometryFM2D`` is the one accepted name.
    """

    def test_accepts_plain_fm2d(self):
        """A plain horizontal 2-D flexible-mesh geometry is accepted (no raise)."""

        class GeometryFM2D:  # noqa: D401 - name is the signal the guard checks
            pass

        _require_horizontal_2d(GeometryFM2D(), "domain.dfsu")

    @pytest.mark.parametrize(
        "geometry_class_name",
        [
            "GeometryFM3D",
            "GeometryFMVerticalProfile",
            "GeometryFMVerticalColumn",
            "GeometryFMAreaSpectrum",
            "GeometryFMLineSpectrum",
            "GeometryFMPointSpectrum",
        ],
    )
    def test_refuses_non_horizontal_geometries(self, geometry_class_name):
        """Layered 3-D, vertical and spectral DFSU geometries are refused by name."""
        geometry = type(geometry_class_name, (), {})()
        with pytest.raises(FileFormatNotSupportedError, match=geometry_class_name):
            _require_horizontal_2d(geometry, "domain.dfsu")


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
