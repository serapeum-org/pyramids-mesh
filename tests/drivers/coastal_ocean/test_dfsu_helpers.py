"""Unit tests for the DFSU reader's pure helpers, without the ``mikeio`` backend.

``mike.py`` imports ``mikeio`` lazily, so its helper functions can be exercised on the
plain ``dev`` environment with light duck-typed doubles -- no ``dhi`` extra needed. The
full read against a real ``.dfsu`` file lives in ``test_dfsu.py`` (skipped without
``mikeio``); this file covers the projection mapping (D1) with fast, backend-free cases.
"""

import pyramids  # noqa: F401  # isort:skip

import types

import pytest

from pyramids_mesh.drivers.coastal_ocean.mike import _geometry_crs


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
