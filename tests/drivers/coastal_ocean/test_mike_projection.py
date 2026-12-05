"""Tests for the shared DHI MIKE projection mapping (``_mike_projection``).

The mapping is lifted out of the ``mike21`` reader so both MIKE drivers (ASCII ``mike21``
and binary ``dfsu``) resolve a projection field the same way: a validated WKT/EPSG is
carried, a bare DHI label (``UTM-NN`` / ``LONG/LAT``) is resolved to its WGS84 EPSG with a
warning (S1), any other/unknown label is left ``None``, and a missing field maps to ``None``.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

import pytest

from pyramids_mesh.drivers.coastal_ocean._mike_projection import (
    _projection_to_crs,
    _wgs84_epsg_for_label,
)


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_missing_projection_is_none(missing):
    """``None``, empty and whitespace-only projections all map to ``None``."""
    assert _projection_to_crs(missing) is None


@pytest.mark.parametrize(
    "label, epsg",
    [("UTM-33", 32633), ("UTM-32", 32632), ("utm-1", 32601), ("LONG/LAT", 4326)],
)
def test_bare_dhi_label_resolves_to_wgs84_with_warning(label, epsg):
    """A bare UTM-NN / LONG-LAT label resolves to its WGS84 EPSG and warns (S1)."""
    with pytest.warns(UserWarning, match="assuming WGS84"):
        assert _projection_to_crs(label) == epsg


@pytest.mark.parametrize(
    "label", ["NON-UTM", "UTM-ED50-33", "Danish System 34", "UTM-", "UTM-61", "UTM-99"]
)
def test_unknown_or_datum_qualified_label_stays_none(label):
    """A label whose datum cannot be assumed is left ``None``, and emits no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning here is a failure
        assert _projection_to_crs(label) is None


@pytest.mark.parametrize(
    "label, epsg",
    [("UTM-33", 32633), ("utm-60", 32660), ("LONG/LAT", 4326), ("long/lat", 4326)],
)
def test_wgs84_epsg_for_label_mapping(label, epsg):
    """The bare-label helper maps UTM zones (326NN) and LONG/LAT (4326), case-insensitive."""
    assert _wgs84_epsg_for_label(label) == epsg


@pytest.mark.parametrize("label", ["NON-UTM", "UTM-0", "UTM-61", "", "PROJCS[...]"])
def test_wgs84_epsg_for_label_rejects_non_bare_labels(label):
    """The helper returns ``None`` for anything but a bare in-range UTM / LONG-LAT label."""
    assert _wgs84_epsg_for_label(label) is None


def test_valid_epsg_is_carried_as_int():
    """A numeric projection the PROJ database validates is carried as an EPSG int."""
    assert _projection_to_crs("32632") == 32632


def test_unknown_epsg_is_refused():
    """A numeric projection PROJ does not recognise is left ``None``, not carried blindly."""
    assert _projection_to_crs("999999") is None


def test_valid_wkt_is_carried_verbatim():
    """A real WKT string that PROJ validates is carried through unchanged."""
    from osgeo import osr

    reference = osr.SpatialReference()
    reference.ImportFromEPSG(32632)
    wkt = reference.ExportToWkt()
    assert _projection_to_crs(wkt) == wkt


def test_importable_but_invalid_wkt_falls_back_to_none():
    """A WKT that imports but fails PROJ validation maps to ``None``, not a crash."""
    wkt = (
        'PROJCS["x",GEOGCS["y",DATUM["z",SPHEROID["s",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["deg",0.0174]],PROJECTION["Mercator_1SP"],'
        'UNIT["m",1]]'
    )
    assert _projection_to_crs(wkt) is None


def test_mike21_re_exports_the_shared_mapper():
    """``mike21`` imports the shared mapper, so the two drivers share one implementation."""
    from pyramids_mesh.drivers.coastal_ocean import mike21

    assert mike21._projection_to_crs is _projection_to_crs
