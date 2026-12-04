"""Tests for the shared DHI MIKE projection mapping (``_mike_projection``).

The mapping is lifted out of the ``mike21`` reader so both MIKE drivers (ASCII ``mike21``
and binary ``dfsu``) resolve a projection field the same way: a validated WKT/EPSG is
carried, a DHI-internal label is left as ``None``, and a missing field maps to ``None``.
"""

import pyramids  # noqa: F401  # isort:skip

import pytest

from pyramids_mesh.drivers.coastal_ocean._mike_projection import _projection_to_crs


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_missing_projection_is_none(missing):
    """``None``, empty and whitespace-only projections all map to ``None``."""
    assert _projection_to_crs(missing) is None


@pytest.mark.parametrize("name", ["UTM-33", "UTM-32", "LONG/LAT", "NON-UTM"])
def test_dhi_internal_name_is_not_guessed(name):
    """A DHI-internal projection label carries no datum, so it maps to ``None``."""
    assert _projection_to_crs(name) is None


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
