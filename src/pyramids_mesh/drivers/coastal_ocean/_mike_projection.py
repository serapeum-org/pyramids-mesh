"""Shared DHI MIKE projection-field mapping for the ``mike21`` and ``dfsu`` drivers.

Both MIKE drivers carry the same projection concept -- a field that is either a real CRS
(a WKT string or an EPSG code) or a DHI-internal label such as ``UTM-33`` / ``LONG/LAT``
that carries no datum. Mapping it lives here, in one place, so the ASCII ``mike21`` reader
and the binary ``dfsu`` reader cannot disagree about what counts as a real CRS: a label is
never guessed into a projection, and a real CRS is validated before it is trusted.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

from osgeo import osr

# osr exceptions are enabled per call with ``osr.ExceptionMgr`` rather than globally at
# import, so importing this module does not mutate the interpreter's GDAL state.

# WKT begins with one of these top-level keywords. A projection field that does not is a
# DHI-internal name (`UTM-32`, `LONG/LAT`, `NON-UTM`), which carries no datum this package
# can turn into a real CRS -- so it is left as None rather than guessed at.
_WKT_PREFIXES = ("PROJCS", "GEOGCS", "PROJCRS", "GEOGCRS", "COMPD_CS", "BOUNDCRS")


def _projection_to_crs(projection: str | None) -> str | int | None:
    """Map a DHI MIKE projection field to a CRS, or ``None`` when it is not a real one.

    A WKT string or an EPSG code the vendored PROJ validates is carried; a DHI-internal
    name carries no datum this package can resolve, so it is left as ``None`` rather than
    guessed at. Validation is what tells the two apart -- the field is not trusted for
    being present. ``None`` and the empty string both map to ``None``, so a caller can pass
    a format's missing-projection value straight through.

    Args:
        projection: The projection text from the file, or ``None`` when absent. Any
            surrounding whitespace is stripped before it is classified.

    Returns:
        str | int | None: A validated WKT string, a validated EPSG int, or ``None``.

    Examples:
        - A DHI-internal name carries no datum, so it maps to ``None`` rather than a guess:

            >>> from pyramids_mesh.drivers.coastal_ocean._mike_projection import (
            ...     _projection_to_crs,
            ... )
            >>> _projection_to_crs("UTM-33") is None
            True
            >>> _projection_to_crs("LONG/LAT") is None
            True

        - A missing projection (``None`` or empty) is ``None``, not an error:

            >>> _projection_to_crs(None) is None
            True
            >>> _projection_to_crs("") is None
            True

        - A validated EPSG code is carried as an int:

            >>> _projection_to_crs("32632")
            32632
    """
    projection = (projection or "").strip()
    if not projection:
        return None
    with osr.ExceptionMgr(useExceptions=True):
        if projection.isdigit():
            reference = osr.SpatialReference()
            try:
                reference.ImportFromEPSG(int(projection))
            except RuntimeError:
                return None
            return int(projection)
        if projection.upper().startswith(_WKT_PREFIXES):
            reference = osr.SpatialReference()
            try:
                reference.ImportFromWkt(projection)
                # Validate() inside the guard: under the scoped ExceptionMgr it raises
                # for an importable-but-unsupported WKT, which must fall back to None.
                valid = reference.Validate() == 0
            except RuntimeError:
                return None
            return projection if valid else None
    # A DHI-internal name such as UTM-32 or LONG/LAT: a label, not a datum.
    return None
