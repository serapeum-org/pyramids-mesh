"""Shared DHI MIKE projection-field mapping for the ``mike21`` and ``dfsu`` drivers.

Both MIKE drivers carry the same projection concept -- a field that is either a real CRS
(a WKT string or an EPSG code) or a DHI-internal label such as ``UTM-33`` / ``LONG/LAT``.
Mapping it lives here, in one place, so the ASCII ``mike21`` reader and the binary ``dfsu``
reader cannot disagree about what counts as a real CRS.

A WKT string or an EPSG code is validated before it is trusted. A **bare** DHI label --
``UTM-NN`` or ``LONG/LAT`` -- names a projection but not a datum; it is resolved to its
**WGS84** interpretation (``UTM-NN`` -> ``EPSG:326NN`` northern hemisphere, ``LONG/LAT`` ->
``EPSG:4326``), which matches DHI's naming convention the large majority of the time, and a
warning is emitted so a file on another datum is not silently misplaced. Every other /
unknown label (``NON-UTM``, a national-grid name, a datum-qualified variant) is left as
``None`` for the caller to resolve, since its datum cannot be assumed.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

import re
import warnings

from osgeo import osr

# osr exceptions are enabled per call with ``osr.ExceptionMgr`` rather than globally at
# import, so importing this module does not mutate the interpreter's GDAL state.

# WKT begins with one of these top-level keywords.
_WKT_PREFIXES = ("PROJCS", "GEOGCS", "PROJCRS", "GEOGCRS", "COMPD_CS", "BOUNDCRS")

# A bare DHI UTM label: ``UTM-`` then a zone number. Only the plain form is resolved; a
# datum-qualified name (e.g. one naming ED50) does not match and stays ``None``.
_UTM_LABEL = re.compile(r"^UTM-(\d{1,2})$", re.IGNORECASE)

# WGS84 UTM northern-hemisphere EPSG base: zone N is EPSG 32600 + N (32601..32660).
_WGS84_UTM_NORTH_BASE = 32600
_MAX_UTM_ZONE = 60
_WGS84_GEOGRAPHIC = 4326


def _wgs84_epsg_for_label(label: str) -> int | None:
    """Return the WGS84 EPSG for a bare DHI ``UTM-NN`` / ``LONG/LAT`` label, else ``None``.

    Only the bare forms resolve: ``LONG/LAT`` -> ``4326`` and ``UTM-NN`` (zone 1..60) ->
    ``326NN`` (northern hemisphere). A label that is neither -- a national grid, a
    datum-qualified UTM, ``NON-UTM`` -- returns ``None``, because its datum cannot be
    assumed. The hemisphere is not encoded in the bare label, so the northern WGS84 zone is
    assumed; a southern zone is never fabricated without a signal.

    Args:
        label: The already-stripped projection label.

    Returns:
        int | None: The assumed WGS84 EPSG code, or ``None`` when the label is not a bare
        UTM/LONG-LAT form.
    """
    upper = label.upper()
    if upper == "LONG/LAT":
        return _WGS84_GEOGRAPHIC
    match = _UTM_LABEL.match(upper)
    if match:
        zone = int(match.group(1))
        if 1 <= zone <= _MAX_UTM_ZONE:
            return _WGS84_UTM_NORTH_BASE + zone
    return None


def _projection_to_crs(projection: str | None) -> str | int | None:
    """Map a DHI MIKE projection field to a CRS, or ``None`` when none can be resolved.

    Resolution order: a validated WKT string or EPSG code is carried as-is; a **bare** DHI
    label (``UTM-NN`` / ``LONG/LAT``) is resolved to its WGS84 EPSG with a warning (see the
    module docstring); anything else -- including an unknown/ datum-qualified label -- is
    ``None``. ``None`` and the empty string both map to ``None``, so a caller can pass a
    format's missing-projection value straight through.

    Args:
        projection: The projection text from the file, or ``None`` when absent. Any
            surrounding whitespace is stripped before it is classified.

    Returns:
        str | int | None: A validated WKT string, a validated/assumed EPSG int, or ``None``.

    Warns:
        UserWarning: When a bare DHI label is resolved to its assumed WGS84 EPSG, so a file
            on another datum is not misplaced silently.

    Examples:
        - A validated EPSG code is carried as an int, a real WKT passes through, and a
          missing projection is ``None``:

            >>> from pyramids_mesh.drivers.coastal_ocean._mike_projection import (
            ...     _projection_to_crs,
            ... )
            >>> _projection_to_crs("32632")
            32632
            >>> _projection_to_crs(None) is None
            True

        - A bare DHI label is resolved to its WGS84 EPSG (the warning is suppressed here
          only to keep the example output clean):

            >>> import warnings
            >>> with warnings.catch_warnings():
            ...     warnings.simplefilter("ignore")
            ...     _projection_to_crs("UTM-33")
            ...     _projection_to_crs("LONG/LAT")
            32633
            4326

        - An unknown or datum-qualified label cannot be assumed, so it stays ``None``:

            >>> _projection_to_crs("NON-UTM") is None
            True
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
    # A bare DHI label (UTM-NN / LONG-LAT) names a projection but not a datum: resolve it to
    # WGS84, and say so. Any other label carries no assumable datum and stays None.
    epsg = _wgs84_epsg_for_label(projection)
    if epsg is not None:
        warnings.warn(
            f"DHI projection label {projection!r} names no datum; assuming WGS84 "
            f"(EPSG:{epsg}). If the file is on another datum, set the CRS explicitly.",
            stacklevel=2,
        )
        return epsg
    return None
