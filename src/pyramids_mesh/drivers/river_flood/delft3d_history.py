"""Delft3D history readers: station / cross-section time series -> ``SamplingDataset``.

Delft3D writes monitoring output -- time series at observation **stations** and **cross-sections**
(water level, discharge, ...) -- to a history file, the sibling of the map/grid output the mesh
drivers already read. A history file is not a UGRID mesh, so it is read into pyramids-core's
:class:`~pyramids.feature.series.SamplingDataset` (0.89.0 / pyramids-core#1758) rather than a
``MeshDataset``. Core ships no sampling reader, so these two drivers register under the
``pyramids.sampling_drivers`` entry-point group and are reached by name through
``SamplingDataset.read_file(path, driver=...)``:

- :class:`DeltaresFMHistoryDriver` (``delft3d-fm-his``) -- the D-Flow FM ``*_his.nc`` CF
  ``timeSeries`` NetCDF (task I3);
- :class:`Delft3D4HistoryDriver` (``delft3d-4-his``) -- the legacy Delft3D-4 (FLOW) NEFIS
  ``trih-*`` history, decoded with the same pure-Python NEFIS reader the ``trim`` map driver uses
  (task I2).

Both return a :class:`~pyramids.feature.series.SamplingDataset` carrying the station points, the
cross-section polylines, their scalar series (station water level, cross-section discharge) and a
shared numeric time axis in seconds. The data model and every operation on it -- selection,
reduction, export -- stay in pyramids-core (ADR-0005); these drivers only parse the files and hand
coordinates + value arrays to the shared construction path. Layered (per-vertical-level) station
series -- the Delft3D-4 ``ZCURU``/``ZCURV`` velocity profiles, FM 3-D station fields -- are a
tracked follow-up, not read here; only the depth-averaged / 2-D scalar series are attached.
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path
from typing import Any

import numpy as np
from osgeo import gdal
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.feature import (
    FeatureCollection,
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
)
from pyramids.feature._sampling_drivers import SAMPLING_DRIVER_API_VERSION

from pyramids_mesh.drivers.river_flood._nefis import NefisError, NefisFile

_STATION = "station"
_CROSS_SECTION = "cross_section"
_NEFIS_DATA_SIGNATURE = "nefis data file"

# NEFIS trih group / element names (Delft3D-4 FLOW history file).
_HIS_CONST = "his-const"
_HIS_SERIES = "his-series"
_HIS_INFO = "his-info-series"


def _station_features(
    x: np.ndarray, y: np.ndarray, names: list[str], crs: Any
) -> FeatureCollection:
    """Build the station point group: a ``name`` column plus point geometry.

    Args:
        x: Station x-coordinates, shape ``(n_station,)``.
        y: Station y-coordinates, shape ``(n_station,)``.
        names: Station names, one per point.
        crs: The CRS to tag (an EPSG int, a WKT string, or ``None``).

    Returns:
        FeatureCollection: The stations as points, with their names in a ``name`` column.
    """
    features = FeatureCollection.from_xyz(
        [float(v) for v in x], [float(v) for v in y], crs=crs
    )
    features["name"] = list(names)
    return features


def _section_features(
    lines: list[tuple[np.ndarray, np.ndarray]], names: list[str], crs: Any
) -> FeatureCollection:
    """Build the cross-section polyline group from per-section vertex arrays.

    Args:
        lines: One ``(xs, ys)`` vertex-coordinate pair per cross-section.
        names: Cross-section names, one per line.
        crs: The CRS to tag (an EPSG int, a WKT string, or ``None``).

    Returns:
        FeatureCollection: The cross-sections as polylines, with a ``name`` column. Built from
        GeoJSON features so pyramids-core owns the geometry construction (ADR-0005) -- this driver
        touches no shapely type directly.
    """
    geojson = [
        {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[float(px), float(py)] for px, py in zip(xs, ys)],
            },
            "properties": {"name": name},
        }
        for (xs, ys), name in zip(lines, names)
    ]
    return FeatureCollection.from_features(geojson, crs=crs)


def _series_variable(
    name: str,
    location: str,
    values: np.ndarray,
    *,
    units: str,
    standard_name: str | None,
) -> SamplingVariable:
    """Wrap a ``(n_time, n_location)`` array as a :class:`SamplingVariable`."""
    data = np.ascontiguousarray(values, dtype="float64")
    return SamplingVariable(
        name=name,
        location=location,
        shape=data.shape,
        units=units,
        standard_name=standard_name,
        _data=data,
    )


class _HistorySamplingDriver:
    """Shared contract for the Delft3D history sampling drivers.

    Carries the class attributes the ``pyramids.sampling_drivers`` protocol reads without
    constructing the driver (:data:`name`, :data:`capabilities`, ...). Each concrete driver sets
    its own :data:`name`, :data:`long_name` and :data:`suffixes` and implements :meth:`read`.
    """

    name: str = ""
    long_name: str = ""
    suffixes: tuple[str, ...] = ()
    schemes: tuple[str, ...] = ()
    api_version: int = SAMPLING_DRIVER_API_VERSION
    capabilities = frozenset({"read"})
    extra: str | None = None

    @classmethod
    def can_open(cls, source: Any) -> bool:
        """Report whether ``source`` has one of this driver's suffixes.

        A coarse suffix check only -- a history file shares its suffix with other formats, so the
        driver is reached by name through ``SamplingDataset.read_file(path, driver=...)`` and the
        real recognition happens in :meth:`read`, which declines a file that is the wrong shape.

        Args:
            source: The path or URL offered.

        Returns:
            bool: ``True`` when the suffix matches.
        """
        try:
            suffix = Path(str(source)).suffix.lower()
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return False
        return suffix in cls.suffixes


def _attr(array: gdal.MDArray, name: str) -> gdal.Attribute | None:
    """One attribute of a GDAL MDArray by name, or ``None`` when absent.

    ``GetAttribute`` raises for a missing attribute rather than returning ``None``, so a membership
    check comes first.

    Args:
        array: The MDArray to read from.
        name: The attribute name.

    Returns:
        gdal.Attribute | None: The attribute, or ``None`` when it is not present.
    """
    if name in {attribute.GetName() for attribute in array.GetAttributes()}:
        return array.GetAttribute(name)
    return None


def _attr_str(array: gdal.MDArray, name: str) -> str | None:
    """Return a string-valued MDArray attribute, or ``None`` when absent."""
    attribute = _attr(array, name)
    return None if attribute is None else attribute.ReadAsString()


def _read_names(array: gdal.MDArray) -> list[str]:
    """Read a (possibly string-typed) identifier MDArray into a list of strings.

    A string MDArray must be read with ``Read()``, not ``ReadAsArray()`` -- the vendored GDAL's
    NumPy bridge raises ``String buffer data type not supported in SWIG bindings`` for a string
    buffer. A numeric identifier (CF permits one) is read through the array and stringified, so the
    ``name`` column selection needs is always text.

    Args:
        array: The identifier or name MDArray.

    Returns:
        list[str]: One name per element, as strings.
    """
    if array.GetDataType().GetClass() == gdal.GEDTC_STRING:
        return [str(value) for value in array.Read()]
    # pragma: no cover - FM and trih name variables are always string; a numeric CF identifier
    # is legal but not produced by either source this driver reads.
    return [  # pragma: no cover
        str(value) for value in np.asarray(array.ReadAsArray()).ravel().tolist()
    ]


class DeltaresFMHistoryDriver(_HistorySamplingDriver):
    """Reader for a D-Flow FM ``*_his.nc`` history file (task I3).

    D-Flow FM writes monitoring output as a CF chapter 9 ``timeSeries`` NetCDF: a ``stations``
    dimension with a ``cf_role = "timeseries_id"`` name variable and ``station_x/y_coordinate``
    points, a ``cross_section`` dimension with a name variable and polyline-vertex coordinates, a
    ``time`` axis, and per-location series (``waterlevel`` on stations, ``cross_section_discharge``
    on cross-sections). This reads it into a :class:`SamplingDataset` through GDAL's
    multidimensional API -- the same NetCDF path the rest of pyramids uses, with no netCDF4 or
    xarray dependency.

    Reached by name -- ``SamplingDataset.read_file(path, driver="delft3d-fm-his")`` -- because a
    ``.nc`` suffix is shared with the UGRID map readers; :meth:`read` declines a file that carries
    no ``cf_role = "timeseries_id"`` station identifier.
    """

    name = "delft3d-fm-his"
    long_name = "D-Flow FM *_his.nc station/cross-section history"
    suffixes = (".nc",)

    def read(self, path: str, lazy: bool = True, **options: Any) -> SamplingDataset:
        """Read the FM history file into a :class:`SamplingDataset`.

        Args:
            path: The ``*_his.nc`` file.
            lazy: Unused -- the small history series are read eagerly.
            **options: Unused.

        Returns:
            SamplingDataset: Stations and cross-sections with their scalar series and a shared
                numeric time axis.

        Raises:
            FileFormatNotSupportedError: The file is not a readable NetCDF, or declares no CF
                ``timeseries_id`` station identifier.
        """
        handle = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
        if handle is None:
            raise FileFormatNotSupportedError(f"{path!r} is not a readable NetCDF file")
        # Release the dataset (and its file lock, which matters on Windows) once the arrays are
        # read, on both the success and the error path -- symmetric with the NEFIS driver's
        # try/finally. The values are copied into NumPy arrays eagerly, so the dataset is not
        # needed once the dataset object is built.
        try:
            group = handle.GetRootGroup()
            names = set(group.GetMDArrayNames())
            crs = self._crs(group)
            axis, time_units = self._time_axis(group, names)
            stations, station_dim = self._stations(group, names, crs)
            sections, section_dim = self._sections(group, names, crs)
            if stations is None and sections is None:
                raise FileFormatNotSupportedError(
                    f"{path!r} has no CF 'timeseries_id' stations and no cross-sections; "
                    f"it is not a D-Flow FM history file this driver can read."
                )
            variables = self._variables(group, names, station_dim, section_dim)
        finally:
            handle = None
        return SamplingDataset(
            stations=stations,
            cross_sections=sections,
            variables=variables,
            axis=axis,
            crs_wkt=None,
            global_attributes={"time_units": time_units} if time_units else None,
            file_name=str(path),
        )

    @staticmethod
    def _crs(group: gdal.Group) -> Any:
        """Return the dataset CRS from a scalar grid-mapping variable, or ``None`` if none.

        A scalar MDArray has no dimensions, so GDAL does **not** list it in ``GetMDArrayNames()``;
        each candidate is therefore opened by name (``OpenMDArray`` raises for a missing one, which
        is caught) rather than filtered against the name list, which would always drop it.
        """
        for candidate in ("projected_coordinate_system", "wgs84", "crs"):
            try:
                array = group.OpenMDArray(candidate)
            except RuntimeError:
                continue
            if (
                array is None
            ):  # pragma: no cover - GDAL raises rather than returning None
                continue
            code = _attr(array, "epsg")
            if code is not None:
                return int(code.ReadAsInt())
            # Alternate CRS-attribute spellings, guarded for a file that uses them instead of the
            # `epsg` integer; FM writes `epsg`, so these are not exercised by the fixtures.
            label = _attr_str(array, "EPSG_code")
            if label:  # pragma: no cover - alternate CRS spelling
                return label
            wkt = _attr_str(array, "crs_wkt")
            if wkt:  # pragma: no cover - alternate CRS spelling
                return wkt
        return None

    @staticmethod
    def _time_axis(group: gdal.Group, names: set[str]) -> tuple[SeriesAxis, str | None]:
        """Return the numeric time axis and its CF ``units`` string (the reference date).

        The axis values are the raw CF numbers (e.g. seconds since a reference date), as
        pyramids-core's own ``read_cf_timeseries`` keeps them -- ``SeriesAxis`` has no units slot.
        The ``units`` string carrying the reference epoch is returned alongside so the caller can
        preserve it as provenance in the dataset's ``global_attributes``.
        """
        time_name = None
        for candidate in names:
            if _attr_str(group.OpenMDArray(candidate), "standard_name") == "time":
                time_name = candidate
                break
        if (
            time_name is None and "time" in names
        ):  # pragma: no cover - axis names itself 'time'
            time_name = "time"
        if (
            time_name is None
        ):  # pragma: no cover - a history file always declares a time axis
            raise FileFormatNotSupportedError(
                "no variable declares standard_name='time'; the history axis is unreadable"
            )
        array = group.OpenMDArray(time_name)
        values = np.asarray(array.ReadAsArray(), dtype="float64")
        return SeriesAxis(values=values, name="time"), (array.GetUnit() or None)

    def _stations(
        self, group: gdal.Group, names: set[str], crs: Any
    ) -> tuple[FeatureCollection | None, str | None]:
        """Return the station group and the name of its dimension, or ``(None, None)``."""
        identifier = self._identifier(group, names)
        if identifier is None:
            return None, None
        id_array = group.OpenMDArray(identifier)
        station_dim = id_array.GetDimensions()[0].GetName()
        station_names = _read_names(id_array)
        x = group.OpenMDArray(self._coord(names, "station_x_coordinate", "lon"))
        y = group.OpenMDArray(self._coord(names, "station_y_coordinate", "lat"))
        features = _station_features(
            np.asarray(x.ReadAsArray()),
            np.asarray(y.ReadAsArray()),
            station_names,
            crs,
        )
        return features, station_dim

    @staticmethod
    def _identifier(group: gdal.Group, names: set[str]) -> str | None:
        """Return the array that declares ``cf_role = "timeseries_id"``, or the FM default."""
        for candidate in names:
            if _attr_str(group.OpenMDArray(candidate), "cf_role") == "timeseries_id":
                return candidate
        return "station_name" if "station_name" in names else None

    @staticmethod
    def _coord(names: set[str], primary: str, fallback: str) -> str:
        """Return the coordinate array name, preferring the FM spelling then a CF fallback."""
        if primary in names:
            return primary
        if fallback in names:
            return fallback
        raise FileFormatNotSupportedError(
            f"no station coordinate array {primary!r} or {fallback!r} in the history file"
        )

    def _sections(
        self, group: gdal.Group, names: set[str], crs: Any
    ) -> tuple[FeatureCollection | None, str | None]:
        """Return the cross-section group and the name of its dimension, or ``(None, None)``."""
        if "cross_section_name" not in names:
            return None, None
        name_array = group.OpenMDArray("cross_section_name")
        section_dim = name_array.GetDimensions()[0].GetName()
        section_names = _read_names(name_array)
        if (
            "cross_section_x_coordinate" not in names
            or "cross_section_y_coordinate" not in names
        ):  # pragma: no cover - a malformed file naming cross sections without their geometry
            raise FileFormatNotSupportedError(
                "cross sections carry no 'cross_section_x_coordinate' geometry"
            )
        xs = np.atleast_2d(
            np.asarray(group.OpenMDArray("cross_section_x_coordinate").ReadAsArray())
        )
        ys = np.atleast_2d(
            np.asarray(group.OpenMDArray("cross_section_y_coordinate").ReadAsArray())
        )
        lines = [self._line(xs[i], ys[i]) for i in range(len(section_names))]
        return _section_features(lines, section_names, crs), section_dim

    @staticmethod
    def _line(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a single cross-section's finite vertices, dropping fill / NaN padding."""
        finite = np.isfinite(xs) & np.isfinite(ys)
        return xs[finite], ys[finite]

    def _variables(
        self,
        group: gdal.Group,
        names: set[str],
        station_dim: str | None,
        section_dim: str | None,
    ) -> dict[str, SamplingVariable]:
        """Collect every ``(time, location)`` data array, keyed by name, by the group it indexes.

        The leading extent is not checked against the axis length here; the ``SamplingDataset``
        constructor enforces that (and the location extent) and raises on a mismatch.
        """
        located = {station_dim: _STATION, section_dim: _CROSS_SECTION}
        variables: dict[str, SamplingVariable] = {}
        for candidate in sorted(names):
            array = group.OpenMDArray(candidate)
            dims = [d.GetName() for d in array.GetDimensions()]
            if len(dims) != 2 or dims[1] not in located or dims[0] != "time":
                continue
            location = located[dims[1]]
            variables[candidate] = _series_variable(
                candidate,
                location,
                np.asarray(array.ReadAsArray(), dtype="float64"),
                units=array.GetUnit() or "",
                standard_name=_attr_str(array, "standard_name"),
            )
        return variables


class Delft3D4HistoryDriver(_HistorySamplingDriver):
    """Reader for a legacy Delft3D-4 (FLOW) NEFIS ``trih`` history file (task I2).

    Delft3D-4 writes its history to a NEFIS pair -- ``trih-<name>.dat`` with a sibling
    ``trih-<name>.def`` -- the sibling of the ``trim`` map the ``delft3d-4-map`` driver reads. This
    decodes the ``his-const`` group (reference date ``ITDATE``, the time scale ``TUNIT``/``DT``,
    the monitoring stations ``XYSTAT``/``NAMST`` and cross-sections ``XYTRA``/``NAMTRA``), the
    ``his-info-series`` group (the per-record step index ``ITHISC``) and the ``his-series`` group
    (station water level ``ZWL`` and cross-section discharge ``CTR``/``FLTR``), into a
    :class:`SamplingDataset`. The time axis is reconstructed as ``ITHISC * TUNIT * DT`` seconds from
    the simulation reference. The NEFIS binary is decoded by
    :mod:`pyramids_mesh.drivers.river_flood._nefis` (pure Python, no NEFIS C library), the same
    reader the ``trim`` map driver uses.

    Reached by name -- ``SamplingDataset.read_file(path, driver="delft3d-4-his")`` -- because a
    ``.dat`` suffix is shared; :meth:`read` declines a NEFIS file that carries no ``his-const``
    group (e.g. a ``trim`` map). Layered velocity series (``ZCURU``/``ZCURV``) are not attached --
    only the depth-averaged station/section scalars.
    """

    name = "delft3d-4-his"
    long_name = "Delft3D-4 (FLOW) NEFIS trih history file"
    suffixes = (".dat",)

    def read(self, path: str, lazy: bool = True, **options: Any) -> SamplingDataset:
        """Read the NEFIS ``trih`` history into a :class:`SamplingDataset`.

        Args:
            path: The ``trih-*.dat`` file (its ``.def`` sibling is read alongside).
            lazy: Unused -- the small history series are read eagerly.
            **options: Unused.

        Returns:
            SamplingDataset: Stations and cross-sections with their scalar series and a numeric
                time axis in seconds from the simulation reference.

        Raises:
            FileFormatNotSupportedError: The ``.def`` sibling is missing, the file is not a readable
                NEFIS file, or it carries no ``his-const`` group (e.g. it is a ``trim`` map).
        """
        def_path = Path(path).with_suffix(".def")
        if not def_path.exists():
            raise FileFormatNotSupportedError(
                f"{path!r} has no sibling NEFIS '.def' definition file"
            )
        try:
            nefis = NefisFile(def_path, path)
        except (
            NefisError
        ) as error:  # pragma: no cover - a corrupt NEFIS body past the sniff
            raise FileFormatNotSupportedError(
                f"{path!r} is not a readable Delft3D-4 NEFIS file: {error}"
            ) from error
        try:
            if _HIS_CONST not in nefis.groups():
                raise FileFormatNotSupportedError(
                    f"{path!r} has no NEFIS {_HIS_CONST!r} group "
                    f"(is it a trim map rather than a trih history?)"
                )
            axis = self._time_axis(nefis)
            time_units = self._reference_units(nefis)
            stations, station_series = self._stations(nefis, len(axis))
            sections, section_series = self._sections(nefis, len(axis))
        finally:
            nefis.close()
        if (
            stations is None and sections is None
        ):  # pragma: no cover - a trih with neither group
            raise FileFormatNotSupportedError(
                f"{path!r} carries neither stations nor cross-sections"
            )
        return SamplingDataset(
            stations=stations,
            cross_sections=sections,
            variables={**station_series, **section_series},
            axis=axis,
            global_attributes={"time_units": time_units} if time_units else None,
            crs_wkt=None,
            file_name=str(path),
        )

    @staticmethod
    def _time_axis(nefis: NefisFile) -> SeriesAxis:
        """Reconstruct the time axis as ``ITHISC * TUNIT * DT`` seconds."""
        tunit = float(np.asarray(nefis.read(_HIS_CONST, "TUNIT", 1)).ravel()[0])
        dt = float(np.asarray(nefis.read(_HIS_CONST, "DT", 1)).ravel()[0])
        n_record = nefis.groups()[_HIS_INFO]["n_record"]
        steps = np.array(
            [
                np.asarray(nefis.read(_HIS_INFO, "ITHISC", t + 1)).ravel()[0]
                for t in range(n_record)
            ],
            dtype="float64",
        )
        return SeriesAxis(values=steps * tunit * dt, name="time")

    @staticmethod
    def _reference_units(nefis: NefisFile) -> str | None:
        """Return the simulation reference epoch as a CF ``units`` string.

        The axis values are seconds from the simulation start (``ITHISC * TUNIT * DT``); ``ITDATE``
        anchors that start -- element 0 the date ``YYYYMMDD`` and element 1, when present, the clock
        ``HHMMSS``. It is preserved as ``"seconds since <date> <time>"`` provenance, parallel to the
        CF units string the FM reader keeps, because ``SeriesAxis`` has no units slot of its own.
        """
        itdate = np.asarray(nefis.read(_HIS_CONST, "ITDATE", 1)).ravel()
        date = int(itdate[0])
        clock = int(itdate[1]) if itdate.size > 1 else 0
        year, month, day = date // 10000, (date // 100) % 100, date % 100
        hour, minute, second = clock // 10000, (clock // 100) % 100, clock % 100
        return (
            f"seconds since {year:04d}-{month:02d}-{day:02d} "
            f"{hour:02d}:{minute:02d}:{second:02d}"
        )

    def _stations(
        self, nefis: NefisFile, n_time: int
    ) -> tuple[FeatureCollection | None, dict[str, SamplingVariable]]:
        """Return the station group and its series (water level ``ZWL``), or ``(None, {})``."""
        nostat = int(np.asarray(nefis.read(_HIS_CONST, "NOSTAT", 1)).ravel()[0])
        if nostat == 0:
            return None, {}
        xystat = np.asarray(nefis.read(_HIS_CONST, "XYSTAT", 1), dtype="float64")
        names = self._decode(nefis.read(_HIS_CONST, "NAMST", 1))
        features = _station_features(xystat[0], xystat[1], names, crs=None)
        series = {
            "ZWL": _series_variable(
                "ZWL",
                _STATION,
                self._stack(nefis, "ZWL", n_time),
                units="m",
                standard_name="sea_surface_height",
            )
        }
        return features, series

    def _sections(
        self, nefis: NefisFile, n_time: int
    ) -> tuple[FeatureCollection | None, dict[str, SamplingVariable]]:
        """Return the cross-section group and its discharge series, or ``(None, {})``."""
        ntruv = int(np.asarray(nefis.read(_HIS_CONST, "NTRUV", 1)).ravel()[0])
        if ntruv == 0:
            return None, {}
        xytra = np.asarray(nefis.read(_HIS_CONST, "XYTRA", 1), dtype="float64")
        names = self._decode(nefis.read(_HIS_CONST, "NAMTRA", 1))
        lines = [(xytra[[0, 2], j], xytra[[1, 3], j]) for j in range(ntruv)]
        features = _section_features(lines, names, crs=None)
        series: dict[str, SamplingVariable] = {}
        for element, units, standard in (
            ("CTR", "m3 s-1", "water_volume_transport_in_river_channel"),
            ("FLTR", "m3", None),
        ):
            if element in nefis.group_elements(_HIS_SERIES):
                series[element] = _series_variable(
                    element,
                    _CROSS_SECTION,
                    self._stack(nefis, element, n_time),
                    units=units,
                    standard_name=standard,
                )
        return features, series

    @staticmethod
    def _stack(nefis: NefisFile, element: str, n_time: int) -> np.ndarray:
        """Stack a ``his-series`` element across records into ``(n_time, n_location)``."""
        return np.stack(
            [
                np.asarray(nefis.read(_HIS_SERIES, element, t + 1), dtype="float64")
                for t in range(n_time)
            ]
        )

    @staticmethod
    def _decode(raw: np.ndarray) -> list[str]:
        """Decode a NEFIS fixed-width CHARACTER element into stripped Python strings."""
        return [
            value.decode("ascii", errors="replace").strip()
            for value in np.asarray(raw).ravel().tolist()
        ]
