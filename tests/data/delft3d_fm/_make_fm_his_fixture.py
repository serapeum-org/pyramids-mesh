"""Generate a tiny synthetic D-Flow FM ``*_his.nc`` history fixture.

A real FM history file carries time series at observation **stations** and **cross-sections** --
water level at stations, discharge through cross-sections -- in a CF chapter 9 ``timeSeries``-style
NetCDF (a ``stations`` dimension with a ``cf_role = "timeseries_id"`` name variable, plus a
separate ``cross_section`` dimension). It is **not** a UGRID mesh, so the built-in mesh reader
declines it; the ``delft3d-fm-his`` sampling driver reads it into a
:class:`pyramids.feature.SamplingDataset`.

This writes a minimal file with the real FM variable spellings (``station_name``,
``station_x_coordinate``, ``waterlevel``, ``cross_section_name``, ``cross_section_discharge`` and
a ``projected_coordinate_system`` grid mapping), so the driver is exercised against the real layout
rather than against pyramids-core's own ``write_cf_timeseries`` output. Values are distinct per
``(time, location)`` so a reader test can pin the axis order and the station/section mapping.

Run from the repo to (re)generate the committed fixture::

    python tests/data/delft3d_fm/_make_fm_his_fixture.py
"""

from __future__ import annotations

import pyramids  # noqa: F401  # isort:skip

from pathlib import Path

import numpy as np
from osgeo import gdal

# Tiny history: N_TIME records, N_STATION stations, N_SECTION cross-sections of N_SECTION_PTS pts.
N_TIME, N_STATION, N_SECTION, N_SECTION_PTS = 3, 2, 1, 3
TIME_UNITS = "seconds since 2020-01-01 00:00:00 +00:00"
TIME_VALUES = np.array([0.0, 3600.0, 7200.0], dtype="float64")
STATION_NAMES = ["ObsA", "ObsB"]
STATION_X = np.array([10.0, 100.0], dtype="float64")
STATION_Y = np.array([20.0, 200.0], dtype="float64")
# waterlevel[t, s] = (s + 1) + 0.5 * t  -> distinct per station and per record.
WATERLEVEL = (
    np.arange(1, N_STATION + 1, dtype="float64")[None, :]
    + 0.5 * np.arange(N_TIME, dtype="float64")[:, None]
)
SECTION_NAMES = ["Cross1"]
SECTION_X = np.array([[0.0, 150.0, 300.0]], dtype="float64")  # (section, pts)
SECTION_Y = np.array([[0.0, 75.0, 150.0]], dtype="float64")
# discharge[t, c] = 100 * (t + 1)
DISCHARGE = 100.0 * (np.arange(N_TIME, dtype="float64") + 1.0)[:, None]
EPSG = 28992


def _string_attr(obj: gdal.Group | gdal.MDArray, name: str, value: str) -> None:
    """Write one string attribute onto a group or array."""
    obj.CreateAttribute(name, [], gdal.ExtendedDataType.CreateString()).WriteString(
        value
    )


def _int_attr(obj: gdal.MDArray, name: str, value: int) -> None:
    """Write one integer attribute onto an array."""
    attr = obj.CreateAttribute(name, [], gdal.ExtendedDataType.Create(gdal.GDT_Int32))
    attr.WriteInt(int(value))


def _float_array(
    group: gdal.Group, name: str, dims: list[gdal.Dimension], values: np.ndarray
) -> gdal.MDArray:
    """Create a float64 MDArray over ``dims`` and write ``values`` into it."""
    array = group.CreateMDArray(
        name, dims, gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    )
    array.Write(np.ascontiguousarray(values, dtype="float64"))
    return array


def write(
    path: Path,
    *,
    geographic: bool = False,
    with_crs: bool = True,
    with_cf_role: bool = True,
    with_sections: bool = True,
) -> None:
    """Write the synthetic FM ``*_his.nc`` history file to ``path``.

    The default writes the full projected file the committed fixture uses. The flags produce
    reader-branch variants without a separate committed file: ``geographic=True`` names the station
    coordinates ``lon``/``lat`` (the CF fallback spelling) instead of ``station_x/y_coordinate``;
    ``with_crs=False`` omits the grid-mapping variable (so the CRS reads back as ``None``);
    ``with_cf_role=False`` drops the ``cf_role`` attribute (so the station identifier falls back to
    the ``station_name`` spelling); ``with_sections=False`` writes a stations-only file.
    """
    handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    group = handle.GetRootGroup()
    _string_attr(group, "Conventions", "CF-1.8")

    time_dim = group.CreateDimension("time", None, None, N_TIME)
    station_dim = group.CreateDimension("stations", None, None, N_STATION)

    time = _float_array(group, "time", [time_dim], TIME_VALUES)
    _string_attr(time, "standard_name", "time")
    time.SetUnit(TIME_UNITS)

    names = group.CreateMDArray(
        "station_name", [station_dim], gdal.ExtendedDataType.CreateString()
    )
    if with_cf_role:
        _string_attr(names, "cf_role", "timeseries_id")
    _string_attr(names, "long_name", "observation station name")
    names.Write(list(STATION_NAMES))

    x_name, y_name = (
        ("lon", "lat")
        if geographic
        else (
            "station_x_coordinate",
            "station_y_coordinate",
        )
    )
    x_std, y_std = (
        ("longitude", "latitude")
        if geographic
        else ("projection_x_coordinate", "projection_y_coordinate")
    )
    sx = _float_array(group, x_name, [station_dim], STATION_X)
    _string_attr(sx, "standard_name", x_std)
    sx.SetUnit("degrees_east" if geographic else "m")
    sy = _float_array(group, y_name, [station_dim], STATION_Y)
    _string_attr(sy, "standard_name", y_std)
    sy.SetUnit("degrees_north" if geographic else "m")

    waterlevel = _float_array(group, "waterlevel", [time_dim, station_dim], WATERLEVEL)
    _string_attr(waterlevel, "standard_name", "sea_surface_height")
    waterlevel.SetUnit("m")

    if with_sections:
        section_dim = group.CreateDimension("cross_section", None, None, N_SECTION)
        pts_dim = group.CreateDimension("cross_section_pts", None, None, N_SECTION_PTS)
        section_names = group.CreateMDArray(
            "cross_section_name", [section_dim], gdal.ExtendedDataType.CreateString()
        )
        _string_attr(section_names, "long_name", "observation cross section name")
        section_names.Write(list(SECTION_NAMES))
        _float_array(
            group, "cross_section_x_coordinate", [section_dim, pts_dim], SECTION_X
        )
        _float_array(
            group, "cross_section_y_coordinate", [section_dim, pts_dim], SECTION_Y
        )
        discharge = _float_array(
            group, "cross_section_discharge", [time_dim, section_dim], DISCHARGE
        )
        _string_attr(
            discharge, "standard_name", "water_volume_transport_in_river_channel"
        )
        discharge.SetUnit("m3 s-1")

    if with_crs:
        crs = group.CreateMDArray(
            "projected_coordinate_system",
            [],
            gdal.ExtendedDataType.Create(gdal.GDT_Int32),
        )
        _int_attr(crs, "epsg", EPSG)
        _string_attr(crs, "EPSG_code", f"EPSG:{EPSG}")
        _string_attr(crs, "grid_mapping_name", "Unknown projected")

    handle.FlushCache()


if __name__ == "__main__":
    here = Path(__file__).parent
    write(here / "fm_small_his.nc")
    print("wrote fm_small_his.nc")
