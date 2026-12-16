"""I2 / I3: the Delft3D history drivers read station / cross-section series into a SamplingDataset.

Two sampling drivers register under pyramids-core's ``pyramids.sampling_drivers`` group and are
reached by name through ``SamplingDataset.read_file(path, driver=...)``:

- ``delft3d-fm-his`` reads a D-Flow FM ``*_his.nc`` CF ``timeSeries`` NetCDF (I3);
- ``delft3d-4-his`` reads a legacy Delft3D-4 NEFIS ``trih`` history (I2), via the same pure-Python
  NEFIS reader the ``trim`` map driver uses.

Both return a ``SamplingDataset`` carrying the station points, the cross-section polylines, their
scalar series (water level, discharge) and a shared numeric time axis in seconds. These run against
committed synthetic fixtures; the trih layout mirrors the real NEFIS definition and the FM file
uses the real FM variable spellings, so the readers are exercised against the real layouts rather
than against pyramids-core's own writer.
"""

import pyramids  # noqa: F401  # isort:skip

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.feature import SamplingDataset
from pyramids.feature._sampling_drivers import clear_driver_cache, sampling_drivers

from pyramids_mesh.drivers.river_flood.delft3d_history import (
    Delft3D4HistoryDriver,
    DeltaresFMHistoryDriver,
)

_FM_DATA = Path(__file__).parent.parent.parent / "data" / "delft3d_fm"
_D4_DATA = Path(__file__).parent.parent.parent / "data" / "delft3d4"
_FM_HIS = _FM_DATA / "fm_small_his.nc"
_FM_MAP = _FM_DATA / "fm2d_small_map.nc"
_TRIH = _D4_DATA / "trih-synthetic.dat"
_TRIM = _D4_DATA / "trim-synthetic.dat"


def _generate(data_dir: Path, generator: str, func: str, *args) -> None:
    """Run a (non-package) fixture generator's function to (re)write a committed fixture."""
    spec = importlib.util.spec_from_file_location(
        generator, data_dir / f"{generator}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    getattr(module, func)(*args)


@pytest.fixture(scope="module", autouse=True)
def _fixtures() -> None:
    """Ensure both committed history fixtures exist (regenerate from their generators)."""
    if not _FM_HIS.exists():
        _generate(_FM_DATA, "_make_fm_his_fixture", "write", _FM_HIS)
    if not _TRIH.exists():
        _generate(
            _D4_DATA,
            "_make_trim_fixture",
            "write_history",
            _TRIH.with_suffix(".def"),
            _TRIH,
        )


# --------------------------------------------------------------------------------------------- I3


def test_the_sampling_drivers_are_registered() -> None:
    """Both history drivers are discoverable under the pyramids.sampling_drivers group."""
    clear_driver_cache()
    registered = sampling_drivers()
    assert "delft3d-fm-his" in registered
    assert "delft3d-4-his" in registered


def test_fm_his_reads_stations_waterlevel_and_cross_section_discharge() -> None:
    """The FM ``*_his.nc`` reader surfaces stations, cross-sections and their scalar series."""
    dataset = SamplingDataset.read_file(str(_FM_HIS), driver="delft3d-fm-his")

    assert dataset.n_station == 2
    assert dataset.n_section == 1
    assert dataset.station_names == ["ObsA", "ObsB"]
    assert dataset.section_names == ["Cross1"]
    np.testing.assert_allclose(dataset.axis, [0.0, 3600.0, 7200.0])

    waterlevel = dataset["waterlevel"]
    assert waterlevel.location == "station"
    assert waterlevel.units == "m"
    np.testing.assert_allclose(waterlevel.data, [[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]])

    discharge = dataset["cross_section_discharge"]
    assert discharge.location == "cross_section"
    np.testing.assert_allclose(discharge.data, [[100.0], [200.0], [300.0]])

    assert dataset.epsg == 28992
    # The CF time-units string (the reference epoch SeriesAxis cannot carry) is kept as provenance.
    assert (
        dataset.global_attributes["time_units"]
        == "seconds since 2020-01-01 00:00:00 +00:00"
    )
    # The cross-section is a 3-vertex polyline.
    assert len(dataset.cross_sections.geometry.iloc[0].coords) == 3


def test_fm_his_direct_driver_matches_the_dispatch() -> None:
    """Calling the driver directly gives the same stations and series as read_file."""
    dataset = DeltaresFMHistoryDriver().read(str(_FM_HIS))
    assert dataset.station_names == ["ObsA", "ObsB"]
    np.testing.assert_allclose(dataset["waterlevel"].data[-1], [2.0, 3.0])


def test_fm_his_declines_a_ugrid_map_file() -> None:
    """A UGRID map file has no CF timeseries_id stations, so the reader declines it."""
    with pytest.raises(FileFormatNotSupportedError):
        DeltaresFMHistoryDriver().read(str(_FM_MAP))


# --------------------------------------------------------------------------------------------- I2


def test_trih_reads_stations_and_cross_sections() -> None:
    """The NEFIS ``trih`` reader surfaces stations, cross-sections and their series."""
    dataset = SamplingDataset.read_file(str(_TRIH), driver="delft3d-4-his")

    assert dataset.n_station == 2
    assert dataset.n_section == 1
    assert dataset.station_names == ["Station01", "Station02"]
    assert dataset.section_names == ["Transect1"]
    # Time = ITHISC (0, 6, 12) * TUNIT (1) * DT (60) seconds, anchored by ITDATE (20200101).
    np.testing.assert_allclose(dataset.axis, [0.0, 360.0, 720.0])
    assert (
        dataset.global_attributes["time_units"] == "seconds since 2020-01-01 00:00:00"
    )

    zwl = dataset["ZWL"]
    assert zwl.location == "station"
    np.testing.assert_allclose(zwl.data, [[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

    np.testing.assert_allclose(dataset["CTR"].data, [[10.0], [20.0], [30.0]])
    np.testing.assert_allclose(dataset["FLTR"].data, [[1000.0], [2000.0], [3000.0]])
    assert dataset["CTR"].location == "cross_section"
    # The cross-section is the two-endpoint transect (XYTRA), so a 2-vertex polyline.
    assert len(dataset.cross_sections.geometry.iloc[0].coords) == 2


def test_trih_station_coordinates_are_placed_from_xystat() -> None:
    """Station points come from XYSTAT (row 0 = x, row 1 = y) per station."""
    dataset = Delft3D4HistoryDriver().read(str(_TRIH))
    xs = list(dataset.stations.geometry.x)
    ys = list(dataset.stations.geometry.y)
    np.testing.assert_allclose(xs, [10.0, 100.0])
    np.testing.assert_allclose(ys, [20.0, 200.0])


def test_trih_driver_declines_a_trim_map() -> None:
    """A ``trim`` map has no ``his-const`` group, so the history reader declines it cleanly."""
    with pytest.raises(FileFormatNotSupportedError):
        Delft3D4HistoryDriver().read(str(_TRIM))


def test_trih_missing_def_sibling_is_declined(tmp_path) -> None:
    """A ``.dat`` with no sibling ``.def`` is declined before any NEFIS decode."""
    lonely = tmp_path / "trih-lonely.dat"
    lonely.write_bytes(b"not a real nefis file")
    with pytest.raises(FileFormatNotSupportedError):
        Delft3D4HistoryDriver().read(str(lonely))


# --------------------------------------------------------- driver-branch variants (coverage)


def _load(data_dir: Path, generator: str):
    """Import a (non-package) fixture generator module for its parametrised writers."""
    spec = importlib.util.spec_from_file_location(
        generator, data_dir / f"{generator}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_can_open_matches_by_suffix() -> None:
    """Each driver's coarse ``can_open`` claims only its own suffix."""
    assert DeltaresFMHistoryDriver.can_open("run_his.nc") is True
    assert DeltaresFMHistoryDriver.can_open("trih-run.dat") is False
    assert Delft3D4HistoryDriver.can_open("trih-run.dat") is True
    assert Delft3D4HistoryDriver.can_open("run_his.nc") is False


def test_fm_his_geographic_stations_only_without_crs(tmp_path) -> None:
    """A lon/lat, cf_role-less, CRS-less, stations-only FM file still reads the stations.

    Exercises the reader's fallbacks: the station identifier found by name rather than ``cf_role``,
    the ``lon``/``lat`` coordinate spelling, the absent grid mapping (CRS reads back ``None``), and
    the no-cross-section path.
    """
    gen = _load(_FM_DATA, "_make_fm_his_fixture")
    path = tmp_path / "geo_his.nc"
    gen.write(
        path,
        geographic=True,
        with_crs=False,
        with_cf_role=False,
        with_sections=False,
    )
    dataset = DeltaresFMHistoryDriver().read(str(path))
    assert dataset.n_station == 2
    assert dataset.n_section == 0
    assert dataset.cross_sections is None
    assert dataset.epsg is None
    assert dataset.station_names == ["ObsA", "ObsB"]
    np.testing.assert_allclose(dataset["waterlevel"].data[0], [1.0, 2.0])


def test_trih_stations_only(tmp_path) -> None:
    """A trih with ``NTRUV = 0`` reads stations only -- no cross-section group or discharge."""
    gen = _load(_D4_DATA, "_make_trim_fixture")
    dat = tmp_path / "trih-stations.dat"
    gen.write_history(dat.with_suffix(".def"), dat, with_sections=False)
    dataset = Delft3D4HistoryDriver().read(str(dat))
    assert dataset.n_station == 2
    assert dataset.n_section == 0
    assert "ZWL" in dataset
    assert "CTR" not in dataset


def test_trih_cross_sections_only(tmp_path) -> None:
    """A trih with ``NOSTAT = 0`` reads cross-sections only -- no station group or water level."""
    gen = _load(_D4_DATA, "_make_trim_fixture")
    dat = tmp_path / "trih-sections.dat"
    gen.write_history(dat.with_suffix(".def"), dat, with_stations=False)
    dataset = Delft3D4HistoryDriver().read(str(dat))
    assert dataset.n_station == 0
    assert dataset.n_section == 1
    assert "CTR" in dataset
    assert "ZWL" not in dataset
