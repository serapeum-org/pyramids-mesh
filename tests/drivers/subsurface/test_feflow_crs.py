"""FEFLOW GeoCS coordinate-system block (issue #218).

A `.fem` deck carries its CRS on a `GeoCS=` option line, whose value (per DHI's ifm API) is
one of several interchangeable encodings: an authority string (`epsg:4326`), WKT, PROJ4,
PROJ-JSON or ESRI `.prj` text. The reader normalises a non-empty value to WKT and sets it on
the mesh; an empty or unparseable value leaves the CRS unset rather than guessing.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader

# A minimal 2-D triangle deck; the GeoCS value is substituted per test.
_DECK = (
    "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 0 0 8 8 0 0\n"
    "DIMENS\n  3   1   3\nSCALE\n 1,0,1,0,1,0\n"
    "OPTIONS\n RecordCPU=false\n GeoCS={geocs}\n SubdivisionCurvedEdges=32\n"
    "NODE\n 1 2 3\nCOOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\nEND\n"
)


def _reader(tmp_path, geocs: str) -> _FeflowReader:
    path = tmp_path / "crs.fem"
    path.write_text(_DECK.format(geocs=geocs))
    return _FeflowReader(str(path))


def test_geocs_authority_string_sets_a_wkt_crs(tmp_path):
    """`GeoCS=EPSG:4326` becomes a WKT CRS naming EPSG 4326."""
    parsed = _reader(tmp_path, "EPSG:4326").build()
    assert parsed.crs is not None
    assert "4326" in parsed.crs


def test_geocs_proj4_string_sets_a_crs(tmp_path):
    """A PROJ4 `GeoCS=` value is normalised to a WKT CRS."""
    parsed = _reader(
        tmp_path, "+proj=utm +zone=31 +datum=WGS84 +units=m +no_defs"
    ).build()
    assert parsed.crs is not None
    assert "UTM" in parsed.crs.upper() or "TRANSVERSE_MERCATOR" in parsed.crs.upper()


def test_empty_geocs_leaves_crs_unset(tmp_path):
    """An empty `GeoCS=` (every real sample) leaves `crs` as None."""
    parsed = _reader(tmp_path, "").build()
    assert parsed.crs is None


def test_unparseable_geocs_degrades_to_none(tmp_path):
    """A `GeoCS=` value GDAL cannot interpret degrades to None, never a wrong CRS."""
    parsed = _reader(tmp_path, "not-a-coordinate-system-xyz").build()
    assert parsed.crs is None


def test_geocs_on_a_layered_deck_sets_the_crs(tmp_path):
    """The layered build path also applies the CRS (a prism deck with a GeoCS line)."""
    layered = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 1 0 8 8 0 0\n"
        "DIMENS\n  6   1   6\nSCALE\n 1,0,1,0,1,0\n"
        "OPTIONS\n GeoCS=EPSG:28992\n"
        "NODE\n 1 2 3 4 5 6\nCOOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-3\n -5.0\t 4-6\nEND\n"
    )
    path = tmp_path / "layered.fem"
    path.write_text(layered)
    parsed = _FeflowReader(str(path)).build()
    assert parsed.volume is not None  # confirms the layered path was taken
    assert parsed.crs is not None
    assert "28992" in parsed.crs


def test_geocs_reads_through_the_driver(tmp_path):
    """The full read surfaces the CRS on the MeshDataset (EPSG recoverable)."""
    path = tmp_path / "full.fem"
    path.write_text(_DECK.format(geocs="EPSG:28992"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = MeshDataset.read_file(str(path), driver="feflow")
    assert dataset.epsg == 28992
