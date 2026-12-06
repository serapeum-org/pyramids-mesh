"""FEFLOW 3-D layered decks (plan task 2): a 2-D slice extruded through CLASS layers.

A layered prism/hex deck stores the 2-D slice in `COOR`, the layer count in `CLASS` field 5,
and (node ids being slice-major, `NODE` elements layer-major) extrudes the slice into stacked
cells. The reader rebuilds the 2-D footprint and a `VolumeTopology` of `layers` cells per
column. These use synthetic inline decks (the real corpus is git-ignored); a flat deck must
still take the 2-D path.
"""

import pyramids  # noqa: F401  # isort:skip

import warnings

import numpy as np
import pytest
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader

# One triangular column, L layers: slice has 3 nodes; node ids are slice-major
# (slice s owns ids s*3+1 .. s*3+3); NODE elements are layer-major (one prism per layer).
_HEADER = "PROBLEM:\nCLASS (v.7.501)\n   2 1 0 3 {layers} 0 8 8 0 0\n"


def _one_column_prisms(layers: int) -> str:
    n_nodes = 3 * (layers + 1)
    coor = "COOR\n 0.0, 1.0, 0.0,  0.0, 0.0, 1.0\n"  # slice (x*3 then y*3)
    # ELEV_I is slice-organised: slice 1 is implicit, each later slice opens with a bare
    # slice-number marker; the id-list (1-3) is slice-local. Slice s sits at z = -5*s.
    elev_lines = [" 0.0\t 1-3"]
    for s in range(1, layers + 1):
        elev_lines.append(f" {s + 1}")
        elev_lines.append(f" {-5.0 * s:.1f}\t 1-3")
    elev = "ELEV_I\n" + "\n".join(elev_lines) + "\n"
    node = "NODE\n" + "".join(
        # prism of layer l: top slice l (l*3+1..), bottom slice l+1
        f" {l * 3 + 1} {l * 3 + 2} {l * 3 + 3} {l * 3 + 4} {l * 3 + 5} {l * 3 + 6}\n"
        for l in range(layers)
    )
    return (
        _HEADER.format(layers=layers)
        + f"DIMENS\n  {n_nodes}   {layers}   6\nSCALE\n 1,0,1,0,1,0\n"
        + node
        + coor
        + elev
        + "END\n"
    )


def _reader(tmp_path, text: str) -> _FeflowReader:
    path = tmp_path / "layered.fem"
    path.write_text(text)
    return _FeflowReader(str(path))


def test_single_layer_prism_builds_a_footprint_and_one_volume_per_column(tmp_path):
    """L=1: a 3-node slice + 1 prism → a 1-triangle footprint with one stacked cell."""
    parsed = _reader(tmp_path, _one_column_prisms(1)).build()
    assert parsed.node_x.tolist() == [0.0, 1.0, 0.0]
    assert parsed.node_y.tolist() == [0.0, 0.0, 1.0]
    assert parsed.faces.tolist() == [[1, 2, 3]]
    assert parsed.volume is not None
    assert parsed.volume.layer_count.tolist() == [1]
    assert parsed.volume.volume_offset.tolist() == [0, 1]


def test_layer_z_from_elev_i_is_bottom_first(tmp_path):
    """ELEV_I becomes a per-volume layer_z, each cell's mean elevation, bottom-first.

    `_one_column_prisms(3)` puts slice s at z = -5*s (0, -5, -10, -15), so the three stacked
    cells mean to -2.5 / -7.5 / -12.5; ordered bottom-first (ascending) that is
    [-12.5, -7.5, -2.5].
    """
    parsed = _reader(tmp_path, _one_column_prisms(3)).build()
    assert parsed.volume.layer_z is not None
    assert parsed.volume.layer_z.tolist() == [-12.5, -7.5, -2.5]


def test_layer_z_covers_multiple_columns(tmp_path):
    """Two triangular columns x 2 layers: layer_z is per column, footprint order, bottom-first.

    Slices sit at z = 0 / -5 / -10, so each column's two cells mean to -2.5 / -7.5; bottom-first
    that is [-7.5, -2.5], and the two columns concatenate to [-7.5, -2.5, -7.5, -2.5].
    """
    deck = (
        "PROBLEM:\nCLASS (v.7.501)\n   2 1 0 3 2 0 8 8 0 0\n"
        "DIMENS\n  18   4   6\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3 7 8 9\n 4 5 6 10 11 12\n 7 8 9 13 14 15\n 10 11 12 16 17 18\n"
        "COOR\n 0.0, 1.0, 0.0, 2.0, 3.0, 2.0,  0.0, 0.0, 1.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-6\n 2\n -5.0\t 1-6\n 3\n -10.0\t 1-6\nEND\n"
    )
    path = tmp_path / "twocol.fem"
    path.write_text(deck)
    parsed = _FeflowReader(str(path)).build()
    assert parsed.volume.layer_count.tolist() == [2, 2]
    assert parsed.volume.volume_offset.tolist() == [0, 2, 4]
    assert parsed.volume.layer_z.tolist() == [-7.5, -2.5, -7.5, -2.5]


def test_layer_z_is_none_without_an_elev_i_section(tmp_path):
    """_layer_z returns None when the deck carries no ELEV_I (the build path never hits this)."""
    reader = _FeflowReader(str(tmp_path / "x.fem"))
    assert reader._layer_z({}, [[1, 2, 3]], 3, 2) is None


def test_multi_layer_prism_stacks_cells_in_the_one_column(tmp_path):
    """L=3: the footprint is still one triangle; the column owns three stacked cells."""
    parsed = _reader(tmp_path, _one_column_prisms(3)).build()
    assert parsed.faces.tolist() == [[1, 2, 3]]  # 3 nodes/slice, one column
    assert parsed.volume.layer_count.tolist() == [3]
    assert parsed.volume.volume_offset.tolist() == [0, 3]


def test_layered_deck_reads_through_the_driver_as_a_volume_mesh(tmp_path):
    """The full read builds a MeshDataset with a volume topology (n_volume = layers)."""
    path = tmp_path / "vol.fem"
    path.write_text(_one_column_prisms(4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = MeshDataset.read_file(str(path), driver="feflow")
    assert dataset.volume_topology is not None
    assert dataset.n_volume == 4
    assert dataset.mesh.n_node == 3
    assert dataset.mesh.n_face == 1


def test_short_node_section_in_a_layered_deck_is_declined(tmp_path):
    """A layered deck whose NODE rows disagree with DIMENS raises the documented error.

    Regression for the layered path raising a bare ``IndexError`` instead of
    ``FileFormatNotSupportedError`` on a truncated deck.
    """
    short = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 2 0 8 8 0 0\n"
        "DIMENS\n  9   4   6\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3 4 5 6\n"  # declares 4 elements, carries 1 row
        "COOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-3\n -5.0\t 4-6\n -10.0\t 7-9\nEND\n"
    )
    path = tmp_path / "short.fem"
    path.write_text(short)
    reader = _FeflowReader(str(path))
    with pytest.raises(FileFormatNotSupportedError, match="declares 4 elements"):
        reader.build()


def test_layered_varnode_count_mismatch_is_declined(tmp_path):
    """A layered VARNODE deck whose element count disagrees with DIMENS is declined."""
    bad = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 2 0 8 8 0 0\n"
        "DIMENS\n  9   4   0\nSCALE\n 1,0,1,0,1,0\n"
        "VARNODE\n 1 6 6\n 7 1 2 3 4 5 6\n"  # declares 1 element, DIMENS says 4
        "COOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\n"
        "ELEV_I\n 0.0\t 1-3\n -5.0\t 4-6\n -10.0\t 7-9\nEND\n"
    )
    path = tmp_path / "bad.fem"
    path.write_text(bad)
    reader = _FeflowReader(str(path))
    with pytest.raises(FileFormatNotSupportedError, match="VARNODE section carries 1"):
        reader.build()


def test_layer_counts_that_do_not_divide_fall_back_to_the_flat_path(tmp_path):
    """CLASS layers + ELEV_I but counts that do not divide the slices → flat 2-D, no volume."""
    nondividing = (
        "PROBLEM:\nCLASS (v.7.0)\n   2 1 0 3 2 0 8 8 0 0\n"  # layers=2 → slices=3
        "DIMENS\n  4   1   3\nSCALE\n 1,0,1,0,1,0\n"  # 4 nodes, 4 % 3 != 0
        "NODE\n 1 2 3\n"
        "COOR\n 0.0, 1.0, 0.0, 0.5,  0.0, 0.0, 1.0, 0.5\n"
        "ELEV_I\n 0.0\t 1-4\nEND\n"
    )
    path = tmp_path / "nd.fem"
    path.write_text(nondividing)
    parsed = _FeflowReader(str(path)).build()
    assert parsed.volume is None
    assert parsed.faces.shape == (1, 3)


def test_class_layers_defaults_to_zero_when_absent_or_short(tmp_path):
    """No CLASS section, or a CLASS row without a fifth field, both yield 0 layers."""
    short = tmp_path / "shortclass.fem"
    short.write_text("PROBLEM:\nCLASS\n 2 1 0\nDIMENS\n  3   1   3\nNODE\n 1 2 3\n")
    reader = _FeflowReader(str(short))
    assert reader._class_layers(reader._read_sections()) == 0  # short row -> except
    no_class = tmp_path / "noclass.fem"
    no_class.write_text("PROBLEM:\nDIMENS\n  3   1   3\nNODE\n 1 2 3\n")
    reader = _FeflowReader(str(no_class))
    assert reader._class_layers(reader._read_sections()) == 0  # no CLASS section


def test_a_flat_2d_deck_is_not_treated_as_layered(tmp_path):
    """A deck with no ELEV_I (CLASS layers set or not) stays a flat 2-D mesh, no volume."""
    flat = (
        "PROBLEM:\nCLASS (v.7.501)\n   2 1 0 3 1 0 8 8 0 0\n"
        "DIMENS\n  3   1   3\nSCALE\n 1,0,1,0,1,0\n"
        "NODE\n 1 2 3\nCOOR\n 0.0, 1.0, 0.0, 0.0, 0.0, 1.0\nEND\n"
    )
    parsed = _reader(tmp_path, flat).build()
    assert parsed.volume is None
    assert parsed.faces.shape == (1, 3)
    assert np.asarray(parsed.node_x).shape == (3,)
