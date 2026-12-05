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
from pyramids.netcdf.ugrid import MeshDataset

from pyramids_mesh.drivers.subsurface.feflow import _FeflowReader

# One triangular column, L layers: slice has 3 nodes; node ids are slice-major
# (slice s owns ids s*3+1 .. s*3+3); NODE elements are layer-major (one prism per layer).
_HEADER = "PROBLEM:\nCLASS (v.7.501)\n   2 1 0 3 {layers} 0 8 8 0 0\n"


def _one_column_prisms(layers: int) -> str:
    n_nodes = 3 * (layers + 1)
    coor = "COOR\n 0.0, 1.0, 0.0,  0.0, 0.0, 1.0\n"  # slice (x*3 then y*3)
    elev = "ELEV_I\n" + "".join(
        f" {-5.0 * s:.1f}\t {s * 3 + 1}-{s * 3 + 3}\n" for s in range(layers + 1)
    )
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
