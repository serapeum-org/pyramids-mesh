"""The volume/layer output path: a ParsedMesh carrying VolumeLayers builds a layered mesh.

A layered 3-D driver (e.g. FEFLOW's prism/hex decks) parses a 2-D footprint plus a
per-column layer structure; this exercises the base-class path that turns that
:class:`VolumeLayers` payload into a :class:`~pyramids.netcdf.ugrid.VolumeTopology` on the
built :class:`~pyramids.netcdf.ugrid.MeshDataset`.
"""

import pyramids  # noqa: F401  # isort:skip

import numpy as np
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION, MeshDataset

from pyramids_mesh._base import BaseDriver, ParsedMesh, VolumeLayers


class _VolumeDriver(BaseDriver):
    """Minimal concrete driver used only to reach ``_construct`` in a test."""

    name = "_volume_test"
    long_name = "volume test"
    suffixes = (".voltest",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def _sniff(self, path: str) -> bool:
        return True

    def _parse(self, path: str, *, lazy: bool):  # pragma: no cover - not exercised
        raise NotImplementedError


def _one_triangle(volume: VolumeLayers | None) -> ParsedMesh:
    """A single-triangle footprint, optionally carrying a layer structure."""
    return ParsedMesh(
        node_x=np.array([0.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0]),
        faces=np.array([[0, 1, 2]]),
        fill_value=-1,
        start_index=0,
        volume=volume,
    )


def test_parsed_volume_layers_build_a_volume_topology():
    """VolumeLayers on the parse become a VolumeTopology with the right volume count."""
    parsed = _one_triangle(
        VolumeLayers(
            layer_count=np.array([2]),
            volume_offset=np.array([0, 2]),
            layer_z=np.array([-1.0, -2.0]),
        )
    )
    dataset = _VolumeDriver()._construct(parsed, path="mem.voltest", mesh_name=None)
    assert isinstance(dataset, MeshDataset), type(dataset)
    assert dataset.volume_topology is not None
    assert dataset.n_volume == 2, dataset.n_volume


def test_absent_volume_layers_leave_a_plain_2d_dataset():
    """Without VolumeLayers the built dataset carries no volume topology."""
    dataset = _VolumeDriver()._construct(
        _one_triangle(None), path="mem.voltest", mesh_name=None
    )
    assert dataset.volume_topology is None
