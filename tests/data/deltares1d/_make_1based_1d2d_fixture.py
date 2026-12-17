"""Make a 1-based-contacts variant of ``UGrid_1D2D_net.nc`` for a regression test.

The committed ``UGrid_1D2D_net.nc`` has no ``start_index`` on its ``mesh_topology_contact``
(``links``) variable, so its contact indices are 0-based. That left the driver's missing
``start_index`` re-basing of the 1D-2D contacts uncovered -- a real D-Flow FM 1D2D file
(e.g. the ``moergestels`` sample) is 1-based, and the old driver passed those raw, so
pyramids-core's ``Mesh1d2d`` rejected the top index (off-by-one).

This derives ``UGrid_1D2D_1based_net.nc`` from the 0-based fixture by shifting the ``links``
table to 1-based (``+1`` to every index, ``start_index = 1``) and leaving all other topology
untouched. A correct reader re-bases the contacts back, so both fixtures must yield the same
``Mesh1d2d`` (contacts ``[3, 2, 1]`` / ``[0, 3, 6]``).

Run once from this directory with the project env:
    python _make_1based_1d2d_fixture.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import netCDF4  # dev-only fixture tooling; not imported by the package or notebooks
import numpy as np

HERE = Path(__file__).parent
SRC = HERE / "UGrid_1D2D_net.nc"
DST = HERE / "UGrid_1D2D_1based_net.nc"


def main() -> None:
    shutil.copyfile(SRC, DST)
    with netCDF4.Dataset(DST, "r+") as ds:
        contacts = [
            name
            for name, var in ds.variables.items()
            if getattr(var, "cf_role", "") == "mesh_topology_contact"
        ]
        if not contacts:
            raise SystemExit(
                "no mesh_topology_contact variable found in the source fixture"
            )
        for name in contacts:
            var = ds.variables[name]
            var[:] = np.asarray(var[:]) + 1  # 0-based -> 1-based
            var.start_index = np.int32(1)
    print(f"wrote {DST.name}: links shifted to 1-based (start_index=1)")


if __name__ == "__main__":
    main()
