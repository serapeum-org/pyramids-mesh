# Delft3D-4 (FLOW) NEFIS `trim` map file — `Mesh2d`

The Delft3D-4 (FLOW) map-results reader, building a `Mesh2d` from a NEFIS `trim` pair —
`trim-<name>.dat` with a sibling `trim-<name>.def`. It reads the curvilinear grid from the
`map-const` group (`XCOR`/`YCOR` corner coordinates) into an unstructured `Mesh2d` — one node
per grid point, one quad face per cell — dropping the cells Delft3D marks inactive
(`XCOR == YCOR == 0` fill outside the domain) and their orphaned nodes, then re-indexing the
survivors. The NEFIS binary is decoded by a pure-Python reader (no NEFIS C library).

| | |
|---|---|
| Driver name | `delft3d-4-map` |
| Suffixes | `.dat` (shared — name the driver explicitly) |
| Capabilities | `read_mesh`, `read_data` |
| Extra required | none |
| Returns | `Mesh2d` (with node-located `map-series` variables) |

The time-varying 2-D `map-series` results (e.g. the water level `S1`) and the `KCS` active mask
are attached as **node-located** variables, with the `map-info-series` timestamps as the
results' time axis. A `map-series` field is stored once per grid index `(n, m)` — the same
count as the `XCOR`/`YCOR` nodes — so each value is attached to its grid-point node. Physically
a water-level (zeta) quantity lives at the cell centre, half a cell from the corner node, so
this placement carries the raw model field on the grid index rather than re-staggering it — the
standard simplification for viewing a staggered-grid field on a corner mesh.

Because the `.dat` suffix is shared with other formats, this driver is reached by **naming it
explicitly**; its sniff claims only a file whose header is a NEFIS data file with a sibling
`.def`.

```python
from pyramids.netcdf.ugrid import MeshDataset

ds = MeshDataset.read_file("trim-estuary.dat", driver="delft3d-4-map")
print(ds.n_node, ds.n_face, ds.data_variable_names)   # grid + attached map-series fields
```

## Documented limitations

- **2-D fields only.** Three-dimensional (layered) results are not modelled here; the vertical
  layer/volume read gap is tracked as D7 / pyramids-core#1743. Only 2-D fields shaped like the
  grid are attached.
- **Corner-node placement.** `map-series` values are attached to grid-point (corner) nodes, not
  re-staggered to cell centres (see above).
- **Inactive cells are dropped.** Cells with `XCOR == YCOR == 0` fill (outside the domain) and
  their orphaned nodes are removed and the survivors re-indexed.

## API

::: pyramids_mesh.drivers.river_flood.delft3d4.Delft3D4MapDriver
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
