# Delft3D-4 (FLOW) RGFGRID curvilinear grid — `Mesh2d`

The Delft3D-4 (FLOW) grid reader, building a `Mesh2d` from an ASCII **RGFGRID `.grd`** file —
the structured/curvilinear predecessor of D-Flow FM. Each grid point becomes a node and each
grid cell a quadrilateral face, so the structured grid is returned as an unstructured
`Mesh2d`. The mesh data model and every operation on it stay in pyramids-core (ADR-0005); this
driver only parses the ASCII and hands coordinates + quad connectivity to the shared
construction path.

| | |
|---|---|
| Driver name | `delft3d-4` |
| Suffixes | `.grd` |
| Capabilities | `read_mesh` |
| Extra required | none |
| Returns | `Mesh2d` |

An RGFGRID `.grd` carries optional `*` comment lines, a `Coordinate System = Cartesian`
(or `Spherical`) line, an optional `Missing Value = <float>` line, a `MMAX NMAX` point-count
line, a legacy three-integer line, then the X coordinates as one `ETA= <n>` block per N-row
(`MMAX` values each), followed by the Y coordinates in the same blocks. A `Spherical` grid is
tagged EPSG:4326; a `Cartesian` grid carries no CRS (the file declares none).

```python
from pyramids.netcdf.ugrid import MeshDataset

ds = MeshDataset.read_file("curvilinear.grd", driver="delft3d-4")
print(ds.n_node, ds.n_face)        # one node per grid point, one quad per cell
```

## Documented limitations

- **Grid geometry only.** Delft3D-4 *results* live in NEFIS `trim-*.dat`/`.def` (map) and
  `trih-*` (history) binary files. The map file is read by the separate
  [`delft3d-4-map`](delft3d-4-map.md) driver; history files have no open decoder here.
- **The companion `.enc` enclosure polygon is not consumed.** Which cells are active is not
  read from `.enc`; instead, cells touching a missing-value point are dropped.
- **Cartesian grids carry no CRS** (the file declares none); only a `Spherical` grid is tagged
  (EPSG:4326).

## API

::: pyramids_mesh.drivers.river_flood.delft3d4.Delft3D4GridDriver
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
