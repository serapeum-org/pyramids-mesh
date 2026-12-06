# RiverFlow2D — `.FED` mesh

Reader and writer for the **RiverFlow2D** (Hydronia) `.FED` triangular mesh (task C29,
issue #67). A `.FED` is a single ASCII file: a count header, a node block, then a
triangular element block. The layout below was confirmed against the 16 meshes shipped in
Hydronia's *ExampleProjects* package (Hoh River, Brumadinho tailings, DamBreach, …):

```text
NELEM NNODES 5 5                                                   # 4 integers
IN  X  Y  ZB  INITWSE  MINERODELEV  BCTYPE  BCFILENAME             # NNODES node lines
IE  N1 N2 N3  MANNINGN  ELZB  ELINITWSE  ELMINERODELEV  <reserved> # NELEM element lines
```

Node and element ids are 1-based and consecutive; every element is a counter-clockwise
triangle. The header's trailing two fields are unused dummies, and a trailing element
column is reserved (`0.0` in every shipped mesh).

| | |
|---|---|
| **Driver name** | `riverflow2d` |
| **Suffixes** | `.fed` |
| **Capabilities** | `read_mesh`, `write_mesh`, `write_data` |
| **Extra required** | none |
| **Returns** | `MeshDataset` |

## Dispatch

```python
from pyramids.netcdf.ugrid import MeshDataset

mesh = MeshDataset.read_file("model.fed", driver="riverflow2d")
bed = mesh.get("node_z")        # node-located bed elevation (ZB)
n = mesh.get("manning_n")       # face-located Manning's n (MANNINGN)
```

A `.FED` declares no projection, so the mesh reads with `crs = None`. When the projection is
known out of band, pass it as a `crs=` read option (an EPSG int or a WKT string); it is attached
to the returned mesh (needs pyramids-core ≥ 0.86.0, which forwards read options to the driver):

```python
mesh = MeshDataset.read_file("model.fed", driver="riverflow2d", crs=25830)
mesh.epsg        # 25830
```

Writing emits the mesh back to a `.FED` (a read → write → read round-trip is exact):

```python
from pyramids_mesh.drivers.river_flood.riverflow2d import RiverFlow2dDriver

RiverFlow2dDriver().write(mesh, "out.fed")
```

## What becomes what

- `X`, `Y` → node coordinates; `ZB` → a node-located `node_z` variable.
- `N1 N2 N3` → the triangular `face_node_connectivity` (1-based, re-based to 0-based).
- The per-cell data in a `.FED` is **element-located**, so these are **face** variables:
  `MANNINGN` → `manning_n`, `ELZB` → `element_z` (the cell-centred bed elevation),
  `ELINITWSE` → `init_wse`, `ELMINERODELEV` → `min_erode_elev`.
- The node boundary-condition columns `INITWSE` / `MINERODELEV` / `BCTYPE` → **node**
  variables `node_init_wse` / `node_min_erode_elev` / `bc_type`, but **only when a mesh
  populates them** (they are sentinel in every shipped mesh, so an all-sentinel column is
  dropped and existing reads are unchanged). The `node_` prefix disambiguates from the
  element `init_wse` / `min_erode_elev`. `BCFILENAME` is left unparsed — the `.TBA` it
  names is model configuration, not mesh.

## Documented limitations

- **Triangles only.** A line that does not carry three node ids is refused rather than
  guessed.
- **Ids are 1-based and consecutive.** The format numbers nodes `1..NNODES` in order; a file
  that breaks that is refused rather than silently mis-wired. The base is recorded so the
  writer re-emits ids on the file's own 1-based numbering.
- **Per-cell data is element-located.** `manning_n`, `element_z`, `init_wse` and
  `min_erode_elev` are face variables; the per-node columns of the same name are sentinel
  in every shipped mesh and are not surfaced. The `-9999` sentinel is recorded as `nodata`
  on `min_erode_elev`.
- **Boundary conditions are not here.** They live in the companion `.TBA` file, which this
  reader does not consult.
- **Results are read by a companion driver.** RiverFlow2D's native results are a per-timestep
  `cell_*_[timestamp].textout` series indexed by an `.OUTFILES` file (`.vtk` is an opt-in
  ParaView export). A single `.textout` timestep is read/written by the
  [`riverflow2d-results`](riverflow2d-results.md) driver; `.OUTFILES`-indexed multi-timestep
  discovery is a documented follow-up.
- **No CRS unless you supply one.** A `.FED` carries projected metric coordinates but declares
  no authority, so `crs` is `None` rather than guessed. Pass a `crs=` read option (EPSG int or
  WKT) when the projection is known — see Dispatch above.

## API

::: pyramids_mesh.drivers.river_flood.riverflow2d.RiverFlow2dDriver
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
