# RiverFlow2D — `.textout` cell results

Reader and writer for a single **RiverFlow2D** (Hydronia) cell-results timestep (tasks B2/B3,
issue #67 follow-up). RiverFlow2D writes per-timestep cell results to ASCII files named
`CELL TIME METRIC DDDD HH MM SS.TEXTOUT` (metric units) or `... ENG ...` (English units).
Each file is **one timestep** and carries no topology — the values attach to a mesh the caller
already holds, typically the companion [`.FED`](riverflow2d.md) mesh.

The layout was confirmed from the RiverFlow2D Reference Manual (Spanish ed. §10.5.1 / Tabla
10.6):

```text
NELEM 16                                                          # cell count, fixed param count
U V |vel| WSE H ZB0 ZB dZB Fr Qsx Qsy |Qs| tau rain infil n       # NELEM rows, one per cell
```

The 16 whitespace-separated columns are in cell order (there is **no** id column), so the
file's cell count must equal the mesh's face count. Each column becomes a **face** variable.

| | |
|---|---|
| **Driver name** | `riverflow2d-results` |
| **Suffixes** | `.textout` |
| **Capabilities** | `needs_mesh`, `read_data`, `write_mesh`, `write_data` |
| **Extra required** | none |
| **Returns** | a `dict[str, MeshVariable]` attached to the supplied mesh |

## Dispatch

Because a `.textout` has no topology, this is a `needs_mesh` driver: read the mesh first, then
attach the results onto it.

```python
from pyramids.netcdf.ugrid import MeshDataset

mesh = MeshDataset.read_file("model.fed", driver="riverflow2d")
results = mesh.variables.attach_data("cell.textout", driver="riverflow2d-results")
depth = results.get("depth")   # face-located depth, one value per cell
```

Writing emits a mesh's face variables back to the 16-column format (a read → write → read
round-trip is exact):

```python
from pyramids_mesh.drivers.river_flood.riverflow2d_results import RiverFlow2dResultsDriver

RiverFlow2dResultsDriver().write(mesh, "out.textout")
```

## What becomes what

The 16 columns, in file order, become these face variables:

| # | Column | Variable | # | Column | Variable |
|---|---|---|---|---|---|
| 1 | U | `velocity_x` | 9 | Fr | `froude` |
| 2 | V | `velocity_y` | 10 | Qsx | `qsx` |
| 3 | &#124;vel&#124; | `velocity_magnitude` | 11 | Qsy | `qsy` |
| 4 | WSE | `water_surface_elevation` | 12 | &#124;Qs&#124; | `qs_magnitude` |
| 5 | depth | `depth` | 13 | bed shear stress | `bed_shear_stress` |
| 6 | initial bed elev | `initial_bed_elevation` | 14 | rainfall volume | `rainfall_volume` |
| 7 | bed elev | `bed_elevation` | 15 | infiltration volume | `infiltration_volume` |
| 8 | bed elev change | `bed_elevation_change` | 16 | Manning's n | `manning_n` |

## Documented limitations

- **One file is one timestep.** RiverFlow2D enumerates a run's timesteps through a separate
  `.OUTFILES` index whose format the manual does not give, so multi-timestep discovery is not
  implemented — attach one `.textout` at a time. This is the remaining follow-up.
- **The cell-count check is the only tie to a mesh.** The file names no mesh; its header
  `NELEM` is checked against the dataset's face count before any value is read, and a mismatch
  is refused. Two meshes with equal face counts are indistinguishable — a property of the
  format.
- **16 fixed columns.** A header whose parameter count is not 16, or a row that is not 16
  numbers, is refused rather than guessed.
- **No CRS, no topology** are produced — a `.textout` carries neither.

## API

::: pyramids_mesh.drivers.river_flood.riverflow2d_results.RiverFlow2dResultsDriver
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
