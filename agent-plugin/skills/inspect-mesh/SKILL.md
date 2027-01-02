---
name: inspect-mesh
description: Say what is in a mesh file of a hydraulic or hydrodynamic model, and what is missing in it - its nodes, cells, variables, time steps, bounds and CRS. Use for 2DM, Selafin, DFSU, XMDF, HEC-RAS, ADCIRC, SCHISM, UGRID NetCDF and other mesh or result files, when the user asks what a file contains, which variables or time steps it has, where it is, or why it does not open. Not for rasters such as GeoTIFF, for vector files, or for NetCDF files without a mesh.
---

# Say what is in a mesh file

If the `pyramids` command is missing, or it says that no installed driver reads the file, stop and use the
`install-pyramids-mesh` skill. **Do not read the text of the file in its place, not even of a short one.** Counting by
hand goes wrong in a real mesh, and it hides from the user that the package is missing.

## 1. Read the file

```bash
pyramids mesh info minimal.2dm
```

| Line | Meaning |
|---|---|
| `n_node`, `n_face` | The number of nodes and of cells |
| `epsg` | The EPSG code of the CRS. **`None` means that there is no code, and not always that there is no CRS** |
| `bounds` | West, south, east and north, in the units of the file |
| `variables` | What the file holds per node or per cell. In a 2DM file, `node_z` is the bed level |
| `time_steps` | 0 for a file without results over time |

## 2. If `epsg` is `None`, look for the CRS

Run this with the Python of the same environment:

```python
from pyramids.netcdf.ugrid import MeshDataset

print(MeshDataset.read_file("minimal.2dm").crs_wkt)
```

- **`None`:** the file names no CRS that can be read. Many mesh formats have no place for one.
- **Any other text** is the CRS. It has no EPSG code, as in some Mike21 and HEC-RAS files. Its name is in the first
  quotes.

## 3. Look at the values

```bash
pyramids mesh inspect summary minimal.2dm
```

It prints the count, the smallest, the largest and the mean value of each variable. With time steps, it counts all of
them together.

## 4. Tell the user

- The number of nodes and of cells, the variables with their range, and the number of time steps.
- The CRS, by its code or its name. **If the file names none, say so.** Do not present a CRS as a fact because the
  bounds look like one.
- What does not look right, such as a variable with the same value everywhere.

Do not change the file, and do not plot or convert it unless the user asked for that.

## When the file does not open

| Message | Meaning | What to do |
|---|---|---|
| `carry values but no mesh` | A results file, such as an SMS `.dat` or an XMDF file. It holds values and no mesh | Ask for the mesh file. The `convert-mesh` skill joins both |
| `No installed driver reads` | pyramids-mesh or an extra is missing, or the format is not supported | Use the `install-pyramids-mesh` skill |
