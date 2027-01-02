---
name: mesh-to-raster
description: Turn a variable of a hydraulic or hydrodynamic mesh, such as bed level or water depth, into a GeoTIFF with a regular grid. Use for 2DM, Selafin, DFSU, XMDF, HEC-RAS, ADCIRC, SCHISM and UGRID NetCDF files when the user wants a raster, a GeoTIFF or a grid. Not for making or refining a mesh, and not for plots.
---

# Make a raster from a mesh

If the `pyramids` command is missing, or no installed driver reads the file, use the `install-pyramids-mesh` skill.

## 1. Look at the mesh

```bash
pyramids mesh info minimal.2dm
```

It names the variables, the bounds, the time steps and the CRS.

**`epsg: None` means that the file does not say where it is.** Many mesh formats have no place for a CRS. Without
`--epsg`, the raster claims to be in EPSG:4326, and no command warns about it. So:

- If the user named a CRS, pass it with `--epsg`.
- If not, make the raster, and say in your answer that the file names no CRS, so the CRS of the GeoTIFF is only a
  default and its position is not certain. Ask for the EPSG code, and offer to write the raster again with it.

## 2. Make the raster

```bash
pyramids mesh export dataset minimal.2dm bed.tif --var node_z --cell-size 0.5 --epsg 28992
```

- **`--var`** takes one name from `variables`. In a 2DM file, `node_z` is the bed level. Put a name with a space in
  quotes: `--var "WATER DEPTH"`.
- **`--cell-size`** is in the units of the mesh. If the user gave none, ask for it, and suggest one that fits: the
  bounds and the number of cells give an idea.
- **`--epsg` names the CRS of the coordinates that the mesh has. It does not move them.** For another CRS, reproject the
  raster afterwards.
- The command refuses to replace a file. Ask before you add `--overwrite`.
- The command does not make a folder. Without the folder of the output, it only says `Failed to save`, so make the
  folder first.

**With time steps, the raster holds only the first one,** and no command says so. For another one, cut it out first.
`--index` counts from 0:

```bash
pyramids mesh info minimal.slf
pyramids mesh select isel-time minimal.slf step.nc --index 1
pyramids mesh export dataset step.nc depth.tif --var "WATER DEPTH" --cell-size 0.5 --epsg 28992
```

## 3. Check it

```bash
pyramids raster info bed.tif
pyramids raster stats bed.tif --exact
```

Report the CRS and where it came from, the grid, the range of the values, and the time step. Cells outside the mesh
hold no data.
