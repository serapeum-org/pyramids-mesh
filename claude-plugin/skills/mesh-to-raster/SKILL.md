---
name: mesh-to-raster
description: Turn a variable of a hydraulic or hydrodynamic mesh, such as bed level or water depth, into a GeoTIFF with a regular grid. Use for 2DM, Selafin, DFSU, XMDF, HEC-RAS, ADCIRC, SCHISM and UGRID NetCDF files when the user wants a raster, a GeoTIFF or a grid. Not for making or refining a mesh, and not for plots.
---

# Make a raster from a mesh

## 1. Look at the mesh

```bash
pyramids mesh info minimal.2dm
```

It names the variables, the bounds and the CRS. **`epsg: None` means that the file does not say where it is.** Many mesh
formats have no place for a CRS. Ask the user for it. Without `--epsg`, the raster claims to be in EPSG:4326, and no
command warns about it.

## 2. Make the raster

```bash
pyramids mesh export dataset minimal.2dm bed.tif --var node_z --cell-size 0.5 --epsg 28992 --overwrite
```

Take a cell size that fits the mesh: the bounds and the number of faces give an idea.

## 3. Check it

```bash
pyramids raster info bed.tif
pyramids raster stats bed.tif --exact
```

Report the CRS and where it came from, the grid, and the range of the values.
