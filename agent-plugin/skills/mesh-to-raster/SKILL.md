---
name: mesh-to-raster
description: Turn a variable of a hydraulic or hydrodynamic mesh, such as bed level or water depth, into a GeoTIFF with a regular grid. Use for 2DM, Selafin, DFSU, XMDF, HEC-RAS, ADCIRC, SCHISM and UGRID NetCDF files when the user wants a raster, a GeoTIFF or a grid. Not for making or refining a mesh, and not for plots.
---

# Make a raster from a mesh

If the `pyramids` command is missing, or no installed driver reads the file, use the `install-pyramids-mesh` skill. If
an error says `carry values but no mesh`, as for an XMDF file, ask for the mesh file, join both with the
`convert-mesh` skill, and go on with the new file.

## 1. Look at the mesh

```bash
pyramids mesh info minimal.2dm
```

It names the variables, the bounds, the time steps and the CRS.

**`epsg: None` means that there is no EPSG code.** Then look for the CRS, with the Python of the same environment:

```python
from pyramids.netcdf.ugrid import MeshDataset

print(MeshDataset.read_file("minimal.2dm").crs_wkt)
```

- **If it prints a CRS,** the file has one without an EPSG code. Leave `--epsg` out. The raster gets the same CRS, and
  `pyramids raster info` prints `epsg: None` for it as well.
- **If it prints `None`,** the file names no CRS that can be read. Many mesh formats have no place for one. Without
  `--epsg`, the raster claims to be in EPSG:4326, and no command warns about it. So pass the CRS that the user named
  with `--epsg`. If the user named none, make the raster, and say in your answer that the file names no CRS, so the CRS
  of the GeoTIFF is only a default and its position is not certain. Ask for the EPSG code, and offer to write the raster
  again with it.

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
- **Each raster cell takes the nearest value, but only within two cell sizes.** So a cell much smaller than the distance
  between the nodes leaves holes inside the mesh, and no command says so. Step 3 finds them.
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
pyramids raster count-domain-cells bed.tif
```

The last command counts the cells with data. Compare it with the number of cells that the mesh covers, which is its area
divided by the area of one cell. Put your own cell size in place of `0.5`:

```python
from pyramids.netcdf.ugrid import MeshDataset

print(MeshDataset.read_file("minimal.2dm").mesh.face_areas.sum() / 0.5**2)
```

- **Clearly fewer cells have data:** there are holes inside the mesh. Dry cells without a value count as holes too.
- **A few more:** cells just outside the mesh were filled. That is normal.

Report the CRS and where it came from, the grid, the range of the values, the time step, and any holes.

## 4. If there are holes

Take larger cells, or fill the holes from the values around them:

```bash
pyramids mesh inspect bounding-polygon minimal.2dm outline.gpkg
pyramids mesh export dataset minimal.2dm full.tif --var node_z --cell-size 0.1 --method linear
pyramids raster crop full.tif fine.tif --vector outline.gpkg
pyramids raster edit-info fine.tif --crs 28992
```

- `--method linear` also fills hollows in the edge of the mesh, so the outline cuts those off.
- **Leave `--epsg` out here, and name the CRS last.** Otherwise `crop` stops with `does not overlap`. Leave the last
  command out if the file has a CRS, or if the user named none.
- Do not use `linear` for classes such as `material`, because it mixes their numbers. Take larger cells for them.
