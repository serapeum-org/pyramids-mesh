---
name: convert-mesh
description: Write a mesh in another mesh format, such as 2DM, Selafin, ADCIRC, Mike21 or UGRID NetCDF, write its cells or nodes as a vector file, such as a GeoPackage or a shapefile, or join a mesh with a results file that holds values and no mesh, such as an SMS `.dat` or an XMDF file. Use when the user wants to convert, export or save a mesh, or to attach results to it. Not for rasters, and not for making or refining a mesh.
---

# Convert a mesh

The names of the commands mislead, so take the command from this table:

| The user wants | Command |
|---|---|
| The mesh in another mesh format | `pyramids mesh export file`, with `--driver` |
| The cells or the nodes as a vector file | `pyramids mesh convert` |
| A mesh together with results that have no mesh | `pyramids mesh export attach-data` |

`pyramids mesh convert` does not change the mesh format. For a raster, use the `mesh-to-raster` skill. If the
`pyramids` command is missing, or no installed driver reads the file, use the `install-pyramids-mesh` skill.

Every command refuses to replace a file. **Ask before you add `--overwrite`.** No command makes a folder, so make the
folder of the output first.

## Another mesh format

```bash
pyramids mesh info minimal.2dm
pyramids mesh export file minimal.2dm out.slf --driver selafin
pyramids mesh info out.slf
```

- **Always name the format with `--driver`.** Without it, the file is a UGRID NetCDF, whatever its name ends with, and
  no command warns about it. Leave `--driver` out only for UGRID NetCDF, and end that name with `.nc`.
- These drivers write a mesh: `2dm`, `adcirc`, `easymesh`, `feflow`, `kratos`, `mike21`, `ply`, `riverflow2d`,
  `selafin` and `triangle`. `dfsu` can too, with its extra.
- **Four others do not write a 2D mesh in a format of their own.** `delft3d-1d` and `dhydro-1d` are for 1D networks, and
  write a 2D mesh as a plain UGRID NetCDF. `dat` and `riverflow2d-results` write values without the mesh.
- For any other driver, the command says `cannot write a mesh`: tell the user that pyramids-mesh only reads that format.
- **Compare `epsg`, `variables` and `time_steps` of both files, and say what was left out.** No format holds everything,
  and a driver often drops results without a warning. Of the ten formats, only `mike21` keeps the CRS, so tell the user
  the CRS of the source. Selafin leaves out the bed level of a 2DM file, and a 2DM file leaves out
  the water depth of a Selafin file.
- **A driver can add variables that the source does not have,** such as `node_z` in a 2DM file, with 0 everywhere. Do
  not report them as data.

## A vector file

```bash
pyramids mesh convert minimal.2dm cells.gpkg --var material
pyramids mesh convert minimal.2dm nodes.gpkg --var node_z --location node
pyramids vector info nodes.gpkg
```

- It writes one polygon per cell. `--location node` writes the nodes as points.
- **`--var` adds one variable as a column, but only one of the same place.** The bed level and the water depth are often
  on the nodes, and then need `--location node`. Otherwise the file has no such column, and no command says so. Check
  `columns` in `vector info`.
- **With time steps, the file holds only the first one,** and no command says so. For another one, cut it out first.
  `--index` counts from 0:

  ```bash
  pyramids mesh select isel-time minimal.slf step.nc --index 1
  pyramids mesh convert step.nc depth.gpkg --var "WATER DEPTH" --location node
  ```

- **A mesh without a CRS gives a vector file without one.** A GeoJSON file without a CRS is read as EPSG:4326, so write
  such a mesh to a GeoPackage.

## A mesh with its results

```bash
pyramids mesh export attach-data minimal.2dm joined.nc --data minimal.dat
pyramids mesh info joined.nc
```

Some files hold values and no mesh, such as an SMS `.dat`, an XMDF or a RiverFlow2D `.textout` file. Opened alone, they
give the error `carry values but no mesh`. The command needs the mesh that the results were made with, and writes a
UGRID NetCDF with both. The times of a `.dat` file become the numbers of the steps, 0, 1 and so on: tell the user.

## Check the result

Run `pyramids mesh info` or `pyramids vector info` on the new file. Tell the user its format, the number of nodes and of
cells, and the variables and time steps that it holds. Say what was left out, and pass on every warning.
