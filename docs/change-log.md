## 0.14.2 (2027-01-02)

### Fix

- **delft3d-1d**: read a 1D file in longitude/latitude or with no CRS (#279)

## 0.14.1 (2026-12-28)

## 0.14.0 (2026-12-17)

### BREAKING CHANGE

- a combined 1D2D file now reads as a Mesh1d2d, so
MeshDataset.read_file / Mesh1d.read_file on one report the mismatch and
point at Mesh1d2d.read_file; its halves are reached via mesh1d2d.mesh1d
and mesh1d2d.mesh2d.
- a data-carrying 1D Delft3D FM / D-HYDRO file now
returns a MeshDataset instead of a bare Mesh1d; a caller that read one
with Mesh1d.read_file must switch to MeshDataset.read_file (the raised
error names the call).
- direct pyramids_mesh.drivers.<module> import paths move
under a subpackage, and several registry driver names change
(deltares1d->delft3d-1d, esri_tin->arcgis-tin, avsucd->avs-ucd,
modflow6_disv->modflow6-disv, modflow6_disu->modflow6-disu). Code that
reaches drivers through the registry is otherwise unaffected.

### Feat

- **gmsh**: generate a mesh end-to-end by orchestrating Gmsh (#253)
- **delft3d**: read FM and Delft3D-4 history files into a SamplingDataset (#248)
- **gmsh**: add a .geo geometry-script writer (#247)
- **delft3d**: attach layered NEFIS results (D8) and characterise FM partition merge (I1) (#238)
- **delft3d-1d**: write the network1d branch layer with the 1D model (#229)
- **feflow**: populate layer_z from ELEV_I on layered decks (#231)
- **riverflow2d**: accept a crs= read override (#222)
- **feflow**: read VARNODE+XYZCOOR unstructured 3-D decks as Mesh3d (#224)
- **delft3d-1d**: preserve contact_ids on a coupled Mesh1d2d round trip (#223)
- **feflow**: read the GeoCS coordinate-system block (#219)
- **riverflow2d**: read and write .textout cell results (#214)
- **feflow**: read layered/VARNODE/XYZCOOR decks and write classic ASCII (#206)
- **kratos**: write SubModelPart named sets back to .mdpa (#205)
- **adcirc**: round-trip NOPE/NBOU boundary node-strings via BoundaryNodeString (#193)
- **delft3d-4**: read Delft3D-4 NEFIS trim results, and round-trip a coupled Mesh1d2d (#187)
- **feflow**: surface parameter/data distributions as mesh variables (#195)
- **kratos**: carry SubModelPart named sets as mesh groups (#196)
- **mike**: DFSU writer, projection-name resolution, and header/EUM fixes (#194)
- **riverflow2d**: surface node boundary-condition columns (#197) (#197)
- **mesh**: add a volume/layer output path to ParsedMesh and _base (#167)
- **kratos**: 1D meshes, data variables, property id and a .mdpa writer (#168)
- **riverflow2d**: surface element_z and write .FED meshes (#169)
- **mike**: read layered 3-D DFSU and close MIKE driver gaps (#164)
- **swan**: read and write marker/boundary data in the ADCIRC, Triangle and Easymesh drivers (#165)
- **delft3d-4**: read legacy Delft3D-4 RGFGRID curvilinear grids (#166)
- **selafin**: read and write layered 3D files instead of refusing them (#154)
- **delft3d-1d**: return the network1d layer and 1D2D model, and write 1D networks (#158)
- **delft3d-1d**: return a MeshDataset for data-carrying 1D files (#150)
- **riverflow2d**: add RiverFlow2D .FED mesh reader (#114)
- **easymesh**: add SWAN Easymesh .n/.e reader (#113)
- **gmsh**: read binary .msh files, not only ASCII (#99)
- **su2**: refuse 3-D volume meshes with an explicit cell-named error (#107)
- add the OFF and GiD/Iber mesh readers, and migrate to pyramids-core 0.70.0 (#75)
- add mesh-format readers for MODFLOW 6, FEFLOW, GEOS, OpenFOAM, Nastran, Abaqus, FLAC3D and Kratos (#72)
- **drivers**: add twelve candidate mesh-format readers (#38)
- **drivers**: add the XDMF, FLO-2D, HEC-RAS 2D and ADCIRC readers and the Selafin, DAT, PLY and Mike21 writers (#33)
- **drivers**: add five mesh-format readers and the 2DM writer (#18)
- **drivers**: add the Esri TIN reader
- **drivers**: add the DHI MIKE DFSU reader
- **drivers**: add the TUFLOW FV results reader (2D slice)
- **drivers**: add the 3Di results reader
- **drivers**: add the XMDF results reader
- **writers**: add the 2DM writer

### Fix

- **delft3d-1d**: re-base 1D2D contact indices by the contacts' start_index (#250)
- **dfsu**: import mikeio lazily and declare its extra so the driver skips silently (#128)
- **selafin**: keep the header and fix what real TELEMAC files exposed (#142)
- **drivers,ci**: correct CRS/orphan-node reads and bound docs deploys (#111)
- **deltares1d**: read 1D networks whose node geometry is branch+offset (#98)
- **feflow**: decline a binary .fem with an explicit message (#102)
- **cgns**: drop orphaned interior nodes from a volume mesh's surface skin (#103)
- **mike21**: read the legacy 2-field .mesh header variant (#100)
- **kratos**: robustly parse real-world .mdpa files (#106)
- **esri**: refuse a too-short TIN mask block instead of IndexError
- **xmdf**: refuse two datasets that share a leaf name
- **xmdf**: make the active-mask sibling lazy like its parent values
- **esri**: read the whole prj.adf WKT, not just the first line
- **tuflowfv**: refuse a file without the NumCells2D dimension cleanly
- **esri**: close the tmsk.adf handle with a context manager
- **xmdf**: name a root-level dataset instead of crashing
- **ci**: keep the static doctest and pre-commit jobs green

### Refactor

- **drivers**: regroup into subpackages, standardize driver naming (#118)
- **drivers**: drop unverified 3Di CRS extraction, raise coverage

### Perf

- **validate**: vectorise face-winding normalisation (#101)

## 0.1.0 (2026-10-17)

### Feat

- **drivers**: add the DAT, Mike21, Selafin, SWW, PLY and TIN readers (#11)
- **drivers**: add the PLY and XMS TIN geometry readers
- **drivers**: add the ANUGA SWW reader
- **drivers**: add the Selafin (TELEMAC) binary reader
- **drivers**: add the Mike21 mesh reader
- **drivers**: add the DAT results reader
- **drivers**: add the mesh driver framework and the 2DM reader (#3)
- add the 2DM reader
- add the text and binary parsing helpers
- add BaseDriver template method and ParsedMesh intermediate

### Fix

- **ci**: auto-trigger pypi-release after github-release
- **dat**: implement the old (pre-DATASET) dialect properly
- **interchange**: validate PLY face properties before reading them
- **selafin**: translate lazy-load errors and drop a dead guard
- **sww,mike21**: catch invalid-CRS validation and detect the base robustly
- **dat**: drop reference-time metadata from the active-mask sibling
- **interchange**: name the missing-count errors in PLY and XMS TIN
- **mike21**: preserve the projection verbatim and scope osr exceptions
- **sww**: resolve dimensions by name, guard node_z, scope GDAL exceptions
- **selafin**: correct the parallel guard, 3D handling and error type
- **validate**: refuse a 2D topology that carries no faces
- correct the package docstring, the warning frames and the sniff guard
- **sms**: bound the material columns and stop inventing mixed elevation
- **docs**: make the multi_mesh example name its topologies
- **base**: refuse a mesh_name the driver does not offer
- **validate**: complete the connectivity checks the network split left behind
- validate the active mask and report the surface mesh a 1D read drops
- **sms**: never let the sniff judge a line it has not finished reading
- **validate**: size the degeneracy tolerance by resolution as well as span
- **test**: make the sniff-limit test exercise the limit it names
- **sms**: read a BOM and a long comment header instead of declining them
- **validate**: measure winding in the face's own frame, not the origin's
- **base**: honour the never-raises contract and reject a half-declared driver
- **validate**: decide degeneracy geometrically and report reversals
- **binary**: reject a wrong record count and diagnose truncation correctly
- **sms**: report malformed fields and align the sniff with the parser
- **base**: correct the synthesised variables and the name collisions they cause
- **validate**: close the three gaps that made shape untrustworthy
- make the 1D topology path reachable and its losses explicit
- **validate**: settle the two index bases so the result cannot contradict itself
- align the 2DM header sniff with the record parser
