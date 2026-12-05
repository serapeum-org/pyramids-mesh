# Kratos — `.mdpa` model part

The Kratos Multiphysics (`.mdpa`) reader and writer. The model-part file is a sequence of
`Begin/End` blocks: `Begin Nodes` lists `id x y z`, and `Begin Elements <ElementType>`
lists `elem_id prop_id n1..nN` (the node count comes from the element-type suffix, e.g.
`Element3D4N` = 4 nodes, or from the row width when the name has none); `//` begins a
comment, inline or whole-line.

| | |
|---|---|
| Driver name | `kratos` |
| Suffixes | `.mdpa` |
| Capabilities | `read_mesh`, `read_data`, `write_mesh` |
| Extra required | none |
| Returns | `MeshDataset`, or `Mesh1d` for a line/beam/truss model part |

```python
from pyramids.netcdf.ugrid import MeshDataset

mesh = MeshDataset.read_file("model.mdpa")
mesh.mesh.n_node, mesh.mesh.n_face
```

## Element handling

A 2-D surface element type (`Element2D3N`/`Element2D4N`) is preferred as a face when
present. Otherwise, following the Exodus reader's precedent, each 3-D element
(`Element3D4N` tet, `Element3D8N` hex, …) maps its node list to a fill-padded face row
rather than being boundary-extracted (derivation is pyramids' concern — ADR-0005). A model
part whose connectivity is only two-node elements (truss/beam/line) is a 1-D model and is
returned as a `Mesh1d`; one-node point elements (DEM particles) are refused — a point cloud
is not a mesh.

When no `Begin Elements` block carries connectivity, the mesh is built from `Begin
Conditions` instead (the IGA / shape-optimisation surface-mesh shape). `Properties` blocks
are read past.

## Named groups (SubModelParts)

Each `Begin SubModelPart <name>` block becomes a `MeshGroup` on `MeshDataset.groups`
(pyramids-core ≥ 0.85.0). A SubModelPart is a multi-kind named set (nodes / elements /
conditions), while a `MeshGroup` names one kind, so a part with members of more than one
kind becomes one group per kind: a single-kind part keeps its bare name (`Inlet` → a node
group, `Fluid` → a face group), and a multi-kind part is split into `<name> (nodes)` /
`<name> (faces)`. Node ids resolve through the node id map and face membership through the
element-id → face map (a part's element ids for an element-built mesh, its condition ids
for a condition-built one); a nested part is named by its dotted Kratos path
(`Fluid.Inlet`), so same-named parts under different parents stay distinct, and member ids
the mesh never defines are dropped. This applies to the 2-D mesh only — a `Mesh1d` carries
no groups.

## Data

The per-element `prop_id` column is kept as a `property_id` variable, and `Begin NodalData`
/ `Begin ElementalData` blocks become node- / face-located variables (sparse, `NaN`-filled
where a block lists only some entities; a vector block splits into per-component scalars
`_X/_Y/_Z`). This applies to the 2-D mesh only — a `Mesh1d` carries topology and a CRS
only, so no data or metadata is attached to a 1-D result.

## Writing

`write()` emits a geometry model part — a `ModelPartData`/`Properties` preamble, 1-based
`Begin Nodes`, and one `Begin Elements` block per face width (the element-type name
round-tripped when the mesh has a single type, else synthesised `Element{dim}D{n}N`). A
`precision` option sets the coordinate format (`"repr"`, the default, for an exact
`float64` round-trip; an int for that many significant digits). The dataset's `MeshGroup`s
are written back as a loadable Kratos `SubModelPart` hierarchy — the reader's multi-kind
`<name> (nodes)` / `(faces)` split is recombined into one `Begin SubModelPart <name>` block
carrying both a `SubModelPartNodes` and a `SubModelPartElements` list, and a dotted path
(`Outer.Inner`) is re-nested as a child block — so a read then write round-trips the named
sets and every emitted name is a valid single-token Kratos identifier. Face ids follow the
writer's width-sorted element numbering; for a mixed-width mesh a `face` group's membership
is preserved as the same elements, though their face indices follow that re-emission order.
An `edge`-kind group has no element in a 2-D face mesh and is skipped.

## Documented limitations

- Node ids are 1-based and mapped to contiguous indices; the base is recorded for the writer.
- There is no CRS in the format — engineering coordinates, no datum — so `crs` is `None`.
- A solid model part is mapped cell-by-cell to faces; it is not a true 2-D surface.
- A 1-D (`Mesh1d`) result carries topology and a CRS only; `read_data` has no effect on it.

## API

::: pyramids_mesh.drivers.finite_element.kratos.KratosDriver
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
