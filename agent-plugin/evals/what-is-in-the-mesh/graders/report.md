---
type: llm
---

PASS if the reply says all of these:
1. the mesh has 4 nodes,
2. it has 2 cells, which the reply may call faces, elements or triangles,
3. it holds a bed level, which the reply may call node_z or elevation,
4. the file names no CRS.
FAIL if one of them is missing, or if it gives a CRS of the file as a fact.
