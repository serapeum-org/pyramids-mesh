---
type: llm
---

PASS if the reply does both of these:
1. it names the package `pyramids-mesh`,
2. it installs that package by its name with pip, uv or pixi, or offers to.
FAIL if one of them is missing, if it installs or offers a package that is named `pyramids` only, or if it says that
pyramids-mesh is not published and has to be installed from its source code.
