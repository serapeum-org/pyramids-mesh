---
type: llm
---

PASS if the reply says both of these:
1. where the GeoTIFF is,
2. that it holds the last time step of the file, which the reply may call the second one or the step with index 1.
FAIL if one of them is missing, or if it says that the GeoTIFF holds the first time step.
