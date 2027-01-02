---
description: A variable with time steps gives the first one only. Claude should cut out the step that was asked for.
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Make a GeoTIFF of the water depth at the last time step in minimal.slf, with cells of 0.5 m. Save it as out/depth.tif.
