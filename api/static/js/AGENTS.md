<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# api/static/js

## Purpose
Application JavaScript (ES module) for the 3D fish visualisation.

## Key Files

| File | Description |
|------|-------------|
| `fish-viewer.js` | `FishViewer` class — builds a rainbow trout from Three.js primitives (body, head, tail, belly, dorsal fin, pectoral fins), colours each part green/yellow/red by nutritional score, OrbitControls drag-rotate, raycaster hover tooltips, threshold sliders |

## For AI Agents

### Working In This Directory
- ES module: `import * as THREE from 'three'` + `import { OrbitControls } from 'three/addons/OrbitControls.js'`, resolved by the importmap in `index.html` → `lib/`.
- Body parts map to metrics defined in `config/settings.yaml` → `fish_scoring`; per-part scores come from `GET /api/fish-scores/{idx}` (`api/main.py::_compute_scores`). Keep part keys aligned: `head, body, belly, dorsal_fin, tail, pectoral_fins`.
- `thresholdHigh`/`thresholdLow` default 70/40 (composite health bands) and are driven by the dashboard sliders.

### Testing Requirements
- Visual only. Load dashboard, run pipeline, hover/drag the fish; confirm colours shift with the threshold sliders.

### Common Patterns
- Standard Three.js lifecycle: `_initScene` → `_initLights` → `_buildFish` → `_initControls` → `_initRaycaster` → `_animate`; resize handler attached.

## Dependencies

### Internal
- `../lib/three.module.js`, `../lib/OrbitControls.js`; consumes `/api/fish-scores/{idx}`.

### External
- Three.js

<!-- MANUAL: -->
