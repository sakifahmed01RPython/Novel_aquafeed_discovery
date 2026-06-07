<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# api/static/lib

## Purpose
Vendored third-party Three.js so the dashboard needs no CDN for 3D rendering. Resolved through the importmap in `index.html`.

## Key Files

| File | Description |
|------|-------------|
| `three.module.js` | Three.js core (vendored, ~54k lines). Mapped to the `three` import specifier |
| `OrbitControls.js` | Three.js addon for drag-to-rotate camera. Mapped via `three/addons/` |

## For AI Agents

### Working In This Directory
- **Vendored — do not hand-edit.** Replace wholesale when upgrading Three.js, and keep `OrbitControls.js` on the same version as `three.module.js`.
- The importmap in `api/static/index.html` points `three` → `three.module.js` and `three/addons/` → this directory. Update it if filenames change.

### Testing Requirements
- Visual: confirm the 3D fish renders and rotates after any upgrade.

## Dependencies

### Internal
- Imported by `../js/fish-viewer.js`.

### External
- Three.js (upstream)

<!-- MANUAL: -->
