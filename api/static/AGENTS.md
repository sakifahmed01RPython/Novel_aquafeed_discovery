<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-07 | Updated: 2026-06-07 -->

# api/static

## Purpose
The single-page dashboard served at `/`. Self-contained HTML with inline CSS/JS, plus a vendored Three.js for the interactive 3D fish. Mounted by FastAPI at `/static`.

## Key Files

| File | Description |
|------|-------------|
| `index.html` | Full dashboard — inline styles + script. Run controls, results table, Cost-vs-DP Chart.js scatter, 3D fish panel, run history. Uses an importmap mapping `three` → `/static/lib/` |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `js/` | `fish-viewer.js` — Three.js `FishViewer` class (see `js/AGENTS.md`) |
| `lib/` | Vendored `three.module.js` + `OrbitControls.js` (see `lib/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Chart.js is loaded from CDN; Three.js is vendored (no CDN) and resolved via the `<script type="importmap">` in `index.html`. Keep the importmap keys (`three`, `three/addons/`) in sync with `lib/` paths.
- The dashboard calls the API: `POST /run`, poll `/run-status/{id}`, then `GET /candidates`, `/history`, `/api/fish-scores/{idx}`.
- `index.html` is served by reading the file in `api/main.py::index` (not via the static mount) — edits take effect on reload.

### Testing Requirements
- Manual/visual. Load `http://localhost:8000/`, run a pipeline, confirm table/chart/fish populate.

### Common Patterns
- Mobile breakpoint at 900px collapses grids to single column.

## Dependencies

### External
- Three.js (vendored), Chart.js 4.4.7 (CDN)

<!-- MANUAL: -->
