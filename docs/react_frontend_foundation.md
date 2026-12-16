# Phase 6.1 — React foundation and Mission Control

AERON is a provisional display name for Engine Health Copilot. TF-xxx is a display alias for the original FD001 engine ID, not an aircraft registration or real engine serial number. The original turbofan fan schematic is illustrative and not a specific engine make/model. The data represent simulated C-MAPSS test histories, not live telemetry.

## User workflow

1. Start the existing FastAPI service at 127.0.0.1:8000 from the repository root.
2. In a second terminal, enter `frontend`, install npm dependencies, run `npm test` and `npm run build`, then `npm run dev`.
3. Open http://127.0.0.1:5173. The Vite dev proxy forwards `/api` and `/health` requests to the existing service. No CORS change is necessary for local development. Production hosting and proxy configuration are not yet implemented.
4. Inspect the full-fleet metrics. Set and apply review capacity. Filter assets by ID, priority, persistent alert or selected status. Click an asset ID for its latest assessment. Export the currently filtered rows as CSV.
5. Use the corner quick-help panel to navigate the available sections. Future module names are explicitly marked as planned and are not clickable.

## Architecture and design decisions

- Keep Streamlit and all Python model code unchanged. React/TypeScript/Vite use a separate `frontend/` folder. Native CSS and SVG are used initially to minimize npm downloads; a chart/component library can be added when needed.
- Only the existing `/api/v1/fleet?capacity=...` endpoint is used. All shown values are validated responses. No example values or benchmark fixtures are substituted after an API failure. Review allocation is not a maintenance schedule.
- Runtime validation checks numeric values, risk monotonicity, IDs/rank, review selection, summary means and counts; filters retain original ranks. Requests have a 120-second timeout and are aborted when superseded. CSV export is limited to validated fields.
- The help panel is a navigation guide, not a second conversational assistant. The full Engine Explorer, Sensor Monitoring, Engineering Copilot, persistent Report Centre and Model Intelligence page remain future batches. Real engine photography and authoritative sensor mappings are also pending.

## Testing

`npm test` compiles the pure data module and executes 16 Node tests. All passed in the packaging environment with Node 22.16.0 and global TypeScript. Separately the saved 100-engine FD001 fleet report passed validation (capacity 20, top five 81/34/76/82/35, 7 Immediate, 15 Immediate or Urgent). No live API calls or browser testing performed in the packaging environment. npm registry DNS failed; no dependency install, full React type check or Vite build was possible here. Run these locally before committing. Commit the generated package-lock.json, never node_modules or dist.

Manual acceptance: initial 100 assets, mean RUL 83.03, condition 46.99, 15 urgent/immediate, 28 persistent anomalies; capacity 5 yields 10 unselected urgent/immediate flags; capacity 0 yields 15; Immediate filter yields 7; TF-081 shows ~4 cycles. Verify CSV, narrow viewport, quick help, and explicit backend failure when server stopped. No deployment exposure; both dev servers bind loopback.
