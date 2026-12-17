# AERON Report Centre

Report Centre is a local document library, separate from transient dashboard exports. Existing prediction algorithms are unchanged. The database is created lazily at `.aeron/reports.sqlite3` in the repository root; set `AERON_REPORT_DB` to an alternate local file before starting Uvicorn. Ignore `.aeron/` in Git. Back up the database with the server stopped. Reports survive server restarts; deleting the database deletes the library. No remote/cloud sync or user isolation is provided. Local single-worker demonstration only.

## Capture and formats

Each report has a UUID, UTC generation timestamp, type, optional engine or capacity, dataset, active model configuration, limitations and stored data. The API accepts only a scope and optional title, not a user-supplied prediction payload. Rename changes the title only; generating again creates a new snapshot. A report is not a live view. Engine assessment/history and sensor reports use all observed cycles; sensor capture is the complete recorded history, independent of playback cursor. Fleet reports use all assets without a review allocation; maintenance reports include every asset plus selection flags, including urgent assets outside capacity. Benchmark reports recalculate the nine official evaluation rows and verify them against the saved comparison; missing/mismatching artifacts fail explicitly. The model configuration is descriptive, not a cryptographic provenance record.

JSON preserves the whole stored record. CSV contains the report's main tabular data, including all stored columns; spreadsheet formula-like text is escaped. The printable HTML report includes metadata, limitations, summary and selected fields, with repeating table headers and print styles. Use Ctrl+P → Save as PDF. No PDF generator dependency is required; this is browser-mediated PDF export, not a direct server PDF endpoint. SHAP and conversation exports are not persisted by this batch. Report size is capped at 8 MiB, library at 500 entries.

## API

- GET `/api/v1/reports`: metadata list
- POST `/api/v1/reports`: generate; `kind` one of `engine`, `sensor`, `fleet`, `maintenance`, `benchmark`; `engine_id` required only for engine/sensor; `capacity` required only for maintenance
- GET/PATCH/DELETE `/api/v1/reports/{id}`: preview, rename, delete
- GET `/api/v1/reports/{id}/download?format=json|csv`
- GET `/api/v1/reports/{id}/print`: escaped standalone printable HTML

The local Vite proxy forwards `/api` to Uvicorn. Do not expose this unauthenticated write API on a public network. Explicitly confirm deletion in the UI. An interrupted generation can still complete on the server; refresh the library rather than retry blindly. The smoke script creates five temporary reports and deletes only records it created, leaving the user's library untouched. If interrupted, search for titles beginning `Report smoke` to clean up.

## Verification

`python -m pytest tests/test_api_reports.py tests/test_api_batch1.py tests/test_api_sensors.py -q` exercises synthetic service data, persistence via a reopened store, request validation, exports, HTML escaping, immutable snapshot data and removal. `npm test` tests frontend parsing, search and request scope. `python -m src.api.report_smoke` uses a running local API with real artifacts. Manual persistence check: save a normal report, restart Uvicorn, refresh Report Centre, reopen the report and compare the ID and timestamp. Verify printable view in the browser. No model retraining is required.
