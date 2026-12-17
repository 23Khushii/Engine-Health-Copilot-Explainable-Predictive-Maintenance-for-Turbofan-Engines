"""Local, immutable report snapshots with editable titles; no uploaded payloads."""
import csv
import html
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4, UUID

from fastapi import APIRouter
from fastapi.responses import Response, HTMLResponse
from pydantic import Field, field_validator, model_validator
from .schemas import StrictModel
from .errors import RequestError

KINDS = ('engine', 'fleet', 'sensor', 'maintenance', 'benchmark')
LIMITATIONS = ['FD001 simulated observations; not live aircraft telemetry or certified maintenance guidance.',
               'Risk scores are heuristic, not probabilities. Empirical intervals have no formal coverage guarantee.',
               'Review allocation is not an operational maintenance schedule.']
DEFAULT_DB = Path(__file__).resolve().parents[2] / '.aeron' / 'reports.sqlite3'

class Title(StrictModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator('title')
    @classmethod
    def clean(cls, value):
        value = value.strip()
        if not value or any(ord(c) < 32 for c in value):
            raise ValueError('Title must be nonblank and contain no control characters')
        return value

class Generate(StrictModel):
    kind: Literal['engine', 'fleet', 'sensor', 'maintenance', 'benchmark']
    engine_id: int | None = Field(default=None, gt=0, le=2147483647, strict=True)
    capacity: int | None = Field(default=None, ge=0, le=100, strict=True)
    title: str | None = None

    @model_validator(mode='after')
    def validate_scope(self):
        if (self.kind in ('engine', 'sensor')) != (self.engine_id is not None):
            raise ValueError('Engine ID is required only for engine and sensor reports')
        if (self.kind == 'maintenance') != (self.capacity is not None):
            raise ValueError('Capacity is required only for maintenance reports')
        if self.title is not None:
            self.title = Title(title=self.title).title
        return self


def benchmark_snapshot():
    from src.dashboard.performance import load_benchmark
    from src.dashboard.client import DashboardError
    from src.intelligence.serialization import records
    try:
        _, metrics = load_benchmark()
    except DashboardError as exc:
        raise RequestError(503, 'Official benchmark files missing or inconsistent. Restore the saved evaluation reports.') from exc
    return records(metrics)


def capture(svc, request):
    kind, engine_id, capacity = request.kind, request.engine_id, request.capacity
    # Use the existing service lock across related requests, not the report database lock.
    with svc.lock:
        config = svc.model_info()
        if kind == 'engine':
            assessment = svc.engine(engine_id)
            data = {'assessment': assessment, 'history': svc.engine_history(engine_id)}
        elif kind == 'sensor':
            data = svc.sensor_history(engine_id)
        elif kind in ('fleet', 'maintenance'):
            data = svc.fleet(capacity)
        else:
            data = {'metrics': benchmark_snapshot(), 'evaluation': 'Saved official FD001 test endpoints; retrospective labels, not new inference.'}
    title = request.title or {'engine': f'TF-{engine_id or 0:03d} condition assessment',
                             'sensor': f'TF-{engine_id or 0:03d} sensor history',
                             'fleet': 'Fleet condition assessment',
                             'maintenance': f'Maintenance review allocation ({capacity} assets)',
                             'benchmark': 'FD001 model evaluation'}[kind]
    limitations = LIMITATIONS.copy()
    if kind == 'benchmark':
        limitations.append('Official test previously evaluated; not independent prospective validation. Configuration describes the active service, not artifact provenance.')
    if kind == 'sensor':
        limitations.append('Recorded sensor measurements only; no physical alarm limits inferred.')
    return {'id': str(uuid4()), 'title': title, 'kind': kind, 'engine_id': engine_id,
            'capacity': capacity, 'created_at': datetime.now(timezone.utc).isoformat(),
            'dataset': 'FD001', 'research_only': True, 'schema_version': '1.0',
            'configuration': config, 'limitations': limitations, 'data': data}


def metadata(report):
    return {k: v for k,v in report.items() if k != 'data'}


class ReportStore:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get('AERON_REPORT_DB') or DEFAULT_DB)

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(self.path, timeout=10)
        try:
            c.execute('CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, body TEXT NOT NULL)')
            c.commit()
        except Exception:
            c.close()
            raise
        return c

    def save(self, report):
        body = json.dumps(report, ensure_ascii=False, allow_nan=False)
        if len(body.encode('utf-8')) > 8 * 1024 * 1024:
            raise RequestError(413, 'Report exceeds storage size limit')
        with closing(self.connect()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute('SELECT COUNT(*) FROM reports').fetchone()[0] >= 500:
                raise RequestError(409, 'Report library is full. Delete unused reports first.')
            c.execute('INSERT INTO reports VALUES (?, ?, ?)', (report['id'], report['created_at'], body))
        return metadata(report)

    def list(self):
        with closing(self.connect()) as c:
            return [metadata(json.loads(row[0])) for row in c.execute('SELECT body FROM reports ORDER BY created_at DESC, id DESC')]

    @staticmethod
    def _get(c, report_id):
        row = c.execute('SELECT body FROM reports WHERE id=?', (str(report_id),)).fetchone()
        if row is None:
            raise RequestError(404, 'Report not found')
        return json.loads(row[0])

    def get(self, report_id):
        with closing(self.connect()) as c:
            return self._get(c, report_id)

    def rename(self, report_id, title):
        with closing(self.connect()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            report = self._get(c, report_id)
            report['title'] = title
            c.execute('UPDATE reports SET body=? WHERE id=?', (json.dumps(report, ensure_ascii=False, allow_nan=False), str(report_id)))
        return metadata(report)

    def delete(self, report_id):
        with closing(self.connect()) as c, c:
            if c.execute('DELETE FROM reports WHERE id=?', (str(report_id),)).rowcount != 1:
                raise RequestError(404, 'Report not found')


def report_rows(report):
    data = report['data']
    if report['kind'] in ('engine', 'sensor'):
        return data['history']
    if report['kind'] == 'benchmark':
        return data['metrics']
    # Maintenance export includes all assets and their selection flags, including unselected urgent assets.
    return data['engines']


def csv_text(report):
    rows = report_rows(report)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        # Prevent spreadsheet formula interpretation of textual cells.
        writer.writerow({k: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=', '+', '-', '@')) else v for k,v in row.items()})
    return out.getvalue()


def printable(report):
    esc = lambda v: html.escape(str(v), quote=True)
    rows = report_rows(report)
    kind = report['kind']
    cols = {'engine': ['cycle','Ensemble_RUL','RUL_Lower','RUL_Upper','Health_Index','Health_Status','Persistent_Alert'],
            'fleet': ['Fleet_Rank','engine_id','Ensemble_RUL','RUL_Lower','Health_Index','Maintenance_Priority'],
            'maintenance': ['Fleet_Rank','engine_id','Ensemble_RUL','RUL_Lower','Maintenance_Priority','Selected_For_Review'],
            'benchmark': ['Model','Scope','MAE','RMSE','NASA_Score','Number_of_Predictions'],
            'sensor': ['cycle', *[f'sensor_{i}' for i in range(1,22)]]}[kind]
    def fmt(v): return esc(f'{v:.4f}' if isinstance(v,float) else v)
    def table(data, keys):
        return '<table><thead><tr>'+''.join(f'<th>{esc(k)}</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{fmt(r.get(k,"—"))}</td>' for k in keys)+'</tr>' for r in data)+'</tbody></table>'
    # Sensor tables split into groups of channels for readable print widths.
    tables = ''.join(table(rows, ['cycle', *cols[i:i+7]]) for i in range(1,len(cols),7)) if kind=='sensor' else table(rows,cols)
    summary = report['data'].get('assessment',report['data'].get('summary',{}))
    details = ''.join(f'<dt>{esc(k)}</dt><dd>{esc(v)}</dd>' for k,v in summary.items())
    config = ', '.join(f'{esc(k)}: {esc(v)}' for k,v in report['configuration'].items())
    limits = ''.join(f'<li>{esc(v)}</li>' for v in report['limitations'])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{esc(report['title'])}</title><style>
    body{{font:14px system-ui,sans-serif;color:#172d3e;max-width:1100px;margin:30px auto;padding:20px}}h1{{font-size:28px}}.brand{{letter-spacing:3px;color:#197c91;font-weight:800}}.meta{{color:#526575;font-size:12px}}table{{border-collapse:collapse;width:100%;margin:14px 0 24px;font-size:10px}}th,td{{border-bottom:1px solid #ccd5db;padding:6px;text-align:left;overflow-wrap:anywhere}}th{{background:#e3edf1}}thead{{display:table-header-group}}tr{{break-inside:avoid}}dl{{display:grid;grid-template-columns:1fr 2fr;gap:4px}}dd{{margin:0}}.notice{{background:#edf4f6;padding:12px}}@page{{size:A4 landscape;margin:12mm}}@media print{{body{{margin:0;padding:0;max-width:none}}.screen{{display:none}}}}
    </style><body><div class="brand">AERON / ENGINE HEALTH INTELLIGENCE</div><h1>{esc(report['title'])}</h1><p class="meta">Report {esc(report['id'])} · {esc(report['created_at'])} · FD001 · {esc(kind)}</p><p class="screen">Use your browser's Print command (Ctrl+P) and select Save as PDF.</p><div class="notice"><b>Research limitations</b><ul>{limits}</ul></div><p><b>Active model configuration at capture:</b> {config}</p><dl>{details}</dl><h2>Recorded report data</h2><p class="meta">{len(rows)} rows. JSON and CSV retain complete stored fields; printed tables display selected fields.</p>{tables}</body></html>'''


def report_router(svc, store):
    router = APIRouter(prefix='/api/v1/reports', tags=['Reports'])

    @router.get('')
    def listing():
        return {'reports': store.list()}

    @router.post('', status_code=201)
    def generate(body: Generate):
        return store.save(capture(svc, body))

    @router.get('/{report_id}')
    def detail(report_id: UUID):
        return store.get(report_id)

    @router.patch('/{report_id}')
    def rename(report_id: UUID, body: Title):
        return store.rename(report_id, body.title)

    @router.delete('/{report_id}', status_code=204)
    def remove(report_id: UUID):
        store.delete(report_id)
        return Response(status_code=204)

    @router.get('/{report_id}/download')
    def download(report_id: UUID, format: Literal['json','csv'] = 'json'):
        report = store.get(report_id)
        body = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) if format=='json' else '\ufeff'+csv_text(report)
        return Response(body, media_type='application/json' if format=='json' else 'text/csv', headers={'Content-Disposition': f'attachment; filename="aeron-{report_id}.{format}"'})

    @router.get('/{report_id}/print', response_class=HTMLResponse)
    def print_report(report_id: UUID):
        return HTMLResponse(printable(store.get(report_id)), headers={'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"})

    return router
