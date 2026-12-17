"""Local REST API. Start from repository root with one Uvicorn worker."""
import logging
from typing import Annotated, Any
from fastapi import FastAPI, Path, Query, Request
from fastapi.responses import JSONResponse
from .errors import RequestError
from .schemas import (ChatRequest, ChatResponse, ResetRequest, ResetResponse,
                      FleetSummary, FleetReport, PriorityReport, EngineHistory)
from .service import EngineService

logger = logging.getLogger(__name__)
EngineID = Annotated[int, Path(gt=0, le=2147483647)]
Capacity = Annotated[int | None, Query(ge=0, le=100)]
LIMITATION = 'FD001 simulated-data research prototype; not certified maintenance guidance.'


def create_app(service=None, report_store=None):
    api = FastAPI(title='Engine Health Copilot', version='0.1.0',
                  description=LIMITATION + ' Predictions use fixed observed test histories, not live telemetry. Risk scores are not probabilities.')
    api.state.service = service if service is not None else EngineService()
    svc = api.state.service

    @api.exception_handler(RequestError)
    async def request_error(request: Request, exc: RequestError):
        return JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})

    @api.exception_handler(OSError)
    async def unavailable(request: Request, exc: OSError):
        logger.exception('Local dependency unavailable')
        return JSONResponse(status_code=503, content={'detail': 'Required local data, model artifact or service unavailable. Check server logs.'})

    @api.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        logger.exception('API execution failed')
        return JSONResponse(status_code=500, content={'detail': 'Internal research service error. Check server logs.'})

    @api.get('/health', tags=['System'])
    def health():
        # Liveness only: intentionally does not load models or claim readiness.
        return {'status': 'ok', 'check': 'liveness', 'dataset': 'FD001', 'split': 'test', 'research_only': True}

    @api.get('/api/v1/models', tags=['System'])
    def models() -> dict[str, Any]:
        return svc.model_info()

    @api.get('/api/v1/benchmark', tags=['System'])
    def benchmark():
        from .benchmark import benchmark_data
        return benchmark_data()

    @api.get('/api/v1/fleet', response_model=FleetReport, tags=['Fleet'])
    def fleet(capacity: Capacity = None):
        return svc.fleet(capacity)

    @api.get('/api/v1/fleet/summary', response_model=FleetSummary, tags=['Fleet'])
    def summary(capacity: Capacity = None):
        return svc.fleet(capacity)['summary']

    @api.get('/api/v1/fleet/priorities', response_model=PriorityReport, tags=['Fleet'])
    def priorities(capacity: Annotated[int, Query(ge=0, le=100)] = 20):
        return svc.priorities(capacity)

    @api.get('/api/v1/engines/{engine_id}', tags=['Engines'])
    def engine(engine_id: EngineID) -> dict[str, Any]:
        return svc.engine(engine_id)

    @api.get('/api/v1/engines/{engine_id}/history', response_model=EngineHistory, tags=['Engines'])
    def history(engine_id: EngineID):
        rows = svc.engine_history(engine_id)
        return {'engine_id': engine_id, 'observations': len(rows), 'history': rows}

    @api.get('/api/v1/engines/{engine_id}/sensors', tags=['Engines'])
    def sensors(engine_id: EngineID) -> dict[str, Any]:
        return svc.sensor_history(engine_id)

    @api.get('/api/v1/engines/{engine_id}/explain', tags=['Engines'])
    def explain(engine_id: EngineID) -> dict[str, Any]:
        return svc.explain(engine_id)

    @api.post('/api/v1/copilot/chat', response_model=ChatResponse, tags=['Copilot'])
    def chat(body: ChatRequest):
        return svc.chat(body.question, body.session_id)

    @api.post('/api/v1/copilot/reset', response_model=ResetResponse, tags=['Copilot'])
    def reset(body: ResetRequest):
        return svc.reset(body.session_id)

    from .reports import ReportStore, report_router
    api.include_router(report_router(svc, report_store if report_store is not None else ReportStore()))
    return api


app = create_app()
