"""Stable API envelopes; inference fields retain their original names."""
from typing import Any, Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class ChatRequest(StrictModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: UUID | None = None

    @field_validator('question')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Question must not be blank')
        return value.strip()


class ResetRequest(StrictModel):
    session_id: UUID


class Source(StrictModel):
    id: str
    source: str
    start_line: int
    end_line: int
    text: str


class CopilotResponse(StrictModel):
    intent: str
    facts: dict[str, Any]
    sources: list[Source]
    narrative: str
    status: Literal['ok', 'clarify', 'blocked', 'unknown', 'evidence_only', 'unverified_narrative', 'generation_failed']
    limitation: str


class ChatResponse(StrictModel):
    session_id: UUID
    response: CopilotResponse


class ResetResponse(StrictModel):
    session_id: UUID
    status: Literal['reset']


class FleetSummary(StrictModel):
    engines: int
    mean_rul: float
    mean_health: float
    priority_counts: dict[str, int]
    persistent_alerts: int
    immediate_or_urgent: int
    review_capacity: int | None
    urgent_not_selected: int | None


class FleetReport(StrictModel):
    schema_version: str
    configuration: dict[str, Any]
    summary: FleetSummary
    engines: list[dict[str, Any]]
    limitations: list[str]


class PriorityReport(StrictModel):
    capacity: int
    engines: list[dict[str, Any]]
    summary: FleetSummary
    limitations: list[str]


class EngineHistory(StrictModel):
    engine_id: int
    observations: int
    history: list[dict[str, Any]]
