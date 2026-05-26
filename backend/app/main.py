from __future__ import annotations

from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logging_utils import JsonRequestLoggerMiddleware
from app.models import CorpusStats, ExperimentsResponse, QueryRequest, QueryResponse
from app.services.rag_service import RagDebugService
from app.services.tracker import ExperimentTracker


app = FastAPI(title=settings.app_name)
app.add_middleware(JsonRequestLoggerMiddleware, log_path=settings.request_log_path)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin, "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RagDebugService(settings)
tracker = ExperimentTracker(settings.experiments_db_path)


@app.get("/health")
def healthcheck() -> dict:
    return {"status": "ok", "service": settings.app_name}


@app.get("/api/debug/corpus", response_model=CorpusStats)
def corpus_stats() -> CorpusStats:
    return CorpusStats(**rag_service.corpus_stats())


@app.get("/api/debug/experiments", response_model=ExperimentsResponse)
def list_experiments() -> ExperimentsResponse:
    return ExperimentsResponse(experiments=tracker.list_experiments())


@app.post("/api/debug/query", response_model=QueryResponse)
def run_query(payload: QueryRequest) -> QueryResponse:
    result = rag_service.run_query(payload.query, payload.top_k)
    experiment_id = tracker.track(result)
    return QueryResponse(
        **result,
        experiment_id=experiment_id,
        generated_at=datetime.now(timezone.utc),
    )

