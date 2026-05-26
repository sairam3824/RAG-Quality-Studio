from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=6, ge=3, le=10)


class RetrievedChunk(BaseModel):
    chunk_id: str
    retriever: str
    title: str
    source: str
    preview: str
    content: str
    score: float
    score_label: str
    explanation: str


class RetrieverComparison(BaseModel):
    name: str
    latency_ms: float
    aggregate_score: float
    chunks: list[RetrievedChunk]


class AnswerAttribution(BaseModel):
    sentence: str
    source_chunk_ids: list[str]
    support_score: float
    status: Literal["supported", "needs_review"]


class QueryResponse(BaseModel):
    query: str
    answer: str
    answer_attribution: list[AnswerAttribution]
    retrievers: list[RetrieverComparison]
    hallucination_score: float
    hallucination_flags: list[str]
    experiment_id: int
    duration_ms: float
    generated_at: datetime


class ExperimentSummary(BaseModel):
    id: int
    created_at: datetime
    query: str
    hallucination_score: float
    duration_ms: float
    answer_preview: str


class ExperimentsResponse(BaseModel):
    experiments: list[ExperimentSummary]


class CorpusStats(BaseModel):
    document_count: int
    chunk_count: int
    retrievers: list[str]

