from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Iterable

import chromadb
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.data.sample_corpus import build_sample_corpus
from app.models import AnswerAttribution, RetrievedChunk, RetrieverComparison


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


class LocalHashEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "little") % self.dimensions
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.astype(float).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass(slots=True)
class PreparedChunk:
    chunk_id: str
    document: Document
    tokens: list[str]


class RagDebugService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedding_model = LocalHashEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.documents = build_sample_corpus()
        self.prepared_chunks = self._build_chunks(self.documents)
        self.chunk_lookup = {chunk.chunk_id: chunk for chunk in self.prepared_chunks}
        self.chroma_client = chromadb.EphemeralClient()
        self.vector_collection = self.chroma_client.get_or_create_collection(
            name="rag_debug_chunks",
            embedding_function=None,
        )
        self.vector_collection.add(
            ids=[chunk.chunk_id for chunk in self.prepared_chunks],
            documents=[chunk.document.page_content for chunk in self.prepared_chunks],
            metadatas=[chunk.document.metadata for chunk in self.prepared_chunks],
            embeddings=self.embedding_model.embed_documents(
                [chunk.document.page_content for chunk in self.prepared_chunks]
            ),
        )
        self.bm25 = BM25Okapi([chunk.tokens for chunk in self.prepared_chunks])

    def _build_chunks(self, documents: list[Document]) -> list[PreparedChunk]:
        chunks: list[PreparedChunk] = []
        split_documents = self.text_splitter.split_documents(documents)

        for index, document in enumerate(split_documents):
            chunk_id = f"{document.metadata['document_id']}-chunk-{index + 1}"
            document.metadata["chunk_id"] = chunk_id
            document.metadata["chunk_index"] = index + 1
            chunks.append(
                PreparedChunk(
                    chunk_id=chunk_id,
                    document=document,
                    tokens=tokenize(document.page_content),
                )
            )
        return chunks

    def corpus_stats(self) -> dict:
        return {
            "document_count": len(self.documents),
            "chunk_count": len(self.prepared_chunks),
            "retrievers": ["bm25", "vector"],
        }

    def run_query(self, query: str, top_k: int) -> dict:
        started_at = time.perf_counter()
        bm25_result = self._bm25_retrieve(query, top_k)
        vector_result = self._vector_retrieve(query, top_k)
        merged_chunks = self._merge_chunks(bm25_result["raw_chunks"], vector_result["raw_chunks"])
        answer, answer_attribution = self._generate_grounded_answer(query, merged_chunks)
        hallucination_score, hallucination_flags = self._detect_hallucinations(answer_attribution)
        duration_ms = round((time.perf_counter() - started_at) * 1000, 2)

        return {
            "query": query,
            "answer": answer,
            "answer_attribution": answer_attribution,
            "retrievers": [
                RetrieverComparison(
                    name="BM25",
                    latency_ms=bm25_result["latency_ms"],
                    aggregate_score=round(bm25_result["aggregate_score"], 3),
                    chunks=bm25_result["chunks"],
                ),
                RetrieverComparison(
                    name="Vector",
                    latency_ms=vector_result["latency_ms"],
                    aggregate_score=round(vector_result["aggregate_score"], 3),
                    chunks=vector_result["chunks"],
                ),
            ],
            "hallucination_score": hallucination_score,
            "hallucination_flags": hallucination_flags,
            "duration_ms": duration_ms,
        }

    def _bm25_retrieve(self, query: str, top_k: int) -> dict:
        started_at = time.perf_counter()
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = [float(scores[index]) for index in ranked_indices]
        normalized_scores = self._normalize_scores(top_scores)
        chunks: list[RetrievedChunk] = []
        raw_chunks: list[dict] = []

        for rank, index in enumerate(ranked_indices):
            chunk = self.prepared_chunks[int(index)]
            score = normalized_scores[rank]
            explanation = self._build_overlap_explanation(query_tokens, chunk.tokens)
            chunk_view = self._chunk_to_view(
                chunk=chunk,
                retriever="bm25",
                score=score,
                explanation=explanation,
            )
            chunks.append(chunk_view)
            raw_chunks.append(
                {
                    "chunk": chunk,
                    "score": score,
                    "retriever": "bm25",
                }
            )

        return {
            "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "aggregate_score": float(np.mean(normalized_scores)) if normalized_scores else 0.0,
            "chunks": chunks,
            "raw_chunks": raw_chunks,
        }

    def _vector_retrieve(self, query: str, top_k: int) -> dict:
        started_at = time.perf_counter()
        matches = self.vector_collection.query(
            query_embeddings=[self.embedding_model.embed_query(query)],
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        raw_chunks: list[dict] = []
        metadatas = matches["metadatas"][0] if matches["metadatas"] else []
        distances = [float(distance) for distance in (matches["distances"][0] if matches["distances"] else [])]
        scores = self._normalize_vector_distances(distances)

        for index, metadata in enumerate(metadatas):
            if metadata is None:
                continue
            chunk = self.chunk_lookup[metadata["chunk_id"]]
            score = scores[index]
            explanation = self._build_semantic_explanation(query, chunk.document.page_content)
            chunk_view = self._chunk_to_view(
                chunk=chunk,
                retriever="vector",
                score=score,
                explanation=explanation,
            )
            chunks.append(chunk_view)
            raw_chunks.append(
                {
                    "chunk": chunk,
                    "score": score,
                    "retriever": "vector",
                }
            )

        return {
            "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "aggregate_score": float(np.mean(scores)) if scores else 0.0,
            "chunks": chunks,
            "raw_chunks": raw_chunks,
        }

    def _chunk_to_view(
        self,
        chunk: PreparedChunk,
        retriever: str,
        score: float,
        explanation: str,
    ) -> RetrievedChunk:
        label = "High" if score >= 0.75 else "Medium" if score >= 0.45 else "Exploratory"
        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            retriever=retriever,
            title=chunk.document.metadata["title"],
            source=chunk.document.metadata["source"],
            preview=self._preview_text(chunk.document.page_content),
            content=chunk.document.page_content,
            score=round(score, 3),
            score_label=label,
            explanation=explanation,
        )

    def _normalize_scores(self, scores: Iterable[float]) -> list[float]:
        score_list = list(scores)
        if not score_list:
            return []
        highest = max(score_list)
        lowest = min(score_list)
        if math.isclose(highest, 0.0) and math.isclose(lowest, 0.0):
            return [0.0 for _ in score_list]
        if math.isclose(highest, lowest):
            return [0.75 for _ in score_list]
        return [clamp((score - lowest) / (highest - lowest)) for score in score_list]

    def _preview_text(self, content: str, limit: int = 210) -> str:
        squashed = " ".join(content.split())
        if len(squashed) <= limit:
            return squashed
        return squashed[: limit - 1].rstrip() + "…"

    def _normalize_vector_distances(self, distances: list[float]) -> list[float]:
        if not distances:
            return []
        highest = max(distances)
        lowest = min(distances)
        if math.isclose(highest, lowest):
            baseline = clamp(1 - lowest)
            return [baseline for _ in distances]
        return [clamp(1 - ((distance - lowest) / (highest - lowest))) for distance in distances]

    def _build_overlap_explanation(self, query_tokens: list[str], chunk_tokens: list[str]) -> str:
        shared = sorted(set(query_tokens) & set(chunk_tokens))
        if not shared:
            return "Matched on broader term distribution rather than exact keyword overlap."
        return f"Lexical overlap on: {', '.join(shared[:5])}."

    def _build_semantic_explanation(self, query: str, content: str) -> str:
        query_terms = set(tokenize(query))
        content_terms = set(tokenize(content))
        overlap_ratio = len(query_terms & content_terms) / max(len(query_terms), 1)
        if overlap_ratio >= 0.5:
            return "Dense retrieval aligned well with the query intent and preserved key terms."
        return "Dense retrieval surfaced this chunk through broader contextual similarity."

    def _merge_chunks(self, *retriever_sets: list[dict]) -> list[dict]:
        merged: dict[str, dict] = {}
        for retriever_set in retriever_sets:
            for item in retriever_set:
                chunk_id = item["chunk"].chunk_id
                current = merged.get(chunk_id)
                if current is None:
                    merged[chunk_id] = {
                        "chunk": item["chunk"],
                        "bm25_score": item["score"] if item["retriever"] == "bm25" else 0.0,
                        "vector_score": item["score"] if item["retriever"] == "vector" else 0.0,
                    }
                else:
                    score_key = "bm25_score" if item["retriever"] == "bm25" else "vector_score"
                    current[score_key] = max(current[score_key], item["score"])

        merged_list = list(merged.values())
        for item in merged_list:
            item["combined_score"] = round(item["bm25_score"] * 0.5 + item["vector_score"] * 0.5, 3)

        return sorted(merged_list, key=lambda entry: entry["combined_score"], reverse=True)

    def _generate_grounded_answer(self, query: str, merged_chunks: list[dict]) -> tuple[str, list[AnswerAttribution]]:
        query_tokens = set(tokenize(query))
        candidate_sentences: list[dict] = []

        for item in merged_chunks[:6]:
            chunk = item["chunk"]
            for sentence in SENTENCE_SPLIT_PATTERN.split(chunk.document.page_content):
                sentence = sentence.strip()
                if len(sentence) < 40:
                    continue
                sentence_tokens = set(tokenize(sentence))
                overlap = len(query_tokens & sentence_tokens) / max(len(query_tokens), 1)
                sentence_score = overlap * 0.65 + item["combined_score"] * 0.35
                candidate_sentences.append(
                    {
                        "sentence": sentence,
                        "chunk_id": chunk.chunk_id,
                        "score": sentence_score,
                    }
                )

        unique_sentences: list[dict] = []
        seen = set()
        for candidate in sorted(candidate_sentences, key=lambda item: item["score"], reverse=True):
            fingerprint = candidate["sentence"].lower()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique_sentences.append(candidate)
            if len(unique_sentences) == 3:
                break

        if not unique_sentences:
            fallback = "The retrieved evidence is too weak to synthesize a grounded answer confidently."
            return fallback, [
                AnswerAttribution(
                    sentence=fallback,
                    source_chunk_ids=[],
                    support_score=0.0,
                    status="needs_review",
                )
            ]

        answer_sentences = [item["sentence"] for item in unique_sentences]
        answer = " ".join(answer_sentences)
        attributions = [
            self._attribute_sentence(sentence, merged_chunks)
            for sentence in answer_sentences
        ]
        return answer, attributions

    def _attribute_sentence(self, sentence: str, merged_chunks: list[dict]) -> AnswerAttribution:
        sentence_tokens = set(tokenize(sentence))
        matches: list[tuple[str, float]] = []

        for item in merged_chunks[:8]:
            chunk_tokens = set(item["chunk"].tokens)
            overlap = len(sentence_tokens & chunk_tokens) / max(len(sentence_tokens), 1)
            support_score = clamp(overlap * 0.7 + item["combined_score"] * 0.3)
            if support_score >= 0.24:
                matches.append((item["chunk"].chunk_id, round(support_score, 3)))

        matches.sort(key=lambda pair: pair[1], reverse=True)
        source_chunk_ids = [chunk_id for chunk_id, _ in matches[:2]]
        best_score = matches[0][1] if matches else 0.0

        return AnswerAttribution(
            sentence=sentence,
            source_chunk_ids=source_chunk_ids,
            support_score=best_score,
            status="supported" if best_score >= 0.35 else "needs_review",
        )

    def _detect_hallucinations(self, attributions: list[AnswerAttribution]) -> tuple[float, list[str]]:
        if not attributions:
            return 1.0, ["No attributable answer sentences were generated."]

        unsupported = [item for item in attributions if item.status == "needs_review"]
        support_average = sum(item.support_score for item in attributions) / len(attributions)
        hallucination_score = round(clamp(1 - support_average), 3)
        flags = [
            f"Sentence may be weakly grounded: {item.sentence}"
            for item in unsupported
        ]
        return hallucination_score, flags
