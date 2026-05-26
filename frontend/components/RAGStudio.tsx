"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

import type { CorpusStats, ExperimentSummary, QueryResponse, RetrievedChunk } from "../lib/types";


const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";
const chunkPalette = [
  "var(--tone-rose)",
  "var(--tone-gold)",
  "var(--tone-sky)",
  "var(--tone-mint)",
  "var(--tone-lilac)",
  "var(--tone-sand)",
];


function sentenceTone(chunkIds: string[]): string {
  if (chunkIds.length === 0) {
    return "rgba(255,255,255,0.08)";
  }
  let sum = 0;
  for (const id of chunkIds.join("")) {
    sum += id.charCodeAt(0);
  }
  return chunkPalette[sum % chunkPalette.length];
}


function formatMs(value: number): string {
  return `${Math.round(value)} ms`;
}


export function RAGStudio() {
  const [query, setQuery] = useState("How should a RAG platform compare BM25 and vector retrieval during debugging?");
  const [topK, setTopK] = useState(6);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [corpus, setCorpus] = useState<CorpusStats | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function bootstrap() {
      try {
        const [corpusResponse, experimentsResponse] = await Promise.all([
          fetch(`${API_BASE}/api/debug/corpus`),
          fetch(`${API_BASE}/api/debug/experiments`),
        ]);

        if (!corpusResponse.ok || !experimentsResponse.ok) {
          throw new Error("Backend did not respond correctly.");
        }

        const corpusJson = (await corpusResponse.json()) as CorpusStats;
        const experimentsJson = (await experimentsResponse.json()) as { experiments: ExperimentSummary[] };
        setCorpus(corpusJson);
        setExperiments(experimentsJson.experiments);
      } catch (bootstrapError) {
        setError(bootstrapError instanceof Error ? bootstrapError.message : "Unable to reach backend.");
      }
    }

    void bootstrap();
  }, []);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE}/api/debug/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: topK }),
      });

      if (!response.ok) {
        throw new Error("The query run failed.");
      }

      const payload = (await response.json()) as QueryResponse;
      setResult(payload);

      const experimentsResponse = await fetch(`${API_BASE}/api/debug/experiments`);
      if (experimentsResponse.ok) {
        const experimentsJson = (await experimentsResponse.json()) as { experiments: ExperimentSummary[] };
        setExperiments(experimentsJson.experiments);
      }
    } catch (submissionError) {
      setError(submissionError instanceof Error ? submissionError.message : "The query could not be processed.");
    } finally {
      setLoading(false);
    }
  }

  const highlightedChunks = useMemo(() => {
    if (!result) {
      return new Set<string>();
    }
    return new Set(result.answer_attribution.flatMap((item) => item.source_chunk_ids));
  }, [result]);

  return (
    <main className="shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />
      <div className="ambient ambient-three" />
      
      <header className="dashboard-header">
        <div className="header-main">
          <h1>RAG Quality Studio</h1>
          <div className="stats-ribbon">
            <span>{corpus ? `${corpus.document_count.toLocaleString()} docs` : "..."}</span>
            <span>{corpus ? `${corpus.chunk_count.toLocaleString()} chunks` : "..."}</span>
            <span>{result ? `Exp #${result.experiment_id}` : "Idle"}</span>
          </div>
        </div>
        <p className="subtle-copy">Grounded answer attribution and retrieval comparison workspace.</p>
      </header>

      <section className="query-surface">
        <form onSubmit={handleSubmit} className="query-form">
          <label className="field-label" htmlFor="query">
            Query
          </label>
          <textarea
            id="query"
            className="query-input"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            rows={4}
          />

          <div className="query-actions">
            <label className="field-inline" htmlFor="topk">
              Depth
              <input
                id="topk"
                type="range"
                min={3}
                max={10}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              />
              <span>{topK} chunks</span>
            </label>
            <button className="query-button" type="submit" disabled={loading}>
              {loading ? "Running analysis…" : "Run debug trace"}
            </button>
          </div>
        </form>

      </section>

      {error ? <p className="error-copy">{error}</p> : null}

      <section className="dashboard-grid">
        <article className="answer-pane">
          <div className="section-kicker">Highlighted answer attribution</div>
          <h2>Grounded answer</h2>
          <div className="answer-copy">
            {result ? (
              result.answer_attribution.map((item, idx) => (
                <span
                  key={idx}
                  className={`answer-sentence ${item.status}`}
                  style={{ background: sentenceTone(item.source_chunk_ids) }}
                  title={item.status === 'needs_review' ? 'Low support from retrieved chunks' : 'Strongly supported'}
                >
                  {item.sentence.trim()}{" "}
                </span>
              ))
            ) : (
              <p className="subtle-copy">
                Submit a query to generate a grounded response with sentence-level attribution and hallucination analysis.
              </p>
            )}
          </div>

          <div className="signal-strip">
            <div>
              <span className="metric-label">Hallucination risk</span>
              <strong>{result ? `${Math.round(result.hallucination_score * 100)}%` : "0%"}</strong>
            </div>
            <div>
              <span className="metric-label">Response time</span>
              <strong>{result ? formatMs(result.duration_ms) : "0 ms"}</strong>
            </div>
          </div>

          {result?.hallucination_flags.length ? (
            <div className="flag-list">
              {result.hallucination_flags.map((flag) => (
                <p key={flag}>{flag}</p>
              ))}
            </div>
          ) : (
            <p className="subtle-copy">Sentence support looks healthy for the current answer.</p>
          )}
        </article>

        <article className="tracker-pane">
          <div className="section-kicker">Experiment tracking</div>
          <h2>Recent runs</h2>
          <div className="experiment-stream">
            {experiments.length ? (
              experiments.map((experiment) => (
                <div key={experiment.id} className="experiment-entry">
                  <p>#{experiment.id} • {new Date(experiment.created_at).toLocaleString()}</p>
                  <h3>{experiment.query}</h3>
                  <span>{Math.round(experiment.hallucination_score * 100)}% risk</span>
                  <span>{formatMs(experiment.duration_ms)}</span>
                </div>
              ))
            ) : (
              <p className="subtle-copy">Runs will accumulate here once you start querying the platform.</p>
            )}
          </div>
        </article>
      </section>

      <section className="comparison-grid">
        {result ? (
          result.retrievers.map((retriever) => (
            <article key={retriever.name} className="retriever-pane">
              <div className="section-kicker">{retriever.name} retriever</div>
              <div className="retriever-meta">
                <h2>{retriever.name === "BM25" ? "Lexical signal" : "Vector signal"}</h2>
                <p>{formatMs(retriever.latency_ms)} • aggregate {Math.round(retriever.aggregate_score * 100)}%</p>
              </div>
              <div className="chunk-stream">
                {retriever.chunks.map((chunk) => (
                  <ChunkRow
                    key={chunk.chunk_id}
                    chunk={chunk}
                    highlighted={highlightedChunks.has(chunk.chunk_id)}
                  />
                ))}
              </div>
            </article>
          ))
        ) : (
          <article className="retriever-pane placeholder-pane">
            <div className="section-kicker">Retriever comparison</div>
            <h2>BM25 vs vector</h2>
            <p className="subtle-copy">
              Each panel will show scored chunks, explanations, and which evidence actually fed the answer.
            </p>
          </article>
        )}
      </section>
    </main>
  );
}


function ChunkRow({ chunk, highlighted }: { chunk: RetrievedChunk; highlighted: boolean }) {
  return (
    <div className={`chunk-row ${highlighted ? "active" : ""}`}>
      <div className="chunk-heading">
        <h3>{chunk.title}</h3>
        <span>{Math.round(chunk.score * 100)}%</span>
      </div>
      <p className="chunk-preview">{chunk.preview}</p>
      <p className="chunk-note">{chunk.explanation}</p>
      <div className="chunk-footer">
        <span>{chunk.chunk_id}</span>
        <span>{chunk.score_label}</span>
      </div>
    </div>
  );
}

