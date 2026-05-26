export type RetrievedChunk = {
  chunk_id: string;
  retriever: string;
  title: string;
  source: string;
  preview: string;
  content: string;
  score: number;
  score_label: string;
  explanation: string;
};

export type RetrieverComparison = {
  name: string;
  latency_ms: number;
  aggregate_score: number;
  chunks: RetrievedChunk[];
};

export type AnswerAttribution = {
  sentence: string;
  source_chunk_ids: string[];
  support_score: number;
  status: "supported" | "needs_review";
};

export type QueryResponse = {
  query: string;
  answer: string;
  answer_attribution: AnswerAttribution[];
  retrievers: RetrieverComparison[];
  hallucination_score: number;
  hallucination_flags: string[];
  experiment_id: number;
  duration_ms: number;
  generated_at: string;
};

export type ExperimentSummary = {
  id: number;
  created_at: string;
  query: string;
  hallucination_score: number;
  duration_ms: number;
  answer_preview: string;
};

export type CorpusStats = {
  document_count: number;
  chunk_count: number;
  retrievers: string[];
};

