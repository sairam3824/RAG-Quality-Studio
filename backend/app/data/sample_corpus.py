from __future__ import annotations

from langchain_core.documents import Document


def build_sample_corpus() -> list[Document]:
    raw_documents = [
        {
            "document_id": "rag-observability",
            "title": "RAG Observability Playbook",
            "source": "internal://playbooks/rag-observability",
            "content": (
                "RAG observability is the practice of tracing how a retrieval augmented generation system moves from a user query to a final answer. "
                "A useful debugging workflow captures the rewritten query, the candidate chunks, the retriever scores, the final context window, and the answer sentences that relied on each source. "
                "When teams only log the final answer, they miss the place where quality actually broke. Sometimes the wrong document was retrieved. In other cases, the right document was retrieved but the answer ignored it.\n\n"
                "Effective observability also records latency per stage. Retrieval can be fast while reranking or answer synthesis drifts. This matters because slow systems often silently lower quality by shrinking the retrieved set or skipping grounded checks. "
                "Teams should inspect query level metrics, compare runs over time, and review the exact chunks that influenced each sentence in the answer.\n\n"
                "A practical dashboard highlights answer attribution. Each answer sentence should be traceable to one or more chunks so an operator can verify support. "
                "If a sentence cannot be mapped back to evidence, that sentence should be flagged for review as a likely hallucination or unsupported leap."
            ),
        },
        {
            "document_id": "retriever-comparison",
            "title": "Retriever Comparison Notes",
            "source": "internal://research/retriever-comparison",
            "content": (
                "BM25 and dense vector retrieval fail in different ways. BM25 is strong when the query shares exact terms with the source text, especially for error codes, product names, and rare identifiers. "
                "Dense retrieval is more resilient when the query uses paraphrases, synonyms, or natural language descriptions that do not appear verbatim in the corpus.\n\n"
                "A mature RAG stack compares retrievers side by side rather than assuming one is always superior. Observability tooling should display both result sets with scores, overlaps, and unique wins. "
                "If BM25 returns precise operational procedures while vector search returns thematic but vague chunks, the product team can tune query routing or blend the retrievers.\n\n"
                "Hybrid analysis is most useful when it includes explanations. Show whether a chunk ranked well because of lexical overlap, semantic similarity, or both. "
                "This lets engineers understand not just what the system chose, but why it chose it."
            ),
        },
        {
            "document_id": "hallucination-guardrails",
            "title": "Hallucination Guardrails",
            "source": "internal://guides/hallucination-guardrails",
            "content": (
                "Hallucination detection in RAG systems should focus on support, not style. A polished sentence can still be unsupported. "
                "One reliable heuristic is sentence level grounding: split the generated answer into sentences, then measure whether each sentence has strong lexical or semantic overlap with any retrieved chunk.\n\n"
                "Unsupported sentences often introduce specific numbers, deadlines, causal claims, or policy language that does not exist in the evidence. "
                "A debugging platform should mark those sentences and surface the best matching chunk so reviewers can decide whether the answer is safe to ship.\n\n"
                "Groundedness scores work best as directional signals. They help triage risky outputs, but they do not replace human review for sensitive domains such as legal, medical, or financial systems."
            ),
        },
        {
            "document_id": "chunking-strategy",
            "title": "Chunking Strategy for Debuggability",
            "source": "internal://playbooks/chunking-strategy",
            "content": (
                "Chunking controls both retrieval quality and explainability. Oversized chunks blur together multiple ideas and make attribution hard because one chunk appears to support everything. "
                "Tiny chunks can improve precision but may split evidence across boundaries and make answers look under supported.\n\n"
                "Teams usually start with chunks between four hundred and seven hundred characters and keep a modest overlap. "
                "The overlap helps preserve context around headings, lists, and sentence transitions without flooding the vector store with near duplicates.\n\n"
                "The right chunking strategy depends on document structure. Procedural manuals benefit from section aware chunking, while narrative reports often work with recursive text splitting."
            ),
        },
        {
            "document_id": "experiment-tracking",
            "title": "Experiment Tracking for RAG",
            "source": "internal://ops/experiment-tracking",
            "content": (
                "Experiment tracking turns ad hoc debugging into a repeatable process. Each query run should store the query text, the retrieval settings, the returned chunks, the answer, the groundedness signals, and the response latency. "
                "Once these artifacts are saved, teams can compare versions of chunking, embeddings, prompts, or retrievers across the same benchmark queries.\n\n"
                "Good experiment records also support trend analysis. If hallucination rates fall after a retriever change but latency doubles, the team can make a deliberate tradeoff instead of guessing. "
                "A lightweight tracker in SQLite is often enough for local developer workflows before moving to a dedicated observability platform."
            ),
        },
        {
            "document_id": "source-attribution",
            "title": "Answer to Source Attribution",
            "source": "internal://patterns/source-attribution",
            "content": (
                "Answer to source mapping is easiest when attribution is computed after retrieval and before presentation. Start with the answer split into sentences. "
                "For each sentence, score every retrieved chunk for lexical overlap, shared noun phrases, and supporting terminology. The top scoring chunks become the evidence set for that sentence.\n\n"
                "Interfaces should make attribution visually obvious. Reviewers should be able to read a sentence and immediately see which chunk justified it. "
                "This reduces trust gaps because the evidence trail is visible rather than hidden in raw logs.\n\n"
                "When multiple chunks support a sentence, the system can show a primary source and secondary corroborating sources. "
                "When no chunk clears the support threshold, the sentence should be labeled as low confidence."
            ),
        },
    ]

    return [
        Document(
            page_content=item["content"],
            metadata={
                "document_id": item["document_id"],
                "title": item["title"],
                "source": item["source"],
            },
        )
        for item in raw_documents
    ]

