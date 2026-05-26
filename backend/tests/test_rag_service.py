from app.config import settings
from app.services.rag_service import RagDebugService


def test_rag_debug_service_returns_both_retrievers() -> None:
    service = RagDebugService(settings)
    result = service.run_query("How do you detect hallucinations in a RAG system?", top_k=6)

    assert result["answer"]
    assert len(result["retrievers"]) == 2
    assert result["retrievers"][0].chunks
    assert result["retrievers"][1].chunks
    assert "hallucination_score" in result

