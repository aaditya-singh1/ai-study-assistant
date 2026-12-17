import numpy as np
import pytest

from study_assistant.core import (
    Passage,
    PassageIndex,
    answer_question,
    chunk_pages,
    evaluate_retrieval,
    format_citation,
)


class FakeEncoder:
    """Small deterministic encoder for unit tests; no model download required."""

    def encode(self, sentences, **kwargs):
        vectors = []
        for sentence in sentences:
            lowered = sentence.casefold()
            vectors.append(
                [
                    float("neural" in lowered or "network" in lowered),
                    float("database" in lowered or "sql" in lowered),
                    1.0,
                ]
            )
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def test_chunk_pages_preserves_citations_and_overlap():
    page = Passage(text="one two three four five six seven eight", source="notes.pdf", page=3)

    chunks = chunk_pages([page], chunk_size=16, overlap=5)

    assert len(chunks) > 1
    assert all(chunk.source == "notes.pdf" and chunk.page == 3 for chunk in chunks)
    assert chunks[0].text[-5:] in chunks[1].text


def test_chunk_pages_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages([Passage("text", "notes.pdf", 1)], chunk_size=10, overlap=10)


def test_search_ranks_relevant_passage_first():
    passages = [
        Passage("SQL database normalization", "database.pdf", 5),
        Passage("Neural networks learn representations", "ml.pdf", 2),
    ]
    index = PassageIndex(passages, FakeEncoder())

    results = index.search("Explain neural network learning", top_k=1)

    assert results[0][0].source == "ml.pdf"
    assert results[0][1] > 0


def test_answer_without_api_key_returns_cited_extracts(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    passage = Passage("Gradient descent updates weights.", "week1.pdf", 4)

    answer, mode = answer_question("What is gradient descent?", [(passage, 0.8)])

    assert mode == "extractive"
    assert "week1.pdf, p. 4" in answer


def test_evaluation_reports_hit_rate_and_reciprocal_rank():
    index = PassageIndex(
        [
            Passage("SQL databases store structured records", "database.pdf", 1),
            Passage("Neural networks model patterns", "ml.pdf", 1),
        ],
        FakeEncoder(),
    )

    metrics = evaluate_retrieval(
        index,
        [
            ("How do neural networks model patterns?", "ml.pdf"),
            ("Explain SQL databases", "database.pdf"),
        ],
        top_k=2,
    )

    assert metrics["cases"] == 2
    assert metrics["hit_rate_at_k"] == 1
    assert 0 < metrics["mean_reciprocal_rank"] <= 1


def test_citation_uses_pdf_page():
    assert format_citation(Passage("Text", "lecture.pdf", 7)) == "lecture.pdf, p. 7"
