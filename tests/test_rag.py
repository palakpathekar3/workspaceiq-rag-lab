from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.rag_pipeline import (
    RAGPipeline,
    ABSTAIN_MESSAGE
)


@pytest.fixture
def client():
    return Mock()


@pytest.fixture
def pipeline(client):
    return RAGPipeline(client=client)


def mock_answer(client, answer):
    client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(
            content=answer
        )
    )


def test_valid_answer(pipeline, client):

    mock_answer(
        client,
        "Visitor passes are valid for 8 hours [DOC002]."
    )

    result = pipeline.answer(
        "How long are visitor passes valid?"
    )

    assert result.citation_valid is True
    assert result.abstained is False
    assert "DOC002" in result.citations
    assert "8 hours" in result.answer


def test_missing_citation(pipeline, client):

    mock_answer(
        client,
        "Visitor passes are valid for 8 hours."
    )

    result = pipeline.answer(
        "How long are visitor passes valid?"
    )

    assert result.citation_valid is False


def test_invalid_citation(pipeline, client):

    mock_answer(
        client,
        "Visitor passes are valid for 8 hours [DOC999]."
    )

    result = pipeline.answer(
        "How long are visitor passes valid?"
    )

    assert result.citation_valid is False


def test_abstention(pipeline, client):

    mock_answer(client, ABSTAIN_MESSAGE)

    result = pipeline.answer(
        "What is the CEO's salary?"
    )

    assert result.abstained is True
    assert result.citations == []
    assert result.citation_valid is True


def test_no_retrieval_results(pipeline, client):

    result = pipeline.answer("zzzzunknownxyz")

    assert result.abstained is True
    assert result.retrieved_ids == []

    client.chat.assert_not_called()


def test_duplicate_citations(pipeline):

    answer = (
        "Valid for 8 hours [DOC002]. "
        "Return before leaving [DOC002]."
    )

    assert pipeline.extract_citations(answer) == [
        "DOC002"
    ]


def test_multiple_citations(pipeline):

    answer = (
        "Pass validity is 8 hours [DOC002]. "
        "Operating hours are 9 AM to 6 PM [DOC005]."
    )

    assert pipeline.extract_citations(answer) == [
        "DOC002",
        "DOC005"
    ]


def test_latency(pipeline, client):

    mock_answer(
        client,
        "12 characters [DOC017]."
    )

    result = pipeline.answer(
        "What is the minimum password length?"
    )

    assert result.latency_seconds >= 0


def test_empty_question(pipeline):

    with pytest.raises(ValueError):
        pipeline.answer("")


def test_model_called(pipeline, client):

    mock_answer(
        client,
        "30 days [DOC020]."
    )

    pipeline.answer(
        "How long are CCTV recordings retained?"
    )

    client.chat.assert_called_once()
