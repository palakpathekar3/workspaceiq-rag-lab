from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.query_normalizer import normalize_query
from src.document_loader import load_documents
from src.retriever_v2 import ImprovedRetriever
from src.rag_pipeline_v2 import ImprovedRAGPipeline
from src.rag_pipeline import ABSTAIN_MESSAGE


@pytest.mark.parametrize(
    "query, expected",
    [
        ("guest badge", "visitor pass"),
        ("induction", "onboarding"),
        ("new staff", "new employees"),
        ("entry badge", "access card"),
        ("lifts", "elevators"),
        ("surveillance footage", "CCTV recordings")
    ]
)
def test_normalization(query, expected):
    assert expected in normalize_query(query)


def test_word_boundary():
    assert normalize_query("guesthouse") == "guesthouse"


@pytest.fixture(scope="module")
def retriever():
    return ImprovedRetriever(load_documents())


@pytest.mark.parametrize(
    "question, expected_id",
    [
        ("What is the lifetime of a guest badge?", "DOC002"),
        ("Which space can seat a group of twelve?", "DOC008"),
        ("What courses must a new hire finish?", "DOC014"),
        ("Can I lend an entry badge to a colleague?", "DOC016")
    ]
)
def test_improved_retrieval(retriever, question, expected_id):

    results = retriever.search(question, top_k=5)

    assert expected_id in [
        result.document.doc_id
        for result in results
    ]


@pytest.fixture
def client():
    return Mock()


@pytest.fixture
def pipeline(client, retriever):
    return ImprovedRAGPipeline(
        client=client,
        retriever=retriever
    )


def response(text):
    return SimpleNamespace(
        message=SimpleNamespace(content=text)
    )


def test_valid_format(pipeline):

    assert pipeline.validate_format(
        "8 hours [DOC002].",
        ["DOC002"]
    )


def test_missing_citation(pipeline):

    assert not pipeline.validate_format(
        "8 hours",
        ["DOC002"]
    )


def test_invalid_citation(pipeline):

    assert not pipeline.validate_format(
        "8 hours [DOC999].",
        ["DOC002"]
    )


def test_citation_only(pipeline):

    assert not pipeline.validate_format(
        "[DOC002]",
        ["DOC002"]
    )


def test_abstention_format(pipeline):

    assert pipeline.validate_format(
        ABSTAIN_MESSAGE,
        ["DOC002"]
    )


def test_retry(pipeline, client):

    client.chat.side_effect = [
        response("8 hours"),
        response("8 hours [DOC002].")
    ]

    result = pipeline.answer(
        "How long are visitor passes valid?"
    )

    assert client.chat.call_count == 2
    assert result.citation_valid is True


def test_no_retry_for_valid_answer(pipeline, client):

    client.chat.return_value = response(
        "8 hours [DOC002]."
    )

    pipeline.answer(
        "How long are visitor passes valid?"
    )

    client.chat.assert_called_once()


def test_unknown_query(pipeline, client):

    result = pipeline.answer("zzzzunknownxyz")

    assert result.abstained is True
    client.chat.assert_not_called()
