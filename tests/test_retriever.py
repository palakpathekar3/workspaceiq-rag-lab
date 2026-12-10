import pytest

from src.document_loader import load_documents
from src.retriever import HybridRetriever


@pytest.fixture(scope="module")
def documents():
    return load_documents()


@pytest.fixture(scope="module")
def retriever(documents):
    return HybridRetriever(documents)


def test_document_count(documents):
    assert len(documents) == 25


def test_unique_document_ids(documents):
    ids = [doc.doc_id for doc in documents]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "method",
    ["tfidf", "bm25", "hybrid"]
)
def test_retrieval_methods(retriever, method):

    results = retriever.search(
        "How long are visitor passes valid?",
        top_k=3,
        method=method
    )

    assert results[0].document.doc_id == "DOC002"


@pytest.mark.parametrize(
    "query, expected_id",
    [
        ("password security", "DOC017"),
        ("CCTV recording retention", "DOC020"),
        ("Room Gamma capacity", "DOC008"),
        ("emergency evacuation", "DOC024"),
        ("maintenance requests", "DOC022")
    ]
)
def test_relevant_document(
    retriever, query, expected_id
):
    results = retriever.search(query, top_k=3)

    ids = [
        result.document.doc_id
        for result in results
    ]

    assert expected_id in ids


def test_top_k(retriever):
    results = retriever.search(
        "meeting room", top_k=2
    )
    assert len(results) == 2


def test_rank_order(retriever):
    results = retriever.search(
        "employee access", top_k=5
    )

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.search("")


def test_invalid_method(retriever):
    with pytest.raises(ValueError):
        retriever.search(
            "password", method="invalid"
        )


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.search("password", top_k=0)


def test_unknown_query(retriever):
    results = retriever.search("zzzzunknownxyz")
    assert results == []
