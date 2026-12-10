import json
import pandas as pd

from src.config import EVALUATION_DIR, RESULTS_DIR
from src.document_loader import load_documents
from src.retriever import HybridRetriever


METHODS = ["tfidf", "bm25", "hybrid"]


def load_questions():

    path = EVALUATION_DIR / "questions.json"

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def hit_at_k(retrieved, expected, k):

    return int(
        bool(set(retrieved[:k]) & set(expected))
    )


def reciprocal_rank(retrieved, expected):

    for rank, doc_id in enumerate(retrieved, 1):

        if doc_id in expected:
            return 1 / rank

    return 0.0


def evidence_recall(retrieved, expected):

    return (
        len(set(retrieved) & set(expected))
        / len(set(expected))
    )


def evaluate_retrieval():

    questions = load_questions()

    documents = load_documents()

    retriever = HybridRetriever(documents)

    rows = []

    for method in METHODS:

        for item in questions:

            if not item["answerable"]:
                continue

            results = retriever.search(
                item["question"],
                top_k=5,
                method=method
            )

            retrieved = [
                r.document.doc_id
                for r in results
            ]

            expected = item["expected_docs"]

            rows.append({
                "question_id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "method": method,
                "expected_docs": ",".join(expected),
                "retrieved_docs": ",".join(retrieved),
                "hit_at_1": hit_at_k(
                    retrieved, expected, 1
                ),
                "hit_at_3": hit_at_k(
                    retrieved, expected, 3
                ),
                "hit_at_5": hit_at_k(
                    retrieved, expected, 5
                ),
                "reciprocal_rank": reciprocal_rank(
                    retrieved, expected
                ),
                "evidence_recall": evidence_recall(
                    retrieved, expected
                ),
                "all_evidence_found": int(
                    set(expected).issubset(retrieved)
                )
            })

    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(
        RESULTS_DIR / "retrieval_details.csv",
        index=False
    )

    metrics = [
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "reciprocal_rank",
        "evidence_recall",
        "all_evidence_found"
    ]

    summary = (
        df.groupby("method")[metrics]
        .mean()
        .rename(columns={
            "reciprocal_rank": "mrr_at_5"
        })
    )

    summary.to_csv(
        RESULTS_DIR / "retrieval_summary.csv"
    )

    category_summary = (
        df.groupby(["method", "category"])[metrics]
        .mean()
    )

    category_summary.to_csv(
        RESULTS_DIR / "retrieval_by_category.csv"
    )

    print("=" * 70)
    print("WORKSPACEIQ RETRIEVAL BENCHMARK")
    print("=" * 70)

    print("Total questions:", len(questions))
    print("Answerable questions:", sum(
        q["answerable"] for q in questions
    ))
    print("Retrieval experiments:", len(df))

    print("\nSUMMARY:\n")
    print(summary.round(4).to_string())

    print("\nResults saved successfully.")


if __name__ == "__main__":
    evaluate_retrieval()
