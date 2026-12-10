import pandas as pd

from src.config import RESULTS_DIR
from src.document_loader import load_documents
from src.retriever import HybridRetriever
from src.retriever_v2 import ImprovedRetriever

from evaluation.evaluate import (
    load_questions,
    hit_at_k,
    reciprocal_rank,
    evidence_recall
)


documents = load_documents()

questions = [
    q for q in load_questions()
    if q["answerable"]
]

retrievers = {
    "V1": HybridRetriever(documents),
    "V2": ImprovedRetriever(documents)
}

rows = []

for version, retriever in retrievers.items():

    for item in questions:

        results = retriever.search(
            item["question"],
            top_k=5,
            method="hybrid"
        )

        retrieved = [
            r.document.doc_id
            for r in results
        ]

        expected = item["expected_docs"]

        rows.append({
            "version": version,
            "question_id": item["id"],
            "category": item["category"],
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
            "mrr_at_5": reciprocal_rank(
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

metrics = [
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "mrr_at_5",
    "evidence_recall",
    "all_evidence_found"
]

summary = (
    df.groupby("version")[metrics]
    .mean()
)

category = (
    df.groupby(["version", "category"])[metrics]
    .mean()
)

output = RESULTS_DIR / "comparison"
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "retrieval_details.csv",
    index=False
)

summary.to_csv(
    output / "retrieval_comparison.csv"
)

category.to_csv(
    output / "retrieval_by_category.csv"
)

print("\nV1 VS V2 RETRIEVAL COMPARISON\n")
print(summary.round(4).to_string())

print("\nCATEGORY-WISE PERFORMANCE\n")
print(category.round(4).to_string())

print("\nResults saved:", output)
