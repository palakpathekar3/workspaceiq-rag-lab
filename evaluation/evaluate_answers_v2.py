import json
import argparse

import pandas as pd

from src.config import RESULTS_DIR, OLLAMA_MODEL
from src.document_loader import load_documents
from src.rag_pipeline_v2 import ImprovedRAGPipeline
from evaluation.evaluate import load_questions


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["tfidf", "bm25", "hybrid"],
        default="hybrid"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=60
    )

    args = parser.parse_args()

    questions = load_questions()[:args.limit]

    pipeline = ImprovedRAGPipeline()

    documents = {
        d.doc_id: d.content
        for d in load_documents()
    }

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    output = RESULTS_DIR / (
        f"answer_details_v2_{args.method}_{args.limit}.csv"
    )

    rows = []

    for index, item in enumerate(questions, 1):

        print(
            f"[{index}/{len(questions)}] "
            f"{item['id']} - {item['question']}",
            flush=True
        )

        row = {
            "question_id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "expected_docs": ",".join(
                item["expected_docs"]
            ),
            "answerable": item["answerable"],
            "method": args.method,
            "model": OLLAMA_MODEL,
            "top_k": 5
        }

        try:

            result = pipeline.answer(
                item["question"],
                top_k=5,
                method=args.method
            )

            evidence = "\n\n".join(
                f"[{doc_id}] {documents[doc_id]}"
                for doc_id in result.retrieved_ids
            )

            row.update({
                "generated_answer": result.answer,
                "citations": ",".join(result.citations),
                "retrieved_docs": ",".join(
                    result.retrieved_ids
                ),
                "retrieved_evidence": evidence,
                "citation_valid": result.citation_valid,
                "abstained": result.abstained,
                "abstention_correct": (
                    result.abstained
                    == (not item["answerable"])
                ),
                "latency_seconds": result.latency_seconds,
                "error": ""
            })

            print("Answer:", result.answer)

        except Exception as exc:

            row["error"] = str(exc)

            print("ERROR:", exc)

        row["correctness_label"] = ""
        row["faithfulness_label"] = ""
        row["review_notes"] = ""

        rows.append(row)

        pd.DataFrame(rows).to_csv(
            output, index=False
        )

    df = pd.DataFrame(rows)

    successful = df[df["error"] == ""]

    print("\nCompleted:", len(df))
    print("Successful:", len(successful))
    print("Errors:", len(df) - len(successful))

    if not successful.empty:

        print(
            "Abstention decision accuracy:",
            successful["abstention_correct"].mean()
        )

        print(
            "Average latency:",
            successful["latency_seconds"].mean()
        )

    print("Results saved:", output)


if __name__ == "__main__":
    main()
