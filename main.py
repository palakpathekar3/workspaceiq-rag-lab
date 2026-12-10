import argparse
import json

from dataclasses import asdict

from src.document_loader import load_documents
from src.retriever import HybridRetriever
from src.rag_pipeline import RAGPipeline


def main():

    parser = argparse.ArgumentParser(
        description="WorkspaceIQ RAG Answer Quality Lab"
    )

    parser.add_argument("query")

    parser.add_argument(
        "--method",
        choices=["tfidf", "bm25", "hybrid"],
        default="hybrid"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--mode",
        choices=["search", "answer"],
        default="answer"
    )

    args = parser.parse_args()

    documents = load_documents()

    retriever = HybridRetriever(documents)

    print("=" * 60)
    print("WorkspaceIQ RAG Answer Quality Lab")
    print("=" * 60)

    if args.mode == "search":

        results = retriever.search(
            query=args.query,
            top_k=args.top_k,
            method=args.method
        )

        for result in results:

            print("-" * 60)
            print("Rank:", result.rank)
            print("Document:", result.document.doc_id)
            print("Title:", result.document.title)
            print("Score:", round(result.score, 4))
            print("Content:", result.document.content)

        if not results:
            print("No relevant documents found.")

    else:

        pipeline = RAGPipeline(
            retriever=retriever
        )

        response = pipeline.answer(
            question=args.query,
            top_k=args.top_k,
            method=args.method
        )

        print(
            json.dumps(
                asdict(response),
                indent=2,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
