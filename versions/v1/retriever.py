import re
from dataclasses import dataclass

import numpy as np

from rank_bm25 import BM25Okapi

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from src.config import (
    TOP_K,
    TFIDF_WEIGHT,
    BM25_WEIGHT
)

from src.document_loader import Document


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def normalize(scores):
    scores = np.asarray(
        scores, dtype=float
    )

    minimum = scores.min()
    maximum = scores.max()

    if maximum == minimum:
        return np.zeros_like(scores)

    return (
        (scores - minimum)
        / (maximum - minimum)
    )


@dataclass
class SearchResult:
    document: Document
    score: float
    rank: int


class HybridRetriever:

    def __init__(
        self,
        documents: list[Document]
    ):

        if not documents:
            raise ValueError(
                "Documents cannot be empty."
            )

        self.documents = documents

        self.corpus = [
            f"{doc.title} {doc.content}"
            for doc in documents
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.tfidf_matrix = (
            self.vectorizer.fit_transform(
                self.corpus
            )
        )

        self.bm25 = BM25Okapi([
            tokenize(text)
            for text in self.corpus
        ])

    def tfidf_scores(self, query: str):

        query_vector = (
            self.vectorizer.transform(
                [query]
            )
        )

        return cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

    def bm25_scores(self, query: str):

        return self.bm25.get_scores(
            tokenize(query)
        )

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        method: str = "hybrid"
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be positive."
            )

        if method == "tfidf":

            scores = self.tfidf_scores(query)

        elif method == "bm25":

            scores = self.bm25_scores(query)

        elif method == "hybrid":

            tfidf = normalize(
                self.tfidf_scores(query)
            )

            bm25 = normalize(
                self.bm25_scores(query)
            )

            scores = (
                TFIDF_WEIGHT * tfidf
                + BM25_WEIGHT * bm25
            )

        else:
            raise ValueError(
                f"Unknown method: {method}"
            )

        indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        for index in indices:

            if scores[index] <= 0:
                continue

            results.append(
                SearchResult(
                    document=self.documents[index],
                    score=float(scores[index]),
                    rank=len(results) + 1
                )
            )

            if len(results) >= top_k:
                break

        return results
