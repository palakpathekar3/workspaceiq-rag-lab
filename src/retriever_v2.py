from src.config import TOP_K
from src.retriever import HybridRetriever
from src.query_normalizer import normalize_query


class ImprovedRetriever(HybridRetriever):

    def search(
        self,
        query: str,
        top_k: int = TOP_K,
        method: str = "hybrid"
    ):

        normalized = normalize_query(query)

        return super().search(
            query=normalized,
            top_k=top_k,
            method=method
        )
