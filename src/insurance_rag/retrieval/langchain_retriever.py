"""LangChain retriever over the existing checked cosine/BM25/RRF index."""
from typing import Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict
from insurance_rag.retrieval.filters import validate_filters

class ScopedHybridRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    index: Any
    client: Any
    trusted_filters: dict[str, str]
    mode: str = "hybrid"
    k: int = 5
    candidate_k: int = 30

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        validate_filters(self.trusted_filters)
        if not all(self.trusted_filters.get(k) for k in ("document_id", "document_version")):
            raise ValueError("Trusted document/version scope is required")
        identity = getattr(self.index, "embedding_identity", None)
        if identity and (
            self.client.embedding_model != identity["embedding_model"]
            or self.client.base != identity["endpoint"]
        ):
            raise ValueError("Query embedding identity differs from the index")
        vector = self.client.embed([query], "query")[0]
        hits = self.index.search(
            query, vector, dict(self.trusted_filters),
            k=self.k, candidate_k=self.candidate_k, mode=self.mode,
        )
        return [
            Document(
                page_content=hit["record"]["contextualized_text"],
                metadata={
                    "chunk_id": hit["chunk_id"], "record": hit["record"],
                    "score": hit["score"], "vector_score": hit["vector_score"],
                    "bm25_score": hit["bm25_score"],
                },
            )
            for hit in hits
        ]
