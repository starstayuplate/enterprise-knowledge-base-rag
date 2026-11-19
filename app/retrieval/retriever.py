import faiss

from app.embeddings.bge_embedder import encode_query
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.stores.vector_store import search_index


class FaissRetriever:
    def __init__(
        self,
        model,
        index: faiss.IndexFlatIP,
        chunks: list[ChunkRecord],
        top_k: int,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        self._model = model
        self._index = index
        self._chunks = chunks
        self._top_k = top_k

    def retrieve(self, question: str, allowed_document_ids: set[str] | None = None) -> list[SearchResult]:
        if allowed_document_ids is not None and not allowed_document_ids:
            return []

        if allowed_document_ids is not None and not self._chunks:
            return []

        search_top_k = self._top_k
        if allowed_document_ids is not None:
            search_top_k = len(self._chunks)

        query_vector = encode_query(query=question, model=self._model)
        search_results = search_index(
            index=self._index,
            query_vectors=query_vector,
            chunks=self._chunks,
            top_k=search_top_k,
        )

        if allowed_document_ids is None:
            return search_results

        allowed_results = []
        for result in search_results:
            document_id = result.chunk.document_id
            if document_id in allowed_document_ids:
                allowed_results.append(result)

        allowed_results = allowed_results[:self._top_k]

        reranked_results = []
        for new_rank, result in enumerate(
            allowed_results,
            start=1,
        ):
            reranked_result = result.model_copy(
                update={"rank": new_rank}
            )
            reranked_results.append(reranked_result)

        return reranked_results
