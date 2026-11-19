from rank_bm25 import BM25Okapi

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.chinese_tokenizer import (
    tokenize_chinese,
)


class BM25Retriever:
    def __init__(
        self,
        chunks: list[ChunkRecord],
        top_k: int,
    ) -> None:
        if not chunks:
            raise ValueError("chunks不能为空")
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("chunk_id不能重复")

        self._chunks = list(chunks)
        self._top_k = top_k
        tokenized_chunks = [
            tokenize_chinese(chunk.text)
            for chunk in self._chunks
        ]

        if any(not tokens for tokens in tokenized_chunks):
            raise ValueError("切片分词结果不能为空")

        self._index = BM25Okapi(tokenized_chunks)

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        if allowed_document_ids is not None and not allowed_document_ids:
            return []
        query_tokens = tokenize_chinese(question)

        if not query_tokens:
            raise ValueError("问题分词结果不能为空")

        scores = self._index.get_scores(query_tokens)
        positions = sorted(
            range(len(self._chunks)),
            key=lambda position: (
                -float(scores[position]),
                position,
            ),
        )
        if allowed_document_ids is not None:
            positions = [
                position
                for position in positions
                if self._chunks[position].document_id
                in allowed_document_ids
            ]
        effective_k = min(
            self._top_k,
            len(self._chunks),
        )

        results = []
        for rank, position in enumerate(
            positions[:effective_k],
            start=1,
        ):
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(scores[position]),
                    chunk=self._chunks[position],
                )
            )

        return results
