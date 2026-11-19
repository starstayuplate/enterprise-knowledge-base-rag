"""Optional locator-only retrieval wrapper that restores an item's parent article."""

from __future__ import annotations

from typing import Protocol

from app.generation.article_locator_relation_candidate import (
    ARTICLE_LINE_PATTERN,
    ITEM_LINE_PATTERN,
    has_unresolved_relative_version,
    is_single_locator_question,
    policy_title_is_explicitly_named,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


ARTICLE_RELATION_RETRIEVAL_VERSION = "article-relation-retrieval-v4-candidate-03"


class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]: ...


def _body(chunk: ChunkRecord) -> str:
    return chunk.text.split("\n", maxsplit=1)[-1].strip()


def explicitly_named_document_ids(
    question: str,
    all_chunks: list[ChunkRecord],
) -> set[str]:
    """Return documents whose sufficiently specific title is named in the query."""
    titles: dict[str, str] = {}
    for chunk in all_chunks:
        titles.setdefault(chunk.document_id, chunk.title)
    return {
        document_id
        for document_id, title in titles.items()
        if policy_title_is_explicitly_named(question, title)
    }


def _nearest_parent(
    *,
    item: ChunkRecord,
    document_chunks: list[ChunkRecord],
    max_parent_lookback: int,
) -> ChunkRecord | None:
    position_by_id = {
        chunk.chunk_id: position
        for position, chunk in enumerate(document_chunks)
    }
    position = position_by_id[item.chunk_id]
    lower_bound = max(-1, position - max_parent_lookback - 1)
    for candidate_position in range(position - 1, lower_bound, -1):
        candidate = document_chunks[candidate_position]
        if ARTICLE_LINE_PATTERN.match(_body(candidate)):
            return candidate
    return None


def add_article_parents_to_locator_packs(
    *,
    question: str,
    results: list[SearchResult],
    all_chunks: list[ChunkRecord],
    max_parent_lookback: int = 24,
) -> list[SearchResult]:
    """Prepend the nearest article block to retrieved item packs when absent."""
    if max_parent_lookback <= 0:
        raise ValueError("条号父级回看范围必须大于0")
    if not is_single_locator_question(question):
        return list(results)

    chunks_by_document: dict[str, list[ChunkRecord]] = {}
    primary_blocks: dict[tuple[str, str], list[ChunkRecord]] = {}
    for chunk in all_chunks:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
        if chunk.source_block_ids:
            primary_blocks.setdefault(
                (chunk.document_id, chunk.source_block_ids[0]), []
            ).append(chunk)
    for chunks in chunks_by_document.values():
        chunks.sort(key=lambda chunk: chunk.chunk_index)

    completed: list[SearchResult] = []
    for result in results:
        document_chunks = chunks_by_document.get(result.chunk.document_id, [])
        selected: dict[str, ChunkRecord] = {}
        for block_id in result.chunk.source_block_ids:
            for chunk in primary_blocks.get(
                (result.chunk.document_id, block_id), []
            ):
                selected[chunk.chunk_id] = chunk

        parents: dict[str, ChunkRecord] = {}
        for chunk in list(selected.values()):
            if not ITEM_LINE_PATTERN.match(_body(chunk)):
                continue
            parent = _nearest_parent(
                item=chunk,
                document_chunks=document_chunks,
                max_parent_lookback=max_parent_lookback,
            )
            if parent is not None:
                parents[parent.chunk_id] = parent
        missing_parents = {
            chunk_id: chunk
            for chunk_id, chunk in parents.items()
            if chunk_id not in selected
        }
        if not missing_parents:
            completed.append(result)
            continue

        selected.update(missing_parents)
        ordered = sorted(selected.values(), key=lambda chunk: chunk.chunk_index)
        block_ids: list[str] = []
        seen_block_ids: set[str] = set()
        for chunk in ordered:
            for block_id in chunk.source_block_ids:
                if block_id not in seen_block_ids:
                    seen_block_ids.add(block_id)
                    block_ids.append(block_id)
        page_numbers = {chunk.page_number for chunk in ordered}
        first = ordered[0]
        pack = ChunkRecord(
            chunk_id=f"{result.chunk.chunk_id}-article-parent",
            document_id=result.chunk.document_id,
            source_filename=result.chunk.source_filename,
            page_number=(
                next(iter(page_numbers)) if len(page_numbers) == 1 else None
            ),
            title=result.chunk.title,
            text="\n\n".join(chunk.text for chunk in ordered),
            chunk_index=first.chunk_index,
            token_count=sum(chunk.token_count for chunk in ordered),
            corpus_version=result.chunk.corpus_version,
            source_block_ids=block_ids,
            heading_path=result.chunk.heading_path,
            chunk_strategy="article_relation_complete_v1",
        )
        completed.append(result.model_copy(update={"chunk": pack}))

    return [
        result.model_copy(update={"rank": rank})
        for rank, result in enumerate(completed, start=1)
    ]


class ArticleRelationRetriever:
    """Apply exact named-title scope and parent completion only to locator queries."""

    def __init__(
        self,
        *,
        base_retriever: Retriever,
        all_chunks: list[ChunkRecord],
        max_parent_lookback: int = 24,
    ) -> None:
        self._base_retriever = base_retriever
        self._all_chunks = list(all_chunks)
        self._max_parent_lookback = max_parent_lookback

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        if (
            is_single_locator_question(question)
            and has_unresolved_relative_version(question)
        ):
            return []
        scoped_ids = allowed_document_ids
        if is_single_locator_question(question):
            named_ids = explicitly_named_document_ids(question, self._all_chunks)
            if named_ids:
                scoped_ids = (
                    named_ids
                    if allowed_document_ids is None
                    else named_ids & allowed_document_ids
                )
        results = self._base_retriever.retrieve(
            question=question,
            allowed_document_ids=scoped_ids,
        )
        return add_article_parents_to_locator_packs(
            question=question,
            results=results,
            all_chunks=[
                chunk
                for chunk in self._all_chunks
                if scoped_ids is None or chunk.document_id in scoped_ids
            ],
            max_parent_lookback=self._max_parent_lookback,
        )
