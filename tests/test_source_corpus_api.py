from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import (
    app,
    get_chat_service,
    get_knowledge_base_service,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.controlled_hybrid_retriever import (
    ControlledRetrievalOutput,
    ControlledRetrievalTrace,
    SubqueryRetrievalTrace,
)
from app.services.source_corpus_retriever import (
    SourceCorpusIndexValidationError,
)


client = TestClient(app)


@pytest.fixture
def source_corpus_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    monkeypatch.setenv("RAG_KNOWLEDGE_MODE", "source_corpus")
    get_knowledge_base_service.cache_clear()
    get_chat_service.cache_clear()
    try:
        yield
    finally:
        get_knowledge_base_service.cache_clear()
        get_chat_service.cache_clear()


def test_source_mode_lists_32_documents(source_corpus_mode: None) -> None:
    response = client.get("/documents")

    assert response.status_code == 200
    documents = response.json()
    assert len(documents) == 32
    assert documents[0]["document_id"] == "SYSU-001"
    assert documents[-1]["document_id"] == "SYSU-032"
    assert set(documents[0]) == {
        "document_id",
        "source_filename",
        "stored_filename",
        "content_hash",
        "size_bytes",
    }


def test_source_mode_exposes_provenance_metadata(
    source_corpus_mode: None,
) -> None:
    response = client.get("/documents/metadata")

    assert response.status_code == 200
    metadata = response.json()
    assert len(metadata) == 32
    by_id = {item["document_id"]: item for item in metadata}
    assert by_id["SYSU-002"]["status"] == "historical"
    assert by_id["SYSU-006"]["status"] == "validity_unknown"
    assert by_id["SYSU-006"]["source_title"] == "住宿费标准表"
    assert by_id["SYSU-006"]["effective_date"] is None
    assert by_id["SYSU-006"]["metadata_source"] == "corpus_manifest"
    assert by_id["SYSU-006"]["source_url"].startswith(
        "https://iaccounting.sysu.edu.cn/"
    )
    assert by_id["SYSU-006"]["snapshot_at_utc"].endswith("Z")


@pytest.mark.parametrize(
    ("method", "path", "expected_detail"),
    [
        ("post", "/documents/reindex", "来源语料模式尚未接入正式索引"),
        ("delete", "/documents/SYSU-006", "来源语料模式不允许删除文档"),
    ],
)
def test_source_mode_rejects_mutations(
    source_corpus_mode: None,
    method: str,
    path: str,
    expected_detail: str,
) -> None:
    response = client.request(method, path)

    assert response.status_code == 405
    assert response.json() == {"detail": expected_detail}


class FakeSourceRetriever:
    def __init__(self) -> None:
        self.allowed_document_ids: set[str] | None = None

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput:
        self.allowed_document_ids = allowed_document_ids
        chunk = ChunkRecord(
            chunk_id="travel-policy-corpus:SYSU-006:B001",
            document_id="SYSU-006",
            source_filename="SYSU-006.html",
            page_number=None,
            title="住宿费标准表",
            text="武汉市其他人员住宿费限额为350元。",
            chunk_index=0,
            token_count=18,
            corpus_version="travel-policy-corpus",
            source_block_ids=["B001"],
            heading_path=["住宿费标准表"],
            chunk_strategy="structure_first_v1",
        )
        result = SearchResult(rank=1, score=0.91, chunk=chunk)
        subquery = SubqueryRetrievalTrace(
            parent_question=question,
            query=question.rstrip("？"),
            dense_chunk_ids=(chunk.chunk_id,),
            bm25_chunk_ids=(chunk.chunk_id,),
            fused_chunk_ids=(chunk.chunk_id,),
        )
        return ControlledRetrievalOutput(
            results=(result,),
            trace=ControlledRetrievalTrace(
                parent_question=question,
                allowed_document_ids=(
                    tuple(sorted(allowed_document_ids))
                    if allowed_document_ids is not None
                    else None
                ),
                subqueries=(subquery,),
                anchor_chunk_ids=(chunk.chunk_id,),
                table_companion_chunk_ids=(),
                enumerated_companion_chunk_ids=(),
                context_pack_chunk_ids=(chunk.chunk_id,),
            ),
        )


def test_source_mode_chat_returns_traceable_evidence_only(
    source_corpus_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = FakeSourceRetriever()
    monkeypatch.setattr(
        "app.main.get_embedding_model",
        lambda: object(),
    )
    monkeypatch.setattr(
        "app.main.SourceCorpusRetriever.load",
        lambda **kwargs: retriever,
    )
    get_chat_service.cache_clear()

    response = client.post(
        "/chat",
        json={
            "session_id": "source-corpus-check",
            "question": "武汉住宿标准是多少？",
            "allowed_document_ids": ["SYSU-006"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "evidence_retrieved"
    assert body["generation_performed"] is False
    assert body["retrieval_mode"] == "controlled_hybrid"
    assert body["question"] == "武汉住宿标准是多少？"
    assert body["trace"]["allowed_document_ids"] == ["SYSU-006"]
    assert retriever.allowed_document_ids == {"SYSU-006"}
    assert len(body["evidence"]) == 1
    evidence = body["evidence"][0]
    assert evidence["document_id"] == "SYSU-006"
    assert evidence["source_block_ids"] == ["B001"]
    assert evidence["source_title"] == "住宿费标准表"
    assert evidence["source_url"].startswith("https://")
    assert evidence["policy_status"] == "validity_unknown"


def test_source_mode_chat_fails_closed_when_source_index_is_invalid(
    source_corpus_mode: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.main.get_embedding_model",
        lambda: object(),
    )

    def fail_load(**kwargs):
        raise SourceCorpusIndexValidationError("测试索引无效")

    monkeypatch.setattr(
        "app.main.SourceCorpusRetriever.load",
        fail_load,
    )
    get_chat_service.cache_clear()

    response = client.post(
        "/chat",
        json={
            "session_id": "source-corpus-invalid-index",
            "question": "武汉住宿标准是多少？",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "来源语料检索服务暂时不可用"
    }
