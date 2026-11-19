import json

import httpx
import pytest

from app.ui.api_client import (
    ApiContractError,
    RagApiClient,
)


def test_list_documents_uses_get_and_validates_response() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents"

        return httpx.Response(
            status_code=200,
            json=[
                {
                    "document_id": "doc-test",
                    "source_filename": "policy.md",
                    "stored_filename": "doc-test.md",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                }
            ],
        )

    transport = httpx.MockTransport(handler)
    client = RagApiClient(
        "http://testserver",
        transport=transport,
    )

    documents = client.list_documents()

    assert len(documents) == 1
    assert documents[0].source_filename == "policy.md"
    assert documents[0].size_bytes == 100


def test_list_documents_rejects_invalid_contract() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json=[
                {
                    "document_id": "doc-test",
                    "source_filename": "policy.md",
                    "stored_filename": "doc-test.md",
                    "content_hash": "a" * 64,
                    "size_bytes": 0,
                }
            ],
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(
        ApiContractError,
        match="文档列表响应不符合契约",
    ):
        client.list_documents()


def test_upload_document_uses_file_field() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/documents"
        assert "multipart/form-data" in request.headers[
            "content-type"
        ]
        assert b'name="file"' in request.content
        assert b'filename="policy.md"' in request.content
        assert b"hello" in request.content

        return httpx.Response(
            status_code=201,
            json={
                "document_id": "doc-upload",
                "source_filename": "policy.md",
                "stored_filename": "doc-upload.md",
                "content_hash": "b" * 64,
                "size_bytes": 5,
            },
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    document = client.upload_document(
        filename="policy.md",
        content=b"hello",
        content_type="text/markdown",
    )

    assert document.document_id == "doc-upload"
    assert document.size_bytes == 5


def test_delete_document_uses_delete_and_validates_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "DELETE"
        assert request.url.path == "/documents/doc-delete"
        return httpx.Response(
            status_code=200,
            json={
                "document_id": "doc-delete",
                "source_filename": "policy.md",
                "stored_filename": "doc-delete.md",
                "content_hash": "c" * 64,
                "size_bytes": 12,
            },
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    deleted = client.delete_document("doc-delete")
    assert deleted.document_id == "doc-delete"


def test_reindex_documents_returns_document_and_chunk_counts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/documents/reindex"
        return httpx.Response(
            status_code=200,
            json={"document_count": 7, "chunk_count": 21},
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    assert client.reindex_documents() == (7, 21)


def test_chat_sends_session_and_returns_generation() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/chat"

        payload = json.loads(request.content)
        assert payload == {
            "session_id": "web-test",
            "question": "年假有几天？",
        }

        return httpx.Response(
            status_code=200,
            json={
                "status": "answered",
                "answer": "员工每年享受5天年假。[证据 1]",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "source_filename": "policy.md",
                        "page_number": None,
                        "chunk_id": "doc-test-chunk-000",
                        "snippet": "员工每年享受5天年假。",
                    }
                ],
                "detail": None,
            },
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    result = client.chat(
        session_id="web-test",
        question="年假有几天？",
    )

    assert result.status == "answered"
    assert result.citations[0].snippet == (
        "员工每年享受5天年假。"
    )


def test_chat_accepts_source_retrieval_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/chat"
        return httpx.Response(
            status_code=200,
            json={
                "status": "evidence_retrieved",
                "question": "武汉住宿标准是多少？",
                "generation_performed": False,
                "retrieval_mode": "controlled_hybrid",
                "evidence": [
                    {
                        "rank": 1,
                        "score": 0.91,
                        "document_id": "SYSU-006",
                        "source_filename": "SYSU-006.html",
                        "source_title": "住宿费标准表",
                        "source_url": "https://example.com/policy",
                        "policy_status": "validity_unknown",
                        "snapshot_at_utc": "2026-10-01T00:00:00Z",
                        "page_number": None,
                        "chunk_id": "source-chunk-001",
                        "source_block_ids": ["B001"],
                        "heading_path": ["住宿费标准表"],
                        "snippet": "武汉住宿费限额为350元。",
                    }
                ],
                "trace": {
                    "allowed_document_ids": ["SYSU-006"],
                    "subqueries": [],
                    "anchor_chunk_ids": ["source-chunk-001"],
                    "table_companion_chunk_ids": [],
                    "enumerated_companion_chunk_ids": [],
                    "context_pack_chunk_ids": ["source-chunk-001"],
                },
            },
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    result = client.chat(
        session_id="web-source",
        question="武汉住宿标准是多少？",
    )

    assert result.status == "evidence_retrieved"
    assert result.generation_performed is False
    assert result.evidence[0].document_id == "SYSU-006"
    assert result.trace.allowed_document_ids == ["SYSU-006"]


def test_chat_rejects_missing_citation_snippet() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "status": "answered",
                "answer": "员工每年享受5天年假。[证据 1]",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "source_filename": "policy.md",
                        "page_number": None,
                        "chunk_id": "doc-test-chunk-000",
                    }
                ],
                "detail": None,
            },
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(
        ApiContractError,
        match="聊天响应不符合契约",
    ) as caught:
        client.chat(
            session_id="web-test",
            question="年假有几天？",
        )

    assert "snippet" in str(caught.value.__cause__)


def test_upload_preserves_http_status_error() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=409,
            json={"detail": "文件内容重复"},
        )

    client = RagApiClient(
        "http://testserver",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.upload_document(
            filename="policy.md",
            content=b"hello",
            content_type="text/markdown",
        )

    assert caught.value.response.status_code == 409
