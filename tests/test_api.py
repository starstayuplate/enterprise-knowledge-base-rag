import asyncio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, get_chat_service, get_knowledge_base_service
from app.models.generation import Citation, GenerationResult
from app.models.document import DocumentRecord
from app.services.document_service import DuplicateDocumentError
from app.services.document_service import DocumentNotFoundError
from app.documents.validation import MAX_UPLOAD_BYTES

from pathlib import Path

from app.services.document_service import DocumentService
from app.services.index_service import IndexService
from app.services.knowledge_base_service import KnowledgeBaseService
from app.stores.vector_store import load_index_bundle
from datetime import date
from app.models.policy_metadata import DocumentMetadataRecord


client = TestClient(app)


class LifecycleFakeTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        assert add_special_tokens is False
        return [1] * len(text)


class LifecycleFakeModel:
    tokenizer = LifecycleFakeTokenizer()
    max_seq_length = 512

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(
        self,
        texts: list[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        assert batch_size > 0
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False

        vectors = np.zeros(
            (len(texts), 2),
            dtype=np.float32,
        )
        vectors[:, 0] = 1.0
        return vectors


class FailingChatService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> str:
        raise RuntimeError("测试用聊天服务故障")


class SuccessfulChatService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        return GenerationResult(
            status="answered",
            answer=f"假模型回答：{question}。[证据 1]",
            citations=[
                Citation(
                    evidence_rank=1,
                    source_filename="DOC-test.md",
                    page_number=2,
                    chunk_id="test-chunk-001",
                    snippet="测试证据正文。",
                    document_id="doc-test",
                )
            ],
            detail=None,
        )


def get_successful_chat_service() -> SuccessfulChatService:
    return SuccessfulChatService()


def get_failing_chat_service() -> FailingChatService:
    return FailingChatService()


def test_chat_returns_503_when_service_fails() -> None:
    app.dependency_overrides[get_chat_service] = get_failing_chat_service

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-failure",
                "question": "正常问题",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 503
    assert response.json() == {"detail": "聊天服务暂时不可用"}


class SlowChatService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> str:
        await asyncio.sleep(0.1)
        return "本来0.1秒后才会产生的答案"


def get_slow_chat_service() -> SlowChatService:
    return SlowChatService()


def test_chat_returns_504_when_service_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.dependency_overrides[get_chat_service] = get_slow_chat_service

    monkeypatch.setattr(
        "app.main.CHAT_TIMEOUT_SECONDS",
        0.01,
    )

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-timeout",
                "question": "正常问题",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 504
    assert response.json() == {"detail": "聊天服务超时"}


def test_health_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_answer() -> None:
    app.dependency_overrides[get_chat_service] = get_successful_chat_service

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-001",
                "question": "你好",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 200
    assert response.json() == {
        "status": "answered",
        "answer": "假模型回答：你好。[证据 1]",
        "citations": [
            {
                "evidence_rank": 1,
                "source_filename": "DOC-test.md",
                "page_number": 2,
                "chunk_id": "test-chunk-001",
                "snippet": "测试证据正文。",
                "document_id": "doc-test",
            }
        ],
        "detail": None,
    }


def test_chat_rejects_missing_question() -> None:
    app.dependency_overrides[get_chat_service] = get_successful_chat_service

    try:
        response = client.post(
            "/chat",
            json={"session_id": "session-validation"},
        )
        body = response.json()
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 422
    assert body["detail"][0]["type"] == "missing"


class RefusingChatService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail="根据现有资料无法回答该问题。",
        )


def get_refusing_chat_service() -> RefusingChatService:
    return RefusingChatService()


def test_chat_returns_refused_business_result() -> None:
    app.dependency_overrides[get_chat_service] = (
        get_refusing_chat_service
    )

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-refusal",
                "question": "公司有停车补贴吗？",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 200
    assert response.json() == {
        "status": "refused",
        "answer": None,
        "citations": [],
        "detail": "根据现有资料无法回答该问题。",
    }


class ConflictingChatService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        return GenerationResult(
            status="conflict",
            answer=None,
            citations=[
                Citation(
                    evidence_rank=1,
                    source_filename="DOC-011_加班餐费补贴规定.md",
                    page_number=None,
                    chunk_id="DOC-011-chunk-000",
                    snippet="加班餐费补贴上限为30元。",
                ),
                Citation(
                    evidence_rank=2,
                    source_filename="DOC-012_费用报销补充规定.md",
                    page_number=None,
                    chunk_id="DOC-012-chunk-000",
                    snippet="加班餐费补贴上限为50元。",
                ),
            ],
            detail="两份有效制度对报销上限规定不一致。",
        )


def get_conflicting_chat_service() -> ConflictingChatService:
    return ConflictingChatService()


def test_chat_returns_conflict_business_result() -> None:
    app.dependency_overrides[get_chat_service] = (
        get_conflicting_chat_service
    )

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-conflict",
                "question": "加班晚餐报销上限是多少？",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    body = response.json()

    assert response.status_code == 200
    assert body["status"] == "conflict"
    assert body["answer"] is None
    assert len(body["citations"]) == 2
    assert body["detail"] == (
        "两份有效制度对报销上限规定不一致。"
    )
    assert body["citations"][0]["snippet"] == (
        "加班餐费补贴上限为30元。"
    )
    assert body["citations"][1]["snippet"] == (
        "加班餐费补贴上限为50元。"
    )


def test_list_documents_returns_document_records() -> None:
    record = DocumentRecord(
        document_id="doc-test",
        source_filename="policy.md",
        stored_filename="doc-test.md",
        content_hash="a" * 64,
        size_bytes=4,
    )

    class ListingKnowledgeBaseService:
        def list_documents(self) -> list[DocumentRecord]:
            return [record]

    def get_listing_knowledge_base_service():
        return ListingKnowledgeBaseService()
    app.dependency_overrides[get_knowledge_base_service] = (
        get_listing_knowledge_base_service
    )
    try:
        response = client.get("/documents")
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 200
    assert response.json() == [
        record.model_dump(mode="json")
    ]


def test_view_document_content_returns_inline_file(tmp_path: Path) -> None:
    content = "# 请假制度\n\n年假五天。".encode("utf-8")
    stored_path = tmp_path / "doc-test.md"
    stored_path.write_bytes(content)
    record = DocumentRecord(
        document_id="doc-test",
        source_filename="请假制度.md",
        stored_filename=stored_path.name,
        content_hash="a" * 64,
        size_bytes=len(content),
    )

    class ViewingKnowledgeBaseService:
        def get_document_file(self, document_id: str):
            assert document_id == record.document_id
            return record, stored_path

    app.dependency_overrides[get_knowledge_base_service] = (
        lambda: ViewingKnowledgeBaseService()
    )
    try:
        response = client.get("/documents/doc-test/content")
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.headers["content-disposition"].startswith("inline;")


def test_upload_document_returns_201_and_clears_chat_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"# policy"

    record = DocumentRecord(
        document_id="doc-upload",
        source_filename="policy.md",
        stored_filename="doc-upload.md",
        content_hash="b" * 64,
        size_bytes=len(content),
    )

    class UploadingKnowledgeBaseService:
        def __init__(self) -> None:
            self.filename = None
            self.content = None

        def upload_document(
            self,
            filename: str,
            content: bytes,
        ) -> DocumentRecord:
            self.filename = filename
            self.content = content
            return record

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service = UploadingKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_uploading_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_uploading_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.post(
            "/documents",
            files={
                "file": (
                    "policy.md",
                    content,
                    "text/markdown",
                )
            },
        )
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 201
    assert response.json() == record.model_dump(mode="json")
    assert fake_service.filename == "policy.md"
    assert fake_service.content == content
    assert cache_spy.clear_count == 1


def test_delete_document_returns_record_and_clears_chat_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = DocumentRecord(
        document_id="doc-delete",
        source_filename="policy.md",
        stored_filename="doc-delete.md",
        content_hash="c" * 64,
        size_bytes=8,
    )
    class DeletingKnowledgeBaseService:
        def __init__(self) -> None:
            self.deleted_document_id = None

        def delete_document(
            self,
            document_id: str,
        ) -> DocumentRecord:
            self.deleted_document_id = document_id
            return record

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service = DeletingKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_deleting_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_deleting_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.delete(
            "/documents/doc-delete"
        )
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 200
    assert response.json() == record.model_dump(mode="json")
    assert fake_service.deleted_document_id == "doc-delete"
    assert cache_spy.clear_count == 1


def test_reindex_returns_counts_and_clears_chat_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeIndexMetadata:
        chunks = [object(), object(), object()]

    class ReindexingKnowledgeBaseService:
        def __init__(self) -> None:
            self.rebuild_count = 0

        def rebuild_index(self):
            self.rebuild_count += 1
            return FakeIndexMetadata()

        def list_documents(self) -> list[DocumentRecord]:
            return [
                DocumentRecord(
                    document_id="doc-one",
                    source_filename="one.md",
                    stored_filename="doc-one.md",
                    content_hash="1" * 64,
                    size_bytes=1,
                ),
                DocumentRecord(
                    document_id="doc-two",
                    source_filename="two.md",
                    stored_filename="doc-two.md",
                    content_hash="2" * 64,
                    size_bytes=1,
                ),
            ]

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service = ReindexingKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_reindexing_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_reindexing_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.post(
            "/documents/reindex"
        )
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 200
    assert response.json() == {
        "document_count": 2,
        "chunk_count": 3,
    }
    assert fake_service.rebuild_count == 1
    assert cache_spy.clear_count == 1


def test_upload_duplicate_returns_409_without_clearing_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DuplicateKnowledgeBaseService:
        def upload_document(
            self,
            filename: str,
            content: bytes,
        ) -> None:
            raise DuplicateDocumentError("文件内容重复")

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service =DuplicateKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_duplicate_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_duplicate_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.post(
            "/documents",
            files={
                "file": (
                    "renamed.md",
                    b"# same content",
                    "text/markdown",
                )
            },
        )
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 409
    assert response.json() == {
        "detail": "文件内容重复",
    }
    assert cache_spy.clear_count == 0


def test_delete_unknown_document_returns_404_without_clearing_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingDocumentKnowledgeBaseService:
        def delete_document(
            self,
            document_id: str,
        ) -> None:
            raise DocumentNotFoundError("文档不存在")

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service = MissingDocumentKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_missing_document_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_missing_document_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.delete(
            "/documents/doc-missing"
        )
    finally:
        del app.dependency_overrides[
            get_knowledge_base_service
        ]

    assert response.status_code == 404
    assert response.json() == {
        "detail": "文档不存在",
    }
    assert cache_spy.clear_count == 0


def test_upload_rejects_oversize_content_without_clearing_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OversizeKnowledgeBaseService:
        def __init__(self) -> None:
            self.received_size = 0

        def upload_document(
            self,
            filename: str,
            content: bytes,
        ) -> None:
            self.received_size = len(content)
            raise ValueError("文件大小超过限制")

    oversize_content = b"x" * (MAX_UPLOAD_BYTES + 100)

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service =OversizeKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_oversize_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_oversize_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.post(
            "/documents",
            files={
                "file": (
                    "large.md",
                    oversize_content,
                    "text/markdown",
                )
            },
        )
    finally:
        del app.dependency_overrides[
            get_knowledge_base_service
        ]

    assert response.status_code == 400
    assert response.json() == {
        "detail": "文件大小超过限制",
    }
    assert fake_service.received_size == MAX_UPLOAD_BYTES + 1
    assert cache_spy.clear_count == 0


def test_reindex_returns_503_without_clearing_cache_when_rebuild_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingReindexKnowledgeBaseService:
        def rebuild_index(self) -> None:
            raise OSError("模拟索引重建失败")

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    fake_service = FailingReindexKnowledgeBaseService()
    cache_spy = ChatCacheSpy()

    def get_failing_reindex_service():
        return fake_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_failing_reindex_service
    )

    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )
    try:
        response = client.post("/documents/reindex")
    finally:
        del app.dependency_overrides[
            get_knowledge_base_service
        ]
    assert response.status_code == 503
    assert response.json() == {
        "detail": "知识库服务暂时不可用",
    }
    assert cache_spy.clear_count == 0


def test_lifecycle_api_updates_real_index_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = (
        tmp_path / "index" / "policies.metadata.json"
    )

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    index_service = IndexService(
        upload_dir=upload_dir,
        index_path=index_path,
        metadata_path=metadata_path,
        model=LifecycleFakeModel(),
        model_name="test-model",
        chunk_size=20,
        chunk_overlap=5,
        batch_size=2,
    )
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=index_service,
    )

    class ChatCacheSpy:
        def __init__(self) -> None:
            self.clear_count = 0

        def cache_clear(self) -> None:
            self.clear_count += 1

    cache_spy = ChatCacheSpy()

    def get_real_test_knowledge_service():
        return knowledge_service

    app.dependency_overrides[get_knowledge_base_service] = (
        get_real_test_knowledge_service
    )
    monkeypatch.setattr(
        "app.main.get_chat_service",
        cache_spy,
    )

    content = (
        "# 请假制度\n\n"
        "员工每年有5天年假，申请年假需要提前提交。"
    ).encode("utf-8")

    try:
        response = client.post(
            "/documents",
            files={
                "file": (
                    "policy.MD",
                    content,
                    "text/markdown",
                )
            },
        )
    finally:
        del app.dependency_overrides[
            get_knowledge_base_service
        ]

    assert response.status_code == 201

    record = DocumentRecord.model_validate(
        response.json()
    )

    assert record.source_filename == "policy.MD"
    assert knowledge_service.list_documents() == [record]
    assert (
        upload_dir / record.stored_filename
    ).read_bytes() == content

    index, metadata = load_index_bundle(
        index_path=index_path,
        metadata_path=metadata_path,
    )

    assert index.ntotal == len(metadata.chunks)
    assert index.ntotal > 0
    assert all(
        chunk.document_id == record.document_id
        for chunk in metadata.chunks
    )
    assert all(
        chunk.source_filename == "policy.MD"
        for chunk in metadata.chunks
    )
    assert cache_spy.clear_count == 1

    content2 = (
        "# 报销制度\n\n"
        "员工提交报销时必须附带合法发票。"
    ).encode("utf-8")

    app.dependency_overrides[get_knowledge_base_service] = (
        get_real_test_knowledge_service
    )

    try:
        second_response = client.post(
            "/documents",
            files={
                "file": (
                    "expense.md",
                    content2,
                    "text/markdown",
                )
            },
        )

        record2 = DocumentRecord.model_validate(
            second_response.json()
        )

        delete_response = client.delete(
            f"/documents/{record.document_id}"
        )
        list_response = client.get("/documents")
    finally:
        del app.dependency_overrides[
            get_knowledge_base_service
        ]

    assert second_response.status_code == 201
    assert delete_response.status_code == 200
    assert delete_response.json() == record.model_dump(
        mode="json"
    )
    assert list_response.status_code == 200
    assert list_response.json() == [
        record2.model_dump(mode="json")
    ]
    assert not (
        upload_dir / record.stored_filename
    ).exists()

    assert (
        upload_dir / record2.stored_filename
    ).read_bytes() == content2

    updated_index, updated_metadata = load_index_bundle(
        index_path=index_path,
        metadata_path=metadata_path,
    )

    assert updated_index.ntotal == len(
        updated_metadata.chunks
    )
    assert updated_index.ntotal > 0

    assert all(
        chunk.document_id == record2.document_id
        for chunk in updated_metadata.chunks
    )
    assert all(
        chunk.document_id != record.document_id
        for chunk in updated_metadata.chunks
    )
    assert cache_spy.clear_count == 3


def test_chat_returns_503_when_index_bundle_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv(
        "LLM_BASE_URL",
        "https://example.com/v1",
    )
    monkeypatch.setenv("LLM_MODEL", "test-model")

    def fail_load_index(
        index_path,
        metadata_path,
    ):
        raise FileNotFoundError("索引不存在")
    monkeypatch.setattr(
        "app.main.load_index_bundle",
        fail_load_index,
    )
    get_chat_service.cache_clear()

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-missing-index",
                "question": "请假制度是什么？",
            },
        )
    finally:
        get_chat_service.cache_clear()

    assert response.status_code == 503
    assert response.json() == {
        "detail": "聊天服务暂时不可用",
    }


def test_chat_rejects_invalid_session_id() -> None:
    app.dependency_overrides[get_chat_service] = (
        get_successful_chat_service
    )
    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "../../A",
                "question": "年假有多少天？",
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == (
        "string_pattern_mismatch"
    )


def test_list_document_metadata_returns_declared_fields() -> None:
    metadata = DocumentMetadataRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash="a" * 64,
        size_bytes=4,
        policy_id="DOC-011",
        version="3.0",
        status="active",
        effective_date=date(2022, 8, 1),
        metadata_source="frontmatter",
    )

    class ListingKnowledgeBaseService:
        def list_document_metadata(self) -> list[DocumentMetadataRecord]:
            return [metadata]

    app.dependency_overrides[get_knowledge_base_service] = (
        lambda: ListingKnowledgeBaseService()
    )
    try:
        response = client.get("/documents/metadata")
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 200
    assert response.json() == [metadata.model_dump(mode="json")]
    assert response.json()[0]["effective_date"] == "2022-08-01"


def test_list_document_metadata_returns_503_when_file_missing() -> None:
    class MissingFileKnowledgeBaseService:
        def list_document_metadata(self) -> list[DocumentMetadataRecord]:
            raise FileNotFoundError("存储文件不存在")

    app.dependency_overrides[get_knowledge_base_service] = (
        lambda: MissingFileKnowledgeBaseService()
    )
    try:
        response = client.get("/documents/metadata")
    finally:
        del app.dependency_overrides[get_knowledge_base_service]

    assert response.status_code == 503
    assert response.json() == {
        "detail": "知识库服务暂时不可用"
    }


class ScopeCapturingChatService:
    def __init__(self) -> None:
        self.received_allowed_document_ids: (
            set[str] | None
        ) = None

    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        self.received_allowed_document_ids = (
            allowed_document_ids
        )
        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail="根据限定范围无法回答。",
        )

def test_chat_forwards_allowed_document_scope() -> None:
    service = ScopeCapturingChatService()
    app.dependency_overrides[get_chat_service] = lambda: service

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-scope",
                "question": "当前住宿上限是多少？",
                "allowed_document_ids": [
                    "doc-active",
                ],
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]
    assert response.status_code == 200
    assert service.received_allowed_document_ids == {
        "doc-active"
    }


def test_chat_preserves_empty_document_scope() -> None:
    service = ScopeCapturingChatService()
    app.dependency_overrides[get_chat_service] = lambda: service

    try:
        response = client.post(
            "/chat",
            json={
                "session_id": "session-empty-scope",
                "question": "当前住宿上限是多少？",
                "allowed_document_ids": [],
            },
        )
    finally:
        del app.dependency_overrides[get_chat_service]

    assert response.status_code == 200
    assert service.received_allowed_document_ids == set()
