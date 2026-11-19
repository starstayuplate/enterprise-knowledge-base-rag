import httpx
from pydantic import TypeAdapter

from app.models.document import DocumentRecord
from app.models.generation import GenerationResult
from app.models.source_retrieval import SourceRetrievalResponse


_DOCUMENT_LIST_ADAPTER = TypeAdapter(
    list[DocumentRecord]
)
_CHAT_RESPONSE_ADAPTER = TypeAdapter(
    GenerationResult | SourceRetrievalResponse
)

ChatResponse = GenerationResult | SourceRetrievalResponse


class ApiContractError(RuntimeError):
    """后端响应不是前端约定的数据结构。"""


class RagApiClient:
    def __init__(
        self,
        base_url: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport

    def _client(self, timeout: float) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            trust_env=False,
            transport=self._transport,
        )

    @staticmethod
    def _read_json(response: httpx.Response) -> object:
        try:
            return response.json()
        except ValueError as error:
            raise ApiContractError(
                "后端返回的不是有效 JSON"
            ) from error

    def list_documents(self) -> list[DocumentRecord]:
        with self._client(timeout=10.0) as client:
            response = client.get("/documents")
            response.raise_for_status()

        try:
            return _DOCUMENT_LIST_ADAPTER.validate_python(
                self._read_json(response)
            )
        except ValueError as error:
            raise ApiContractError(
                "文档列表响应不符合契约"
            ) from error

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str | None,
    ) -> DocumentRecord:
        files = {
            "file": (
                filename,
                content,
                content_type
                or "application/octet-stream",
            )
        }

        with self._client(timeout=60.0) as client:
            response = client.post(
                "/documents",
                files=files,
            )
            response.raise_for_status()

        try:
            return DocumentRecord.model_validate(
                self._read_json(response)
            )
        except ValueError as error:
            raise ApiContractError(
                "文档上传响应不符合契约"
            ) from error

    def delete_document(self, document_id: str) -> DocumentRecord:
        with self._client(timeout=60.0) as client:
            response = client.delete(f"/documents/{document_id}")
            response.raise_for_status()

        try:
            return DocumentRecord.model_validate(
                self._read_json(response)
            )
        except ValueError as error:
            raise ApiContractError(
                "文档删除响应不符合契约"
            ) from error

    def reindex_documents(self) -> tuple[int, int]:
        with self._client(timeout=120.0) as client:
            response = client.post("/documents/reindex")
            response.raise_for_status()

        payload = self._read_json(response)
        if not isinstance(payload, dict):
            raise ApiContractError("索引重建响应不符合契约")
        document_count = payload.get("document_count")
        chunk_count = payload.get("chunk_count")
        if (
            not isinstance(document_count, int)
            or isinstance(document_count, bool)
            or document_count < 0
            or not isinstance(chunk_count, int)
            or isinstance(chunk_count, bool)
            or chunk_count < 0
        ):
            raise ApiContractError("索引重建响应不符合契约")
        return document_count, chunk_count

    def chat(
        self,
        session_id: str,
        question: str,
    ) -> ChatResponse:
        payload = {
            "session_id": session_id,
            "question": question,
        }

        with self._client(timeout=40.0) as client:
            response = client.post(
                "/chat",
                json=payload,
            )
            response.raise_for_status()

        try:
            return _CHAT_RESPONSE_ADAPTER.validate_python(
                self._read_json(response)
            )
        except ValueError as error:
            raise ApiContractError(
                "聊天响应不符合契约"
            ) from error
