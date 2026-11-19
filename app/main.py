import asyncio
import logging
import mimetypes
import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import SentenceTransformer

from app.config import LLMSettings
from app.documents.validation import MAX_UPLOAD_BYTES
from app.generation.factory import (
    DEFAULT_GENERATION_MODE,
    TRAVEL_POLICY_GENERATION_MODE,
    build_online_generator,
)
from app.llm_client import LLMClient
from app.models.document import DocumentRecord
from app.models.generation import GenerationResult
from app.models.source_retrieval import SourceRetrievalResponse
from app.retrieval.retriever import FaissRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.article_relation_retriever import ArticleRelationRetriever
from app.retrieval.controlled_hybrid_retriever import (
    ControlledHybridRetriever,
    ControlledRetrievalConfig,
)
from app.services.index_service import IndexService
from app.services.knowledge_base_service import (
    KnowledgeBaseConsistencyError,
    KnowledgeBaseService,
)
from app.services.source_corpus_knowledge_base import (
    ReadOnlyKnowledgeBaseError,
    SourceCorpusKnowledgeBaseService,
)
from app.services.source_corpus_query_service import SourceCorpusQueryService
from app.services.source_corpus_retriever import (
    SourceCorpusIndexValidationError,
    SourceCorpusRetriever,
)

from app.services.document_service import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    DocumentService,
)
from app.services.query_rewriter import QueryRewriter
from app.services.rag_service import RAGService
from app.services.session_store import InMemorySessionStore
from app.stores.vector_store import load_index_bundle
from app.models.policy_metadata import DocumentMetadataRecord
from app.services.policy_metadata_service import DocumentContentMismatchError
from app.services.policy_question_guard import (
    DEFAULT_QUESTION_GUARD_MODE,
    build_policy_question_guard,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAG_INDEX_PATH = PROJECT_ROOT / "app" / "static" / "index.html"

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
SOURCE_CORPUS_DIR = (
    PROJECT_ROOT / "demo" / "portfolio-v1" / "source-corpus"
)
SOURCE_CORPUS_RUNTIME_DIR = PROJECT_ROOT / ".runtime" / "source-corpus"
UPLOAD_KNOWLEDGE_MODE = "upload"
SOURCE_CORPUS_KNOWLEDGE_MODE = "source_corpus"
VALID_KNOWLEDGE_MODES = {
    UPLOAD_KNOWLEDGE_MODE,
    SOURCE_CORPUS_KNOWLEDGE_MODE,
}
UPLOAD_DIR = KNOWLEDGE_BASE_DIR / "uploads"
CATALOG_PATH = KNOWLEDGE_BASE_DIR / "catalog.json"
INDEX_PATH = KNOWLEDGE_BASE_DIR / "index" / "policies.faiss"
METADATA_PATH = (
    KNOWLEDGE_BASE_DIR
    / "index"
    / "policies.metadata.json"
)
EMBEDDING_CACHE_PATH = (
    KNOWLEDGE_BASE_DIR
    / "index"
    / "policies.embedding-cache.sqlite3"
)

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBEDDING_MODEL_REVISION = "bge-small-zh-v1.5-local-bundle-v1"
EMBEDDING_INPUT_CONTRACT_VERSION = "raw-chunk-text-v1"
PARSER_VERSION = "document-parser-v1"
CHUNK_STRATEGY_VERSION = "recursive-character-v1"

TOP_K = 5
DENSE_CANDIDATE_K = 20
BM25_CANDIDATE_K = 20
DEFAULT_RETRIEVAL_MODE = "controlled_hybrid"
ARTICLE_RELATION_RETRIEVAL_MODE = "article_relation_controlled"
VALID_RETRIEVAL_MODES = {
    "dense",
    "controlled_hybrid",
    ARTICLE_RELATION_RETRIEVAL_MODE,
}
MAX_HISTORY_TURNS = 3
CHAT_TIMEOUT_SECONDS = 30.0
NO_QUERYABLE_DOCUMENTS_MESSAGE = (
    "根据现有资料无法回答该问题。"
    "当前知识库没有可用于普通问答的有效文档；停用文档不会参与检索。"
)

app = FastAPI()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    question: str = Field(
        min_length=1,
        max_length=2000,
    )
    allowed_document_ids: set[str] | None = None


class ChatService:
    def __init__(
        self,
        service: RAGService,
        session_store: InMemorySessionStore,
        default_allowed_document_ids: set[str] | None = None,
    ) -> None:
        self._rag_service = service
        self._session_store = session_store
        self._default_allowed_document_ids = (
            None
            if default_allowed_document_ids is None
            else frozenset(default_allowed_document_ids)
        )

    def _effective_allowed_document_ids(
        self,
        requested_document_ids: set[str] | None,
    ) -> set[str] | None:
        if self._default_allowed_document_ids is None:
            return (
                None
                if requested_document_ids is None
                else set(requested_document_ids)
            )
        if requested_document_ids is None:
            return set(self._default_allowed_document_ids)
        return (
            set(requested_document_ids)
            & self._default_allowed_document_ids
        )

    def _save_refusal_without_retrieval(
        self,
        *,
        session_id: str,
        question: str,
    ) -> GenerationResult:
        result = GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail=NO_QUERYABLE_DOCUMENTS_MESSAGE,
        )
        self._session_store.add_turn(
            session_id=session_id,
            user_content=question,
            assistant_content=NO_QUERYABLE_DOCUMENTS_MESSAGE,
        )
        return result

    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        effective_allowed_document_ids = (
            self._effective_allowed_document_ids(allowed_document_ids)
        )
        if effective_allowed_document_ids == set():
            return self._save_refusal_without_retrieval(
                session_id=session_id,
                question=question,
            )

        history = self._session_store.get_history(session_id)
        rag_answer = await self._rag_service.answer(
            question=question,
            history=history,
            allowed_document_ids=effective_allowed_document_ids,
        )
        result = rag_answer.generation_result
        assistant_content = (
            result.answer
            if result.answer is not None
            else result.detail
        )
        if assistant_content is None:
            raise RuntimeError("生成结果缺少可保存内容")

        self._session_store.add_turn(
            session_id=session_id,
            user_content=rag_answer.standalone_question,
            assistant_content=assistant_content,
        )
        return result


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: str


class ReindexResponse(BaseModel):
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )


@lru_cache(maxsize=1)
def get_knowledge_base_service() -> (
    KnowledgeBaseService | SourceCorpusKnowledgeBaseService
):
    if get_knowledge_base_mode() == SOURCE_CORPUS_KNOWLEDGE_MODE:
        return SourceCorpusKnowledgeBaseService(SOURCE_CORPUS_DIR)

    model = get_embedding_model()

    document_service = DocumentService(
        upload_dir=UPLOAD_DIR,
        catalog_path=CATALOG_PATH,
    )
    index_service = IndexService(
        upload_dir=UPLOAD_DIR,
        index_path=INDEX_PATH,
        metadata_path=METADATA_PATH,
        model=model,
        model_name=EMBEDDING_MODEL_NAME,
        embedding_cache_path=EMBEDDING_CACHE_PATH,
        model_revision=EMBEDDING_MODEL_REVISION,
        embedding_input_contract_version=(
            EMBEDDING_INPUT_CONTRACT_VERSION
        ),
        parser_version=PARSER_VERSION,
        chunk_strategy_version=CHUNK_STRATEGY_VERSION,
    )

    return KnowledgeBaseService(
        document_service=document_service,
        index_service=index_service,
    )


def get_knowledge_base_mode() -> str:
    mode = os.getenv(
        "RAG_KNOWLEDGE_MODE",
        UPLOAD_KNOWLEDGE_MODE,
    ).strip().lower()
    if mode not in VALID_KNOWLEDGE_MODES:
        raise ValueError(
            "RAG_KNOWLEDGE_MODE必须是upload或source_corpus"
        )
    return mode


@lru_cache(maxsize=1)
def get_session_store() -> InMemorySessionStore:
    return InMemorySessionStore(
        max_turns=MAX_HISTORY_TURNS,
    )


def build_online_retriever(
    *,
    mode: str,
    model,
    vector_index,
    chunks,
):
    normalized_mode = mode.strip().lower()
    if normalized_mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(
            "RAG_RETRIEVAL_MODE必须是dense、controlled_hybrid或"
            f"{ARTICLE_RELATION_RETRIEVAL_MODE}"
        )
    if normalized_mode == "dense":
        return FaissRetriever(
            model=model,
            index=vector_index,
            chunks=chunks,
            top_k=TOP_K,
        )

    dense_retriever = FaissRetriever(
        model=model,
        index=vector_index,
        chunks=chunks,
        top_k=DENSE_CANDIDATE_K,
    )
    bm25_retriever = (
        BM25Retriever(chunks=chunks, top_k=BM25_CANDIDATE_K)
        if chunks
        else None
    )
    controlled_retriever = ControlledHybridRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        all_chunks=chunks,
        config=ControlledRetrievalConfig(),
    )
    if normalized_mode == ARTICLE_RELATION_RETRIEVAL_MODE:
        return ArticleRelationRetriever(
            base_retriever=controlled_retriever,
            all_chunks=chunks,
        )
    return controlled_retriever


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService | SourceCorpusQueryService:
    if get_knowledge_base_mode() == SOURCE_CORPUS_KNOWLEDGE_MODE:
        try:
            source_retriever = SourceCorpusRetriever.load(
                runtime_dir=SOURCE_CORPUS_RUNTIME_DIR,
                model=get_embedding_model(),
            )
            source_knowledge_base = SourceCorpusKnowledgeBaseService(
                SOURCE_CORPUS_DIR
            )
            return SourceCorpusQueryService(
                retriever=source_retriever,
                metadata=source_knowledge_base.list_document_metadata(),
            )
        except (
            OSError,
            RuntimeError,
            SourceCorpusIndexValidationError,
            ValueError,
        ) as error:
            logger.exception("来源语料检索服务加载失败")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="来源语料检索服务暂时不可用",
            ) from error

    load_dotenv(PROJECT_ROOT / ".env")
    settings = LLMSettings.from_env()

    try:
        vector_index, index_metadata = load_index_bundle(
            index_path=INDEX_PATH,
            metadata_path=METADATA_PATH,
        )
    except (OSError, ValueError) as error:
        logger.exception("聊天索引加载失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="聊天服务暂时不可用",
        ) from error

    if index_metadata.embedding.model_name != EMBEDDING_MODEL_NAME:
        raise ValueError("索引模型名称与配置不一致")
    if (
        index_metadata.embedding.model_revision
        != EMBEDDING_MODEL_REVISION
    ):
        raise ValueError("索引模型版本与配置不一致，请重新构建索引")
    if (
        index_metadata.embedding.input_contract_version
        != EMBEDDING_INPUT_CONTRACT_VERSION
    ):
        raise ValueError("索引输入契约与配置不一致，请重新构建索引")
    model = get_embedding_model()

    model_dimension = model.get_embedding_dimension()
    if model_dimension != index_metadata.embedding.dimension:
        raise ValueError("模型维度不等于元数据维度")
    retrieval_mode = os.getenv(
        "RAG_RETRIEVAL_MODE",
        DEFAULT_RETRIEVAL_MODE,
    )
    retriever = build_online_retriever(
        mode=retrieval_mode,
        model=model,
        vector_index=vector_index,
        chunks=index_metadata.chunks,
    )
    client = LLMClient(settings)
    query_rewriter = QueryRewriter(client=client)
    generation_mode = os.getenv(
        "RAG_GENERATION_MODE",
        DEFAULT_GENERATION_MODE,
    )
    generator = build_online_generator(client=client, mode=generation_mode)
    question_guard_mode = os.getenv(
        "RAG_QUESTION_GUARD_MODE",
        DEFAULT_QUESTION_GUARD_MODE,
    )
    question_guard = build_policy_question_guard(question_guard_mode)
    rag_service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=query_rewriter,
        question_guard=question_guard,
    )
    return ChatService(
        service=rag_service,
        session_store=get_session_store(),
        default_allowed_document_ids=(
            get_knowledge_base_service().list_queryable_document_ids()
        ),
    )


@lru_cache(maxsize=1)
def get_answer_service() -> ChatService:
    """Build the user-facing answer path without changing evidence-only /chat."""

    if get_knowledge_base_mode() != SOURCE_CORPUS_KNOWLEDGE_MODE:
        service = get_chat_service()
        if not isinstance(service, ChatService):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="问答服务暂时不可用",
            )
        return service

    load_dotenv(PROJECT_ROOT / ".env")
    settings = LLMSettings.from_env()
    try:
        retriever = SourceCorpusRetriever.load(
            runtime_dir=SOURCE_CORPUS_RUNTIME_DIR,
            model=get_embedding_model(),
        )
    except (
        OSError,
        RuntimeError,
        SourceCorpusIndexValidationError,
        ValueError,
    ) as error:
        logger.exception("来源语料问答服务加载失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="问答服务暂时不可用",
        ) from error

    client = LLMClient(settings)
    generation_mode = os.getenv(
        "RAG_GENERATION_MODE",
        TRAVEL_POLICY_GENERATION_MODE,
    )
    question_guard_mode = os.getenv(
        "RAG_QUESTION_GUARD_MODE",
        DEFAULT_QUESTION_GUARD_MODE,
    )
    return ChatService(
        service=RAGService(
            retriever=retriever,
            generator=build_online_generator(
                client=client,
                mode=generation_mode,
            ),
            query_rewriter=QueryRewriter(client=client),
            question_guard=build_policy_question_guard(question_guard_mode),
        ),
        session_store=get_session_store(),
    )


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(RAG_INDEX_PATH)


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/documents")
def list_documents(
    service: KnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> list[DocumentRecord]:
    return service.list_documents()


@app.get("/documents/{document_id}/content")
def view_document_content(
    document_id: str,
    service: KnowledgeBaseService | SourceCorpusKnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> FileResponse:
    try:
        record, stored_path = service.get_document_file(document_id)
    except DocumentNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except (OSError, ValueError) as error:
        logger.exception("读取制度文档失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="制度文档暂时无法打开",
        ) from error

    suffix = Path(record.source_filename).suffix.lower()
    media_type = {
        ".md": "text/markdown; charset=utf-8",
        ".pdf": "application/pdf",
        ".docx": (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        ),
    }.get(
        suffix,
        mimetypes.guess_type(record.source_filename)[0]
        or "application/octet-stream",
    )
    encoded_filename = quote(record.source_filename)
    return FileResponse(
        stored_path,
        media_type=media_type,
        headers={
            "Content-Disposition": (
                "inline; filename*=UTF-8''" + encoded_filename
            )
        },
    )


@app.get("/documents/metadata")
def list_document_metadata(
    service: KnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> list[DocumentMetadataRecord]:
    try:
        return service.list_document_metadata()
    except (OSError, DocumentContentMismatchError, ValueError) as error:
        logger.exception("读取制度元数据失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="知识库服务暂时不可用",
        ) from error


@app.post(
    "/documents",
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    service: KnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> DocumentRecord:
    try:
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="缺少文件名",
            )

        content = await file.read(MAX_UPLOAD_BYTES + 1)

        record = await asyncio.to_thread(
            service.upload_document,
            filename=file.filename,
            content=content,
        )
    except DuplicateDocumentError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except ReadOnlyKnowledgeBaseError as error:
        raise HTTPException(
            status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
            detail=str(error),
        ) from error
    except KnowledgeBaseConsistencyError as error:
        logger.exception("知识库上传回滚失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="知识库状态不一致",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
    except (OSError, RuntimeError) as error:
        logger.exception("知识库上传失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="知识库服务暂时不可用",
        ) from error
    finally:
        await file.close()

    get_chat_service.cache_clear()
    get_answer_service.cache_clear()
    return record


@app.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    service: KnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> DocumentRecord:
    try:
        deleted_record = await asyncio.to_thread(
            service.delete_document,
            document_id=document_id,
        )
    except DocumentNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except ReadOnlyKnowledgeBaseError as error:
        raise HTTPException(
            status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
            detail=str(error),
        ) from error
    except KnowledgeBaseConsistencyError as error:
        logger.exception("知识库删除回滚失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="知识库状态不一致",
        ) from error
    except (OSError, RuntimeError, ValueError) as error:
        logger.exception("知识库删除失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="知识库服务暂时不可用",
        ) from error

    get_chat_service.cache_clear()
    get_answer_service.cache_clear()
    return deleted_record


@app.post("/documents/reindex")
async def reindex_documents(
    service: KnowledgeBaseService = Depends(
        get_knowledge_base_service
    ),
) -> ReindexResponse:
    try:
        metadata = await asyncio.to_thread(
            service.rebuild_index,
        )
        documents = await asyncio.to_thread(
            service.list_documents,
        )
    except ReadOnlyKnowledgeBaseError as error:
        raise HTTPException(
            status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
            detail=str(error),
        ) from error
    except (OSError, RuntimeError, ValueError) as error:
        logger.exception("知识库索引重建失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="知识库服务暂时不可用",
        ) from error

    get_chat_service.cache_clear()
    get_answer_service.cache_clear()

    return ReindexResponse(
        document_count=len(documents),
        chunk_count=len(metadata.chunks),
    )


@app.post(
    "/chat",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "聊天服务暂时不可用",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "model": ErrorResponse,
            "description": "聊天服务响应超时",
        },
    },
)
async def chat(
    request: ChatRequest,
    service: ChatService | SourceCorpusQueryService = Depends(
        get_chat_service
    ),
) -> GenerationResult | SourceRetrievalResponse:
    try:
        result = await asyncio.wait_for(
            service.reply(
                session_id=request.session_id,
                question=request.question,
                allowed_document_ids=request.allowed_document_ids,
            ),
            timeout=CHAT_TIMEOUT_SECONDS,
        )
    except TimeoutError as error:
        logger.warning("聊天服务超时")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="聊天服务超时",
        ) from error
    except RuntimeError as error:
        logger.exception("聊天服务调用失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="聊天服务暂时不可用",
        ) from error

    return result


@app.post(
    "/answer",
    response_model=GenerationResult,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "问答服务暂时不可用",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "model": ErrorResponse,
            "description": "问答服务响应超时",
        },
    },
)
async def answer(
    request: ChatRequest,
    service: ChatService = Depends(get_answer_service),
) -> GenerationResult:
    try:
        return await asyncio.wait_for(
            service.reply(
                session_id=request.session_id,
                question=request.question,
                allowed_document_ids=request.allowed_document_ids,
            ),
            timeout=CHAT_TIMEOUT_SECONDS,
        )
    except TimeoutError as error:
        logger.warning("问答服务超时")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="问答服务超时",
        ) from error
    except RuntimeError as error:
        logger.exception("问答服务调用失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="问答服务暂时不可用",
        ) from error
