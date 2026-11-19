import faiss

from app.main import (
    ARTICLE_RELATION_RETRIEVAL_MODE,
    DEFAULT_RETRIEVAL_MODE,
    build_online_retriever,
)
from app.retrieval.article_relation_retriever import ArticleRelationRetriever
from app.retrieval.controlled_hybrid_retriever import ControlledHybridRetriever
from app.retrieval.retriever import FaissRetriever


class UnusedModel:
    pass


def test_default_mode_builds_controlled_hybrid_retriever() -> None:
    assert DEFAULT_RETRIEVAL_MODE == "controlled_hybrid"
    retriever = build_online_retriever(
        mode=DEFAULT_RETRIEVAL_MODE,
        model=UnusedModel(),
        vector_index=faiss.IndexFlatIP(2),
        chunks=[],
    )

    assert isinstance(retriever, ControlledHybridRetriever)
    assert retriever.retrieve("年假是多少？") == []


def test_dense_mode_remains_available_as_rollback_switch() -> None:
    retriever = build_online_retriever(
        mode=" dense ",
        model=UnusedModel(),
        vector_index=faiss.IndexFlatIP(2),
        chunks=[],
    )

    assert isinstance(retriever, FaissRetriever)


def test_article_relation_mode_is_explicit_and_wraps_controlled_retrieval() -> None:
    retriever = build_online_retriever(
        mode=f" {ARTICLE_RELATION_RETRIEVAL_MODE.upper()} ",
        model=UnusedModel(),
        vector_index=faiss.IndexFlatIP(2),
        chunks=[],
    )

    assert isinstance(retriever, ArticleRelationRetriever)
    assert retriever.retrieve("第几条、第几项？") == []


def test_unknown_online_retrieval_mode_is_rejected() -> None:
    try:
        build_online_retriever(
            mode="unknown",
            model=UnusedModel(),
            vector_index=faiss.IndexFlatIP(2),
            chunks=[],
        )
    except ValueError as error:
        assert "dense、controlled_hybrid或article_relation_controlled" in str(
            error
        )
    else:
        raise AssertionError("未知检索模式必须被拒绝")
