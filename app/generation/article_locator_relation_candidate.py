"""Resolve a single requested article/item locator from evidence relationships."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.generation.article_locator_candidate import (
    ArticleLocatorCandidateGenerator,
)
from app.generation.generator import (
    REFUSAL_MESSAGE,
    build_citations,
    render_citation_markers,
)
from app.generation.scoped_rule_candidate import MessageClient
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


ARTICLE_LOCATOR_RELATION_VERSION = (
    "article-locator-relation-v4-candidate-08"
)
ARTICLE_LINE_PATTERN = re.compile(
    r"^第(?P<number>[零〇一二三四五六七八九十百千\d]+)条"
    r"(?P<body>.*)$"
)
ITEM_LINE_PATTERN = re.compile(
    r"^[（(](?P<number>[零〇一二三四五六七八九十百千\d]+)[）)]"
    r"(?P<body>.*)$"
)
NON_YEAR_NUMBER_PATTERN = re.compile(r"(?<!\d)\d+(?:\.\d+)?(?!\d|年)")
NORMALIZE_PATTERN = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")
BOOK_CONTEXT_PATTERN = re.compile(
    r"(?:在)?(?:\d{4}年)?《[^》]+》(?:中)?[，,]?"
)
YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
RELATIVE_VERSION_TERMS = (
    "最新版",
    "最新版本",
    "现行版",
    "现行版本",
    "当前版本",
    "旧版",
    "旧版本",
    "新版",
    "新版本",
)

ARTICLE_REQUEST_TERMS = ("第几条", "哪一条", "条款编号", "条文编号", "条号")
ITEM_REQUEST_TERMS = ("第几项", "哪一项", "条项编号", "项号")
MULTI_REQUEST_TERMS = (
    "分别",
    "各自",
    "以及",
    "同时",
    "能否",
    "为什么",
    "如何",
    "多少",
    "哪些",
    "还需",
    "还要",
)


@dataclass(frozen=True)
class LocatedClause:
    evidence_rank: int
    article_evidence_rank: int
    document_id: str
    title: str
    article: str
    item: str | None
    text: str


@dataclass(frozen=True)
class LocatorResolution:
    clause: LocatedClause
    score: float
    margin: float


def requested_locator_parts(question: str) -> tuple[bool, bool]:
    return (
        any(term in question for term in ARTICLE_REQUEST_TERMS),
        any(term in question for term in ITEM_REQUEST_TERMS),
    )


def is_single_locator_question(question: str) -> bool:
    article_requested, item_requested = requested_locator_parts(question)
    if not (article_requested or item_requested):
        return False
    return not any(term in question for term in MULTI_REQUEST_TERMS)


def has_unresolved_relative_version(question: str) -> bool:
    """Relative labels do not identify a policy version without an exact year."""
    return (
        any(term in question for term in RELATIVE_VERSION_TERMS)
        and YEAR_PATTERN.search(question) is None
    )


def extract_located_clauses(results: list[SearchResult]) -> list[LocatedClause]:
    clauses: list[LocatedClause] = []
    grouped: dict[str, list[SearchResult]] = {}
    for result in results:
        grouped.setdefault(result.chunk.document_id, []).append(result)

    for document_results in grouped.values():
        ordered = sorted(
            document_results,
            key=lambda result: (result.chunk.chunk_index, result.rank),
        )
        active_article: str | None = None
        active_article_evidence_rank: int | None = None
        active_item: str | None = None
        previous_result: SearchResult | None = None
        for result in ordered:
            can_carry_from_previous = (
                previous_result is not None
                and previous_result.chunk.chunk_strategy == "structure_first_v1"
                and result.chunk.chunk_strategy == "structure_first_v1"
                and result.chunk.chunk_index
                == previous_result.chunk.chunk_index + 1
            )
            if not can_carry_from_previous:
                active_article = None
                active_article_evidence_rank = None
                active_item = None
            previous_result = result
            active_title = result.chunk.title
            for raw_line in result.chunk.text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("标题路径："):
                    active_title = line.removeprefix("标题路径：").strip()
                    continue
                article_match = ARTICLE_LINE_PATTERN.match(line)
                if article_match:
                    active_article = f"第{article_match.group('number')}条"
                    active_article_evidence_rank = result.rank
                    active_item = None
                    body = article_match.group("body").strip()
                    if body:
                        clauses.append(
                            LocatedClause(
                                evidence_rank=result.rank,
                                article_evidence_rank=result.rank,
                                document_id=result.chunk.document_id,
                                title=active_title,
                                article=active_article,
                                item=None,
                                text=body,
                            )
                        )
                    continue
                item_match = ITEM_LINE_PATTERN.match(line)
                if (
                    item_match
                    and active_article is not None
                    and active_article_evidence_rank is not None
                ):
                    active_item = f"第（{item_match.group('number')}）项"
                    body = item_match.group("body").strip()
                    if body:
                        clauses.append(
                            LocatedClause(
                                evidence_rank=result.rank,
                                article_evidence_rank=active_article_evidence_rank,
                                document_id=result.chunk.document_id,
                                title=active_title,
                                article=active_article,
                                item=active_item,
                                text=body,
                            )
                        )
                    continue
                if active_article is not None and clauses:
                    previous = clauses[-1]
                    if (
                        previous.evidence_rank == result.rank
                        and previous.article == active_article
                        and previous.item == active_item
                    ):
                        clauses[-1] = LocatedClause(
                            evidence_rank=previous.evidence_rank,
                            article_evidence_rank=previous.article_evidence_rank,
                            document_id=previous.document_id,
                            title=previous.title,
                            article=previous.article,
                            item=previous.item,
                            text=f"{previous.text}{line}",
                        )
    return clauses


def _normalize(text: str) -> str:
    return NORMALIZE_PATTERN.sub("", text)


def _bigrams(text: str) -> set[str]:
    normalized = _normalize(text)
    return {
        normalized[index : index + 2]
        for index in range(max(0, len(normalized) - 1))
    }


def _title_coverage(question: str, title: str) -> float:
    title_parts = _bigrams(title)
    if not title_parts:
        return 0.0
    return len(_bigrams(question) & title_parts) / len(title_parts)


def _question_focus(question: str) -> str:
    """Keep the business statement, not its book title or locator request."""
    focused = BOOK_CONTEXT_PATTERN.sub("", question)
    if "请" in focused and any(
        term in focused for term in ARTICLE_REQUEST_TERMS + ITEM_REQUEST_TERMS
    ):
        focused = focused.split("请", maxsplit=1)[0]
    for term in ARTICLE_REQUEST_TERMS + ITEM_REQUEST_TERMS:
        focused = focused.replace(term, "")
    focused = focused.replace("位于", "")
    return focused.strip() or question


def _score_clause(question: str, clause: LocatedClause) -> tuple[float, int, int]:
    question_text = _normalize(_question_focus(question))
    clause_text = _normalize(clause.text)
    lexical = SequenceMatcher(None, question_text, clause_text).ratio()
    title_bonus = _title_coverage(question, clause.title)
    question_numbers = set(NON_YEAR_NUMBER_PATTERN.findall(question))
    clause_numbers = set(NON_YEAR_NUMBER_PATTERN.findall(clause.text))
    matched_numbers = len(question_numbers & clause_numbers)
    missing_numbers = len(question_numbers - clause_numbers)
    score = lexical + title_bonus + (4.0 * matched_numbers) - (2.0 * missing_numbers)
    return score, matched_numbers, len(question_numbers)


def _filter_explicitly_named_title(
    question: str,
    clauses: list[LocatedClause],
    results: list[SearchResult],
) -> list[LocatedClause]:
    """Honor a sufficiently specific policy title explicitly named by the user."""
    matched_document_ids = {
        result.chunk.document_id
        for result in results
        if policy_title_is_explicitly_named(question, result.chunk.title)
    }
    if not matched_document_ids:
        return clauses
    return [
        clause
        for clause in clauses
        if clause.document_id in matched_document_ids
    ]


def policy_title_is_explicitly_named(question: str, title: str) -> bool:
    """Match a named policy title and honor an explicitly requested year."""
    title_identity = _normalize(YEAR_PATTERN.sub("", title))
    if len(title_identity) < 6 or title_identity not in _normalize(question):
        return False
    question_years = set(YEAR_PATTERN.findall(question))
    title_years = set(YEAR_PATTERN.findall(title))
    if question_years and title_years:
        return bool(question_years & title_years)
    return True


def resolve_locator(
    question: str,
    results: list[SearchResult],
) -> LocatorResolution | None:
    clauses = extract_located_clauses(results)
    clauses = _filter_explicitly_named_title(question, clauses, results)
    _, item_requested = requested_locator_parts(question)
    if item_requested:
        clauses = [clause for clause in clauses if clause.item is not None]
    if not clauses:
        return None

    scored: list[tuple[float, LocatedClause, int, int]] = []
    for clause in clauses:
        score, matched_numbers, number_count = _score_clause(question, clause)
        scored.append((score, clause, matched_numbers, number_count))
    scored.sort(key=lambda row: row[0], reverse=True)
    best_score, best_clause, matched_numbers, number_count = scored[0]
    runner_up_score = next(
        (
            score
            for score, clause, _, _ in scored[1:]
            if (
                clause.document_id,
                clause.article,
                clause.item,
            )
            != (
                best_clause.document_id,
                best_clause.article,
                best_clause.item,
            )
        ),
        float("-inf"),
    )
    margin = best_score - runner_up_score
    if number_count:
        if matched_numbers != number_count or best_score < 4.25 or margin < 0.35:
            return None
    elif best_score < 0.75 or margin < 0.08:
        return None
    return LocatorResolution(
        clause=best_clause,
        score=best_score,
        margin=margin,
    )


def render_requested_locator(question: str, clause: LocatedClause) -> str | None:
    article_requested, item_requested = requested_locator_parts(question)
    if item_requested and clause.item is None:
        return None
    parts: list[str] = []
    if article_requested:
        parts.append(clause.article)
    if item_requested and clause.item is not None:
        parts.append(clause.item)
    return "".join(parts) or None


class ArticleLocatorRelationCandidateGenerator:
    """Answer one locator request deterministically; use candidate-01 otherwise."""

    def __init__(self, client: MessageClient) -> None:
        self._fallback = ArticleLocatorCandidateGenerator(client)

    async def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GenerationResult:
        if not is_single_locator_question(question):
            return await self._fallback.generate(question, results)

        if has_unresolved_relative_version(question):
            return GenerationResult(
                status="refused",
                answer=None,
                citations=[],
                detail=(
                    f"{REFUSAL_MESSAGE}"
                    "“最新版、现行版、旧版”等相对版本名称不能唯一确定"
                    "具体制度版本，请补充明确年份后再定位条款。"
                ),
            )

        resolution = resolve_locator(question, results)
        locator = (
            render_requested_locator(question, resolution.clause)
            if resolution is not None
            else None
        )
        if resolution is None or locator is None:
            return GenerationResult(
                status="refused",
                answer=None,
                citations=[],
                detail=(
                    f"{REFUSAL_MESSAGE}"
                    "程序无法从证据中唯一确定该规则对应的条款编号。"
                ),
            )

        ranks = list(
            dict.fromkeys(
                (
                    resolution.clause.article_evidence_rank,
                    resolution.clause.evidence_rank,
                )
            )
        )
        return GenerationResult(
            status="answered",
            answer=f"该要求位于{locator}。{render_citation_markers(ranks)}",
            citations=build_citations(ranks, results),
            detail=None,
        )
