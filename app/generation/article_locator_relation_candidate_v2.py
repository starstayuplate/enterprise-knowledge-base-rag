"""Candidate-06 locator scoring with reviewed business anchors."""

from __future__ import annotations

from app.generation.article_locator_relation_candidate import (
    LocatorResolution,
    _filter_explicitly_named_title,
    _score_clause,
    extract_located_clauses,
    has_unresolved_relative_version,
    is_single_locator_question,
    render_requested_locator,
    requested_locator_parts,
)
from app.generation.generator import (
    REFUSAL_MESSAGE,
    build_citations,
    render_citation_markers,
)
from app.generation.temporal_scope_candidate import (
    TemporalScopeCandidateGenerator,
)
from app.generation.scoped_rule_candidate import MessageClient
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


ARTICLE_LOCATOR_RELATION_V2_VERSION = (
    "article-locator-relation-v4-candidate-09"
)

# These words distinguish clauses that otherwise share generic wording and
# the same amount, such as the 40-yuan meal deduction and local-transport rule.
BUSINESS_ANCHORS = (
    "伙食",
    "正餐",
    "市内交通",
    "城市间交通",
    "住宿",
    "公务机票",
    "公务卡",
    "租车",
    "自驾车",
    "燃油费",
    "礼品",
    "礼金",
    "土特产品",
    "党费",
    "专项资金",
    "保险",
    "合同",
    "发票",
    "船员",
    "母港",
    "备航",
    "锚泊",
    "劳务费",
)
ANCHOR_MATCH_BONUS = 0.35


def _anchor_bonus(question: str, clause_text: str) -> float:
    return ANCHOR_MATCH_BONUS * sum(
        anchor in clause_text
        for anchor in BUSINESS_ANCHORS
        if anchor in question
    )


def resolve_locator_v2(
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

    scored = []
    for clause in clauses:
        base_score, matched_numbers, number_count = _score_clause(
            question, clause
        )
        score = base_score + _anchor_bonus(question, clause.text)
        scored.append((score, clause, matched_numbers, number_count))
    scored.sort(key=lambda row: row[0], reverse=True)
    best_score, best_clause, matched_numbers, number_count = scored[0]
    runner_up_score = next(
        (
            score
            for score, clause, _, _ in scored[1:]
            if (clause.document_id, clause.article, clause.item)
            != (best_clause.document_id, best_clause.article, best_clause.item)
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


class ArticleLocatorRelationCandidateGeneratorV2:
    """Use anchor-aware deterministic location and temporal-safe fallback."""

    def __init__(self, client: MessageClient) -> None:
        self._fallback = TemporalScopeCandidateGenerator(client)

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

        resolution = resolve_locator_v2(question, results)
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


