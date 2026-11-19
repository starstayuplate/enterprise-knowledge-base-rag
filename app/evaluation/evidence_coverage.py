"""Score whether retrieved V3 chunks contain the *required blocks*.

This is a retrieval-only diagnostic. It does not judge the generated answer.
Each inner group means "any one of these locations is acceptable"; all outer
groups must be covered for the complete evidence to be present.
"""

from dataclasses import dataclass

from app.models.chunk import ChunkRecord


@dataclass(frozen=True)
class EvidenceLocation:
    source_id: str
    block_id: str

    def __post_init__(self) -> None:
        if not self.source_id or not self.block_id:
            raise ValueError("来源ID和块ID均不能为空")


@dataclass(frozen=True)
class EvidenceCoverage:
    source_group_hits: list[bool]
    block_group_hits: list[bool]
    source_group_coverage_at_k: float
    required_evidence_coverage_at_k: float
    all_required_evidence_found: bool


def score_evidence_coverage(
    *,
    retrieved_chunks: list[ChunkRecord],
    required_groups: list[list[EvidenceLocation]],
    corpus_version: str,
    k: int = 5,
) -> EvidenceCoverage:
    """Compare Top-k chunks against AND-of-OR evidence locations.

    Source-only hits are shown alongside block hits to expose cases where the
    correct document was retrieved but the relevant row was not.
    """
    if k <= 0:
        raise ValueError("k必须大于0")
    if not corpus_version:
        raise ValueError("语料版本不能为空")
    if not required_groups or any(not group for group in required_groups):
        raise ValueError("必需证据组不能为空")

    top_chunks = retrieved_chunks[:k]
    if any(chunk.corpus_version != corpus_version for chunk in top_chunks):
        raise ValueError("检索片段的语料版本不匹配")

    found_sources = {chunk.document_id for chunk in top_chunks}
    found_blocks = {
        (chunk.document_id, block_id)
        for chunk in top_chunks
        for block_id in chunk.source_block_ids
    }
    source_hits = [
        any(location.source_id in found_sources for location in group)
        for group in required_groups
    ]
    block_hits = [
        any((location.source_id, location.block_id) in found_blocks for location in group)
        for group in required_groups
    ]
    group_count = len(required_groups)
    return EvidenceCoverage(
        source_group_hits=source_hits,
        block_group_hits=block_hits,
        source_group_coverage_at_k=sum(source_hits) / group_count,
        required_evidence_coverage_at_k=sum(block_hits) / group_count,
        all_required_evidence_found=all(block_hits),
    )
