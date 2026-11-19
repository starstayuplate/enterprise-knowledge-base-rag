import re
from difflib import SequenceMatcher

from app.models.generation import GenerationResult
from app.models.source_retrieval import SourceRetrievalResponse


_STATUS_LABELS = {
    "answered": "已根据知识库回答",
    "refused": "知识库依据不足",
    "conflict": "发现制度冲突",
    "evidence_retrieved": "已检索来源，尚未生成结论",
    "no_evidence": "未检索到来源",
}


def format_status_label(status: str) -> str:
    return _STATUS_LABELS.get(
        status,
        "未知状态",
    )


def format_page_label(
    page_number: int | None,
) -> str:
    if page_number is None:
        return "无页码"

    return f"第 {page_number} 页"


def build_assistant_message(
    result: GenerationResult | SourceRetrievalResponse,
) -> dict[str, object]:
    if isinstance(result, SourceRetrievalResponse):
        evidence_count = len(result.evidence)
        if result.status == "evidence_retrieved":
            content = (
                f"已从来源语料中检索到 {evidence_count} 条候选来源。"
                "当前阶段只完成检索，尚未生成或确认制度结论。"
            )
        else:
            content = (
                "在当前限定范围内未检索到候选来源。"
                "当前阶段未生成制度结论。"
            )
        return {
            "role": "assistant",
            "content": content,
            "status": result.status,
            "generation_performed": result.generation_performed,
            "evidence": [
                item.model_dump(mode="json")
                for item in result.evidence
            ],
            "trace": result.trace.model_dump(mode="json"),
        }

    content = result.answer or result.detail

    if content is None:
        raise ValueError("生成结果缺少可显示内容")

    citations = [
        citation.model_dump()
        for citation in result.citations
    ]

    return {
        "role": "assistant",
        "content": content,
        "status": result.status,
        "citations": citations,
    }


_MARKDOWN_SECTION_PATTERN = re.compile(r"(?m)(?=^#{2,6}\s+\S)")
_SEARCHABLE_TEXT_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def _searchable_text(text: str) -> str:
    return "".join(_SEARCHABLE_TEXT_PATTERN.findall(text)).lower()


def _relevant_markdown_section(
    text: str,
    relevance_text: str,
) -> str:
    sections = [
        section.strip()
        for section in _MARKDOWN_SECTION_PATTERN.split(text)
        if section.strip().startswith("##")
    ]
    if not sections:
        return text

    needle = _searchable_text(relevance_text)
    if not needle:
        return text

    def score(section: str) -> tuple[int, int]:
        searchable_section = _searchable_text(section)
        longest_match = SequenceMatcher(
            None,
            needle,
            searchable_section,
            autojunk=False,
        ).find_longest_match()
        heading = section.splitlines()[0]
        heading_match = SequenceMatcher(
            None,
            needle,
            _searchable_text(heading),
            autojunk=False,
        ).find_longest_match()
        return heading_match.size, longest_match.size

    best = max(sections, key=score)
    heading_score, body_score = score(best)
    if max(heading_score, body_score) < 2:
        return text
    return best


def format_snippet(
    snippet: str,
    relevance_text: str | None = None,
) -> str:
    text = snippet.strip()
    lines = text.splitlines()

    if not lines or lines[0].strip() != "---":
        cleaned = text
    else:
        cleaned = text

        for index, line in enumerate(
            lines[1:],
            start=1,
        ):
            if line.strip() == "---":
                cleaned = "\n".join(
                    lines[index + 1:]
                ).strip()
                break

    if relevance_text:
        return _relevant_markdown_section(cleaned, relevance_text)
    return cleaned
