"""Conservative offline warnings, not an automatic semantic correctness judge.

The known Policy conflict failure joins two different normative strengths. Detect that
surface pattern without banning legitimate denials about self-driving costs or
clearly separated descriptions of general and special rules. A clean screen is
still pending semantic review. This module is not wired into the live generator.
"""

from __future__ import annotations

import re
import unicodedata


_CONNECTOR = r"(?:或者|或|以及|及|与|和|、|/|即|就是|等同于|也就是|且|并且)"
_STRONG = r"(?:原则上)?(?:不得|禁止|不允许)"
_MIXED_STRENGTH = re.compile(
    rf"不提倡{_CONNECTOR}{_STRONG}|{_STRONG}{_CONNECTOR}不提倡"
)


def screen_normative_scope(result: dict) -> dict:
    """Flag mixed-strength wording in answer/detail without assigning a pass.

    Quotes explaining an incorrect phrase may also trigger a warning. A reviewer
    must read the sentence; the warning is intentionally not an automatic fail.
    Citation snippets are not scanned as if they were the model's own claims.
    """
    warnings: list[dict] = []
    visible_fields = [
        (field, result.get(field)) for field in ("answer", "detail")
        if isinstance(result.get(field), str) and result[field].strip()
    ]
    for field, text in visible_fields:
        normalized = unicodedata.normalize("NFKC", text)
        normalized = re.sub(r"[\s\u200b\ufeff“”‘’\"'`]+", "", normalized)
        for match in _MIXED_STRENGTH.finditer(normalized):
            warnings.append({
                "code": "mixed_normative_strength",
                "field": field,
                "matched_text": match.group(0),
                "reason": "不提倡与不得/禁止等强度不同；核对是否混写不同适用范围的规则，或只是在引用错误说法。",
            })
    if not visible_fields:
        warnings.append({
            "code": "missing_visible_text",
            "field": None,
            "matched_text": None,
            "reason": "无可检查的回答或说明，不能按未命中风险词判正确。",
        })
    return {
        "screening_version": "policy-conflict-normative-scope-screen-01",
        "screening_status": "warning" if warnings else "no_known_warning",
        "warnings": warnings,
        "semantic_review_status": "pending",
        "automatic_semantic_pass": False,
        "limitation": "仅覆盖已知混写句式，不判断完整语义、适用范围、材料是否齐全或引用支持度。",
    }
