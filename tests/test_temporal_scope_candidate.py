from app.generation.generator import build_messages
from app.generation.temporal_scope_candidate import (
    TEMPORAL_SCOPE_RULE,
    apply_temporal_scope_prompt,
)


def test_temporal_rule_requires_known_history_and_unknown_target_together() -> None:
    messages = apply_temporal_scope_prompt(
        build_messages("2022年的三类例外到2026年仍有效吗？", "[证据 1]")
    )

    assert messages[0]["content"].count(TEMPORAL_SCOPE_RULE) == 1
    assert "先写出历史证据能够直接支持的事实" in messages[0]["content"]
    assert "不能确认目标年份" in messages[0]["content"]

