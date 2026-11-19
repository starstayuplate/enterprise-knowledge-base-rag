from pathlib import Path

import pytest
from datetime import date
from pydantic import ValidationError

from app.parsers.policy_frontmatter import (
    filter_active_policy_paths,
    parse_policy_status,
    parse_declared_policy_metadata,
)


def test_reads_status_from_frontmatter_only() -> None:
    text = """---
document_id: DOC-009
status: disabled
---

正文中即使出现 status: active，
也不能覆盖头部状态。
"""

    assert parse_policy_status(text) == "disabled"


def test_keeps_only_active_policy_paths(
    tmp_path: Path,
) -> None:
    active_path = tmp_path / "active.md"
    disabled_path = tmp_path / "disabled.md"

    active_path.write_text(
        "---\n"
        "status: active\n"
        "---\n"
        "当前有效制度",
        encoding="utf-8",
    )
    disabled_path.write_text(
        "---\n"
        "status: disabled\n"
        "---\n"
        "历史制度",
        encoding="utf-8",
    )

    result = filter_active_policy_paths([
        active_path,
        disabled_path,
    ])

    assert result == [active_path]


@pytest.mark.parametrize(
    "text",
    [
        (
            "---\n"
            "document_id: DOC-001\n"
            "---\n"
            "没有status"
        ),
        (
            "---\n"
            "status: archived\n"
            "---\n"
            "未知状态"
        ),
    ],
)
def test_rejects_missing_or_unknown_status(
    text: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="status",
    ):
        parse_policy_status(text)


def test_rejects_missing_frontmatter() -> None:
    with pytest.raises(
        ValueError,
        match="frontmatter",
    ):
        parse_policy_status(
            "# 没有frontmatter"
        )


def test_reads_from_frontmatter_only() -> None:
    text = """---
    document_id: DOC-011
    source_filename: DOC-011_加班餐费补贴规定.md
    version: "3.0"
    effective_date: "2022-08-01"
    status: active
    ---
    正文中的 status: disabled 不应覆盖头部。
    """
    result = parse_declared_policy_metadata(text)
    assert result.document_id == "DOC-011"
    assert result.status == "active"
    assert result.effective_date == date(2022, 8, 1)


def test_reject_frontmatter_with_no_version() -> None:
    text = """---
    document_id: DOC-011
    source_filename: DOC-011_加班餐费补贴规定.md
    effective_date: "2022-08-01"
    status: active
    ---
    正文中的 status: disabled 不应覆盖头部。
    """
    with pytest.raises(ValidationError):
        parse_declared_policy_metadata(text)
