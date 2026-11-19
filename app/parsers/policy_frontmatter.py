from collections.abc import Iterable
from pathlib import Path

import yaml
from app.models.policy_metadata import (
    DeclaredPolicyMetadata,
)

ALLOWED_STATUSES = {
    "active",
    "disabled",
}


def parse_policy_status(
    text: str,
) -> str:
    metadata = parse_frontmatter_mapping(text)
    status = metadata.get("status")
    if status not in ALLOWED_STATUSES:
        raise ValueError(
            "status必须是active或disabled"
        )

    return status


def filter_active_policy_paths(
    paths: Iterable[Path],
) -> list[Path]:
    active_paths = []

    for path in paths:
        text = path.read_text(
            encoding="utf-8"
        )
        status = parse_policy_status(text)

        if status == "active":
            active_paths.append(path)

    return active_paths


def parse_frontmatter_mapping(
    text: str,
) -> dict[str, object]:
    lines = text.splitlines()

    if (
        not lines
        or lines[0].strip() != "---"
    ):
        raise ValueError(
            "缺少frontmatter"
        )

    closing_index = None

    for index, line in enumerate(
        lines[1:],
        start=1,
    ):
        if line.strip() == "---":
            closing_index = index
            break

    if closing_index is None:
        raise ValueError(
            "frontmatter没有结束"
        )

    frontmatter_text = "\n".join(
        lines[1:closing_index]
    )

    try:
        metadata = yaml.safe_load(
            frontmatter_text
        )
    except yaml.YAMLError as error:
        raise ValueError(
            "frontmatter格式错误"
        ) from error

    if not isinstance(metadata, dict):
        raise ValueError(
            "frontmatter必须是YAML对象"
        )

    return metadata


def parse_declared_policy_metadata(
    text: str,
) -> DeclaredPolicyMetadata:
    metadata = parse_frontmatter_mapping(text)
    return DeclaredPolicyMetadata.model_validate(
        metadata
    )
