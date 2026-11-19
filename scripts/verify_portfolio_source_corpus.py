"""Validate the deployable public-source whitelist and fail closed."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.source_corpus_chunk_loader import load_source_corpus_chunks
from app.services.source_corpus_loader import load_source_corpus_metadata


PACKAGE_ROOT = PROJECT_ROOT / "demo" / "portfolio-v1"
CORPUS_ROOT = PACKAGE_ROOT / "source-corpus"
ENTERPRISE_POLICY_ROOT = PACKAGE_ROOT / "enterprise-policies"
WHITELIST_MANIFEST = PACKAGE_ROOT / "whitelist-manifest.json"
FORBIDDEN_NAMES = {"raw", "sealed", "questions", "evaluation"}
CONTACT_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "mobile": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "landline": re.compile(r"(?<!\d)0\d{2,3}-\d{7,8}(?!\d)"),
    "wechat": re.compile(r"微信同号"),
    "windows_path": re.compile(r"[A-Za-z]:\\"),
}


class CharacterTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise ValueError("Portfolio validation requires raw tokenization")
        return list(range(len(text)))


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify() -> dict[str, int]:
    whitelist = json.loads(WHITELIST_MANIFEST.read_text(encoding="utf-8"))
    if whitelist.get("contains_real_contact_information") is not False:
        raise ValueError("Whitelist must declare that contact data is absent")
    if whitelist.get("mode_label") != "演示模式":
        raise ValueError("Whitelist must use the 演示模式 label")

    expected_files: set[str] = set()
    for item in whitelist.get("files", []):
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe whitelist path: {relative}")
        if any(name in part.lower() for part in relative.parts for name in FORBIDDEN_NAMES):
            raise ValueError(f"Forbidden dataset path: {relative}")
        path = (PACKAGE_ROOT / relative).resolve()
        path.relative_to(PACKAGE_ROOT.resolve())
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Size mismatch: {relative}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {relative}")
        expected_files.add(relative.as_posix())

    source_files = {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in CORPUS_ROOT.rglob("*")
        if path.is_file()
    }
    enterprise_files = {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in ENTERPRISE_POLICY_ROOT.rglob("*")
        if path.is_file()
    }
    actual_files = source_files | enterprise_files
    if actual_files != expected_files:
        raise ValueError("Source whitelist contains unrecorded or missing files")

    if len(enterprise_files) != 6:
        raise ValueError("Enterprise policy demo must contain exactly 6 files")
    if whitelist.get("enterprise_policy_document_count") != 6:
        raise ValueError("Enterprise policy count declaration is invalid")

    for path in actual_files:
        text = (PACKAGE_ROOT / path).read_text(encoding="utf-8")
        for label, pattern in CONTACT_PATTERNS.items():
            if pattern.search(text):
                raise ValueError(f"{path} contains forbidden {label}")

    metadata = load_source_corpus_metadata(CORPUS_ROOT)
    chunks = load_source_corpus_chunks(
        CORPUS_ROOT,
        tokenizer=CharacterTokenizer(),
    )
    source_ids = {item.document_id for item in metadata}
    if source_ids != {f"SYSU-{index:03d}" for index in range(1, 33)}:
        raise ValueError("The 32-source ID set is incomplete")
    if not chunks:
        raise ValueError("No searchable evidence blocks were loaded")
    return {
        "document_count": len(metadata),
        "chunk_count": len(chunks),
        "source_file_count": len(source_files),
        "enterprise_policy_file_count": len(enterprise_files),
        "whitelisted_file_count": len(actual_files),
    }


def main() -> None:
    result = verify()
    print(json.dumps(result, ensure_ascii=False))
    print("Portfolio source corpus verification passed")


if __name__ == "__main__":
    main()
