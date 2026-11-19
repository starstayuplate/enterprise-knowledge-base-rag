"""Idempotently seed the reviewed enterprise-policy demo documents."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_ROOT = PROJECT_ROOT / "demo" / "portfolio-v1" / "enterprise-policies"
DEFAULT_API_URL = "http://127.0.0.1:18000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policy_paths = sorted(POLICY_ROOT.glob("*.md"))
    if len(policy_paths) != 6:
        raise RuntimeError("Expected exactly 6 reviewed enterprise-policy files")

    with httpx.Client(base_url=args.api_url, timeout=120.0) as client:
        response = client.get("/documents")
        response.raise_for_status()
        existing_by_filename = {
            item["source_filename"]: item for item in response.json()
        }

        uploaded: list[str] = []
        skipped: list[str] = []
        for path in policy_paths:
            expected_hash = sha256(path.read_bytes()).hexdigest()
            existing = existing_by_filename.get(path.name)
            if existing:
                if existing["content_hash"] != expected_hash:
                    raise RuntimeError(
                        f"Existing document differs from whitelist: {path.name}"
                    )
                skipped.append(path.name)
                continue
            with path.open("rb") as document:
                upload = client.post(
                    "/documents",
                    files={"file": (path.name, document, "text/markdown")},
                )
            upload.raise_for_status()
            uploaded.append(path.name)

        reindex = client.post("/documents/reindex")
        reindex.raise_for_status()
        documents = client.get("/documents")
        documents.raise_for_status()

    final_filenames = {item["source_filename"] for item in documents.json()}
    missing = {path.name for path in policy_paths} - final_filenames
    if missing:
        raise RuntimeError(f"Seeded knowledge base is missing: {sorted(missing)}")

    report = {
        "uploaded_count": len(uploaded),
        "skipped_count": len(skipped),
        "document_count": len(documents.json()),
        "chunk_count": reindex.json().get("chunk_count"),
        "mode_label": "演示模式",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Enterprise policy demo seed passed")


if __name__ == "__main__":
    main()
