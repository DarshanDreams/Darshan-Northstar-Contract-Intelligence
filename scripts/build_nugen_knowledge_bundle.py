from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "knowledge" / "manifest.json"
OUTPUT_PATH = ROOT / "data" / "nugen" / "alignment_knowledge_library.md"
ALREADY_UPLOADED_DOCUMENT_IDS = {"ORG-001"}


def build_bundle(manifest_path: Path = MANIFEST_PATH) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents = manifest.get("documents")
    if not isinstance(documents, list):
        raise ValueError("Knowledge manifest must contain a documents list")

    parts = [
        "# Northstar Synthetic Commercial Contract Policy Reference Library",
        "",
        "This library contains fictional policy references for software testing. It is not legal advice.",
        "",
    ]
    included = 0
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError("Knowledge manifest contains a malformed document entry")
        document_id = document.get("document_id")
        relative_path = document.get("path")
        if not isinstance(document_id, str) or not isinstance(relative_path, str):
            raise ValueError("Knowledge manifest entry is missing document_id or path")
        if document_id in ALREADY_UPLOADED_DOCUMENT_IDS:
            continue
        document_path = manifest_path.parent / relative_path
        text = document_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Synthetic knowledge document is empty: {document_id}")
        parts.extend([
            f"## Source document {document_id}: {document.get('title', document_id)}",
            "",
            text,
            "",
        ])
        included += 1
    if included == 0:
        raise ValueError("No new knowledge documents were available for the bundle")
    return "\n".join(parts).rstrip() + "\n"


def main() -> None:
    content = build_bundle()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
        "characters": len(content),
        "words": len(content.split()),
        "excluded_already_uploaded_ids": sorted(ALREADY_UPLOADED_DOCUMENT_IDS),
    }, indent=2))


if __name__ == "__main__":
    main()
