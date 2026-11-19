from pathlib import Path

from app.models.document import DocumentCatalog


def load_document_catalog(path: Path) -> DocumentCatalog:
    if not path.exists():
        return DocumentCatalog()

    json_text = path.read_text(encoding="utf-8")
    return DocumentCatalog.model_validate_json(json_text)

def save_document_catalog(
    catalog: DocumentCatalog,
    path: Path,
) -> None:
    json_text = catalog.model_dump_json(indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(f"{path.name}.tmp")
    temp_path.write_text(json_text, encoding="utf-8")
    temp_path.replace(path)
