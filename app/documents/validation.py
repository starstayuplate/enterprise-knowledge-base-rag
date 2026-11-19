from pathlib import Path
from hashlib import sha256

ALLOWED_SUFFIXES = {".md", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

def validate_filename(filename: str) -> str:
    safe_name = Path(filename).name
    if filename != safe_name:
        raise ValueError("文件名包含路径")
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("不支持的文件格式")

    return safe_name

def validate_content(
    content: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES
) -> str:
    if not content:
        raise ValueError("文件内容为空")
    if len(content) > max_bytes:
        raise ValueError("文件大小超过限制")
    return sha256(content).hexdigest()
