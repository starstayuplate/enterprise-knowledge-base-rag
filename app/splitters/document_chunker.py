from app.models.chunk import ChunkRecord
from app.models.document import ParsedDocument
from app.splitters.recursive_splitter import split_text_recursively
from app.splitters.token_counter import count_tokens


def chunk_document(
    document_units: list[ParsedDocument],
    tokenizer,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    if document_units:
        expected_document_id = document_units[0].document_id
        for document in document_units:
            if document.document_id != expected_document_id:
                raise ValueError("只能处理同一文档")

    for document in document_units:
        chunks = split_text_recursively(document.text, chunk_size, chunk_overlap)

        for chunk in chunks:
            chunk_index = len(records)
            tokens = count_tokens(chunk, tokenizer)

            document_chunk = ChunkRecord(
                chunk_id=f"{document.document_id}-chunk-{chunk_index:03d}",
                document_id=document.document_id,
                source_filename=document.source_filename,
                page_number=document.page_number,
                title=document.title,
                text=chunk,
                chunk_index=chunk_index,
                token_count=tokens,
            )
            records.append(document_chunk)

    return records
