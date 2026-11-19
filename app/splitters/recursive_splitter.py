from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text_recursively(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk size非法")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk overlap非法")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
        keep_separator="end",
        strip_whitespace=False,
        length_function=len,
    )
    return splitter.split_text(text)
