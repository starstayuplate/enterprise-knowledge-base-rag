import pytest

from app.splitters.recursive_splitter import split_text_recursively


def test_save_paragraph() -> None:
    text = "员工可以申请年假。\n\n申请前应完成审批。"
    chunk_size = 12
    chunk_overlap = 2
    result = split_text_recursively(text, chunk_size, chunk_overlap)
    assert result == ["员工可以申请年假。\n\n", "申请前应完成审批。"]


def test_character_split() -> None:
    text = "ABCDEFGHIJKL"
    chunk_size = 5
    chunk_overlap = 2
    result = split_text_recursively(text, chunk_size, chunk_overlap)
    assert result == ["ABCDE", "DEFGH", "GHIJK", "JKL"]


def test_empty_text() -> None:
    text = ""
    chunk_size = 5
    chunk_overlap = 2
    result = split_text_recursively(text, chunk_size, chunk_overlap)
    assert result == []


def test_rejects_zero_chunk_size() -> None:
    text = "ABCDEFGHIJKL"
    chunk_size = 0
    chunk_overlap = 2
    with pytest.raises(ValueError):
        split_text_recursively(text, chunk_size, chunk_overlap)


def test_rejects_overlap_equal_to_chunk_size() -> None:
    text = "ABCDEFGHIJKL"
    chunk_size = 5
    chunk_overlap = 5
    with pytest.raises(ValueError):
        split_text_recursively(text, chunk_size, chunk_overlap)


def test_rejects_negative_chunk_size() -> None:
    text = "ABCDEFGHIJKL"
    chunk_size = -1
    chunk_overlap = 0
    with pytest.raises(ValueError):
        split_text_recursively(text, chunk_size, chunk_overlap)


def test_rejects_negative_chunk_overlap() -> None:
    text = "ABCDEFGHIJKL"
    chunk_size = 5
    chunk_overlap = -1
    with pytest.raises(ValueError):
        split_text_recursively(text, chunk_size, chunk_overlap)
