import pytest

from app.evaluation.retrieval_metrics import recall_at_k, reciprocal_rank, mean_reciprocal_rank


def test_correct_retrieval() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-A", "DOC-C", "DOC-X"]
    result = recall_at_k(retrieved, relevant, 5)
    assert result == pytest.approx(1)



def test_2_correct_of_3_retrieval() -> None:
    relevant = {"DOC-A", "DOC-C", "DOC-D"}
    retrieved = ["DOC-A", "DOC-C", "DOC-X"]
    result = recall_at_k(retrieved, relevant, 5)
    assert result == pytest.approx(2 / 3)


def test_duplicate_retrieval_not_double_counted() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-A", "DOC-A", "DOC-X"]
    result = recall_at_k(retrieved, relevant, 5)
    assert result == pytest.approx(0.5)

def test_correct_in3_2retrieval() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-X", "DOC-D", "DOC-A"]
    result = recall_at_k(retrieved, relevant, 2)
    assert result == pytest.approx(0.0)


def test_none_retrieval() -> None:
    relevant = {"DOC-A", "DOC-C", "DOC-D"}
    retrieved = []
    result = recall_at_k(retrieved, relevant, 5)
    assert result == pytest.approx(0.0)


def test_zero_k_reject() -> None:
    relevant = {"DOC-A", "DOC-C", "DOC-D"}
    retrieved = ["DOC-A", "DOC-C", "DOC-X"]
    with pytest.raises(ValueError):
        recall_at_k(retrieved, relevant, 0)


def test_empty_relevant_ids_reject() -> None:
    relevant = set()
    retrieved = ["DOC-A", "DOC-C", "DOC-X"]
    with pytest.raises(ValueError):
        recall_at_k(retrieved, relevant, 5)


def test_first_relevant_rank_returns_one() -> None:
    relevant = {"DOC-A", "DOC-C", "DOC-D"}
    retrieved = ["DOC-A", "DOC-C", "DOC-X"]
    result = reciprocal_rank(retrieved, relevant)
    assert result == 1.0


def test_second_relevant_rank_returns_half() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-D", "DOC-C", "DOC-X"]
    result = reciprocal_rank(retrieved, relevant)
    assert result == 0.5


def test_multiple_relevant_uses_first_rank() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-X", "DOC-C", "DOC-A"]
    result = reciprocal_rank(retrieved, relevant)
    assert result == 0.5


def test_no_relevant_retrieved_returns_zero() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = ["DOC-D", "DOC-X"]
    result = reciprocal_rank(retrieved, relevant)
    assert result == 0.0


def test_empty_retrieved_returns_zero() -> None:
    relevant = {"DOC-A", "DOC-C"}
    retrieved = []
    result = reciprocal_rank(retrieved, relevant)
    assert result == 0.0


def test_empty_relevant_reject() -> None:
    relevant = set()
    retrieved = ["DOC-D", "DOC-X"]
    with pytest.raises(ValueError):
        reciprocal_rank(retrieved, relevant)


def test_MRR_for_half_correct() -> None:
    reciprocal_ranks = [1.0, 0.5, 0.0]
    result = mean_reciprocal_rank(reciprocal_ranks)
    assert result == pytest.approx(0.5)


def test_MRR_for_full_correct() -> None:
    reciprocal_ranks = [1.0, 1.0]
    result = mean_reciprocal_rank(reciprocal_ranks)
    assert result == pytest.approx(1.0)


def test_MRR_for_none_correct() -> None:
    reciprocal_ranks = [0.0, 0.0]
    result = mean_reciprocal_rank(reciprocal_ranks)
    assert result == pytest.approx(0.0)


def test_MRR_for_empty_rank() -> None:
    reciprocal_ranks = []
    with pytest.raises(ValueError):
        mean_reciprocal_rank(reciprocal_ranks)


def test_MRR_for_negative_rank() -> None:
    reciprocal_ranks = [1.0, 0.5, -0.1]
    with pytest.raises(ValueError):
        mean_reciprocal_rank(reciprocal_ranks)


def test_MRR_for_greaterthan_one_rank() -> None:
    reciprocal_ranks = [1.0, 0.5, 1.1]
    with pytest.raises(ValueError):
        mean_reciprocal_rank(reciprocal_ranks)
