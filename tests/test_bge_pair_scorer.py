from types import SimpleNamespace

import pytest
import torch

from app.retrieval.bge_pair_scorer import (
    BGEPairScorer,
)


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        pairs,
        **options,
    ):
        self.calls.append({
            "pairs": pairs,
            "options": options,
        })

        batch_size = len(pairs)
        return {
            "input_ids": torch.ones(
                (batch_size, 3),
                dtype=torch.long,
            ),
            "attention_mask": torch.ones(
                (batch_size, 3),
                dtype=torch.long,
            ),
        }


class FakeModel:
    def __init__(self) -> None:
        self.eval_called = False
        self.batch_sizes: list[int] = []
        self._score_batches = [
            [2.0, 8.0],
            [-1.0],
        ]

    def eval(self):
        self.eval_called = True
        return self

    def __call__(
        self,
        input_ids,
        attention_mask,
        return_dict,
    ):
        batch_number = len(self.batch_sizes)
        batch_size = input_ids.shape[0]
        self.batch_sizes.append(batch_size)

        scores = self._score_batches[
            batch_number
        ]
        return SimpleNamespace(
            logits=torch.tensor(
                scores,
                dtype=torch.float32,
            ).reshape(-1, 1),
        )


def test_scores_pairs_in_batches() -> None:
    tokenizer = FakeTokenizer()
    model = FakeModel()
    scorer = BGEPairScorer(
        tokenizer=tokenizer,
        model=model,
        batch_size=2,
        max_length=512,
    )
    pairs = [
        ("问题", "旧版正文"),
        ("问题", "新版正文"),
        ("问题", "无关正文"),
    ]

    scores = scorer(pairs)

    assert scores == [2.0, 8.0, -1.0]
    assert model.eval_called is True
    assert model.batch_sizes == [2, 1]

    assert len(tokenizer.calls) == 2
    assert tokenizer.calls[0]["pairs"] == pairs[:2]
    assert tokenizer.calls[1]["pairs"] == pairs[2:]

    for call in tokenizer.calls:
        assert call["options"] == {
            "padding": True,
            "truncation": True,
            "return_tensors": "pt",
            "max_length": 512,
        }


def test_empty_pairs_returns_empty() -> None:
    tokenizer = FakeTokenizer()
    model = FakeModel()
    scorer = BGEPairScorer(
        tokenizer=tokenizer,
        model=model,
        batch_size=2,
    )

    scores = scorer([])

    assert scores == []
    assert tokenizer.calls == []
    assert model.batch_sizes == []


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("batch_size", 0, "batch_size必须大于0"),
        ("max_length", 0, "max_length必须大于0"),
    ],
)
def test_rejects_non_positive_configuration(
    parameter: str,
    value: int,
    message: str,
) -> None:
    arguments = {
        "tokenizer": FakeTokenizer(),
        "model": FakeModel(),
        "batch_size": 2,
        "max_length": 512,
    }
    arguments[parameter] = value

    with pytest.raises(
        ValueError,
        match=message,
    ):
        BGEPairScorer(**arguments)
