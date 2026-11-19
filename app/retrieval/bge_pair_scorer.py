from typing import Any

import torch


class BGEPairScorer:
    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        batch_size: int = 4,
        max_length: int = 512,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(
                "batch_size必须大于0"
            )
        if max_length <= 0:
            raise ValueError(
                "max_length必须大于0"
            )

        self._tokenizer = tokenizer
        self._model = model
        self._batch_size = batch_size
        self._max_length = max_length

        self._model.eval()

    def __call__(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        if not pairs:
            return []

        all_scores: list[float] = []

        for start in range(
            0,
            len(pairs),
            self._batch_size,
        ):
            batch_pairs = pairs[
                start : start + self._batch_size
            ]

            inputs = self._tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=self._max_length,
            )

            with torch.inference_mode():
                outputs = self._model(
                    **inputs,
                    return_dict=True,
                )

            batch_scores = (
                outputs.logits
                .view(-1)
                .float()
                .tolist()
            )
            all_scores.extend(batch_scores)

        return all_scores
