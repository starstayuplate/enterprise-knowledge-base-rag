"""Score saved observations without confusing mock checks with model quality."""

from collections import Counter
from dataclasses import asdict

from app.evaluation.question_behavior import score_question_behavior


def evaluate_saved_observations(
    *,
    questions: list[dict],
    observations: list[dict],
    reviews: list[dict],
    run_kind: str,
) -> dict:
    """Join a verified question set to observations and output-specific reviews.

    A verified gold question is only a reference answer. A response can pass
    only after its own required semantic checks are explicitly supplied.
    """
    if run_kind not in {"real_model", "synthetic_mock"}:
        raise ValueError("run_kind必须为real_model或synthetic_mock")
    question_by_id = {item["question_id"]: item for item in questions}
    if len(question_by_id) != len(questions):
        raise ValueError("题集包含重复question_id")
    observed_by_id: dict[str, dict] = {}
    for item in observations:
        question_id = item.get("question_id")
        if question_id not in question_by_id or question_id in observed_by_id:
            raise ValueError(f"观测题目ID未知或重复：{question_id}")
        if item.get("question") != question_by_id[question_id]["question"]:
            raise ValueError(f"观测题干与冻结题集不一致：{question_id}")
        if not isinstance(item.get("result"), dict):
            raise ValueError(f"观测结果必须是对象：{question_id}")
        observed_by_id[question_id] = item

    review_by_id: dict[str, dict] = {}
    for item in reviews:
        question_id = item.get("question_id")
        if question_id not in observed_by_id or question_id in review_by_id:
            raise ValueError(f"人工评分没有对应观测或题目重复：{question_id}")
        if item.get("reviewer") not in {"learner", "codex"}:
            raise ValueError(f"人工评分缺少明确的reviewer来源：{question_id}")
        if not isinstance(item.get("checks"), dict):
            raise ValueError(f"人工评分checks必须是对象：{question_id}")
        review_by_id[question_id] = item

    rows = []
    for question in questions:
        question_id = question["question_id"]
        observation = observed_by_id.get(question_id)
        review = review_by_id.get(question_id)
        score = score_question_behavior(
            question,
            observation["result"] if observation is not None else None,
            review["checks"] if review is not None else None,
        )
        rows.append({
            **asdict(score),
            "reviewer": review["reviewer"] if review is not None else None,
            "observed": observation is not None,
        })
    outcomes = Counter(row["outcome"] for row in rows)
    passed = outcomes["pass"]
    return {
        "run_kind": run_kind,
        "question_count": len(questions),
        "observed_count": len(observed_by_id),
        "not_executed_count": outcomes["not_executed"],
        "automatic_or_review_fail_count": outcomes["fail"],
        "pending_human_review_count": outcomes["pending_human_review"],
        "fully_reviewed_pass_count": passed,
        "real_model_pass_count": passed if run_kind == "real_model" else 0,
        "synthetic_mock_logic_pass_count": passed if run_kind == "synthetic_mock" else 0,
        "questions": rows,
        "notice": "状态匹配不等于答案正确；仅本次观测结果的所有必需人工检查完成且通过，才记pass。Mock通过不计真实模型通过。",
    }
