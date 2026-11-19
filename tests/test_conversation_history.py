from app.ui.conversation_history import (
    build_conversation_history_payload,
    conversation_history_revision,
    normalize_conversation_history,
)


def test_normalize_conversation_history_restores_valid_records() -> None:
    payload = {
        "conversations": {
            "conversation-1": {
                "session_id": "web-1",
                "title": "年假有几天？",
                "updated_at": "2026-11-13T16:00+08:00",
                "messages": [
                    {"role": "user", "content": "年假有几天？"},
                    {
                        "role": "assistant",
                        "content": "五天。",
                        "status": "answered",
                    },
                ],
            }
        },
        "conversation_order": ["conversation-1"],
        "active_conversation_id": "conversation-1",
    }

    restored = normalize_conversation_history(
        payload,
        fallback_updated_at="fallback",
    )

    assert restored is not None
    assert restored["conversation_order"] == ["conversation-1"]
    assert restored["active_conversation_id"] == "conversation-1"
    assert restored["conversations"]["conversation-1"]["messages"][1][
        "status"
    ] == "answered"


def test_normalize_conversation_history_rejects_invalid_payload() -> None:
    assert (
        normalize_conversation_history(
            {"conversations": []},
            fallback_updated_at="fallback",
        )
        is None
    )


def test_conversation_history_revision_changes_with_messages() -> None:
    payload = build_conversation_history_payload(
        conversations={
            "conversation-1": {
                "session_id": "web-1",
                "title": "新对话",
                "updated_at": "2026-11-13T16:00+08:00",
                "messages": [],
            }
        },
        conversation_order=["conversation-1"],
        active_conversation_id="conversation-1",
    )
    first_revision = conversation_history_revision(payload)
    payload["conversations"]["conversation-1"]["messages"].append(
        {"role": "user", "content": "测试问题"}
    )

    assert conversation_history_revision(payload) != first_revision
