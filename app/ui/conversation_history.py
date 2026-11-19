import hashlib
import json


def normalize_conversation_history(
    payload: object,
    *,
    fallback_updated_at: str,
) -> dict | None:
    if not isinstance(payload, dict):
        return None

    raw_conversations = payload.get("conversations")
    if not isinstance(raw_conversations, dict):
        return None

    conversations: dict[str, dict] = {}
    for conversation_id, item in raw_conversations.items():
        if not isinstance(conversation_id, str) or not isinstance(item, dict):
            continue
        session_id = item.get("session_id")
        messages = item.get("messages")
        if not isinstance(session_id, str) or not isinstance(messages, list):
            continue
        valid_messages = [
            dict(message)
            for message in messages
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
            and isinstance(message.get("content"), str)
        ]
        title = item.get("title")
        updated_at = item.get("updated_at")
        conversations[conversation_id] = {
            "session_id": session_id,
            "title": title if isinstance(title, str) and title else "新对话",
            "updated_at": (
                updated_at
                if isinstance(updated_at, str) and updated_at
                else fallback_updated_at
            ),
            "messages": valid_messages,
        }

    if not conversations:
        return None

    raw_order = payload.get("conversation_order")
    order: list[str] = []
    if isinstance(raw_order, list):
        for conversation_id in raw_order:
            if (
                isinstance(conversation_id, str)
                and conversation_id in conversations
                and conversation_id not in order
            ):
                order.append(conversation_id)
    order.extend(
        conversation_id
        for conversation_id in conversations
        if conversation_id not in order
    )

    active_id = payload.get("active_conversation_id")
    if not isinstance(active_id, str) or active_id not in conversations:
        active_id = order[0]

    return {
        "conversations": conversations,
        "conversation_order": order,
        "active_conversation_id": active_id,
    }


def build_conversation_history_payload(
    *,
    conversations: dict,
    conversation_order: list,
    active_conversation_id: str,
) -> dict:
    return {
        "version": 1,
        "conversations": conversations,
        "conversation_order": conversation_order,
        "active_conversation_id": active_conversation_id,
    }


def conversation_history_revision(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
