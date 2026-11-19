from app.models.conversation import ConversationMessage


class InMemorySessionStore:
    def __init__(self, max_turns: int = 3) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns必须大于0")
        self._max_messages = max_turns * 2
        self._histories: dict[str, list[ConversationMessage]] = {}

    def get_history(
        self,
        session_id: str,
    ) -> list[ConversationMessage]:
        conversation = self._histories.get(session_id, [])
        return list(conversation)

    def add_turn(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
    ) -> None:
        history = self._histories.setdefault(session_id, [])
        user_message = ConversationMessage(
            role="user",
            content=user_content,
        )
        assistant_message = ConversationMessage(
            role="assistant",
            content=assistant_content,
        )
        history.extend([user_message, assistant_message])
        del history[:-self._max_messages]
