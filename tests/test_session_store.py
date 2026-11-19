from app.services.session_store import InMemorySessionStore


def test_store_keeps_only_recent_turns() -> None:
    session_store = InMemorySessionStore(max_turns=2)
    session_id = "session-001"
    user_content1 = "几点上班不迟到？"
    assistant_content1 = "助手回答1"
    user_content2 = "加班的餐费补贴多少？"
    assistant_content2 = "助手回答2"
    user_content3 = "出差的酒店规格是什么？"
    assistant_content3 = "助手回答3"
    session_store.add_turn(
        session_id,
        user_content=user_content1,
        assistant_content=assistant_content1,
    )
    session_store.add_turn(
        session_id,
        user_content=user_content2,
        assistant_content=assistant_content2,
    )
    session_store.add_turn(
        session_id,
        user_content=user_content3,
        assistant_content=assistant_content3,
    )
    history = session_store.get_history(session_id)
    actual = [
        (message.role, message.content)
        for message in history
    ]
    assert actual == [
        ("user", user_content2),
        ("assistant", assistant_content2),
        ("user", user_content3),
        ("assistant", assistant_content3),
    ]


def test_store_isolates_different_sessions() -> None:
    session_store = InMemorySessionStore(max_turns=2)

    user_content1 = "用户问题1"
    assistant_content1 = "助手回答1"

    user_content2 = "用户问题2"
    assistant_content2 = "助手回答2"
    session_store.add_turn(
        "session-A",
        user_content=user_content1,
        assistant_content=assistant_content1,
    )
    session_store.add_turn(
        "session-B",
        user_content=user_content2,
        assistant_content=assistant_content2,
    )
    session_a_history = session_store.get_history("session-A")
    actual_a = [
        (message.role, message.content)
        for message in session_a_history
    ]

    session_b_history = session_store.get_history("session-B")
    actual_b = [
        (message.role, message.content)
        for message in session_b_history
    ]

    assert actual_a == [
        ("user", user_content1),
        ("assistant", assistant_content1),
    ]
    assert actual_b == [
        ("user", user_content2),
        ("assistant", assistant_content2),
    ]
