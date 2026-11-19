from fastapi.testclient import TestClient

from app.main import app, get_answer_service
from app.models.generation import Citation, GenerationResult


client = TestClient(app)


class _AnswerService:
    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        del session_id, question, allowed_document_ids
        return GenerationResult(
            status="answered",
            answer="网约车发票需要同时提供行程单。",
            citations=[
                Citation(
                    evidence_rank=1,
                    source_filename="SYSU-008.md",
                    document_id="SYSU-008",
                    chunk_id="SYSU-008-B005-part-00",
                    snippet="网约车发票及行程单。",
                )
            ],
        )


def test_root_serves_the_real_rag_chat_interface() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "差旅制度问答" in html
    assert 'href="http://127.0.0.1:8011/precheck"' in html
    assert 'id="history-list"' in html
    assert "travel_policy_rag_conversations_v1" in html
    assert "function renderHistory()" in html
    assert "function deleteConversation(conversationId)" in html
    assert 'deleteButton.className = "history-delete"' in html
    assert "conversations.filter((record) => record.id !== conversationId)" in html
    assert 'class="sidebar-lower"' in html
    assert "max-height: 286px" in html
    assert "const responseText = await response.text()" in html
    assert "问答服务暂时不可用" in html
    assert "function renderActiveConversation()" in html
    assert "localStorage.setItem" in html
    assert 'fetch("/answer"' in html
    assert 'fetch("/documents/metadata"' in html
    assert "受控 Mock" not in html
    assert "Demo" not in html
    assert ".innerHTML" not in html


def test_answer_endpoint_exposes_generated_rag_answer() -> None:
    app.dependency_overrides[get_answer_service] = lambda: _AnswerService()
    try:
        response = client.post(
            "/answer",
            json={
                "session_id": "web_test",
                "question": "网约车报销需要什么材料？",
            },
        )
    finally:
        del app.dependency_overrides[get_answer_service]

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "answered"
    assert payload["answer"] == "网约车发票需要同时提供行程单。"
    assert payload["citations"][0]["document_id"] == "SYSU-008"
