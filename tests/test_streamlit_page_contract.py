from pathlib import Path


STREAMLIT_APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_autoscroll_iframe_uses_valid_minimum_dimensions() -> None:
    source = STREAMLIT_APP.read_text(encoding="utf-8")
    helper = source.split("def render_chat_autoscroll() -> None:", 1)[1].split(
        "st.set_page_config(", 1
    )[0]

    assert "width=1" in helper
    assert "height=1" in helper
    assert "height=0" not in helper


def test_chat_controls_render_after_autoscroll_helper() -> None:
    source = STREAMLIT_APP.read_text(encoding="utf-8")

    autoscroll = source.index("render_chat_autoscroll()", source.index("with st.container(key=\"chat_shell\")"))
    presets = source.index('with st.container(key="preset_bar")', autoscroll)
    composer = source.index('with st.container(key="chat_composer")', presets)

    assert autoscroll < presets < composer


def test_document_links_use_browser_accessible_api_base_url() -> None:
    source = STREAMLIT_APP.read_text(encoding="utf-8")
    helper = source.split("def document_content_url", 1)[1].split(
        "def render_chat_autoscroll", 1
    )[0]

    assert '"PUBLIC_API_BASE_URL"' in source
    assert "PUBLIC_API_BASE_URL" in helper
    assert "f\"{API_BASE_URL}/documents/" not in helper


def test_general_knowledge_base_persists_and_deletes_conversations() -> None:
    source = STREAMLIT_APP.read_text(encoding="utf-8")

    assert "general_knowledge_base_conversations_v1" in source
    assert "synchronize_browser_conversation_history" in source
    assert 'key=f"delete_conversation_{conversation_id}"' in source
    assert 'vertical_alignment="top"' in source
    assert '[8, 1]' in source
    assert "max-height: 19rem" in source
    assert '[data-testid="stSidebarUserContent"]' in source
    assert 'overflow: hidden !important;' in source
    assert '[data-testid="stSidebarHeader"]' in source
    assert 'with st.container(key="sidebar_layout")' in source
    assert 'with st.container(key="sidebar_history_section")' in source
    assert 'with st.container(key="sidebar_documents")' in source
    assert ".st-key-sidebar_documents" in source
    assert "height: calc(100vh - 1rem) !important" in source
    assert "margin: 0 0 1rem" in source


def test_upload_refreshes_document_count_immediately() -> None:
    source = STREAMLIT_APP.read_text(encoding="utf-8")
    upload_helper = source.split("def render_upload_panel() -> None:", 1)[1].split(
        "@st.dialog", 1
    )[0]

    assert "api_client.upload_document" in upload_helper
    assert "st.session_state.document_count = len(" in upload_helper
    assert "api_client.list_documents()" in upload_helper
