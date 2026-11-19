import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx
import streamlit as st
import streamlit.components.v1 as components

from app.ui.api_client import (
    ApiContractError,
    RagApiClient,
)
from app.ui.conversation_history import (
    build_conversation_history_payload,
    conversation_history_revision,
    normalize_conversation_history,
)
from app.ui.presentation import (
    build_assistant_message,
    format_page_label,
    format_status_label,
    format_snippet,
)


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
PUBLIC_API_BASE_URL = os.getenv(
    "PUBLIC_API_BASE_URL",
    API_BASE_URL,
).rstrip("/")
TRAVEL_RAG_UI_URL = os.getenv(
    "TRAVEL_RAG_UI_URL",
    "http://127.0.0.1:8020/",
)
AGENT_UI_URL = os.getenv(
    "AGENT_UI_URL",
    "http://127.0.0.1:8011/precheck",
)
api_client = RagApiClient(API_BASE_URL)
CHINA_STANDARD_TIME = timezone(timedelta(hours=8))
CONVERSATION_STORAGE_KEY = "general_knowledge_base_conversations_v1"
_browser_history_component = components.declare_component(
    "general_knowledge_base_history",
    path=str(
        Path(__file__).resolve().parent
        / "app"
        / "ui"
        / "browser_history_component"
    ),
)


def conversation_timestamp() -> str:
    return datetime.now(CHINA_STANDARD_TIME).isoformat(timespec="minutes")


def format_conversation_timestamp(value: str | None) -> str:
    if not value:
        return datetime.now(CHINA_STANDARD_TIME).strftime("%m/%d %H:%M")
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        parsed = datetime.now(CHINA_STANDARD_TIME)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=CHINA_STANDARD_TIME)
    return parsed.astimezone(CHINA_STANDARD_TIME).strftime("%m/%d %H:%M")


def document_content_url(document_id: str) -> str:
    encoded_id = quote(document_id, safe="")
    return f"{PUBLIC_API_BASE_URL}/documents/{encoded_id}/content"


def render_chat_autoscroll() -> None:
    st.iframe(
        """
        <script>
        (() => {
          const parentDocument = window.parent.document;
          const history = parentDocument.querySelector('.st-key-chat_history');
          if (!history) return;
          const scrollToLatest = () => {
            history.scrollTop = history.scrollHeight;
          };
          scrollToLatest();
          [60, 180, 420, 900].forEach((delay) => {
            window.setTimeout(scrollToLatest, delay);
          });
          const observer = new MutationObserver(scrollToLatest);
          observer.observe(history, { childList: true, subtree: true });
          window.setTimeout(() => observer.disconnect(), 5000);
        })();
        </script>
        """,
        # Streamlit 1.63 rejects a zero-height iframe and aborts the rest of
        # the page render. Keep the helper effectively invisible while using
        # the smallest valid dimensions so the preset bar and composer still
        # render after it.
        width=1,
        height=1,
        tab_index=-1,
    )

st.set_page_config(
    page_title="企业知识库助手",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --app-ink: #172033;
        --app-muted: #748096;
        --app-accent: #6d5dfc;
        --app-accent-strong: #5747e8;
        --app-sidebar: #111827;
        --app-sidebar-soft: #1b2434;
        --app-line: rgba(148, 163, 184, 0.18);
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 86% 8%, rgba(109, 93, 252, 0.08), transparent 28rem),
            #f7f8fb;
    }
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
        display: none;
    }
    #MainMenu,
    footer {
        visibility: hidden;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: none;
        padding: 1.25rem 3.25rem 7rem;
    }
    [data-testid="stSidebar"] {
        min-width: 340px;
        max-width: 340px;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
        background:
            radial-gradient(circle at 10% 0%, rgba(109, 93, 252, 0.18), transparent 18rem),
            linear-gradient(180deg, #111827 0%, #0b1220 100%);
    }
    [data-testid="stSidebarContent"] {
        padding: 1.4rem 1rem 2rem;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #e8edf6;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #9da9bb;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.08);
    }
    .sidebar-brand {
        margin: 0.1rem 0 1.35rem;
        padding: 0 0.15rem;
    }
    .sidebar-brand-kicker {
        margin-bottom: 0.38rem;
        color: #a89fff;
        font-size: 0.69rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }
    .sidebar-brand-title {
        color: #ffffff;
        font-size: 1.18rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .sidebar-section-label {
        margin: 1.45rem 0 0.65rem;
        color: #8793a7;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    [data-testid="stSidebar"] .stButton > button {
        min-height: 2.48rem;
        justify-content: flex-start;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 0.72rem;
        color: #dce3ee;
        background: rgba(255, 255, 255, 0.045);
        box-shadow: none;
        font-weight: 560;
        transition: all 160ms ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(168, 159, 255, 0.45);
        color: #ffffff;
        background: rgba(109, 93, 252, 0.13);
        transform: translateY(-1px);
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        border-color: rgba(168, 159, 255, 0.35);
        color: #ffffff;
        background: linear-gradient(135deg, #6d5dfc, #5747e8);
        box-shadow: 0 10px 24px rgba(60, 45, 190, 0.24);
    }
    [data-testid="stSidebar"] div[class*="st-key-delete_conversation_"] button {
        min-height: 2.48rem;
        justify-content: center;
        padding: 0;
        color: #8f9bad;
        background: transparent;
    }
    [data-testid="stSidebar"] div[class*="st-key-delete_conversation_"] button:hover {
        border-color: rgba(251, 113, 133, 0.45);
        color: #fb7185;
        background: rgba(251, 113, 133, 0.08);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        margin-bottom: 0.55rem;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 0.78rem;
        background: rgba(255, 255, 255, 0.035);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details > summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] details > summary:hover,
    [data-testid="stSidebar"] [data-testid="stExpander"] details > summary:focus,
    [data-testid="stSidebar"] [data-testid="stExpander"] details > summary:focus-visible,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary {
        color: #e8edf6 !important;
        background: rgba(255, 255, 255, 0.045) !important;
        font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary {
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
        background: rgba(109, 93, 252, 0.11) !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary *,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
        color: #e8edf6 !important;
        fill: currentColor !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-delete_document_"] button {
        min-height: 2.38rem;
        justify-content: center;
        padding: 0;
        color: #aeb8c8;
        background: rgba(255, 255, 255, 0.025);
    }
    [data-testid="stSidebar"] div[class*="st-key-delete_document_"] button:hover {
        border-color: rgba(251, 113, 133, 0.45);
        color: #fb7185;
        background: rgba(251, 113, 133, 0.08);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        border-color: rgba(255, 255, 255, 0.1);
        background: rgba(255, 255, 255, 0.065);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        border-color: #ffffff;
        color: #172033 !important;
        background: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button *,
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p {
        color: #172033 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small,
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] p {
        color: #b8c3d3 !important;
        opacity: 1 !important;
    }
    .st-key-app_header {
        position: sticky;
        top: 0;
        z-index: 999;
        margin: -0.2rem -0.2rem 1.75rem;
        padding: 0.7rem 0.2rem 1rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(247, 248, 251, 0.88);
        backdrop-filter: blur(16px);
    }
    .app-heading {
        text-align: right;
    }
    .app-heading h1 {
        margin: 0;
        color: var(--app-ink);
        font-size: clamp(1.65rem, 3vw, 2.45rem);
        font-weight: 820;
        letter-spacing: -0.05em;
    }
    .app-heading p {
        margin: 0.45rem 0 0;
        color: var(--app-muted);
        font-size: 0.88rem;
    }
    [data-testid="stChatMessage"] {
        max-width: 960px;
        margin-left: 0;
        margin-right: auto;
        border-radius: 1rem;
        text-align: left;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        text-align: left;
    }
    [data-testid="stChatInput"] {
        max-width: 960px;
        margin-left: 0;
        margin-right: auto;
    }
    @media (max-width: 900px) {
        [data-testid="stSidebar"] {
            min-width: 300px;
            max-width: 300px;
        }
        [data-testid="stMainBlockContainer"] {
            padding-inline: 1.25rem;
        }
    }

    /* Unified knowledge-base workspace. */
    :root {
        --app-ink: #0b1220;
        --app-muted: #657184;
        --app-accent: #6947f5;
        --app-accent-strong: #5735dd;
        --app-mint: #55d8b4;
        --app-mint-soft: #e7fbf5;
        --app-sidebar: #101a2e;
        --app-sidebar-soft: #1b2942;
    }
    [data-testid="stAppViewContainer"] {
        height: 100vh;
        overflow: hidden;
        background: #eef1f5;
    }
    [data-testid="stMain"] {
        height: 100vh;
        overflow: hidden;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        height: 100vh;
        max-height: 100vh;
        padding: 1rem 2.1rem;
        overflow: hidden;
    }
    [data-testid="stSidebar"] {
        min-width: 330px;
        max-width: 330px;
        background:
            radial-gradient(circle at 100% 0%, rgba(105, 71, 245, 0.23), transparent 20rem),
            radial-gradient(circle at 0% 100%, rgba(85, 216, 180, 0.12), transparent 18rem),
            #101a2e;
    }
    [data-testid="stSidebarHeader"] {
        display: none !important;
    }
    [data-testid="stSidebarContent"] {
        height: 100vh;
        max-height: 100vh;
        padding: 0.85rem 1rem 1rem;
        overflow: hidden !important;
        box-sizing: border-box;
    }
    [data-testid="stSidebarUserContent"] {
        height: 100%;
        max-height: 100%;
        overflow: hidden !important;
    }
    .st-key-sidebar_layout {
        display: flex;
        flex-direction: column;
        gap: 0 !important;
        height: 100%;
        min-height: 0;
        overflow: hidden;
    }
    .st-key-sidebar_layout > [data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_top),
    .st-key-sidebar_layout > [data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_documents) {
        flex: 0 0 auto !important;
        min-height: 0;
    }
    .st-key-sidebar_layout > [data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_history_section) {
        flex: 1 1 auto !important;
        min-height: 8rem;
        overflow: hidden;
    }
    .st-key-sidebar_history_section {
        display: flex;
        flex-direction: column;
        gap: 0 !important;
        height: 100%;
        min-height: 0;
        overflow: hidden;
    }
    .st-key-sidebar_history_section > [data-testid="stLayoutWrapper"]:has(> .st-key-sidebar_history) {
        flex: 1 1 auto !important;
        min-height: 0;
        overflow: hidden;
    }
    .st-key-sidebar_documents {
        max-height: 22rem;
        padding-right: 0.12rem;
        overflow-y: auto;
        scrollbar-width: thin;
        scrollbar-color: #40506a transparent;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        margin-bottom: 0.85rem;
        padding: 0.1rem 0.2rem 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .sidebar-brand-copy {
        display: flex;
        align-items: center;
        gap: 0.72rem;
    }
    .sidebar-brand-mark {
        display: grid;
        place-items: center;
        width: 2.55rem;
        height: 2.55rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 0.85rem;
        color: #ffffff;
        background: linear-gradient(145deg, rgba(105, 71, 245, 0.9), rgba(85, 216, 180, 0.45));
        font-size: 0.75rem;
        font-weight: 900;
    }
    .sidebar-brand-kicker {
        margin: 0;
        color: #8796ad;
        font-size: 0.58rem;
        letter-spacing: 0.13em;
    }
    .sidebar-brand-title {
        font-size: 1rem;
    }
    .sidebar-live-dot {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        color: #b5c1d2;
        font-size: 0.68rem;
        white-space: nowrap;
    }
    .sidebar-live-dot::before {
        content: "";
        width: 0.42rem;
        height: 0.42rem;
        border-radius: 50%;
        background: var(--app-mint);
        box-shadow: 0 0 0 0.28rem rgba(85, 216, 180, 0.11);
    }
    .sidebar-app-nav {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin: 0 0 1rem;
    }
    .sidebar-app-nav a {
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 2.45rem;
        border: 1px solid #354761;
        border-radius: 0.72rem;
        color: #dce3ee;
        background: #17243c;
        text-decoration: none;
        font-size: 0.7rem;
        font-weight: 750;
    }
    .sidebar-app-nav a:hover {
        border-color: #7c68ff;
        color: #ffffff;
        background: rgba(105, 71, 245, 0.18);
    }
    .st-key-sidebar-new-conversation button {
        min-height: 2.85rem !important;
        justify-content: flex-start !important;
        border-color: rgba(85, 216, 180, 0.34) !important;
        border-radius: 0.82rem !important;
        color: #dffbf3 !important;
        background: rgba(85, 216, 180, 0.09) !important;
        box-shadow: none !important;
    }
    .st-key-sidebar-new-conversation button:hover {
        background: rgba(85, 216, 180, 0.15) !important;
    }
    .sidebar-history-label {
        margin: 0.9rem 0 0.45rem;
        color: #77869c;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.12em;
    }
    .st-key-sidebar_history {
        height: 100%;
        max-height: 19rem;
        min-height: 0;
        overflow-y: auto;
        padding-right: 0.18rem;
        scrollbar-width: thin;
        scrollbar-color: #40506a transparent;
    }
    [data-testid="stSidebar"] div[class*="st-key-open_conversation_"] button {
        min-height: 3rem;
        justify-content: flex-start;
        border: 1px solid transparent;
        border-radius: 0.75rem;
        color: #d8deea;
        background: transparent;
        box-shadow: none;
        text-align: left;
        line-height: 1.35;
    }
    [data-testid="stSidebar"] div[class*="st-key-open_conversation_"] button:hover {
        border-color: rgba(255, 255, 255, 0.1);
        color: #ffffff;
        background: rgba(255, 255, 255, 0.06);
    }
    [data-testid="stSidebar"] div[class*="st-key-open_conversation_"] button[kind="primary"] {
        border-color: rgba(85, 216, 180, 0.28);
        color: #ffffff;
        background: rgba(85, 216, 180, 0.1);
        box-shadow: none;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"] {
        position: relative;
        margin-bottom: 0.38rem;
        min-height: 3.25rem;
        padding: 0.52rem 2.25rem 0.52rem 0.68rem;
        border: 1px solid transparent;
        border-radius: 0.75rem;
        background: transparent;
        box-sizing: border-box;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_active_"] {
        border-color: rgba(85, 216, 180, 0.28);
        background: rgba(85, 216, 180, 0.1);
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button {
        min-height: auto !important;
        padding: 0 !important;
        border: 0 !important;
        border-radius: 0 !important;
        color: #d8deea !important;
        background: transparent !important;
        box-shadow: none !important;
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button:hover {
        color: #ffffff !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button
    > div {
        width: 100% !important;
        margin-right: auto !important;
        justify-content: flex-start !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button
    > div > span {
        display: block !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button
    [data-testid="stMarkdownContainer"] {
        width: 100%;
        text-align: left;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button p {
        width: 100%;
        max-width: 100%;
        margin: 0;
        color: #8492a8;
        font-size: 0.64rem;
        font-weight: 500;
        line-height: 1.2;
        text-align: left;
        white-space: normal;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-open_conversation_"] button strong {
        display: block;
        max-width: 100%;
        margin-bottom: 0.08rem;
        overflow: hidden;
        color: #d8deea;
        font-size: 0.78rem;
        font-weight: 750;
        line-height: 1.3;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    > div > [data-testid="stHorizontalBlock"] {
        position: static !important;
        display: block !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: none !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    [data-testid="stColumn"]:has(div[class*="st-key-delete_conversation_"]) {
        position: absolute !important;
        top: 0.42rem;
        right: 0.5rem;
        z-index: 2;
        width: 1.5rem !important;
        min-width: 1.5rem !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-conversation_card_"]
    div[class*="st-key-delete_conversation_"] button {
        width: 1.4rem !important;
        min-width: 1.4rem !important;
        height: 1.4rem !important;
        min-height: 1.4rem !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        border-radius: 0.38rem !important;
        color: #a4aec0 !important;
        background: transparent !important;
        line-height: 1 !important;
    }
    .sidebar-section-label {
        margin: 1.15rem 0 0.55rem;
        color: #7f8ca1;
    }
    [data-testid="stSidebar"] .stTextInput input {
        min-height: 2.65rem;
        border: 1px solid #30405a;
        border-radius: 0.72rem;
        color: #ffffff;
        background: #17243c;
    }
    [data-testid="stSidebar"] .stTextInput input::placeholder {
        color: #7e8ba0;
    }
    .sidebar-doc-status {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0.15rem 0 0.65rem;
        color: #8e9bb0;
        font-size: 0.67rem;
    }
    .sidebar-doc-status strong {
        color: #d9e2ef;
        font-size: 0.72rem;
    }
    [data-testid="stSidebar"] div[class*="st-key-document_card_"] {
        margin-bottom: 0.42rem;
        padding: 0.55rem 0.5rem;
        border: 1px solid transparent;
        border-radius: 0.75rem;
        background: rgba(255, 255, 255, 0.025);
    }
    [data-testid="stSidebar"] div[class*="st-key-document_card_"]:hover {
        border-color: #354761;
        background: #1b2942;
    }
    [data-testid="stSidebar"] div[class*="st-key-document_card_"] p {
        margin: 0;
        color: #edf2f8;
        font-size: 0.77rem;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }
    [data-testid="stSidebar"] div[class*="st-key-document_card_"] [data-testid="stCaptionContainer"] p {
        margin-top: 0.2rem;
        color: #8190a6;
        font-size: 0.65rem;
    }
    .doc-number {
        display: grid;
        place-items: center;
        width: 2rem;
        height: 2rem;
        border-radius: 0.62rem;
        color: #b9adff;
        background: rgba(105, 71, 245, 0.2);
        font-size: 0.62rem;
        font-weight: 900;
    }
    [data-testid="stSidebar"] div[class*="st-key-delete_document_"] button {
        min-height: 2rem;
        border-color: transparent;
        background: transparent;
    }
    .sidebar-lifecycle {
        margin-top: 1.2rem;
        padding: 0.95rem 0.15rem 0;
        border-top: 1px solid rgba(255, 255, 255, 0.09);
    }
    .sidebar-lifecycle span,
    .sidebar-lifecycle strong,
    .sidebar-lifecycle small {
        display: block;
    }
    .sidebar-lifecycle span {
        color: #7f8ca1;
        font-size: 0.62rem;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }
    .sidebar-lifecycle strong {
        margin-top: 0.42rem;
        color: #ffffff;
        font-size: 0.74rem;
    }
    .sidebar-lifecycle small {
        margin-top: 0.35rem;
        color: #8492a8;
        font-size: 0.65rem;
        line-height: 1.5;
    }
    .st-key-app_header {
        margin: 0 -0.15rem 1rem;
        padding: 0.45rem 0.15rem 0.9rem;
        background: rgba(238, 241, 245, 0.9);
    }
    .app-toolbar {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        min-height: 2.5rem;
    }
    .app-toolbar-dot {
        width: 0.48rem;
        height: 0.48rem;
        border-radius: 50%;
        background: var(--app-mint);
        box-shadow: 0 0 0 0.3rem rgba(85, 216, 180, 0.12);
    }
    .app-toolbar strong,
    .app-toolbar small {
        display: block;
    }
    .app-toolbar strong {
        color: var(--app-ink);
        font-size: 0.95rem;
    }
    .app-toolbar small {
        margin-top: 0.1rem;
        color: var(--app-muted);
        font-size: 0.66rem;
    }
    .st-key-clear_conversation button {
        min-height: 2.35rem;
        border-color: #d6dce5;
        border-radius: 0.7rem;
        color: #657184;
        background: #ffffff;
    }
    .assistant-welcome {
        max-width: 660px;
        margin: 2.2rem 0 1rem;
        padding: 1.05rem 1.15rem;
        border: 1px solid #dce2ea;
        border-radius: 0.35rem 1rem 1rem;
        color: #364258;
        background: #ffffff;
        box-shadow: 0 14px 36px rgba(16, 25, 44, 0.06);
    }
    .assistant-welcome strong {
        display: block;
        margin-bottom: 0.38rem;
        color: #0b1220;
        font-size: 0.8rem;
    }
    .assistant-welcome p {
        margin: 0;
        line-height: 1.7;
        font-size: 0.88rem;
    }
    div[class*="st-key-preset_question_"] button {
        min-height: 2.35rem;
        border: 1px solid #d9d2ff;
        border-radius: 999px;
        color: #5746bd;
        background: #f4f1ff;
        font-size: 0.72rem;
        white-space: nowrap;
    }
    div[class*="st-key-preset_question_"] button:hover {
        border-color: var(--app-accent);
        color: #ffffff;
        background: var(--app-accent);
    }
    .st-key-chat_shell {
        max-width: 1040px;
        height: calc(100vh - 4rem) !important;
        max-height: calc(100vh - 4rem) !important;
        flex: 0 0 auto !important;
        margin: 0 auto;
        padding: 1rem 1.8rem 0.75rem;
        overflow: hidden;
        border: 1px solid #d8dee8;
        border-radius: 1.65rem;
        background: #ffffff;
        box-shadow: 0 22px 64px rgba(16, 25, 44, 0.08);
    }
    .st-key-chat_shell > [data-testid="stLayoutWrapper"] {
        flex: 0 0 auto !important;
        min-height: 0;
    }
    .st-key-chat_shell > [data-testid="stLayoutWrapper"]:has(> .st-key-chat_history) {
        flex: 1 1 auto !important;
        min-height: 0;
        overflow: hidden;
    }
    .st-key-chat_shell .st-key-app_header {
        position: static;
        margin: 0 0 0.8rem;
        padding: 0 0 0.7rem;
        border-bottom: 1px solid #dce2ea;
        background: transparent;
        backdrop-filter: none;
    }
    .st-key-preset_bar {
        flex: 0 0 auto;
        margin-bottom: 0.45rem;
    }
    .st-key-chat_history {
        height: 100% !important;
        max-height: 100% !important;
        flex: 1 1 auto !important;
        min-height: 0;
        padding: 0.75rem 0.15rem 1.2rem;
        overflow-y: auto !important;
        overscroll-behavior: contain;
        scroll-behavior: smooth;
        scrollbar-width: thin;
        scrollbar-color: #b8c0cc transparent;
    }
    .st-key-chat_history [data-testid="stCustomComponentV1"] {
        min-height: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        overflow: hidden;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #dce2ea;
        background: #ffffff;
        box-shadow: 0 10px 26px rgba(16, 25, 44, 0.05);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        width: min(48rem, 82%);
        min-width: 0;
        max-width: 82%;
        margin-left: 0;
        margin-right: auto;
        border-radius: 0.38rem 1rem 1rem;
        background: #f8fafc;
        box-sizing: border-box;
        overflow: hidden;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        width: fit-content;
        min-width: 0;
        max-width: 68%;
        margin-left: auto;
        margin-right: 0;
        border-color: #17233b;
        border-radius: 1rem 0.38rem 1rem 1rem;
        color: #ffffff;
        background: #101b31;
        box-shadow: 0 12px 30px rgba(16, 27, 49, 0.14);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageAvatarUser"] {
        display: none;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stMarkdownContainer"] p {
        color: #ffffff;
    }
    [data-testid="stChatMessage"] [data-testid="stAlert"] {
        border-radius: 0.72rem;
        box-shadow: none;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stExpander"] {
        width: calc(100% - 0.75rem);
        max-width: calc(100% - 0.75rem);
        margin-top: 0.5rem;
        margin-right: 0.75rem;
        overflow: hidden;
        box-sizing: border-box;
        border-radius: 0.75rem;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        color: #ffffff;
        background: var(--app-accent) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stExpander"] details,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stExpander"] summary {
        max-width: 100%;
        box-sizing: border-box;
    }
    .assistant-answer-title {
        margin-bottom: 0.45rem;
        color: #0b1220;
        font-size: 0.8rem;
        font-weight: 800;
    }
    .answer-status-badge {
        display: inline-flex;
        margin-top: 0.35rem;
        padding: 0.25rem 0.48rem;
        border-radius: 0.42rem;
        color: #08785d;
        background: #e7faf4;
        font-size: 0.65rem;
        font-weight: 800;
    }
    .answer-status-badge.is-warning {
        color: #96600a;
        background: #fff5d9;
    }
    .answer-status-badge.is-conflict {
        color: #b02d3c;
        background: #fdebed;
    }
    .retrieval-loading {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        color: #59667a;
        font-size: 0.82rem;
    }
    .retrieval-loading::before {
        content: "";
        width: 0.72rem;
        height: 0.72rem;
        border: 2px solid #d8d2ff;
        border-top-color: var(--app-accent);
        border-radius: 50%;
        animation: retrieval-spin 0.8s linear infinite;
    }
    @keyframes retrieval-spin { to { transform: rotate(360deg); } }
    .st-key-chat_composer {
        flex: 0 0 auto;
        margin-top: 0.15rem;
        padding-top: 0.9rem;
        border-top: 1px solid #dce2ea;
    }
    .st-key-chat_composer [data-testid="stForm"] {
        padding: 0;
        border: 0;
    }
    .st-key-chat_composer [data-testid="stTextInput"] {
        margin: 0;
    }
    .st-key-chat_composer [data-testid="stTextInput"] input {
        min-height: 3.05rem;
        border: 1px solid #cfd6e2;
        border-radius: 0.88rem;
        color: #172033;
        background: #fbfcfe;
        box-shadow: none;
    }
    .st-key-chat_composer [data-testid="stTextInput"] input:focus {
        border-color: #8c7cff;
        box-shadow: 0 0 0 0.2rem rgba(105, 71, 245, 0.1);
    }
    .st-key-chat_composer [data-testid="stFormSubmitButton"] button {
        min-height: 3.05rem;
        border: 1px solid #111b30;
        border-radius: 0.88rem;
        color: #ffffff;
        background: #111b30;
        font-weight: 750;
    }
    .chat-footnote {
        margin: 0.55rem 0 0;
        color: #98a3b3;
        text-align: center;
        font-size: 0.64rem;
    }

    /* Match the travel-policy chat console while retaining KB management. */
    [data-testid="stMainBlockContainer"] {
        max-width: none;
        padding: 0;
    }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        gap: 0 !important;
    }
    .st-key-chat_shell {
        width: 100%;
        max-width: none;
        height: calc(100vh - 1rem) !important;
        max-height: calc(100vh - 1rem) !important;
        margin: 0 0 1rem;
        padding: 0;
        border: 0;
        border-radius: 0;
        background: #f4f6f8;
        box-shadow: none;
    }
    .st-key-chat_shell .st-key-app_header {
        min-height: 4.75rem;
        margin: 0;
        padding: 1.05rem 1.75rem;
        border-bottom: 1px solid #dce2ea;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 1px 0 rgba(220, 226, 234, 0.8);
        backdrop-filter: blur(12px);
    }
    .app-header-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        min-height: 2.6rem;
    }
    .app-header-copy strong,
    .app-header-copy small {
        display: block;
    }
    .app-header-copy strong {
        color: #0b1220;
        font-size: 1.02rem;
        letter-spacing: -0.015em;
    }
    .app-header-copy small {
        margin-top: 0.18rem;
        color: #7c8798;
        font-size: 0.74rem;
    }
    .app-header-meta {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .app-header-pill {
        display: inline-flex;
        align-items: center;
        min-height: 2rem;
        padding: 0.38rem 0.72rem;
        border: 1px solid #dce2ea;
        border-radius: 999px;
        color: #344054;
        background: #f8fafc;
        font-size: 0.7rem;
        font-weight: 750;
        white-space: nowrap;
    }
    .app-header-live {
        color: #08785d;
        border-color: #b9eadc;
        background: #e7faf4;
    }
    .app-header-live::before {
        content: "";
        width: 0.4rem;
        height: 0.4rem;
        margin-right: 0.42rem;
        border-radius: 50%;
        background: #20a17e;
        box-shadow: 0 0 0 0.22rem rgba(32, 161, 126, 0.1);
    }
    .st-key-chat_history {
        width: 100%;
        height: 100% !important;
        max-height: 100% !important;
        padding: 2.35rem max(1.9rem, calc((100% - 1040px) / 2)) 1.4rem;
        background:
            radial-gradient(circle at 84% 8%, rgba(105, 71, 245, 0.06), transparent 28%),
            #f4f6f8;
        box-sizing: border-box;
    }
    .assistant-welcome {
        max-width: 1040px;
        margin: min(7vh, 4.5rem) auto 1.4rem;
        padding: 0;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
    }
    .assistant-welcome .welcome-mark {
        display: grid;
        place-items: center;
        width: 3rem;
        height: 3rem;
        margin-bottom: 1rem;
        border-radius: 0.95rem;
        color: #ffffff;
        background: linear-gradient(135deg, #7c3aed, #4f46e5);
        box-shadow: 0 12px 28px rgba(109, 74, 255, 0.25);
        font-size: 1.05rem;
        font-weight: 900;
    }
    .assistant-welcome small {
        display: block;
        color: #7464ed;
        font-size: 0.68rem;
        font-weight: 850;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .assistant-welcome strong {
        margin: 0.7rem 0 0.35rem;
        color: #0b1220;
        font-size: clamp(1.55rem, 3vw, 2.25rem);
        letter-spacing: -0.04em;
    }
    .assistant-welcome p {
        color: #687386;
        font-size: 0.88rem;
    }
    .st-key-preset_bar {
        width: 100%;
        max-width: none;
        margin: 0;
        padding: 0.75rem max(1.9rem, calc((100% - 1040px) / 2)) 0.35rem;
        border-top: 1px solid #dce2ea;
        background: rgba(244, 246, 248, 0.94);
        box-sizing: border-box;
    }
    div[class*="st-key-preset_question_"] button {
        min-height: 2.25rem;
        border-color: #d9d2ff;
        border-radius: 999px;
        color: #4d3db7;
        background: #f4f1ff;
        box-shadow: none;
        white-space: normal;
    }
    .st-key-chat_history [data-testid="stChatMessage"] {
        width: 100%;
        max-width: 1040px;
        min-width: 0;
        margin: 0 auto 1.75rem;
        padding: 0;
        overflow: visible;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        box-sizing: border-box;
        gap: 0.75rem;
        align-items: flex-start;
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        width: fit-content;
        max-width: min(46rem, 72%);
        margin-left: auto;
        margin-right: 0;
        flex-direction: row-reverse;
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        width: min(56rem, 84%);
        margin-left: 0;
        margin-right: auto;
    }
    .st-key-chat_history [data-testid="stChatMessageContent"] {
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
        padding: 0.85rem 1rem;
        border: 1px solid #d6cff7;
        border-radius: 1.1rem 0.42rem 1.1rem 1.1rem;
        color: #2d2a46;
        background: linear-gradient(135deg, #f5f2ff 0%, #eef3ff 100%);
        box-shadow: 0 12px 30px rgba(76, 63, 145, 0.08);
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"]::before {
        content: none;
        display: none;
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stChatMessageContent"] {
        padding: 0.95rem 1.05rem;
        border: 1px solid #dce2ea;
        border-radius: 0.42rem 1.1rem 1.1rem;
        background: #ffffff;
        box-shadow: 0 14px 36px rgba(16, 25, 44, 0.06);
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarUser"],
    .st-key-chat_history [data-testid="stChatMessageAvatarAssistant"] {
        display: grid !important;
        place-items: center;
        flex: 0 0 2.15rem;
        width: 2.15rem;
        height: 2.15rem;
        border-radius: 0.7rem;
        font-size: 0 !important;
        box-shadow: none;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarUser"] {
        display: none !important;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarAssistant"] {
        color: #0b1220;
        background: var(--app-mint) !important;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarUser"] *,
    .st-key-chat_history [data-testid="stChatMessageAvatarAssistant"] * {
        display: none !important;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarUser"]::after,
    .st-key-chat_history [data-testid="stChatMessageAvatarAssistant"]::after {
        font-size: 0.72rem;
        font-weight: 900;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarUser"]::after {
        content: none;
    }
    .st-key-chat_history [data-testid="stChatMessageAvatarAssistant"]::after {
        content: "答";
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stMarkdownContainer"] p {
        color: #2d2a46;
    }
    .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stExpander"] {
        width: 100%;
        max-width: 100%;
        margin: 0.55rem 0 0;
    }
    .st-key-chat_composer {
        margin: 0;
        padding: 0.4rem max(1.9rem, calc((100% - 1040px) / 2)) 1.2rem;
        border-top: 0;
        background: rgba(244, 246, 248, 0.94);
        backdrop-filter: blur(12px);
    }
    .st-key-chat_composer [data-testid="stForm"] {
        max-width: 1040px;
        min-height: 3.85rem;
        margin: 0 auto;
        padding: 0.48rem 0.5rem 0.48rem 0.95rem;
        border: 1px solid #cfd6e1;
        border-radius: 1rem;
        background: #ffffff;
        box-shadow: 0 20px 55px rgba(16, 25, 44, 0.1);
        box-sizing: border-box;
    }
    .st-key-chat_composer [data-testid="stForm"]:focus-within {
        border-color: #9b8cff;
        box-shadow: 0 0 0 0.24rem rgba(109, 74, 255, 0.1), 0 20px 55px rgba(16, 25, 44, 0.1);
    }
    .st-key-chat_composer [data-testid="stTextInput"] input,
    .st-key-chat_composer [data-testid="stTextInput"] input:focus {
        min-height: 2.75rem;
        padding-left: 0;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
    }
    .st-key-chat_composer [data-testid="stTextInput"] [data-baseweb="input"],
    .st-key-chat_composer [data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
        border: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    .st-key-chat_composer [data-testid="stTextInputRootElement"],
    .st-key-chat_composer [data-testid="stTextInputRootElement"]:focus-within {
        border: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    .st-key-chat_composer [data-testid="InputInstructions"] {
        display: none !important;
    }
    .st-key-chat_composer [data-testid="stFormSubmitButton"] button {
        width: 2.75rem;
        min-width: 2.75rem;
        min-height: 2.75rem;
        padding: 0;
        border-radius: 0.78rem;
        font-size: 1.05rem;
    }
    .chat-footnote {
        display: none;
    }
    [data-testid="stSidebar"] .st-key-documents_popover button {
        min-height: 2.75rem;
        border-color: #354761;
        color: #ffffff;
        background: #17243c;
    }
    [data-testid="stSidebar"] div[class*="st-key-view_document_"] a {
        min-height: 2rem;
        justify-content: center;
        padding: 0.25rem;
        border-color: rgba(168, 159, 255, 0.24);
        color: #c8beff;
        background: rgba(105, 71, 245, 0.1);
        font-size: 0.68rem;
    }
    [data-testid="stPopoverBody"] .sidebar-doc-status { color: #748096; }
    [data-testid="stPopoverBody"] .sidebar-doc-status strong { color: #172033; }
    [data-testid="stPopoverBody"] div[class*="st-key-document_card_"] {
        margin-bottom: 0.42rem;
        padding: 0.5rem;
        border: 1px solid #e2e7ee;
        border-radius: 0.75rem;
        background: #f8fafc;
    }
    [data-testid="stPopoverBody"] div[class*="st-key-document_card_"] p {
        margin: 0;
        color: #172033;
        font-size: 0.76rem;
        overflow-wrap: anywhere;
    }
    [data-testid="stPopoverBody"] div[class*="st-key-document_card_"]
    [data-testid="stCaptionContainer"] p { color: #7b8799; font-size: 0.65rem; }
    @media (max-width: 900px) {
        [data-testid="stSidebar"] {
            min-width: 300px;
            max-width: 300px;
        }
        [data-testid="stMainBlockContainer"] {
            padding: 0;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            min-width: 0;
            max-width: 92%;
        }
        .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            width: fit-content;
            max-width: 88%;
        }
        .st-key-chat_history [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
            width: 96%;
        }
        .st-key-chat_shell {
            height: calc(100vh - 0.75rem) !important;
            max-height: calc(100vh - 0.75rem) !important;
            margin-bottom: 0.75rem;
            padding: 0;
            border-radius: 0;
        }
        .st-key-chat_shell .st-key-app_header {
            padding: 0.85rem 1rem;
        }
        .app-header-meta {
            gap: 0.35rem;
        }
        .app-header-pill:first-child {
            display: none;
        }
        .st-key-chat_history {
            min-height: 0;
            max-height: none;
            padding: 1.25rem 0.85rem 1rem;
        }
        .st-key-chat_composer {
            padding: 0.75rem 0.85rem 0.9rem;
        }
        .st-key-preset_bar {
            padding: 0.7rem 0.85rem 0.25rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def create_conversation() -> None:
    conversation_id = f"conversation-{uuid4().hex}"
    conversations = dict(st.session_state.get("conversations", {}))
    conversations[conversation_id] = {
        "session_id": f"web-{uuid4().hex}",
        "title": "新对话",
        "updated_at": conversation_timestamp(),
        "messages": [],
    }
    st.session_state.conversations = conversations
    st.session_state.conversation_order = [
        conversation_id,
        *st.session_state.get("conversation_order", []),
    ]
    st.session_state.active_conversation_id = conversation_id


def delete_conversation(conversation_id: str) -> None:
    conversations = dict(st.session_state.conversations)
    conversations.pop(conversation_id, None)
    order = [
        item
        for item in st.session_state.conversation_order
        if item != conversation_id
    ]
    st.session_state.conversations = conversations
    st.session_state.conversation_order = order

    if not order:
        create_conversation()
        return
    if st.session_state.active_conversation_id == conversation_id:
        st.session_state.active_conversation_id = order[0]


def initialize_conversations() -> None:
    if "conversations" in st.session_state:
        conversations = dict(st.session_state.conversations)
        changed = False
        for conversation_id, conversation_item in conversations.items():
            if conversation_item.get("updated_at"):
                continue
            updated_item = dict(conversation_item)
            updated_item["updated_at"] = conversation_timestamp()
            conversations[conversation_id] = updated_item
            changed = True
        if changed:
            st.session_state.conversations = conversations
        return
    previous_messages = list(st.session_state.get("messages", []))
    previous_session_id = st.session_state.get(
        "session_id",
        f"web-{uuid4().hex}",
    )
    conversation_id = f"conversation-{uuid4().hex}"
    first_question = next(
        (
            message["content"]
            for message in previous_messages
            if message.get("role") == "user"
        ),
        "新对话",
    )
    st.session_state.conversations = {
        conversation_id: {
            "session_id": previous_session_id,
            "title": first_question[:20],
            "updated_at": conversation_timestamp(),
            "messages": previous_messages,
        }
    }
    st.session_state.conversation_order = [conversation_id]
    st.session_state.active_conversation_id = conversation_id


def active_conversation() -> dict:
    conversation_id = st.session_state.active_conversation_id
    return st.session_state.conversations[conversation_id]


def synchronize_browser_conversation_history() -> None:
    if not st.session_state.get("browser_history_loaded", False):
        loaded_value = _browser_history_component(
            action="load",
            storage_key=CONVERSATION_STORAGE_KEY,
            default=None,
            key="browser_conversation_history",
        )
        if not (
            isinstance(loaded_value, dict)
            and loaded_value.get("status") == "loaded"
        ):
            st.stop()

        restored = normalize_conversation_history(
            loaded_value.get("payload"),
            fallback_updated_at=conversation_timestamp(),
        )
        if restored is not None:
            st.session_state.conversations = restored["conversations"]
            st.session_state.conversation_order = restored[
                "conversation_order"
            ]
            st.session_state.active_conversation_id = restored[
                "active_conversation_id"
            ]
        st.session_state.browser_history_loaded = True
        initialize_conversations()
        st.rerun()

    initialize_conversations()
    payload = build_conversation_history_payload(
        conversations=dict(st.session_state.conversations),
        conversation_order=list(st.session_state.conversation_order),
        active_conversation_id=st.session_state.active_conversation_id,
    )
    _browser_history_component(
        action="save",
        storage_key=CONVERSATION_STORAGE_KEY,
        payload=payload,
        revision=conversation_history_revision(payload),
        default=None,
        key="browser_conversation_history",
    )


synchronize_browser_conversation_history()


def render_citations(
    citations: list[dict],
    relevance_text: str,
) -> None:
    for citation in citations:
        page = format_page_label(
            citation["page_number"]
        )
        title = (
            f"来源 {citation['evidence_rank']}｜"
            f"{citation['source_filename']}｜"
            f"{page}"
        )

        with st.expander(title):
            document_id = citation.get("document_id")
            if document_id:
                st.link_button(
                    "查看完整文档",
                    document_content_url(document_id),
                    icon=":material/open_in_new:",
                )
            st.code(
                format_snippet(
                    citation["snippet"],
                    relevance_text=relevance_text,
                ),
                language=None,
                wrap_lines=True,
            )


_POLICY_STATUS_LABELS = {
    "active": "现行有效",
    "disabled": "已停用",
    "historical": "历史资料",
    "validity_unknown": "效力尚未核验",
}


def render_source_evidence(
    evidence_items: list[dict],
    relevance_text: str,
) -> None:
    for item in evidence_items:
        status_label = _POLICY_STATUS_LABELS.get(
            item["policy_status"],
            item["policy_status"],
        )
        page = format_page_label(item["page_number"])
        title = (
            f"来源 {item['rank']}｜{item['source_title']}｜"
            f"{item['document_id']}"
        )
        with st.expander(title):
            st.caption(
                f"来源状态：{status_label}｜{page}｜"
                f"检索分数：{item['score']:.4f}"
            )
            st.markdown(
                f"[打开原始来源]({item['source_url']})"
            )
            st.caption(
                "来源块："
                + "、".join(item["source_block_ids"])
                + f"｜快照时间：{item['snapshot_at_utc']}"
            )
            if item["heading_path"]:
                st.caption(
                    "位置：" + " > ".join(item["heading_path"])
                )
            st.code(
                format_snippet(
                    item["snippet"],
                    relevance_text=relevance_text,
                ),
                language=None,
                wrap_lines=True,
            )


def render_retrieval_trace(trace: dict | None) -> None:
    if trace is None:
        return
    with st.expander("查看检索决策轨迹"):
        st.json(trace)


def render_message(message: dict) -> None:
    content = message["content"]

    if message["role"] == "user":
        st.write(content)
    else:
        status = message.get("status", "answered")
        status_label = (
            "请求失败"
            if status == "error"
            else format_status_label(status)
        )
        st.markdown(
            '<div class="assistant-answer-title">知识库助手</div>',
            unsafe_allow_html=True,
        )

        if status in {"evidence_retrieved", "no_evidence"}:
            if status == "no_evidence":
                st.warning(content)
            else:
                st.write(content)
            badge_tone = "is-warning" if status == "no_evidence" else ""
            st.markdown(
                f'<span class="answer-status-badge {badge_tone}">'
                f"{status_label}</span>",
                unsafe_allow_html=True,
            )
            render_source_evidence(
                message.get("evidence", []),
                relevance_text=(
                    f"{message.get('question', '')}\n{content}"
                ),
            )
            render_retrieval_trace(message.get("trace"))
        elif status == "refused":
            st.warning(content)
            st.markdown(
                f'<span class="answer-status-badge is-warning">'
                f"{status_label}</span>",
                unsafe_allow_html=True,
            )
        elif status == "conflict":
            st.error(content)
            st.markdown(
                f'<span class="answer-status-badge is-conflict">'
                f"{status_label}</span>",
                unsafe_allow_html=True,
            )
        elif status == "error":
            st.error(content)
            st.markdown(
                f'<span class="answer-status-badge is-conflict">'
                f"{status_label}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.write(content)
            st.markdown(
                f'<span class="answer-status-badge">'
                f"{status_label}</span>",
                unsafe_allow_html=True,
            )

        if status not in {"evidence_retrieved", "no_evidence", "error"}:
            render_citations(
                message.get("citations", []),
                relevance_text=(
                    f"{message.get('question', '')}\n{content}"
                ),
            )


def render_upload_panel() -> None:
    uploaded_file = st.file_uploader(
        "选择文件",
        type=["md", "pdf", "docx"],
        max_upload_size=10,
    )

    if uploaded_file is None:
        return

    st.caption(
        f"{uploaded_file.name} · "
        f"{uploaded_file.size} 字节"
    )

    if not st.button("上传到知识库"):
        return

    try:
        with st.spinner("正在上传并重建索引..."):
            api_client.upload_document(
                filename=uploaded_file.name,
                content=uploaded_file.getvalue(),
                content_type=uploaded_file.type,
            )

        try:
            st.session_state.document_count = len(
                api_client.list_documents()
            )
        except (
            httpx.HTTPStatusError,
            httpx.RequestError,
            ApiContractError,
        ):
            previous_count = st.session_state.get("document_count", 0)
            st.session_state.document_count = (
                previous_count + 1
                if isinstance(previous_count, int)
                else 1
            )

        st.success("文档上传成功")

    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get(
                "detail",
                "上传请求被后端拒绝",
            )
        except ValueError:
            detail = "上传请求被后端拒绝"

        st.error(detail)

    except ApiContractError:
        st.error("后端返回的上传结果格式异常。")

    except httpx.RequestError:
        st.error(
            "无法连接后端，请确认 FastAPI 已启动。"
        )


@st.dialog("确认删除制度文档")
def confirm_document_deletion(document) -> None:
    st.warning(
        f"确定要删除“{document.source_filename}”吗？"
    )
    st.caption(
        "删除后会立即同步更新知识库索引；该操作不能在页面内撤销。"
    )
    cancel, confirm = st.columns(2)
    with cancel:
        if st.button("取消", use_container_width=True):
            st.rerun()
    with confirm:
        if st.button(
            "确认删除",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner("正在删除并更新索引..."):
                    api_client.delete_document(document.document_id)
                st.session_state.document_notice = (
                    f"已删除：{document.source_filename}"
                )
                st.rerun()
            except httpx.HTTPStatusError as error:
                st.error(
                    f"删除失败，状态码：{error.response.status_code}"
                )
            except (ApiContractError, httpx.RequestError):
                st.error("删除失败，请检查后端服务。")


def format_file_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} 字节"


def render_document_list(search_query: str = "") -> None:
    try:
        documents = api_client.list_documents()

    except httpx.HTTPStatusError:
        st.error("后端拒绝了文档列表请求。")
        return

    except httpx.RequestError:
        st.error("无法连接后端，文档列表加载失败。")
        return

    except ApiContractError:
        st.error("后端返回的文档列表格式异常。")
        return

    st.session_state.document_count = len(documents)

    normalized_query = search_query.strip().casefold()
    visible_documents = [
        document
        for document in documents
        if not normalized_query
        or normalized_query in document.source_filename.casefold()
    ]

    st.markdown(
        (
            '<div class="sidebar-doc-status">'
            f'<span>已显示 {len(visible_documents)} 份</span>'
            f'<strong>{len(documents)} 份制度</strong>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    notice = st.session_state.pop("document_notice", None)
    if notice:
        st.success(notice)

    if not documents:
        st.info("知识库中暂时没有文档。")
        return

    if not visible_documents:
        st.caption("没有匹配的制度文档。")
        return

    for document_index, document in enumerate(visible_documents, start=1):
        with st.container(key=f"document_card_{document_index}"):
            badge, info, view, action = st.columns(
                [1, 4, 1.4, 1],
                vertical_alignment="center",
                gap="small",
            )
            with badge:
                st.markdown(
                    f'<div class="doc-number">{document_index:02d}</div>',
                    unsafe_allow_html=True,
                )
            with info:
                st.write(document.source_filename)
                st.caption(format_file_size(document.size_bytes))
            with view:
                with st.container(key=f"view_document_{document_index}"):
                    st.link_button(
                        "查看",
                        document_content_url(document.document_id),
                        help=f"打开 {document.source_filename}",
                        use_container_width=True,
                    )
            with action:
                if st.button(
                    "×",
                    key=f"delete_document_{document_index}",
                    help=f"删除 {document.source_filename}",
                    use_container_width=True,
                    type="secondary",
                ):
                    confirm_document_deletion(document)


def render_index_maintenance() -> None:
    st.caption(
        "上传和删除文档时会自动更新索引。仅在升级嵌入模型、"
        "调整解析规则或索引异常时，才需要重新构建全部索引。"
    )
    if not st.button("重新构建全部索引", use_container_width=True):
        return
    try:
        with st.spinner("正在重建索引..."):
            document_count, chunk_count = api_client.reindex_documents()
        st.success(
            f"索引重建完成：{document_count} 份文档，"
            f"{chunk_count} 个切片。"
        )
    except httpx.HTTPStatusError as error:
        st.error(f"索引重建失败，状态码：{error.response.status_code}")
    except (ApiContractError, httpx.RequestError):
        st.error("索引重建失败，请检查后端服务。")


with st.sidebar:
    with st.container(key="sidebar_layout"):
        with st.container(key="sidebar_top"):
            st.markdown(
                """
                <div class="sidebar-brand">
                  <div class="sidebar-brand-copy">
                    <span class="sidebar-brand-mark">AI</span>
                    <span>
                      <span class="sidebar-brand-title">知识库</span>
                      <span class="sidebar-brand-kicker">Knowledge workspace</span>
                    </span>
                  </div>
                  <span class="sidebar-live-dot">在线</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <nav class="sidebar-app-nav" aria-label="应用导航">
                  <a href="{TRAVEL_RAG_UI_URL}" target="_self">差旅制度 RAG</a>
                  <a href="{AGENT_UI_URL}" target="_self">差旅预审 Agent</a>
                </nav>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "＋ 新建对话",
                key="sidebar-new-conversation",
                use_container_width=True,
            ):
                create_conversation()
                st.rerun()

        with st.container(key="sidebar_history_section"):
            st.markdown(
                '<div class="sidebar-history-label">历史对话</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="sidebar_history"):
                for conversation_id in st.session_state.conversation_order:
                    conversation_item = st.session_state.conversations[
                        conversation_id
                    ]
                    is_active = (
                        conversation_id
                        == st.session_state.active_conversation_id
                    )
                    card_state = "active" if is_active else "idle"
                    conversation_time = format_conversation_timestamp(
                        conversation_item.get("updated_at")
                    )
                    conversation_title = conversation_item["title"] or "新对话"
                    with st.container(
                        key=(
                            f"conversation_card_{card_state}_"
                            f"{conversation_id}"
                        )
                    ):
                        conversation_action, delete_action = st.columns(
                            [8, 1],
                            gap="small",
                            vertical_alignment="top",
                        )
                        with conversation_action:
                            if st.button(
                                f"**{conversation_title}**  \n{conversation_time}",
                                key=f"open_conversation_{conversation_id}",
                                use_container_width=True,
                                type=(
                                    "primary" if is_active else "secondary"
                                ),
                            ):
                                st.session_state.active_conversation_id = (
                                    conversation_id
                                )
                                st.rerun()
                        with delete_action:
                            if st.button(
                                "×",
                                key=f"delete_conversation_{conversation_id}",
                                help=f"删除对话：{conversation_title}",
                                use_container_width=True,
                                type="secondary",
                            ):
                                delete_conversation(conversation_id)
                                st.rerun()

        with st.container(key="sidebar_documents"):
            st.markdown(
                '<div class="sidebar-section-label">制度文档</div>',
                unsafe_allow_html=True,
            )
            with st.popover(
                "查看已上传文档",
                use_container_width=True,
                key="documents_popover",
            ):
                document_query = st.text_input(
                    "筛选制度",
                    placeholder="⌕  筛选制度",
                    label_visibility="collapsed",
                    key="document_filter",
                )
                render_document_list(document_query)

            st.markdown(
                """
                <div class="sidebar-lifecycle">
                  <span>文档生命周期</span>
                  <strong>上传 · 删除 · 重建索引</strong>
                  <small>所有管理操作均调用真实 FastAPI 接口并同步更新索引。</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("上传制度文档", expanded=False):
                render_upload_panel()
            with st.expander("索引维护", expanded=False):
                render_index_maintenance()

conversation = active_conversation()
selected_question = None
pending_request = st.session_state.get("pending_chat_request")
pending_for_active = bool(
    pending_request
    and pending_request.get("conversation_id")
    == st.session_state.active_conversation_id
)

with st.container(key="chat_shell"):
    with st.container(key="app_header"):
        document_count = st.session_state.get("document_count")
        source_label = (
            f"{document_count} 份知识来源"
            if isinstance(document_count, int)
            else "知识库已连接"
        )
        st.markdown(
            f"""
            <div class="app-header-row">
              <div class="app-header-copy">
                <strong>通用知识库问答</strong>
                <small>根据知识库原文回答并标注来源</small>
              </div>
              <div class="app-header-meta">
                <span class="app-header-pill">{source_label}</span>
                <span class="app-header-pill app-header-live">真实检索与生成</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    preset_questions = (
        ("年假有几天？", "员工工作满一年后，每年有几天年假？"),
        ("500元以下凭证？", "500元以下的费用是不是不需要任何凭证？"),
        ("加班晚餐怎么报销？", "加班晚餐可以报销多少，需要什么材料？"),
        ("当前差旅住宿标准？", "当前差旅制度的住宿标准是多少？"),
    )
    with st.container(key="chat_history"):
        if not conversation["messages"]:
            st.markdown(
                """
                <div class="assistant-welcome">
                  <span class="welcome-mark">问</span>
                  <small>01 / Enterprise Knowledge Base</small>
                  <strong>想查询哪项企业知识？</strong>
                  <p>选择下方示例，或直接输入问题。回答会展示生成状态和可核查来源。</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        for message in conversation["messages"]:
            with st.chat_message(message["role"]):
                render_message(message)
        if pending_for_active:
            with st.chat_message("assistant"):
                st.markdown(
                    '<div class="assistant-answer-title">知识库助手</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="retrieval-loading">正在检索制度并生成回答…</div>',
                    unsafe_allow_html=True,
                )
        render_chat_autoscroll()

    with st.container(key="preset_bar"):
        preset_columns = st.columns(
            len(preset_questions),
            gap="small",
        )
        for preset_index, (label, preset_question) in enumerate(
            preset_questions
        ):
            with preset_columns[preset_index]:
                if st.button(
                    label,
                    key=f"preset_question_{preset_index}",
                    use_container_width=True,
                ):
                    selected_question = preset_question

    with st.container(key="chat_composer"):
        with st.form("question_form", clear_on_submit=True, border=False):
            question_input, question_action = st.columns(
                [8, 1.15],
                vertical_alignment="bottom",
                gap="small",
            )
            with question_input:
                typed_question = st.text_input(
                    "制度问题",
                    placeholder="输入制度问题，或选择上方示例",
                    label_visibility="collapsed",
                    key="question_text",
                )
            with question_action:
                submitted = st.form_submit_button(
                    "↑",
                    use_container_width=True,
                    type="primary",
                    help="发送问题",
                )

question = selected_question or (typed_question if submitted else None)

if question:
    user_message = {
        "role": "user",
        "content": question,
    }
    conversation["messages"].append(user_message)
    if conversation["title"] == "新对话":
        conversation["title"] = (
            f"{question[:18]}…" if len(question) > 18 else question
        )
    conversation["updated_at"] = conversation_timestamp()
    active_id = st.session_state.active_conversation_id
    st.session_state.conversation_order = [
        active_id,
        *[
            conversation_id
            for conversation_id in st.session_state.conversation_order
            if conversation_id != active_id
        ],
    ]
    st.session_state.conversations[
        st.session_state.active_conversation_id
    ] = conversation
    st.session_state.pending_chat_request = {
        "conversation_id": st.session_state.active_conversation_id,
        "session_id": conversation["session_id"],
        "question": question,
    }
    st.rerun()

pending_request = st.session_state.get("pending_chat_request")
if pending_request:
    pending_conversation_id = pending_request["conversation_id"]
    pending_conversation = st.session_state.conversations.get(
        pending_conversation_id
    )
    if pending_conversation is None:
        st.session_state.pop("pending_chat_request", None)
        st.rerun()
    try:
        result = api_client.chat(
            session_id=pending_request["session_id"],
            question=pending_request["question"],
        )

        assistant_message = build_assistant_message(result)
        assistant_message["question"] = pending_request["question"]
        pending_conversation["messages"].append(assistant_message)
        st.session_state.conversations[
            pending_conversation_id
        ] = pending_conversation

    except httpx.HTTPStatusError as error:
        pending_conversation["messages"].append(
            {
                "role": "assistant",
                "status": "error",
                "content": (
                    "聊天请求失败，状态码："
                    f"{error.response.status_code}"
                ),
            }
        )

    except ApiContractError:
        pending_conversation["messages"].append(
            {
                "role": "assistant",
                "status": "error",
                "content": "后端返回的聊天结果格式异常。",
            }
        )

    except httpx.RequestError:
        pending_conversation["messages"].append(
            {
                "role": "assistant",
                "status": "error",
                "content": "无法连接后端，请确认 FastAPI 已启动。",
            }
        )
    finally:
        st.session_state.conversations[
            pending_conversation_id
        ] = pending_conversation
        st.session_state.pop("pending_chat_request", None)
    st.rerun()
