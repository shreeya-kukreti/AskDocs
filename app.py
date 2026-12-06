import os
from pathlib import Path

import streamlit as st

from ingest import load_all_documents, split_documents, create_vector_store
from rag import load_vector_store, ask_question
from config import DOCUMENTS_PATH


# ── PAGE CONFIG ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AskDocs",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── DESIGN TOKENS ─────────────────────────────────────────────────────────────
# Single source of truth — used in both CSS and inline HTML

BG        = "#0c0e14"
SURFACE   = "#111318"
ELEVATED  = "#1a1e28"
MUTED_BG  = "#1e2231"
BORDER    = "#252836"
TXT       = "#e8eaf0"
TXT2      = "#9095a8"
TXT3      = "#4e5368"
BLUE      = "#3b7cfc"
BLUE_H    = "#2563eb"
BLUE_BG   = "rgba(59,124,252,0.10)"
BLUE_B    = "rgba(59,124,252,0.22)"
GREEN     = "#22c55e"
GREEN_BG  = "rgba(34,197,94,0.10)"
YELLOW    = "#f59e0b"
YELLOW_BG = "rgba(245,158,11,0.10)"
RED       = "#ef4444"
RED_BG    = "rgba(239,68,68,0.10)"


# ── GLOBAL CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap');

/* ── BASE ── */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    -webkit-font-smoothing: antialiased !important;
    text-rendering: optimizeLegibility !important;
}

/* ── HIDE CHROME ── */
#MainMenu { visibility: hidden !important; }
footer    { visibility: hidden !important; }
.stDeployButton { display: none !important; }

/* ── APP BACKGROUND ── */
.stApp { background-color: #0c0e14 !important; }

/* ── MAIN CONTAINER ── */
.main .block-container {
    padding: 1.75rem 2.25rem 6rem !important;
    max-width: 900px !important;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #111318 !important;
    border-right: 1px solid #252836 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

/* sidebar collapse / expand button */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {
    color: #9095a8 !important;
    background: transparent !important;
    border: none !important;
    border-radius: 6px !important;
    transition: background 0.15s, color 0.15s !important;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="collapsedControl"] button:hover {
    color: #e8eaf0 !important;
    background: rgba(255,255,255,0.07) !important;
}

/* ── PRIMARY BUTTON ── */
.stButton > button[kind="primary"] {
    background: #3b7cfc !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    padding: 9px 20px !important;
    box-shadow: 0 1px 4px rgba(59,124,252,0.45) !important;
    transition: all 0.18s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background: #2563eb !important;
    box-shadow: 0 4px 14px rgba(59,124,252,0.45) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"]:active { transform: translateY(0) !important; }

/* ── SECONDARY BUTTON ── */
.stButton > button:not([kind="primary"]) {
    background: #1a1e28 !important;
    color: #9095a8 !important;
    border: 1px solid #252836 !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 9px 20px !important;
    transition: all 0.18s ease !important;
}
.stButton > button:not([kind="primary"]):hover {
    background: #1e2231 !important;
    border-color: #4e5368 !important;
    color: #e8eaf0 !important;
}

/* ── CHAT INPUT ── */
[data-testid="stChatInputContainer"] {
    background: #111318 !important;
    border-top: 1px solid #252836 !important;
    padding: 12px 18px !important;
}
[data-testid="stChatInputContainer"] > div {
    background: #1a1e28 !important;
    border: 1.5px solid #252836 !important;
    border-radius: 26px !important;
    transition: border-color 0.2s, box-shadow 0.2s, background 0.2s !important;
    overflow: hidden !important;
}
[data-testid="stChatInputContainer"] > div:focus-within {
    border-color: #3b7cfc !important;
    box-shadow: 0 0 0 3px rgba(59,124,252,0.12) !important;
    background: #1e2231 !important;
}
[data-testid="stChatInputContainer"] textarea {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    color: #e8eaf0 !important;
    background: transparent !important;
    caret-color: #3b7cfc !important;
    padding: 11px 16px !important;
}
[data-testid="stChatInputContainer"] textarea::placeholder { color: #4e5368 !important; }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #252836 !important;
    border-radius: 12px !important;
    background: #1a1e28 !important;
    transition: all 0.2s ease !important;
    padding: 16px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #3b7cfc !important;
    background: rgba(59,124,252,0.06) !important;
}
[data-testid="stFileUploaderDropzone"] p  { font-size: 13px !important; color: #9095a8 !important; }
[data-testid="stFileUploaderDropzone"] small { font-size: 11px !important; color: #4e5368 !important; }
[data-testid="stFileUploader"] span { color: #9095a8 !important; }
[data-testid="stFileUploader"] button {
    color: #3b7cfc !important;
    background: rgba(59,124,252,0.10) !important;
    border-color: rgba(59,124,252,0.22) !important;
    border-radius: 6px !important;
}

/* ── SPINNER ── */
.stSpinner > div { border-top-color: #3b7cfc !important; }

/* ── CHAT MESSAGES ── */
[data-testid="stChatMessage"] {
    padding: 8px 0 !important;
    background: transparent !important;
}
[data-testid="stChatMessage"] .stMarkdown p,
[data-testid="stChatMessage"] .stMarkdown li {
    font-size: 14px !important;
    line-height: 1.65 !important;
    color: #e8eaf0 !important;
}
[data-testid="stChatMessage"] .stMarkdown h1,
[data-testid="stChatMessage"] .stMarkdown h2,
[data-testid="stChatMessage"] .stMarkdown h3 { color: #e8eaf0 !important; }
[data-testid="stChatMessage"] code {
    background: #1a1e28 !important;
    color: #3b7cfc !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
    font-size: 12.5px !important;
}
[data-testid="stChatMessage"] pre {
    background: #1a1e28 !important;
    border: 1px solid #252836 !important;
    border-radius: 8px !important;
}

/* ── EXPANDER ── */
details[data-testid="stExpander"] {
    border: 1px solid #252836 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    background: #111318 !important;
}
details[data-testid="stExpander"] summary {
    background: #1a1e28 !important;
    font-size: 12.5px !important;
    color: #9095a8 !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 10px 14px !important;
}
details[data-testid="stExpander"] summary:hover { background: #1e2231 !important; }

/* ── ALERTS ── */
[data-testid="stNotification"] {
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13.5px !important;
}
.stSuccess {
    background: rgba(34,197,94,0.10) !important;
    border-left: 3px solid #22c55e !important;
    color: #86efac !important;
    border-radius: 8px !important;
}
.stInfo {
    background: rgba(59,124,252,0.10) !important;
    border-left: 3px solid #3b7cfc !important;
    color: #93bbfe !important;
    border-radius: 8px !important;
}
.stWarning {
    background: rgba(245,158,11,0.10) !important;
    border-left: 3px solid #f59e0b !important;
    color: #fcd34d !important;
    border-radius: 8px !important;
}
.stError {
    background: rgba(239,68,68,0.10) !important;
    border-left: 3px solid #ef4444 !important;
    color: #fca5a5 !important;
    border-radius: 8px !important;
}

/* ── HORIZONTAL RULE ── */
hr { border: none !important; border-top: 1px solid #252836 !important; margin: 1rem 0 !important; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #252836; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #4e5368; }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE ─────────────────────────────────────────────────────────────

for _k, _v in [("messages", []), ("vector_store", None), ("doc_count", 0), ("chunk_count", 0)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── LOAD VECTOR STORE ─────────────────────────────────────────────────────────

if st.session_state.vector_store is None:
    try:
        st.session_state.vector_store = load_vector_store()
    except Exception:
        st.session_state.vector_store = None


# ── UI HELPERS ────────────────────────────────────────────────────────────────

def _status_badge(ready: bool) -> str:
    if ready:
        return (
            f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;'
            f'font-weight:500;color:#86efac;background:{GREEN_BG};padding:4px 10px;'
            f'border-radius:100px;font-family:Inter,sans-serif;">'
            f'<span style="width:6px;height:6px;background:{GREEN};border-radius:50%;'
            f'display:inline-block;flex-shrink:0;"></span>Knowledge base ready</span>'
        )
    return (
        f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;'
        f'font-weight:500;color:#fcd34d;background:{YELLOW_BG};padding:4px 10px;'
        f'border-radius:100px;font-family:Inter,sans-serif;">'
        f'<span style="width:6px;height:6px;background:{YELLOW};border-radius:50%;'
        f'display:inline-block;flex-shrink:0;"></span>No documents loaded</span>'
    )


def _stat_card(icon: str, label: str, value: str, icon_bg: str = BLUE_BG) -> str:
    return (
        f'<div style="display:flex;align-items:center;gap:10px;background:{ELEVATED};'
        f'border:1px solid {BORDER};border-radius:10px;padding:10px 14px;margin:4px 0;">'
        f'<div style="width:32px;height:32px;background:{icon_bg};border-radius:8px;'
        f'display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0;">{icon}</div>'
        f'<div>'
        f'<div style="font-size:10px;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;'
        f'color:{TXT3};font-family:Inter,sans-serif;">{label}</div>'
        f'<div style="font-size:17px;font-weight:600;color:{TXT};line-height:1.1;'
        f'font-family:Inter,sans-serif;">{value}</div>'
        f'</div></div>'
    )


def _source_chips(sources: list) -> str:
    if not sources:
        return ""
    chips, seen = [], set()
    for s in sources:
        name = Path(s.get("source", "")).name or s.get("source", "Unknown")
        page = s.get("page")
        label = f"📄 {name}" + (f"&nbsp;·&nbsp;p.{page}" if page else "")
        key = (name, page)
        if key in seen:
            continue
        seen.add(key)
        chips.append(
            f'<span style="display:inline-flex;align-items:center;'
            f'background:{BLUE_BG};border:1px solid {BLUE_B};color:{BLUE};'
            f'font-size:11.5px;font-weight:500;padding:3px 10px;border-radius:100px;'
            f'margin:2px 2px 2px 0;font-family:Inter,sans-serif;white-space:nowrap;">'
            f'{label}</span>'
        )
    if not chips:
        return ""
    return (
        f'<div style="margin-top:12px;padding-top:10px;border-top:1px solid {BORDER};">'
        f'<div style="font-size:10px;font-weight:600;letter-spacing:0.09em;text-transform:uppercase;'
        f'color:{TXT3};margin-bottom:6px;font-family:Inter,sans-serif;">Sources</div>'
        f'<div style="display:flex;flex-wrap:wrap;">{"".join(chips)}</div>'
        f'</div>'
    )


# ── SIDEBAR ───────────────────────────────────────────────────────────────────

with st.sidebar:

    # Brand
    st.markdown(
        f"""
        <div style="padding:20px 20px 16px;border-bottom:1px solid {BORDER};">
            <div style="display:flex;align-items:center;gap:11px;">
                <div style="width:40px;height:40px;
                    background:linear-gradient(135deg,{BLUE} 0%,#1d4ed8 100%);
                    border-radius:12px;display:flex;align-items:center;justify-content:center;
                    font-size:20px;flex-shrink:0;
                    box-shadow:0 2px 10px rgba(59,124,252,0.4);">✦</div>
                <div>
                    <div style="font-size:14px;font-weight:600;color:{TXT};line-height:1.25;
                        font-family:Inter,sans-serif;">AskDocs</div>
                    <div style="font-size:11px;color:{TXT3};font-family:Inter,sans-serif;">
                        Company Document Q&A</div>
                </div>
            </div>
            <div style="margin-top:12px;">
                {_status_badge(st.session_state.vector_store is not None)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Stats
    if st.session_state.doc_count > 0:
        st.markdown(
            f'<div style="padding:12px 16px 0;">'
            + _stat_card("📄", "Documents Indexed", str(st.session_state.doc_count), BLUE_BG)
            + _stat_card("🔍", "Text Chunks", str(st.session_state.chunk_count), GREEN_BG)
            + "</div>",
            unsafe_allow_html=True,
        )

    # Upload label
    st.markdown(
        f'<div style="padding:16px 16px 6px;">'
        f'<div style="font-size:10.5px;font-weight:600;letter-spacing:0.09em;'
        f'text-transform:uppercase;color:{TXT3};font-family:Inter,sans-serif;">'
        f'Upload Documents</div></div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

    if st.button("⚡  Build Knowledge Base", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("Upload at least one document to continue.")
        else:
            try:
                doc_folder = Path(DOCUMENTS_PATH)
                doc_folder.mkdir(parents=True, exist_ok=True)
                for f in doc_folder.iterdir():
                    if f.is_file():
                        f.unlink()
                for uf in uploaded_files:
                    with open(doc_folder / uf.name, "wb") as fh:
                        fh.write(uf.getbuffer())
                with st.spinner("Reading and indexing documents…"):
                    docs   = load_all_documents()
                    chunks = split_documents(docs)
                    vs     = create_vector_store(chunks)
                    st.session_state.vector_store = vs
                    st.session_state.doc_count    = len(uploaded_files)
                    st.session_state.chunk_count  = len(chunks)
                st.success(
                    f"Indexed {len(uploaded_files)} document(s) — "
                    f"{len(chunks)} searchable chunks created."
                )
            except Exception as err:
                st.error(f"Processing failed: {err}")

    # Supported formats
    st.markdown(
        f'<div style="padding:14px 16px 10px;border-top:1px solid {BORDER};margin-top:14px;">'
        f'<div style="font-size:10.5px;font-weight:600;letter-spacing:0.09em;'
        f'text-transform:uppercase;color:{TXT3};margin-bottom:8px;font-family:Inter,sans-serif;">'
        f'Supported Formats</div>'
        f'<div style="display:flex;gap:5px;flex-wrap:wrap;">'
        f'<span style="font-size:11.5px;font-weight:500;background:{ELEVATED};border:1px solid {BORDER};'
        f'color:{TXT2};padding:3px 10px;border-radius:100px;font-family:Inter,sans-serif;">📕 PDF</span>'
        f'<span style="font-size:11.5px;font-weight:500;background:{ELEVATED};border:1px solid {BORDER};'
        f'color:{TXT2};padding:3px 10px;border-radius:100px;font-family:Inter,sans-serif;">📘 DOCX</span>'
        f'<span style="font-size:11.5px;font-weight:500;background:{ELEVATED};border:1px solid {BORDER};'
        f'color:{TXT2};padding:3px 10px;border-radius:100px;font-family:Inter,sans-serif;">📄 TXT</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Clear conversation
    st.markdown(
        f'<div style="border-top:1px solid {BORDER};padding-top:12px;margin-top:4px;"></div>',
        unsafe_allow_html=True,
    )
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── PAGE HEADER ───────────────────────────────────────────────────────────────

st.markdown(
    f"""
    <div style="display:flex;align-items:flex-start;gap:14px;
        margin-bottom:28px;padding-bottom:22px;border-bottom:1px solid {BORDER};">
        <div style="width:50px;height:50px;
            background:linear-gradient(135deg,{BLUE} 0%,#1d4ed8 100%);
            border-radius:14px;display:flex;align-items:center;justify-content:center;
            font-size:24px;flex-shrink:0;
            box-shadow:0 2px 12px rgba(59,124,252,0.4);">✦</div>
        <div style="padding-top:3px;">
            <h1 style="font-size:24px;font-weight:700;color:{TXT};margin:0 0 5px;
                line-height:1.2;font-family:Inter,sans-serif;">AskDocs</h1>
            <p style="font-size:13.5px;color:{TXT2};margin:0;line-height:1.55;
                font-family:Inter,sans-serif;">
                Ask anything about your internal documents. Answers are grounded
                exclusively in your uploaded content with full source citations.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── EMPTY STATE ───────────────────────────────────────────────────────────────

if not st.session_state.messages:
    st.markdown(
        f"""
        <div style="text-align:center;padding:52px 24px 36px;">
            <div style="font-size:52px;margin-bottom:16px;opacity:0.3;">🗂️</div>
            <h3 style="font-size:17px;font-weight:600;color:{TXT2};margin:0 0 10px;
                font-family:Inter,sans-serif;">No conversation yet</h3>
            <p style="font-size:13.5px;color:{TXT3};max-width:380px;margin:0 auto;
                line-height:1.7;font-family:Inter,sans-serif;">
                Upload your company documents in the sidebar and click
                <strong style="color:{TXT2};font-weight:600;">Build Knowledge Base</strong>,
                then ask any question below to get grounded answers with source citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── CHAT HISTORY ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.markdown(_source_chips(msg["sources"]), unsafe_allow_html=True)


# ── CHAT INPUT & RESPONSE ─────────────────────────────────────────────────────

if question := st.chat_input("Ask about your company documents…"):

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.vector_store is None:
        with st.chat_message("assistant"):
            st.warning(
                "No knowledge base found. Upload documents and click "
                "**Build Knowledge Base** in the sidebar first."
            )
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base…"):
                try:
                    result = ask_question(st.session_state.vector_store, question)
                    answer  = result["answer"]
                    sources = result["sources"]
                    st.markdown(answer)
                    if sources:
                        st.markdown(_source_chips(sources), unsafe_allow_html=True)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                except Exception as err:
                    st.error(f"Something went wrong: {err}")
