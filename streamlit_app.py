"""
streamlit_app.py
────────────────
Frontend entry-point. All document ingestion logic lives in ingestion.py;
all RAG / retrieval logic lives in rag.py.
"""

import os
from datetime import datetime
import streamlit as st

from ingestion import initialize_rag, DATA_DIR, CLIENT_LABELS, classify_client, get_current_fingerprint
from rag import (
    detect_clients_in_query,
    retrieve_chunks,
    rewrite_query,
    export_conversation_md,
    response_stream,
    build_prompt,
    FALLBACK,
    CLIENT_BADGE_STYLE,
)

# ── Page configuration (must be the very first Streamlit call) ────────────────
st.set_page_config(
    page_title="Brillio — Enterprise Knowledge Assistant",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global typography ── */
html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer { visibility: hidden; }
.stDeployButton, [data-testid="stToolbar"] { display: none !important; }
/* Hide only the collapse (<<<) button inside the open sidebar,
   keep the expand (▶) button visible when sidebar is closed */
[data-testid="stSidebarCollapseButton"] { display: none !important; }

/* ── App background ── */
.stApp { background: #EBF0F6; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, #0B1929 0%, #0F2540 60%, #0D1F38 100%) !important;
    border-right: 1px solid #1C3A55 !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 24px 18px 16px 18px; }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label { color: #A8BDD0 !important; }

/* ── Main content container ── */
.block-container {
    padding-top: 1.8rem !important;
    padding-bottom: 7rem !important;
    max-width: 880px !important;
    margin: 0 auto;
}

/* ── Hero header ── */
.brillio-header {
    background: linear-gradient(135deg, #0B1929 0%, #163C60 60%, #1B4F7A 100%);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 22px;
    display: flex;
    align-items: center;
    gap: 20px;
    border: 1px solid #1E5A8A;
    box-shadow: 0 4px 24px rgba(0,0,0,0.18);
}
.brillio-icon {
    width: 52px; height: 52px;
    background: linear-gradient(135deg, #1A6FAA, #2E93D4);
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.6rem; flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(46,147,212,0.4);
}
.brillio-title {
    color: #FFFFFF;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0 0 3px 0;
    line-height: 1;
}
.brillio-subtitle {
    color: #6EA8CC;
    font-size: 0.82rem;
    font-weight: 400;
    margin: 0;
}
.header-right {
    margin-left: auto;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 6px;
}

/* ── Status pill ── */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(39, 174, 96, 0.13);
    border: 1px solid rgba(39, 174, 96, 0.32);
    color: #2ECC71;
    border-radius: 20px;
    padding: 5px 13px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    white-space: nowrap;
}
.status-dot {
    width: 7px; height: 7px;
    background: #2ECC71;
    border-radius: 50%;
    animation: glow 2.5s ease-in-out infinite;
}
@keyframes glow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(46,204,113,0.55); }
    50%       { box-shadow: 0 0 0 5px rgba(46,204,113,0); }
}

/* ── Sidebar branding ── */
.brand-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding-bottom: 20px;
}
.brand-icon {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, #1A6FAA, #2E93D4);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; flex-shrink: 0;
}
.brand-name {
    font-size: 1.15rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1;
}
.brand-tag {
    font-size: 0.65rem;
    color: #4A7EA0 !important;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 2px;
}

/* ── Sidebar section label ── */
.sb-section {
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #3E6E8A !important;
    font-weight: 700;
    margin-bottom: 10px;
    margin-top: 2px;
}
.sb-divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.07);
    margin: 16px 0;
}

/* ── Stat cards in sidebar ── */
.stat-row { display: flex; gap: 8px; }
.stat-card {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 11px 13px;
}
.stat-label {
    font-size: 0.63rem;
    color: #3E6E8A !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
}
.stat-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #FFFFFF !important;
    line-height: 1.1;
    margin-top: 1px;
}

/* ── Model badge ── */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(46,147,212,0.1);
    border: 1px solid rgba(46,147,212,0.25);
    color: #5BAADC !important;
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 0.72rem;
    font-weight: 500;
    width: 100%;
    box-sizing: border-box;
}

/* ── Chat bubbles ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 2px 0 !important;
}

/* ── Source citation card ── */
.src-card {
    background: #F5F8FC;
    border: 1px solid #D8E4EF;
    border-left: 3px solid #2E86C1;
    border-radius: 0 10px 10px 0;
    padding: 10px 14px;
    margin: 5px 0;
    transition: border-left-color 0.2s;
}
.src-card:hover { border-left-color: #1A6FAA; }
.src-head {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.src-num {
    background: #1A5276;
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
    font-family: 'SF Mono', 'Fira Code', monospace;
}
.src-name {
    font-weight: 600;
    color: #1B3D5C;
    font-size: 0.82rem;
}
.client-badge {
    font-size: 0.66rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-left: auto;
}
.src-meta {
    color: #5D85A0;
    font-size: 0.73rem;
    margin-top: 4px;
    font-family: 'SF Mono', 'Fira Code', monospace;
}
.src-snippet {
    color: #41617A;
    font-size: 0.78rem;
    margin-top: 6px;
    padding: 6px 10px;
    background: #FFFFFF;
    border: 1px solid #E2EAF3;
    border-radius: 6px;
    line-height: 1.5;
    font-style: italic;
}

/* ── Expander ── */
[data-testid="stExpander"] summary {
    font-size: 0.82rem !important;
    color: #4A7A9B !important;
    font-weight: 500 !important;
    background: #EDF2F7 !important;
    border-radius: 8px !important;
    border: 1px solid #D5E0EA !important;
    padding: 8px 12px !important;
}
[data-testid="stExpander"] summary:hover { background: #E2EAF3 !important; }

/* ── New conversation button ── */
.stButton > button {
    background: linear-gradient(135deg, #1A5276, #1F6FA3) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    width: 100% !important;
    padding: 0.6rem 1rem !important;
    letter-spacing: 0.01em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(26,82,118,0.35) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2471A3, #2E93D4) !important;
    box-shadow: 0 4px 16px rgba(46,147,212,0.4) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Chat input bar ── */
[data-testid="stChatInputContainer"],
[data-testid="stChatInputContainer"] > div,
[data-testid="stChatInputContainer"] > div > div {
    background: #FFFFFF !important;
    border-radius: 14px !important;
}
[data-testid="stChatInputContainer"] {
    border: 1.5px solid #C8D8E8 !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.09) !important;
    padding: 4px 6px !important;
}
[data-testid="stChatInputContainer"] textarea {
    font-family: 'Inter', system-ui !important;
    font-size: 0.92rem !important;
    color: #1C2B3A !important;
    background: #FFFFFF !important;
}
/* bottom bar wrapper */
.stChatFloatingInputContainer,
[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background: #EBF0F6 !important;
    border-top: 1px solid #D8E4EF !important;
}

/* ── Welcome screen ── */
.welcome-wrap {
    text-align: center;
    padding: 48px 24px 32px;
}
.welcome-icon { font-size: 3rem; margin-bottom: 14px; }
.welcome-heading {
    font-size: 1.05rem;
    font-weight: 600;
    color: #2C4A62;
    margin-bottom: 10px;
}
.welcome-body {
    font-size: 0.875rem;
    color: #7A96AC;
    max-width: 500px;
    margin: 0 auto;
    line-height: 1.7;
}

/* ── Suggestion chips ── */
.chips-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 22px;
}
.chip {
    background: #FFFFFF;
    border: 1.5px solid #C8D8E8;
    border-radius: 20px;
    padding: 7px 16px;
    font-size: 0.8rem;
    font-weight: 500;
    color: #2C6FA0;
    cursor: default;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}

/* ── Loading overlay ── */
.loading-wrap {
    text-align: center;
    padding: 80px 24px;
}
.loading-icon { font-size: 3.5rem; margin-bottom: 18px; }
.loading-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #1B3D5C;
    margin-bottom: 8px;
}
.loading-sub {
    font-size: 0.85rem;
    color: #7A96AC;
}

/* ── Retrieval slider (inside dark sidebar) ── */
[data-testid="stSidebar"] [data-testid="stSlider"] label p {
    color: #A8BDD0 !important;
    font-size: 0.82rem !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
    background: #2E93D4 !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 0 6px rgba(46,147,212,0.6) !important;
}
.retrieval-hint {
    font-size: 0.7rem;
    color: #3E6E8A;
    line-height: 1.5;
    margin-top: 6px;
    padding: 8px 10px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 7px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #C8D8E8; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #A8BCCC; }
</style>
""", unsafe_allow_html=True)



# ── Source citation card ──────────────────────────────────────────────────────

def render_source_card(num: int, src: dict) -> None:
    """Render one source citation card with number pill, client badge, and snippet."""
    client = src.get("client", "Other")
    fg, bg = CLIENT_BADGE_STYLE.get(client, CLIENT_BADGE_STYLE["Other"])
    slide_label = f"Slide {src['slide']}  ·  " if src.get("slide") else ""
    snippet = src.get("snippet", "")
    st.markdown(f"""
    <div class="src-card">
        <div class="src-head">
            <span class="src-num">[{num}]</span>
            <span class="src-name">📎&nbsp;{src['filename']}</span>
            <span class="client-badge" style="color:{fg};background:{bg};">{client}</span>
        </div>
        <div class="src-meta">{slide_label}{src['path']}</div>
        {f'<div class="src-snippet">{snippet}</div>' if snippet else ''}
    </div>
    """, unsafe_allow_html=True)

# ── Session state defaults ────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []


# ── RAG load (show loading screen only on first session init) ─────────────────

# Calculate the fingerprint instantly to ensure we hit the right cache
current_fp = get_current_fingerprint(DATA_DIR)

if "rag_ready" not in st.session_state:
    placeholder = st.empty()
    placeholder.markdown("""
    <div class="loading-wrap">
        <div class="loading-icon">🔷</div>
        <div class="loading-title">Initialising Knowledge Base</div>
        <div class="loading-sub">Indexing enterprise documents — this only runs once</div>
    </div>
    """, unsafe_allow_html=True)

    vs, llm, *_ = initialize_rag(DATA_DIR, current_fp)

    st.session_state.rag_ready = True
    placeholder.empty()
else:
    vs, llm, *_ = initialize_rag(DATA_DIR, current_fp)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    # Branding
    st.markdown("""
    <div class="brand-logo">
        <div class="brand-icon">🔷</div>
        <div>
            <div class="brand-name">BRILLIO</div>
            <div class="brand-tag">Enterprise Knowledge Assistant</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    # System status
    st.markdown('<div class="sb-section">System Status</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="status-pill">
        <span class="status-dot"></span>Knowledge Base Ready
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Active model
    st.markdown('<div class="sb-section">Active Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="model-badge">
        ✦&nbsp; GPT-OSS 120B (Groq)
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Document filter
    st.markdown('<div class="sb-section">Scope Filter</div>', unsafe_allow_html=True)
    client_filter = st.multiselect(
        "Restrict search to",
        options=sorted(CLIENT_LABELS.values()),
        default=st.session_state.get("client_filter", []),
        key="client_filter",
        help="Empty = search all clients. Select one or more to narrow retrieval.",
    )
    if client_filter:
        st.markdown(
            f'<div class="retrieval-hint">🎯 Searching only: '
            f'{", ".join(client_filter)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    # Retrieval settings
    st.markdown('<div class="sb-section">Retrieval Settings</div>', unsafe_allow_html=True)
    retrieval_k = st.slider(
        "Sources to retrieve",
        min_value=1,
        max_value=10,
        value=st.session_state.get("retrieval_k", 5),
        step=1,
        key="retrieval_k",
        help="Number of document chunks passed to the LLM as context.",
    )
    if retrieval_k <= 2:
        hint = "⚡ Precise — best for targeted, single-topic questions"
    elif retrieval_k <= 4:
        hint = "⚖️ Balanced — good for most queries"
    elif retrieval_k <= 7:
        hint = "🔍 Broad — useful for cross-document comparisons"
    else:
        hint = "📚 Deep — maximum context, slower response"
    st.markdown(f'<div class="retrieval-hint">{hint}</div>', unsafe_allow_html=True)

    rewrite_followups = st.toggle(
        "Smart follow-ups",
        value=st.session_state.get("rewrite_followups", True),
        key="rewrite_followups",
        help="Rewrites follow-up questions into standalone queries before retrieval. "
             "Costs 1 extra LLM call per message.",
    )

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    # Conversation controls
    st.markdown('<div class="sb-section">Conversation</div>', unsafe_allow_html=True)
    if st.button("＋  New Conversation"):
        st.session_state.messages = []
        st.rerun()

    # Export current conversation as Markdown
    if st.session_state.messages:
        st.download_button(
            label="⬇  Export as Markdown",
            data=export_conversation_md(st.session_state.messages),
            file_name=f"brillio-chat-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    # Message count
    msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])
    if msg_count:
        st.markdown(f"""
        <div style="text-align:center; margin-top:8px; font-size:0.75rem; color:#3E6E8A;">
            {msg_count} message{"s" if msg_count != 1 else ""} this session
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="sb-divider">', unsafe_allow_html=True)

    # About
    with st.expander("ℹ️  About Brillio"):
        st.markdown("""
        <div style="font-size:0.8rem; line-height:1.65; color:#6A9AB5; padding: 4px 0;">
        Brillio is an enterprise RAG assistant that retrieves answers directly from your
        internal knowledge base — presentations, reports, and proposals.<br><br>
        Documents are indexed once and cached for instant subsequent retrieval.
        Powered by <strong style="color:#5BAADC;">Groq</strong>,
        <strong style="color:#5BAADC;">ChromaDB</strong>, and
        <strong style="color:#5BAADC;">LangChain</strong>.
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="position:absolute; bottom:20px; left:0; right:0; text-align:center;
                font-size:0.67rem; color:#2A5472; letter-spacing:0.04em;">
        © 2026 · Internal Use Only
    </div>
    """, unsafe_allow_html=True)


# ── Main: header ─────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="brillio-header">
    <div class="brillio-icon">🔷</div>
    <div>
        <div class="brillio-title">Enterprise Knowledge Assistant</div>
        <div class="brillio-subtitle">
            Query across client proposals, audits, and internal R&D documents
        </div>
    </div>
    <div class="header-right">
        <div class="status-pill">
            <span class="status-dot"></span>Live
        </div>
        <div style="font-size:0.7rem; color:#3E6E8A; margin-top:2px;">
            {len(CLIENT_LABELS)} client{" " if len(CLIENT_LABELS) == 1 else "s"} indexed
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Render chat history ───────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📄  {len(msg['sources'])} source(s) referenced"):
                for i, src in enumerate(msg["sources"], start=1):
                    render_source_card(i, src)


# ── Welcome screen (shown when no messages yet) ───────────────────────────────

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-wrap">
        <div class="welcome-icon">💬</div>
        <div class="welcome-heading">How can I help you today?</div>
        <div class="welcome-body">
            Ask me anything about client projects, proposals, security audits,
            cloud migrations, AI prototypes, or any document in the knowledge base.
            I'll retrieve the most relevant slides and synthesise a clear answer.
        </div>
        <div class="chips-wrap">
            <span class="chip">☁️ Azure Cloud Migration</span>
            <span class="chip">🔒 SOC 2 / ISO 27001</span>
            <span class="chip">🤖 Generative AI Proposals</span>
            <span class="chip">📊 Data Analytics</span>
            <span class="chip">🔎 Active Bids</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Chat input & live response ────────────────────────────────────────────────

if user_input := st.chat_input("Ask about a client, project, proposal, or technology…"):

    # Render and store user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Read sidebar controls
    retrieval_k    = st.session_state.get("retrieval_k", 5)
    client_filter  = st.session_state.get("client_filter", [])
    use_rewriter   = st.session_state.get("rewrite_followups", True)
    history        = st.session_state.messages[:-1]

    # Optionally rewrite follow-ups into standalone retrieval queries
    retrieval_query = (
        rewrite_query(llm, history, user_input) if use_rewriter else user_input
    )

    # Auto-detect client scope from query; explicit sidebar filter takes priority
    auto_filter    = detect_clients_in_query(retrieval_query)
    effective_filter = client_filter if client_filter else auto_filter

    # MMR retrieval scoped to detected/selected clients
    retrieved = retrieve_chunks(vs, retrieval_query, retrieval_k, effective_filter)

    context_parts, raw_sources = [], []
    for idx, doc in enumerate(retrieved, start=1):
        fpath  = doc.metadata.get("source", "Unknown")
        fname  = doc.metadata.get("filename", os.path.basename(fpath))
        slide  = doc.metadata.get("slide", "")
        client = doc.metadata.get("client", classify_client(fpath))
        snippet = doc.page_content.strip().replace("\n", " ")
        snippet = (snippet[:200] + "…") if len(snippet) > 200 else snippet
        raw_sources.append({
            "path": os.path.abspath(fpath),
            "filename": fname,
            "slide": slide,
            "client": client,
            "snippet": snippet,
        })
        # Numbered chunks the LLM can cite inline as [1], [2], …
        context_parts.append(
            f"[{idx}] Source: {fname} (Slide {slide}) | Client: {client}\n"
            f"{doc.page_content}\n"
        )

    context_str = "\n---\n".join(context_parts) or "(no relevant chunks found)"
    prompt = build_prompt(history, context_str, user_input, client_scope=effective_filter or None)

    # Stream the assistant response
    with st.chat_message("assistant"):
        full_response = st.write_stream(response_stream(llm, prompt))

        # Decide whether sources are relevant to show
        should_hide = any(kw in full_response.lower() for kw in FALLBACK)
        sources_to_store = [] if should_hide else raw_sources

        # Show source citations inline (immediately after streaming)
        if sources_to_store:
            with st.expander(f"📄  {len(sources_to_store)} source(s) referenced"):
                for i, src in enumerate(sources_to_store, start=1):
                    render_source_card(i, src)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources_to_store,
    })
