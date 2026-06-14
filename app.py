# ─── app.py ──────────────────────────────────────────────────
# StudyMind — Streamlit UI
# Run: streamlit run app.py

import os, time
import streamlit as st

from src.ingest import ingest_pdf
from src.llm_chain import build_chain, ask, save_history, load_history
from config import UPLOAD_DIR, INDEX_DIR, APP_TITLE, APP_ICON

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — dark, minimal, purposeful ────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Space+Grotesk:wght@500;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #0d0f14;
    color: #e2e8f0;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #13161e;
    border-right: 1px solid #1e2330;
  }

  /* Main header */
  .brand-header {
    display: flex; align-items: center; gap: 12px;
    padding: 8px 0 24px;
    border-bottom: 1px solid #1e2330;
    margin-bottom: 24px;
  }
  .brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem; font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0;
  }
  .brand-sub {
    font-size: 0.78rem; color: #64748b;
    letter-spacing: 0.05em; text-transform: uppercase;
  }

  /* Chat bubbles */
  .msg-user {
    background: #1e2330;
    border-left: 3px solid #818cf8;
    padding: 12px 16px; border-radius: 0 8px 8px 0;
    margin: 8px 0; font-size: 0.92rem;
  }
  .msg-bot {
    background: #151821;
    border-left: 3px solid #38bdf8;
    padding: 12px 16px; border-radius: 0 8px 8px 0;
    margin: 8px 0; font-size: 0.92rem; line-height: 1.6;
  }
  .msg-label {
    font-size: 0.7rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.08em;
    color: #475569; margin-bottom: 4px;
  }

  /* Source chip */
  .source-chip {
    display: inline-block;
    background: #1e2d3d; color: #38bdf8;
    border: 1px solid #1e4060;
    font-size: 0.7rem; padding: 2px 8px;
    border-radius: 99px; margin: 4px 4px 0 0;
  }

  /* Latency badge */
  .latency {
    font-size: 0.68rem; color: #334155;
    float: right; margin-top: -4px;
  }

  /* Metric cards */
  .metric-row { display: flex; gap: 12px; margin-bottom: 20px; }
  .metric-card {
    flex: 1; background: #13161e;
    border: 1px solid #1e2330; border-radius: 8px;
    padding: 12px 16px; text-align: center;
  }
  .metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem; font-weight: 700; color: #818cf8;
  }
  .metric-label { font-size: 0.7rem; color: #64748b; margin-top: 2px; }

  /* Button override */
  .stButton > button {
    background: linear-gradient(135deg, #4f46e5, #0ea5e9);
    color: white; border: none; border-radius: 6px;
    font-weight: 500; transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.85; }

  /* Input */
  .stTextInput > div > div > input,
  .stChatInput > div {
    background: #13161e !important;
    border: 1px solid #1e2330 !important;
    color: #e2e8f0 !important; border-radius: 8px !important;
  }

  /* File uploader */
  .uploadedFile { background: #13161e; border-radius: 6px; }

  /* Hide Streamlit branding */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────
if "messages"      not in st.session_state: st.session_state.messages      = load_history()
if "chain"         not in st.session_state: st.session_state.chain         = None
if "total_chunks"  not in st.session_state: st.session_state.total_chunks  = 0
if "total_queries" not in st.session_state: st.session_state.total_queries = 0
if "avg_latency"   not in st.session_state: st.session_state.avg_latency   = []
if "indexed_files" not in st.session_state: st.session_state.indexed_files = []


# ── Sidebar — document upload ─────────────────────────────────
with st.sidebar:
    st.markdown("### 📚 Document Library")
    st.markdown("<p style='font-size:0.78rem;color:#64748b'>Upload PDFs to study from</p>",
                unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload PDF(s)", type="pdf",
        accept_multiple_files=True, label_visibility="collapsed"
    )

    if uploaded_files:
        if st.button("⚡ Index Documents", use_container_width=True):
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            total = 0
            with st.spinner("Embedding documents..."):
                for uf in uploaded_files:
                    save_path = os.path.join(UPLOAD_DIR, uf.name)
                    with open(save_path, "wb") as f:
                        f.write(uf.read())
                    chunks = ingest_pdf(save_path)
                    total += chunks
                    if uf.name not in st.session_state.indexed_files:
                        st.session_state.indexed_files.append(uf.name)
            st.session_state.total_chunks += total
            st.session_state.chain = build_chain()   # rebuild with new docs
            st.success(f"✅ Indexed {total} chunks!")

    if st.session_state.indexed_files:
        st.markdown("---")
        st.markdown("**Indexed files**")
        for fname in st.session_state.indexed_files:
            st.markdown(f"<span style='font-size:0.8rem;color:#38bdf8'>📄 {fname}</span>",
                        unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chain    = build_chain() if os.path.exists(INDEX_DIR) else None
        save_history([])
        st.rerun()

    st.markdown("""
    <div style='position:fixed;bottom:20px;font-size:0.7rem;color:#334155'>
      Powered by Mistral 7B · FAISS · LangChain
    </div>""", unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────
st.markdown("""
<div class="brand-header">
  <div>
    <p class="brand-title">🧠 StudyMind</p>
    <p class="brand-sub">AI-Powered Document Q&A · Local · Private</p>
  </div>
</div>""", unsafe_allow_html=True)

# Metrics row
avg_lat = round(sum(st.session_state.avg_latency) /
                len(st.session_state.avg_latency)) if st.session_state.avg_latency else 0
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="metric-value">{len(st.session_state.indexed_files)}</div>
    <div class="metric-label">Documents Loaded</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">{st.session_state.total_chunks}</div>
    <div class="metric-label">Chunks Indexed</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">{st.session_state.total_queries}</div>
    <div class="metric-label">Questions Asked</div>
  </div>
  <div class="metric-card">
    <div class="metric-value">{avg_lat}ms</div>
    <div class="metric-label">Avg Latency</div>
  </div>
</div>""", unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────
chat_container = st.container()
with chat_container:
    if not st.session_state.messages:
        st.markdown("""
        <div style='text-align:center;padding:60px 20px;color:#334155'>
          <p style='font-size:2rem'>📖</p>
          <p style='font-size:1rem;font-weight:500;color:#475569'>Upload a PDF to get started</p>
          <p style='font-size:0.82rem'>Ask anything — definitions, summaries, explanations</p>
        </div>""", unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-user">
                  <div class="msg-label">You</div>
                  {msg['content']}
                </div>""", unsafe_allow_html=True)
            else:
                sources_html = "".join(
                    f'<span class="source-chip">📄 {s["file"]} · p.{int(s["page"])+1}</span>'
                    for s in msg.get("sources", [])
                )
                lat_html = f'<span class="latency">{msg.get("latency_ms", "")}ms</span>' \
                           if msg.get("latency_ms") else ""
                st.markdown(f"""
                <div class="msg-bot">
                  <div class="msg-label">StudyMind {lat_html}</div>
                  {msg['content']}
                  <div style='margin-top:8px'>{sources_html}</div>
                </div>""", unsafe_allow_html=True)


# ── Chat input ────────────────────────────────────────────────
question = st.chat_input("Ask anything about your documents…")

if question:
    if st.session_state.chain is None:
        # Try loading existing index silently
        if os.path.exists(INDEX_DIR):
            st.session_state.chain = build_chain()
        else:
            st.warning("⚠️ Please upload and index a PDF first.")
            st.stop()

    # Append user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Thinking…"):
        response = ask(st.session_state.chain, question)

    # Append assistant message
    st.session_state.messages.append({
        "role":       "assistant",
        "content":    response["answer"],
        "sources":    response["sources"],
        "latency_ms": response["latency_ms"],
    })

    st.session_state.total_queries += 1
    st.session_state.avg_latency.append(response["latency_ms"])
    save_history(st.session_state.messages)
    st.rerun()
