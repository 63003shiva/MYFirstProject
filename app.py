"""
DocMind - RAG-based Document Q&A using Endee Vector Database
Powered by Endee (vector DB) + sentence-transformers (embeddings) + Claude (LLM)
"""

import os
import re
import time
import streamlit as st
from pathlib import Path

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind – RAG Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 12px; text-align: center;
        margin-bottom: 2rem; color: white;
    }
    .main-header h1 { font-size: 2.5rem; margin: 0; }
    .main-header p  { font-size: 1.1rem; margin: 0.5rem 0 0; opacity: 0.9; }
    .answer-box {
        background: #f0f4ff; border-left: 4px solid #667eea;
        padding: 1.5rem; border-radius: 8px; margin: 1rem 0;
    }
    .source-card {
        background: #ffffff; border: 1px solid #e0e0e0;
        padding: 1rem; border-radius: 8px; margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .chunk-text { font-size: 0.85rem; color: #555; font-style: italic; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 12px;
        font-size: 0.75rem; font-weight: bold;
    }
    .badge-green  { background:#d4edda; color:#155724; }
    .badge-purple { background:#e8d5f5; color:#5b2c6f; }
    .status-bar { padding: 0.5rem 1rem; border-radius: 6px; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Lazy imports (avoid crashing on missing deps at startup) ───────────────────
@st.cache_resource
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")   # 384-dim

@st.cache_resource
def get_endee_client(base_url: str, auth_token: str):
    from endee import Endee, Precision
    client = Endee(auth_token if auth_token else "")
    client.set_base_url(f"{base_url.rstrip('/')}/api/v1")
    return client, Precision

# ── Constants ──────────────────────────────────────────────────────────────────
INDEX_NAME   = "docmind_rag"
EMBED_DIM    = 384
CHUNK_SIZE   = 400   # characters per chunk
CHUNK_OVERLAP = 80
TOP_K        = 5

# ── Helpers ────────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 30]


def ingest_documents(docs: list[dict], client, Precision, embedder):
    """
    docs: [{"filename": str, "text": str}]
    Embeds chunks and upserts into Endee.
    """
    # Create index if it doesn't exist
    existing = [idx["name"] for idx in client.list_indexes()]
    if INDEX_NAME not in existing:
        client.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            space_type="cosine",
            precision=Precision.INT8,
        )

    index = client.get_index(INDEX_NAME)

    vectors = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        embeddings = embedder.encode(chunks, show_progress_bar=False)
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            vid = re.sub(r"[^a-z0-9_-]", "_", doc["filename"].lower()) + f"_{i}"
            vectors.append({
                "id":     vid,
                "vector": emb.tolist(),
                "meta":   {"filename": doc["filename"], "chunk": chunk, "chunk_index": i},
                "filter": {"source": doc["filename"][:30]},
            })

    if vectors:
        index.upsert(vectors)

    return len(vectors)


def retrieve(query: str, client, embedder, top_k: int = TOP_K):
    """Embed query and retrieve top-k chunks from Endee."""
    index = client.get_index(INDEX_NAME)
    q_vec = embedder.encode([query])[0].tolist()
    results = index.query(vector=q_vec, top_k=top_k, ef=128)
    return results


def call_claude(context: str, question: str, api_key: str) -> str:
    """Call Claude API with retrieved context."""
    import anthropic
    client_ai = anthropic.Anthropic(api_key=api_key)
    system = (
        "You are a helpful document assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the answer is not in the context, say so clearly. "
        "Be concise and accurate."
    )
    user_msg = f"""Context from documents:
---
{context}
---

Question: {question}

Answer:"""
    msg = client_ai.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )
    return msg.content[0].text


# ── Sidebar: Configuration ─────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://endee.io/images/1.svg", width=120) if False else None
    st.title("⚙️ Configuration")

    st.subheader("🗄️ Endee Vector DB")
    endee_url   = st.text_input("Endee Base URL", value="http://localhost:8080",
                                help="URL where Endee server is running")
    endee_token = st.text_input("Auth Token (optional)", value="", type="password",
                                help="Leave blank if Endee runs without auth")

    st.subheader("🤖 Claude LLM")
    claude_key  = st.text_input("Anthropic API Key", value="", type="password",
                                help="Get your key at console.anthropic.com")

    st.divider()
    # Connection test
    if st.button("🔌 Test Endee Connection", use_container_width=True):
        try:
            client, Precision = get_endee_client(endee_url, endee_token)
            client.list_indexes()
            st.success("✅ Connected to Endee!")
        except Exception as e:
            st.error(f"❌ {e}")

    st.divider()
    st.markdown("**📚 Resources**")
    st.markdown("- [Endee GitHub](https://github.com/endee-io/endee)")
    st.markdown("- [Endee Docs](https://docs.endee.io)")
    st.markdown("- [Claude API](https://console.anthropic.com)")


# ── Main UI ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🧠 DocMind</h1>
  <p>Retrieval-Augmented Generation · Powered by <strong>Endee Vector Database</strong> + Claude AI</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📤 Upload & Ingest", "💬 Ask Questions", "📊 Index Status"])

# ────────────────────────────── TAB 1: INGEST ──────────────────────────────────
with tab1:
    st.subheader("Upload Documents")
    st.markdown("Upload `.txt` or `.pdf` files. They will be chunked, embedded, and stored in **Endee**.")

    uploaded = st.file_uploader(
        "Choose files", type=["txt", "pdf"],
        accept_multiple_files=True,
        help="Supports plain text and PDF files"
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        use_samples = st.checkbox("📄 Use sample documents", value=True,
                                  help="Load pre-built sample docs about AI, ML, and vector databases")

    if st.button("🚀 Ingest into Endee", type="primary", use_container_width=True):
        if not endee_url:
            st.error("Please enter the Endee URL in the sidebar.")
        else:
            docs_to_ingest = []

            # Sample documents
            if use_samples:
                sample_dir = Path("sample_docs")
                for f in sample_dir.glob("*.txt"):
                    docs_to_ingest.append({"filename": f.name, "text": f.read_text()})

            # Uploaded files
            for uf in (uploaded or []):
                if uf.name.endswith(".txt"):
                    docs_to_ingest.append({"filename": uf.name, "text": uf.read().decode("utf-8", errors="ignore")})
                elif uf.name.endswith(".pdf"):
                    try:
                        import pdfplumber
                        with pdfplumber.open(uf) as pdf:
                            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
                        docs_to_ingest.append({"filename": uf.name, "text": text})
                    except ImportError:
                        st.warning(f"pdfplumber not installed; skipping {uf.name}. Run: pip install pdfplumber")

            if not docs_to_ingest:
                st.warning("No documents to ingest. Upload files or enable sample documents.")
            else:
                with st.spinner("Loading embedder (first time may take ~30s)…"):
                    embedder = load_embedder()
                with st.spinner(f"Ingesting {len(docs_to_ingest)} document(s) into Endee…"):
                    try:
                        client, Precision = get_endee_client(endee_url, endee_token)
                        t0 = time.time()
                        total_chunks = ingest_documents(docs_to_ingest, client, Precision, embedder)
                        elapsed = time.time() - t0
                        st.success(f"✅ Ingested **{len(docs_to_ingest)}** document(s) → **{total_chunks}** chunks in {elapsed:.1f}s")
                        for d in docs_to_ingest:
                            st.markdown(f"- `{d['filename']}` — {len(chunk_text(d['text']))} chunks")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")
                        st.info("Make sure Endee is running: `docker compose up -d`")

# ────────────────────────────── TAB 2: ASK ────────────────────────────────────
with tab2:
    st.subheader("Ask Your Documents")
    st.markdown("Type a question. DocMind will retrieve relevant chunks from **Endee** and use **Claude** to answer.")

    question = st.text_input("🔍 Your question", placeholder="e.g. What is a vector database?")

    col_a, col_b = st.columns(2)
    with col_a:
        top_k_val = st.slider("Top-K chunks to retrieve", 1, 10, TOP_K)
    with col_b:
        show_chunks = st.checkbox("Show retrieved chunks", value=True)

    if st.button("🧠 Get Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not claude_key:
            st.warning("Please enter your Anthropic API Key in the sidebar.")
        elif not endee_url:
            st.warning("Please enter the Endee URL in the sidebar.")
        else:
            with st.spinner("🔎 Retrieving from Endee…"):
                try:
                    embedder      = load_embedder()
                    client, _     = get_endee_client(endee_url, endee_token)
                    results       = retrieve(question, client, embedder, top_k=top_k_val)
                except Exception as e:
                    st.error(f"Retrieval failed: {e}")
                    st.stop()

            if not results:
                st.warning("No results found. Please ingest documents first.")
            else:
                # Build context
                context_parts = []
                for r in results:
                    meta = r.get("meta", {})
                    chunk = meta.get("chunk", "")
                    fname = meta.get("filename", "unknown")
                    context_parts.append(f"[Source: {fname}]\n{chunk}")
                context = "\n\n".join(context_parts)

                with st.spinner("🤖 Generating answer with Claude…"):
                    try:
                        answer = call_claude(context, question, claude_key)
                    except Exception as e:
                        st.error(f"Claude API error: {e}")
                        st.stop()

                # Display answer
                st.markdown("### 💡 Answer")
                st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

                # Display sources
                if show_chunks:
                    st.markdown("### 📄 Retrieved Chunks from Endee")
                    for i, r in enumerate(results, 1):
                        meta  = r.get("meta", {})
                        score = r.get("similarity", 0)
                        chunk = meta.get("chunk", "")
                        fname = meta.get("filename", "unknown")
                        with st.expander(f"Chunk {i} · `{fname}` · similarity: {score:.3f}"):
                            st.markdown(f'<p class="chunk-text">{chunk}</p>', unsafe_allow_html=True)

# ────────────────────────────── TAB 3: STATUS ─────────────────────────────────
with tab3:
    st.subheader("Endee Index Status")
    if st.button("🔄 Refresh Status", use_container_width=True):
        try:
            client, _ = get_endee_client(endee_url, endee_token)
            indexes   = client.list_indexes()
            if not indexes:
                st.info("No indexes found. Ingest documents first.")
            else:
                for idx in indexes:
                    name = idx.get("name", "?")
                    st.markdown(f"**Index: `{name}`**")
                    try:
                        info = client.get_index(name).describe()
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Vectors", info.get("vector_count", "—"))
                        col2.metric("Dimension", info.get("dimension", "—"))
                        col3.metric("Space", info.get("space_type", "—"))
                    except Exception:
                        st.json(idx)
                    st.divider()
        except Exception as e:
            st.error(f"Could not fetch index info: {e}")

    st.markdown("#### 🐳 Quick Start — Run Endee with Docker")
    st.code("""# One-command setup (copy this!)
mkdir endee && cd endee
cat > docker-compose.yml << 'EOF'
services:
  endee:
    image: endeeio/endee-server:latest
    container_name: endee-server
    ports:
      - "8080:8080"
    environment:
      NDD_NUM_THREADS: 0
      NDD_AUTH_TOKEN: ""
    volumes:
      - endee-data:/data
    restart: unless-stopped
volumes:
  endee-data:
EOF
docker compose up -d""", language="bash")
