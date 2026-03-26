# 🧠 DocMind — RAG-based Document Q&A using Endee Vector Database

> **Retrieval-Augmented Generation (RAG)** powered by **[Endee](https://github.com/endee-io/endee)** as the vector database, `sentence-transformers` for embeddings, and **Claude AI** as the LLM.

---

## 📌 Project Overview

**DocMind** is a fully functional RAG (Retrieval-Augmented Generation) application that allows users to:

1. **Upload documents** (`.txt` or `.pdf` files)
2. **Embed and store** document chunks into **Endee vector database**
3. **Ask natural language questions** about the uploaded documents
4. **Receive accurate, grounded answers** powered by Claude AI — with cited source chunks

This project demonstrates a **real-world AI use case** — making your private documents searchable and queryable using state-of-the-art AI, all running locally.

---

## 🏗️ System Design

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGESTION PIPELINE                          │
│                                                                     │
│  Documents (.txt/.pdf)                                              │
│       │                                                             │
│       ▼                                                             │
│  Text Chunker  ──► Overlapping 400-char chunks                      │
│       │                                                             │
│       ▼                                                             │
│  Embedding Model (all-MiniLM-L6-v2, 384-dim)                        │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────────────────────────┐                                │
│  │   ENDEE VECTOR DATABASE         │                                │
│  │   • HNSW Index (cosine, INT8)   │                                │
│  │   • Vectors + metadata stored   │                                │
│  └─────────────────────────────────┘                                │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE                             │
│                                                                     │
│  User Question                                                      │
│       │                                                             │
│       ▼                                                             │
│  Embedding Model  ──► Query vector (384-dim)                        │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────────────────────────┐                                │
│  │   ENDEE VECTOR DATABASE         │                                │
│  │   • ANN Search (top-K=5)        │                                │
│  │   • Returns similar chunks      │                                │
│  └─────────────────────────────────┘                                │
│       │                                                             │
│       ▼                                                             │
│  Context Builder  ──► Combines retrieved chunks                     │
│       │                                                             │
│       ▼                                                             │
│  Claude AI (claude-sonnet-4-20250514)                               │
│       │                                                             │
│       ▼                                                             │
│  Grounded Answer + Source Citations                                 │
└─────────────────────────────────────────────────────────────────────┘
```

### Tech Stack

| Component         | Technology                          | Purpose                        |
|-------------------|-------------------------------------|--------------------------------|
| **Vector Database** | [Endee](https://github.com/endee-io/endee) | Store & search document embeddings |
| **Embedding Model** | `all-MiniLM-L6-v2` (sentence-transformers) | Convert text → 384-dim vectors |
| **LLM**           | Claude (`claude-sonnet-4-20250514`) | Generate answers from context  |
| **UI Framework**  | Streamlit                           | Interactive web interface      |
| **PDF Parsing**   | pdfplumber                          | Extract text from PDFs         |
| **Containerization** | Docker / Docker Compose          | Run Endee locally              |

---

## 🔍 How Endee Is Used

Endee serves as the **core vector store** in this RAG pipeline:

### 1. Index Creation
```python
from endee import Endee, Precision

client = Endee()  # connects to localhost:8080
client.create_index(
    name="docmind_rag",
    dimension=384,        # matches all-MiniLM-L6-v2 output
    space_type="cosine",  # cosine similarity for semantic search
    precision=Precision.INT8  # quantized for memory efficiency
)
```

### 2. Upserting Document Chunks
```python
index = client.get_index("docmind_rag")

index.upsert([
    {
        "id": "my_doc_0",
        "vector": [0.12, -0.34, ...],   # 384-dim embedding
        "meta": {
            "filename": "my_doc.txt",
            "chunk": "Original text of this chunk...",
            "chunk_index": 0
        },
        "filter": {"source": "my_doc.txt"}
    }
])
```

### 3. Semantic Search at Query Time
```python
query_vector = embedder.encode(["What is a vector database?"])[0].tolist()

results = index.query(
    vector=query_vector,
    top_k=5,    # retrieve top 5 most similar chunks
    ef=128      # HNSW search quality parameter
)
# results → [{"id": ..., "similarity": 0.92, "meta": {...}}, ...]
```

The retrieved `meta.chunk` fields are then passed as context to Claude, which generates an accurate answer grounded in the actual document content.

---

## 🚀 Setup Instructions

### Prerequisites

- Python 3.10+
- Docker + Docker Compose
- Anthropic API Key ([get one here](https://console.anthropic.com))

---

### Step 1: Star & Fork the Endee Repository

> ⚠️ **Mandatory before starting!**

1. Go to [https://github.com/endee-io/endee](https://github.com/endee-io/endee)
2. Click ⭐ **Star** the repository
3. Click 🍴 **Fork** to your personal account

---

### Step 2: Clone This Repository

```bash
git clone https://github.com/<YOUR_USERNAME>/docmind-rag-endee.git
cd docmind-rag-endee
```

---

### Step 3: Start Endee Vector Database

```bash
# Start Endee using Docker Compose (included in this repo)
docker compose up -d

# Verify it's running
docker ps
# You should see: endee-server  running  0.0.0.0:8080->8080/tcp

# Open the Endee dashboard
open http://localhost:8080
```

---

### Step 4: Install Python Dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` will download the embedding model (~90MB) on first run.

---

### Step 5: Run the Application

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

### Step 6: Use the App

1. **Sidebar**: Enter your Endee URL (`http://localhost:8080`) and Anthropic API Key
2. **Tab 1 — Upload & Ingest**: Click "Ingest into Endee" (sample docs are pre-loaded)
3. **Tab 2 — Ask Questions**: Type a question like *"What is RAG?"* and click "Get Answer"
4. **Tab 3 — Index Status**: View how many vectors are stored in Endee

---

## 📁 Project Structure

```
docmind-rag-endee/
│
├── app.py                    # Main Streamlit application
├── docker-compose.yml        # Endee vector database setup
├── requirements.txt          # Python dependencies
├── .gitignore
├── README.md
│
└── sample_docs/              # Pre-built sample documents
    ├── vector_databases.txt  # Introduction to vector DBs
    ├── rag_explained.txt     # How RAG works
    └── endee_deep_dive.txt   # Endee features and usage
```

---

## 💡 Example Questions to Try

After ingesting the sample documents, try asking:

- *"What is a vector database?"*
- *"How does RAG work step by step?"*
- *"What are the features of Endee?"*
- *"What is HNSW indexing?"*
- *"What is the difference between RAG and fine-tuning?"*
- *"How do I use the Endee Python SDK?"*

---

## 🔧 Configuration

| Setting                | Default              | Description                              |
|------------------------|----------------------|------------------------------------------|
| Endee URL              | `http://localhost:8080` | URL of the running Endee server       |
| Auth Token             | *(empty)*            | Optional, for authenticated Endee runs   |
| Anthropic API Key      | *(required)*         | Your Claude API key                      |
| Top-K                  | 5                    | Number of chunks retrieved per query     |
| Chunk Size             | 400 chars            | Size of each document chunk              |
| Chunk Overlap          | 80 chars             | Overlap between consecutive chunks       |
| Embedding Model        | all-MiniLM-L6-v2     | 384-dimensional sentence embeddings      |
| Embedding Dimension    | 384                  | Must match the model output              |

---

## 🧩 Key Design Decisions

### Why Endee?
Endee is purpose-built for high-performance vector search. Unlike heavier databases, it runs on a single node with Docker and exposes a clean Python SDK — perfect for prototyping and production RAG systems.

### Why Overlapping Chunks?
Chunks of 400 characters with 80-character overlap ensure that sentence boundaries and context aren't lost at chunk edges, improving retrieval accuracy.

### Why INT8 Precision?
INT8 quantization reduces memory usage significantly with minimal accuracy loss, making Endee efficient for storing large numbers of vectors.

### Why Cosine Similarity?
For text embeddings, cosine similarity measures the angle between vectors (semantic direction), not magnitude — this is the standard for sentence-level semantic search.

---

## 📸 Screenshots

| Upload & Ingest | Ask Questions |
|-----------------|---------------|
| Upload docs → chunked → embedded → stored in Endee | Question → Endee retrieval → Claude answer |

---

## 🙏 Acknowledgements

- [Endee](https://github.com/endee-io/endee) — High-performance open-source vector database
- [sentence-transformers](https://www.sbert.net/) — State-of-the-art text embeddings
- [Anthropic Claude](https://www.anthropic.com) — Powerful and safe LLM
- [Streamlit](https://streamlit.io) — Rapid Python web app framework

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

*Built for the Tap Academy × Endee.io assignment — March 2026*
