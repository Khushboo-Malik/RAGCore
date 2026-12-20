# 🔎 RAGCore (RecallAI)

A modular Retrieval-Augmented Generation (RAG) app for asking questions over PDF documents, with both a Streamlit web interface (`app.py`) and a CLI mode (`src/main.py`).

## ⚙️ How it works

1. **Ingestion (`src/ingest.py`):** Loads uploaded PDFs with `PyMuPDFLoader` and splits text into overlapping chunks (`chunk_size=500`, `chunk_overlap=100`) using `RecursiveCharacterTextSplitter`.
2. **Embeddings (`src/embeddings.py`):** Generates embeddings locally using `sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings` (no external embedding API required).
3. **Vector Store & Retrieval (`src/vector_store.py`, `src/retriever.py`):** Indexes chunks into an in-memory Chroma vector store per document and retrieves the top `k=4` similar chunks for each query.
4. **Generation (`src/rag_chain.py`):** Runs a LangChain LCEL chain backed by Groq (`ChatGroq` with `openai/gpt-oss-20b`, `temperature=0`) grounded strictly in the retrieved context.

## 📁 Project structure

```text
├── app.py                  # Streamlit chat UI (RecallAI)
├── requirements.txt
└── src/
    ├── ingest.py           # PDF loading and chunking
    ├── embeddings.py       # Local MiniLM embedding model
    ├── vector_store.py     # In-memory Chroma vector store
    ├── retriever.py        # Top-k similarity retriever
    ├── rag_chain.py        # LangChain LCEL chain + Groq LLM
    └── main.py             # CLI runner for local PDFs
```

## 🚀 Running locally

Requires Python 3.11+ and a [Groq API key](https://console.groq.com/).

```bash
git clone https://github.com/Khushboo-Malik/RAGCore.git
cd RAGCore
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

**Run the Streamlit web app:**

```bash
streamlit run app.py
```

Upload any text-based PDF in the sidebar and start asking questions.

**Run in CLI mode:**

Place a PDF at `data/documents/sample.pdf`, then run from the repo root:

```bash
python -m src.main
```
