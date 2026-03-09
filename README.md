# Second Brain — Local RAG with Ollama & ChromaDB

A fully local, privacy-first AI assistant that answers questions based on **your own documents** — no API key, no cloud, no costs.

Built with Python, Ollama, ChromaDB, and sentence-transformers.

---

## What is this?

Large Language Models like LLaMA know a lot — but they don't know **your** notes, PDFs, or documents.

**Second Brain** solves this with RAG (Retrieval-Augmented Generation):

1. Your documents are chunked and stored as embeddings in a local vector database
2. When you ask a question, the most relevant chunks are retrieved
3. The chunks are passed as context to a local LLM (via Ollama)
4. The LLM answers based on **your** documents — not hallucinations

Everything runs locally on your machine. Your data never leaves your computer.

---

## Architecture

```
Your Documents (PDF, Markdown)
        │
        ▼
   ingest.py
   (chunk + embed)
        │
        ▼
   ChromaDB (local vector store)
        │
        ▼
User Question → retriever.py → relevant chunks
                                      │
                                      ▼
                               chat.py + Ollama (llama3)
                                      │
                                      ▼
                            Answer based on your docs ✅
```

---

## Features

- **Fully local** — runs entirely on your machine with Ollama
- **PDF support** — automatically processes all PDFs in the `/data` folder
- **Markdown support** — works with `.md` notes and documents
- **Semantic search** — finds relevant content by meaning, not just keywords
- **Duplicate detection** — same document won't be indexed twice
- **Source tracking** — every answer shows which document it came from
- **Interactive chat loop** — ask multiple questions in one session

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- llama3 model pulled: `ollama pull llama3`

Install Python dependencies:

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
chromadb
sentence-transformers
ollama
pypdf
```

---

## Usage

**1. Add your documents**

Place your PDF or Markdown files in the `/data` folder:
```
data/
├── my-notes.md
├── document.pdf
└── study-material.pdf
```

**2. Run the assistant**

```bash
python3 main.py
```

**3. Ask questions**

```
Ask a question: What is Retrieval-Augmented Generation?
Ask a question: How does attention work in Transformers?
Ask a question: exit
```

---

## 📁 Project Structure

```
Second-Brain/
├── main.py           # Entry point
├── config.py         # Configuration (paths, model settings)
├── ingest.py         # Document loading & chunking
├── embeddings.py     # Embedding generation
├── vector_store.py   # ChromaDB operations
├── retriever.py      # Semantic search
├── chat.py           # LLM prompt & response
├── data/             # Your documents (not included in repo)
└── brain.db/         # Local vector database (auto-generated)
```

---

## 🔧 How to Adapt

**Use a different LLM model**

Change the model in `config.py` or `chat.py`:
```python
# chat.py
response = ollama.chat(model="mistral", ...)  # or any Ollama model
```

**Change chunk size**

Adjust in `ingest.py`:
```python
chunks = chunk_text(text, chunk_size=500, overlap=100)
```

**Add more document types**

Extend `ingest.py` with new loaders:
```python
def load_txt(filepath): ...
def load_url(url): ...
```

**Change the embedding model**

Update in `config.py`:
```python
model = SentenceTransformer("all-mpnet-base-v2")  # larger, more accurate
```

---

## How it works (concepts)

| Concept | Role in this project |
|---|---|
| **Embeddings** | Convert text meaning into numbers |
| **ChromaDB** | Store and search embeddings locally |
| **Chunking** | Split documents into searchable pieces |
| **RAG** | Combine retrieval + generation |
| **Ollama** | Run LLMs locally |

---

## 📝 License

MIT — free to use, modify, and share.