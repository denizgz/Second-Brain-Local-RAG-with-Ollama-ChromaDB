# 🏗️ Architecture & Code Walkthrough

This document explains how Second Brain works under the hood — which functions exist, what they do, and how they interact.

---

## 📐 High-Level Flow

```
┌─────────────────────────────────────────────────────┐
│                     INDEXING                        │
│                                                     │
│  PDF/MD files → load → chunk → embed → ChromaDB    │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                     QUERYING                        │
│                                                     │
│  Question → embed → ChromaDB search → top chunks   │
│       → prompt template → Ollama → Answer          │
└─────────────────────────────────────────────────────┘
```

---

## 📁 File by File

---

### `config.py` — Configuration

Central place for all settings. Loaded by every other module.

```python
model = SentenceTransformer("all-MiniLM-L6-v2")
DB_PATH = "./brain.db"
STORE_PATH = "brain"
META_METRICS = {"hnsw:space": "cosine"}
data_folder = "./data"
```

| Variable | Purpose |
|---|---|
| `model` | The embedding model — loaded once, reused everywhere |
| `DB_PATH` | Path to the ChromaDB database folder |
| `STORE_PATH` | Name of the ChromaDB collection |
| `META_METRICS` | Uses cosine similarity for vector search |
| `data_folder` | Folder where your documents live |

---

### `ingest.py` — Document Processing

Responsible for reading documents, splitting them into chunks, and storing them in ChromaDB.

---

#### `load_pdf(filepath) → str`

Reads a single PDF file and returns all text as one string.

```
Input:  "data/my-notes.pdf"
Output: "Page 1 text Page 2 text Page 3 text..."
```

Uses `pypdf` to extract text page by page, then joins all pages together with `+=`.

---

#### `load_markdown(filepath) → str`

Reads a Markdown or plain text file and returns its content as a string.

```
Input:  "data/notes.md"
Output: "# My Notes\n\nTransformers use Self-Attention..."
```

---

#### `chunk_text(text, chunk_size=300, overlap=50) → list[str]`

Splits a long text into smaller overlapping chunks.

```
Input:  "A very long text with many sentences..."
Output: ["chunk 1...", "chunk 2...", "chunk 3..."]
```

**Why chunking?**
- LLMs have a context window limit — they can't read 50 pages at once
- Smaller chunks = more precise semantic search
- Overlap ensures no sentence is lost at a boundary

**How overlap works:**
```
Chunk 1: [0 ————————— 100]
Chunk 2:        [50 ————————— 145]
Chunk 3:               [95 ————————— 188]
```

Empty chunks are automatically filtered out.

---

#### `ingest_file(collection)`

Orchestrates the full indexing pipeline for all documents in `/data`.

```
For each PDF in /data:
    1. load_pdf()           → extract text
    2. chunk_text()         → split into chunks
    3. create_embeddings()  → convert to vectors
    4. save_collection()    → store in ChromaDB
```

---

### `embeddings.py` — Embedding Generation

#### `create_embeddings(model, chunks) → list[list[float]]`

Converts a list of text chunks into a list of embedding vectors.

```
Input:  ["Transformers use attention", "RAG combines retrieval..."]
Output: [[0.23, -0.87, ...], [0.11, 0.54, ...]]
```

The embedding model (`all-MiniLM-L6-v2`) converts meaning into numbers. Similar texts produce similar vectors — this is what enables semantic search.

The model is loaded once in `config.py` and passed in as a parameter to avoid reloading it on every call.

---

### `vector_store.py` — ChromaDB Operations

#### `create_vector_store(DB_PATH, name, meta_collection) → collection`

Creates or connects to a ChromaDB database and returns a collection.

```
Input:  path="./brain.db", name="brain", metadata={"hnsw:space": "cosine"}
Output: ChromaDB collection object
```

`get_or_create_collection` means: if the collection already exists, connect to it. If not, create it fresh.

---

#### `save_collection(collection, text, embeddings, source)`

Saves chunks, their embeddings, and metadata into ChromaDB.

```
Input:  chunks=["chunk1", "chunk2"], embeddings=[[...], [...]], source="notes.pdf"
Effect: stored in ChromaDB with unique IDs and source metadata
```

**Duplicate prevention:** Each chunk gets a hash ID based on its position and content:
```python
hashlib.md5(f"{i}_{chunk}".lower().encode()).hexdigest()
```
If the same document is ingested twice, ChromaDB simply overwrites the existing entries — no duplicates.

**Source tracking:** Each chunk stores which file it came from:
```python
{"source": "data/my-notes.pdf"}
```

---

### `retriever.py` — Semantic Search

#### `search(question, collection) → list[str]`

Finds the most relevant chunks for a given question.

```
Input:  "What is Self-Attention?"
Output: ["Transformers use Self-Attention to...", "Multi-Head Attention allows..."]
```

**How it works:**
1. Convert the question into an embedding vector
2. Compare it against all stored vectors in ChromaDB using cosine similarity
3. Return the top 2 most similar chunks

The question embedding and document embeddings are compared in the same vector space — so semantic similarity (not just keyword matching) drives the results.

---

### `chat.py` — LLM Interaction

#### `create_chat(collection, user_question) → str`

Takes a question, retrieves relevant context, and returns an answer from the LLM.

```
Input:  "What is RAG?"
Output: "Based on your documents, RAG stands for..."
```

**Steps:**
1. Call `search()` to get relevant chunks
2. Join chunks into a single context string
3. Build a prompt template:
```
Please respond to this question only based on this context.
{context chunks}
{user question}
```
4. Send to Ollama (llama3)
5. Return the response text

**Why a prompt template?**
Without instructions, the LLM might ignore the context and answer from its own training data. The template forces it to use only your documents.

---

### `main.py` — Entry Point

Orchestrates everything in the correct order:

```python
# 1. Connect to ChromaDB
collection = create_vector_store(...)

# 2. Index all documents
ingest_file(collection)

# 3. Start chat loop
while True:
    question = input("Ask a question: ")
    if question == "exit":
        break
    print(create_chat(collection, question))
```

---

## 🔄 Data Flow Summary

```
INDEXING:
PDF → load_pdf() → chunk_text() → create_embeddings() → save_collection()
                                                              │
                                                         ChromaDB ✅

QUERYING:
Question → create_embeddings() → ChromaDB search → top chunks
                                                        │
                                               prompt template
                                                        │
                                                    Ollama LLM
                                                        │
                                                    Answer ✅
```

---

## 🧩 Module Dependencies

```
main.py
├── config.py
├── vector_store.py
│   └── config.py
├── ingest.py
│   ├── config.py
│   ├── embeddings.py
│   └── vector_store.py
├── chat.py
│   └── retriever.py
│       ├── config.py
│       └── embeddings.py
```
