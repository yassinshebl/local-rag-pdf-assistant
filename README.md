# Local PDF Q&A with RAG

Chat with a PDF using a local LLM. Upload a document, ask questions in plain English, and get answers grounded strictly in the text with page citations and side-by-side excerpt inspection. Everything runs 100% locally on your machine through [Ollama](https://ollama.com), so your documents never leave your computer.

Built by **Yassin Ahmed Shebl Mohamed**, AI Engineering graduate from Galala University.

![PDF Assistant Demo](demo.png)

## Tech Stack
- **Language & Runtime:** Python 3.10+
- **LLM Engine:** [Ollama](https://ollama.com) running `llama3.2` (3B)
- **Embeddings:** `nomic-embed-text` (768 dimensions with task prefixes)
- **Vector Database:** ChromaDB (in-memory per session)
- **PDF Extraction:** PyMuPDF (`fitz`)
- **Orchestration:** LangChain Core (LCEL)
- **Interface:** Chainlit

---

## How It Works

```mermaid
flowchart LR
    A[PDF Upload] --> B[PyMuPDF: Page Extractor]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[nomic-embed-text Task Prefixes]
    D --> E[(ChromaDB In-Memory)]
    Q[User Question] --> R[Top-K Similarity Search]
    E --> R
    R --> P[Anti-Injection Prompt Template]
    P --> L[llama3.2 Local LLM]
    L --> S[Streaming Answer + Side Drawer Citations]
```

1. **Ingest & Validate:** PyMuPDF extracts text page-by-page. Corrupt, encrypted, or scanned documents (no text layer) are detected with clear user-friendly messages.
2. **Chunking:** Pages are split into 800-character chunks with a 120-character overlap. Every chunk preserves its 1-indexed page number and source filename.
3. **Embeddings:** Chunks are embedded using `nomic-embed-text` with official `search_document:` task prefixes.
4. **Isolated Index:** Embeddings live in a unique, per-session Chroma collection that is automatically deleted when the chat ends. Uploaded files are deleted from disk immediately after indexing.
5. **Grounded Generation:** When you ask a question, the top 4 chunks are retrieved using `search_query:` embeddings. The model is instructed to answer strictly from the context, ignore any adversarial instructions in the document (prompt-injection mitigation), and cite pages.

---

## Why `llama3.2` (3B)?

When building this project on a machine with **32 GB RAM and 4 GB VRAM**, I initially tested `llama3.1:8b` (4.9 GB). Because the 8B model exceeded the 4 GB GPU limit, Ollama had to split the model layers (~58% on CPU, ~42% on GPU). This caused an architectural memory bandwidth bottleneck across the PCIe bus, resulting in slow token generation (~1 token/second).

Switching to `llama3.2` (3B, ~2.0 GB) with `num_ctx=2048` allowed the model to fit **100% inside GPU VRAM**. Because factual knowledge is already retrieved and supplied in the prompt during RAG, the 3B model provides high-quality answers while streaming at **30–45 tokens/second**.

---

## Quickstart

### 1. Prerequisites
Install [Ollama](https://ollama.com/) and pull the models:
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 2. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/yassinshebl/local-rag-pdf-assistant.git
cd rag_project

python -m venv .venv
.venv\Scripts\activate        # On Windows
# source .venv/bin/activate   # On Linux/macOS

pip install -r requirements.txt
```

### 3. Run the App
```bash
chainlit run app.py
```
Open **http://localhost:8000** in your browser, upload a PDF, and start asking questions!

---

## Configuration

Settings can be customized in [`config.py`](config.py) or overridden with environment variables:

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `llama3.2` | Local Ollama chat model |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model for semantic search |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama service endpoint |
| `CHUNK_SIZE` | `800` | Text chunk character length |
| `CHUNK_OVERLAP` | `120` | Character overlap between chunks |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per question |
| `NUM_CTX` | `2048` | Context window size (keeps VRAM usage low) |
| `MAX_UPLOAD_MB` | `20` | Maximum PDF file size |
| `MAX_PAGES` | `500` | Maximum page count per document |

---

## Testing

Run the automated test suite with `pytest`:
```bash
pip install -r requirements-dev.txt
pytest -v
```

The suite covers:
- PDF page extraction and 1-indexed numbering
- Skipping blank pages
- Rejection of non-PDF, encrypted, and image-only (scanned) PDFs
- Document chunk metadata propagation
- Real retrieval and page citation verification against Ollama
- Cross-session collection isolation (verifying no data leakage between users)

---

## Limitations & Future Roadmap

- **Scanned PDFs:** Scanned image-only PDFs currently require an OCR pre-processing pipeline (e.g. Tesseract / Surya).
- **Conversational Memory:** Currently handles single-turn Q&A. A multi-turn query reformulation chain could be added for conversational follow-ups.
- **Hybrid Search:** Exact keyword searches (e.g., specific part codes or model numbers) would benefit from combining BM25 keyword search with dense vector embeddings.

---

## License

This project is licensed under the [MIT License](LICENSE) - see the LICENSE file for details.

**Author:** Yassin Ahmed Shebl Mohamed
