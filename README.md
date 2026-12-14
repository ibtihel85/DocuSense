# DocuSense

![CI](https://github.com/ibtihel85/DocuSense/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Agentic document intelligence for contracts and data-protection documents. Upload PDFs, Word files or scans, then ask questions with cited answers, extract structured data (parties, dates, obligations, amounts), or run a GDPR / EU AI Act checklist against a document.

Everything runs locally: Ollama for the LLM, sentence-transformers for embeddings, ChromaDB and BM25 for retrieval, Tesseract for OCR. No document leaves the machine.

---

## Problem

Legal and compliance teams spend hours reading contracts and data processing agreements (DPAs) to answer recurring questions: *What is the notice period? Who are the parties? Does this DPA cover Art. 28 GDPR?* A generic chatbot is a poor fit:

- answers must be **traceable to the source text** (citations with page numbers),
- documents are often **scanned** and frequently **German**,
- documents are confidential, so sending them to a cloud API is often not an option.

DocuSense addresses these with hybrid retrieval, per-chunk citations, OCR with English + German language packs, and a fully local stack.

---

## Architecture

```
                      ┌──────────────────────────── Ingestion ────────────────────────────┐
 Upload (PDF/DOCX/    │ Text extraction ──► OCR fallback ──► Cleaning ──► Sentence-aware  │
 image/TXT) ─────────►│ (pypdf, python-docx)  (Tesseract       (cleaner.py)   chunking     │
 POST /documents/     │                        eng+deu, 300dpi)              (512 tok, 64  │
 upload               │                                                       overlap)     │
                      │            ┌──────────────► ChromaDB (BGE-small embeddings)        │
                      │            └──────────────► BM25 index (rank-bm25, pickled)        │
                      └───────────────────────────────────────────────────────────────────┘

                      ┌──────────────────────── Query (LangGraph) ────────────────────────┐
 POST /query ────────►│ supervise ──► retrieve ──┬──► qa ─────────┐                        │
                      │ (keywords,    (dense +   ├──► extract ────┼──► finalize ──► JSON   │
                      │  LLM fallback) BM25, RRF,└──► compliance ─┘                        │
                      │               cross-encoder rerank)                                │
                      └───────────────────────────────────────────────────────────────────┘
```

| Component | File | What it does |
|---|---|---|
| Supervisor | `backend/agents/supervisor.py` | Classifies intent: `single_document_qa`, `multi_document_qa`, `structured_extraction`, `compliance_check`. Keyword rules (English and German) first, LLM classification only for ambiguous queries. |
| Retriever | `backend/agents/retriever.py` | Dense (ChromaDB) + sparse (BM25) retrieval fused with weighted Reciprocal Rank Fusion, then optional `ms-marco-MiniLM-L-6-v2` cross-encoder reranking. |
| QA agent | `backend/agents/qa_agent.py` | Answers from the retrieved chunks and returns citations (document, chunk, page, excerpt) and a confidence score. |
| Extraction agent | `backend/agents/extraction.py` | Returns JSON with parties, dates, obligations, monetary values and termination clauses. |
| Compliance agent | `backend/agents/compliance.py` | Checks 5 GDPR rules (Art. 6, 13, 28, 32, 44–49) or 4 EU AI Act rules (Art. 9, 13, 14, 17). A keyword pass decides which rules have evidence; the LLM then assesses only those. Required rules with no evidence are marked non-compliant without an LLM call. |
| Orchestration | `backend/agents/graph.py` | LangGraph `StateGraph` wiring the nodes above. |
| API | `backend/api/` | FastAPI app with Pydantic request/response models, request timing header, global error handler. |
| Frontend | `frontend/app.py` | Streamlit UI: upload, document list, chat, extraction tabs, compliance report. |
| Evaluation | `evaluation/` | Runs a labelled query set through the graph, records expected vs. detected intent, and scores faithfulness, citation correctness and answer relevance. |

### Design decisions

- **Hybrid retrieval.** Contract questions often hinge on exact terms ("Art. 28", "30 days", a party's name) that dense embeddings blur. BM25 catches those; dense retrieval catches paraphrases. RRF combines the two rankings without having to calibrate their score scales.
- **Keyword routing before the LLM.** Most queries contain a clear signal ("extract", "GDPR", "DSGVO", "all contracts"). Routing them by rules saves one LLM call per query on CPU-only hardware; the LLM is the fallback.
- **Rules decide, the LLM assesses.** For compliance, whether a clause is present at all is decided deterministically. The LLM is only asked to judge clauses that are present, which keeps "no evidence" findings reproducible.
- **Local-first.** Ollama, BGE-small and Tesseract run on CPU, so the system works without GPUs or external APIs.

---

## Tech stack

| Area | Technology |
|---|---|
| API | FastAPI, Pydantic v2, pydantic-settings, Uvicorn |
| Orchestration | LangGraph |
| LLM | Ollama (default `llama3.1:8b`) |
| Embeddings | sentence-transformers, `BAAI/bge-small-en-v1.5` |
| Retrieval | ChromaDB, rank-bm25, cross-encoder reranker |
| Document parsing / OCR | pypdf, python-docx, pdf2image, Tesseract (`eng+deu`), OpenCV |
| Frontend | Streamlit, Plotly |
| Logging | structlog (JSON or console) |
| Packaging | Docker, Docker Compose |
| Testing / CI | pytest, ruff, GitHub Actions |

---

## Getting started

### Prerequisites

- Python 3.11
- [Ollama](https://ollama.com) with a model pulled: `ollama pull llama3.1:8b`
- For OCR outside Docker: Tesseract with the `eng` and `deu` language packs, and Poppler (`pdf2image`)

### Option A: Docker Compose

```bash
git clone https://github.com/ibtihel85/DocuSense.git
cd DocuSense
cp .env.example .env          # mounted into the backend container
ollama serve                  # Ollama runs on the host
docker compose up --build
```

- API and interactive docs: http://localhost:8000/docs
- Streamlit UI: http://localhost:8501

The backend reaches Ollama on the host through `host.docker.internal`. Indexes and uploads are persisted in `./data`.

### Option B: Local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

uvicorn backend.api.main:app --port 8000          # terminal 1
streamlit run frontend/app.py                      # terminal 2
```

---

## Configuration

All settings are read from `.env` by `backend/core/config.py` (pydantic-settings). The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1:8b` | LLM endpoint and model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embedding model |
| `TOP_K_DENSE` / `TOP_K_SPARSE` / `TOP_K_FINAL` | 8 / 8 / 5 | Candidates per retriever and final context size |
| `USE_RERANKER` | `true` | Enable cross-encoder reranking |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 64 | Chunking, in estimated tokens |
| `TESSERACT_LANG` | `eng+deu` | OCR languages |
| `ENABLE_COMPLIANCE_AGENT` / `ENABLE_EXTRACTION_AGENT` | `true` | Feature flags |
| `LOG_FORMAT` | `json` | `json` for log aggregation, `console` for development |

See [`.env.example`](.env.example) for the full list.

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/documents/upload` | Upload and index a document (multipart `file`) |
| `GET` | `/api/v1/documents` | List indexed documents |
| `DELETE` | `/api/v1/documents/{doc_id}` | Remove a document from both indexes |
| `POST` | `/api/v1/query` | Ask a question; the response type depends on the detected intent |
| `GET` | `/api/v1/health` | Ollama availability and index sizes |

### Example

```bash
curl -F "file=@data/sample_docs/sample_dpa.txt" http://localhost:8000/api/v1/documents/upload

curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Does this data processing agreement comply with GDPR Article 28?"}'
```

The response always has the shape below; `data` holds a QA answer with citations, an extraction result, or a compliance report:

```text
{
  "type":               "qa" | "extraction" | "compliance",
  "intent":             currently the same value as "type",
  "query":              the original query,
  "processing_time_ms": int,
  "data":               answer + citations | extracted fields | compliance report
}
```

Full schemas: `backend/api/schemas.py`, or `/docs` when the API is running.

---

## Testing and evaluation

### Unit tests

```bash
pip install pytest
pytest tests/ -q
```

The tests cover Reciprocal Rank Fusion, supervisor routing (including German keywords and the LLM fallback), chunking, the compliance rule pass and the faithfulness metric. They mock the LLM and need no Ollama, network or model downloads, so they run in CI on every push.

### End-to-end evaluation

```bash
# with Ollama running and the sample documents uploaded
python -m evaluation.framework --dataset data/test_queries/eval_dataset.json
```

`data/test_queries/eval_dataset.json` contains 10 labelled queries covering all four intents. The harness reports success rate, average faithfulness, citation correctness, answer relevance and response time, records expected vs. detected intent per query, and writes a JSON report to `data/eval_results/`.

No benchmark results are published here yet. The dataset is small and the faithfulness metric is lexical (see Limitations), so the numbers would mostly reflect the chosen Ollama model.

---

## Project structure

```
backend/
  agents/      supervisor, retriever, qa_agent, extraction, compliance, graph (LangGraph)
  api/         FastAPI app, routes (documents, query, health), schemas
  core/        config, embeddings, llm (Ollama client), vectorstore (Chroma), bm25_index
  ocr/         text extraction + Tesseract OCR, text cleaning
  pipeline/    ingestion pipeline, sentence-aware chunker
  utils/       structured logging, helpers
frontend/      Streamlit app
evaluation/    evaluation harness and metrics
data/          sample documents, labelled eval queries
docker/        backend and frontend Dockerfiles
tests/         unit tests
```

---

## Limitations and next steps

- **Not legal advice.** The compliance checklist covers a handful of articles and uses keyword evidence plus LLM judgement. It flags issues for human review; it does not certify compliance.
- **Faithfulness is lexical.** `evaluation/metrics.py` measures word overlap between answer and context. An NLI- or LLM-judge-based metric would be more reliable.
- **Small evaluation set.** 10 queries without reference chunks; context precision and recall cannot be computed yet.
- **No authentication.** CORS also allows all origins. The API needs auth before it is exposed beyond localhost.
- **Single-process indexes.** The BM25 index is a pickle file and the API runs with one worker; a shared store (for example OpenSearch or Postgres full-text search) would be needed to scale out.
- **Request fields not yet wired through.** `/query` accepts `top_k`, but retrieval uses the configured `TOP_K_FINAL`, and the response's `intent` field repeats the response type instead of the supervisor's intent label.
- **Embeddings are English-first.** German documents are OCR'd correctly, but `bge-small-en` is an English model; a multilingual model (for example `multilingual-e5`) would likely retrieve German text better.

---

## License

MIT, see [LICENSE](LICENSE).
