# RAG Quality Studio

RAG Quality Studio is a small full-stack debugging workspace for retrieval-augmented generation systems. It lets you run a query against a bundled sample corpus, compare BM25 and vector retrieval side by side, inspect which chunks supported the answer, and track each run in SQLite.

The project is intentionally local-first:

- no external LLM API key is required
- embeddings are generated with a lightweight local hash-based embedding model
- the corpus is bundled in the repository
- experiment history and request logs are stored on disk

## What the app does

Given a query, the backend:

1. retrieves evidence with BM25
2. retrieves evidence with vector search in Chroma
3. merges both result sets
4. builds an extractive grounded answer from the best matching sentences
5. attributes each answer sentence back to supporting chunks
6. assigns a hallucination-risk heuristic based on sentence support
7. stores the run in SQLite for later comparison

The frontend visualizes that workflow as a debugging dashboard with:

- a query composer and retrieval depth slider
- sentence-level answer highlighting
- hallucination-risk and latency signals
- side-by-side retriever panels
- a recent experiment history stream

## Stack

### Backend

- FastAPI
- LangChain document utilities and text splitters
- Chroma ephemeral vector store
- BM25 via `rank-bm25`
- SQLite for experiment tracking
- JSONL request logging middleware

### Frontend

- Next.js 14
- React 18
- TypeScript
- CSS-based single-page dashboard UI

## Repository layout

```text
.
├── backend
│   ├── app
│   │   ├── config.py              # settings and storage paths
│   │   ├── main.py                # FastAPI app and routes
│   │   ├── models.py              # request/response models
│   │   ├── data/sample_corpus.py  # bundled demo corpus
│   │   └── services
│   │       ├── rag_service.py     # retrieval, answer synthesis, attribution
│   │       └── tracker.py         # SQLite experiment tracking
│   ├── requirements.txt
│   └── tests
├── frontend
│   ├── app
│   │   ├── layout.tsx
│   │   ├── page.tsx
│   │   └── globals.css
│   ├── components/RAGStudio.tsx   # main dashboard
│   ├── lib/types.ts
│   └── package.json
└── README.md
```

## How it works

### Retrieval

The backend prepares a sample corpus from `backend/app/data/sample_corpus.py`, splits it into chunks, and indexes the same chunks in two ways:

- BM25 for lexical retrieval
- Chroma for dense retrieval using a local hash-based embedding model

Each query returns both retriever outputs with per-chunk:

- score
- score label
- preview text
- explanation of why the chunk likely matched

### Answer grounding

The app does not call an external generative model. Instead, it synthesizes an answer from high-scoring sentences found in the merged retrieved chunks. Each answer sentence is then matched back to the most supportive chunk IDs and labeled as either:

- `supported`
- `needs_review`

### Hallucination heuristic

Hallucination risk is estimated from the average support score across answer sentences. Unsupported or weakly supported sentences are surfaced as review flags in the UI.

### Experiment tracking

Every query run is written to SQLite so the dashboard can show a rolling history of recent experiments, including:

- query text
- answer preview
- hallucination score
- total duration
- raw serialized payload

## Local development

### Prerequisites

- Python 3 with `venv`
- Node.js and npm

### 1. Start the backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API will be available at [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 2. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

The UI will be available at [http://127.0.0.1:3000](http://127.0.0.1:3000).

### 3. Run tests

```bash
cd backend
source venv/bin/activate
pytest
```

## Configuration

### Backend environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `FRONTEND_ORIGIN` | `http://127.0.0.1:3000` | Allowed frontend origin for CORS |
| `CHUNK_SIZE` | `520` | Character chunk size used by the text splitter |
| `CHUNK_OVERLAP` | `90` | Chunk overlap for splitting |
| `DEFAULT_TOP_K` | `6` | Default retrieval depth setting |

### Frontend environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL for the FastAPI backend |

## API

### `GET /health`

Simple readiness endpoint.

Example response:

```json
{
  "status": "ok",
  "service": "RAG Debugging Platform"
}
```

### `GET /api/debug/corpus`

Returns corpus-level stats used by the dashboard header.

Example response:

```json
{
  "document_count": 6,
  "chunk_count": 14,
  "retrievers": ["bm25", "vector"]
}
```

Note: `chunk_count` depends on the current chunking settings and may change if `CHUNK_SIZE` or `CHUNK_OVERLAP` changes.

### `GET /api/debug/experiments`

Returns the most recent stored experiment runs.

### `POST /api/debug/query`

Runs the end-to-end retrieval and grounding pipeline.

Request body:

```json
{
  "query": "How should a RAG platform compare BM25 and vector retrieval during debugging?",
  "top_k": 6
}
```

Response includes:

- grounded answer text
- sentence-level attribution
- BM25 and vector chunk lists
- hallucination score and flags
- experiment ID
- request duration

## Storage and generated artifacts

The backend writes runtime artifacts under `backend/app/storage/`:

- `requests.jsonl` for request logs
- `experiments.db` for tracked runs

These are ignored by `.gitignore` and can be deleted to reset local history.

## Notes for contributors

- The sample corpus is intentionally embedded in code so the project works immediately after install.
- Retrieval quality here is heuristic and designed for observability demos, not production ranking quality.
- The vector retriever uses a local embedding approximation, which keeps setup simple but is not a substitute for production embedding models.
- The current dependency set runs in the checked-in Python 3.14 environment, but some upstream packages emit deprecation warnings during startup and tests.
- The repository currently includes local dependency directories like `backend/venv/` and `frontend/node_modules/`; they can be regenerated locally if needed.

## License

This project is released under the [MIT License](./LICENSE). Refer to the setup guide above for quickstart instructions.
