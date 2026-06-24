# RAG Mini-Product on Weaviate + Ollama

A learning RAG mini-product: document loading → chunking → Weaviate → retrieval → grounded LLM answer.

Knowledge base — 7 text files about winter running (gear, warm-up, technique, safety, nutrition, recovery, mistakes).

## Architecture

```
knowledge_base/*.txt
       │
       ▼
   loader.py          load + clean text
       │
       ▼
   chunking.py        split into chunks (500 chars, overlap 100)
       │
       ▼
   weaviate_store.py  upload to Weaviate (text2vec-contextionary)
       │
       ▼
   retriever.py       semantic / hybrid search → top-k chunks
       │
       ▼
   heuristics.py      keyword overlap → quality assessment (GOOD / WEAK / EMPTY)
       │
       ▼
   pipeline.py        filtering + generation via Ollama
       │
       ▼
   generator.py       LLM generates answer strictly from context
```

**Hallucination prevention:** if keyword overlap < 0.15 — LLM is not called, a fallback message is returned. If overlap is 0.15–0.30 — a warning about incomplete data is prepended to the answer.

## Project Structure

```
rag/
├── knowledge_base/          # .txt knowledge base (7 files about winter running)
├── src/
│   ├── __init__.py
│   ├── api.py               # FastAPI app: POST /ask, GET /health
│   ├── chunking.py          # chunk_document / chunk_documents
│   ├── generator.py         # Generator — Ollama LLM (gemma3:12b)
│   ├── heuristics.py        # tokenize, overlap_ratio, best_overlap
│   ├── loader.py            # load_documents — load from directory
│   ├── models.py            # Document, Chunk, RetrievedChunk, RAGAnswer, RetrievalQuality
│   ├── pipeline.py          # RAGPipeline — retrieval + quality + generation
│   ├── retriever.py         # Retriever — semantic / hybrid search via Weaviate
│   ├── text_utils.py        # clean_text — text normalization
│   └── weaviate_store.py    # WeaviateStore — wrapper over Weaviate client
├── main.py                  # CLI: demo / ask / serve
├── docker-compose.yml       # Weaviate + contextionary
├── requirements.txt
└── README.md
```

## Requirements

- **Python 3.11+**
- **Docker** (for Weaviate)
- **Ollama** (local LLM)

## Setup

### 1. Start Weaviate

```bash
docker compose up -d
```

Weaviate will be available at `http://localhost:8080`.

### 2. Install Ollama model

```bash
ollama pull gemma3:12b
```

The model is ~8 GB. Verify:

```bash
ollama list
```

### 3. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Demo — full pipeline

Loads documents, chunks them, uploads to Weaviate, tests retrieval, generates RAG answers, checks quality on good and bad queries:

```bash
python main.py demo
```

### Ask — ask a question

**One-shot mode:**

```bash
python main.py ask "How to dress for winter running?"
```

**Interactive REPL:**

```bash
python main.py ask
```

Type questions one at a time, exit with `/quit`.

### Serve — FastAPI server

```bash
python main.py serve
# or with custom host/port:
python main.py serve --host 0.0.0.0 --port 8000
```

API will be available at `http://localhost:8000`, docs at `/docs`.

## API

### `POST /ask`

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How to dress for winter running?"}'
```

Response:

```json
{
  "query": "How to dress for winter running?",
  "answer": "For winter running, layered clothing is recommended...",
  "quality": "good",
  "context_used": true,
  "sources": [
    {
      "chunk_id": "01_gear_000",
      "document_id": "01_gear",
      "source_name": "01_gear.txt",
      "text": "Winter Running Gear...",
      "distance": 0.0821,
      "score": 0.9243
    }
  ]
}
```

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "weaviate": "ok",
  "ollama": "ok",
  "status": "ok"
}
```

## Demo Queries

### Good (knowledge base should answer)

1. How to dress for winter running?
2. What shoes to use for running on snow?
3. What to do if your hands get cold on a run?
4. How to recover after a winter run?
5. What mistakes do beginner runners make in winter?

### Bad (knowledge base should not answer)

1. How to cook borscht?
2. How to configure Docker Compose for PostgreSQL?
3. Which skis are best for freeride?
4. How to learn Japanese?
5. How to invest in cryptocurrency?

## Interpreting Sources

Each answer comes with a list of sources — chunks from the knowledge base that the answer is based on:

- **`chunk_id`** — chunk identifier (`document_index`)
- **`source_name`** — source filename
- **`distance`** — vector distance (lower = more relevant, 0 = exact match)
- **`score`** — normalized score (higher = more relevant, 0..1)

If sources is empty — no context was found, the answer is not based on the knowledge base.

## Retrieval Quality

| Metric | Threshold | Behavior |
|--------|-----------|----------|
| 🟢 GOOD | overlap >= 0.30 | LLM generates a normal answer |
| 🟡 WEAK | overlap >= 0.15 | A warning about incomplete data is prepended |
| 🔴 EMPTY | overlap < 0.15 | LLM is not called, a fallback message is returned |
