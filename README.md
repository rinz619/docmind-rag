# DocMind: RAG Q&A with Claude

A production-style Retrieval-Augmented Generation (RAG) service. It indexes a set of documents, retrieves the most relevant passages for a question using local embeddings, and streams a **grounded, cited answer** from Claude.

**Live demo:** `<your-demo-url>`  |  **Stack:** Python, FastAPI, Claude API, fastembed (ONNX), NumPy, Docker

## How it works

```
 question ──► embed (bge-small) ──► cosine top-k over vector index ──► prompt with numbered passages
                                                                            │
 browser ◄── Server-Sent Events (sources first, then tokens) ◄── Claude (streaming)
```

1. **Ingest**: documents in `data/docs` are split into overlapping, paragraph-aware chunks and embedded with `BAAI/bge-small-en-v1.5` (CPU, no GPU). Vectors are normalised and stored as a NumPy array plus a JSON chunk map.
2. **Retrieve**: the question is embedded and scored against all chunks by cosine similarity (a single matrix-vector product).
3. **Generate**: the top-k passages are injected into a prompt that tells Claude to answer only from the context, cite passages as `[1]`, `[2]`, and refuse when the answer is not present. Context is treated as data, which mitigates prompt injection from documents.
4. **Stream**: the API sends the sources immediately, then streams tokens over SSE so the UI feels instant.

Other details: per-IP rate limiting to protect API credit, a retrieval-only fallback when no API key is set, health endpoint, unit tests, CI, and an offline retrieval evaluation.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your ANTHROPIC_API_KEY
export $(grep -v '^#' .env | xargs)
python -m app.ingest            # builds ./index
uvicorn app.main:app --reload   # open http://localhost:8000
```

Without `ANTHROPIC_API_KEY` the app still runs in retrieval-only mode and shows the matching passages.

## Use your own documents

Drop `.md` or `.txt` files into `data/docs/`, then run `python -m app.ingest` again.

## Tests and evaluation

```bash
pytest -q                 # unit tests (no model download needed)
python -m eval.run_eval   # hit-rate@4 and MRR on eval/questions.json
```

The eval checks whether the correct source document appears in the top-k results for each labelled question. Add your own questions to `eval/questions.json` and record the numbers here:

| Metric | Result |
|---|---|
| hit-rate@4 | _run it and fill in_ |
| MRR@4 | _run it and fill in_ |

## Deploy the live demo (free)

### Option A: Hugging Face Spaces (recommended)

1. Create a new Space at huggingface.co/new-space, choose **Docker** as the SDK, and make it public.
2. Add this block to the very top of `README.md` **in the Space repo** (Spaces requires it):
   ```
   ---
   title: DocMind RAG
   sdk: docker
   app_port: 7860
   ---
   ```
3. In Space **Settings → Variables and secrets**, add a secret named `ANTHROPIC_API_KEY`. Optionally set `RATE_LIMIT_PER_MIN`.
4. Push this repo to the Space: `git remote add space https://huggingface.co/spaces/<user>/<name> && git push space main`.

### Option B: Render

New **Web Service** from your GitHub repo, runtime **Docker**, add `ANTHROPIC_API_KEY` as an environment variable. Free instances sleep after inactivity, so the first request can be slow.

Set a spending limit on your Anthropic API key, since the demo is public.

## Project layout

```
app/rag.py        chunking, embeddings, vector store, search
app/llm.py        grounded prompt + Claude streaming
app/main.py       FastAPI routes, SSE, rate limiting
app/static/       single-page UI
data/docs/        sample knowledge base
eval/             retrieval evaluation
tests/            unit tests
```

## Roadmap

- Hybrid search (BM25 + dense) with reciprocal rank fusion
- Cross-encoder reranking
- Document upload endpoint and a persistent vector DB (pgvector or Qdrant)
- Answer-quality evaluation with an LLM judge
