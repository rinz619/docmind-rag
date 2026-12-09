# DocMind: Retrieval-Augmented Q&A with Claude or Gemini

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Claude%20%7C%20Gemini-d97757)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
[![CI](https://github.com/rinz619/docmind-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/rinz619/docmind-rag/actions/workflows/ci.yml)

DocMind answers questions about a document collection. It finds the most relevant passages with local embeddings, passes them to an LLM (Claude or Gemini, selectable), and streams back an answer that **cites its sources** and **refuses to guess** when the documents don't contain the answer.

**Live demo: https://docmind-rag-bq7g.onrender.com/**
(Hosted on a free tier, so the first request after a period of inactivity can take about a minute.)

## Features

- **Provider-agnostic.** Works with Google Gemini (free tier available through Google AI Studio) or Anthropic Claude; set one key and it is picked automatically.
- **Grounded answers with citations.** The model is instructed to answer only from the retrieved context and to cite passages as `[1]`, `[2]`.
- **Says "I couldn't find it"** instead of hallucinating when the context doesn't cover the question.
- **Streaming responses.** Sources arrive first, then answer tokens stream over Server-Sent Events.
- **Local embeddings.** Uses `BAAI/bge-small-en-v1.5` through ONNX on CPU, with no GPU and no separate embeddings API.
- **Transparent retrieval.** The UI shows each retrieved passage with its similarity score.
- **Prompt-injection aware.** Retrieved text is wrapped as data, and the system prompt tells the model to ignore instructions found inside it.
- **Safe to expose publicly.** Per-IP rate limiting, input length limits, and a retrieval-only fallback when no API key is configured.
- **Engineering basics.** Unit tests, GitHub Actions CI, a retrieval evaluation script, and a Dockerfile.

## Architecture

```mermaid
flowchart LR
    U[Browser UI] -- question --> API[FastAPI /api/ask]
    API --> E[Embed query<br/>bge-small, ONNX]
    E --> S[(Vector index<br/>NumPy + chunk map)]
    S -- top-k passages --> P[Grounded prompt]
    P --> C[LLM: Gemini or Claude]
    C -- streamed tokens --> API
    API -- SSE: sources, then tokens --> U
```

**Pipeline**

1. **Ingest** (`python -m app.ingest`): documents in `data/docs` are split into overlapping, paragraph-aware chunks, embedded, normalised, and saved as `vectors.npy` plus `chunks.json`.
2. **Retrieve**: the query is embedded and scored against every chunk by cosine similarity (one matrix-vector product), then the top-k chunks are returned.
3. **Generate**: the passages are numbered and placed in the prompt. The model answers using only that context.
4. **Stream**: the API sends the retrieved sources immediately, then streams the answer so the UI responds fast.

## Tech stack

| Layer | Choice |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| LLM | Google Gemini (`google-genai`) or Anthropic Claude (Messages API), both streamed |
| Embeddings | fastembed with `BAAI/bge-small-en-v1.5` (ONNX, CPU) |
| Vector search | NumPy cosine similarity over normalised vectors |
| Frontend | Single static HTML page, no build step |
| Packaging | Docker, GitHub Actions CI |

## Quick start

```bash
git clone https://github.com/rinz619/docmind-rag.git
cd docmind-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

export GEMINI_API_KEY=...            # free key from Google AI Studio (or ANTHROPIC_API_KEY=sk-ant-...)
python -m app.ingest                  # builds the vector index
uvicorn app.main:app --reload         # open http://localhost:8000
```

Without any API key, the app still runs in **retrieval-only mode** and shows the matching passages without a generated answer.

### With Docker

```bash
docker build -t docmind-rag .
docker run -p 7860:7860 -e GEMINI_API_KEY=... docmind-rag
# open http://localhost:7860
```

## Use your own documents

Put `.md` or `.txt` files in `data/docs/` and run `python -m app.ingest` again. The sample knowledge base is a small backend-engineering handbook covering Django performance, FastAPI, and caching with Redis.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | none | Google AI Studio key (free tier available). Preferred when both keys are set. |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Gemini model used for generation. |
| `ANTHROPIC_API_KEY` | none | Claude API key (alternative provider). |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Claude model used for generation. |
| `LLM_PROVIDER` | auto | Force `gemini` or `claude`. A forced provider without a key falls back to retrieval-only mode. |
| `RATE_LIMIT_PER_MIN` | `8` | Maximum requests per IP per minute on `/api/ask`. |
| `GLOBAL_LIMIT_PER_MIN` | `60` | Maximum total requests per minute across all clients (caps API spend). |
| `DOCS_DIR` | `data/docs` | Folder of source documents. |
| `INDEX_DIR` | `index` | Where the vector index is stored. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model name for fastembed. |
| `PORT` | `7860` (Docker) | Port the container listens on. |

## API

### `POST /api/ask`

Request body:

```json
{ "question": "How do I avoid N+1 queries in Django?", "top_k": 4 }
```

`question` is 3 to 500 characters. `top_k` is 1 to 8 (default 4). The response is a `text/event-stream` of JSON events:

| `type` | Payload |
|---|---|
| `sources` | `sources`: list of `{id, source, text, score}` |
| `token` | `text`: next piece of the answer |
| `error` | `message`: generic error if the LLM call fails |
| `done` | end of stream |

```bash
curl -N -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When should I use select_for_update?"}'
```

### `GET /api/health`

Returns the status, number of indexed chunks, and which model is active (or that the app is in retrieval-only mode).

## Tests and evaluation

```bash
pytest -q                 # unit tests; use a fake embedder, no model download
python -m eval.run_eval   # retrieval quality on eval/questions.json
```

The evaluation measures whether the correct source document appears in the top-4 results for each labelled question, reporting **hit-rate@4** and **MRR@4**. To evaluate your own corpus, add questions and their expected source file to `eval/questions.json`.

## Project structure

```
app/
  rag.py          chunking, embeddings, vector store, search
  llm.py          grounded prompt, provider selection, Gemini and Claude streaming
  main.py         FastAPI routes, SSE, rate limiting
  ingest.py       builds the vector index
  static/         single-page UI
data/docs/        sample knowledge base
eval/             retrieval evaluation
tests/            unit tests
Dockerfile        container image (index built at image build time)
.github/          CI workflow
```

## Design decisions

- **Brute-force cosine search with NumPy.** For a corpus of this size, one matrix product is fast, dependency-free, and easy to reason about. A vector database adds operational weight without a benefit here.
- **Local ONNX embeddings.** No second API key, no per-query embedding cost, and low memory use compared with a PyTorch stack.
- **Server-Sent Events over WebSockets.** SSE is plain HTTP, works through proxies, and is enough for one-way token streaming.
- **Index baked into the Docker image.** Cold starts don't re-embed the corpus.

## Limitations

- The index is loaded fully in memory and rebuilt by re-running ingestion. There is no live document upload.
- Rate limiting is in-process, so it resets on restart and isn't shared across multiple instances.
- Retrieval is dense-only, so exact keyword or identifier matches can rank lower than they should.
- There is no authentication, since the demo is intentionally public.

## Roadmap

- Hybrid search (BM25 plus dense) with reciprocal rank fusion
- Cross-encoder reranking
- Document upload and a persistent vector store (pgvector or Qdrant)
- LLM-judged answer quality evaluation

## Deploy

**Render:** create a **Web Service** from this repo, runtime **Docker**, and set `GEMINI_API_KEY` (or `ANTHROPIC_API_KEY`) as an environment variable. A public demo can be used by anyone, so keep the built-in rate limits and, if you use a paid key, set a spending limit.

Note: on Google's free tier, prompts and responses may be used by Google to improve its products, so don't send sensitive data to a demo that uses it.

**Hugging Face Spaces:** create a Space with the **Docker** SDK, add this header to the top of the Space's `README.md`, and push the repo. Hugging Face may require a paid plan for Docker Spaces on free hardware, so check its current terms.

```
---
title: DocMind RAG
sdk: docker
app_port: 7860
---
```

## Author

Built by **Rinshad**, a Python backend developer (Django, DRF, FastAPI) based in Dubai. [GitHub: @rinz619](https://github.com/rinz619)
