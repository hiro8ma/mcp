# Memory MCP Server

Long-term memory server with hybrid search (full-text + vector similarity) and temporal decay.

## Features

- **SQLite + FTS5** — Full-text search with trigram tokenizer (Japanese support)
- **ONNX Embeddings** — all-MiniLM-L6-v2 (384-dim vectors, lazy-loaded)
- **Temporal Decay** — Exponential decay with 14-day half-life. Accessed memories extend their lifetime
- **Hybrid Search** — Combines FTS5 text matching + vector cosine similarity + recency scoring

## Tools

| Tool | Description |
|---|---|
| `remember` | Store a memory with optional category and tags |
| `recall` | Search memories by query. Hybrid scoring: text relevance + vector similarity + temporal decay |
| `forget` | Record a request to delete by ID or to bulk delete older than N days. Deletes nothing by itself |
| `memory_stats` | Statistics per category (count, storage) |

## Deleting Memories (Human Confirmation)

`forget` only records a request and returns the same receipt text with a request ID every time.
Deletion runs only when a human confirms the request in a terminal, outside MCP.

```bash
uv run python confirm.py list                  # pending requests and their current targets
uv run python confirm.py confirm <request_id>  # shows the targets, then deletes after you type "yes"
uv run python confirm.py cancel <request_id>
```

What it does:

- Binds each request to the memory IDs that match when `forget` is called, and to a fingerprint of their content
- Expires a request after 30 minutes and executes it at most once
- Refuses to run an expired, already confirmed, cancelled, or changed request (content edited, memory gone, or a bulk target refreshed by `recall`)

What it does not do:

- It does not check who calls the server. stdio has no verified user, so no identity is passed through, and arguments filled in by the model are not treated as identity
- It does not offer confirmation as an MCP tool. An agent that can run shell commands on the same machine can still run `confirm.py`; this only keeps confirmation off the MCP path

## How Search Works

```
Query → FTS5 trigram search (Japanese-aware)
     → ONNX embedding → cosine similarity with stored vectors
     → Temporal decay: score × 0.5^(days_since_access / 14)
     → Rank by combined score
     → Qwen3-Reranker-0.6B rerank (cross-encoder, lazy-loaded)
     → Top-K results returned
```

## Search Characteristics

This server implements **hybrid search**, combining full-text search and vector search to leverage the strengths of both approaches.

### Full-Text Search (FTS5 + Trigram)

| Aspect | Detail |
|---|---|
| **Engine** | SQLite FTS5 with trigram tokenizer |
| **Matching** | Token-level exact matching |
| **Strengths** | Exact keyword match, specific terms, proper nouns, Japanese text support |
| **Weaknesses** | Vocabulary mismatch ("car" won't match "vehicle"), no semantic understanding |
| **Query style** | Short keywords (2-4 terms) |

### Vector Search (ONNX Embeddings)

| Aspect | Detail |
|---|---|
| **Engine** | ONNX Runtime + all-MiniLM-L6-v2 (384-dim) |
| **Matching** | Cosine similarity between embedding vectors |
| **Strengths** | Semantic similarity, handles paraphrasing, cross-lingual matching |
| **Weaknesses** | Higher memory usage, may miss exact terms in favor of related concepts |
| **Query style** | Natural language sentences |

### Reranking (Qwen3-Reranker-0.6B)

| Aspect | Detail |
|---|---|
| **Engine** | Qwen3-Reranker-0.6B (cross-encoder, lazy-loaded via Transformers + PyTorch) |
| **Matching** | Cross-attention between query and each candidate |
| **Strengths** | Fine-grained relevance scoring, captures query-document interaction that bi-encoders miss |
| **Weaknesses** | Slower than bi-encoder (runs per candidate pair), larger model footprint |
| **Graceful degradation** | If model download fails or PyTorch is unavailable, reranking is skipped silently |

Reranking runs after hybrid scoring as a second-stage filter. The `recall()` tool accepts a `rerank` parameter (default `True`) to enable/disable it. Results include a `rerank` score when active.

### Why Hybrid?

Neither approach alone is sufficient:
- Full-text search misses semantically similar content with different wording
- Vector search may rank loosely related content above exact matches

By combining both scores with temporal decay weighting, the hybrid approach provides more robust recall across different query patterns.

## Quick Start

```bash
make setup    # Install dependencies + download ONNX model
make run      # Run server (stdio)
make inspect  # MCP Inspector
make test     # Run smoke test (remember → recall → stats)
uv run --with pytest pytest  # Unit tests (temporary DB, no model download)
```

## Architecture

```
┌──────────────┐     ┌──────────────┐
│ MCP Client   │────▶│ FastMCP      │
│ (Claude etc) │◀────│ memory_server│
└──────────────┘     └──────┬───────┘
                            │
                   ┌────────┴────────┐
                   │   SQLite DB     │
                   │ ┌─────────────┐ │
                   │ │ memories    │ │  (content, category, tags, embedding, timestamps)
                   │ ├─────────────┤ │
                   │ │ memories_fts│ │  (FTS5 virtual table, trigram tokenizer)
                   │ └─────────────┘ │
                   └─────────────────┘
                            │
                   ┌────────┴────────┐
                   │  ONNX Runtime   │
                   │  MiniLM-L6-v2   │  (384-dim embedding, lazy-loaded)
                   └─────────────────┘
```

## Configuration

| Env Var | Default | Description |
|---|---|---|
| `MEMORY_DB_PATH` | `memory.db` | SQLite database path |
| `ONNX_MODEL_DIR` | `onnx_model/` | ONNX model directory |

## Tech Stack

- FastMCP
- SQLite + FTS5 (trigram tokenizer)
- ONNX Runtime + all-MiniLM-L6-v2
- Python 3.10+
