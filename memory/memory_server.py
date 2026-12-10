"""
長期記憶MCPサーバー — セッション横断で学び・判断・経験を蓄積し検索する。

設計思想:
- 外部依存ゼロ: SQLite 1ファイルで完結
- LLMスキップ: 保存にLLM呼び出しを使わない（ONNX Embeddingのみ）
- 複合検索: ベクトル類似度 + テキスト検索(FTS5) + 時間減衰
"""

import hashlib
import json
import math
import secrets
import sqlite3
import time
from pathlib import Path

import numpy as np
from fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("memory-server")

DB_PATH = Path(__file__).parent / "memory.db"
MODEL_DIR = Path(__file__).parent / "model"
HALF_LIFE_DAYS = 14  # 時間減衰の半減期
FORGET_REQUEST_TTL_SECONDS = 30 * 60
FORGET_RECEIPT = (
    "削除の依頼を記録しました。まだ何も削除していません。"
    "人が30分以内にこのサーバーの外で確定したときだけ削除します。依頼 ID: {request_id}"
)
FORGET_TARGET_COLUMNS = "id, content, category, tags, created_at, accessed_at"

# Embedding
_session = None

# Reranker
_reranker_model = None
_reranker_tokenizer = None


def _get_embedding_session():
    """ONNX Runtimeセッションを遅延初期化。"""
    global _session
    if _session is not None:
        return _session

    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = MODEL_DIR / "model.onnx"
        tokenizer_path = MODEL_DIR / "tokenizer.json"

        if not model_path.exists():
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            # all-MiniLM-L6-v2 — 軽量で高速、384次元
            hf_hub_download(
                repo_id="sentence-transformers/all-MiniLM-L6-v2",
                filename="onnx/model.onnx",
                local_dir=MODEL_DIR,
            )
            hf_hub_download(
                repo_id="sentence-transformers/all-MiniLM-L6-v2",
                filename="tokenizer.json",
                local_dir=MODEL_DIR,
            )

        _session = ort.InferenceSession(str(model_path))
        return _session
    except Exception:
        return None


def _get_reranker():
    """Qwen3-Reranker-0.6B を lazy-load。"""
    global _reranker_model, _reranker_tokenizer
    if _reranker_model is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch  # noqa: F811

        model_name = "Qwen/Qwen3-Reranker-0.6B"
        _reranker_tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        _reranker_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=True
        )
        _reranker_model.eval()
    return _reranker_model, _reranker_tokenizer


def _rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    """検索結果を Qwen3-Reranker-0.6B でリランクする。

    リランカーが利用できない場合はそのまま返す（graceful degradation）。
    """
    if not results:
        return results

    try:
        model, tokenizer = _get_reranker()
    except Exception:
        return results

    import torch

    pairs = [[query, r["content"]] for r in results]

    with torch.no_grad():
        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        scores = model(**inputs).logits.squeeze(-1).tolist()

    if isinstance(scores, float):
        scores = [scores]

    for result, score in zip(results, scores):
        result["rerank_score"] = score

    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


def _embed(text: str) -> list[float] | None:
    """テキストをベクトル化。モデルがなければNoneを返す。"""
    session = _get_embedding_session()
    if session is None:
        return None

    try:
        from tokenizers import Tokenizer

        tokenizer_path = MODEL_DIR / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        encoded = tokenizer.encode(text)

        input_ids = np.array([encoded.ids], dtype=np.int64)
        attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids)

        outputs = session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )

        # Mean pooling
        embeddings = outputs[0]
        mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
        summed = (embeddings * mask_expanded).sum(axis=1)
        counts = mask_expanded.sum(axis=1)
        pooled = summed / counts

        # L2 normalize
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / norm

        return normalized[0].tolist()
    except Exception:
        return None


def _init_db():
    """データベースとテーブルを初期化。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")

    # メインテーブル
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            category TEXT DEFAULT 'general',
            tags TEXT DEFAULT '[]',
            embedding BLOB,
            created_at REAL NOT NULL,
            accessed_at REAL NOT NULL,
            access_count INTEGER DEFAULT 0
        )
    """)

    # FTS5テキスト検索（trigram tokenizer で日本語対応）
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
        USING fts5(content, category, tags, content=memories, content_rowid=id, tokenize='trigram')
    """)

    # FTS同期トリガー
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, category, tags)
            VALUES (new.id, new.content, new.category, new.tags);
        END
    """)

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, category, tags)
            VALUES ('delete', old.id, old.content, old.category, old.tags);
        END
    """)

    # forget の依頼。確定は confirm.py の CLI からだけ行う
    conn.execute("""
        CREATE TABLE IF NOT EXISTS forget_requests (
            id TEXT PRIMARY KEY,
            target_ids TEXT NOT NULL,
            accessed_before REAL,
            fingerprint TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
        )
    """)

    conn.commit()
    return conn


def forget_targets(conn: sqlite3.Connection, target_ids: str) -> list[tuple]:
    """依頼に結び付けた id の記憶を、今の DB から読む。target_ids は id の JSON 配列。"""
    return conn.execute(
        f"""SELECT {FORGET_TARGET_COLUMNS} FROM memories
            WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id""",
        (target_ids,),
    ).fetchall()


def forget_fingerprint(rows: list[tuple]) -> str:
    # accessed_at は recall のたびに変わるので指紋に入れず、一括の依頼だけ確定時に別に照らす
    payload = json.dumps([list(row[:5]) for row in rows], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _temporal_decay(created_at: float, accessed_at: float) -> float:
    """時間減衰スコアを計算。半減期ベースの指数減衰 + アクセスリセット。"""
    now = time.time()
    # 最終アクセスからの経過日数を使う（アクセスされるほど生き残る）
    days_since = (now - accessed_at) / 86400
    decay = math.pow(0.5, days_since / HALF_LIFE_DAYS)
    return decay


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """コサイン類似度。"""
    a_np = np.array(a)
    b_np = np.array(b)
    dot = np.dot(a_np, b_np)
    norm_a = np.linalg.norm(a_np)
    norm_b = np.linalg.norm(b_np)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def remember(content: str, category: str = "general", tags: list[str] | None = None) -> str:
    """Purpose: Save a memory for long-term retention across sessions.
    Use when: The user shares important information, decisions, learnings, or experiences worth remembering later.
    Do not use when: The information is ephemeral, only relevant to the current turn, or already stored.
    Notes: Use category (learning, decision, experience, insight) and tags for better recall. Content is automatically embedded for vector search."""
    conn = _init_db()
    now = time.time()
    tags_json = json.dumps(tags or [], ensure_ascii=False)

    embedding = _embed(content)
    embedding_blob = np.array(embedding).tobytes() if embedding else None

    conn.execute(
        """INSERT INTO memories (content, category, tags, embedding, created_at, accessed_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (content, category, tags_json, embedding_blob, now, now),
    )
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    conn.close()

    return f"記憶を保存しました（全{count}件）"


# 検索のたびに accessed_at と access_count を書き換え、forget(older_than_days) の対象を変えるので読み取り専用にしない。
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def recall(query: str, limit: int = 5, category: str | None = None, rerank: bool = True) -> str:
    """Purpose: Search past memories using hybrid retrieval (FTS5 + vector similarity + temporal decay + reranking).
    Use when: You need to retrieve previously stored knowledge, decisions, or experiences relevant to the current context.
    Do not use when: The user is asking about general knowledge not stored in memory, or when you need real-time external information.
    Notes: Set category to filter by type. Reranking (Qwen3-Reranker) is on by default for better relevance. Accessing a memory refreshes its decay timer."""
    conn = _init_db()
    results = {}

    # 1. FTS5テキスト検索（trigram tokenizer用）
    try:
        # trigramではクエリ全体を引用符で囲んで部分文字列検索
        # さらに個別キーワードでもOR検索（日本語はスペース分割できないのでそのまま）
        fts_query = f'"{query}"'
        rows = conn.execute(
            """SELECT rowid, content, category, tags, rank
               FROM memories_fts
               WHERE memories_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (fts_query, limit * 2),
        ).fetchall()

        # ヒットしなければ、短いキーワード（3文字以上）で再検索
        if not rows and len(query) > 3:
            # 3文字ずつのサブストリングで検索
            sub_queries = []
            for i in range(0, len(query) - 2, 3):
                sub = query[i:i+3]
                sub_queries.append(f'"{sub}"')
            if sub_queries:
                fts_query = " OR ".join(sub_queries)
                rows = conn.execute(
                    """SELECT rowid, content, category, tags, rank
                       FROM memories_fts
                       WHERE memories_fts MATCH ?
                       ORDER BY rank
                       LIMIT ?""",
                    (fts_query, limit * 2),
                ).fetchall()

        for rank_idx, row in enumerate(rows):
            rid = row[0]
            if rid not in results:
                results[rid] = {"content": row[1], "category": row[2], "tags": row[3], "score": 0.0}
            # FTSスコア（順位ベース、正規化）
            results[rid]["score"] += 1.0 / (rank_idx + 1)
    except Exception:
        pass

    # 2. ベクトル検索
    query_embedding = _embed(query)
    if query_embedding:
        rows = conn.execute(
            "SELECT id, content, category, tags, embedding, accessed_at FROM memories WHERE embedding IS NOT NULL"
        ).fetchall()

        scored = []
        for row in rows:
            rid, content, cat, tags, emb_blob, accessed_at = row
            if emb_blob:
                emb = np.frombuffer(emb_blob, dtype=np.float32).tolist()
                sim = _cosine_similarity(query_embedding, emb)
                scored.append((rid, content, cat, tags, sim, accessed_at))

        scored.sort(key=lambda x: x[4], reverse=True)
        for rank_idx, item in enumerate(scored[: limit * 2]):
            rid, content, cat, tags, sim, accessed_at = item
            if rid not in results:
                results[rid] = {"content": content, "category": cat, "tags": tags, "score": 0.0}
            # ベクトルスコア（順位ベース、正規化）
            results[rid]["score"] += 1.0 / (rank_idx + 1)

    # 3. 時間減衰を適用
    for rid in results:
        row = conn.execute(
            "SELECT created_at, accessed_at FROM memories WHERE id = ?", (rid,)
        ).fetchone()
        if row:
            decay = _temporal_decay(row[0], row[1])
            results[rid]["score"] *= decay

            # アクセスカウント更新
            conn.execute(
                "UPDATE memories SET accessed_at = ?, access_count = access_count + 1 WHERE id = ?",
                (time.time(), rid),
            )

    conn.commit()

    # カテゴリフィルタ
    if category:
        results = {k: v for k, v in results.items() if v["category"] == category}

    # スコア順でソート（リランク前の候補取得）
    sorted_results = sorted(results.items(), key=lambda x: x[1]["score"], reverse=True)[:limit]

    # 4. Qwen3-Reranker によるリランク
    if rerank and sorted_results:
        candidates = [{"rid": rid, **data} for rid, data in sorted_results]
        reranked = _rerank(query, candidates, top_k=limit)
        sorted_results = [(c["rid"], c) for c in reranked]

    if not sorted_results:
        conn.close()
        return "関連する記憶が見つかりませんでした"

    output = []
    for rid, data in sorted_results:
        tags = json.loads(data["tags"]) if isinstance(data["tags"], str) else data["tags"]
        tags_str = ", ".join(tags) if tags else ""
        score_parts = [f"score: {data['score']:.3f}"]
        if "rerank_score" in data:
            score_parts.append(f"rerank: {data['rerank_score']:.3f}")
        output.append(
            f"[{data['category']}] {data['content']}"
            + (f" (tags: {tags_str})" if tags_str else "")
            + f" ({', '.join(score_parts)})"
        )

    conn.close()
    return "\n---\n".join(output)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
def forget(memory_id: int | None = None, older_than_days: int | None = None) -> str:
    """Purpose: Record a request to delete memories by ID or by staleness (days since last access). This tool deletes nothing.
    Use when: The user explicitly asks to remove a specific memory, or to clean up old/outdated memories.
    Do not use when: The user has not explicitly requested deletion. Never proactively request deletion.
    Notes: Provide either memory_id or older_than_days. The request is bound to the memories that match at call time and expires in 30 minutes. Deletion runs only if a human confirms the request outside MCP. Report the returned request ID to the user."""
    if memory_id is None and older_than_days is None:
        return "memory_id または older_than_days を指定してください"

    conn = _init_db()
    now = time.time()

    if memory_id is not None:
        accessed_before = None
        rows = conn.execute(
            f"SELECT {FORGET_TARGET_COLUMNS} FROM memories WHERE id = ? ORDER BY id", (memory_id,)
        ).fetchall()
    else:
        accessed_before = now - (older_than_days * 86400)
        rows = conn.execute(
            f"SELECT {FORGET_TARGET_COLUMNS} FROM memories WHERE accessed_at < ? ORDER BY id",
            (accessed_before,),
        ).fetchall()

    request_id = secrets.token_hex(4)
    conn.execute(
        """INSERT INTO forget_requests (id, target_ids, accessed_before, fingerprint, created_at, expires_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            request_id,
            json.dumps([row[0] for row in rows]),
            accessed_before,
            forget_fingerprint(rows),
            now,
            now + FORGET_REQUEST_TTL_SECONDS,
        ),
    )
    conn.commit()
    conn.close()

    return FORGET_RECEIPT.format(request_id=request_id)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def memory_stats() -> str:
    """Purpose: Return summary statistics about stored memories (total count, categories, embedding coverage).
    Use when: The user wants to understand how many memories are stored, their distribution, or the health of the memory system.
    Do not use when: The user wants to search or retrieve specific memories (use recall instead)."""
    conn = _init_db()

    total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    categories = conn.execute(
        "SELECT category, COUNT(*) FROM memories GROUP BY category ORDER BY COUNT(*) DESC"
    ).fetchall()
    with_embedding = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE embedding IS NOT NULL"
    ).fetchone()[0]

    conn.close()

    cat_str = "\n".join(f"  {cat}: {count}件" for cat, count in categories)
    return f"""記憶の統計:
- 総数: {total}件
- ベクトル化済み: {with_embedding}件
- カテゴリ別:
{cat_str}"""


if __name__ == "__main__":
    mcp.run()
