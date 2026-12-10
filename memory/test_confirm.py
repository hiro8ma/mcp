"""forget は依頼を記録するだけで、人が CLI で確定したときだけ1回削除することを確かめる。"""

import asyncio
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager

import pytest
from fastmcp import Client

import confirm
import memory_server

RECEIPT_ID = re.compile(r"依頼 ID: ([0-9a-f]+)$")


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    db = tmp_path / "memory.db"
    monkeypatch.setattr(memory_server, "DB_PATH", db)
    monkeypatch.setattr(memory_server, "_embed", lambda text: None)
    return db


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(memory_server.DB_PATH)) as conn, conn:
        yield conn


def call(name: str, **arguments) -> str:
    async def run() -> str:
        async with Client(memory_server.mcp) as client:
            result = await client.call_tool(name, arguments)
            return result.content[0].text

    return asyncio.run(run())


def remember(content: str) -> int:
    call("remember", content=content)
    with db() as conn:
        return conn.execute("SELECT MAX(id) FROM memories").fetchone()[0]


def request_forget(**arguments) -> str:
    receipt = call("forget", **arguments)
    match = RECEIPT_ID.search(receipt)
    assert match, receipt
    return match.group(1)


def memory_ids() -> list[int]:
    with db() as conn:
        return [r[0] for r in conn.execute("SELECT id FROM memories ORDER BY id")]


def set_accessed_days_ago(memory_id: int, days: float) -> None:
    with db() as conn:
        conn.execute(
            "UPDATE memories SET accessed_at = ? WHERE id = ?",
            (time.time() - days * 86400, memory_id),
        )


def test_forget_records_request_without_deleting() -> None:
    mid = remember("first memory to keep until confirmed")
    rid = request_forget(memory_id=mid)

    assert memory_ids() == [mid]
    assert confirm.pending_ids() == [rid]


def test_forget_returns_same_receipt_for_any_target() -> None:
    mid = remember("some memory")
    receipts = [
        call("forget", memory_id=mid),
        call("forget", memory_id=999),
        call("forget", older_than_days=0),
    ]
    ids = [RECEIPT_ID.search(r).group(1) for r in receipts]

    assert len(set(ids)) == 3
    assert [r.replace(i, "") for r, i in zip(receipts, ids)] == [
        memory_server.FORGET_RECEIPT.format(request_id="")
    ] * 3


def test_confirm_deletes_only_bound_target() -> None:
    keep = remember("memory that stays")
    drop = remember("memory that goes")
    rid = request_forget(memory_id=drop)

    assert confirm.confirm_request(rid) == ("deleted", 1)
    assert memory_ids() == [keep]


def test_bulk_request_deletes_only_memories_stale_at_request_time() -> None:
    stale = remember("stale memory about cats")
    fresh = remember("fresh memory about dogs")
    set_accessed_days_ago(stale, 30)
    rid = request_forget(older_than_days=7)

    assert confirm.confirm_request(rid) == ("deleted", 1)
    assert memory_ids() == [fresh]


def test_expired_request_is_not_executed() -> None:
    mid = remember("memory past the deadline")
    rid = request_forget(memory_id=mid)
    later = time.time() + memory_server.FORGET_REQUEST_TTL_SECONDS + 1

    assert confirm.confirm_request(rid, now=later) == ("expired", 0)
    assert memory_ids() == [mid]


def test_second_confirm_is_not_executed() -> None:
    mid = remember("memory confirmed twice")
    rid = request_forget(memory_id=mid)
    with db() as conn:
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()

    assert confirm.confirm_request(rid) == ("deleted", 1)
    # 同じ id と内容の行を戻し、2回目の確定が対象の照合ではなく1回限りの検査で止まることを見る
    with db() as conn:
        conn.execute(f"INSERT INTO memories VALUES ({','.join('?' * len(row))})", row)

    assert confirm.confirm_request(rid) == ("done", 0)
    assert memory_ids() == [mid]


def test_cancelled_request_is_not_executed() -> None:
    mid = remember("memory whose deletion is cancelled")
    rid = request_forget(memory_id=mid)

    assert confirm.cancel_request(rid) is True
    assert confirm.confirm_request(rid) == ("cancelled", 0)
    assert memory_ids() == [mid]


def test_request_whose_target_changed_is_not_executed() -> None:
    mid = remember("original content")
    rid = request_forget(memory_id=mid)
    with db() as conn:
        conn.execute("UPDATE memories SET content = 'edited content' WHERE id = ?", (mid,))

    assert confirm.confirm_request(rid) == ("changed", 0)
    assert memory_ids() == [mid]


def test_bulk_request_is_not_executed_after_recall_refreshes_a_target() -> None:
    first = remember("stale memory about cats")
    second = remember("stale memory about dogs")
    set_accessed_days_ago(first, 30)
    set_accessed_days_ago(second, 30)
    rid = request_forget(older_than_days=7)

    call("recall", query="about cats", rerank=False)

    assert confirm.confirm_request(rid) == ("changed", 0)
    assert memory_ids() == [first, second]


def test_confirm_path_is_not_an_mcp_tool() -> None:
    async def run():
        async with Client(memory_server.mcp) as client:
            return await client.list_tools()

    tools = {t.name: t for t in asyncio.run(run())}

    assert set(tools) == {"remember", "recall", "forget", "memory_stats"}
    assert set(tools["forget"].inputSchema["properties"]) == {"memory_id", "older_than_days"}


def test_cli_confirms_only_after_typed_yes(monkeypatch, capsys) -> None:
    mid = remember("memory deleted from the terminal")
    rid = request_forget(memory_id=mid)

    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    assert confirm.main(["confirm", rid]) == 1
    assert memory_ids() == [mid]
    assert "memory deleted from the terminal" in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    assert confirm.main(["confirm", rid]) == 0
    assert memory_ids() == []
