"""forget の依頼を人が端末で確定 / 取消する CLI。

MCP の道具にすると、エージェントが自分で確定できてしまうので、このモジュールは道具を登録しない。

    uv run python confirm.py list
    uv run python confirm.py confirm <request_id>
    uv run python confirm.py cancel <request_id>
"""

import argparse
import json
import sys
import time

import memory_server

MESSAGES = {
    "not_found": "依頼が見つかりません",
    "expired": "期限切れのため実行しません",
    "done": "確定済みのため実行しません",
    "cancelled": "取消済みのため実行しません",
    "changed": "依頼の後に対象が変わったため実行しません",
}


def confirm_request(request_id: str, now: float | None = None) -> tuple[str, int]:
    """依頼を1回だけ実行する。戻り値は (結果, 削除した件数)。結果は deleted か MESSAGES のキー。"""
    now = time.time() if now is None else now
    conn = memory_server._init_db()
    try:
        conn.execute("BEGIN IMMEDIATE")
        claimed = conn.execute(
            """UPDATE forget_requests SET status = 'done'
               WHERE id = ? AND status = 'pending' AND expires_at > ?""",
            (request_id, now),
        ).rowcount
        if not claimed:
            row = conn.execute(
                "SELECT status FROM forget_requests WHERE id = ?", (request_id,)
            ).fetchone()
            if row is None:
                return "not_found", 0
            status = row[0]
            if status == "pending":
                conn.execute(
                    "UPDATE forget_requests SET status = 'expired' WHERE id = ?", (request_id,)
                )
                status = "expired"
            conn.commit()
            return status, 0

        target_ids, accessed_before, fingerprint = conn.execute(
            "SELECT target_ids, accessed_before, fingerprint FROM forget_requests WHERE id = ?",
            (request_id,),
        ).fetchone()
        rows = memory_server.forget_targets(conn, target_ids)
        unchanged = memory_server.forget_fingerprint(rows) == fingerprint and (
            accessed_before is None or all(row[5] < accessed_before for row in rows)
        )
        if not unchanged:
            conn.execute("UPDATE forget_requests SET status = 'changed' WHERE id = ?", (request_id,))
            conn.commit()
            return "changed", 0

        deleted = conn.execute(
            "DELETE FROM memories WHERE id IN (SELECT value FROM json_each(?))", (target_ids,)
        ).rowcount
        conn.commit()
        return "deleted", deleted
    finally:
        conn.close()


def cancel_request(request_id: str) -> bool:
    conn = memory_server._init_db()
    try:
        cancelled = conn.execute(
            "UPDATE forget_requests SET status = 'cancelled' WHERE id = ? AND status = 'pending'",
            (request_id,),
        ).rowcount
        conn.commit()
        return cancelled == 1
    finally:
        conn.close()


def describe(request_id: str) -> str | None:
    """依頼と、対象の今の内容を人が読める形にする。"""
    conn = memory_server._init_db()
    try:
        row = conn.execute(
            "SELECT id, target_ids, status, expires_at FROM forget_requests WHERE id = ?",
            (request_id,),
        ).fetchone()
        if row is None:
            return None
        rid, target_ids, status, expires_at = row
        targets = memory_server.forget_targets(conn, target_ids)
    finally:
        conn.close()

    expires = time.strftime("%H:%M:%S", time.localtime(expires_at))
    lines = [f"依頼 {rid}（状態 {status}、期限 {expires}）対象 {len(json.loads(target_ids))}件"]
    lines += [f"  ID:{t[0]} [{t[2]}] {t[1][:80]}" for t in targets]
    return "\n".join(lines)


def pending_ids(now: float | None = None) -> list[str]:
    now = time.time() if now is None else now
    conn = memory_server._init_db()
    try:
        rows = conn.execute(
            """SELECT id FROM forget_requests
               WHERE status = 'pending' AND expires_at > ? ORDER BY created_at""",
            (now,),
        ).fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forget の依頼を確定 / 取消する")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="期限内の未確定の依頼を表示する")
    for name in ("confirm", "cancel"):
        sub.add_parser(name).add_argument("request_id")
    args = parser.parse_args(argv)

    if args.command == "list":
        ids = pending_ids()
        for rid in ids:
            print(describe(rid))
        if not ids:
            print("未確定の依頼はありません")
        return 0

    if args.command == "cancel":
        if cancel_request(args.request_id):
            print(f"依頼 {args.request_id} を取り消しました")
            return 0
        print("未確定の依頼が見つかりません")
        return 1

    summary = describe(args.request_id)
    if summary is None:
        print(MESSAGES["not_found"])
        return 1
    print(summary)
    if input("削除してよければ yes と入力してください: ").strip() != "yes":
        print("確定しませんでした。依頼は残っています")
        return 1

    result, deleted = confirm_request(args.request_id)
    if result == "deleted":
        print(f"{deleted}件の記憶を削除しました")
        return 0
    print(MESSAGES[result])
    return 1


if __name__ == "__main__":
    sys.exit(main())
