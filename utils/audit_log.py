"""第 8 步：审计日志（JSONL 追加写）。

三条设计决定：
1) **只记事实，不记原文**。用户的问题可能是"我员工张小三没健康证"，原文入日志就等于把
   门店的人员信息平铺在一个纯文本文件里。日志里存 **hash + 脱敏摘要**，排查时够用。
2) **JSONL 而不是 SQLite**。一条一行，能直接 grep、能直接 tail，出问题时不用装客户端。
   量级（一家店一年几千条）根本用不到数据库。
3) **追加写、不轮转**。轮转/归档属于运维，MVP 阶段加了只会让"日志怎么没了"变成新问题。
   真要归档，按月份文件天然分开（audit-2026-11.jsonl）。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data" / "audit"


def _hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:12]


def log_event(
    question: str,
    intent: str,
    *,
    event: str = "qa",
    citations: int = 0,
    verify_ok: bool | None = None,
    model: str = "",
    elapsed_ms: int = 0,
    session_id: str = "",
    note: str = "",
) -> Path:
    """写一条审计记录。返回文件路径（方便测试断言"确实写了"）。"""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = AUDIT_DIR / f"audit-{now:%Y-%m}.jsonl"
    record = {
        "ts": now.isoformat(timespec="seconds"),
        "event": event,
        "q_hash": _hash(question),
        "q_len": len(question or ""),
        "intent": intent,
        "citations": citations,
        "verify_ok": verify_ok,
        "model": model,
        "elapsed_ms": elapsed_ms,
        "session": session_id,
        "note": note,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def tail(n: int = 10) -> list[dict]:
    """读最近几条，CLI 里用来确认"日志真的在写"。"""
    files = sorted(AUDIT_DIR.glob("audit-*.jsonl"))
    if not files:
        return []
    lines = files[-1].read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(x) for x in lines[-n:] if x.strip()]
