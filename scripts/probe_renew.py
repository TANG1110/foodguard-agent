"""诊断：换证题为什么没命中「延续」。

只看一件事：top5 里到底有什么、改写句生效了没有。
不改任何逻辑，先把现场看清楚再动手。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.graph import build_graph  # noqa: E402
from rag.config import settings  # noqa: E402

Q = "许可证快到期了要提前多久换证？"


def main() -> int:
    # 1) 库里有没有讲「延续」的片段
    data = json.loads(settings.bm25_index_path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    hits = [c for c in chunks if "延续" in c.get("text", "")]
    print(f"[库内] 含「延续」的片段：{len(hits)} 条")
    for c in hits[:6]:
        print(f"   - {c.get('title','')[:20]} | {c.get('article','') or '-'} | {c.get('text','')[:60]}")

    # 2) 实跑这一题
    app = build_graph()
    st = app.invoke({"question": Q, "city": "上海", "trace": []})
    print(f"\n[意图] {st.get('intent')}")
    for q, w in zip(st.get("queries") or [], st.get("query_weights") or []):
        print(f"[查询] {q}  w={w}")
    print("\n[top5]")
    for i, h in enumerate(st.get("hits", []), start=1):
        print(f"{i}. {h['title'][:22]}·{h['article'] or '-'}")
        print(f"   {h['text'][:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
