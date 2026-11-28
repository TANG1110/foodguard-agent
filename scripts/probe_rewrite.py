"""实验二：定位层 + 验证「查询改写」是否真能解决问题。

三步：
1) 确认目标条文**确实在库里**（否则不是召回问题，是数据缺失问题）
2) 用原句检索 → 看第 126 条在不在
3) 用"法规术语版"的改写句检索 → 看第 126 条是否被召回到前排

这一步不接大模型：改写用规则词表手写，目的是证明"改查询"这条路本身有效，
再决定 3.2 的 rewrite 节点是"用规则"还是"用模型"。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import settings  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402

ORIGINAL = "店里没建进货台账，市场监管局会怎么处理？"
REWRITTEN = "食品经营者未按规定建立并遵守进货查验记录制度 责令改正 给予警告 罚款"
TARGET = "第一百二十六条"


def main() -> int:
    # ---------- 1. 目标条文在库里吗？
    data = json.loads(settings.bm25_index_path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    in_store = [c for c in chunks if TARGET in c.get("text", "") or TARGET in str(c.get("article", ""))]
    print(f"[1] 库内共 {len(chunks)} 个片段，含「{TARGET}」的片段：{len(in_store)} 个")
    for c in in_store[:3]:
        print(f"    - {c.get('title', '')} | {c.get('article', '')} | {c.get('text', '')[:70]}...")

    retriever = HybridRetriever()

    # ---------- 2. 原句
    hits = retriever.search(ORIGINAL, city="上海", top_n=6)
    rank = next((i for i, h in enumerate(hits, 1) if TARGET in h.article or TARGET in h.text), None)
    print(f"\n[2] 原句检索 top6 → 第 126 条排名：{rank or '未召回'}")
    for i, h in enumerate(hits[:5], 1):
        print(f"    {i}. {h.title[:14]}·{h.article or '-'}")

    # ---------- 3. 改写句
    hits2 = retriever.search(REWRITTEN, city="上海", top_n=6)
    rank2 = next((i for i, h in enumerate(hits2, 1) if TARGET in h.article or TARGET in h.text), None)
    print(f"\n[3] 改写句检索 top6 → 第 126 条排名：{rank2 or '未召回'}")
    for i, h in enumerate(hits2[:5], 1):
        mark = "  <= 目标" if (TARGET in h.article or TARGET in h.text) else ""
        print(f"    {i}. {h.title[:14]}·{h.article or '-'}{mark}")

    print("\n判读：若 [3] 明显优于 [2]，说明问题在「查询表达」而非「召回数量」，rewrite 节点值得做。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
