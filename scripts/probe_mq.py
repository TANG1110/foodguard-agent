"""决策实验：改写句长什么样最有效？

三种候选（都在同一份索引上跑，只换 query 形态）：
    A 原句                         「店里没建进货台账，市场监管局会怎么处理？」
    B 原句 + 术语                  「…… 进货查验记录 进货查验记录制度」   ← 我第一版做法
    C 纯术语串                     「进货查验记录 进货查验记录制度 责令改正 警告」 ← 商户口语完全不出现

然后比较两种融合方式，看目标条文（第一百二十六条）能不能进 top5：
    A+B 融合（原句 + 原句式改写）
    A+C 融合（原句 + 纯术语改写）

结论直接决定 rewrite.py 里第二路查询怎么造。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.multi_query import multi_query_search  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402

TARGET = "第一百二十六条"
A = "店里没建进货台账，市场监管局会怎么处理？"
B = "店里没建进货台账，市场监管局会怎么处理？ 进货查验记录 进货查验记录制度"
C = "进货查验记录 进货查验记录制度 责令改正 警告 罚款"
# D：不堆术语，改用「法条式长短语」——刻意模仿第 126 条自己的措辞
D = "未按规定建立并遵守进货查验记录制度 责令改正 给予警告 罚款"
# E：完整"假答案"句（把店主语翻译成法条陈述句）
E = "食品经营者未按规定建立并遵守进货查验记录制度 责令改正 给予警告 罚款"


def rank_of(hits, target: str) -> str:
    for i, h in enumerate(hits, start=1):
        if target in h.article or target in h.text:
            return f"第 {i} 名"
    return "未召回"


def main() -> int:
    r = HybridRetriever()

    print("【单路检索 top6】")
    cases = (("A 原句", A), ("B 原句+术语", B), ("C 纯术语", C), ("D 法条短语", D), ("E 假答案句", E))
    for name, q in cases:
        hits = r.search(q, city="上海", top_n=6)
        print(f"  {name:<12} → 126 条 {rank_of(hits, TARGET)}   ｜ top1: {hits[0].citation if hits else '-'}")

    print("\n【多路融合 top5】")
    for name, qs, ws in (
        ("A+B 等权", [A, B], None),
        ("A+D 等权", [A, D], None),
        ("A+D 加权(0.5/1.0)", [A, D], [0.5, 1.0]),
        ("A+E 加权(0.5/1.0)", [A, E], [0.5, 1.0]),
    ):
        hits = multi_query_search(r, qs, city="上海", per_query_k=6, top_n=5, weights=ws)
        print(f"  {name:<18} → 126 条 {rank_of(hits, TARGET)}")
        for i, h in enumerate(hits, start=1):
            mark = "  <= 目标" if TARGET in h.article or TARGET in h.text else ""
            print(f"      {i}. {h.title[:16]}·{h.article or '-'}{mark}")

    print("\n判读：谁把 126 条顶进 top5，就用谁的改写形态。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
