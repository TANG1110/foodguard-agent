"""实验：把 top_k 调大，能不能把「进货查验记录」相关条文召回来？

背景：问「店里没建进货台账」时，召回的是「小作坊」「贮存运输」条款，
      而真正该引的《食品安全法》第一百二十六条（进货查验记录缺失的罚则）没进 top5。
      有两种候选解法：(a) 调大 top_k，(b) 做查询改写。这个脚本用数据回答 (a) 够不够。

指标：
    hit    —— 目标条文是否出现在召回集合里（命中率）
    rank   —— 目标条文排第几名（越靠后越没用，因为最终只给模型 top5）
    noise  —— top5 里"主体错配/无关"的片段数（用关键词代理判断，不是人工标注）

用法：python -m scripts.probe_topk
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag.retriever as retriever_mod  # noqa: E402
from rag.config import settings  # noqa: E402

QUERY = "店里没建进货台账，市场监管局会怎么处理？"
TARGET = "第一百二十六条"
KS = [6, 12, 20]
TOP_N = 5  # 最终交给模型的证据条数（决定噪声的实际影响）

# 代理噪声词：出现即说明主体/场景不对（普通餐饮店 vs 小作坊/贮存运输/连锁企业）
NOISE_WORDS = ("小作坊", "贮存、运输", "贮存运输", "连锁食品经营企业", "农业", "出口")


def main() -> int:
    retriever = retriever_mod.HybridRetriever()
    print(f"查询：{QUERY}")
    print(f"目标条文：{TARGET}（《食品安全法》第 126 条，进货查验记录缺失的罚则）\n")
    header = f"{'k':>3} | {'命中':^4} | {'排名':^4} | {'top5 噪声':^8} | top5 前三条"
    print(header)
    print("-" * 110)

    for k in KS:
        # 直接替换模块级 settings，模拟"只改 .env 里的 TOP_K"效果，不重建索引
        retriever_mod.settings = replace(settings, top_k_vector=k, top_k_bm25=k)
        hits = retriever.search(QUERY, city="上海", top_n=max(k, TOP_N))

        rank = next((i for i, h in enumerate(hits, start=1) if TARGET in h.article or TARGET in h.text), None)
        hit_mark = "✅" if rank else "❌"
        top5 = hits[:TOP_N]
        noise = sum(1 for h in top5 if any(w in h.text for w in NOISE_WORDS))
        brief = " / ".join(f"{h.title[:8]}·{h.article or '-'}" for h in top5[:3])
        print(f"{k:>3} | {hit_mark:^4} | {str(rank or '-'):^4} | {noise:^8} | {brief}")

    retriever_mod.settings = settings  # 还原，避免影响同进程后续
    print("\n判读：命中但排名 > 5 等于没命中（模型只看 top5）；top5 噪声上升说明是拿噪声换召回。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
