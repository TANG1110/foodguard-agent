"""多查询检索（multi-query retrieval）：几条改写句各检索一遍，再融合成一份结果。

为什么不能"把几条 query 拼成一条查一次"：
    拼接会让 BM25 的查询词数翻倍，每个词的权重被稀释，长条款更吃亏；
    而且不同改写句之间会互相"投票打架"，向量也会被拉到一个中间语义。
    分开查、按名次融合（RRF）才是正确做法——每一路的排名独立有效。

为什么用 RRF 而不是相加分数：
    每一路返回的都是 HybridRetriever 已经 RRF 过的分数（量纲已经是 1/(k+rank)），
    可以直接相加；但为了不依赖"那一路用的是哪种检索"，这里统一按"名次"再融合一次，
    保证多查询融合与单查询融合遵循同一套逻辑，行为可预测。
"""

from __future__ import annotations

from typing import Any

from rag.config import settings
from rag.retriever import RetrievedChunk


def multi_query_search(
    retriever: Any,
    queries: list[str],
    *,
    city: str = "上海",
    per_query_k: int | None = None,
    top_n: int | None = None,
    rrf_k: int | None = None,
    weights: list[float] | None = None,
) -> list[RetrievedChunk]:
    """对每条 query 各跑一次混合检索，按 point_id 加权融合名次，返回 top_n。

    为什么需要 weights（加权 RRF）：
        实测（scripts/probe_mq.py）：原句路有 6 条噪声，法条短语路第 4 名才是目标条文。
        等权融合时，原句路的噪声（1/(60+1)≈0.0164）反而压过目标（1/(60+4)≈0.0156），
        目标被挤出 top5。但两路的"精度"本就不同——改写句是照着法条措辞造的，
        更接近答案文本；原句是用户口语，噪声大。**给精度高的那一路更高权重**，
        是最直接的纠偏手段，也是信息检索里处理多查询的标准做法。
    """
    if not queries:
        return []

    k_each = per_query_k or settings.rerank_top_n
    top_n = top_n or settings.rerank_top_n
    rrf_k = rrf_k or settings.rrf_k
    w = weights or [1.0] * len(queries)

    fused: dict[str, dict[str, Any]] = {}

    for q_index, query in enumerate(queries):
        weight = w[q_index] if q_index < len(w) else 1.0
        hits = retriever.search(query, city=city, top_n=k_each)
        for rank, chunk in enumerate(hits, start=1):
            pid = chunk.point_id
            entry = fused.setdefault(pid, {"chunk": chunk, "rrf": 0.0, "sources": []})
            entry["rrf"] += weight * (1.0 / (rrf_k + rank))
            entry["sources"].append(q_index + 1)

    ordered = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)

    results: list[RetrievedChunk] = []
    for item in ordered[:top_n]:
        chunk: RetrievedChunk = item["chunk"]
        # score 换成多路融合分；被几条 query 同时命中，说明它更"稳"，这是好信号
        chunk.score = float(item["rrf"])
        results.append(chunk)
    return results
