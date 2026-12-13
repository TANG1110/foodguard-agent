"""混合检索：BM25 关键词召回 + 向量语义召回 + RRF 融合 + 可选重排。

为什么必须混合（面试可讲）：
    - 纯向量：问「健康证几年体检一次」能召回语义相近的段落，但问「第11.1.2条」这种精确条款号时
      向量模型几乎无能为力，因为条款号没有语义，只有字面。
    - 纯关键词：反过来，精确条款号、专有名词命中很准，但用户口语化提问（「店里没办健康证要紧吗」）
      字面完全不重叠，BM25 直接全军覆没。
    合规场景两种提问都会出现，所以两路各取 Top-K，再用 RRF（Reciprocal Rank Fusion）按排名倒数融合，
    不需要把两路分数归一化（余弦相似度和 BM25 分数量纲不同，直接加权相加是常见错误）。

时效性处理：
    上海本地门店同时受「全国法律」和「上海地方规定」约束，所以 city 过滤用 OR：
    city in [查询城市, 全国]。已废止文件默认过滤掉（status != 已废止）。
"""

from __future__ import annotations

import json
import logging
import re
from threading import RLock
from dataclasses import dataclass
from typing import Any

from rag.config import settings

log = logging.getLogger("retriever")

PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中文免分词 token 化：单字 + 二元组。

    法规文本术语密集（「进货查验记录」「食品经营许可」），二元组能覆盖绝大多数术语边界，
    且不引入分词器依赖，避免 jieba 词典与领域新词不匹配的问题。
    """
    clean = PUNCT_RE.sub(" ", text.lower())
    out: list[str] = []
    for seg in clean.split():
        chars = list(seg)
        out.extend(chars)
        out.extend(seg[i : i + 2] for i in range(len(chars) - 1))
    return out


@dataclass
class RetrievedChunk:
    """一次检索命中的片段，字段足以支撑「证据溯源」。"""

    point_id: str
    text: str
    title: str
    article: str
    chapter: str
    city: str
    doc_type: str
    status: str
    effective_date: str
    source_path: str
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None

    @property
    def citation(self) -> str:
        parts = [self.title]
        if self.article:
            parts.append(self.article)
        return " ".join(parts)

    def to_prompt_block(self, index: int) -> str:
        return (
            f"[证据{index}] {self.citation}｜类型：{self.doc_type}｜时效：{self.status}"
            f"｜生效：{self.effective_date or '未标注'}\n{self.text}"
        )


class HybridRetriever:
    def __init__(self, client: Any | None = None) -> None:
        self._search_lock = RLock()
        self._client = client
        self._embedder = None
        self._bm25 = None
        self._records: list[dict] = []
        self._load_bm25()

    # ------------------------------------------------------------ 懒加载

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(path=str(settings.qdrant_path))
        return self._client

    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(model_name=settings.embedding_model)
        return self._embedder

    def _load_bm25(self) -> None:
        if not settings.bm25_index_path.exists():
            log.warning("BM25 索引不存在（%s），将只走向量检索。请先跑 rag.ingest", settings.bm25_index_path)
            return
        data = json.loads(settings.bm25_index_path.read_text(encoding="utf-8"))
        self._records = data.get("chunks", [])
        if self._records:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(r["text"]) for r in self._records])

    # ------------------------------------------------------------ 各路线检索

    def _bm25_search(self, query: str, k: int, allow_cities: tuple[str, ...], want_status: tuple[str, ...]) -> list[dict]:
        if self._bm25 is None or not self._records:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[dict] = []
        for i in ranked:
            rec = self._records[i]
            if allow_cities and rec.get("city") not in allow_cities:
                continue
            if want_status and rec.get("status") not in want_status:
                continue
            if scores[i] <= 0:
                continue
            out.append({"record": rec, "score": float(scores[i]), "rank": len(out) + 1, "id": str(rec["id"])})
            if len(out) >= k:
                break
        return out

    def _vector_search(self, query: str, k: int, allow_cities: tuple[str, ...], want_status: tuple[str, ...]) -> list[dict]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        must: list[Any] = []
        if allow_cities:
            must.append(FieldCondition(key="city", match=MatchAny(any=list(allow_cities))))
        if want_status:
            if len(want_status) > 1:
                must.append(FieldCondition(key="status", match=MatchAny(any=list(want_status))))
            else:
                must.append(FieldCondition(key="status", match=MatchValue(value=want_status[0])))
        query_filter = Filter(must=must) if must else None

        query_vec = next(iter(self.embedder.query_embed(query))).tolist()
        resp = self.client.query_points(
            collection_name=settings.collection,
            query=query_vec,
            limit=k,
            query_filter=query_filter,
            with_payload=True,
        )
        out: list[dict] = []
        for i, p in enumerate(resp.points, start=1):
            payload = p.payload or {}
            out.append(
                {
                    "id": str(p.id),
                    "score": float(p.score),
                    "rank": i,
                    "record": {
                        "id": str(p.id),
                        "text": payload.get("text", ""),
                        "title": payload.get("title", ""),
                        "article": payload.get("article", ""),
                        "chapter": payload.get("chapter", ""),
                        "city": payload.get("city", ""),
                        "doc_type": payload.get("doc_type", ""),
                        "status": payload.get("status", ""),
                        "effective_date": payload.get("effective_date", ""),
                        "source_path": payload.get("source_path", ""),
                    },
                }
            )
        return out

    # ------------------------------------------------------------ 融合

    def search(
        self,
        query: str,
        *,
        city: str = "上海",
        top_n: int | None = None,
        include_abolished: bool = False,
    ) -> list[RetrievedChunk]:
        """一次混合检索，返回融合排序后的片段。"""
        # Local Qdrant owns a file lock. Serialize lazy initialization and reads per index.
        with self._search_lock:
            top_n = top_n or settings.rerank_top_n
            allow_cities = (city, "全国") if city else ()
            want_status = ("有效", "已废止") if include_abolished else ("有效",)

            vec_hits = self._vector_search(query, settings.top_k_vector, allow_cities, want_status)
            kw_hits = self._bm25_search(query, settings.top_k_bm25, allow_cities, want_status)

            # RRF：对每路的排名取 1/(k+rank) 求和，避免跨量纲相加
            fused: dict[str, dict] = {}
            for hit in vec_hits:
                fused.setdefault(hit["id"], {"record": hit["record"], "rrf": 0.0, "vector_rank": None, "bm25_rank": None})
                fused[hit["id"]]["rrf"] += 1.0 / (settings.rrf_k + hit["rank"])
                fused[hit["id"]]["vector_rank"] = hit["rank"]
            for hit in kw_hits:
                fused.setdefault(hit["id"], {"record": hit["record"], "rrf": 0.0, "vector_rank": None, "bm25_rank": None})
                fused[hit["id"]]["rrf"] += 1.0 / (settings.rrf_k + hit["rank"])
                fused[hit["id"]]["bm25_rank"] = hit["rank"]

            ordered = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)

            results = [
                RetrievedChunk(
                    point_id=item["record"]["id"],
                    text=item["record"]["text"],
                    title=item["record"]["title"],
                    article=item["record"]["article"],
                    chapter=item["record"]["chapter"],
                    city=item["record"]["city"],
                    doc_type=item["record"]["doc_type"],
                    status=item["record"]["status"],
                    effective_date=item["record"].get("effective_date", ""),
                    source_path=item["record"]["source_path"],
                    score=item["rrf"],
                    vector_rank=item["vector_rank"],
                    bm25_rank=item["bm25_rank"],
                )
                for item in ordered
            ]

            if settings.use_rerank and results:
                results = self._rerank(query, results, top_n)
            return results[:top_n]

    def _rerank(self, query: str, results: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        """可选：cross-encoder 精排。默认关闭，开了会额外下载重排模型。"""
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            encoder = TextCrossEncoder(model_name=settings.rerank_model)
            scores = list(encoder.rerank(query, [r.text for r in results]))
            for r, s in zip(results, scores):
                r.score = float(s)
            return sorted(results, key=lambda r: r.score, reverse=True)[: max(top_n, 1)]
        except Exception as e:  # noqa: BLE001
            log.warning("重排失败，退回 RRF 排序：%s", e)
            return results


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="混合检索自测")
    parser.add_argument("query", help="查询语句")
    parser.add_argument("--city", default="上海")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    retriever = HybridRetriever()
    hits = retriever.search(args.query, city=args.city, top_n=args.top)
    print(f"\n查询：{args.query}\n命中 {len(hits)} 条\n" + "=" * 70)
    for i, h in enumerate(hits, start=1):
        print(f"\n[{i}] {h.citation}　score={h.score:.4f}（向量排名={h.vector_rank} BM25排名={h.bm25_rank}）")
        print(h.text[:220].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
