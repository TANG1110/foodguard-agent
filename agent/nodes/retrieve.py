"""节点 1：检索（3.2 升级为多路检索）。

3.1 版：一句 query 查一次。
3.2 版：读 rewrite 节点产出的 queries[]，每路各查一次，按名次融合成 top5。

为什么要多路：用户口语"台账"和法条"进货查验记录"字面零重叠（见 docs/05 实验二），
改写句能让同一份索引召回完全不同的片段。多路不是"查更多"，是"换个说法再查"。

为什么每路先多取（per_k=6）再融合到 top5：
    融合是按名次算的，候选太少会让"某一路本来能进前 5 的第 6 名"被截掉；
    候选太多则会把噪声也带进融合。取 6 是 k 的 1.2 倍，经验值。
"""

from __future__ import annotations

import json
import logging
from pathlib import PurePosixPath
from typing import Any, Callable
from urllib.parse import urlsplit

from agent.state import AgentState, Hit
from agent.verify import filter_by_subject
from rag.config import RAW_DOCS_DIR, settings
from rag.multi_query import multi_query_search

log = logging.getLogger("agent.nodes.retrieve")


def _source_urls() -> dict[str, str]:
    try:
        manifest = json.loads((RAW_DOCS_DIR / "sources.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("政策来源清单不可用")
        return {}
    urls = {}
    for record in manifest.get("sources", []):
        url = record.get("url", "")
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if parsed.scheme == "https" and (host == "gov.cn" or host.endswith(".gov.cn")) and parsed.path != "/":
            urls[record["file"]] = url
    return urls


def make_retrieve_node(
    retriever: Any,
    top_n: int | None = None,
    per_query_k: int | None = None,
) -> Callable[[AgentState], dict]:
    k = top_n or settings.rerank_top_n
    k_each = per_query_k or max(settings.top_k_vector, settings.top_k_bm25)
    source_urls = _source_urls()

    def retrieve(state: AgentState) -> dict:
        question = (state.get("question") or "").strip()
        city = state.get("city") or "上海"
        queries = state.get("queries") or ([question] if question else [])
        weights = state.get("query_weights") or None

        if not queries:
            # 没有查询句就返回空证据，让后面的节点自己决定怎么回应，而不是在这里 raise
            return {"hits": [], "trace": ["retrieve: 无查询句，跳过检索"]}

        try:
            chunks = multi_query_search(
                retriever, queries, city=city, per_query_k=k_each, top_n=k, weights=weights
            )
        except Exception as exc:
            log.warning("检索暂不可用（%s）", type(exc).__name__)
            return {"hits": [], "retrieval_unavailable": True, "trace": ["retrieve: 检索暂不可用"]}

        hits: list[Hit] = [
            {
                "citation": c.citation,          # 形如「上海市食品安全条例 第三十二条」
                "text": c.text,
                "title": c.title,
                "article": c.article,
                "doc_type": c.doc_type,
                "status": c.status,
                "effective_date": c.effective_date or "",
                "source_url": source_urls.get(PurePosixPath(c.source_path.replace("\\", "/")).name, ""),
                "score": float(c.score),
            }
            for c in chunks
        ]

        log.info("多路检索：%d 路查询 → %d 条证据", len(queries), len(hits))

        # 第 6 步：主体过滤。治"问餐饮店、引小作坊"——条款内容对，但管的人不对。
        # 放在检索之后、生成之前：让模型从一开始就看不到错主体的证据（预防优于纠错）。
        hits, sub_notes = filter_by_subject(hits, question)

        trace = [f"retrieve: {len(queries)} 路查询 → {len(hits)} 条证据（per_k={k_each}, top={k}）"]
        trace.extend(f"retrieve: {n}" for n in sub_notes)

        return {"hits": hits, "trace": trace}

    return retrieve
