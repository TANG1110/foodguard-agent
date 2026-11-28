"""节点 1.5：查询改写。

它只做一件事：把 question(+intent) 变成 queries[] + query_weights[]。
单独成节点而不是塞进 route/retrieve 的理由：
1) 可单测：`rewrite_queries()` 是纯函数，不依赖状态、不依赖库；
2) trace 里能看清"到底改写成了什么、权重多少"——这是排查召回问题的第一现场；
3) 有 Key 之后要换成 LLM 改写（HyDE）时，只改这一个节点，图结构不动。

第 4 步追加：追问时多一路"上一轮问题"的查询（权重 0.6）。
因为"要多久"单独去检索，什么也召回不到；带上"许可证到期换证"才有意义。
"""

from __future__ import annotations

from typing import Callable

from agent.memory import context_query
from agent.rewrite import rewrite_queries
from agent.state import AgentState


def make_rewrite_node() -> Callable[[AgentState], dict]:
    def rewrite(state: AgentState) -> dict:
        question = (state.get("question") or "").strip()
        intent = state.get("intent") or "policy_qa"
        queries, weights = rewrite_queries(question, intent)

        # 追问语境：把上一轮问题当作一路低权重查询补进来
        prev = context_query(state.get("history") or [])
        ctx_used = False
        if prev and prev != question:
            queries.append(prev)
            weights.append(0.6)
            ctx_used = True

        detail = " ｜ ".join(f"{q}（w={w}）" for q, w in zip(queries, weights))
        trace = [f"rewrite: {len(queries)} 路查询 —— {detail}"]
        if ctx_used:
            trace.append("rewrite: 已并入上一轮问题作为上下文（w=0.6）")

        return {
            "queries": queries,
            "query_weights": weights,
            "trace": trace,
        }

    return rewrite


__all__ = ["make_rewrite_node"]
