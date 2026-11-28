"""节点：结果校验（answer 之后、END 之前）。
位置很关键：它必须**在生成之后**，因为要校验的是模型说的话。
放在生成之前只能校验证据，校验不到"模型自己补没补数字"。

它不改 answer 的主体内容，只在必要时追加一行"系统校验未通过"。
这个取舍的理由：自动改写会让错误消失但原因也消失（下次同类错误还会犯）；
标注则同时保留了"模型确实这么说了"和"这句话有问题"两条信息，可回溯、可回归。
"""

from __future__ import annotations

import logging
from typing import Callable

from agent.state import AgentState
from agent.verify import check_answer, render_notice

log = logging.getLogger("agent.nodes.verify")


def make_verify_node() -> Callable[[AgentState], dict]:
    def verify(state: AgentState) -> dict:
        answer = state.get("answer") or ""
        hits = state.get("hits") or []

        # 没有证据就没有可校验的引用（拒答、证照计算分支都会走到这里，直接放过）
        if not hits or not answer:
            return {"verify": {"ok": True, "skipped": True}, "trace": ["verify: 无证据/无答案，跳过"]}

        result = check_answer(answer, hits)
        result["skipped"] = False

        if not result["ok"]:
            log.warning("校验未通过：%s", {k: v for k, v in result.items() if k in ("bad_refs", "quote_mismatch", "unsupported_numbers")})
            answer = answer + render_notice(result)

        summary = (
            f"verify: 引用 {len(result['cited'])}/{len(hits)} 条，覆盖率 {result['coverage']}，"
            + ("通过" if result["ok"] else "未通过（已标注）")
        )
        return {
            "answer": answer,
            "verify": result,
            "citations": [hits[i - 1].get("citation", "") for i in result["cited"]],
            "trace": [summary],
        }

    return verify
