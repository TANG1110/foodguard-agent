"""只有逐条核验通过的政策摘录才会交付，其他情况转人工复核。"""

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

        result = check_answer(answer, hits)
        result["skipped"] = False
        if state.get("answer_mode") == "invalid_selection":
            result["status"] = "fail"
            result["ok"] = False
            result["invalid_selection"] = True

        if not result["ok"]:
            log.warning("校验未通过（%s）", result["status"])
            if state.get("answer_mode") != "no_evidence":
                answer = render_notice(result)

        summary = (
            f"verify: 引用 {len(result['cited'])}/{len(hits)} 条，覆盖率 {result['coverage']}，"
            + ("通过" if result["ok"] else "未通过（转人工复核）")
        )
        return {
            "answer": answer,
            "verify": result,
            "citations": [hits[i - 1].get("citation", "") for i in result["cited"]] if result["ok"] else [],
            "trace": [summary],
        }

    return verify
