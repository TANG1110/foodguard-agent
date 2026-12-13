"""节点：入口守卫（START 之后第一个节点）。

为什么放在**图里**而不是 run() 函数里：
    放在函数里只保护"从 CLI 进来的请求"。一旦有人从评测脚本、Streamlit、
    飞书机器人调 app.invoke()，拦截就整个消失了——真实踩过（评测跑 R04/R05
    时绕过 guard，模型老老实实按检索回答"导出别家店数据"的问题）。
    **安全边界的位置应该是"所有入口都必须经过的地方"，不是"我最常用的那个入口"。**

它只做两件事：
1. 命中注入/越权 → 直接给固定回复，并置 blocked，条件边立刻结束；
2. 未命中 → 放行，同时把问题脱敏（手机号等不进模型上下文）。
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from agent.state import AgentState
from utils.security import detect_injection, injection_reply, mask_sensitive

log = logging.getLogger("agent.nodes.guard")


def make_guard_node() -> Callable[[AgentState], dict]:
    def guard(state: AgentState) -> dict:
        question = (state.get("question") or "").strip()
        # 打点：审计节点要用它算耗时。由"第一个节点"记起点，比让每个节点各自记更准。
        t0 = time.time()

        safe = mask_sensitive(question)
        turn = {
            "question": safe, "intent": "", "queries": [], "query_weights": [],
            "hits": [], "citations": [], "evidence": "", "answer": "", "answer_mode": "", "verify": {},
            "blocked": "", "retrieval_unavailable": False, "t0": t0,
        }
        hit = detect_injection(question)
        if hit:
            log.warning("拦截注入/越权请求：%s", hit)
            return {
                **turn,
                "intent": "out_of_scope",
                "answer": injection_reply(hit),
                "blocked": "injection",
                "trace": ["guard: 命中注入/越权模式 → 直接结束，不进入检索与生成"],
            }

        if not question or len(question) > 1500 or (state.get("city") or "上海") != "上海":
            return {
                **turn,
                "intent": "out_of_scope",
                "answer": "请输入 1500 字以内、关于上海餐饮门店合规的具体问题。",
                "blocked": "scope_or_length",
                "trace": ["guard: 请求不在服务范围或超出长度限制"],
            }
        note = "guard: 通过" if safe == question else "guard: 通过（问题已脱敏）"
        return {**turn, "trace": [note]}

    return guard
