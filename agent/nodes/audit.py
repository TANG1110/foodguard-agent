"""节点：审计（图里的最后一个业务节点，END 之前）。

为什么是节点而不是写在 run() 里：
    和 guard 是同一个教训 —— 写在入口函数里，只保护/记录"从那个入口进来的请求"。
    评测脚本、以后的 Streamlit、MCP 客户端直接调图，全部漏记。
    实际现象：接上评测后跑 33 条，审计日志只多了 0 条——日志还在，只是没写进去。

记什么、不记什么：
- 记：时间、意图、引用条数、校验结论、耗时、问题的 hash（前 12 位 sha256）
- 不记：问题原文、回答原文
  原因：店主的问题里常有员工姓名、手机号、门牌号；一份纯文本日志平铺这些信息，
  等于把"脱敏"这一层的工作白做。
"""

from __future__ import annotations

import time
from typing import Callable

from agent.state import AgentState
from utils.audit_log import log_event
from utils.security import mask_sensitive


def make_audit_node() -> Callable[[AgentState], dict]:
    def audit(state: AgentState) -> dict:
        verify = state.get("verify") or {}
        elapsed_ms = int((time.time() - state.get("t0", time.time())) * 1000)
        event = "blocked" if state.get("blocked") else "qa"

        log_event(
            state.get("question") or "",
            state.get("intent") or "",
            event=event,
            citations=len(state.get("citations") or []),
            verify_ok=verify.get("ok"),
            elapsed_ms=elapsed_ms,
            note=state.get("blocked") or "",
        )
        return {
            "answer": mask_sensitive(state.get("answer") or ""),
            "trace": [f"audit: 已记录（{event}，{elapsed_ms}ms）"],
        }

    return audit
