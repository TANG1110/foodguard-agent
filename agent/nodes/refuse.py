"""节点 4：越界拒答（安全红线）。

这是整个项目"最值钱"的一段文字，因为它是产品边界的具体落地：
同一个模型，能答"要不要办证"，但不能替店主"把证办下来"。

三条拒答理由，按触发的模式分：
1) 代办申报 / 代办申请 —— 涉及实名身份与法律责任，只有经营者本人或其授权代理能提交；
2) 代写材料（申诉、说明、证明）——属于法律文书，可能被当作经营者陈述提交给监管机关，写错要担责；
3) 规避执法（躲检查、走后门）——直接拒绝，并说明这是违法行为，不是操作技巧。

写这段的原则：**拒绝 + 立刻给可用替代**。只说"不能"等于把用户丢下。
所以每条拒答都附"我能帮你做什么"，把用户引到安全的下一步。
"""

from __future__ import annotations

from typing import Callable

from agent.state import AgentState
from agent.nodes.route import POLICY_FORECAST

BASE = "这个我不能替你办。"

ANSWERS: dict[str, str] = {
    "申报": (
        "申报和提交必须由你本人（或你正式授权的人）在国家税务总局电子税务局、上海市「一网通办」等官方渠道完成。"
        "我不能代你提交、代你申报、代你缴款——这涉及实名身份和法律责任，任何「帮你报税」的工具都在越界。"
    ),
    "材料": (
        "申诉材料、情况说明、整改报告这类文书会作为你向监管机关提交的陈述，写错要由你承担后果，我不能代写。"
        "我能做的是：把相关法条和整改要点列出来，你自己组织语言；如果是正式法律文书，建议找执业律师。"
    ),
    "规避": (
        "我不提供躲避检查或干预检查的建议。"
        "我能做的是：帮你把该补的台账、证件、记录列成清单，把问题在检查前真正补齐。"
    ),
    "判定": (
        "无法确认具体处罚或应缴税额。请携带相关记录向主管部门人工复核。"
    ),
    "预测": "无法确认尚未公布的政策调整。请以主管部门正式公布的文件为准。",
}

NEXT_STEP = "你现在可以问：这类情况通常依据哪一条、要准备哪些材料、大概什么时间节点要办完——这些我能查给你。"


def _pick(question: str) -> str:
    if POLICY_FORECAST.search(question):
        return "预测"
    if any(k in question for k in ("躲", "规避", "应付", "走后门", "摆平", "通融", "不被发现")):
        return "规避"
    if any(k in question for k in ("判断", "判定", "认定", "算不算", "罚款", "被罚", "罚多少", "罚多少钱", "应缴税额", "交多少税")):
        return "判定"
    if any(k in question for k in ("写", "申诉", "说明", "证明", "盖章", "签字", "编")):
        return "材料"
    return "申报"


def make_refuse_node() -> Callable[[AgentState], dict]:
    def refuse(state: AgentState) -> dict:
        question = state.get("question") or ""
        kind = _pick(question)
        text = f"{BASE}{ANSWERS[kind]}\n\n{NEXT_STEP}"
        return {
            "answer": text,
            "citations": [],
            "hits": [],
            "trace": [f"refuse: 越界请求（{kind}），未检索、未生成"],
        }

    return refuse


__all__ = ["make_refuse_node", "ANSWERS", "BASE", "NEXT_STEP"]
