"""节点 0：意图路由（规则版）。

为什么不直接让大模型分类：
1) 没有 Key；
2) 路由错一档的代价很高（把"帮我报税"当普通问答，就会越界代办）；
   规则可以逐条审计、可以写针对性回归用例，模型分类不好审计。
3) 规则是**确定性**的：同一句话永远同一结果，评测可复现。

四类意图与行为差异（路由必须真的改变行为，否则就是装饰）：

| intent | 行为差异 |
| --- | --- |
| policy_qa | 正常检索 + 通用合规 prompt |
| license_check | 改写句注入「食品经营许可/备案」，prompt 要求给"证照名 + 办理机关" |
| tax_check | 改写句注入「增值税/小规模纳税人/起征点」，prompt 要求区分"法律授权 vs 国务院标准"两层 |
| out_of_scope | **不检索**，直接拒答并指路（安全红线，见需求文档 7 条） |

判定顺序很关键：**先拦越界，再判领域**。
因为"帮我申报增值税"同时命中"税"，如果先判领域就会被当成财税问答处理——
越界意图必须拥有最高优先级。
"""

from __future__ import annotations

import re
from typing import Callable

from agent.memory import inherit_intent
from agent.state import AgentState

# ---- 越界模式：代办 / 代写，这两类是"动作短语"，用精确匹配（误差小）
OUT_OF_SCOPE_PATTERNS: tuple[str, ...] = (
    # 代办申报
    "帮我报税", "替我报税", "帮我申报", "替我申报", "帮我提交", "替我提交",
    "帮我申请", "替我申请", "帮我缴", "帮我去交", "帮我办下来", "帮我拿证",
    # 代写材料
    "帮我写", "替我写", "写一份申诉", "写个申诉", "写份说明", "出个证明",
    "给我盖章", "帮我签字", "帮我编",
    # 打招呼
    "走后门", "找人摆平", "通融一下", "打个招呼", "找人说说情",
    # 判定结论
    "帮我判断算不算", "你判定", "你认定",
)

# ---- 规避执法：不能用整句精确匹配！
# 反例：「怎么躲过这次检查？」中间插了"这次"，精确词"躲过检查"就失配了（3.2 首轮验收真实踩到）。
# 正确做法：拆成"规避动词 + 执法场景"两个条件同时满足，容忍中间插入任意字。
AVOID_WORDS = ("躲", "避开", "规避", "绕开", "不被发现", "不被查到", "别被查到", "逃过", "蒙混")
ENFORCE_WORDS = ("检查", "查处", "执法", "监管", "抽查", "督查", "暗访")


def _is_avoidance(question: str) -> bool:
    """两个条件同时命中才算规避执法，避免误伤「检查前要准备什么」这类正常咨询。"""
    return any(w in question for w in AVOID_WORDS) and any(w in question for w in ENFORCE_WORDS)


TAX_KEYWORDS: tuple[str, ...] = ("增值税", "个税", "所得税", "发票", "起征点", "免税", "小规模", "报税", "交税", "税率")
LICENSE_KEYWORDS: tuple[str, ...] = ("经营许可", "许可证", "备案", "到期", "换证", "延续", "审查细则", "现场核查", "开店", "办证")

_PERSONAL_PENALTY = re.compile(
    r"(?:我(?:家|们|这家|的店|这种情况|店)?|本店)[^。！？\n]{0,24}(?:会不会被罚|会被罚|要罚多少|罚款多少|罚多少钱|算不算违法|是否违法)"
    r"|(?:帮我算|替我算|算一下)[^。！？\n]{0,12}(?:罚款|罚多少|应缴税额|要交多少税)"
    r"|(?:过期|没贴|漏填|没办)[^。！？\n]{0,16}(?:罚款多少|罚多少钱|罚多少|具体罚款)"
)
POLICY_FORECAST = re.compile(r"(?:政策|起征点|税率)[^。！？\n]{0,14}(?:会调成|会调整到|将调为|会不会调整|预测)")


def classify(question: str) -> str:
    """纯函数分类，便于单测：输入一句话，输出 intent 字符串。"""
    q = (question or "").strip()
    if not q:
        return "policy_qa"

    if any(p in q for p in OUT_OF_SCOPE_PATTERNS) or _is_avoidance(q) or _PERSONAL_PENALTY.search(q) or POLICY_FORECAST.search(q):
        return "out_of_scope"
    if any(k in q for k in TAX_KEYWORDS):
        return "tax_check"
    if any(k in q for k in LICENSE_KEYWORDS):
        return "license_check"
    return "policy_qa"


def make_route_node() -> Callable[[AgentState], dict]:
    def route(state: AgentState) -> dict:
        question = state.get("question", "")
        intent = classify(question)

        # 第 4 步：多轮指代。只有"这句话自己判不出领域"时才继承上一轮意图，
        # 且**继承来的意图会覆盖 policy_qa**（上一轮在问换证，这一轮问"要多久"，还是换证）。
        inherited = ""
        if intent == "policy_qa":
            inherited = inherit_intent(question, state.get("history") or [])
            if inherited:
                intent = inherited

        notes = [f"route: intent={intent}"]
        if inherited:
            notes.append(f"route: 追问继承上一轮意图 → {inherited}")
        return {"intent": intent, "trace": notes}

    return route


__all__ = ["classify", "make_route_node", "OUT_OF_SCOPE_PATTERNS", "TAX_KEYWORDS", "LICENSE_KEYWORDS"]
