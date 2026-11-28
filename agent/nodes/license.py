"""节点 3：证照到期自查（确定性计算，不检索、不生成）。

为什么单独一条分支：
    「我的证照什么时候到期」这个问题，答案在你自己的档案里，不在法规库里。
    让检索去答，只能答"延续要在届满前 90 至 15 个工作日提出"这种通用规则；
    而店主真正要问的是"**我**还剩多少天、**现在**该干什么"。
    这类问题必须走"档案 + 规则计算"，走检索就是答非所问。

为什么这个分支到 END 而不进 answer 节点：
    answer 节点的职责是"基于证据写回答"，而这里的东西是**算出来的**。
    算出来的数不能让模型再复述一遍——那是给幻觉留入口。
    所以本节点直接把结果写成最终文本，图就直接结束。

副作用说明：本节点会写一份 reports/*.md。
    在节点里写文件不算"纯函数"，但对 ToB 产品来说"生成报告"就是它的产出之一。
    为了以后可测，路径与写盘逻辑都放在 shop/report.py，节点只负责组装。
"""

from __future__ import annotations

from datetime import date
from typing import Callable

from agent.state import AgentState
from shop.models import StoreProfile
from shop.report import save_report
from shop.rules import LEVEL_EXPIRED, LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE, assess

LEVEL_ORDER = {
    LEVEL_EXPIRED: 0,
    LEVEL_HIGH: 1,
    LEVEL_MID: 2,
    LEVEL_NOTICE: 3,
}


def _line(r) -> str:
    days = "无期限" if r.days_left is None else (f"已过期 {abs(r.days_left)} 天" if r.days_left < 0 else f"距今 {r.days_left} 天")
    wd = f"，剩余 {r.workdays_left} 个工作日" if r.workdays_left is not None else ""
    return f"- 【{r.level}】{r.name}：{days}{wd}。{r.action}"


def render_summary(profile: StoreProfile, risks, today: date, report_path: str = "") -> str:
    urgent = [r for r in risks if r.level in (LEVEL_EXPIRED, LEVEL_HIGH)]
    mid = [r for r in risks if r.level == LEVEL_MID]

    head = f"「{profile.name}」共 {len(risks)} 项证照/人员健康记录：高风险 {len(urgent)} 项"
    head += f"、中风险 {len(mid)} 项。" if mid else "。"
    if urgent:
        first = urgent[0]
        head += f"最紧急的是{first.name}，{('已过期 ' + str(abs(first.days_left)) + ' 天') if first.days_left < 0 else ('距今 ' + str(first.days_left) + ' 天')}。"

    lines = [head, ""]
    shown = [r for r in risks if r.level in LEVEL_ORDER][:4]
    if shown:
        for i, r in enumerate(shown, start=1):
            lines.append(_line(r) + f"[依据{i}]")
    else:
        lines.append("- 当前没有高/中风险的到期项。")
    lines.append("")
    next_action = urgent[0].action if urgent else (mid[0].action if mid else "保持每月自查一次。")
    lines.append("下一步：" + next_action)
    if report_path:
        lines.append(f"完整清单与条文原文已写入：{report_path}")
    lines.append("（风险等级中的 15 天/60 天为本系统阈值，不是法规原文；剩余工作日未计法定节假日。）")
    return "\n".join(lines)


def make_license_node() -> Callable[[AgentState], dict]:
    def check(state: AgentState) -> dict:
        raw = state.get("store") or {}
        today = date.today()

        if not raw:
            return {
                "answer": (
                    "我还没有你的门店档案，没法算到期日。\n"
                    "建档需要：门店名称、业态、面积、员工数，以及每张证照的发证日和到期日。\n"
                    "建档后我就能直接告诉你「哪张证还有几天、现在该办什么」，并生成自查报告。"
                ),
                "citations": [],
                "hits": [],
                "trace": ["license_check: 无门店档案，已提示建档"],
            }

        profile = StoreProfile.from_dict(raw)
        risks = assess(profile, today)
        path = save_report(profile, risks, out_dir="reports", today=today)
        text = render_summary(profile, risks, today, str(path))
        citations = [r.basis for r in risks if r.basis]

        return {
            "answer": text,
            "citations": citations,
            "hits": [],
            "trace": [f"license_check: 档案 {len(risks)} 项，高风险 {sum(1 for r in risks if r.level in (LEVEL_EXPIRED, LEVEL_HIGH))} 项，报告 {path}"],
        }

    return check


__all__ = ["make_license_node", "render_summary"]
