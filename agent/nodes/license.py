"""使用门店档案和确定性规则计算到期提醒。"""

from __future__ import annotations

from datetime import date
from typing import Callable

from agent.state import AgentState
from shop.models import StoreProfile
from shop.rules import LEVEL_EXPIRED, LEVEL_HIGH, LEVEL_MID, LEVEL_REVIEW, RiskItem, assess, shanghai_today


def _line(risk: RiskItem) -> str:
    if risk.days_left is None:
        timing = "当前无可计算日期"
    elif risk.days_left < 0:
        timing = f"已过期 {abs(risk.days_left)} 天"
    else:
        timing = f"距今 {risk.days_left} 天"
    if risk.workdays_left is not None and risk.days_left is not None and risk.days_left >= 0:
        timing += f"，按周一至周五估算 {risk.workdays_left} 个工作日"
    text = f"- 【{risk.level}】{risk.name}：{timing}。{risk.action}"
    if risk.basis and risk.source_urls:
        text += f" 依据：[{risk.basis}]({risk.source_urls[-1]})"
    return text


def render_summary(profile: StoreProfile, risks: list[RiskItem], today: date, report_path: str = "") -> str:
    if not risks:
        return "当前档案没有匹配的证照记录。请在门店自查页补录证照日期后再核对。"
    urgent = [risk for risk in risks if risk.level in (LEVEL_EXPIRED, LEVEL_HIGH)]
    pending = [risk for risk in risks if risk.level == LEVEL_REVIEW]
    mid = [risk for risk in risks if risk.level == LEVEL_MID]
    lines = [
        f"按 {today.isoformat()} 与录入日期计算，共 {len(risks)} 项记录，高风险或已过期 {len(urgent)} 项，需复核 {len(pending)} 项，中风险 {len(mid)} 项。",
        *(_line(risk) for risk in risks[:4]),
        "风险分级用于门店自查。工作日估算未纳入法定节假日和调休，办理期限请向原发证部门核对。",
    ]
    if len(risks) > 4:
        lines.append("其余记录可在门店自查页查看。")
    if report_path:
        lines.append(f"完整报告：{report_path}")
    return "\n\n".join(lines)


def make_license_node() -> Callable[[AgentState], dict]:
    def check(state: AgentState) -> dict:
        raw = state.get("store") or {}
        if not raw:
            return {
                "answer": "目前没有门店档案，无法计算到期时间。请在门店自查页录入证照类型和证载到期日。",
                "trace": ["license_check: 缺少门店档案"],
            }

        try:
            profile = StoreProfile.from_dict(raw)
        except (TypeError, ValueError, AttributeError):
            return {
                "answer": "门店档案格式有误，请核对证照类型、证载日期和门店信息。",
                "trace": ["license_check: 档案格式有误"],
            }
        today = shanghai_today()
        risks = assess(profile, today)
        question = state.get("question") or ""
        categories = {
            category for category, keywords in (
                ("health", ("健康证", "健康证明", "体检")),
                ("filing", ("备案",)),
                ("license", ("许可证", "经营许可")),
            ) if any(word in question for word in keywords)
        }
        if categories:
            risks = [risk for risk in risks if risk.category in categories]
        return {
            "answer": render_summary(profile, risks, today),
            "answer_mode": "calculation",
            "citations": list(dict.fromkeys(risk.basis for risk in risks if risk.basis)),
            "trace": [f"license_check: 核对 {len(risks)} 项记录"],
        }

    return check


__all__ = ["make_license_node", "render_summary"]
