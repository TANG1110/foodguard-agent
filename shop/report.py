"""生成门店自查报告（Markdown）。

为什么报告用模板、不用大模型：
1) 报告里的每个数字（剩余天数、工作日数）都必须是**算出来的**，不能让模型"写"；
2) 报告要给店主当清单用，格式必须稳定可复查；
3) 没有 LLM Key 时仍然要能产出交付物——这是产品底线，不是降级方案。

模型在这份报告里只承担一件事（以后接真模型后）：把"建议动作"润色成人话。
数、条文、结论都不能由模型生成。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from shop.models import StoreProfile
from shop.rules import (
    HIGH_DAYS,
    LEVEL_EXPIRED,
    LEVEL_HIGH,
    LEVEL_MID,
    LEVEL_NO_LIMIT,
    LEVEL_NOTICE,
    LEVEL_OK,
    LEVEL_REVIEW,
    MID_DAYS,
    RiskItem,
    WORKDAY_CAVEAT,
    shanghai_today,
)

CATEGORY_LABEL = {
    "license": "经营许可",
    "health": "人员健康",
    "filing": "备案",
    "other": "其他",
}


def _fmt_days(item: RiskItem) -> str:
    if item.days_left is None:
        return "未见固定有效期" if item.level == LEVEL_NO_LIMIT else "待核对"
    if item.days_left < 0:
        return f"已过期 {abs(item.days_left)} 天"
    if item.days_left == 0:
        return "今天到期"
    return f"距今 {item.days_left} 天"


def build_report(profile: StoreProfile, risks: list[RiskItem], today: date | None = None) -> str:
    today = today or shanghai_today()
    high = [r for r in risks if r.level in (LEVEL_EXPIRED, LEVEL_HIGH)]
    mid = [r for r in risks if r.level == LEVEL_MID]
    notice = [r for r in risks if r.level == LEVEL_NOTICE]
    ok = [r for r in risks if r.level in (LEVEL_OK, LEVEL_NO_LIMIT)]
    review = [r for r in risks if r.level == LEVEL_REVIEW]

    lines: list[str] = []
    lines.append(f"# {profile.name} · 合规自查报告")
    lines.append("")
    lines.append(f"- 生成日期：{today.isoformat()}")
    lines.append(f"- 门店：{profile.name}（{profile.city}{profile.district}｜{profile.format}｜{profile.area_sqm:g} ㎡｜{profile.employees} 人）")
    lines.append("- 自查范围：证照与人员健康证明的到期预警")
    lines.append("")

    # ---- 总览
    lines.append("## 一、风险总览")
    lines.append("")
    lines.append(
        f"共核查 {len(risks)} 项。**高风险 {len(high)} 项**、待复核 {len(review)} 项"
        f"、中风险 {len(mid)} 项、提示 {len(notice)} 项、正常或未见固定有效期 {len(ok)} 项。"
    )
    if not risks:
        lines.append("档案暂无可核查的证照，请先补充证载信息。")
    lines.append("")
    if high:
        first = high[0]
        lines.append(f"最紧急的一项：**{first.name}** —— {_fmt_days(first)}。{first.action}")
        lines.append("")

    # ---- 明细
    lines.append("## 二、到期明细")
    lines.append("")
    lines.append("| # | 证照/事项 | 类别 | 到期日 | 剩余 | 剩余工作日 | 风险 | 建议动作 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(risks, start=1):
        wd = "—" if r.workdays_left is None else str(r.workdays_left)
        lines.append(
            f"| {i} | {r.name} | {CATEGORY_LABEL.get(r.category, r.category)} | {r.expire_date or '无'} "
            f"| {_fmt_days(r)} | {wd} | {r.level} | {r.action} |"
        )
    lines.append("")

    # ---- 依据
    lines.append("## 三、法规依据（原文摘录）")
    lines.append("")
    lines.append("> 引文均为语料库原文。若出现「……」，表示该处为原文删节，只保留了与本次预警直接相关的句子。")
    lines.append("")
    seen: set[str] = set()
    for r in risks:
        if not r.quote or r.quote in seen:
            continue
        seen.add(r.quote)
        lines.append(f"**{r.name}**")
        lines.append("")
        lines.append(f"- 依据：{r.basis}")
        lines.append(f"- 原文：「{r.quote}」")
        if r.source_urls:
            sources = "、".join(f"[官方原文 {i}]({url})" for i, url in enumerate(r.source_urls, start=1))
            lines.append(f"- 来源：{sources}")
        lines.append("")

    # ---- 边界
    lines.append("## 四、这份报告的边界（请务必读）")
    lines.append("")
    lines.append(
        f"1. **风险等级里的 {HIGH_DAYS} 天 / {MID_DAYS} 天为系统提醒阈值。** "
        "涉及办理时点时，建议向主管部门核实适用规定。"
    )
    lines.append(f"2. {WORKDAY_CAVEAT}")
    lines.append("3. 本报告只做「到期与风险提示」，**不判定是否违法、不计算罚款金额、不代你申报或提交任何材料**。")
    lines.append("4. 证照信息来自你提供的档案，**系统未与监管系统联网核验**，请以证照原件与「一网通办」记录为准。")
    lines.append("")
    lines.append("## 五、下一步建议")
    lines.append("")
    if high:
        for r in high:
            lines.append(f"- 【立即】{r.name}：{r.action}")
    if mid:
        for r in mid:
            lines.append(f"- 【本月】{r.name}：{r.action}")
    if review:
        for r in review:
            lines.append(f"- 【复核】{r.name}：{r.action}")
    if risks and not high and not mid and not review:
        lines.append("- 当前无高/中风险项，保持每月自查一次。")
    lines.append("")
    lines.append("## 六、数据来源")
    lines.append("")
    lines.append("逐项依据和官方原文链接见第三节。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("FoodGuard Agent 生成 · 仅供合规自查辅助参考，不构成法律意见或财税意见")
    lines.append("")
    return "\n".join(lines)


def save_report(profile: StoreProfile, risks: list[RiskItem], out_dir: str | Path = "reports", today: date | None = None) -> Path:
    today = today or shanghai_today()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    safe_name = profile.name.replace("/", "-").replace("\\", "-").replace(" ", "")
    path = out / f"{today.strftime('%Y%m%d')}-{safe_name}-自查报告.md"
    path.write_text(build_report(profile, risks, today), encoding="utf-8")
    return path
