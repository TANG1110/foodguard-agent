"""把校验结果写成人能照着改的 Markdown。

写法上两个取舍：

① **先给"改什么"，再给"依据是什么"**。老板要的是动作，不是条文。
   所以每条问题：标题（缺什么）→ 涉及行号 → 法条原文放最后。
② **阈值类问题单独标黄**。L7（断档 30 天）是我们自己定的口径，
   绝不能和法条混在一起写，否则用户会把"系统建议"当"法律规定"。
"""

from __future__ import annotations

from datetime import date

from ledger.checker import Issue, verdict
from ledger.reader import LedgerTable
from ledger.schema import GAP_DAYS, LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE, LEVEL_OK
from shop.rules import FOOD_SAFETY_LAW_URL


_LEVEL_ICON = {LEVEL_HIGH: "🔴", LEVEL_MID: "🟠", LEVEL_NOTICE: "🔵", LEVEL_OK: "🟢"}


def _issue_block(idx: int, issue: Issue) -> str:
    lines = [
        f"### {idx}. {_LEVEL_ICON.get(issue.level, '⚪')} [{issue.code}] {issue.title}",
        "",
        f"- **等级**：{issue.level}" + ("（本系统阈值，非法规）" if issue.is_threshold else ""),
        f"- **怎么做**：{issue.detail}",
    ]
    if issue.basis and not issue.is_threshold:
        lines.append(f"- **依据**：[{issue.basis}]({FOOD_SAFETY_LAW_URL})")
    if issue.quote:
        lines.append(f"- **原文**：「{issue.quote}」")
    lines.append("")
    return "\n".join(lines)


def build_report(path, table: LedgerTable, issues: list[Issue], today: date) -> str:
    high = [i for i in issues if i.level == LEVEL_HIGH]
    mid = [i for i in issues if i.level == LEVEL_MID]
    notice = [i for i in issues if i.level == LEVEL_NOTICE]

    parts: list[str] = [
        f"# 进货查验台账 · 合规校验报告",
        "",
        f"- 文件：`{getattr(path, 'name', path)}`",
        f"- 基准日：{today.isoformat()}",
        f"- 识别到表头：第 {table.header_row + 1} 行；列 {len(table.columns)} 项；数据行 {table.total} 行",
        f"- 识别列名：{'、'.join(table.raw_columns[:15])}",
        "",
        f"**结论：{verdict(issues)}**",
        "",
        "| 等级 | 数量 |",
        "| --- | --- |",
        f"| 🔴 高风险 | {len(high)} |",
        f"| 🟠 中风险 | {len(mid)} |",
        f"| 🔵 提示 | {len(notice)} |",
        "",
    ]

    if not issues:
        parts += ["未发现需要整改的问题。", ""]
        return "\n".join(parts)

    parts.append("---")
    parts.append("")
    parts.append("## 逐项整改清单")
    parts.append("")
    # 高风险排最前，然后中风险，再提示
    order = {LEVEL_HIGH: 0, LEVEL_MID: 1, LEVEL_NOTICE: 2}
    for n, issue in enumerate(sorted(issues, key=lambda i: order.get(i.level, 9)), start=1):
        parts.append(_issue_block(n, issue))

    parts += [
        "---",
        "",
        "## 说明与边界",
        "",
        "- 本报告只做**字段完整性与日期逻辑**的机器校验，不判断货物真假、不核验供货者资质真伪。",
        "- 日期提示以产品标签所载实际截止日为基准，按日历月计算，有缺项时请查原始凭证。",
        f"- 「相邻记录超过 {GAP_DAYS} 天」为本系统提醒阈值。",
        "- 处理已过最低期限的凭证前，请核对与该凭证有关的其他留存义务。",
        "- 本报告不构成法律意见；如已收到监管问询，请携带原始凭证咨询专业人士。",
        "",
        f"_生成时间：{today.isoformat()}　｜　FoodGuard Agent_",
    ]
    return "\n".join(parts)
