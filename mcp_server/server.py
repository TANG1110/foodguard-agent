"""第 5 步：把"能算的"做成 MCP 工具服务。

为什么要有 MCP 这一层，而不是在 Agent 里直接 import 函数：
1) **同一套规则，两个出口**。命令行 Agent、Claude Desktop、别的 Agent 都能调同一份工具，
   规则只维护一处（shop/rules.py 里的常量），不会出现"Agent 说是 15 天、工具说是 20 天"。
2) **进程隔离**。工具崩了不会把 Agent 一起带走；工具里能放心做 IO（读档案、写报告）。
3) **权限可控**。暴露给外部的是"只读计算 + 生成报告"，没有"提交材料""代报税"这类写操作。
   这就是需求文档里"只读权限"在工程上的落地方式——不是靠承诺，是靠工具清单里没有那个工具。

工具设计原则：**返回结构化结果 + 依据原文**，不返回一句自然语言。
自然语言由 Agent 那边生成，工具只负责"算得对"。否则两处都在写话，迟早口径打架。
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastmcp import FastMCP  # noqa: E402

from shop.rules import (  # noqa: E402
    BASIS_HEALTH,
    BASIS_LICENSE_FIVE_YEARS,
    BASIS_RENEW_WINDOW,
    HIGH_DAYS,
    LEVEL_EXPIRED,
    LEVEL_HIGH,
    LEVEL_MID,
    LEVEL_NO_LIMIT,
    LEVEL_NOTICE,
    LEVEL_OK,
    MID_DAYS,
    NOTICE_WORKDAYS,
    PAUSE_WORKDAYS,
    QUOTE_HEALTH,
    QUOTE_RENEW_WINDOW,
    workdays_until,
)

mcp = FastMCP("FoodGuard 合规工具（上海小微餐饮）")


def _today(today: str) -> date:
    if today:
        return datetime.strptime(today, "%Y-%m-%d").date()
    return date.today()


def _level(days: int) -> str:
    if days <= 0:
        return LEVEL_EXPIRED
    if days <= HIGH_DAYS:
        return LEVEL_HIGH
    if days <= MID_DAYS:
        return LEVEL_MID
    return LEVEL_OK


@mcp.tool
def license_days_left(
    expire_date: str,
    license_type: str = "食品经营许可证",
    today: str = "",
) -> dict:
    """算证照剩余天数、工作日、风险等级，并给出该不该现在办的建议。

    Args:
        expire_date: 到期日，格式 YYYY-MM-DD
        license_type: 证照类型（食品经营许可证 / 健康证明 / 仅销售预包装食品备案）
        today: 基准日，留空表示今天

    Returns:
        结构化结果：days_left / workdays_left / level / action / basis / quote
    """
    base = _today(today)
    exp = datetime.strptime(expire_date, "%Y-%m-%d").date()
    days = (exp - base).days

    if "备案" in license_type:
        return {
            "license_type": license_type,
            "expire_date": expire_date,
            "days_left": None,
            "workdays_left": None,
            "level": LEVEL_NO_LIMIT,
            "action": "仅销售预包装食品备案未设有效期；若新增经营项目（如现制奶茶、热食），须重新取得食品经营许可。",
            "basis": "《食品经营许可和备案管理办法》第四十二条",
            "quote": "只规定备案程序与编号，未设有效期条款。",
            "note": "「未设有效期」是从条文推出的结论，非原文表述。",
        }

    workdays = workdays_until(base, exp)
    level = _level(days)

    if days <= 0:
        action = "证照已过期，应立即停止相关经营活动，并尽快申请办理；过期期间经营属违法。"
    elif "健康" in license_type:
        action = "安排体检并换领新证；未取得健康证明不得从事接触直接入口食品的工作。"
    elif level == LEVEL_HIGH:
        action = "立即提出延续申请，并在受理后按要求暂停经营直至准予延续。"
    elif workdays <= NOTICE_WORKDAYS:
        action = "延续窗口已开（届满前 90 个工作日内可申请），建议本周内提交，别等到最后 15 个工作日。"
    else:
        action = "暂不需要办理；建议临近延续窗口（届满前 90 个工作日）时再启动。"

    if "健康" in license_type:
        basis, quote = BASIS_HEALTH, QUOTE_HEALTH
    elif "许可" in license_type:
        basis, quote = BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW
    else:
        basis, quote = BASIS_LICENSE_FIVE_YEARS, BASIS_RENEW_WINDOW

    return {
        "license_type": license_type,
        "expire_date": expire_date,
        "today": base.isoformat(),
        "days_left": days,
        "workdays_left": workdays,
        "level": level,
        "level_thresholds": {"high_days": HIGH_DAYS, "mid_days": MID_DAYS},
        "threshold_note": "15/60 天是系统预警阈值，不是法规期限。",
        "renew_window_workdays": {"open": NOTICE_WORKDAYS, "late": PAUSE_WORKDAYS},
        "action": action,
        "basis": basis,
        "quote": quote,
        "workday_caveat": "工作日只排除周末，未计入法定节假日，节假日前后会有偏差。",
    }


@mcp.tool
def tax_threshold(monthly_revenue: float, period: str = "month") -> dict:
    """判断小店营业额是否超过增值税起征点。

    Args:
        monthly_revenue: 营业额（元）。period=month 时是月营业额，period=quarter 时是季营业额。
        period: month / quarter

    Returns:
        是否超过起征点、政策依据、是否小规模纳税人
    """
    if period == "quarter":
        limit = 300_000.0
        basis = "财政部 税务总局公告 2026 年第 10 号（季度 30 万元）"
    else:
        limit = 100_000.0
        basis = "财政部 税务总局公告 2026 年第 10 号（月 10 万元）"

    exceeded = monthly_revenue > limit
    return {
        "period": period,
        "revenue": monthly_revenue,
        "limit": limit,
        "exceeded": exceeded,
        "conclusion": (
            f"超过起征点，超出部分需按规定计算缴纳增值税（小规模纳税人可按 3% 减按 1% 征收，"
            f"政策执行期 2026-01-01 至 2027-12-31）。" if exceeded
            else "未超过起征点，按现行阶段性政策可享受免征增值税。"
        ),
        "small_scale_cap": "年应征增值税销售额 500 万元（《增值税法》第九条）",
        "basis": basis + "；《中华人民共和国增值税法》第二十三条（起征点由国务院规定）",
        "note": "具体申报口径以主管税务机关为准；本工具不代办申报。",
    }


@mcp.tool
def ledger_retention(has_shelf_life: bool = True) -> dict:
    """进货查验记录和凭证要保存多久。

    Args:
        has_shelf_life: 所进食品是否有明确保质期

    Returns:
        保存期限 + 依据原文
    """
    return {
        "has_shelf_life": has_shelf_life,
        "retention": "保存至食品保质期满后 6 个月" if has_shelf_life else "保存期限不得少于 2 年",
        "basis": "《食品安全法》第五十条第二款；GB 31654-2021 第 13.5.4 条",
        "quote": "记录和凭证保存期限不得少于产品保质期满后六个月；没有明确保质期的，保存期限不得少于二年。",
    }


@mcp.tool
def store_self_check(store_json: str, today: str = "") -> dict:
    """按门店档案做一次全量自查，生成 Markdown 报告（只读，不改档案）。

    Args:
        store_json: 门店档案 JSON 的文件路径（相对项目根或绝对路径）
        today: 基准日 YYYY-MM-DD，留空表示今天

    Returns:
        风险清单摘要 + 报告路径
    """
    from shop.models import StoreProfile
    from shop.report import save_report
    from shop.rules import assess

    path = Path(store_json)
    if not path.is_absolute():
        path = ROOT / path
    profile = StoreProfile.from_file(path)
    base = _today(today)
    items = assess(profile, base)
    report_path = save_report(profile, items, today=base)

    return {
        "store": profile.name,
        "assessed_at": base.isoformat(),
        "count": len(items),
        "high": [i.name for i in items if i.level in (LEVEL_HIGH, LEVEL_EXPIRED)],
        "mid": [i.name for i in items if i.level == LEVEL_MID],
        "notice": [i.name for i in items if i.level == LEVEL_NOTICE],
        "report_path": str(report_path),
        "note": "报告只做提示与依据摘录，不构成法律意见，也不代替监管认定。",
    }


if __name__ == "__main__":
    # show_banner=False：作为被调用的服务运行时，别把欢迎横幅刷到客户端日志里
    mcp.run(show_banner=False)
