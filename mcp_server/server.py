"""FoodGuard 只读 MCP 工具，复用门店与财税规则。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastmcp import FastMCP  # noqa: E402

from ledger.schema import BASIS_LEDGER_KEEP, QUOTE_LEDGER_KEEP  # noqa: E402
from shop.models import LicenseItem, StoreProfile  # noqa: E402
from shop.report import build_report  # noqa: E402
from shop.rules import (  # noqa: E402
    FOOD_SAFETY_LAW_URL,
    HIGH_DAYS,
    LEVEL_EXPIRED,
    LEVEL_HIGH,
    LEVEL_MID,
    LEVEL_NOTICE,
    LEVEL_REVIEW,
    MID_DAYS,
    NOTICE_WORKDAYS,
    PAUSE_WORKDAYS,
    WORKDAY_CAVEAT,
    assess,
    assess_license,
    shanghai_today,
)
from shop.tax import screen_vat_threshold  # noqa: E402

mcp = FastMCP("FoodGuard 合规工具（上海小微餐饮）")
STORE_DIRECTORY = ROOT / "data" / "stores"
MAX_PROFILE_BYTES = 256 * 1024


def _today(today: str) -> date:
    return date.fromisoformat(today) if today else shanghai_today()


@mcp.tool
def license_days_left(
    expire_date: str = "",
    license_type: str = "食品经营许可证",
    today: str = "",
) -> dict:
    """根据证载到期日提供风险提示。缺失日期时建议人工复核。

    Args:
        expire_date: 证载到期日 YYYY-MM-DD
        license_type: 食品经营许可证、健康证明或仅销售预包装食品备案
        today: 基准日 YYYY-MM-DD，留空时使用上海当前日期
    """
    base = _today(today)
    risk = assess_license(LicenseItem(license_type, expire_date), base)
    result = {
        "license_type": license_type,
        "expire_date": risk.expire_date,
        "today": base.isoformat(),
        "days_left": risk.days_left,
        "workdays_left": risk.workdays_left,
        "level": risk.level,
        "level_thresholds": {"high_days": HIGH_DAYS, "mid_days": MID_DAYS},
        "threshold_note": "15/60 个自然天为内部预警阈值。",
        "action": risk.action,
        "basis": risk.basis,
        "quote": risk.quote,
        "source_urls": list(risk.source_urls),
    }
    if risk.category == "license":
        result["renew_window_workdays"] = {"open": NOTICE_WORKDAYS, "late": PAUSE_WORKDAYS}
        result["workday_caveat"] = WORKDAY_CAVEAT
    return result


@mcp.tool
def tax_threshold(
    monthly_revenue: float,
    period: str = "month",
    today: str = "",
    taxpayer_status: str = "unknown",
) -> dict:
    """对指定期间的小规模纳税人应税销售额做起征点筛查。

    Args:
        monthly_revenue: 不含税的当期应税销售额（元），按实际计税期间填写
        period: month（月）或 quarter（季）
        today: 适用政策基准日 YYYY-MM-DD，留空时使用上海当前日期
        taxpayer_status: small_scale（小规模）、general（一般）或 unknown（未确认）
    """
    return screen_vat_threshold(monthly_revenue, period, _today(today), taxpayer_status)


@mcp.tool
def ledger_retention(has_shelf_life: bool = True) -> dict:
    """查阅进货查验记录和凭证的最低保存期限规则。"""
    return {
        "has_shelf_life": has_shelf_life,
        "retention": "保存至食品保质期满后 6 个月" if has_shelf_life else "保存期限不得少于 2 年",
        "basis": BASIS_LEDGER_KEEP,
        "quote": QUOTE_LEDGER_KEEP,
        "source_urls": [FOOD_SAFETY_LAW_URL],
        "note": "保存期限以产品实际保质期为准。台账缺失保质期信息时请补核产品标签。",
    }


def _store_profile(store_json: str) -> StoreProfile:
    store_root = STORE_DIRECTORY.resolve()
    requested = Path(store_json)
    if requested.is_absolute() or ".." in requested.parts:
        raise ValueError("只能读取 data/stores 下的本地门店档案。")
    parent = store_root if len(requested.parts) == 1 else ROOT
    path = (parent / requested).resolve()
    if path.parent != store_root or path.suffix.lower() != ".json":
        raise ValueError("只能读取 data/stores 下的本地门店档案。")
    if not path.is_file() or path.stat().st_size > MAX_PROFILE_BYTES:
        raise ValueError("未找到可读取的门店档案，或文件超过大小限制。")
    return StoreProfile.from_file(path)


@mcp.tool
def store_self_check(store_json: str, today: str = "") -> dict:
    """按门店档案检查证照日期，返回风险摘要与 Markdown 报告全文。

    Args:
        store_json: data/stores 下的门店档案 JSON 文件名或相对项目根的路径
        today: 基准日 YYYY-MM-DD，留空时使用上海当前日期
    """
    profile = _store_profile(store_json)
    base = _today(today)
    items = assess(profile, base)
    return {
        "store": profile.name,
        "assessed_at": base.isoformat(),
        "count": len(items),
        "high": [i.name for i in items if i.level in (LEVEL_HIGH, LEVEL_EXPIRED)],
        "mid": [i.name for i in items if i.level == LEVEL_MID],
        "notice": [i.name for i in items if i.level == LEVEL_NOTICE],
        "review": [i.name for i in items if i.level == LEVEL_REVIEW],
        "report_markdown": build_report(profile, items, today=base),
        "note": "报告提供证照日期提示与政策来源，具体状态请核对证照原件和主管部门。",
    }


if __name__ == "__main__":
    mcp.run(show_banner=False)
