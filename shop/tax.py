"""Deterministic screening for the covered VAT threshold policy window."""

from datetime import date
from decimal import Decimal, InvalidOperation

from shop.rules import shanghai_today

VAT_LAW_URL = "https://szs.mof.gov.cn/zhengcefabu/202412/t20241225_3950494.htm"
VAT_2026_POLICY_URL = "https://shanghai.chinatax.gov.cn/zzzb/zcwj/202602/t479283.html"
VAT_BASIS = "《中华人民共和国增值税法》第二十三条；财政部 税务总局公告2026年第10号第一条"
VAT_PERIOD_START = date(2026, 1, 1)
VAT_PERIOD_END = date(2027, 12, 31)
VAT_LIMITS = {"month": 100_000, "quarter": 300_000}


def screen_vat_threshold(
    sales: float,
    period: str,
    as_of: date | None = None,
    taxpayer_status: str = "unknown",
) -> dict:
    """Compare an explicitly supplied period's relevant sales to a documented threshold."""
    effective_day = as_of or shanghai_today()
    if period not in VAT_LIMITS:
        raise ValueError("计税期间仅支持 month（月）或 quarter（季），请先确认申报周期。")
    if taxpayer_status not in {"small_scale", "general", "unknown"}:
        raise ValueError("纳税人类型仅支持 small_scale、general 或 unknown。")
    try:
        amount = Decimal(str(sales))
        if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2:
            raise ValueError
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("请输入非负、不含税且最多两位小数的当期应税销售额。") from None

    limit = VAT_LIMITS[period]
    result = {
        "period": period,
        "revenue": float(amount),
        "as_of": effective_day.isoformat(),
        "taxpayer_status": taxpayer_status,
        "policy_valid_from": VAT_PERIOD_START.isoformat(),
        "policy_valid_through": VAT_PERIOD_END.isoformat(),
        "limit": None,
        "reached": None,
        "exceeded": None,
        "basis": VAT_BASIS,
        "source_urls": [VAT_LAW_URL, VAT_2026_POLICY_URL],
        "note": "请按主管税务机关确认的计税期间和不含税应税销售额口径核对，免税选择、差额计税等情形须另行确认。",
        "status": "需人工复核",
    }
    if not VAT_PERIOD_START <= effective_day <= VAT_PERIOD_END:
        return {**result, "conclusion": "基准日超出已核对的政策适用期，请复核当期有效政策。"}
    if taxpayer_status == "general":
        return {**result, "status": "不适用", "conclusion": "这一门槛仅用于筛查增值税小规模纳税人。"}

    reached = amount >= limit
    rule = (
        "销售额达到起征点，按规定考虑全部适用销售额，具体税额须结合实际业务复核。"
        if reached else
        "销售额低于起征点，可按小规模纳税人起征点规则核对免征条件。"
    )
    return {
        **result,
        "limit": limit,
        "reached": reached,
        "exceeded": amount > limit,
        "status": "仅作金额筛查" if taxpayer_status == "small_scale" else "需人工复核",
        "conclusion": rule if taxpayer_status == "small_scale" else "若属于小规模纳税人，" + rule,
    }
