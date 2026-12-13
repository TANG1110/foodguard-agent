"""证照到期规则：把"还剩几天"翻译成"现在该干什么"。

所有法规口径都来自本项目语料库里的原文（不是凭记忆写的）：

| 规则 | 依据 | 原文关键句 |
| --- | --- | --- |
| 食品经营许可证有效期 5 年 | 《食品经营许可和备案管理办法》第二十三条 / 上海实施办法第二十七条 | 「食品经营许可证发证日期为许可决定作出的日期，有效期为五年。」 |
| 延续申请须在届满前 90 至 15 个工作日提出 | 办法第三十二条 / 上海实施办法第三十六条 | 「应当在该食品经营许可有效期届满前九十个工作日至十五个工作日期间……提出申请。」 |
| 15 个工作日内才提出 → 届满后须暂停经营 | 上海实施办法第三十六条 | 「在食品经营许可有效期届满前十五个工作日内提出延续许可申请的……应当暂停食品经营活动」 |
| 从业人员每年健康检查 | 《食品安全法》第四十五条 / GB 31654-2021 第 11.1.2 条 | 「从事接触直接入口食品工作的食品生产经营人员应当每年进行健康检查，取得健康证明后方可上岗工作。」 |
| 仅销售预包装食品备案 | 办法第四十二条 / 第四十四条 | 备案程序中未规定固定有效期，经营项目变化时须重新核对许可条件 |

两个概念必须分清（这也是 prompt 铁律 5 的落地）：
- **法规期限**：90/15 个工作日、5 年、每年一次 —— 原文写的，可引用；
- **系统阈值**：15 天 / 60 天 —— 我们自己定来分风险等级的，不是法规，报告里必须标注。

另外「工作日」这里只排除了周六日，**没有接入法定节假日表**。这一点必须写进报告，
否则春节前后的计算结果会偏差一周以上。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from shop.models import LicenseItem, StoreProfile

# ---- 系统阈值（不是法规！报告里必须标注）
HIGH_DAYS = 15          # ≤15 天：高风险
MID_DAYS = 60           # ≤60 天：中风险
NOTICE_WORKDAYS = 90    # 延续窗口开启（法规）
PAUSE_WORKDAYS = 15     # 15 个工作日内申请 → 届满后须暂停经营（法规）

# ---- 法规依据文本
BASIS_LICENSE_FIVE_YEARS = "《食品经营许可和备案管理办法》第二十三条；《上海市食品经营许可和备案管理实施办法》第二十七条"
QUOTE_LICENSE_FIVE_YEARS = "食品经营许可证发证日期为许可决定作出的日期，有效期为五年。"

BASIS_RENEW_WINDOW = "《食品经营许可和备案管理办法》第三十二条；《上海市食品经营许可和备案管理实施办法》第三十六条"
QUOTE_RENEW_WINDOW = (
    "食品经营者需要延续依法取得的食品经营许可有效期的，应当在该食品经营许可有效期届满前九十个工作日至"
    "十五个工作日期间，向原发证的市场监督管理部门提出申请。"
)

BASIS_HEALTH = "《食品安全法》第四十五条；GB 31654-2021 第 11.1.2 条"
QUOTE_HEALTH = "从事接触直接入口食品工作的食品生产经营人员应当每年进行健康检查，取得健康证明后方可上岗工作。"

BASIS_FILING = "《食品经营许可和备案管理办法》第四十二条"
QUOTE_FILING = "拟从事仅销售预包装食品活动的……应当在开展销售活动之日起五个工作日内……提交备案信息材料。材料齐全的，获得备案编号。"

FOOD_SAFETY_LAW_URL = "https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/fgs/art/2023/art_6bff4ef87291497fa72949e1fc88efb5.html"
FOOD_LICENSE_URL = "https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/fgs/art/2023/art_91a91c26ae464a2f898952d5b84f62c6.html"
SH_LICENSE_URL = "https://www.shanghai.gov.cn/202411bmgfxwj/20240612/be911f0c824142288d99719650c3f45e.html"
WORKDAY_CAVEAT = "此处按周一至周五估算，未计法定节假日和调休，申请窗口请向原发证部门核对。"
QUOTE_LATE_RENEWAL = "原食品经营许可有效期届满后，食品经营者应当暂停食品经营活动"

LEVEL_HIGH = "高风险"
LEVEL_MID = "中风险"
LEVEL_NOTICE = "提示"
LEVEL_OK = "正常"
LEVEL_EXPIRED = "已过期"
LEVEL_NO_LIMIT = "未见固定有效期"
LEVEL_REVIEW = "需人工复核"


@dataclass
class RiskItem:
    name: str
    category: str            # license / health / filing / other
    expire_date: str
    days_left: int | None
    workdays_left: int | None
    level: str
    basis: str
    quote: str
    action: str
    source_urls: tuple[str, ...] = ()


def shanghai_today() -> date:
    return datetime.now(timezone(timedelta(hours=8))).date()


def workdays_until(today: date, target: date) -> int:
    """从 today 之后到 target（含）之间的工作日数。只排周末，不含法定节假日。"""
    if target <= today:
        return 0
    weeks, remainder = divmod((target - today).days, 7)
    return weeks * 5 + sum((today.weekday() + offset) % 7 < 5 for offset in range(1, remainder + 1))


def categorize(item: LicenseItem) -> str:
    t = item.type.strip()
    if t in {"健康证", "健康证明", "从业人员健康证", "从业人员健康证明", "食品从业人员健康证明"}:
        return "health"
    if t in {"仅销售预包装食品备案", "预包装食品备案", "仅销售预包装食品备案凭证"}:
        return "filing"
    if t in {"食品经营许可证", "食品经营许可"}:
        return "license"
    return "other"


def _license_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    sources = (FOOD_LICENSE_URL, SH_LICENSE_URL)
    if expire is None:
        return RiskItem(item.display_name(), "license", item.expire_date, None, None, LEVEL_REVIEW,
                        BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS,
                        "请按证载信息补录有效的到期日，再做预警。", sources)
    days = (expire - today).days
    wdays = workdays_until(today, expire)

    if days < 0:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_EXPIRED,
                        BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS,
                        "按录入的到期日已届满。请立即核对延续决定；无法确认有效许可时，建议暂停相关经营并联系原发证部门。", sources)
    if days == 0:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_HIGH,
                        BASIS_RENEW_WINDOW, QUOTE_LATE_RENEWAL,
                        "今天为证载到期日，请核对证载有效时间与延续进度。逾期限窗口申请的，原许可届满后暂停经营，获准延续后恢复。", sources)
    if wdays <= PAUSE_WORKDAYS:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_HIGH,
                        BASIS_RENEW_WINDOW, QUOTE_LATE_RENEWAL,
                        "按周一至周五估算已临近延续窗口末期，请尽快向原发证部门核对。若在届满前 15 个工作日内提出延续，原许可届满后暂停经营，获准后恢复。", sources)
    if wdays <= NOTICE_WORKDAYS:
        level = LEVEL_MID if days <= MID_DAYS else LEVEL_NOTICE
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, level,
                        BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW,
                        "按周一至周五估算已进入延续窗口，请提前备齐材料并核对办理时间。", sources)
    return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_OK,
                    BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS, "可提前准备延续材料，按主管部门口径核对窗口。", sources)


def _health_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    sources = (FOOD_SAFETY_LAW_URL,)
    if expire is None:
        return RiskItem(item.display_name(), "health", item.expire_date, None, None, LEVEL_REVIEW,
                        BASIS_HEALTH, QUOTE_HEALTH, "请先根据健康证明补录到期日。", sources)
    days = (expire - today).days
    if days < 0:
        return RiskItem(item.display_name(), "health", item.expire_date, days, 0, LEVEL_EXPIRED,
                        BASIS_HEALTH, QUOTE_HEALTH, "按录入日期健康证明已过期，请核对新证。持有效证明后方可从事接触直接入口食品的工作。", sources)
    if days <= HIGH_DAYS:
        return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_HIGH,
                        BASIS_HEALTH, QUOTE_HEALTH, "请尽快安排体检换证，并核对现有证明的有效时间，避免证件断档。", sources)
    if days <= MID_DAYS:
        return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_MID,
                        BASIS_HEALTH, QUOTE_HEALTH, "可提前安排体检，避免证件断档。", sources)
    return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_OK,
                    BASIS_HEALTH, QUOTE_HEALTH, "按录入日期尚未达到预警阈值。", sources)


def _filing_risk(item: LicenseItem, today: date) -> RiskItem:
    return RiskItem(item.display_name(), "filing", "", None, None, LEVEL_NO_LIMIT,
                    BASIS_FILING, QUOTE_FILING,
                    "所查备案程序未规定固定有效期。经营项目变化时，请核对是否须取得食品经营许可或办理备案变更。", (FOOD_LICENSE_URL,))


def _other_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    if expire is None:
        return RiskItem(item.display_name(), "other", item.expire_date, None, None, LEVEL_REVIEW, "", "",
                        "当前规则未覆盖此类证照，请人工核对有效期。")
    days = (expire - today).days
    level = LEVEL_EXPIRED if days < 0 else (LEVEL_HIGH if days <= HIGH_DAYS else (LEVEL_MID if days <= MID_DAYS else LEVEL_OK))
    return RiskItem(item.display_name(), "other", item.expire_date, days, workdays_until(today, expire), level, "", "",
                    "按录入日期作系统提醒，此类证照的具体要求请人工核对。")


def assess_license(item: LicenseItem, today: date, city: str = "上海") -> RiskItem:
    category = categorize(item)
    if category == "license" and city.strip() not in {"上海", "上海市"}:
        risk = _other_risk(item, today)
        risk.level = LEVEL_REVIEW
        risk.action = "当前只核对了上海的续证规则，请向当地原发证部门确认。"
        return risk
    checker = {"license": _license_risk, "health": _health_risk, "filing": _filing_risk, "other": _other_risk}[category]
    return checker(item, today)


def assess(profile: StoreProfile, today: date | None = None) -> list[RiskItem]:
    today = today or shanghai_today()
    out = [assess_license(item, today, profile.city) for item in profile.licenses]
    # 排序：越危险越靠前
    order = {LEVEL_EXPIRED: 0, LEVEL_HIGH: 1, LEVEL_REVIEW: 2, LEVEL_MID: 3, LEVEL_NOTICE: 4, LEVEL_OK: 5, LEVEL_NO_LIMIT: 6}
    out.sort(key=lambda r: (order.get(r.level, 9), r.days_left if r.days_left is not None else 9999))
    return out
