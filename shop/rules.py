"""证照到期规则：把"还剩几天"翻译成"现在该干什么"。

所有法规口径都来自本项目语料库里的原文（不是凭记忆写的）：

| 规则 | 依据 | 原文关键句 |
| --- | --- | --- |
| 食品经营许可证有效期 5 年 | 《食品经营许可和备案管理办法》第二十三条 / 上海实施办法第二十七条 | 「食品经营许可证发证日期为许可决定作出的日期，有效期为五年。」 |
| 延续申请须在届满前 90 至 15 个工作日提出 | 办法第三十二条 / 上海实施办法第三十六条 | 「应当在该食品经营许可有效期届满前九十个工作日至十五个工作日期间……提出申请。」 |
| 15 个工作日内才提出 → 届满后须暂停经营 | 上海实施办法第三十六条 | 「在食品经营许可有效期届满前十五个工作日内提出延续许可申请的……应当暂停食品经营活动」 |
| 从业人员每年健康检查 | 《食品安全法》第四十五条 / GB 31654-2021 第 11.1.2 条 | 「从事接触直接入口食品工作的食品生产经营人员应当每年进行健康检查，取得健康证明后方可上岗工作。」 |
| 仅销售预包装食品备案 | 办法第四十二条 | 只规定备案程序与编号，**未设有效期** |

两个概念必须分清（这也是 prompt 铁律 5 的落地）：
- **法规期限**：90/15 个工作日、5 年、每年一次 —— 原文写的，可引用；
- **系统阈值**：15 天 / 60 天 —— 我们自己定来分风险等级的，不是法规，报告里必须标注。

另外「工作日」这里只排除了周六日，**没有接入法定节假日表**。这一点必须写进报告，
否则春节前后的计算结果会偏差一周以上。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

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

LEVEL_HIGH = "高风险"
LEVEL_MID = "中风险"
LEVEL_NOTICE = "提示"
LEVEL_OK = "正常"
LEVEL_EXPIRED = "已过期（立即停业风险）"
LEVEL_NO_LIMIT = "无期限"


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


def workdays_until(today: date, target: date) -> int:
    """从 today 之后到 target（含）之间的工作日数。只排周末，不含法定节假日。"""
    if target <= today:
        return 0
    n = 0
    d = today + timedelta(days=1)
    while d <= target:
        if d.weekday() < 5:
            n += 1
        d += timedelta(days=1)
    return n


def categorize(item: LicenseItem) -> str:
    t = item.type
    if "健康" in t:
        return "health"
    if "备案" in t:
        return "filing"
    if "许可" in t or "许可证" in t:
        return "license"
    return "other"


def _license_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    if expire is None:
        return RiskItem(item.display_name(), "license", "", None, None, LEVEL_NO_LIMIT,
                        BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS,
                        "档案里没有发证日期/到期日，请补录后再做预警")
    days = (expire - today).days
    wdays = workdays_until(today, expire)

    if days < 0:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_EXPIRED,
                        BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS,
                        "已过期仍继续经营属无证经营，立即停业并咨询区市场监管局补办")
    if wdays <= PAUSE_WORKDAYS:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_HIGH,
                        BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW,
                        "已进入届满前 15 个工作日窗口：必须在届满前提交延续申请，否则届满后须暂停经营")
    if wdays <= NOTICE_WORKDAYS:
        level = LEVEL_MID if days <= MID_DAYS else LEVEL_NOTICE
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, level,
                        BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW,
                        "延续窗口已开（90 个工作日）：准备延续材料，向原发证机关提交申请")
    if days <= HIGH_DAYS:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_HIGH,
                        BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW, "尽快核对是否已提交延续申请")
    if days <= MID_DAYS:
        return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_MID,
                        BASIS_RENEW_WINDOW, QUOTE_RENEW_WINDOW, "关注延续窗口，提前备好材料")
    return RiskItem(item.display_name(), "license", item.expire_date, days, wdays, LEVEL_OK,
                    BASIS_LICENSE_FIVE_YEARS, QUOTE_LICENSE_FIVE_YEARS, "无需动作")


def _health_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    if expire is None:
        return RiskItem(item.display_name(), "health", "", None, None, LEVEL_NO_LIMIT,
                        BASIS_HEALTH, QUOTE_HEALTH, "档案里没有健康证到期日，请补录")
    days = (expire - today).days
    if days < 0:
        return RiskItem(item.display_name(), "health", item.expire_date, days, 0, LEVEL_EXPIRED,
                        BASIS_HEALTH, QUOTE_HEALTH, "健康证明已过期，该员工不得从事接触直接入口食品的工作")
    if days <= HIGH_DAYS:
        return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_HIGH,
                        BASIS_HEALTH, QUOTE_HEALTH, "立即安排体检换证，未取得新证前不得上岗")
    if days <= MID_DAYS:
        return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_MID,
                        BASIS_HEALTH, QUOTE_HEALTH, "本月安排体检，避免断档")
    return RiskItem(item.display_name(), "health", item.expire_date, days, None, LEVEL_OK,
                    BASIS_HEALTH, QUOTE_HEALTH, "无需动作")


def _filing_risk(item: LicenseItem, today: date) -> RiskItem:
    return RiskItem(item.display_name(), "filing", "", None, None, LEVEL_NO_LIMIT,
                    BASIS_FILING, QUOTE_FILING,
                    "备案未设有效期；但增加经营项目须重新取得食品经营许可，备案自动失效")


def _other_risk(item: LicenseItem, today: date) -> RiskItem:
    expire = item.expire
    if expire is None:
        return RiskItem(item.display_name(), "other", "", None, None, LEVEL_NO_LIMIT, "", "",
                        "未识别为常见证照类型，请人工确认")
    days = (expire - today).days
    level = LEVEL_EXPIRED if days < 0 else (LEVEL_HIGH if days <= HIGH_DAYS else (LEVEL_MID if days <= MID_DAYS else LEVEL_OK))
    return RiskItem(item.display_name(), "other", item.expire_date, days, workdays_until(today, expire), level, "", "",
                    "按系统阈值提醒，具体以主管部门要求为准")


def assess(profile: StoreProfile, today: date | None = None) -> list[RiskItem]:
    today = today or date.today()
    out: list[RiskItem] = []
    for item in profile.licenses:
        cat = categorize(item)
        if cat == "license":
            out.append(_license_risk(item, today))
        elif cat == "health":
            out.append(_health_risk(item, today))
        elif cat == "filing":
            out.append(_filing_risk(item, today))
        else:
            out.append(_other_risk(item, today))
    # 排序：越危险越靠前
    order = {LEVEL_EXPIRED: 0, LEVEL_HIGH: 1, LEVEL_MID: 2, LEVEL_NOTICE: 3, LEVEL_OK: 4, LEVEL_NO_LIMIT: 5}
    out.sort(key=lambda r: (order.get(r.level, 9), r.days_left if r.days_left is not None else 9999))
    return out
