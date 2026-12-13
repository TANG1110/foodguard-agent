"""台账域：进货查验记录的字段规范与法条依据。

为什么台账单独建包，不塞进 agent/nodes：
    和门店档案同理——台账是**外部文件里的事实**，不是对话状态。
    它的校验结果要被 CLI 打、被 Streamlit 展示、被报告引用，入口一多就必须脱离流程层。

为什么这一环刻意不调模型：
    台账校验回答的是"缺哪列、哪天断档、这批记录还要留多久"——全部可由规则算出。
    这类问题一旦交给模型，就会出现"同一个文件两次检查结论不同"，
    而老板是要拿这个去应付检查的，答案必须可复现。
    **模型只在"怎么改"的话术上出场，在"是不是错"上不出场。**

法条口径（来自本项目语料原文，不是凭记忆）：

| 规则 | 依据 | 原文关键句 |
| --- | --- | --- |
| 经营企业的进货查验记录 | 《食品安全法》第五十三条第二款 | 进货查验记录包含食品与供货者信息，并保存相关凭证 |
| 最低保存期限 | 第五十三条第二款援引第五十条第二款 | 产品实际保质期满后六个月或在没有明确保质期时不少于二年 |
"""

from __future__ import annotations

from dataclasses import dataclass

BASIS_LEDGER_CONTENT = "《食品安全法》第五十三条第二款"
QUOTE_LEDGER_CONTENT = (
    "食品经营企业应当建立食品进货查验记录制度，如实记录食品的名称、规格、数量、生产日期或者生产批号、"
    "保质期、进货日期以及供货者名称、地址、联系方式等内容，并保存相关凭证。"
)
BASIS_LEDGER_KEEP = "《食品安全法》第五十三条第二款（援引第五十条第二款）"
QUOTE_LEDGER_KEEP = "记录和凭证保存期限不得少于产品保质期满后六个月；没有明确保质期的，保存期限不得少于二年。"

# ---- 系统阈值（不是法规，报告必须标注）
GAP_DAYS = 30            # 相邻进货记录超过这么多天算断档
DUP_SUSPECT_DAYS = 0     # 同一天同一产品多条，提示人工核对（不算错）

# ---- 风险等级
LEVEL_HIGH = "高风险"
LEVEL_MID = "中风险"
LEVEL_NOTICE = "提示"
LEVEL_OK = "通过"


@dataclass(frozen=True)
class FieldSpec:
    """一个字段的规范。

    aliases 是真实台账里出现过的写法。列名归一化只做"同义收敛"，不做模糊匹配——
    模糊匹配会把"进货数量"和"销售数量"归到一起，那是灾难。
    """

    key: str
    label: str
    aliases: tuple[str, ...]
    required: str          # "hard" 强必填 / "soft" 弱必填 / "either" 择一必填 / "" 选填
    note: str = ""


FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("product", "产品名称", ("产品名称", "名称", "品名", "食品名称", "商品名称", "货物名称"), "hard"),
    FieldSpec("spec", "规格", ("规格", "规格型号", "包装规格", "净含量"), "hard"),
    FieldSpec("qty", "数量", ("数量", "进货数量", "入库数量", "件数"), "hard"),
    FieldSpec("prod_date", "生产日期", ("生产日期", "制造日期", "生产日", "批次日期"), "either"),
    FieldSpec("prod_batch", "生产批号", ("生产批号", "批号", "批次号", "批次"), "either"),
    FieldSpec("shelf_life", "保质期", ("保质期", "保存期", "货架期", "保质期限"), "either"),
    FieldSpec("expiry_date", "产品保质期截止日", ("产品保质期截止日", "保质期截止日", "保质期至", "产品到期日", "有效期至", "到期日期"), "either"),
    FieldSpec("in_date", "进货日期", ("进货日期", "入库日期", "采购日期", "到货日期", "收货日期"), "hard"),
    FieldSpec("supplier", "供货者名称", ("供货者名称", "供应商名称", "供货单位", "供应商", "供货商", "供货单位名称"), "hard"),
    FieldSpec("supplier_addr", "供货者地址", ("供货者地址", "供应商地址", "地址", "供货单位地址"), "hard"),
    FieldSpec("supplier_tel", "供货者联系方式", ("供货者联系方式", "供应商联系方式", "联系电话", "电话", "联系方式"), "hard"),
)

# 「择一必填」整组缺列时，按这组报一条，而不是报两条
EITHER_GROUPS = (
    (("prod_date", "prod_batch"), "生产日期或生产批号"),
    (("shelf_life", "expiry_date"), "保质期或产品保质期截止日"),
)
EITHER_FIELDS = frozenset(key for group, _ in EITHER_GROUPS for key in group)
