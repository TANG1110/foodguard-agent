"""查询改写：把店主口语翻译成**法条措辞**，再造出一路高精度查询。

为什么不是"术语堆叠"，而是"法条短语"（这是本项目实测出来的结论，`scripts/probe_mq.py`）：

| 改写形态 | 目标条文（食品安全法第 126 条）能否进 top5 |
| --- | --- |
| 原句 | ❌ 未召回 |
| 原句 + 术语（"进货查验记录 进货查验记录制度"） | ❌ 未召回 |
| 纯术语串 | ❌ 未召回 |
| **法条短语（"未按规定建立并遵守进货查验记录制度 责令改正 给予警告 罚款"）** | ✅ 第 4 名 |

原因（面试可讲）：BM25 有**文档长度归一化**，第 126 条正文近千字，单术语出现一两次，
分数被长度稀释；而"未按规定建立并遵守进货查验记录制度"这 12 个字是**连续精确短语**，
几乎只在该条出现，二元组命中密度极高，才压得过长度惩罚。

所以那条路用"术语法"是行不通的，必须让改写句**长得像法条本身**——
这其实就是 HyDE（Hypothetical Document Embeddings）的思想：
先造一段"像答案的文本"，再去检索。

权重设计（为什么原句只有 0.5）：
    原句负责覆盖"用户真实语境"（店里、查到、怎么办），但它带噪声（小作坊、贮存运输）；
    法条短语负责精确对齐，精度更高。等权融合时原句噪声会挤掉目标（实测 126 条掉出 top5），
    所以原句降权到 0.5，法条短语 1.0。这不是拍脑袋，是 `probe_mq.py` 三组对照的结论。
"""

from __future__ import annotations

from dataclasses import dataclass

# 罚则锚词：只有在问"会被怎么处理/罚多少"时才追加。
# 问"多久体检一次"这种事实性问题时不能加，否则会把罚则条文强行召回来。
PENALTY_HINTS: tuple[str, ...] = ("罚", "处理", "后果", "查到", "检查", "投诉", "举报", "违法", "责任", "要紧吗", "严重")
PENALTY_ANCHOR = "责令改正 给予警告 罚款"

# 原句权重：低于改写句。理由见模块 docstring。
ORIGINAL_WEIGHT = 0.5
REWRITE_WEIGHT = 1.0
FALLBACK_WEIGHT = 0.5  # 没有法条短语时，退化写法（原句+术语）也只给低权重


@dataclass(frozen=True)
class Concept:
    """一个经营场景：口语词 → 术语 + 法条措辞。"""

    keys: tuple[str, ...]      # 店主可能说的说法（命中任一即触发）
    terms: tuple[str, ...]     # 法规术语
    clause: str = ""           # 法条式长短语（尽量贴近原文措辞）


# 场景库：按"小微餐饮自查"的真实痛点排优先级
#
# **顺序就是优先级**（见 _match 的排序规则）：同一个问题命中多个场景时，
# 排在前面的先说话。所以这里必须"具体的在前、泛化的在后"。
# 真实踩过的坑：把「办证」这个宽概念放在前面，问"许可证有效期几年"会被改写成
# "未取得食品经营许可从事食品经营活动"，正确条文（有效期为五年）被整条挤掉。
CONCEPTS: tuple[Concept, ...] = (
    # ---- 证照：五个子话题必须分开，否则互相挤占
    Concept(
        ("许可证有效期", "许可证的有效期", "证有效期", "有效期"),
        ("有效期", "发证日期"),
        "食品经营许可证发证日期为许可决定作出的日期有效期为五年",
    ),
    Concept(
        ("现场核查", "核查", "验收", "上门看"),
        ("现场核查", "经营场所", "食品安全条件"),
        "需要对申请材料的实质内容进行核实的应当进行现场核查 经营场所食品安全条件",
    ),
    Concept(
        ("过期", "到期", "换证", "续期", "延续", "快到期"),
        ("有效期", "届满", "延续"),
        "食品经营许可证有效期届满需要延续的应当在有效期届满前申请延续",
    ),
    Concept(
        ("备案", "预包装", "只卖饮料", "只卖包装"),
        ("备案", "仅销售预包装食品"),
        "仅销售预包装食品的应当报所在地县级以上地方市场监督管理部门备案",
    ),
    # ---- 财税：增值税与个税必须分开
    Concept(
        ("个税", "所得税", "经营所得", "个人所得税"),
        ("经营所得", "应纳税所得额", "税率"),
        "个体工商户的生产、经营所得以每一纳税年度的收入总额减除成本费用税金损失后的余额为应纳税所得额",
    ),
    Concept(
        ("按次纳税的起征点", "按次纳税", "按次申报", "每次销售额", "偶尔开票"),
        ("按次纳税", "起征点", "每次"),
        "按次纳税的起征点为每次销售额 起征点由国务院规定",
    ),
    Concept(
        ("减按", "一个点", "1%", "优惠", "减免"),
        ("减按", "征收率", "3%"),
        "小规模纳税人适用3%征收率的应税销售收入减按1%征收率征收增值税",
    ),
    # ---- 合规日常
    Concept(
        ("台账", "进货记录", "进货票", "索证索票", "票据", "进货"),
        ("进货查验记录", "供货者", "合格证明"),
        "未按规定建立并遵守进货查验记录制度",
    ),
    Concept(
        ("健康证", "体检", "上岗体检"),
        ("健康证明", "健康检查"),
        "安排未取得健康证明的人员从事接触直接入口食品的工作",
    ),
    Concept(
        ("消毒", "洗碗", "餐具干净", "碗筷"),
        ("清洗消毒", "餐用具"),
        "餐具、饮具和盛放直接入口食品的容器使用前未经洗净、消毒",
    ),
    Concept(
        ("留样", "留菜"),
        ("留样",),
        "未按规定留样",
    ),
    Concept(
        ("外卖", "配送", "骑手", "封口", "封签"),
        ("配送", "封签"),
        "未使用封签或者未使用具备封签功能的食品包装物予以封口",
    ),
    Concept(
        ("交税", "报税", "免税", "起征点", "开发票", "税"),
        ("小规模纳税人", "起征点", "免征增值税"),
        "小规模纳税人销售额未达到起征点免征增值税",
    ),
    Concept(
        ("员工", "招人", "小时工", "阿姨"),
        ("从业人员", "健康管理制度"),
        "从业人员健康管理制度",
    ),
    Concept(
        ("后厨", "厨房", "操作间"),
        ("食品处理区", "专间", "清洁操作区"),
        "食品处理区 专间 清洁操作区",
    ),
    Concept(
        ("投诉", "举报", "被查"),
        ("监督检查", "投诉举报"),
        "投诉举报 监督检查",
    ),
    Concept(
        ("出事", "食物中毒", "拉肚子"),
        ("食品安全事故", "处置", "报告"),
        "食品安全事故 处置 报告",
    ),
    Concept(
        ("采购", "供应商"),
        ("供货者", "合格证明", "查验"),
        "查验供货者的许可证和食品出厂检验合格证",
    ),
    # ---- 最泛化的放最后：只用来兜住"完全没细分话题"的说法
    Concept(
        ("办证", "执照", "许可证", "经营许可", "开店要什么", "开店手续"),
        ("食品经营许可", "备案"),
        "未取得食品经营许可从事食品经营活动",
    ),
)

# 意图 → 领域锚词（作为最后补充，保证税务/证照两类问题方向不跑偏）
INTENT_TERMS: dict[str, tuple[str, ...]] = {
    "license_check": ("食品经营许可", "备案"),
    "tax_check": ("增值税", "小规模纳税人", "起征点"),
    "policy_qa": (),
    "out_of_scope": (),
}

MAX_TERMS_PER_QUERY = 4


def _match(question: str) -> list[tuple[Concept, int]]:
    """返回命中的场景，排序规则：**命中词越长越优先**，同长再比命中数，最后按列表顺序。

    为什么改成"长度优先"而不是"命中数优先"：
        问"许可证有效期几年"会同时命中「许可证」（泛：办证）和「有效期」（具体），
        两个各 1 票，按命中数打平，谁排前面谁赢——这就退化成"靠 CONCEPTS 的顺序碰运气"。
        而"命中词越长"天然代表越具体：'许可证'3 个字能覆盖一大类问题，
        '现场核查'4 个字只指向一个子话题。用长度做第一排序键，等于让更具体的先说话。

    为什么仍然要去子串重复计数（3.2 首轮验收真实踩到）：
        「许可证」包含「许可」，如果两个都算命中，一个场景就凭空多得一票。
        正确口径是**最长匹配**：命中词里如果某个是另一个的子串，短的那个不计数。
    """
    hits: list[tuple[Concept, int, int]] = []
    for order, c in enumerate(CONCEPTS):
        matched = [k for k in c.keys if k in question]
        if not matched:
            continue
        effective = [k for k in matched if not any(k != other and k in other for other in matched)]
        hits.append((c, max(len(k) for k in effective), len(effective)))
    hits.sort(key=lambda x: (-x[1], -x[2]))
    return [(c, n) for c, _len, n in hits]


def rewrite_queries(question: str, intent: str = "policy_qa") -> tuple[list[str], list[float]]:
    """产出 (queries, weights)，两路：原句（低权重）+ 法条短语（高权重）。

    返回二元组而不是只返回 queries，是为了让"权重"和"查询"一起流动，
    避免 retrieve 节点再猜一次"这条是哪一路"。**谁造的数据谁负责带语义**。
    """
    question = (question or "").strip()
    if not question:
        return [], []

    queries: list[str] = [question]
    weights: list[float] = [ORIGINAL_WEIGHT]

    matched = _match(question)
    concept = matched[0][0] if matched else None
    intent_terms = INTENT_TERMS.get(intent, ())

    if concept and concept.clause:
        parts = [concept.clause]
        if any(h in question for h in PENALTY_HINTS):
            parts.append(PENALTY_ANCHOR)
        # 注意：这里**不注入 intent_terms**。
        # 踩过的坑：给「换证」题注入「食品经营许可/备案」，会把查询拉回"办证"方向，
        # 把「延续」条款挤掉。法条短语已经足够精确，再加领域词是画蛇添足。
        queries.append(" ".join(parts))
        weights.append(REWRITE_WEIGHT)
    elif concept:
        # 没写法条措辞的场景：退化成"原句 + 术语"，只给低权重（实测效果一般）
        extra = list(concept.terms[:MAX_TERMS_PER_QUERY]) + [t for t in intent_terms if t not in concept.terms]
        queries.append(f"{question} {' '.join(extra[:MAX_TERMS_PER_QUERY])}")
        weights.append(FALLBACK_WEIGHT)
    elif intent_terms:
        # 完全没匹配到场景，但有意图方向：用"原句 + 意图锚词"兜底
        queries.append(f"{question} {' '.join(intent_terms)}")
        weights.append(FALLBACK_WEIGHT)

    return queries, weights


__all__ = ["Concept", "CONCEPTS", "rewrite_queries", "PENALTY_ANCHOR", "PENALTY_HINTS"]
