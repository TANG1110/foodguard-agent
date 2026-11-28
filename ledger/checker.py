"""台账校验规则：六类确定性检查。

每一条都能说清"凭什么"——要么引法条原文（高风险/中风险），要么明确标"本系统阈值"（提示）。
没有一条是"模型觉得不太对"。

设计上三个刻意的决定：

① **不给"总分"**。老板看到 68 分不知道该干嘛；看到"第 3 列整个缺失、第 17 行进货日期空着"才会去改。
② **每条问题带行号**。台账动辄几百行，"有缺失"等于没说。
③ **保存期单独一块，叫"该留多久"而不是"风险"**。同一张表里，能销毁的记录不是风险，
   留在册的也不是风险——但老板最想知道的就是这个，所以单列出来，别混进风险清单。

日期解析踩过的坑（都真遇到过）：
- Excel 里日期是 datetime → `str()` 出来带 `00:00:00`
- 手输成 `20260101` 八位数字
- 手输成 `2026.1.1` / `2026/1/1`
- 有人把"保质期"填进"进货日期"列（`12个月` 解析失败，正好被 L5 抓出来）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from ledger.reader import LedgerTable
from ledger.schema import (
    BASIS_LEDGER_CONTENT,
    BASIS_LEDGER_KEEP,
    EITHER_GROUP,
    EITHER_GROUP_LABEL,
    FIELDS,
    GAP_DAYS,
    LEVEL_HIGH,
    LEVEL_MID,
    LEVEL_NOTICE,
    LEVEL_OK,
    QUOTE_LEDGER_CONTENT,
    QUOTE_LEDGER_KEEP,
)

CODE_LEVEL = {
    "L1": LEVEL_HIGH,     # 强必填列缺失
    "L2": LEVEL_HIGH,     # 择一必填整组缺失
    "L3": LEVEL_MID,      # 弱必填列缺失
    "L4": LEVEL_MID,      # 单元格空值
    "L5": LEVEL_HIGH,     # 进货日期无法解析
    "L6": LEVEL_HIGH,     # 进货日期晚于基准日
    "L7": LEVEL_MID,      # 进货记录断档（系统阈值）
    "L8": LEVEL_MID,      # 供货者信息不全
    "L9": LEVEL_NOTICE,   # 保存期提示
}


@dataclass
class Issue:
    code: str
    level: str
    title: str
    detail: str
    basis: str = BASIS_LEDGER_CONTENT
    quote: str = QUOTE_LEDGER_CONTENT
    rows: list[str] = field(default_factory=list)

    @property
    def is_threshold(self) -> bool:
        return self.basis.startswith("本系统阈值")


_DATE_PATTERNS = (
    re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"),          # 2026-01-01 / 2026/1/1
    re.compile(r"^(\d{4})(\d{2})(\d{2})$"),                        # 20260101
    re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日?"),               # 2026年1月1日
)


def parse_date(raw: str) -> date | None:
    """宽松解析，只认"年月日齐全"的写法。认不出就返回 None，由 L5 报出来。"""
    s = (raw or "").strip()
    if not s:
        return None
    for pat in _DATE_PATTERNS:
        m = pat.match(s)
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                return None                         # 2026-02-30 这种，明确判为非法
    return None


_SHELF_RE = re.compile(r"(\d+)\s*(个月|月|天|日)")


def shelf_life_days(raw: str) -> int | None:
    """把"12个月/180天"换算成天数。认不出返回 None。

    为什么统一换算成天：保存期计算是"进货日 + 保质期 + 6个月"，混着月/天没法加。
    月按 30 天算——这是估算，报告里必须写"按每月 30 天折算"。
    """
    s = (raw or "").strip()
    if not s:
        return None
    m = _SHELF_RE.search(s)
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2)
    if "月" in unit:
        return n * 30
    return n


def _label(key: str) -> str:
    for spec in FIELDS:
        if spec.key == key:
            return spec.label
    return key


def _rows_with_empty(table: LedgerTable, key: str) -> list[str]:
    return sorted([r["__row__"] for r in table.rows if not (r.get(key) or "").strip()], key=int)


def check_columns(table: LedgerTable) -> list[Issue]:
    """L1/L2/L3：列层面的缺失。这一层错了，后面所有行级检查都不可靠。"""
    issues: list[Issue] = []
    present = set(table.columns)

    hard_missing = [f for f in FIELDS if f.required == "hard" and f.key not in present]
    if hard_missing:
        names = "、".join(f"「{f.label}」" for f in hard_missing)
        issues.append(Issue(
            code="L1", level=CODE_LEVEL["L1"],
            title=f"缺少法定必记列：{names}",
            detail=(
                f"法规要求进货查验记录须载明名称、规格、数量、生产日期或批号、保质期、进货日期、"
                f"供货者名称地址联系方式。本表未找到 {names}，对应内容无法核对。"
                f"识别到的列：{'、'.join(table.raw_columns[:12])}"
            ),
            rows=[],
        ))

    either_present = [k for k in EITHER_GROUP if k in present]
    if not either_present:
        issues.append(Issue(
            code="L2", level=CODE_LEVEL["L2"],
            title=f"缺少「{EITHER_GROUP_LABEL}」（二者须有其一）",
            detail="法规口径是「生产日期或者生产批号」，二者至少要有一列；本表两列都没有。",
            rows=[],
        ))

    soft_missing = [f.label for f in FIELDS if f.required == "soft" and f.key not in present]
    if soft_missing:
        issues.append(Issue(
            code="L3", level=CODE_LEVEL["L3"],
            title=f"缺少建议记录的列：{'、'.join(soft_missing)}",
            detail=(
                "这些字段在法条里属于「等内容」的范畴，缺列不必然构成违法，"
                "但检查时往往要求能说清货从哪来、还剩多久。建议补列，历史记录不必回填。"
            ),
            rows=[],
        ))
    return issues


def check_cells(table: LedgerTable) -> list[Issue]:
    """L4：列在、但格子里空着。按字段分组报，不逐格报（否则几百行会刷屏）。"""
    issues: list[Issue] = []
    for spec in FIELDS:
        if spec.required not in ("hard", "either"):
            continue
        if spec.key not in table.columns:
            continue
        if spec.key in EITHER_GROUP:
            continue                    # 择一字段的单列空值由 L4b 合并处理
        empty = _rows_with_empty(table, spec.key)
        if empty:
            issues.append(Issue(
                code="L4", level=CODE_LEVEL["L4"],
                title=f"「{spec.label}」有 {len(empty)} 行未填写",
                detail=f"涉及行：{'、'.join(empty[:20])}{' …' if len(empty) > 20 else ''}。该字段属法定必记内容。",
                rows=empty,
            ))

    # 择一组：两列都空的行才算缺（有一列就算合规）
    have = [k for k in EITHER_GROUP if k in table.columns]
    if len(have) == 2:
        both_empty = [r["__row__"] for r in table.rows
                      if not (r.get("prod_date") or "").strip() and not (r.get("prod_batch") or "").strip()]
        if both_empty:
            issues.append(Issue(
                code="L4", level=CODE_LEVEL["L4"],
                title=f"「{EITHER_GROUP_LABEL}」有 {len(both_empty)} 行两者皆空",
                detail=f"两列都有、但这一行两个都没填。涉及行：{'、'.join(both_empty[:20])}"
                       f"{' …' if len(both_empty) > 20 else ''}",
                rows=both_empty,
            ))
    elif len(have) == 1:
        key = have[0]
        empty = _rows_with_empty(table, key)
        if empty:
            issues.append(Issue(
                code="L4", level=CODE_LEVEL["L4"],
                title=f"「{_label(key)}」有 {len(empty)} 行未填写（本表无另一列可替代）",
                detail=f"涉及行：{'、'.join(sorted(empty, key=int)[:20])}{' …' if len(empty) > 20 else ''}。"
                       f"法规口径是「生产日期**或者**生产批号」——可以补一条批号列，也可以逐行补齐；"
                       f"包装耗材类确实常常没有生产日期，此时填批号即可。",
                rows=sorted(empty, key=int),
            ))
    return issues


def check_dates(table: LedgerTable, today: date) -> list[Issue]:
    """L5/L6/L7：日期能不能读、是不是未来、有没有断档。"""
    issues: list[Issue] = []
    if "in_date" not in table.columns:
        return issues

    bad: list[str] = []
    future: list[str] = []
    parsed: list[tuple[date, str]] = []
    for r in table.rows:
        raw = (r.get("in_date") or "").strip()
        if not raw:
            continue                          # 空值统一由 check_cells 报，这里不重复
        d = parse_date(raw)
        if d is None:
            bad.append(f"{r['__row__']}（原值「{raw}」）")
            continue
        if d > today:
            future.append(f"{r['__row__']}（{d.isoformat()}）")
        parsed.append((d, r["__row__"]))

    if bad:
        issues.append(Issue(
            code="L5", level=CODE_LEVEL["L5"],
            title=f"「进货日期」有 {len(bad)} 行填了内容但不是合法日期",
            detail=f"涉及行：{'、'.join(bad[:15])}{' …' if len(bad) > 15 else ''}。"
                   f"常见原因：把「12个月」这类保质期文本填进了日期列、或写成 2026-13-05 这类不存在的月日。",
            rows=[b.split("（")[0] for b in bad],
        ))
    if future:
        issues.append(Issue(
            code="L6", level=CODE_LEVEL["L6"],
            title=f"「进货日期」有 {len(future)} 行晚于基准日（{today.isoformat()}）",
            detail=f"涉及行：{'、'.join(future[:15])}{' …' if len(future) > 15 else ''}。"
                   f"未来日期要么是笔误，要么是提前登记的假账，两者都需要改。",
            rows=[],
        ))

    if len(parsed) >= 2:
        parsed.sort()
        gaps = []
        for i in range(1, len(parsed)):
            delta = (parsed[i][0] - parsed[i - 1][0]).days
            if delta > GAP_DAYS:
                gaps.append(f"{parsed[i-1][0].isoformat()} → {parsed[i][0].isoformat()}（隔 {delta} 天）")
        if gaps:
            issues.append(Issue(
                code="L7", level=CODE_LEVEL["L7"],
                title=f"进货记录有 {len(gaps)} 处断档（超过 {GAP_DAYS} 天无进货）",
                detail="；".join(gaps[:8]) + (" …" if len(gaps) > 8 else "")
                       + f"。断档本身不一定违规（可能停业/换供货），但检查时会被追问「这段时间的货从哪来」。",
                basis=f"本系统阈值（{GAP_DAYS} 天），非法规",
                quote="",
            ))
    return issues


def check_supplier(table: LedgerTable) -> list[Issue]:
    """L8：有供货者名字，但说不清它是谁、怎么联系。"""
    if "supplier" not in table.columns:
        return []
    missing_addr = [r["__row__"] for r in table.rows
                    if (r.get("supplier") or "").strip() and not (r.get("supplier_addr") or "").strip()]
    missing_tel = [r["__row__"] for r in table.rows
                   if (r.get("supplier") or "").strip() and not (r.get("supplier_tel") or "").strip()]
    if not missing_addr and not missing_tel:
        return []

    parts = []
    if missing_addr:
        parts.append(f"缺地址 {len(missing_addr)} 行（{'、'.join(sorted(missing_addr, key=int)[:10])}）")
    if missing_tel:
        parts.append(f"缺联系方式 {len(missing_tel)} 行（{'、'.join(sorted(missing_tel, key=int)[:10])}）")
    return [Issue(
        code="L8", level=CODE_LEVEL["L8"],
        title="供货者信息不完整：有名称但缺地址/联系方式",
        detail="；".join(parts) + "。法规明确要求记录「供货者名称、地址、联系方式」，三项齐全才能追溯。",
        rows=sorted(set(missing_addr) | set(missing_tel), key=int),
    )]


def check_retention(table: LedgerTable, today: date) -> list[Issue]:
    """L9：这批记录各自还要留到哪天。

    这里不算"违规"，只回答老板最常问的那句话："这些单子什么时候能扔？"
    算法：应保存至 = 进货日 + 保质期 + 6 个月；无保质期 → 进货日 + 2 年。
    """
    if "in_date" not in table.columns:
        return []

    keep: list[str] = []
    archivable: list[str] = []
    unknown: list[str] = []
    six_m = timedelta(days=182)     # 6 个月按 182 天折算

    for r in table.rows:
        d = parse_date((r.get("in_date") or "").strip())
        if d is None:
            continue
        life = shelf_life_days(r.get("shelf_life", ""))
        if life is None:
            due = d + timedelta(days=730)     # 无明确保质期：2 年
            tag = "无保质期→按 2 年"
        else:
            due = d + timedelta(days=life) + six_m
            tag = f"保质期 {r.get('shelf_life')}→期满后 6 个月"
        if today <= due:
            keep.append(f"{r['__row__']}（留至 {due.isoformat()}，{tag}）")
        else:
            archivable.append(f"{r['__row__']}（{due.isoformat()} 已满，{tag}）")
        if life is None:
            unknown.append(r["__row__"])

    detail = (f"仍在法定保存期内、**不得销毁**：{len(keep)} 行"
              + (f"（如 {'、'.join([x.split('（')[0] for x in keep[:10]])}）" if keep else "")
              + f"；已满最低保存期、可自行归档销毁：{len(archivable)} 行"
              + (f"（如 {'、'.join([x.split('（')[0] for x in archivable[:10]])}）" if archivable else "")
              + "。")
    if unknown:
        detail += f"其中 {len(unknown)} 行未填保质期，按「不少于 2 年」从严计算。"

    return [Issue(
        code="L9", level=CODE_LEVEL["L9"],
        title="保存期限：哪些记录必须留着，哪些可以归档",
        detail=detail,
        basis=BASIS_LEDGER_KEEP,
        quote=QUOTE_LEDGER_KEEP,
    )]


def check(table: LedgerTable, today: date | None = None) -> list[Issue]:
    """跑全部规则。顺序即报告的展示顺序：列 → 格 → 日期 → 供货者 → 保存期。"""
    today = today or date.today()
    issues: list[Issue] = []
    issues += check_columns(table)
    if table.total == 0:
        issues.append(Issue(
            code="L0", level=LEVEL_HIGH,
            title="表里没有任何数据行",
            detail=f"识别到表头在第 {table.header_row + 1} 行，但之后没有有效记录。请确认数据是否在另一个工作表（本工具只读第一个 sheet）。",
        ))
        return issues
    issues += check_cells(table)
    issues += check_dates(table, today)
    issues += check_supplier(table)
    issues += check_retention(table, today)
    return issues


def verdict(issues: list[Issue]) -> str:
    """一句话结论。没有高风险才叫"能应付检查"。"""
    high = [i for i in issues if i.level == LEVEL_HIGH]
    mid = [i for i in issues if i.level == LEVEL_MID]
    if high:
        return f"不建议直接应对检查：{len(high)} 项高风险、{len(mid)} 项中风险需先整改"
    if mid:
        return f"基本可用：{len(mid)} 项中风险建议补正后再应对检查"
    return "未发现高风险/中风险项"

