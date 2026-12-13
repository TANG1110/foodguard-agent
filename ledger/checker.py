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
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date

from ledger.reader import LedgerTable
from ledger.schema import (
    BASIS_LEDGER_CONTENT,
    BASIS_LEDGER_KEEP,
    EITHER_FIELDS,
    EITHER_GROUPS,
    FIELDS,
    GAP_DAYS,
    LEVEL_HIGH,
    LEVEL_MID,
    LEVEL_NOTICE,
    QUOTE_LEDGER_CONTENT,
    QUOTE_LEDGER_KEEP,
)
from shop.rules import shanghai_today

CODE_LEVEL = {
    "L1": LEVEL_HIGH,     # 强必填列缺失
    "L2": LEVEL_HIGH,     # 择一必填整组缺失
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
    re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?$"),
    re.compile(r"^(\d{4})(\d{2})(\d{2})$"),                        # 20260101
    re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日?$"),               # 2026年1月1日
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

    for group, label in EITHER_GROUPS:
        if present.isdisjoint(group):
            issues.append(Issue(
                code="L2", level=CODE_LEVEL["L2"],
                title=f"缺少「{label}」",
                detail="请按产品标签或原始凭证补录，至少提供该组中的一种信息。",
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
        if spec.key in EITHER_FIELDS:
            continue
        if spec.key in {"supplier_addr", "supplier_tel"} and "supplier" in table.columns:
            continue
        empty = _rows_with_empty(table, spec.key)
        if empty:
            issues.append(Issue(
                code="L4", level=CODE_LEVEL["L4"],
                title=f"「{spec.label}」有 {len(empty)} 行未填写",
                detail=f"涉及行：{'、'.join(empty[:20])}{' …' if len(empty) > 20 else ''}。该字段属法定必记内容。",
                rows=empty,
            ))

    for group, label in EITHER_GROUPS:
        if not any(key in table.columns for key in group):
            continue
        missing = [row["__row__"] for row in table.rows if not any(row.get(key, "").strip() for key in group)]
        if missing:
            issues.append(Issue(
                code="L4", level=CODE_LEVEL["L4"],
                title=f"「{label}」有 {len(missing)} 行未填写",
                detail=f"涉及行：{'、'.join(missing[:20])}{' …' if len(missing) > 20 else ''}。请按产品标签或凭证补录。",
                rows=missing,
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
        else:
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
                   "请核对基准日与实际收货凭证，再更正有误记录。",
            rows=[item.split("（")[0] for item in future],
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
                title=f"台账相邻进货记录相隔超过 {GAP_DAYS} 天，共 {len(gaps)} 处",
                detail="；".join(gaps[:8]) + (" …" if len(gaps) > 8 else "")
                       + f"。建议核对这段日期的原始凭证或实际经营情况。",
                basis=f"本系统阈值（{GAP_DAYS} 天），非法规",
                quote="",
            ))
    return issues


def check_supplier(table: LedgerTable) -> list[Issue]:
    """L8：有供货者名字，但说不清它是谁、怎么联系。"""
    if "supplier" not in table.columns:
        return []
    missing_addr = [r["__row__"] for r in table.rows
                    if "supplier_addr" in table.columns and r.get("supplier") and not r.get("supplier_addr")]
    missing_tel = [r["__row__"] for r in table.rows
                   if "supplier_tel" in table.columns and r.get("supplier") and not r.get("supplier_tel")]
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
    """按产品标签截止日提供最低期限提示，缺失信息归入人工复核。"""
    dated: list[str] = []
    no_defined_life: list[str] = []
    unknown: list[str] = []
    for row in table.rows:
        row_id = row["__row__"]
        explicit = row.get("expiry_date", "")
        shelf_life = row.get("shelf_life", "").strip()
        expiry = parse_date(explicit or shelf_life)
        if expiry is not None and expiry.year < 9999:
            year, offset = divmod(expiry.month - 1 + 6, 12)
            year += expiry.year
            month = offset + 1
            due = date(year, month, min(expiry.day, monthrange(year, month)[1]))
            status = "最低期限未满" if today <= due else "日期已过，继续核对其他留存要求"
            dated.append(f"第 {row_id} 行留至至少 {due.isoformat()}（{status}）")
        elif not explicit and shelf_life in {"无明确保质期", "无保质期", "未规定保质期"}:
            no_defined_life.append(row_id)
        else:
            unknown.append(row_id)

    detail = f"已按实载截止日加六个日历月核算 {len(dated)} 行。"
    if dated:
        detail += " " + "；".join(dated[:10]) + "。"
    if no_defined_life:
        detail += f" {len(no_defined_life)} 行注明产品无明确保质期，核对后按不少于两年的最低要求保存。"
    if unknown:
        detail += f" {len(unknown)} 行缺少明确截止日或日期无法识别，请核对产品标签与凭证。"

    return [Issue(
        code="L9", level=CODE_LEVEL["L9"],
        title="最低保存期限及待复核记录",
        detail=detail,
        basis=BASIS_LEDGER_KEEP,
        quote=QUOTE_LEDGER_KEEP,
        rows=sorted(no_defined_life + unknown, key=int),
    )]


def check(table: LedgerTable, today: date | None = None) -> list[Issue]:
    """跑全部规则。顺序即报告的展示顺序：列 → 格 → 日期 → 供货者 → 保存期。"""
    today = today or shanghai_today()
    issues: list[Issue] = []
    issues += check_columns(table)
    if table.total == 0:
        issues.append(Issue(
            code="L0", level=LEVEL_HIGH,
            title="表里没有任何数据行",
            detail=f"识别到表头在第 {table.header_row + 1} 行，但之后没有有效记录。请确认是否需要切换到存有记录的工作表后重新保存。",
        ))
        return issues
    issues += check_cells(table)
    issues += check_dates(table, today)
    issues += check_supplier(table)
    issues += check_retention(table, today)
    return issues


def verdict(issues: list[Issue]) -> str:
    """汇总待核对项。"""
    high = [i for i in issues if i.level == LEVEL_HIGH]
    mid = [i for i in issues if i.level == LEVEL_MID]
    if high:
        return f"待核对 {len(high)} 项高风险、{len(mid)} 项中风险记录"
    if mid:
        return f"待核对 {len(mid)} 项中风险记录"
    return "未发现高风险/中风险项"

