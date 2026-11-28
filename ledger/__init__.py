"""台账域：进货查验记录的读取与确定性校验。

对外的三个入口：
    load(path)                     → LedgerTable
    check(table, today)            → list[Issue]
    build_report(path, table, issues, today) → Markdown 字符串

一句话原则：**是不是错由规则判，怎么说清由模型讲。** 本包不调用任何模型。
"""

from ledger.checker import Issue, check, parse_date, shelf_life_days, verdict
from ledger.reader import LedgerTable, load
from ledger.report import build_report

__all__ = [
    "Issue",
    "LedgerTable",
    "build_report",
    "check",
    "load",
    "parse_date",
    "shelf_life_days",
    "verdict",
]
