"""台账文件读取：xlsx / xls / csv → 规整后的行列表。

真实台账的脏，主要脏在三个地方，这里逐一处理：

1. **表头不在第一行**。老板习惯在上面写"XX店进货查验记录台账 2026年"再空一行。
   处理：前 12 行里找"能识别出 ≥3 个字段"的那一行当表头。
2. **列名写法五花八门**。"供应商/供货单位/供货商"是同一列。
   处理：同义词收敛（见 schema.FIELDS），不做模糊匹配。
3. **合并单元格导致列名错位 / 空列**。
   处理：全空的列直接丢弃，不做填充猜测。

**这里不做的事（刻意的）**：不猜"这列大概是金额吧"。
猜错比不猜更坏——老板按错的结论去补台账，浪费的是真金白银的时间。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ledger.schema import FIELDS, FieldSpec

MAX_HEADER_SCAN = 12      # 往下扫多少行找表头


@dataclass
class LedgerTable:
    path: Path
    header_row: int                       # 表头在第几行（0-based）
    columns: dict[str, int]               # 字段 key → 列索引
    raw_columns: list[str]                # 表头原文（用于报"多出来的列"）
    rows: list[dict[str, str]] = field(default_factory=list)   # 已归一化的行

    @property
    def total(self) -> int:
        return len(self.rows)


def _norm_cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _norm_header(v) -> str:
    s = _norm_cell(v)
    # 去掉换行、空格、全角括号里的单位说明："数量（件）" → "数量"
    for ch in ("\n", "\r", " ", "\u3000"):
        s = s.replace(ch, "")
    for left, right in (("（", "）"), ("(", ")")):
        if left in s and right in s:
            s = s.split(left)[0]
    return s


def _match_field(header: str, specs: tuple[FieldSpec, ...]) -> str | None:
    for spec in specs:
        if header in spec.aliases:
            return spec.key
    return None


def _build_columns(header_cells: list[str]) -> dict[str, int]:
    """注意：这里必须自己归一化，不能指望调用方已经归一过。

    踩过的坑：找表头时传进来的是原始单元格（"数量（件）"），而落库时用的是归一化后的。
    两处口径不一致 → "数量"列匹配不上 → 误报"缺少建议记录的列：数量"。
    一个函数依赖"调用方先处理好"，迟早会错一次。
    """
    cols: dict[str, int] = {}
    for idx, cell in enumerate(header_cells):
        key = _match_field(_norm_header(cell), FIELDS)
        if key and key not in cols:      # 同名字段只认第一个，避免"电话"重复列抢位
            cols[key] = idx
    return cols


def read_rows(path: str | Path) -> tuple[list[list[str]], str]:
    """把文件读成二维字符串表。返回 (行列表, 使用的引擎)。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"台账文件不存在：{p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        import csv

        for enc in ("utf-8-sig", "gbk", "utf-8"):
            try:
                with p.open("r", encoding=enc, newline="") as f:
                    return [[_norm_cell(c) for c in row] for row in csv.reader(f)], "csv"
            except UnicodeDecodeError:
                continue
        raise ValueError(f"CSV 编码无法识别（试过 utf-8-sig / gbk / utf-8）：{p}")

    # xlsx / xlsm：openpyxl 只读模式，避免大文件吃内存
    if suffix in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(p, read_only=True, data_only=True)
        ws = wb.active
        rows = [[_norm_cell(c) for c in row] for row in ws.iter_rows(values_only=True)]
        wb.close()
        return rows, "openpyxl"

    if suffix == ".xls":
        raise ValueError(
            "旧版 .xls 不支持（openpyxl 只读 xlsx）。请在 Excel 里「另存为 .xlsx」后重试。"
            "不为了一个格式引入 xlrd 老引擎——它会带来 pandas 版本冲突，代价大于收益。"
        )

    raise ValueError(f"不支持的文件类型：{suffix}（支持 .xlsx / .csv）")


def load(path: str | Path) -> LedgerTable:
    rows, engine = read_rows(path)
    p = Path(path)

    if not rows:
        raise ValueError(f"文件是空的：{p}")

    # 找表头：命中字段数最多的一行；平票取更靠上的（老板爱写标题行）
    best_row, best_cols = 0, {}
    for i, row in enumerate(rows[:MAX_HEADER_SCAN]):
        cols = _build_columns(row)
        if len(cols) > len(best_cols):
            best_row, best_cols = i, cols
        if len(best_cols) >= 5:          # 够用了，不用扫完
            break

    if len(best_cols) < 2:
        raise ValueError(
            f"没法识别表头（前 {MAX_HEADER_SCAN} 行里找不到 2 个以上已知字段）。"
            f"请确认第一行是列名（支持：产品名称/规格/数量/生产日期/保质期/进货日期/供货者名称 等）。"
            f"引擎={engine}"
        )

    header_cells = [_norm_header(c) for c in rows[best_row]]
    data: list[dict[str, str]] = []
    for row in rows[best_row + 1:]:
        if not any(c.strip() for c in row):
            continue                      # 整行空，跳过（不是错误）
        # "合计/小计/备注" 这类汇总行会污染统计
        first = row[0].strip() if row else ""
        if first in ("合计", "小计", "总计", "备注", "说明"):
            continue
        item = {}
        for key, idx in best_cols.items():
            item[key] = row[idx].strip() if idx < len(row) else ""
        item["__row__"] = str(len(data) + 2 + best_row)   # Excel 行号（1-based，人看的）
        data.append(item)

    return LedgerTable(
        path=p,
        header_row=best_row,
        columns=best_cols,
        raw_columns=[c for c in header_cells if c],
        rows=data,
    )
