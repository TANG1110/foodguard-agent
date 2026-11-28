"""台账校验 CLI。

用法：
    python -m scripts.run_ledger data/samples/进货查验台账-样本.xlsx
    python -m scripts.run_ledger <文件> --out reports/   # 顺便落一份 md
    python -m scripts.run_ledger <文件> --today 2026-12-31

退出码：0 = 无高风险；1 = 有高风险（方便接 CI / 批处理）
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from ledger import build_report, check, load, verdict
from ledger.schema import LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE


def main() -> int:
    ap = argparse.ArgumentParser(description="进货查验台账合规校验")
    ap.add_argument("path", help="台账文件（.xlsx / .csv）")
    ap.add_argument("--out", default="", help="报告输出目录；省略则只打印不落盘")
    ap.add_argument("--today", default="", help="基准日 YYYY-MM-DD，默认今天")
    args = ap.parse_args()

    today = date.fromisoformat(args.today) if args.today else date.today()

    try:
        table = load(args.path)
    except Exception as e:
        print(f"[读取失败] {type(e).__name__}: {e}")
        return 2

    issues = check(table, today)
    md = build_report(Path(args.path), table, issues, today)

    print("=" * 74)
    print(f"文件：{Path(args.path).name}　｜　基准日：{today}　｜　数据行：{table.total}")
    print(f"表头第 {table.header_row + 1} 行｜识别列 {len(table.columns)} 项")
    print("=" * 74)
    print(verdict(issues))
    print("-" * 74)

    # 终端只打摘要，全文进 md
    for i in sorted(issues, key=lambda x: {LEVEL_HIGH: 0, LEVEL_MID: 1, LEVEL_NOTICE: 2}.get(x.level, 9)):
        print(f"[{i.code}] {i.level}｜{i.title}")
        if i.rows:
            print(f"     行：{'、'.join(i.rows[:12])}{' …' if len(i.rows) > 12 else ''}")

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{today:%Y%m%d}-{Path(args.path).stem}-台账校验报告.md"
        out.write_text(md, encoding="utf-8")
        print("-" * 74)
        print(f"报告已写入：{out}")

    return 1 if any(i.level == LEVEL_HIGH for i in issues) else 0


if __name__ == "__main__":
    sys.exit(main())
