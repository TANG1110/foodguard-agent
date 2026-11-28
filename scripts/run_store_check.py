"""命令行入口：读门店档案 → 算到期风险 → 生成自查报告。

用法：
    python -m scripts.run_store_check
    python -m scripts.run_store_check --store data/stores/demo-naicha.json
    python -m scripts.run_store_check --today 2026-12-01     # 指定"今天"，方便演示/回归
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shop.models import StoreProfile  # noqa: E402
from shop.report import save_report  # noqa: E402
from shop.rules import assess  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="门店证照到期自查")
    parser.add_argument("--store", default="data/stores/demo-naicha.json")
    parser.add_argument("--today", default="", help="覆盖今天（YYYY-MM-DD），用于演示与回归")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    profile = StoreProfile.from_file(args.store)
    today = date.fromisoformat(args.today) if args.today else date.today()
    risks = assess(profile, today)

    print("=" * 92)
    print(f"{profile.name}｜{profile.city}{profile.district}｜{profile.format}｜{profile.area_sqm:g} ㎡｜{profile.employees} 人")
    print(f"基准日期：{today.isoformat()}")
    print("-" * 92)
    print(f"{'证照/事项':<26}{'到期日':<13}{'剩余':>9}{'工作日':>8}  {'风险':<12}建议")
    print("-" * 92)
    for r in risks:
        days = "—" if r.days_left is None else (f"过期{-r.days_left}天" if r.days_left < 0 else f"{r.days_left}天")
        wd = "—" if r.workdays_left is None else str(r.workdays_left)
        print(f"{r.name:<26}{r.expire_date or '无':<13}{days:>9}{wd:>8}  {r.level:<12}{r.action}")

    path = save_report(profile, risks, out_dir=args.out, today=today)
    print("-" * 92)
    print(f"报告已生成：{path}")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
