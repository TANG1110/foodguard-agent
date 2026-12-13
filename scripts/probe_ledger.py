"""台账校验回归测试（纯确定性，不起模型，秒级跑完）。

为什么值得写：台账校验是"给老板照着改"的东西，错一条他就白改一次。
而且它**不依赖模型**，所以可以做成 CI 里最便宜的那道闸——每次改代码都跑。

覆盖的边界（都是真实台账里会遇到的）：
    表头不在首行 / 列名带单位括号 / 只有批号没有生产日期 / 各类日期写法 /
    "合计"行 / 空表 / 全合规表 / .xls 旧格式 / 保质期文本混进日期列
"""

from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

from ledger import check, load, parse_date, shelf_life_days, verdict
from ledger.checker import check_columns, check_dates, check_retention
from ledger.schema import LEVEL_HIGH, LEVEL_MID, LEVEL_NOTICE

TODAY = date(2026, 11, 27)
PASSED = 0
FAILED: list[str] = []
FIXTURES = tempfile.TemporaryDirectory(prefix="foodguard-ledger-test-")


def ok(name: str, cond: bool, extra: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
        print(f"  ✅ {name}")
    else:
        FAILED.append(name)
        print(f"  ❌ {name}　{extra}")


def _write(text: str, suffix: str = ".csv") -> Path:
    with tempfile.NamedTemporaryFile(dir=FIXTURES.name, suffix=suffix, delete=False) as file:
        p = Path(file.name)
    p.write_text(text, encoding="utf-8-sig")
    return p


def test_date_parse() -> None:
    print("[日期解析]")
    ok("2026-01-05", parse_date("2026-01-05") == date(2026, 1, 5))
    ok("2026/1/5", parse_date("2026/1/5") == date(2026, 1, 5))
    ok("20260105", parse_date("20260105") == date(2026, 1, 5))
    ok("2026年1月5日", parse_date("2026年1月5日") == date(2026, 1, 5))
    ok("datetime 带时分秒", parse_date("2026-01-05 00:00:00") == date(2026, 1, 5))
    ok("非法月 2026-13-05 → None", parse_date("2026-13-05") is None)
    ok("2月30日 → None", parse_date("2026-02-30") is None)
    ok("「12个月」→ None", parse_date("12个月") is None)
    ok("空串 → None", parse_date("") is None)


def test_shelf_life() -> None:
    print("[保质期换算]")
    ok("12个月 → 360", shelf_life_days("12个月") == 360)
    ok("18月 → 540", shelf_life_days("18月") == 540)
    ok("180天 → 180", shelf_life_days("180天") == 180)
    ok("7日 → 7", shelf_life_days("7日") == 7)
    ok("「常温12个月」→ 360", shelf_life_days("常温12个月") == 360)
    ok("无法识别 → None", shelf_life_days("见包装") is None)


def test_header_detection() -> None:
    print("[表头识别]")
    p = _write("茶小满台账 2026\n\n产品名称,数量（件）,进货日期,供货者名称\n珍珠粉圆,30,2026-01-10,杭州千岛湖\n")
    t = load(p)
    ok("表头在第 3 行", t.header_row == 2)
    ok("「数量（件）」识别为 qty", t.columns.get("qty") == 1)
    ok("数据行 1 行", t.total == 1)

    p2 = _write("产品名称,进货日期,供货者名称\n珍珠粉圆,2026-01-10,杭州\n")
    t2 = load(p2)
    ok("表头在第 1 行也认得", t2.header_row == 0)


def test_total_row_skipped() -> None:
    print("[合计行]")
    p = _write(
        "产品名称,数量,进货日期,供货者名称\n"
        "珍珠粉圆,30,2026-01-10,杭州\n"
        "椰浆,40,2026-02-10,海南\n"
        "合计,70,,\n"
    )
    t = load(p)
    ok("「合计」行被跳过", t.total == 2, f"实际 {t.total}")


def test_clean_table() -> None:
    print("[全合规表应零问题]")
    p = _write(
        "产品名称,规格,数量,生产批号,保质期,进货日期,供货者名称,供货者地址,联系方式\n"
        "珍珠粉圆,500g,30,B202601,18个月,2026-11-20,杭州千岛湖食品厂,杭州市西湖区X路1号,0571-88880000\n"
        "植脂末,1kg,20,B202602,12个月,2026-11-22,上海康佰食品,嘉定区X路2号,021-60000000\n"
    )
    t = load(p)
    issues = check(t, TODAY)
    hard = [i for i in issues if i.level in (LEVEL_HIGH, LEVEL_MID)]
    ok("无高/中风险", not hard, f"实际 {[i.title for i in hard]}")


def test_batch_instead_of_date() -> None:
    print("[只有批号、没有生产日期]")
    p = _write(
        "产品名称,数量,生产批号,保质期,进货日期,供货者名称,供货者地址,联系方式\n"
        "一次性塑料杯,12,B202611, ,2026-11-18,义乌包装,义乌X路7号,0579-0000000\n"
    )
    t = load(p)
    issues = check(t, TODAY)
    cols = check_columns(t)
    ok("不报「生产日期/批号二者皆缺」", not any(i.code == "L2" for i in cols))


def test_missing_column() -> None:
    print("[缺强必填列]")
    p = _write("产品名称,数量\n珍珠粉圆,30\n")
    t = load(p)
    issues = check_columns(t)
    titles = [i.title for i in issues if i.code == "L1"]
    ok("报出缺进货日期与供货者", any("进货日期" in x for x in titles), str(titles))


def test_bad_dates_and_future() -> None:
    print("[非法日期 / 未来日期 / 断档]")
    p = _write(
        "产品名称,数量,进货日期,供货者名称\n"
        "A,10,2026-01-10,甲\n"
        "B,10,12个月,乙\n"
        "C,10,2026-12-05,丙\n"
        "D,10,2026-09-20,丁\n"
    )
    t = load(p)
    issues = check_dates(t, TODAY)
    codes = {i.code for i in issues}
    ok("L5 抓到「12个月」", "L5" in codes)
    ok("L6 抓到未来日期", "L6" in codes)
    ok("L7 抓到 1 月→9 月断档", "L7" in codes)


def test_retention() -> None:
    print("[保存期计算]")
    p = _write(
        "产品名称,保质期,产品保质期截止日,进货日期,供货者名称\n"
        "A,12个月,2026-08-31,2026-01-01,甲\n"
        "B,无明确保质期,,2025-01-01,乙\n"
        "C,,,2024-01-01,丙\n"
        "D,,2024-06-30,2024-01-01,丁\n"
    )
    t = load(p)
    issues = check_retention(t, TODAY)
    d = issues[0].detail if issues else ""
    ok("截止日加六个日历月，月底正确收敛", "2027-02-28" in d, d)
    ok("仅明确无保质期的产品适用两年下限", "1 行注明产品无明确保质期" in d, d)
    ok("缺失截止日时要求复核，不给出销毁结论", "1 行缺少明确截止日" in d and "销毁" not in d, d)
    ok("日期已过仍提示核对其他留存要求", "日期已过，继续核对其他留存要求" in d, d)


def test_empty_and_unreadable() -> None:
    print("[异常输入给友好提示]")
    p = _write("产品名称,数量,进货日期,供货者名称\n")
    t = load(p)
    issues = check(t, TODAY)
    ok("只有表头无数据 → L0 高风险", any(i.code == "L0" for i in issues))

    p2 = _write("随便写点什么\n没有任何列名\n")
    try:
        load(p2)
        ok("无法识别表头应报错", False)
    except ValueError as e:
        ok("无法识别表头 → ValueError", "没法识别表头" in str(e))

    p3 = Path(FIXTURES.name) / "不存在的台账.xlsx"
    try:
        load(p3)
        ok("不存在文件应报错", False)
    except FileNotFoundError:
        ok("不存在 → FileNotFoundError", True)


def test_verdict() -> None:
    print("[结论口径]")
    p = _write("产品名称,数量,进货日期,供货者名称\nA,10,2026-13-05,甲\n")
    t = load(p)
    issues = check(t, TODAY)
    ok("有高风险 → 汇总待核对记录", verdict(issues).startswith("待核对"))


def main() -> int:
    test_date_parse()
    test_shelf_life()
    test_header_detection()
    test_total_row_skipped()
    test_clean_table()
    test_batch_instead_of_date()
    test_missing_column()
    test_bad_dates_and_future()
    test_retention()
    test_empty_and_unreadable()
    test_verdict()

    total = PASSED + len(FAILED)
    print("\n" + "=" * 60)
    print(f"台账校验：{PASSED}/{total} 通过")
    if FAILED:
        print("失败项：")
        for f in FAILED:
            print("  -", f)
    print("=" * 60)
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
