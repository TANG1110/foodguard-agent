"""演示与验收：MCP 工具服务能不能被"外部客户端"正常调用。

这就是第 5 步的验收方式：**不用 Agent，只用一个客户端**，
证明工具是独立可用的（Claude Desktop、别的 Agent、脚本都能调）。

注意：5 个调用放在**同一个 MCP 会话**里，只启一次子进程。
如果每个工具各起一次进程，5 次调用就要多花 5 秒——这是真实存在的性能坑。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.mcp_client import call_tools, list_tools  # noqa: E402


def main() -> int:
    print("=" * 72)
    print("一、工具清单（MCP 协议 list_tools）")
    tools = list_tools()
    for t in tools:
        print(f"  · {t['name']}　{t['description']}")
        print(f"      必填参数：{t['required']}")

    print("\n" + "=" * 72)
    print("二、逐个调用（同一会话）")
    results = call_tools(
        [
            ("license_days_left", {"expire_date": "2026-12-19", "today": "2026-11-23"}),
            ("license_days_left", {"expire_date": "2027-03-15", "license_type": "健康证明", "today": "2026-11-23"}),
            ("tax_threshold", {"monthly_revenue": 80000, "today": "2026-11-23", "taxpayer_status": "small_scale"}),
            ("ledger_retention", {"has_shelf_life": True}),
            ("store_self_check", {"store_json": "data/stores/demo-naicha.json", "today": "2026-11-23"}),
        ]
    )
    r1, r2, r3, r4, r5 = results

    print(f"  license_days_left：剩 {r1['days_left']} 天 / {r1['workdays_left']} 工作日 → {r1['level']}")
    print(f"    建议：{r1['action']}")
    print(f"  license_days_left（健康证明）：剩 {r2['days_left']} 天 → {r2['level']}")
    print(f"  tax_threshold（月 8 万）：达到起征点={r3['reached']} → {r3['conclusion']}")
    print(f"  ledger_retention（有保质期）：{r4['retention']}")
    print(f"  store_self_check：{r5['store']}，高风险 {len(r5['high'])} 项 / 中风险 {len(r5['mid'])} 项")
    print(f"    返回 Markdown 报告（{len(r5['report_markdown'])} 字符）")

    print("\n" + "=" * 72)
    ok = (
        len(tools) == 4
        and r1["level"] == "中风险"
        and r1["days_left"] == 26
        and r3["reached"] is False
        and "6 个月" in r4["retention"]
        and r5["report_markdown"].startswith("#")
        and "report_path" not in r5
    )
    print(f"MCP 工具验收：{'✅ 通过（4 个工具全部可调）' if ok else '❌ 失败'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
