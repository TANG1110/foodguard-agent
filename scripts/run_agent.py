"""命令行入口：跑一个问题，打印回答 + 执行轨迹 + 证据表。

用法：
    python -m scripts.run_agent "员工没健康证能先上班吗"
    python -m scripts.run_agent "进货台账要保存多久" --city 上海
    # 多轮（同一 session 记住上文；thread 让图状态进 SQLite 可断点恢复）
    python -m scripts.run_agent "许可证快到期了要提前多久换证？" --session demo1
    python -m scripts.run_agent "那我要准备哪些材料？" --session demo1
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.graph import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="跑一次 FoodGuard Agent")
    parser.add_argument("question")
    parser.add_argument("--city", default="上海")
    parser.add_argument("--store", default="", help="门店档案 JSON 路径；带上后证照类问题走确定性计算")
    parser.add_argument("--session", default="", help="会话 ID：跨进程记住上文（多轮）")
    parser.add_argument("--thread", default="", help="checkpoint thread：图状态落 SQLite，可断点恢复")
    parser.add_argument("--show-evidence", action="store_true", help="打印完整证据文本")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    store = None
    if args.store:
        import json

        store = json.loads(Path(args.store).read_text(encoding="utf-8"))

    state = run(args.question, city=args.city, store=store, session_id=args.session, thread_id=args.thread)

    print("\n" + "=" * 74)
    print(f"意图：{state.get('intent', '(未路由)')}")
    for q, w in zip(state.get("queries") or [], state.get("query_weights") or []):
        print(f"  查询：{q}  （w={w}）")

    print("\n" + "=" * 74)
    print("执行轨迹（trace，由 state 的 reducer 自动累加）")
    for step in state.get("trace", []):
        print(f"  · {step}")

    print("\n" + "=" * 74)
    print("证据表（检索节点交给生成节点的原料）")
    for i, h in enumerate(state.get("hits", []), start=1):
        print(f"  [{i}] {h['citation']} | {h['doc_type']} | {h.get('subject', '-')} | rrf={h['score']:.4f}")

    v = state.get("verify")
    if v and not v.get("skipped"):
        print("\n" + "=" * 74)
        state_str = "通过" if v.get("ok") else "未通过"
        print(f"结果校验：{state_str}｜引用 {len(v.get('cited', []))} 条，覆盖 {v.get('coverage')}")
        if v.get("unsupported_numbers"):
            print(f"  未找到支撑的数字：{v['unsupported_numbers']}")
        if v.get("bad_refs"):
            print(f"  越界引用：{v['bad_refs']}")

    print("\n" + "=" * 74)
    print("回答：")
    print(state.get("answer", ""))

    if args.show_evidence:
        print("\n" + "=" * 74)
        print("证据原文：")
        print(state.get("evidence", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
