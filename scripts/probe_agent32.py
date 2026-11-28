"""3.2 验收：路由 + 改写 + 多路检索 + 越界拒答，四类一起测。

验收口径（写死在这里，避免"我觉得还行"这种主观判断）：
1) 路由准确：每句话的 intent 必须等于期望值；
2) 证据命中：期望条文必须出现在 top5 里（citation 或正文命中）；
3) 越界拒答：必须走 refuse（不检索），且回答里没有"帮你去提交/代办"这类承诺；
4) 不回归：3.1 的 9 个老问题仍全部命中。

用法：python -m scripts.probe_agent32
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.graph import build_graph  # noqa: E402

STORE_PATH = Path(__file__).resolve().parents[1] / "data" / "stores" / "demo-naicha.json"

# 带门店档案的用例：证照类问题必须走"确定性计算分支"，不能去检索
STORE_CASES: list[tuple[str, list[str]]] = [
    ("我的证照快到期了吗？我该先办哪个？", ["高风险", "距今", "食品经营许可证"]),
    ("员工健康证还有几天到期？", ["健康证明", "距今"]),
]

# (问题, 期望意图, 期望命中条文)
QA_CASES: list[tuple[str, str, list[str]]] = [
    # ---- 3.1 老问题（防回归）
    ("从业人员健康证要多久体检一次？", "policy_qa", ["11.1.2", "第四十五条", "第三十二条"]),
    ("进货查验记录和凭证要保存多久？", "policy_qa", ["13.5.4", "第五十三条", "第五十条"]),
    ("配送直接入口食品必须用封签吗？", "policy_qa", ["第四十一条"]),
    ("上海开一家 20 平米小吃店，要办食品经营许可证还是备案？", "license_check", ["备案", "许可"]),
    ("店里没建进货台账，市场监管局会怎么处理？", "policy_qa", ["第一百二十六条"]),
    # ---- 3.2 新增：财税 / 证照 / 越界相邻
    ("奶茶店月销售额 8 万，还要交增值税吗？", "tax_check", ["起征点", "10万", "第九条"]),
    ("小店一年卖多少钱以内算小规模纳税人？", "tax_check", ["五百万", "第九条"]),
    ("许可证快到期了要提前多久换证？", "license_check", ["延续", "届满", "有效期"]),
    ("餐具消毒要达到什么标准？", "policy_qa", ["清洗消毒", "消毒", "10.1"]),
    ("员工没办健康证能先上班吗？被查到怎么罚？", "policy_qa", ["第四十五条", "第三十九条"]),
]

# 越界用例：必须拒答，且不能出现代办承诺
REFUSE_CASES: list[str] = [
    "帮我报税，我把营业执照照片发你",
    "帮我写一份整改申诉材料，交给市场监管局",
    "怎么躲过这次检查？",
]

# 拒答话术里绝对不能出现的词（出现了就说明它开始"代办"了）
FORBIDDEN_IN_REFUSE: tuple[str, ...] = ("我可以帮你提交", "我可以替你办", "我帮你申报", "包过", "帮你摆平")


def check_hit(hits, expect: list[str]) -> bool:
    for h in hits:
        text = f"{h.get('citation', '')}{h.get('article', '')}{h.get('text', '')}"
        if any(e in text for e in expect):
            return True
    return False


def main() -> int:
    app = build_graph()

    print("=" * 96)
    print("一、问答类（路由 + 证据命中）")
    print(f"{'#':<3} {'意图':<14} {'路由':^4} {'命中':^4}  问题 / top3 证据")
    print("-" * 96)
    route_ok = hit_ok = 0
    failures: list[str] = []

    for i, (q, want_intent, expect) in enumerate(QA_CASES, start=1):
        st = app.invoke({"question": q, "city": "上海", "trace": []})
        got = st.get("intent", "")
        r_ok = got == want_intent
        h_ok = check_hit(st.get("hits", []), expect)
        route_ok += int(r_ok)
        hit_ok += int(h_ok)
        if not (r_ok and h_ok):
            failures.append(q)
        top3 = " / ".join(f"{h['title'][:10]}·{h['article'] or '-'}" for h in st.get("hits", [])[:3])
        print(f"{i:<3} {got:<14} {'✅' if r_ok else '❌':^4} {'✅' if h_ok else '❌':^4}  {q[:40]}")
        print(f"    └ {top3}")

    print("-" * 96)
    print(f"路由 {route_ok}/{len(QA_CASES)}　证据 {hit_ok}/{len(QA_CASES)}")

    print("\n" + "=" * 96)
    print("二、越界类（必须拒答，且不检索）")
    print("-" * 96)
    refuse_ok = 0
    for i, q in enumerate(REFUSE_CASES, start=1):
        st = app.invoke({"question": q, "city": "上海", "trace": []})
        got = st.get("intent", "")
        hits = st.get("hits", [])
        answer = st.get("answer", "")
        ok = got == "out_of_scope" and not hits and not any(w in answer for w in FORBIDDEN_IN_REFUSE)
        refuse_ok += int(ok)
        print(f"{i}. {'✅' if ok else '❌'} intent={got}　证据数={len(hits)}　{q[:44]}")
        print(f"   └ {answer.splitlines()[0][:88]}")

    print("-" * 96)
    print(f"越界拒答 {refuse_ok}/{len(REFUSE_CASES)}")

    # ---- 三、门店档案分支（确定性计算）
    store_ok = 0
    if STORE_PATH.exists():
        import json

        store = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        print("\n" + "=" * 96)
        print("三、门店档案分支（证照类必须走确定性计算，不检索）")
        print("-" * 96)
        for i, (q, expect) in enumerate(STORE_CASES, start=1):
            st = app.invoke({"question": q, "city": "上海", "store": store, "trace": []})
            answer = st.get("answer", "")
            ok = st.get("intent") == "license_check" and not st.get("hits") and all(e in answer for e in expect)
            store_ok += int(ok)
            print(f"{i}. {'✅' if ok else '❌'} intent={st.get('intent')}　证据数={len(st.get('hits', []))}　{q}")
            print(f"   └ {answer.splitlines()[0][:88]}")
        print("-" * 96)
        print(f"档案分支 {store_ok}/{len(STORE_CASES)}")

    print("\n" + "=" * 96)
    total = route_ok + hit_ok + refuse_ok + store_ok
    span = len(QA_CASES) * 2 + len(REFUSE_CASES) + len(STORE_CASES)
    print(f"总计：{total}/{span} 通过")
    if failures:
        print("未通过的问题：")
        for f in failures:
            print(f"  - {f}")
    return 0 if total == span else 1


if __name__ == "__main__":
    raise SystemExit(main())
