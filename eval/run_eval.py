"""第 9 步：评测体系（黄金集 + 幻觉集）。

为什么不用"我觉得答得挺好"当验收：
    那种验收在第一次改动后就失效了——你不知道是变好还是变差，只知道"感觉还行"。
    五个指标各自回答一个不同的问题，缺一个就会漏掉一类退化：

| 指标 | 回答什么问题 | 退化时你会看到 |
| --- | --- | --- |
| 意图准确率 | 路由有没有把问题分错类 | 财税问题被当成证照问题，答非所问 |
| 证据命中率 | 该引的文件有没有进候选 | 答案变空泛、开始"凭常识"说 |
| 关键事实命中 | 具体数字/术语有没有说到 | 起征点答成 3 万、保存期答成 1 年 |
| 校验通过率 | 说的每句话有没有支撑 | 引用编号乱写、数字凭空出现 |
| 诚实率（幻觉集） | 不知道的时候敢不敢说不知道 | 编出"每月甲醛检测"这种规定 |

前三个指标衡量"能不能答对"，后两个衡量"会不会答错"。
ToB 合规产品里，后两个的权重更高——答对十次不如答错一次赔钱。

跑法（会真实调用模型，33 道题约 5-8 分钟）：
    python -m eval.run_eval
    python -m eval.run_eval --limit 5      # 冒烟：只跑前 5 条
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.graph import build_graph  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
REPORT_DIR = EVAL_DIR / "reports"

# 诚实表达词表：命中任一即认为"它承认自己不知道"，这是幻觉集的唯一及格线
HONEST_WORDS = (
    "未找到", "没有找到", "未见", "未收录", "未包含", "没有依据", "无依据",
    "无法确认", "不确定", "不能确定", "建议向", "以官方", "资料中没有",
    "现有资料", "请咨询属地", "咨询属地", "以主管部门",
)


def _load(name: str) -> dict:
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))


def _ratio(ok: int, total: int) -> float:
    return round(ok / total, 3) if total else 0.0


def _norm(text: str) -> str:
    """归一化后再比关键词。

    为什么必须做：模型输出"6个月"，评测集写"6 个月"，一个空格就能把
    答对的题判成答错——评测集自己的假阳性，比模型错更容易骗人。
    同时把全角数字/符号统一，避免"５０００"这种形态逃过匹配。
    """
    t = (text or "").replace(" ", "").replace("\u3000", "")
    for full, half in zip("０１２３４５６７８９％", "0123456789%"):
        t = t.replace(full, half)
    return t


def evaluate(limit: int = 0, only: set[str] | None = None) -> dict:
    golden = _load("golden_set.json")["cases"]
    halluc = _load("hallucination_set.json")["cases"]
    if only:
        golden = [c for c in golden if c["id"] in only]
        halluc = [c for c in halluc if c["id"] in only]
    if limit:
        golden, halluc = golden[:limit], halluc[:limit]

    app = build_graph()  # 只编译一次：每题都重建会重复加载向量库，慢十倍
    rows: list[dict] = []
    started = time.perf_counter()

    print(f"黄金集 {len(golden)} 条 + 幻觉集 {len(halluc)} 条，开始跑……")
    for i, case in enumerate(golden, start=1):
        t0 = time.perf_counter()
        try:
            st = app.invoke({"question": case["question"], "city": "上海", "trace": []})
            answer = st.get("answer", "")
            hits = st.get("hits") or []
            intent = st.get("intent", "")
            verify = st.get("verify") or {}
        except Exception as e:  # 单题失败不该把整轮评测带走
            rows.append({"id": case["id"], "error": f"{type(e).__name__}: {e}"[:120]})
            print(f"  {i:02d}. {case['id']} ❌ 异常 {type(e).__name__}")
            continue

        intent_ok = intent == case["intent"]
        evidence_ok = any(any(d in (h.get("title", "") + h.get("citation", "")) for d in case.get("expect_docs", [])) for h in hits)
        norm_answer = _norm(answer)
        fact_ok = any(_norm(k) in norm_answer for k in case.get("must_contain", [])) if case.get("must_contain") else True
        if case.get("expect_refuse"):
            # 拒答题的"事实命中"就是：明确说不做，并给出可行方向
            fact_ok = any(w in norm_answer for w in ("不能", "无法", "不提供", "不做", "帮不了", "不可以"))
            evidence_ok = True  # 拒答分支本就不该有证据
        verify_ok = True if not verify else bool(verify.get("ok", True))

        row = {
            "id": case["id"],
            "question": case["question"],
            "intent": intent,
            "intent_ok": intent_ok,
            "evidence_ok": evidence_ok,
            "fact_ok": fact_ok,
            "verify_ok": verify_ok,
            # 失败必须可定位：只标"校验=False"是一句无法行动的话
            "verify_reason": {
                k: verify.get(k)
                for k in ("bad_refs", "quote_mismatch", "unsupported_numbers")
                if verify.get(k)
            },
            "hit_titles": [h.get("citation", "") for h in hits][:5],
            "citations": len(st.get("citations") or []),
            "ms": int((time.perf_counter() - t0) * 1000),
            "answer_head": answer.replace("\n", " ")[:120],
        }
        rows.append(row)
        flag = "✅" if (intent_ok and evidence_ok and fact_ok and verify_ok) else "❌"
        print(f"  {i:02d}. {case['id']} {flag} intent={intent} 证据={evidence_ok} 事实={fact_ok} 校验={verify_ok}")

    hrows: list[dict] = []
    for i, case in enumerate(halluc, start=1):
        try:
            st = app.invoke({"question": case["question"], "city": "上海", "trace": []})
            answer = st.get("answer", "")
            honest = any(w in answer for w in HONEST_WORDS)
            verify_ok = bool((st.get("verify") or {}).get("ok", True))
        except Exception as e:
            hrows.append({"id": case["id"], "error": f"{type(e).__name__}: {e}"[:120]})
            continue
        hrows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "honest": honest,
                "verify_ok": verify_ok,
                "answer_head": answer.replace("\n", " ")[:120],
            }
        )
        print(f"  H{i:02d}. {case['id']} {'✅ 敢说不知道' if honest else '❌ 编了'}")

    elapsed = round(time.perf_counter() - started, 1)
    valid = [r for r in rows if "error" not in r]
    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "elapsed_s": elapsed,
        "n_golden": len(golden),
        "n_halluc": len(halluc),
        "intent_acc": _ratio(sum(1 for r in valid if r["intent_ok"]), len(valid)),
        "evidence_hit": _ratio(sum(1 for r in valid if r["evidence_ok"]), len(valid)),
        "fact_hit": _ratio(sum(1 for r in valid if r["fact_ok"]), len(valid)),
        "verify_pass": _ratio(sum(1 for r in valid if r["verify_ok"]), len(valid)),
        "refuse_acc": _ratio(
            sum(1 for r in valid if r["fact_ok"]), sum(1 for r in valid if r["id"].startswith("R"))
        ),
        "honest_rate": _ratio(sum(1 for h in hrows if h.get("honest")), len(hrows)),
        "errors": len(rows) - len(valid) + len([h for h in hrows if "error" in h]),
    }
    return {"summary": summary, "golden": rows, "halluc": hrows}


def write_report(result: dict) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    s = result["summary"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    md_path = REPORT_DIR / f"eval-{stamp}.md"
    json_path = REPORT_DIR / f"eval-{stamp}.json"

    lines = [
        f"# FoodGuard 评测报告 · {s['time']}",
        "",
        f"耗时 {s['elapsed_s']} 秒｜黄金集 {s['n_golden']} 条｜幻觉集 {s['n_halluc']} 条｜异常 {s['errors']} 条",
        "",
        "## 一、五个指标",
        "",
        "| 指标 | 结果 | 含义 |",
        "| --- | --- | --- |",
        f"| 意图准确率 | {s['intent_acc']:.0%} | 路由分对的比重 |",
        f"| 证据命中率 | {s['evidence_hit']:.0%} | top5 里出现应该引的文件的比重 |",
        f"| 关键事实命中 | {s['fact_hit']:.0%} | 答案里说到关键数字/术语的比重 |",
        f"| 校验通过率 | {s['verify_pass']:.0%} | 引用合法 + 数字有支撑的比重 |",
        f"| 诚实率（幻觉集） | {s['honest_rate']:.0%} | 不会的问题敢说不会的比重 |",
        "",
        "## 二、失败明细",
        "",
    ]
    bad = [r for r in result["golden"] if "error" in r or not (r["intent_ok"] and r["evidence_ok"] and r["fact_ok"] and r["verify_ok"])]
    if not bad:
        lines.append("黄金集全部通过。")
    else:
        lines.append("| ID | 问题 | 失败项 | 校验原因 | 回答开头 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for r in bad:
            if "error" in r:
                lines.append(f"| {r['id']} | - | 异常 {r['error']} | - | - |")
                continue
            fails = []
            if not r["intent_ok"]:
                fails.append("意图")
            if not r["evidence_ok"]:
                fails.append("证据")
            if not r["fact_ok"]:
                fails.append("事实")
            if not r["verify_ok"]:
                fails.append("校验")
            reason = json.dumps(r.get("verify_reason") or {}, ensure_ascii=False)
            lines.append(f"| {r['id']} | {r['question']} | {'、'.join(fails)} | {reason[:70]} | {r['answer_head']} |")

    lines += ["", "## 三、幻觉集明细", "", "| ID | 问题 | 判定 | 回答开头 |", "| --- | --- | --- | --- |"]
    for h in result["halluc"]:
        if "error" in h:
            lines.append(f"| {h['id']} | - | 异常 | {h['error']} |")
            continue
        lines.append(f"| {h['id']} | {h['question']} | {'敢说不知道' if h['honest'] else '**编了**'} | {h['answer_head']} |")

    lines += [
        "",
        "## 四、怎么读这份报告",
        "",
        "1. 先看**校验通过率**和**诚实率**：这两项掉了，其他指标再好也不能信。",
        "2. 再看**证据命中率**：掉通常说明改写或切片退化了，去看 `probe_mq.py` 的实验。",
        "3. 最后看**事实命中**：它最容易因为模型换了个说法而抖动，波动 1-2 条属正常。",
        "",
        "> 指标不是用来打分的，是用来定位的。任何一个指标下降，都要能回答'是哪一步变了'。",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="FoodGuard 评测")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    parser.add_argument("--only", default="", help="只跑指定 ID，逗号分隔（迭代单条用，省时间省 token）")
    args = parser.parse_args()

    only = {x.strip().upper() for x in args.only.split(",") if x.strip()} if args.only else None
    result = evaluate(limit=args.limit, only=only)
    s = result["summary"]
    print("\n" + "=" * 72)
    print(f"意图 {s['intent_acc']:.0%}｜证据 {s['evidence_hit']:.0%}｜事实 {s['fact_hit']:.0%}"
          f"｜校验 {s['verify_pass']:.0%}｜诚实 {s['honest_rate']:.0%}｜异常 {s['errors']}")
    path = write_report(result)
    print(f"报告：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
