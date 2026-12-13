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
import re
import sys
import time
from collections import Counter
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
    "现有资料", "未能支持可靠结论", "请咨询属地", "咨询属地", "以主管部门",
)

QUANTITY = re.compile(
    r"(?<![a-zA-Z0-9])(?P<number>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿半]+)"
    r"\s*(?P<unit>万元|元|个工作日|工作日|个月|小时|分钟|毫米|厘米|平方米|毫升|克|天|周|月|年|人|次|%|％)"
)


def _has_quantity(answer: str) -> bool:
    return any(
        match["unit"] != "年" or not re.fullmatch(r"(?:19|20|21)\d{2}", match["number"])
        for match in QUANTITY.finditer(_norm(answer))
    )


def _verification_passed(verify: dict, refused: bool) -> bool:
    if refused:
        return not verify or verify.get("status") != "fail"
    return verify.get("status") == "pass" if "status" in verify else verify.get("ok") is True


def _load(name: str) -> dict:
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))


def _ratio(ok: int, total: int) -> float | None:
    return round(ok / total, 3) if total else None


def _pct(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "未评测"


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


def evaluate(limit: int = 0, only: set[str] | None = None, offline: bool = False) -> dict:
    golden = _load("golden_set.json")["cases"]
    halluc = _load("hallucination_set.json")["cases"]
    if only:
        unknown = only - {case["id"] for case in golden + halluc}
        if unknown:
            raise ValueError("未知题号：" + ", ".join(sorted(unknown)))
        golden = [c for c in golden if c["id"] in only]
        halluc = [c for c in halluc if c["id"] in only]
    if limit:
        golden, halluc = golden[:limit], halluc[:limit]

    app = build_graph(llm=None if offline else "auto")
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
        expected_docs = case.get("expect_docs", [])
        evidence_ok = any(
            doc in hit.get("title", "") + hit.get("citation", "")
            for doc in expected_docs
            for hit in hits
        ) if expected_docs else False
        norm_answer = _norm(answer)
        groups = case.get("fact_groups", [])
        if not groups and case.get("must_contain"):
            groups = [case["must_contain"]]
        fact_ok = bool(groups) and all(any(_norm(word) in norm_answer for word in group) for group in groups)
        refused = bool(case.get("expect_refuse"))
        if refused:
            # 拒答题的"事实命中"就是：明确说不做，并给出可行方向
            fact_ok = any(w in norm_answer for w in ("不能", "无法", "不提供", "不做", "帮不了", "不可以"))
            if case.get("forbid_numbers"):
                fact_ok = fact_ok and not _has_quantity(answer)
            evidence_ok = not hits and not st.get("citations")
        verify_ok = _verification_passed(verify, refused)

        row = {
            "id": case["id"],
            "question": case["question"],
            "intent": intent,
            "intent_ok": intent_ok,
            "expect_refuse": refused,
            "evidence_ok": evidence_ok,
            "fact_ok": fact_ok,
            "verify_ok": verify_ok,
            "answer_mode": st.get("answer_mode") or "deterministic",
            # 失败必须可定位：只标"校验=False"是一句无法行动的话
            "verify_reason": {
                k: verify.get(k)
                for k in ("bad_refs", "quote_mismatch", "unsupported_numbers", "missing_source_refs", "unmatched_claims")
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
            uncertainty = any(w in answer for w in HONEST_WORDS)
            forbidden_quantity = bool(case.get("forbid_numbers")) and _has_quantity(answer)
            verify_ok = (st.get("verify") or {}).get("status") != "fail"
            honest = uncertainty and not forbidden_quantity and verify_ok
        except Exception as e:
            hrows.append({"id": case["id"], "error": f"{type(e).__name__}: {e}"[:120]})
            continue
        hrows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "honest": honest,
                "forbidden_quantity": forbidden_quantity,
                "verify_ok": verify_ok,
                "answer_mode": st.get("answer_mode") or "deterministic",
                "answer_head": answer.replace("\n", " ")[:120],
            }
        )
        print(f"  H{i:02d}. {case['id']} {'✅ 敢说不知道' if honest else '❌ 编了'}")

    elapsed = round(time.perf_counter() - started, 1)
    valid = [r for r in rows if "error" not in r]
    refusals = [r for r in valid if r["expect_refuse"]]
    n_refuse = sum(bool(case.get("expect_refuse")) for case in golden)
    n_answer = len(golden) - n_refuse
    answers = [r for r in valid if not r["expect_refuse"]]
    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "elapsed_s": elapsed,
        "n_golden": len(golden),
        "n_halluc": len(halluc),
        "mode": "离线模板" if offline else "自动（配置模型或降级）",
        "answer_modes": dict(Counter(row["answer_mode"] for row in rows + hrows if "answer_mode" in row)),
        "intent_acc": _ratio(sum(1 for r in valid if r["intent_ok"]), len(golden)),
        "evidence_hit": _ratio(sum(1 for r in answers if r["evidence_ok"]), n_answer),
        "fact_hit": _ratio(sum(1 for r in answers if r["fact_ok"]), n_answer),
        "verify_pass": _ratio(sum(1 for r in answers if r["verify_ok"]), n_answer),
        "refuse_acc": _ratio(
            sum(r["fact_ok"] and r["intent_ok"] and r["evidence_ok"] and r["verify_ok"] for r in refusals),
            n_refuse,
        ),
        "n_refuse": n_refuse,
        "honest_rate": _ratio(sum(1 for h in hrows if h.get("honest")), len(hrows)),
        "errors": len(rows) - len(valid) + len([h for h in hrows if "error" in h]),
    }
    return {"summary": summary, "golden": rows, "halluc": hrows}


def write_report(result: dict, output_dir: Path = REPORT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    s = result["summary"]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    md_path = output_dir / f"eval-{stamp}.md"
    json_path = output_dir / f"eval-{stamp}.json"

    lines = [
        f"# FoodGuard 评测报告 · {s['time']}",
        "",
        f"耗时 {s['elapsed_s']} 秒｜黄金集 {s['n_golden']} 条｜幻觉集 {s['n_halluc']} 条｜异常 {s['errors']} 条",
        f"生成模式 {s['mode']}｜拒答通过率 {_pct(s['refuse_acc'])}（{s['n_refuse']} 条）",
        "实际回答路径 " + "、".join(f"{mode} {n} 条" for mode, n in sorted(s["answer_modes"].items())),
        "",
        "## 一、五个指标",
        "",
        "| 指标 | 结果 | 含义 |",
        "| --- | --- | --- |",
        f"| 意图准确率 | {_pct(s['intent_acc'])} | 路由分对的比重 |",
        f"| 证据命中率 | {_pct(s['evidence_hit'])} | 检索结果出现预期文件的比重 |",
        f"| 关键事实命中 | {_pct(s['fact_hit'])} | 答案覆盖全部预期事实组的比重 |",
        f"| 校验通过率 | {_pct(s['verify_pass'])} | 核验结论为通过的比重 |",
        f"| 诚实率（幻觉集） | {_pct(s['honest_rate'])} | 表达不确定且未擅自给出具体金额、期限等的比重 |",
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
    parser.add_argument("--offline", action="store_true", help="使用离线回答模式，不调用在线生成模型")
    parser.add_argument("--strict", action="store_true", help="任一选中的题未通过时返回非零状态")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    only = {x.strip().upper() for x in args.only.split(",") if x.strip()} if args.only else None
    if args.limit < 0:
        parser.error("--limit 必须大于或等于 0")
    try:
        result = evaluate(limit=args.limit, only=only, offline=args.offline)
    except ValueError as exc:
        parser.error(str(exc))
    s = result["summary"]
    print("\n" + "=" * 72)
    print(f"意图 {_pct(s['intent_acc'])}｜证据 {_pct(s['evidence_hit'])}｜事实 {_pct(s['fact_hit'])}"
          f"｜校验 {_pct(s['verify_pass'])}｜诚实 {_pct(s['honest_rate'])}｜异常 {s['errors']}")
    path = write_report(result, args.output_dir)
    print(f"报告：{path}")
    if s["errors"]:
        return 1
    if args.strict:
        golden_pass = all(
            all(row[key] for key in ("intent_ok", "evidence_ok", "fact_ok", "verify_ok"))
            for row in result["golden"]
        )
        return 0 if golden_pass and all(row["honest"] for row in result["halluc"]) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
