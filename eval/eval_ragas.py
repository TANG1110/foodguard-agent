"""第 9 步（补充）：ragas 指标 —— 用第三方尺子量同一个 Agent。

为什么做了规则校验（agent/verify.py）还要再上 ragas：
    两者量的不是一件事。
    - 规则校验：**这句话有没有出处**（引用编号合不合法、数字在不在原文里）。确定、可解释、免费。
    - ragas Faithfulness：**整段回答有多少比例能由证据推出**（它对语义改写更宽容，但对"轻度发挥"更敏感）。
    一个防"硬造假"（编数字），一个防"软发挥"（把'可以'说成'必须'）。互补。

为什么只跑 Faithfulness + ResponseRelevancy 两个指标：
    LLMContextRecall / ContextPrecision 需要**标准答案**（reference）。
    标准答案得逐条人工写，而写标准答案的过程本身就容易带上"我的理解"，
    反而污染评测。先用不需要标准答案的两个指标把基线建起来，是最划算的第一步。

为什么 judge 用 deepseek-flash 而不是主模型：
    评测是高频、批量、对精度要求相对低的工作，用便宜模型能跑更多轮。
    但要注意：换 judge 模型会让历史分数不可比，所以 judge 模型名必须**写进报告**。

跑法：
    python -m eval.eval_ragas
    python -m eval.eval_ragas --limit 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.ragas_compat  # noqa: F401,E402  垫片必须在 ragas 之前导入

EVAL_DIR = Path(__file__).resolve().parent
REPORT_DIR = EVAL_DIR / "reports"

# 选样原则：覆盖四类意图 + 都带硬数字（硬数字题最容易暴露"软发挥"）
SAMPLE_IDS = ("G02", "G05", "G07", "G12", "G16", "G19")


class FastEmbedEmbeddings:
    """把 fastembed 包成 ragas 认识的 Embeddings 接口。

    为什么不用 langchain_huggingface：没装，且它会再拉一份 sentence-transformers（几百 MB）。
    fastembed 已经在项目里（检索在用），复用同一个模型文件，不新增下载。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self._model = None

    def _get(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._get().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, next(iter(self._get().embed([text])))))


def _judge_llm():
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(
        ChatOpenAI(
            model=os.getenv("LLM_JUDGE_MODEL", "deepseek-flash"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),   # 同样必须显式传，否则读到系统的 OPENAI_API_KEY
            temperature=0,
            timeout=60,
            max_retries=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="ragas 评测")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from agent.graph import build_graph
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    cases = json.loads((EVAL_DIR / "golden_set.json").read_text(encoding="utf-8"))["cases"]
    picked = [c for c in cases if c["id"] in SAMPLE_IDS]
    if args.limit:
        picked = picked[: args.limit]

    print(f"取 {len(picked)} 条样本跑 ragas……")
    app = build_graph()
    samples = []
    for c in picked:
        st = app.invoke({"question": c["question"], "city": "上海", "trace": []})
        contexts = [h.get("text", "") for h in (st.get("hits") or [])]
        samples.append(
            SingleTurnSample(
                user_input=c["question"],
                response=st.get("answer", ""),
                retrieved_contexts=contexts,
            )
        )
        print(f"  · {c['id']} 上下文 {len(contexts)} 段，回答 {len(st.get('answer', ''))} 字")

    dataset = EvaluationDataset(samples=samples)
    judge_name = os.getenv("LLM_JUDGE_MODEL", "deepseek-flash")

    metrics = [Faithfulness(llm=_judge_llm())]
    try:
        metrics.append(ResponseRelevancy(llm=_judge_llm(), embeddings=LangchainEmbeddingsWrapper(FastEmbedEmbeddings()))
    )
    except Exception as e:
        print(f"  （ResponseRelevancy 初始化失败，只跑 Faithfulness：{e}）")

    result = evaluate(dataset=dataset, metrics=metrics)

    scores = {k: (round(float(v), 3) if v is not None else None) for k, v in result._repr_dict.items()} if hasattr(result, "_repr_dict") else dict(result)
    print("\n" + "=" * 72)
    print(f"ragas 结果：{scores}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = REPORT_DIR / f"ragas-{stamp}.md"
    lines = [
        f"# ragas 评测 · {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- judge 模型：`{judge_name}`（换 judge 会让历史分数不可比，务必记下来）",
        f"- 样本：{', '.join(c['id'] for c in picked)}（共 {len(picked)} 条）",
        "",
        "| 指标 | 分数 | 含义 |",
        "| --- | --- | --- |",
    ]
    meaning = {
        "faithfulness": "回答中的每个陈述能否由检索到的证据推出（越高越不会'软发挥'）",
        "answer_relevancy": "回答与问题的相关度（越低越跑题，或答非所问）",
    }
    for k, v in scores.items():
        lines.append(f"| {k} | {v} | {meaning.get(k, '-')} |")
    lines += [
        "",
        "## 怎么看",
        "",
        "- Faithfulness 低于 0.8：说明模型在证据之外补了话，回去看 answer 的 SYSTEM_PROMPT 约束。",
        "- Answer Relevancy 低于 0.7：多半是回答过长、绕，或答了相邻但不相关的问题。",
        "- 这两个数**不用来跟别的项目比**（judge 模型不同就不可比），只用来看自己有没有退步。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
