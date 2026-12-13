"""Run one synthetic multi-topic scenario. No user records are used."""
import argparse
import json
import time

from agent.team import Case, EXAMPLE
from agent.nodes.route import classify
from rag.retriever import HybridRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    model = None
    if args.online:
        from agent.llm import get_llm
        model = get_llm()
        if model is None:
            raise SystemExit("Online model unavailable")
    case = Case(EXAMPLE, True, HybridRetriever(), model)
    start = time.monotonic()
    report = case.resume(True)
    print("Single router:", classify(EXAMPLE))
    print("Team seconds:", round(time.monotonic() - start, 2))
    for item in report["items"]:
        print(json.dumps({k: item[k] for k in ("role", "status", "steps", "calls", "ms")}, ensure_ascii=False))
        print(item["answer"][:180])
    assert [i["role"] for i in report["items"]] == ["license", "ledger", "tax"]
    assert report["items"][0]["status"] == "calculated"
    assert report["items"][1]["local"]
    assert not any("异常" in s or "不可用" in i["answer"] for i in report["items"] for s in i["steps"])


if __name__ == "__main__":
    main()
