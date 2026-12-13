"""Regression checks for evidence delivery and reusable LangGraph threads."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import graph, memory
from agent.nodes.route import classify
from agent.verify import check_answer


SOURCE = "https://www.gov.cn/example"
HITS = [{"text": "甲事项每年办理1次。乙事项费率为1.5%。丙事项于2026年1月1日生效。", "source_url": SOURCE}]


class EvidenceTests(unittest.TestCase):
    def test_exact_attribution_can_pass(self) -> None:
        result = check_answer("- 摘录：甲事项每年办理1次。[证据1]", HITS)
        self.assertTrue(result["ok"])

    def test_dotted_article_number_is_not_treated_as_list_marker(self) -> None:
        text = "11.1.2 从业人员应每年进行健康检查。"
        result = check_answer(f"- 摘录：{text[:-1]} [证据1]。", [{"text": text, "source_url": SOURCE}])
        self.assertTrue(result["ok"], result)

    def test_numerical_details_are_not_interchangeable(self) -> None:
        for claim in ("甲事项每年办理1天", "乙事项费率为1.9%", "丙事项于2026年1月2日生效"):
            with self.subTest(claim=claim):
                result = check_answer(f"{claim}[证据1]。", HITS)
                self.assertEqual(result["status"], "needs_review")
                self.assertTrue(result["unsupported_numbers"])

    def test_missing_reference_and_source_require_review(self) -> None:
        result = check_answer("自行添加的结论。甲事项每年办理1次[证据1]。", HITS)
        self.assertEqual(result["uncited_claims"], 1)
        self.assertEqual(result["status"], "needs_review")
        result = check_answer("甲事项每年办理1次[证据1]。", [{"text": HITS[0]["text"]}])
        self.assertEqual(result["missing_source_refs"], [1])

    def test_quote_must_belong_to_the_sentence_reference(self) -> None:
        hits = HITS + [{"text": "这里是不同来源的句子。", "source_url": SOURCE}]
        result = check_answer("「这里是不同来源的句子」[证据1]。", hits)
        self.assertTrue(result["quote_mismatch"])
        self.assertFalse(result["ok"])

    def test_personal_penalty_is_outside_service_scope(self) -> None:
        self.assertEqual(classify("本店缺进货台账会被罚多少钱？"), "out_of_scope")
        self.assertEqual(classify("进货台账记录哪些字段？"), "policy_qa")


class _Retriever:
    def search(self, *_args, **_kwargs):
        return [SimpleNamespace(
            point_id="example", text="餐饮服务提供者需查看采购记录。",
            title="食品经营许可和备案管理办法", citation="测试来源", article="", doc_type="部门规章",
            status="有效", effective_date="2023-12-01", source_path="data/raw_docs/食品经营许可和备案管理办法.md",
            score=1.0,
        )]


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        audit = patch("utils.audit_log.AUDIT_DIR", self.path / "audit")
        audit.start()
        self.addCleanup(audit.stop)

    def test_failed_model_claim_is_withheld(self) -> None:
        llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="错误测试草稿[证据77]。"))
        app = graph.build_graph(retriever=_Retriever(), llm=llm)
        result = app.invoke({"question": "进货台账应该记录哪些字段？"})
        self.assertEqual(result["verify"]["status"], "fail")
        self.assertNotIn("错误测试草稿", result["answer"])
        self.assertEqual(result["citations"], [])

    def test_model_selects_ids_and_server_renders_source_text(self) -> None:
        llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content='{"selection":["1.1"]}'))
        app = graph.build_graph(retriever=_Retriever(), llm=llm)
        result = app.invoke({"question": "进货台账应该记录哪些字段？"})
        self.assertEqual(result["verify"]["status"], "pass")
        self.assertIn("餐饮服务提供者需查看采购记录", result["answer"])
        self.assertEqual(result["citations"], ["测试来源"])

    def test_without_evidence_the_model_is_not_called(self) -> None:
        def fail(*args, **kwargs):
            raise RuntimeError("test retrieval unavailable")

        model_calls = []
        llm = SimpleNamespace(invoke=lambda messages: model_calls.append(messages))
        app = graph.build_graph(retriever=SimpleNamespace(search=fail), llm=llm)
        result = app.invoke({"question": "进货台账怎么做？"})
        self.assertEqual(model_calls, [])
        self.assertEqual(result["verify"]["status"], "needs_review")
        self.assertIn("暂不可用", result["answer"])

    def test_same_thread_does_not_reuse_blocked_flags_or_evidence(self) -> None:
        saver = graph.get_checkpointer(self.path / "state.sqlite")
        self.addCleanup(saver.conn.close)
        app = graph.build_graph(retriever=_Retriever(), llm=None, checkpointer=saver)
        config = {"configurable": {"thread_id": "regression"}}
        first = app.invoke({"question": "", "city": "上海"}, config=config)
        self.assertTrue(first["blocked"])
        second = app.invoke({"question": "进货台账怎么做？", "city": "上海"}, config=config)
        self.assertFalse(second["blocked"])
        self.assertTrue(second["verify"]["ok"])
        third = app.invoke({"question": "", "city": "上海"}, config=config)
        self.assertEqual(third["hits"], [])
        self.assertEqual(third["verify"], {})

    def test_raw_phone_does_not_reach_checkpoint_or_history(self) -> None:
        phone = "13800000000"
        app_factory = graph.build_graph
        with patch("agent.graph.CHECKPOINT_PATH", self.path / "state.sqlite"), patch("agent.memory.SESSION_DIR", self.path / "history"), patch("agent.graph.build_graph", side_effect=lambda **kwargs: app_factory(retriever=_Retriever(), llm=None, **kwargs)):
            result = graph.run(f"进货台账怎么做？示例号码{phone}", session_id="regression")
            self.assertNotIn(phone, result["question"])
            self.assertNotIn(phone, str(memory.load("regression")))
        self.assertNotIn(phone.encode(), (self.path / "state.sqlite").read_bytes())


if __name__ == "__main__":
    unittest.main()
