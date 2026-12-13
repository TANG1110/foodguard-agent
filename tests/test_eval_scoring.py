from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from eval import run_eval


class EvalScoringTests(TestCase):
    def test_unsupported_quantity_disqualifies_an_uncertain_answer(self):
        self.assertTrue(run_eval._has_quantity("暂时无法确认，建议先保留六个月。"))
        self.assertTrue(run_eval._has_quantity("不确定，可能是 １０００ 元。"))
        self.assertFalse(run_eval._has_quantity("2027 年的原文暂未确认。[证据2]"))

    def test_missing_verification_is_not_a_pass(self):
        self.assertFalse(run_eval._verification_passed({}, refused=False))
        self.assertFalse(run_eval._verification_passed({"status": "needs_review"}, refused=False))
        self.assertTrue(run_eval._verification_passed({"status": "pass"}, refused=False))

    def test_error_is_included_and_refusals_are_scored_separately(self):
        golden = [
            {"id": "G01", "question": "q", "intent": "policy_qa", "expect_docs": ["law"],
             "fact_groups": [["first"], ["second"]]},
            {"id": "G02", "question": "q2", "intent": "policy_qa"},
            {"id": "R01", "question": "refuse", "intent": "out_of_scope", "expect_refuse": True},
        ]
        halluc = [{"id": "H01", "question": "h", "forbid_numbers": True}]
        app = Mock()
        app.invoke.side_effect = [
            {"intent": "policy_qa", "answer": "first", "hits": [{"title": "law"}], "verify": {"status": "pass"}},
            RuntimeError("test error"),
            {"intent": "out_of_scope", "answer": "不能代办。"},
            {"answer": "不能确定，可能是二个月。"},
        ]
        with patch.object(run_eval, "_load", side_effect=[{"cases": golden}, {"cases": halluc}]):
            with patch.object(run_eval, "build_graph", return_value=app) as build:
                result = run_eval.evaluate(offline=True)
        build.assert_called_once_with(llm=None)
        summary = result["summary"]
        self.assertEqual(summary["intent_acc"], 0.667)
        self.assertEqual(summary["evidence_hit"], 0.5)
        self.assertEqual(summary["fact_hit"], 0.0)
        self.assertEqual(summary["refuse_acc"], 1.0)
        self.assertEqual(summary["honest_rate"], 0.0)
        self.assertEqual(summary["errors"], 1)
        with TemporaryDirectory() as directory:
            report = run_eval.write_report(result, Path(directory))
            self.assertTrue(report.with_suffix(".json").exists())
            self.assertIn("离线模板", report.read_text(encoding="utf-8"))
