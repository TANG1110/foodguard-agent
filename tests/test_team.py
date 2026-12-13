"""Offline contract tests for the team graph, including real interrupt/resume."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.team import Case, EXAMPLE, plan, specialist


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)

    def invoke(self, messages):
        return SimpleNamespace(content=next(self.responses))


HIT = {"text": "食品经营者应当建立进货查验记录制度。", "source_url": "https://www.gov.cn/test"}
SEARCH = '{"tool":"fields"}'
PICK = '{"selection":["1.1"]}'
TASK = plan("进货台账需要什么字段？")[0]


class TeamTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual([i["role"] for i in plan(EXAMPLE)], ["license", "ledger", "tax"])
        self.assertEqual(len(plan("健康证？健康证？")), 1)

    def test_fail_closed(self):
        for q in ("健康证？帮我报税", "健康证和进货台账怎么处理", "天气", "发票1？发票2？发票3？发票4？发票5？"):
            with self.assertRaises(ValueError):
                plan(q)

    def test_cancel_and_replay(self):
        model, index = Mock(), Mock()
        case = Case(EXAMPLE, True, index, model)
        self.assertTrue(case.resume(False)["cancelled"])
        model.invoke.assert_not_called()
        index.search.assert_not_called()
        with self.assertRaises(RuntimeError):
            case.resume(True)

    def test_parallel_join_is_ordered_and_isolated(self):
        barrier = threading.Barrier(3, timeout=8)

        def branch(task, sample, *_):
            barrier.wait()
            return {**task, "sample": sample, "calls": 0, "status": "review"}

        with patch("agent.team.specialist", side_effect=branch):
            report = Case(EXAMPLE, True, None).resume(True)
        self.assertEqual([(x["id"], x["sample"]) for x in report["items"]], [(1, True), (2, True), (3, False)])

    def test_partial_failure(self):
        index = Mock()
        index.search.side_effect = RuntimeError("internal")
        report = Case(EXAMPLE, True, index).resume(True)
        self.assertEqual([x["status"] for x in report["items"]], ["calculated", "review", "review"])
        self.assertIn("合成样本", report["items"][1]["local"])
        self.assertNotIn("internal", str(report))

    def test_reviewer_retries_then_accepts(self):
        model = Model([SEARCH, PICK, '{"decision":"retry"}', PICK, '{"decision":"accept"}'])
        finder = Mock(return_value={"hits": [HIT]})
        result = specialist(TASK, False, finder, model)
        self.assertEqual((result["status"], result["calls"], finder.call_count), ("supported", 5, 2), result)

    def test_veto_and_budget(self):
        for verdict in ('{"decision":"review"}', '{"decision":"retry"}', 'bad'):
            model = Model([SEARCH, PICK, verdict, PICK, verdict])
            res = specialist(TASK, False, lambda _: {"hits": [HIT]}, model)
            self.assertEqual(res["status"], "review")
            self.assertNotIn("制度", res["answer"])
            self.assertLessEqual(res["calls"], 5)

    def test_unknown_tool_no_search(self):
        finder = Mock()
        res = specialist(TASK, False, finder, Model(['{"tool":"threshold"}']))
        self.assertEqual(res["status"], "review")
        finder.assert_not_called()

    def test_no_store_no_guess(self):
        result = Case("健康证快到期了吗？", False, None).resume(True)
        self.assertEqual(result["review"], 1)

    def test_duplicate_role(self):
        items = Case("健康证什么时候到期？食品经营许可证什么时候到期？", True, None).resume(True)["items"]
        self.assertEqual([i["id"] for i in items], [1, 2])

    def test_split_questions_but_keep_conditions(self):
        self.assertEqual(len(plan("健康证怎么更新，进货台账怎么保管")), 2)
        self.assertEqual(len(plan("我是小规模纳税人，发票怎么查？")), 1)
        with self.assertRaises(ValueError):
            plan("进货台账需要记录供应商许可证号吗？")

    def test_no_sample_data_in_model_input(self):
        model = Mock()
        model.invoke.side_effect = [SimpleNamespace(content=x) for x in (SEARCH, PICK, '{"decision":"accept"}')]
        res = specialist(TASK, True, lambda _: {"hits": [HIT]}, model)
        self.assertTrue(res["local"])
        self.assertNotIn("合成样本", str(model.invoke.call_args_list))
        self.assertNotIn("行号", str(model.invoke.call_args_list))
