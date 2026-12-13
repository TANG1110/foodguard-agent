from datetime import date
from pathlib import Path
from unittest import TestCase

from ledger.checker import check_retention
from ledger.reader import LedgerTable
from shop.models import LicenseItem
from shop.rules import LEVEL_EXPIRED, LEVEL_REVIEW, assess_license
from shop.tax import screen_vat_threshold


class PolicyRuleTests(TestCase):
    def test_tax_threshold_includes_the_exact_boundary(self):
        as_of = date(2026, 12, 13)
        below = screen_vat_threshold(99_999.99, "month", as_of, "small_scale")
        exact = screen_vat_threshold(100_000, "month", as_of, "small_scale")
        quarter = screen_vat_threshold(300_000, "quarter", as_of, "small_scale")
        self.assertFalse(below["reached"])
        self.assertTrue(exact["reached"])
        self.assertTrue(quarter["reached"])
        self.assertIn("全部适用销售额", exact["conclusion"])
        self.assertTrue(exact["source_urls"])
        self.assertNotIn("tax_due", exact)

    def test_tax_policy_outside_known_window_requires_review(self):
        expired = screen_vat_threshold(100_000, "month", date(2028, 1, 1), "small_scale")
        other = screen_vat_threshold(100_000, "month", date(2026, 12, 13), "general")
        self.assertIsNone(expired["reached"])
        self.assertEqual(expired["status"], "需人工复核")
        self.assertEqual(other["status"], "不适用")
        with self.assertRaises(ValueError):
            screen_vat_threshold(float("nan"), "month")

    def test_license_unknown_date_and_expiry_are_distinct(self):
        today = date(2026, 12, 13)
        unknown = assess_license(LicenseItem("食品经营许可证"), today)
        expired = assess_license(LicenseItem("食品经营许可证", "2026-12-12"), today)
        before = assess_license(LicenseItem("食品经营许可证", "2026-12-18"), today)
        self.assertEqual(unknown.level, LEVEL_REVIEW)
        self.assertEqual(expired.level, LEVEL_EXPIRED)
        self.assertIn("届满后暂停", before.action)
        self.assertTrue(expired.source_urls)

    def test_retention_does_not_guess_from_receipt_date(self):
        table = LedgerTable(Path("synthetic.csv"), 0, {}, [], [
            {"__row__": "2", "expiry_date": "2026-08-31"},
            {"__row__": "3", "shelf_life": "12个月", "in_date": "2025-01-01"},
        ])
        issue, = check_retention(table, date(2026, 12, 13))
        self.assertIn("2027-02-28", issue.detail)
        self.assertEqual(issue.rows, ["3"])
        self.assertIn("核对产品标签", issue.detail)
        self.assertNotIn("销毁", issue.detail)
