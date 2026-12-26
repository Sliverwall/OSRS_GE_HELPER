import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from modules.report_logic import (
    SHOCK_REPORT_COLUMNS,
    _build_shock_report,
    load_dip_report,
)


class ShockReportTests(unittest.TestCase):
    def setUp(self):
        self.as_of = pd.Timestamp("2026-12-26T12:00:00Z")
        self.daily = pd.DataFrame(
            [
                {
                    "id": 1,
                    "avgHighPrice": 1_050_000,
                    "avgLowPrice": 1_000_000,
                    "minVol": 10,
                    "total_volume": 1000,
                }
            ]
        )
        self.hourly = pd.DataFrame(
            [{"id": 1, "avgLowPrice": 1_000_000}]
        )
        self.latest = pd.DataFrame(
            [
                {
                    "id": 1,
                    "low": 950_000,
                    "lowTime": self.as_of - pd.Timedelta(minutes=2),
                }
            ]
        )
        self.items = pd.DataFrame([{"id": 1, "name": "Test item", "limit": 100}])

    def build_report(self, daily=None, hourly=None, latest=None):
        return _build_shock_report(
            self.daily if daily is None else daily,
            self.hourly if hourly is None else hourly,
            self.latest if latest is None else latest,
            self.items,
            self.as_of,
        )

    def test_uses_original_entry_exit_volume_and_profit_calculation(self):
        report = self.build_report()
        item = report.iloc[0]

        self.assertEqual(list(report.columns), SHOCK_REPORT_COLUMNS)
        self.assertEqual(item["avgLowPrice"], 1_000_000)
        self.assertEqual(item["low"], 950_000)
        self.assertAlmostEqual(item["ROI"], 100 * 30_000 / 950_000)
        self.assertEqual(item["potential_profit"], 300)
        self.assertTrue(item["good"])

    def test_good_requires_original_hourly_confirmation(self):
        hourly = pd.DataFrame([{"id": 1, "avgLowPrice": 968_000}])

        item = self.build_report(hourly=hourly).iloc[0]

        self.assertFalse(item["good"])

    def test_good_requires_minimum_estimated_profit_but_keeps_other_rows(self):
        daily = self.daily.copy()
        daily["minVol"] = 1

        report = self.build_report(daily=daily)

        self.assertEqual(len(report), 1)
        self.assertEqual(report.iloc[0]["potential_profit"], 30)
        self.assertFalse(report.iloc[0]["good"])

    def test_stale_latest_trade_cannot_be_good(self):
        latest = self.latest.copy()
        latest["lowTime"] = self.as_of - pd.Timedelta(minutes=16)

        item = self.build_report(latest=latest).iloc[0]

        self.assertFalse(item["good"])

    def test_bond_tax_surcharge_matches_original_calculation(self):
        daily = self.daily.copy()
        daily.loc[0, "id"] = 13190
        daily.loc[0, "avgHighPrice"] = 1_500_000
        hourly = self.hourly.copy()
        hourly.loc[0, "id"] = 13190
        latest = self.latest.copy()
        latest.loc[0, "id"] = 13190
        items = pd.DataFrame([{"id": 13190, "name": "Bond", "limit": 100}])

        report = _build_shock_report(daily, hourly, latest, items, self.as_of)

        self.assertEqual(report.iloc[0]["potential_profit"], -1200)

    def test_load_rejects_stale_bulk_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            daily_path = data_dir / "time_series_24h.csv"
            hourly_path = data_dir / "time_series_1h.csv"
            latest_path = data_dir / "time_series_latest.csv"
            items_path = data_dir / "item_mapping.csv"
            self.daily.to_csv(daily_path, index=False)
            self.hourly.to_csv(hourly_path, index=False)
            self.latest.to_csv(latest_path, index=False)
            self.items.to_csv(items_path, index=False)
            old_time = pd.Timestamp.now().timestamp() - 3 * 3600
            os.utime(daily_path, (old_time, old_time))

            with patch("config.DATA_DIR", f"{data_dir}/"):
                report = load_dip_report()

        self.assertTrue(report.empty)
        self.assertIn("stale", report.attrs["message"])


if __name__ == "__main__":
    unittest.main()
