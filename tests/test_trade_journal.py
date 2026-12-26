import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import trade_journal


class TradeJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "trades.sqlite3"
        self.config_patch = patch("modules.trade_journal.config.OSRS_GE_DB", str(self.database_path))
        self.config_patch.start()
        trade_journal.initialize_database()

    def tearDown(self):
        self.config_patch.stop()
        self.temp_dir.cleanup()

    def test_tracks_partial_sales_and_realized_profit(self):
        position_id = trade_journal.add_purchase(
            item_id=4151,
            item_name="Abyssal whip",
            quantity=10,
            unit_price=100,
        )
        trade_journal.add_sale_fill(position_id, quantity=4, unit_price=120)

        positions, sales = trade_journal.load_journal()

        position = positions.iloc[0]
        self.assertEqual(position["sold_quantity"], 4)
        self.assertEqual(position["remaining_quantity"], 6)
        self.assertEqual(position["status"], "Open")
        self.assertEqual(position["tax_paid_gp"], 8)
        self.assertEqual(position["realized_profit_gp"], 72)
        self.assertEqual(sales.iloc[0]["sell_unit_price"], 120)

    def test_rejects_sales_above_remaining_quantity(self):
        position_id = trade_journal.add_purchase(4151, "Abyssal whip", 2, 100)

        with self.assertRaisesRegex(ValueError, "Only 2 item"):
            trade_journal.add_sale_fill(position_id, quantity=3, unit_price=120)

        positions, sales = trade_journal.load_journal()
        self.assertEqual(positions.iloc[0]["remaining_quantity"], 2)
        self.assertTrue(sales.empty)

    def test_closes_position_after_multiple_partial_sales(self):
        position_id = trade_journal.add_purchase(4151, "Abyssal whip", 5, 100)
        trade_journal.add_sale_fill(position_id, quantity=2, unit_price=120)
        trade_journal.add_sale_fill(position_id, quantity=3, unit_price=130)

        positions, _ = trade_journal.load_journal()

        self.assertEqual(positions.iloc[0]["remaining_quantity"], 0)
        self.assertEqual(positions.iloc[0]["status"], "Closed")

    def test_rejects_nonpositive_quantity_or_price(self):
        with self.assertRaisesRegex(ValueError, "Quantity"):
            trade_journal.add_purchase(4151, "Abyssal whip", 0, 100)
        with self.assertRaisesRegex(ValueError, "Buy unit price"):
            trade_journal.add_purchase(4151, "Abyssal whip", 1, 0)


if __name__ == "__main__":
    unittest.main()
